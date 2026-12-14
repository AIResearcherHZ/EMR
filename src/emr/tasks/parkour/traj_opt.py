"""Stage 3 of the parkour solver (V6): one trajectory optimisation over the whole clip.

Stage 2 solves the frames one after another, each on its own: its active set (the terrain, the contacts) switches
from frame to frame and leaves a buzz in the joints, and a frame cannot see the contact it is about to make. This
stage takes stage 2's trajectory as its warm start and optimises every frame at once (or long windows of
``window_size`` frames that overlap by ``overlap``: each window starts from the frames the previous one settled,
held fixed, so the motion rows run across the seam).

Per Gauss-Newton step, linearised about the trajectory ``Q [T, nq]`` in tangent steps ``d [T, nv]`` (root translation
in the world, root rotation in its own frame, joints; :func:`~.costs.motion_step`), the problem is one symmetric
block-banded system (:func:`block_banded_solve`, bandwidth four frames):

* temporal rows, coupling up to four frames: the acceleration ``v_t - v_{t-1}`` and the jerk ``v_{t+1} - 2 v_t +
  v_{t-1}`` of the tangent steps ``v_t = motion_step(q_t, q_{t-1})`` (heavier on the ankles, wrists and the hips'
  and waist's yaw, lighter on the root; the root's measured against the root plan's own, so a take-off, a flight's
  arc and a flip's turn are kept and only the buzz around them goes), and on each acceleration above a cap the
  square of its excess, so that a one-frame spike is crushed while a fast smooth motion keeps its speed;
* contact rows coupling two frames: a planted sole or palm does not slip, along the patch nor in its heading, from
  one frame to the next (``slip_w`` of :func:`~.anchors.contact_targets`): the stance moves as one;
* the rows of each frame (:func:`~.costs.residuals`, with the contact envelopes): the corners at their planned
  heights, the face turned to its bearing normal, the anchor as a moderate prior with a free radius and a barrier
  beyond it, the heading, the interaction mesh, the trunk, the bones, the root path, the swing clearance, the
  posture;
* the hard rows as an augmented Lagrangian (penalty ``rho`` rising over the stages; multipliers kept for the rows
  whose identity does not change): the terrain against the links' envelope points, sole corners and capsule spines
  (:func:`~.costs.hard_values`) at the frame and at the poses between it and the previous frame (these rows couple
  the two frames: the pose at share ``s`` moves with ``s`` of this frame's step and ``1 - s`` of the previous
  frame's), the terrain edges in the links' hulls, the capsule self-collision, the joint limits, the joint speed
  limits between frames and the root's pace.

Each step is damped (Levenberg-Marquardt) and accepted on the exact merit of the whole trajectory. Then a polish: the
frames whose dense visual meshes still enter the terrain by more than ``polish_tol`` (the evaluation's measure,
:func:`~.refine.dense_depth`, at the frames and between them) are given that much more margin and the whole system
runs again, so the correction spreads over the neighbouring frames instead of snapping one frame.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from emr.solvers.jax_setup import CompiledCache
from emr.tasks.parkour.config import TrajOptSpec

# keys of the stage 2 frame arrays the per-frame rows read (the motion rows are switched off: they are global here)
_FRAME_KEYS = (
    "A", "C", "K", "pelvis_rot", "torso_rot", "bone_dir", "bone_w", "root", "root_w", "on", "act", "point",
    "normal", "heading", "mask", "height", "scale", "edge", "edge_valid", "swing_floor", "swing_w", "eff_corners",
    "eff_center", "eff_normal", "eff_forward", "flat", "env_n", "env_t", "env_f", "env_y", "sole_normal",
    "corner_height", "trunk_w", "post_w", "q_tgt", "q_tgt1", "q_tgt2", "couple_root", "acc_root", "prox_root",
)  # fmt: skip


def smootherstep(x: Any) -> np.ndarray:
    """The C2 quintic ``x^3 (10 - 15 x + 6 x^2)`` on [0, 1] (:func:`~.anchors.smootherstep`)."""
    from emr.tasks.parkour.anchors import smootherstep as s5

    return s5(x)


def retract(q: np.ndarray, d: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> np.ndarray:
    """``q [T, nq]`` moved by the tangent steps ``d [T, nv]`` (root translation in the world, root rotation in the
    root's frame, joints; frax's ``integrate``), joints clipped to ``[lo, hi]`` when given."""
    from scipy.spatial.transform import Rotation

    out = np.array(q, dtype=np.float64, copy=True)
    out[:, :3] += d[:, :3]
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True) * Rotation.from_rotvec(d[:, 3:6])
    quat = rot.as_quat(scalar_first=True)
    out[:, 3:7] = np.where(quat[:, :1] < 0, -quat, quat)
    out[:, 7:] = q[:, 7:] + d[:, 6:]
    if lo is not None:
        out[:, 7:] = np.clip(out[:, 7:], lo, hi)
    return out


def banded_from_blocks(hb: np.ndarray) -> np.ndarray:
    """The lower band storage (``solveh_banded(..., lower=True)``) of a symmetric block-banded matrix given by its
    blocks ``hb [D, T, n, n]``: ``hb[d, t]`` is the block of rows of frame ``t`` and columns of frame ``t - d``."""
    n_d, t_len, n, _ = hb.shape
    ab = np.zeros((n_d * n, t_len * n))
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for d in range(n_d):
        sel = (a >= b) if d == 0 else np.ones((n, n), dtype=bool)
        aa, bb = a[sel], b[sel]
        rows = d * n + aa - bb
        for t in range(d, t_len):
            ab[rows, (t - d) * n + bb] = hb[d, t][aa, bb]
    return ab


def block_banded_solve(hb: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``x [T, n]`` solving ``H x = b [T, n]`` for a symmetric positive definite block-banded ``H`` given by its lower
    blocks ``hb [4, T, n, n]`` (``hb[d, t]``: rows of frame ``t``, columns of frame ``t - d``; zero where ``t < d``).

    A block Cholesky factorisation ``H = L L'`` frame by frame and the two substitutions on ``n x n`` blocks, with
    the inverse of each diagonal factor (LAPACK ``potrf`` / ``trtri``) and plain products: blocks this small keep the
    BLAS on one thread, where ``solveh_banded`` on the whole band (or a triangular solve with many right-hand sides)
    lets a multi-threaded BLAS stall on a loaded machine. Returns NaN when ``H`` is not positive definite."""
    from scipy.linalg import lapack

    t_len, n = b.shape
    lo = np.zeros((t_len, 4, n, n))  # lo[t, d] = L(t, t - d)
    inv = np.zeros((t_len, n, n))  # L(t, t)^-1
    y = np.zeros((t_len, n))
    for t in range(t_len):
        for d in (3, 2, 1):
            c = t - d
            if c < 0:
                continue
            m = hb[d, t].copy()
            for k in range(d + 1, 4):  # - L(t, t - k) L(t - d, t - k)'
                if t - k >= 0:
                    m -= lo[t, k] @ lo[c, k - d].T
            lo[t, d] = m @ inv[c].T
        s = hb[0, t].copy()
        r = b[t].copy()
        for d in (1, 2, 3):
            if t - d >= 0:
                s -= lo[t, d] @ lo[t, d].T
                r -= lo[t, d] @ y[t - d]
        chol, info = lapack.dpotrf(s, lower=1, clean=1)
        if info != 0:
            return np.full((t_len, n), np.nan)
        li, info = lapack.dtrtri(chol, lower=1)
        if info != 0:
            return np.full((t_len, n), np.nan)
        lo[t, 0], inv[t] = chol, li
        y[t] = li @ r
    x = np.zeros((t_len, n))
    for t in range(t_len - 1, -1, -1):
        r = y[t].copy()
        for d in (1, 2, 3):
            if t + d < t_len:
                r -= lo[t + d, d].T @ x[t + d]
        x[t] = inv[t].T @ r
    return x


def _band_add(
    hb: np.ndarray, g: np.ndarray, ms: list[np.ndarray], first: list[int], w: np.ndarray, r: np.ndarray
) -> float:
    """Add ``0.5 sum_k |W_k^(1/2) (r_k + sum_i M_ik d_{first_i + k})|^2`` to the blocks ``hb`` and the gradient ``g``:
    ``ms[i] [K, m, n]`` the Jacobians of the rows ``r [K, m]`` (weights ``w [K, m]``) in the step of frame
    ``first[i] + k`` (a frame below 0 is not in the system: that part drops out). Returns the energy at ``d = 0``."""
    k_len = len(r)
    if k_len == 0:
        return 0.0
    wr = w * r
    for i, mi in enumerate(ms):
        fi = first[i]
        lo_i = max(0, -fi)
        if lo_i >= k_len:
            continue
        mi_t = mi[lo_i:].swapaxes(-1, -2)
        g[fi + lo_i : fi + k_len] += np.matmul(mi_t, wr[lo_i:, :, None])[..., 0]
        wm_t = (w[:, :, None] * mi).swapaxes(-1, -2)
        for j, mj in enumerate(ms):
            fj = first[j]
            if fj > fi:
                continue  # the lower blocks only (row frame >= column frame); the upper ones are their transposes
            lo = max(lo_i, -fj)
            if lo >= k_len:
                continue
            hb[fi - fj, fi + lo : fi + k_len] += np.matmul(wm_t[lo:], mj[lo:])
    return float(0.5 * np.sum(w * r * r))


def _motion_band_add(
    hb: np.ndarray,
    g: np.ndarray,
    diag_coefs: list[float],
    rot_ms: list[np.ndarray],
    first: list[int],
    w: np.ndarray,
    r: np.ndarray,
    root_scale: float,
) -> None:
    """Fast exact block-banded accumulation for motion rows (acc / jerk): scalar-diagonal on root translation ([:3])
    and actuated joints ([6:]), dense 3x3 blocks on root rotation ([3:6])."""
    k_len = len(r)
    if k_len == 0:
        return
    wr = w * r
    nv = g.shape[1]
    idx_tr = np.arange(3)
    idx_jt = np.arange(6, nv)
    for i, ci in enumerate(diag_coefs):
        fi = first[i]
        lo_i = max(0, -fi)
        if lo_i >= k_len:
            continue
        sl_g = slice(fi + lo_i, fi + k_len)
        g[sl_g, :3] += (ci * root_scale) * wr[lo_i:, :3]
        g[sl_g, 6:] += ci * wr[lo_i:, 6:]
        for j, cj in enumerate(diag_coefs):
            fj = first[j]
            if fj > fi:
                continue
            lo = max(lo_i, -fj)
            if lo >= k_len:
                continue
            sl_h = slice(fi + lo, fi + k_len)
            sub_h = hb[fi - fj, sl_h]
            sub_h[:, idx_tr, idx_tr] += (ci * cj * root_scale * root_scale) * w[lo:, :3]
            sub_h[:, idx_jt, idx_jt] += (ci * cj) * w[lo:, 6:]
    _band_add(hb[:, :, 3:6, 3:6], g[:, 3:6], rot_ms, first, w[:, 3:6], r[:, 3:6])


class TrajectoryOptimizer:
    """The stage 3 trajectory optimisation of a :class:`~.engine.ParkourRetargeter` (module docstring)."""

    def __init__(self, engine: Any, spec: TrajOptSpec | None = None) -> None:
        self.engine = engine
        self.spec = spec if spec is not None else engine.config.traj_opt
        self.model = engine.model
        self.robot = engine.model.robot
        self.st = engine.solver.statics
        self.nv = int(self.robot.nv)
        self.nq = int(self.robot.nq)
        self.fps = float(engine.config.fps)
        self._kernels: CompiledCache = CompiledCache(2)
        st, sp = self.st, self.spec
        # per-dof weights of the temporal rows: root translation, root rotation, joints
        names = list(engine.model.joint_names)
        post = set(engine.config.posture_joints)
        scale = np.ones(self.nv)
        scale[:6] = sp.acc_root
        for i, name in enumerate(names):
            if name in post:
                scale[6 + i] = sp.acc_distal
            elif "yaw" in name and ("hip" in name or "waist" in name):
                scale[6 + i] = sp.acc_yaw
        self.dof_scale = scale
        from emr.tasks.parkour.costs import ROOT_SCALE

        cap = np.full(self.nv, sp.acc_cap / self.fps**2)
        cap[:3] = sp.acc_cap_root * ROOT_SCALE / self.fps**2
        cap[3:6] = sp.acc_cap_root_rot / self.fps**2
        self.acc_cap = cap
        self.q_lo = np.asarray(engine.solver.q_min, dtype=np.float64)
        self.q_hi = np.asarray(engine.solver.q_max, dtype=np.float64)
        self.v_max = np.asarray(engine.solver.v_max, dtype=np.float64)
        self.q_lo_true = np.asarray(engine.q_min, dtype=np.float64)
        self.q_hi_true = np.asarray(engine.q_max, dtype=np.float64)
        from emr.tasks.parkour._sparse_hard import SparseHardTerms

        self._sparse = SparseHardTerms(self.robot, self.st, engine.solver.sc, engine.config.solver, float(sp.self_gain))
        del st

    # ------------------------------------------------------------------ JAX kernels
    def _weights(self) -> dict[str, float]:
        cfg, sp = self.engine.config, self.spec
        w = {k: float(getattr(cfg.weights, k)) for k in cfg.weights.__dataclass_fields__}
        w.update(
            contact_normal=float(sp.normal),
            hand_normal=float(sp.hand_normal),
            contact_tangent=float(sp.anchor),
            hand_tangent=float(sp.hand_anchor),
            contact_yaw=float(sp.heading),
            facing=float(sp.facing),
            hand_facing=float(sp.hand_facing),
            anchor_barrier=float(sp.anchor_barrier),
            anchor_free=float(sp.anchor_free),
            hand_anchor_free=float(sp.hand_anchor_free),
            velocity=0.0,
        )
        return w

    def _reference_steps(self, frames: dict[str, Any], s0: int, e: int) -> tuple[np.ndarray, np.ndarray]:
        """The root's tangent steps of the plan over the frames ``[s0, e)`` (``[n, nv]``, as
        :func:`~.costs.motion_step`; the joints' 0) and per step whether the plan holds them (both frames with a
        root and a trunk target): the motion rows weigh the root's acceleration and jerk against the plan's own (a
        take-off, a flight's arc and a flip's turn are the human's motion, not a buzz), the joints' against zero."""
        from scipy.spatial.transform import Rotation

        from emr.tasks.parkour.costs import ROOT_SCALE

        rot = np.asarray(frames["pelvis_rot"], dtype=np.float64)[s0:e]
        off = np.asarray(self.st.kp_off[0], dtype=np.float64)
        root = np.asarray(frames["root"], dtype=np.float64)[s0:e] - np.einsum("tab,b->ta", rot, off)
        ok = (np.asarray(frames["root_w"])[s0:e] > 0) & (np.asarray(frames["trunk_w"])[s0:e] > 0)
        ref = np.zeros((e - s0, self.nv))
        held = np.zeros(e - s0, dtype=bool)
        if e - s0 > 1:
            ref[1:, :3] = ROOT_SCALE * np.diff(root, axis=0)
            ref[1:, 3:6] = Rotation.from_matrix(np.einsum("tba,tbc->tac", rot[:-1], rot[1:])).as_rotvec()
            held[1:] = ok[1:] & ok[:-1]
        if int(self.st.kp_joint[0]) != int(self.st.pelvis_joint):  # the plan's point is not on the root's frame
            held[:] = False
        return ref, held

    def _build(self, linear: bool) -> Any:
        import jax
        import jax.numpy as jnp

        from emr.tasks.parkour import costs

        robot, st = self.robot, self.st
        spec = self.engine.config.solver
        w = self._weights()
        margin = float(spec.margin)
        kp0, off0 = int(st.kp_joint[0]), jnp.asarray(st.kp_off[0])
        eff_j = jnp.asarray(st.eff_joint)

        def tracked_from_tfs(tfs: Any, fr: Any) -> Any:
            """Sole / palm centres ``[4, 3]``, forward axes ``[4, 3]`` and the pelvis point ``[3]``, flat."""
            te = tfs[eff_j]
            cen = te[:, :3, 3] + jnp.einsum("eab,eb->ea", te[:, :3, :3], jnp.mean(fr["eff_corners"], axis=1))
            fwd = jnp.einsum("eab,eb->ea", te[:, :3, :3], fr["eff_forward"])
            pel = tfs[kp0, :3, 3] + tfs[kp0, :3, :3] @ off0
            return jnp.concatenate([cen.reshape(-1), fwd.reshape(-1), pel])

        def frame(q: Any, qp: Any, fr: Any) -> Any:
            fr = {**fr, "q_prev": qp, "vel_w": 0.0, "acc_w": 0.0, "prox_w": 0.0}
            lat = (fr["heading"], fr["on"])  # in the contact the anchor's heading, held (no latch here)
            tfs = robot.joint_to_world_transforms(q)
            if not linear:
                return {
                    "f": costs.objective(robot, st, w, margin, q, fr, lat, tfs=tfs),
                    "track": tracked_from_tfs(tfs, fr),
                    "tfs": tfs,
                    "v": costs.motion_step(q, qp, st.nq_fb),
                }
            jv, jw = robot._joint_jacobians(tfs)
            f_obj, h_obj, g_obj = costs.residuals_and_gn(robot, st, w, margin, q, fr, lat, tfs=tfs, jvw=(jv, jw))
            trk, j_trk = costs.tracked_and_jac(tfs, jv, jw, st, fr)
            v, a_rot, b_rot = costs.motion_step_jac_rot(q, qp, st.nq_fb)
            return {
                "f": f_obj,
                "h": h_obj,
                "g": g_obj,
                "track": trk,
                "j_track": j_trk,
                "tfs": tfs,
                "v": v,
                "a_rot": a_rot,
                "b_rot": b_rot,
            }

        return jax.jit(jax.vmap(frame))

    def _kernel(self, linear: bool) -> Any:
        if (hit := self._kernels.lookup(linear)) is not None:
            return hit
        self._kernels.make_room()
        self._kernels[linear] = self._build(linear)
        return self._kernels[linear]

    def _run_frames(
        self, linear: bool, q: np.ndarray, qp: np.ndarray, fr: dict[str, np.ndarray], cush: np.ndarray, tbl: Any,
        rho: float, *, fr_chunks: list[tuple[np.ndarray, int, dict[str, Any]]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:  # fmt: skip
        """The fused per-frame objective + motion kernel over ``q [n, nq]`` in chunks, plus sparse exact hard rows."""
        import jax.numpy as jnp

        kf = self._kernel(linear)
        n = len(q)
        b = int(self.spec.chunk)
        outs: list[dict[str, np.ndarray]] = []
        if fr_chunks is None:
            fr_chunks = []
            for s in range(0, n, b):
                idx = np.arange(s, min(s + b, n))
                pad = np.concatenate([idx, np.full(b - len(idx), idx[-1])]) if len(idx) < b else idx
                fr_chunks.append((pad, len(idx), {k: jnp.asarray(fr[k][pad]) for k in _FRAME_KEYS}))
        for pad, klen, frs in fr_chunks:
            o = kf(jnp.asarray(q[pad]), jnp.asarray(qp[pad]), frs)
            outs.append({k: np.asarray(v)[:klen] for k, v in o.items()})
        cat = lambda xs: {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}  # noqa: E731
        out = cat(outs)
        mot = {"v": out.pop("v")}
        if linear:
            mot["a_rot"] = out.pop("a_rot")
            mot["b_rot"] = out.pop("b_rot")
        hard = self._sparse.evaluate(q, qp, out["tfs"], fr, cush, tbl, rho, linear)
        out.update(hard)
        return out, mot

    # ------------------------------------------------------------------ the merit and its linearisation
    def _terms(
        self,
        q: np.ndarray,
        win: dict[str, Any],
        rho: float,
        lam: dict[str, np.ndarray],
        linear: bool,
        *,
        reuse: tuple[dict[str, np.ndarray], dict[str, np.ndarray], float] | None = None,
    ) -> dict[str, Any]:
        """The merit of the window's trajectory ``q [n, nq]`` and, when ``linear``, its Gauss-Newton blocks
        ``hb [4, n, nv, nv]`` (:func:`_band_add`) and gradient ``g [n, nv]``. The window's first ``win["fixed"]``
        frames are held (their steps are 0): they carry the motion rows across the seam with the previous window."""
        sp, nv = self.spec, self.nv
        n = len(q)
        qp = np.concatenate([q[:1], q[:-1]])
        if reuse is not None and reuse[2] > 0.0:
            out_old, mot, rho_old = reuse
            scale_rho = float(rho) / float(rho_old)
            out = {
                **out_old,
                "f_pen": out_old["f_pen"] * scale_rho,
            }
            if linear:
                for k_r in ("h_tt", "h_pp", "h_tp", "g_t", "g_p"):
                    out[k_r] = out_old[k_r] * scale_rho
        else:
            out, mot = self._run_frames(
                linear, q, qp, win["fr"], win["cush"], win["hm"], rho, fr_chunks=win.get("fr_chunks")
            )
        hb = np.zeros((4, n, nv, nv)) if linear else None
        g = np.zeros((n, nv)) if linear else None
        parts: dict[str, float] = {"frames": float(np.sum(out["f"])), "terrain": float(np.sum(out["f_pen"]))}
        if linear:
            hb[0] += out["h"] + out["h_tt"]
            g += out["g"] + out["g_t"]
            # the rows of the poses between frames t - 1 and t move with frame t - 1's step too
            hb[0, :-1] += out["h_pp"][1:]
            hb[1, 1:] += out["h_tp"][1:]
            g[:-1] += out["g_p"][1:]
        # ---- motion: acceleration, jerk and the capped excess of the tangent steps v[t] (from t - 1 to t, t >= 1)
        from emr.tasks.parkour.costs import ROOT_SCALE

        v, a_rot, b_rot = mot["v"], mot.get("a_rot"), mot.get("b_rot")
        # the root's steps against the plan's own (where the plan holds both steps), the joints' against zero
        ref, held = win["v_ref"], win["v_held"]
        parts["acc"] = parts["cap"] = parts["jerk"] = 0.0
        if n >= 3:  # a_t = v_t - v_{t-1}, t = 2 .. n - 1: frames t, t - 1, t - 2
            acc = v[2:] - v[1:-1] - np.where((held[2:] & held[1:-1])[:, None], ref[2:] - ref[1:-1], 0.0)
            wk = np.broadcast_to(sp.acc * self.dof_scale, acc.shape)
            excess = np.abs(acc) - self.acc_cap
            on = excess > 0
            parts["acc"] = float(0.5 * np.sum(wk * acc * acc))
            parts["cap"] = float(0.5 * sp.cap * np.sum(np.where(on, excess, 0.0) ** 2))
            if linear and hb is not None and g is not None and a_rot is not None and b_rot is not None:
                w_tot = wk + sp.cap * on
                r_eff = (wk * acc + sp.cap * np.where(on, excess * np.sign(acc), 0.0)) / w_tot
                _motion_band_add(
                    hb, g, [1.0, -2.0, 1.0], [a_rot[2:], b_rot[2:] - a_rot[1:-1], -b_rot[1:-1]],
                    [2, 1, 0], w_tot, r_eff, ROOT_SCALE,
                )
        if n >= 4:  # j_t = v_{t+1} - 2 v_t + v_{t-1}, t = 2 .. n - 2: frames t + 1 .. t - 2
            j_ok = (held[3:] & held[2:-1] & held[1:-2])[:, None]
            jerk = v[3:] - 2.0 * v[2:-1] + v[1:-2] - np.where(j_ok, ref[3:] - 2.0 * ref[2:-1] + ref[1:-2], 0.0)
            wk = np.broadcast_to(sp.jerk * self.dof_scale, jerk.shape)
            parts["jerk"] = float(0.5 * np.sum(wk * jerk * jerk))
            if linear and hb is not None and g is not None and a_rot is not None and b_rot is not None:
                _motion_band_add(
                    hb,
                    g,
                    [1.0, -3.0, 3.0, -1.0],
                    [a_rot[3:], b_rot[3:] - 2.0 * a_rot[2:-1], -2.0 * b_rot[2:-1] + a_rot[1:-2], b_rot[1:-2]],
                    [3, 2, 1, 0],
                    np.array(wk),
                    jerk,
                    ROOT_SCALE,
                )
        # ---- zero slip of planted contacts between frames t and t + 1: centre and heading along the patch
        trk = out["track"]
        pel = trk[:, 24:27]
        slip = win["slip"]  # [n - 1, 4]
        parts["slip"] = 0.0
        if n > 1 and slip.any():
            nrm = win["fr"]["normal"][:-1]  # [n - 1, 4, 3]
            proj = np.eye(3)[None, None] - nrm[..., :, None] * nrm[..., None, :]
            hand = np.array([1.0, 1.0, 0.0, 0.0])  # the feet's weight, the hands' scaled by hand_slip
            for sl, w_s in ((slice(0, 12), sp.slip_pos), (slice(12, 24), sp.slip_yaw)):
                x = trk[:, sl].reshape(n, 4, 3)
                r = np.einsum("teab,teb->tea", proj, x[1:] - x[:-1]).reshape(n - 1, 12)
                w_e = w_s * (hand + (1.0 - hand) * float(sp.hand_slip))
                ww = np.repeat(w_e * slip, 3, axis=1)  # [n - 1, 12]: per effector its three rows
                parts["slip"] += float(0.5 * np.sum(ww * r * r))
                if linear:
                    jx = out["j_track"][:, sl].reshape(n, 4, 3, nv)
                    j1 = np.einsum("teab,tebv->teav", proj, jx[1:]).reshape(n - 1, 12, nv)
                    j0 = -np.einsum("teab,tebv->teav", proj, jx[:-1]).reshape(n - 1, 12, nv)
                    _band_add(hb, g, [j1, j0], [1, 0], ww, r)
        # ---- augmented Lagrangian rows of fixed identity: joint limits, joint speed, the root's pace
        alm = self._alm_rows(q, pel, out.get("j_track"), win, linear)
        parts["alm"] = 0.0
        new_lam: dict[str, np.ndarray] = {}
        for key, (c, rows) in alm.items():
            lam_k = lam.get(key)
            lam_k = np.zeros_like(c) if lam_k is None or lam_k.shape != c.shape else lam_k
            mu = np.maximum(lam_k - rho * (c - win["alm_cushion"][key]), 0.0)
            parts["alm"] += float(np.sum((mu * mu - lam_k * lam_k) / (2.0 * rho)))
            new_lam[key] = np.minimum(mu, sp.lam_max)
            if linear:
                self._alm_add(hb, g, mu, rho, rows)
        res: dict[str, Any] = {
            "merit": float(sum(parts.values())),
            "parts": parts,
            "lam_next": new_lam,
            "c_min": out["c_min"],
            "c_sub_min": out["c_sub_min"],
            "_raw": (out, mot, float(rho)) if linear else None,
        }
        if linear and hb is not None and g is not None:
            fixed = int(win["fixed"])
            if fixed:
                # the held frames: no step (their rows and columns out of the system, a unit diagonal, no gradient)
                for d in range(4):
                    hb[d, :fixed] = 0.0
                    hb[d, d : fixed + d] = 0.0
                hb[0, :fixed] = np.eye(nv)
                g[:fixed] = 0.0
            res["hb"], res["g"] = hb, g
        return res

    def _alm_rows(
        self, q: np.ndarray, pel: np.ndarray, j_track: np.ndarray | None, win: dict[str, Any], linear: bool
    ) -> dict[str, tuple[np.ndarray, Any]]:
        """The ALM rows ``c >= 0`` of fixed identity: ``{name: (c [m], parts)}``, ``parts`` (when ``linear``) the
        pieces of each row's Jacobian: ``("dof", frames [m], dofs [m], coefficient)`` or ``("dense", frames [m],
        rows [m, nv])``. Joint limits per frame, joint speed and the root's pace between frames ``t - 1`` and ``t``."""
        n = len(q)
        qa = q[:, 7:]
        nu = qa.shape[1]
        out: dict[str, tuple[np.ndarray, Any]] = {}
        t_idx = np.repeat(np.arange(n), nu)
        dof = np.tile(np.arange(nu), n) + 6
        out["lo"] = ((qa - self.q_lo).reshape(-1), [("dof", t_idx, dof, 1.0)] if linear else None)
        out["hi"] = ((self.q_hi - qa).reshape(-1), [("dof", t_idx, dof, -1.0)] if linear else None)
        if n > 1:
            dq = np.diff(qa, axis=0)
            lim = self.v_max / self.fps
            t_v = np.repeat(np.arange(1, n), nu)
            d_v = np.tile(np.arange(nu), n - 1) + 6
            up = [("dof", t_v, d_v, -1.0), ("dof", t_v - 1, d_v, 1.0)] if linear else None
            dn = [("dof", t_v, d_v, 1.0), ("dof", t_v - 1, d_v, -1.0)] if linear else None
            out["v_up"] = ((lim - dq).reshape(-1), up)
            out["v_dn"] = ((lim + dq).reshape(-1), dn)
            ts = np.arange(1, n)
            d = pel[1:] - pel[:-1] - win["step_ref"][1:]
            nd = np.linalg.norm(d, axis=-1)
            rows = None
            if linear and j_track is not None:
                u = d / np.maximum(nd, 1e-9)[:, None]
                jp = j_track[:, 24:27]  # [n, 3, nv]
                rows = [
                    ("dense", ts, -np.einsum("ka,kav->kv", u, jp[1:])),
                    ("dense", ts - 1, np.einsum("ka,kav->kv", u, jp[:-1])),
                ]
            out["pace"] = (win["step_cap"][1:] - nd, rows)
        return out

    def _alm_add(self, hb: np.ndarray, g: np.ndarray, mu: np.ndarray, rho: float, rows: Any) -> None:
        """Add the Gauss-Newton terms of ALM rows with the forces ``mu [m]`` (0: inactive): gradient ``-mu J``,
        Hessian ``rho J'J`` over the active rows, ``J`` the sum of the row's parts (:meth:`_alm_rows`)."""
        idx = np.flatnonzero(mu > 0)
        if not len(idx):
            return
        m = mu[idx]
        # Fast O(len(idx)) scalar diagonal path when every part is a single-DOF entry (lo, hi, v_up, v_dn)
        if all(part[0] == "dof" for part in rows):
            dofs_parts = [(part[1][idx], part[2][idx], float(part[3])) for part in rows]
            for fi, di, ci in dofs_parts:
                ok_i = fi >= 0
                np.add.at(g, (fi[ok_i], di[ok_i]), -(m[ok_i] * ci))
                for fj, dj, cj in dofs_parts:
                    ok = ok_i & (fj >= 0) & (fi >= fj)
                    if ok.any():
                        np.add.at(hb, (fi[ok] - fj[ok], fi[ok], di[ok], dj[ok]), rho * ci * cj)
            return
        nv = self.nv
        dense = []
        for part in rows:
            if part[0] == "dof":
                _, fr_i, dof_i, coef = part
                r = np.zeros((len(idx), nv))
                r[np.arange(len(idx)), dof_i[idx]] = coef
                dense.append((fr_i[idx], r))
            else:
                dense.append((part[1][idx], part[2][idx]))
        for fi, ri in dense:
            ok_i = fi >= 0
            np.add.at(g, fi[ok_i], -(m[ok_i, None] * ri[ok_i]))
            for fj, rj in dense:
                ok = ok_i & (fj >= 0) & (fi >= fj)
                if not ok.any():
                    continue
                np.add.at(hb, (fi[ok] - fj[ok], fi[ok]), rho * np.einsum("ka,kb->kab", ri[ok], rj[ok]))

    # ------------------------------------------------------------------ the solve
    def _solve_window(
        self, q0: np.ndarray, win: dict[str, Any], schedule: list[tuple[float, int]], lam: dict[str, np.ndarray],
        log: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:  # fmt: skip
        """Damped Gauss-Newton on the window's merit for each ``(rho, steps)`` of the schedule; the multipliers are
        updated after each stage."""
        sp, nv = self.spec, self.nv
        q = q0.copy()
        damping = float(self.engine.config.weights.damping)
        reuse_raw: tuple[dict[str, np.ndarray], dict[str, np.ndarray], float] | None = None
        for st_idx, (rho, steps) in enumerate(schedule):
            lm = float(sp.lm)
            cur = self._terms(q, win, rho, lam, linear=True, reuse=reuse_raw)
            last_stage = st_idx == len(schedule) - 1
            n_steps = int(steps)
            for it_idx in range(n_steps):
                hb, g = cur["hb"], cur["g"]
                diag = np.einsum("tii->ti", hb[0]).copy()
                accepted = False
                need_next_lin = not (last_stage and it_idx == n_steps - 1)
                for attempt in range(8):
                    hd = hb.copy()
                    idx = np.arange(nv)
                    hd[0][:, idx, idx] += lm * np.maximum(diag, 1e-6) + damping + 1e-9
                    step = block_banded_solve(hd, -g)
                    if not np.isfinite(step).all():
                        lm *= 10.0
                        continue
                    big = np.abs(step).max(axis=1)
                    step *= np.minimum(1.0, sp.step_max / np.maximum(big, 1e-12))[:, None]
                    q_try = retract(q, step, self.q_lo_true, self.q_hi_true)
                    # the first trial of a step is linearised at once (a step is accepted far more often than not,
                    # and the accepted trial's linearisation is the next step's); later trials only evaluated
                    trial = self._terms(q_try, win, rho, lam, linear=(attempt == 0 and need_next_lin))
                    if trial["merit"] < cur["merit"] - 1e-12 * abs(cur["merit"]):
                        gain = cur["merit"] - trial["merit"]
                        q = q_try
                        lm = max(lm / 3.0, 1e-7)
                        accepted = True
                        break
                    lm *= 6.0
                if not accepted:
                    break
                prev_merit = cur["merit"]
                cur = (
                    trial
                    if ("hb" in trial or not need_next_lin)
                    else self._terms(q, win, rho, lam, linear=True)
                )
                parts = {k: round(v, 4) for k, v in cur["parts"].items()}
                log.append({"rho": rho, "merit": cur["merit"], "lm": lm, **parts})
                if gain < 1e-5 * abs(prev_merit):
                    break
            lam = cur["lam_next"]
            reuse_raw = cur.get("_raw")
        return q, lam

    def optimize(self, prepared: dict[str, Any], q2: np.ndarray) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
        """Stage 3 of a solved clip: the optimised ``q``, its statistics and the timing (``compile_s``: the first
        call of the kernels on a terrain shape)."""
        from emr.geometry.terrain import pack_heightfield
        from emr.tasks.parkour.refine import _Swept, accel_rms

        sp = self.spec
        frames, terrain = prepared["frames"], prepared["terrain"]
        t_len = len(q2)
        heights, meta = pack_heightfield(terrain, window=self.engine.config.solver.sdf_window + 1)
        tbl = self._sparse.terrain_tables(terrain, heights, meta)
        fr_all = {k: np.asarray(frames[k]) for k in _FRAME_KEYS}
        slip_all = np.asarray(prepared["targets"]["slip_w"], dtype=np.float64)
        timing = {"compile_s": 0.0, "opt_s": 0.0, "polish_s": 0.0}
        shape_key = ("compiled", heights.shape)
        if shape_key not in self._kernels:  # compile on one chunk (compilation is not solve time)
            t0 = time.perf_counter()
            idx = np.minimum(np.arange(int(sp.chunk)), t_len - 1)
            sub = {k: v[idx] for k, v in fr_all.items()}
            sub["sub_on"] = np.ones(len(idx), dtype=bool)
            for lin in (True, False):
                self._run_frames(lin, q2[idx], q2[idx], sub, np.zeros(len(idx)), tbl, 1.0)
            # Pre-compile common SDF buckets so warm optimize has zero lazy compiles
            for b in self._sparse._BUCKETS_W1:
                self._sparse.eval_sdf_batch(np.zeros((b, 3), dtype=np.float64), tbl, 1, need_grad=False)
                self._sparse.eval_sdf_batch(np.zeros((b, 3), dtype=np.float64), tbl, 1, need_grad=True)
            w2 = self._sparse.sdf_window
            for b in self._sparse._BUCKETS_W2:
                self._sparse.eval_sdf_batch(np.zeros((b, 3), dtype=np.float64), tbl, w2, need_grad=False)
                self._sparse.eval_sdf_batch(np.zeros((b, 3), dtype=np.float64), tbl, w2, need_grad=True)
            self._kernels[shape_key] = True
            timing["compile_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        q = np.array(q2, dtype=np.float64, copy=True)
        q[:, 7:] = np.clip(q[:, 7:], self.q_lo_true, self.q_hi_true)
        cush = np.full(t_len, float(sp.cushion))
        windows = self._windows(t_len)
        log: list[dict[str, Any]] = []
        schedule = [(float(r), int(sp.inner)) for r in sp.rho]
        lams: list[dict[str, np.ndarray]] = []
        for s, e in windows:
            q, lam = self._run_window(q, s, e, fr_all, slip_all, cush, tbl, frames, schedule, {}, log)
            lams.append(lam)
        timing["opt_s"] = time.perf_counter() - t0
        # polish: frames whose dense meshes still enter the terrain (at the frame or between it and a neighbour) get
        # that much more margin, and the whole window runs again at the last penalty
        t0 = time.perf_counter()
        depth = _Swept(self.engine, terrain, q, 4).depth()
        polished = 0
        for _ in range(int(sp.polish_rounds)):
            bad = depth > sp.polish_tol
            if not bad.any():
                break
            polished += int(bad.sum())
            extra = np.where(bad, depth + 0.5 * sp.polish_tol, 0.0)
            extra = np.maximum(extra, 0.5 * np.maximum(np.r_[extra[1:], 0.0], np.r_[0.0, extra[:-1]]))
            cush = cush + extra
            for k, (s, e) in enumerate(windows):
                if bad[s:e].any():
                    sched = [(float(sp.rho[-1]), int(sp.polish_iters))]
                    q, lams[k] = self._run_window(q, s, e, fr_all, slip_all, cush, tbl, frames, sched, lams[k], log)
            depth = _Swept(self.engine, terrain, q, 4).depth()
        timing["polish_s"] = time.perf_counter() - t0
        q[:, 7:] = np.clip(q[:, 7:], self.q_lo_true, self.q_hi_true)
        base = _Swept(self.engine, terrain, q2, 4).depth()
        info = {
            "enabled": True,
            "method": "traj_opt",
            "windows": [[int(s), int(e)] for s, e in windows],
            "steps": len(log),
            "accel_rms_before": accel_rms(q2, self.fps),
            "accel_rms_after": accel_rms(q, self.fps),
            "reverted_frames": 0,
            "stage2_frames": 0,
            "alpha_mean": 1.0,
            "polished_frames": polished,
            "swept_envelope_max_mm_before": float(base.max() * 1e3),
            "swept_envelope_max_mm_after": float(depth.max() * 1e3),
            "merit_log": log[-3:],
            **timing,
        }
        return q, info, {"compile_s": timing["compile_s"]}

    def _run_window(
        self, q: np.ndarray, s: int, e: int, fr_all: dict[str, np.ndarray], slip_all: np.ndarray, cush: np.ndarray,
        hm: Any, frames: dict[str, np.ndarray], schedule: list[tuple[float, int]], lam: dict[str, np.ndarray],
        log: list[dict[str, Any]],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:  # fmt: skip
        """Solve the frames ``[s, e)`` of ``q`` (the three frames before ``s`` held as they are); returns the whole
        trajectory with the window's frames replaced and the window's multipliers."""
        s0 = max(s - 3, 0)
        fr = {k: v[s0:e] for k, v in fr_all.items()}
        fr["sub_on"] = np.ones(e - s0, dtype=bool)
        fr["sub_on"][0] = False  # (its previous frame is outside the window: the frame is held, or the first)
        import jax.numpy as jnp

        b = int(self.spec.chunk)
        n_w = e - s0
        fr_chunks = []
        for st_c in range(0, n_w, b):
            idx = np.arange(st_c, min(st_c + b, n_w))
            pad = np.concatenate([idx, np.full(b - len(idx), idx[-1])]) if len(idx) < b else idx
            fr_chunks.append((pad, len(idx), {k: jnp.asarray(fr[k][pad]) for k in _FRAME_KEYS}))
        win = {
            "fr": fr,
            "fr_chunks": fr_chunks,
            "fixed": s - s0,
            "slip": slip_all[s0 : e - 1],
            "cush": cush[s0:e],
            "hm": hm,
            "step_ref": np.asarray(frames["step_ref"])[s0:e],
            "step_cap": np.asarray(frames["step_cap"])[s0:e],
            **dict(zip(("v_ref", "v_held"), self._reference_steps(frames, s0, e), strict=True)),
            "alm_cushion": {"lo": 0.0, "hi": 0.0, "v_up": 0.0, "v_dn": 0.0, "pace": 0.001},
        }
        q_w, lam = self._solve_window(q[s0:e], win, schedule, lam, log)
        out = q.copy()
        out[s:e] = q_w[s - s0 :]
        return out, lam

    def _windows(self, t_len: int) -> list[tuple[int, int]]:
        """The windows ``[s, e)``: the whole clip, or ``window_size`` frames overlapping by ``overlap``."""
        sp = self.spec
        size, lap = max(int(sp.window_size), 16), max(int(sp.overlap), 4)
        if t_len <= size + lap // 2:
            return [(0, t_len)]
        out, s = [], 0
        while True:
            e = min(s + size, t_len)
            if t_len - e <= lap // 2:
                e = t_len
            out.append((s, e))
            if e >= t_len:
                return out
            s = e - lap


def optimize(
    engine: Any, prepared: dict[str, Any], q2: np.ndarray
) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    """Stage 3 (V6) of a clip solved by stage 2 (``q2``): the engine's :class:`TrajectoryOptimizer` (kept on the
    engine, so its kernels compile once per terrain shape)."""
    opt = getattr(engine, "_traj_opt", None)
    if opt is None or opt.spec is not engine.config.traj_opt:
        opt = engine._traj_opt = TrajectoryOptimizer(engine)
    return opt.optimize(prepared, q2)


__all__ = ["TrajectoryOptimizer", "banded_from_blocks", "block_banded_solve", "optimize", "retract", "smootherstep"]
