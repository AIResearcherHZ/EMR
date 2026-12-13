"""Single-stage direct global trajectory optimisation for parkour retargeting (CPU JAX).

Replaces the two-stage (per-frame ElastiQP SQP + ``jacfwd`` trajectory optimisation + MuJoCo dense-mesh polish)
pipeline with a single fused global augmented-Lagrangian Gauss-Newton (ALM-BGN) solver:

1. **Sequential warm-started collision-aware initialisation** (no per-frame SQP / ElastiQP): scans frames ``0..T-1``
   carrying the previous joint posture ``qa_prev`` with per-DOF velocity-limited steps and light collision avoidance,
   keeping every limb in one continuous IK branch (no wrist/shoulder flips or straight-knee box traps).
2. **100% analytical Jacobians** (zero ``jax.jacfwd``): reuses ``robot._joint_jacobians(tfs)`` with closed-form
   :math:`SO(3)` inverse right-Jacobians and mixed-precision BLAS ``sgemm`` Hessian contractions (exact ``float64``
   objectives and gradients for monotone line search).
3. **Zero-gap surface coverage + float32 planar-exact terrain SDF**: builds complete effector surface coverage (hull
   corners + sole/palm contact grids + farthest-point surface fill) and evaluates a single fused ``float32``
   :func:`~emr.geometry.terrain.hybrid_terrain_sdf` call (exact 8-triangle 2x2 narrow phase on up to 96 non-planar
   points, 0.2-micron accuracy), paired with sphere-culled edge checks and 8-link swept midpoint checks.
4. **Chunked per-frame kernels + whole-window XLA assembly + Jacobi-preconditioned block-banded Cholesky**: the
   per-frame scans run on fixed chunks of :data:`~._direct_kernels.CHUNK` frames (compiled once per optimizer, so a
   new clip length compiles only the cheap whole-window parts); the global acceleration/jerk/slip/ALM assembly,
   Jacobi diagonal scaling and bandwidth-3 ``float32`` Cholesky (``~5e-6`` relative step accuracy) run entirely
   inside compiled XLA kernels without host round-trips.

The kernels live in :mod:`._direct_frame` (per-frame terms), :mod:`._direct_init` (initialisation),
:mod:`._direct_kernels` (chunk and window kernels) and :mod:`._direct_statics` (robot arrays); this module holds
the solve: staging, the continuation schedule, the local spike repair and the swept polish.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from emr.geometry import so3
from emr.solvers.jax_setup import CompiledCache
from emr.tasks.parkour._direct_statics import FastStatics, build_fast_statics
from emr.tasks.parkour.config import TrajOptSpec

# Frame keys read from prepared["frames"] by the per-frame analytical kernel.
_FAST_FRAME_KEYS = (
    "A",
    "C",
    "K",
    "pelvis_rot",
    "torso_rot",
    "bone_dir",
    "bone_w",
    "root",
    "root_w",
    "on",
    "act",
    "point",
    "normal",
    "heading",
    "mask",
    "scale",
    "edge",
    "edge_valid",
    "swing_floor",
    "swing_w",
    "eff_corners",
    "eff_center",
    "eff_normal",
    "eff_forward",
    "flat",
    "env_n",
    "env_t",
    "env_f",
    "env_y",
    "sole_normal",
    "corner_height",
    "trunk_w",
    "post_w",
)


def _terrain_bucket(shape: tuple[int, int]) -> tuple[int, int]:
    """The padded terrain table shape: one bucket (160 x 448, 0.3 MB a float32 table) holds every PARC course, so
    the per-frame kernels compile once; larger terrains round up to multiples of 128 cells."""
    nx, ny = shape
    bx = 160 if nx <= 160 else (-(-nx // 128) * 128)
    by = 448 if ny <= 448 else (-(-ny // 128) * 128)
    return (bx, by)


def _length_bucket(t_len: int) -> int:
    """Window length buckets (multiples of the chunk): each new one compiles only the whole-window kernels; padded
    frames are skipped by the per-frame scans and the Cholesky, so a bucket costs little beyond its frames."""
    for b in (256, 320, 384, 448, 512, 640, 768, 896, 1024):
        if t_len <= b:
            return b
    return -(-t_len // 64) * 64


def retract_fast(
    q: np.ndarray, d: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None
) -> np.ndarray:
    """Fast manifold retraction ``q (+) d`` matching ``frax.robot.integrate``."""
    out = np.empty_like(q)
    out[:, :3] = q[:, :3] + d[:, :3]
    quat = so3.quat_mul(q[:, 3:7], so3.quat_exp(d[:, 3:6]))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    out[:, 3:7] = np.where(quat[:, :1] < 0.0, -quat, quat)
    qa = q[:, 7:] + d[:, 6:]
    out[:, 7:] = np.clip(qa, lo, hi) if lo is not None else qa
    return out


def _joint_accel(q: np.ndarray, fps: float) -> np.ndarray:
    """The largest joint acceleration (rad/s^2) of each interior frame ``1..T-2`` of ``q [T, nq]``: ``[T - 2]``."""
    return np.max(np.abs(np.diff(q[:, 7:], n=2, axis=0)) * fps**2, axis=1)


def _spike_spans(ddq: np.ndarray, threshold: float, first: int, n: int) -> list[tuple[int, int]]:
    """The spans ``[a, b)`` the spike repair re-initialises for the joint accelerations ``ddq`` (:func:`_joint_accel`
    of ``n`` frames): the entries above ``threshold``, grouped when less than 50 frames apart, each group widened 45
    frames back (from ``first``, the window's first free frame) and 15 on."""
    bad = np.flatnonzero(ddq > threshold)
    if not bad.size:
        return []
    groups = np.split(bad, np.flatnonzero(np.diff(bad) > 50) + 1)
    return [(max(int(first), int(g[0]) - 45), min(int(n), int(g[-1]) + 15)) for g in groups]


def _repair_accepted(
    ddq_old: np.ndarray, ddq_new: np.ndarray, spans: list[tuple[int, int]], root_old: np.ndarray, root_new: np.ndarray
) -> bool:
    """Whether a spike repair is kept: its worst joint acceleration over the repaired spans falls below 80 % of the
    old one, and the root keeps to its planned path (distances ``root_*`` per frame, m): the 95th percentile at most
    3 cm further off (or within 15.5 cm), at most 0.6 % more frames beyond 25 cm."""
    mask = np.zeros(len(ddq_old), dtype=bool)
    for a, b in spans:
        mask[a:b] = True
    idx = np.flatnonzero(mask)
    return bool(
        idx.size > 0
        and float(ddq_new[idx].max()) < 0.80 * float(ddq_old[idx].max())
        and float(np.percentile(root_new, 95)) <= max(float(np.percentile(root_old, 95)) + 0.030, 0.155)
        and float(np.mean(root_new > 0.25)) <= float(np.mean(root_old > 0.25)) + 0.006
    )


_POLISH_TB = 128  # the local polish's window length


def _polish_spans(
    mask: np.ndarray, first: int, n: int, span: int, cap: int = _POLISH_TB
) -> list[tuple[int, int, int, int]] | None:
    """The local polish windows ``(a, b, f0, f1)`` for the frames ``mask [n]`` to polish: each group of them (less
    than ``2 * span + 6`` frames apart) frees frames ``[f0, f1)`` (``span`` either side, none before ``first``, the
    window's first free frame) inside ``[a, b)``, which adds up to 3 fixed frames either side, so every motion row
    of a free frame sees the same frames as in the whole window. None (polish the whole window) when ``span`` is 0,
    a window would exceed ``cap`` frames, or the local windows would cover more than half of the ``n`` frames."""
    idx = np.flatnonzero(mask)
    if span <= 0 or not idx.size:
        return None
    out = []
    for g in np.split(idx, np.flatnonzero(np.diff(idx) > 2 * span + 6) + 1):
        f0, f1 = max(int(g[0]) - span, int(first)), min(int(g[-1]) + span + 1, int(n))
        if f1 <= f0:
            continue
        a, b = max(f0 - 3, 0), min(f1 + 3, int(n))
        if b - a > cap:
            return None
        out.append((a, b, f0, f1))
    if not out or 2 * sum(b - a for a, b, _, _ in out) > n:
        return None
    return out


def _pad_rows(a: np.ndarray, tb: int) -> np.ndarray:
    """``a`` padded to ``tb`` rows by repeating its last row (a no-op when it already has ``tb``)."""
    n = len(a)
    return a if n == tb else np.concatenate([a, np.repeat(a[-1:], tb - n, axis=0)], axis=0)


class _Window:
    """A staged window: its device data and the chunked kernel calls of one Gauss-Newton evaluation.

    ``qs`` (a trajectory state) is ``(q [tb, nq], q chunks, previous-frame chunks)`` as the window kernels' ``split``,
    ``step`` and ``retract`` return it."""

    def __init__(
        self, ck: dict[str, Any], wk: dict[str, Any], frs_c: list[dict[str, Any]], valid: np.ndarray, terr: Any
    ) -> None:
        from emr.tasks.parkour._direct_kernels import CHUNK

        self.ck, self.wk, self.frs_c, self.terr = ck, wk, frs_c, terr
        self.tb, self.chunk = len(valid), CHUNK
        self.valid_c = self.chunks(valid)
        self.wstat: Any = None
        self.stop = np.asarray(valid, dtype=bool)  # the frames whose clearance ends the polish early

    def chunks(self, a: np.ndarray) -> tuple[Any, ...]:
        """A ``[tb, ...]`` host array as the per-chunk device arrays the chunk kernels take."""
        import jax

        c = self.chunk
        return tuple(jax.device_put(np.ascontiguousarray(a[k : k + c])) for k in range(0, self.tb, c))

    def state(self, q: Any) -> tuple[Any, Any, Any]:
        q_j = q if not isinstance(q, np.ndarray) else self._put(q)
        q_c, qp_c = self.wk["split"](q_j)
        return q_j, q_c, qp_c

    @staticmethod
    def _put(q: np.ndarray) -> Any:
        import jax

        return jax.device_put(np.ascontiguousarray(q))

    def _frames(self, name: str, qs: Any, masks: tuple[Any, Any, Any], rho: Any, ht: Any) -> tuple[Any, ...]:
        fk = self.ck[name]
        _, q_c, qp_c = qs
        son_c, s4_c, cush_c = masks
        return tuple(
            fk(q_c[k], qp_c[k], self.frs_c[k], son_c[k], s4_c[k], cush_c[k], self.valid_c[k], self.terr, rho, ht)
            for k in range(len(q_c))
        )

    def lin(self, qs: Any, masks: Any, rho: Any, sl: Any, ht: Any, lam: Any, use_sub: bool) -> Any:
        outs = self._frames("lin" if use_sub else "lin_nosub", qs, masks, rho, ht)
        return self.wk["glob_lin" if use_sub else "glob_lin_nosub"](qs[0], outs, self.wstat, rho, sl, lam)

    def eval(self, qs: Any, masks: Any, rho: Any, sl: Any, ht: Any, lam: Any) -> Any:
        # without the swept substeps the masks are all off, which reads exactly as the no-substep merit
        outs = self._frames("eval", qs, masks, rho, ht)
        return self.wk["glob_eval"](qs[0], outs, self.wstat, rho, sl, lam)

    def check_q(self, qs: Any) -> np.ndarray:
        fk = self.ck["check_q"]
        _, q_c, qp_c = qs
        outs = [fk(q_c[k], qp_c[k], self.frs_c[k], self.valid_c[k], self.terr) for k in range(len(q_c))]
        return np.concatenate([np.asarray(o) for o in outs])


class DirectParkourOptimizer:
    """Single-stage direct global trajectory optimizer for :class:`~.engine.ParkourRetargeter`."""

    def __init__(self, engine: Any, spec: TrajOptSpec | None = None, *, use_jerk: bool = True) -> None:
        self.engine = engine
        self.spec = spec if spec is not None else engine.config.traj_opt
        self.use_jerk = bool(use_jerk)
        self.bw = 4 if self.use_jerk else 3
        self.model = engine.model
        self.robot = engine.model.robot
        self.st = build_fast_statics(engine.model, engine.geom, engine.config, engine.dims)
        self.nv = int(self.robot.nv)
        self.nq = int(self.robot.nq)
        self.nu = self.nq - int(self.st.nq_fb)
        self.fps = float(engine.config.fps)
        self._ctx: Any = None
        # Compiled kernels, least recently used dropped first (under the process-wide memory-map budget): the
        # per-frame chunk kernels by terrain table shape, the whole-window kernels by window length.
        n_kept = max(2, int(self.spec.direct_max_compiled))  # a solve may need two lengths
        self._chunk_kernels = CompiledCache(2)
        self._win_kernels = CompiledCache(n_kept)

        sp = self.spec
        names = list(engine.model.joint_names)
        post = set(engine.config.posture_joints)
        scale = np.ones(self.nv, dtype=np.float64)
        scale[:6] = sp.acc_root
        for i, name in enumerate(names):
            if name in post:
                scale[6 + i] = sp.acc_distal
            elif "yaw" in name and ("hip" in name or "waist" in name):
                scale[6 + i] = sp.acc_yaw
        self.dof_scale = scale

        from emr.tasks.parkour.costs import ROOT_SCALE

        cap = np.full(self.nv, sp.acc_cap / self.fps**2, dtype=np.float64)
        cap[:3] = sp.acc_cap_root * ROOT_SCALE / self.fps**2
        cap[3:6] = sp.acc_cap_root_rot / self.fps**2
        self.acc_cap = cap
        self.q_lo = np.asarray(engine.solver.q_min, dtype=np.float64)
        self.q_hi = np.asarray(engine.solver.q_max, dtype=np.float64)
        self.v_max = np.asarray(engine.solver.v_max, dtype=np.float64)
        self.q_lo_true = np.asarray(engine.q_min, dtype=np.float64)
        self.q_hi_true = np.asarray(engine.q_max, dtype=np.float64)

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
        from scipy.spatial.transform import Rotation

        from emr.tasks.parkour.costs import ROOT_SCALE

        rot = np.asarray(frames["pelvis_rot"], dtype=np.float64)[s0:e]
        off = np.asarray(self.st.kp_off[0], dtype=np.float64)
        root = np.asarray(frames["root"], dtype=np.float64)[s0:e] - np.einsum("tab,b->ta", rot, off)
        ok = (np.asarray(frames["root_w"])[s0:e] > 0) & (np.asarray(frames["trunk_w"])[s0:e] > 0)
        ref = np.zeros((e - s0, self.nv), dtype=np.float64)
        held = np.zeros(e - s0, dtype=bool)
        if e - s0 > 1:
            ref[1:, :3] = ROOT_SCALE * np.diff(root, axis=0)
            ref[1:, 3:6] = Rotation.from_matrix(np.einsum("tba,tbc->tac", rot[:-1], rot[1:])).as_rotvec()
            held[1:] = ok[1:] & ok[:-1]
        if int(self.st.kp_joint[0]) != int(self.st.pelvis_joint):
            held[:] = False
        return ref, held

    # ------------------------------------------------------------------ compiled kernels
    def _frame_terms(self) -> Any:
        if self._ctx is None:
            from emr.tasks.parkour._direct_frame import build_context, make_frame_terms

            ctx = build_context(self)
            self._ctx = (ctx, make_frame_terms(ctx))
        return self._ctx

    def _get_chunk_kernels(self, t_shape: tuple[int, int]) -> dict[str, Any]:
        """The per-frame chunk kernels (and the initialisation kernels) for terrain tables of ``t_shape``."""
        if (kerns := self._chunk_kernels.lookup(t_shape)) is None:
            from emr.tasks.parkour._direct_init import make_init_kernels
            from emr.tasks.parkour._direct_kernels import make_chunk_kernels

            self._chunk_kernels.make_room()
            ctx, ft = self._frame_terms()
            kerns = make_chunk_kernels(ctx, ft)
            kerns["init"], kerns["make_rec_init"] = make_init_kernels(ctx, ft)
            self._chunk_kernels[t_shape] = kerns
        return kerns

    def _get_window_kernels(self, tb: int) -> dict[str, Any]:
        """The whole-window kernels for windows of ``tb`` frames."""
        if (kerns := self._win_kernels.lookup(tb)) is None:
            from emr.tasks.parkour._direct_kernels import make_window_kernels

            self._win_kernels.make_room()
            kerns = self._win_kernels[tb] = make_window_kernels(self._frame_terms()[0], tb)
        return kerns

    def _warm_up(
        self,
        t_shape: tuple[int, int],
        buckets: list[int],
        fr_all: dict[str, np.ndarray],
        terr_j: Any,
        q_ref: np.ndarray,
    ) -> float:
        """Compile (outside the solve timing) the chunk kernels for ``t_shape`` and the window kernels of
        ``buckets`` that are not compiled yet; returns the seconds spent."""
        import jax

        from emr.tasks.parkour._direct_kernels import CHUNK

        new_chunk = t_shape not in self._chunk_kernels
        need = [tb for tb in buckets if tb not in self._win_kernels]
        if not new_chunk and not need:
            return 0.0
        t_c = time.perf_counter()
        ck = self._get_chunk_kernels(t_shape)
        frs_d = self._pad_frame_dict({k: v[:1] for k, v in fr_all.items()}, 1, CHUNK)
        zeros_c = jax.device_put(np.zeros(CHUNK, dtype=bool))
        val_np = np.zeros(CHUNK, dtype=bool)
        val_np[: min(4, CHUNK)] = True
        val_c = jax.device_put(val_np)
        cush_c = jax.device_put(np.zeros(CHUNK, dtype=np.float64))
        f1_d = jax.device_put(np.float64(1.0))
        f0_d = jax.device_put(np.float64(0.0))
        q_c = jax.device_put(np.repeat(np.asarray(q_ref, dtype=np.float64)[None], CHUNK, axis=0))
        outs: dict[str, Any] = {}
        for name in ("lin", "lin_nosub", "eval"):
            outs[name] = jax.block_until_ready(
                ck[name](q_c, q_c, frs_d, zeros_c, zeros_c, cush_c, val_c, terr_j, f1_d, f0_d)
            )
        if new_chunk:
            jax.block_until_ready(ck["check_q"](q_c, q_c, frs_d, val_c, terr_j))
            carry = (
                jax.device_put(np.asarray(q_ref[:3], dtype=np.float64)),
                jax.device_put(np.asarray(q_ref[int(self.st.nq_fb) :], dtype=np.float64)),
            )
            dp_c = jax.device_put(np.zeros((CHUNK, 3), dtype=np.float64))
            jax.block_until_ready(ck["init"](carry, q_c, dp_c, frs_d, zeros_c, val_c, terr_j))
        for tb in need:
            wk = self._get_window_kernels(tb)
            n_c = tb // CHUNK
            q_d = jax.device_put(np.repeat(np.asarray(q_ref, dtype=np.float64)[None], tb, axis=0))
            val_t = np.zeros(tb, dtype=bool)
            val_t[: min(4, tb)] = True
            val_d = jax.device_put(val_t)
            wstat_d = (
                val_d,
                val_d,
                jax.device_put(np.zeros((tb - 1, 4), dtype=np.float64)),
                jax.device_put(np.repeat(fr_all["normal"][:1], tb, axis=0)),
                jax.device_put(np.zeros((tb, 3), dtype=np.float64)),
                jax.device_put(np.ones(tb, dtype=np.float64)),
                jax.device_put(np.zeros((tb, self.nv), dtype=np.float64)),
                jax.device_put(np.zeros(tb, dtype=bool)),
            )
            lam_d = self._zero_lam(tb)
            jax.block_until_ready(wk["split"](q_d))
            lin_out = jax.block_until_ready(wk["glob_lin"](q_d, (outs["lin"],) * n_c, wstat_d, f1_d, f1_d, lam_d))
            jax.block_until_ready(wk["glob_lin_nosub"](q_d, (outs["lin_nosub"],) * n_c, wstat_d, f1_d, f1_d, lam_d))
            jax.block_until_ready(wk["glob_eval"](q_d, (outs["eval"],) * n_c, wstat_d, f1_d, f1_d, lam_d))
            _, _, hb_d, g_d, _, _, _ = lin_out
            step_out = jax.block_until_ready(
                wk["step"](hb_d, g_d, q_d, jax.device_put(np.float64(0.01)), jax.device_put(np.float64(0.25)), val_d)
            )
            jax.block_until_ready(wk["retract"](q_d, step_out[2], jax.device_put(np.float64(0.5))))
        return time.perf_counter() - t_c

    # ------------------------------------------------------------------ staging & window solve
    def _pad_frame_dict(self, fr: dict[str, np.ndarray], n: int, tb: int) -> dict[str, Any]:
        import jax

        if tb == n:
            return {k: jax.device_put(np.ascontiguousarray(v)) for k, v in fr.items()}
        idx = np.concatenate([np.arange(n), np.full(tb - n, n - 1)])
        return {k: jax.device_put(np.ascontiguousarray(v[idx])) for k, v in fr.items()}

    def _chunk_frame_dicts(self, fr: dict[str, np.ndarray], n: int, tb: int) -> list[dict[str, Any]]:
        """The frames of a window (padded to ``tb`` with the last frame) as per-chunk device dicts."""
        import jax

        from emr.tasks.parkour._direct_kernels import CHUNK

        idx = np.concatenate([np.arange(n), np.full(tb - n, n - 1)]) if tb > n else np.arange(n)
        padded = {k: np.asarray(v)[idx] for k, v in fr.items()}
        return [
            {k: jax.device_put(np.ascontiguousarray(v[c0 : c0 + CHUNK])) for k, v in padded.items()}
            for c0 in range(0, tb, CHUNK)
        ]

    def _zero_lam(self, tb: int) -> tuple[Any, ...]:
        import jax

        return (
            jax.device_put(np.zeros((tb, self.nu), dtype=np.float64)),
            jax.device_put(np.zeros((tb, self.nu), dtype=np.float64)),
            jax.device_put(np.zeros((tb - 1, self.nu), dtype=np.float64)),
            jax.device_put(np.zeros((tb - 1, self.nu), dtype=np.float64)),
            jax.device_put(np.zeros((tb - 1,), dtype=np.float64)),
        )

    def _solve_window(
        self,
        win: _Window,
        qs0: Any,
        sub_mask: np.ndarray,
        sub4_mask: np.ndarray,
        cush: np.ndarray,
        schedule: list[tuple[float, int, bool, bool, float, float, float]],
        lam_j: Any,
        log: list[dict[str, Any]],
    ) -> tuple[Any, Any, Any, Any]:
        """Run global ALM-BGN on the chunked kernels of ``win`` over ``schedule`` of
        ``(rho, steps, use_sub, use_sub4, slip_scale, s_max, hand_tight)``; returns
        ``(qs, lam, c_mins, c_sub_mins)``."""
        import jax

        qs = qs0
        tb = win.tb
        zeros_b = np.zeros(tb, dtype=bool)
        cush_c = win.chunks(cush)
        lm = 0.01
        c_mins = c_sub_mins = None
        for s_idx, (rho, steps, use_sub, use_sub4, slip_sc, s_max, h_tight) in enumerate(schedule):
            if rho < 1e5:
                lm_min, lm = 1e-5, 5e-3
            elif rho < 1e6:
                lm_min, lm = 5e-4, 5e-3
            elif rho < 3e6:
                lm_min, lm = 6e-3, 1.5e-2
            elif rho < 6e6:
                lm_min, lm = 1.0e-2, 2.0e-2
            else:
                lm_min, lm = 1.2e-2, 3.0e-2
            s4_c = win.chunks(sub4_mask if use_sub4 else zeros_b)
            masks = (win.chunks(sub_mask if use_sub else zeros_b), s4_c, cush_c)
            rho_j = jax.device_put(np.float64(rho))
            sl_j = jax.device_put(np.float64(slip_sc))
            ht_j = jax.device_put(np.float64(h_tight))
            smax_j = jax.device_put(np.float64(s_max))
            cur_merit_j, cur_parts_j, hb_j, g_j, lam_next_j, c_mins, c_sub_mins = win.lin(
                qs, masks, rho_j, sl_j, ht_j, lam_j, use_sub
            )
            cur_merit = float(cur_merit_j)
            cur_ter = float(np.asarray(cur_parts_j)[1])
            rel_tol = 1.0e-1 if rho < 1e5 else (8e-2 if s_idx < len(schedule) - 1 else 6e-2)
            is_polish = (len(schedule) == 1) and (rho >= 3e6)
            if is_polish:
                rel_tol = 1e-3
            elif use_sub:
                # Narrow midpoint checks after full-scan initial lin to frames near active clearance (dilated +/-2):
                # frames with c_sub >= 0.3 mm (and c_min >= 0.3 mm) have zero violation & zero contribution at cush=0.
                act_s = (np.asarray(c_sub_mins) < 0.0003) | (np.asarray(c_mins) < 0.0003)
                for _ in range(2):
                    act_s = act_s | np.r_[act_s[1:], False] | np.r_[False, act_s[:-1]]
                act_s &= sub_mask
                masks = (win.chunks(act_s), s4_c, cush_c)
            prev_backtracked = False
            for step_i in range(int(steps)):
                accepted = False
                trial_has_lin = False
                ared = 0.0
                likely_continue = (step_i + 1 < int(steps)) and (
                    (step_i < 3)
                    if rho < 1e5
                    else (
                        (step_i == 0 and int(steps) >= 3) or cur_ter > 2200.0
                        if is_polish
                        else (step_i == 0 or (step_i == 1 and cur_ter > 5000.0))
                    )
                )
                max_att = 5 if is_polish else 3
                for attempt in range(max_att):
                    ok_fin_j, pred_j, step_j, q_try_j, (q_try_c, qp_try_c) = win.wk["step"](
                        hb_j, g_j, qs[0], jax.device_put(np.float64(lm)), smax_j, win.wstat[1]
                    )
                    if not bool(ok_fin_j):
                        lm = min(lm * 8.0, 10.0)
                        continue
                    qs_try = (q_try_j, q_try_c, qp_try_c)
                    pred = max(float(pred_j), 1e-12)
                    need_lin_next = (attempt == 0) and likely_continue and (not prev_backtracked)
                    if need_lin_next:
                        t_merit_j, t_parts_j, t_hb_j, t_g_j, t_lam_j, t_cm, t_csm = win.lin(
                            qs_try, masks, rho_j, sl_j, ht_j, lam_j, use_sub
                        )
                    else:
                        t_merit_j, t_parts_j, t_lam_j, t_cm, t_csm = win.eval(qs_try, masks, rho_j, sl_j, ht_j, lam_j)
                    t_merit = float(t_merit_j)
                    ared = cur_merit - t_merit
                    if ared > 1e-12 * abs(cur_merit):
                        ratio = ared / pred
                        qs = qs_try
                        cur_merit, cur_parts_j, lam_next_j, c_mins, c_sub_mins = (
                            t_merit,
                            t_parts_j,
                            t_lam_j,
                            t_cm,
                            t_csm,
                        )
                        if need_lin_next:
                            hb_j, g_j = t_hb_j, t_g_j
                            trial_has_lin = True
                        if ratio > 0.5:
                            lm = max(lm / 3.0, lm_min)
                        elif ratio < 0.2:
                            lm = min(lm * 3.0, 5.0)
                        prev_backtracked = attempt > 0
                        accepted = True
                        break
                    # Backtracking along same descent direction on attempt 0 only (higher attempts already damp via lm)
                    if attempt == 0:
                        q_bt_j, (q_bt_c, qp_bt_c) = win.wk["retract"](qs[0], step_j, jax.device_put(np.float64(0.5)))
                        qs_bt = (q_bt_j, q_bt_c, qp_bt_c)
                        bt_merit_j, bt_parts_j, bt_lam_j, bt_cm, bt_csm = win.eval(
                            qs_bt, masks, rho_j, sl_j, ht_j, lam_j
                        )
                        bt_merit = float(bt_merit_j)
                        ared = cur_merit - bt_merit
                        if ared > 1e-12 * abs(cur_merit):
                            qs = qs_bt
                            cur_merit, cur_parts_j, lam_next_j, c_mins, c_sub_mins = (
                                bt_merit,
                                bt_parts_j,
                                bt_lam_j,
                                bt_cm,
                                bt_csm,
                            )
                            lm = min(lm * 2.5, 5.0)
                            prev_backtracked = True
                            accepted = True
                            break
                    lm = min(lm * 6.0, 10.0)
                if not accepted:
                    break
                prev_merit = cur_merit + ared
                p_np = np.asarray(cur_parts_j)
                cur_ter = float(p_np[1])
                # Early-stop Polish when max violation < 1.0 mm; early-stop Stage 1/2 at step 2 unless terrain penalty
                # is still large (> 2500, e.g. heavy vaulting on PKO015) so normal clips take exactly 2 steps!
                if is_polish:
                    viol_now = float(
                        np.maximum(
                            -np.minimum(np.asarray(c_mins)[win.stop], np.asarray(c_sub_mins)[win.stop]), 0.0
                        ).max()
                    )
                    will_stop = viol_now < 0.0012
                elif rho < 1e5:
                    will_stop = ared < rel_tol * abs(prev_merit)
                else:
                    will_stop = (step_i + 1 >= 2) and (float(p_np[1]) < 2500.0 or ared < rel_tol * abs(prev_merit))
                if step_i + 1 < int(steps) and not will_stop and not trial_has_lin:
                    cur_merit_j, cur_parts_j, hb_j, g_j, lam_next_j, c_mins, c_sub_mins = win.lin(
                        qs, masks, rho_j, sl_j, ht_j, lam_j, use_sub
                    )
                    cur_merit = float(cur_merit_j)
                    p_np = np.asarray(cur_parts_j)
                log.append(
                    {
                        "rho": rho,
                        "merit": cur_merit,
                        "lm": lm,
                        "frames": float(p_np[0]),
                        "terrain": float(p_np[1]),
                        "acc": float(p_np[2]),
                        "cap": float(p_np[3]),
                        "jerk": float(p_np[4]),
                        "slip": float(p_np[5]),
                        "alm": float(p_np[6]),
                    }
                )
                if will_stop:
                    break
            lam_j = lam_next_j
        return qs, lam_j, c_mins, c_sub_mins

    def _solve_local(
        self,
        ck: dict[str, Any],
        terr_j: Any,
        fr_all: dict[str, np.ndarray],
        s_w: int,
        wst_np: tuple[np.ndarray, ...],
        q_np: np.ndarray,
        lam_np: list[np.ndarray],
        cm_np: np.ndarray,
        csm_np: np.ndarray,
        local: list[tuple[int, int, int, int]],
        masks: tuple[np.ndarray, np.ndarray, np.ndarray],
        schedule: list[tuple[float, int, bool, bool, float, float, float]],
        log: list[dict[str, Any]],
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, np.ndarray]:
        """Solve the local windows ``local`` (``(a, b, f0, f1)``, :func:`_polish_spans`) of a staged window (its
        frames from ``s_w``, its host rows ``wst_np``) one by one over ``schedule``: each frees frames ``[f0, f1)``
        of the trajectory ``q_np [tb, nq]`` between fixed ones, with the window's multipliers ``lam_np``, rows and
        ``masks`` (substeps, quarter substeps, cushions) cut to it, on the kernels of its own (short) length.
        Returns new ``(q, lam, c_min [n], c_sub_min [n])``; the frames outside the free ranges are kept."""
        import jax

        q_np, lam_np = q_np.copy(), [x.copy() for x in lam_np]
        cm_np, csm_np = cm_np.copy(), csm_np.copy()
        tb = len(q_np)
        sub_p, q_bad, cush = masks
        _, _, slip_p, nrm_p, sref_p, scap_p, vref_p, vheld_p = wst_np
        for a, b, f0, f1 in local:
            n_l = b - a
            tl = _POLISH_TB if n_l <= _POLISH_TB else _length_bucket(n_l)

            def cut(x: np.ndarray, fill: Any, tl: int = tl, a: int = a, b: int = b) -> np.ndarray:
                pair = len(x) < tb  # rows between consecutive frames
                out = np.full((tl - pair,) + x.shape[1:], fill, dtype=x.dtype)
                out[: b - a - pair] = x[a : b - pair]
                return out

            valid = np.zeros(tl, dtype=bool)
            valid[:n_l] = True
            free = np.zeros(tl, dtype=bool)
            free[f0 - a : f1 - a] = True
            wst_l = (
                valid,
                free,
                cut(slip_p, 0.0),
                np.ascontiguousarray(_pad_rows(nrm_p[a:b], tl)),
                cut(sref_p, 0.0),
                cut(scap_p, 1.0),
                cut(vref_p, 0.0),
                cut(vheld_p, False),
            )
            fr = {k: v[s_w + a : s_w + b] for k, v in fr_all.items()}
            win_l = _Window(ck, self._get_window_kernels(tl), self._chunk_frame_dicts(fr, n_l, tl), valid, terr_j)
            win_l.wstat = tuple(jax.device_put(x) for x in wst_l)
            win_l.stop = free
            qs_l, lam_l, cm_l, csm_l = self._solve_window(
                win_l,
                win_l.state(_pad_rows(q_np[a:b], tl)),
                cut(sub_p, False),
                cut(q_bad, False),
                cut(cush, 0.0),
                schedule,
                tuple(jax.device_put(cut(x, 0.0)) for x in lam_np),
                log,
            )
            fs = slice(f0 - a, f1 - a)
            q_np[f0:f1] = np.asarray(qs_l[0])[fs]
            cm_np[f0:f1] = np.asarray(cm_l)[fs]
            csm_np[f0:f1] = np.asarray(csm_l)[fs]
            for full, part in zip(lam_np, lam_l, strict=True):
                stop = f1 if len(full) == tb else f1 - 1
                full[f0:stop] = np.asarray(part)[f0 - a : stop - a]
        return q_np, lam_np, cm_np, csm_np

    def _windows(self, t_len: int) -> list[tuple[int, int]]:
        lap = max(int(self.spec.overlap), 60)
        size = max(int(self.spec.window_size), int(self.spec.direct_window), 2 * lap)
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

    def _plan_q0(self, prepared: dict[str, Any]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        frames = prepared["frames"]
        t_len = len(frames["A"])
        rot = np.asarray(frames["pelvis_rot"], dtype=np.float64)
        root = np.asarray(frames["root"], dtype=np.float64)
        quats = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        for t in range(1, t_len):
            if np.dot(quats[t], quats[t - 1]) < 0.0:
                quats[t] = -quats[t]
        base = np.asarray(self.robot.default_configuration, dtype=np.float64)
        tfs0 = np.asarray(self.model.zero_pose_transforms())
        r0 = Rotation.from_quat(base[3:7], scalar_first=True).as_matrix()
        j0 = int(self.st.kp_joint[0])
        local = r0.T @ (tfs0[j0, :3, 3] + tfs0[j0, :3, :3] @ self.st.kp_off[0] - base[:3])

        q0 = np.empty((t_len, self.nq), dtype=np.float64)
        q0[:, :3] = root - np.einsum("tab,b->ta", rot, local)
        q0[:, 3:7] = quats
        q0[:, self.st.nq_fb :] = np.clip(self.st.q_rest, self.q_lo_true, self.q_hi_true)
        return q0

    def _init_window(self, win: _Window, q_plan_p: np.ndarray) -> np.ndarray:
        """The fast sequential initialisation of a staged window (``q_plan_p`` padded to ``tb``): ``[tb, nq]``."""
        import jax

        dp = np.concatenate([np.zeros((1, 3), dtype=np.float64), q_plan_p[1:, :3] - q_plan_p[:-1, :3]], axis=0)
        first = np.zeros(win.tb, dtype=bool)
        first[0] = True
        carry = (
            jax.device_put(np.ascontiguousarray(q_plan_p[0, :3])),
            jax.device_put(np.ascontiguousarray(np.clip(self.st.q_rest, self.q_lo_true, self.q_hi_true))),
        )
        q_c, dp_c, first_c = win.chunks(q_plan_p), win.chunks(dp), win.chunks(first)
        outs = []
        for k in range(len(q_c)):
            carry, q_out = win.ck["init"](carry, q_c[k], dp_c[k], win.frs_c[k], first_c[k], win.valid_c[k], win.terr)
            outs.append(q_out)
        return np.concatenate([np.asarray(o) for o in outs], axis=0)

    def solve(self, prepared: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
        """Single-stage direct global solve of a prepared clip: returns ``(q [T, nq], info, timing)``."""
        import jax
        from scipy.ndimage import maximum_filter

        from emr.geometry.terrain import pack_fast_terrain
        from emr.tasks.parkour.refine import accel_rms

        sp = self.spec
        frames, terrain = prepared["frames"], prepared["terrain"]
        t_len = len(frames["A"])

        # Compact L2-cache-friendly float32 terrain tables (use jax.device_put to avoid jit(stage) compiles!)
        t_shape = _terrain_bucket(terrain.shape if terrain is not None else (41, 41))
        heights, meta, is_planar, hf_max1, hf_max2 = pack_fast_terrain(
            terrain, shape=t_shape, window=self.engine.config.solver.sdf_window + 1
        )
        nx, ny = int(meta[3]), int(meta[4])
        r_cells = max(1, int(np.ceil((self.st.max_chunk_radius + 0.02) / float(meta[2]))))
        hf_sph_c = maximum_filter(heights[:nx, :ny], size=2 * r_cells + 1, mode="nearest")[:-1, :-1]
        s0, s1 = heights.shape
        hf_max_sph = np.pad(hf_sph_c, ((0, s0 - (nx - 1)), (0, s1 - (ny - 1))), mode="edge").astype(np.float32)
        terr_j = (
            jax.device_put(np.ascontiguousarray(heights, dtype=np.float32)),
            jax.device_put(np.ascontiguousarray(meta, dtype=np.float32)),
            jax.device_put(np.ascontiguousarray(is_planar, dtype=bool)),
            jax.device_put(np.ascontiguousarray(hf_max1, dtype=np.float32)),
            jax.device_put(np.ascontiguousarray(hf_max2, dtype=np.float32)),
            jax.device_put(np.ascontiguousarray(hf_max_sph, dtype=np.float32)),
        )
        t_key = tuple(int(x) for x in heights.shape)
        fr_all = {k: np.asarray(frames[k]) for k in _FAST_FRAME_KEYS}
        slip_all = np.asarray(prepared["targets"]["slip_w"], dtype=np.float64)
        step_ref_all = np.asarray(frames["step_ref"], dtype=np.float64)
        step_cap_all = np.asarray(frames["step_cap"], dtype=np.float64)
        windows = self._windows(t_len)

        # Warm up / compile the chunk kernels (once per terrain bucket) and the window kernels (once per length
        # bucket) outside solve_s
        win_buckets = sorted({_length_bucket(e - max(s - 3, 0)) for s, e in windows})
        compile_s = self._warm_up(t_key, win_buckets, fr_all, terr_j, np.asarray(prepared["q_init"]))
        ck = self._get_chunk_kernels(t_key)

        # Stage A: Build planned root trajectory + sequential warm-started collision-aware init
        t0 = time.perf_counter()
        q0_plan = self._plan_q0(prepared)
        q_init = np.empty_like(q0_plan)
        staged_wins: list[dict[str, Any]] = []
        for s, e in windows:
            s_w = max(s - 3, 0)
            n = e - s_w
            tb = _length_bucket(n)
            fr = {k: v[s_w:e] for k, v in fr_all.items()}
            valid = np.zeros(tb, dtype=bool)
            valid[:n] = True
            win = _Window(ck, self._get_window_kernels(tb), self._chunk_frame_dicts(fr, n, tb), valid, terr_j)
            q_plan_w = q0_plan[s_w:e]
            q_init_p = self._init_window(win, _pad_rows(q_plan_w, tb))
            q_init[s:e] = q_init_p[:n][s - s_w :]
            staged_wins.append(
                {
                    "s": s,
                    "e": e,
                    "s_w": s_w,
                    "n": n,
                    "tb": tb,
                    "win": win,
                    "valid": valid,
                    "q_plan_w": q_plan_w,
                    "q_init_p": q_init_p,
                }
            )
        init_s = time.perf_counter() - t0

        # Stage B: Fused whole-window global ALM-BGN + targeted swept polish
        t1 = time.perf_counter()
        q = q_init.copy()
        cush_all = np.full(t_len, float(sp.cushion), dtype=np.float64)
        # 3-stage continuation:
        #   Stage 0 (rho=2e4, lm_min=1e-5, slip=0.02, hand_tight=1.0): full smoothing + align hands/slopes (rel_tol=6%)
        #   Stage 1 (rho=3.5e5, slip=0.35, hand_tight=0.5): clear terrain/self-collision (2 steps, 3 if ter > 2500)
        #   Stage 2 (rho=1.8e6, slip=1.00, hand_tight=0.25, swept ON): lock zero-slip + exact V6 foot objective + swept
        schedule = [
            (2.0e4, 5, False, False, 0.02, 0.35, 1.0),
            (3.5e5, 3, False, False, 0.35, float(sp.step_max), 0.5),
            (1.8e6, 3, True, False, 1.00, float(sp.step_max), 0.25),
        ]
        log: list[dict[str, Any]] = []
        c_min_all = np.ones(t_len, dtype=np.float64)
        c_sub_all = np.ones(t_len, dtype=np.float64)
        viol_pre_all = np.zeros(t_len, dtype=np.float64)
        polished_frames = 0
        polish_s = 0.0
        repairs: list[dict[str, Any]] = []

        for sw in staged_wins:
            s, e, s_w, n, tb = sw["s"], sw["e"], sw["s_w"], sw["n"], sw["tb"]
            win, valid = sw["win"], sw["valid"]
            fixed = s - s_w
            free_mask = valid.copy()
            if fixed:
                free_mask[:fixed] = False

            slip_p = np.zeros((tb - 1, 4), dtype=np.float64)
            if n > 1:
                slip_p[: n - 1] = slip_all[s_w : e - 1]
            sref_p = np.zeros((tb, 3), dtype=np.float64)
            sref_p[:n] = step_ref_all[s_w:e]
            scap_p = np.ones(tb, dtype=np.float64)
            scap_p[:n] = step_cap_all[s_w:e]
            v_ref, v_held = self._reference_steps(frames, s_w, e)
            vref_p = np.zeros((tb, self.nv), dtype=np.float64)
            vref_p[:n] = v_ref
            vheld_p = np.zeros(tb, dtype=bool)
            vheld_p[:n] = v_held

            nrm_p = np.ascontiguousarray(_pad_rows(fr_all["normal"][s_w:e], tb))
            wst_np = (valid, free_mask, slip_p, nrm_p, sref_p, scap_p, vref_p, vheld_p)
            win.wstat = tuple(jax.device_put(x) for x in wst_np)
            sub_mask = valid.copy()
            sub_mask[0] = False
            sub4_mask = np.zeros(tb, dtype=bool)
            cush_p = np.zeros(tb, dtype=np.float64)
            cush_p[:n] = cush_all[s_w:e]

            if fixed > 0:
                qs0 = win.state(_pad_rows(q[s_w:e], tb))
            else:
                qs0 = win.state(sw["q_init_p"])

            lam_j = self._zero_lam(tb)
            qs, lam_j, cm_j, csm_j = self._solve_window(win, qs0, sub_mask, sub4_mask, cush_p, schedule, lam_j, log)

            # Targeted local branch-spike repair: re-initialize only spans exceeding sp.direct_spike from clean
            # q[a - 1] with monotone backtracking, leaving all other frames untouched.
            if n > 4:
                q_chk = np.asarray(qs[0])[:n]
                ddq_f = _joint_accel(q_chk, self.fps)
                spans = _spike_spans(ddq_f, float(sp.direct_spike), fixed, n)
                if spans:
                    rec_chunk = 128
                    if "rec_init" not in ck:
                        t_cr = time.perf_counter()
                        rk = ck["make_rec_init"]()
                        frs_rc = self._pad_frame_dict({k: v[:1] for k, v in fr_all.items()}, 1, rec_chunk)
                        q_rc = jax.device_put(
                            np.repeat(np.asarray(prepared["q_init"], dtype=np.float64)[None], rec_chunk, axis=0)
                        )
                        dp_rc = jax.device_put(np.zeros((rec_chunk, 3), dtype=np.float64))
                        c_rc = (
                            jax.device_put(np.asarray(prepared["q_init"][:3], dtype=np.float64)),
                            jax.device_put(np.asarray(prepared["q_init"][int(self.st.nq_fb) :], dtype=np.float64)),
                        )
                        v_rc = np.zeros(rec_chunk, dtype=bool)
                        v_rc[0] = True
                        f_rc = np.zeros(rec_chunk, dtype=bool)
                        jax.block_until_ready(
                            rk(q_rc, dp_rc, c_rc, frs_rc, terr_j, jax.device_put(v_rc), jax.device_put(f_rc))
                        )
                        c_dt = time.perf_counter() - t_cr
                        compile_s += c_dt
                        t1 += c_dt
                        ck["rec_init"] = rk
                    rec_k = ck["rec_init"]

                    q_rep0 = q_chk.copy()
                    q_pw = sw["q_plan_w"]
                    dp_w = np.vstack([np.zeros((1, 3), dtype=np.float64), q_pw[1:, :3] - q_pw[:-1, :3]])
                    nq_fb_i = int(self.st.nq_fb)
                    for a, b in spans:
                        if a > 0:
                            carry_r = (
                                jax.device_put(np.ascontiguousarray(q_chk[a - 1, :3])),
                                jax.device_put(np.ascontiguousarray(q_chk[a - 1, nq_fb_i:])),
                            )
                        else:
                            carry_r = (
                                jax.device_put(np.ascontiguousarray(q_pw[0, :3])),
                                jax.device_put(
                                    np.ascontiguousarray(np.clip(self.st.q_rest, self.q_lo_true, self.q_hi_true))
                                ),
                            )
                        for c0 in range(a, b, rec_chunk):
                            c1 = min(c0 + rec_chunk, b)
                            m = c1 - c0
                            q0_sl = q_pw[c0:c1]
                            dp_sl = dp_w[c0:c1]
                            if m < rec_chunk:
                                q0_sl = np.concatenate([q0_sl, np.repeat(q0_sl[-1:], rec_chunk - m, axis=0)], axis=0)
                                dp_sl = np.concatenate([dp_sl, np.zeros((rec_chunk - m, 3), dtype=np.float64)], axis=0)
                            frs_sl = self._pad_frame_dict(
                                {k: v[s_w + c0 : s_w + c1] for k, v in fr_all.items()}, m, rec_chunk
                            )
                            val_sl = np.zeros(rec_chunk, dtype=bool)
                            val_sl[:m] = True
                            fst_sl = np.zeros(rec_chunk, dtype=bool)
                            if c0 == 0:
                                fst_sl[0] = True
                            carry_r, q_rc_out = rec_k(
                                jax.device_put(np.ascontiguousarray(q0_sl)),
                                jax.device_put(np.ascontiguousarray(dp_sl)),
                                carry_r,
                                frs_sl,
                                terr_j,
                                jax.device_put(val_sl),
                                jax.device_put(fst_sl),
                            )
                            q_rep0[c0:c1] = np.asarray(q_rc_out)[:m]

                    rep_schedule = [
                        (2.0e4, 5, False, False, 0.02, 0.35, 1.0),
                        (3.5e5, 3, False, False, 0.35, float(sp.step_max), 0.5),
                        (1.8e6, 3, True, False, 1.00, float(sp.step_max), 0.25),
                    ]
                    # The span restarts from the re-init; if the guard rejects that (the re-init's collision
                    # backtracking can pull the root off the planned path), it restarts once more with the root
                    # kept on the path the solve found, so only the joints start over.
                    q_root = q_rep0.copy()
                    for a, b in spans:
                        q_root[a:b, :nq_fb_i] = q_chk[a:b, :nq_fb_i]
                    r_old = np.linalg.norm(q_chk[:, :3] - sw["q_plan_w"][:, :3], axis=1)
                    for start, q_start in (("reinit", q_rep0), ("root_kept", q_root)):
                        lam_rep = self._zero_lam(tb)
                        qs_rep, lam_rep, cm_rep_j, csm_rep_j = self._solve_window(
                            win,
                            win.state(_pad_rows(q_start, tb)),
                            sub_mask,
                            sub4_mask,
                            cush_p,
                            rep_schedule,
                            lam_rep,
                            log,
                        )
                        q_rep_np = np.asarray(qs_rep[0])[:n]
                        ddq_rep = _joint_accel(q_rep_np, self.fps)
                        r_new = np.linalg.norm(q_rep_np[:, :3] - sw["q_plan_w"][:, :3], axis=1)
                        accepted = _repair_accepted(ddq_f, ddq_rep, spans, r_old, r_new)
                        repairs.append(
                            {
                                "spans": [[int(s_w + a), int(s_w + b)] for a, b in spans],
                                "start": start,
                                "ddq_before": float(ddq_f.max()),
                                "ddq_repaired": float(ddq_rep.max()),
                                "accepted": accepted,
                            }
                        )
                        if accepted:
                            qs, lam_j, cm_j, csm_j = qs_rep, lam_rep, cm_rep_j, csm_rep_j
                            break

            # Fast check of quarter substeps (s=0.25, 0.75) on fast intervals + adaptive polish until < 1.2 mm
            t_pol = time.perf_counter()
            pol_tol = float(sp.direct_polish_tol)
            cush_cur = cush_p.copy()
            csm_track = np.asarray(csm_j)[:n].copy()
            cm_np = np.asarray(cm_j)[:n]
            csm_np = csm_track
            for p_round in range(int(sp.direct_polish_rounds)):
                cq = win.check_q(qs)
                cm_np = np.asarray(cm_j)[:n]
                csm_np = np.minimum(csm_track, cq[:n])
                viol_w = np.maximum(-np.minimum(cm_np, csm_np), 0.0)
                if p_round == 0:
                    viol_pre_all[s:e] = viol_w[fixed:]
                if float(viol_w.max()) <= pol_tol + (0.0 if p_round == 0 else 0.0001):
                    break
                bad = viol_w > pol_tol
                polished_frames += int(bad[fixed:].sum())
                extra = np.where(bad, np.minimum(viol_w + 0.0010, 0.008), 0.0)
                extra = np.maximum(extra, 0.5 * np.maximum(np.r_[extra[1:], 0.0], np.r_[0.0, extra[:-1]]))
                cush_cur[:n] = np.minimum(cush_cur[:n] + extra, float(sp.cushion) + 0.010)
                q_bad = np.zeros(tb, dtype=bool)
                q_bad[:n] = cq[:n] < 0.0004
                use_s4 = bool(q_bad.any())
                sub_p = np.zeros(tb, dtype=bool)
                sub_p[:n] = (csm_np < cush_cur[:n] + 0.0003) | (cm_np < cush_cur[:n] + 0.0003) | bad | q_bad[:n]
                for _ in range(2):
                    sub_p = sub_p | np.r_[sub_p[1:], False] | np.r_[False, sub_p[:-1]]
                sub_p &= sub_mask
                vmax = float(viol_w.max())
                p_steps = 4 if vmax > 0.005 else (3 if vmax > 0.0018 else 1)
                p_rho = (6.0e6 if vmax > 0.0055 else 4.0e6) if p_round == 0 else 8.0e6
                p_sched = [(p_rho, p_steps, True, use_s4, 1.0, min(float(sp.step_max), 0.12), 0.25)]
                local = _polish_spans(bad | q_bad[:n], fixed, n, int(sp.direct_polish_span))
                if local is None:
                    qs, lam_j, cm_j, csm_j = self._solve_window(win, qs, sub_p, q_bad, cush_cur, p_sched, lam_j, log)
                    cm_np = np.asarray(cm_j)[:n]
                    csm_new = np.asarray(csm_j)[:n]
                else:
                    if self._win_kernels.lookup(_POLISH_TB) is None:
                        c_dt = self._warm_up(t_key, [_POLISH_TB], fr_all, terr_j, np.asarray(prepared["q_init"]))
                        compile_s += c_dt
                        t1 += c_dt
                        t_pol += c_dt
                    q_np, lam_np, cm_np, csm_new = self._solve_local(
                        ck,
                        terr_j,
                        fr_all,
                        s_w,
                        wst_np,
                        np.array(qs[0]),
                        [np.array(x) for x in lam_j],
                        cm_np,
                        csm_track,
                        local,
                        (sub_p, q_bad, cush_cur),
                        p_sched,
                        log,
                    )
                    qs, lam_j = win.state(q_np), tuple(jax.device_put(x) for x in lam_np)
                    cm_j = np.concatenate([cm_np, np.asarray(cm_j)[n:]])
                csm_track = np.where(sub_p[:n], csm_new, csm_track)
                csm_np = csm_track
            polish_s += time.perf_counter() - t_pol

            q_w = np.asarray(qs[0])[:n]
            q[s:e] = q_w[fixed:]
            c_min_all[s:e] = cm_np[fixed:]
            c_sub_all[s:e] = csm_np[fixed:]

        q[:, 7:] = np.clip(q[:, 7:], self.q_lo_true, self.q_hi_true)
        opt_s = time.perf_counter() - t1

        viol_per_frame = np.maximum(-np.minimum(c_min_all, c_sub_all), 0.0)
        frame_stats = {
            "iters": np.full(t_len, len(log), dtype=np.int32),
            "accepted": np.full(t_len, len(log), dtype=np.int32),
            "objective": np.zeros(t_len, dtype=np.float64),
            "violation": viol_per_frame,
            "violation_max": viol_per_frame,
            "radius": np.zeros(t_len, dtype=np.float64),
            "recovered": np.zeros(t_len, dtype=bool),
            "frozen": np.zeros(t_len, dtype=bool),
        }
        info = {
            "frames": frame_stats,
            "refine": {
                "enabled": True,
                "method": "direct_traj_opt",
                "windows": [[int(s), int(e)] for s, e in windows],
                "steps": len(log),
                "accel_rms_before": accel_rms(q_init, self.fps),
                "accel_rms_after": accel_rms(q, self.fps),
                "reverted_frames": 0,
                "stage2_frames": 0,
                "alpha_mean": 1.0,
                "polished_frames": polished_frames,
                "spike_repairs": repairs,
                "swept_envelope_max_mm_before": float(viol_pre_all.max() * 1e3),
                "swept_envelope_max_mm_after": float(viol_per_frame.max() * 1e3),
                "init_s": init_s,
                "opt_s": opt_s,
                "polish_s": polish_s,
                "merit_log": log[-3:],
            },
        }
        solve_s = init_s + opt_s
        timing = {
            "compile_s": compile_s,
            "solve_s": solve_s,
            "refine_s": 0.0,
            "init_s": init_s,
            "opt_s": opt_s,
            "frames": int(t_len),
            "fps": float(t_len / max(solve_s, 1e-9)),
        }
        return q, info, timing


def solve(engine: Any, prepared: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    """Single-stage direct global solve using a cached :class:`DirectParkourOptimizer` on ``engine``."""
    opt = getattr(engine, "_direct_opt", None)
    if opt is None or opt.spec is not engine.config.traj_opt:
        opt = engine._direct_opt = DirectParkourOptimizer(engine)
    return opt.solve(prepared)


__all__ = ["DirectParkourOptimizer", "FastStatics", "build_fast_statics", "retract_fast", "solve"]
