"""Window-level repair of one-frame pops in a solved offline locomotion trajectory (after the solve; off by default).

The per-frame solver cannot see ahead. Where a constraint switches on or off between two frames (a self-collision
pair of the feet on a cross-step, a joint reaching its speed cap or its position limit), it can only react in the
frame it happens, so the robot snaps: a link moves 100-300 mm in one frame. :func:`window_repair` finds those frames
and re-solves a short window around each one jointly, so the robot starts to move round the obstacle a few frames
early instead:

1. **Detect.** Per robot link, the position / rotation jerk (third difference, mm / frame^3 and deg / frame^3) of the
   solved motion against the jerk of the solve's own targets (the FrameTask target of the nearest tracked link). A
   pop is a link whose jerk is ``detect_ratio`` times the target's (over +-2 frames) and above ``detect_mm`` /
   ``detect_deg``; with ``causes="constraint"`` (the default) only pops next to an active constraint count: a
   self-collision pair within ``near_mm`` of its bound, a joint at 98% of its speed cap or at its limit.
2. **Re-solve.** Each pop gets a window of ``2 half_window + 1`` frames, with ``context`` fixed frames on each side.
   A few sequential-QP iterations minimise, over the whole window at once, the solver's own per-frame costs (FrameTask
   tracking, joint damping, root velocity, no-slip / plant rows of the stance feet) plus an acceleration and a jerk
   cost on every degree of freedom, subject to the solver's constraints at every frame of the window, linearised at
   the current iterate: joint limits, joint speed limits (between consecutive frames, the fixed ones included), sole
   and body floor points, and the self-collision capsule pairs. The correction of each degree of freedom is a cubic
   B-spline over the window (``knot_spacing`` frames, zero with its first derivative at both ends), applied to a
   locally smoothed start, so the result is smooth by construction and the QP stays small. The window starts ``lead``
   frames before the pop. The QP sees the ``sc_pairs`` capsule pairs closest over the window; each iteration's step
   is halved (down to 1/8) while it deepens a self-collision or floor violation. Overlapping windows are solved in
   rounds.
3. **Guard.** A window is kept only if, at every frame of it (and the first fixed frame after it), the self-collision
   distance, the floor clearance, the joint limits and the joint speed caps are no worse than in the solved frames
   (on the solver's own geometry, every capsule pair, to ``GUARD_TOL``), and its largest link jerk went down;
   otherwise the solved frames stay. Frames outside the kept windows are never changed.

The defaults repair the large pops (50 mm / 10 deg of jerk): on dense cross-step clips that costs 20-70% of the
solve's CPU time; ``detect_mm=20, detect_deg=6`` also takes the smaller visible ones at about twice the cost.

The repair works on the per-frame solve's result and its ``frames`` (the dict :meth:`LocomotionRetargeter.frames`
returns); it does not change the solve, and its time is reported apart from the solve time.
"""

from __future__ import annotations

import time
import weakref
from dataclasses import asdict, dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

GUARD_TOL = 1e-4  # m / rad: a repaired frame may not be worse than the solved one beyond this
JERK_TOL = 1e-6


@dataclass(frozen=True)
class WindowRepairSettings:
    """Settings of :func:`window_repair` (frames are trajectory frames)."""

    half_window: int = 10  # a window re-solves 2 half_window + 1 frames
    lead: int = 13  # ... starting this many frames before the pop (-1: centred), so the robot can move early
    context: int = 3  # fixed frames on each side of a window that its smoothness costs see
    knot_spacing: int = 2  # frames between the B-spline knots of the correction
    detect_mm: float = 50.0  # link position jerk (mm / frame^3) that counts as a pop (50, 10: the large ones)
    detect_deg: float = 10.0  # link rotation jerk (deg / frame^3) that counts as a pop
    detect_ratio: float = 3.0  # ... and its ratio over the target's own jerk
    causes: str = "constraint"  # "constraint": pops next to an active constraint only; "all": every pop
    near_mm: float = 5.0  # a self-collision pair this close to its bound counts as active
    accel_weight: float = 3000.0  # acceleration cost per degree of freedom (per rad^2 or m^2 per frame^4)
    jerk_weight: float = 3000.0  # jerk cost per degree of freedom
    iterations: int = 3  # sequential-QP iterations per window
    step_weight: float = 3000.0  # proximal cost on each iteration's correction (a trust region for the linearisation)
    smooth_start: int = 7  # Savitzky-Golay length (frames) of the start inside the window; 0 starts from the solve
    sc_rows: int = 4  # self-collision rows per frame (closest capsule pairs)
    floor_rows: int = 2  # sole floor rows per frame (lowest points)
    limit_rows: int = 4  # joint-limit rows per frame (tightest joints)
    penalty: float = 1e6  # elastic penalty of the constraint rows
    window_sc_rows: int = 10**6  # rows kept over the whole window (the tightest): self-collision (all per-frame rows),
    window_floor_rows: int = 10**6  # floor (all per-frame rows),
    window_limit_rows: int = 8  # joint limits,
    window_speed_rows: int = 48  # joint speed (each in both directions)
    qp_margin_mm: float = 1.0  # the QP keeps self-collision / floor rows this far inside, for the linearisation error
    qp_method: str = "das"  # elastiqp backend
    qp_ruiz: bool = False
    qp_eps: float = 1e-6
    qp_max_iter: int = 0  # 0: the backend default
    max_rounds: int = 4
    batch: int = 1  # windows solved together (vmapped); 1 compiles once
    joints: int = 12  # joints a window may change (the ones the pop moves most), besides the floating base
    sc_pairs: int = 24  # capsule pairs a window's QP sees: the closest over the window (bounding-sphere distance)

    def __post_init__(self) -> None:
        if self.causes not in ("constraint", "all"):
            raise ValueError(f"causes must be 'constraint' or 'all', got {self.causes!r}")
        if self.lead > 2 * self.half_window:
            raise ValueError("lead must be at most 2 half_window")
        if self.half_window < 2 or self.context < 2 or self.knot_spacing < 1 or self.iterations < 1:
            raise ValueError("half_window >= 2, context >= 2, knot_spacing >= 1 and iterations >= 1 are required")


def bspline_basis(n: int, spacing: int) -> np.ndarray:
    """``[n, K]`` uniform cubic B-spline basis over frames 0..n-1 whose functions vanish, with their first
    derivative, outside the frames (two knots beyond each end are dropped), so a correction built from it meets the
    fixed frames smoothly. ``spacing`` 1 with ``n`` small gives nearly one function per frame."""

    def b3(u: np.ndarray) -> np.ndarray:
        u = np.abs(u)
        return np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.where(u < 2, (2 - u) ** 3 / 6, 0.0))

    t = np.arange(n, dtype=np.float64)
    first, last = -1.0, float(n)  # the fixed frames just outside the window
    knots = np.arange(first + spacing, last - spacing / 2, spacing, dtype=np.float64)
    # a cubic B-spline centred at k is C2 and vanishes for |t - k| >= 2 spacing; keep those that vanish with their
    # first derivative at the fixed frames (k - 2 s >= first and k + 2 s <= last), which leaves room at the ends
    keep = (knots - 2 * spacing >= first - 1e-9) & (knots + 2 * spacing <= last + 1e-9)
    knots = knots[keep]
    if not len(knots):
        knots = np.array([(n - 1) / 2.0])
        spacing = max(1, (n + 1) // 4)
    return b3((t[:, None] - knots[None, :]) / spacing)


def _savgol_window(q: np.ndarray, length: int) -> np.ndarray:
    from scipy.signal import savgol_filter

    out = q.copy()
    if length >= 3 and len(q) > length:
        sign = np.concatenate([[1.0], np.cumprod(np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(axis=1) < 0, -1.0, 1.0))])
        x = q.copy()
        x[:, 3:7] *= sign[:, None]
        s = savgol_filter(x, length, 2, axis=0, mode="interp")
        s[:, 3:7] /= np.linalg.norm(s[:, 3:7], axis=1, keepdims=True)
        s[:, 3:7] *= sign[:, None]
        out = s
    return out


def _smooth_start(q_win: np.ndarray, s: WindowRepairSettings) -> np.ndarray:
    """The start of the window SQP: the solved window with its free frames replaced by a Savitzky-Golay smoothing
    of it, blended in over ``context`` frames at each end so it meets the fixed frames."""
    if s.smooth_start < 3:
        return q_win
    sm = _savgol_window(q_win, s.smooth_start)
    n, c = len(q_win), s.context
    ramp = np.ones(n)
    x = np.arange(1, c + 1) / (c + 1)
    ramp[:c], ramp[n - c :] = 0.0, 0.0
    ramp[c : 2 * c], ramp[n - 2 * c : n - c] = x * x * (3 - 2 * x), (x * x * (3 - 2 * x))[::-1]
    out = q_win + ramp[:, None] * (sm - q_win)
    sign = np.where((sm[:, 3:7] * q_win[:, 3:7]).sum(axis=1) < 0, -1.0, 1.0)
    out[:, 3:7] = q_win[:, 3:7] + ramp[:, None] * (sign[:, None] * sm[:, 3:7] - q_win[:, 3:7])
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def _window_start(
    q_win: np.ndarray, s: WindowRepairSettings, k: _Kernels, pop_score: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The start of a window's SQP and the joints it may change. The joints are those of the kinematic chains (root
    to link) of the links that pop in the window, the most-popping first (``pop_score [links]``: the largest jerk
    over its threshold), filled up with the joints the smoothing of the start moves most; ``joints`` in all. The
    selected joints start from the smoothed window, the others keep their solved values."""
    start = _smooth_start(q_win, s)
    m_j = min(s.joints, k.n_act)
    moved = np.abs(start[:, 7:] - q_win[:, 7:]).max(axis=0)
    chain = (k.chain_of_link * pop_score[:, None]).max(axis=0)  # [n_act]: score of the most-popping link above it
    order = np.lexsort((-moved, -chain))  # by chain score, then by how much smoothing moves it
    j_sel = np.sort(order[:m_j])
    keep = np.setdiff1d(np.arange(k.n_act), j_sel)
    start[:, 7 + keep] = q_win[:, 7 + keep]
    return start, j_sel.astype(np.int64)


class _Kernels:
    """The compiled per-robot pieces: link poses for the detector, per-frame constraint values for the guard and the
    batched window SQP (one compile per window length and batch size)."""

    def __init__(self, eng: Any, settings: WindowRepairSettings) -> None:
        from extreme_motion_retargeting.tasks.locomotion.constraints import build_sole_floor_specs

        self.eng, self.s = eng, settings
        model, robot = eng.model, eng.model.robot
        self.robot, self.nv, self.nq, self.nf = robot, robot.nv, robot.nq, robot.nv_floating
        self.n_act = robot.nv - robot.nv_floating
        cfg = eng.config
        self.steps = int(cfg.solver.steps_per_frame)
        self.v_cap = np.asarray(eng.v_max, dtype=np.float64) * self.steps  # rad/s per actuated joint
        self.q_min, self.q_max = np.asarray(eng.q_min, dtype=np.float64), np.asarray(eng.q_max, dtype=np.float64)
        self.free = (self.q_max - self.q_min) > 0.01
        self.frame_joints = np.asarray(eng._frame_joints, dtype=np.int64)
        self.w_frames = np.concatenate(
            [np.repeat(eng._w_pos[:, None], 3, 1), np.repeat(eng._w_rot[:, None], 3, 1)], axis=1
        ).reshape(-1)
        self.reg = np.asarray(eng._reg_diag, dtype=np.float64)
        self.root_w = float(cfg.solver.root_smooth_weight)
        self.floor_margin = float(cfg.floor.margin)
        self.foot_specs = (
            build_sole_floor_specs(model, eng._link_points_dict) if (eng.floor and eng._link_points_dict) else []
        )
        self.bcon = eng._body_floor_con if eng.floor else None
        self.sc = eng.sc_caps if eng.self_collision else None
        self.noslip = eng._noslip_task
        # links of the detector: the root and the child link of every actuated joint, each with the tracked frame
        # nearest to it at the zero pose among itself, its ancestors and its descendants
        self.link_joints = np.array([self.nf - 1, *range(self.nf, self.nv)], dtype=np.int64)
        parents = np.asarray(robot.parent_idxs)
        anc: dict[int, set[int]] = {}
        for j in range(self.nv):
            out, k = set(), j
            while k > 0:
                k = int(parents[k])
                out.add(k)
            anc[j] = out
        tracked = {int(j): i for i, j in enumerate(self.frame_joints)}
        z = model.zero_pose_transforms()[:, :3, 3]
        ref = []
        for j in self.link_joints:
            cands = [k for k in tracked if k == j or k in anc[int(j)] or int(j) in anc[k]] or [self.nf - 1]
            ref.append(tracked[min(cands, key=lambda k: np.linalg.norm(z[k] - z[j]))])
        self.ref_frame = np.asarray(ref, dtype=np.int64)
        # chain_of_link [links, n_act]: the actuated joints between the root and each detector link
        self.chain_of_link = np.zeros((len(self.link_joints), self.n_act))
        for li, j in enumerate(self.link_joints):
            for a in {int(j), *anc[int(j)]}:
                if a >= self.nf:
                    self.chain_of_link[li, a - self.nf] = 1.0
        self._poses = jax.jit(jax.vmap(self._poses_frame))
        self._targets = jax.jit(jax.vmap(eng.preprocess))
        # the constraint geometry on the detector links (numpy, from link poses): capsules, sole points, body points
        col = {int(j): i for i, j in enumerate(self.link_joints)}
        if self.sc is not None:
            self.sc_col = np.array([col[int(j)] for j in self.sc.joint_idx])
            self.sc_half = 0.5 * np.linalg.norm(self.sc.p1 - self.sc.p0, axis=1)  # [C] half segment lengths
            self.sc_offset = np.broadcast_to(np.asarray(self.sc.offset, dtype=np.float64), (len(self.sc.pairs),))
            self.sc_pairs = min(int(settings.sc_pairs), len(self.sc.pairs))
        self.foot_np = [
            (col[int(j)], np.concatenate([ext, rem]) if len(rem) else np.asarray(ext))
            for j, ext, rem, _ in self.foot_specs
        ]
        if self.bcon is not None:
            self.body_col = np.array([col[int(j)] for j in self.bcon.joint_idx])
            pts, ok = np.asarray(self.bcon.points), np.asarray(self.bcon.valid)
            self.body_pts, self.body_ok = pts, ok
            self.body_rad = np.where(ok, np.linalg.norm(pts, axis=-1), 0.0).max(axis=1)  # [Lb] reach of the points
        self.keys = (["sc"] if self.sc is not None else []) + (
            ["floor"] if (self.foot_specs or self.bcon is not None) else []
        )
        self._sqp: dict[tuple[int, int], Any] = {}

    # ---- per-frame pieces -------------------------------------------------------------------------------------
    def _poses_frame(self, q: jax.Array) -> jax.Array:
        return self.robot.joint_to_world_transforms(q)[self.link_joints]

    def _floor_h(self, tfs: jax.Array, jv: jax.Array, jw: jax.Array, k_rows: int) -> tuple[jax.Array, jax.Array]:
        """(G [r, nv], h [r]) of the floor points at gain 1 (G x <= h keeps them above the floor margin to first
        order): the ``k_rows`` lowest sole points of each foot and the ``k_rows`` lowest body links (all rows for a
        large ``k_rows``)."""
        from extreme_motion_retargeting.tasks.locomotion.constraints import k_smallest_1d, sole_floor_rows

        gs, hs = [], []
        if self.foot_specs:
            g, h, _ = sole_floor_rows(tfs, jv, jw, self.foot_specs, 1.0, self.floor_margin)
            per_foot = [
                (jnp.concatenate(g[i : i + 2]), jnp.concatenate(h[i : i + 2])) if spec[3] > 0 else (g[i], h[i])
                for i, spec in zip(
                    np.cumsum([0] + [1 + (sp[3] > 0) for sp in self.foot_specs])[:-1], self.foot_specs, strict=True
                )
            ]
            for gf, hf in per_foot:
                if k_rows >= len(hf):
                    gs.append(gf)
                    hs.append(hf)
                else:
                    hk, ik = k_smallest_1d(hf, k_rows)
                    gs.append(gf[ik])
                    hs.append(hk)
        if self.bcon is not None:
            gb, hb = self.bcon.active_rows(tfs, jv, jw, min(k_rows, len(self.bcon.joint_idx)), 1.0)
            gs.append(gb)
            hs.append(hb)
        if not gs:
            return jnp.zeros((0, self.nv), dtype=tfs.dtype), jnp.zeros(0, dtype=tfs.dtype)
        return jnp.concatenate(gs, axis=0), jnp.concatenate(hs, axis=0)

    def floor_rows_per_frame(self, k_rows: int) -> int:
        n = sum(min(k_rows, len(ext) + kr) for _, ext, _, kr in self.foot_specs)
        return n + (min(k_rows, len(self.bcon.joint_idx)) if self.bcon is not None else 0)

    def _sc_sub(self, tfs: jax.Array, pidx: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Distances ``h [P]`` and closest points of the capsule pairs ``pidx [P]``."""
        from extreme_motion_retargeting.tasks.locomotion.constraints import segment_closest_points

        sc = self.sc
        pr = jnp.asarray(sc.pairs)[pidx]
        tf = tfs[sc.joint_idx]
        w0 = tf[:, :3, 3] + jnp.einsum("cab,cb->ca", tf[:, :3, :3], sc.p0)
        w1 = tf[:, :3, 3] + jnp.einsum("cab,cb->ca", tf[:, :3, :3], sc.p1)
        pa, pb = segment_closest_points(w0[pr[:, 0]], w1[pr[:, 0]], w0[pr[:, 1]], w1[pr[:, 1]])
        return jnp.sqrt(jnp.maximum(jnp.sum((pb - pa) ** 2, -1), 1e-18)) - jnp.asarray(self.sc_offset)[pidx], pa, pb

    def _sc_rows(
        self, tfs: jax.Array, jv: jax.Array, jw: jax.Array, k_rows: int, pidx: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """(G [k, nv], h [k]) of the ``k_rows`` closest of the capsule pairs ``pidx`` at gain 1."""
        from extreme_motion_retargeting.tasks.locomotion.constraints import k_smallest_1d
        from frax.utils.spatial_utils import point_jacobians

        h, pa, pb = self._sc_sub(tfs, pidx)
        hk, ik = k_smallest_1d(h, k_rows)
        pr = jnp.asarray(self.sc.pairs)[pidx[ik]]
        ja, jb = jnp.asarray(self.sc.joint_idx)[pr[:, 0]], jnp.asarray(self.sc.joint_idx)[pr[:, 1]]
        pa, pb = pa[ik], pb[ik]
        n_dir = (pb - pa) / jnp.sqrt(jnp.maximum(jnp.sum((pb - pa) ** 2, -1, keepdims=True), 1e-18))
        g = -jnp.einsum(
            "ka,kav->kv",
            n_dir,
            point_jacobians(jv[jb], jw[jb], pb - tfs[jb, :3, 3]) - point_jacobians(jv[ja], jw[ja], pa - tfs[ja, :3, 3]),
        )
        return g, hk

    def _values_frame(self, q: jax.Array, pidx: jax.Array) -> dict[str, jax.Array]:
        """Constraint values of one pose inside the window QP: the smallest distance of the capsule pairs ``pidx``
        and the floor clearance (m above the margin)."""
        tfs = self.robot.joint_to_world_transforms(q)
        out = {}
        if self.sc is not None:
            out["sc"] = self._sc_sub(tfs, pidx)[0].min()
        if self.foot_specs or self.bcon is not None:
            out["floor"] = self._floor_min(tfs)
        return out

    def _sc_matrix(self, tf: np.ndarray, exact_below: float) -> np.ndarray:
        """``[T, M]`` capsule pair distances from link poses: exact below ``exact_below``, else the bounding-sphere
        distance (a lower bound, no smaller than ``exact_below``)."""
        from extreme_motion_retargeting.tasks.locomotion.constraints import segment_closest_points

        sc, pr = self.sc, self.sc.pairs
        t = tf[:, self.sc_col]
        w0 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], sc.p0)
        w1 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], sc.p1)
        c = 0.5 * (w0 + w1)
        val = (
            np.linalg.norm(c[:, pr[:, 0]] - c[:, pr[:, 1]], axis=-1)
            - self.sc_half[pr[:, 0]]
            - self.sc_half[pr[:, 1]]
            - self.sc_offset
        )
        ti, mi = np.nonzero(val < exact_below)
        if len(ti):
            pa, pb = segment_closest_points(w0[ti, pr[mi, 0]], w1[ti, pr[mi, 0]], w0[ti, pr[mi, 1]], w1[ti, pr[mi, 1]])
            val[ti, mi] = np.sqrt(np.maximum(np.sum((pb - pa) ** 2, -1), 1e-18)) - self.sc_offset[mi]
        return val

    def values_np(self, tf: np.ndarray, exact_below: float = 0.01) -> dict[str, np.ndarray]:
        """Constraint values on the solver geometry from detector link poses ``tf [T, links, 4, 4]``: the smallest
        self-collision distance (m, >= 0 is clear) and floor clearance (m above the floor margin). Exact below
        ``exact_below``; above it a lower bound no smaller than ``exact_below`` (pairs and links whose bounding
        spheres stay that far are not measured)."""
        out = {}
        if self.sc is not None:
            out["sc"] = self._sc_matrix(tf, exact_below).min(axis=1)
        if self.foot_np or self.bcon is not None:
            lows = [
                tf[:, cj, 2, 3][:, None] + np.einsum("pb,tb->tp", pts, tf[:, cj, 2, :3]) for cj, pts in self.foot_np
            ]
            low = np.min(np.concatenate(lows, axis=1), axis=1) if lows else np.full(len(tf), np.inf)
            if self.bcon is not None:
                z = tf[:, self.body_col, 2, 3]
                bound = z - self.body_rad  # [T, Lb] no body point of the link is lower
                ti, li = np.nonzero(bound - self.floor_margin < exact_below)
                low = np.minimum(low, np.maximum(bound.min(axis=1), self.floor_margin + exact_below))  # unmeasured
                if len(ti):
                    zz = z[ti, li][:, None] + np.einsum(
                        "kpb,kb->kp", self.body_pts[li], tf[ti, self.body_col[li], 2, :3]
                    )
                    zz = np.where(self.body_ok[li], zz, np.inf).min(axis=1)
                    np.minimum.at(low, ti, zz)
            out["floor"] = low - self.floor_margin
        return out

    def _floor_min(self, tfs: jax.Array) -> jax.Array:
        """The lowest floor point's height above the floor margin (the rows of :meth:`_floor_h`, no Jacobians)."""
        lows = []
        for j_f, ext, rem, _ in self.foot_specs:
            pts = jnp.asarray(np.concatenate([ext, rem]) if len(rem) else ext)
            lows.append(jnp.min(tfs[j_f, 2, 3] + pts @ tfs[j_f, 2, :3]))
        if self.bcon is not None:
            tfs_l = tfs[self.bcon.joint_idx]
            z = tfs_l[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs_l[:, 2, :3], jnp.asarray(self.bcon.points))
            lows.append(jnp.min(jnp.where(jnp.asarray(self.bcon.valid), z, jnp.inf)))
        return jnp.min(jnp.stack(lows)) - self.floor_margin

    def values(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """Constraint values of poses ``q [T, nq]`` (see :meth:`values_np`)."""
        return self.values_np(self.link_poses(q))

    def window_pairs(self, tf: np.ndarray) -> np.ndarray:
        """The ``sc_pairs`` capsule pairs closest over the frames of ``tf [T, links, 4, 4]``."""
        lb = self._sc_matrix(tf, 0.05).min(axis=0)
        return np.sort(np.argsort(lb, kind="stable")[: self.sc_pairs])

    def link_poses(self, q: np.ndarray) -> np.ndarray:
        return _chunked(lambda x: {"p": self._poses(x)}, q, 256 if len(q) > 64 else 32)["p"]

    def targets(self, frames: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        f = {k: np.asarray(frames[k]) for k in ("poses", "params")}
        out = _chunked(lambda c: {k: v for k, v in self._targets(c).items() if k in ("frame_pos", "frame_rmat")}, f)
        return out["frame_pos"], out["frame_rmat"]

    # ---- the window SQP ---------------------------------------------------------------------------------------
    def sqp(self, length: int, args: tuple) -> tuple[Any, float]:
        """The compiled batched window SQP for these arguments (one compile per window length and batch size) and
        the compile time it took now (0 when cached)."""
        key = (length, int(args[0].shape[0]))
        if key in self._sqp:
            return self._sqp[key], 0.0
        t0 = time.perf_counter()
        self._sqp[key] = jax.jit(jax.vmap(self._build_sqp(length))).lower(*args).compile()
        return self._sqp[key], time.perf_counter() - t0

    def _build_sqp(self, length: int) -> Any:
        import elastiqp.jax as eqp
        from frax.utils.rotation_utils import orientation_error_quat

        s, robot, eng = self.s, self.robot, self.eng
        ctx, nv, nf, n_act = s.context, self.nv, self.nf, self.n_act
        m_j = min(s.joints, n_act)
        m = nf + m_j  # optimised degrees of freedom: the floating base and m_j joints
        w_len = length - 2 * ctx  # free frames
        basis = bspline_basis(w_len, s.knot_spacing)  # [W, K]
        k_b = basis.shape[1]
        sel = np.zeros((length, w_len))
        sel[ctx : ctx + w_len] = np.eye(w_len)
        xb = sel @ basis  # [L, K]: correction x_t = sum_k xb[t, k] c_k (context frames fixed)
        d1 = xb[1:] - xb[:-1]  # [L-1, K]: its step from frame t to t+1
        d2 = d1[1:] - d1[:-1]
        d3 = d2[1:] - d2[:-1]
        m_smooth = s.accel_weight * (d2.T @ d2) + s.jerk_weight * (d3.T @ d3)  # [K, K]
        n_steps, n = length - 1, k_b * m
        frame_joints, wf, reg, root_w = (
            self.frame_joints,
            jnp.asarray(self.w_frames),
            jnp.asarray(self.reg),
            self.root_w,
        )
        q_min, q_max, free = jnp.asarray(self.q_min), jnp.asarray(self.q_max), jnp.asarray(self.free)
        noslip = self.noslip
        k_sc = 0 if self.sc is None else min(s.sc_rows, self.sc_pairs)
        has_floor = bool(self.foot_specs) or self.bcon is not None
        k_fl = self.floor_rows_per_frame(s.floor_rows) if has_floor else 0
        k_lim = min(s.limit_rows, m_j)
        n_row_frame = k_fl + k_sc + 2 * k_lim
        xb_j, d1_j, basis_j, m_smooth_j = jnp.asarray(xb), jnp.asarray(d1), jnp.asarray(basis), jnp.asarray(m_smooth)
        sel_free = np.arange(ctx, ctx + w_len)

        def frame_terms(
            q: jax.Array, ref: dict[str, jax.Array], dt: jax.Array, e_sel: jax.Array, j_sel: jax.Array, pidx: jax.Array
        ) -> dict[str, jax.Array]:
            """The frame's cost and constraint rows on the selected degrees of freedom (e_sel [m, nv])."""
            ref = eng.preprocess(ref)
            tfs = robot.joint_to_world_transforms(q)
            jv, jw = robot._joint_jacobians(tfs)
            tf_f = tfs[frame_joints]
            e = jnp.concatenate(
                [
                    tf_f[:, :3, 3] - ref["frame_pos"],
                    jax.vmap(orientation_error_quat)(tf_f[:, :3, :3], ref["frame_rmat"]),
                ],
                axis=1,
            ).reshape(-1)
            wj = (wf[:, None] * jnp.concatenate([jv[frame_joints], jw[frame_joints]], axis=1).reshape(-1, nv)) @ e_sel.T
            out = {"H": wj.T @ wj, "g": wj.T @ (wf * e), "track": jnp.sum((wf * e) ** 2)}
            # velocity-level costs of the frame on its step from the previous frame (damping, root velocity, no-slip
            # and plant rows), on all degrees of freedom: 0.5 d' Qv d - bv' d
            qv, bv = jnp.diag(reg), jnp.zeros(nv, dtype=q.dtype)
            if root_w > 0:
                rv = ref["root_vel"] if "root_vel" in ref else jnp.zeros(3, dtype=q.dtype)
                qv = qv.at[jnp.arange(3), jnp.arange(3)].add(root_w)
                bv = bv.at[:3].add(root_w * rv * dt)
            if noslip is not None:
                rows, vdes, wts = noslip.linearize(q, ref, tfs, (jv, jw))
                wr = wts[:, None] * rows
                qv, bv = qv + wr.T @ wr, bv + wr.T @ (wts * vdes * dt)
            out["Qv"], out["bv"] = qv, bv
            gs, hs = [], []
            if k_fl:
                g, h = self._floor_h(tfs, jv, jw, s.floor_rows)
                gs.append(g @ e_sel.T)
                hs.append(h)
            if k_sc:
                g, h = self._sc_rows(tfs, jv, jw, k_sc, pidx)
                gs.append(g @ e_sel.T)
                hs.append(h - 1e-3 * s.qp_margin_mm)
            # joint limits of the tightest selected joints
            qa, lo, hi, fr = q[robot.nq_floating :][j_sel], q_min[j_sel], q_max[j_sel], free[j_sel]
            _, il = jax.lax.top_k(-jnp.where(fr, jnp.minimum(hi - qa, qa - lo), jnp.inf), k_lim)
            eye = jnp.eye(m, dtype=q.dtype)[nf + il]
            gs.append(jnp.concatenate([eye, -eye]))
            hs.append(jnp.concatenate([(hi - qa)[il], (qa - lo)[il]]))
            out["G"], out["h"] = jnp.concatenate(gs, axis=0), jnp.concatenate(hs, axis=0)
            return out

        def run(
            q_win: jax.Array,
            refs: dict[str, jax.Array],
            dt: jax.Array,
            slack_sc: jax.Array,
            slack_floor: jax.Array,
            v_cap_step: jax.Array,
            j_sel: jax.Array,
            pidx: jax.Array,
        ) -> dict[str, jax.Array]:
            """q_win [L, nq] (context frames fixed), refs: the frames dict [L, ...], slack_*: [L] how far the solved
            frame already violates the constraint (>= 0), v_cap_step: [L-1, n_act] allowed |joint step|, j_sel
            [m_j]: the actuated joints (0-based) the window may change, pidx [P]: the capsule pairs it sees."""
            e_sel = jnp.eye(nv, dtype=q_win.dtype)[jnp.concatenate([jnp.arange(nf), nf + j_sel])]  # [m, nv]

            def violation(qs: jax.Array) -> jax.Array:
                """The worst self-collision / floor violation (m) of the free frames beyond the solved frames'."""
                vals = jax.vmap(self._values_frame, in_axes=(0, None))(qs[sel_free], pidx)
                out = jnp.zeros((), dtype=qs.dtype)
                if "sc" in vals:
                    out = jnp.maximum(out, jnp.max(-vals["sc"] - slack_sc[sel_free]))
                if "floor" in vals:
                    out = jnp.maximum(out, jnp.max(-vals["floor"] - slack_floor[sel_free]))
                return out

            def one_iter(carry: Any, _: Any) -> tuple[Any, dict[str, jax.Array]]:
                q_cur, ws, v_cur = carry
                ft = jax.vmap(frame_terms, in_axes=(0, 0, None, None, None, None))(q_cur, refs, dt, e_sel, j_sel, pidx)
                dbar = jax.vmap(robot.difference)(q_cur[:-1], q_cur[1:])  # [L-1, nv]
                # cost in the coefficients c [K, m] (flattened k-major); tracking: sum_t xb[t,k] xb[t,l] H_t
                P = jnp.einsum("tk,tl,tij->kilj", xb_j, xb_j, ft["H"])
                g = jnp.einsum("tk,ti->ki", xb_j, ft["g"])
                # velocity-level costs of step t -> t+1 (the arriving frame's terms)
                qv = ft["Qv"][1:]
                qv_s = jnp.einsum("ai,tij,bj->tab", e_sel, qv, e_sel)
                P = P + jnp.einsum("tk,tl,tij->kilj", d1_j, d1_j, qv_s)
                g = (
                    g
                    + jnp.einsum("tk,ai,tij,tj->ka", d1_j, e_sel, qv, dbar)
                    - jnp.einsum("tk,ai,ti->ka", d1_j, e_sel, ft["bv"][1:])
                )
                # acceleration and jerk of every selected degree of freedom over the window
                a_bar = (dbar[1:] - dbar[:-1]) @ e_sel.T
                j_bar = a_bar[1:] - a_bar[:-1]
                P = P + m_smooth_j[:, None, :, None] * jnp.eye(m, dtype=P.dtype)[None, :, None, :]
                g = g + s.accel_weight * jnp.asarray(d2).T @ a_bar + s.jerk_weight * jnp.asarray(d3).T @ j_bar
                P = (
                    P
                    + s.step_weight
                    * jnp.asarray(xb.T @ xb)[:, None, :, None]
                    * jnp.eye(m, dtype=P.dtype)[None, :, None, :]
                )
                P, g = P.reshape(n, n), g.reshape(n)
                # constraints at the free frames: G_t x_t <= h_t + slack_t
                Gf, hf = ft["G"][sel_free], ft["h"][sel_free]
                slack_rows = jnp.concatenate(
                    [
                        jnp.broadcast_to(slack_floor[sel_free, None], (w_len, k_fl)),
                        jnp.broadcast_to(slack_sc[sel_free, None], (w_len, k_sc)),
                        jnp.zeros((w_len, 2 * k_lim), dtype=hf.dtype),
                    ],
                    axis=1,
                )
                G1 = jnp.einsum("trv,tk->trkv", Gf, basis_j)  # [W, r, K, m]
                h1 = hf + slack_rows
                # keep the tightest rows of each kind over the whole window (the QP's dual grows with its rows)
                gsel, hsel = [], []
                for lo, hi, r_win in (
                    (0, k_fl, s.window_floor_rows),
                    (k_fl, k_fl + k_sc, s.window_sc_rows),
                    (k_fl + k_sc, n_row_frame, s.window_limit_rows),
                ):
                    if hi <= lo or r_win <= 0:
                        continue
                    gk, hk = G1[:, lo:hi].reshape(-1, n), h1[:, lo:hi].reshape(-1)
                    if r_win >= len(hk):  # all of them (the per-frame closest rows)
                        gsel.append(gk)
                        hsel.append(hk)
                        continue
                    _, ik = jax.lax.top_k(-hk, r_win)
                    gsel.append(gk[ik])
                    hsel.append(hk[ik])
                # joint speed: |dbar + d1 c| <= cap for the tightest selected joints and steps of the window
                d_act, caps = dbar[:, nf + j_sel], v_cap_step[:, j_sel]
                sl_sp = jnp.minimum(caps - d_act, caps + d_act).reshape(-1)
                _, isp = jax.lax.top_k(-sl_sp, min(s.window_speed_rows, len(sl_sp)))
                st, jj = isp // m_j, isp % m_j
                Gs = (d1_j[st][:, :, None] * jnp.eye(m, dtype=P.dtype)[nf + jj][:, None, :]).reshape(-1, n)
                dsel, csel = d_act.reshape(-1)[isp], caps.reshape(-1)[isp]
                G = jnp.concatenate([*gsel, Gs, -Gs], axis=0)
                h = jnp.concatenate([*hsel, csel - dsel, csel + dsel])
                res = eqp.solve(
                    P,
                    g,
                    G,
                    h,
                    penalty=s.penalty,
                    eps_abs=s.qp_eps,
                    target_kappa=0.0,
                    ruiz=s.qp_ruiz,
                    method=s.qp_method,
                    max_iter=s.qp_max_iter or None,
                    warm_start=(jnp.zeros_like(g), jnp.zeros(0, dtype=g.dtype), ws) if s.qp_method != "ipm" else None,
                )
                x = (xb_j @ res.x.reshape(k_b, m)) @ e_sel  # [L, nv]
                # backtracking: the largest step (1, 1/2, 1/4, 1/8) that does not deepen the worst self-collision /
                # floor violation of the window (beyond the solved frames' own), so a step cannot jump through
                v_ok = jnp.maximum(v_cur, 0.5 * GUARD_TOL)
                step = lambda alpha: jax.vmap(lambda qq, xx: robot.integrate(qq, xx, alpha))(q_cur, x)  # noqa: E731

                def shorter(c: Any) -> Any:
                    alpha = 0.5 * c[0]
                    q_a = step(alpha)
                    return alpha, q_a, violation(q_a)

                q_one = step(1.0)
                _, q_new, v_new = jax.lax.while_loop(
                    lambda c: (c[2] > v_ok) & (c[0] > 0.125),
                    shorter,
                    (jnp.asarray(1.0, dtype=x.dtype), q_one, violation(q_one)),
                )
                return (q_new, res.z, v_new), {"track": ft["track"], "iters": res.iters}

            n_rows = (
                (min(s.window_floor_rows, w_len * k_fl) if k_fl else 0)
                + (min(s.window_sc_rows, w_len * k_sc) if k_sc else 0)
                + min(s.window_limit_rows, w_len * 2 * k_lim)
                + 2 * min(s.window_speed_rows, n_steps * m_j)
            )
            (q_out, _, _), hist = jax.lax.scan(
                one_iter, (q_win, jnp.zeros(n_rows, dtype=q_win.dtype), violation(q_win)), None, length=s.iterations
            )
            return {"q": q_out, "track0": hist["track"][0], "track": hist["track"][-1], "qp_iters": hist["iters"]}

        return run


def _chunked(fn: Any, x: Any, chunk: int = 256) -> dict[str, np.ndarray]:
    """``fn`` (a jitted vmapped kernel returning a dict) over the leading axis of ``x`` (an array or a dict of
    arrays) in fixed-size chunks, so it compiles once."""
    leaves = x if isinstance(x, dict) else {"_": x}
    t = len(next(iter(leaves.values())))
    parts = []
    for s in range(0, t, chunk):
        c = {k: np.asarray(v[s : s + chunk]) for k, v in leaves.items()}
        n = len(next(iter(c.values())))
        if n < chunk:
            c = {k: np.concatenate([v, np.repeat(v[-1:], chunk - n, axis=0)]) for k, v in c.items()}
        out = fn(c if isinstance(x, dict) else c["_"])
        parts.append({k: np.asarray(v)[:n] for k, v in out.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


_KERNELS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _kernels(eng: Any, settings: WindowRepairSettings) -> _Kernels:
    per = _KERNELS.setdefault(eng, {})
    if settings not in per:
        per[settings] = _Kernels(eng, settings)
    return per[settings]


def _rot_log(r: np.ndarray) -> np.ndarray:
    """Rotation vectors of rotation matrices ``[..., 3, 3]`` (angles below pi)."""
    v = np.stack([r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]], axis=-1)
    sin2 = np.linalg.norm(v, axis=-1)  # 2 sin(angle)
    ang = np.arctan2(sin2, r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1.0)
    f = np.where(sin2 > 1e-12, ang / np.maximum(sin2, 1e-300), 0.5)
    return v * f[..., None]


def link_jerks(p: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``p [T, L, 3]`` (m), ``r [T, L, 3, 3]`` -> position / rotation jerk ``[T, L]`` (mm / frame^3, deg / frame^3),
    centred, 0 at the ends."""
    t = len(p)
    jp, jr = np.zeros(p.shape[:2]), np.zeros(p.shape[:2])
    if t < 5:
        return jp, jr
    jp[1:-2] = 1e3 * np.linalg.norm(p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3], axis=-1)
    w = _rot_log(np.matmul(np.swapaxes(r[:-1], -1, -2), r[1:]))  # [T-1, L, 3] per-frame rotation in the link frame
    jr[1:-2] = np.degrees(np.linalg.norm(w[2:] - 2 * w[1:-1] + w[:-2], axis=-1))
    return jp, jr


class _ClipState:
    """The per-clip quantities of the detector and the guard, computed once and updated where a window is kept:
    link poses and jerks of the current trajectory, the targets' jerk thresholds, and the constraint values of the
    solved and the current trajectory (computed on demand: a self-collision distance costs more than a pose)."""

    def __init__(self, k: _Kernels, s: WindowRepairSettings, q_sol: np.ndarray, frames: dict[str, np.ndarray]) -> None:
        from scipy.ndimage import maximum_filter1d

        self.k, self.q_sol = k, q_sol
        self.tf = k.link_poses(q_sol)  # [T, links, 4, 4] of the current trajectory
        self.jp, self.jr = link_jerks(self.tf[..., :3, 3], self.tf[..., :3, :3])
        tp, tr = k.targets(frames)
        hp, hr = link_jerks(tp[:, k.ref_frame], tr[:, k.ref_frame])
        self.gp = s.detect_ratio * np.maximum(
            np.median(hp, axis=0, keepdims=True), maximum_filter1d(hp, 5, axis=0, mode="nearest")
        )
        self.gr = s.detect_ratio * np.maximum(
            np.median(hr, axis=0, keepdims=True), maximum_filter1d(hr, 5, axis=0, mode="nearest")
        )
        n = len(q_sol)
        self.keys = list(k.keys)
        self.base = {kk: np.full(n, np.nan) for kk in self.keys}  # of the solve
        self.cur = {kk: np.full(n, np.nan) for kk in self.keys}  # of the current trajectory
        self.have_base, self.have_cur = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)

    def base_at(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        need = idx[~self.have_base[idx]]
        if len(need):
            v = self.k.values(self.q_sol[need])
            for kk in self.keys:
                self.base[kk][need] = v[kk]
            self.have_base[need] = True
        return {kk: self.base[kk][idx] for kk in self.keys}

    def cur_at(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        need = idx[~self.have_cur[idx]]  # never repaired: the solve's values
        if len(need):
            v = self.base_at(need)
            for kk in self.keys:
                self.cur[kk][need] = v[kk]
            self.have_cur[need] = True
        return {kk: self.cur[kk][idx] for kk in self.keys}

    def keep(self, a: int, b: int, lo: int, tf: np.ndarray, vals: dict[str, np.ndarray]) -> None:
        """Window ``[a, b)`` repaired: its constraint values ``vals`` and the poses ``tf`` of frames from ``lo``."""
        self.tf[lo : lo + len(tf)] = tf
        for kk in self.keys:
            self.cur[kk][a:b] = vals[kk]
        self.have_cur[a:b] = True
        n = len(self.tf)
        s0, s1 = max(a - 3, 0), min(b + 3, n)  # the jerks of frames a - 2 .. b see the changed frames
        jp, jr = link_jerks(self.tf[s0:s1, :, :3, 3], self.tf[s0:s1, :, :3, :3])
        self.jp[s0 + 1 : s1 - 2], self.jr[s0 + 1 : s1 - 2] = jp[1:-2], jr[1:-2]


def _detect(
    k: _Kernels, s: WindowRepairSettings, q: np.ndarray, st: _ClipState, fps: float
) -> tuple[np.ndarray, np.ndarray]:
    """Pop frames of ``q`` and the per-frame, per-link pop score (jerk over its threshold, 0 where no pop)."""
    from scipy.ndimage import maximum_filter1d

    jp, jr = st.jp, st.jr
    pop = ((jp > st.gp) & (jp >= s.detect_mm)) | ((jr > st.gr) & (jr >= s.detect_deg))
    frame_pop = pop.any(axis=1)
    if s.causes == "constraint" and frame_pop.any():
        n = len(q)
        near = np.flatnonzero(maximum_filter1d(frame_pop.astype(np.int8), 5, mode="constant").astype(bool))
        joints = q[:, 7:]
        lo_ = np.maximum(near - 1, 0)
        vel = np.abs(joints[near] - joints[lo_]) * fps
        act = (vel >= 0.98 * k.v_cap[None]).any(axis=1) & (near > 0)
        act |= (((joints[near] <= k.q_min + 1e-3) | (joints[near] >= k.q_max - 1e-3)) & k.free).any(axis=1)
        if "sc" in st.keys:
            act |= st.cur_at(near)["sc"] < s.near_mm * 1e-3
        active = np.zeros(n, dtype=bool)
        active[near[act]] = True
        frame_pop &= maximum_filter1d(active.astype(np.int8), 5, mode="nearest").astype(bool)
    return np.flatnonzero(frame_pop), np.where(pop, np.maximum(jp / s.detect_mm, jr / s.detect_deg), 0.0)


def detect_pops(
    eng: Any, q: np.ndarray, frames: dict[str, np.ndarray], fps: float, settings: WindowRepairSettings | None = None
) -> np.ndarray:
    """The frames of the solved trajectory ``q`` [T, nq] where a link pops (see the module docstring); ``frames``
    is the engine's :meth:`frames` of the clip."""
    s = settings or WindowRepairSettings()
    k = _kernels(eng, s)
    q = np.asarray(q, dtype=np.float64)
    return _detect(k, s, q, _ClipState(k, s, q, frames), float(fps))[0]


def plan_windows(pops: np.ndarray, n_frames: int, settings: WindowRepairSettings) -> list[tuple[int, int, int, int]]:
    """``(a, b, first pop, last pop)``: ``[a, b)`` free-frame ranges of length ``2 half_window + 1``, one per
    cluster of pops (pops closer than a window share one), kept ``context`` frames inside the clip."""
    s, w = settings, 2 * settings.half_window + 1
    lo, hi = s.context, n_frames - s.context - w
    if hi < lo or not len(pops):
        return []
    out: list[tuple[int, int, int, int]] = []
    pops = np.sort(pops)
    i = 0
    while i < len(pops):
        j = i
        while j + 1 < len(pops) and pops[j + 1] - pops[i] <= w - 2 * max(2, s.half_window // 2):
            j += 1
        c = (pops[i] + pops[j]) // 2
        a = int(np.clip(c - (s.half_window if s.lead < 0 else s.lead), lo, hi))
        out.append((a, a + w, int(pops[i]), int(pops[j])))
        i = j + 1
    return out


def window_repair(
    eng: Any, result: LocomotionResult, frames: dict[str, np.ndarray], settings: WindowRepairSettings | None = None
) -> LocomotionResult:
    """Repair the pops of one solved clip (see the module docstring). ``eng`` is the
    :class:`~extreme_motion_retargeting.tasks.locomotion.engine.LocomotionRetargeter` that solved ``result``,
    ``frames`` its :meth:`frames` of the clip. Returns a new result with ``timing["window_repair_s"]`` and
    ``meta["window_repair"]`` (settings, windows found / kept / rejected and why)."""
    s = settings or WindowRepairSettings()
    t0 = time.perf_counter()
    k = _kernels(eng, s)
    q_sol = np.asarray(result.q, dtype=np.float64)
    fps, n = float(result.fps), len(q_sol)
    frames = {**frames, "fps": fps}
    q = q_sol.copy()
    w, L = 2 * s.half_window + 1, 2 * s.half_window + 1 + 2 * s.context
    stats: dict[str, Any] = {
        "settings": asdict(s),
        "frames": n,
        "pops": 0,
        "windows": 0,
        "kept": 0,
        "rejected": 0,
        "reasons": {},
        "kept_windows": [],
        "log": [],
    }
    c0_ = time.process_time()
    st = _ClipState(k, s, q_sol, frames)
    v_step = k.v_cap / fps
    steps_sol = np.abs(np.diff(q_sol[:, 7:], axis=0))
    stats["sqp_s"], stats["compile_s"] = 0.0, 0.0
    cpu = {"detect": 0.0, "start": 0.0, "sqp": 0.0, "guard": 0.0}  # process CPU time per step (s)
    done = np.zeros(n, dtype=bool)
    for _ in range(s.max_rounds):
        pops, link_score = _detect(k, s, q, st, fps)
        cpu["detect"] += time.process_time() - c0_
        if not stats["pops"]:
            stats["pops"] = int(len(pops))
        pops = pops[~done[pops]]
        wins = plan_windows(pops, n, s)
        if not wins:
            break
        # windows of one batch must not share frames (free or context); the others wait for the next round
        batch, last_end = [], -(10**9)
        for a, b, p0, p1 in wins:
            if a - s.context >= last_end:
                batch.append((a, b))
                last_end = b + s.context
                done[p0 : p1 + 1] = True
                done[a:b] = True
        for c0 in range(0, len(batch), s.batch):
            chunk = batch[c0 : c0 + s.batch]
            idx = [a - s.context for a, _ in chunk] + [chunk[0][0] - s.context] * (s.batch - len(chunk))
            c1 = time.process_time()
            starts = [_window_start(q[i : i + L], s, k, link_score[i : i + L].max(axis=0)) for i in idx]
            q_win, j_sel = np.stack([x[0] for x in starts]), np.stack([x[1] for x in starts])
            refs = {kk: np.stack([np.asarray(frames[kk])[i : i + L] for i in idx]) for kk in frames if kk != "fps"}
            bv = [st.base_at(np.arange(i, i + L)) for i in idx]
            sl = {
                kk: np.stack([np.maximum(0.0, -v[kk]) if kk in v else np.zeros(L) for v in bv])
                for kk in ("sc", "floor")
            }
            caps = np.stack([np.maximum(v_step[None], steps_sol[i : i + L - 1]) for i in idx])
            pidx = np.stack(
                [k.window_pairs(st.tf[i : i + L]) if k.sc is not None else np.zeros(1, dtype=np.int64) for i in idx]
            )
            args = (
                jnp.asarray(q_win),
                {kk: jnp.asarray(v) for kk, v in refs.items()},
                jnp.full(s.batch, 1.0 / fps),
                jnp.asarray(sl["sc"]),
                jnp.asarray(sl["floor"]),
                jnp.asarray(caps),
                jnp.asarray(j_sel),
                jnp.asarray(pidx),
            )
            cpu["start"] += time.process_time() - c1
            fn, c_s = k.sqp(L, args)
            stats["compile_s"] += c_s
            t1, c1 = time.perf_counter(), time.process_time()
            q_new = np.asarray(fn(*args)["q"])
            stats["sqp_s"] += time.perf_counter() - t1
            cpu["sqp"] += time.process_time() - c1
            c1 = time.process_time()
            for bi, (a, b) in enumerate(chunk):
                stats["windows"] += 1
                prev = q[a:b].copy()
                q[a:b] = q_new[bi, s.context : s.context + w]
                q[a:b, 7:] = np.where(k.free, np.clip(q[a:b, 7:], k.q_min, k.q_max), q[a:b, 7:])
                reason, new = _guard(k, q, q_sol, a, b, fps, st.base_at(np.arange(a, b)), s, st.tf)
                stats["log"].append([int(a), int(b), reason or "kept"])
                if reason:
                    q[a:b] = prev
                    stats["rejected"] += 1
                    key = reason.split(":")[0]
                    stats["reasons"][key] = stats["reasons"].get(key, 0) + 1
                    continue
                st.keep(a, b, max(a - s.context, 0), new["tf"], new["vals"])
                stats["kept"] += 1
                stats["kept_windows"].append([int(a), int(b)])
            cpu["guard"] += time.process_time() - c1
        c0_ = time.process_time()
    stats["cpu_s"] = cpu
    stats["changed_frames"] = int(np.any(np.abs(q - q_sol) > 0, axis=1).sum())
    dt_s = time.perf_counter() - t0 - stats["compile_s"]
    stats["repair_s"] = dt_s
    return LocomotionResult(
        robot=result.robot,
        fps=result.fps,
        q=q,
        joint_names=list(result.joint_names),
        root_link=result.root_link,
        timing={**result.timing, "window_repair_s": dt_s, "window_repair_compile_s": stats["compile_s"]},
        meta={**result.meta, "window_repair": stats},
    )


def _guard(
    k: _Kernels,
    cand: np.ndarray,
    q_sol: np.ndarray,
    a: int,
    b: int,
    fps: float,
    base_vals: dict[str, np.ndarray],  # of frames a..b-1
    s: WindowRepairSettings,
    tf_cur: np.ndarray,
) -> tuple[str, dict[str, Any]]:
    """('', what it computed) if the repaired window [a, b) of ``cand`` is acceptable, else (the reason, {})."""
    if not np.all(np.isfinite(cand[a:b])):
        return "nonfinite", {}
    j = cand[a:b, 7:]
    lim_new = np.maximum(np.maximum(k.q_min - j, j - k.q_max), 0.0) * k.free
    lim_old = np.maximum(np.maximum(k.q_min - q_sol[a:b, 7:], q_sol[a:b, 7:] - k.q_max), 0.0) * k.free
    if np.any(lim_new > lim_old + GUARD_TOL):
        return "joint_limit", {}
    lo, hi = a - 1, min(b + 1, len(cand))
    st_new = np.abs(np.diff(cand[lo:hi, 7:], axis=0))
    st_old = np.abs(np.diff(q_sol[lo:hi, 7:], axis=0))
    cap = k.v_cap / fps
    if np.any(np.maximum(st_new - cap, 0.0) > np.maximum(st_old - cap, 0.0) + GUARD_TOL):
        return "speed", {}
    lo, hi = max(a - s.context, 0), min(b + s.context, len(cand))
    tf_new = k.link_poses(cand[lo:hi])
    vals = k.values_np(tf_new[a - lo : b - lo])
    for key, v in vals.items():
        worse = np.minimum(base_vals[key], 0.0) - np.minimum(v, 0.0)
        if np.any(worse > GUARD_TOL):
            return f"{key}:{1e3 * worse.max():.2f}mm@{a + int(np.argmax(worse))}", {}
    # the window must be smoother than the current trajectory: its largest link jerk (over the threshold) went down
    tf_old = tf_cur[lo:hi]
    jn = np.maximum(
        *(
            x * f
            for x, f in zip(
                link_jerks(tf_new[..., :3, 3], tf_new[..., :3, :3]), (1 / s.detect_mm, 1 / s.detect_deg), strict=True
            )
        )
    ).max()
    jo = np.maximum(
        *(
            x * f
            for x, f in zip(
                link_jerks(tf_old[..., :3, 3], tf_old[..., :3, :3]), (1 / s.detect_mm, 1 / s.detect_deg), strict=True
            )
        )
    ).max()
    if jn > jo - JERK_TOL:
        return "not_smoother", {}
    return "", {"tf": tf_new, "vals": vals}


__all__ = ["WindowRepairSettings", "bspline_basis", "detect_pops", "link_jerks", "plan_windows", "window_repair"]
