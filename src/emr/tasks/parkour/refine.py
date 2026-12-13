"""Stage 3 of the parkour solver: whole-clip smoothing alternated with a projection onto the hard rows, and a
continuous penetration guard.

Each of ``passes`` rounds, from stage 2's trajectory:

1. :func:`smooth`: one banded solve over the clip (``scipy.linalg.solveh_banded``, the pattern of the HOI body
   refine) for a tangent displacement ``d_t`` of every frame's pose that minimises the acceleration of the
   trajectory against staying at the round's start, while the contact points of every active anchor are held where
   the round's start put them (their Jacobians there)::

       min  sum_t |a_t + d_{t-1} - 2 d_t + d_{t+1}|_L^2  +  sum_t d_t' (H + anchor J_t' J_t) d_t

   (``L``: ``accel`` on the joints, ``accel * root`` on the root; ``H``: ``hold`` on the joints, ``hold * hold_root``
   on the root; the root's translation counted with ``POS_SCALE``). The root held more firmly than the joints (here
   and in the projection) keeps a landing sharp: with the feet on their anchors, a smoothed knee or a contact row
   would otherwise carry the body off its path;
2. projection: the smoothed poses go through the stage 2 SQP again (:class:`~.solver.FrameSolver`: the same hard
   rows and exact merit, the root's pace, the contact rows) with a pull to the smoothed pose (``prox``) in place of
   the interaction mesh, the bones, the root path, the trunk orientation and the posture prior, whose
   frame-to-frame changes the smoothing has just taken out. Each frame starts from the smoothed pose or from its
   last feasible pose (stage 2's, then the last projection's), whichever has the lower merit, so that a smoothed
   pose deep in the terrain is approached from the side where the rows hold. The projection's correction of the
   smoothed pose is itself kept smooth: the motion rows of :func:`~.costs.residuals` act on its step
   (``couple_vel``) and the change of its step (``couple``), on the joints and the root (``couple_root``). Without
   them the projection of each frame on its own brings back the chatter of the contact and terrain rows that
   switch on and off from frame to frame (and with the plain joint step in their place, the projection undoes the
   smoothing).

Then :func:`guard`: the true penetration of every frame and the swept penetration between frames (``substeps``
poses in between, the evaluation's interpolation) of the result against stage 2's, on the robot's dense visual
meshes and with the terrain's edges in their hulls (:func:`dense_depth`, what the evaluation measures),
the root's pace and the capsules' clearance: a frame where the penetration grew by more than ``guard_tol``, that
left the pace stage 2 kept, whose capsules came closer, or whose last projection left a hard row short by more than
``flag_tol``, is moved part of the way back to stage 2's pose. The share ``alpha`` that stays refined dips there
and returns to 1 along a raised-cosine ramp of ``blend_frames`` frames on either side (no seam), and is lowered step
by step until no frame is worse.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from emr.tasks.parkour.config import RefineSpec

POS_SCALE = 25.0  # weight of the root translation against angles: 1 m counts as 5 rad


def _fk(engine: Any, q: np.ndarray, chunk: int = 128) -> np.ndarray:
    """``[T, nj, 4, 4]`` joint frames of ``q [T, nq]``."""
    import jax
    import jax.numpy as jnp

    if not hasattr(engine, "_fk_kernel"):
        engine._fk_kernel = jax.jit(jax.vmap(engine.model.robot.joint_to_world_transforms))
    out = []
    for s in range(0, len(q), chunk):
        c = q[s : s + chunk]
        pad = np.concatenate([c, np.repeat(c[-1:], chunk - len(c), axis=0)]) if len(c) < chunk else c
        out.append(np.asarray(engine._fk_kernel(jnp.asarray(pad)))[: len(c)])
    return np.concatenate(out)


def envelope_depth(engine: Any, terrain: Any, q: np.ndarray) -> np.ndarray:
    """``[T]`` the depth of the deepest envelope point inside the terrain per pose (m; 0: none inside). A point is
    inside when it is below the surface at its ``xy``; its depth is the exact distance to the terrain mesh."""
    st = engine.solver.statics
    depth = np.zeros(len(q))
    step = 64
    for s in range(0, len(q), step):
        tfs = _fk(engine, q[s : s + step])[:, st.env_joint]
        pw = tfs[..., :3, 3] + np.einsum("tpab,pb->tpa", tfs[..., :3, :3], st.env_pts)
        below = pw[..., 2] < terrain.height(pw[..., :2])
        if below.any():
            phi = terrain.sdf(pw[below], window=3)[0]
            d = np.zeros(pw.shape[:2])
            d[below] = np.maximum(-phi, 0.0)
            depth[s : s + step] = d.max(axis=1)
    return depth


def dense_depth(engine: Any, terrain: Any, q: np.ndarray) -> np.ndarray:
    """``[T]`` per pose the deepest penetration of the robot's dense visual meshes (the evaluation's
    :func:`~emr.eval.parkour.mesh_penetration`) and of the terrain's edges in the meshes'
    hulls (:func:`~emr.eval.parkour.edge_penetration`), m. The solver's envelope points do not
    cover every protrusion of a link's mesh: the guard measures what the evaluation measures."""
    from emr.eval.parkour import edge_penetration, mesh_penetration, robot_surface
    from emr.geometry.terrain import segment_terrain

    if not len(q):
        return np.zeros(0)
    surface = robot_surface(engine.model.name)
    cache = engine.__dict__.setdefault("_edge_points", {})
    key = id(terrain)
    if key not in cache:
        from scipy.spatial import cKDTree

        seg = segment_terrain(terrain)
        cache.clear()
        pts_e = (
            np.concatenate([seg.convex_edges, seg.corners]).reshape(-1, 3)
            if len(seg.convex_edges)
            else np.zeros((0, 3))
        )
        cache[key] = (pts_e, cKDTree(pts_e) if len(pts_e) else None)
    pts_e, tree_e = cache[key]
    poses = surface.pose(q, engine.model.joint_names)
    depth = mesh_penetration(surface, terrain, poses["geom_pos"], poses["geom_mat"])["depth"]
    if len(pts_e):
        depth = np.maximum(
            depth, edge_penetration(surface, pts_e, poses["geom_pos"], poses["geom_mat"], tree=tree_e)["depth"]
        )
    return depth


def swept_depth(engine: Any, terrain: Any, q: np.ndarray, substeps: int) -> np.ndarray:
    """``[T]`` per frame the deepest penetration at the frame and at the ``substeps - 1`` poses between it and each
    of its neighbours (the evaluation's interpolation)."""
    from emr.eval.parkour import interpolate_configurations

    depth = envelope_depth(engine, terrain, q)
    if substeps > 1 and len(q) > 1:
        sub = interpolate_configurations(q, substeps)
        d = envelope_depth(engine, terrain, sub).reshape(len(q) - 1, -1).max(axis=1)
        depth[:-1] = np.maximum(depth[:-1], d)
        depth[1:] = np.maximum(depth[1:], d)
    return depth


def tangent_accel(q: np.ndarray) -> np.ndarray:
    """``[T, nv]`` second difference of a trajectory in the tangent space (0 at the ends): root translation, root
    rotation in the body frame (``log(R_t' R_{t+1}) - log(R_{t-1}' R_t)``) and joints."""
    from scipy.spatial.transform import Rotation

    t_len = len(q)
    a = np.zeros((t_len, q.shape[1] - 1))
    if t_len < 3:
        return a
    a[1:-1, :3] = q[:-2, :3] - 2 * q[1:-1, :3] + q[2:, :3]
    a[1:-1, 6:] = q[:-2, 7:] - 2 * q[1:-1, 7:] + q[2:, 7:]
    r = Rotation.from_quat(q[:, 3:7], scalar_first=True)
    w = (r[:-1].inv() * r[1:]).as_rotvec()
    a[1:-1, 3:6] = w[1:] - w[:-1]
    return a


def _anchor_jacobians(engine: Any, q: np.ndarray, chunk: int = 64) -> np.ndarray:
    """``[T, 4, 12, nv]`` Jacobians of the four contact points of each effector at ``q``."""
    import jax
    import jax.numpy as jnp
    from frax.utils.spatial_utils import point_jacobians

    if not hasattr(engine, "_anchor_jac_kernel"):
        robot, st = engine.model.robot, engine.solver.statics
        ej = jnp.asarray(st.eff_joint)
        corners_local = jnp.asarray(st.eff_corners)
        nv = int(robot.nv)

        def corners_jac(x: Any) -> Any:
            tfs = robot.joint_to_world_transforms(x)
            jv, jw = robot._joint_jacobians(tfs)
            te = tfs[ej]
            r_cor = jnp.einsum("eab,ekb->eka", te[:, :3, :3], corners_local)
            return point_jacobians(
                jnp.broadcast_to(jv[ej][:, None], (4, 4, 3, nv)).reshape(16, 3, nv),
                jnp.broadcast_to(jw[ej][:, None], (4, 4, 3, nv)).reshape(16, 3, nv),
                r_cor.reshape(16, 3),
            ).reshape(4, 12, nv)

        engine._anchor_jac_kernel = jax.jit(jax.vmap(corners_jac))
    out = []
    for s in range(0, len(q), chunk):
        c = q[s : s + chunk]
        pad = np.concatenate([c, np.repeat(c[-1:], chunk - len(c), axis=0)]) if len(c) < chunk else c
        out.append(np.asarray(engine._anchor_jac_kernel(jnp.asarray(pad)))[: len(c)])
    return np.concatenate(out)


def smooth(engine: Any, q: np.ndarray, on: np.ndarray, spec: RefineSpec) -> np.ndarray:
    """The smoothed trajectory (module docstring, step 1). ``on [T, 4]``: the effectors in contact."""
    from scipy.linalg import solveh_banded

    t_len, n = len(q), q.shape[1] - 1
    w = np.ones(n)
    w[:3] = POS_SCALE
    lam = spec.accel * w
    lam[:6] *= spec.root
    hold = spec.hold * w
    hold[:6] *= spec.hold_root
    acc = tangent_accel(q)
    jac = _anchor_jacobians(engine, q)
    blocks = np.repeat(np.diag(hold)[None], t_len, axis=0)
    for e in range(on.shape[1]):
        t_on = np.flatnonzero(on[:, e])
        blocks[t_on] += spec.anchor * np.einsum("tki,tkj->tij", jac[t_on, e], jac[t_on, e])
    ab = np.zeros((2 * n + 1, t_len * n))
    for k in range(n):  # lower band of the dense blocks
        ab[: n - k, k::n] += blocks[:, k:, k].T
    rhs = np.zeros((t_len, n))
    ar = np.arange(n)
    coef = (1.0, -2.0, 1.0)
    for k in range(1, t_len - 1):
        for i in range(3):
            ti = k - 1 + i
            rhs[ti] += -lam * coef[i] * acc[k]
            for j in range(i + 1):
                tj = k - 1 + j  # tj <= ti: the lower triangle
                ab[(ti - tj) * n, tj * n + ar] += lam * coef[i] * coef[j]
    d = solveh_banded(ab, rhs.reshape(-1), lower=True, check_finite=False).reshape(t_len, n)
    return retract_offset(engine, q, d)


def accel_rms(q: np.ndarray, fps: float) -> float:
    """RMS joint acceleration (rad/s^2) of a trajectory."""
    a = tangent_accel(q)[1:-1, 6:] * fps * fps
    return float(np.sqrt(np.mean(a * a))) if len(a) else 0.0


def out_of_pace(engine: Any, frames: dict[str, np.ndarray], q: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """``[T]`` bool: the frames at either end of a step in which the pelvis ends farther than the frame's
    ``step_cap`` from where the root path's own step (``step_ref``) carries it: the pace stage 2 keeps."""
    import jax
    import jax.numpy as jnp

    fn = getattr(engine, "_pelvis_fn", None)
    if fn is None:
        st, robot = engine.solver.statics, engine.model.robot
        j, off = int(st.kp_joint[0]), jnp.asarray(st.kp_off[0])

        def pelvis(x: Any) -> Any:
            tf = robot.joint_to_world_transforms(x)[j]
            return tf[:3, 3] + tf[:3, :3] @ off

        fn = engine._pelvis_fn = jax.jit(jax.vmap(pelvis))
    p = np.asarray(fn(jnp.asarray(q)))
    d = np.linalg.norm(p[1:] - p[:-1] - np.asarray(frames["step_ref"])[1:], axis=-1)
    over = d > np.asarray(frames["step_cap"])[1:] + tol
    out = np.zeros(len(q), dtype=bool)
    out[1:] |= over
    out[:-1] |= over
    return out


def blend(q_a: np.ndarray, q_b: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Per frame ``q_a`` moved the share ``alpha [T]`` of the way to ``q_b`` (root rotation along the geodesic)."""
    from scipy.spatial.transform import Rotation

    al = np.asarray(alpha, dtype=np.float64)[:, None]
    out = q_a + al * (q_b - q_a)
    ra = Rotation.from_quat(q_a[:, 3:7], scalar_first=True)
    rel = (ra.inv() * Rotation.from_quat(q_b[:, 3:7], scalar_first=True)).as_rotvec()
    out[:, 3:7] = (ra * Rotation.from_rotvec(al * rel)).as_quat(scalar_first=True)
    return out


def ramp(target: np.ndarray, width: float) -> np.ndarray:
    """``alpha [T]`` at most ``target [T]`` everywhere, back to 1 along a raised cosine over ``width`` frames on
    either side of every frame where ``target`` is below 1: ``min_s target_s + (1 - target_s) g(|t - s| / width)``
    with ``g(x) = (1 - cos(pi x)) / 2`` below 1 (no seam where a frame is taken back)."""
    t_len = len(target)
    out = np.minimum(np.asarray(target, dtype=np.float64), 1.0)
    width = max(float(width), 1.0)
    r = int(np.ceil(width))
    g = 0.5 - 0.5 * np.cos(np.pi * np.minimum(np.arange(r + 1) / width, 1.0))
    for s in np.flatnonzero(out < 1.0):
        lo, hi = max(s - r, 0), min(s + r + 1, t_len)
        dist = np.abs(np.arange(lo, hi) - s)
        out[lo:hi] = np.minimum(out[lo:hi], target[s] + (1.0 - target[s]) * g[dist])
    return out


class _Swept:
    """The swept depth of a trajectory (:func:`dense_depth` at the frames and at the ``substeps - 1`` poses between
    neighbours, the evaluation's interpolation) kept per frame and per interval, so that a change of a few frames is
    checked on those frames and their two intervals only."""

    def __init__(self, engine: Any, terrain: Any, q: np.ndarray, substeps: int) -> None:
        self.engine, self.terrain, self.substeps = engine, terrain, int(substeps)
        self.frame = dense_depth(engine, terrain, q)
        self.gap = np.zeros(max(len(q) - 1, 0))
        if self.substeps > 1 and len(q) > 1:
            self.gap = self._gaps(q, np.arange(len(q) - 1))

    def _gaps(self, q: np.ndarray, idx: np.ndarray) -> np.ndarray:
        from emr.eval.parkour import interpolate_configurations

        out = np.zeros(len(idx))
        # (each run of consecutive intervals in one call)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []
        k = 0
        for run in runs:
            seg = q[run[0] : run[-1] + 2]
            sub = interpolate_configurations(seg, self.substeps)
            d = dense_depth(self.engine, self.terrain, sub).reshape(len(seg) - 1, -1).max(axis=1)
            out[k : k + len(run)] = d
            k += len(run)
        return out

    def update(self, q: np.ndarray, frames: np.ndarray) -> None:
        """Recompute the frames ``frames`` and the intervals on either side of them."""
        frames = np.unique(frames)
        if not len(frames):
            return
        self.frame[frames] = dense_depth(self.engine, self.terrain, q[frames])
        if self.substeps > 1 and len(q) > 1:
            gaps = np.unique(np.concatenate([frames - 1, frames]))
            gaps = gaps[(gaps >= 0) & (gaps < len(q) - 1)]
            self.gap[gaps] = self._gaps(q, gaps)

    def depth(self) -> np.ndarray:
        out = self.frame.copy()
        if len(self.gap):
            out[:-1] = np.maximum(out[:-1], self.gap)
            out[1:] = np.maximum(out[1:], self.gap)
        return out


def retract_offset(engine: Any, q: np.ndarray, d: np.ndarray) -> np.ndarray:
    """``q`` moved by the tangent step ``d [T, nv]`` (root translation, root rotation in ``q``'s frame, joints),
    joints clipped to their limits."""
    from scipy.spatial.transform import Rotation

    out = q.copy()
    out[:, :3] += d[:, :3]
    rot = Rotation.from_quat(q[:, 3:7], scalar_first=True) * Rotation.from_rotvec(d[:, 3:6])
    out[:, 3:7] = rot.as_quat(scalar_first=True)
    out[:, 7:] = np.clip(q[:, 7:] + d[:, 6:], engine.solver.q_min, engine.solver.q_max)
    return out


def _self_distance(engine: Any, q: np.ndarray) -> np.ndarray:
    fn = getattr(engine, "self_distance", None)
    return np.full(len(q), np.inf) if fn is None else np.asarray(fn(q))


def guard(
    engine: Any,
    frames: dict[str, np.ndarray],
    terrain: Any,
    q_safe: np.ndarray,
    q: np.ndarray,
    flagged: np.ndarray,
    spec: RefineSpec,
    base: np.ndarray,
    pace_base: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """The guard of the module docstring: ``q`` moved back towards the safe trajectory ``q_safe`` where it is worse
    than ``base`` (the swept depth allowed per frame, plus ``guard_tol``), leaves the pace where ``pace_base`` did
    not, or brings capsules closer than allowed (the safe trajectory's own closest approach where that is closer).
    ``flagged [T]``: frames that go back to ``q_safe`` in any case. Returns the guarded trajectory, its share
    ``alpha [T]`` of ``q``, its swept depth and the count of frames first found worse for each reason."""
    t_len = len(q_safe)
    self_tol = 0.001
    self_base = np.minimum(_self_distance(engine, q_safe), 0.0) - self_tol
    target = np.where(flagged, 0.0, 1.0)
    alpha = ramp(target, spec.blend_frames)
    out = blend(q_safe, q, alpha) if (alpha < 1.0).any() else q.copy()
    sw = _Swept(engine, terrain, out, spec.substeps)
    reasons: dict[str, int] = {}
    for it in range(max(int(spec.guard_passes), 1) + t_len):
        pen = sw.depth() > base + spec.guard_tol
        pace = out_of_pace(engine, frames, out, spec.pace_tol) & ~pace_base
        close = _self_distance(engine, out) < self_base
        if it == 0:
            reasons = {"flagged": int(flagged.sum()), "penetration": int(pen.sum()), "pace": int(pace.sum()),
                       "self": int(close.sum())}  # fmt: skip
        worse = (pen | pace | close) & (alpha > 0.0)
        if not worse.any():
            break
        # the worse frames and their neighbours (the intervals they share) go a step further back: to half their
        # share, to none once that is small or after guard_passes steps (a frame and its neighbours at none are
        # the safe trajectory's: the loop ends)
        grow = worse.copy()
        grow[1:] |= worse[:-1]
        grow[:-1] |= worse[1:]
        cut = np.where((alpha[grow] > 0.13) & (it < spec.guard_passes), 0.5 * alpha[grow], 0.0)
        target[grow] = np.minimum(target[grow], cut)
        new = ramp(target, spec.blend_frames)
        changed = np.flatnonzero(np.abs(new - alpha) > 1e-12)
        alpha = new
        out = blend(q_safe, q, alpha)
        sw.update(out, changed)
    return out, alpha, sw.depth(), reasons


def _projection_frames(frames: dict[str, np.ndarray], spec: RefineSpec, velocity: float) -> dict[str, np.ndarray]:
    """The per-frame arrays of the projection (module docstring, step 2; the smoothed poses are set per round)."""
    t_len = len(frames["A"])
    proj = dict(frames)
    for k in ("A", "C", "K", "root_w", "bone_w", "swing_w"):
        proj[k] = np.zeros_like(np.asarray(frames[k], dtype=np.float64))
    proj["trunk_w"] = np.zeros(t_len)
    proj["post_w"] = np.zeros(t_len)
    proj["prox_w"] = np.full(t_len, spec.prox)
    proj["prox_root"] = np.full(t_len, spec.hold_root)
    proj["vel_w"] = np.concatenate([[0.0], np.full(t_len - 1, spec.couple_vel / max(velocity, 1e-12))])
    proj["acc_w"] = np.concatenate([np.zeros(min(2, t_len)), np.full(max(t_len - 2, 0), spec.couple)])
    proj["couple_root"] = np.full(t_len, spec.couple_root)
    proj["acc_root"] = np.full(t_len, spec.couple_root)
    proj["use_init"] = np.ones(t_len, dtype=bool)
    proj["max_iters"] = np.full(t_len, spec.iters, dtype=np.int32)
    return proj


def refine(
    engine: Any, prepared: dict[str, Any], q2: np.ndarray
) -> tuple[np.ndarray, dict[str, Any], dict[str, float]]:
    """Stage 3 of a solved clip: the refined ``q``, its statistics and the timing (``compile_s``: the share of the
    projection that was compilation, 0 here as the kernel is stage 2's)."""
    spec: RefineSpec = engine.config.refine
    frames, terrain = prepared["frames"], prepared["terrain"]
    t_len = len(q2)
    fps = float(engine.config.fps)
    on = np.asarray(frames["on"], dtype=bool)
    proj = _projection_frames(frames, spec, engine.config.weights.velocity)
    timing = {"smooth_s": 0.0, "project_s": 0.0, "guard_s": 0.0}
    q = feasible = q2
    flagged = np.zeros(t_len, dtype=bool)
    passes = max(int(spec.passes), 1)
    for _ in range(passes):
        t0 = time.perf_counter()
        target = smooth(engine, q, on, spec)
        timing["smooth_s"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        proj["q_tgt"] = target
        proj["q_tgt1"] = np.concatenate([target[:1], target[:-1]])
        proj["q_tgt2"] = np.concatenate([target[:1], target[:1], target[:-2]])[:t_len]
        proj["q_alt"] = feasible
        q, stats, _ = engine.solver.solve(proj, terrain, target[0])
        timing["project_s"] += time.perf_counter() - t0
        flagged = stats["violation_max"] > spec.flag_tol  # (the last projection's)
        feasible = np.where(flagged[:, None], feasible, q)
    t0 = time.perf_counter()
    base = _Swept(engine, terrain, q2, spec.substeps).depth()
    pace2 = out_of_pace(engine, frames, q2)  # (stage 2's own frames at the cap's edge are not the refinement's)
    out, alpha, depth, why = guard(engine, frames, terrain, q2, q, flagged, spec, base, pace2)
    timing["guard_s"] += time.perf_counter() - t0
    info = {
        "enabled": True,
        "passes": passes,
        "accel_rms_before": accel_rms(q2, fps),
        "accel_rms_after": accel_rms(out, fps),
        "reverted_frames": int(np.sum(alpha < 1.0)),
        "stage2_frames": int(np.sum(alpha <= 0.0)),
        "alpha_mean": float(alpha.mean()),
        "guard_reasons": why,
        "projection_infeasible_frames": int(flagged.sum()),
        "swept_envelope_max_mm_before": float(base.max() * 1e3),
        "swept_envelope_max_mm_after": float(depth.max() * 1e3),
        **timing,
    }
    return out, info, {"compile_s": 0.0}


__all__ = [
    "accel_rms",
    "blend",
    "dense_depth",
    "envelope_depth",
    "guard",
    "out_of_pace",
    "ramp",
    "refine",
    "retract_offset",
    "smooth",
    "swept_depth",
    "tangent_accel",
]
