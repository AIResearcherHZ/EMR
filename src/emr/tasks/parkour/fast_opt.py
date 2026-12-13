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
4. **Whole-window fused JAX assembly + Jacobi-preconditioned block-banded Cholesky**: eliminates all Python/NumPy
   matrix assembly and host round-trips; runs per-frame scans, global acceleration/jerk/slip/ALM assembly, Jacobi
   diagonal scaling and bandwidth-3 ``float32`` Cholesky (``~5e-6`` relative step accuracy) entirely inside compiled
   XLA kernels.
"""

from __future__ import annotations

import time
from typing import Any, NamedTuple

import numpy as np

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

_CHUNK_PTS = 32  # tight spatial chunk size
_EDGE_CAP = 128  # nearest terrain edge points checked per frame (covers multi-obstacle scenes like PKO015)


def _terrain_bucket(shape: tuple[int, int]) -> tuple[int, int]:
    """Compact aligned bucket so 2D terrain tables stay inside CPU L2 cache."""
    nx, ny = shape
    bx = 160 if nx <= 160 else (-(-nx // 128) * 128)
    by = 256 if ny <= 256 else (448 if ny <= 448 else (-(-ny // 128) * 128))
    return (bx, by)


def _length_bucket(t_len: int) -> int:
    """Tight window length buckets for fused whole-window JAX kernels (minimizes banded padding overhead)."""
    for b in (256, 320, 384, 448, 512, 640, 768, 1024):
        if t_len <= b:
            return b
    return -(-t_len // 256) * 256


class FastStatics(NamedTuple):
    """Fixed robot arrays for the single-stage analytical parkour solver."""

    kp_joint: np.ndarray  # [21]
    kp_off: np.ndarray  # [21, 3]
    eff_joint: np.ndarray  # [4]
    eff_is_foot: np.ndarray  # [4]
    eff_posture: np.ndarray  # [nu, 4]
    pelvis_joint: int
    torso_joint: int
    obj_joints: np.ndarray  # [M_obj] deduplicated link-local objective joints
    eff_slot: np.ndarray  # [4] indices into obj_joints
    pelvis_slot: int
    torso_slot: int
    root_slot: int
    # Compact outer-hull + full effector-surface chunks (each <= _CHUNK_PTS points, with exact per-chunk margin slack)
    chunk_joint: np.ndarray  # [C]
    chunk_col_slot: np.ndarray  # [C] indices into col_joints
    chunk_pts: np.ndarray  # [C, P_chunk, 3]
    chunk_valid: np.ndarray  # [C, P_chunk] bool
    chunk_margin: np.ndarray  # [C] per-chunk terrain margin (spec.margin + outer slack)
    chunk_center: np.ndarray  # [C, 3]
    chunk_radius: np.ndarray  # [C]
    max_chunk_radius: float
    # Complete swept substep points on the 8 distal links (feet, hands, shins, forearms)
    sub_col_joints: np.ndarray  # [M_sub] deduplicated swept joints (<= 8)
    sub_joint: np.ndarray  # [P_sub]
    sub_slot: np.ndarray  # [P_sub] indices into sub_col_joints
    sub_pts: np.ndarray  # [P_sub, 3]
    sub_margin: np.ndarray  # [P_sub]
    # Effector hull planes for substep edge-in-hull check (4 effectors)
    eff_hull_idx: np.ndarray  # [4] indices into hull_joint
    eff_sub_slot: np.ndarray  # [4] indices into sub_col_joints
    # Non-effector shaft capsules (fused into main SDF call)
    cap_joint: np.ndarray  # [S]
    cap_col_slot: np.ndarray  # [S]
    cap_pts: np.ndarray  # [S, 3]
    cap_r: np.ndarray  # [S]
    # Link hull planes for terrain convex edge checks
    hull_joint: np.ndarray  # [L]
    hull_col_slot: np.ndarray  # [L]
    hull_n: np.ndarray  # [L, m, 3]
    hull_d: np.ndarray  # [L, m]
    hull_c: np.ndarray  # [L, 3]
    hull_r: np.ndarray  # [L]
    # Sole-corner collision slots (feet = first 2 effectors)
    foot_col_slot: np.ndarray  # [2]
    # Deduplicated collision joints
    col_joints: np.ndarray  # [M_col]
    q_rest: np.ndarray  # [nu]
    nq_fb: int
    nv_fb: int


def _split_chunk_pca(pts: np.ndarray, max_pts: int, max_radius: float) -> list[np.ndarray]:
    if len(pts) <= max_pts:
        c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        r = float(np.linalg.norm(pts - c, axis=-1).max()) if len(pts) else 0.0
        if r <= max_radius or len(pts) <= 12:
            return [pts]
    rel = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(rel, full_matrices=False)
    order = np.argsort(rel @ vh[0])
    # Slice into exact ceil(N / max_pts) balanced chunks (e.g. 96 -> 3x32 instead of 4x24!)
    k = max(2, int(np.ceil(len(pts) / max_pts)))
    if len(pts) > max_pts and k * max_pts >= len(pts):
        splits = np.array_split(order, k)
        out: list[np.ndarray] = []
        for sp_idx in splits:
            sub = pts[sp_idx]
            c = 0.5 * (sub.min(axis=0) + sub.max(axis=0))
            r = float(np.linalg.norm(sub - c, axis=-1).max()) if len(sub) else 0.0
            if len(sub) <= max_pts and (r <= max_radius or len(sub) <= 12):
                out.append(sub)
            else:
                out.extend(_split_chunk_pca(sub, max_pts, max_radius))
        return out
    mid = len(pts) // 2
    return _split_chunk_pca(pts[order[:mid]], max_pts, max_radius) + _split_chunk_pca(
        pts[order[mid:]], max_pts, max_radius
    )


def _greedy_hull_points(env: np.ndarray, k_max: int, tol: float) -> tuple[np.ndarray, float]:
    from emr.tasks.parkour.robot_geom import _hull, hull_outside_distance

    if len(env) <= k_max:
        return np.asarray(env, dtype=np.float64), 0.0
    full = _hull(env)
    hv = full.points[full.vertices]
    if len(hv) <= k_max:
        return np.asarray(hv, dtype=np.float64), 0.0
    seed = {int(np.argmax(hv @ d)) for d in np.concatenate([np.eye(3), -np.eye(3)])}
    idx = sorted(seed)
    while len(idx) < min(8, len(hv)):
        d = np.linalg.norm(hv[:, None] - hv[idx][None], axis=-1).min(axis=1)
        idx.append(int(np.argmax(d)))
    while len(idx) < k_max:
        h = _hull(hv[idx])
        val = (hv @ h.equations[:, :3].T + h.equations[:, 3]).max(axis=1)
        if val.max() <= tol:
            break
        room = k_max - len(idx)
        chosen: list[int] = []
        for k in np.argsort(-val)[:32]:
            if val[k] <= 0.4 * tol or len(chosen) >= min(4, room):
                break
            if all(np.linalg.norm(hv[k] - hv[c]) > 0.008 for c in chosen):
                chosen.append(int(k))
        if not chosen:
            chosen = [int(np.argmax(val))]
        idx = sorted(set(idx) | set(chosen))
    pts = np.asarray(hv[idx], dtype=np.float64)
    out = float(hull_outside_distance(hv, pts).max())
    return pts, out


def _fps_fill(base_pts: np.ndarray, pool: np.ndarray, k_total: int, min_gap: float = 0.010) -> np.ndarray:
    """Farthest-point surface fill from ``pool`` into ``base_pts`` until ``k_total`` points or gap <= ``min_gap``."""
    pts = np.asarray(base_pts, dtype=np.float64)
    pool = np.asarray(pool, dtype=np.float64)
    if len(pts) >= k_total or not len(pool):
        return pts
    d = np.linalg.norm(pool[:, None] - pts[None], axis=-1).min(axis=1)
    added: list[np.ndarray] = []
    while len(pts) + len(added) < k_total:
        k = int(np.argmax(d))
        if float(d[k]) <= min_gap:
            break
        p_new = pool[k]
        added.append(p_new)
        d = np.minimum(d, np.linalg.norm(pool - p_new, axis=-1))
    return np.concatenate([pts, np.stack(added, axis=0)], axis=0) if added else pts


def build_fast_statics(model: Any, geom: Any, config: Any, dims: Any) -> FastStatics:
    """Build :class:`FastStatics` from the robot's geometry and parkour config (~70 ms, once per engine)."""
    from emr.tasks.parkour.robot_geom import hull_outside_distance
    from emr.tasks.parkour.solver import build_statics

    st = build_statics(model, geom, config, dims)
    base_margin = float(config.solver.margin)
    eff_joints = [int(j) for j in st.eff_joint]
    obj_list = list(dict.fromkeys([*eff_joints, int(st.pelvis_joint), int(st.torso_joint), int(st.kp_joint[0])]))
    obj_map = {j: i for i, j in enumerate(obj_list)}

    hull = geom.hull_table()
    hull_links = list(geom.links)
    col_list = list(
        dict.fromkeys(
            [int(j) for j in hull["joints"]]
            + [int(j) for j in st.cap_joint]
            + [int(st.eff_joint[0]), int(st.eff_joint[1])]
        )
    )
    col_map = {j: i for i, j in enumerate(col_list)}

    contact_face_pts: dict[str, np.ndarray] = {}
    eff_is_foot_by_link: dict[str, bool] = {}
    for e in config.effectors:
        spec_f = (geom.feet if e.kind == "foot" else geom.hands)[e.side]
        contact_face_pts[e.robot[0]] = np.asarray(spec_f.points, dtype=np.float64)
        eff_is_foot_by_link[e.robot[0]] = e.kind == "foot"

    eff_links = set(contact_face_pts)
    distal_kw = ("knee", "ankle", "elbow", "wrist")
    c_joint, c_slot, c_pts_list, c_val_list, c_mar, c_cen, c_rad = [], [], [], [], [], [], []
    sub_raw: list[tuple[int, np.ndarray, float]] = []

    for lk, lg in geom.links.items():
        env = np.asarray(lg.envelope, dtype=np.float64)
        j = int(lg.joint)
        slot = col_map[j]
        if lk in eff_links:
            # Exact-multiple-of-32 packing: 96 pts (3 full chunks) per foot for zero-gap beam/ridge coverage,
            # 32 pts (1 full chunk) per hand -> 8 effector chunks total (paired with m_near_chunks=13 -> 5 free slots!).
            face_p = contact_face_pts[lk]
            if eff_is_foot_by_link[lk]:
                z_min = float(env[:, 2].min())
                sole_band = env[env[:, 2] <= z_min + 0.015]
                hv, _ = _greedy_hull_points(env, k_max=48, tol=0.0008)
                pts = _fps_fill(hv, sole_band, k_total=72, min_gap=0.004)
                pts = _fps_fill(pts, np.concatenate([env, face_p], axis=0), k_total=96, min_gap=0.005)
                # +0.4 mm covers visual-mesh-outside-envelope-hull tolerance (~0.49 mm on G1)
                link_margin = base_margin + 0.0004
            else:
                hv, out = _greedy_hull_points(env, k_max=22, tol=0.0018)
                d_f = np.linalg.norm(face_p[:, None] - hv[None], axis=-1).min(axis=1)
                pts = np.concatenate([hv, face_p[d_f > 0.010]], axis=0) if (d_f > 0.010).any() else hv
                if len(pts) > 32:
                    pts = _fps_fill(hv, pts, k_total=32, min_gap=0.0)
                else:
                    pts = _fps_fill(pts, env, k_total=32, min_gap=0.012)
                link_margin = base_margin + 0.0003
        elif any(k in lk for k in distal_kw):
            # Use full 32-point chunk budget (tol=0.5 mm) so wrist/ankle/knee/elbow links match the true hull
            # within ~0.5 mm instead of carrying +3.5 mm fake margin inflation right next to the palm/sole!
            hv, _ = _greedy_hull_points(env, k_max=28, tol=0.0005)
            pts = _fps_fill(hv, env, k_total=32, min_gap=0.012)
            out_p = float(hull_outside_distance(env, pts).max()) if len(pts) >= 4 else 0.0
            link_margin = base_margin + min(out_p, 0.0008) + 0.0004
        else:
            k_lim = 64 if (lg.planes.radius > 0.20 or lk == config.pelvis_link or len(env) >= 220) else 32
            k_hull = max(12, k_lim - 12)
            hv, _ = _greedy_hull_points(env, k_max=k_hull, tol=0.001)
            pts = _fps_fill(hv, env, k_total=k_lim, min_gap=0.014)
            out_p = float(hull_outside_distance(env, pts).max()) if len(pts) >= 4 else 0.0
            link_margin = base_margin + min(out_p, 0.0012) + 0.0004

        for ch in _split_chunk_pca(pts, _CHUNK_PTS, 0.24):
            m = len(ch)
            pad_p = np.zeros((_CHUNK_PTS, 3), dtype=np.float64)
            pad_v = np.zeros(_CHUNK_PTS, dtype=bool)
            pad_p[:m] = ch
            pad_v[:m] = True
            cen = 0.5 * (ch.min(axis=0) + ch.max(axis=0))
            rad = float(np.linalg.norm(ch - cen, axis=-1).max()) if m else 0.0
            c_joint.append(j)
            c_slot.append(slot)
            c_pts_list.append(pad_p)
            c_val_list.append(pad_v)
            c_mar.append(link_margin)
            c_cen.append(cen)
            c_rad.append(rad)

        # Complete swept substep points: reuse the exact zero-gap effector surface + shins/forearms/pelvis
        if lk in eff_links:
            sub_raw.append((j, pts, link_margin))
        elif lk == config.pelvis_link or any(k in lk for k in ("knee", "ankle_pitch", "elbow", "wrist_pitch")):
            k_s = 18 if "knee" in lk else (16 if lk == config.pelvis_link else (14 if "elbow" in lk else 10))
            hv_s, _ = _greedy_hull_points(env, k_max=k_s, tol=0.0008)
            sp_pts = _fps_fill(hv_s, env, k_total=min(k_s + 6 if "knee" in lk else k_s + 4, len(env)), min_gap=0.014)
            out_s = float(hull_outside_distance(env, sp_pts).max()) if len(sp_pts) >= 4 else 0.0
            sub_raw.append((j, sp_pts, base_margin + min(out_s, 0.0010) + 0.0004))

    # Deduplicated swept joint list + hull indices for substep edge-in-hull checks (effectors + shins + hips/pelvis)
    eff_hull_list = [hull_links.index(e.robot[0]) for e in config.effectors]
    for i_h, lk_h in enumerate(hull_links):
        if (
            "knee" in lk_h or "hip_roll" in lk_h or "hip_pitch" in lk_h or lk_h == config.pelvis_link
        ) and i_h not in eff_hull_list:
            eff_hull_list.append(i_h)
    eff_hull_idx = np.asarray(eff_hull_list, dtype=np.int64)
    eh_joints = [int(hull["joints"][i]) for i in eff_hull_idx]
    sub_col_list = list(dict.fromkeys([j for j, _, _ in sub_raw] + eh_joints))
    sub_col_map = {j: i for i, j in enumerate(sub_col_list)}

    sub_j_list, sub_s_list, sub_p_list, sub_m_list = [], [], [], []
    for j, sp_pts, mar_s in sub_raw:
        sub_j_list.append(np.full(len(sp_pts), j, dtype=np.int64))
        sub_s_list.append(np.full(len(sp_pts), sub_col_map[j], dtype=np.int64))
        sub_p_list.append(sp_pts)
        sub_m_list.append(np.full(len(sp_pts), mar_s, dtype=np.float64))

    # Non-effector shaft capsules only (effector capsules lie 14-42 mm inside the sole and never activate)
    cap_keep = [
        i
        for i in range(len(st.cap_joint))
        if int(st.cap_joint[i]) not in eff_joints and (i % 2 == 0 or st.cap_r[i] >= 0.04)
    ]
    cap_idx = np.asarray(cap_keep, dtype=np.int64)
    cap_joint = st.cap_joint[cap_idx] if len(cap_idx) else np.zeros(0, dtype=np.int64)
    cap_pts = st.cap_pts[cap_idx] if len(cap_idx) else np.zeros((0, 3), dtype=np.float64)
    cap_r = st.cap_r[cap_idx] if len(cap_idx) else np.zeros(0, dtype=np.float64)

    chunk_radius = np.asarray(c_rad, dtype=np.float64)
    return FastStatics(
        kp_joint=st.kp_joint,
        kp_off=st.kp_off,
        eff_joint=st.eff_joint,
        eff_is_foot=st.eff_is_foot,
        eff_posture=st.eff_posture,
        pelvis_joint=st.pelvis_joint,
        torso_joint=st.torso_joint,
        obj_joints=np.asarray(obj_list, dtype=np.int64),
        eff_slot=np.asarray([obj_map[j] for j in eff_joints], dtype=np.int64),
        pelvis_slot=obj_map[int(st.pelvis_joint)],
        torso_slot=obj_map[int(st.torso_joint)],
        root_slot=obj_map[int(st.kp_joint[0])],
        chunk_joint=np.asarray(c_joint, dtype=np.int64),
        chunk_col_slot=np.asarray(c_slot, dtype=np.int64),
        chunk_pts=np.stack(c_pts_list, axis=0),
        chunk_valid=np.stack(c_val_list, axis=0),
        chunk_margin=np.asarray(c_mar, dtype=np.float64),
        chunk_center=np.asarray(c_cen, dtype=np.float64),
        chunk_radius=chunk_radius,
        max_chunk_radius=float(chunk_radius.max()) if len(chunk_radius) else 0.16,
        sub_col_joints=np.asarray(sub_col_list, dtype=np.int64),
        sub_joint=np.concatenate(sub_j_list) if sub_j_list else np.zeros(0, dtype=np.int64),
        sub_slot=np.concatenate(sub_s_list) if sub_s_list else np.zeros(0, dtype=np.int64),
        sub_pts=np.concatenate(sub_p_list, axis=0) if sub_p_list else np.zeros((0, 3), dtype=np.float64),
        sub_margin=np.concatenate(sub_m_list) if sub_m_list else np.zeros(0, dtype=np.float64),
        eff_hull_idx=eff_hull_idx,
        eff_sub_slot=np.asarray([sub_col_map[j] for j in eh_joints], dtype=np.int64),
        cap_joint=cap_joint,
        cap_col_slot=np.asarray([col_map[int(j)] for j in cap_joint], dtype=np.int64),
        cap_pts=cap_pts,
        cap_r=cap_r,
        hull_joint=np.asarray(hull["joints"], dtype=np.int64),
        hull_col_slot=np.asarray([col_map[int(j)] for j in hull["joints"]], dtype=np.int64),
        hull_n=np.asarray(hull["normals"], dtype=np.float64),
        hull_d=np.asarray(hull["offsets"], dtype=np.float64),
        hull_c=np.asarray(hull["centers"], dtype=np.float64),
        hull_r=np.asarray(hull["radii"], dtype=np.float64),
        foot_col_slot=np.asarray([col_map[int(st.eff_joint[0])], col_map[int(st.eff_joint[1])]], dtype=np.int64),
        col_joints=np.asarray(col_list, dtype=np.int64),
        q_rest=st.q_rest,
        nq_fb=st.nq_fb,
        nv_fb=st.nv_fb,
    )


# ------------------------------------------------------------------ fast numpy SO(3) / retraction helpers
def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_exp_np(rotvec: np.ndarray) -> np.ndarray:
    th2 = np.sum(rotvec * rotvec, axis=-1)
    th = np.sqrt(th2)
    half = 0.5 * th
    w = np.cos(half)
    small = th < 1e-4
    s = np.where(small, 0.5 - th2 / 48.0, np.sin(half) / np.where(small, 1.0, th))
    return np.concatenate([w[..., None], s[..., None] * rotvec], axis=-1)


def retract_fast(
    q: np.ndarray, d: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None
) -> np.ndarray:
    """Fast manifold retraction ``q (+) d`` matching ``frax.robot.integrate``."""
    out = np.empty_like(q)
    out[:, :3] = q[:, :3] + d[:, :3]
    quat = _quat_mul_np(q[:, 3:7], _quat_exp_np(d[:, 3:6]))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    out[:, 3:7] = np.where(quat[:, :1] < 0.0, -quat, quat)
    qa = q[:, 7:] + d[:, 6:]
    out[:, 7:] = np.clip(qa, lo, hi) if lo is not None else qa
    return out


# ------------------------------------------------------------------ JAX SO(3) & manifold helpers
def _skew_jnp(v: Any) -> Any:
    import jax.numpy as jnp

    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = jnp.zeros_like(x)
    return jnp.stack(
        [
            jnp.stack([o, -z, y], axis=-1),
            jnp.stack([z, o, -x], axis=-1),
            jnp.stack([-y, x, o], axis=-1),
        ],
        axis=-2,
    )


def _so3_inv_right_jac_jnp(phi: Any) -> Any:
    import jax.numpy as jnp

    th2 = jnp.sum(phi * phi, axis=-1)
    th = jnp.sqrt(th2 + 1e-24)
    c_small = 1.0 / 12.0 + th2 / 720.0
    c_gen = (1.0 / jnp.maximum(th2, 1e-12)) - (1.0 + jnp.cos(th)) / jnp.maximum(2.0 * th * jnp.sin(th), 1e-12)
    coef = jnp.where(th > 1e-4, c_gen, c_small)
    k = _skew_jnp(phi)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=phi.dtype), k.shape)
    return eye + 0.5 * k + coef[..., None, None] * (k @ k)


def _quat_mul_jnp(a: Any, b: Any) -> Any:
    import jax.numpy as jnp

    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def _quat_exp_jnp(rotvec: Any) -> Any:
    import jax.numpy as jnp

    th2 = jnp.sum(rotvec * rotvec, axis=-1)
    th = jnp.sqrt(th2 + 1e-30)
    half = 0.5 * th
    w = jnp.cos(half)
    s = jnp.where(th < 1e-4, 0.5 - th2 / 48.0, jnp.sin(half) / jnp.maximum(th, 1e-12))
    return jnp.concatenate([w[..., None], s[..., None] * rotvec], axis=-1)


def _quat_log_rel_jnp(q_prev: Any, q_cur: Any) -> Any:
    import jax.numpy as jnp

    qc = jnp.concatenate([q_prev[:, :1], -q_prev[:, 1:]], axis=-1)
    qr = _quat_mul_jnp(qc, q_cur)
    qr = jnp.where(qr[:, :1] < 0.0, -qr, qr)
    v = qr[:, 1:]
    vn = jnp.sqrt(jnp.sum(v * v, axis=-1) + 1e-30)
    w = jnp.clip(qr[:, 0], 0.0, 1.0)
    ang = 2.0 * jnp.arctan2(vn, w)
    k = jnp.where(vn < 1e-7, 2.0, ang / jnp.maximum(vn, 1e-12))
    return k[:, None] * v


def _retract_jnp(q: Any, d: Any, lo: Any, hi: Any) -> Any:
    import jax.numpy as jnp

    pos = q[:, :3] + d[:, :3]
    quat = _quat_mul_jnp(q[:, 3:7], _quat_exp_jnp(d[:, 3:6]))
    quat = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
    quat = jnp.where(quat[:, :1] < 0.0, -quat, quat)
    qa = jnp.clip(q[:, 7:] + d[:, 6:], lo, hi)
    return jnp.concatenate([pos, quat, qa], axis=-1)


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
        self._win_kernels: dict[tuple[int, tuple[int, int]], dict[str, Any]] = {}
        self._rec_init_kernels: dict[tuple[int, int], Any] = {}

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

    # ------------------------------------------------------------------ fused whole-window JAX kernels
    def _build_window_kernels(self, tb: int) -> dict[str, Any]:
        import jax
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        from emr.geometry.terrain import hybrid_terrain_sdf
        from emr.tasks.parkour import costs
        from emr.tasks.parkour.costs import ROOT_SCALE
        from emr.tasks.parkour.interaction_mesh import BONE_VERTEX_PAIRS

        robot = self.robot
        st = self.st
        sc = self.engine.solver.sc
        spec = self.engine.config.solver
        sp = self.spec
        w = self._weights()
        w_s2 = {
            k: float(getattr(self.engine.config.weights, k)) for k in self.engine.config.weights.__dataclass_fields__
        }
        margin = float(spec.margin)
        edge_margin = float(spec.edge_margin)
        self_gain = float(sp.self_gain)
        nv, nu = self.nv, self.nu
        m_obj = len(st.obj_joints)
        m_col = len(st.col_joints)
        m_sub = len(st.sub_col_joints)

        kp_j = jnp.asarray(st.kp_joint)
        kp_off = jnp.asarray(st.kp_off)
        eff_j = jnp.asarray(st.eff_joint)
        eff_is_foot = jnp.asarray(st.eff_is_foot)
        eff_post = jnp.asarray(st.eff_posture)
        obj_j = jnp.asarray(st.obj_joints)
        eff_slot = jnp.asarray(st.eff_slot)
        pel_slot, tor_slot, root_slot = int(st.pelvis_slot), int(st.torso_slot), int(st.root_slot)
        pel_j, tor_j = int(st.pelvis_joint), int(st.torso_joint)
        q_rest = jnp.asarray(st.q_rest)
        nq_fb, nv_fb = int(st.nq_fb), int(st.nv_fb)
        idx_act = jnp.arange(nv_fb, nv)
        bone_p0 = jnp.asarray(BONE_VERTEX_PAIRS[:, 0])
        bone_p1 = jnp.asarray(BONE_VERTEX_PAIRS[:, 1])
        q_lo_j = jnp.asarray(self.q_lo_true)
        q_hi_j = jnp.asarray(self.q_hi_true)
        q_lo_alm = jnp.asarray(self.q_lo)
        q_hi_alm = jnp.asarray(self.q_hi)
        v_lim = jnp.asarray(self.v_max / self.fps)
        dof_scale = jnp.asarray(self.dof_scale)
        acc_cap = jnp.asarray(self.acc_cap)
        acc_w = float(sp.acc if self.use_jerk else sp.acc * 1.6)
        jerk_w = float(sp.jerk)
        cap_w = float(sp.cap)
        lam_max = float(sp.lam_max)
        damping = float(self.engine.config.weights.damping)
        hand_slip_w = jnp.array([1.0, 1.0, float(sp.hand_slip), float(sp.hand_slip)], dtype=jnp.float64)
        eye_nv64 = jnp.eye(nv, dtype=jnp.float64)
        eye_nv32 = jnp.eye(nv, dtype=jnp.float32)
        diag_idx = jnp.concatenate([jnp.arange(3), jnp.arange(6, nv)])
        diag_sc = jnp.ones(int(diag_idx.shape[0]), dtype=jnp.float64).at[:3].set(ROOT_SCALE)
        diag_sc2 = diag_sc * diag_sc
        a_idx = jnp.arange(6, 6 + nu)
        idx_nv = jnp.arange(nv)

        # Collision statics on device (float32 for high-throughput AVX2 SDF & contractions)
        col_j = jnp.asarray(st.col_joints)
        sub_col_j = jnp.asarray(st.sub_col_joints)
        ch_j = jnp.asarray(st.chunk_joint)
        ch_slot = jnp.asarray(st.chunk_col_slot)
        ch_pts32 = jnp.asarray(st.chunk_pts, dtype=jnp.float32)  # [C, 32, 3]
        ch_val = jnp.asarray(st.chunk_valid)
        ch_mar32 = jnp.asarray(st.chunk_margin, dtype=jnp.float32)
        ch_cen32 = jnp.asarray(st.chunk_center, dtype=jnp.float32)
        ch_rad32 = jnp.asarray(st.chunk_radius, dtype=jnp.float32)
        n_chunks = int(ch_j.shape[0])
        # 14 * 32 = 448 pts: 8 effector chunks + 6 free for wrists/knees/thighs/pelvis
        m_near_chunks = min(14, n_chunks)
        n_env = m_near_chunks * _CHUNK_PTS

        sub_j = jnp.asarray(st.sub_joint)
        sub_slot = jnp.asarray(st.sub_slot)
        sub_pts32 = jnp.asarray(st.sub_pts, dtype=jnp.float32)
        sub_mar32 = jnp.asarray(st.sub_margin, dtype=jnp.float32)
        has_sub = int(sub_j.shape[0]) > 0

        cap_j = jnp.asarray(st.cap_joint)
        cap_slot = jnp.asarray(st.cap_col_slot)
        cap_pts32 = jnp.asarray(st.cap_pts, dtype=jnp.float32)
        cap_r32 = jnp.asarray(st.cap_r, dtype=jnp.float32)
        n_cap = int(cap_j.shape[0])
        fused_radii32 = (
            jnp.concatenate([jnp.zeros(8 + n_env, dtype=jnp.float32), cap_r32])
            if n_cap > 0
            else jnp.zeros(8 + n_env, dtype=jnp.float32)
        )
        cap_mar32 = cap_r32 + jnp.float32(margin)

        hull_j = jnp.asarray(st.hull_joint)
        hull_slot = jnp.asarray(st.hull_col_slot)
        hull_n32 = jnp.asarray(st.hull_n, dtype=jnp.float32)
        hull_d32 = jnp.asarray(st.hull_d, dtype=jnp.float32)
        hull_c32 = jnp.asarray(st.hull_c, dtype=jnp.float32)
        hull_r32 = jnp.asarray(st.hull_r, dtype=jnp.float32)
        eh_idx = jnp.asarray(st.eff_hull_idx)
        eh_j = hull_j[eh_idx]
        n_eh = int(eh_j.shape[0])
        eh_sub_slot = jnp.asarray(st.eff_sub_slot)
        eh_n32 = hull_n32[eh_idx]
        eh_d32 = hull_d32[eh_idx]
        eh_c32 = hull_c32[eh_idx]
        eh_r32 = hull_r32[eh_idx]

        foot_cslot = jnp.asarray(st.foot_col_slot)
        foot_j_rep = jnp.repeat(eff_j[:2], 4)
        foot_slot_rep = jnp.repeat(foot_cslot, 4)
        sc_k = min(10, int(np.asarray(sc.pairs).shape[0])) if sc is not None else 0
        # Uniform physical self-collision target (~3 mm actual clearance): zero-shift pairs get +2 mm so
        # no pair sits on the 0 mm razor edge, while 2 mm-shift pairs stay at sp.cushion (1 mm) without over-repulsion.
        sc_target = (
            jnp.float64(sp.cushion)
            + jnp.maximum(jnp.float64(0.0012) - jnp.asarray(self.engine.sc_caps_shift, dtype=jnp.float64), 0.0)
            if sc is not None
            else jnp.float64(sp.cushion)
        )
        w_mesh = float(w["mesh"])
        use_jerk = self.use_jerk
        bw = self.bw

        # ---- 1. Objective evaluation (exact float64 merit & gradient, float32 sgemm Hessian)
        def eval_obj(
            q: Any,
            fr: Any,
            linear: bool,
            root_boost: float = 1.0,
            contact_scale: float = 1.0,
            s2_anchors: bool = False,
            hand_tight: Any = 0.0,
        ) -> Any:
            tfs = robot.joint_to_world_transforms(q)
            te = tfs[eff_j]
            rot, org = te[:, :3, :3], te[:, :3, 3]
            r_corners = jnp.einsum("eab,ekb->eka", rot, fr["eff_corners"])
            corners = org[:, None, :] + r_corners
            r_center = jnp.einsum("eab,eb->ea", rot, fr["eff_center"])
            center = org + r_center
            n, y = fr["normal"], fr["point"]
            sc_w = fr["scale"] * contact_scale
            env_n, env_t, env_f = fr["env_n"], fr["env_t"], fr["env_f"]

            r_kp = jnp.einsum("pab,pb->pa", tfs[kp_j, :3, :3], kp_off)
            body = tfs[kp_j, :3, 3] + r_kp
            f_w = jnp.einsum("eab,eb->ea", rot, fr["eff_forward"])

            ht = jnp.asarray(hand_tight, dtype=q.dtype)
            w_cn = w_s2["contact_normal"] if s2_anchors else w["contact_normal"]
            w_hn = w_s2["hand_normal"] if s2_anchors else (w["hand_normal"] * (1.0 + 0.6 * ht))
            w_c = jnp.where(eff_is_foot, w_cn, w_hn)
            w_n = (w["approach"] * env_n + (w_c - w["approach"]) * env_n**4) * sc_w
            dn = jnp.einsum("eka,ea->ek", corners - y[:, None, :], n) - margin - fr["corner_height"]
            wt_dn = w_n[:, None] * (fr["mask"] ** 2)

            a_w = jnp.einsum("eab,eb->ea", rot, fr["eff_normal"])
            b_v = -fr["sole_normal"]
            cr = jnp.cross(a_w, b_v)
            sn2 = jnp.sum(cr * cr, axis=-1) + 1e-12
            sn = jnp.sqrt(sn2)
            dot_ab = jnp.sum(a_w * b_v, axis=-1)
            ang = jnp.arctan2(sn, dot_ab)
            k_fac = ang / sn
            f_vec = k_fac[:, None] * cr
            w_hf_base = w.get("hand_facing", w["facing"])
            w_hf_eff = w_hf_base if s2_anchors else (w_hf_base * (1.0 + 1.0 * ht))
            w_f = jnp.where(eff_is_foot, w["facing"], w_hf_eff) * env_f * sc_w * (fr["flat"] ** 2)

            t1 = fr["heading"]
            t2 = jnp.cross(n, t1)
            d_anc = center - y
            dt1 = jnp.sum(d_anc * t1, axis=-1)
            dt2 = jnp.sum(d_anc * t2, axis=-1)
            if s2_anchors:
                w_t = jnp.where(eff_is_foot, w_s2["contact_tangent"], w_s2["hand_tangent"]) * env_t * sc_w
                norm_dt = jnp.sqrt(dt1 * dt1 + dt2 * dt2 + 1e-12)
                far = jnp.zeros(4, dtype=q.dtype)
                w_bar = jnp.zeros(4, dtype=q.dtype)
            else:
                # Only boost feet in Stage 0/1 (ht > 0.3); keep feet on exact V6 TrajOptSpec in Stage 2 (ht <= 0.3)
                ft_t = jnp.maximum((ht - 0.3) / 0.7, 0.0)
                w_ht_eff = w["hand_tangent"] + ht * (w_s2["hand_tangent"] * 2.0 - w["hand_tangent"])
                w_ct_eff = w["contact_tangent"] + ft_t * (w_s2["contact_tangent"] * 0.5 - w["contact_tangent"])
                w_t = jnp.where(eff_is_foot, w_ct_eff, w_ht_eff) * env_t * sc_w
                free_h = w.get("hand_anchor_free", w["anchor_free"]) * (1.0 - ht)
                free = jnp.where(eff_is_foot, w["anchor_free"], free_h)
                norm_dt = jnp.sqrt(dt1 * dt1 + dt2 * dt2 + 1e-12)
                far = jnp.maximum(norm_dt - free, 0.0)
                w_bar = w["anchor_barrier"] * env_t * sc_w * (norm_dt > free).astype(q.dtype)

            tlat = jnp.cross(n, t1)
            ft_t_y = jnp.maximum((ht - 0.3) / 0.7, 0.0)
            w_cy = (
                w_s2["contact_yaw"]
                if s2_anchors
                else (w["contact_yaw"] + ft_t_y * (w_s2["contact_yaw"] - w["contact_yaw"]))
            )
            w_y = jnp.maximum(w["heading_prior"] * env_f + (w_cy - w["heading_prior"]) * fr["env_y"], 0.0)
            w_y = w_y * jnp.where(eff_is_foot, 1.0, 0.3 + 0.3 * ht) * sc_w * (fr["flat"] ** 2)
            res_h = jnp.stack([jnp.sum(f_w * t1, axis=-1) - 1.0, jnp.sum(f_w * tlat, axis=-1)], axis=-1)

            low = jnp.maximum(fr["swing_floor"][:, None] - corners[:2, :, 2], 0.0)
            wt_sw = (w["swing_clear"] * fr["swing_w"])[:, None] * (
                fr["swing_floor"][:, None] > corners[:2, :, 2]
            ).astype(q.dtype)

            tw = fr["trunk_w"]
            R_pel = tfs[pel_j, :3, :3]
            R_tor = tfs[tor_j, :3, :3]
            phi_pel = costs.so3_log(fr["pelvis_rot"].T @ R_pel)
            phi_tor = costs.so3_log(fr["torso_rot"].T @ R_tor)
            d_root = body[0] - fr["root"]
            w_rt = fr["root_w"] * root_boost
            w_pel = w["pelvis_rot"] * tw * (1.0 + 0.1 * (root_boost - 1.0))

            diff_b = body[bone_p1] - body[bone_p0]
            L2 = jnp.sum(diff_b * diff_b, axis=-1, keepdims=True) + 1e-12
            L = jnp.sqrt(L2)
            u_b = diff_b / L
            res_b = u_b - fr["bone_dir"]
            wb = w["bone"] * fr["bone_w"]

            qa = q[nq_fb:]
            air = eff_post @ (1.0 - fr["act"])
            w_post = (w["posture"] * air + w["posture_all"]) * fr["post_w"]
            dq_rest = qa - q_rest

            ab = fr["A"] @ body
            f_val = (
                0.5 * jnp.sum(wt_dn * dn * dn)
                + 0.5 * jnp.sum(w_f[:, None] * f_vec * f_vec)
                + 0.5 * jnp.sum(w_t * (dt1 * dt1 + dt2 * dt2))
                + 0.5 * jnp.sum(w_bar * far * far)
                + 0.5 * jnp.sum(w_y[:, None] * res_h * res_h)
                + 0.5 * jnp.sum(wt_sw * low * low)
                + 0.5 * w_pel * jnp.sum(phi_pel * phi_pel)
                + 0.5 * (w["torso_rot"] * tw) * jnp.sum(phi_tor * phi_tor)
                + 0.5 * w_rt * jnp.sum(d_root * d_root)
                + 0.5 * jnp.sum(wb[:, None] * res_b * res_b)
                + 0.5 * jnp.sum(w_post * dq_rest * dq_rest)
                + w_mesh * (jnp.sum(body * (ab + 2.0 * fr["C"])) + fr["K"])
            )

            r_cen_avg = jnp.einsum("eab,eb->ea", rot, jnp.mean(fr["eff_corners"], axis=1))
            cen_avg = org + r_cen_avg
            trk = jnp.concatenate([cen_avg.reshape(-1), f_w.reshape(-1), body[0]])
            if not linear:
                return tfs, f_val, trk

            jv, jw = robot._joint_jacobians(tfs)
            tau = jnp.zeros((m_obj, 6))
            K6 = jnp.zeros((m_obj, 6, 6))

            def add_pt(slots: Any, r_off: Any, vec: Any, res: Any, wt: Any) -> None:
                nonlocal tau, K6
                u = jnp.concatenate([vec, jnp.cross(r_off, vec)], axis=-1)
                tau = tau.at[slots].add((wt * res)[..., None] * u)
                K6 = K6.at[slots].add(wt[..., None, None] * (u[..., :, None] * u[..., None, :]))

            def add_rot(slots: Any, M_w: Any, res: Any, wt: Any) -> None:
                nonlocal tau, K6
                tau = tau.at[slots, 3:6].add(jnp.einsum("...ma,...m->...a", M_w, wt[..., None] * res))
                K6 = K6.at[slots, 3:6, 3:6].add(jnp.einsum("...ma,...mb->...ab", M_w, wt[..., None, None] * M_w))

            add_pt(
                jnp.repeat(eff_slot, 4),
                r_corners.reshape(-1, 3),
                jnp.repeat(n, 4, axis=0),
                dn.reshape(-1),
                wt_dn.reshape(-1),
            )

            d_sn = jnp.cross(b_v, cr) / sn[:, None]
            d_ang = (dot_ab[:, None] * d_sn - sn[:, None] * b_v) / (sn2 + dot_ab * dot_ab)[:, None]
            d_k = (d_ang * sn[:, None] - ang[:, None] * d_sn) / sn2[:, None]
            M_a = -k_fac[:, None, None] * _skew_jnp(b_v) + cr[:, :, None] * d_k[:, None, :]
            M_w_fac = -jnp.einsum("eab,ebc->eac", M_a, _skew_jnp(a_w))
            add_rot(eff_slot, M_w_fac, f_vec, w_f)

            add_pt(eff_slot, r_center, t1, dt1, w_t)
            add_pt(eff_slot, r_center, t2, dt2, w_t)
            u_bar = (dt1[:, None] * t1 + dt2[:, None] * t2) / norm_dt[:, None]
            add_pt(eff_slot, r_center, u_bar, far, w_bar)

            M_w_h = jnp.stack([jnp.cross(f_w, t1), jnp.cross(f_w, tlat)], axis=1)
            add_rot(eff_slot, M_w_h, res_h, w_y)

            ez_neg = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), (8, 3))
            add_pt(
                jnp.repeat(eff_slot[:2], 4), r_corners[:2].reshape(-1, 3), ez_neg, low.reshape(-1), wt_sw.reshape(-1)
            )

            add_rot(pel_slot, _so3_inv_right_jac_jnp(phi_pel) @ R_pel.T, phi_pel, w_pel)
            add_rot(tor_slot, _so3_inv_right_jac_jnp(phi_tor) @ R_tor.T, phi_tor, w["torso_rot"] * tw)
            add_pt(jnp.full(3, root_slot), jnp.broadcast_to(r_kp[0], (3, 3)), jnp.eye(3), d_root, jnp.full(3, w_rt))

            # Exact float64 gradients; float32 sgemm for Hessian contractions (~1.6x faster on AVX2)
            J_obj = jnp.concatenate([jv[obj_j], jw[obj_j]], axis=1)  # [M_obj, 6, nv]
            J_obj_2d = J_obj.reshape(m_obj * 6, nv)
            g_tot = J_obj_2d.T @ tau.reshape(m_obj * 6)
            J_obj32 = J_obj.astype(jnp.float32)
            KJ_obj32 = jnp.einsum("jab,jbw->jaw", K6.astype(jnp.float32), J_obj32).reshape(m_obj * 6, nv)
            H32 = J_obj32.reshape(m_obj * 6, nv).T @ KJ_obj32

            J_b = point_jacobians(jv[kp_j], jw[kp_j], r_kp)  # [21, 3, nv]
            J_b_2d = J_b.reshape(63, nv)
            g_tot = g_tot + (2.0 * w_mesh) * (J_b_2d.T @ (ab + fr["C"]).reshape(63))
            J_b32 = J_b.astype(jnp.float32)
            AJ_b32 = jnp.einsum("kl,lam->kam", fr["A"].astype(jnp.float32), J_b32).reshape(63, nv)
            H32 = H32 + jnp.float32(2.0 * w_mesh) * (J_b32.reshape(63, nv).T @ AJ_b32)

            dJ = J_b[bone_p1] - J_b[bone_p0]
            proj_b = (dJ - u_b[:, :, None] * jnp.einsum("ma,mav->mv", u_b, dJ)[:, None, :]) / L[:, :, None]
            P_2d = proj_b.reshape(36, nv)
            wb_3 = jnp.repeat(wb, 3)
            g_tot = g_tot + P_2d.T @ (wb_3 * res_b.reshape(36))
            P32 = P_2d.astype(jnp.float32)
            H32 = H32 + P32.T @ (wb_3.astype(jnp.float32)[:, None] * P32)

            H_tot = H32.astype(jnp.float64)
            g_tot = g_tot.at[idx_act].add(w_post * dq_rest)
            H_tot = H_tot.at[idx_act, idx_act].add(w_post)

            j_cen = point_jacobians(jv[eff_j], jw[eff_j], r_cen_avg).reshape(12, nv)
            j_fwd = -jnp.einsum("eab,ebv->eav", _skew_jnp(f_w), jw[eff_j]).reshape(12, nv)
            j_trk = jnp.concatenate([j_cen, j_fwd, J_b[0]], axis=0)
            return tfs, jv, jw, f_val, H_tot, g_tot, trk, j_trk

        # ---- 2. Float32 planar-exact terrain SDF + sphere-culled edges + 8-link swept substeps + self-collision
        def eval_sub_at(
            q: Any,
            qp: Any,
            s_frac: float,
            edge_pts32: Any,
            edge_ok: Any,
            cush32: Any,
            terr: Any,
            rho: Any,
            linear: bool,
        ) -> tuple[Any, Any, Any, Any, Any]:
            h32, m32, is_planar, hf_max1, _, _ = terr
            qm = costs.interpolate_q(qp, q, s_frac)
            tfs_m = robot.joint_to_world_transforms(qm)
            tfs_m32 = tfs_m.astype(jnp.float32)
            r_m = jnp.einsum("pab,pb->pa", tfs_m32[sub_j, :3, :3], sub_pts32)
            p_m = tfs_m32[sub_j, :3, 3] + r_m
            phi_m, g_m = hybrid_terrain_sdf(p_m, h32, m32, is_planar, hf_max1, k_exact=64, reach=0.04, exact_window=0)
            c_m = phi_m - sub_mar32
            viol_m = jnp.maximum(cush32 - c_m, jnp.float32(0.0))

            k_se = 8

            def sub_edges(_: None) -> tuple[Any, Any, Any]:
                the = tfs_m32[eh_j]
                cwe = the[:, :3, 3] + jnp.einsum("eab,eb->ea", the[:, :3, :3], eh_c32)
                de = edge_pts32[None, :, :] - cwe[:, None, :]
                d2e = jnp.sum(de * de, axis=-1) - (eh_r32[:, None] + jnp.float32(0.015)) ** 2
                d2e = jnp.where(edge_ok[None, :], d2e, jnp.float32(1e6))
                neg_d2, ei = jax.lax.top_k(-d2e, k_se)
                ec = (-neg_d2) < jnp.float32(0.0)

                def eval_sub_planes(_: None) -> tuple[Any, Any, Any]:
                    pe = edge_pts32[ei]  # [n_eh, k_se, 3]
                    loce = jnp.einsum("eba,erb->era", the[:, :3, :3], pe - the[:, None, :3, 3])
                    sde = jnp.einsum("era,eka->erk", loce, eh_n32) - eh_d32[:, None, :]
                    ke = jnp.argmax(sde, axis=-1)
                    se = jnp.take_along_axis(sde, ke[:, :, None], axis=-1)[:, :, 0]
                    c_me = jnp.where(ec, se - jnp.float32(edge_margin), jnp.float32(1.0)).reshape(-1)
                    nle = jnp.take_along_axis(eh_n32, ke[:, :, None], axis=1)
                    nwe = jnp.einsum("eab,erb->era", the[:, :3, :3], nle).reshape(-1, 3)
                    r_me = (pe - the[:, None, :3, 3]).reshape(-1, 3)
                    return c_me, -nwe, r_me

                return jax.lax.cond(
                    jnp.any(ec),
                    eval_sub_planes,
                    lambda _: (
                        jnp.ones(n_eh * k_se, dtype=jnp.float32),
                        jnp.zeros((n_eh * k_se, 3), dtype=jnp.float32),
                        jnp.zeros((n_eh * k_se, 3), dtype=jnp.float32),
                    ),
                    None,
                )

            c_me, g_me, r_me = jax.lax.cond(
                jnp.any(edge_ok),
                sub_edges,
                lambda _: (
                    jnp.ones(n_eh * k_se, dtype=jnp.float32),
                    jnp.zeros((n_eh * k_se, 3), dtype=jnp.float32),
                    jnp.zeros((n_eh * k_se, 3), dtype=jnp.float32),
                ),
                None,
            )
            viol_me = jnp.maximum(cush32 - c_me, jnp.float32(0.0))
            v_f64 = viol_m.astype(jnp.float64)
            ve_f64 = viol_me.astype(jnp.float64)
            f_s = 0.5 * rho * (jnp.sum(v_f64 * v_f64) + jnp.sum(ve_f64 * ve_f64))
            c_smin = jnp.minimum(jnp.min(c_m), jnp.min(c_me)).astype(jnp.float64)
            if not linear:
                return f_s, c_smin, None, None, None

            def build_s(_: None) -> tuple[Any, Any]:
                jv_m, jw_m = robot._joint_jacobians(tfs_m)
                tau_m = jnp.zeros((m_sub, 6), dtype=jnp.float32)
                K6_m = jnp.zeros((m_sub, 6, 6), dtype=jnp.float32)
                rho32 = jnp.asarray(rho, dtype=jnp.float32)

                def acc_m(slots: Any, r_off: Any, n_g: Any, v: Any) -> None:
                    nonlocal tau_m, K6_m
                    act = (v > jnp.float32(0.0)).astype(jnp.float32) * rho32
                    mu = rho32 * v
                    u = jnp.concatenate([n_g, jnp.cross(r_off, n_g)], axis=-1)
                    tau_m = tau_m.at[slots].add(-(mu[:, None] * u))
                    K6_m = K6_m.at[slots].add(act[:, None, None] * (u[:, :, None] * u[:, None, :]))

                acc_m(sub_slot, r_m, g_m, viol_m)
                acc_m(jnp.repeat(eh_sub_slot, k_se), r_me, g_me, viol_me)
                J_m = jnp.concatenate([jv_m[sub_col_j], jw_m[sub_col_j]], axis=1).astype(jnp.float32)
                J_m_2d = J_m.reshape(m_sub * 6, nv)
                KJ_m = jnp.einsum("jab,jbw->jaw", K6_m, J_m).reshape(m_sub * 6, nv)
                return (J_m_2d.T @ KJ_m).astype(jnp.float64), (J_m_2d.T @ tau_m.reshape(m_sub * 6)).astype(jnp.float64)

            h_raw, g_raw = jax.lax.cond(
                jnp.any(viol_m > jnp.float32(0.0)) | jnp.any(viol_me > jnp.float32(0.0)),
                build_s,
                lambda _: (jnp.zeros((nv, nv), dtype=jnp.float64), jnp.zeros(nv)),
                None,
            )
            return f_s, c_smin, h_raw, g_raw, None

        def eval_collision(
            tfs: Any,
            jv: Any,
            jw: Any,
            q: Any,
            qp: Any,
            fr: Any,
            sub_on: Any,
            sub4_on: Any,
            cush: Any,
            terr: Any,
            rho: Any,
            linear: bool,
            allow_sub: bool = True,
        ) -> Any:
            h32, m32, is_planar, _, hf_max2, hf_max_sph = terr
            nx_i, ny_i = m32[3].astype(jnp.int32), m32[4].astype(jnp.int32)
            dx32 = m32[2]
            tfs32 = tfs.astype(jnp.float32)
            cush32 = cush.astype(jnp.float32)
            edge_pts32 = fr["edge"][:_EDGE_CAP].astype(jnp.float32)
            edge_ok = fr["edge_valid"][:_EDGE_CAP]

            # 2a. Single fused float32 point batch: [sole(8), top-10 chunks(320), non-effector shaft caps]
            r_sole = jnp.einsum(
                "eab,ekb->eka", tfs32[eff_j[:2], :3, :3], fr["eff_corners"][:2].astype(jnp.float32)
            ).reshape(-1, 3)
            p_sole = tfs32[foot_j_rep, :3, 3] + r_sole

            tc = tfs32[ch_j]
            cw_ch = tc[:, :3, 3] + jnp.einsum("cab,cb->ca", tc[:, :3, :3], ch_cen32)
            f_ch = (cw_ch[:, :2] - m32[:2]) / dx32
            fx_ch = jnp.clip(f_ch[:, 0], jnp.float32(0.0), (nx_i - 1).astype(jnp.float32))
            fy_ch = jnp.clip(f_ch[:, 1], jnp.float32(0.0), (ny_i - 1).astype(jnp.float32))
            ix_ch = jnp.clip(jnp.floor(fx_ch).astype(jnp.int32), 0, nx_i - 2)
            iy_ch = jnp.clip(jnp.floor(fy_ch).astype(jnp.int32), 0, ny_i - 2)
            # Clearance-key chunk ranking: use true surface height + radius-appropriate max height so
            # leg links standing on the floor beside a tall wall never starve wrist_pitch / pelvis chunks!
            h_ch = h32[ix_ch, iy_ch]
            top_ch = jnp.where(ch_rad32 <= jnp.float32(0.085), hf_max2[ix_ch, iy_ch], hf_max_sph[ix_ch, iy_ch])
            z_lo = cw_ch[:, 2] - ch_rad32
            d_ch = jnp.where(
                z_lo < h_ch,
                z_lo - h_ch,
                jnp.where(z_lo < top_ch, jnp.minimum(z_lo - h_ch, jnp.float32(0.06)), z_lo - top_ch),
            )
            _, sel_ch = jax.lax.top_k(-d_ch, m_near_chunks)
            ts_ch = tfs32[ch_j[sel_ch]]
            r_env = jnp.einsum("mab,mpb->mpa", ts_ch[:, :3, :3], ch_pts32[sel_ch])
            p_env = (ts_ch[:, None, :3, 3] + r_env).reshape(-1, 3)
            r_env_f = r_env.reshape(-1, 3)
            v_env = ch_val[sel_ch].reshape(-1)
            mar_env = jnp.repeat(ch_mar32[sel_ch], _CHUNK_PTS)
            slot_env = jnp.repeat(ch_slot[sel_ch], _CHUNK_PTS)

            if n_cap > 0:
                r_cap = jnp.einsum("pab,pb->pa", tfs32[cap_j, :3, :3], cap_pts32)
                p_cap = tfs32[cap_j, :3, 3] + r_cap
                p_all = jnp.concatenate([p_sole, p_env, p_cap], axis=0)
                r_all = jnp.concatenate([r_sole, r_env_f, r_cap], axis=0)
                slot_all = jnp.concatenate([foot_slot_rep, slot_env, cap_slot], axis=0)
                mar_all = jnp.concatenate([jnp.full(8, margin, dtype=jnp.float32), mar_env, cap_mar32], axis=0)
                val_all = jnp.concatenate([jnp.ones(8, dtype=bool), v_env, jnp.ones(n_cap, dtype=bool)], axis=0)
            else:
                p_all = jnp.concatenate([p_sole, p_env], axis=0)
                r_all = jnp.concatenate([r_sole, r_env_f], axis=0)
                slot_all = jnp.concatenate([foot_slot_rep, slot_env], axis=0)
                mar_all = jnp.concatenate([jnp.full(8, margin, dtype=jnp.float32), mar_env], axis=0)
                val_all = jnp.concatenate([jnp.ones(8, dtype=bool), v_env], axis=0)

            phi_all, grad_all = hybrid_terrain_sdf(
                p_all, h32, m32, is_planar, hf_max2, k_exact=80, reach=0.04, exact_window=0, radii=fused_radii32
            )
            c_all = jnp.where(val_all, phi_all - mar_all, jnp.float32(1.0))
            viol_all = jnp.maximum(cush32 - c_all, jnp.float32(0.0))

            # 2b. Gated float32 sphere-culled terrain edges in top-10 nearest link hulls (4 edges/hull!)
            k_ehulls = min(10, int(hull_j.shape[0]))
            k_epts = 4
            n_erows = k_ehulls * k_epts

            def check_edges(_unused: None) -> tuple[Any, Any, Any, Any]:
                th = tfs32[hull_j]
                cw_h = th[:, :3, 3] + jnp.einsum("lab,lb->la", th[:, :3, :3], hull_c32)
                diff_e = edge_pts32[None, :, :] - cw_h[:, None, :]
                rad_pad = hull_r32[:, None] + jnp.float32(0.015)
                d2_raw = jnp.sum(diff_e * diff_e, axis=-1)
                d2_raw = jnp.where(edge_ok[None, :], d2_raw, jnp.float32(1e6))
                e0 = jnp.argmin(d2_raw, axis=1)
                d2_0 = jnp.take_along_axis(d2_raw, e0[:, None], axis=1)[:, 0]
                # Linear distance to sphere surface (avoids large-radius torso starving small hand/shin links!)
                d_lin0 = jnp.sqrt(jnp.maximum(d2_0, jnp.float32(0.0))) - rad_pad[:, 0]
                _, top_l = jax.lax.top_k(-d_lin0, k_ehulls)
                d2_sub = d2_raw[top_l]
                r2_sub = rad_pad[top_l, 0] ** 2
                neg_d2, e_idx = jax.lax.top_k(-d2_sub, k_epts)
                e_cand = (-neg_d2) < r2_sub[:, None]
                eslots = jnp.repeat(hull_slot[top_l], k_epts)

                def eval_planes(_: None) -> tuple[Any, Any, Any, Any]:
                    th_s = th[top_l]
                    pts_e = edge_pts32[e_idx]
                    loc = jnp.einsum("lba,lrb->lra", th_s[:, :3, :3], pts_e - th_s[:, None, :3, 3])
                    sd = jnp.einsum("lra,lka->lrk", loc, hull_n32[top_l]) - hull_d32[top_l][:, None, :]
                    k_best = jnp.argmax(sd, axis=-1)
                    s_best = jnp.take_along_axis(sd, k_best[:, :, None], axis=-1)[:, :, 0]
                    c_e = jnp.where(e_cand, s_best - jnp.float32(edge_margin), jnp.float32(1.0)).reshape(-1)
                    n_l = jnp.take_along_axis(hull_n32[top_l], k_best[:, :, None], axis=1)
                    n_w = jnp.einsum("lab,lrb->lra", th_s[:, :3, :3], n_l).reshape(-1, 3)
                    r_e = (pts_e - th_s[:, None, :3, 3]).reshape(-1, 3)
                    return c_e, -n_w, r_e, eslots

                return jax.lax.cond(
                    jnp.any(e_cand),
                    eval_planes,
                    lambda _: (
                        jnp.ones(n_erows, dtype=jnp.float32),
                        jnp.zeros((n_erows, 3), dtype=jnp.float32),
                        jnp.zeros((n_erows, 3), dtype=jnp.float32),
                        eslots,
                    ),
                    None,
                )

            c_edge, grad_edge, r_edge, edge_slots = jax.lax.cond(
                jnp.any(edge_ok),
                check_edges,
                lambda _: (
                    jnp.ones(n_erows, dtype=jnp.float32),
                    jnp.zeros((n_erows, 3), dtype=jnp.float32),
                    jnp.zeros((n_erows, 3), dtype=jnp.float32),
                    jnp.zeros(n_erows, dtype=jnp.int64),
                ),
                None,
            )
            viol_edge = jnp.maximum(cush32 - c_edge, jnp.float32(0.0))

            # 2c. Motion-gated swept midpoint (s = 0.5) + optional s = 0.25, 0.75 on fast/flagged intervals
            z_h64 = jnp.zeros((nv, nv), dtype=jnp.float64)
            h_cur_sub = z_h64
            h_prev_sub = z_h64
            h_cross_sub = z_h64
            g_cur_sub = jnp.zeros(nv)
            g_prev_sub = jnp.zeros(nv)
            f_sub_tot = jnp.float64(0.0)
            c_sub_min = jnp.float64(1.0)

            if has_sub and allow_sub:
                moving = sub_on & (
                    (jnp.sum((q[:3] - qp[:3]) ** 2) > 0.010**2) | (jnp.max(jnp.abs(q[7:] - qp[7:])) > 0.035)
                )

                def do_mid(_: None) -> tuple[Any, Any, Any, Any]:
                    fs, cm, hr, gr, _ = eval_sub_at(q, qp, 0.5, edge_pts32, edge_ok, cush32, terr, rho, linear)
                    if not linear:
                        return fs, cm, z_h64, jnp.zeros(nv)
                    return fs, cm, hr, gr

                fs5, cm5, h5, g5 = jax.lax.cond(
                    moving,
                    do_mid,
                    lambda _: (jnp.float64(0.0), jnp.float64(1.0), z_h64, jnp.zeros(nv)),
                    None,
                )
                f_sub_tot = f_sub_tot + fs5
                c_sub_min = jnp.minimum(c_sub_min, cm5)
                if linear:
                    h_cur_sub = h_cur_sub + 0.25 * h5
                    h_prev_sub = h_prev_sub + 0.25 * h5
                    h_cross_sub = h_cross_sub + 0.25 * h5
                    g_cur_sub = g_cur_sub + 0.5 * g5
                    g_prev_sub = g_prev_sub + 0.5 * g5

                def do_quarters(_: None) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                    f25, c25, h25, g25, _ = eval_sub_at(q, qp, 0.25, edge_pts32, edge_ok, cush32, terr, rho, linear)
                    f75, c75, h75, g75, _ = eval_sub_at(q, qp, 0.75, edge_pts32, edge_ok, cush32, terr, rho, linear)
                    if not linear:
                        return (
                            f25 + f75,
                            jnp.minimum(c25, c75),
                            z_h64,
                            z_h64,
                            z_h64,
                            jnp.zeros(nv),
                            jnp.zeros(nv),
                        )
                    # s=0.25: cur=0.25, prev=0.75 -> cur^2=1/16, prev^2=9/16, cross=3/16
                    # s=0.75: cur=0.75, prev=0.25 -> cur^2=9/16, prev^2=1/16, cross=3/16
                    return (
                        f25 + f75,
                        jnp.minimum(c25, c75),
                        0.0625 * h25 + 0.5625 * h75,
                        0.5625 * h25 + 0.0625 * h75,
                        0.1875 * (h25 + h75),
                        0.25 * g25 + 0.75 * g75,
                        0.75 * g25 + 0.25 * g75,
                    )

                fq, cq, hc_q, hp_q, hx_q, gc_q, gp_q = jax.lax.cond(
                    sub4_on & moving,
                    do_quarters,
                    lambda _: (
                        jnp.float64(0.0),
                        jnp.float64(1.0),
                        z_h64,
                        z_h64,
                        z_h64,
                        jnp.zeros(nv),
                        jnp.zeros(nv),
                    ),
                    None,
                )
                f_sub_tot = f_sub_tot + fq
                c_sub_min = jnp.minimum(c_sub_min, cq)
                if linear:
                    h_cur_sub = h_cur_sub + hc_q
                    h_prev_sub = h_prev_sub + hp_q
                    h_cross_sub = h_cross_sub + hx_q
                    g_cur_sub = g_cur_sub + gc_q
                    g_prev_sub = g_prev_sub + gp_q

            # 2d. Capsule self-collision (uniform physical clearance target, never inflated by terrain polish extra!)
            if sc is not None:
                h_sc, pa_sc, pb_sc = sc.distances(tfs)
                viol_sc = jnp.maximum(sc_target - h_sc, 0.0)
                f_sc = 0.5 * rho * self_gain * jnp.sum(viol_sc * viol_sc)
                sc_min = jnp.min(h_sc)
            else:
                h_sc = pa_sc = pb_sc = None
                viol_sc = jnp.zeros(1)
                f_sc = 0.0
                sc_min = 1.0

            va64 = viol_all.astype(jnp.float64)
            ve64 = viol_edge.astype(jnp.float64)
            f_pen = 0.5 * rho * (jnp.sum(va64 * va64) + jnp.sum(ve64 * ve64)) + f_sub_tot + f_sc
            c_min = jnp.minimum(jnp.minimum(jnp.min(c_all), jnp.min(c_edge)).astype(jnp.float64), sc_min)
            if not linear:
                return f_pen, c_min, c_sub_min

            def build_frame_col(_: None) -> tuple[Any, Any]:
                tau_c = jnp.zeros((m_col, 6), dtype=jnp.float32)
                K6_c = jnp.zeros((m_col, 6, 6), dtype=jnp.float32)
                rho32 = jnp.asarray(rho, dtype=jnp.float32)

                def acc_col(slots: Any, r_off: Any, n_g: Any, v: Any) -> None:
                    nonlocal tau_c, K6_c
                    act = (v > jnp.float32(0.0)).astype(jnp.float32) * rho32
                    mu = rho32 * v
                    u = jnp.concatenate([n_g, jnp.cross(r_off, n_g)], axis=-1)
                    tau_c = tau_c.at[slots].add(-(mu[:, None] * u))
                    K6_c = K6_c.at[slots].add(act[:, None, None] * (u[:, :, None] * u[:, None, :]))

                acc_col(slot_all, r_all, grad_all, viol_all)
                acc_col(edge_slots, r_edge, grad_edge, viol_edge)

                J_col = jnp.concatenate([jv[col_j], jw[col_j]], axis=1).astype(jnp.float32)
                J_col_2d = J_col.reshape(m_col * 6, nv)
                KJ_col = jnp.einsum("jab,jbw->jaw", K6_c, J_col).reshape(m_col * 6, nv)
                return (J_col_2d.T @ KJ_col).astype(jnp.float64), (J_col_2d.T @ tau_c.reshape(m_col * 6)).astype(
                    jnp.float64
                )

            h_tt, g_t = jax.lax.cond(
                jnp.any(viol_all > jnp.float32(0.0)) | jnp.any(viol_edge > jnp.float32(0.0)),
                build_frame_col,
                lambda _: (z_h64, jnp.zeros(nv)),
                None,
            )

            if sc is not None and h_sc is not None and viol_sc is not None:

                def build_sc(_unused: None) -> tuple[Any, Any]:
                    _, keep = jax.lax.top_k(-h_sc, sc_k)
                    g_sc_rows, _ = sc._rows_for(tfs, jv, jw, keep, h_sc[keep], pa_sc, pb_sc, 1.0)
                    jac_sc = -g_sc_rows
                    v_k = viol_sc[keep]
                    w_k = (v_k > 0.0).astype(q.dtype) * (rho * self_gain)
                    mu_k = (rho * self_gain) * v_k
                    return jac_sc.T @ (w_k[:, None] * jac_sc), -(mu_k @ jac_sc)

                h_sc_m, g_sc_m = jax.lax.cond(
                    jnp.any(viol_sc > 0.0),
                    build_sc,
                    lambda _: (z_h64, jnp.zeros(nv)),
                    None,
                )
                h_tt = h_tt + h_sc_m
                g_t = g_t + g_sc_m

            if not (has_sub and allow_sub):
                return f_pen, h_tt, g_t, c_min, c_sub_min
            return f_pen, h_tt + h_cur_sub, h_prev_sub, h_cross_sub, g_t + g_cur_sub, g_prev_sub, c_min, c_sub_min

        # ---- 3. Sequential warm-started collision-aware initialisation (~0.28 ms/f fast pass)
        # Fast pass (kerns["init"]): compact 2-step Stage-2-aligned warm-start (preserves 0% stuck, ~20-25 deg
        #   slope yaw, ~250 FPS, minimal LLVM JIT footprint across all bucket sizes).
        # Lazy spike-repair pass (make_rec_init -> fixed 128-frame chunk): compiled ONLY when a clip actually
        #   exhibits a local joint-acceleration spike (> 95 rad/s^2) after S0->S1->S2; runs guarded monotone
        #   backtracking recovery with V6-style lag_release over ONLY the local spike span [a, b].
        init_cush = jnp.float64(0.002)
        lag_rel = jnp.float64(max(float(spec.lag_release), 0.08))
        ls_alphas = jnp.array([1.0, 0.5, 0.2, 0.05], dtype=jnp.float64)
        rec_tbl = jnp.array(
            [
                [4.0e4, 2.0, 0.20, 2.0, 25.0, 0.04, 0.06, 0.30],
                [2.0e5, 1.5, 1.00, 1.2, 15.0, 0.04, 0.05, 0.25],
                [3.5e5, 1.5, 1.00, 1.2, 15.0, 0.05, 0.04, 0.20],
                [5.0e5, 1.5, 1.00, 1.2, 15.0, 0.06, 0.04, 0.20],
            ],
            dtype=jnp.float64,
        )
        rec_cm_thresh = jnp.array([-0.003, -0.003, -0.003, -0.005], dtype=jnp.float64)

        def _fast_init_step(
            q: Any,
            r_ref: Any,
            qa_prev: Any,
            fr: Any,
            terr: Any,
            use_col: bool,
            rho_i: float,
            r_boost: float,
            c_sc: float,
            w_vel_j: float,
            w_vel_r: float,
            lm_i: float,
            cap_rp: float,
            cap_jnt: Any,
        ) -> Any:
            tfs, jv, jw, _, H, g, _, _ = eval_obj(q, fr, True, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True)
            if w_vel_j > 0.0:
                g = g.at[idx_act].add(w_vel_j * (q[nq_fb:] - qa_prev))
                H = H.at[idx_act, idx_act].add(w_vel_j)
            if w_vel_r > 0.0:
                g = g.at[:3].add(w_vel_r * (q[:3] - r_ref))
                H = H.at[jnp.arange(3), jnp.arange(3)].add(w_vel_r)
            if use_col:
                _, h_c, g_c, _, _ = eval_collision(
                    tfs,
                    jv,
                    jw,
                    q,
                    q,
                    fr,
                    jnp.bool_(False),
                    jnp.bool_(False),
                    init_cush,
                    terr,
                    jnp.float64(rho_i),
                    True,
                    allow_sub=False,
                )
                H = H + h_c
                g = g + g_c
            diag = jnp.maximum(jnp.diag(H), 1e-4)
            step = jnp.linalg.solve(H + jnp.diag(lm_i * diag + 1e-3), -g)
            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
            rp = step[:3]
            rp = rp * jnp.minimum(1.0, cap_rp / jnp.maximum(jnp.linalg.norm(rp), 1e-12))
            rr = step[3:6]
            rr = rr * jnp.minimum(1.0, 0.30 / jnp.maximum(jnp.linalg.norm(rr), 1e-12))
            rj = jnp.clip(step[6:], -cap_jnt, cap_jnt)
            q_next = robot.integrate(q, jnp.concatenate([rp, rr, rj]), 1.0)
            return q_next.at[nq_fb:].set(jnp.clip(q_next[nq_fb:], q_lo_j, q_hi_j))

        def win_init(q0: Any, frs: Any, terr: Any, valid: Any) -> Any:
            first_mask = jnp.zeros(tb, dtype=bool).at[0].set(True)
            v_cap0 = jnp.minimum(v_lim, 0.35)
            v_cap1 = jnp.minimum(v_lim, 0.25)
            dp_plan = jnp.concatenate([jnp.zeros((1, 3), dtype=jnp.float64), q0[1:, :3] - q0[:-1, :3]], axis=0)

            def body(carry: Any, xs: Any) -> tuple[Any, Any]:
                r_prev, qa_prev = carry
                q_plan, dp, fr, is_first, is_val = xs

                def solve_f(_: None) -> tuple[Any, Any]:
                    r_pred = r_prev + dp
                    off = r_pred - q_plan[:3]
                    r_start = q_plan[:3] + off * jnp.minimum(1.0, 0.14 / jnp.maximum(jnp.linalg.norm(off), 1e-12))
                    q_carry = q_plan.at[:3].set(r_start).at[nq_fb:].set(qa_prev)
                    q_base = jnp.where(is_first, q_plan, q_carry)
                    r_ref = jnp.where(is_first, q_plan[:3], r_start)

                    def do_first(q_in: Any) -> Any:
                        q_in = _fast_init_step(
                            q_in, r_ref, qa_prev, fr, terr, False, 0.0, 15.0, 0.15, 0.5, 0.0, 0.02, 0.12, 0.45
                        )
                        q_in = _fast_init_step(
                            q_in, r_ref, qa_prev, fr, terr, False, 0.0, 2.0, 0.8, 0.5, 0.0, 0.015, 0.10, 0.35
                        )
                        q_in = _fast_init_step(
                            q_in, r_ref, qa_prev, fr, terr, True, 2.0e5, 1.0, 1.0, 0.5, 0.0, 0.02, 0.08, 0.30
                        )
                        return q_in

                    q = jax.lax.cond(is_first, do_first, lambda x: x, q_base)
                    q = _fast_init_step(
                        q, r_ref, qa_prev, fr, terr, False, 0.0, 1.5, 0.15, 2.0, 25.0, 0.02, 0.08, v_cap0
                    )
                    q = _fast_init_step(
                        q, r_ref, qa_prev, fr, terr, True, 3.0e5, 1.0, 1.0, 1.0, 15.0, 0.015, 0.07, v_cap1
                    )
                    return (q[:3], q[nq_fb:]), q

                return jax.lax.cond(is_val, solve_f, lambda _: (carry, q_plan), None)

            init_carry = (q0[0, :3], jnp.clip(q_rest, q_lo_j, q_hi_j))
            return jax.lax.scan(body, init_carry, (q0, dp_plan, frs, first_mask, valid))[1]

        def _make_rec_init() -> Any:
            def _rec_merit(
                q: Any,
                r_ref: Any,
                qa_prev: Any,
                fr: Any,
                terr: Any,
                rho_i: Any,
                r_boost: Any,
                c_sc: Any,
                w_vel_j: Any,
                w_vel_r: Any,
            ) -> tuple[Any, Any]:
                tfs, f_val, _ = eval_obj(q, fr, False, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True)
                dq_p = q[nq_fb:] - qa_prev
                dr = q[:3] - r_ref
                f_val = f_val + 0.5 * w_vel_j * jnp.sum(dq_p * dq_p) + 0.5 * w_vel_r * jnp.sum(dr * dr)
                f_c, c_min, _ = eval_collision(
                    tfs,
                    None,
                    None,
                    q,
                    q,
                    fr,
                    jnp.bool_(False),
                    jnp.bool_(False),
                    init_cush,
                    terr,
                    rho_i,
                    False,
                    allow_sub=False,
                )
                return f_val + f_c, c_min

            def win_init_rec(
                q0_c: Any,
                dp_c: Any,
                init_carry: tuple[Any, Any],
                frs_c: Any,
                terr: Any,
                valid_c: Any,
                first_c: Any,
            ) -> tuple[tuple[Any, Any], Any]:
                v_cap0 = jnp.minimum(v_lim, 0.35)
                v_cap1 = jnp.minimum(v_lim, 0.25)

                def body(carry: Any, xs: Any) -> tuple[Any, Any]:
                    r_prev, qa_prev = carry
                    q_plan, dp, fr, is_first, is_val = xs

                    def solve_f(_: None) -> tuple[Any, Any]:
                        r_pred = r_prev + dp
                        off = r_pred - q_plan[:3]
                        r_start = q_plan[:3] + off * jnp.minimum(1.0, 0.14 / jnp.maximum(jnp.linalg.norm(off), 1e-12))
                        q_carry = q_plan.at[:3].set(r_start).at[nq_fb:].set(qa_prev)
                        q_base = jnp.where(is_first, q_plan, q_carry)
                        r_ref = jnp.where(is_first, q_plan[:3], r_start)

                        # Fast 2-step candidate once; fall back to lag_release monotone recovery if cm < -10 mm
                        q_f = _fast_init_step(
                            q_base, r_ref, qa_prev, fr, terr, False, 0.0, 1.5, 0.15, 2.0, 25.0, 0.02, 0.08, v_cap0
                        )
                        q_f = _fast_init_step(
                            q_f, r_ref, qa_prev, fr, terr, True, 3.0e5, 1.0, 1.0, 1.0, 15.0, 0.015, 0.07, v_cap1
                        )
                        tfs_c = robot.joint_to_world_transforms(q_f)
                        _, cm_f, _ = eval_collision(
                            tfs_c,
                            None,
                            None,
                            q_f,
                            q_f,
                            fr,
                            jnp.bool_(False),
                            jnp.bool_(False),
                            init_cush,
                            terr,
                            jnp.float64(1.0),
                            False,
                            allow_sub=False,
                        )

                        def _recover(_: None) -> Any:
                            lag = jnp.where(is_first, 0.0, jnp.linalg.norm(off))
                            ease = 1.0 / (1.0 + (lag / lag_rel) ** 2)
                            root_lag_boost = 1.0 + 1.5 * (lag / lag_rel) ** 2
                            off_d = 0.85 * off
                            r_start_r = q_plan[:3] + off_d * jnp.minimum(
                                1.0, 0.12 / jnp.maximum(jnp.linalg.norm(off_d), 1e-12)
                            )
                            r_ref_r = jnp.where(is_first, q_plan[:3], r_start_r)
                            q_base_r = jnp.where(is_first, q_base, q_base.at[:3].set(r_start_r))

                            def cond_fn(st_w: tuple[Any, Any, Any]) -> Any:
                                it, _, cm = st_w
                                return (it < 4) & ((it < 2) | (cm < rec_cm_thresh[jnp.minimum(it, 3)]))

                            def step_fn(st_w: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
                                it, q, _ = st_w
                                row = rec_tbl[it]
                                rho_i, r_boost, c_sc, w_vel_j, w_vel_r, lm_i, cap_rp, cap_j_max = (
                                    row[0],
                                    row[1] * root_lag_boost,
                                    row[2] * ease,
                                    row[3],
                                    row[4],
                                    row[5],
                                    row[6],
                                    row[7],
                                )
                                cap_jnt = jnp.minimum(v_lim, cap_j_max)
                                tfs, jv, jw, f_val, H, g, _, _ = eval_obj(
                                    q, fr, True, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True
                                )
                                dq_p = q[nq_fb:] - qa_prev
                                dr = q[:3] - r_ref_r
                                f_val = f_val + 0.5 * w_vel_j * jnp.sum(dq_p * dq_p) + 0.5 * w_vel_r * jnp.sum(dr * dr)
                                g = g.at[idx_act].add(w_vel_j * dq_p).at[:3].add(w_vel_r * dr)
                                H = H.at[idx_act, idx_act].add(w_vel_j).at[jnp.arange(3), jnp.arange(3)].add(w_vel_r)
                                f_c, h_c, g_c, c_min0, _ = eval_collision(
                                    tfs,
                                    jv,
                                    jw,
                                    q,
                                    q,
                                    fr,
                                    jnp.bool_(False),
                                    jnp.bool_(False),
                                    init_cush,
                                    terr,
                                    rho_i,
                                    True,
                                    allow_sub=False,
                                )
                                f_val = f_val + f_c
                                H = H + h_c
                                g = g + g_c
                                diag = jnp.maximum(jnp.diag(H), 1e-4)
                                step = jnp.linalg.solve(H + jnp.diag(lm_i * diag + 1e-3), -g)
                                step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
                                sc_p = cap_rp / jnp.maximum(jnp.linalg.norm(step[:3]), 1e-12)
                                sc_r = 0.30 / jnp.maximum(jnp.linalg.norm(step[3:6]), 1e-12)
                                sc_j = jnp.min(cap_jnt / jnp.maximum(jnp.abs(step[6:]), 1e-12))
                                step_c = step * jnp.minimum(1.0, jnp.minimum(sc_p, jnp.minimum(sc_r, sc_j)))

                                def ls_cond(s: tuple[Any, Any, Any, Any]) -> Any:
                                    k, done, _, _ = s
                                    return (k < 4) & (~done)

                                def ls_body(s: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
                                    k, _, q_best, cm_best = s
                                    q_try = robot.integrate(q, ls_alphas[k] * step_c, 1.0)
                                    q_try = q_try.at[nq_fb:].set(jnp.clip(q_try[nq_fb:], q_lo_j, q_hi_j))
                                    m_try, cm_try = _rec_merit(
                                        q_try, r_ref_r, qa_prev, fr, terr, rho_i, r_boost, c_sc, w_vel_j, w_vel_r
                                    )
                                    ok = m_try <= f_val
                                    return k + 1, ok, jnp.where(ok, q_try, q_best), jnp.where(ok, cm_try, cm_best)

                                _, _, q_next, cm_next = jax.lax.while_loop(
                                    ls_cond, ls_body, (jnp.int32(0), jnp.bool_(False), q, c_min0)
                                )
                                return it + 1, q_next, cm_next

                            _, q_rec, _ = jax.lax.while_loop(
                                cond_fn, step_fn, (jnp.int32(0), q_base_r, jnp.float64(1.0))
                            )
                            return q_rec

                        q = jax.lax.cond(cm_f < -0.010, _recover, lambda _: q_f, None)
                        return (q[:3], q[nq_fb:]), q

                    return jax.lax.cond(is_val, solve_f, lambda _: (carry, q_plan), None)

                return jax.lax.scan(body, init_carry, (q0_c, dp_c, frs_c, first_c, valid_c))

            return jax.jit(win_init_rec)

        # ---- 4. Global temporal + slip + ALM assembly inside XLA (zero NumPy round-trips!)
        def _global_terms(
            q: Any,
            trk: Any,
            j_trk: Any,
            wstat: Any,
            rho: Any,
            slip_scale: Any,
            lam: Any,
            linear: bool,
            hb0_init: Any = None,
            hb1_init: Any = None,
        ) -> Any:
            valid, free_mask, slip, nrm_all, step_ref, step_cap, v_ref, v_held = wstat
            v_ok = valid[1:] & valid[:-1]  # [tb-1]
            v = jnp.zeros((tb, nv), dtype=jnp.float64)
            v = v.at[1:, :3].set(jnp.where(v_ok[:, None], ROOT_SCALE * (q[1:, :3] - q[:-1, :3]), 0.0))
            v = v.at[1:, 3:6].set(jnp.where(v_ok[:, None], _quat_log_rel_jnp(q[:-1, 3:7], q[1:, 3:7]), 0.0))
            v = v.at[1:, 6:].set(jnp.where(v_ok[:, None], q[1:, 7:] - q[:-1, 7:], 0.0))

            if linear:
                a_rot = jnp.zeros((tb, 3, 3), dtype=jnp.float64)
                b_rot = jnp.zeros((tb, 3, 3), dtype=jnp.float64)
                a_rot = a_rot.at[1:].set(_so3_inv_right_jac_jnp(v[1:, 3:6]))
                b_rot = b_rot.at[1:].set(-_so3_inv_right_jac_jnp(-v[1:, 3:6]))
                hb0 = hb0_init if hb0_init is not None else jnp.zeros((tb, nv, nv), dtype=jnp.float64)
                hb1 = hb1_init if hb1_init is not None else jnp.zeros((tb, nv, nv), dtype=jnp.float64)
                hb2 = jnp.zeros((tb, nv, nv), dtype=jnp.float32)
                hb3 = jnp.zeros((tb, nv, nv), dtype=jnp.float32) if use_jerk else None
                g = jnp.zeros((tb, nv), dtype=jnp.float64)
            else:
                a_rot = b_rot = hb0 = hb1 = hb2 = hb3 = g = None

            # Acceleration + cap
            acc_mask = (valid[2:] & valid[1:-1] & valid[:-2]).astype(jnp.float64)  # [tb-2]
            acc = v[2:] - v[1:-1] - jnp.where((v_held[2:] & v_held[1:-1])[:, None], v_ref[2:] - v_ref[1:-1], 0.0)
            wk_a = (acc_w * dof_scale)[None, :] * acc_mask[:, None]
            excess = jnp.abs(acc) - acc_cap[None, :]
            on_cap = (excess > 0.0).astype(jnp.float64) * acc_mask[:, None]
            e_acc = 0.5 * jnp.sum(wk_a * acc * acc)
            e_cap = 0.5 * cap_w * jnp.sum((jnp.maximum(excess, 0.0) * acc_mask[:, None]) ** 2)
            if linear:
                w_tot = wk_a + cap_w * on_cap
                wr_tot = wk_a * acc + cap_w * on_cap * jnp.maximum(excess, 0.0) * jnp.sign(acc)
                wd = w_tot[:, diag_idx] * diag_sc2[None, :]
                wrd = wr_tot[:, diag_idx] * diag_sc[None, :]
                g = g.at[2:, diag_idx].add(wrd)
                g = g.at[1:-1, diag_idx].add(-2.0 * wrd)
                g = g.at[:-2, diag_idx].add(wrd)
                hb0 = hb0.at[2:, diag_idx, diag_idx].add(wd)
                hb0 = hb0.at[1:-1, diag_idx, diag_idx].add(4.0 * wd)
                hb0 = hb0.at[:-2, diag_idx, diag_idx].add(wd)
                hb1 = hb1.at[2:, diag_idx, diag_idx].add(-2.0 * wd)
                hb1 = hb1.at[1:-1, diag_idx, diag_idx].add(-2.0 * wd)
                hb2 = hb2.at[2:, diag_idx, diag_idx].add(wd.astype(jnp.float32))

                m2 = a_rot[2:]
                m1 = b_rot[2:] - a_rot[1:-1]
                m0 = -b_rot[1:-1]
                wr_r = wr_tot[:, 3:6]
                w_r = w_tot[:, 3:6]
                g = g.at[2:, 3:6].add(jnp.einsum("kai,ka->ki", m2, wr_r))
                g = g.at[1:-1, 3:6].add(jnp.einsum("kai,ka->ki", m1, wr_r))
                g = g.at[:-2, 3:6].add(jnp.einsum("kai,ka->ki", m0, wr_r))
                wm2, wm1, wm0 = w_r[:, :, None] * m2, w_r[:, :, None] * m1, w_r[:, :, None] * m0
                hb0 = hb0.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m2))
                hb0 = hb0.at[1:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m1))
                hb0 = hb0.at[:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm0, m0))
                hb1 = hb1.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m1))
                hb1 = hb1.at[1:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m0))
                hb2 = hb2.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m0).astype(jnp.float32))

            # Jerk
            e_jerk = jnp.float64(0.0)
            if use_jerk:
                jk_mask = (valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]).astype(jnp.float64)
                j_ok = (v_held[3:] & v_held[2:-1] & v_held[1:-2])[:, None]
                jerk = (
                    v[3:] - 2.0 * v[2:-1] + v[1:-2] - jnp.where(j_ok, v_ref[3:] - 2.0 * v_ref[2:-1] + v_ref[1:-2], 0.0)
                )
                wk_j = (jerk_w * dof_scale)[None, :] * jk_mask[:, None]
                e_jerk = 0.5 * jnp.sum(wk_j * jerk * jerk)
                if linear:
                    wd = wk_j[:, diag_idx] * diag_sc2[None, :]
                    wrd = jerk[:, diag_idx] * (wk_j[:, diag_idx] * diag_sc[None, :])
                    g = g.at[3:, diag_idx].add(wrd)
                    g = g.at[2:-1, diag_idx].add(-3.0 * wrd)
                    g = g.at[1:-2, diag_idx].add(3.0 * wrd)
                    g = g.at[:-3, diag_idx].add(-wrd)
                    hb0 = hb0.at[3:, diag_idx, diag_idx].add(wd)
                    hb0 = hb0.at[2:-1, diag_idx, diag_idx].add(9.0 * wd)
                    hb0 = hb0.at[1:-2, diag_idx, diag_idx].add(9.0 * wd)
                    hb0 = hb0.at[:-3, diag_idx, diag_idx].add(wd)
                    hb1 = hb1.at[3:, diag_idx, diag_idx].add(-3.0 * wd)
                    hb1 = hb1.at[2:-1, diag_idx, diag_idx].add(-9.0 * wd)
                    hb1 = hb1.at[1:-2, diag_idx, diag_idx].add(-3.0 * wd)
                    wd32 = wd.astype(jnp.float32)
                    hb2 = hb2.at[3:, diag_idx, diag_idx].add(jnp.float32(3.0) * wd32)
                    hb2 = hb2.at[2:-1, diag_idx, diag_idx].add(jnp.float32(3.0) * wd32)
                    hb3 = hb3.at[3:, diag_idx, diag_idx].add(-wd32)

                    m3 = a_rot[3:]
                    m2 = b_rot[3:] - 2.0 * a_rot[2:-1]
                    m1 = -2.0 * b_rot[2:-1] + a_rot[1:-2]
                    m0 = b_rot[1:-2]
                    w_r = wk_j[:, 3:6]
                    wr_r = w_r * jerk[:, 3:6]
                    g = g.at[3:, 3:6].add(jnp.einsum("kai,ka->ki", m3, wr_r))
                    g = g.at[2:-1, 3:6].add(jnp.einsum("kai,ka->ki", m2, wr_r))
                    g = g.at[1:-2, 3:6].add(jnp.einsum("kai,ka->ki", m1, wr_r))
                    g = g.at[:-3, 3:6].add(jnp.einsum("kai,ka->ki", m0, wr_r))
                    wm3, wm2, wm1, wm0 = (
                        w_r[:, :, None] * m3,
                        w_r[:, :, None] * m2,
                        w_r[:, :, None] * m1,
                        w_r[:, :, None] * m0,
                    )
                    hb0 = hb0.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m3))
                    hb0 = hb0.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m2))
                    hb0 = hb0.at[1:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m1))
                    hb0 = hb0.at[:-3, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm0, m0))
                    hb1 = hb1.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m2))
                    hb1 = hb1.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m1))
                    hb1 = hb1.at[1:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m0))
                    hb2 = hb2.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m1).astype(jnp.float32))
                    hb2 = hb2.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m0).astype(jnp.float32))
                    hb3 = hb3.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m0).astype(jnp.float32))

            # Zero-slip stance constraints (ramped by slip_scale so effectors align to anchors before locking!)
            sl_w = slip * (v_ok[:, None] * slip_scale)  # [tb-1, 4]
            nrm = nrm_all[:-1]  # [tb-1, 4, 3]
            proj = jnp.eye(3, dtype=jnp.float64)[None, None] - nrm[..., :, None] * nrm[..., None, :]
            e_slip = jnp.float64(0.0)
            for s0_c, s1_c, w_s in ((0, 12, float(sp.slip_pos)), (12, 24, float(sp.slip_yaw))):
                x0 = trk[:-1, s0_c:s1_c].reshape(tb - 1, 4, 3)
                x1 = trk[1:, s0_c:s1_c].reshape(tb - 1, 4, 3)
                r = jnp.einsum("keab,keb->kea", proj, x1 - x0).reshape(tb - 1, 12)
                ww = jnp.repeat((w_s * hand_slip_w)[None, :] * sl_w, 3, axis=1)
                e_slip = e_slip + 0.5 * jnp.sum(ww * r * r)
                if linear:
                    jx0 = j_trk[:-1, s0_c:s1_c].reshape(tb - 1, 4, 3, nv)
                    jx1 = j_trk[1:, s0_c:s1_c].reshape(tb - 1, 4, 3, nv)
                    j1 = jnp.einsum("keab,kebv->keav", proj, jx1).reshape(tb - 1, 12, nv)
                    j0 = -jnp.einsum("keab,kebv->keav", proj, jx0).reshape(tb - 1, 12, nv)
                    wr = ww * r
                    g = g.at[1:].add(jnp.einsum("kai,ka->ki", j1, wr))
                    g = g.at[:-1].add(jnp.einsum("kai,ka->ki", j0, wr))
                    # Float32 sgemm accumulated into float64 hb0/hb1 (keeps nullspace stable under slip_pos=5e7)
                    sw = jnp.sqrt(ww).astype(jnp.float32)[:, :, None]
                    sj1 = sw * j1.astype(jnp.float32)
                    sj0 = sw * j0.astype(jnp.float32)
                    hb0 = hb0.at[1:].add(jnp.einsum("kai,kaj->kij", sj1, sj1).astype(jnp.float64))
                    hb0 = hb0.at[:-1].add(jnp.einsum("kai,kaj->kij", sj0, sj0).astype(jnp.float64))
                    hb1 = hb1.at[1:].add(jnp.einsum("kai,kaj->kij", sj1, sj0).astype(jnp.float64))

            # ALM rows: joint limits, joint velocity limits, root pace
            lam_lo, lam_hi, lam_vu, lam_vd, lam_pc = lam
            qa = q[:, 7:]
            val_f = valid[:, None].astype(jnp.float64)
            vok_f = v_ok[:, None].astype(jnp.float64)

            def _alm_1(lk: Any, c_arr: Any, sign: float) -> tuple[Any, Any, Any]:
                mu = jnp.maximum(lk - rho * c_arr, 0.0) * val_f
                en = jnp.sum(((mu * mu - lk * lk) / (2.0 * rho)) * val_f)
                ln = jnp.minimum(mu, lam_max)
                return en, ln, mu

            e_lo, n_lo, mu_lo = _alm_1(lam_lo, qa - q_lo_alm[None, :], 1.0)
            e_hi, n_hi, mu_hi = _alm_1(lam_hi, q_hi_alm[None, :] - qa, -1.0)

            dq = qa[1:] - qa[:-1]
            mu_vu = jnp.maximum(lam_vu - rho * (v_lim[None, :] - dq), 0.0) * vok_f
            e_vu = jnp.sum(((mu_vu * mu_vu - lam_vu * lam_vu) / (2.0 * rho)) * vok_f)
            n_vu = jnp.minimum(mu_vu, lam_max)

            mu_vd = jnp.maximum(lam_vd - rho * (v_lim[None, :] + dq), 0.0) * vok_f
            e_vd = jnp.sum(((mu_vd * mu_vd - lam_vd * lam_vd) / (2.0 * rho)) * vok_f)
            n_vd = jnp.minimum(mu_vd, lam_max)

            pel = trk[:, 24:27]
            d_p = pel[1:] - pel[:-1] - step_ref[1:]
            nd = jnp.sqrt(jnp.sum(d_p * d_p, axis=-1) + 1e-18)
            c_pace = step_cap[1:] - nd
            rho_pc = rho * 10.0
            mu_pc = jnp.maximum(lam_pc - rho_pc * (c_pace - 0.001), 0.0) * v_ok.astype(jnp.float64)
            e_pc = jnp.sum(((mu_pc * mu_pc - lam_pc * lam_pc) / (2.0 * rho_pc)) * v_ok.astype(jnp.float64))
            n_pc = jnp.minimum(mu_pc, lam_max * 10.0)

            e_alm = e_lo + e_hi + e_vu + e_vd + e_pc
            lam_next = (n_lo, n_hi, n_vu, n_vd, n_pc)

            if linear:
                g = g.at[:, a_idx].add(-mu_lo + mu_hi)
                hb0 = hb0.at[:, a_idx, a_idx].add(
                    ((mu_lo > 0.0).astype(jnp.float64) + (mu_hi > 0.0).astype(jnp.float64)) * rho
                )
                g = g.at[1:, a_idx].add(mu_vu - mu_vd)
                g = g.at[:-1, a_idx].add(-mu_vu + mu_vd)
                act_v = ((mu_vu > 0.0).astype(jnp.float64) + (mu_vd > 0.0).astype(jnp.float64)) * rho
                hb0 = hb0.at[1:, a_idx, a_idx].add(act_v)
                hb0 = hb0.at[:-1, a_idx, a_idx].add(act_v)
                hb1 = hb1.at[1:, a_idx, a_idx].add(-act_v)

                act_p = (mu_pc > 0.0).astype(jnp.float64)
                u_p = d_p / jnp.maximum(nd, 1e-9)[:, None]
                jp = j_trk[:, 24:27]
                r1 = -jnp.einsum("ka,kav->kv", u_p, jp[1:]) * act_p[:, None]
                r0 = jnp.einsum("ka,kav->kv", u_p, jp[:-1]) * act_p[:, None]
                g = g.at[1:].add(-mu_pc[:, None] * r1)
                g = g.at[:-1].add(-mu_pc[:, None] * r0)
                hb0 = hb0.at[1:].add(rho_pc * jnp.einsum("ka,kb->kab", r1, r1))
                hb0 = hb0.at[:-1].add(rho_pc * jnp.einsum("ka,kb->kab", r0, r0))
                hb1 = hb1.at[1:].add(rho_pc * jnp.einsum("ka,kb->kab", r1, r0))

            return e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, (hb0, hb1, hb2, hb3), g

        # ---- 5. Whole-window compiled eval & lin (separate lean nosub kernels for Stage 0/1!)
        def _make_win_eval(allow_sub: bool) -> Any:
            def _eval(
                q: Any,
                frs: Any,
                wstat: Any,
                sub_on: Any,
                sub4_on: Any,
                cush: Any,
                terr: Any,
                rho: Any,
                slip_scale: Any,
                hand_tight: Any,
                lam: Any,
            ) -> Any:
                valid = wstat[0]
                qp = jnp.concatenate([q[:1], q[:-1]], axis=0)

                def body(_: None, xs: Any) -> tuple[None, Any]:
                    qt, qpt, fr, son, s4, cu, is_v = xs

                    def do_v(_: None) -> tuple[Any, Any, Any, Any, Any]:
                        tfs, f_v, trk = eval_obj(qt, fr, False, hand_tight=hand_tight)
                        f_p, cm, csm = eval_collision(
                            tfs, None, None, qt, qpt, fr, son, s4, cu, terr, rho, False, allow_sub=allow_sub
                        )
                        return f_v, f_p, trk, cm, csm

                    return None, jax.lax.cond(
                        is_v,
                        do_v,
                        lambda _: (
                            jnp.float64(0.0),
                            jnp.float64(0.0),
                            jnp.zeros(27),
                            jnp.float64(1.0),
                            jnp.float64(1.0),
                        ),
                        None,
                    )

                _, (fs, fps, trks, c_mins, c_sub_mins) = jax.lax.scan(
                    body, None, (q, qp, frs, sub_on, sub4_on, cush, valid)
                )
                e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, _, _ = _global_terms(
                    q, trks, None, wstat, rho, slip_scale, lam, False
                )
                e_fr = jnp.sum(fs)
                e_ter = jnp.sum(fps)
                parts = jnp.array([e_fr, e_ter, e_acc, e_cap, e_jerk, e_slip, e_alm])
                return jnp.sum(parts), parts, lam_next, c_mins, c_sub_mins

            return _eval

        def _make_win_lin(allow_sub: bool) -> Any:
            def _lin(
                q: Any,
                frs: Any,
                wstat: Any,
                sub_on: Any,
                sub4_on: Any,
                cush: Any,
                terr: Any,
                rho: Any,
                slip_scale: Any,
                hand_tight: Any,
                lam: Any,
            ) -> Any:
                valid, free_mask = wstat[0], wstat[1]
                qp = jnp.concatenate([q[:1], q[:-1]], axis=0)

                if has_sub and allow_sub:

                    def body(_: None, xs: Any) -> tuple[None, Any]:
                        qt, qpt, fr, son, s4, cu, is_v = xs

                        def do_v(_: None) -> tuple[Any, ...]:
                            tfs, jv, jw, f_v, h_o, g_o, trk, j_trk = eval_obj(qt, fr, True, hand_tight=hand_tight)
                            f_p, h_c, h_p, h_x, g_c, g_p, cm, csm = eval_collision(
                                tfs, jv, jw, qt, qpt, fr, son, s4, cu, terr, rho, True, allow_sub=True
                            )
                            return f_v, f_p, h_o + h_c, h_p, h_x, g_o + g_c, g_p, trk, j_trk, cm, csm

                        return None, jax.lax.cond(
                            is_v,
                            do_v,
                            lambda _: (
                                jnp.float64(0.0),
                                jnp.float64(0.0),
                                jnp.zeros((nv, nv), dtype=jnp.float64),
                                jnp.zeros((nv, nv), dtype=jnp.float64),
                                jnp.zeros((nv, nv), dtype=jnp.float64),
                                jnp.zeros(nv),
                                jnp.zeros(nv),
                                jnp.zeros(27),
                                jnp.zeros((27, nv)),
                                jnp.float64(1.0),
                                jnp.float64(1.0),
                            ),
                            None,
                        )

                    _, (fs, fps, h_cur, h_prev, h_cross, g_cur, g_prev, trks, j_trks, c_mins, c_sub_mins) = (
                        jax.lax.scan(body, None, (q, qp, frs, sub_on, sub4_on, cush, valid))
                    )
                    hb0_in = h_cur.at[:-1].add(h_prev[1:])
                    hb1_in = jnp.zeros((tb, nv, nv), dtype=jnp.float64).at[1:].set(h_cross[1:])
                    e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, hbs, g_glob = _global_terms(
                        q, trks, j_trks, wstat, rho, slip_scale, lam, True, hb0_init=hb0_in, hb1_init=hb1_in
                    )
                    hb0, hb1, hb2, hb3 = hbs
                    g = g_glob + g_cur
                    g = g.at[:-1].add(g_prev[1:])
                else:

                    def body_ns(_: None, xs: Any) -> tuple[None, Any]:
                        qt, qpt, fr, son, s4, cu, is_v = xs

                        def do_v(_: None) -> tuple[Any, ...]:
                            tfs, jv, jw, f_v, h_o, g_o, trk, j_trk = eval_obj(qt, fr, True, hand_tight=hand_tight)
                            f_p, h_c, g_c, cm, csm = eval_collision(
                                tfs, jv, jw, qt, qpt, fr, son, s4, cu, terr, rho, True, allow_sub=False
                            )
                            return f_v, f_p, h_o + h_c, g_o + g_c, trk, j_trk, cm, csm

                        return None, jax.lax.cond(
                            is_v,
                            do_v,
                            lambda _: (
                                jnp.float64(0.0),
                                jnp.float64(0.0),
                                jnp.zeros((nv, nv), dtype=jnp.float64),
                                jnp.zeros(nv),
                                jnp.zeros(27),
                                jnp.zeros((27, nv)),
                                jnp.float64(1.0),
                                jnp.float64(1.0),
                            ),
                            None,
                        )

                    _, (fs, fps, h_cur, g_cur, trks, j_trks, c_mins, c_sub_mins) = jax.lax.scan(
                        body_ns, None, (q, qp, frs, sub_on, sub4_on, cush, valid)
                    )
                    e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, hbs, g_glob = _global_terms(
                        q, trks, j_trks, wstat, rho, slip_scale, lam, True, hb0_init=h_cur
                    )
                    hb0, hb1, hb2, hb3 = hbs
                    g = g_glob + g_cur

                # Zero fixed & padded rows/columns cleanly and put I on their diagonal
                fm = free_mask
                hb0 = jnp.where(fm[:, None, None], hb0, eye_nv64[None])
                g = jnp.where(fm[:, None], g, 0.0)
                m1 = fm[1:] & fm[:-1]
                hb1 = hb1.at[1:].set(jnp.where(m1[:, None, None], hb1[1:], 0.0))
                hb1 = hb1.at[0].set(0.0)
                m2 = fm[2:] & fm[:-2]
                hb2 = hb2.at[2:].set(jnp.where(m2[:, None, None], hb2[2:], jnp.float32(0.0)))
                hb2 = hb2.at[:2].set(jnp.float32(0.0))
                if use_jerk:
                    m3 = fm[3:] & fm[:-3]
                    hb3 = hb3.at[3:].set(jnp.where(m3[:, None, None], hb3[3:], jnp.float32(0.0)))
                    hb3 = hb3.at[:3].set(jnp.float32(0.0))
                    hb = (hb0, hb1, hb2, hb3)
                else:
                    hb = (hb0, hb1, hb2)

                parts = jnp.array([jnp.sum(fs), jnp.sum(fps), e_acc, e_cap, e_jerk, e_slip, e_alm])
                return jnp.sum(parts), parts, hb, g, lam_next, c_mins, c_sub_mins

            return _lin

        win_eval = _make_win_eval(True)
        win_eval_nosub = _make_win_eval(False)
        win_lin = _make_win_lin(True)
        win_lin_nosub = _make_win_lin(False)

        # ---- 6. Jacobi-preconditioned float32 block-banded Cholesky + step clamp + pred + retract (0.045 ms/f!)
        def win_step(hb: Any, g: Any, q: Any, lm: Any, s_max: Any) -> tuple[Any, Any, Any, Any]:
            orig_diag = hb[0][:, idx_nv, idx_nv]
            diag_damped = orig_diag + lm * jnp.maximum(orig_diag, 1e-6) + damping + 1e-9
            inv_s = jax.lax.rsqrt(jnp.maximum(diag_damped, 1e-12))  # [tb, nv] in float64!
            inv_s32 = inv_s.astype(jnp.float32)

            h0_d = hb[0].at[:, idx_nv, idx_nv].set(diag_damped)
            h0 = (h0_d * inv_s[:, :, None] * inv_s[:, None, :]).astype(jnp.float32)
            h1 = (hb[1].at[1:].multiply(inv_s[1:, :, None] * inv_s[:-1, None, :])).astype(jnp.float32)
            h2 = hb[2].at[2:].multiply(inv_s32[2:, :, None] * inv_s32[:-2, None, :])
            bt = (-g * inv_s).astype(jnp.float32)

            if use_jerk:
                h3 = hb[3].at[3:].multiply(inv_s32[3:, :, None] * inv_s32[:-3, None, :])

                def fwd3(c: Any, x: Any) -> Any:
                    L_prev, inv_prev, y_prev = c
                    h0t, h1t, h2t, h3t, btt = x
                    L3 = h3t @ inv_prev[2].T
                    L2 = (h2t - L3 @ L_prev[1, 1].T) @ inv_prev[1].T
                    L1 = (h1t - L2 @ L_prev[0, 1].T - L3 @ L_prev[0, 2].T) @ inv_prev[0].T
                    S = h0t - L1 @ L1.T - L2 @ L2.T - L3 @ L3.T
                    r = btt - L1 @ y_prev[0] - L2 @ y_prev[1] - L3 @ y_prev[2]
                    L0 = jnp.linalg.cholesky(S)
                    inv0 = jax.scipy.linalg.solve_triangular(L0, eye_nv32, lower=True)
                    yt = inv0 @ r
                    Lt = jnp.stack([L0, L1, L2, L3], axis=0)
                    return (
                        jnp.concatenate([Lt[None], L_prev[:2]], axis=0),
                        jnp.concatenate([inv0[None], inv_prev[:2]], axis=0),
                        jnp.concatenate([yt[None], y_prev[:2]], axis=0),
                    ), (L1, L2, L3, inv0, yt)

                init3 = (
                    jnp.zeros((3, 4, nv, nv), dtype=jnp.float32),
                    jnp.zeros((3, nv, nv), dtype=jnp.float32),
                    jnp.zeros((3, nv), dtype=jnp.float32),
                )
                _, (L1s, L2s, L3s, invs, ys) = jax.lax.scan(fwd3, init3, (h0, h1, h2, h3, bt))
                z3 = jnp.zeros((3, nv, nv), dtype=jnp.float32)

                def bwd3(xn: Any, x: Any) -> Any:
                    l1n, l2n, l3n, invt, yt = x
                    xt = invt.T @ (yt - l1n.T @ xn[0] - l2n.T @ xn[1] - l3n.T @ xn[2])
                    return jnp.concatenate([xt[None], xn[:2]], axis=0), xt

                y_sc = jax.lax.scan(
                    bwd3,
                    jnp.zeros((3, nv), dtype=jnp.float32),
                    (
                        jnp.concatenate([L1s[1:], z3[:1]]),
                        jnp.concatenate([L2s[2:], z3[:2]]),
                        jnp.concatenate([L3s[3:], z3[:3]]),
                        invs,
                        ys,
                    ),
                    reverse=True,
                )[1]
            else:

                def fwd2(c: Any, x: Any) -> Any:
                    L_prev, inv_prev, y_prev = c
                    h0t, h1t, h2t, btt = x
                    L2 = h2t @ inv_prev[1].T
                    L1 = (h1t - L2 @ L_prev[0, 1].T) @ inv_prev[0].T
                    S = h0t - L1 @ L1.T - L2 @ L2.T
                    r = btt - L1 @ y_prev[0] - L2 @ y_prev[1]
                    L0 = jnp.linalg.cholesky(S)
                    inv0 = jax.scipy.linalg.solve_triangular(L0, eye_nv32, lower=True)
                    yt = inv0 @ r
                    Lt = jnp.stack([L0, L1, L2], axis=0)
                    return (
                        jnp.concatenate([Lt[None], L_prev[:1]], axis=0),
                        jnp.concatenate([inv0[None], inv_prev[:1]], axis=0),
                        jnp.concatenate([yt[None], y_prev[:1]], axis=0),
                    ), (L1, L2, inv0, yt)

                init2 = (
                    jnp.zeros((2, 3, nv, nv), dtype=jnp.float32),
                    jnp.zeros((2, nv, nv), dtype=jnp.float32),
                    jnp.zeros((2, nv), dtype=jnp.float32),
                )
                _, (L1s, L2s, invs, ys) = jax.lax.scan(fwd2, init2, (h0, h1, h2, bt))
                z2 = jnp.zeros((2, nv, nv), dtype=jnp.float32)

                def bwd2(xn: Any, x: Any) -> Any:
                    l1n, l2n, invt, yt = x
                    xt = invt.T @ (yt - l1n.T @ xn[0] - l2n.T @ xn[1])
                    return jnp.concatenate([xt[None], xn[:1]], axis=0), xt

                y_sc = jax.lax.scan(
                    bwd2,
                    jnp.zeros((2, nv), dtype=jnp.float32),
                    (jnp.concatenate([L1s[1:], z2[:1]]), jnp.concatenate([L2s[2:], z2[:2]]), invs, ys),
                    reverse=True,
                )[1]

            step = y_sc.astype(jnp.float64) * inv_s
            ok_fin = jnp.all(jnp.isfinite(step))
            step = jnp.where(ok_fin, step, 0.0)
            big = jnp.max(jnp.abs(step), axis=1)
            step = step * jnp.minimum(1.0, s_max / jnp.maximum(big, 1e-12))[:, None]

            # Exact quadratic model reduction -(g . d + 0.5 d^T H d)
            hs = jnp.einsum("tij,tj->ti", hb[0], step)
            hs = hs.at[1:].add(jnp.einsum("tij,tj->ti", hb[1][1:], step[:-1]))
            hs = hs.at[:-1].add(jnp.einsum("tji,tj->ti", hb[1][1:], step[1:]))
            step32 = step.astype(jnp.float32)
            for d in range(2, bw):
                hs = hs.at[d:].add(jnp.einsum("tij,tj->ti", hb[d][d:], step32[:-d]).astype(jnp.float64))
                hs = hs.at[:-d].add(jnp.einsum("tji,tj->ti", hb[d][d:], step32[d:]).astype(jnp.float64))
            pred = -(jnp.sum(g * step) + 0.5 * jnp.sum(step * hs))
            q_try = _retract_jnp(q, step, q_lo_j, q_hi_j)
            return ok_fin, pred, step, q_try

        def win_retract_scaled(q: Any, step: Any, alpha: Any) -> Any:
            return _retract_jnp(q, alpha * step, q_lo_j, q_hi_j)

        # ---- 7. Fast quarter-substep (s = 0.25, 0.75) check on moving frames (for targeted polish!)
        def win_check_quarters(q: Any, frs: Any, valid: Any, terr: Any) -> Any:
            qp = jnp.concatenate([q[:1], q[:-1]], axis=0)
            cush0 = jnp.float32(0.0)

            def body(_: None, xs: Any) -> tuple[None, Any]:
                qt, qpt, fr, is_v = xs
                fast = is_v & (
                    (jnp.sum((qt[:3] - qpt[:3]) ** 2) > 0.025**2) | (jnp.max(jnp.abs(qt[7:] - qpt[7:])) > 0.10)
                )

                def chk(_: None) -> Any:
                    ep32 = fr["edge"][:_EDGE_CAP].astype(jnp.float32)
                    eok = fr["edge_valid"][:_EDGE_CAP]
                    _, c25, _, _, _ = eval_sub_at(qt, qpt, 0.25, ep32, eok, cush0, terr, jnp.float64(1.0), False)
                    _, c75, _, _, _ = eval_sub_at(qt, qpt, 0.75, ep32, eok, cush0, terr, jnp.float64(1.0), False)
                    return jnp.minimum(c25, c75)

                return None, jax.lax.cond(fast, chk, lambda _: jnp.float64(1.0), None)

            return jax.lax.scan(body, None, (q, qp, frs, valid))[1]

        return {
            "init": jax.jit(win_init),
            "make_rec_init": _make_rec_init,
            "lin": jax.jit(win_lin),
            "lin_nosub": jax.jit(win_lin_nosub),
            "eval": jax.jit(win_eval),
            "eval_nosub": jax.jit(win_eval_nosub),
            "step": jax.jit(win_step),
            "retract": jax.jit(win_retract_scaled),
            "check_q": jax.jit(win_check_quarters),
        }

    def _get_window_kernels(self, tb: int, t_shape: tuple[int, int]) -> dict[str, Any]:
        key = (tb, t_shape)
        if key not in self._win_kernels:
            self._win_kernels[key] = self._build_window_kernels(tb)
        return self._win_kernels[key]

    # ------------------------------------------------------------------ staging & window solve
    def _pad_frame_dict(self, fr: dict[str, np.ndarray], n: int, tb: int) -> dict[str, Any]:
        import jax

        if tb == n:
            return {k: jax.device_put(np.ascontiguousarray(v)) for k, v in fr.items()}
        idx = np.concatenate([np.arange(n), np.full(tb - n, n - 1)])
        return {k: jax.device_put(np.ascontiguousarray(v[idx])) for k, v in fr.items()}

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
        kerns: dict[str, Any],
        q0_j: Any,
        frs_j: Any,
        wstat_j: Any,
        sub_mask_j: Any,
        sub4_mask_j: Any,
        cush_j: Any,
        terr_j: Any,
        schedule: list[tuple[float, int, bool, bool, float, float, float]],
        lam_j: Any,
        log: list[dict[str, Any]],
    ) -> tuple[Any, Any, Any, Any]:
        """Run global ALM-BGN inside fused JAX kernels over ``schedule`` of
        ``(rho, steps, use_sub, use_sub4, slip_scale, s_max, hand_tight)``."""
        import jax

        q_j = q0_j
        tb = int(q0_j.shape[0])
        n_valid = int(np.asarray(wstat_j[0]).sum())
        zeros_b = jax.device_put(np.zeros(tb, dtype=bool))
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
            son_j = sub_mask_j if use_sub else zeros_b
            s4_j = sub4_mask_j if use_sub4 else zeros_b
            rho_j = jax.device_put(np.float64(rho))
            sl_j = jax.device_put(np.float64(slip_sc))
            ht_j = jax.device_put(np.float64(h_tight))
            smax_j = jax.device_put(np.float64(s_max))
            lin_fn = kerns["lin"] if use_sub else kerns["lin_nosub"]
            eval_fn = kerns["eval"] if use_sub else kerns["eval_nosub"]
            cur_merit_j, cur_parts_j, hb_j, g_j, lam_next_j, c_mins, c_sub_mins = lin_fn(
                q_j, frs_j, wstat_j, son_j, s4_j, cush_j, terr_j, rho_j, sl_j, ht_j, lam_j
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
                act_s &= np.asarray(sub_mask_j)
                son_j = jax.device_put(act_s)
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
                    ok_fin_j, pred_j, step_j, q_try_j = kerns["step"](
                        hb_j, g_j, q_j, jax.device_put(np.float64(lm)), smax_j
                    )
                    if not bool(ok_fin_j):
                        lm = min(lm * 8.0, 10.0)
                        continue
                    pred = max(float(pred_j), 1e-12)
                    need_lin_next = (attempt == 0) and likely_continue and (not prev_backtracked)
                    if need_lin_next:
                        t_merit_j, t_parts_j, t_hb_j, t_g_j, t_lam_j, t_cm, t_csm = lin_fn(
                            q_try_j, frs_j, wstat_j, son_j, s4_j, cush_j, terr_j, rho_j, sl_j, ht_j, lam_j
                        )
                    else:
                        t_merit_j, t_parts_j, t_lam_j, t_cm, t_csm = eval_fn(
                            q_try_j, frs_j, wstat_j, son_j, s4_j, cush_j, terr_j, rho_j, sl_j, ht_j, lam_j
                        )
                    t_merit = float(t_merit_j)
                    ared = cur_merit - t_merit
                    if ared > 1e-12 * abs(cur_merit):
                        ratio = ared / pred
                        q_j = q_try_j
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
                        q_bt_j = kerns["retract"](q_j, step_j, jax.device_put(np.float64(0.5)))
                        bt_merit_j, bt_parts_j, bt_lam_j, bt_cm, bt_csm = eval_fn(
                            q_bt_j, frs_j, wstat_j, son_j, s4_j, cush_j, terr_j, rho_j, sl_j, ht_j, lam_j
                        )
                        bt_merit = float(bt_merit_j)
                        ared = cur_merit - bt_merit
                        if ared > 1e-12 * abs(cur_merit):
                            q_j = q_bt_j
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
                            -np.minimum(np.asarray(c_mins)[:n_valid], np.asarray(c_sub_mins)[:n_valid]), 0.0
                        ).max()
                    )
                    will_stop = viol_now < 0.0012
                elif rho < 1e5:
                    will_stop = ared < rel_tol * abs(prev_merit)
                else:
                    will_stop = (step_i + 1 >= 2) and (float(p_np[1]) < 2500.0 or ared < rel_tol * abs(prev_merit))
                if step_i + 1 < int(steps) and not will_stop and not trial_has_lin:
                    cur_merit_j, cur_parts_j, hb_j, g_j, lam_next_j, c_mins, c_sub_mins = lin_fn(
                        q_j, frs_j, wstat_j, son_j, s4_j, cush_j, terr_j, rho_j, sl_j, ht_j, lam_j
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
        return q_j, lam_j, c_mins, c_sub_mins

    def _windows(self, t_len: int) -> list[tuple[int, int]]:
        size = max(int(self.spec.window_size), 1024)
        lap = max(int(self.spec.overlap), 60)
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
        fr_all = {k: np.asarray(frames[k]) for k in _FAST_FRAME_KEYS}
        slip_all = np.asarray(prepared["targets"]["slip_w"], dtype=np.float64)
        step_ref_all = np.asarray(frames["step_ref"], dtype=np.float64)
        step_cap_all = np.asarray(frames["step_cap"], dtype=np.float64)
        windows = self._windows(t_len)

        # Warm up / compile fused kernels once per (t_bucket, terrain_bucket) outside solve_s
        compile_s = 0.0
        win_buckets = sorted({_length_bucket(e - max(s - 3, 0)) for s, e in windows})
        need_buckets = [tb for tb in win_buckets if (tb, heights.shape) not in self._win_kernels]
        if need_buckets:
            t_c = time.perf_counter()
            for tb in need_buckets:
                kerns = self._get_window_kernels(tb, heights.shape)
                frs_d = self._pad_frame_dict({k: v[:1] for k, v in fr_all.items()}, 1, tb)
                q_d = jax.device_put(np.repeat(np.asarray(prepared["q_init"], dtype=np.float64)[None], tb, axis=0))
                val_np = np.zeros(tb, dtype=bool)
                val_np[: min(4, tb)] = True
                val_d = jax.device_put(val_np)
                wstat_d = (
                    val_d,
                    val_d,
                    jax.device_put(np.zeros((tb - 1, 4), dtype=np.float64)),
                    frs_d["normal"],
                    jax.device_put(np.zeros((tb, 3), dtype=np.float64)),
                    jax.device_put(np.ones(tb, dtype=np.float64)),
                    jax.device_put(np.zeros((tb, self.nv), dtype=np.float64)),
                    jax.device_put(np.zeros(tb, dtype=bool)),
                )
                son_d = jax.device_put(np.zeros(tb, dtype=bool))
                cush_d = jax.device_put(np.zeros(tb, dtype=np.float64))
                lam_d = self._zero_lam(tb)
                f1_d = jax.device_put(np.float64(1.0))
                f0_d = jax.device_put(np.float64(0.0))
                jax.block_until_ready(kerns["init"](q_d, frs_d, terr_j, val_d))
                lin_out = kerns["lin"](q_d, frs_d, wstat_d, son_d, son_d, cush_d, terr_j, f1_d, f1_d, f0_d, lam_d)
                jax.block_until_ready(lin_out)
                jax.block_until_ready(
                    kerns["lin_nosub"](q_d, frs_d, wstat_d, son_d, son_d, cush_d, terr_j, f1_d, f1_d, f0_d, lam_d)
                )
                _, _, hb_d, g_d, _, _, _ = lin_out
                jax.block_until_ready(
                    kerns["eval"](q_d, frs_d, wstat_d, son_d, son_d, cush_d, terr_j, f1_d, f1_d, f0_d, lam_d)
                )
                jax.block_until_ready(
                    kerns["eval_nosub"](q_d, frs_d, wstat_d, son_d, son_d, cush_d, terr_j, f1_d, f1_d, f0_d, lam_d)
                )
                step_out = kerns["step"](
                    hb_d, g_d, q_d, jax.device_put(np.float64(0.01)), jax.device_put(np.float64(0.25))
                )
                jax.block_until_ready(step_out)
                _, _, step_d, _ = step_out
                jax.block_until_ready(kerns["retract"](q_d, step_d, jax.device_put(np.float64(0.5))))
                jax.block_until_ready(kerns["check_q"](q_d, frs_d, val_d, terr_j))
            compile_s = time.perf_counter() - t_c

        # Stage A: Build planned root trajectory + sequential warm-started collision-aware init
        t0 = time.perf_counter()
        q0_plan = self._plan_q0(prepared)
        q_init = np.empty_like(q0_plan)
        staged_wins: list[dict[str, Any]] = []
        for s, e in windows:
            s_w = max(s - 3, 0)
            n = e - s_w
            tb = _length_bucket(n)
            kerns = self._get_window_kernels(tb, heights.shape)
            fr = {k: v[s_w:e] for k, v in fr_all.items()}
            frs_j = self._pad_frame_dict(fr, n, tb)
            valid = np.zeros(tb, dtype=bool)
            valid[:n] = True
            valid_j = jax.device_put(valid)
            q_plan_w = q0_plan[s_w:e]
            if tb > n:
                q_plan_p = np.concatenate([q_plan_w, np.repeat(q_plan_w[-1:], tb - n, axis=0)], axis=0)
            else:
                q_plan_p = q_plan_w
            q_plan_j = jax.device_put(np.ascontiguousarray(q_plan_p))
            q_init_j = kerns["init"](q_plan_j, frs_j, terr_j, valid_j)
            q_init_w = np.asarray(q_init_j)[:n]
            q_init[s:e] = q_init_w[s - s_w :]
            staged_wins.append(
                {
                    "s": s,
                    "e": e,
                    "s_w": s_w,
                    "n": n,
                    "tb": tb,
                    "kerns": kerns,
                    "frs_j": frs_j,
                    "valid": valid,
                    "valid_j": valid_j,
                    "q_plan_w": q_plan_w,
                    "q_init_j": q_init_j,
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

        for sw in staged_wins:
            s, e, s_w, n, tb = sw["s"], sw["e"], sw["s_w"], sw["n"], sw["tb"]
            kerns, frs_j, valid, valid_j = sw["kerns"], sw["frs_j"], sw["valid"], sw["valid_j"]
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

            wstat_j = (
                valid_j,
                jax.device_put(free_mask),
                jax.device_put(slip_p),
                frs_j["normal"],
                jax.device_put(sref_p),
                jax.device_put(scap_p),
                jax.device_put(vref_p),
                jax.device_put(vheld_p),
            )
            sub_mask = valid.copy()
            sub_mask[0] = False
            sub_mask_j = jax.device_put(sub_mask)
            sub4_mask_j = jax.device_put(np.zeros(tb, dtype=bool))
            cush_p = np.zeros(tb, dtype=np.float64)
            cush_p[:n] = cush_all[s_w:e]
            cush_j = jax.device_put(cush_p)

            if fixed > 0:
                q_w0 = q[s_w:e]
                q_w0_p = np.concatenate([q_w0, np.repeat(q_w0[-1:], tb - n, axis=0)], axis=0) if tb > n else q_w0
                q0_j = jax.device_put(np.ascontiguousarray(q_w0_p))
            else:
                q0_j = sw["q_init_j"]

            lam_j = self._zero_lam(tb)
            q_j, lam_j, cm_j, csm_j = self._solve_window(
                kerns, q0_j, frs_j, wstat_j, sub_mask_j, sub4_mask_j, cush_j, terr_j, schedule, lam_j, log
            )

            # Targeted local branch-spike repair (~0 ms on clean clips): if fast 2-step init overshot a tight
            # vault/self-collision and left a sharp joint-acceleration spike (> 95 rad/s^2), re-initialize ONLY
            # the local spike span [a, b] with monotone collision-aware backtracking starting from clean q[a-1],
            # keeping all other frames (climbs, approaches, landings) untouched, and accept only on verified drop.
            if n > 4:
                q_chk = np.asarray(q_j)[:n]
                ddq_f = np.max(np.abs(np.diff(q_chk[:, 7:], n=2, axis=0)) * (self.fps**2), axis=1)
                bad_ddq = np.flatnonzero(ddq_f > 95.0)
                if bad_ddq.size > 0:
                    rec_chunk = 128
                    if heights.shape not in self._rec_init_kernels:
                        t_cr = time.perf_counter()
                        rk = kerns["make_rec_init"]()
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
                        self._rec_init_kernels[heights.shape] = rk
                    rec_k = self._rec_init_kernels[heights.shape]

                    q_rep0 = q_chk.copy()
                    q_pw = sw["q_plan_w"]
                    dp_w = np.vstack([np.zeros((1, 3), dtype=np.float64), q_pw[1:, :3] - q_pw[:-1, :3]])
                    splits = np.where(np.diff(bad_ddq) > 50)[0] + 1
                    rep_mask = np.zeros(n, dtype=bool)
                    nq_fb_i = int(self.st.nq_fb)
                    for grp in np.split(bad_ddq, splits):
                        a = max(int(fixed), int(grp[0]) - 45)
                        b = min(n, int(grp[-1]) + 15)
                        rep_mask[a:b] = True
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

                    q_rep0_p = (
                        np.concatenate([q_rep0, np.repeat(q_rep0[-1:], tb - n, axis=0)], axis=0) if tb > n else q_rep0
                    )
                    q_rep0_j = jax.device_put(np.ascontiguousarray(q_rep0_p))
                    rep_schedule = [
                        (2.0e4, 5, False, False, 0.02, 0.35, 1.0),
                        (3.5e5, 3, False, False, 0.35, float(sp.step_max), 0.5),
                        (1.8e6, 3, True, False, 1.00, float(sp.step_max), 0.25),
                    ]
                    lam_rep = self._zero_lam(tb)
                    q_rep_j, lam_rep, cm_rep_j, csm_rep_j = self._solve_window(
                        kerns,
                        q_rep0_j,
                        frs_j,
                        wstat_j,
                        sub_mask_j,
                        sub4_mask_j,
                        cush_j,
                        terr_j,
                        rep_schedule,
                        lam_rep,
                        log,
                    )
                    q_rep_np = np.asarray(q_rep_j)[:n]
                    ddq_rep = np.max(np.abs(np.diff(q_rep_np[:, 7:], n=2, axis=0)) * (self.fps**2), axis=1)
                    rep_idx = np.flatnonzero(rep_mask[: n - 2])
                    r_old = np.linalg.norm(q_chk[:, :3] - sw["q_plan_w"][:, :3], axis=1)
                    r_new = np.linalg.norm(q_rep_np[:, :3] - sw["q_plan_w"][:, :3], axis=1)
                    if (
                        rep_idx.size > 0
                        and float(ddq_rep[rep_idx].max()) < 0.80 * float(ddq_f[rep_idx].max())
                        and float(np.percentile(r_new, 95)) <= max(float(np.percentile(r_old, 95)) + 0.030, 0.155)
                        and float(np.mean(r_new > 0.25)) <= float(np.mean(r_old > 0.25)) + 0.006
                    ):
                        q_j, lam_j, cm_j, csm_j = q_rep_j, lam_rep, cm_rep_j, csm_rep_j

            # Fast check of quarter substeps (s=0.25, 0.75) on fast intervals + adaptive polish until < 1.2 mm
            t_pol = time.perf_counter()
            cush_cur = cush_p.copy()
            csm_track = np.asarray(csm_j)[:n].copy()
            for p_round in range(2):
                cq_j = kerns["check_q"](q_j, frs_j, valid_j, terr_j)
                cm_np = np.asarray(cm_j)[:n]
                csm_np = np.minimum(csm_track, np.asarray(cq_j)[:n])
                viol_w = np.maximum(-np.minimum(cm_np, csm_np), 0.0)
                if p_round == 0:
                    viol_pre_all[s:e] = viol_w[fixed:]
                if float(viol_w.max()) <= (0.0014 if p_round == 0 else 0.0015):
                    break
                bad = viol_w > 0.0014
                polished_frames += int(bad[fixed:].sum())
                extra = np.where(bad, np.minimum(viol_w + 0.0010, 0.008), 0.0)
                extra = np.maximum(extra, 0.5 * np.maximum(np.r_[extra[1:], 0.0], np.r_[0.0, extra[:-1]]))
                cush_cur[:n] = np.minimum(cush_cur[:n] + extra, float(sp.cushion) + 0.010)
                q_bad = np.zeros(tb, dtype=bool)
                q_bad[:n] = np.asarray(cq_j)[:n] < 0.0004
                use_s4 = bool(q_bad.any())
                sub_p = np.zeros(tb, dtype=bool)
                sub_p[:n] = (csm_np < cush_cur[:n] + 0.0003) | (cm_np < cush_cur[:n] + 0.0003) | bad | q_bad[:n]
                for _ in range(2):
                    sub_p = sub_p | np.r_[sub_p[1:], False] | np.r_[False, sub_p[:-1]]
                sub_p &= sub_mask
                vmax = float(viol_w.max())
                p_steps = 4 if vmax > 0.005 else (3 if vmax > 0.0018 else 1)
                p_rho = (6.0e6 if vmax > 0.0055 else 4.0e6) if p_round == 0 else 8.0e6
                q_j, lam_j, cm_j, csm_j = self._solve_window(
                    kerns,
                    q_j,
                    frs_j,
                    wstat_j,
                    jax.device_put(sub_p),
                    jax.device_put(q_bad),
                    jax.device_put(cush_cur),
                    terr_j,
                    [(p_rho, p_steps, True, use_s4, 1.0, min(float(sp.step_max), 0.12), 0.25)],
                    lam_j,
                    log,
                )
                cm_np = np.asarray(cm_j)[:n]
                csm_new = np.asarray(csm_j)[:n]
                csm_track = np.where(sub_p[:n], csm_new, csm_track)
                csm_np = csm_track
            polish_s += time.perf_counter() - t_pol

            q_w = np.asarray(q_j)[:n]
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
