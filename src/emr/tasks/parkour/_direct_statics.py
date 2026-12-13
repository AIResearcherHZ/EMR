"""Fixed robot arrays of the single-stage direct parkour solver (:mod:`.fast_opt`), built once per engine.

:func:`build_fast_statics` packs the robot's objective joints, the effector surfaces (hull corners, sole / palm grids
and a farthest-point surface fill, in chunks of :data:`CHUNK_PTS` points with their own margin slack), the swept
substep points of the distal links, the non-effector shaft capsules and the link hull planes the terrain edges are
checked against (:class:`FastStatics`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

CHUNK_PTS = 32  # tight spatial chunk size
EDGE_CAP = 128  # nearest terrain edge points checked per frame (covers multi-obstacle scenes like PKO015)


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
            # Exact-multiple-of-32 packing: 96 pts (3 chunks) per foot, 32 pts (1 chunk) per hand (8 effector chunks).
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

        for ch in _split_chunk_pca(pts, CHUNK_PTS, 0.24):
            m = len(ch)
            pad_p = np.zeros((CHUNK_PTS, 3), dtype=np.float64)
            pad_v = np.zeros(CHUNK_PTS, dtype=bool)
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


__all__ = ["CHUNK_PTS", "EDGE_CAP", "FastStatics", "build_fast_statics"]
