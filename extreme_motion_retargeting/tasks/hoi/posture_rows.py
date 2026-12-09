"""Posture rows of the HOI body refine: the elbow rows (the upper arm along the human's, in the palm Jacobian's null
space), the knee flexion rows and the hip-centre rows, with the per-frame targets they read."""

from __future__ import annotations

from typing import Any

import numpy as np

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_SIDES = ("left", "right")
PALM_SIDES = ("right", "left")
KNEES = ("left_knee_joint", "right_knee_joint")
HIP_LINKS = ("left_hip_pitch_link", "right_hip_pitch_link")


def rows_on(cfg: dict[str, Any]) -> bool:
    """Whether the refine's elbow rows are on (``smooth_w_elbow_cm > 0``)."""
    return float(cfg.get("smooth_w_elbow_cm", 0.0)) > 0


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _active_col_map(joint_names: Any, active: np.ndarray, nv_floating: int) -> dict[str, int]:
    names = list(joint_names)
    return {names[i]: 6 + k for k, i in enumerate(np.asarray(active)[6:] - nv_floating)}


def arm_columns(joint_names: Any, active: np.ndarray, nv_floating: int) -> np.ndarray:
    """``[2 (left, right), 7]`` columns (in the refine's active velocity vector) of each arm's joints."""
    cols = _active_col_map(joint_names, active, nv_floating)
    return np.array([[cols[f"{sd}_{j}_joint"] for j in ARM_JOINTS] for sd in ARM_SIDES])


def knee_columns(joint_names: Any, active: np.ndarray, nv_floating: int) -> np.ndarray:
    """Columns (in the refine's active velocity vector) of the left and right knee joints."""
    cols = _active_col_map(joint_names, active, nv_floating)
    return np.array([cols[n] for n in KNEES])


def elbow_smooth_frames(
    cfg: dict[str, Any], body: Any, rot_offset: np.ndarray, blend: np.ndarray
) -> dict[str, np.ndarray]:
    """The elbow rows' frame data: the human upper-arm directions ``elbow_dir_h``, the human torso frames
    ``elbow_torso_h`` and the row weights ``elbow_w`` (``smooth_elbow_free_scale`` off the palm targets); empty when
    the rows are off."""
    if not rows_on(cfg):
        return {}
    fs, bl = float(cfg.get("smooth_elbow_free_scale", 1.0)), np.asarray(blend, dtype=np.float64)[:, ::-1]
    ua = np.stack(
        [
            _unit(body.positions[:, body.index(f"{sd}_elbow")] - body.positions[:, body.index(f"{sd}_shoulder")])
            for sd in ARM_SIDES
        ],
        1,
    )
    return {
        "elbow_dir_h": ua,
        "elbow_torso_h": np.einsum(
            "tij,jk->tik", body.rotations[:, body.index("spine3")], np.asarray(rot_offset, float)
        ),
        "elbow_w": 1.0 - (1.0 - fs) * (1.0 - np.clip(bl, 0.0, 1.0)),
    }


def target_dirs(frames: dict[str, np.ndarray], R_torso: np.ndarray | None) -> np.ndarray:
    """``[T, 2, 3]`` the target upper-arm directions (world): the human's in the human torso frame carried to the robot
    torso ``R_torso [T, 3, 3]``; the human's as they are without those frames."""
    u = np.asarray(frames["elbow_dir_h"], dtype=np.float64)
    if "elbow_torso_h" not in frames or R_torso is None:
        return u
    return np.einsum("tij,tkj->tki", R_torso, np.einsum("tji,tkj->tki", np.asarray(frames["elbow_torso_h"], float), u))


def null_vectors(Jp_arm: np.ndarray) -> np.ndarray:
    """``[..., 7]`` unit right null vector of each ``[..., 6, 7]`` palm Jacobian block via 6 Householder reflections on
    ``Jp_arm^T``."""
    M = np.array(Jp_arm, dtype=np.float64, copy=True).swapaxes(-1, -2)
    vs = []
    betas = []
    for k in range(6):
        x = M[..., k:, k]
        nrm, v = np.sqrt(np.sum(x * x, axis=-1)), x.copy()
        v[..., 0] -= np.where(x[..., 0] >= 0.0, -nrm, nrm)
        safe = (v2 := np.sum(v * v, axis=-1)) > 1e-300
        beta = np.where(safe, 2.0 / np.where(safe, v2, 1.0), 0.0)
        vs.append(v)
        betas.append(beta)
        if k < 5:
            rem = M[..., k:, k + 1 :]
            rem -= (beta[..., None, None] * v[..., :, None]) * np.sum(v[..., :, None] * rem, axis=-2)[..., None, :]
    q = np.zeros(M.shape[:-1], dtype=np.float64)
    q[..., 6] = 1.0
    for k in range(5, -1, -1):
        v, qk = vs[k], q[..., k:]
        qk -= (betas[k] * np.sum(v * qk, axis=-1))[..., None] * v
    return q


def residuals(S: np.ndarray, E: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``[..., 3]`` elbow residual ``(E - S) - |E - S| u`` (m)."""
    return (v := E - S) - np.linalg.norm(v, axis=-1, keepdims=True) * u


def add_elbow_rows(
    Hb: np.ndarray,
    g0: np.ndarray,
    Pa: np.ndarray,
    Ja: np.ndarray,
    Jp: np.ndarray,
    cols: np.ndarray,
    u: np.ndarray,
    weight: np.ndarray,
) -> dict[str, float]:
    """In place on the per-frame Gauss-Newton blocks ``Hb [T, n, n]`` / ``g0 [T, n]``: the elbow rows. ``Pa`` / ``Ja``:
    shoulder roll, elbow, wrist roll points and their Jacobians (left, right); ``Jp``: palm Jacobians (right, left);
    ``cols``: arm columns; ``u [T, 2, 3]``: target directions; ``weight [T, 2]``: per m."""
    T, stats = len(Pa), {}
    nvs = null_vectors(np.stack([Jp[:, PALM_SIDES.index(ARM_SIDES[k])][:, :, cols[k]] for k in range(2)], axis=0))
    for k in range(2):
        c = cols[k]
        nv = nvs[k]
        S = Pa[:, k, 0]
        E = Pa[:, k, 1]
        r, vh = residuals(S, E, u[:, k]), _unit(E - S)
        Jnv = np.sum((Ja[:, k, 1] - Ja[:, k, 0])[:, :, c] * nv[:, None, :], axis=-1)
        a = Jnv - u[:, k] * np.sum(vh * Jnv, axis=-1, keepdims=True)
        w2 = np.asarray(weight[:, k], dtype=np.float64) ** 2
        H_arm = (w2 * np.sum(a * a, axis=-1))[:, None, None] * (nv[:, :, None] * nv[:, None, :])
        g_arm, c0 = (w2 * np.sum(a * r, axis=-1))[:, None] * nv, int(c[0])
        if int(c[-1]) - c0 == 6 and np.array_equal(c, np.arange(c0, c0 + 7)):
            Hb[:, c0 : c0 + 7, c0 : c0 + 7] += H_arm
            g0[:, c0 : c0 + 7] -= g_arm
        else:
            Hb[np.ix_(np.arange(T), c, c)] += H_arm
            g0[:, c] -= g_arm
        stats[f"{ARM_SIDES[k]}_01"] = float(np.median(np.linalg.norm(r, axis=-1)))
    return stats


def hip_links(stage: Any) -> tuple[str, ...]:
    """The robot hip-centre links: the locomotion config's ``scaling.robot_hip_center``, :data:`HIP_LINKS` when the
    config has none."""
    return tuple(stage.loco.config.scaling.robot_hip_center) or HIP_LINKS


def hip_centre_xy(body: Any, scale: float) -> np.ndarray:
    """``[T, 2]`` the refine's hip-centre target: ``scale x`` the human hip centre, horizontal part."""
    return (
        0.5
        * float(scale)
        * (body.positions[:, body.index("left_hip"), :2] + body.positions[:, body.index("right_hip"), :2])
    )


def sagittal_flexion(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    """``[T]`` knee flexion (rad) in the sagittal plane: thigh and shank projected on the plane normal to ``lateral [T,
    3]``, then the angle between them (0 = straight)."""
    u = _unit(lateral)
    v1 = (knee - hip) - np.sum((knee - hip) * u, -1, keepdims=True) * u
    v2 = (ankle - knee) - np.sum((ankle - knee) * u, -1, keepdims=True) * u
    return np.arccos(
        np.clip(
            np.sum(v1 * v2, -1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-12),
            -1.0,
            1.0,
        )
    )


def human_knee_flexion(
    body: Any, sigma_frames: float = 2.0, q_min: Any = None, q_max: Any = None, min_margin: float = 0.02
) -> np.ndarray:
    """``[T, 2]`` (left, right) sagittal knee flexion of the human (rad), the knee rows' target: smoothed in time by a
    Gaussian of ``sigma_frames`` and clipped to the robot knee limits."""
    from scipy.ndimage import gaussian_filter1d

    P, R = body.positions, body.rotations
    pel_lat, out = P[:, body.index("left_hip")] - P[:, body.index("right_hip")], np.zeros((body.num_frames, 2))
    for k, sd in enumerate(("left", "right")):
        h, kn, a = (body.index(f"{sd}_{j}") for j in ("hip", "knee", "ankle"))
        lat = R[:, h, :, 0]
        bad = ~np.isfinite(lat).all(-1) | (np.linalg.norm(lat, axis=-1) < 0.5)
        out[:, k] = sagittal_flexion(P[:, h], P[:, kn], P[:, a], np.where(bad[:, None], pel_lat, lat))
    if sigma_frames and sigma_frames > 0:
        out = gaussian_filter1d(out, float(sigma_frames), axis=0, mode="nearest")
    if q_min is None or q_max is None:
        return np.clip(
            out,
            -np.inf if q_min is None else np.asarray(q_min, float) + float(min_margin),
            np.inf if q_max is None else np.asarray(q_max, float),
        )
    q_lo, q_hi = np.broadcast_to(np.asarray(q_min, float), (2,)), np.broadcast_to(np.asarray(q_max, float), (2,))
    neg = q_hi < -q_lo
    return np.clip(
        out * np.where(neg, -1.0, 1.0),
        np.where(neg, q_lo, q_lo + float(min_margin)),
        np.where(neg, q_hi - float(min_margin), q_hi),
    )


def add_knee_rows(
    Hb: np.ndarray, g0: np.ndarray, y: np.ndarray, cols: np.ndarray, theta: np.ndarray, weight_deg: float
) -> None:
    """In place: rows ``w (y_k + d_k - theta_k)`` for both knee columns ``cols`` (``w`` per degree) in the per-frame
    Gauss-Newton blocks ``Hb [T, n, n]`` / ``g0 [T, n]``."""
    if weight_deg > 0:
        w2 = (float(weight_deg) * 180.0 / np.pi) ** 2
        for j, k in enumerate(cols):
            Hb[:, k, k] += w2
            g0[:, k] -= w2 * (y[:, k] - theta[:, j])


def add_hip_centre_rows(
    Hb: np.ndarray, g0: np.ndarray, p_hc: np.ndarray, J_hc: np.ndarray, h_xy: np.ndarray, weight: float
) -> None:
    """In place: rows ``w (p_hc + J_hc d - h_xy)`` (``p_hc [T, 2]``, ``J_hc [T, 2, n]``, ``w`` per m)."""
    if weight > 0:
        w2, JT = float(weight) ** 2, J_hc.transpose(0, 2, 1)
        Hb += w2 * np.matmul(JT, J_hc)
        g0 -= w2 * np.matmul(JT, (p_hc - h_xy)[:, :, None])[:, :, 0]


def leg_smooth_frames(
    cfg: dict[str, Any], body: Any, scale: float, joint_names: Any, q_min: np.ndarray, q_max: np.ndarray
) -> dict[str, np.ndarray]:
    """The leg rows' frame data: the hip-centre target ``hip_xy`` (``smooth_pelvis_point`` "hip_centre") and the human
    knee flexion ``knee_flex`` (``smooth_w_knee_deg`` > 0)."""
    if (pt := cfg.get("smooth_pelvis_point", "pelvis_joint")) not in ("hip_centre", "pelvis_joint"):
        raise ValueError(f"smooth_pelvis_point {pt!r}: 'pelvis_joint' or 'hip_centre'")
    out: dict[str, np.ndarray] = {"hip_xy": hip_centre_xy(body, scale)} if pt == "hip_centre" else {}
    if float(cfg.get("smooth_w_knee_deg", 0.0)) > 0:
        idx = [list(joint_names).index(n) for n in KNEES]
        out["knee_flex"] = human_knee_flexion(
            body, float(cfg.get("knee_sigma_frames", 2.0)), np.asarray(q_min)[idx], np.asarray(q_max)[idx]
        )
    return out
