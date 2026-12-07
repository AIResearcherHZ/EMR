"""Evaluation of whole-body (locomotion) retargeting against the human source motion.

The metric definitions, thresholds and the robot / human keypoint correspondence are those of the
humanoid retargeting benchmark of this project (``docs/benchmarks/locomotion.md``); this module is
its scorer for every method, EMR and the baselines alike. The reference is the human motion the
robot was retargeted from (the SOMA or SMPL-X joints), frame by frame at the clip's frame rate.

Pure-numpy metric functions (this module imports without MuJoCo); the robot side comes from the
robot's MuJoCo evaluation model (:class:`extreme_motion_retargeting.eval.robot_model.MjRobotModel`,
optional ``eval`` extra): keypoints at body-frame origins, sole points, floor penetration of the
other links and filtered self-penetration (meshes as convex hulls), on the model's evaluation
geometry (the true foot geometry and the visual meshes of links without collision geometry) and,
under ``bench_`` keys, on the benchmark's collision geometry.

Conventions: world frame z up, metres, radians internally; ``fps`` is the clip frame rate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

# ------------------------------------------------------------------------------- thresholds
ROBOT_CONTACT_HEIGHT = 0.02  # m, lowest sole point below this = robot foot in contact
FLOAT_HEIGHT = 0.03  # m, robot sole above this while the human foot is in contact = floating
PEN_TOL = 1e-3  # m, floor / self penetration counted above this depth
PEN_TOL_EXTRA = (2e-3, 3e-3, 5e-3, 1e-2)  # m, extra floor-penetration tolerances reported next to PEN_TOL
LIMIT_TOL = 1e-3  # rad, joint limit exceedance counted above this
# relative: a joint speed is over its velocity limit above (1 + VEL_LIMIT_TOL) x the limit (a joint driven exactly at
# its cap by the solver's velocity limit reads at the cap up to floating-point rounding, not over it)
VEL_LIMIT_TOL = 1e-6
HUMAN_CONTACT = {"height_margin": 0.03, "speed_thresh": 0.3, "floor_percentile": 5.0}
TRUNK_PERCENTILE = 95.0
STEP_EVENT_DEG = 45.0  # deg, a single-frame joint change above this is a jump event (IK branch snap)
STEP_EVENT_MERGE_GAP = 5  # frames, step frames this close belong to one event

# Literature thresholds (``lit_*`` metrics), reported next to the stricter ones above.
LIT_PEN = 0.01  # m, ground / self penetration (ReActor: frames deeper than 1 cm, mean depth over them)
LIT_JUMP = 0.5  # rad, joint jump: largest single-step joint change of a frame (NMR)
LIT_LIMIT_MARGIN = 0.05  # rad, a frame with any joint this close to (or beyond) its hardware limit (NMR)
LIT_FEASIBLE = 0.98  # share of the joint range / velocity limit a feasible frame stays within (PHUMA)
LIT_FIDELITY_POS = 0.10  # m, PHUMA motion fidelity: joint position error below this ...
LIT_FIDELITY_ROT_DEG = 10.0  # deg, ... and orientation error below this
# Joint jumps the source does not explain: a robot joint stepping more than LIT_JUMP in one frame
# while every human joint of its body region turns less than this (rad, local rotation).
JUMP_SOURCE_SLOW = 0.25
# Body regions: human joints (local rotations) per region; robot joints are assigned by name.
HUMAN_REGIONS: dict[str, dict[str, tuple[str, ...]]] = {
    "smplx": {
        "l_leg": ("left_hip", "left_knee", "left_ankle", "left_foot"),
        "r_leg": ("right_hip", "right_knee", "right_ankle", "right_foot"),
        "torso": ("spine1", "spine2", "spine3"),
        "head": ("neck", "head"),
        "l_arm": ("left_collar", "left_shoulder", "left_elbow", "left_wrist"),
        "r_arm": ("right_collar", "right_shoulder", "right_elbow", "right_wrist"),
    },
    "soma": {
        "l_leg": ("LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase"),
        "r_leg": ("RightLeg", "RightShin", "RightFoot", "RightToeBase"),
        "torso": ("Spine1", "Spine2", "Chest"),
        "head": ("Neck1", "Head"),
        "l_arm": ("LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"),
        "r_arm": ("RightShoulder", "RightArm", "RightForeArm", "RightHand"),
    },
}
# Keypoints with a joint on both sides (robot body-frame origins, human joints) for MPJPE / g-MPJPE.
MPJPE_KEYPOINTS = ("l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_shoulder", "r_shoulder",
                   "l_elbow", "r_elbow", "l_wrist", "r_wrist")

# ------------------------------------------------------------------------- correspondence
LIMBS = {
    "l_upper_arm": ("l_shoulder", "l_elbow"),
    "r_upper_arm": ("r_shoulder", "r_elbow"),
    "l_forearm": ("l_elbow", "l_wrist"),
    "r_forearm": ("r_elbow", "r_wrist"),
    "l_thigh": ("l_hip", "l_knee"),
    "r_thigh": ("r_hip", "r_knee"),
    "l_shank": ("l_knee", "l_ankle"),
    "r_shank": ("r_knee", "r_ankle"),
    "spine": ("hip_center", "shoulder_center"),
}
LIMB_GROUPS = ("upper_arm", "forearm", "thigh", "shank", "spine")
END_EFFECTORS = ("l_wrist", "r_wrist", "l_ankle", "r_ankle")

# Human keypoints per body model (the benchmark's SMPL-X reference: joints 1, 2, 4, 5, 7, 8, 10,
# 11, 16-21, 12, 15; SMPL-X "foot" is the toe joint).
HUMAN_KEYPOINTS: dict[str, dict[str, str]] = {
    "smplx": {
        "l_hip": "left_hip", "r_hip": "right_hip", "l_knee": "left_knee", "r_knee": "right_knee",
        "l_ankle": "left_ankle", "r_ankle": "right_ankle", "l_toe": "left_foot", "r_toe": "right_foot",
        "l_shoulder": "left_shoulder", "r_shoulder": "right_shoulder", "l_elbow": "left_elbow",
        "r_elbow": "right_elbow", "l_wrist": "left_wrist", "r_wrist": "right_wrist", "neck": "neck", "head": "head",
    },
    # SOMA joint centres sit at other anatomical points than SMPL-X's (e.g. the Hips joint higher,
    # the BVH-style ankle), so scores against a SOMA reference are not comparable with scores
    # against an SMPL-X reference.
    "soma": {
        "l_hip": "LeftLeg", "r_hip": "RightLeg", "l_knee": "LeftShin", "r_knee": "RightShin",
        "l_ankle": "LeftFoot", "r_ankle": "RightFoot", "l_toe": "LeftToeBase", "r_toe": "RightToeBase",
        "l_shoulder": "LeftArm", "r_shoulder": "RightArm", "l_elbow": "LeftForeArm", "r_elbow": "RightForeArm",
        "l_wrist": "LeftHand", "r_wrist": "RightHand", "neck": "Neck1", "head": "Head",
    },
}
HUMAN_PELVIS = {"smplx": "pelvis", "soma": "Hips"}
# SMPL-X pelvis axes (x left, y up, z forward) -> robot pelvis axes (x forward, y left, z up).
SMPLX_TO_PELVIS = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
# SOMA's Hips frame has the same canonical axes as SMPL-X's pelvis.
HUMAN_TO_PELVIS = {"smplx": SMPLX_TO_PELVIS, "soma": SMPLX_TO_PELVIS}


def add_centers(kp: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add ``hip_center`` and ``shoulder_center`` midpoints to a keypoint dict."""
    kp = dict(kp)
    kp["hip_center"] = 0.5 * (kp["l_hip"] + kp["r_hip"])
    kp["shoulder_center"] = 0.5 * (kp["l_shoulder"] + kp["r_shoulder"])
    return kp


# ------------------------------------------------------------------------- geometry helpers
def _unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def direction_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (deg) between direction vectors, ``(..., 3) -> (...)``."""
    cos = np.sum(_unit(a) * _unit(b), axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def rotation_angle_deg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) between rotation matrices, ``(..., 3, 3) -> (...)``."""
    rel = np.swapaxes(ra, -1, -2) @ rb
    cos = (np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Angles wrapped to ``[-pi, pi)``."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def heading(rot: np.ndarray) -> np.ndarray:
    """Yaw (rad) of the frame's forward (x) axis projected on the floor."""
    x = rot[..., :, 0]
    return np.arctan2(x[..., 1], x[..., 0])


def paired_headings(human_rot: np.ndarray, robot_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yaw (rad) of the human and robot pelvis, read from the same per-frame axis: the human
    pelvis axis closer to horizontal (forward x, or left y minus 90 deg), so that lying frames do
    not swing the projected yaw."""
    use_x = np.abs(human_rot[..., 2, 0]) <= np.abs(human_rot[..., 2, 1])

    def yaw(rot: np.ndarray) -> np.ndarray:
        x, y = rot[..., :, 0], rot[..., :, 1]
        return np.where(use_x, np.arctan2(x[..., 1], x[..., 0]), np.arctan2(y[..., 1], y[..., 0]) - np.pi / 2)

    return wrap_angle(yaw(human_rot)), wrap_angle(yaw(robot_rot))


def yaw_matrix(yaw: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` rotations about z by ``yaw`` (rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    out = np.zeros(yaw.shape + (3, 3))
    out[..., 0, 0], out[..., 0, 1] = c, -s
    out[..., 1, 0], out[..., 1, 1] = s, c
    out[..., 2, 2] = 1.0
    return out


# ------------------------------------------------------------------------------------ scale
def chain_lengths(kp: Mapping[str, np.ndarray], trunk_percentile: float | None = None) -> dict[str, float]:
    """Leg, arm and trunk lengths of a keypoint set (limbs: L/R mean, median over frames; trunk:
    hip center to shoulder center, ``trunk_percentile`` over frames)."""
    kp = add_centers(kp)

    def seg(a: str, b: str) -> np.ndarray:
        return np.linalg.norm(np.asarray(kp[a]) - np.asarray(kp[b]), axis=-1)

    leg = 0.5 * (seg("l_hip", "l_knee") + seg("l_knee", "l_ankle") + seg("r_hip", "r_knee") + seg("r_knee", "r_ankle"))
    arm = 0.5 * (seg("l_shoulder", "l_elbow") + seg("l_elbow", "l_wrist") + seg("r_shoulder", "r_elbow")
                 + seg("r_elbow", "r_wrist"))
    trunk = seg("hip_center", "shoulder_center")
    if np.ndim(leg) > 0:
        leg, arm = float(np.median(leg)), float(np.median(arm))
        trunk = float(np.percentile(trunk, trunk_percentile if trunk_percentile is not None else 50.0))
    return {"leg": float(leg), "arm": float(arm), "trunk": float(trunk), "total": float(leg + arm + trunk)}


def human_to_robot_scale(human_kp: Mapping[str, np.ndarray], robot_zero_kp: Mapping[str, np.ndarray],
                         trunk_percentile: float = TRUNK_PERCENTILE) -> tuple[float, dict, dict]:
    """Per-clip uniform scale ``s = (leg + trunk + arm)_robot / (leg + trunk + arm)_human``."""
    h = chain_lengths(human_kp, trunk_percentile)
    r = chain_lengths(robot_zero_kp)
    return r["total"] / h["total"], h, r


# --------------------------------------------------------------------------------- fidelity
def limb_direction_errors(human_kp: Mapping[str, np.ndarray], robot_kp: Mapping[str, np.ndarray]) -> dict:
    """Per-limb angular error (deg, per frame) between human and robot segment directions."""
    h, r = add_centers(human_kp), add_centers(robot_kp)
    return {limb: direction_angle_deg(h[b] - h[a], r[b] - r[a]) for limb, (a, b) in LIMBS.items()}


def root_orientation_errors(human_pelvis_rot: np.ndarray, robot_pelvis_rot: np.ndarray) -> dict:
    """Pelvis geodesic error (deg), absolute heading error (deg), signed heading offset (deg)."""
    geo = rotation_angle_deg(human_pelvis_rot, robot_pelvis_rot)
    yh, yr = paired_headings(human_pelvis_rot, robot_pelvis_rot)
    dyaw = wrap_angle(yr - yh)
    return {"rot": geo, "heading": np.degrees(np.abs(dyaw)),
            "heading_offset_circmean": float(np.degrees(np.arctan2(np.sin(dyaw).mean(), np.cos(dyaw).mean())))}


def end_effector_errors(human_kp: Mapping[str, np.ndarray], human_pelvis_rot: np.ndarray,
                        robot_kp: Mapping[str, np.ndarray], robot_pelvis_rot: np.ndarray, scale: float) -> dict:
    """End-effector position relative to the hip center in each body's own heading frame, the
    human scaled by ``scale``; error (m, per frame)."""
    h, r = add_centers(human_kp), add_centers(robot_kp)
    hy, ry = paired_headings(human_pelvis_rot, robot_pelvis_rot)
    yh, yr = yaw_matrix(hy), yaw_matrix(ry)
    out = {}
    for ee in END_EFFECTORS:
        hv = np.einsum("tji,tj->ti", yh, h[ee] - h["hip_center"]) * scale
        rv = np.einsum("tji,tj->ti", yr, r[ee] - r["hip_center"])
        out[ee] = np.linalg.norm(hv - rv, axis=-1)
    return out


def root_trajectory_error(human_xy: np.ndarray, robot_xy: np.ndarray, scale: float) -> np.ndarray:
    """Horizontal root displacement error (m), both relative to their first frame, human scaled."""
    return np.linalg.norm((human_xy - human_xy[:1]) * scale - (robot_xy - robot_xy[:1]), axis=-1)


def root_travel_scale(human_xy: np.ndarray, robot_xy: np.ndarray) -> float:
    """Least-squares ``k`` with robot displacement ~= k * human displacement (NaN if no motion)."""
    hd, rd = human_xy - human_xy[:1], robot_xy - robot_xy[:1]
    den = float((hd * hd).sum())
    return float((hd * rd).sum() / den) if den > 1e-12 else float("nan")


def fast_motion_mask(kp: Mapping[str, np.ndarray], fps: float, top_frac: float = 0.1) -> np.ndarray:
    """Frames where the human end effectors move fastest relative to the hip center (top
    ``top_frac``, max over end effectors)."""
    c = add_centers(kp)
    speeds = []
    for ee in END_EFFECTORS:
        rel = c[ee] - c["hip_center"]
        v = np.zeros(len(rel))
        if len(rel) > 1:
            v[1:] = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * fps
            v[0] = v[1]
        speeds.append(v)
    s = np.max(speeds, axis=0)
    return s >= np.quantile(s, 1.0 - top_frac)


# ------------------------------------------------------------------------- contacts / floor
def foot_lowest(points: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest sole point per foot: ``points [T, F, P, 3]``, ``radius [F, P]`` -> height ``[T, F]``
    of the lowest sphere bottom and its index ``[T, F]``."""
    bottom = points[..., 2] - radius[None]
    bottom = np.where(np.isnan(bottom), np.inf, bottom)
    idx = np.argmin(bottom, axis=-1)
    return np.take_along_axis(bottom, idx[..., None], axis=-1)[..., 0], idx


def penetration_stats(height: np.ndarray, tol: float = PEN_TOL) -> dict[str, float]:
    """Floor penetration from the lowest point heights ``[T, F]``: depth_t = max_f max(0, -h);
    a frame penetrates if depth_t > tol."""
    depth = np.maximum(0.0, -np.asarray(height)).reshape(len(height), -1).max(axis=1)
    pen = depth > tol
    return {"max": float(depth.max()) if len(depth) else 0.0,
            "mean_when_pen": float(depth[pen].mean()) if pen.any() else 0.0,
            "frac": float(pen.mean()) if len(depth) else 0.0}


def sole_point_speed(points: np.ndarray, idx: np.ndarray, fps: float) -> np.ndarray:
    """Horizontal speed (m/s) of each foot's lowest sole point (forward difference of the point
    that is lowest at frame t; the last frame repeats the previous value), ``[T, F]``."""
    sel = idx[..., None, None].repeat(3, axis=-1)
    p = np.take_along_axis(points, sel, axis=2)[:, :, 0]
    p_next = np.take_along_axis(np.roll(points, -1, axis=0), sel, axis=2)[:, :, 0]
    v = np.linalg.norm((p_next - p)[..., :2], axis=-1) * fps
    if len(v) > 1:
        v[-1] = v[-2]
    return v


def skating(speed: np.ndarray, contact: np.ndarray) -> dict[str, float]:
    """Horizontal sole speed while in contact (``[T, F]`` each)."""
    s = speed[contact]
    return {"mean": float(s.mean()) if s.size else float("nan"),
            "p95": float(np.percentile(s, 95)) if s.size else float("nan"),
            "contact_frac": float(contact.mean()) if contact.size else 0.0}


def floating(height: np.ndarray, human_contact: np.ndarray, thresh: float = FLOAT_HEIGHT) -> dict[str, float]:
    """Robot sole height ``[T, F]`` while the human foot is in contact."""
    h = height[human_contact]
    return {"mean": float(np.maximum(h, 0).mean()) if h.size else float("nan"),
            "frac": float((h > thresh).mean()) if h.size else float("nan")}


def human_foot_contacts(ankle: np.ndarray, toe: np.ndarray, fps: float, height_margin: float = 0.03,
                        speed_thresh: float = 0.3, floor_percentile: float = 5.0) -> np.ndarray:
    """Contact labels of the human feet, ``[T, 2]`` (left, right): the ankle or toe joint within
    ``height_margin`` of the clip's floor level for that joint type (``floor_percentile`` over both
    feet and all frames) and slower than ``speed_thresh`` (3D, m/s)."""
    out = np.zeros(ankle.shape[:2], dtype=bool)
    for pts in (ankle, toe):
        floor = np.percentile(pts[..., 2], floor_percentile)
        vel = np.zeros(pts.shape[:2])
        if len(pts) > 1:
            d = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * fps
            vel[1:-1] = 0.5 * (d[1:] + d[:-1])
            vel[0], vel[-1] = d[0], d[-1]
        out |= (pts[..., 2] < floor + height_margin) & (vel < speed_thresh)
    return out


# --------------------------------------------------------------------- limits / smoothness
def joint_limit_violation(q: np.ndarray, limits: np.ndarray, tol: float = LIMIT_TOL) -> dict:
    """``q [T, J]`` vs ``limits [J, 2]``; exceedance = distance outside ``[lo, hi]`` (rad)."""
    exceed = np.maximum(limits[:, 0] - q, 0.0) + np.maximum(q - limits[:, 1], 0.0)
    viol = exceed > tol
    per_joint = exceed.max(axis=0)
    return {"frac": float(viol.any(axis=1).mean()) if len(q) else 0.0,
            "max": float(exceed.max()) if exceed.size else 0.0,
            "worst_joint": int(np.argmax(per_joint)), "per_joint_frac": viol.mean(axis=0)}


def finite_diff(x: np.ndarray, order: int, fps: float) -> np.ndarray:
    """``order``-th finite difference of ``x`` along time (axis 0), per second at ``fps``."""
    d = np.asarray(x, dtype=np.float64)
    for _ in range(order):
        d = np.diff(d, axis=0) * fps
    return d


def rms(x: np.ndarray) -> float:
    """Root mean square of ``x`` (NaN when empty)."""
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


def angular_velocity(rot: np.ndarray, fps: float) -> np.ndarray:
    """World-frame angular velocity (rad/s), ``[T, 3, 3] -> [T - 1, 3]``."""
    rel = rot[1:] @ np.swapaxes(rot[:-1], -1, -2)
    return Rotation.from_matrix(rel).as_rotvec() * fps


def smoothness(q: np.ndarray, root_pos: np.ndarray, root_rot: np.ndarray, fps: float) -> dict[str, float]:
    """RMS of joint velocity / acceleration / jerk and of the root linear / angular jerk."""
    omega = angular_velocity(root_rot, fps) if len(root_rot) > 1 else np.zeros((0, 3))
    return {"jvel": rms(finite_diff(q, 1, fps)), "jacc": rms(finite_diff(q, 2, fps)),
            "jjerk": rms(finite_diff(q, 3, fps)),
            "root_lin_jerk": rms(np.linalg.norm(finite_diff(root_pos, 3, fps), axis=-1)),
            "root_ang_jerk": rms(np.linalg.norm(finite_diff(omega, 2, fps), axis=-1))}


def max_joint_step(q: np.ndarray) -> float:
    """Largest single-frame change of any joint angle (rad)."""
    return float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0


def joint_step_events(q: np.ndarray, fps: float, thresh: float, merge_gap: int = STEP_EVENT_MERGE_GAP) -> dict:
    """Single-frame joint jumps larger than ``thresh`` (rad); step frames at most ``merge_gap``
    frames apart are one event. Returns step frames, events, events per minute and the worst step
    (frame index into ``q``, joint index, size in rad)."""
    out: dict[str, Any] = {"frames": 0, "events": 0, "events_per_min": 0.0, "worst_frame": None,
                           "worst_joint": None, "worst_step": 0.0, "event_frames": []}
    if len(q) < 2:
        return out
    step = np.abs(np.diff(q, axis=0))
    hits = np.flatnonzero(step.max(axis=1) > thresh)
    starts = hits[np.r_[True, np.diff(hits) > merge_gap]] if len(hits) else hits
    i, j = np.unravel_index(int(np.argmax(step)), step.shape)
    minutes = len(q) / fps / 60.0
    out.update({"frames": int(len(hits)), "events": int(len(starts)),
                "events_per_min": float(len(starts) / minutes) if minutes > 0 else float("nan"),
                "worst_frame": int(i + 1), "worst_joint": int(j), "worst_step": float(step[i, j]),
                "event_frames": [int(s + 1) for s in starts]})
    return out


def jerk_percentile(q: np.ndarray, fps: float, pct: float) -> float:
    """``pct``-th percentile of |joint jerk| pooled over joints and frames (rad/s^3)."""
    j = np.abs(finite_diff(q, 3, fps))
    return float(np.percentile(j, pct)) if j.size else float("nan")


def cartesian_jerk_rms(points: Mapping[str, np.ndarray], fps: float) -> float:
    """RMS jerk magnitude (m/s^3) of point trajectories ``{name: [T, 3]}``, pooled."""
    mags = [np.linalg.norm(finite_diff(p, 3, fps), axis=-1) for p in points.values()]
    return rms(np.concatenate(mags)) if mags else float("nan")


def velocity_limit_violation(q: np.ndarray, vel_limits: np.ndarray, fps: float) -> dict[str, float]:
    """Joint speed (forward difference) vs actuator velocity limits: a frame counts when a joint is above
    ``1 + VEL_LIMIT_TOL`` times its limit."""
    if len(q) < 2:
        return {"frac": 0.0, "max_ratio": 0.0}
    ratio = np.abs(finite_diff(q, 1, fps)) / vel_limits[None]
    return {"frac": float((ratio > 1.0 + VEL_LIMIT_TOL).any(axis=1).mean()), "max_ratio": float(ratio.max())}


# ------------------------------------------------------------------ literature thresholds
def joint_position_errors(human_kp: Mapping[str, np.ndarray], robot_kp: Mapping[str, np.ndarray], scale: float,
                          names: Sequence[str] = MPJPE_KEYPOINTS) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame, per-keypoint position errors ``[T, J]`` (m), root-relative and global.

    The human is scaled by the uniform evaluation scale ``scale``. Root-relative (MPJPE): both
    sides relative to their own hip center, world axes. Global (g-MPJPE): the human scaled about its
    first-frame hip center on the floor (x, y of the hip center, z = 0) and moved onto the robot's
    first-frame hip center (x, y), heights from the floor on both sides; the root path is not
    otherwise aligned, so drift and travel-scale differences count.
    """
    h, r = add_centers(human_kp), add_centers(robot_kp)
    hp = np.stack([np.asarray(h[k]) for k in names], axis=1)
    rp = np.stack([np.asarray(r[k]) for k in names], axis=1)
    local = np.linalg.norm(scale * (hp - h["hip_center"][:, None]) - (rp - r["hip_center"][:, None]), axis=-1)
    h0 = np.array([h["hip_center"][0, 0], h["hip_center"][0, 1], 0.0])
    r0 = np.array([r["hip_center"][0, 0], r["hip_center"][0, 1], 0.0])
    glob = np.linalg.norm(scale * (hp - h0) + r0 - rp, axis=-1)
    return local, glob


def depth_over(depth: np.ndarray, tol: float) -> dict[str, float]:
    """Frames whose depth exceeds ``tol``: share of frames and mean depth over them (ReActor)."""
    depth = np.asarray(depth, dtype=float)
    pen = depth > tol
    return {"frac": float(pen.mean()) if len(depth) else 0.0,
            "depth": float(depth[pen].mean()) if pen.any() else 0.0}


def joint_jump_frames(q: np.ndarray, thresh: float = LIT_JUMP) -> np.ndarray:
    """Frames ``[T]`` whose largest single-step joint change (from the previous frame) exceeds
    ``thresh`` (rad); frame 0 never jumps (NMR's joint jump)."""
    out = np.zeros(len(q), dtype=bool)
    if len(q) > 1:
        out[1:] = np.abs(np.diff(q, axis=0)).max(axis=1) > thresh
    return out


def near_limit_frames(q: np.ndarray, limits: np.ndarray, margin: float = LIT_LIMIT_MARGIN) -> np.ndarray:
    """Frames ``[T]`` with any joint within ``margin`` (rad) of its limit or beyond it (NMR)."""
    lo, hi = limits[:, 0], limits[:, 1]
    return ((q < lo + margin) | (q > hi - margin)).any(axis=1)


def feasible_frames(q: np.ndarray, limits: np.ndarray, vel_limits: np.ndarray, fps: float,
                    frac: float = LIT_FEASIBLE) -> np.ndarray:
    """Frames ``[T]`` whose joints stay within ``frac`` of their range (the central ``frac`` of
    ``[lo, hi]``) and whose joint speeds stay within ``frac`` of the velocity limit (joints with a
    finite limit; backward difference, frame 0 takes the first step's speed) (PHUMA's joint
    feasibility; the paper does not say how "within 98% of the limits" is centred)."""
    c, half = limits.mean(axis=1), 0.5 * (limits[:, 1] - limits[:, 0])
    ok = (np.abs(q - c) <= frac * half).all(axis=1)
    fin = np.isfinite(vel_limits)
    if len(q) > 1 and fin.any():
        v = np.abs(np.diff(q[:, fin], axis=0)) * fps
        v = np.concatenate([v[:1], v], axis=0)
        ok &= (v <= frac * vel_limits[fin][None]).all(axis=1)
    return ok


def literature_metrics(human: Mapping[str, Any], robot_kp: Mapping[str, np.ndarray], robot_rot: np.ndarray,
                       scale: float, ground_depth: np.ndarray, self_depth: np.ndarray, q: np.ndarray,
                       limits: np.ndarray, vel_limits: np.ndarray, fps: float,
                       joint_names: Sequence[str] | None = None) -> dict[str, float]:
    """The ``lit_*`` metrics: literature thresholds next to EMR's stricter ones.

    - ``lit_ground_pen_frac`` / ``lit_ground_pen_depth_m``: frames whose deepest ground penetration
      of any body (sole points and the other links, ``ground_depth [T]``) exceeds 1 cm, mean depth
      over those frames (ReActor; OmniRetarget-style duration share). The feet alone: the
      ``foot_pen_frac_10mm`` of :func:`contact_metrics`.
    - ``lit_self_pen_frac`` / ``lit_self_pen_depth_m``: the same on the filtered self-penetration
      ``self_depth [T]`` (pairs more than the model's tree distance apart; ReActor ignores pairs in
      one kinematic chain).
    - ``lit_jump_frames`` / ``lit_jump_frac``: frames whose largest single-step joint change exceeds
      0.5 rad (NMR).
    - ``lit_jump_unexplained_frames`` / ``_frac``: those jump frames that the source does not
      explain (:func:`unexplained_jump_frames`; needs ``human["region_step"]`` and ``joint_names``).
    - ``lit_jl_margin_frac``: frames with any joint within 0.05 rad of its hardware limit (NMR).
    - ``lit_feasible_frac``: PHUMA joint feasibility (:func:`feasible_frames`).
    - ``lit_mpjpe_m`` / ``lit_g_mpjpe_m``: root-relative and global mean per-joint position error
      over :data:`MPJPE_KEYPOINTS`, human scaled by ``scale`` (:func:`joint_position_errors`).
    - ``lit_fidelity_frac``: PHUMA motion fidelity, frames where every keypoint's root-relative
      error is below 10 cm and every orientation error (the 9 limb directions and the pelvis) below
      10 deg; ``lit_fidelity_mean_frac`` uses the per-frame means instead (PHUMA does not say which).
    """
    local, glob = joint_position_errors(human["kp"], robot_kp, scale)
    limb = np.stack(list(limb_direction_errors(human["kp"], robot_kp).values()), axis=1)
    rot = np.concatenate([limb, rotation_angle_deg(human["pelvis_rot"], robot_rot)[:, None]], axis=1)
    g, s = depth_over(ground_depth, LIT_PEN), depth_over(self_depth, LIT_PEN)
    jump = joint_jump_frames(q, LIT_JUMP)
    extra: dict[str, float] = {}
    if joint_names is not None and "region_step" in human:
        un = unexplained_jump_frames(q, joint_names, human["region_step"], LIT_JUMP, JUMP_SOURCE_SLOW)
        extra = {"lit_jump_unexplained_frames": float(un.sum()), "lit_jump_unexplained_frac": float(un.mean())}
    return {**extra,
        "lit_ground_pen_frac": g["frac"], "lit_ground_pen_depth_m": g["depth"],
        "lit_self_pen_frac": s["frac"], "lit_self_pen_depth_m": s["depth"],
        "lit_jump_frames": float(jump.sum()), "lit_jump_frac": float(jump.mean()) if len(q) else 0.0,
        "lit_jl_margin_frac": float(near_limit_frames(q, limits, LIT_LIMIT_MARGIN).mean()),
        "lit_feasible_frac": float(feasible_frames(q, limits, vel_limits, fps, LIT_FEASIBLE).mean()),
        "lit_mpjpe_m": float(local.mean()), "lit_g_mpjpe_m": float(glob.mean()),
        "lit_fidelity_frac": float(((local.max(axis=1) < LIT_FIDELITY_POS)
                                    & (rot.max(axis=1) < LIT_FIDELITY_ROT_DEG)).mean()),
        "lit_fidelity_mean_frac": float(((local.mean(axis=1) < LIT_FIDELITY_POS)
                                         & (rot.mean(axis=1) < LIT_FIDELITY_ROT_DEG)).mean()),
    }


def joint_region(name: str) -> str | None:
    """Body region of a robot joint from its name (``left_knee_joint`` -> ``l_leg``), else None."""
    n = name.lower()
    side = "l_" if "left" in n else ("r_" if "right" in n else "")
    if side and any(k in n for k in ("hip", "knee", "ankle", "toe", "foot")):
        return side + "leg"
    if side and any(k in n for k in ("shoulder", "elbow", "wrist", "hand")):
        return side + "arm"
    if any(k in n for k in ("waist", "torso", "spine")):
        return "torso"
    if any(k in n for k in ("head", "neck")):
        return "head"
    return None


def local_rotation_steps(rotations: np.ndarray, parents: np.ndarray, joints: Sequence[int]) -> np.ndarray:
    """Largest frame-to-frame change (rad) of the local rotations of ``joints``, ``[T]`` (frame t
    against t - 1; frame 0 is 0), from world rotations ``[T, J, 3, 3]``."""
    out = np.zeros(len(rotations))
    for j in joints:
        p = parents[j]
        local = rotations[:, j] if p < 0 else np.swapaxes(rotations[:, p], -1, -2) @ rotations[:, j]
        if len(local) > 1:
            out[1:] = np.maximum(out[1:], np.radians(rotation_angle_deg(local[:-1], local[1:])))
    return out


def unexplained_jump_frames(q: np.ndarray, joint_names: Sequence[str], region_step: Mapping[str, np.ndarray],
                            thresh: float = LIT_JUMP, slow: float = JUMP_SOURCE_SLOW) -> np.ndarray:
    """Frames ``[T]`` with a joint jump (one-step change above ``thresh``) that the source does not
    explain: every human joint of that joint's body region turns less than ``slow`` in that frame
    (a joint without a region is compared with the fastest region)."""
    out = np.zeros(len(q), dtype=bool)
    if len(q) < 2:
        return out
    step = np.abs(np.diff(q, axis=0))
    fastest = np.max(np.stack(list(region_step.values())), axis=0)
    for j, name in enumerate(joint_names):
        src = region_step.get(joint_region(name), fastest)
        out[1:] |= (step[:, j] > thresh) & (src[1:] < slow)
    return out


# --------------------------------------------------------------------------- per clip
def human_reference(motion: Any) -> dict[str, Any]:
    """Keypoints ``{name: [T, 3]}`` and pelvis rotations (robot pelvis axes) of a
    :class:`~extreme_motion_retargeting.human.body.HumanMotion`."""
    names = HUMAN_KEYPOINTS[motion.human_model]
    kp = {k: motion.positions[:, motion.index(j)] for k, j in names.items()}
    pelvis = motion.rotations[:, motion.index(HUMAN_PELVIS[motion.human_model])]
    out: dict[str, Any] = {"kp": kp, "pelvis_rot": pelvis @ HUMAN_TO_PELVIS[motion.human_model]}
    regions = HUMAN_REGIONS.get(motion.human_model)
    if regions is not None:
        out["region_step"] = {r: local_rotation_steps(motion.rotations, motion.parents, [motion.index(j) for j in js])
                              for r, js in regions.items()}
    return out


def fidelity_metrics(human: Mapping[str, Any], robot_kp: Mapping[str, np.ndarray], robot_rot: np.ndarray,
                     scale: float, fps: float) -> tuple[dict[str, float], dict[str, Any]]:
    """Pose fidelity of robot keypoints / pelvis rotations against ``human`` scaled by ``scale``."""
    row: dict[str, float] = {}
    extra: dict[str, Any] = {}
    limb = limb_direction_errors(human["kp"], robot_kp)
    row["limb_err_mean_deg"] = float(np.mean([v.mean() for v in limb.values()]))
    for g in LIMB_GROUPS:
        row[f"limb_err_{g}_deg"] = float(np.mean([v.mean() for k, v in limb.items() if k == g or k.endswith("_" + g)]))
    pooled = np.stack(list(limb.values()))
    row["limb_err_p99_deg"] = float(np.percentile(pooled, 99))
    row["limb_err_fast_deg"] = float(pooled[:, fast_motion_mask(human["kp"], fps, 0.1)].mean())
    extra["limb_err_deg"] = {k: float(v.mean()) for k, v in limb.items()}
    ro = root_orientation_errors(human["pelvis_rot"], robot_rot)
    row["root_rot_err_deg"] = float(ro["rot"].mean())
    row["heading_err_deg"] = float(ro["heading"].mean())
    row["heading_offset_deg"] = ro["heading_offset_circmean"]
    ee = end_effector_errors(human["kp"], human["pelvis_rot"], robot_kp, robot_rot, scale)
    row["ee_err_m"] = float(np.mean([v.mean() for v in ee.values()]))
    row["ee_hand_err_m"] = float(np.mean([ee["l_wrist"].mean(), ee["r_wrist"].mean()]))
    row["ee_foot_err_m"] = float(np.mean([ee["l_ankle"].mean(), ee["r_ankle"].mean()]))
    row["ee_err_p99_m"] = float(np.percentile(np.stack(list(ee.values())), 99))
    hc = add_centers(human["kp"])["hip_center"][:, :2]
    rc = add_centers(robot_kp)["hip_center"][:, :2]
    row["eval_scale"] = float(scale)
    traj = root_trajectory_error(hc, rc, scale)
    row["root_xy_err_mean_m"] = float(traj.mean())
    row["root_xy_err_final_m"] = float(traj[-1])
    k = root_travel_scale(hc, rc)
    row["root_travel_scale"] = k
    row["root_xy_shape_err_mean_m"] = float(root_trajectory_error(hc, rc, k).mean()) if np.isfinite(k) else float("nan")
    return row, extra


BENCH_PREFIX = "bench_"  # metrics on the benchmark's geometry (collision geoms, the benchmark's sole points)


def contact_metrics(foot_points: np.ndarray, foot_radius: np.ndarray, floor_pen_body: np.ndarray,
                    self_pen: np.ndarray, self_pairs: Mapping[tuple[str, str], int], human_contact: np.ndarray,
                    fps: float) -> tuple[dict[str, float], dict[str, Any]]:
    """Floor, sole and self-collision metrics of one geometry: sole points ``[T, 2, P, 3]`` with
    radii ``[2, P]``, the deepest floor penetration of the other links ``[T]``, the deepest
    filtered self-penetration ``[T]`` and its body pairs, against the human contact labels."""
    row: dict[str, float] = {}
    extra: dict[str, Any] = {}
    height, idx = foot_lowest(foot_points, foot_radius)
    pen = penetration_stats(height, PEN_TOL)
    row["foot_pen_max_m"], row["foot_pen_mean_m"], row["foot_pen_frac"] = pen["max"], pen["mean_when_pen"], pen["frac"]
    row["body_pen_max_m"] = float(floor_pen_body.max())
    row["body_pen_frac"] = float((floor_pen_body > PEN_TOL).mean())
    for tol in PEN_TOL_EXTRA:
        tag = f"{round(tol * 1e3)}mm"
        row[f"foot_pen_frac_{tag}"] = penetration_stats(height, tol)["frac"]
        row[f"body_pen_frac_{tag}"] = float((floor_pen_body > tol).mean())
    speed = sole_point_speed(foot_points, idx, fps)
    sk_r = skating(speed, height < ROBOT_CONTACT_HEIGHT)
    row["skate_robot_mps"], row["skate_robot_p95_mps"], row["robot_contact_frac"] = (sk_r["mean"], sk_r["p95"],
                                                                                    sk_r["contact_frac"])
    sk_j = skating(speed, (height < ROBOT_CONTACT_HEIGHT) & human_contact)
    row["skate_joint_mps"], row["skate_joint_p95_mps"] = sk_j["mean"], sk_j["p95"]
    row["skate_joint_contact_frac"] = sk_j["contact_frac"]
    sk_h = skating(speed, human_contact)
    row["skate_human_mps"], row["skate_human_p95_mps"] = sk_h["mean"], sk_h["p95"]
    fl = floating(height, human_contact, FLOAT_HEIGHT)
    row["float_mean_m"], row["float_frac"] = fl["mean"], fl["frac"]
    extra["foot_height_p5_p50_m"] = [float(x) for x in np.percentile(height.min(axis=1), [5, 50])]
    row["self_coll_frac"] = float((self_pen > PEN_TOL).mean())
    row["self_pen_max_m"] = float(self_pen.max())
    extra["self_collision_pairs_top"] = [{"bodies": list(k), "frames": v}
                                         for k, v in sorted(self_pairs.items(), key=lambda kv: -kv[1])[:8]]
    return row, extra


def evaluate_trajectory(model: Any, human: Mapping[str, Any], root_pos: np.ndarray, root_quat_wxyz: np.ndarray,
                        dof_pos: np.ndarray, fps: float, own_limits: np.ndarray | None = None,
                        joint_names: Sequence[str] | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    """All metrics of one robot trajectory against its human reference (the benchmark's
    ``evaluate_one`` without the timing columns).

    Floor, sole and self-collision metrics are scored on the model's evaluation geometry (true foot
    geometry, visual meshes of links without collision geometry; see
    :mod:`extreme_motion_retargeting.eval.robot_model`) and again on the benchmark's geometry
    under the same keys prefixed with ``bench_`` (:data:`BENCH_PREFIX`).

    Args:
        model: :class:`~extreme_motion_retargeting.eval.robot_model.MjRobotModel`.
        human: :func:`human_reference` of the source motion (same frames as the trajectory).
        root_pos, root_quat_wxyz, dof_pos: the trajectory (``dof_pos`` in ``model.joint_names`` order).
        fps: frame rate.
        own_limits: ``[n, 2]`` limits the retargeting solved with (e.g. the config's narrowed arm
            limits); scored as ``jl_own_*``.
        joint_names: names for the per-joint reports (default ``model.joint_names``).
    """
    names = list(joint_names or model.joint_names)
    tr = model.run(root_pos, root_quat_wxyz, dof_pos)
    rkp = tr.keypoints
    scale, h_len, r_len = human_to_robot_scale(human["kp"], model.zero_pose_keypoints(), TRUNK_PERCENTILE)
    row, extra = fidelity_metrics(human, rkp, tr.pelvis_rot, scale, fps)
    extra.update({"human_lengths_m": h_len, "robot_lengths_m": r_len})
    ankle = np.stack([human["kp"]["l_ankle"], human["kp"]["r_ankle"]], axis=1)
    toe = np.stack([human["kp"]["l_toe"], human["kp"]["r_toe"]], axis=1)
    human_contact = human_foot_contacts(ankle, toe, fps, **HUMAN_CONTACT)
    extra["human_contact_frac"] = human_contact.mean(axis=0).tolist()

    row_g, extra_g = contact_metrics(tr.foot_points, tr.foot_radius, tr.floor_pen_body, tr.self_pen, tr.self_pairs,
                                     human_contact, fps)
    row.update(row_g)
    extra.update(extra_g)
    if tr.bench_foot_points is not None:
        row_b, extra_b = contact_metrics(tr.bench_foot_points, tr.bench_foot_radius, tr.bench_floor_pen_body,
                                         tr.bench_self_pen, tr.bench_self_pairs, human_contact, fps)
        row.update({BENCH_PREFIX + k: v for k, v in row_b.items()})
        extra.update({BENCH_PREFIX + k: v for k, v in extra_b.items()})

    q = np.asarray(dof_pos)
    foot_depth = np.maximum(0.0, -foot_lowest(tr.foot_points, tr.foot_radius)[0]).max(axis=1)
    row.update(literature_metrics(human, rkp, tr.pelvis_rot, scale,
                                  np.maximum(foot_depth, np.asarray(tr.floor_pen_body)), np.asarray(tr.self_pen),
                                  q, np.asarray(model.limits), np.asarray(model.vel_limits), fps, names))
    jl = joint_limit_violation(q, model.limits, LIMIT_TOL)
    row["jl_frac"], row["jl_max_exceed_deg"] = jl["frac"], math.degrees(jl["max"])
    extra["jl_worst_joint"] = names[jl["worst_joint"]] if jl["max"] > LIMIT_TOL else None
    if own_limits is not None:
        own = joint_limit_violation(q, np.asarray(own_limits), LIMIT_TOL)
        row["jl_own_frac"], row["jl_own_max_exceed_deg"] = own["frac"], math.degrees(own["max"])
    sm = smoothness(q, np.asarray(root_pos), tr.pelvis_rot, fps)
    row["jvel_rms"], row["jacc_rms"], row["jjerk_rms"] = sm["jvel"], sm["jacc"], sm["jjerk"]
    row["root_lin_jerk_rms"], row["root_ang_jerk_rms"] = sm["root_lin_jerk"], sm["root_ang_jerk"]
    finite = np.isfinite(model.vel_limits)
    vl = velocity_limit_violation(q[:, finite], model.vel_limits[finite], fps)
    row["vel_limit_frac"], row["vel_limit_max_ratio"] = vl["frac"], vl["max_ratio"]
    row["jjerk_p999"] = jerk_percentile(q, fps, 99.9)
    row["max_step_deg"] = math.degrees(max_joint_step(q))
    ev = joint_step_events(q, fps, math.radians(STEP_EVENT_DEG), STEP_EVENT_MERGE_GAP)
    row["step_events_per_min"], row["step_events"], row["step_frames"] = (ev["events_per_min"], ev["events"],
                                                                         ev["frames"])
    extra["max_step"] = {"frame": ev["worst_frame"], "deg": math.degrees(ev["worst_step"]),
                         "joint": names[ev["worst_joint"]] if ev["worst_joint"] is not None else None}
    extra["step_event_frames"] = ev["event_frames"]
    h_jerk = cartesian_jerk_rms({e: human["kp"][e] * scale for e in END_EFFECTORS}, fps)
    row["ee_jerk_ratio"] = cartesian_jerk_rms({e: rkp[e] for e in END_EFFECTORS}, fps) / h_jerk if h_jerk > 0 \
        else float("nan")
    return row, extra


# ------------------------------------------------------------------------------ summary
LITERATURE_KEYS: tuple[str, ...] = (
    "foot_pen_frac_10mm", "body_pen_frac_10mm", "lit_ground_pen_frac", "lit_ground_pen_depth_m", "lit_self_pen_frac",
    "lit_self_pen_depth_m", "lit_jump_frames", "lit_jump_frac", "lit_jump_unexplained_frames",
    "lit_jump_unexplained_frac", "lit_jl_margin_frac", "lit_feasible_frac",
    "lit_mpjpe_m", "lit_g_mpjpe_m", "lit_fidelity_frac", "lit_fidelity_mean_frac",
)
SUMMARY_KEYS: tuple[str, ...] = (
    "limb_err_mean_deg", "limb_err_p99_deg", "root_rot_err_deg", "heading_err_deg", "ee_err_m", "ee_hand_err_m",
    "ee_foot_err_m", "root_xy_shape_err_mean_m", "foot_pen_frac", "foot_pen_frac_2mm", "foot_pen_frac_3mm",
    "foot_pen_frac_5mm", "foot_pen_max_m", "body_pen_frac", "body_pen_frac_2mm", "body_pen_frac_5mm", "body_pen_max_m",
    "float_frac", "float_mean_m", "skate_human_mps", "skate_joint_mps", "self_coll_frac", "self_pen_max_m", "jl_frac",
    "jl_own_frac", "jjerk_rms", "jjerk_p999", "max_step_deg", "step_events", "ee_jerk_ratio", "vel_limit_frac",
    "bench_foot_pen_frac", "bench_foot_pen_frac_2mm", "bench_foot_pen_frac_5mm", "bench_foot_pen_max_m",
    "bench_body_pen_frac", "bench_body_pen_max_m", "bench_float_mean_m", "bench_self_coll_frac",
    "bench_self_pen_max_m",
) + LITERATURE_KEYS
# Pooled with a max over clips instead of the mean.
MAX_KEYS = frozenset({"foot_pen_max_m", "body_pen_max_m", "self_pen_max_m", "max_step_deg", "jl_max_exceed_deg",
                      "bench_foot_pen_max_m", "bench_body_pen_max_m", "bench_self_pen_max_m"})
# Pooled as sums over clips.
SUM_KEYS = frozenset({"step_events", "step_frames", "lit_jump_frames", "lit_jump_unexplained_frames"})


def summarize(rows: Sequence[Mapping[str, Any]], keys: Sequence[str] = SUMMARY_KEYS,
              weight: str = "clips") -> dict[str, float]:
    """Pool per-clip rows: means over clips (``weight = "clips"``, the benchmark's convention) or
    frame-weighted (``"frames"``, needs ``n_frames``); worst depths / steps are maxima, event counts
    sums."""
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
        ok = np.isfinite(vals)
        if not ok.any():
            out[k] = float("nan")
        elif k in MAX_KEYS:
            out[k] = float(vals[ok].max())
        elif k in SUM_KEYS:
            out[k] = float(vals[ok].sum())
        elif weight == "frames":
            w = np.array([r["n_frames"] for r in rows], dtype=float)[ok]
            out[k] = float((vals[ok] * w).sum() / w.sum())
        else:
            out[k] = float(vals[ok].mean())
    return out


def fmt(v: Any, key: str) -> str:
    """Display format of a metric value (the benchmark's units: %, cm, cm/s, deg)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if key.endswith("_frac") or "_frac_" in key:
        return f"{100 * v:.2f}%"
    if key.removeprefix(BENCH_PREFIX) in ("foot_pen_max_m", "body_pen_max_m", "self_pen_max_m", "lit_mpjpe_m",
                                          "lit_g_mpjpe_m"):
        return f"{1000 * v:.1f} mm"
    if key.endswith("_m"):
        return f"{100 * v:.2f} cm"
    if key.endswith("_mps"):
        return f"{100 * v:.1f} cm/s"
    if key.endswith("_deg"):
        return f"{v:.2f}"
    if key in SUM_KEYS:
        return f"{int(v)}"
    if key.endswith("_scale") or key.endswith("_ratio"):
        return f"{v:.3f}"
    return f"{v:.4g}"


__all__ = [
    "BENCH_PREFIX", "END_EFFECTORS", "FLOAT_HEIGHT", "HUMAN_CONTACT", "HUMAN_KEYPOINTS", "LIMBS", "LIMB_GROUPS",
    "LIMIT_TOL", "LITERATURE_KEYS", "LIT_FEASIBLE", "LIT_FIDELITY_POS", "LIT_FIDELITY_ROT_DEG", "LIT_JUMP",
    "LIT_LIMIT_MARGIN", "LIT_PEN", "MPJPE_KEYPOINTS", "HUMAN_REGIONS", "JUMP_SOURCE_SLOW", "PEN_TOL", "PEN_TOL_EXTRA", "ROBOT_CONTACT_HEIGHT", "SMPLX_TO_PELVIS", "STEP_EVENT_DEG",
    "STEP_EVENT_MERGE_GAP", "SUMMARY_KEYS", "TRUNK_PERCENTILE", "VEL_LIMIT_TOL", "add_centers", "angular_velocity",
    "cartesian_jerk_rms", "chain_lengths", "contact_metrics", "depth_over", "direction_angle_deg",
    "end_effector_errors", "evaluate_trajectory", "fast_motion_mask", "feasible_frames", "fidelity_metrics", "finite_diff", "floating", "fmt", "foot_lowest",
    "heading", "human_foot_contacts", "human_reference", "human_to_robot_scale", "jerk_percentile",
    "joint_jump_frames", "joint_limit_violation", "joint_region", "local_rotation_steps",
    "unexplained_jump_frames", "joint_position_errors", "joint_step_events",
    "literature_metrics", "near_limit_frames", "limb_direction_errors", "max_joint_step", "paired_headings",
    "penetration_stats", "rms", "root_orientation_errors", "root_trajectory_error", "root_travel_scale",
    "rotation_angle_deg", "skating", "smoothness", "sole_point_speed", "summarize", "velocity_limit_violation",
    "wrap_angle", "yaw_matrix",
]
