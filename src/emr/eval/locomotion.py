"""Evaluation of whole-body (locomotion) retargeting against the human source motion."""

from __future__ import annotations

import math
import weakref
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

ROBOT_CONTACT_HEIGHT, FLOAT_HEIGHT, PEN_TOL, LIMIT_TOL, VEL_LIMIT_TOL = 0.02, 0.03, 1e-3, 1e-3, 1e-6
PEN_TOL_EXTRA, HUMAN_CONTACT = (
    (2e-3, 3e-3, 5e-3, 1e-2),
    {"height_margin": 0.03, "speed_thresh": 0.3, "floor_percentile": 5.0},
)
TRUNK_PERCENTILE, STEP_EVENT_DEG, STEP_EVENT_MERGE_GAP = 95.0, 45.0, 5
LIT_PEN, LIT_JUMP, LIT_LIMIT_MARGIN, LIT_FEASIBLE = 0.01, 0.5, 0.05, 0.98
LIT_FIDELITY_POS, LIT_FIDELITY_ROT_DEG, JUMP_SOURCE_SLOW, BENCH_PREFIX = 0.10, 10.0, 0.25, "bench_"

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
MPJPE_KEYPOINTS = (
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
)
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
LIMB_GROUPS, END_EFFECTORS = (
    ("upper_arm", "forearm", "thigh", "shank", "spine"),
    ("l_wrist", "r_wrist", "l_ankle", "r_ankle"),
)
HUMAN_KEYPOINTS: dict[str, dict[str, str]] = {
    "smplx": {
        "l_hip": "left_hip",
        "r_hip": "right_hip",
        "l_knee": "left_knee",
        "r_knee": "right_knee",
        "l_ankle": "left_ankle",
        "r_ankle": "right_ankle",
        "l_toe": "left_foot",
        "r_toe": "right_foot",
        "l_shoulder": "left_shoulder",
        "r_shoulder": "right_shoulder",
        "l_elbow": "left_elbow",
        "r_elbow": "right_elbow",
        "l_wrist": "left_wrist",
        "r_wrist": "right_wrist",
        "neck": "neck",
        "head": "head",
    },
    "soma": {
        "l_hip": "LeftLeg",
        "r_hip": "RightLeg",
        "l_knee": "LeftShin",
        "r_knee": "RightShin",
        "l_ankle": "LeftFoot",
        "r_ankle": "RightFoot",
        "l_toe": "LeftToeBase",
        "r_toe": "RightToeBase",
        "l_shoulder": "LeftArm",
        "r_shoulder": "RightArm",
        "l_elbow": "LeftForeArm",
        "r_elbow": "RightForeArm",
        "l_wrist": "LeftHand",
        "r_wrist": "RightHand",
        "neck": "Neck1",
        "head": "Head",
    },
}
HUMAN_PELVIS, SMPLX_TO_PELVIS = (
    {"smplx": "pelvis", "soma": "Hips"},
    np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
)
HUMAN_TO_PELVIS = {"smplx": SMPLX_TO_PELVIS, "soma": SMPLX_TO_PELVIS}
LITERATURE_KEYS: tuple[str, ...] = (
    "foot_pen_frac_10mm",
    "body_pen_frac_10mm",
    "lit_ground_pen_frac",
    "lit_ground_pen_depth_m",
    "lit_self_pen_frac",
    "lit_self_pen_depth_m",
    "lit_jump_frames",
    "lit_jump_frac",
    "lit_jump_unexplained_frames",
    "lit_jump_unexplained_frac",
    "lit_jl_margin_frac",
    "lit_feasible_frac",
    "lit_mpjpe_m",
    "lit_g_mpjpe_m",
    "lit_fidelity_frac",
    "lit_fidelity_mean_frac",
)
SUMMARY_KEYS: tuple[str, ...] = (
    "limb_err_mean_deg",
    "limb_err_p99_deg",
    "root_rot_err_deg",
    "heading_err_deg",
    "ee_err_m",
    "ee_hand_err_m",
    "ee_foot_err_m",
    "root_xy_shape_err_mean_m",
    "foot_pen_frac",
    "foot_pen_frac_2mm",
    "foot_pen_frac_3mm",
    "foot_pen_frac_5mm",
    "foot_pen_max_m",
    "body_pen_frac",
    "body_pen_frac_2mm",
    "body_pen_frac_5mm",
    "body_pen_max_m",
    "float_frac",
    "float_mean_m",
    "skate_human_mps",
    "skate_joint_mps",
    "self_coll_frac",
    "self_pen_max_m",
    "jl_frac",
    "jl_own_frac",
    "jjerk_rms",
    "jjerk_p999",
    "max_step_deg",
    "step_events",
    "ee_jerk_ratio",
    "vel_limit_frac",
    "bench_foot_pen_frac",
    "bench_foot_pen_frac_2mm",
    "bench_foot_pen_frac_5mm",
    "bench_foot_pen_max_m",
    "bench_body_pen_frac",
    "bench_body_pen_max_m",
    "bench_float_mean_m",
    "bench_self_coll_frac",
    "bench_self_pen_max_m",
) + LITERATURE_KEYS
MAX_KEYS = frozenset(
    {
        "foot_pen_max_m",
        "body_pen_max_m",
        "self_pen_max_m",
        "max_step_deg",
        "jl_max_exceed_deg",
        "bench_foot_pen_max_m",
        "bench_body_pen_max_m",
        "bench_self_pen_max_m",
    }
)
SUM_KEYS = frozenset({"step_events", "step_frames", "lit_jump_frames", "lit_jump_unexplained_frames"})
_MODEL_TABLES: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


def add_centers(kp: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add ``hip_center`` and ``shoulder_center`` midpoints to a keypoint dict."""
    return (
        (kp if isinstance(kp, dict) else dict(kp))
        if ("hip_center" in kp and "shoulder_center" in kp)
        else {
            **kp,
            "hip_center": 0.5 * (kp["l_hip"] + kp["r_hip"]),
            "shoulder_center": 0.5 * (kp["l_shoulder"] + kp["r_shoulder"]),
        }
    )


def direction_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle (deg) between direction vectors, ``(..., 3) -> (...)``."""
    ua = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
    ub = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-9)
    return np.degrees(2.0 * np.arctan2(np.linalg.norm(ua - ub, axis=-1), np.linalg.norm(ua + ub, axis=-1)))


def rotation_angle_deg(ra: np.ndarray, rb: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) between rotation matrices, ``(..., 3, 3) -> (...)``."""
    return np.degrees(2.0 * np.arcsin(np.minimum(1.0, np.linalg.norm(ra - rb, axis=(-2, -1)) / (2.0 * np.sqrt(2.0)))))


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Angles wrapped to ``[-pi, pi)``."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def heading(rot: np.ndarray) -> np.ndarray:
    """Yaw (rad) of the frame's forward (x) axis projected on the floor."""
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


def paired_headings(human_rot: np.ndarray, robot_rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Yaw (rad) of the human and robot pelvis, read from the same per-frame axis: the human pelvis axis closer to
    horizontal (forward x, or left y minus 90 deg), so that lying frames do not swing the projected yaw.
    """
    ux = np.abs(human_rot[..., 2, 0]) <= np.abs(human_rot[..., 2, 1])

    def _yaw(r: np.ndarray) -> np.ndarray:
        return wrap_angle(
            np.where(ux, np.arctan2(r[..., 1, 0], r[..., 0, 0]), np.arctan2(r[..., 1, 1], r[..., 0, 1]) - np.pi / 2)
        )

    return _yaw(human_rot), _yaw(robot_rot)


def yaw_matrix(yaw: np.ndarray) -> np.ndarray:
    """``[..., 3, 3]`` rotations about z by ``yaw`` (rad)."""
    c, s, out = np.cos(yaw), np.sin(yaw), np.zeros(yaw.shape + (3, 3))
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1], out[..., 2, 2] = c, -s, s, c, 1.0
    return out


def chain_lengths(kp: Mapping[str, np.ndarray], trunk_percentile: float | None = None) -> dict[str, float]:
    """Leg, arm and trunk lengths of a keypoint set (limbs: L/R mean, median over frames; trunk: hip center to shoulder
    center, ``trunk_percentile`` over frames).
    """
    c = add_centers(kp)
    leg = 0.5 * sum(
        np.linalg.norm(np.asarray(c[a]) - np.asarray(c[b]), axis=-1)
        for a, b in (("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_hip", "r_knee"), ("r_knee", "r_ankle"))
    )
    arm = 0.5 * sum(
        np.linalg.norm(np.asarray(c[a]) - np.asarray(c[b]), axis=-1)
        for a, b in (
            ("l_shoulder", "l_elbow"),
            ("l_elbow", "l_wrist"),
            ("r_shoulder", "r_elbow"),
            ("r_elbow", "r_wrist"),
        )
    )
    trunk = np.linalg.norm(np.asarray(c["hip_center"]) - np.asarray(c["shoulder_center"]), axis=-1)
    if np.ndim(leg) > 0:
        leg, arm, trunk = (
            float(np.median(leg)),
            float(np.median(arm)),
            float(np.percentile(trunk, 50.0 if trunk_percentile is None else trunk_percentile)),
        )
    return {"leg": float(leg), "arm": float(arm), "trunk": float(trunk), "total": float(leg + arm + trunk)}


def human_to_robot_scale(
    human_kp: Mapping[str, np.ndarray],
    robot_zero_kp: Mapping[str, np.ndarray],
    trunk_percentile: float = TRUNK_PERCENTILE,
) -> tuple[float, dict, dict]:
    """Per-clip uniform scale ``s = (leg + trunk + arm)_robot / (leg + trunk + arm)_human``."""
    h, r = chain_lengths(human_kp, trunk_percentile), chain_lengths(robot_zero_kp)
    return r["total"] / h["total"], h, r


def limb_direction_errors(human_kp: Mapping[str, np.ndarray], robot_kp: Mapping[str, np.ndarray]) -> dict:
    """Per-limb angular error (deg, per frame) between human and robot segment directions."""
    h, r = add_centers(human_kp), add_centers(robot_kp)
    return {limb: direction_angle_deg(h[b] - h[a], r[b] - r[a]) for limb, (a, b) in LIMBS.items()}


def root_orientation_errors(human_pelvis_rot: np.ndarray, robot_pelvis_rot: np.ndarray) -> dict:
    """Pelvis geodesic error (deg), absolute heading error (deg), signed heading offset (deg)."""
    yh, yr = paired_headings(human_pelvis_rot, robot_pelvis_rot)
    dyaw = wrap_angle(yr - yh)
    return {
        "rot": rotation_angle_deg(human_pelvis_rot, robot_pelvis_rot),
        "heading": np.degrees(np.abs(dyaw)),
        "heading_offset_circmean": float(np.degrees(np.arctan2(np.sin(dyaw).mean(), np.cos(dyaw).mean()))),
    }


def end_effector_errors(
    human_kp: Mapping[str, np.ndarray],
    human_pelvis_rot: np.ndarray,
    robot_kp: Mapping[str, np.ndarray],
    robot_pelvis_rot: np.ndarray,
    scale: float,
) -> dict:
    """End-effector position relative to the hip center in each body's own heading frame, the human scaled by ``scale``;
    error (m, per frame).
    """
    h, r = add_centers(human_kp), add_centers(robot_kp)
    yh, yr = (yaw_matrix(y) for y in paired_headings(human_pelvis_rot, robot_pelvis_rot))
    return {
        ee: np.linalg.norm(
            np.einsum("tji,tj->ti", yh, h[ee] - h["hip_center"]) * scale
            - np.einsum("tji,tj->ti", yr, r[ee] - r["hip_center"]),
            axis=-1,
        )
        for ee in END_EFFECTORS
    }


def root_trajectory_error(human_xy: np.ndarray, robot_xy: np.ndarray, scale: float) -> np.ndarray:
    """Horizontal root displacement error (m), both relative to their first frame, human scaled."""
    return np.linalg.norm((human_xy - human_xy[:1]) * scale - (robot_xy - robot_xy[:1]), axis=-1)


def root_travel_scale(human_xy: np.ndarray, robot_xy: np.ndarray) -> float:
    """Least-squares ``k`` with robot displacement ~= k * human displacement (NaN if no motion)."""
    hd, rd = human_xy - human_xy[:1], robot_xy - robot_xy[:1]
    return float((hd * rd).sum() / den) if (den := float((hd * hd).sum())) > 1e-12 else float("nan")


def fast_motion_mask(kp: Mapping[str, np.ndarray], fps: float, top_frac: float = 0.1) -> np.ndarray:
    """Frames where the human end effectors move fastest relative to the hip center (top ``top_frac``, max over end
    effectors).
    """
    c, speeds = add_centers(kp), []
    for ee in END_EFFECTORS:
        rel, v = c[ee] - c["hip_center"], np.zeros(len(c[ee]))
        if len(rel) > 1:
            v[1:] = np.linalg.norm(np.diff(rel, axis=0), axis=-1) * fps
            v[0] = v[1]
        speeds.append(v)
    return (s := np.max(speeds, axis=0)) >= np.quantile(s, 1.0 - top_frac)


def foot_lowest(points: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lowest sole point per foot: ``points [T, F, P, 3]``, ``radius [F, P]`` -> height ``[T, F]`` of the lowest sphere
    bottom and its index ``[T, F]``.
    """
    bottom = np.where(np.isnan(b := points[..., 2] - radius[None]), np.inf, b)
    idx = np.argmin(bottom, axis=-1)
    return np.take_along_axis(bottom, idx[..., None], axis=-1)[..., 0], idx


def penetration_stats(height: np.ndarray, tol: float = PEN_TOL) -> dict[str, float]:
    """Floor penetration from the lowest point heights ``[T, F]``: depth_t = max_f max(0, -h); a frame penetrates if
    depth_t > tol.
    """
    depth = np.maximum(0.0, -np.asarray(height)).reshape(len(height), -1).max(axis=1)
    pen = depth > tol
    return {
        "max": float(depth.max()) if len(depth) else 0.0,
        "mean_when_pen": float(depth[pen].mean()) if pen.any() else 0.0,
        "frac": float(pen.mean()) if len(depth) else 0.0,
    }


def sole_point_speed(points: np.ndarray, idx: np.ndarray, fps: float) -> np.ndarray:
    """Horizontal speed (m/s) of each foot's lowest sole point (forward difference of the point that is lowest at frame
    t; the last frame repeats the previous value), ``[T, F]``.
    """
    sel = idx[..., None, None].repeat(3, axis=-1)
    v = (
        np.linalg.norm(
            (
                np.take_along_axis(np.roll(points, -1, axis=0), sel, axis=2)[:, :, 0]
                - np.take_along_axis(points, sel, axis=2)[:, :, 0]
            )[..., :2],
            axis=-1,
        )
        * fps
    )
    if len(v) > 1:
        v[-1] = v[-2]
    return v


def skating(speed: np.ndarray, contact: np.ndarray) -> dict[str, float]:
    """Horizontal sole speed while in contact (``[T, F]`` each)."""
    s = speed[contact]
    return {
        "mean": float(s.mean()) if s.size else float("nan"),
        "p95": float(np.percentile(s, 95)) if s.size else float("nan"),
        "contact_frac": float(contact.mean()) if contact.size else 0.0,
    }


def floating(height: np.ndarray, human_contact: np.ndarray, thresh: float = FLOAT_HEIGHT) -> dict[str, float]:
    """Robot sole height ``[T, F]`` while the human foot is in contact."""
    h = height[human_contact]
    return {
        "mean": float(np.maximum(h, 0).mean()) if h.size else float("nan"),
        "frac": float((h > thresh).mean()) if h.size else float("nan"),
    }


def human_foot_contacts(
    ankle: np.ndarray,
    toe: np.ndarray,
    fps: float,
    height_margin: float = 0.03,
    speed_thresh: float = 0.3,
    floor_percentile: float = 5.0,
) -> np.ndarray:
    """Contact labels of the human feet, ``[T, 2]`` (left, right): the ankle or toe joint within ``height_margin`` of
    the clip's floor level for that joint type (``floor_percentile`` over both feet and all frames) and slower than
    ``speed_thresh`` (3D, m/s).
    """
    out = np.zeros(ankle.shape[:2], dtype=bool)
    for pts in (ankle, toe):
        vel = np.zeros(pts.shape[:2])
        if len(pts) > 1:
            d = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * fps
            vel[1:-1], vel[0], vel[-1] = 0.5 * (d[1:] + d[:-1]), d[0], d[-1]
        out |= (pts[..., 2] < np.percentile(pts[..., 2], floor_percentile) + height_margin) & (vel < speed_thresh)
    return out


def joint_limit_violation(q: np.ndarray, limits: np.ndarray, tol: float = LIMIT_TOL) -> dict:
    """``q [T, J]`` vs ``limits [J, 2]``; exceedance = distance outside ``[lo, hi]`` (rad)."""
    exceed = np.maximum(limits[:, 0] - q, 0.0) + np.maximum(q - limits[:, 1], 0.0)
    viol = exceed > tol
    return {
        "frac": float(viol.any(axis=1).mean()) if len(q) else 0.0,
        "max": float(exceed.max()) if exceed.size else 0.0,
        "worst_joint": int(np.argmax(exceed.max(axis=0))),
        "per_joint_frac": viol.mean(axis=0),
    }


def finite_diff(x: np.ndarray, order: int, fps: float) -> np.ndarray:
    """``order``-th finite difference of ``x`` along time (axis 0), per second at ``fps``."""
    d = np.asarray(x, dtype=np.float64)
    for _ in range(order):
        d = np.diff(d, axis=0) * fps
    return d


def rms(x: np.ndarray) -> float:
    """Root mean square of ``x`` (NaN when empty)."""
    return float(np.sqrt(np.mean(arr**2))) if (arr := np.asarray(x)).size else float("nan")


def angular_velocity(rot: np.ndarray, fps: float) -> np.ndarray:
    """World-frame angular velocity (rad/s), ``[T, 3, 3] -> [T - 1, 3]``."""
    rel = rot[1:] @ np.swapaxes(rot[:-1], -1, -2)
    skew = 0.5 * np.stack(
        [rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0], rel[..., 1, 0] - rel[..., 0, 1]], axis=-1
    )
    sin_th, cos_th = (
        np.linalg.norm(skew, axis=-1, keepdims=True),
        np.clip(0.5 * (np.trace(rel, axis1=-2, axis2=-1) - 1.0), -1.0, 1.0)[..., None],
    )
    small = sin_th < 1e-12
    rv = skew * np.where(small, 1.0, np.arctan2(sin_th, cos_th) / np.where(small, 1.0, sin_th))
    if np.any(near_pi := small[..., 0] & (cos_th[..., 0] < 0.0)):
        r_pi = rel[near_pi]
        ax = np.sqrt(np.maximum(0.5 * (np.diagonal(r_pi, axis1=-2, axis2=-1) + 1.0), 0.0))
        ax[:, 1] *= np.where(r_pi[:, 0, 1] + r_pi[:, 1, 0] >= 0.0, 1.0, -1.0)
        ax[:, 2] *= np.where(r_pi[:, 0, 2] + r_pi[:, 2, 0] >= 0.0, 1.0, -1.0)
        rv[near_pi] = ax * math.pi
    return rv * fps


def smoothness(q: np.ndarray, root_pos: np.ndarray, root_rot: np.ndarray, fps: float) -> dict[str, float]:
    """RMS of joint velocity / acceleration / jerk and of the root linear / angular jerk."""
    omega = angular_velocity(root_rot, fps) if len(root_rot) > 1 else np.zeros((0, 3))
    dq1 = finite_diff(q, 1, fps)
    dq2 = finite_diff(dq1, 1, fps)
    return {
        "jvel": rms(dq1),
        "jacc": rms(dq2),
        "jjerk": rms(finite_diff(dq2, 1, fps)),
        "root_lin_jerk": rms(np.linalg.norm(finite_diff(root_pos, 3, fps), axis=-1)),
        "root_ang_jerk": rms(np.linalg.norm(finite_diff(omega, 2, fps), axis=-1)),
    }


def max_joint_step(q: np.ndarray) -> float:
    """Largest single-frame change of any joint angle (rad)."""
    return float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0


def joint_step_events(q: np.ndarray, fps: float, thresh: float, merge_gap: int = STEP_EVENT_MERGE_GAP) -> dict:
    """Single-frame joint jumps larger than ``thresh`` (rad); step frames at most ``merge_gap`` frames apart are one
    event. Returns step frames, events, events per minute and the worst step (frame index into ``q``, joint index,
    size in rad).
    """
    if len(q) < 2:
        return {
            "frames": 0,
            "events": 0,
            "events_per_min": 0.0,
            "worst_frame": None,
            "worst_joint": None,
            "worst_step": 0.0,
            "event_frames": [],
        }
    step = np.abs(np.diff(q, axis=0))
    hits = np.flatnonzero(step.max(axis=1) > thresh)
    starts = hits[np.r_[True, np.diff(hits) > merge_gap]] if len(hits) else hits
    i, j = np.unravel_index(int(np.argmax(step)), step.shape)
    minutes = len(q) / fps / 60.0
    return {
        "frames": int(len(hits)),
        "events": int(len(starts)),
        "events_per_min": float(len(starts) / minutes) if minutes > 0 else float("nan"),
        "worst_frame": int(i + 1),
        "worst_joint": int(j),
        "worst_step": float(step[i, j]),
        "event_frames": [int(s + 1) for s in starts],
    }


def jerk_percentile(q: np.ndarray, fps: float, pct: float) -> float:
    """``pct``-th percentile of |joint jerk| pooled over joints and frames (rad/s^3)."""
    return float(np.percentile(j, pct)) if (j := np.abs(finite_diff(q, 3, fps))).size else float("nan")


def cartesian_jerk_rms(points: Mapping[str, np.ndarray], fps: float) -> float:
    """RMS jerk magnitude (m/s^3) of point trajectories ``{name: [T, 3]}``, pooled."""
    return (
        rms(np.concatenate(mags))
        if (mags := [np.linalg.norm(finite_diff(p, 3, fps), axis=-1) for p in points.values()])
        else float("nan")
    )


def velocity_limit_violation(q: np.ndarray, vel_limits: np.ndarray, fps: float) -> dict[str, float]:
    """Joint speed (forward difference) vs actuator velocity limits: a frame counts when a joint is above ``1 +
    VEL_LIMIT_TOL`` times its limit.
    """
    if len(q) < 2 or not (fin := np.isfinite(vel_limits)).any():
        return {"frac": 0.0, "max_ratio": 0.0}
    ratio = np.abs(finite_diff(q[:, fin], 1, fps)) / vel_limits[fin][None]
    return {"frac": float((ratio > 1.0 + VEL_LIMIT_TOL).any(axis=1).mean()), "max_ratio": float(ratio.max())}


def joint_position_errors(
    human_kp: Mapping[str, np.ndarray],
    robot_kp: Mapping[str, np.ndarray],
    scale: float,
    names: Sequence[str] = MPJPE_KEYPOINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame, per-keypoint position errors ``[T, J]`` (m), root-relative and global."""
    h, r = add_centers(human_kp), add_centers(robot_kp)
    hp, rp = np.stack([np.asarray(h[k]) for k in names], axis=1), np.stack([np.asarray(r[k]) for k in names], axis=1)
    h0, r0 = (
        np.array([h["hip_center"][0, 0], h["hip_center"][0, 1], 0.0]),
        np.array([r["hip_center"][0, 0], r["hip_center"][0, 1], 0.0]),
    )
    return np.linalg.norm(
        scale * (hp - h["hip_center"][:, None]) - (rp - r["hip_center"][:, None]), axis=-1
    ), np.linalg.norm(scale * (hp - h0) + r0 - rp, axis=-1)


def depth_over(depth: np.ndarray, tol: float) -> dict[str, float]:
    """Frames whose depth exceeds ``tol``: share of frames and mean depth over them (ReActor)."""
    pen = (d := np.asarray(depth, dtype=float)) > tol
    return {"frac": float(pen.mean()) if len(d) else 0.0, "depth": float(d[pen].mean()) if pen.any() else 0.0}


def joint_jump_frames(q: np.ndarray, thresh: float = LIT_JUMP) -> np.ndarray:
    """Frames ``[T]`` whose largest single-step joint change (from the previous frame) exceeds ``thresh`` (rad); frame 0
    never jumps (NMR's joint jump).
    """
    return np.r_[False, np.abs(np.diff(q, axis=0)).max(axis=1) > thresh] if len(q) > 1 else np.zeros(len(q), dtype=bool)


def near_limit_frames(q: np.ndarray, limits: np.ndarray, margin: float = LIT_LIMIT_MARGIN) -> np.ndarray:
    """Frames ``[T]`` with any joint within ``margin`` (rad) of its limit or beyond it (NMR)."""
    return np.asarray(((q < limits[:, 0] + margin) | (q > limits[:, 1] - margin)).any(axis=1), dtype=bool)


def feasible_frames(
    q: np.ndarray, limits: np.ndarray, vel_limits: np.ndarray, fps: float, frac: float = LIT_FEASIBLE
) -> np.ndarray:
    """Frames ``[T]`` whose joints stay within ``frac`` of their range (the central ``frac`` of ``[lo, hi]``) and whose
    joint speeds stay within ``frac`` of the velocity limit (joints with a finite limit; backward difference, frame 0
    takes the first step's speed) (PHUMA's joint feasibility; the paper does not say how "within 98% of the limits" is
    centred).
    """
    ok = (np.abs(q - limits.mean(axis=1)) <= frac * 0.5 * (limits[:, 1] - limits[:, 0])).all(axis=1)
    if len(q) > 1 and (fin := np.isfinite(vel_limits)).any():
        v = np.abs(np.diff(q[:, fin], axis=0)) * fps
        ok &= (np.concatenate([v[:1], v], axis=0) <= frac * vel_limits[fin][None]).all(axis=1)
    return ok


def joint_region(name: str) -> str | None:
    """Body region of a robot joint from its name (``left_knee_joint`` -> ``l_leg``), else None."""
    n = name.lower()
    side = "l_" if "left" in n else ("r_" if "right" in n else "")
    if side and any(k in n for k in ("hip", "knee", "ankle", "toe", "foot")):
        return side + "leg"
    if side and any(k in n for k in ("shoulder", "elbow", "wrist", "hand")):
        return side + "arm"
    return (
        "torso"
        if any(k in n for k in ("waist", "torso", "spine"))
        else ("head" if any(k in n for k in ("head", "neck")) else None)
    )


def local_rotation_steps(rotations: np.ndarray, parents: np.ndarray, joints: Sequence[int]) -> np.ndarray:
    """Largest frame-to-frame change (rad) of the local rotations of ``joints``, ``[T]`` (frame t against t - 1; frame 0
    is 0), from world rotations ``[T, J, 3, 3]``.
    """
    out = np.zeros(len(rotations))
    for j in joints:
        local = rotations[:, j] if parents[j] < 0 else np.swapaxes(rotations[:, parents[j]], -1, -2) @ rotations[:, j]
        if len(local) > 1:
            out[1:] = np.maximum(out[1:], np.radians(rotation_angle_deg(local[:-1], local[1:])))
    return out


def unexplained_jump_frames(
    q: np.ndarray,
    joint_names: Sequence[str],
    region_step: Mapping[str, np.ndarray],
    thresh: float = LIT_JUMP,
    slow: float = JUMP_SOURCE_SLOW,
    *,
    step_abs: np.ndarray | None = None,
) -> np.ndarray:
    """Frames ``[T]`` with a joint jump (one-step change above ``thresh``) that the source does not explain: every human
    joint of that joint's body region turns less than ``slow`` in that frame (a joint without a region is compared with
    the fastest region).
    """
    out = np.zeros(len(q), dtype=bool)
    if len(q) >= 2:
        step, fastest = (
            (np.abs(np.diff(q, axis=0)) if step_abs is None else step_abs),
            np.max(np.stack(list(region_step.values())), axis=0),
        )
        for j, name in enumerate(joint_names):
            out[1:] |= (step[:, j] > thresh) & (region_step.get(joint_region(name), fastest)[1:] < slow)
    return out


def literature_metrics(
    human: Mapping[str, Any],
    robot_kp: Mapping[str, np.ndarray],
    robot_rot: np.ndarray,
    scale: float,
    ground_depth: np.ndarray,
    self_depth: np.ndarray,
    q: np.ndarray,
    limits: np.ndarray,
    vel_limits: np.ndarray,
    fps: float,
    joint_names: Sequence[str] | None = None,
    *,
    limb_dict: dict[str, np.ndarray] | None = None,
    pelvis_geo_deg: np.ndarray | None = None,
    step_abs: np.ndarray | None = None,
) -> dict[str, float]:
    """The ``lit_*`` metrics: literature thresholds next to EMR's stricter ones."""
    local, glob = joint_position_errors(human["kp"], robot_kp, scale)
    limb = np.stack(
        list((limb_direction_errors(human["kp"], robot_kp) if limb_dict is None else limb_dict).values()), axis=1
    )
    rot = np.concatenate(
        [
            limb,
            (rotation_angle_deg(human["pelvis_rot"], robot_rot) if pelvis_geo_deg is None else pelvis_geo_deg)[:, None],
        ],
        axis=1,
    )
    g, s = depth_over(ground_depth, LIT_PEN), depth_over(self_depth, LIT_PEN)
    jump = (
        joint_jump_frames(q, LIT_JUMP)
        if step_abs is None
        else (np.r_[False, step_abs.max(axis=1) > LIT_JUMP] if len(q) > 1 else np.zeros(len(q), dtype=bool))
    )
    extra = (
        {}
        if (joint_names is None or "region_step" not in human)
        else {
            "lit_jump_unexplained_frames": float(
                (
                    un := unexplained_jump_frames(
                        q, joint_names, human["region_step"], LIT_JUMP, JUMP_SOURCE_SLOW, step_abs=step_abs
                    )
                ).sum()
            ),
            "lit_jump_unexplained_frac": float(un.mean()),
        }
    )
    return {
        **extra,
        "lit_ground_pen_frac": g["frac"],
        "lit_ground_pen_depth_m": g["depth"],
        "lit_self_pen_frac": s["frac"],
        "lit_self_pen_depth_m": s["depth"],
        "lit_jump_frames": float(jump.sum()),
        "lit_jump_frac": float(jump.mean()) if len(q) else 0.0,
        "lit_jl_margin_frac": float(near_limit_frames(q, limits, LIT_LIMIT_MARGIN).mean()),
        "lit_feasible_frac": float(feasible_frames(q, limits, vel_limits, fps, LIT_FEASIBLE).mean()),
        "lit_mpjpe_m": float(local.mean()),
        "lit_g_mpjpe_m": float(glob.mean()),
        "lit_fidelity_frac": float(
            ((local.max(axis=1) < LIT_FIDELITY_POS) & (rot.max(axis=1) < LIT_FIDELITY_ROT_DEG)).mean()
        ),
        "lit_fidelity_mean_frac": float(
            ((local.mean(axis=1) < LIT_FIDELITY_POS) & (rot.mean(axis=1) < LIT_FIDELITY_ROT_DEG)).mean()
        ),
    }


def human_reference(motion: Any) -> dict[str, Any]:
    """Keypoints ``{name: [T, 3]}`` and pelvis rotations (robot pelvis axes) of a
    :class:`~emr.human.body.HumanMotion`.
    """
    out: dict[str, Any] = {
        "kp": {k: motion.positions[:, motion.index(j)] for k, j in HUMAN_KEYPOINTS[motion.human_model].items()},
        "pelvis_rot": motion.rotations[:, motion.index(HUMAN_PELVIS[motion.human_model])]
        @ HUMAN_TO_PELVIS[motion.human_model],
    }
    if (regions := HUMAN_REGIONS.get(motion.human_model)) is not None:
        out["region_step"] = {
            r: local_rotation_steps(motion.rotations, motion.parents, [motion.index(j) for j in js])
            for r, js in regions.items()
        }
    return out


def fidelity_metrics(
    human: Mapping[str, Any],
    robot_kp: Mapping[str, np.ndarray],
    robot_rot: np.ndarray,
    scale: float,
    fps: float,
    *,
    return_cache: bool = False,
) -> Any:
    """Pose fidelity of robot keypoints / pelvis rotations against ``human`` scaled by ``scale``."""
    h_kp, r_kp = add_centers(human["kp"]), add_centers(robot_kp)
    limb, ro, ee = (
        limb_direction_errors(h_kp, r_kp),
        root_orientation_errors(human["pelvis_rot"], robot_rot),
        end_effector_errors(h_kp, human["pelvis_rot"], r_kp, robot_rot, scale),
    )
    pooled, hc, rc = np.stack(list(limb.values())), h_kp["hip_center"][:, :2], r_kp["hip_center"][:, :2]
    traj, k = root_trajectory_error(hc, rc, scale), root_travel_scale(hc, rc)
    row = {
        "limb_err_mean_deg": float(np.mean([v.mean() for v in limb.values()])),
        **{
            f"limb_err_{g}_deg": float(np.mean([v.mean() for nm, v in limb.items() if nm == g or nm.endswith("_" + g)]))
            for g in LIMB_GROUPS
        },
        "limb_err_p99_deg": float(np.percentile(pooled, 99)),
        "limb_err_fast_deg": float(pooled[:, fast_motion_mask(h_kp, fps, 0.1)].mean()),
        "root_rot_err_deg": float(ro["rot"].mean()),
        "heading_err_deg": float(ro["heading"].mean()),
        "heading_offset_deg": ro["heading_offset_circmean"],
        "ee_err_m": float(np.mean([v.mean() for v in ee.values()])),
        "ee_hand_err_m": float(np.mean([ee["l_wrist"].mean(), ee["r_wrist"].mean()])),
        "ee_foot_err_m": float(np.mean([ee["l_ankle"].mean(), ee["r_ankle"].mean()])),
        "ee_err_p99_m": float(np.percentile(np.stack(list(ee.values())), 99)),
        "eval_scale": float(scale),
        "root_xy_err_mean_m": float(traj.mean()),
        "root_xy_err_final_m": float(traj[-1]),
        "root_travel_scale": k,
        "root_xy_shape_err_mean_m": float(root_trajectory_error(hc, rc, k).mean()) if np.isfinite(k) else float("nan"),
    }
    extra = {"limb_err_deg": {nm: float(v.mean()) for nm, v in limb.items()}}
    return (row, extra, limb, ro["rot"]) if return_cache else (row, extra)


def _contact_from_hs(
    height: np.ndarray,
    speed: np.ndarray,
    floor_pen_body: np.ndarray,
    self_pen: np.ndarray,
    self_pairs: Mapping[tuple[str, str], int],
    human_contact: np.ndarray,
) -> tuple[dict[str, float], dict[str, Any]]:
    pen, fl = penetration_stats(height, PEN_TOL), floating(height, human_contact, FLOAT_HEIGHT)
    sk_r, sk_j, sk_h = (
        skating(speed, height < ROBOT_CONTACT_HEIGHT),
        skating(speed, (height < ROBOT_CONTACT_HEIGHT) & human_contact),
        skating(speed, human_contact),
    )
    row = {
        "foot_pen_max_m": pen["max"],
        "foot_pen_mean_m": pen["mean_when_pen"],
        "foot_pen_frac": pen["frac"],
        "body_pen_max_m": float(floor_pen_body.max()),
        "body_pen_frac": float((floor_pen_body > PEN_TOL).mean()),
        **{f"foot_pen_frac_{round(t * 1e3)}mm": penetration_stats(height, t)["frac"] for t in PEN_TOL_EXTRA},
        **{f"body_pen_frac_{round(t * 1e3)}mm": float((floor_pen_body > t).mean()) for t in PEN_TOL_EXTRA},
        "skate_robot_mps": sk_r["mean"],
        "skate_robot_p95_mps": sk_r["p95"],
        "robot_contact_frac": sk_r["contact_frac"],
        "skate_joint_mps": sk_j["mean"],
        "skate_joint_p95_mps": sk_j["p95"],
        "skate_joint_contact_frac": sk_j["contact_frac"],
        "skate_human_mps": sk_h["mean"],
        "skate_human_p95_mps": sk_h["p95"],
        "float_mean_m": fl["mean"],
        "float_frac": fl["frac"],
        "self_coll_frac": float((self_pen > PEN_TOL).mean()),
        "self_pen_max_m": float(self_pen.max()),
    }
    return row, {
        "foot_height_p5_p50_m": [float(x) for x in np.percentile(height.min(axis=1), [5, 50])],
        "self_collision_pairs_top": [
            {"bodies": list(k), "frames": v} for k, v in sorted(self_pairs.items(), key=lambda kv: -kv[1])[:8]
        ],
    }


def contact_metrics(
    foot_points: np.ndarray,
    foot_radius: np.ndarray,
    floor_pen_body: np.ndarray,
    self_pen: np.ndarray,
    self_pairs: Mapping[tuple[str, str], int],
    human_contact: np.ndarray,
    fps: float,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Floor, sole and self-collision metrics of one geometry: sole points ``[T, 2, P, 3]`` with radii ``[2, P]``, the
    deepest floor penetration of the other links ``[T]``, the deepest filtered self-penetration ``[T]`` and its body
    pairs, against the human contact labels.
    """
    height, idx = foot_lowest(foot_points, foot_radius)
    return _contact_from_hs(
        height, sole_point_speed(foot_points, idx, fps), floor_pen_body, self_pen, self_pairs, human_contact
    )


def _mj_eval_tables(mj: Any) -> dict[str, Any]:
    if (tbl := _MODEL_TABLES.get(mj)) is not None:
        return tbl
    m, floor_set, eval_set, bench_set = mj.model, set(mj.floor_geoms), set(mj.eval_geoms), set(mj.collision_geoms)
    eval_nf, bench_nf = (
        {g for g in eval_set if int(m.geom_bodyid[g]) not in mj.foot_body_ids},
        {g for g in bench_set if g not in mj._bench_soles.geom_set},
    )
    gbody, nb, ng = [int(m.geom_bodyid[g]) for g in range(m.ngeom)], m.nbody, m.ngeom
    ecode, bcode = np.full((ng, ng), -2, dtype=np.int32), np.full((ng, ng), -2, dtype=np.int32)
    for g1 in range(ng):
        for g2 in range(ng):
            if g1 in floor_set or g2 in floor_set:
                oth = g2 if g1 in floor_set else g1
                ecode[g1, g2], bcode[g1, g2] = (-1 if oth in eval_nf else -2), (-1 if oth in bench_nf else -2)
            else:
                b1, b2 = (gbody[g1], gbody[g2]) if gbody[g1] <= gbody[g2] else (gbody[g2], gbody[g1])
                pid = b1 * nb + b2
                if (
                    g1 in eval_set
                    and g2 in eval_set
                    and (b1, b2) not in mj.excluded_body_pairs
                    and (b2, b1) not in mj.excluded_body_pairs
                ):
                    ecode[g1, g2] = pid
                if (
                    g1 in bench_set
                    and g2 in bench_set
                    and (b1, b2) not in mj.bench_excluded_body_pairs
                    and (b2, b1) not in mj.bench_excluded_body_pairs
                ):
                    bcode[g1, g2] = pid
    u_all, g_map = (
        np.unique(
            np.concatenate([sol.owner[s, sol.owner[s] >= 0] for sol in (mj._soles, mj._bench_soles) for s in range(2)])
        ),
        np.full(ng, -1, dtype=np.int64),
    )
    g_map[u_all] = np.arange(len(u_all))

    def build_sole(
        sol: Any,
    ) -> list[tuple[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], np.ndarray, np.ndarray]]:
        out_s = []
        for s in range(2):
            v = sol.owner[s] >= 0
            own_g, loc, rad = (
                sol.owner[s, v],
                np.ascontiguousarray(sol.local[s, v]),
                np.ascontiguousarray(sol.radius[s, v]),
            )
            slots = g_map[own_g]
            out_s.append(
                (
                    [
                        (
                            int(sl_i),
                            np.flatnonzero(slots == sl_i),
                            np.ascontiguousarray(loc[slots == sl_i].T),
                            rad[slots == sl_i],
                        )
                        for sl_i in np.unique(slots)
                    ],
                    slots,
                    loc,
                )
            )
        return out_s

    j_adr, kp_names = mj.qpos_adr, list(mj.kp_ids.keys())
    j_slice = (
        slice(int(j_adr[0]), int(j_adr[-1]) + 1)
        if (len(j_adr) and np.array_equal(j_adr, np.arange(j_adr[0], j_adr[0] + len(j_adr))))
        else j_adr
    )
    tbl = _MODEL_TABLES[mj] = {
        "ecode": ecode,
        "bcode": bcode,
        "nb": nb,
        "body_names": [m.body(b).name for b in range(nb)],
        "kp_names": kp_names,
        "kp_b": np.array([mj.kp_ids[k] for k in kp_names], dtype=np.int64),
        "off_specs": [(k, mj.kp_ids[k], off) for k, off in mj.kp_offsets.items()],
        "sole_e": build_sole(mj._soles),
        "sole_b": build_sole(mj._bench_soles),
        "u_all": u_all,
        "j_slice": j_slice,
        "zero_kp": mj.zero_pose_keypoints(),
    }
    return tbl


def _fast_mj_run_and_soles(
    mj: Any, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dof_pos: np.ndarray, fps: float
) -> dict[str, Any]:
    t, tbl, m, d, mujoco = len(dof_pos), _mj_eval_tables(mj), mj.model, mj.data, mj.mujoco
    u_all, nb, ecode, bcode, j_sl = tbl["u_all"], tbl["nb"], tbl["ecode"], tbl["bcode"], tbl["j_slice"]
    all_xpos, all_xmat, fg_pos, fg_mat = (
        np.empty((t, m.nbody, 3)),
        np.empty((t, m.nbody, 9)),
        np.empty((t, len(u_all), 3)),
        np.empty((t, len(u_all), 9)),
    )
    floor_pen, bench_floor, self_pen, bench_self, pc_e, pc_b = (
        np.zeros(t),
        np.zeros(t),
        np.zeros(t),
        np.zeros(t),
        np.zeros(nb * nb, dtype=np.int64),
        np.zeros(nb * nb, dtype=np.int64),
    )
    qpos, f_adr, xpos, xmat, gxpos, gxmat = d.qpos, mj.free_adr, d.xpos, d.xmat, d.geom_xpos, d.geom_xmat
    qpos[:] = m.qpos0
    mj_kin, mj_col = mujoco.mj_kinematics, mujoco.mj_collision
    u_contig = (
        slice(int(u_all[0]), int(u_all[-1]) + 1)
        if (len(u_all) and np.array_equal(u_all, np.arange(u_all[0], u_all[0] + len(u_all))))
        else u_all
    )

    for i in range(t):
        qpos[f_adr : f_adr + 3], qpos[f_adr + 3 : f_adr + 7], qpos[j_sl] = root_pos[i], root_quat_wxyz[i], dof_pos[i]
        mj_kin(m, d)
        all_xpos[i], all_xmat[i], fg_pos[i], fg_mat[i] = xpos, xmat, gxpos[u_contig], gxmat[u_contig]
        mj_col(m, d)
        if d.ncon == 0:
            continue
        con = d.contact
        dists = con.dist
        if not float(dists.min()) < 0.0:
            continue
        neg = dists < 0.0
        nd, gm = -dists[neg], con.geom[neg]
        ec, bc = ecode[gm[:, 0], gm[:, 1]], bcode[gm[:, 0], gm[:, 1]]
        if np.any(m_ef := ec == -1):
            floor_pen[i] = float(nd[m_ef].max())
        if np.any(m_bf := bc == -1):
            bench_floor[i] = float(nd[m_bf].max())
        if np.any(m_es := ec >= 0):
            self_pen[i] = float(nd[m_es].max())
            pc_e[np.unique(ec[m_es])] += 1
        if np.any(m_bs := bc >= 0):
            bench_self[i] = float(nd[m_bs].max())
            pc_b[np.unique(bc[m_bs])] += 1

    kp_dict = {name: all_xpos[:, int(bid)] for name, bid in zip(tbl["kp_names"], tbl["kp_b"], strict=True)}
    for name, bid, off in tbl["off_specs"]:
        kp_dict[name] = kp_dict[name] + all_xmat[:, bid].reshape(t, 3, 3) @ off

    def sole_hs(sinfo: Any) -> tuple[np.ndarray, np.ndarray]:
        heights, speeds = np.empty((t, 2)), np.zeros((t, 2))
        if t > 0:
            for s in range(2):
                groups, slots, loc = sinfo[s]
                if len(groups) == 1:
                    sl_i, _, loc_t, rad_g = groups[0]
                    z_all = (fg_pos[:, sl_i, 2:3] + fg_mat[:, sl_i, 6:9] @ loc_t) - rad_g[None, :]
                else:
                    z_all = np.empty((t, len(slots)))
                    for sl_i, cols, loc_t, rad_g in groups:
                        z_all[:, cols] = (fg_pos[:, sl_i, 2:3] + fg_mat[:, sl_i, 6:9] @ loc_t) - rad_g[None, :]
                heights[:, s] = z_all[np.arange(t), (idx := np.argmin(z_all, axis=1))]
                if t > 1:
                    ws, lw, tar = slots[idx[:-1]], loc[idx[:-1]], np.arange(t - 1)
                    p0 = fg_pos[tar, ws, :2] + np.einsum("tai,ti->ta", fg_mat[tar, ws, :6].reshape(-1, 2, 3), lw)
                    p1 = fg_pos[tar + 1, ws, :2] + np.einsum(
                        "tai,ti->ta", fg_mat[tar + 1, ws, :6].reshape(-1, 2, 3), lw
                    )
                    speeds[:-1, s] = np.linalg.norm(p1 - p0, axis=-1) * fps
                    speeds[-1, s] = speeds[-2, s]
        return heights, speeds

    bn = tbl["body_names"]
    (h_e, sp_e), (h_b, sp_b) = sole_hs(tbl["sole_e"]), sole_hs(tbl["sole_b"])
    p_e, p_b = ({(bn[int(p) // nb], bn[int(p) % nb]): int(pc[p]) for p in np.flatnonzero(pc)} for pc in (pc_e, pc_b))
    return {
        "keypoints": kp_dict,
        "pelvis_rot": all_xmat[:, mj.root_id].reshape(t, 3, 3),
        "zero_kp": tbl["zero_kp"],
        "h_eval": h_e,
        "sp_eval": sp_e,
        "floor_pen": floor_pen,
        "self_pen": self_pen,
        "self_pairs": p_e,
        "h_bench": h_b,
        "sp_bench": sp_b,
        "bench_floor": bench_floor,
        "bench_self": bench_self,
        "bench_self_pairs": p_b,
    }


def evaluate_trajectory(
    model: Any,
    human: Mapping[str, Any],
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    dof_pos: np.ndarray,
    fps: float,
    own_limits: np.ndarray | None = None,
    joint_names: Sequence[str] | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    """All metrics of one robot trajectory against its human reference (the benchmark's ``evaluate_one`` without the
    timing columns).
    """
    names, h_kp = list(joint_names or model.joint_names), add_centers(human["kp"])
    human_cached, human_contact = (
        {**human, "kp": h_kp},
        human_foot_contacts(
            np.stack([h_kp["l_ankle"], h_kp["r_ankle"]], axis=1),
            np.stack([h_kp["l_toe"], h_kp["r_toe"]], axis=1),
            fps,
            **HUMAN_CONTACT,
        ),
    )
    if hasattr(model, "model") and hasattr(model, "_soles") and hasattr(model, "_bench_soles"):
        f = _fast_mj_run_and_soles(model, root_pos, root_quat_wxyz, dof_pos, fps)
        rkp, pelvis_rot, zero_kp = add_centers(f["keypoints"]), f["pelvis_rot"], f["zero_kp"]
        row_g, extra_g = _contact_from_hs(
            f["h_eval"], f["sp_eval"], f["floor_pen"], f["self_pen"], f["self_pairs"], human_contact
        )
        bench_pair = _contact_from_hs(
            f["h_bench"], f["sp_bench"], f["bench_floor"], f["bench_self"], f["bench_self_pairs"], human_contact
        )
        foot_depth, floor_pen_body, self_pen = np.maximum(0.0, -f["h_eval"]).max(axis=1), f["floor_pen"], f["self_pen"]
    else:
        tr = model.run(root_pos, root_quat_wxyz, dof_pos)
        rkp, pelvis_rot, zero_kp = add_centers(tr.keypoints), tr.pelvis_rot, model.zero_pose_keypoints()
        row_g, extra_g = contact_metrics(
            tr.foot_points, tr.foot_radius, tr.floor_pen_body, tr.self_pen, tr.self_pairs, human_contact, fps
        )
        bench_pair = (
            None
            if tr.bench_foot_points is None
            else contact_metrics(
                tr.bench_foot_points,
                tr.bench_foot_radius,
                tr.bench_floor_pen_body,
                tr.bench_self_pen,
                tr.bench_self_pairs,
                human_contact,
                fps,
            )
        )
        foot_depth, floor_pen_body, self_pen = (
            np.maximum(0.0, -foot_lowest(tr.foot_points, tr.foot_radius)[0]).max(axis=1),
            np.asarray(tr.floor_pen_body),
            np.asarray(tr.self_pen),
        )

    scale, h_len, r_len = human_to_robot_scale(h_kp, zero_kp, TRUNK_PERCENTILE)
    row, extra, limb_d, p_geo = fidelity_metrics(human_cached, rkp, pelvis_rot, scale, fps, return_cache=True)
    extra.update(
        {
            "human_lengths_m": h_len,
            "robot_lengths_m": r_len,
            "human_contact_frac": human_contact.mean(axis=0).tolist(),
            **extra_g,
        }
    )
    row.update(row_g)
    if bench_pair is not None:
        row.update({BENCH_PREFIX + k: v for k, v in bench_pair[0].items()})
        extra.update({BENCH_PREFIX + k: v for k, v in bench_pair[1].items()})

    q = np.asarray(dof_pos, dtype=np.float64)
    step_abs = np.abs(np.diff(q, axis=0)) if len(q) > 1 else np.zeros((0,) + q.shape[1:])
    row.update(
        literature_metrics(
            human_cached,
            rkp,
            pelvis_rot,
            scale,
            np.maximum(foot_depth, floor_pen_body),
            self_pen,
            q,
            np.asarray(model.limits),
            np.asarray(model.vel_limits),
            fps,
            names,
            limb_dict=limb_d,
            pelvis_geo_deg=p_geo,
            step_abs=step_abs,
        )
    )
    jl = joint_limit_violation(q, model.limits, LIMIT_TOL)
    row["jl_frac"], row["jl_max_exceed_deg"], extra["jl_worst_joint"] = (
        jl["frac"],
        math.degrees(jl["max"]),
        (names[jl["worst_joint"]] if jl["max"] > LIMIT_TOL else None),
    )
    if own_limits is not None:
        own = joint_limit_violation(q, np.asarray(own_limits), LIMIT_TOL)
        row["jl_own_frac"], row["jl_own_max_exceed_deg"] = own["frac"], math.degrees(own["max"])

    sm, vl, ev = (
        smoothness(q, root_pos, pelvis_rot, fps),
        velocity_limit_violation(q, model.vel_limits, fps),
        joint_step_events(q, fps, math.radians(STEP_EVENT_DEG), STEP_EVENT_MERGE_GAP),
    )
    h_jerk = cartesian_jerk_rms({e: h_kp[e] * scale for e in END_EFFECTORS}, fps)
    row.update(
        {
            "jvel_rms": sm["jvel"],
            "jacc_rms": sm["jacc"],
            "jjerk_rms": sm["jjerk"],
            "root_lin_jerk_rms": sm["root_lin_jerk"],
            "root_ang_jerk_rms": sm["root_ang_jerk"],
            "vel_limit_frac": vl["frac"],
            "vel_limit_max_ratio": vl["max_ratio"],
            "jjerk_p999": jerk_percentile(q, fps, 99.9),
            "max_step_deg": math.degrees(float(step_abs.max()) if step_abs.size else 0.0),
            "step_events_per_min": ev["events_per_min"],
            "step_events": ev["events"],
            "step_frames": ev["frames"],
            "ee_jerk_ratio": cartesian_jerk_rms({e: rkp[e] for e in END_EFFECTORS}, fps) / h_jerk
            if h_jerk > 0
            else float("nan"),
        }
    )
    extra.update(
        {
            "max_step": {
                "frame": ev["worst_frame"],
                "deg": math.degrees(ev["worst_step"]),
                "joint": names[ev["worst_joint"]] if ev["worst_joint"] is not None else None,
            },
            "step_event_frames": ev["event_frames"],
        }
    )
    return row, extra


def summarize(
    rows: Sequence[Mapping[str, Any]], keys: Sequence[str] = SUMMARY_KEYS, weight: str = "clips"
) -> dict[str, float]:
    """Pool per-clip rows: means over clips (``weight = "clips"``, the benchmark's convention) or frame-weighted
    (``"frames"``, needs ``n_frames``); worst depths / steps are maxima, event counts sums.
    """
    out: dict[str, float] = {}
    for k in keys:
        ok = np.isfinite(vals := np.array([r.get(k, np.nan) for r in rows], dtype=float))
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
    if key.removeprefix(BENCH_PREFIX) in (
        "foot_pen_max_m",
        "body_pen_max_m",
        "self_pen_max_m",
        "lit_mpjpe_m",
        "lit_g_mpjpe_m",
    ):
        return f"{1000 * v:.1f} mm"
    return (
        f"{100 * v:.2f} cm"
        if key.endswith("_m")
        else (
            f"{100 * v:.1f} cm/s"
            if key.endswith("_mps")
            else (
                f"{v:.2f}"
                if key.endswith("_deg")
                else (
                    f"{int(v)}"
                    if key in SUM_KEYS
                    else (f"{v:.3f}" if (key.endswith("_scale") or key.endswith("_ratio")) else f"{v:.4g}")
                )
            )
        )
    )


__all__ = [
    "BENCH_PREFIX",
    "END_EFFECTORS",
    "FLOAT_HEIGHT",
    "HUMAN_CONTACT",
    "HUMAN_KEYPOINTS",
    "HUMAN_REGIONS",
    "JUMP_SOURCE_SLOW",
    "LIMBS",
    "LIMB_GROUPS",
    "LIMIT_TOL",
    "LITERATURE_KEYS",
    "LIT_FEASIBLE",
    "LIT_FIDELITY_POS",
    "LIT_FIDELITY_ROT_DEG",
    "LIT_JUMP",
    "LIT_LIMIT_MARGIN",
    "LIT_PEN",
    "MPJPE_KEYPOINTS",
    "PEN_TOL",
    "PEN_TOL_EXTRA",
    "ROBOT_CONTACT_HEIGHT",
    "SMPLX_TO_PELVIS",
    "STEP_EVENT_DEG",
    "STEP_EVENT_MERGE_GAP",
    "SUMMARY_KEYS",
    "TRUNK_PERCENTILE",
    "VEL_LIMIT_TOL",
    "add_centers",
    "angular_velocity",
    "cartesian_jerk_rms",
    "chain_lengths",
    "contact_metrics",
    "depth_over",
    "direction_angle_deg",
    "end_effector_errors",
    "evaluate_trajectory",
    "fast_motion_mask",
    "feasible_frames",
    "fidelity_metrics",
    "finite_diff",
    "floating",
    "fmt",
    "foot_lowest",
    "heading",
    "human_foot_contacts",
    "human_reference",
    "human_to_robot_scale",
    "jerk_percentile",
    "joint_jump_frames",
    "joint_limit_violation",
    "joint_position_errors",
    "joint_region",
    "joint_step_events",
    "literature_metrics",
    "local_rotation_steps",
    "max_joint_step",
    "near_limit_frames",
    "paired_headings",
    "penetration_stats",
    "rms",
    "root_orientation_errors",
    "root_trajectory_error",
    "root_travel_scale",
    "rotation_angle_deg",
    "skating",
    "smoothness",
    "sole_point_speed",
    "summarize",
    "unexplained_jump_frames",
    "velocity_limit_violation",
    "wrap_angle",
    "yaw_matrix",
]
