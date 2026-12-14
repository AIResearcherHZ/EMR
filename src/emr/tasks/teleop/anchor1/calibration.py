"""Anchor 1 skeletal calibration (L1/L2/L3 unknown-skeleton + exact v6 parity) and pointwise mappers.

Supports three calibration regimes (all saving to the same version-in-content scaler JSON):

- **L1 (14-joint rigid skeleton with rotations)**: exact Anchor 1 v6 calibration from rest pose,
  :class:`HumanMotion`, or arbitrary non-T-pose :class:`FullBodyFrame` streams
  (``median_t(R_parent^T (p_child - p_parent))``) with automatic preset/custom ``joint_map``
  resolution, world up-axis normalization (Y-up -> Z-up), right-handedness verification, and
  optional strap/tracker mounting orientation offset recovery.
- **L2 (14-joint 3D positions only, no rotations)**: recovers bone lengths from pairwise medians
  ``median_t(||p_child - p_parent||)`` and standing pelvis height from stance frames, then builds a
  standard v6 scaler config.
- **L3 (5-point sparse VR-only: Hips + 2 Wrists + 2 Feet)**: estimates standing pelvis/leg scale
  and elbow-bend-aware outer-envelope arm reach (:class:`Anchor1VR5Calibrator`), enforces an
  automatic arm-extension observability gate, calibrates optional tracker mounting offsets from a
  brief natural pose (N-pose / T-pose / forward-reach), and builds :class:`Anchor1VR5Mapper` with
  soft Unitree G1 arm-reach workspace clamping.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.optimize import least_squares

from emr.geometry.so3 import matrix_to_quat, quat_conj, quat_mul, quat_norm, quat_to_matrix
from emr.human.smplx import SMPLX_TO_WORLD
from emr.tasks.teleop.anchor1.archive import Anchor1HPrimeTrajectory
from emr.tasks.teleop.anchor1.common import (
    _ALIGNED_PELVIS_RELATIVE_SEGMENT_MODES,
    _ARM_IDX,
    _FA_IDX,
    _FIXED_ANCHOR_JOINTS,
    _FOOT_IDX,
    _H_PRIME_INDEX,
    _H_PRIME_PARENT_CLAMPED,
    _H_PRIME_PARENT_INDICES,
    _HAND_IDX,
    _LEG_IDX,
    _PELVIS_RELATIVE_LEG_JOINTS,
    _PELVIS_RELATIVE_SEGMENT_MODES,
    _REST_CANONICAL_QUAT_WXYZ,
    _SEGMENT_MODES,
    _SHIN_IDX,
    ANCHOR1_FPS,
    ANCHOR1_H_PRIME_LINKS,
    ANCHOR1_H_PRIME_PARENTS,
    ANCHOR1_MODEL_HEIGHT_M,
    ANCHOR1_V6_SCALE_MODE,
    ANCHOR1_VR5_INDICES,
    ANCHOR1_VR5_LINKS,
    _g1_tpose_pos,
    _g1_tpose_quat_wxyz,
    _make_sequence_quat_continuous,
    _quat_from_to_wxyz,
    _resolve_joint_table,
    quat_rotate_wxyz,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    resample_pose_sequence,
)
from emr.tasks.teleop.types import Anchor5Frame, FullBodyFrame, normalize_quat_wxyz

if TYPE_CHECKING:
    from emr.human.body import HumanMotion

ReferencePoseKind = Literal["t_pose", "n_pose", "forward_reach", "forward_reach_palms_down"]

# Exact Unitree G1 reference dimensions derived from ANCHOR1_G1_TPOSE.
_G1_PELVIS_POS = _g1_tpose_pos("Hips")
_G1_PELVIS_H: float = float(_G1_PELVIS_POS[2])  # 0.793 m
_G1_ANKLE_Z: float = float(min(_g1_tpose_pos("LeftFoot")[2], _g1_tpose_pos("RightFoot")[2]))  # 0.0361 m
_G1_UARM: float = float(np.linalg.norm(_g1_tpose_pos("LeftForeArm") - _g1_tpose_pos("LeftArm")))
_G1_FARM: float = float(np.linalg.norm(_g1_tpose_pos("LeftHand") - _g1_tpose_pos("LeftForeArm")))
_G1_ARM_TOTAL: float = _G1_UARM + _G1_FARM  # ~0.464 m
_G1_THIGH: float = float(np.linalg.norm(_g1_tpose_pos("LeftShin") - _g1_tpose_pos("LeftLeg")))
_G1_SHIN: float = float(np.linalg.norm(_g1_tpose_pos("LeftFoot") - _g1_tpose_pos("LeftShin")))
_G1_LEG_TOTAL: float = _G1_THIGH + _G1_SHIN  # ~0.680 m
_G1_SH_LOCAL_L: np.ndarray = _g1_tpose_pos("LeftArm") - _G1_PELVIS_POS
_G1_SH_LOCAL_R: np.ndarray = _g1_tpose_pos("RightArm") - _G1_PELVIS_POS

_SQRT_HALF = math.sqrt(0.5)

# Exact canonical G1 VR-5 world quaternions (wxyz) verified via MuJoCo FK on brainco_matched.xml.
ANCHOR1_G1_REFERENCE_QUATS_WXYZ: dict[ReferencePoseKind, dict[str, np.ndarray]] = {
    "t_pose": {name: _g1_tpose_quat_wxyz(name) for name in ANCHOR1_VR5_LINKS},
    "n_pose": {
        "Hips": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "LeftHand": np.array([_SQRT_HALF, 0.0, _SQRT_HALF, 0.0], dtype=np.float64),
        "RightHand": np.array([_SQRT_HALF, 0.0, _SQRT_HALF, 0.0], dtype=np.float64),
        "LeftFoot": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "RightFoot": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    },
    "forward_reach": {
        name: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) for name in ANCHOR1_VR5_LINKS
    },
    "forward_reach_palms_down": {
        "Hips": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "LeftHand": np.array([_SQRT_HALF, _SQRT_HALF, 0.0, 0.0], dtype=np.float64),
        "RightHand": np.array([_SQRT_HALF, -_SQRT_HALF, 0.0, 0.0], dtype=np.float64),
        "LeftFoot": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "RightFoot": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    },
}


# --------------------------------------------------------------------------- world-axis & strap alignment


def validate_right_handed_rotations(rotations: np.ndarray, *, label: str = "input") -> None:
    """Verify that 3x3 rotation matrices are orthonormal and right-handed (``det(R) > 0``).

    Rejects left-handed coordinate systems (such as unconverted Unity or Unreal Engine transforms)
    early with an explicit diagnostic message.
    """
    mats = np.asarray(rotations, dtype=np.float64)
    if mats.ndim < 2 or mats.shape[-2:] != (3, 3):
        raise ValueError(f"{label} rotations must have shape (..., 3, 3), got {mats.shape}")
    if not np.isfinite(mats).all():
        raise ValueError(f"{label} rotations contain NaN or Inf")
    dets = np.linalg.det(mats)
    min_det = float(np.min(dets))
    if min_det < 0.0:
        raise ValueError(
            f"{label} rotations are left-handed (min det={min_det:.4f} < 0). "
            "Convert from left-handed coordinates (e.g. flip mirror axis) before calibration."
        )
    ortho_err = float(np.max(np.abs(np.einsum("...ji,...jk->...ik", mats, mats) - np.eye(3))))
    if ortho_err > 5e-2 or min_det < 0.5:
        raise ValueError(
            f"{label} rotations are not valid SO(3) matrices (min det={min_det:.4f}, max ortho_err={ortho_err:.4f})"
        )


def detect_world_up_transform(
    vertical_vectors: np.ndarray,
    *,
    left_minus_right_vectors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Detect the source world up-axis and build a right-handed rotation into Z-up world space.

    Parameters
    ----------
    vertical_vectors:
        ``(N, 3)`` vectors pointing upward on the standing operator (e.g. ``hips - min_foot`` or
        ``chest - hips``).
    left_minus_right_vectors:
        Optional ``(N, 3)`` lateral vectors (e.g. ``left_foot - right_foot`` or ``left_shoulder - right_shoulder``)
        used to align the horizontal basis cleanly when converting from Y-up or inverted axes.

    Returns
    -------
    rot_world_to_zup : (3, 3) float64 right-handed rotation matrix
    quat_world_to_zup_wxyz : (4,) float64 unit quaternion (wxyz)
    source_up_axis : str in ``{"+z", "-z", "+y", "-y", "+x", "-x"}``
    """
    vecs = np.asarray(vertical_vectors, dtype=np.float64).reshape(-1, 3)
    norms = np.linalg.norm(vecs, axis=-1)
    valid = norms > 1e-3
    if not np.any(valid):
        return np.eye(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), "+z"
    med_up = np.median(vecs[valid] / norms[valid, None], axis=0)
    up_norm = float(np.linalg.norm(med_up))
    if up_norm < 1e-6:
        return np.eye(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), "+z"
    med_up /= up_norm

    axis_idx = int(np.argmax(np.abs(med_up)))
    sign = 1.0 if med_up[axis_idx] >= 0.0 else -1.0
    axis_names = ("x", "y", "z")
    source_up = f"{'+' if sign > 0 else '-'}{axis_names[axis_idx]}"

    if source_up == "+z":
        return np.eye(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), "+z"

    # Canonical right-handed axis-swap rotations mapping source_up -> +Z.
    canonical_rotations: dict[str, np.ndarray] = {
        # Standard OpenXR / Unity / Mixamo / Maya Y-up (+Y up, -Z or +Z forward) -> Z-up (+Z up, +X fwd, +Y left)
        "+y": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        "-y": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64),
        "-z": np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64),
        "+x": np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),
        "-x": np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),
    }
    rot_mat = canonical_rotations[source_up].copy()

    # If lateral left-right evidence is given, snap yaw by a multiple of 90 deg so left aligns near +Y.
    if left_minus_right_vectors is not None:
        lat = np.asarray(left_minus_right_vectors, dtype=np.float64).reshape(-1, 3)
        lat_norms = np.linalg.norm(lat, axis=-1)
        if np.any(lat_norms > 1e-3):
            med_lat = np.median(lat[lat_norms > 1e-3] / lat_norms[lat_norms > 1e-3, None], axis=0)
            lat_zup = rot_mat @ med_lat
            yaw_candidates = (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi)
            best_yaw = 0.0
            best_score = -2.0
            for yaw in yaw_candidates:
                cy, sy = math.cos(yaw), math.sin(yaw)
                rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                score = float((rz @ lat_zup)[1])
                if score > best_score:
                    best_score = score
                    best_yaw = yaw
            if abs(best_yaw) > 1e-6:
                cy, sy = math.cos(best_yaw), math.sin(best_yaw)
                rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                rot_mat = rz @ rot_mat

    q_wxyz = normalize_quat_wxyz(np.asarray(matrix_to_quat(rot_mat), dtype=np.float64))
    return rot_mat, q_wxyz, source_up


def _mean_quaternion_wxyz(quats_wxyz: np.ndarray) -> np.ndarray:
    """Hemisphere-aligned Markley mean quaternion over ``(N, 4)`` wxyz unit quaternions."""
    arr = normalize_quat_wxyz(np.asarray(quats_wxyz, dtype=np.float64).reshape(-1, 4))
    if len(arr) == 1:
        return arr[0]
    ref = arr[0]
    dots = np.sum(arr * ref[None, :], axis=-1, keepdims=True)
    aligned = np.where(dots < 0.0, -arr, arr)
    mat = aligned.T @ aligned
    eigvals, eigvecs = np.linalg.eigh(mat)
    best = eigvecs[:, int(np.argmax(eigvals))]
    if float(np.dot(best, ref)) < 0.0:
        best = -best
    return normalize_quat_wxyz(best)


def _heading_yaw_from_quat_wxyz(quat_wxyz: np.ndarray) -> float:
    x_dir = quat_rotate_wxyz(normalize_quat_wxyz(quat_wxyz), np.array([1.0, 0.0, 0.0], dtype=np.float64))
    return math.atan2(float(x_dir[1]), float(x_dir[0]))


def _yaw_quat_wxyz(yaw_rad: float) -> np.ndarray:
    half = 0.5 * float(yaw_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def calibrate_anchor1_mount_offsets(
    vr5_quats_wxyz: np.ndarray,
    *,
    vr5_pos: np.ndarray | None = None,
    reference_pose: ReferencePoseKind = "forward_reach_palms_down",
    heading_yaw_rad: float | None = None,
) -> np.ndarray:
    """Compute strap/tracker mounting rotation offsets ``q_offset = q_measured^-1 * q_g1_ref`` (wxyz).

    Given ``(N, 5, 4)`` measured Z-up world quaternions while the operator holds a brief (~1 s)
    natural reference pose (``"n_pose"``, ``"t_pose"``, ``"forward_reach"``, or
    ``"forward_reach_palms_down"``), removes the operator's world heading yaw and solves the exact
    per-tracker mounting quaternion ``q_offset`` such that ``q_measured * q_offset == q_g1_ref``.
    When ``vr5_pos`` is supplied, the operator's heading yaw is inferred from the strap-invariant
    lateral vector ``(LeftFoot - RightFoot)`` / ``(LeftHand - RightHand)`` so even an arbitrary
    mounting angle on the Hips tracker cancels to ``0.000 deg``.
    """
    if reference_pose not in ANCHOR1_G1_REFERENCE_QUATS_WXYZ:
        raise ValueError(
            f"Unsupported reference_pose {reference_pose!r}; expected one of {sorted(ANCHOR1_G1_REFERENCE_QUATS_WXYZ)}"
        )
    quats = np.asarray(vr5_quats_wxyz, dtype=np.float64)
    if quats.ndim == 2:
        quats = quats[None, :, :]
    if quats.ndim != 3 or quats.shape[1:] != (5, 4):
        raise ValueError(f"Expected (N, 5, 4) or (5, 4) wxyz quaternions, got {quats.shape}")

    mean_q = np.stack([_mean_quaternion_wxyz(quats[:, i, :]) for i in range(5)], axis=0)
    if heading_yaw_rad is not None:
        yaw = float(heading_yaw_rad)
    elif vr5_pos is not None:
        pts = np.asarray(vr5_pos, dtype=np.float64)
        if pts.ndim == 2:
            pts = pts[None, :, :]
        lat_feet = np.median(pts[:, 3, :2] - pts[:, 4, :2], axis=0)
        lat_hands = np.median(pts[:, 1, :2] - pts[:, 2, :2], axis=0)
        lat = lat_hands if float(np.linalg.norm(lat_hands)) > float(np.linalg.norm(lat_feet)) else lat_feet
        # In Z-up right-handed coordinates: forward (+X) rotated +90 deg around +Z is left (+Y),
        # so left = (-sin(yaw), cos(yaw)) => yaw = atan2(-lat_x, lat_y).
        yaw = (
            math.atan2(-float(lat[0]), float(lat[1]))
            if float(np.linalg.norm(lat)) > 0.05
            else _heading_yaw_from_quat_wxyz(mean_q[0])
        )
    else:
        yaw = _heading_yaw_from_quat_wxyz(mean_q[0])
    q_yaw_inv = _yaw_quat_wxyz(-yaw)

    ref_table = ANCHOR1_G1_REFERENCE_QUATS_WXYZ[reference_pose]
    offsets = np.empty((5, 4), dtype=np.float64)
    for idx, name in enumerate(ANCHOR1_VR5_LINKS):
        q_local_measured = normalize_quat_wxyz(quat_mul(q_yaw_inv, mean_q[idx]))
        q_target = ref_table[name]
        offsets[idx] = normalize_quat_wxyz(quat_mul(quat_conj(q_local_measured), q_target))
    return offsets


# --------------------------------------------------------------------------- exact v6 calibration (L1 & L2)


def calibrate_anchor1_from_rest_pose(
    human_position: Mapping[str, np.ndarray],
    human_quaternion_wxyz: Mapping[str, np.ndarray],
    *,
    rest_root_quaternion_wxyz: np.ndarray | None = None,
    fixed_anchor_arms: bool = True,
    skipped_source_chain: Mapping[str, Sequence[str]] | None = None,
    root_ground_offset_m: float = 0.0,
    root_ground_joint_names: Sequence[str] = ("LeftFoot", "RightFoot"),
    source_skeleton_metadata: Mapping[str, Any] | None = None,
    source_label: str = "EMR",
    world_align_quat_wxyz: np.ndarray | None = None,
    joint_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build an Anchor 1 v6 scaler config dict from a canonical z-up facing-+x rest pose.

    Reproduces ``ArchonRobotics/anchor``'s ``_generate_v6_scaler_from_soma_rest``:
    - Pelvis root scale from G1 pelvis T-pose height divided by operator pelvis-to-ground height.
    - Pelvis-relative leg scaling for ``Left/Right{Leg,Shin,Foot}``.
    - Fixed parent-local chest->shoulder anchors when ``fixed_anchor_arms=True`` (matching SOMA/SMPL-X
      collar/clavicle chains skipped between ``Chest`` and ``LeftArm`` / ``RightArm``), and
      parent-relative ``align_scale`` transforms for forearms, hands, chest, and fallback segments.
    - Rotational link offsets ``rest_root^-1 * g1_tpose_quat`` and pointwise residual-calibrated
      positional link offsets via :class:`Anchor1SparseMapper`.
    """
    missing = [
        name
        for name in ANCHOR1_H_PRIME_LINKS
        if name not in human_position or name not in human_quaternion_wxyz
    ]
    if missing:
        raise ValueError(f"{source_label} rest pose is missing H-prime links: {missing}")

    pos_map = {name: np.asarray(human_position[name], dtype=np.float64) for name in ANCHOR1_H_PRIME_LINKS}
    quat_map = {
        name: normalize_quat_wxyz(np.asarray(human_quaternion_wxyz[name], dtype=np.float64))
        for name in ANCHOR1_H_PRIME_LINKS
    }
    for name, vec in pos_map.items():
        if vec.shape != (3,) or not np.isfinite(vec).all():
            raise ValueError(f"{source_label} rest pose has invalid position for {name!r}")

    rest_root_q = (
        quat_map["Hips"]
        if rest_root_quaternion_wxyz is None
        else normalize_quat_wxyz(np.asarray(rest_root_quaternion_wxyz, dtype=np.float64))
    )
    rest_root_inv = quat_conj(rest_root_q)

    if not root_ground_joint_names or any(name not in human_position for name in root_ground_joint_names):
        raise ValueError(f"{source_label} rest pose is missing ground-reference joints {root_ground_joint_names}")
    ground_z_values = [float(np.asarray(human_position[name], dtype=np.float64)[2]) for name in root_ground_joint_names]
    if not np.isfinite(ground_z_values).all():
        raise ValueError(f"{source_label} ground-reference heights must be finite")
    if not math.isfinite(root_ground_offset_m) or root_ground_offset_m < 0.0:
        raise ValueError("root_ground_offset_m must be finite and non-negative")

    root_pos = pos_map["Hips"]
    user_root_height = float(root_pos[2]) - min(ground_z_values) + float(root_ground_offset_m)
    if user_root_height <= 1e-4:
        raise ValueError(f"Invalid {source_label} rest-pose root height: {user_root_height:.6f} m")
    root_scale = float(_g1_tpose_pos("Hips")[2] / user_root_height)

    default_skipped: dict[str, tuple[str, ...]] = (
        {"LeftArm": ("LeftShoulder",), "RightArm": ("RightShoulder",)} if fixed_anchor_arms else {}
    )
    skipped_map = {k: tuple(v) for k, v in (skipped_source_chain or default_skipped).items()}

    joint_scales: dict[str, float] = dict.fromkeys(ANCHOR1_H_PRIME_LINKS, 1.0)
    joint_scales["Hips"] = root_scale
    segment_transforms: dict[str, dict[str, Any]] = {}

    for name in ANCHOR1_H_PRIME_LINKS:
        parent = ANCHOR1_H_PRIME_PARENTS[name]
        if not parent:
            continue
        skipped = list(skipped_map.get(name, ()))
        if name in _FIXED_ANCHOR_JOINTS and skipped:
            g1_delta = _g1_tpose_pos(name) - _g1_tpose_pos(parent)
            anchor = quat_rotate_wxyz(quat_conj(quat_map[parent]), g1_delta)
            joint_scales[name] = 0.85
            segment_transforms[name] = {
                "parent": parent,
                "mode": "fixed_anchor",
                "anchor_offset": anchor.tolist(),
                "anchor_source": "g1_tpose_parent_local",
                "skipped_source_chain": skipped,
                "fit_residual_m": 0.0,
            }
            continue

        human_delta_world = pos_map[name] - pos_map[parent]
        g1_delta_world = _g1_tpose_pos(name) - _g1_tpose_pos(parent)
        parent_inv = quat_conj(quat_map[parent])
        human_delta_local = quat_rotate_wxyz(parent_inv, human_delta_world)
        g1_delta_local = quat_rotate_wxyz(parent_inv, g1_delta_world)
        human_length = float(np.linalg.norm(human_delta_local))
        g1_length = float(np.linalg.norm(g1_delta_local))
        if human_length <= 1e-4 or g1_length <= 1e-4:
            raise ValueError(
                f"Cannot calibrate zero-length v6 segment {parent}->{name}: "
                f"human={human_length:.6f} m, g1={g1_length:.6f} m"
            )
        scale = g1_length / human_length
        align_wxyz = _quat_from_to_wxyz(human_delta_local, g1_delta_local)
        fitted = quat_rotate_wxyz(align_wxyz, human_delta_local * scale)
        joint_scales[name] = float(scale)
        segment_transforms[name] = {
            "parent": parent,
            "mode": "align_scale",
            "scale": float(scale),
            "align_quat": quat_wxyz_to_xyzw(align_wxyz).tolist(),
            "fit_residual_m": float(np.linalg.norm(fitted - g1_delta_local)),
        }

    pelvis_scales: dict[str, float] = {}
    for name in sorted(_PELVIS_RELATIVE_LEG_JOINTS):
        human_delta = pos_map[name] - root_pos
        g1_delta = _g1_tpose_pos(name) - _g1_tpose_pos("Hips")
        human_length = float(np.linalg.norm(human_delta))
        if human_length <= 1e-4:
            raise ValueError(f"Cannot calibrate pelvis-relative scale for {name}")
        pelvis_scales[name] = float(np.linalg.norm(g1_delta) / human_length)

    zero_offsets: dict[str, list[list[float]]] = {}
    for name in ANCHOR1_H_PRIME_LINKS:
        offset_q_wxyz = normalize_quat_wxyz(quat_mul(rest_root_inv, _g1_tpose_quat_wxyz(name)))
        zero_offsets[name] = [[0.0, 0.0, 0.0], quat_wxyz_to_xyzw(offset_q_wxyz).tolist()]

    base_config: dict[str, Any] = {
        "config_version": "v6",
        "config_variant": ANCHOR1_V6_SCALE_MODE,
        "retarget_version": "v6",
        "scale_mode": ANCHOR1_V6_SCALE_MODE,
        "robot_type": "unitree_g1",
        "human_root_name": "Hips",
        "human_height_assumption": ANCHOR1_MODEL_HEIGHT_M,
        "joint_scales": joint_scales,
        "joint_parents": dict(ANCHOR1_H_PRIME_PARENTS),
        "joint_offsets": zero_offsets,
        "root_scale": root_scale,
        "joint_segment_transforms": segment_transforms,
        "pelvis_relative_scale_joints": sorted(_PELVIS_RELATIVE_LEG_JOINTS),
        "pelvis_relative_joint_scales": pelvis_scales,
    }

    mapper = Anchor1SparseMapper(base_config)
    pos_14 = np.stack([pos_map[name] for name in ANCHOR1_H_PRIME_LINKS], axis=0)
    quat_14 = np.stack([quat_map[name] for name in ANCHOR1_H_PRIME_LINKS], axis=0)
    base_pos, base_quat_wxyz = mapper.map_soma_arrays(pos_14, quat_14)

    robot_to_human_root = base_pos[0].astype(np.float64) - _g1_tpose_pos("Hips")
    calibrated_offsets: dict[str, list[list[float]]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    for idx, name in enumerate(ANCHOR1_H_PRIME_LINKS):
        desired = _g1_tpose_pos(name) + robot_to_human_root
        desired_world_offset = desired - base_pos[idx].astype(np.float64)
        local_offset = quat_rotate_wxyz(quat_conj(base_quat_wxyz[idx].astype(np.float64)), desired_world_offset)
        offset_norm = float(np.linalg.norm(local_offset))
        status = (
            "calibrated"
            if offset_norm <= 0.05
            else ("large_offset_calibrated" if offset_norm <= 0.08 else "very_large_offset_calibrated")
        )
        calibrated_offsets[name] = [local_offset.tolist(), zero_offsets[name][1]]
        diagnostics[name] = {
            "base_residual_m": float(np.linalg.norm(desired_world_offset)),
            "written_offset_norm_m": offset_norm,
            "status": status,
        }

    config = dict(base_config)
    config["joint_offsets"] = calibrated_offsets
    config["offset_t_diagnostics"] = diagnostics
    config["source_skeleton"] = dict(source_skeleton_metadata or {"schema": f"emr_{source_label.lower()}_v1"})
    if world_align_quat_wxyz is not None:
        q_align = normalize_quat_wxyz(np.asarray(world_align_quat_wxyz, dtype=np.float64))
        if abs(abs(float(q_align[0])) - 1.0) > 1e-6:
            config["world_align_quat_wxyz"] = q_align.tolist()
    if joint_map is not None:
        config["joint_map"] = dict(joint_map)
    return config


def calibrate_anchor1_from_motion(
    motion: HumanMotion,
    *,
    fixed_anchor_arms: bool = True,
    root_ground_offset_m: float = 0.0,
    joint_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Generate an Anchor 1 v6 scaler config directly from an EMR SOMA or SMPL-X :class:`HumanMotion`."""
    table = _resolve_joint_table(motion.joint_names, motion.human_model, joint_map=joint_map)
    missing = [name for name in ANCHOR1_H_PRIME_LINKS if name not in table]
    if missing:
        raise ValueError(f"HumanMotion ({motion.human_model}) is missing H-prime links: {missing}")

    rest_canon = np.asarray(motion.rest_positions, dtype=np.float64)
    rest_world = rest_canon @ SMPLX_TO_WORLD.T
    rest_world = rest_world - np.array([0.0, 0.0, float(motion.rest_ground)], dtype=np.float64)
    q_rest = _REST_CANONICAL_QUAT_WXYZ.copy()

    human_pos: dict[str, np.ndarray] = {}
    human_quat: dict[str, np.ndarray] = {}
    for soma_name in ANCHOR1_H_PRIME_LINKS:
        j_idx = motion.index(table[soma_name])
        human_pos[soma_name] = rest_world[j_idx]
        human_quat[soma_name] = q_rest

    ground_joints = ["LeftFoot", "RightFoot"]
    for toe_soma, toe_smplx in (("LeftToeBase", "left_foot"), ("RightToeBase", "right_foot")):
        src_name = toe_soma if motion.human_model == "soma" else toe_smplx
        if src_name in motion.joint_names:
            human_pos[toe_soma] = rest_world[motion.index(src_name)]
            ground_joints.append(toe_soma)

    lowest_joint_z = min(float(human_pos[nm][2]) for nm in ground_joints)
    eff_ground_offset = max(float(root_ground_offset_m), max(0.0, lowest_joint_z))

    metadata = {
        "schema": f"emr_{motion.human_model}_v1",
        "calibration_level": "L1_rest_pose",
        "human_model": motion.human_model,
        "root_ground_joints": ground_joints,
        "root_ground_offset_m": eff_ground_offset,
        "source_fps": float(motion.fps),
    }
    return calibrate_anchor1_from_rest_pose(
        human_pos,
        human_quat,
        rest_root_quaternion_wxyz=q_rest,
        fixed_anchor_arms=fixed_anchor_arms,
        root_ground_offset_m=eff_ground_offset,
        root_ground_joint_names=ground_joints,
        source_skeleton_metadata=metadata,
        source_label=motion.human_model,
        joint_map=joint_map,
    )


def calibrate_anchor1_from_frames(
    frames: Sequence[FullBodyFrame],
    *,
    human_model: str | None = None,
    joint_map: Mapping[str, str] | None = None,
    fixed_anchor_arms: bool = True,
    root_ground_offset_m: float = 0.0,
    rest_root_quaternion_wxyz: np.ndarray | None = None,
    auto_align_world: bool = True,
    reference_pose_frames: Sequence[FullBodyFrame] | None = None,
    reference_pose_kind: ReferencePoseKind = "forward_reach_palms_down",
) -> dict[str, Any]:
    """L1 pose-independent Anchor 1 v6 calibration from arbitrary :class:`FullBodyFrame` samples.

    Recovers parent-local rig-constant bone offsets ``o_j = median_t(R_parent(t)^T (p_j(t) - p_parent(t)))``
    without requiring the operator to hold a physical T-pose, automatically normalizes Y-up or
    inverted world axes to Z-up, optionally recovers custom tracker strap mounting orientations from
    ``reference_pose_frames``, reconstructs the canonical T-pose via forward kinematics, and solves
    exact Anchor 1 v6 scaler parameters.
    """
    if not frames:
        raise ValueError("calibrate_anchor1_from_frames requires at least one FullBodyFrame")
    table = _resolve_joint_table(list(frames[0].joints), human_model, joint_map=joint_map)
    missing = [name for name in ANCHOR1_H_PRIME_LINKS if name not in table]
    if missing:
        raise ValueError(f"FullBodyFrame is missing H-prime links: {missing}")

    n_frames = len(frames)
    hips_pos = np.stack([frames[t].joints[table["Hips"]].pos for t in range(n_frames)], axis=0)
    lfoot_pos = np.stack([frames[t].joints[table["LeftFoot"]].pos for t in range(n_frames)], axis=0)
    rfoot_pos = np.stack([frames[t].joints[table["RightFoot"]].pos for t in range(n_frames)], axis=0)
    larm_pos = np.stack([frames[t].joints[table["LeftArm"]].pos for t in range(n_frames)], axis=0)
    rarm_pos = np.stack([frames[t].joints[table["RightArm"]].pos for t in range(n_frames)], axis=0)

    source_up_axis = "+z"
    q_world_align = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if auto_align_world:
        vert_vecs = hips_pos - 0.5 * (lfoot_pos + rfoot_pos)
        lat_vecs = larm_pos - rarm_pos
        _, q_world_align, source_up_axis = detect_world_up_transform(vert_vecs, left_minus_right_vectors=lat_vecs)
    has_world_align = abs(abs(float(q_world_align[0])) - 1.0) > 1e-6

    q_rest = (
        _REST_CANONICAL_QUAT_WXYZ.copy()
        if rest_root_quaternion_wxyz is None
        else normalize_quat_wxyz(np.asarray(rest_root_quaternion_wxyz, dtype=np.float64))
    )

    is_soma = table["Hips"] == "Hips"
    is_smplx = table["Hips"] == "pelvis"
    optional_chains: dict[str, tuple[str, ...]] = {}
    if is_soma:
        optional_chains = {
            "Chest": ("Spine1", "Spine2"),
            "LeftArm": ("LeftShoulder",),
            "RightArm": ("RightShoulder",),
        }
    elif is_smplx:
        optional_chains = {
            "Chest": ("spine1", "spine2"),
            "LeftArm": ("left_collar",),
            "RightArm": ("right_collar",),
        }

    local_offsets = np.zeros((len(ANCHOR1_H_PRIME_LINKS), 3), dtype=np.float64)
    offset_stds = np.zeros(len(ANCHOR1_H_PRIME_LINKS), dtype=np.float64)

    for j_idx, soma_name in enumerate(ANCHOR1_H_PRIME_LINKS):
        p_idx = _H_PRIME_PARENT_INDICES[j_idx]
        if p_idx < 0:
            continue
        src_child = table[soma_name]
        src_parent = table[ANCHOR1_H_PRIME_LINKS[p_idx]]
        inter = optional_chains.get(soma_name, ())
        chain = (
            (src_parent, *inter, src_child)
            if inter and all(nm in frames[0].joints for nm in inter)
            else (src_parent, src_child)
        )
        seg_offset = np.zeros(3, dtype=np.float64)
        seg_std = 0.0
        for a_name, b_name in zip(chain[:-1], chain[1:], strict=True):
            samples = np.empty((n_frames, 3), dtype=np.float64)
            for t, frame in enumerate(frames):
                child_pose = frame.joints[b_name]
                parent_pose = frame.joints[a_name]
                delta_world = child_pose.pos - parent_pose.pos
                parent_q = parent_pose.quat_wxyz
                if has_world_align:
                    delta_world = quat_rotate_wxyz(q_world_align, delta_world)
                    parent_q = normalize_quat_wxyz(quat_mul(q_world_align, parent_q))
                samples[t] = quat_rotate_wxyz(quat_conj(parent_q), delta_world)
            seg_offset += np.median(samples, axis=0)
            if n_frames > 1:
                seg_std = max(seg_std, float(np.max(np.std(samples, axis=0))))
        local_offsets[j_idx] = seg_offset
        offset_stds[j_idx] = seg_std

    # Reconstruct canonical T-pose world positions using recovered parent-local offsets.
    rest_world = np.zeros((len(ANCHOR1_H_PRIME_LINKS), 3), dtype=np.float64)
    for j_idx in range(1, len(ANCHOR1_H_PRIME_LINKS)):
        p_idx = _H_PRIME_PARENT_INDICES[j_idx]
        rest_world[j_idx] = rest_world[p_idx] + quat_rotate_wxyz(q_rest, local_offsets[j_idx])

    foot_min_z = min(
        float(rest_world[_H_PRIME_INDEX["LeftFoot"], 2]), float(rest_world[_H_PRIME_INDEX["RightFoot"], 2])
    )
    rest_world[:, 2] -= foot_min_z

    human_pos = {name: rest_world[i] for i, name in enumerate(ANCHOR1_H_PRIME_LINKS)}
    human_quat = dict.fromkeys(ANCHOR1_H_PRIME_LINKS, q_rest)

    metadata = {
        "schema": f"emr_pose_independent_{human_model or 'auto'}_v1",
        "calibration_level": "L1_frames",
        "source_up_axis": source_up_axis,
        "sample_count": n_frames,
        "max_bone_offset_std_m": float(np.max(offset_stds[1:])),
        "root_ground_offset_m": float(root_ground_offset_m),
    }
    config = calibrate_anchor1_from_rest_pose(
        human_pos,
        human_quat,
        rest_root_quaternion_wxyz=q_rest,
        fixed_anchor_arms=fixed_anchor_arms,
        root_ground_offset_m=root_ground_offset_m,
        root_ground_joint_names=("LeftFoot", "RightFoot"),
        source_skeleton_metadata=metadata,
        source_label=human_model or "frames",
        world_align_quat_wxyz=q_world_align if has_world_align else None,
        joint_map=table if joint_map is not None else None,
    )

    # Optional strap/tracker mounting orientation override from a brief natural reference pose.
    if reference_pose_frames:
        vr5_ref_p = np.empty((len(reference_pose_frames), 5, 3), dtype=np.float64)
        vr5_ref_q = np.empty((len(reference_pose_frames), 5, 4), dtype=np.float64)
        for t, rframe in enumerate(reference_pose_frames):
            for vi, vr5_name in enumerate(ANCHOR1_VR5_LINKS):
                pose = rframe.joints[table[vr5_name]]
                p_vec, q_vec = pose.pos, pose.quat_wxyz
                if has_world_align:
                    p_vec = quat_rotate_wxyz(q_world_align, p_vec)
                    q_vec = normalize_quat_wxyz(quat_mul(q_world_align, q_vec))
                vr5_ref_p[t, vi] = p_vec
                vr5_ref_q[t, vi] = q_vec
        mount_offsets = calibrate_anchor1_mount_offsets(
            vr5_ref_q, vr5_pos=vr5_ref_p, reference_pose=reference_pose_kind
        )
        for vi, vr5_name in enumerate(ANCHOR1_VR5_LINKS):
            pos_off, _ = config["joint_offsets"][vr5_name]
            config["joint_offsets"][vr5_name] = [pos_off, quat_wxyz_to_xyzw(mount_offsets[vi]).tolist()]
        config["source_skeleton"]["mount_reference_pose"] = reference_pose_kind

    return config


def calibrate_anchor1_from_positions(
    positions: np.ndarray | Sequence[Mapping[str, np.ndarray]],
    *,
    human_model: str | None = None,
    joint_map: Mapping[str, str] | None = None,
    fixed_anchor_arms: bool = True,
    root_ground_offset_m: float | None = None,
    auto_align_world: bool = True,
) -> dict[str, Any]:
    """L2 unknown-skeleton calibration from 14-joint 3D positions ONLY (zero rotations required).

    Accepts either a ``(T, 14, 3)`` array in :data:`ANCHOR1_H_PRIME_LINKS` order or a sequence of
    ``{joint_name: xyz}`` mappings (with automatic preset or ``joint_map`` resolution). Estimates
    every bone length via ``median_t(||p_child - p_parent||)``, auto-detects Y-up vs Z-up,
    reconstructs a canonical Z-up T-pose, and produces a standard Anchor 1 v6 scaler config.
    """
    resolved_table: dict[str, str] | None = None
    if isinstance(positions, np.ndarray):
        pos_14 = np.asarray(positions, dtype=np.float64)
        if pos_14.ndim != 3 or pos_14.shape[1:] != (14, 3) or pos_14.shape[0] < 1:
            raise ValueError(f"Expected (T, 14, 3) positions array, got {pos_14.shape}")
    else:
        if not positions:
            raise ValueError("calibrate_anchor1_from_positions requires at least one frame")
        resolved_table = _resolve_joint_table(list(positions[0]), human_model, joint_map=joint_map)
        missing = [name for name in ANCHOR1_H_PRIME_LINKS if name not in resolved_table]
        if missing:
            raise ValueError(f"Position frames missing H-prime links: {missing}")
        pos_14 = np.stack(
            [
                np.stack([np.asarray(fr[resolved_table[name]], dtype=np.float64) for name in ANCHOR1_H_PRIME_LINKS])
                for fr in positions
            ],
            axis=0,
        )
    if not np.isfinite(pos_14).all():
        raise ValueError("Input 14-joint positions contain NaN or Inf")

    source_up_axis = "+z"
    q_world_align = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if auto_align_world:
        vert_vecs = pos_14[:, 0] - 0.5 * (pos_14[:, 10] + pos_14[:, 13])
        lat_vecs = pos_14[:, 2] - pos_14[:, 5]
        rot_align, q_world_align, source_up_axis = detect_world_up_transform(
            vert_vecs, left_minus_right_vectors=lat_vecs
        )
        if source_up_axis != "+z":
            pos_14 = np.einsum("ij,tnj->tni", rot_align, pos_14)
    has_world_align = abs(abs(float(q_world_align[0])) - 1.0) > 1e-6

    def med_dist(a: int, b: int) -> float:
        return float(np.median(np.linalg.norm(pos_14[:, b] - pos_14[:, a], axis=-1)))

    uarm_l, uarm_r = med_dist(2, 3), med_dist(5, 6)
    farm_l, farm_r = med_dist(3, 4), med_dist(6, 7)
    thigh_l, thigh_r = med_dist(8, 9), med_dist(11, 12)
    shin_l, shin_r = med_dist(9, 10), med_dist(12, 13)
    sh_w = max(0.15, med_dist(2, 5))
    hip_w = max(0.10, med_dist(8, 11))
    chest_h = max(0.05, med_dist(0, 1))
    sh_above_hips = max(0.18, float(np.percentile(0.5 * (pos_14[:, 2, 2] + pos_14[:, 5, 2]) - pos_14[:, 0, 2], 80)))
    hip_below_hips = max(0.02, float(np.percentile(pos_14[:, 0, 2] - 0.5 * (pos_14[:, 8, 2] + pos_14[:, 11, 2]), 50)))

    foot_z = np.minimum(pos_14[:, 10, 2], pos_14[:, 13, 2])
    floor_ankle_z = max(0.0, float(np.percentile(foot_z, 5)))
    eff_ground = float(root_ground_offset_m) if root_ground_offset_m is not None else max(0.04, floor_ankle_z)
    hips_to_ankle = float(np.percentile(pos_14[:, 0, 2] - foot_z, 92))
    pelvis_z = max(0.35, hips_to_ankle)

    # Construct canonical Z-up facing-+X T-pose using recovered segment lengths.
    human_pos: dict[str, np.ndarray] = {
        "Hips": np.array([0.0, 0.0, pelvis_z], dtype=np.float64),
        "Chest": np.array([0.0, 0.0, pelvis_z + chest_h], dtype=np.float64),
        "LeftArm": np.array([0.0, 0.5 * sh_w, pelvis_z + sh_above_hips], dtype=np.float64),
        "LeftForeArm": np.array([0.0, 0.5 * sh_w + uarm_l, pelvis_z + sh_above_hips], dtype=np.float64),
        "LeftHand": np.array([0.0, 0.5 * sh_w + uarm_l + farm_l, pelvis_z + sh_above_hips], dtype=np.float64),
        "RightArm": np.array([0.0, -0.5 * sh_w, pelvis_z + sh_above_hips], dtype=np.float64),
        "RightForeArm": np.array([0.0, -(0.5 * sh_w + uarm_r), pelvis_z + sh_above_hips], dtype=np.float64),
        "RightHand": np.array([0.0, -(0.5 * sh_w + uarm_r + farm_r), pelvis_z + sh_above_hips], dtype=np.float64),
        "LeftLeg": np.array([0.0, 0.5 * hip_w, pelvis_z - hip_below_hips], dtype=np.float64),
        "LeftShin": np.array([0.0, 0.5 * hip_w, pelvis_z - hip_below_hips - thigh_l], dtype=np.float64),
        "LeftFoot": np.array([0.0, 0.5 * hip_w, pelvis_z - hip_below_hips - thigh_l - shin_l], dtype=np.float64),
        "RightLeg": np.array([0.0, -0.5 * hip_w, pelvis_z - hip_below_hips], dtype=np.float64),
        "RightShin": np.array([0.0, -0.5 * hip_w, pelvis_z - hip_below_hips - thigh_r], dtype=np.float64),
        "RightFoot": np.array([0.0, -0.5 * hip_w, pelvis_z - hip_below_hips - thigh_r - shin_r], dtype=np.float64),
    }
    # Shift vertical coordinates so ankles sit at z=0 before applying eff_ground.
    min_foot = min(float(human_pos["LeftFoot"][2]), float(human_pos["RightFoot"][2]))
    for vec in human_pos.values():
        vec[2] -= min_foot

    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    human_quat = dict.fromkeys(ANCHOR1_H_PRIME_LINKS, q_id)

    metadata = {
        "schema": "emr_position_only_v1",
        "calibration_level": "L2_positions",
        "source_up_axis": source_up_axis,
        "sample_count": int(pos_14.shape[0]),
        "estimated_arm_length_m": float(0.5 * (uarm_l + farm_l + uarm_r + farm_r)),
        "estimated_leg_length_m": float(0.5 * (thigh_l + shin_l + thigh_r + shin_r)),
        "estimated_pelvis_height_m": float(human_pos["Hips"][2] + eff_ground),
        "root_ground_offset_m": eff_ground,
    }
    return calibrate_anchor1_from_rest_pose(
        human_pos,
        human_quat,
        rest_root_quaternion_wxyz=q_id,
        fixed_anchor_arms=fixed_anchor_arms,
        root_ground_offset_m=eff_ground,
        root_ground_joint_names=("LeftFoot", "RightFoot"),
        source_skeleton_metadata=metadata,
        source_label=human_model or "positions",
        world_align_quat_wxyz=q_world_align if has_world_align else None,
        joint_map=resolved_table if joint_map is not None else None,
    )


def save_anchor1_scaler_json(config: Mapping[str, Any], path: Path | str) -> Path:
    """Write an Anchor 1 scaler config JSON file (L1/L2 v6 or L3 VR-5)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(dict(config), indent=2) + "\n", encoding="utf-8")
    return dst


def load_anchor1_scaler_json(path: Path | str) -> dict[str, Any]:
    """Load an Anchor 1 scaler config JSON file."""
    src = Path(path)
    try:
        data = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to load Anchor 1 scaler config {src}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Anchor 1 scaler config {src} must be a JSON object")
    return data


# --------------------------------------------------------------------------- L3 5-point VR-only calibrator & mapper


def _fit_arm_outer_envelope(
    wrist_in_hips: np.ndarray,
    prior_sh_center: np.ndarray,
    prior_arm_len: float,
    side_sign: float,
) -> tuple[np.ndarray, float, float, float]:
    """Elbow-bend-aware outer-envelope reach fit for 5-point VR-only calibration.

    Because the elbow can only bend inward, every valid wrist sample satisfies
    ``||p(t) - c_sh|| <= R_arm``. Uses asymmetric ``soft_l1`` least squares over the outermost
    35% of wrist positions (penalizing points outside the sphere 4x harder than bent-elbow points
    inside) lightly regularized toward the anthropometric shoulder prior.

    Returns ``(shoulder_center_hips, arm_length_m, angular_spread_deg, fit_residual_m)``.
    """
    vecs = wrist_in_hips - prior_sh_center[None, :]
    norms = np.linalg.norm(vecs, axis=1)
    unit_v = vecs / np.maximum(norms[:, None], 1e-6)
    mean_u = unit_v.mean(axis=0)
    mean_u /= max(float(np.linalg.norm(mean_u)), 1e-6)
    spread_deg = float(np.degrees(np.mean(np.arccos(np.clip(unit_v @ mean_u, -1.0, 1.0)))))

    k_outer = max(min(len(wrist_in_hips), 15), int(round(0.35 * len(wrist_in_hips))))
    outer_idx = np.argsort(norms)[-k_outer:]
    pts = wrist_in_hips[outer_idx]

    w_prior_c = 0.25 if spread_deg > 25.0 else 0.80
    w_prior_r = 0.05 if spread_deg > 20.0 else 0.25
    sqrt_n = math.sqrt(float(len(pts)))

    def residuals(x: np.ndarray) -> np.ndarray:
        c = x[:3]
        r = x[3]
        d = np.linalg.norm(pts - c[None, :], axis=1)
        diff = d - r
        res_shell = np.where(diff > 0.0, 4.0 * diff, 1.0 * diff)
        res_prior_c = w_prior_c * sqrt_n * (c - prior_sh_center)
        res_prior_r = np.array([w_prior_r * sqrt_n * (r - prior_arm_len)], dtype=np.float64)
        return np.concatenate([res_shell, res_prior_c, res_prior_r])

    x0 = np.array(
        [prior_sh_center[0], prior_sh_center[1], prior_sh_center[2], float(np.percentile(norms, 95))],
        dtype=np.float64,
    )
    lo = np.array([-0.15, 0.06 if side_sign > 0 else -0.35, 0.20, 0.28], dtype=np.float64)
    hi = np.array([0.15, 0.35 if side_sign > 0 else -0.06, 0.72, 0.92], dtype=np.float64)
    sol = least_squares(
        residuals,
        np.clip(x0, lo + 1e-4, hi - 1e-4),
        bounds=(lo, hi),
        loss="soft_l1",
        f_scale=0.03,
    )
    c_opt = sol.x[:3]
    dists_all = np.linalg.norm(wrist_in_hips - c_opt[None, :], axis=1)
    r_opt = float(np.percentile(dists_all, 98))
    outer_res = float(np.median(np.abs(np.linalg.norm(pts - c_opt[None, :], axis=1) - r_opt)))
    return c_opt, r_opt, spread_deg, outer_res


class Anchor1VR5Calibrator:
    """L3 5-point sparse VR-only operator calibrator (Hips + 2 Wrists + 2 Feet, no elbows/shoulders/knees).

    Recovers standing pelvis/leg scale and elbow-bend-aware outer-envelope arm reach from natural
    movements (standing + walking 2 steps + extending arms wide / drawing a circle) without requiring
    a full-body skeleton or physical T-pose. Enforces an automatic arm-extension observability gate
    (``half_span / pelvis_h >= min_span_ratio``) so under-excited recordings are caught explicitly.
    """

    def __init__(
        self,
        *,
        min_span_ratio: float = 0.55,
        upright_tilt_deg: float = 15.0,
        strict_observability: bool = False,
        auto_align_world: bool = True,
        root_ground_offset_m: float | None = None,
        max_arm_reach_ratio: float = 0.985,
    ) -> None:
        if min_span_ratio <= 0.0:
            raise ValueError(f"min_span_ratio must be > 0, got {min_span_ratio}")
        self.min_span_ratio = float(min_span_ratio)
        self.upright_tilt_deg = float(upright_tilt_deg)
        self.strict_observability = bool(strict_observability)
        self.auto_align_world = bool(auto_align_world)
        self.root_ground_offset_m = root_ground_offset_m
        self.max_arm_reach_ratio = float(max_arm_reach_ratio)

    def calibrate(
        self,
        frames: Sequence[Anchor5Frame] | tuple[np.ndarray, np.ndarray],
        *,
        reference_pose_frames: Sequence[Anchor5Frame] | None = None,
        reference_pose_kind: ReferencePoseKind = "forward_reach_palms_down",
    ) -> dict[str, Any]:
        """Estimate an L3 VR-5 scaler config dict from sparse 5-point frames."""
        if isinstance(frames, tuple):
            vr5_pos = np.asarray(frames[0], dtype=np.float64)
            vr5_quat = normalize_quat_wxyz(np.asarray(frames[1], dtype=np.float64))
        else:
            if not frames:
                raise ValueError("Anchor1VR5Calibrator requires at least one Anchor5Frame")
            pairs = [fr.to_vr5_arrays() for fr in frames]
            vr5_pos = np.stack([p[0] for p in pairs], axis=0).astype(np.float64)
            vr5_quat = normalize_quat_wxyz(np.stack([p[1] for p in pairs], axis=0).astype(np.float64))

        if vr5_pos.ndim != 3 or vr5_pos.shape[1:] != (5, 3) or vr5_quat.shape != (vr5_pos.shape[0], 5, 4):
            raise ValueError(f"Expected (T, 5, 3) and (T, 5, 4) VR-5 arrays, got {vr5_pos.shape} and {vr5_quat.shape}")
        if not np.isfinite(vr5_pos).all() or not np.isfinite(vr5_quat).all():
            raise ValueError("VR-5 calibration inputs contain NaN or Inf")

        n_frames = vr5_pos.shape[0]
        source_up_axis = "+z"
        q_world_align = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self.auto_align_world:
            vert_vecs = vr5_pos[:, 0] - 0.5 * (vr5_pos[:, 3] + vr5_pos[:, 4])
            lat_vecs = vr5_pos[:, 3] - vr5_pos[:, 4]
            rot_align, q_world_align, source_up_axis = detect_world_up_transform(
                vert_vecs, left_minus_right_vectors=lat_vecs
            )
            if source_up_axis != "+z":
                vr5_pos = np.einsum("ij,tnj->tni", rot_align, vr5_pos)
                vr5_quat = normalize_quat_wxyz(quat_mul(q_world_align[None, None, :], vr5_quat))

        # 1. Pelvis / leg height from upright standing envelope.
        foot_z = np.minimum(vr5_pos[:, 3, 2], vr5_pos[:, 4, 2])
        floor_ankle_z = max(0.0, float(np.percentile(foot_z, 5)))
        hips_above_foot = vr5_pos[:, 0, 2] - foot_z
        h_p92 = float(np.percentile(hips_above_foot, 92))

        hips_rmat = np.asarray(quat_to_matrix(vr5_quat[:, 0, :]), dtype=np.float64)
        cos_tilt = math.cos(math.radians(self.upright_tilt_deg))
        # Use upright-pelvis mask when tracker Z axis is approximately vertical; fallback cleanly if
        # hips tracker has a non-canonical mounting angle.
        z_up_frac = float(np.mean(hips_rmat[:, 2, 2] > cos_tilt))
        if z_up_frac > 0.25:
            upright_mask = (hips_rmat[:, 2, 2] > cos_tilt) & (hips_above_foot >= 0.90 * h_p92)
        else:
            upright_mask = hips_above_foot >= 0.90 * h_p92
        if int(np.sum(upright_mask)) < max(5, min(15, n_frames // 5)):
            upright_mask = np.ones(n_frames, dtype=bool)

        hips_to_ankle = float(np.percentile(hips_above_foot[upright_mask], 92))
        eff_ground = (
            float(self.root_ground_offset_m)
            if self.root_ground_offset_m is not None
            else max(0.04, floor_ankle_z)
        )
        pelvis_h = max(0.35, hips_to_ankle + eff_ground)
        root_scale = float(_G1_PELVIS_H / pelvis_h)
        leg_scale = root_scale

        # 2. Express wrists in upright Hips-heading frame so spine lean does not corrupt shoulder height.
        # Derive heading yaw robustly from feet lateral axis if hips orientation has an unknown strap offset.
        lw_body = np.empty((n_frames, 3), dtype=np.float64)
        rw_body = np.empty((n_frames, 3), dtype=np.float64)
        for t in range(n_frames):
            if z_up_frac > 0.25:
                yaw = _heading_yaw_from_quat_wxyz(vr5_quat[t, 0])
            else:
                lr = vr5_pos[t, 1] - vr5_pos[t, 2]
                yaw = math.atan2(-float(lr[0]), float(lr[1])) if float(np.hypot(lr[0], lr[1])) > 0.1 else 0.0
            q_inv_yaw = _yaw_quat_wxyz(-yaw)
            lw_body[t] = quat_rotate_wxyz(q_inv_yaw, vr5_pos[t, 1] - vr5_pos[t, 0])
            rw_body[t] = quat_rotate_wxyz(q_inv_yaw, vr5_pos[t, 2] - vr5_pos[t, 0])

        lw_fit = lw_body[upright_mask]
        rw_fit = rw_body[upright_mask]

        prior_arm = 0.565 * pelvis_h
        prior_l = np.array([0.0, +0.17 * pelvis_h, 0.45 * pelvis_h], dtype=np.float64)
        prior_r = np.array([0.0, -0.17 * pelvis_h, 0.45 * pelvis_h], dtype=np.float64)

        # Wingspan observability check on upright frames.
        wrist_spans = np.linalg.norm(vr5_pos[upright_mask, 1] - vr5_pos[upright_mask, 2], axis=-1)
        half_span_p98 = 0.5 * float(np.percentile(wrist_spans, 98))
        span_ratio = half_span_p98 / pelvis_h
        observability_ok = bool(span_ratio >= self.min_span_ratio)

        warnings: list[str] = []
        if not observability_ok:
            msg = (
                f"Low arm-extension observability (half_span/pelvis_h = {span_ratio:.3f} < {self.min_span_ratio:.2f}). "
                "Please open both arms wide to the sides or sweep a wide circle during calibration."
            )
            if self.strict_observability:
                raise ValueError(msg)
            warnings.append(msg)

        if len(lw_fit) >= 5 and observability_ok:
            c_l, r_env_l, sp_l, res_l = _fit_arm_outer_envelope(lw_fit, prior_l, prior_arm, +1.0)
            c_r, r_env_r, sp_r, res_r = _fit_arm_outer_envelope(rw_fit, prior_r, prior_arm, -1.0)
            arm_len = 0.5 * (r_env_l + r_env_r)
            spread_deg = 0.5 * (sp_l + sp_r)
            fit_residual_m = 0.5 * (res_l + res_r)
        else:
            c_l, c_r = prior_l.copy(), prior_r.copy()
            arm_len = prior_arm
            spread_deg = 0.0
            fit_residual_m = 0.0

        arm_scale = float(_G1_ARM_TOTAL / max(0.20, arm_len))

        # 3. Optional tracker mounting rotation offsets from a brief natural reference pose.
        mount_offsets = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (5, 1))
        mount_pose_used: str | None = None
        if reference_pose_frames:
            ref_pairs = [fr.to_vr5_arrays() for fr in reference_pose_frames]
            ref_p = np.stack([p[0] for p in ref_pairs], axis=0).astype(np.float64)
            ref_q = np.stack([p[1] for p in ref_pairs], axis=0).astype(np.float64)
            if source_up_axis != "+z":
                ref_p = quat_rotate_wxyz(q_world_align[None, None, :], ref_p)
                ref_q = normalize_quat_wxyz(quat_mul(q_world_align[None, None, :], ref_q))
            mount_offsets = calibrate_anchor1_mount_offsets(
                ref_q, vr5_pos=ref_p, reference_pose=reference_pose_kind
            )
            mount_pose_used = reference_pose_kind

        return {
            "config_version": "v6",
            "calibration_level": "L3_vr5",
            "scale_mode": "vr5_outer_envelope",
            "robot_type": "unitree_g1",
            "human_root_name": "Hips",
            "human_height_assumption": ANCHOR1_MODEL_HEIGHT_M,
            "root_scale": root_scale,
            "leg_scale": leg_scale,
            "arm_scale": arm_scale,
            "pelvis_height_m": pelvis_h,
            "floor_ankle_z_m": floor_ankle_z,
            "root_ground_offset_m": eff_ground,
            "arm_length_m": float(arm_len),
            "left_shoulder_hips_m": c_l.tolist(),
            "right_shoulder_hips_m": c_r.tolist(),
            "max_arm_reach_m": float(self.max_arm_reach_ratio * _G1_ARM_TOTAL),
            "world_align_quat_wxyz": q_world_align.tolist(),
            "mount_offset_quats_wxyz": mount_offsets.tolist(),
            "source_skeleton": {
                "schema": "emr_vr5_blind_v1",
                "calibration_level": "L3_vr5",
                "source_up_axis": source_up_axis,
                "sample_count": int(n_frames),
                "upright_sample_count": int(np.sum(upright_mask)),
                "half_span_p98_m": float(half_span_p98),
                "span_to_pelvis_ratio": float(span_ratio),
                "min_span_ratio": float(self.min_span_ratio),
                "observability_ok": observability_ok,
                "angular_spread_deg": float(spread_deg),
                "fit_residual_m": float(fit_residual_m),
                "mount_reference_pose": mount_pose_used,
                "warnings": warnings,
            },
        }


def calibrate_anchor1_from_vr5(
    frames: Sequence[Anchor5Frame] | tuple[np.ndarray, np.ndarray],
    *,
    min_span_ratio: float = 0.55,
    strict_observability: bool = False,
    auto_align_world: bool = True,
    root_ground_offset_m: float | None = None,
    reference_pose_frames: Sequence[Anchor5Frame] | None = None,
    reference_pose_kind: ReferencePoseKind = "forward_reach_palms_down",
) -> dict[str, Any]:
    """Convenience wrapper around :class:`Anchor1VR5Calibrator`."""
    cal = Anchor1VR5Calibrator(
        min_span_ratio=min_span_ratio,
        strict_observability=strict_observability,
        auto_align_world=auto_align_world,
        root_ground_offset_m=root_ground_offset_m,
    )
    return cal.calibrate(
        frames,
        reference_pose_frames=reference_pose_frames,
        reference_pose_kind=reference_pose_kind,
    )


class Anchor1VR5Mapper:
    """Pure-NumPy pointwise mapper for L3 5-point VR-only streams (raw ``Anchor5Frame`` -> G1 ``H'_5``).

    Applies world up-axis alignment, pelvis/leg height scaling, shoulder-anchored arm scaling with
    soft Unitree G1 arm-reach workspace clamping, and per-tracker mounting rotation offsets.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        if config.get("calibration_level") != "L3_vr5":
            raise ValueError(f"Expected calibration_level='L3_vr5', got {config.get('calibration_level')!r}")
        self.config: dict[str, Any] = dict(config)
        self.root_scale = float(config["root_scale"])
        self.leg_scale = float(config.get("leg_scale", self.root_scale))
        self.arm_scale = float(config["arm_scale"])
        self.floor_ankle_z_m = float(config.get("floor_ankle_z_m", 0.0))
        self.root_ground_offset_m = float(config.get("root_ground_offset_m", 0.04))
        self.left_sh_hips = np.asarray(config["left_shoulder_hips_m"], dtype=np.float64)
        self.right_sh_hips = np.asarray(config["right_shoulder_hips_m"], dtype=np.float64)
        self.max_arm_reach_m = float(config.get("max_arm_reach_m", 0.985 * _G1_ARM_TOTAL))
        self.world_align_quat_wxyz = normalize_quat_wxyz(
            np.asarray(config.get("world_align_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        )
        self._has_world_align = abs(abs(float(self.world_align_quat_wxyz[0])) - 1.0) > 1e-6
        self.mount_offset_quats_wxyz = normalize_quat_wxyz(
            np.asarray(
                config.get(
                    "mount_offset_quats_wxyz",
                    [[1.0, 0.0, 0.0, 0.0]] * 5,
                ),
                dtype=np.float64,
            )
        )
        if self.mount_offset_quats_wxyz.shape != (5, 4):
            raise ValueError(
                f"mount_offset_quats_wxyz must have shape (5, 4), got {self.mount_offset_quats_wxyz.shape}"
            )

    @classmethod
    def from_json(cls, path: Path | str) -> Anchor1VR5Mapper:
        return cls(load_anchor1_scaler_json(path))

    def map_vr5_arrays(
        self, vr5_pos: np.ndarray, vr5_quat_wxyz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map raw ``(5, 3)`` + ``(5, 4)`` wxyz 5-point tracker arrays into G1-scaled ``H'_5`` (f32)."""
        pos = np.asarray(vr5_pos, dtype=np.float64)
        quat = normalize_quat_wxyz(np.asarray(vr5_quat_wxyz, dtype=np.float64))
        if pos.shape != (5, 3) or quat.shape != (5, 4):
            raise ValueError(f"Expected (5, 3) and (5, 4) VR-5 arrays, got {pos.shape} and {quat.shape}")
        if not np.isfinite(pos).all() or not np.isfinite(quat).all():
            raise ValueError("VR-5 inputs contain NaN or Inf")

        if self._has_world_align:
            pos = quat_rotate_wxyz(self.world_align_quat_wxyz[None, :], pos)
            quat = normalize_quat_wxyz(quat_mul(self.world_align_quat_wxyz[None, :], quat))

        out_quat = normalize_quat_wxyz(quat_mul(quat, self.mount_offset_quats_wxyz))

        # Ground-referenced pelvis scaling: map operator floor level to G1 ground (z=0).
        floor_shift = self.floor_ankle_z_m - self.root_ground_offset_m
        hips_in = pos[0].copy()
        hips_in[2] = hips_in[2] - floor_shift
        hips_out = hips_in * self.root_scale

        # Pelvis-relative feet scaling.
        lfoot_out = hips_out + (pos[3] - pos[0]) * self.leg_scale
        rfoot_out = hips_out + (pos[4] - pos[0]) * self.leg_scale

        # Shoulder-anchored arm scaling in upright Hips-yaw frame + soft workspace reach clamp.
        yaw = _heading_yaw_from_quat_wxyz(out_quat[0])
        q_yaw = _yaw_quat_wxyz(yaw)

        sh_l_human = pos[0] + quat_rotate_wxyz(q_yaw, self.left_sh_hips)
        sh_r_human = pos[0] + quat_rotate_wxyz(q_yaw, self.right_sh_hips)
        sh_l_g1 = hips_out + quat_rotate_wxyz(q_yaw, _G1_SH_LOCAL_L)
        sh_r_g1 = hips_out + quat_rotate_wxyz(q_yaw, _G1_SH_LOCAL_R)

        v_l = (pos[1] - sh_l_human) * self.arm_scale
        v_r = (pos[2] - sh_r_human) * self.arm_scale
        norm_l = float(np.linalg.norm(v_l))
        if norm_l > self.max_arm_reach_m:
            v_l = v_l * (self.max_arm_reach_m / norm_l)
        norm_r = float(np.linalg.norm(v_r))
        if norm_r > self.max_arm_reach_m:
            v_r = v_r * (self.max_arm_reach_m / norm_r)

        lhand_out = sh_l_g1 + v_l
        rhand_out = sh_r_g1 + v_r

        out_pos = np.stack([hips_out, lhand_out, rhand_out, lfoot_out, rfoot_out], axis=0)
        return out_pos.astype(np.float32), out_quat.astype(np.float32)

    def map_anchor5_frame(self, frame: Anchor5Frame) -> tuple[np.ndarray, np.ndarray]:
        """Map one raw :class:`Anchor5Frame` into G1-scaled ``(vr5_pos [5,3], vr5_quat_wxyz [5,4])``."""
        pos, quat = frame.to_vr5_arrays()
        return self.map_vr5_arrays(pos, quat)


# --------------------------------------------------------------------------- unified auto-detect entry point


@dataclass(frozen=True)
class Anchor1CalibrationReport:
    """Structured QA summary produced by :func:`calibrate_anchor1_operator`."""

    level: str
    source_up_axis: str
    sample_count: int
    root_scale: float
    estimated_pelvis_height_m: float
    estimated_arm_length_m: float
    estimated_leg_length_m: float
    observability_ok: bool = True
    span_to_pelvis_ratio: float | None = None
    fit_residual_m: float = 0.0
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def summary_text(self) -> str:
        lines = [
            f"Calibration Level : {self.level}",
            f"World Up Axis     : {self.source_up_axis} (normalized to +z)",
            f"Samples Used      : {self.sample_count}",
            f"Root Scale        : {self.root_scale:.4f} (est. pelvis height {self.estimated_pelvis_height_m:.3f} m)",
            f"Est. Arm / Leg    : {self.estimated_arm_length_m:.3f} m / {self.estimated_leg_length_m:.3f} m",
            f"Fit Residual      : {self.fit_residual_m * 1000.0:.2f} mm",
            f"Observability QA  : {'PASS' if self.observability_ok else 'WARNING (under-excited arms)'}",
        ]
        if self.span_to_pelvis_ratio is not None:
            lines.append(f"Half-Span / Hips  : {self.span_to_pelvis_ratio:.3f}")
        for warn in self.warnings:
            lines.append(f"  [WARN] {warn}")
        return "\n".join(lines)


def calibrate_anchor1_operator(
    samples: Sequence[FullBodyFrame] | Sequence[Anchor5Frame] | Sequence[Mapping[str, np.ndarray]] | np.ndarray,
    *,
    human_model: str | None = None,
    joint_map: Mapping[str, str] | None = None,
    root_ground_offset_m: float | None = None,
    auto_align_world: bool = True,
    min_span_ratio: float = 0.55,
    strict_observability: bool = False,
    reference_pose_frames: Sequence[Any] | None = None,
    reference_pose_kind: ReferencePoseKind = "forward_reach_palms_down",
) -> tuple[dict[str, Any], Anchor1CalibrationReport]:
    """Unified auto-detecting unknown-skeleton calibrator (dispatches L1 / L2 / L3 automatically).

    - ``Sequence[FullBodyFrame]`` -> **L1** pose-independent rigid skeleton calibration (``0.0%`` bone error).
    - ``np.ndarray (T,14,3)`` or ``Sequence[Mapping[str, np.ndarray]]`` -> **L2** 14-joint position-only calibration.
    - ``Sequence[Anchor5Frame]`` -> **L3** 5-point sparse VR-only outer-envelope calibration with observability gate.
    """
    if isinstance(samples, np.ndarray):
        config = calibrate_anchor1_from_positions(
            samples,
            human_model=human_model,
            joint_map=joint_map,
            root_ground_offset_m=root_ground_offset_m,
            auto_align_world=auto_align_world,
        )
        src = config["source_skeleton"]
        report = Anchor1CalibrationReport(
            level="L2_positions",
            source_up_axis=str(src.get("source_up_axis", "+z")),
            sample_count=int(src.get("sample_count", len(samples))),
            root_scale=float(config["root_scale"]),
            estimated_pelvis_height_m=float(src.get("estimated_pelvis_height_m", _G1_PELVIS_H / config["root_scale"])),
            estimated_arm_length_m=float(src.get("estimated_arm_length_m", _G1_ARM_TOTAL / config["root_scale"])),
            estimated_leg_length_m=float(src.get("estimated_leg_length_m", _G1_LEG_TOTAL / config["root_scale"])),
            observability_ok=True,
            fit_residual_m=0.0,
        )
        return config, report

    if not samples:
        raise ValueError("calibrate_anchor1_operator requires at least one sample")

    first = samples[0]
    if isinstance(first, FullBodyFrame):
        fb_frames = list(samples)  # type: ignore[arg-type]
        eff_ground = 0.0 if root_ground_offset_m is None else float(root_ground_offset_m)
        config = calibrate_anchor1_from_frames(
            fb_frames,
            human_model=human_model,
            joint_map=joint_map,
            root_ground_offset_m=eff_ground,
            auto_align_world=auto_align_world,
            reference_pose_frames=reference_pose_frames,
            reference_pose_kind=reference_pose_kind,
        )
        src = config["source_skeleton"]
        js = config["joint_scales"]
        arm_est = _G1_UARM / float(js["LeftForeArm"]) + _G1_FARM / float(js["LeftHand"])
        leg_est = _G1_THIGH / float(js["LeftShin"]) + _G1_SHIN / float(js["LeftFoot"])
        report = Anchor1CalibrationReport(
            level="L1_frames",
            source_up_axis=str(src.get("source_up_axis", "+z")),
            sample_count=int(src.get("sample_count", len(fb_frames))),
            root_scale=float(config["root_scale"]),
            estimated_pelvis_height_m=float(_G1_PELVIS_H / float(config["root_scale"])),
            estimated_arm_length_m=float(arm_est),
            estimated_leg_length_m=float(leg_est),
            observability_ok=True,
            fit_residual_m=float(src.get("max_bone_offset_std_m", 0.0)),
        )
        return config, report

    if isinstance(first, Anchor5Frame):
        vr5_frames = list(samples)  # type: ignore[arg-type]
        config = calibrate_anchor1_from_vr5(
            vr5_frames,
            min_span_ratio=min_span_ratio,
            strict_observability=strict_observability,
            auto_align_world=auto_align_world,
            root_ground_offset_m=root_ground_offset_m,
            reference_pose_frames=reference_pose_frames,
            reference_pose_kind=reference_pose_kind,
        )
        src = config["source_skeleton"]
        report = Anchor1CalibrationReport(
            level="L3_vr5",
            source_up_axis=str(src.get("source_up_axis", "+z")),
            sample_count=int(src.get("sample_count", len(vr5_frames))),
            root_scale=float(config["root_scale"]),
            estimated_pelvis_height_m=float(config["pelvis_height_m"]),
            estimated_arm_length_m=float(config["arm_length_m"]),
            estimated_leg_length_m=float(_G1_LEG_TOTAL / float(config["leg_scale"])),
            observability_ok=bool(src.get("observability_ok", True)),
            span_to_pelvis_ratio=float(src.get("span_to_pelvis_ratio", 0.0)),
            fit_residual_m=float(src.get("fit_residual_m", 0.0)),
            warnings=tuple(str(w) for w in src.get("warnings", ())),
        )
        return config, report

    if isinstance(first, Mapping):
        pos_frames = list(samples)  # type: ignore[arg-type]
        config = calibrate_anchor1_from_positions(
            pos_frames,
            human_model=human_model,
            joint_map=joint_map,
            root_ground_offset_m=root_ground_offset_m,
            auto_align_world=auto_align_world,
        )
        src = config["source_skeleton"]
        report = Anchor1CalibrationReport(
            level="L2_positions",
            source_up_axis=str(src.get("source_up_axis", "+z")),
            sample_count=int(src.get("sample_count", len(pos_frames))),
            root_scale=float(config["root_scale"]),
            estimated_pelvis_height_m=float(src.get("estimated_pelvis_height_m", _G1_PELVIS_H / config["root_scale"])),
            estimated_arm_length_m=float(src.get("estimated_arm_length_m", _G1_ARM_TOTAL / config["root_scale"])),
            estimated_leg_length_m=float(src.get("estimated_leg_length_m", _G1_LEG_TOTAL / config["root_scale"])),
            observability_ok=True,
            fit_residual_m=0.0,
        )
        return config, report

    raise TypeError(
        "calibrate_anchor1_operator expects FullBodyFrame, Anchor5Frame, position dicts, or (T,14,3) ndarray; "
        f"got {type(first).__name__}"
    )


# --------------------------------------------------------------------------- pointwise H -> H' mapper


class Anchor1SparseMapper:
    """Pre-indexed, pure-NumPy pointwise mapper reproducing Anchor 1's ``HumanToHPrimeMapper``."""

    def __init__(self, scaler_config: Mapping[str, Any], *, model_height: float | None = None) -> None:
        self.config: dict[str, Any] = dict(scaler_config)
        self.scale_mode: str = str(self.config.get("scale_mode", "pelvis_relative"))
        if self.scale_mode not in {"pelvis_relative", "parent_relative", *_SEGMENT_MODES}:
            raise ValueError(f"Unsupported Anchor 1 scale_mode: {self.scale_mode!r}")

        temporal_post = self.config.get("target_postprocess") or {}
        foot_lock = temporal_post.get("foot_lock") or {}
        retarget_version = str(self.config.get("retarget_version", ""))
        if foot_lock.get("enabled", False) or retarget_version in {"v5.303", "v5.304"}:
            raise ValueError(
                "Scaler enables temporal foot locking, which is non-causal; use a pointwise v6 scaler."
            )

        assumption = float(self.config["human_height_assumption"])
        if assumption <= 0.0:
            raise ValueError("human_height_assumption must be positive")
        if model_height is None:
            model_height = float(self.config.get("model_height_override", ANCHOR1_MODEL_HEIGHT_M))
        if model_height <= 0.0:
            raise ValueError("model_height must be positive")
        self.model_height = float(model_height)
        ratio = self.model_height / assumption

        self.root_name = str(self.config.get("human_root_name", "Hips"))
        if self.root_name != "Hips":
            raise ValueError(f"Anchor 1 sparse H-prime expects root 'Hips', got {self.root_name!r}")

        parents = self.config["joint_parents"]
        parsed_parents = {name: str(parents.get(name, "")) for name in ANCHOR1_H_PRIME_LINKS}
        if parsed_parents != ANCHOR1_H_PRIME_PARENTS:
            raise ValueError("Scaler joint_parents do not match the fixed SOMA 14-link hierarchy")

        raw_joint_scales = self.config.get("joint_scales", {})
        raw_root_scale = self.config.get("root_scale", raw_joint_scales.get(self.root_name, 1.0))
        self.root_scale = float(raw_root_scale) * ratio

        n_links = len(ANCHOR1_H_PRIME_LINKS)
        self._joint_scales = np.empty(n_links, dtype=np.float64)
        self._joint_scales_present = np.zeros(n_links, dtype=bool)
        for i, name in enumerate(ANCHOR1_H_PRIME_LINKS):
            if name in raw_joint_scales:
                self._joint_scales[i] = float(raw_joint_scales[name]) * ratio
                self._joint_scales_present[i] = True
            elif name == self.root_name:
                self._joint_scales[i] = self.root_scale
                self._joint_scales_present[i] = True
            else:
                self._joint_scales[i] = 1.0

        offsets = self.config["joint_offsets"]
        self._offset_pos = np.empty((n_links, 3), dtype=np.float64)
        self._offset_quat_wxyz = np.empty((n_links, 4), dtype=np.float64)
        for i, name in enumerate(ANCHOR1_H_PRIME_LINKS):
            if name not in offsets:
                raise ValueError(f"Scaler joint_offsets is missing H-prime link {name!r}")
            pos_raw, quat_xyzw_raw = offsets[name]
            pos_arr = np.asarray(pos_raw, dtype=np.float64)
            if pos_arr.shape != (3,) or not np.isfinite(pos_arr).all():
                raise ValueError(f"Invalid offset position for {name!r}")
            self._offset_pos[i] = pos_arr
            self._offset_quat_wxyz[i] = normalize_quat_wxyz(
                quat_xyzw_to_wxyz(np.asarray(quat_xyzw_raw, dtype=np.float64))
            )

        seg_transforms = self.config.get("joint_segment_transforms", {})
        self._seg_mode = np.zeros(n_links, dtype=np.int32)
        self._seg_scale = np.ones(n_links, dtype=np.float64)
        self._seg_align_wxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n_links, 1))
        self._seg_anchor = np.zeros((n_links, 3), dtype=np.float64)
        for i, name in enumerate(ANCHOR1_H_PRIME_LINKS):
            entry = seg_transforms.get(name)
            if entry is None:
                continue
            self._seg_scale[i] = float(entry.get("scale", 1.0)) * ratio
            self._seg_align_wxyz[i] = normalize_quat_wxyz(
                quat_xyzw_to_wxyz(np.asarray(entry.get("align_quat", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64))
            )
            mode = str(entry.get("mode", "align_scale"))
            if mode == "align_scale":
                self._seg_mode[i] = 0
            elif mode == "fixed_anchor":
                self._seg_mode[i] = 2 if self.scale_mode == "parent_relative_segment_anchor_root_oriented" else 1
            elif mode == "fixed_pelvis_anchor":
                self._seg_mode[i] = 3
            else:
                raise ValueError(f"Unsupported segment mode {mode!r} for {name!r}")
            anchor = np.asarray(entry.get("anchor_offset", [0.0, 0.0, 0.0]), dtype=np.float64)
            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                raise ValueError(f"Invalid segment anchor for {name!r}")
            self._seg_anchor[i] = anchor

        pelvis_joints = set(self.config.get("pelvis_relative_scale_joints", []))
        raw_pelvis_scales = self.config.get("pelvis_relative_joint_scales", {})
        pelvis_joints.update(raw_pelvis_scales)
        raw_pelvis_align = self.config.get("pelvis_relative_joint_align_quats", {})
        self._pelvis_mode = np.zeros(n_links, dtype=np.int32)
        self._pelvis_scale = np.ones(n_links, dtype=np.float64)
        self._pelvis_align_wxyz = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (n_links, 1))
        for i, name in enumerate(ANCHOR1_H_PRIME_LINKS):
            if name in pelvis_joints and name in raw_pelvis_scales:
                self._pelvis_scale[i] = float(raw_pelvis_scales[name]) * ratio
                if self.scale_mode in _ALIGNED_PELVIS_RELATIVE_SEGMENT_MODES and name in raw_pelvis_align:
                    self._pelvis_mode[i] = 2
                    self._pelvis_align_wxyz[i] = normalize_quat_wxyz(
                        quat_xyzw_to_wxyz(np.asarray(raw_pelvis_align[name], dtype=np.float64))
                    )
                elif self.scale_mode in _PELVIS_RELATIVE_SEGMENT_MODES:
                    self._pelvis_mode[i] = 1

        self._world_align_quat_wxyz = normalize_quat_wxyz(
            np.asarray(self.config.get("world_align_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        )
        self._has_world_align = abs(abs(float(self._world_align_quat_wxyz[0])) - 1.0) > 1e-6
        self._joint_map: dict[str, str] | None = (
            dict(self.config["joint_map"]) if isinstance(self.config.get("joint_map"), Mapping) else None
        )

        # Precompute 3x3 rotation matrices and vectorized masks for the fast v6 segment path.
        self._seg_align_rmat = np.asarray(quat_to_matrix(self._seg_align_wxyz), dtype=np.float64)
        self._pelvis_align_rmat = np.asarray(quat_to_matrix(self._pelvis_align_wxyz), dtype=np.float64)
        self._seg_align_idx = np.flatnonzero((self._pelvis_mode == 0) & (self._seg_mode == 0) & (np.arange(14) > 0))
        self._seg_anchor_p_idx = np.flatnonzero((self._pelvis_mode == 0) & (self._seg_mode == 1) & (np.arange(14) > 0))
        self._seg_anchor_r_idx = np.flatnonzero((self._pelvis_mode == 0) & (self._seg_mode == 2) & (np.arange(14) > 0))
        self._pelvis_rel_idx = np.flatnonzero((self._pelvis_mode > 0) & (np.arange(14) > 0))
        self._pelvis_rel_align_idx = np.flatnonzero((self._pelvis_mode == 2) & (np.arange(14) > 0))
        self._all_legs_pelvis_rel = bool(np.all(self._pelvis_mode[8:14] > 0))
        self._can_vectorize_segments = bool(
            self.scale_mode in _SEGMENT_MODES
            and np.all(self._pelvis_mode[:8] == 0)
            and np.all(self._seg_mode != 3)
            and (self._all_legs_pelvis_rel or np.all(self._pelvis_mode[8:14] == 0))
        )
        self._nmap_cache: tuple[Any, str | None, np.ndarray | None] = (None, None, None)

    @classmethod
    def from_json(cls, scaler_config_path: Path | str, *, model_height: float | None = None) -> Anchor1SparseMapper:
        return cls(load_anchor1_scaler_json(scaler_config_path), model_height=model_height)

    @classmethod
    def from_motion(
        cls,
        motion: HumanMotion,
        *,
        fixed_anchor_arms: bool = True,
        root_ground_offset_m: float = 0.0,
    ) -> Anchor1SparseMapper:
        return cls(
            calibrate_anchor1_from_motion(
                motion, fixed_anchor_arms=fixed_anchor_arms, root_ground_offset_m=root_ground_offset_m
            )
        )

    def map_soma_arrays(
        self, positions_14: np.ndarray, quaternions_wxyz_14: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map ``(..., 14, 3)`` + ``(..., 14, 4)`` wxyz SOMA poses to ``H'`` ``(..., 14, 3/4)`` f32 wxyz."""
        pos = np.asarray(positions_14, dtype=np.float64)
        quat = normalize_quat_wxyz(np.asarray(quaternions_wxyz_14, dtype=np.float64))
        if pos.shape[-2:] != (14, 3) or quat.shape[-2:] != (14, 4) or pos.shape[:-2] != quat.shape[:-2]:
            raise ValueError(
                f"Expected (..., 14, 3) and (..., 14, 4) inputs, got {pos.shape} and {quat.shape}"
            )
        if not np.isfinite(pos).all():
            raise ValueError("Input SOMA positions contain NaN or Inf")

        if self._has_world_align:
            q_al = self._world_align_quat_wxyz
            pos = quat_rotate_wxyz(q_al, pos)
            quat = normalize_quat_wxyz(quat_mul(q_al, quat))

        scaled = np.empty_like(pos)
        root_pos = pos[..., 0, :]
        root_scaled = root_pos * self.root_scale

        if self.scale_mode == "pelvis_relative":
            if not bool(np.all(self._joint_scales_present)):
                missing = [ANCHOR1_H_PRIME_LINKS[i] for i in np.flatnonzero(~self._joint_scales_present)]
                raise ValueError(f"Scaler joint_scales is missing {missing}")
            scaled = (pos - root_pos[..., None, :]) * self._joint_scales[:, None] + root_scaled[..., None, :]
        elif self.scale_mode == "parent_relative":
            if not bool(np.all(self._joint_scales_present)):
                missing = [ANCHOR1_H_PRIME_LINKS[i] for i in np.flatnonzero(~self._joint_scales_present)]
                raise ValueError(f"Scaler joint_scales is missing {missing}")
            scaled[..., 0, :] = pos[..., 0, :] * self._joint_scales[0]
            for i in range(1, 14):
                p = _H_PRIME_PARENT_INDICES[i]
                scaled[..., i, :] = scaled[..., p, :] + (pos[..., i, :] - pos[..., p, :]) * self._joint_scales[i]
        elif self._can_vectorize_segments:
            rmat = np.asarray(quat_to_matrix(quat), dtype=np.float64)
            seg_vec = np.zeros_like(pos)
            if len(self._seg_align_idx):
                idx = self._seg_align_idx
                p_idx = _H_PRIME_PARENT_CLAMPED[idx]
                rmat_p = rmat[..., p_idx, :, :]
                delta_w = pos[..., idx, :] - pos[..., p_idx, :]
                delta_l = np.einsum("...nji,...nj->...ni", rmat_p, delta_w) * self._seg_scale[idx, None]
                aligned_l = np.einsum("nij,...nj->...ni", self._seg_align_rmat[idx], delta_l)
                seg_vec[..., idx, :] = np.einsum("...nij,...nj->...ni", rmat_p, aligned_l)
            if len(self._seg_anchor_p_idx):
                idx = self._seg_anchor_p_idx
                p_idx = _H_PRIME_PARENT_CLAMPED[idx]
                seg_vec[..., idx, :] = np.einsum("...nij,nj->...ni", rmat[..., p_idx, :, :], self._seg_anchor[idx])
            if len(self._seg_anchor_r_idx):
                idx = self._seg_anchor_r_idx
                seg_vec[..., idx, :] = np.einsum("...ij,nj->...ni", rmat[..., 0, :, :], self._seg_anchor[idx])
            if len(self._pelvis_rel_idx):
                idx = self._pelvis_rel_idx
                delta = (pos[..., idx, :] - root_pos[..., None, :]) * self._pelvis_scale[idx, None]
                seg_vec[..., idx, :] = delta
                if len(self._pelvis_rel_align_idx):
                    a_idx = self._pelvis_rel_align_idx
                    seg_vec[..., a_idx, :] = np.einsum(
                        "nij,...nj->...ni", self._pelvis_align_rmat[a_idx], seg_vec[..., a_idx, :]
                    )

            scaled[..., 0, :] = root_scaled
            scaled[..., 1, :] = root_scaled + seg_vec[..., 1, :]
            scaled[..., _ARM_IDX, :] = scaled[..., 1:2, :] + seg_vec[..., _ARM_IDX, :]
            scaled[..., _FA_IDX, :] = scaled[..., _ARM_IDX, :] + seg_vec[..., _FA_IDX, :]
            scaled[..., _HAND_IDX, :] = scaled[..., _FA_IDX, :] + seg_vec[..., _HAND_IDX, :]
            if self._all_legs_pelvis_rel:
                scaled[..., 8:14, :] = root_scaled[..., None, :] + seg_vec[..., 8:14, :]
            else:
                scaled[..., _LEG_IDX, :] = root_scaled[..., None, :] + seg_vec[..., _LEG_IDX, :]
                scaled[..., _SHIN_IDX, :] = scaled[..., _LEG_IDX, :] + seg_vec[..., _SHIN_IDX, :]
                scaled[..., _FOOT_IDX, :] = scaled[..., _SHIN_IDX, :] + seg_vec[..., _FOOT_IDX, :]
        else:
            scaled[..., 0, :] = root_scaled
            for i in range(1, 14):
                p = _H_PRIME_PARENT_INDICES[i]
                pm = int(self._pelvis_mode[i])
                if pm:
                    delta = (pos[..., i, :] - root_pos) * self._pelvis_scale[i]
                    if pm == 2:
                        delta = quat_rotate_wxyz(self._pelvis_align_wxyz[i], delta)
                    scaled[..., i, :] = root_scaled + delta
                    continue

                sm = int(self._seg_mode[i])
                if sm == 1:
                    scaled[..., i, :] = scaled[..., p, :] + quat_rotate_wxyz(quat[..., p, :], self._seg_anchor[i])
                elif sm == 2:
                    scaled[..., i, :] = scaled[..., p, :] + quat_rotate_wxyz(quat[..., 0, :], self._seg_anchor[i])
                elif sm == 3:
                    scaled[..., i, :] = root_scaled + quat_rotate_wxyz(quat[..., 0, :], self._seg_anchor[i])
                else:
                    delta_world = pos[..., i, :] - pos[..., p, :]
                    delta_local = quat_rotate_wxyz(quat_conj(quat[..., p, :]), delta_world)
                    aligned_local = quat_rotate_wxyz(self._seg_align_wxyz[i], delta_local * self._seg_scale[i])
                    scaled[..., i, :] = scaled[..., p, :] + quat_rotate_wxyz(quat[..., p, :], aligned_local)

        target_quat_wxyz = quat_norm(quat_mul(quat, self._offset_quat_wxyz))
        target_pos = scaled + quat_rotate_wxyz(target_quat_wxyz, self._offset_pos)
        return target_pos.astype(np.float32), target_quat_wxyz.astype(np.float32)

    def map_global_pose(
        self,
        position_by_name: Mapping[str, np.ndarray],
        quaternion_xyzw_by_name: Mapping[str, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Anchor 1 parity entry point: dict(xyzw) -> ``(pos_14 [14,3] f32, quat_xyzw_14 [14,4] f32)``."""
        missing = [
            name
            for name in ANCHOR1_H_PRIME_LINKS
            if name not in position_by_name or name not in quaternion_xyzw_by_name
        ]
        if missing:
            raise ValueError(f"Global SOMA pose is missing H-prime links: {missing}")
        pos_14 = np.stack([np.asarray(position_by_name[name], dtype=np.float64) for name in ANCHOR1_H_PRIME_LINKS])
        quat_wxyz_14 = np.stack(
            [
                quat_xyzw_to_wxyz(np.asarray(quaternion_xyzw_by_name[name], dtype=np.float64))
                for name in ANCHOR1_H_PRIME_LINKS
            ]
        )
        out_pos, out_quat_wxyz = self.map_soma_arrays(pos_14, quat_wxyz_14)
        return out_pos, quat_wxyz_to_xyzw(out_quat_wxyz).astype(np.float32, copy=False)

    def map_full_body_frame(
        self,
        frame: FullBodyFrame,
        *,
        human_model: str | None = None,
        joint_map: Mapping[str, str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map one EMR :class:`FullBodyFrame` (SOMA, SMPL-X, or custom skeleton) to ``H'``."""
        eff_map = joint_map if joint_map is not None else self._joint_map
        nmap = frame._name_map
        if eff_map is None and nmap is not None and frame._pos_arr is not None and frame._quat_arr is not None:
            c_map, c_hm, c_idx = self._nmap_cache
            if c_map is nmap and c_hm == human_model and c_idx is not None:
                return self.map_soma_arrays(frame._pos_arr[c_idx], frame._quat_arr[c_idx])
            table = _resolve_joint_table(list(nmap), human_model)
            idx_arr = np.array([nmap[table[name]] for name in ANCHOR1_H_PRIME_LINKS], dtype=np.intp)
            self._nmap_cache = (nmap, human_model, idx_arr)
            return self.map_soma_arrays(frame._pos_arr[idx_arr], frame._quat_arr[idx_arr])
        table = _resolve_joint_table(list(frame.joints), human_model, joint_map=eff_map)
        src_names = [table[name] for name in ANCHOR1_H_PRIME_LINKS]
        pose_arr = frame.pose_array(src_names)
        return self.map_soma_arrays(pose_arr[:, :3], pose_arr[:, 3:7])

    def map_motion(
        self,
        motion: HumanMotion,
        *,
        target_fps: float | None = ANCHOR1_FPS,
        source: str = "emr_anchor1_calibrator",
    ) -> Anchor1HPrimeTrajectory:
        """Vectorized conversion of an entire EMR :class:`HumanMotion` into a calibrated 50 Hz ``H'`` trajectory."""
        table = _resolve_joint_table(motion.joint_names, motion.human_model, joint_map=self._joint_map)
        indices = [motion.index(table[name]) for name in ANCHOR1_H_PRIME_LINKS]
        pos_14 = np.asarray(motion.positions[:, indices, :], dtype=np.float64)
        rot_14 = np.asarray(motion.rotations[:, indices, :, :], dtype=np.float64)
        quat_wxyz_14 = np.asarray(matrix_to_quat(rot_14), dtype=np.float64)
        h_pos, h_quat_wxyz = self.map_soma_arrays(pos_14, quat_wxyz_14)
        h_quat_cont = _make_sequence_quat_continuous(h_quat_wxyz.astype(np.float64))
        src_fps = float(motion.fps)
        out_fps = src_fps if target_fps is None else float(target_fps)
        if abs(out_fps - src_fps) > 1e-6 and len(h_pos) > 1:
            h_pos_f64, h_quat_cont = resample_pose_sequence(h_pos.astype(np.float64), h_quat_cont, src_fps, out_fps)
            h_pos = h_pos_f64.astype(np.float32)
        h_quat_wxyz = h_quat_cont.astype(np.float32)
        vr5_pos = np.ascontiguousarray(h_pos[:, ANCHOR1_VR5_INDICES, :], dtype=np.float32)
        vr5_quat = np.ascontiguousarray(h_quat_wxyz[:, ANCHOR1_VR5_INDICES, :], dtype=np.float32)
        return Anchor1HPrimeTrajectory(
            vr5_position=vr5_pos,
            vr5_quaternion_wxyz=vr5_quat,
            h_prime_position=np.ascontiguousarray(h_pos, dtype=np.float32),
            h_prime_quaternion_wxyz=np.ascontiguousarray(h_quat_wxyz, dtype=np.float32),
            fps=out_fps,
            source=source,
            source_fps=src_fps,
        )
