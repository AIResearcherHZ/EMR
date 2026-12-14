"""Shared Anchor 1 constants, joint alias tables, quaternion helpers, and Revo2 slot adapters.

Imports neither ``torch``, ``jax``, ``zmq``, ``onnxruntime``, nor ``mujoco``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from emr.geometry.so3 import matrix_to_quat, quat_slerp
from emr.human.smplx import SMPLX_TO_WORLD
from emr.tasks.teleop.types import normalize_quat_wxyz

ANCHOR1_FPS: float = 50.0
ANCHOR1_DT: float = 1.0 / ANCHOR1_FPS
ANCHOR1_WINDOW_FRAMES: int = 5
ANCHOR1_HEADER_SIZE: int = 1280
ANCHOR1_PROTOCOL_VERSION: int = 5
ANCHOR1_V6_SCALE_MODE: str = "parent_relative_segment_anchor_leg_pelvis_relative"
ANCHOR1_MODEL_HEIGHT_M: float = 1.70
ANCHOR1_HUMAN_SCALED_SCHEMA: str = "soma_sparse_ik_targets_v1"

# Exact 14-link SOMA order used by ArchonRobotics/anchor's HumanToHPrimeMapper and hprime.npz.
ANCHOR1_H_PRIME_LINKS: tuple[str, ...] = (
    "Hips",
    "Chest",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "RightLeg",
    "RightShin",
    "RightFoot",
)

# Exact 5-pose VR-5 subset consumed by the Anchor 1 sparse encoder and ZMQ Protocol v5.
ANCHOR1_VR5_LINKS: tuple[str, ...] = (
    "Hips",
    "LeftHand",
    "RightHand",
    "LeftFoot",
    "RightFoot",
)
ANCHOR1_VR5_INDICES: tuple[int, ...] = tuple(ANCHOR1_H_PRIME_LINKS.index(name) for name in ANCHOR1_VR5_LINKS)

ANCHOR1_H_PRIME_PARENTS: dict[str, str] = {
    "Hips": "",
    "Chest": "Hips",
    "LeftArm": "Chest",
    "LeftForeArm": "LeftArm",
    "LeftHand": "LeftForeArm",
    "RightArm": "Chest",
    "RightForeArm": "RightArm",
    "RightHand": "RightForeArm",
    "LeftLeg": "Hips",
    "LeftShin": "LeftLeg",
    "LeftFoot": "LeftShin",
    "RightLeg": "Hips",
    "RightShin": "RightLeg",
    "RightFoot": "RightShin",
}
_H_PRIME_PARENT_INDICES: tuple[int, ...] = tuple(
    -1 if not ANCHOR1_H_PRIME_PARENTS[name] else ANCHOR1_H_PRIME_LINKS.index(ANCHOR1_H_PRIME_PARENTS[name])
    for name in ANCHOR1_H_PRIME_LINKS
)
_H_PRIME_PARENT_CLAMPED = np.array([max(0, p) for p in _H_PRIME_PARENT_INDICES], dtype=np.intp)
_ARM_IDX = np.array([2, 5], dtype=np.intp)
_FA_IDX = np.array([3, 6], dtype=np.intp)
_HAND_IDX = np.array([4, 7], dtype=np.intp)
_LEG_IDX = np.array([8, 11], dtype=np.intp)
_SHIN_IDX = np.array([9, 12], dtype=np.intp)
_FOOT_IDX = np.array([10, 13], dtype=np.intp)
_H_PRIME_INDEX: dict[str, int] = {name: i for i, name in enumerate(ANCHOR1_H_PRIME_LINKS)}

ANCHOR1_H_PRIME_TO_G1_LINK: dict[str, str] = {
    "Hips": "pelvis",
    "Chest": "torso_link",
    "LeftArm": "left_shoulder_roll_link",
    "LeftForeArm": "left_elbow_link",
    "LeftHand": "left_wrist_yaw_link",
    "RightArm": "right_shoulder_roll_link",
    "RightForeArm": "right_elbow_link",
    "RightHand": "right_wrist_yaw_link",
    "LeftLeg": "left_hip_roll_link",
    "LeftShin": "left_knee_link",
    "LeftFoot": "left_ankle_roll_link",
    "RightLeg": "right_hip_roll_link",
    "RightShin": "right_knee_link",
    "RightFoot": "right_ankle_roll_link",
}

# Exact relevant subset of Anchor 1's Unitree G1 T-pose reference (pos_xyz [m], quat_xyzw).
ANCHOR1_G1_TPOSE: dict[str, tuple[tuple[float, float, float], tuple[float, float, float, float]]] = {
    "pelvis": ((0.0, 0.0, 0.7929999828338623), (0.0, 0.0, 0.0, 1.0)),
    "torso_link": ((-0.003963499795645475, 0.0, 0.8370000123977661), (0.0, 0.0, 0.0, 1.0)),
    "left_shoulder_roll_link": (
        (3.7434892874443904e-07, 0.14056044816970825, 1.0819612741470337),
        (0.7071276903152466, -4.831248224945739e-05, -8.716325828572735e-05, 0.7070862650871277),
    ),
    "left_elbow_link": (
        (0.015818962827324867, 0.324275404214859, 1.088210940361023),
        (0.5000766515731812, 0.49995163083076477, 0.4999534487724304, 0.500019907951355),
    ),
    "left_wrist_yaw_link": (
        (0.00585465831682086, 0.5082777738571167, 1.0901103019714355),
        (0.5000770092010498, 0.4999519884586334, 0.4999538064002991, 0.5000202655792236),
    ),
    "right_shoulder_roll_link": (
        (3.7434165278682485e-07, -0.14055044949054718, 1.0819612741470337),
        (-0.7071276903152466, -4.831248224945739e-05, 8.716325828572735e-05, 0.7070862650871277),
    ),
    "right_elbow_link": (
        (0.015818962827324867, -0.32426539063453674, 1.088210940361023),
        (-0.5000766515731812, 0.49995163083076477, -0.4999534487724304, 0.500019907951355),
    ),
    "right_wrist_yaw_link": (
        (0.00585465831682086, -0.5082677602767944, 1.0901103019714355),
        (-0.5000770092010498, 0.4999519884586334, -0.4999538064002991, 0.5000202655792236),
    ),
    "left_hip_roll_link": (
        (0.0, 0.11645200103521347, 0.6598349809646606),
        (0.0, -0.08733857423067093, 0.0, 0.9961787462234497),
    ),
    "left_knee_link": (
        (-2.3655593395233154e-06, 0.11860090494155884, 0.35370391607284546),
        (0.0, -1.383160252999005e-09, 0.0, 1.0000003576278687),
    ),
    "left_ankle_roll_link": (
        (-2.3646807676414028e-06, 0.11850646138191223, 0.036135148257017136),
        (0.0, -1.3831609191328198e-09, 0.0, 1.0000008344650269),
    ),
    "right_hip_roll_link": (
        (0.0, -0.11645200103521347, 0.6598349809646606),
        (0.0, -0.08733857423067093, 0.0, 0.9961787462234497),
    ),
    "right_knee_link": (
        (-2.3655593395233154e-06, -0.11860090494155884, 0.35370391607284546),
        (0.0, -1.383160252999005e-09, 0.0, 1.0000003576278687),
    ),
    "right_ankle_roll_link": (
        (-2.3646807676414028e-06, -0.11850646138191223, 0.036135148257017136),
        (0.0, -1.3831609191328198e-09, 0.0, 1.0000008344650269),
    ),
}

ANCHOR1_SMPLX_TO_SOMA: dict[str, str] = {
    "pelvis": "Hips",
    "spine3": "Chest",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_wrist": "LeftHand",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_wrist": "RightHand",
    "left_hip": "LeftLeg",
    "left_knee": "LeftShin",
    "left_ankle": "LeftFoot",
    "right_hip": "RightLeg",
    "right_knee": "RightShin",
    "right_ankle": "RightFoot",
    "left_foot": "LeftToeBase",
    "right_foot": "RightToeBase",
}
_SOMA_TO_SMPLX: dict[str, str] = {v: k for k, v in ANCHOR1_SMPLX_TO_SOMA.items()}

# Built-in joint-name presets (canonical Anchor 1 SOMA link -> source ecosystem joint name)
# for automatic skeleton resolution across mocap & XR ecosystems.
ANCHOR1_JOINT_PRESETS: dict[str, dict[str, str]] = {
    "soma": {name: name for name in ANCHOR1_H_PRIME_LINKS},
    "smplx": {soma: _SOMA_TO_SMPLX[soma] for soma in ANCHOR1_H_PRIME_LINKS},
    "openxr": {
        "Hips": "XR_BODY_JOINT_HIPS",
        "Chest": "XR_BODY_JOINT_CHEST",
        "LeftArm": "XR_BODY_JOINT_LEFT_ARM_UPPER",
        "LeftForeArm": "XR_BODY_JOINT_LEFT_ARM_LOWER",
        "LeftHand": "XR_BODY_JOINT_LEFT_HAND_WRIST",
        "RightArm": "XR_BODY_JOINT_RIGHT_ARM_UPPER",
        "RightForeArm": "XR_BODY_JOINT_RIGHT_ARM_LOWER",
        "RightHand": "XR_BODY_JOINT_RIGHT_HAND_WRIST",
        "LeftLeg": "XR_BODY_JOINT_LEFT_UPPER_LEG",
        "LeftShin": "XR_BODY_JOINT_LEFT_LOWER_LEG",
        "LeftFoot": "XR_BODY_JOINT_LEFT_FOOT_ANKLE",
        "RightLeg": "XR_BODY_JOINT_RIGHT_UPPER_LEG",
        "RightShin": "XR_BODY_JOINT_RIGHT_LOWER_LEG",
        "RightFoot": "XR_BODY_JOINT_RIGHT_FOOT_ANKLE",
    },
    "xsens": {
        "Hips": "Pelvis",
        "Chest": "T8",
        "LeftArm": "LeftUpperArm",
        "LeftForeArm": "LeftForeArm",
        "LeftHand": "LeftHand",
        "RightArm": "RightUpperArm",
        "RightForeArm": "RightForeArm",
        "RightHand": "RightHand",
        "LeftLeg": "LeftUpperLeg",
        "LeftShin": "LeftLowerLeg",
        "LeftFoot": "LeftFoot",
        "RightLeg": "RightUpperLeg",
        "RightShin": "RightLowerLeg",
        "RightFoot": "RightFoot",
    },
    "optitrack": {
        "Hips": "Hip",
        "Chest": "Chest",
        "LeftArm": "LUArm",
        "LeftForeArm": "LFArm",
        "LeftHand": "LHand",
        "RightArm": "RUArm",
        "RightForeArm": "RFArm",
        "RightHand": "RHand",
        "LeftLeg": "LThigh",
        "LeftShin": "LShin",
        "LeftFoot": "LFoot",
        "RightLeg": "RThigh",
        "RightShin": "RShin",
        "RightFoot": "RFoot",
    },
    "mixamo": {
        "Hips": "mixamorig:Hips",
        "Chest": "mixamorig:Spine2",
        "LeftArm": "mixamorig:LeftArm",
        "LeftForeArm": "mixamorig:LeftForeArm",
        "LeftHand": "mixamorig:LeftHand",
        "RightArm": "mixamorig:RightArm",
        "RightForeArm": "mixamorig:RightForeArm",
        "RightHand": "mixamorig:RightHand",
        "LeftLeg": "mixamorig:LeftUpLeg",
        "LeftShin": "mixamorig:LeftLeg",
        "LeftFoot": "mixamorig:LeftFoot",
        "RightLeg": "mixamorig:RightUpLeg",
        "RightShin": "mixamorig:RightLeg",
        "RightFoot": "mixamorig:RightFoot",
    },
}

# Revo2 6-DoF motor slot order consumed by Anchor 1's run_revo2_bridge.py.
ANCHOR1_REVO2_SLOT_NAMES: tuple[str, ...] = (
    "thumb_flex",
    "thumb_rot",
    "index",
    "middle",
    "ring",
    "pinky",
)
# Permutation from EMR's brainco_revo2 actuated joint order
# [thumb_metacarpal, thumb_proximal, index, middle, ring, pinky] -> Anchor 1 slot order.
ANCHOR1_REVO2_EMR_JOINT_INDICES: tuple[int, ...] = (1, 0, 2, 3, 4, 5)
# Mimic-bounded upper joint limits (rad) of EMR's brainco_revo2 URDF in Anchor 1 slot order.
ANCHOR1_REVO2_UPPER_LIMITS: tuple[float, ...] = (
    1.0472,
    1.55334,
    1.41,
    1.33620363,
    1.35221246,
    1.33199843,
)
# Uncoupled vendor URDF upper limits (rad) in Anchor 1 slot order (for exact vendor parity if desired).
ANCHOR1_REVO2_VENDOR_UPPER_LIMITS: tuple[float, ...] = (
    1.0472,
    1.55334,
    1.41,
    1.41,
    1.41,
    1.41,
)

_FIXED_ANCHOR_JOINTS = frozenset({"LeftArm", "RightArm"})
_PELVIS_RELATIVE_LEG_JOINTS = frozenset(
    {"LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"}
)
_SEGMENT_MODES = frozenset(
    {
        "parent_relative_segment",
        "parent_relative_segment_anchor",
        "parent_relative_segment_anchor_root_oriented",
        "parent_relative_segment_pelvis_anchor",
        "parent_relative_segment_anchor_leg_pelvis_relative",
        "parent_relative_segment_anchor_arm_leg_pelvis_relative",
        "parent_relative_segment_anchor_arm_pelvis_relative",
        "parent_relative_segment_anchor_arm_pelvis_relative_aligned",
    }
)
_PELVIS_RELATIVE_SEGMENT_MODES = frozenset(
    {
        "parent_relative_segment_anchor_leg_pelvis_relative",
        "parent_relative_segment_anchor_arm_leg_pelvis_relative",
        "parent_relative_segment_anchor_arm_pelvis_relative",
        "parent_relative_segment_anchor_arm_pelvis_relative_aligned",
    }
)
_ALIGNED_PELVIS_RELATIVE_SEGMENT_MODES = frozenset(
    {"parent_relative_segment_anchor_arm_pelvis_relative_aligned"}
)

_REST_CANONICAL_QUAT_WXYZ: np.ndarray = np.asarray(matrix_to_quat(SMPLX_TO_WORLD), dtype=np.float64)


# --------------------------------------------------------------------------- quaternion & geometry helpers


def quat_wxyz_to_xyzw(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` quaternion(s) from EMR ``wxyz`` order to ``xyzw`` order."""
    arr = np.asarray(quat_wxyz)
    return np.ascontiguousarray(arr[..., [1, 2, 3, 0]])


def quat_xyzw_to_wxyz(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` quaternion(s) from ``xyzw`` order to EMR ``wxyz`` order."""
    arr = np.asarray(quat_xyzw)
    return np.ascontiguousarray(arr[..., [3, 0, 1, 2]])


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def quat_rotate_wxyz(quat_wxyz: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate 3D vector(s) ``(..., 3)`` by unit quaternion(s) ``(..., 4)`` in ``wxyz`` order."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    v = np.asarray(vector, dtype=np.float64)
    q_xyz = q[..., 1:4]
    q_w = q[..., 0:1]
    twice_cross = 2.0 * _cross3(q_xyz, v)
    return v + q_w * twice_cross + _cross3(q_xyz, twice_cross)


def _quat_from_to_wxyz(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    src = np.array(source, dtype=np.float64, copy=True)
    dst = np.array(target, dtype=np.float64, copy=True)
    src /= float(np.linalg.norm(src))
    dst /= float(np.linalg.norm(dst))
    dot = float(np.clip(np.dot(src, dst), -1.0, 1.0))
    if dot < -1.0 + 1e-8:
        basis = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(src)))]
        axis = np.cross(src, basis)
        axis /= float(np.linalg.norm(axis))
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    cross = np.cross(src, dst)
    return normalize_quat_wxyz(np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float64))


def align_quat_hemisphere(quat_wxyz: np.ndarray, ref_quat_wxyz: np.ndarray) -> np.ndarray:
    """Flip quaternion signs where ``dot(q, ref) < 0`` to maintain smooth hemisphere continuity."""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    ref = np.asarray(ref_quat_wxyz, dtype=np.float64)
    dot = np.sum(q * ref, axis=-1, keepdims=True)
    return np.where(dot < 0.0, -q, q)


def _g1_tpose_pos(name: str) -> np.ndarray:
    return np.asarray(ANCHOR1_G1_TPOSE[ANCHOR1_H_PRIME_TO_G1_LINK[name]][0], dtype=np.float64)


def _g1_tpose_quat_wxyz(name: str) -> np.ndarray:
    q_xyzw = np.asarray(ANCHOR1_G1_TPOSE[ANCHOR1_H_PRIME_TO_G1_LINK[name]][1], dtype=np.float64)
    return normalize_quat_wxyz(quat_xyzw_to_wxyz(q_xyzw))


def _resolve_joint_table(
    joint_names: Sequence[str],
    human_model: str | None = None,
    *,
    joint_map: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return ``soma_name -> source_joint_name`` for SOMA, SMPL-X, presets, or a custom ``joint_map``.

    ``joint_map`` may be passed either as ``{canonical_soma_name: source_name}`` or
    ``{source_name: canonical_soma_name}``; both directions are detected automatically.
    """
    name_set = set(joint_names)
    if joint_map is not None:
        h_prime_set = set(ANCHOR1_H_PRIME_LINKS)
        forward = {k: v for k, v in joint_map.items() if k in h_prime_set and v in name_set}
        if forward:
            return forward
        reverse = {v: k for k, v in joint_map.items() if v in h_prime_set and k in name_set}
        if reverse:
            return reverse
        raise ValueError(
            "Custom joint_map matched none of the provided joint names; "
            f"sample_joints={list(joint_names)[:6]}, map_keys={list(joint_map)[:6]}"
        )

    if human_model is not None:
        preset = ANCHOR1_JOINT_PRESETS.get(human_model.lower())
        if preset is not None:
            return {soma: src for soma, src in preset.items() if src in name_set}
        raise ValueError(
            f"Unsupported human_model preset {human_model!r}; expected one of {sorted(ANCHOR1_JOINT_PRESETS)}"
        )

    # Auto-detect best matching preset (prefer SOMA and SMPL-X first for exact parity).
    best_table: dict[str, str] = {}
    for preset_name in ("soma", "smplx", "xsens", "openxr", "optitrack", "mixamo"):
        preset = ANCHOR1_JOINT_PRESETS[preset_name]
        matched = {soma: src for soma, src in preset.items() if src in name_set}
        if len(matched) == len(ANCHOR1_H_PRIME_LINKS):
            return matched
        if len(matched) > len(best_table):
            best_table = matched

    if best_table and "Hips" in best_table:
        return best_table
    raise ValueError(
        "Unable to infer skeleton naming (pass human_model or joint_map); "
        f"human_model={human_model!r}, sample_joints={list(joint_names)[:6]}"
    )


# --------------------------------------------------------------------------- sequence & metric helpers


def select_anchor1_vr5(
    h_prime_position: np.ndarray, h_prime_quaternion_wxyz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Select the 5 Anchor 1 VR-5 links ``(Hips, LeftHand, RightHand, LeftFoot, RightFoot)`` from 14-link ``H'``."""
    pos = np.asarray(h_prime_position, dtype=np.float32)
    quat = np.asarray(h_prime_quaternion_wxyz, dtype=np.float32)
    if pos.shape[-2:] != (14, 3) or quat.shape[-2:] != (14, 4) or pos.shape[:-2] != quat.shape[:-2]:
        raise ValueError(f"Expected (..., 14, 3) and (..., 14, 4) H-prime arrays, got {pos.shape} and {quat.shape}")
    vr5_pos = np.ascontiguousarray(pos[..., ANCHOR1_VR5_INDICES, :], dtype=np.float32)
    vr5_quat = normalize_quat_wxyz(quat[..., ANCHOR1_VR5_INDICES, :]).astype(np.float32)
    return vr5_pos, vr5_quat


def _make_sequence_quat_continuous(quats_wxyz: np.ndarray) -> np.ndarray:
    out = np.asarray(quats_wxyz, dtype=np.float64).copy()
    if out.shape[0] <= 1:
        return out
    for t in range(1, out.shape[0]):
        dots = np.sum(out[t] * out[t - 1], axis=-1, keepdims=True)
        out[t] = np.where(dots < 0.0, -out[t], out[t])
    return out


def resample_pose_sequence(
    positions: np.ndarray,
    quaternions_wxyz: np.ndarray,
    source_fps: float,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample ``(T, L, 3)`` positions (linear) and ``(T, L, 4)`` wxyz quaternions (SLERP) to ``target_fps``."""
    if source_fps <= 0.0 or target_fps <= 0.0:
        raise ValueError("source_fps and target_fps must be positive")
    pos = np.asarray(positions, dtype=np.float64)
    quat = normalize_quat_wxyz(np.asarray(quaternions_wxyz, dtype=np.float64))
    n_src = pos.shape[0]
    if n_src <= 1 or abs(source_fps - target_fps) <= 1e-9:
        return pos.copy(), quat.copy()
    duration = (n_src - 1) / float(source_fps)
    n_dst = max(2, int(round(duration * float(target_fps))) + 1)
    src_idx = np.linspace(0.0, float(n_src - 1), n_dst, dtype=np.float64)
    i0 = np.floor(src_idx).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_src - 1)
    alpha = (src_idx - i0)[:, None, None]
    out_pos = (1.0 - alpha) * pos[i0] + alpha * pos[i1]
    out_quat = np.asarray(quat_slerp(quat[i0], quat[i1], alpha), dtype=np.float64)
    return out_pos, _make_sequence_quat_continuous(out_quat)


def relocate_sparse_window(
    position_window: np.ndarray,
    robot_root_pos: np.ndarray,
    *,
    anchor_index: int = 0,
) -> np.ndarray:
    """Apply Anchor 1 ``re-locate`` alignment (Eq. 5 of ``arXiv:2611.00193``).

    Translates the entire reference window ``[W, 5, 3]`` by
    ``robot_root_pos - position_window[anchor_index, 0]`` so the anchor root coincides with the
    robot's current root while preserving inter-body geometry and step displacement.
    """
    pos = np.asarray(position_window, dtype=np.float64)
    root = np.asarray(robot_root_pos, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[1:] != (5, 3):
        raise ValueError(f"Expected position_window shape (W, 5, 3), got {pos.shape}")
    if root.shape != (3,) or not np.isfinite(root).all():
        raise ValueError(f"Expected finite robot_root_pos (3,), got {root.shape}")
    shift = root - pos[anchor_index, 0]
    return (pos + shift[None, None, :]).astype(position_window.dtype, copy=False)


def compute_unit_pdv(
    human_wrist_pos: np.ndarray,
    human_shoulder_pos: np.ndarray,
    human_chest_rot: np.ndarray,
    target_wrist_pos: np.ndarray,
    target_shoulder_pos: np.ndarray,
    *,
    human_arm_length: float | None = None,
    target_arm_length: float | None = None,
    window_size: int = 25,
    lags: Sequence[int] = (1, 2, 4, 8, 12),
    tau: float = 0.05,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute Anchor 1's unit-PDV wrist directional fidelity metric (Eq. 9-12, ``arXiv:2611.00193``).

    Lower is better (0.0 means exact directional match in chest-local normalized wrist trajectories).
    """
    hw = np.asarray(human_wrist_pos, dtype=np.float64)
    hs = np.asarray(human_shoulder_pos, dtype=np.float64)
    hc = np.asarray(human_chest_rot, dtype=np.float64)
    tw = np.asarray(target_wrist_pos, dtype=np.float64)
    ts = np.asarray(target_shoulder_pos, dtype=np.float64)
    n_frames = hw.shape[0]
    if not (hw.shape == hs.shape == tw.shape == ts.shape == (n_frames, 3) and hc.shape == (n_frames, 3, 3)):
        raise ValueError("Mismatched trajectory shapes for compute_unit_pdv")
    if n_frames < 2:
        raise ValueError("compute_unit_pdv requires at least 2 frames")

    h_rel = hw - hs
    t_rel = tw - ts
    l_h = (
        float(human_arm_length)
        if human_arm_length is not None
        else max(float(np.median(np.linalg.norm(h_rel, axis=-1))), eps)
    )
    l_t = (
        float(target_arm_length)
        if target_arm_length is not None
        else max(float(np.median(np.linalg.norm(t_rel, axis=-1))), eps)
    )

    q_h = np.einsum("tji,tj->ti", hc, h_rel) / l_h
    q_t = np.einsum("tji,tj->ti", hc, t_rel) / l_t

    win = min(int(window_size), n_frames)
    valid_lags = [int(k) for k in lags if 1 <= int(k) < win]
    if not valid_lags:
        valid_lags = [1]

    window_scores: list[float] = []
    for start in range(n_frames - win + 1):
        qh_w = q_h[start : start + win]
        qt_w = q_t[start : start + win]
        lag_means: list[float] = []
        for lag in valid_lags:
            dh = qh_w[lag:] - qh_w[:-lag]
            dt = qt_w[lag:] - qt_w[:-lag]
            nh = np.linalg.norm(dh, axis=-1)
            nt = np.linalg.norm(dt, axis=-1)
            uh = dh / np.maximum(nh, eps)[:, None]
            ut = dt / np.maximum(nt, eps)[:, None]
            w_h = (nh * nh) / (nh * nh + tau * tau)
            err = w_h * np.sum((ut - uh) ** 2, axis=-1)
            lag_means.append(float(np.mean(err)))
        window_scores.append(float(np.mean(lag_means)))

    scores_arr = np.asarray(window_scores, dtype=np.float64)
    return {
        "mean": float(np.mean(scores_arr)),
        "p95": float(np.percentile(scores_arr, 95.0)),
        "max": float(np.max(scores_arr)),
        "window_scores": scores_arr,
        "q_human": q_h,
        "q_target": q_t,
    }


# --------------------------------------------------------------------------- BrainCo Revo2 slot adapter


def revo2_joints_to_anchor1_slots(
    joint_pos: np.ndarray,
    *,
    upper_limits: Sequence[float] = ANCHOR1_REVO2_UPPER_LIMITS,
) -> np.ndarray:
    """Convert EMR ``brainco_revo2`` actuated angles ``(..., 6)`` to Anchor 1 ``[0, 1]`` Revo2 motor slots.

    EMR's URDF joint order is ``[thumb_metacarpal, thumb_proximal, index, middle, ring, pinky]``;
    Anchor 1's ``left_hand_revo2`` / ``right_hand_revo2`` motor slot order is
    ``[thumb_flex, thumb_rot, index, middle, ring, pinky]``.
    """
    q = np.asarray(joint_pos, dtype=np.float64)
    if q.shape[-1] != 6 or not np.isfinite(q).all():
        raise ValueError(f"Expected finite (..., 6) brainco_revo2 joint angles, got {q.shape}")
    limits = np.asarray(upper_limits, dtype=np.float64)
    if limits.shape != (6,) or np.any(limits <= 0.0):
        raise ValueError(f"upper_limits must be 6 positive floats, got {limits.shape}")
    reordered = q[..., list(ANCHOR1_REVO2_EMR_JOINT_INDICES)]
    return np.clip(reordered / limits, 0.0, 1.0).astype(np.float32)


def anchor1_slots_to_revo2_joints(
    slots: np.ndarray,
    *,
    upper_limits: Sequence[float] = ANCHOR1_REVO2_UPPER_LIMITS,
) -> np.ndarray:
    """Inverse of :func:`revo2_joints_to_anchor1_slots`: Anchor 1 ``[0, 1]`` slots -> EMR ``brainco_revo2`` angles."""
    s = np.asarray(slots, dtype=np.float64)
    if s.shape[-1] != 6 or not np.isfinite(s).all():
        raise ValueError(f"Expected finite (..., 6) Anchor 1 Revo2 slots, got {s.shape}")
    limits = np.asarray(upper_limits, dtype=np.float64)
    if limits.shape != (6,) or np.any(limits <= 0.0):
        raise ValueError(f"upper_limits must be 6 positive floats, got {limits.shape}")
    angles_slot_order = np.clip(s, 0.0, 1.0) * limits
    # Inverse permutation of (1, 0, 2, 3, 4, 5) is itself (1, 0, 2, 3, 4, 5).
    return np.ascontiguousarray(angles_slot_order[..., list(ANCHOR1_REVO2_EMR_JOINT_INDICES)], dtype=np.float64)
