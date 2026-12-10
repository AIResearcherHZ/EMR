"""Streaming teleoperation foundation: domain types, causal filters, and derived configs."""

from __future__ import annotations

import importlib
from typing import Any

from emr.tasks.teleop.config import (
    DexterousTeleopConfig,
    FrameRole,
    HAND_KEYPOINT_SPECS,
    HYBRID_DEXTEROUS_INPUT_FILTER,
    HYBRID_LOCOMOTION_INPUT_FILTER,
    HandKeypointSpec,
    LOCOMOTION_FOOT_ROT_CUTOFF_HZ,
    LOCOMOTION_SUBSTEPS,
    LocomotionTeleopConfig,
    ROBUST_DEXTEROUS_INPUT_FILTER,
    ROBUST_LOCOMOTION_INPUT_FILTER,
    SHIPPED_DEXTEROUS_ROBOTS,
    SHIPPED_LOCOMOTION_ROBOTS,
    TeleopFrameSpec,
    classify_frame_role,
    load_dexterous_teleop_config,
    load_locomotion_teleop_config,
)
from emr.tasks.teleop.filters import (
    HAND_KEYPOINT_KALMAN,
    CausalCVKalmanFilter,
    CausalJointLimiter,
    CausalPoseFilter,
    CausalPositionGate,
    CausalSE3KalmanFilter,
    CausalSO3ESKF,
    CausalSO3Filter,
    OneEuroFilter,
    SE3KalmanParams,
    lowpass_alpha,
    quat_slerp_step,
    soft_deadzone_gain,
)
from emr.tasks.teleop.types import (
    FIVE_POINT_JOINTS,
    FOUR_POINT_JOINTS,
    CalibrationData,
    DexterousStepResult,
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    HandInputMode,
    HandSide,
    HandTeleopFrame,
    LatencyStats,
    LocomotionStepResult,
    Pose,
    TeleopMode,
    normalize_quat_wxyz,
)

_LAZY = {
    "LocomotionTeleopRetargeter": "emr.tasks.teleop.locomotion",
    "DexterousTeleopRetargeter": "emr.tasks.teleop.dexterous",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'emr.tasks.teleop' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)


__all__ = [
    "CalibrationData",
    "CausalCVKalmanFilter",
    "CausalJointLimiter",
    "CausalPoseFilter",
    "CausalPositionGate",
    "CausalSE3KalmanFilter",
    "CausalSO3ESKF",
    "CausalSO3Filter",
    "DexterousStepResult",
    "DexterousTeleopConfig",
    "FIVE_POINT_JOINTS",
    "FOUR_POINT_JOINTS",
    "FivePointFrame",
    "FourPointFrame",
    "FrameRole",
    "FullBodyFrame",
    "HAND_KEYPOINT_KALMAN",
    "HAND_KEYPOINT_SPECS",
    "HYBRID_DEXTEROUS_INPUT_FILTER",
    "HYBRID_LOCOMOTION_INPUT_FILTER",
    "HandInputMode",
    "HandKeypointSpec",
    "HandSide",
    "HandTeleopFrame",
    "LOCOMOTION_FOOT_ROT_CUTOFF_HZ",
    "LOCOMOTION_SUBSTEPS",
    "LatencyStats",
    "LocomotionStepResult",
    "LocomotionTeleopConfig",
    "OneEuroFilter",
    "Pose",
    "ROBUST_DEXTEROUS_INPUT_FILTER",
    "ROBUST_LOCOMOTION_INPUT_FILTER",
    "SE3KalmanParams",
    "SHIPPED_DEXTEROUS_ROBOTS",
    "SHIPPED_LOCOMOTION_ROBOTS",
    "TeleopFrameSpec",
    "TeleopMode",
    "classify_frame_role",
    "load_dexterous_teleop_config",
    "load_locomotion_teleop_config",
    "lowpass_alpha",
    "normalize_quat_wxyz",
    "quat_slerp_step",
    "soft_deadzone_gain",
    *_LAZY,
]
