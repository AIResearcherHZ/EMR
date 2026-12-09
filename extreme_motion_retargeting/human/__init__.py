"""Human side: hand sequences and semantic regions (dexterous task), whole-body motions (SMPL-X, SOMA)."""

from __future__ import annotations

import importlib
from typing import Any

from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import (
    BONES,
    FINGER_REGIONS,
    FINGERS,
    KEYPOINT_NAMES,
    PALM_REGIONS,
    REGION_INDEX,
    REGIONS,
    SEGMENTS,
    TIP_KEYPOINTS,
    region_bounding_keypoints,
)

_LAZY = {
    "SyntheticEpisode": "synthetic",
    "make_episode": "synthetic",
    "PRESETS": "synthetic",
    "ManoAdapter": "mano",
    "SMPLXParams": "smplx",
    "load_smplx_npz": "smplx",
    "smplx_motion": "smplx",
    "load_soma_npz": "soma",
    "load_motion_npz": "soma",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(f"extreme_motion_retargeting.human.{_LAZY[name]}"), name)
    raise AttributeError(f"module 'extreme_motion_retargeting.human' has no attribute {name!r}")


__all__ = [
    "BONES",
    "FINGERS",
    "FINGER_REGIONS",
    "HumanHandSequence",
    "HumanMotion",
    "KEYPOINT_NAMES",
    "PALM_REGIONS",
    "REGIONS",
    "REGION_INDEX",
    "SEGMENTS",
    "TIP_KEYPOINTS",
    "region_bounding_keypoints",
    *_LAZY,
]
