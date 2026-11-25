"""Human side: hand sequences and semantic regions (dexterous task), whole-body motions (SMPL-X, SOMA).

``regions``, ``hand`` and ``body`` are imported eagerly; the synthetic generator, the optional
MANO adapter and the SMPL-X loaders (torch, smplx) are loaded lazily on first attribute access.
"""

from __future__ import annotations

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
    "SyntheticEpisode": "extreme_motion_retargeting.human.synthetic",
    "make_episode": "extreme_motion_retargeting.human.synthetic",
    "PRESETS": "extreme_motion_retargeting.human.synthetic",
    "ManoAdapter": "extreme_motion_retargeting.human.mano",
    "SMPLXParams": "extreme_motion_retargeting.human.smplx",
    "load_smplx_npz": "extreme_motion_retargeting.human.smplx",
    "smplx_motion": "extreme_motion_retargeting.human.smplx",
    "load_soma_npz": "extreme_motion_retargeting.human.soma",
    "load_motion_npz": "extreme_motion_retargeting.human.soma",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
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
