"""Whole-body locomotion retargeting on frax differential IK.

A human body motion (:class:`~extreme_motion_retargeting.human.body.HumanMotion`; SOMA by default,
SMPL-X with hands as well) is retargeted to a humanoid (Unitree G1, H2) by a config-driven frax engine: per-frame
link position / orientation targets from the human joints, scaled per subject to the robot,
joint limits, a floor CBF on the robot's collision spheres and foot support points, a no-slip
stance task, optional self-collision avoidance, and ElastiQP differential IK steps (two per frame
by default), batched over CPU devices.

* :mod:`.config`: the JSON IK configs (``configs/locomotion/<human>_to_<robot>.json``);
* :mod:`.engine`: :class:`LocomotionRetargeter` (imports JAX; loaded lazily);
* :mod:`.constraints`: the frax constraints and tasks the engine adds (link-pair self-collision,
  floor points, no-slip, several IK steps per frame);
* :mod:`.arms`: arm rotation targets from the bones and the elbow plane;
* :mod:`.offsets`: rotation offsets between human joint frames and robot links;
* :mod:`.postfilter`: the optional output smoothing (:func:`smooth_trajectory`,
  :meth:`LocomotionRetargeter.smooth`; off by default);
* :mod:`.result`: :class:`LocomotionResult` and its ``.npz`` files.

Example::

    from extreme_motion_retargeting.human.soma import load_soma_npz
    from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

    motion = load_soma_npz("data/datasets/locomotion/100style_soma/Akimbo_FW.npz")
    result = LocomotionRetargeter("unitree_g1").retarget(motion)   # soma -> unitree_g1; q: [T, 7 + 29]
    result.save("outputs/locomotion/Akimbo_FW.npz")
"""

from __future__ import annotations

from typing import Any

from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.tasks.locomotion.config import (
    FrameSpec,
    LocomotionConfig,
    load_locomotion_config,
)
from extreme_motion_retargeting.tasks.locomotion.postfilter import smooth_trajectory
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

_LAZY = {
    "LocomotionRetargeter": "extreme_motion_retargeting.tasks.locomotion.engine",
    "ClipParams": "extreme_motion_retargeting.tasks.locomotion.engine",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'extreme_motion_retargeting.tasks.locomotion' has no attribute {name!r}")


__all__ = [
    "FrameSpec",
    "HumanMotion",
    "LocomotionConfig",
    "LocomotionResult",
    "load_locomotion_config",
    "smooth_trajectory",
    *_LAZY,
]
