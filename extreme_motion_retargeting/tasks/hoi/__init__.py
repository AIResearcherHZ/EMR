"""Whole-body human-object interaction (HOI) retargeting with hand pose: the shared base.

A whole-body human demonstration with an object (SMPL-X body with both MANO hands, the object mesh
and its 6-DoF poses, the table) is retargeted to a humanoid with a dexterous hand on each wrist
(``unitree_g1_sharpa_wave``: :mod:`extreme_motion_retargeting.robots.hoi_robot`).

This package holds what every HOI method shares, so that methods can be compared:

* :class:`HOIInput` (one clip; GRAB: :func:`extreme_motion_retargeting.datasets.grab_hoi.load_grab_hoi`)
  and :class:`HOIResult` (a robot trajectory and the object it handles, with its stored format);
* a method registry (:data:`METHODS`, :func:`register_method`, :func:`get_method`): a method is a class
  ``Method(robot: str, config: dict)`` with ``retarget(clip: HOIInput) -> HOIResult`` that fills
  ``timing["solve_s"]`` with its solve-only time;
* :class:`HOIRetargeter`, which runs a registered method;
* the HOI cascade (:mod:`~extreme_motion_retargeting.tasks.hoi.pipeline`, registered as
  ``"hand_first"``): floating dexterous hands decide contact in the object frame, the whole body then
  follows the palms; ``"hand_first_fast"`` runs it with the faster settings of
  :meth:`~extreme_motion_retargeting.tasks.hoi.config.HOIConfig.fast`;
* the two-stage HOI solver (:mod:`~extreme_motion_retargeting.tasks.hoi.two_stage`, registered as
  ``"two_stage"``, alias ``"arch_b"``): a wrist-feasible hand plan in the object frame, one body solve
  with the held object as a link, and fingers refit at the achieved palms;
* the reference method ``decoupled`` (:mod:`~extreme_motion_retargeting.tasks.hoi.decoupled`): the
  locomotion solve for the body and the dexterous floating-hand solve for the fingers, without
  coupling (the paper's ablation with body and hands solved independently);
* scene helpers (:mod:`~extreme_motion_retargeting.tasks.hoi.scene`).

The evaluator is :mod:`extreme_motion_retargeting.eval.hoi`.
"""

from __future__ import annotations

import importlib
from typing import Any

from extreme_motion_retargeting.tasks.hoi.types import RESULT_FORMAT, SIDES, HOIInput, HOIResult, ObjectPart

DEFAULT_ROBOT = "unitree_g1_sharpa_wave"
# humanoids with a dexterous hand on each wrist (robots/hoi_robot.py)
HOI_ROBOTS: tuple[str, ...] = ("unitree_g1_sharpa_wave", "unitree_g1_dex5", "unitree_h2_sharpa_wave", "unitree_h2_dex5",
                               "roboparty_rp1_rp_hand")

# robots ``decoupled`` is built and run for (it takes the body and the hand from the robot config)
DECOUPLED_ROBOTS: tuple[str, ...] = (DEFAULT_ROBOT, "roboparty_rp1_rp_hand")

# method name -> "module:Class" (imported on use, so a method's dependencies load only when it runs)
METHODS: dict[str, str] = {
    "arch_b": "extreme_motion_retargeting.tasks.hoi.two_stage:TwoStagePipeline",  # alias of "two_stage"
    "decoupled": "extreme_motion_retargeting.tasks.hoi.decoupled:DecoupledMethod",
    "hand_first": "extreme_motion_retargeting.tasks.hoi.pipeline:HOIPipeline",
    "hand_first_fast": "extreme_motion_retargeting.tasks.hoi.pipeline:HOIFastPipeline",
    "two_stage": "extreme_motion_retargeting.tasks.hoi.two_stage:TwoStagePipeline",
}


def register_method(name: str, target: str) -> None:
    """Register a method class by its import path ``"package.module:Class"``."""
    if ":" not in target:
        raise ValueError("target must be 'module:Class'")
    METHODS[name] = target


def get_method(name: str) -> type:
    """The class of a registered method."""
    try:
        target = METHODS[name]
    except KeyError:
        raise KeyError(f"unknown HOI method {name!r}; registered: {sorted(METHODS)}") from None
    module, _, cls = target.partition(":")
    return getattr(importlib.import_module(module), cls)


class HOIRetargeter:
    """Run a registered HOI method.

    Args:
        robot: humanoid-with-hands registry key, one of :data:`HOI_ROBOTS` (default
            ``unitree_g1_sharpa_wave``; ``decoupled`` is built for :data:`DECOUPLED_ROBOTS`).
        hands: the end effector per side (informational; must match the robot's).
        human_model: ``"smplx"``.
        config: method settings (passed to the method).
        method: registry key (default ``"hand_first"``).
    """

    def __init__(self, robot: str = DEFAULT_ROBOT, hands: dict[str, str] | None = None, human_model: str = "smplx",
                 config: dict[str, Any] | None = None, method: str = "hand_first") -> None:
        self.robot = robot
        self.hands = dict(hands or {})
        self.human_model = human_model
        self.config = dict(config or {})
        self.method_name = method
        self._method: Any = None

    @property
    def method(self) -> Any:
        if self._method is None:
            self._method = get_method(self.method_name)(self.robot, self.config)
        return self._method

    def retarget(self, clip: HOIInput) -> HOIResult:
        if self.human_model != clip.human_model:
            raise ValueError(f"retargeter is for {self.human_model}, clip is {clip.human_model}")
        if self.robot not in HOI_ROBOTS:
            raise NotImplementedError(f"HOI retargeting to {self.robot}: a robot with hands is needed, one of {HOI_ROBOTS}")
        if self.robot not in DECOUPLED_ROBOTS and self.method_name == "decoupled":
            raise NotImplementedError(f"HOI retargeting to {self.robot}: decoupled is built for {DECOUPLED_ROBOTS}")
        return self.method.retarget(clip)


__all__ = ["DECOUPLED_ROBOTS", "DEFAULT_ROBOT", "HOI_ROBOTS", "METHODS", "RESULT_FORMAT", "SIDES", "HOIInput", "HOIResult", "HOIRetargeter", "ObjectPart",
           "get_method", "register_method"]
