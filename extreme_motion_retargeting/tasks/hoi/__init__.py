"""Whole-body human-object interaction (HOI) retargeting with hand pose: the shared base.

A whole-body human demonstration with an object (SMPL-X body with both MANO hands, the object and its poses, the table)
is retargeted to a humanoid with a dexterous hand on each wrist (:data:`HOI_ROBOTS`). This package holds what every HOI
method shares: :class:`HOIInput` (one clip) and :class:`HOIResult` (a robot trajectory and the object it handles, with
its stored format); the method registry (:data:`METHODS`, :func:`register_method`, :func:`get_method`): a method is a
class ``Method(robot, config)`` with ``retarget(clip) -> HOIResult`` that fills ``timing["solve_s"]`` with its
solve-only time; and :class:`HOIRetargeter`, which runs a registered method (``hand_first`` by default)."""

from __future__ import annotations

import importlib
from typing import Any

from extreme_motion_retargeting.tasks.hoi.types import RESULT_FORMAT, SIDES, HOIInput, HOIResult, ObjectPart

DEFAULT_ROBOT = "unitree_g1_sharpa_wave"
HOI_ROBOTS: tuple[str, ...] = (
    "unitree_g1_sharpa_wave",
    "unitree_g1_dex5",
    "unitree_h2_sharpa_wave",
    "unitree_h2_dex5",
    "roboparty_rp1_rp_hand",
)
DECOUPLED_ROBOTS: tuple[str, ...] = (DEFAULT_ROBOT, "roboparty_rp1_rp_hand")
METHODS: dict[str, str] = {
    "arch_b": "extreme_motion_retargeting.tasks.hoi.two_stage:TwoStagePipeline",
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
    if name not in METHODS:
        raise KeyError(f"unknown HOI method {name!r}; registered: {sorted(METHODS)}")
    module, _, cls = METHODS[name].partition(":")
    return getattr(importlib.import_module(module), cls)


class HOIRetargeter:
    """Run a registered HOI method. ``robot``: one of :data:`HOI_ROBOTS` (``decoupled``: :data:`DECOUPLED_ROBOTS`);
    ``hands``: the end effector per side (informational); ``human_model``: ``"smplx"``; ``config``: the method's
    settings; ``method``: registry key (default ``"hand_first"``)."""

    def __init__(
        self,
        robot: str = DEFAULT_ROBOT,
        hands: dict[str, str] | None = None,
        human_model: str = "smplx",
        config: dict[str, Any] | None = None,
        method: str = "hand_first",
    ) -> None:
        self.robot = robot
        self.hands = dict(hands or {})
        self.human_model = human_model
        self.config = dict(config or {})
        self.method_name = method
        self._method = None

    @property
    def method(self) -> Any:
        """The method instance (built on first use)."""
        if self._method is None:
            self._method = get_method(self.method_name)(self.robot, self.config)
        return self._method

    def retarget(self, clip: HOIInput) -> HOIResult:
        """Retarget one clip with the method (checks the human model and the robot)."""
        if self.human_model != clip.human_model:
            raise ValueError(f"retargeter is for {self.human_model}, clip is {clip.human_model}")
        if self.robot not in HOI_ROBOTS:
            raise NotImplementedError(
                f"HOI retargeting to {self.robot}: a robot with hands is needed, one of {HOI_ROBOTS}"
            )
        if self.robot not in DECOUPLED_ROBOTS and self.method_name == "decoupled":
            raise NotImplementedError(f"HOI retargeting to {self.robot}: decoupled is built for {DECOUPLED_ROBOTS}")
        return self.method.retarget(clip)


__all__ = [
    "DECOUPLED_ROBOTS",
    "DEFAULT_ROBOT",
    "HOI_ROBOTS",
    "METHODS",
    "RESULT_FORMAT",
    "SIDES",
    "HOIInput",
    "HOIResult",
    "HOIRetargeter",
    "ObjectPart",
    "get_method",
    "register_method",
]
