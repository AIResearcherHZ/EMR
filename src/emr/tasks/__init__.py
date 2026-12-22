"""Retargeting tasks.

* :mod:`~emr.tasks.dexterous`: contact-anchored dexterous hand
  retargeting (CARD objective, frax solver). Implemented.
* :mod:`~emr.tasks.locomotion`: whole-body humanoid motion retargeting
  (config-driven frax differential IK). Implemented for SOMA / SMPL-X -> Unitree G1 / H2.
* :mod:`~emr.tasks.hoi`: whole-body human-object interaction with hand pose
  (a method registry over a shared base: input, result, robots; evaluator
  :mod:`emr.eval.hoi`). Its registry entry in
  :mod:`emr.params` has no task config yet.
* :mod:`~emr.tasks.mano_opt`: hand-object penetration removal on the MANO hand itself
  (experimental; GRAB / ARCTIC / OakInk2 or own clips; no robot).
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["dexterous", "hoi", "locomotion", "mano_opt", "parkour", "teleop"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
