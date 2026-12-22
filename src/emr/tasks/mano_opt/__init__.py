"""MANO hand-object penetration removal (experimental): clean GRAB / ARCTIC / OakInk2 or own clips, no robot.

Example::

    from emr.datasets.grab import load_grab_sequence
    from emr.tasks.mano_opt import ManoOptimizer, evaluate_mano_opt, optimize_episode

    optimizer = ManoOptimizer()                                   # compiles on the first clip, reused after
    episode = load_grab_sequence("s1/train_play_1.npz")
    [(fixed, result)] = optimize_episode(episode, optimizer=optimizer)
    result.save("outputs/mano_opt/s1_train_play_1.npz")
    print(evaluate_mano_opt(episode, fixed), result.report["solve_fps"])

Two hands of one clip (both loaded with ``contact_hands="both"``) are solved together:
``optimize_episode(right, left)``.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "ManoOptResult": "emr.tasks.mano_opt.result",
    "ManoOptSettings": "emr.tasks.mano_opt.result",
    "ManoOptimizer": "emr.tasks.mano_opt.optimizer",
    "evaluate_mano_opt": "emr.tasks.mano_opt.evaluate",
    "load_clip": "emr.tasks.mano_opt.clips",
    "load_generic": "emr.tasks.mano_opt.clips",
    "mirrored_form": "emr.tasks.mano_opt.clips",
    "optimize_episode": "emr.tasks.mano_opt.optimizer",
    "optimize_mano": "emr.tasks.mano_opt.optimizer",
    "own_side": "emr.tasks.mano_opt.clips",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_LAZY)
