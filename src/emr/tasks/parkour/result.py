"""Parkour results: a humanoid trajectory with the terrain it runs on.

A :class:`ParkourResult` is a :class:`~emr.tasks.locomotion.result.LocomotionResult` (its
``.npz`` keys, so locomotion tools read the trajectory) plus the robot-frame terrain (``terrain_hf``,
``terrain_min_point``, ``terrain_dx``: the clip's heightfield scaled with the motion; a flat floor at z = 0 for
clips without one) and the human contact labels of the effectors (``contacts [T, E]``, columns
``meta["effectors"]``). No absolute path is written.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from emr.geometry.terrain import Heightfield
from emr.paths import check_relative
from emr.tasks.locomotion.result import LocomotionResult


@dataclass
class ParkourResult(LocomotionResult):
    """A humanoid trajectory on a terrain (see the module)."""

    terrain: Heightfield | None = None
    contacts: np.ndarray | None = None

    def save(self, path: str | os.PathLike[str]) -> Path:
        from emr.io import atomic_savez

        check_relative(self.meta)
        extra: dict[str, Any] = {} if self.terrain is None else self.terrain.to_dict()
        if self.contacts is not None:
            extra["contacts"] = np.asarray(self.contacts, dtype=bool)
        return atomic_savez(
            path,
            q=np.asarray(self.q, dtype=np.float64),
            fps=np.float64(self.fps),
            joint_names=np.array(self.joint_names),
            root_link=np.str_(self.root_link),
            root_pos=self.root_pos,
            root_quat_wxyz=self.root_quat,
            dof_pos=self.dof_pos,
            meta_json=np.str_(
                json.dumps(
                    {"robot": self.robot, "root_link": self.root_link, "timing": self.timing, **self.meta},
                    sort_keys=True,
                )
            ),
            **extra,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ParkourResult:
        base = LocomotionResult.load(path)
        with np.load(path, allow_pickle=False) as f:
            terrain = Heightfield.from_dict(f)
            contacts = np.asarray(f["contacts"], dtype=bool) if "contacts" in f else None
        return cls(
            base.robot, base.fps, base.q, base.joint_names, base.root_link, base.timing, base.meta, terrain, contacts
        )


__all__ = ["ParkourResult"]
