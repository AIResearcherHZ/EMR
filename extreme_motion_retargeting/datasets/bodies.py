"""Objects made of rigid bodies, each with its own per-frame pose."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import trimesh


@dataclass(frozen=True)
class RigidBody:
    """One rigid body of an object."""

    name: str
    mesh: trimesh.Trimesh
    poses: np.ndarray

    def select(self, idx: Sequence[int] | np.ndarray) -> RigidBody:
        """The body on frames ``idx``."""
        return replace(self, poses=np.asarray(self.poses)[np.asarray(idx)])


def object_bodies(episode: Any) -> list[RigidBody]:
    """The bodies of an episode's object: its ``object_bodies`` when it has them, else the one body ``object_mesh``
    moved by ``object_poses``.
    """
    return (
        list(bodies)
        if (bodies := getattr(episode, "object_bodies", None))
        else [RigidBody("object", episode.object_mesh, np.asarray(episode.object_poses, np.float64))]
    )


__all__ = ["RigidBody", "object_bodies"]
