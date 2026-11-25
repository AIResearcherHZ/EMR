"""Objects made of rigid bodies, each with its own per-frame pose.

A rigid object (GRAB) is one body: its mesh and its object-to-world poses. An articulated object
(ARCTIC) is one body per rigid part, e.g. a laptop's base and its lid, the lid's pose being the
base pose times the hinge rotation. Every stage that measures the hand against the object
(proximity contact, Eq. 18 penetration, the convex parts the solver collides with, the
interaction-mesh samples) works body by body; the object is the union of its bodies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
import trimesh


@dataclass(frozen=True)
class RigidBody:
    """One rigid body of an object.

    Attributes:
        name: body name (``"object"`` for a rigid object; ``"top"`` / ``"bottom"`` for ARCTIC).
        mesh: surface in the body frame (meters).
        poses: ``[T, 4, 4]`` body-to-world transforms.
    """

    name: str
    mesh: trimesh.Trimesh
    poses: np.ndarray

    def select(self, idx: Sequence[int] | np.ndarray) -> RigidBody:
        """The body on frames ``idx``."""
        return replace(self, poses=np.asarray(self.poses)[np.asarray(idx)])


def object_bodies(episode: Any) -> list[RigidBody]:
    """The bodies of an episode's object: its ``object_bodies`` when it has them, else the one
    body ``object_mesh`` moved by ``object_poses``."""
    bodies = getattr(episode, "object_bodies", None)
    if bodies:
        return list(bodies)
    return [RigidBody("object", episode.object_mesh, np.asarray(episode.object_poses, np.float64))]


__all__ = ["RigidBody", "object_bodies"]
