"""Rotation offsets between human joint frames and robot link frames.

A tracked link's target rotation is ``R_target = R_human @ R_offset`` (frax's lafan1_g1 convention).
The offsets of a config are derived from one *matching pose*: a human pose and the robot's zero
pose that put each human segment and its robot link in the same posture. If ``G`` is the human
joint's global rotation in that pose, expressed in the body model's canonical frame, ``C`` the
rotation from the canonical frame to the world for a subject standing upright facing +x, and
``R_link`` the robot link's world rotation at zero pose (base at identity), then

    R_offset = G^T @ C^T @ R_link,

so that the human in the matching pose yields exactly the robot's zero-pose link rotations.

SMPL-X's canonical frame is x left, y up, z forward, so ``C`` maps x -> +y, y -> +z, z -> +x
(:data:`SMPLX_TO_WORLD`). SMPL-X's zero pose is a T-pose with every joint frame equal to the
canonical frame (``G = I``). For a robot whose zero pose stands with straight legs and the arms
down (G1, H2), the legs, pelvis, torso and feet match with ``G = I``; the arms match after turning
each upper arm down (``Rz(-90 deg)`` on the left, ``Rz(+90 deg)`` on the right, canonical z
forward) and, where the robot's zero pose bends the elbow forward by 90 deg (G1), each forearm and
hand forward (``Ry(-90 deg)`` / ``Ry(+90 deg)`` after that). ``tests/test_locomotion.py`` checks
the resulting offsets independently: the SMPL-X T-pose must give the link rotations of the robot
posed in a T-pose (shoulder roll +-90 deg, elbow 90 deg) by its own joint axes.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.spatial.transform import Rotation

# SMPL-X canonical frame (x left, y up, z forward) -> z-up world, subject facing +x.
from extreme_motion_retargeting.human.smplx import SMPLX_TO_WORLD


def canonical_rotation(spec: str | None) -> np.ndarray:
    """A rotation in the canonical frame from a spec like ``"z-90"`` or ``"z-90,y-90"``
    (intrinsic, applied left to right; ``None`` / ``""`` for identity)."""
    rot = np.eye(3)
    if not spec:
        return rot
    for term in spec.split(","):
        term = term.strip()
        axis, angle = term[0], float(term[1:])
        rot = rot @ Rotation.from_euler(axis, angle, degrees=True).as_matrix()
    return rot


def matching_offset(human_global: np.ndarray, robot_link: np.ndarray,
                    canonical_to_world: np.ndarray = SMPLX_TO_WORLD) -> np.ndarray:
    """``R_offset = G^T C^T R_link`` (see the module docstring)."""
    return np.asarray(human_global).T @ np.asarray(canonical_to_world).T @ np.asarray(robot_link)


def matching_offsets_wxyz(robot_links: Mapping[str, np.ndarray], human_pose: Mapping[str, str | None],
                          canonical_to_world: np.ndarray = SMPLX_TO_WORLD) -> dict[str, list[float]]:
    """wxyz offset per robot link, from the robot's zero-pose link rotations and the canonical
    rotation spec of the matching human pose per link (see :func:`canonical_rotation`)."""
    out = {}
    for link, rot in robot_links.items():
        off = matching_offset(canonical_rotation(human_pose.get(link)), rot, canonical_to_world)
        q = Rotation.from_matrix(off).as_quat(scalar_first=True)
        q = q if q[0] >= 0 else -q
        out[link] = [float(x) for x in q]
    return out


__all__ = ["SMPLX_TO_WORLD", "canonical_rotation", "matching_offset", "matching_offsets_wxyz"]
