"""Scene helpers shared by HOI methods and the evaluator.

* :class:`SceneMap`: the uniform map human world -> robot world ``x -> s x + offset`` that the
  locomotion task applies to the body targets (uniform scaling: one scale ``s``, then
  the floor drop ``dz``: ``offset = (0, 0, -dz)``); objects and tables moved by it keep their
  orientation.
* Palm frames: the floating-hand configuration ``[t, rotation vector, theta]`` of the dexterous task
  and its palm poses.
* Moving a left-hand pose into the left hand's mirrored scene of the dexterous task (and back).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SceneMap:
    """``x -> scale * x + offset`` (human world -> robot world)."""

    scale: float = 1.0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_clip_params(cls, params: dict | object) -> SceneMap:
        """The locomotion task's map from its clip parameters (``leg_scale == upper_scale``,
        ``floor_dz``); non-uniform scaling has no single map and is refused."""
        get = (lambda k: params[k]) if isinstance(params, dict) else (lambda k: getattr(params, k))
        leg, upper, dz = float(get("leg_scale")), float(get("upper_scale")), float(get("floor_dz"))
        if abs(leg - upper) > 1e-9:
            raise ValueError("the scene map needs uniform scaling (leg_scale == upper_scale)")
        return cls(leg, (0.0, 0.0, -dz))

    def points(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x, dtype=np.float64) + np.asarray(self.offset)

    def poses(self, T: np.ndarray) -> np.ndarray:
        """Rigid poses ``[..., 4, 4]`` moved by the map (rotation kept, origin mapped)."""
        out = np.array(T, dtype=np.float64, copy=True)
        out[..., :3, 3] = self.points(out[..., :3, 3])
        return out

    def to_dict(self) -> dict:
        return {"scale": float(self.scale), "offset": [float(x) for x in self.offset]}


def pose_matrix(t: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` from translations ``[..., 3]`` and rotations ``[..., 3, 3]``."""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros(t.shape[:-1] + (4, 4))
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of rigid transforms ``[..., 4, 4]``."""
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    return pose_matrix(-np.einsum("...ij,...j->...i", R, T[..., :3, 3]), R)


def floating_q(T_palm: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Floating-hand configuration ``[T, 6 + n]`` (palm position, rotation vector, joints) of the
    dexterous task from palm poses ``[T, 4, 4]``."""
    return np.concatenate([T_palm[:, :3, 3], Rotation.from_matrix(T_palm[:, :3, :3]).as_rotvec(),
                           np.asarray(theta, dtype=np.float64)], axis=1)


def palm_from_floating(q: np.ndarray) -> np.ndarray:
    """``[T, 4, 4]`` palm poses of floating-hand configurations ``[T, 6 + n]``."""
    q = np.asarray(q, dtype=np.float64)
    return pose_matrix(q[:, :3], Rotation.from_rotvec(q[:, 3:6]).as_matrix())


def mirror_pose(T: np.ndarray, hand_mirror: np.ndarray) -> np.ndarray:
    """A left-hand link pose in the world -> the right-hand link pose in the world reflected by
    ``MIRROR_X`` (the left hand's mirrored scene of the dexterous task), and back (an involution):
    ``T' = W T M`` with ``W = MIRROR_X`` and ``M`` the hand's local mirror."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    out = np.array(T, dtype=np.float64, copy=True)
    out[..., :3, :3] = MIRROR_X @ T[..., :3, :3] @ hand_mirror
    out[..., :3, 3] = T[..., :3, 3] @ MIRROR_X
    return out


__all__ = ["SceneMap", "floating_q", "invert", "mirror_pose", "palm_from_floating", "pose_matrix"]
