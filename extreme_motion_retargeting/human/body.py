"""Whole-body human motion: global joint positions and rotations of a skeleton over time.

:class:`HumanMotion` is what the body retargeting tasks (locomotion, whole-body HOI) consume. It is
independent of the body model: SMPL-X (:mod:`extreme_motion_retargeting.human.smplx`) and SOMA
(:mod:`extreme_motion_retargeting.human.soma`) fill it. Besides the motion it carries the subject's rest pose
(joint positions in the model's canonical frame and the height of the ground under the rest pose),
from which the retargeting computes per-subject bone lengths and the ankle height above the sole.

Conventions: world frame z up, metres, rotations as 3x3 matrices mapping the joint frame to the
world frame. The rest pose lives in the body model's canonical frame, whose up axis is ``rest_up``
(SMPL-X: +y up, +x the subject's left, +z forward).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


@dataclass
class HumanMotion:
    """A body motion with its subject's rest pose.

    Attributes:
        human_model: registry key of the body model (``"smplx"``, ...).
        fps: frame rate.
        joint_names: the ``J`` joint names, in the order of the arrays.
        parents: ``[J]`` parent index of each joint (-1 for the root).
        positions: ``[T, J, 3]`` world joint positions (m, z up).
        rotations: ``[T, J, 3, 3]`` world joint rotations (joint frame -> world).
        rest_positions: ``[J, 3]`` joint positions of the rest pose (zero pose, no translation) in
            the body model's canonical frame.
        rest_up: unit up axis of the canonical frame.
        rest_ground: height (along ``rest_up``) of the lowest point of the rest-pose body surface,
            i.e. the floor under the rest pose's soles.
        floor_z: world height of the floor the motion stands on (0 when the data is ground
            aligned).
        meta: source information (dataset, file relative to its dataset root, conversion offsets);
            relative paths only.
    """

    human_model: str
    fps: float
    joint_names: tuple[str, ...]
    parents: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray
    rest_positions: np.ndarray
    rest_up: np.ndarray = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    rest_ground: float = 0.0
    floor_z: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.joint_names = tuple(self.joint_names)
        self.parents = np.asarray(self.parents, dtype=np.int64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.rotations = np.asarray(self.rotations, dtype=np.float64)
        self.rest_positions = np.asarray(self.rest_positions, dtype=np.float64)
        self.rest_up = np.asarray(self.rest_up, dtype=np.float64)
        n = len(self.joint_names)
        t = self.positions.shape[0]
        if self.positions.shape != (t, n, 3) or self.rotations.shape != (t, n, 3, 3):
            raise ValueError(f"positions {self.positions.shape} / rotations {self.rotations.shape} do not match "
                             f"{n} joints")
        if self.parents.shape != (n,) or self.rest_positions.shape != (n, 3):
            raise ValueError("parents / rest_positions do not match the joints")
        self._index = {name: i for i, name in enumerate(self.joint_names)}

    # ---- lookup
    @property
    def num_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def index(self, name: str) -> int:
        try:
            return self._index[name]
        except KeyError:
            raise KeyError(f"{self.human_model} motion has no joint {name!r}") from None

    def indices(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self.index(n) for n in names], dtype=np.int64)

    # ---- rest pose
    def rest_point(self, names: str | Sequence[str]) -> np.ndarray:
        """Rest position of a joint, or the mean of several joints."""
        names = [names] if isinstance(names, str) else list(names)
        return self.rest_positions[self.indices(names)].mean(axis=0)

    def rest_height(self, name: str) -> float:
        """Height of a joint above the rest-pose ground (e.g. the ankle above the sole)."""
        return float(self.rest_positions[self.index(name)] @ self.rest_up - self.rest_ground)

    # ---- frames
    def slice(self, start: int = 0, stop: int | None = None, step: int = 1) -> HumanMotion:
        """Frames ``start:stop:step`` (the frame rate is divided by ``step``)."""
        sl = slice(start, stop, step)
        meta = dict(self.meta)
        meta["frames"] = [int(start), int(stop if stop is not None else self.num_frames), int(step)]
        return replace(self, fps=self.fps / step, positions=self.positions[sl], rotations=self.rotations[sl],
                       meta=meta)

    def resample(self, fps: float) -> HumanMotion:
        """Subsample to ``fps`` by an integer frame stride (e.g. GRAB's 120 fps -> 30 fps)."""
        stride = self.fps / fps
        if abs(stride - round(stride)) > 1e-6 or round(stride) < 1:
            raise ValueError(f"cannot subsample {self.fps} fps to {fps} fps by an integer stride")
        return self if round(stride) == 1 else self.slice(step=int(round(stride)))

    def poses(self, names: Sequence[str], rot_names: Sequence[str | None] | None = None) -> np.ndarray:
        """``[T, n, 7]`` poses (position, wxyz quaternion) of joints ``names``.

        ``rot_names[k]``, when given and not None, takes the rotation of another joint for entry k
        (e.g. the ankle position with the toe orientation).
        """
        from scipy.spatial.transform import Rotation

        pos_idx = self.indices(names)
        rot_names = list(names) if rot_names is None else [r if r is not None else n
                                                          for n, r in zip(names, rot_names, strict=False)]
        rot_idx = self.indices(rot_names)
        rot = self.rotations[:, rot_idx].reshape(-1, 3, 3)
        quat = Rotation.from_matrix(rot).as_quat(scalar_first=True).reshape(self.num_frames, len(names), 4)
        return np.concatenate([self.positions[:, pos_idx], quat], axis=-1)


__all__ = ["HumanMotion"]
