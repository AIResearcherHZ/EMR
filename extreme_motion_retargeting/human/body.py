"""Whole-body human motion: global joint positions and rotations of a skeleton over time."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np


@dataclass
class HumanMotion:
    """A body motion with its subject's rest pose."""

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
        self.joint_names, self.parents = tuple(self.joint_names), np.asarray(self.parents, dtype=np.int64)
        self.positions, self.rotations = (
            np.asarray(self.positions, dtype=np.float64),
            np.asarray(self.rotations, dtype=np.float64),
        )
        self.rest_positions, self.rest_up = (
            np.asarray(self.rest_positions, dtype=np.float64),
            np.asarray(self.rest_up, dtype=np.float64),
        )
        n, t = len(self.joint_names), self.positions.shape[0]
        if self.positions.shape != (t, n, 3) or self.rotations.shape != (t, n, 3, 3):
            raise ValueError(
                f"positions {self.positions.shape} / rotations {self.rotations.shape} do not match {n} joints"
            )
        if self.parents.shape != (n,) or self.rest_positions.shape != (n, 3):
            raise ValueError("parents / rest_positions do not match the joints")
        self._index = {name: i for i, name in enumerate(self.joint_names)}

    @property
    def num_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def index(self, name: str) -> int:
        if name not in self._index:
            raise KeyError(f"{self.human_model} motion has no joint {name!r}")
        return self._index[name]

    def indices(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self.index(n) for n in names], dtype=np.int64)

    def rest_point(self, names: str | Sequence[str]) -> np.ndarray:
        """Rest position of a joint, or the mean of several joints."""
        return self.rest_positions[self.indices([names] if isinstance(names, str) else list(names))].mean(axis=0)

    def rest_height(self, name: str) -> float:
        """Height of a joint above the rest-pose ground (e.g. the ankle above the sole)."""
        return float(self.rest_positions[self.index(name)] @ self.rest_up - self.rest_ground)

    def slice(self, start: int = 0, stop: int | None = None, step: int = 1) -> HumanMotion:
        """Frames ``start:stop:step`` (the frame rate is divided by ``step``)."""
        sl = slice(start, stop, step)
        return replace(
            self,
            fps=self.fps / step,
            positions=self.positions[sl],
            rotations=self.rotations[sl],
            meta={**self.meta, "frames": [int(start), int(self.num_frames if stop is None else stop), int(step)]},
        )

    def resample(self, fps: float) -> HumanMotion:
        """Subsample to ``fps`` by an integer frame stride (e.g. GRAB's 120 fps -> 30 fps)."""
        stride = self.fps / fps
        if abs(stride - round(stride)) > 1e-6 or round(stride) < 1:
            raise ValueError(f"cannot subsample {self.fps} fps to {fps} fps by an integer stride")
        return self if round(stride) == 1 else self.slice(step=int(round(stride)))

    def poses(self, names: Sequence[str], rot_names: Sequence[str | None] | None = None) -> np.ndarray:
        """``[T, n, 7]`` poses (position, wxyz quaternion) of joints ``names``."""
        from scipy.spatial.transform import Rotation

        rnames = (
            list(names)
            if rot_names is None
            else [r if r is not None else n for n, r in zip(names, rot_names, strict=False)]
        )
        quat = (
            Rotation.from_matrix(self.rotations[:, self.indices(rnames)].reshape(-1, 3, 3))
            .as_quat(scalar_first=True)
            .reshape(self.num_frames, len(names), 4)
        )
        return np.concatenate([self.positions[:, self.indices(names)], quat], axis=-1)


__all__ = ["HumanMotion"]
