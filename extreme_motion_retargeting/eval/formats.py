"""Method-agnostic retargeting results, one ``.npz`` per clip, shared by the task scorers."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.paths import check_relative

FORMAT = "emr_result_v1"
KEYS: tuple[str, ...] = (
    "format",
    "method",
    "robot",
    "fps",
    "qpos",
    "joint_names",
    "base_link",
    "reference",
    "reference_root",
    "reference_start",
    "meta_json",
)


@dataclass
class RetargetResult:
    """One clip of a retargeting method's output (see the module docstring)."""

    method: str
    robot: str
    fps: float
    qpos: np.ndarray
    joint_names: list[str]
    reference: str
    reference_root: str = "data"
    reference_start: int = 0
    base_link: str = "pelvis"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(np.shape(self.qpos)[0])

    @property
    def base_pos(self) -> np.ndarray:
        """``[T, 3]``."""
        return np.asarray(self.qpos)[:, :3]

    @property
    def base_quat_wxyz(self) -> np.ndarray:
        """``[T, 4]``."""
        return np.asarray(self.qpos)[:, 3:7]

    @property
    def joint_pos(self) -> np.ndarray:
        """``[T, n]`` in the order of :attr:`joint_names`."""
        return np.asarray(self.qpos)[:, 7:]

    @property
    def reference_frames(self) -> tuple[int, int]:
        """``[start, stop)`` reference frames the trajectory covers."""
        return self.reference_start, self.reference_start + self.num_frames

    def reference_path(self, roots: Mapping[str, str | os.PathLike[str]]) -> Path:
        """The reference file, from root name -> directory (e.g. ``{"data": paths.DATA_DIR}``)."""
        if self.reference_root not in roots:
            raise KeyError(f"unknown reference root {self.reference_root!r}; known: {sorted(roots)}")
        return Path(roots[self.reference_root]) / self.reference

    def validate(self) -> RetargetResult:
        """Raise ``ValueError`` on a malformed result; return it otherwise."""
        q = np.asarray(self.qpos)
        if q.ndim != 2 or q.shape[1] != 7 + len(self.joint_names):
            raise ValueError(f"qpos {q.shape} does not hold a base pose and {len(self.joint_names)} joints")
        if q.shape[0] == 0 or not np.isfinite(q).all():
            raise ValueError("qpos has no frames or non-finite values")
        if np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1.0).max() > 1e-3:
            raise ValueError("base orientations are not unit quaternions")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names has duplicates")
        if not self.fps > 0 or self.reference_start < 0:
            raise ValueError("invalid fps or reference_start")
        for name in ("method", "robot", "reference", "reference_root", "base_link"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string")
        check_relative(self.reference, "reference")
        check_relative(self.meta, "meta")
        return self

    def save(self, path: str | os.PathLike[str]) -> Path:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            format=np.str_(FORMAT),
            method=np.str_(self.method),
            robot=np.str_(self.robot),
            fps=np.float64(self.fps),
            qpos=np.asarray(self.qpos, dtype=np.float64),
            joint_names=np.array(self.joint_names, dtype=str),
            base_link=np.str_(self.base_link),
            reference=np.str_(self.reference),
            reference_root=np.str_(self.reference_root),
            reference_start=np.int64(self.reference_start),
            meta_json=np.str_(json.dumps(self.meta, sort_keys=True)),
        )
        return p

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> RetargetResult:
        with np.load(path, allow_pickle=False) as f:
            if "format" not in f.files or str(f["format"]) != FORMAT:
                raise ValueError(f"{Path(path).name}: not an {FORMAT} file")
            if missing := [k for k in KEYS if k not in f.files]:
                raise ValueError(f"{Path(path).name}: missing {missing}")
            return cls(
                str(f["method"]),
                str(f["robot"]),
                float(f["fps"]),
                np.asarray(f["qpos"], dtype=np.float64),
                [str(n) for n in f["joint_names"]],
                str(f["reference"]),
                str(f["reference_root"]),
                int(f["reference_start"]),
                str(f["base_link"]),
                json.loads(str(f["meta_json"])),
            ).validate()


def is_result_file(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is an ``.npz`` in this format."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return "format" in f.files and str(f["format"]) == FORMAT
    except (OSError, ValueError):
        return False


load_result = RetargetResult.load
__all__ = ["FORMAT", "KEYS", "RetargetResult", "is_result_file", "load_result"]
