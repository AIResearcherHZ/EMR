"""Method-agnostic retargeting results, one ``.npz`` per clip, shared by the task scorers.

Any method's output (EMR's or a baseline's) is scored once written in this format. A result is a
robot trajectory with a floating base: a humanoid's pelvis, or a hand's wrist link, followed by the
robot's joint positions.

=====================  =============================================================================
key                    content
=====================  =============================================================================
``format``             ``"emr_result_v1"``
``method``             method name
``robot``              robot registry key (``"unitree_g1"``, ``"sharpa_wave"``, ...)
``fps``                frame rate of the trajectory
``qpos``               ``[T, 7 + n]``: base position (m, z up, floor at z = 0 for humanoids), base
                       orientation (wxyz unit quaternion), then the ``n`` joint positions (rad or m)
``joint_names``        ``[n]`` the joints of ``qpos[:, 7:]``, in that order; joints a method does not
                       drive are written as 0 and named in ``meta["fixed_joints"]``
``base_link``          the floating-base link (``"pelvis"``, the wrist link of a hand)
``reference``          the reference human motion, relative to the root named by ``reference_root``
``reference_root``     name of that root (``"data"``: the data root, ``$EMR_DATA_DIR`` or ``data/``)
``reference_start``    first reference frame the trajectory covers (frame ``k`` <-> reference frame
                       ``reference_start + k``)
``meta_json``          free-form JSON (timing such as ``solve_s``, settings, notes); relative paths
=====================  =============================================================================

No absolute path is ever stored: :func:`validate` refuses them in ``reference`` and in ``meta``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "emr_result_v1"
KEYS: tuple[str, ...] = ("format", "method", "robot", "fps", "qpos", "joint_names", "base_link", "reference",
                         "reference_root", "reference_start", "meta_json")


def _is_absolute(s: str) -> bool:
    return s.startswith(("/", "\\")) or (len(s) > 2 and s[1] == ":" and s[2] in "\\/")


def _check_relative(obj: Any, where: str) -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _check_relative(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_relative(v, f"{where}[{i}]")
    elif isinstance(obj, str) and _is_absolute(obj):
        raise ValueError(f"{where} is an absolute path; store it relative to a named root")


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
        if q.shape[0] == 0:
            raise ValueError("qpos has no frames")
        if not np.isfinite(q).all():
            raise ValueError("qpos has non-finite values")
        norms = np.linalg.norm(q[:, 3:7], axis=1)
        if np.abs(norms - 1.0).max() > 1e-3:
            raise ValueError(f"base orientations are not unit quaternions (norm {norms.min():.4f}..{norms.max():.4f})")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names has duplicates")
        if not self.fps > 0:
            raise ValueError(f"fps must be > 0, got {self.fps}")
        if self.reference_start < 0:
            raise ValueError("reference_start must be >= 0")
        for name, value in (("method", self.method), ("robot", self.robot), ("reference", self.reference),
                            ("reference_root", self.reference_root), ("base_link", self.base_link)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        _check_relative(self.reference, "reference")
        _check_relative(self.meta, "meta")
        return self

    def save(self, path: str | os.PathLike[str]) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, format=np.str_(FORMAT), method=np.str_(self.method), robot=np.str_(self.robot),
                 fps=np.float64(self.fps), qpos=np.asarray(self.qpos, dtype=np.float64),
                 joint_names=np.array(self.joint_names, dtype=str), base_link=np.str_(self.base_link),
                 reference=np.str_(self.reference), reference_root=np.str_(self.reference_root),
                 reference_start=np.int64(self.reference_start),
                 meta_json=np.str_(json.dumps(self.meta, sort_keys=True)))
        return path

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> RetargetResult:
        with np.load(path, allow_pickle=False) as f:
            if "format" not in f.files or str(f["format"]) != FORMAT:
                raise ValueError(f"{Path(path).name}: not an {FORMAT} file")
            missing = [k for k in KEYS if k not in f.files]
            if missing:
                raise ValueError(f"{Path(path).name}: missing {missing}")
            return cls(method=str(f["method"]), robot=str(f["robot"]), fps=float(f["fps"]),
                       qpos=np.asarray(f["qpos"], dtype=np.float64), joint_names=[str(n) for n in f["joint_names"]],
                       reference=str(f["reference"]), reference_root=str(f["reference_root"]),
                       reference_start=int(f["reference_start"]), base_link=str(f["base_link"]),
                       meta=json.loads(str(f["meta_json"]))).validate()


def is_result_file(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` is an ``.npz`` in this format."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return "format" in f.files and str(f["format"]) == FORMAT
    except (OSError, ValueError):
        return False


def load_result(path: str | os.PathLike[str]) -> RetargetResult:
    """:meth:`RetargetResult.load`."""
    return RetargetResult.load(path)


__all__ = ["FORMAT", "KEYS", "RetargetResult", "is_result_file", "load_result"]
