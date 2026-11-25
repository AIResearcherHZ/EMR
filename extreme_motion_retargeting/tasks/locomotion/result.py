"""Retargeted humanoid trajectories and their ``.npz`` files.

A result holds frax's configuration ``q`` ``[T, 7 + n]``: the floating base position (m), the base
(root link) orientation as a wxyz quaternion, then the ``n`` actuated joints (rad) in the order of
``joint_names`` (the robot config's ``joint_to_child`` order). The ``.npz`` stores ``q`` (float64),
``fps``, ``joint_names``, ``root_link``, the split ``root_pos`` / ``root_quat_wxyz`` / ``dof_pos``
for convenience, and ``meta_json`` (config names, clip scaling, timing, the human source relative to
its dataset root). No absolute path is written.

Other methods' outputs use the shared, method-agnostic format of
:mod:`extreme_motion_retargeting.eval.formats` (:class:`~extreme_motion_retargeting.eval.formats.RetargetResult`);
:meth:`LocomotionResult.from_retarget_result` / :meth:`LocomotionResult.to_retarget_result` convert
between the two and :func:`load_any` reads either file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _check_relative(obj: Any, where: str = "meta") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_relative(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_relative(v, f"{where}[{i}]")
    elif isinstance(obj, str) and (obj.startswith("/") or (len(obj) > 2 and obj[1] == ":" and obj[2] in "\\/")):
        raise ValueError(f"{where} is an absolute path; store it relative to a root")


@dataclass
class LocomotionResult:
    """A humanoid trajectory.

    Attributes:
        robot: registry key of the robot (``"unitree_g1"``, ...).
        fps: frame rate.
        q: ``[T, 7 + n]`` configurations (base position, base wxyz quaternion, joints).
        joint_names: the ``n`` actuated joints, in the order of ``q[:, 7:]``.
        root_link: the floating base link.
        timing: solve timing.
        meta: configs, clip scaling and the human source (relative paths only).
    """

    robot: str
    fps: float
    q: np.ndarray
    joint_names: list[str]
    root_link: str = "pelvis"
    timing: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.q.shape[0])

    @property
    def root_pos(self) -> np.ndarray:
        return self.q[:, :3]

    @property
    def root_quat(self) -> np.ndarray:
        """``[T, 4]`` wxyz."""
        return self.q[:, 3:7]

    @property
    def dof_pos(self) -> np.ndarray:
        return self.q[:, 7:]

    def save(self, path: str | os.PathLike[str]) -> Path:
        path = Path(path)
        _check_relative(self.meta)
        meta = {"robot": self.robot, "root_link": self.root_link, "timing": self.timing, **self.meta}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, q=np.asarray(self.q, dtype=np.float64), fps=np.float64(self.fps),
                 joint_names=np.array(self.joint_names), root_link=np.str_(self.root_link),
                 root_pos=self.root_pos, root_quat_wxyz=self.root_quat, dof_pos=self.dof_pos,
                 meta_json=np.str_(json.dumps(meta, sort_keys=True)))
        return path

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> LocomotionResult:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta_json"]))
            return cls(robot=meta.pop("robot"), fps=float(f["fps"]), q=np.asarray(f["q"], dtype=np.float64),
                       joint_names=[str(n) for n in f["joint_names"]], root_link=str(f["root_link"]),
                       timing=meta.pop("timing", {}), meta={k: v for k, v in meta.items() if k != "root_link"})


    @classmethod
    def from_retarget_result(cls, r: Any) -> LocomotionResult:
        """A result of the shared format (:class:`~extreme_motion_retargeting.eval.formats.RetargetResult`):
        its reference becomes ``meta["human_meta"]`` (format ``"auto"``: SOMA-X or SMPL-X, read by content)."""
        meta = dict(r.meta)
        timing = {k: float(v) for k, v in meta.items() if k.endswith("_s") and isinstance(v, (int, float))}
        fixed = list(meta.get("fixed_joints", []))
        human = {"format": "auto", "source": r.reference, "source_root": r.reference_root, "ground": "data",
                 "frames": [r.reference_start, r.reference_start + r.num_frames, 1]}
        return cls(robot=r.robot, fps=r.fps, q=np.asarray(r.qpos, dtype=np.float64), joint_names=list(r.joint_names),
                   root_link=r.base_link, timing=timing,
                   meta={**{k: v for k, v in meta.items() if k not in timing}, "method": r.method,
                         "fixed_joints": fixed, "dof": len(r.joint_names) - len(fixed), "human_meta": human})

    def to_retarget_result(self, method: str = "emr") -> Any:
        """This result in the shared format (needs ``meta["human_meta"]`` with a source)."""
        from extreme_motion_retargeting.eval.formats import RetargetResult

        hm = self.meta["human_meta"]
        start = int(hm.get("frames", [0])[0])
        meta = {k: v for k, v in self.meta.items() if k != "human_meta"}
        return RetargetResult(method=method, robot=self.robot, fps=self.fps, qpos=self.q, joint_names=list(self.joint_names),
                              reference=hm["source"], reference_root=hm.get("source_root", "data"),
                              reference_start=start, base_link=self.root_link, meta={**meta, **self.timing})


def load_any(path: str | os.PathLike[str]) -> LocomotionResult:
    """An EMR result or a shared-format result (:mod:`extreme_motion_retargeting.eval.formats`) as a
    :class:`LocomotionResult`."""
    from extreme_motion_retargeting.eval.formats import RetargetResult, is_result_file

    if is_result_file(path):
        return LocomotionResult.from_retarget_result(RetargetResult.load(path))
    return LocomotionResult.load(path)


__all__ = ["LocomotionResult", "load_any"]
