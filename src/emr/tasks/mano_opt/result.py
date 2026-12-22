"""Settings and result of the MANO optimization."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from emr.io import atomic_savez


@dataclass(frozen=True)
class ManoOptSettings:
    """Settings of :class:`emr.tasks.mano_opt.ManoOptimizer`. Bounds are in mm; the weights of the rows are per mm, the
    prior's per mm (translation) and per radian (rotations); ``smoothness`` weighs the squared second difference of the
    correction in the prior's units. ``exact_blend_shapes`` differentiates MANO's pose blend shapes too; by default they
    are only re-evaluated each iteration (about 25% faster for the same result within 0.1 mm of depth).
    """

    tolerance_mm: float = 0.8
    keep_mm: float = 3.0
    slack_mm: float = 0.5
    penetration_weight: float = 7.0
    contact_weight: float = 0.8
    finger_gap_weight: float = 5.0
    hand_gap_weight: float = 5.0
    translation_weight: float = 0.4
    rotation_weight: float = 25.0
    finger_weight: float = 12.5
    smoothness: float = 600.0
    iterations: int = 7
    active_set_rounds: int = 1
    exact_blend_shapes: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ManoOptResult:
    """Optimized MANO parameters of one hand and the worst penetration per frame.

    The parameters drive a MANO layer whose rest mesh is ``template [778, 3]`` (the subject's shape: no betas) with
    ``flat_hand_mean=True``. A left hand is solved ``mirrored``, as a right hand across x = 0 (how the dataset loaders
    return it); :func:`emr.tasks.mano_opt.own_side` gives it back for ``MANO_LEFT``.

    ``report``: the run's settings and seconds; ``solve_fps`` counts trajectory frames over ``solve_s`` (for two hands
    solved together both results carry the pair's).
    """

    global_orient: np.ndarray
    hand_pose: np.ndarray
    transl: np.ndarray
    template: np.ndarray
    depth_before_mm: np.ndarray
    depth_after_mm: np.ndarray
    side: str = "right"
    mirrored: bool = False
    report: dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.transl)

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Write an ``.npz`` atomically."""
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "report"}
        return atomic_savez(path, **arrays, report=json.dumps(self.report))

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ManoOptResult:
        with np.load(path, allow_pickle=False) as z:
            data = {f.name: z[f.name] for f in fields(cls)}
        scalars = {"side": str(data["side"]), "mirrored": bool(data["mirrored"])}
        return cls(**{**data, **scalars, "report": json.loads(str(data["report"]))})


RESULT_KEYS = tuple(f.name for f in fields(ManoOptResult))

__all__ = ["RESULT_KEYS", "ManoOptResult", "ManoOptSettings"]
