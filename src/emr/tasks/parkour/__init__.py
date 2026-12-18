"""Terrain-aware parkour retargeting: interaction mesh, semantic contacts and hard collision rows in an SQP.

A human parkour clip with its terrain (PARC MS format, :mod:`emr.datasets.parc_ms`: the PARC
humanoid's joint positions and a heightfield) is retargeted to a humanoid that runs the same course in four stages:

* :mod:`.scene` (stage 0): the robot's terrain and its planar patches, the human's contact episodes on them, the
  contact modes, the inputs of the interaction mesh;
* :mod:`.anchors` (stage 1): the robot's contact anchors on the patches (footprint inside the patch, heading) and
  the whole-clip root path adjustment for reach;
* :mod:`.costs`, :mod:`.solver` (stage 2): a trust-region SQP per frame on JAX and ElastiQP with hard rows (terrain
  both ways, capsule self-collision, joint limits) accepted on an exact merit, and a levelled objective (contact
  rows on the patch planes, :mod:`.interaction_mesh`, trunk orientation and bone directions, posture);
* :mod:`.traj_opt` (stage 3, V6): one banded augmented-Lagrangian Gauss-Newton over the whole clip (or long
  overlapping windows): acceleration and jerk, zero slip of the planted contacts, the anchors as moderate priors,
  the stage 2 tracking rows and every hard row (terrain at and between the frames, self-collision, joint limits and
  speeds, the root's pace), then a polish on the dense meshes; :mod:`.refine` is the V5 stage 3 (smoothing,
  projection and a guard), used when it is off;
* :mod:`.engine`: :class:`ParkourRetargeter` (imports JAX; loaded lazily), :mod:`.config`: the JSON configs
  (``configs/parkour/<human>_to_<robot>.json``), :mod:`.result`: :class:`ParkourResult`, :mod:`.robot_geom`: the
  robot's soles, palms, envelope points, hull planes and capsules;
* :mod:`.export_svm`: results as SuperVisualMimic clips (``.npz`` with box terrain and direction commands,
  :func:`export_supervisualmimic_clip`, :func:`export_supervisualmimic_dir`).

Example::

    from emr.datasets.parc_ms import load_parkour_clip
    from emr.tasks.parkour import ParkourRetargeter

    clip = load_parkour_clip("PKO001_长方形越障_低_01")          # a unique part of a clip id
    result = ParkourRetargeter("unitree_g1").retarget(clip)      # parc -> unitree_g1 on the scaled terrain
    result.save("outputs/parkour/unitree_g1/PKO001_low_01.npz")
"""

from __future__ import annotations

import importlib
from typing import Any

from emr.tasks.parkour.config import (
    AnchorSpec,
    EffectorSpec,
    ParkourConfig,
    RefineSpec,
    SceneSpec,
    SolverSpec,
    TrajOptSpec,
    WeightSpec,
    load_parkour_config,
)
from emr.tasks.parkour.result import ParkourResult

_LAZY = {
    "ParkourRetargeter": "emr.tasks.parkour.engine",
    **dict.fromkeys(
        (
            "HeightfieldBoxFit",
            "heightfield_to_boxes",
            "infer_direction_commands",
            "resample_trajectory",
            "export_supervisualmimic_clip",
            "export_supervisualmimic_dir",
        ),
        "emr.tasks.parkour.export_svm",
    ),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'emr.tasks.parkour' has no attribute {name!r}")


__all__ = [
    "AnchorSpec",
    "EffectorSpec",
    "ParkourConfig",
    "ParkourResult",
    "RefineSpec",
    "SceneSpec",
    "SolverSpec",
    "TrajOptSpec",
    "WeightSpec",
    "load_parkour_config",
    *_LAZY,
]
