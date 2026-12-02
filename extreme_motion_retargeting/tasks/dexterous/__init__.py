"""Dexterous retargeting: CARD-style contact-anchored hand retargeting solved with frax.

The objective is CARD's per-frame Eq. 1 (contact reach / friction cone / anti-slip, style,
smoothness, collision; hard penetration and palm-finger tests) over a MANO hand demonstration
with per-region contact force targets; the per-frame minimizer is a trust-region SQP on frax
kinematics and ElastiQP (:mod:`~extreme_motion_retargeting.tasks.dexterous.solver`).

Eq., Tab. and App. numbers in this package refer to CARD (arXiv 2610.36539) unless stated otherwise.

Submodules are imported lazily, so ``import extreme_motion_retargeting.tasks.dexterous`` stays
cheap and does not import JAX:

* :mod:`.config`: :class:`SolverConfig` (the Tab. 5 objective), :class:`FraxSettings` and its
  presets, and :func:`load_task_config` (the JSON task configs under ``configs/dexterous``).
* :mod:`.init`: :class:`GeometricInitializer` (App. C, Eqs. 5-9), wrist rotation.
* :mod:`.thumb_map`: the Eq. 8 thumb affine map.
* :mod:`.costs`: batched torch costs of Eqs. 2, 3, 10, 11, 12 and the hard tests, ``FrameTargets``.
* :mod:`.pseudo_object`: :class:`PseudoObject` / :class:`LocalPseudoObject` (App. D) and
  :class:`MeshObjectSDF`.
* :mod:`.setup`: :class:`DexterousSetup` (initializer, pad anchors, sequential state).
* :mod:`.model`: the frax hand model and the JAX objective / rows.
* :mod:`.solver`: :class:`FraxRetargeter`, :class:`FraxSettings`, :func:`frax_settings`.
* :mod:`.interaction_mesh`: :class:`InteractionMeshRetargeter`, the keypoints + object mesh mode
  (TopoRetarget's interaction-mesh method on frax and ElastiQP; settings
  :class:`InteractionMeshSettings`).
* :mod:`.pipeline`: :class:`DexterousPipeline` (:meth:`~DexterousPipeline.retarget_clip`: one method on
  one benchmark clip with everything its preset needs: keypoint prior, open-object solid, anchor
  depth band, surface polish), :func:`clip_object`.
* :mod:`.result`: :class:`RetargetResult`, :func:`solver_diagnostics`.
* :mod:`.filter`: :func:`savgol_trajectory`.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY: dict[str, str] = {
    "SolverConfig": "extreme_motion_retargeting.tasks.dexterous.config",
    "load_task_config": "extreme_motion_retargeting.tasks.dexterous.config",
    "GeometricInitializer": "extreme_motion_retargeting.tasks.dexterous.init",
    "ThumbAffineMap": "extreme_motion_retargeting.tasks.dexterous.thumb_map",
    "default_thumb_map": "extreme_motion_retargeting.tasks.dexterous.thumb_map",
    "CostTerms": "extreme_motion_retargeting.tasks.dexterous.costs",
    "FrameTargets": "extreme_motion_retargeting.tasks.dexterous.costs",
    "evaluate_costs": "extreme_motion_retargeting.tasks.dexterous.costs",
    "PseudoObject": "extreme_motion_retargeting.tasks.dexterous.pseudo_object",
    "LocalPseudoObject": "extreme_motion_retargeting.tasks.dexterous.pseudo_object",
    "MeshObjectSDF": "extreme_motion_retargeting.tasks.dexterous.pseudo_object",
    "DexterousSetup": "extreme_motion_retargeting.tasks.dexterous.setup",
    "robot_contact_anchors": "extreme_motion_retargeting.tasks.dexterous.setup",
    "FraxRetargeter": "extreme_motion_retargeting.tasks.dexterous.solver",
    "FraxSettings": "extreme_motion_retargeting.tasks.dexterous.solver",
    "frax_settings": "extreme_motion_retargeting.tasks.dexterous.solver",
    "InteractionMeshRetargeter": "extreme_motion_retargeting.tasks.dexterous.interaction_mesh",
    "InteractionMeshSettings": "extreme_motion_retargeting.tasks.dexterous.config",
    "DexterousPipeline": "extreme_motion_retargeting.tasks.dexterous.pipeline",
    "clip_object": "extreme_motion_retargeting.tasks.dexterous.pipeline",
    "retarget_clip": "extreme_motion_retargeting.tasks.dexterous.pipeline",
    "RetargetResult": "extreme_motion_retargeting.tasks.dexterous.result",
    "solver_diagnostics": "extreme_motion_retargeting.tasks.dexterous.result",
    "savgol_trajectory": "extreme_motion_retargeting.tasks.dexterous.filter",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'extreme_motion_retargeting.tasks.dexterous' has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY))


__all__ = list(_LAZY)
