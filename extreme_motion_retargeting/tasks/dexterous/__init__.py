"""Dexterous retargeting: CARD-style contact-anchored hand retargeting solved with frax."""

from __future__ import annotations

import importlib
from typing import Any

_PKG = "extreme_motion_retargeting.tasks.dexterous"
_LAZY = {
    name: f"{_PKG}.{mod}"
    for mod, names in (
        ("config", ("SolverConfig", "load_task_config", "InteractionMeshSettings")),
        ("init", ("GeometricInitializer",)),
        ("thumb_map", ("ThumbAffineMap", "default_thumb_map")),
        ("costs", ("CostTerms", "FrameTargets", "evaluate_costs")),
        ("pseudo_object", ("PseudoObject", "LocalPseudoObject", "MeshObjectSDF")),
        ("setup", ("DexterousSetup", "robot_contact_anchors")),
        ("solver", ("FraxRetargeter", "FraxSettings", "frax_settings")),
        ("interaction_mesh", ("InteractionMeshRetargeter",)),
        ("pipeline", ("DexterousPipeline", "clip_object", "retarget_clip")),
        ("result", ("RetargetResult", "solver_diagnostics")),
        ("filter", ("savgol_trajectory",)),
    )
    for name in names
}


def __getattr__(name: str) -> Any:
    if (module := _LAZY.get(name)) is None:
        raise AttributeError(f"module {_PKG!r} has no attribute {name!r}")
    globals()[name] = val = getattr(importlib.import_module(module), name)
    return val


def __dir__() -> list[str]:
    return sorted(list(globals()) + list(_LAZY))


__all__ = list(_LAZY)
