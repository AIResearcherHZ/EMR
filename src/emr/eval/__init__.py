"""Evaluation: the scorers every method is graded by."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "CONE_DEG": "emr.eval.metrics",
    "DELTA_C": "emr.eval.metrics",
    "PALM_LABEL": "emr.eval.metrics",
    "TABLE_ROWS": "emr.eval.metrics",
    "AnchorFrameRecords": "emr.eval.metrics",
    "ClipMetrics": "emr.eval.metrics",
    "aggregate": "emr.eval.metrics",
    "combine_beds": "emr.eval.metrics",
    "evaluate_trajectory": "emr.eval.metrics",
    "format_table": "emr.eval.metrics",
    "link_visual_watertight": "emr.eval.metrics",
    "penetration_from_field": "emr.eval.metrics",
    "penetration_per_frame": "emr.eval.metrics",
    "penetration_volume_per_frame": "emr.eval.metrics",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.eval' has no attribute {name!r}")


__all__ = list(_LAZY)
