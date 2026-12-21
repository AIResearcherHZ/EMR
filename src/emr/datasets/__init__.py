"""Loaders of public demonstration datasets (GRAB, ...)."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY = {
    "GRAB_DIR_ENV": "emr.datasets.grab",
    "GRAB_SOURCE_FPS": "emr.datasets.grab",
    "GrabEpisode": "emr.datasets.grab",
    "HOI_BODY_DATASETS": "emr.datasets.hoi_body",
    "is_hoi_dataset_npz": "emr.datasets.hoi_body",
    "is_humanml3d_smplx_npz": "emr.datasets.humanml3d",
    "list_hoi_body_clips": "emr.datasets.hoi_body",
    "list_humanml3d_clips": "emr.datasets.humanml3d",
    "list_sequences": "emr.datasets.grab",
    "load_grab_body": "emr.datasets.grab",
    "load_grab_sequence": "emr.datasets.grab",
    "load_hoi_body": "emr.datasets.hoi_body",
    "load_humanml3d_smplx": "emr.datasets.humanml3d",
    "read_grab_body": "emr.datasets.grab",
    "read_hoi_body": "emr.datasets.hoi_body",
    "read_humanml3d_smplx": "emr.datasets.humanml3d",
    "read_manifest": "emr.datasets.grab",
    "resolve_grab_root": "emr.datasets.grab",
    "select_clips": "emr.datasets.grab",
    "sequence_stats": "emr.datasets.grab",
    "write_manifest": "emr.datasets.grab",
}


def __getattr__(name: str) -> Any:
    if (mod := _LAZY.get(name)) is not None:
        return getattr(importlib.import_module(mod), name)
    raise AttributeError(f"module 'emr.datasets' has no attribute {name!r}")


__all__ = list(_LAZY)
