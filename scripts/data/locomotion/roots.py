"""Roots and sibling loading for the locomotion dataset converters."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def _root(env: str, default: Path) -> Path:
    if not (v := os.environ.get(env)):
        return default
    return p if (p := Path(v).expanduser()).is_absolute() else REPO_ROOT / p


DATA_ROOT, THIRD_PARTY = (
    _root("EMR_DATA_DIR", REPO_ROOT / "data"),
    _root("EMR_THIRD_PARTY_DIR", REPO_ROOT / "third_party"),
)
RAW_DIR, DATASETS_DIR, BODY_MODELS_DIR = (
    DATA_ROOT / "raw_datasets" / "locomotion",
    DATA_ROOT / "datasets" / "locomotion",
    DATA_ROOT / "body_models",
)


def rel(path: str | os.PathLike[str]) -> str:
    """``path`` relative to the data root (else to the repository; else its file name only), for storing in outputs:
    never an absolute path.
    """
    p = Path(os.path.abspath(path))
    return next(
        (
            p.relative_to(r).as_posix()
            for root in (DATA_ROOT, REPO_ROOT)
            for r in (Path(os.path.abspath(root)), root.resolve())
            if p.is_relative_to(r)
        ),
        p.name,
    )


def load_sibling(name: str) -> ModuleType:
    """The module ``<this folder>/<name>.py``, loaded once by file path."""
    key = f"emr_data_locomotion_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
        sys.modules[key] = mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return sys.modules[key]


__all__ = ["BODY_MODELS_DIR", "DATASETS_DIR", "DATA_ROOT", "RAW_DIR", "REPO_ROOT", "THIRD_PARTY", "load_sibling", "rel"]
