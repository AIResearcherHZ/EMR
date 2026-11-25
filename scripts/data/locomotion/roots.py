"""Roots and sibling loading for the locomotion dataset converters.

The converters run in third-party environments (SOMA-X, lafan_to_smplx) that do not have EMR
installed, so the roots are resolved here, the same way as ``extreme_motion_retargeting.paths``:

==================  ======================  ===============================================
root                environment variable    default
==================  ======================  ===============================================
data                ``EMR_DATA_DIR``        ``<repo>/data``
third-party code    ``EMR_THIRD_PARTY_DIR`` ``<repo>/third_party``
==================  ======================  ===============================================

Raw datasets are read from ``<data>/raw_datasets/locomotion/<dataset>/``, conversions are written to
``<data>/datasets/locomotion/<set>/``, body models come from ``<data>/body_models/``. Paths stored in
outputs are relative to the data root (:func:`rel`).

Sibling scripts are loaded by file path (:func:`load_sibling`), since script names repeat across the
``scripts/`` folders.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]


def _root(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


DATA_ROOT = _root("EMR_DATA_DIR", REPO_ROOT / "data")
THIRD_PARTY = _root("EMR_THIRD_PARTY_DIR", REPO_ROOT / "third_party")
RAW_DIR = DATA_ROOT / "raw_datasets" / "locomotion"
DATASETS_DIR = DATA_ROOT / "datasets" / "locomotion"
BODY_MODELS_DIR = DATA_ROOT / "body_models"


def rel(path: str | os.PathLike[str]) -> str:
    """``path`` relative to the data root (else to the repository; else its file name only), for storing
    in outputs: never an absolute path."""
    p = Path(os.path.abspath(path))  # not resolved: raw datasets are links to other storage
    for root in (DATA_ROOT, REPO_ROOT):
        for r in (Path(os.path.abspath(root)), root.resolve()):
            if p.is_relative_to(r):
                return p.relative_to(r).as_posix()
    return p.name


def load_sibling(name: str) -> ModuleType:
    """The module ``<this folder>/<name>.py``, loaded once by file path."""
    key = f"emr_data_locomotion_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, HERE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


__all__ = ["BODY_MODELS_DIR", "DATASETS_DIR", "DATA_ROOT", "RAW_DIR", "REPO_ROOT", "THIRD_PARTY", "load_sibling", "rel"]
