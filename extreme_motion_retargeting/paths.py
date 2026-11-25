"""Path roots of EMR.

Every stored path in the project is relative to one of these roots; nothing absolute is ever
written to disk. Each root has a repository-relative default and can be redirected with an
environment variable (read once, at import time):

==============  ======================  ==========================================================
Root            Environment variable    Default (relative to the repository root)
==============  ======================  ==========================================================
``ASSETS_DIR``  ``EMR_ASSETS_DIR``      ``assets/`` (robot models; ``scripts/setup/fetch_assets.py``)
``DATA_DIR``    ``EMR_DATA_DIR``        ``data/`` (licensed datasets and body models)
``CACHE_DIR``   ``EMR_CACHE_DIR``       ``cache/`` (derived geometry, anchors, thumb maps)
``OUTPUTS_DIR`` ``EMR_OUTPUTS_DIR``     ``outputs/`` (runs, results, videos)
==============  ======================  ==========================================================

Under the data root, datasets are laid out by task: ``raw_datasets/<task>/<dataset>/`` holds the
releases as published and ``datasets/<task>/<set>/`` the converted motions (``<task>``:
``locomotion``, ``dexterous``, ``hoi``); ``body_models/`` holds SMPL / SMPL-X / MANO.
:func:`resolve_data_path` also finds paths stored before that layout (relative to the data root,
e.g. ``lafan1_smplx/<clip>.npz``).

The dataset roots are resolved by their loaders: GRAB from ``EMR_GRAB_DIR`` (default
``<DATA_DIR>/raw_datasets/dexterous/grab``), ARCTIC from ``EMR_ARCTIC_DIR`` (default
``<DATA_DIR>/raw_datasets/dexterous/arctic``), OakInk2 from ``EMR_OAKINK2_DIR`` (default
``<DATA_DIR>/raw_datasets/dexterous/oakink2``), MANO from ``EMR_MANO_DIR`` (default
``<DATA_DIR>/body_models``) and the SMPL-X body models from ``EMR_BODY_MODELS_DIR`` (default
``<DATA_DIR>/body_models``, the folder that holds ``smplx/SMPLX_<GENDER>.npz``).
Configs shipped with the package (robot configs, task configs, the GRAB clip manifest) live in
``CONFIG_DIR`` inside the package.
"""

from __future__ import annotations

import os
from pathlib import Path

# extreme_motion_retargeting/paths.py -> parents[0] = package, [1] = repository root.
PACKAGE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_DIR.parent
CONFIG_DIR: Path = PACKAGE_DIR / "configs"

ASSETS_ENV = "EMR_ASSETS_DIR"
DATA_ENV = "EMR_DATA_DIR"
CACHE_ENV = "EMR_CACHE_DIR"
OUTPUTS_ENV = "EMR_OUTPUTS_DIR"
GRAB_ENV = "EMR_GRAB_DIR"
ARCTIC_ENV = "EMR_ARCTIC_DIR"
OAKINK2_ENV = "EMR_OAKINK2_DIR"
MANO_ENV = "EMR_MANO_DIR"
BODY_MODELS_ENV = "EMR_BODY_MODELS_DIR"

RAW_DATASETS = "raw_datasets"
DATASETS = "datasets"
TASKS: tuple[str, ...] = ("locomotion", "dexterous", "hoi")


def _root(env: str, default: str) -> Path:
    """``$env`` when set (relative values resolve against the repository root), else the default."""
    value = os.environ.get(env)
    path = Path(value) if value else Path(default)
    return path if path.is_absolute() else REPO_ROOT / path


ASSETS_DIR: Path = _root(ASSETS_ENV, "assets")
DATA_DIR: Path = _root(DATA_ENV, "data")
CACHE_DIR: Path = _root(CACHE_ENV, "cache")
OUTPUTS_DIR: Path = _root(OUTPUTS_ENV, "outputs")


def resolve_data_path(path: str | os.PathLike[str]) -> Path:
    """A path relative to the data root (absolute paths are returned as given).

    When ``<DATA_DIR>/<path>`` does not exist, the path is looked up in the task layout,
    ``datasets/<task>/<path>`` and then ``raw_datasets/<task>/<path>``, so names and stored paths
    from before that layout (``lafan1_soma_unitree40``, ``lafan1_smplx_eval69/<clip>.npz``,
    ``grab/s1/<clip>.npz``) still resolve. Returns ``<DATA_DIR>/<path>`` when nothing exists.
    """
    path = Path(path)
    direct = DATA_DIR / path
    if path.is_absolute() or direct.exists():
        return direct
    for top in (DATASETS, RAW_DATASETS):
        for task in TASKS:
            candidate = DATA_DIR / top / task / path
            if candidate.exists():
                return candidate
    return direct


def default_grab_dir() -> Path:
    """GRAB root: ``$EMR_GRAB_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/grab``."""
    return _root(GRAB_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "grab"))


def default_arctic_dir() -> Path:
    """ARCTIC root (the release's ``arctic_data/data``: ``raw_seqs/``, ``meta/``): ``$EMR_ARCTIC_DIR``
    or ``<DATA_DIR>/raw_datasets/dexterous/arctic``."""
    return _root(ARCTIC_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "arctic"))


def default_oakink2_dir() -> Path:
    """OakInk2 root (the release's ``data``: ``anno_preview/``, ``program/``, ``object_repair/``):
    ``$EMR_OAKINK2_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/oakink2``."""
    return _root(OAKINK2_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "oakink2"))


def default_mano_dir() -> Path:
    """Directory with ``MANO_RIGHT.pkl`` (searched recursively): ``$EMR_MANO_DIR`` or ``<DATA_DIR>/body_models``."""
    return _root(MANO_ENV, str(DATA_DIR / "body_models"))


def default_body_models_dir() -> Path:
    """Folder with ``smplx/SMPLX_<GENDER>.npz``: ``$EMR_BODY_MODELS_DIR`` or ``<DATA_DIR>/body_models``."""
    return _root(BODY_MODELS_ENV, str(DATA_DIR / "body_models"))


def resolve_repo_path(path: str | os.PathLike[str]) -> Path:
    """A path as given when absolute, else relative to the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def show_path(path: str | os.PathLike[str]) -> str:
    """Path for printing / storing: repository-relative when inside the repository, else its name."""
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.name


def use_relative_warning_paths() -> None:
    """Print warnings with repository-relative file names (for logs that are kept).

    The package is usually installed in editable mode, so module file names are absolute and
    Python's default warning format would put them into the logs.
    """
    import warnings

    if getattr(warnings.formatwarning, "_emr_relative", False):
        return
    default = warnings.formatwarning

    def formatwarning(message, category, filename, lineno, line=None):  # type: ignore[no-untyped-def]
        path = Path(filename)
        if path.is_absolute() and path.is_relative_to(REPO_ROOT):
            filename = path.relative_to(REPO_ROOT).as_posix()
        return default(message, category, filename, lineno, line)

    formatwarning._emr_relative = True  # type: ignore[attr-defined]
    warnings.formatwarning = formatwarning


__all__ = [
    "ARCTIC_ENV",
    "ASSETS_DIR",
    "ASSETS_ENV",
    "BODY_MODELS_ENV",
    "CACHE_DIR",
    "CACHE_ENV",
    "CONFIG_DIR",
    "DATA_DIR",
    "DATA_ENV",
    "DATASETS",
    "GRAB_ENV",
    "MANO_ENV",
    "OAKINK2_ENV",
    "OUTPUTS_DIR",
    "OUTPUTS_ENV",
    "PACKAGE_DIR",
    "RAW_DATASETS",
    "REPO_ROOT",
    "TASKS",
    "default_arctic_dir",
    "default_body_models_dir",
    "default_grab_dir",
    "default_mano_dir",
    "default_oakink2_dir",
    "resolve_data_path",
    "resolve_repo_path",
    "show_path",
    "use_relative_warning_paths",
]
