"""Path roots of EMR."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

PACKAGE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_DIR.parent.parent
CONFIG_DIR: Path = PACKAGE_DIR / "configs"
ASSETS_ENV, DATA_ENV, CACHE_ENV, OUTPUTS_ENV = "EMR_ASSETS_DIR", "EMR_DATA_DIR", "EMR_CACHE_DIR", "EMR_OUTPUTS_DIR"
GRAB_ENV, ARCTIC_ENV, OAKINK2_ENV = "EMR_GRAB_DIR", "EMR_ARCTIC_DIR", "EMR_OAKINK2_DIR"
HOI_DATASET_ENV = "EMR_HOI_DATASET_DIR"
HUMANML3D_ENV = "EMR_HUMANML3D_DIR"
MANO_ENV, BODY_MODELS_ENV, RAW_DATASETS, DATASETS = "EMR_MANO_DIR", "EMR_BODY_MODELS_DIR", "raw_datasets", "datasets"
TASKS: tuple[str, ...] = ("locomotion", "dexterous", "hoi", "parkour")


def _root(env: str, default: str) -> Path:
    path = Path(v) if (v := os.environ.get(env)) else Path(default)
    return path if path.is_absolute() else REPO_ROOT / path


ASSETS_DIR, DATA_DIR, CACHE_DIR, OUTPUTS_DIR = (
    _root(ASSETS_ENV, "assets"),
    _root(DATA_ENV, "data"),
    _root(CACHE_ENV, "cache"),
    _root(OUTPUTS_ENV, "outputs"),
)


def resolve_data_path(path: str | os.PathLike[str]) -> Path:
    """A path relative to the data root (absolute paths are returned as given)."""
    path = Path(path)
    direct = DATA_DIR / path
    if path.is_absolute() or direct.exists():
        return direct
    for top in (DATASETS, RAW_DATASETS):
        for task in TASKS:
            if (candidate := DATA_DIR / top / task / path).exists():
                return candidate
    return direct


def default_grab_dir() -> Path:
    """GRAB root: ``$EMR_GRAB_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/grab``."""
    return _root(GRAB_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "grab"))


def default_arctic_dir() -> Path:
    """ARCTIC root (the release's ``arctic_data/data``: ``raw_seqs/``, ``meta/``): ``$EMR_ARCTIC_DIR`` or
    ``<DATA_DIR>/raw_datasets/dexterous/arctic``.
    """
    return _root(ARCTIC_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "arctic"))


def default_oakink2_dir() -> Path:
    """OakInk2 root (the release's ``data``: ``anno_preview/``, ``program/``, ``object_repair/``): ``$EMR_OAKINK2_DIR``
    or ``<DATA_DIR>/raw_datasets/dexterous/oakink2``.
    """
    return _root(OAKINK2_ENV, str(DATA_DIR / RAW_DATASETS / "dexterous" / "oakink2"))


def default_hoi_dataset_dir() -> Path:
    """Unified ``hoi_dataset`` root (with ``original/motions/`` and ``metadata/tiers/``): ``$EMR_HOI_DATASET_DIR``
    or ``<DATA_DIR>/datasets/hoi/hoi_dataset``.
    """
    return _root(HOI_DATASET_ENV, str(DATA_DIR / DATASETS / "hoi" / "hoi_dataset"))


def default_humanml3d_dir() -> Path:
    """HumanML3D SMPL-X folder (``*.npz`` with ``output_up='y'`` and pelvis ``trans``): ``$EMR_HUMANML3D_DIR``
    or ``<DATA_DIR>/raw_datasets/locomotion/humanml3d/smplx``.
    """
    return _root(HUMANML3D_ENV, str(DATA_DIR / RAW_DATASETS / "locomotion" / "humanml3d" / "smplx"))


def default_mano_dir() -> Path:
    """Directory with ``MANO_RIGHT.pkl`` (searched recursively): ``$EMR_MANO_DIR`` or ``<DATA_DIR>/body_models``."""
    return _root(MANO_ENV, str(DATA_DIR / "body_models"))


def default_body_models_dir() -> Path:
    """Folder with ``smplx/SMPLX_<GENDER>.npz``: ``$EMR_BODY_MODELS_DIR`` or ``<DATA_DIR>/body_models``."""
    return _root(BODY_MODELS_ENV, str(DATA_DIR / "body_models"))


def resolve_repo_path(path: str | os.PathLike[str]) -> Path:
    """A path as given when absolute, else relative to the repository root."""
    return p if (p := Path(path)).is_absolute() else REPO_ROOT / p


def relative_to_root(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> str | None:
    """``path`` relative to ``root`` as a POSIX string, or None when it lies outside."""
    same = lambda p: ".." not in Path(p).parts or os.path.realpath(os.path.abspath(p)) == os.path.realpath(p)  # noqa: E731
    spelled, root_spelled = Path(os.path.abspath(path)), Path(os.path.abspath(root))
    if spelled.is_relative_to(root_spelled) and same(path) and same(root):
        return spelled.relative_to(root_spelled).as_posix()
    resolved, root_resolved = Path(path).resolve(), Path(root).resolve()
    return resolved.relative_to(root_resolved).as_posix() if resolved.is_relative_to(root_resolved) else None


def check_relative(obj: Any, where: str = "meta") -> None:
    """Refuse a value to be stored when any string in it (nested mappings, lists, tuples) is an absolute path on POSIX
    or Windows, whichever OS runs: ``/x``, ``\\x``, ``\\\\server\\share\\x``, ``C:\\x``, ``C:/x``. ``where`` names the
    value in the error.
    """
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            check_relative(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_relative(v, f"{where}[{i}]")
    elif isinstance(obj, str) and (obj.startswith(("/", "\\")) or (len(obj) > 2 and obj[1] == ":" and obj[2] in "\\/")):
        raise ValueError(f"{where} is an absolute path ({obj!r}); store it relative to a named root")


def show_path(path: str | os.PathLike[str]) -> str:
    """Path for printing / storing: repository-relative when inside the repository, else its name."""
    return rel if (rel := relative_to_root(path, REPO_ROOT)) is not None else Path(path).name


def use_relative_warning_paths() -> None:
    """Print warnings with repository-relative file names (for logs that are kept)."""
    import warnings

    if getattr(warnings.formatwarning, "_emr_relative", False):
        return
    default = warnings.formatwarning

    def formatwarning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        line: str | None = None,
    ) -> str:
        p = Path(filename)
        return default(
            message,
            category,
            p.relative_to(REPO_ROOT).as_posix() if (p.is_absolute() and p.is_relative_to(REPO_ROOT)) else filename,
            lineno,
            line,
        )

    formatwarning._emr_relative = True
    warnings.formatwarning = formatwarning  # ty: ignore[invalid-assignment]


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
    "HOI_DATASET_ENV",
    "HUMANML3D_ENV",
    "MANO_ENV",
    "OAKINK2_ENV",
    "OUTPUTS_DIR",
    "OUTPUTS_ENV",
    "PACKAGE_DIR",
    "RAW_DATASETS",
    "REPO_ROOT",
    "TASKS",
    "check_relative",
    "default_arctic_dir",
    "default_body_models_dir",
    "default_grab_dir",
    "default_hoi_dataset_dir",
    "default_humanml3d_dir",
    "default_mano_dir",
    "default_oakink2_dir",
    "resolve_data_path",
    "relative_to_root",
    "resolve_repo_path",
    "show_path",
    "use_relative_warning_paths",
]
