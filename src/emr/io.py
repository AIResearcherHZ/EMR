"""Atomic file persistence and integrity checks for retargeting outputs and checkpoints.

Writes go to a sibling temporary file in the destination directory and are promoted with
``os.replace`` after the file handle is closed (required on Windows and atomic on POSIX),
so an interrupted or killed run never leaves a truncated ``.npz`` or ``.json`` at the final path.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes, *, fsync: bool = False) -> Path:
    """Write ``data`` to a sibling temp file and atomically replace ``path``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def atomic_write_text(
    path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8", fsync: bool = False
) -> Path:
    """Atomically write UTF-8 (or ``encoding``) text to ``path``."""
    return atomic_write_bytes(path, text.encode(encoding), fsync=fsync)


def atomic_write_json(
    path: str | os.PathLike[str],
    obj: Any,
    *,
    indent: int | None = 1,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
    trailing_newline: bool = True,
    fsync: bool = False,
) -> Path:
    """Atomically serialize ``obj`` to JSON at ``path``."""
    text = json.dumps(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    if trailing_newline:
        text += "\n"
    return atomic_write_text(path, text, fsync=fsync)


def atomic_savez(
    path: str | os.PathLike[str], *, compressed: bool = False, fsync: bool = False, **arrays: Any
) -> Path:
    """Atomically write a NumPy ``.npz`` archive to ``path`` (uncompressed or compressed).

    Appends ``.npz`` when ``path`` does not already end with ``.npz``, matching :func:`numpy.savez`.
    """
    dst = Path(path)
    if dst.suffix != ".npz":
        dst = dst.with_name(dst.name + ".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}.", suffix=".tmp.npz")
    tmp = Path(tmp_name)
    writer = np.savez_compressed if compressed else np.savez
    try:
        with os.fdopen(fd, "wb") as f:
            writer(f, **arrays)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def is_valid_npz(path: str | os.PathLike[str], required_keys: Sequence[str] = ()) -> bool:
    """Return True iff ``path`` is a readable, non-empty zip archive containing every key in ``required_keys``."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size == 0:
            return False
        with zipfile.ZipFile(p, "r") as zf:
            names = set(zf.namelist())
        return all(f"{k}.npy" in names for k in required_keys)
    except (OSError, zipfile.BadZipFile, ValueError):
        return False


__all__ = [
    "atomic_savez",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "is_valid_npz",
]
