"""Disk cache of derived tables: ``<CACHE_DIR>/derived/<kind>_<key>.npz``.

For arrays that depend only on files and settings (a robot's rest-pose frames, a hand's pad shape
operators), take longer to rebuild than to read and are rebuilt by every process. The key
(:func:`array_key`) is a hash of everything the table is built from, the source code of its builder
included, so an edit of the builder or of an input gives a new file; a stored table is read back bit
for bit (``np.savez``, no compression, no conversion).

``EMR_ARRAY_CACHE=0`` turns the cache off: every table is rebuilt and nothing is read or written.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ARRAY_CACHE_ENV = "EMR_ARRAY_CACHE"
ARRAY_CACHE_SUBDIR = "derived"


def array_cache_dir() -> Path | None:
    """``<CACHE_DIR>/derived``, or None when ``EMR_ARRAY_CACHE`` is ``0`` / ``off`` / ``false``."""
    if os.environ.get(ARRAY_CACHE_ENV, "1").strip().lower() in ("0", "off", "false", "no", "none"):
        return None
    from extreme_motion_retargeting.paths import CACHE_DIR

    return CACHE_DIR / ARRAY_CACHE_SUBDIR


def _feed(h: Any, part: Any) -> None:
    """One key part into the hash, with its type, so that parts of different kinds never collide."""
    if isinstance(part, np.ndarray):
        a = np.ascontiguousarray(part)
        h.update(f"<array {a.dtype.str} {a.shape}>".encode())
        h.update(a.tobytes())
    elif isinstance(part, (bytes, bytearray)):
        h.update(f"<bytes {len(part)}>".encode())
        h.update(part)
    elif isinstance(part, Path):  # a file: its content, never its location
        data = part.read_bytes()
        h.update(f"<file {len(data)}>".encode())
        h.update(data)
    elif isinstance(part, dict):
        h.update(f"<dict {len(part)}>".encode())
        for k in sorted(part, key=repr):
            _feed(h, k)
            _feed(h, part[k])
    elif isinstance(part, (tuple, list)):
        h.update(f"<seq {len(part)}>".encode())
        for p in part:
            _feed(h, p)
    elif callable(part):  # a builder: its source code
        try:
            src = inspect.getsource(part)
        except (OSError, TypeError):
            src = f"{getattr(part, '__module__', '')}.{getattr(part, '__qualname__', repr(part))}"
        h.update(f"<code {len(src)}>".encode())
        h.update(src.encode())
    elif isinstance(part, (str, int, float, bool, type(None), np.generic)):
        h.update(f"<{type(part).__name__} {part!r}>".encode())
    else:
        raise TypeError(f"array_key: unsupported key part {type(part).__name__}")


def array_key(*parts: Any) -> str:
    """Hash of the key parts: arrays (dtype, shape, bytes), ``Path`` (the file's content), functions
    (their source code), strings / numbers / None, and tuples / lists / dicts of those."""
    h = hashlib.sha1()
    for p in parts:
        _feed(h, p)
    return h.hexdigest()[:24]


def cached_arrays(kind: str, key: str, build: Callable[[], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The arrays of ``build()``, from ``<kind>_<key>.npz`` when that file exists; otherwise built and
    stored (atomically, best effort: an unwritable or unreadable cache only costs a rebuild)."""
    base = array_cache_dir()
    if base is None:
        return build()
    path = base / f"{kind}_{key}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                return {k: data[k] for k in data.files}
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
    arrays = {k: np.asarray(v) for k, v in build().items()}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except OSError:
        pass
    return arrays


__all__ = ["ARRAY_CACHE_ENV", "array_cache_dir", "array_key", "cached_arrays"]
