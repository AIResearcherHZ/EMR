"""Switch and in-process memos of the fast clip preparation (opt-in)."""

from __future__ import annotations

import contextlib
import os
import weakref
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from emr._platform import file_lock

FAST_PREP_ENV, _RESERVED = "EMR_FAST_PREP", 0
_ALL: weakref.WeakSet[Memo] | None = None


def fast_prep() -> bool:
    """Whether ``EMR_FAST_PREP`` is on (``1`` / ``true`` / ``yes`` / ``on``)."""
    return os.environ.get(FAST_PREP_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _plain(o: Any) -> bool:
    return o is None or isinstance(o, (bool, int, float, str))


class Memo:
    """A small most-recently-used memo (``limit`` entries) for objects keyed by content hashes or object identities. An
    identity key keeps a reference to its object, so the id cannot be reused while the entry lives.
    """

    def __init__(self, limit: int = 16) -> None:
        global _ALL
        self.limit, self._d = max(int(limit), _RESERVED), OrderedDict()
        _ALL = weakref.WeakSet() if _ALL is None else _ALL
        _ALL.add(self)

    def get(self, key: Any, build: Callable[[], Any]) -> Any:
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key][1]
        self._d[key] = (None, value := build())
        while len(self._d) > self.limit:
            self._d.popitem(last=False)
        return value

    def get_by_identity(self, objs: Any, build: Callable[[], Any]) -> Any:
        """Memo keyed by the identity of ``objs`` (an object or a list / tuple of objects; plain numbers, strings and
        None among them count by value).
        """
        seq = tuple(objs) if isinstance(objs, (list, tuple)) else (objs,)
        key = ("id",) + tuple(("v", o) if _plain(o) else id(o) for o in seq)
        if (
            (hit := self._d.get(key)) is not None
            and len(hit[0]) == len(seq)
            and all((a == b if _plain(b) else a is b) for a, b in zip(hit[0], seq, strict=True))
        ):
            self._d.move_to_end(key)
            return hit[1]
        self._d[key] = (seq, value := build())
        while len(self._d) > self.limit:
            self._d.popitem(last=False)
        return value

    def clear(self) -> None:
        self._d.clear()


@contextlib.contextmanager
def build_lock(path: Any):
    """Hold an exclusive lock on ``<path>.lock`` while building the cache file ``path``: worker processes that start on
    the same object (``--queue --order object``) build it once; the others wait and then read it (re-check ``path``
    inside the block). Where locking is unavailable the block just runs.
    """
    with file_lock(Path(path).with_name(Path(path).name + ".lock")):
        yield


def reserve(n: int) -> None:
    """Let every memo hold at least ``n`` entries (now and when made later): an object with many rigid bodies (one grid,
    shell and cavity union per body, and per hand for a mirrored left hand) would otherwise evict its own entries within
    one clip and lose the reuse without notice.
    """
    global _RESERVED
    _RESERVED = max(_RESERVED, int(n))
    for m in list(_ALL or ()):
        m.limit = max(m.limit, _RESERVED)


__all__ = ["FAST_PREP_ENV", "Memo", "build_lock", "fast_prep", "reserve"]
