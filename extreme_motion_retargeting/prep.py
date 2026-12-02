"""Switch and in-process memos of the fast clip preparation (opt-in).

``EMR_FAST_PREP=1`` (``scripts/retarget/dexterous.py --fast-prep``) turns on the reuse of work that
depends on the object alone, not on the clip, so a process that solves many clips (a worker, see
``--queue``) does it once per object instead of once per clip:

* the rasterized shell of an object mesh (:func:`extreme_motion_retargeting.geometry.cavity.shell_solid`,
  the first step of the per-clip open-object pocket) and its distance transform: kept in memory
  and in the disk cache of derived tables (:mod:`extreme_motion_retargeting.array_cache`);
* the object's distance grid as read from the disk cache (one read per object and process);
* the padded device copy of a distance grid (:func:`.tasks.dexterous.surface_polish.grid_args`),
  one per grid object instead of one per call;
* the warm-up batches of the surface polish (they only compile; a shape that is already compiled
  is not run again).

The memos are keyed by content (mesh hashes, cache paths) or by the identity of objects that are
themselves kept per content (grids, the cavity-filled solids of ``eval.grab_bench.scoring_solid``), so
they work for any dataset whose clips come through ``eval.grab_bench.clip_from_episode``; an object
with many rigid bodies raises the memo sizes (:func:`reserve`).

Every memo returns what the original code computes, bit for bit: the trajectories and metrics do
not change. Off (the default), every clip prepares its objects itself.
"""

from __future__ import annotations

import contextlib
import os
import weakref
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

FAST_PREP_ENV = "EMR_FAST_PREP"


def fast_prep() -> bool:
    """Whether ``EMR_FAST_PREP`` is on (``1`` / ``true`` / ``yes`` / ``on``)."""
    return os.environ.get(FAST_PREP_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _plain(o: Any) -> bool:
    return o is None or isinstance(o, (bool, int, float, str))


_ALL: "weakref.WeakSet[Memo]" = None  # type: ignore[assignment]


class Memo:
    """A small most-recently-used memo (``limit`` entries) for objects keyed by content hashes or
    object identities. An identity key keeps a reference to its object, so the id cannot be reused
    while the entry lives."""

    def __init__(self, limit: int = 16) -> None:
        global _ALL
        self.limit = max(int(limit), _RESERVED)
        self._d: OrderedDict = OrderedDict()
        if _ALL is None:
            _ALL = weakref.WeakSet()
        _ALL.add(self)

    def get(self, key: Any, build: Callable[[], Any]) -> Any:
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key][1]
        value = build()
        self._d[key] = (None, value)
        while len(self._d) > self.limit:
            self._d.popitem(last=False)
        return value

    def get_by_identity(self, objs: Any, build: Callable[[], Any]) -> Any:
        """Memo keyed by the identity of ``objs`` (an object or a list / tuple of objects; plain
        numbers, strings and None among them count by value)."""
        seq = tuple(objs) if isinstance(objs, (list, tuple)) else (objs,)
        key = ("id",) + tuple(("v", o) if _plain(o) else id(o) for o in seq)
        hit = self._d.get(key)
        if hit is not None and len(hit[0]) == len(seq) and all(
                (a == b if _plain(b) else a is b) for a, b in zip(hit[0], seq)):
            self._d.move_to_end(key)
            return hit[1]
        value = build()
        self._d[key] = (seq, value)
        while len(self._d) > self.limit:
            self._d.popitem(last=False)
        return value

    def clear(self) -> None:
        self._d.clear()


_RESERVED = 0


@contextlib.contextmanager
def build_lock(path: Any):
    """Hold an exclusive lock on ``<path>.lock`` while building the cache file ``path``: worker processes
    that start on the same object (``--queue --order object``) build it once; the others wait and then
    read it (re-check ``path`` inside the block). Where locking is unavailable the block just runs."""
    try:
        import fcntl
    except ImportError:  # not POSIX
        yield
        return
    lock = Path(path).with_name(Path(path).name + ".lock")
    try:
        lock.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock, "a")
    except OSError:
        yield
        return
    try:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()


def reserve(n: int) -> None:
    """Let every memo hold at least ``n`` entries (now and when made later): an object with many rigid
    bodies (one grid, shell and cavity union per body, and per hand for a mirrored left hand) would
    otherwise evict its own entries within one clip and lose the reuse without notice."""
    global _RESERVED
    _RESERVED = max(_RESERVED, int(n))
    for m in list(_ALL or ()):
        m.limit = max(m.limit, _RESERVED)


__all__ = ["FAST_PREP_ENV", "Memo", "build_lock", "fast_prep", "reserve"]
