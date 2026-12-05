"""JAX process configuration shared by the frax solvers: CPU only, float64, one thread.

:func:`configure_jax_env` must run before JAX is first imported in the process (the solver
modules call it at import time). Variables already set in the environment win, so a caller can
still choose e.g. ``XLA_FLAGS`` itself; a process that imported JAX earlier keeps its own
settings, except for float64, which :func:`enable_x64` forces in any case.
"""

from __future__ import annotations

import os
from typing import Any

# One XLA CPU thread: the per-frame solves are small and sequential, and runs are parallelized
# over processes (one core each) instead.
SINGLE_THREAD_XLA_FLAGS = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"


# Persistent XLA compilation cache: compiled programs are stored on disk and reused by later processes,
# which skips most of the per-shape compile time (about 65 -> 14 s per clip for the dexterous solver on
# GRAB; the results are the same). Capped in size; ``EMR_JAX_CACHE=0`` turns it off.
JAX_CACHE_ENV = "EMR_JAX_CACHE"
JAX_CACHE_MAX_BYTES = 4 * 2**30


def configure_jax_env() -> None:
    """Default ``JAX_PLATFORMS=cpu``, ``JAX_ENABLE_X64=1``, single-threaded ``XLA_FLAGS`` and the persistent
    compilation cache under ``<CACHE_DIR>/jax`` (unless ``EMR_JAX_CACHE=0``)."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("XLA_FLAGS", SINGLE_THREAD_XLA_FLAGS)
    if os.environ.get(JAX_CACHE_ENV, "1") != "0":
        from extreme_motion_retargeting.paths import CACHE_DIR

        # the directory is resolved at run time (CACHE_DIR follows EMR_CACHE_DIR); nothing stores it
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(CACHE_DIR / "jax"))
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", str(JAX_CACHE_MAX_BYTES))
        # JAX stores only programs that took over 1 s to compile; the many that take 0.1-1 s (kinematics
        # of a block of frames, the smoothing's linearisation) were compiled again by every process
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")


# --------------------------------------------------------------------------- process-wide program budget
# XLA CPU maps every compiled kernel in three small sections, so one compiled solver set holds 10,000-15,000
# memory mappings; a process may hold vm.max_map_count of them (65,530 by default), past which the next
# compilation aborts the process ("LLVM ERROR: Unable to allocate section memory"). Several solvers in one
# process (the dexterous methods of one run, the hands of a two-hand solve) share that limit, so the room for
# the next compile is checked against the whole process, not per solver.
MAP_LIMIT_DEFAULT = 65_530  # vm.max_map_count when it cannot be read
MAP_SPARE = 5_000  # mappings kept free besides the next compile (arrays, libraries, programs outside the caches)
FIRST_COMPILE_MAPS = 15_000  # assumed size of a compile until one has been seen
MAX_COMPILE_FRACTION = 0.35  # cap of that estimate (share of the limit)


def map_count() -> int | None:
    """Memory mappings of this process (Linux; None elsewhere)."""
    try:
        with open("/proc/self/maps", "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return None


def map_limit() -> int:
    """``vm.max_map_count`` of this machine (``MAP_LIMIT_DEFAULT`` when it cannot be read)."""
    try:
        with open("/proc/sys/vm/max_map_count", encoding="utf-8") as f:
            return int(f.read())
    except (OSError, ValueError):
        return MAP_LIMIT_DEFAULT


class ProgramBudget:
    """The memory-map budget of every :class:`CompiledCache` of the process. :meth:`make_room` (called before
    a cache compiles a new program set) drops the least recently used program sets of all caches until the
    process's mappings plus the largest compile seen so far plus ``MAP_SPARE`` fit in ``vm.max_map_count``.
    The size of a compile is the growth of the mappings between two :meth:`make_room` calls (an upper bound:
    it also counts whatever else the process mapped in between). Only which programs stay compiled changes:
    a dropped set is compiled again (or loaded from the persistent cache) when it is needed, with the same
    results. If dropping every kept set still leaves too little room (programs outside the caches), JAX's own
    caches are cleared once per call as a last resort."""

    def __init__(self) -> None:
        self._caches: list = []  # weak references to the registered caches
        self._clock = 0
        self._mark: int | None = None  # mappings right after the last make_room
        self.largest = FIRST_COMPILE_MAPS
        self.dropped = 0
        self.cleared = 0  # last-resort clears of JAX's caches
        self.peak = 0  # the most mappings seen by make_room (diagnostics)

    def register(self, cache: "CompiledCache") -> None:
        import weakref

        self._caches = [r for r in self._caches if r() is not None] + [weakref.ref(cache)]

    def tick(self) -> int:
        self._clock += 1
        return self._clock

    def _oldest(self):
        best = None
        for ref in self._caches:
            c = ref()
            if c is None:
                continue
            for k in c:
                if best is None or c.used.get(k, 0) < best[0].used.get(best[1], 0):
                    best = (c, k)
        return best

    def make_room(self, cache: "CompiledCache") -> int:
        """Room for one more program set in ``cache``; returns the number of sets dropped."""
        import gc

        n = 0
        while len(cache) >= cache.max_kept:  # the cache's own cap
            cache.drop(next(iter(sorted(cache, key=lambda k: cache.used.get(k, 0)))))
            n += 1
        count = map_count()
        if count is None:  # no map count (not Linux): at most two sets per cache
            while len(cache) >= 2:
                cache.drop(next(iter(sorted(cache, key=lambda k: cache.used.get(k, 0)))))
                n += 1
            if n:
                gc.collect()
            self.dropped += n
            return n
        limit = map_limit()
        self.peak = max(self.peak, count)
        if self._mark is not None:
            self.largest = min(max(self.largest, count - self._mark), int(MAX_COMPILE_FRACTION * limit))
        if n:
            gc.collect()
            count = map_count() or count
        cleared = False
        while count + self.largest + MAP_SPARE > limit:
            victim = self._oldest()
            if victim is None:
                if cleared:
                    break
                import sys

                import jax

                jax.clear_caches()  # programs outside the caches (jitted helpers): rebuilt when next called
                gc.collect()
                cleared = True
                self.cleared += 1
                count = map_count() or count
                print(f"program budget: cleared JAX caches ({count} of {limit} memory maps in use)", file=sys.stderr)
                continue
            victim[0].drop(victim[1])
            n += 1
            gc.collect()
            count = map_count() or count
        self._mark = count
        self.dropped += n
        return n

    def summary(self) -> str:
        """One line for a run log: the peak mappings seen, the limit, the sets dropped."""
        now = map_count()
        if now is not None:
            self.peak = max(self.peak, now)
        return (f"program budget: peak {self.peak} of {map_limit()} memory maps, largest compile {self.largest}, "
                f"{self.dropped} program sets dropped" + (f", JAX caches cleared {self.cleared}x" if self.cleared else ""))


PROGRAMS = ProgramBudget()


class CompiledCache(dict):
    """Compiled program sets of one solver by key, under the process-wide budget (:data:`PROGRAMS`): call
    :meth:`make_room` before compiling a new set, :meth:`lookup` to get (and mark as used) a kept one.
    ``max_kept``: this cache's own cap."""

    def __init__(self, max_kept: int) -> None:
        super().__init__()
        self.max_kept = int(max_kept)
        self.used: dict = {}
        PROGRAMS.register(self)

    def lookup(self, key: Any) -> Any:
        if key not in self:
            return None
        self.used[key] = PROGRAMS.tick()
        return self[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.used[key] = PROGRAMS.tick()
        super().__setitem__(key, value)

    def drop(self, key: Any) -> None:
        self.pop(key, None)
        self.used.pop(key, None)

    def clear(self) -> None:
        super().clear()
        self.used.clear()

    def make_room(self) -> int:
        return PROGRAMS.make_room(self)


def set_cpu_device_count(n: int) -> int:
    """Expose ``n`` CPU devices to JAX (for batching clips over cores, e.g. frax's
    ``OfflineRetargeter``); returns the number of CPU devices JAX ends up with.

    Takes effect only before the JAX backend is initialised (the first computation or
    ``jax.devices()`` call); afterwards the existing device count is kept and returned.
    """
    import jax

    try:
        jax.config.update("jax_num_cpu_devices", int(n))
    except RuntimeError:  # backend already initialised
        pass
    return len(jax.devices("cpu"))


def enable_x64() -> None:
    """Force float64 in JAX (imports JAX)."""
    import jax

    jax.config.update("jax_enable_x64", True)


__all__ = ["JAX_CACHE_ENV", "JAX_CACHE_MAX_BYTES", "PROGRAMS", "SINGLE_THREAD_XLA_FLAGS", "CompiledCache",
           "ProgramBudget", "configure_jax_env", "enable_x64", "map_count", "map_limit", "set_cpu_device_count"]
