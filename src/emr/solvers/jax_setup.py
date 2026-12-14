"""JAX process configuration shared by the frax solvers: CPU only, float64, one thread."""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import weakref
from typing import Any

SINGLE_THREAD_XLA_FLAGS = (
    "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    " --xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED"
)
JAX_CACHE_ENV, JAX_CACHE_MAX_BYTES = "EMR_JAX_CACHE", 4 * 2**30
MAP_LIMIT_DEFAULT, MAP_SPARE, FIRST_COMPILE_MAPS, MAX_COMPILE_FRACTION = 65_530, 5_000, 15_000, 0.35
_LIBC_TRIM: Any = None


def trim_heap() -> None:
    """Return freed C/C++ heap arenas (e.g. after XLA compilation or cache drops) to the OS on Linux glibc."""
    global _LIBC_TRIM
    if sys.platform != "linux":
        return
    if _LIBC_TRIM is None:
        try:
            _LIBC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
        except OSError:
            _LIBC_TRIM = False
    if _LIBC_TRIM:
        try:
            _LIBC_TRIM(0)
        except Exception:
            pass


def configure_jax_env() -> None:
    """Default ``JAX_PLATFORMS=cpu``, ``JAX_ENABLE_X64=1``, single-threaded ``XLA_FLAGS`` and the persistent compilation
    cache under ``<CACHE_DIR>/jax`` (unless ``EMR_JAX_CACHE=0``).
    """
    for k, v in (("JAX_PLATFORMS", "cpu"), ("JAX_ENABLE_X64", "1"), ("XLA_FLAGS", SINGLE_THREAD_XLA_FLAGS)):
        os.environ.setdefault(k, v)
    if os.environ.get(JAX_CACHE_ENV, "1") != "0":
        from emr.paths import CACHE_DIR

        for k, v in (
            ("JAX_COMPILATION_CACHE_DIR", str(CACHE_DIR / "jax")),
            ("JAX_COMPILATION_CACHE_MAX_SIZE", str(JAX_CACHE_MAX_BYTES)),
            ("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0"),
        ):
            os.environ.setdefault(k, v)


def map_count() -> int | None:
    """Memory mappings of this process (Linux; None elsewhere)."""
    try:
        with open("/proc/self/maps", "rb") as f:
            return sum(c.count(b"\n") for c in iter(lambda: f.read(65536), b""))
    except OSError:
        return None


def raw_map_limit() -> int | None:
    """``vm.max_map_count`` read from /proc, or None when it cannot be read (not Linux)."""
    try:
        with open("/proc/sys/vm/max_map_count", encoding="utf-8") as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


def map_limit() -> int:
    """``vm.max_map_count`` of this machine (``MAP_LIMIT_DEFAULT`` when it cannot be read)."""
    return raw_map_limit() or MAP_LIMIT_DEFAULT


class ProgramBudget:
    """The memory-map budget of every :class:`CompiledCache` of the process. :meth:`make_room` (called before a cache
    compiles a new program set) drops the least recently used program sets of all caches until the process's mappings
    plus the largest compile seen so far plus ``MAP_SPARE`` fit in ``vm.max_map_count``. The size of a compile is the
    growth of the mappings between two :meth:`make_room` calls (an upper bound: it also counts whatever else the process
    mapped in between). Only which programs stay compiled changes: a dropped set is compiled again (or loaded from the
    persistent cache) when it is needed, with the same results. If dropping every kept set still leaves too little room
    (programs outside the caches), JAX's own caches are cleared once per call as a last resort.
    """

    def __init__(self) -> None:
        self._caches: list[weakref.ReferenceType[CompiledCache]] = []
        self._clock, self._mark, self.largest, self.dropped, self.cleared, self.peak = (
            0,
            None,
            FIRST_COMPILE_MAPS,
            0,
            0,
            0,
        )

    def register(self, cache: CompiledCache) -> None:
        self._caches = [r for r in self._caches if r() is not None] + [weakref.ref(cache)]

    def tick(self) -> int:
        self._clock += 1
        return self._clock

    def make_room(self, cache: CompiledCache) -> int:
        """Room for one more program set in ``cache``; returns the number of sets dropped."""
        n, count = 0, map_count()
        while len(cache) >= (2 if count is None else cache.max_kept):
            cache.drop(min(cache, key=lambda k: cache.used.get(k, 0)))
            n += 1
        if count is None:
            if n:
                gc.collect()
                trim_heap()
            self.dropped += n
            return n
        limit, self.peak = map_limit(), max(self.peak, count)
        if self._mark is not None:
            self.largest = min(max(self.largest, count - self._mark), int(MAX_COMPILE_FRACTION * limit))
        if n:
            gc.collect()
            trim_heap()
            count = map_count() or count
        cleared = False
        while count + self.largest + MAP_SPARE > limit:
            live_caches = [c for c in (r() for r in self._caches) if c is not None]
            items = [(c.used.get(k, 0), c, k) for c in live_caches for k in c]
            if not items:
                if cleared:
                    break
                import jax

                jax.clear_caches()
                gc.collect()
                trim_heap()
                cleared, self.cleared, count = True, self.cleared + 1, map_count() or count
                print(f"program budget: cleared JAX caches ({count} of {limit} memory maps in use)", file=sys.stderr)
                continue
            _, vc, vk = min(items, key=lambda t: t[0])
            vc.drop(vk)
            n += 1
            gc.collect()
            trim_heap()
            count = map_count() or count
        self._mark, self.dropped = count, self.dropped + n
        return n

    def reclaim_if_needed(self, reserve: int | None = None) -> int:
        """Drop cached compiled programs (and clear JAX's caches as a last resort) if the process's memory
        mappings leave less than ``reserve`` below ``vm.max_map_count``. Never imports JAX when not yet loaded."""
        count = map_count()
        if count is None:
            return 0
        limit = map_limit()
        self.peak = max(self.peak, count)
        need = int(self.largest + MAP_SPARE if reserve is None else reserve)
        dropped, cleared = 0, False
        while count + need > limit:
            live_caches = [c for c in (r() for r in self._caches) if c is not None]
            items = [(c.used.get(k, 0), c, k) for c in live_caches for k in c]
            if not items:
                if cleared:
                    break
                if "jax" in sys.modules:
                    sys.modules["jax"].clear_caches()
                gc.collect()
                trim_heap()
                cleared, self.cleared, count = True, self.cleared + 1, map_count() or count
                continue
            _, vc, vk = min(items, key=lambda t: t[0])
            vc.drop(vk)
            dropped += 1
            gc.collect()
            trim_heap()
            count = map_count() or count
        self.dropped += dropped
        return dropped

    def summary(self) -> str:
        """One line for a run log: the peak mappings seen, the limit, the sets dropped."""
        self.peak = max(self.peak, map_count() or 0)
        return (
            f"program budget: peak {self.peak} of {map_limit()} memory maps, largest compile {self.largest}, "
            f"{self.dropped} program sets dropped{f', JAX caches cleared {self.cleared}x' if self.cleared else ''}"
        )


PROGRAMS = ProgramBudget()


class CompiledCache(dict):
    """Compiled program sets of one solver by key, under the process-wide budget (:data:`PROGRAMS`): call
    :meth:`make_room` before compiling a new set, :meth:`lookup` to get (and mark as used) a kept one. ``max_kept``:
    this cache's own cap.
    """

    def __init__(self, max_kept: int) -> None:
        super().__init__()
        self.max_kept, self.used = int(max_kept), {}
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
    """Expose ``n`` CPU devices to JAX (for batching clips over cores, e.g. frax's ``OfflineRetargeter``); returns the
    number of CPU devices JAX ends up with.
    """
    import jax

    try:
        jax.config.update("jax_num_cpu_devices", int(n))
    except RuntimeError:
        pass
    return len(jax.devices("cpu"))


def enable_x64() -> None:
    """Force float64 in JAX (imports JAX)."""
    import jax

    jax.config.update("jax_enable_x64", True)


__all__ = [
    "JAX_CACHE_ENV",
    "JAX_CACHE_MAX_BYTES",
    "PROGRAMS",
    "SINGLE_THREAD_XLA_FLAGS",
    "CompiledCache",
    "ProgramBudget",
    "configure_jax_env",
    "enable_x64",
    "map_count",
    "map_limit",
    "raw_map_limit",
    "set_cpu_device_count",
    "trim_heap",
]
