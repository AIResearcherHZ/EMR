"""JAX process configuration shared by the frax solvers: CPU only, float64, one thread.

:func:`configure_jax_env` must run before JAX is first imported in the process (the solver
modules call it at import time). Variables already set in the environment win, so a caller can
still choose e.g. ``XLA_FLAGS`` itself; a process that imported JAX earlier keeps its own
settings, except for float64, which :func:`enable_x64` forces in any case.
"""

from __future__ import annotations

import os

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


# Each kept compiled set (an XLA CPU executable) maps thousands of memory regions; the kernel allows
# vm.max_map_count (65530 by default) per process.
MAP_FRACTION = 0.6


def room_for_compiled(n_kept: int, max_kept: int) -> bool:
    """Whether a solver may keep one more compiled set next to its ``n_kept`` (else it drops its least
    recently used): below ``max_kept`` and, on Linux, while the process maps fewer than
    ``MAP_FRACTION`` of ``vm.max_map_count`` memory regions (elsewhere: at most two sets)."""
    if n_kept >= max_kept:
        return False
    if n_kept == 0:
        return True
    try:
        with open("/proc/sys/vm/max_map_count") as f:
            limit = int(f.read())
        with open("/proc/self/maps", "rb") as f:
            used = sum(1 for _ in f)
    except (OSError, ValueError):
        return n_kept < 2
    return used < MAP_FRACTION * limit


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


__all__ = ["JAX_CACHE_ENV", "JAX_CACHE_MAX_BYTES", "MAP_FRACTION", "SINGLE_THREAD_XLA_FLAGS", "configure_jax_env", "enable_x64",
           "room_for_compiled", "set_cpu_device_count"]
