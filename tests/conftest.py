"""Shared pytest hooks: keep long multi-module JAX test runs under Linux ``vm.max_map_count``."""

from __future__ import annotations

import gc
import sys

import pytest

from emr.solvers.jax_setup import PROGRAMS, trim_heap

# Leave generous headroom below vm.max_map_count (typically 65,530) before starting the next test module.
_MODULE_MAP_RESERVE = 28_000


@pytest.fixture(scope="module", autouse=True)
def _reclaim_memory_maps_between_modules():
    yield
    if "jax" in sys.modules:
        gc.collect()
        PROGRAMS.reclaim_if_needed(reserve=_MODULE_MAP_RESERVE)
        trim_heap()
