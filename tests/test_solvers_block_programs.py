"""solvers.block_programs: programs compiled for blocks of rows give, for any number of rows, the results
of programs compiled for that exact number."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64  # noqa: E402

configure_jax_env()
enable_x64()

import jax.numpy as jnp  # noqa: E402

from extreme_motion_retargeting.solvers.block_programs import MapProgram, RowProgram, ScanProgram  # noqa: E402

LENGTHS = (1, 5, 8, 9, 23)  # below, at and above the block size of 8, and several blocks


def _row(x, m):
    """One row: a matrix-vector product and a tuple of outputs of different shapes and dtypes."""
    y = jnp.tanh(m @ x)
    return y, (jnp.sum(y * y), jnp.argmax(y))


def test_row_and_map_programs_match_the_exact_length():
    rng = np.random.default_rng(0)
    exact = jax.jit(jax.vmap(_row))
    row = RowProgram(_row, (np.zeros(4), np.zeros((3, 4))), block=8)
    loop = MapProgram(_row, (np.zeros(4), np.zeros((3, 4))), block=8)
    for n in LENGTHS:
        x, m = rng.normal(size=(n, 4)), rng.normal(size=(n, 3, 4))
        ref = exact(x, m)
        for prog in (row, loop):
            y, (s, k) = prog(x, m)
            assert y.shape == (n, 3) and s.shape == (n,) and k.shape == (n,) and k.dtype == np.asarray(ref[1][1]).dtype
            np.testing.assert_allclose(y, np.asarray(ref[0]), rtol=0, atol=1e-14)
            np.testing.assert_allclose(s, np.asarray(ref[1][0]), rtol=0, atol=1e-14)
            np.testing.assert_array_equal(k, np.asarray(ref[1][1]))


def test_map_program_passes_constants_and_runs_no_padding_rows():
    rows = []

    def fn(x, scale):
        return jax.debug.callback(lambda v: rows.append(float(v)), x) or x * scale

    prog = MapProgram(lambda x, scale: x * scale, (np.zeros(()),), consts=(2.0,), block=8)
    x = np.arange(11.0)
    np.testing.assert_array_equal(prog(x, 3.0), 3.0 * x)
    np.testing.assert_array_equal(prog(x[:3], 0.5), 0.5 * x[:3])
    counted = MapProgram(fn, (np.zeros(()),), consts=(2.0,), block=8)
    counted(x, 1.0)
    jax.effects_barrier()
    assert sorted(rows) == list(x)  # 11 rows computed, not 16


def test_scan_program_carries_the_state_over_blocks():
    def step(state, row, dt):
        pos, vel = state
        vel = vel + dt * (row["force"] - 0.3 * vel)
        pos = pos + dt * vel
        return (pos, vel), (pos, jnp.sum(vel))

    def exact(state, rows, dt):
        return jax.lax.scan(lambda s, r: step(s, r, dt), state, rows)

    rng = np.random.default_rng(1)
    state = (np.zeros(3), np.ones(3))
    prog = ScanProgram(step, state, {"force": np.zeros(3)}, consts=(0.1,), block=8)
    for n in LENGTHS:
        rows = {"force": rng.normal(size=(n, 3))}
        (p_ref, v_ref), (ys_ref, s_ref) = jax.jit(exact)(tuple(jnp.asarray(s) for s in state), rows, 0.05)
        (p, v), (ys, s) = prog(tuple(jnp.asarray(s) for s in state), rows, 0.05)
        np.testing.assert_array_equal(np.asarray(p), np.asarray(p_ref))
        np.testing.assert_array_equal(np.asarray(v), np.asarray(v_ref))
        np.testing.assert_array_equal(ys, np.asarray(ys_ref))
        np.testing.assert_array_equal(s, np.asarray(s_ref))
    # no rows: the state as given and empty outputs of the right shapes
    (p, v), (ys, s) = prog(tuple(jnp.asarray(s) for s in state), {"force": np.zeros((0, 3))}, 0.05)
    assert ys.shape == (0, 3) and s.shape == (0,)
    np.testing.assert_array_equal(np.asarray(p), state[0])


def test_step_function_is_traced_once():
    calls = []

    def step(state, row):
        calls.append(1)
        return state + row, state

    ScanProgram(step, np.zeros(2), np.zeros(2), block=8)
    assert len(calls) == 1
    calls.clear()
    MapProgram(lambda x: (calls.append(1), x + 1.0)[1], (np.zeros(2),), block=8)
    assert len(calls) == 1


def test_map_program_with_several_block_sizes():
    """A call takes the smallest block that holds its rows (whole largest blocks first)."""
    rng = np.random.default_rng(2)
    exact = jax.jit(jax.vmap(_row))
    prog = MapProgram(_row, (np.zeros(4), np.zeros((3, 4))), block=(4, 8, 16))
    assert prog._progs == {}  # compiled on demand
    assert prog._plan(3) == [(0, 3, 4)] and prog._plan(8) == [(0, 8, 8)] and prog._plan(9) == [(0, 9, 16)]
    assert prog._plan(37) == [(0, 16, 16), (16, 16, 16), (32, 5, 8)]
    assert prog.prepare(5) > 0 and set(prog._progs) == {8}
    for n in (3, 8, 9, 16, 21, 37):
        x, m = rng.normal(size=(n, 4)), rng.normal(size=(n, 3, 4))
        ref = exact(x, m)
        y, (s, k) = prog(x, m)
        np.testing.assert_allclose(y, np.asarray(ref[0]), rtol=0, atol=1e-14)
        np.testing.assert_allclose(s, np.asarray(ref[1][0]), rtol=0, atol=1e-14)
        np.testing.assert_array_equal(k, np.asarray(ref[1][1]))
    assert set(prog._progs) == {4, 8, 16}


def test_program_cache_drops_the_least_recently_used(monkeypatch):
    """Over the mapping budget, make_room drops the oldest third of the droppable programs; under it,
    none; without a mapping count, all but ``max_droppable``."""
    from extreme_motion_retargeting.solvers import block_programs as bp

    count = [0]
    monkeypatch.setattr(bp, "map_count", lambda: count[0])
    cache = bp.ProgramCache(lambda key: key[0] == "sc", map_budget=100)
    cache[("base",)] = "kept"
    for k in range(6):
        cache[("sc", k)] = k
    assert cache.make_room() == 0 and len(cache) == 7  # under the budget
    _ = cache[("sc", 0)]  # used again: now the newest
    count[0] = 150
    assert cache.make_room() == 2 and ("sc", 1) not in cache and ("sc", 2) not in cache
    assert ("sc", 0) in cache and ("base",) in cache and cache.dropped == 2
    while cache.make_room():
        pass
    assert list(cache) == [("base",)]  # only what may not be dropped is left
    monkeypatch.setattr(bp, "map_count", lambda: None)
    cache = bp.ProgramCache(lambda key: key[0] == "sc", max_droppable=2)
    for k in range(5):
        cache[("sc", k)] = k
    assert cache.make_room() == 3 and sorted(cache) == [("sc", 3), ("sc", 4)]


def test_map_budget_follows_the_machine_limit(monkeypatch):
    from extreme_motion_retargeting.solvers import block_programs as bp

    monkeypatch.setattr(bp, "map_limit", lambda: 262_144)
    assert bp.ProgramCache(lambda key: True).map_budget == 262_144 - bp.MAP_RESERVE
    monkeypatch.setattr(bp, "map_limit", lambda: None)
    assert bp.ProgramCache(lambda key: True).map_budget == 65_530 - bp.MAP_RESERVE
    assert bp.map_count() is None or bp.map_count() > 0
