"""Compiled JAX programs whose shapes do not depend on the number of rows (a clip's frames)."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from emr.solvers.jax_setup import map_count, trim_heap
from emr.solvers.jax_setup import raw_map_limit as map_limit

MAP_RESERVE = 20_000


def _rows(tree: Any) -> int:
    return len(jax.tree.leaves(tree)[0])


def _block(tree: Any, start: int, size: int) -> Any:
    return jax.tree.map(
        lambda x: (
            s
            if len(s := np.asarray(x)[start : start + size]) == size
            else np.concatenate([s, np.repeat(s[-1:], size - len(s), axis=0)], axis=0)
        ),
        tree,
    )


def _zeros(block: int, row: Any) -> Any:
    return jax.tree.map(lambda x: jnp.zeros((block,) + tuple(x.shape), x.dtype), row)


def _row_example(row: Any) -> Any:
    return jax.tree.map(
        lambda x: jnp.zeros(
            tuple((a := x if hasattr(x, "shape") and hasattr(x, "dtype") else np.asarray(x)).shape), a.dtype
        ),
        row,
    )


def _row(tree: Any, i: Any) -> Any:
    return jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, i, 0, keepdims=False), tree)


def _store(bufs: Any, values: Any, i: Any) -> Any:
    return jax.tree.map(lambda b, v: jax.lax.dynamic_update_index_in_dim(b, v.astype(b.dtype), i, 0), bufs, values)


def _join(outs: list[Any], shapes: Any, total: int, counts: list[int] | None = None) -> Any:
    if not outs:
        return jax.tree.map(lambda s: np.zeros((0,) + tuple(s.shape), s.dtype), shapes)
    if len(outs) == 1:
        return jax.tree.map(lambda x: np.asarray(x)[:total], outs[0])
    return jax.tree.map(
        (lambda *xs: np.concatenate([np.asarray(x) for x in xs])[:total])
        if counts is None
        else (lambda *xs: np.concatenate([np.asarray(x)[:n] for x, n in zip(xs, counts, strict=True)])),
        *outs,
    )


class RowProgram:
    """``fn(*row) -> outputs`` compiled once for blocks of ``block`` rows (vectorised)."""

    def __init__(self, fn: Callable, rows: tuple, block: int = 64) -> None:
        self.block = int(block)
        lowered = jax.jit(jax.vmap(fn)).lower(*_zeros(self.block, tuple(_row_example(r) for r in rows)))
        self._shapes, self._prog = (
            jax.tree.map(lambda s: jax.ShapeDtypeStruct(s.shape[1:], s.dtype), lowered.out_info),
            lowered.compile(),
        )

    def __call__(self, *arrays: Any) -> Any:
        total = _rows(arrays)
        return _join(
            [self._prog(*_block(arrays, s, self.block)) for s in range(0, total, self.block)], self._shapes, total
        )


class MapProgram:
    """``fn(*row, *consts) -> outputs`` compiled as a loop over the first ``n`` rows of a block."""

    def __init__(self, fn: Callable, rows: tuple, consts: tuple = (), block: int | tuple[int, ...] = 256) -> None:
        self.blocks = tuple(sorted({int(b) for b in (block if isinstance(block, (tuple, list)) else (block,))}))
        self.block, self._row, self._consts, self._n_rows, self._fn = (
            self.blocks[-1],
            tuple(_row_example(r) for r in rows),
            tuple(consts),
            len(rows),
            jax.jit(fn, inline=True),
        )
        self._shapes, self._progs = jax.eval_shape(self._fn, *self._row, *self._consts), {}
        if len(self.blocks) == 1:
            self._program(self.block)

    def _program(self, size: int) -> Any:
        if size not in self._progs:
            fn, shapes = self._fn, self._shapes
            self._progs[size] = (
                jax.jit(
                    lambda n, xs, cs: jax.lax.fori_loop(
                        0, n, lambda i, bufs: _store(bufs, fn(*_row(xs, i), *cs), i), _zeros(size, shapes)
                    )
                )
                .lower(jnp.zeros((), jnp.int32), _zeros(size, self._row), self._consts)
                .compile()
            )
        return self._progs[size]

    def _plan(self, total: int) -> list[tuple[int, int, int]]:
        n_full = max(total - 1, 0) // self.block if total > self.block else 0
        return [(i * self.block, self.block, self.block) for i in range(n_full)] + (
            [(n_full * self.block, r := total - n_full * self.block, next(b for b in self.blocks if b >= r))]
            if total > 0
            else []
        )

    def prepare(self, total: int) -> float:
        """Compile the programs a call with ``total`` rows needs; the seconds it took (0 when built)."""
        t0 = time.perf_counter()
        for _, _, size in self._plan(total):
            self._program(size)
        return time.perf_counter() - t0

    def __call__(self, *args: Any) -> Any:
        arrays, consts = args[: self._n_rows], tuple(args[self._n_rows :])
        plan = self._plan(total := _rows(arrays))
        return _join(
            [self._program(sz)(np.int32(n), _block(arrays, st, sz), consts) for st, n, sz in plan],
            self._shapes,
            total,
            [n for _, n, _ in plan],
        )


class ScanProgram:
    """``step(state, row, *consts) -> (state, outputs)`` compiled once as a loop over the first ``n`` rows of a block,
    the state carried on.
    """

    def __init__(self, step: Callable, state: Any, row: Any, consts: tuple = (), block: int = 256) -> None:
        self.block = int(block)
        row, state, step_jit = _row_example(row), _row_example(state), jax.jit(step, inline=True)
        self._shapes = shapes = jax.eval_shape(step_jit, state, row, *consts)[1]
        self._prog = (
            jax.jit(
                lambda st0, n, xs, cs: jax.lax.fori_loop(
                    0,
                    n,
                    lambda i, carry: ((out := step_jit(carry[0], _row(xs, i), *cs))[0], _store(carry[1], out[1], i)),
                    (st0, _zeros(self.block, shapes)),
                )
            )
            .lower(state, jnp.zeros((), jnp.int32), _zeros(self.block, row), tuple(consts))
            .compile()
        )

    def __call__(self, state: Any, rows: Any, *consts: Any) -> tuple[Any, Any]:
        total, outs, c = _rows(rows), [], tuple(consts)
        for s in range(0, total, self.block):
            state, out = self._prog(state, np.int32(min(self.block, total - s)), _block(rows, s, self.block), c)
            outs.append(out)
        return state, _join(outs, self._shapes, total)


class ProgramCache(dict):
    """Compiled programs by key, with room made for new ones: :meth:`make_room` drops the least recently used of the
    programs that ``droppable(key)`` allows once the process holds more than ``map_budget`` memory mappings
    (:func:`map_count`; default: the machine's limit less ``MAP_RESERVE``, so a machine with a raised
    ``vm.max_map_count`` keeps more programs). Without that count: once more than ``max_droppable`` such programs are
    held. Dropping a program unmaps its code.
    """

    def __init__(self, droppable: Callable[[Any], bool], map_budget: int | None = None, max_droppable: int = 6) -> None:
        super().__init__()
        self.droppable, self.max_droppable = droppable, int(max_droppable)
        self.map_budget = int(
            max((map_limit() or 65_530) - MAP_RESERVE, MAP_RESERVE) if map_budget is None else map_budget
        )
        self._used, self._clock, self.dropped = {}, 0, 0

    def __getitem__(self, key: Any) -> Any:
        self._clock += 1
        self._used[key] = self._clock
        return super().__getitem__(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._clock += 1
        self._used[key] = self._clock
        super().__setitem__(key, value)

    def make_room(self) -> int:
        """Call before compiling a new program; returns the number of programs dropped."""
        victims, count = sorted((k for k in self if self.droppable(k)), key=lambda k: self._used.get(k, 0)), map_count()
        if count is not None and count < self.map_budget:
            return 0
        victims = (
            victims[: max(len(victims) - self.max_droppable, 0)]
            if count is None
            else (victims[: max(len(victims) // 3, 1)] if victims else [])
        )
        for k in victims:
            del self[k]
            self._used.pop(k, None)
        if victims:
            gc.collect()
            trim_heap()
            self.dropped += len(victims)
        return len(victims)


__all__ = ["MAP_RESERVE", "MapProgram", "ProgramCache", "RowProgram", "ScanProgram", "map_count", "map_limit"]
