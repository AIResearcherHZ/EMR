"""Compiled JAX programs whose shapes do not depend on the number of rows (a clip's frames).

A program compiled for one clip's frame count is traced and compiled again for every other count, and
all of them stay in the process. The programs here work on blocks of a fixed number of rows instead,
so one compiled program serves every clip length; the caller passes arrays of any length and gets
arrays of that length back (NumPy):

* :class:`RowProgram`: a function of one row, vectorised over a block (``jax.vmap``). Every row of
  a block is computed; the last block is padded with its last row and the padding's results dropped.
  For cheap row functions.
* :class:`MapProgram`: the same interface as a loop over the rows that exist (``jax.lax.map`` for a
  count known only at run time): no work on padding. For costly row functions and for those that run
  faster one row at a time.
* :class:`ScanProgram`: a state carried from row to row (``jax.lax.scan`` for a run-time count); the
  state goes from one block's call to the next as it is.

A row's result is that of the same function in a program compiled for the exact length: the row
functions are the same and no row sees another row's data.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def _rows(tree: Any) -> int:
    import jax

    return len(jax.tree.leaves(tree)[0])


def _block(tree: Any, start: int, size: int) -> Any:
    """Rows ``start : start + size`` of every leaf, padded to ``size`` rows by repeating the last one."""
    import jax

    def cut(x: Any) -> np.ndarray:
        s = np.asarray(x)[start:start + size]
        m = len(s)
        if m == size:
            return s
        out = np.empty((size,) + s.shape[1:], dtype=s.dtype)
        out[:m] = s
        out[m:] = s[-1]
        return out

    return jax.tree.map(cut, tree)


def _zeros(block: int, row: Any) -> Any:
    """Block-shaped zeros of a tree of one row's arrays (or of their shapes and dtypes)."""
    import jax
    import jax.numpy as jnp

    return jax.tree.map(lambda x: jnp.zeros((block,) + tuple(x.shape), x.dtype), row)


def _row_example(row: Any) -> Any:
    import jax
    import jax.numpy as jnp

    def zero(x: Any) -> Any:  # an array, or the shape and dtype of one (jax.eval_shape)
        x = x if hasattr(x, "shape") and hasattr(x, "dtype") else np.asarray(x)
        return jnp.zeros(tuple(x.shape), x.dtype)

    return jax.tree.map(zero, row)


def _row(tree: Any, i: Any) -> Any:
    """Row ``i`` of every leaf, as ``jax.lax.scan`` reads it (a slice at a run-time index; ``x[i]`` would
    be a general gather, which XLA runs slower on the CPU)."""
    import jax

    return jax.tree.map(lambda x: jax.lax.dynamic_index_in_dim(x, i, 0, keepdims=False), tree)


def _store(bufs: Any, values: Any, i: Any) -> Any:
    """``values`` written to row ``i`` of the buffers, as ``jax.lax.scan`` stacks its outputs."""
    import jax

    return jax.tree.map(lambda b, v: jax.lax.dynamic_update_index_in_dim(b, v.astype(b.dtype), i, 0), bufs, values)


def _join(outs: list, shapes: Any, total: int, counts: list[int] | None = None) -> Any:
    """The blocks' outputs as NumPy arrays of ``total`` rows (``shapes``: one row's output shapes;
    ``counts``: the rows to take from each block when blocks other than the last are not full)."""
    import jax

    if not outs:
        return jax.tree.map(lambda s: np.zeros((0,) + tuple(s.shape), s.dtype), shapes)
    if len(outs) == 1:  # one block: a view of the program's output, no copy
        return jax.tree.map(lambda x: np.asarray(x)[:total], outs[0])
    if counts is None:
        return jax.tree.map(lambda *xs: np.concatenate([np.asarray(x) for x in xs])[:total], *outs)
    return jax.tree.map(lambda *xs: np.concatenate([np.asarray(x)[:n] for x, n in zip(xs, counts, strict=True)]), *outs)


class RowProgram:
    """``fn(*row) -> outputs`` compiled once for blocks of ``block`` rows (vectorised).

    ``rows``: one example row per argument of ``fn`` (arrays or trees of arrays; only shapes and dtypes
    are used). ``program(*arrays)`` takes the arguments with any number of leading rows."""

    def __init__(self, fn: Callable, rows: tuple, block: int = 64) -> None:
        import jax

        self.block = int(block)
        row = tuple(_row_example(r) for r in rows)
        lowered = jax.jit(jax.vmap(fn)).lower(*_zeros(self.block, row))
        self._shapes = jax.tree.map(lambda s: jax.ShapeDtypeStruct(s.shape[1:], s.dtype), lowered.out_info)
        self._prog = lowered.compile()

    def __call__(self, *arrays: Any) -> Any:
        total = _rows(arrays)
        outs = [self._prog(*_block(arrays, s, self.block)) for s in range(0, total, self.block)]
        return _join(outs, self._shapes, total)


class MapProgram:
    """``fn(*row, *consts) -> outputs`` compiled as a loop over the first ``n`` rows of a block.

    ``rows`` as in :class:`RowProgram`; ``consts``: example values of arguments that are the same for
    every row (passed after the row arrays in each call).

    ``block``: one block size, or several. The outputs of a block are allocated (and zeroed) for
    every row of it, which costs as much per unused row as a third of a computed row when a row's
    outputs are large (the smoothing's linearisation: 60 kB per frame). With several sizes a call
    takes the smallest that holds its rows; ``fn`` is traced once and one program is compiled per
    size, when a call (or :meth:`prepare`) first needs it."""

    def __init__(self, fn: Callable, rows: tuple, consts: tuple = (), block: int | tuple[int, ...] = 256) -> None:
        import jax

        self.blocks = tuple(sorted({int(b) for b in (block if isinstance(block, (tuple, list)) else (block,))}))
        self.block = self.blocks[-1]
        self._row = tuple(_row_example(r) for r in rows)
        self._consts = tuple(consts)
        self._fn = jax.jit(fn, inline=True)  # traced once: for the output shapes here, reused in every loop
        self._shapes = jax.eval_shape(self._fn, *self._row, *self._consts)
        self._progs: dict[int, Any] = {}
        self._n_rows = len(rows)
        if len(self.blocks) == 1:
            self._program(self.block)

    def _program(self, size: int) -> Any:
        import jax
        import jax.numpy as jnp

        if size not in self._progs:
            fn, shapes = self._fn, self._shapes

            def run(n, xs, cs):
                def body(i, bufs):
                    y = fn(*_row(xs, i), *cs)
                    return _store(bufs, y, i)

                return jax.lax.fori_loop(0, n, body, _zeros(size, shapes))

            self._progs[size] = jax.jit(run).lower(jnp.zeros((), jnp.int32), _zeros(size, self._row), self._consts).compile()
        return self._progs[size]

    def _plan(self, total: int) -> list[tuple[int, int, int]]:
        """``(start, rows, block size)`` of each call for ``total`` rows: whole largest blocks, then
        the smallest block that holds the rest."""
        plan, start = [], 0
        while total - start > self.block:
            plan.append((start, self.block, self.block))
            start += self.block
        if total > start:
            plan.append((start, total - start, next(b for b in self.blocks if b >= total - start)))
        return plan

    def prepare(self, total: int) -> float:
        """Compile the programs a call with ``total`` rows needs; the seconds it took (0 when built)."""
        import time

        t0 = time.perf_counter()
        for _, _, size in self._plan(total):
            self._program(size)
        return time.perf_counter() - t0

    def __call__(self, *args: Any) -> Any:
        arrays, consts = args[:self._n_rows], tuple(args[self._n_rows:])
        total = _rows(arrays)
        plan = self._plan(total)
        outs = [self._program(size)(np.int32(n), _block(arrays, start, size), consts)
                for start, n, size in plan]
        return _join(outs, self._shapes, total, [n for _, n, _ in plan])


class ScanProgram:
    """``step(state, row, *consts) -> (state, outputs)`` compiled once as a loop over the first ``n``
    rows of a block, the state carried on.

    ``state``: an example state (shapes and dtypes); ``row``: one example row (a tree of arrays);
    ``consts`` as in :class:`MapProgram`. ``program(state, rows, *consts)`` returns the last state (JAX
    arrays, as the step returns it) and the outputs of every row (NumPy)."""

    def __init__(self, step: Callable, state: Any, row: Any, consts: tuple = (), block: int = 256) -> None:
        import jax
        import jax.numpy as jnp

        self.block = int(block)
        row = _row_example(row)
        state = _row_example(state)
        step = jax.jit(step, inline=True)  # traced once: for the output shapes here, reused in the loop below
        self._shapes = jax.eval_shape(step, state, row, *consts)[1]
        shapes, size = self._shapes, self.block

        def run(state, n, xs, cs):
            def body(i, carry):
                st, bufs = carry
                st, y = step(st, _row(xs, i), *cs)
                return st, _store(bufs, y, i)

            return jax.lax.fori_loop(0, n, body, (state, _zeros(size, shapes)))

        self._prog = jax.jit(run).lower(state, jnp.zeros((), jnp.int32), _zeros(self.block, row), tuple(consts)).compile()

    def __call__(self, state: Any, rows: Any, *consts: Any) -> tuple[Any, Any]:
        total = _rows(rows)
        outs = []
        c = tuple(consts)
        for s in range(0, total, self.block):
            n = min(self.block, total - s)
            state, out = self._prog(state, np.int32(n), _block(rows, s, self.block), c)
            outs.append(out)
        return state, _join(outs, self._shapes, total)


def map_count() -> int | None:
    """Memory mappings of this process (Linux; None elsewhere). JIT-compiled code is mapped in
    thousands of small sections (about 5,000-10,000 for a differential-IK loop), and a process may
    hold only ``vm.max_map_count`` of them (65,530 by default): past it the next compilation aborts the
    process ("LLVM ERROR: Unable to allocate section memory")."""
    try:
        with open("/proc/self/maps", "rb") as f:
            n = 0
            while chunk := f.read(65536):
                n += chunk.count(b"\n")
            return n
    except OSError:
        return None


def map_limit() -> int | None:
    """``vm.max_map_count`` of this machine (Linux; None elsewhere)."""
    try:
        with open("/proc/sys/vm/max_map_count", encoding="utf-8") as f:
            return int(f.read())
    except (OSError, ValueError):
        return None


MAP_RESERVE = 20_000  # mappings kept free for the programs compiled next (two IK loops) and the rest of the process


class ProgramCache(dict):
    """Compiled programs by key, with room made for new ones: :meth:`make_room` drops the least
    recently used of the programs that ``droppable(key)`` allows once the process holds more than
    ``map_budget`` memory mappings (:func:`map_count`; default: the machine's limit less
    ``MAP_RESERVE``, so a machine with a raised ``vm.max_map_count`` keeps more programs). Without
    that count: once more than ``max_droppable`` such programs are held. Dropping a program unmaps
    its code."""

    def __init__(self, droppable: Callable[[Any], bool], map_budget: int | None = None, max_droppable: int = 6) -> None:
        super().__init__()
        if map_budget is None:
            map_budget = max((map_limit() or 65_530) - MAP_RESERVE, MAP_RESERVE)
        self.droppable, self.map_budget, self.max_droppable = droppable, int(map_budget), int(max_droppable)
        self._used: dict[Any, int] = {}
        self._clock = 0
        self.dropped = 0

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
        import gc

        victims = sorted((k for k in self if self.droppable(k)), key=lambda k: self._used.get(k, 0))
        count = map_count()
        if count is None:
            victims = victims[:max(len(victims) - self.max_droppable, 0)]
        elif count < self.map_budget:
            return 0
        else:  # the oldest third (at least one); more go on the next call if that was not enough
            victims = victims[:max(len(victims) // 3, 1)] if victims else []
        for k in victims:
            del self[k]
            self._used.pop(k, None)
        if victims:
            gc.collect()
            self.dropped += len(victims)
        return len(victims)


__all__ = ["MAP_RESERVE", "MapProgram", "ProgramCache", "RowProgram", "ScanProgram", "map_count", "map_limit"]
