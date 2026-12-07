"""Run-length helpers on boolean time masks (contact segments)."""

from __future__ import annotations

import numpy as np


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximal runs of True in a 1-D boolean ``mask``: ``(starts, ends)``, ends exclusive."""
    m = np.asarray(mask, dtype=bool).reshape(-1)
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    return np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]


def run_bounds(mask: np.ndarray, breaks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, the start and (exclusive) end of the segment containing it.

    A segment is a run of ``mask``; ``breaks[T]`` (optional) additionally starts a new segment
    at every frame where it is True. Frames outside any run get ``start = end = -1``.
    """
    m = np.asarray(mask, dtype=bool).reshape(-1)
    cut = np.zeros(m.shape[0], dtype=bool) if breaks is None else np.asarray(breaks, dtype=bool).reshape(-1)
    if cut.shape != m.shape:
        raise ValueError("mask and breaks must have the same number of frames")
    first = m & (np.concatenate([[True], ~m[:-1]]) | cut)
    last = m & np.concatenate([~m[1:] | cut[1:], [True]])
    seg = np.cumsum(first) - 1
    start = np.full(m.shape[0], -1, dtype=np.int64)
    end = np.full(m.shape[0], -1, dtype=np.int64)
    start[m] = np.nonzero(first)[0][seg[m]]
    end[m] = np.nonzero(last)[0][seg[m]] + 1
    return start, end


def segment_moving_average(
    values: np.ndarray, active: np.ndarray, window: int, breaks: np.ndarray | None = None
) -> np.ndarray:
    """Centred moving average of ``values[T, ...]`` restricted to the segments of ``active[T]``.

    App. A step (ii): the window is centred, so it adds no lag, and it never crosses the
    boundary of a contact segment, so inactive frames are never mixed in. ``breaks`` splits
    segments further (see :func:`run_bounds`).
    ASSUMPTION: near the ends of a segment the window shrinks symmetrically (half-width
    ``min(window // 2, frames to the segment start, frames to the segment end)``) instead of
    becoming one-sided. A symmetric window reproduces any linear track exactly, so the
    smoothing has no lag anywhere, including at contact onset and release.

    Inactive frames are returned as zero.
    """
    if window < 1 or window % 2 == 0:
        raise ValueError(f"smoothing window must be a positive odd integer, got {window}")
    values = np.asarray(values, dtype=np.float64)
    active = np.asarray(active, dtype=bool)
    if values.shape[0] != active.shape[0]:
        raise ValueError("values and active must have the same number of frames")
    out = np.zeros_like(values)
    if not active.any():
        return out
    t = np.nonzero(active)[0]
    start, end = run_bounds(active, breaks)
    half = np.minimum.reduce([np.full(t.shape, window // 2), t - start[t], end[t] - 1 - t])
    zeroed = np.where(active.reshape(-1, *([1] * (values.ndim - 1))), values, 0.0)
    csum = np.concatenate([np.zeros((1, *values.shape[1:])), np.cumsum(zeroed, axis=0)], axis=0)
    count = (2 * half + 1).reshape(-1, *([1] * (values.ndim - 1)))
    out[t] = (csum[t + half + 1] - csum[t - half]) / count
    return out


def fill_runs(values: np.ndarray, measured: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fill the frames of ``target[T]`` that are not ``measured[T]`` from ``values[T, K]``.

    Each run of ``target`` is filled by linear interpolation between its own measured frames
    (held constant before the first and after the last one); runs never borrow values from
    another run. Frames outside ``target`` are returned as zero.

    Raises:
        ValueError: if a run of ``target`` contains no measured frame.
    """
    values = np.asarray(values, dtype=np.float64)
    measured = np.asarray(measured, dtype=bool) & np.asarray(target, dtype=bool)
    out = np.where(measured[:, None], values, 0.0)
    for s, e in zip(*runs(target), strict=True):
        seg = np.arange(s, e)
        m = seg[measured[s:e]]
        if m.size == 0:
            raise ValueError(f"contact segment [{s}, {e}) has no measured frame to fill it from")
        add = seg[~measured[s:e]]
        if add.size:
            out[add] = np.stack([np.interp(add, m, values[m, k]) for k in range(values.shape[1])], axis=1)
    return out


__all__ = ["fill_runs", "run_bounds", "runs", "segment_moving_average"]
