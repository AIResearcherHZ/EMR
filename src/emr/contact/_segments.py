"""Run-length helpers on boolean time masks (contact segments)."""

from __future__ import annotations

import numpy as np


def runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximal runs of True in a 1-D boolean ``mask``: ``(starts, ends)``, ends exclusive."""
    edges = np.diff(np.r_[0, np.asarray(mask, bool).reshape(-1).astype(np.int8), 0])
    return np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]


def run_bounds(mask: np.ndarray, breaks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per frame, the start and (exclusive) end of the segment containing it."""
    m = np.asarray(mask, bool).reshape(-1)
    cut = np.zeros(m.shape[0], bool) if breaks is None else np.asarray(breaks, bool).reshape(-1)
    if cut.shape != m.shape:
        raise ValueError("mask and breaks must have the same number of frames")
    first, last = m & (np.r_[True, ~m[:-1]] | cut), m & np.r_[~m[1:] | cut[1:], True]
    seg, start, end = np.cumsum(first) - 1, np.full(m.shape[0], -1, np.int64), np.full(m.shape[0], -1, np.int64)
    start[m], end[m] = np.nonzero(first)[0][seg[m]], np.nonzero(last)[0][seg[m]] + 1
    return start, end


def segment_moving_average(
    values: np.ndarray, active: np.ndarray, window: int, breaks: np.ndarray | None = None
) -> np.ndarray:
    """Centred moving average of ``values[T, ...]`` restricted to the segments of ``active[T]``."""
    if window < 1 or window % 2 == 0:
        raise ValueError(f"smoothing window must be a positive odd integer, got {window}")
    values, active = np.asarray(values, np.float64), np.asarray(active, bool)
    if values.shape[0] != active.shape[0]:
        raise ValueError("values and active must have the same number of frames")
    out = np.zeros_like(values)
    if active.any():
        t, (start, end) = np.nonzero(active)[0], run_bounds(active, breaks)
        half = np.minimum.reduce([np.full(t.shape, window // 2), t - start[t], end[t] - 1 - t])
        pad_axes = (1,) * (values.ndim - 1)
        csum = np.concatenate(
            [np.zeros((1, *values.shape[1:])), np.cumsum(np.where(active.reshape(-1, *pad_axes), values, 0.0), axis=0)],
            axis=0,
        )
        out[t] = (csum[t + half + 1] - csum[t - half]) / (2 * half + 1).reshape(-1, *pad_axes)
    return out


def fill_runs(values: np.ndarray, measured: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Fill the frames of ``target[T]`` that are not ``measured[T]`` from ``values[T, K]``."""
    values, measured = np.asarray(values, np.float64), np.asarray(measured, bool) & np.asarray(target, bool)
    out = np.where(measured[:, None], values, 0.0)
    for s, e in zip(*runs(target), strict=True):
        seg = np.arange(s, e)
        if not (m := seg[measured[s:e]]).size:
            raise ValueError(f"contact segment [{s}, {e}) has no measured frame to fill it from")
        if (add := seg[~measured[s:e]]).size:
            out[add] = np.stack([np.interp(add, m, values[m, k]) for k in range(values.shape[1])], axis=1)
    return out


__all__ = ["fill_runs", "run_bounds", "runs", "segment_moving_average"]
