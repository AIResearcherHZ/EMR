"""Bound how deep contact anchors lie inside the object."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.contact.anchors import ContactAnchors


def _eval_grid_np(grid: Any, pts: np.ndarray, *, with_grad: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    vals, origin, spacing = np.asarray(grid.values), np.asarray(grid.origin, np.float64), float(grid.spacing)
    limit = np.asarray(vals.shape, np.float64) - 1.0001
    g_raw = (pts - origin) / spacing
    g = np.clip(g_raw, 0.0, limit)
    i0 = np.floor(g).astype(np.intp)
    (x0, y0, z0), (wx, wy, wz) = i0.T, (g - i0).T
    ux, uy, uz = 1.0 - wx, 1.0 - wy, 1.0 - wz
    c000, c001, c010, c011 = (
        vals[x0, y0, z0].astype(np.float64),
        vals[x0, y0, z0 + 1].astype(np.float64),
        vals[x0, y0 + 1, z0].astype(np.float64),
        vals[x0, y0 + 1, z0 + 1].astype(np.float64),
    )
    c100, c101, c110, c111 = (
        vals[x0 + 1, y0, z0].astype(np.float64),
        vals[x0 + 1, y0, z0 + 1].astype(np.float64),
        vals[x0 + 1, y0 + 1, z0].astype(np.float64),
        vals[x0 + 1, y0 + 1, z0 + 1].astype(np.float64),
    )
    c00, c01, c10, c11 = c000 * uz + c001 * wz, c010 * uz + c011 * wz, c100 * uz + c101 * wz, c110 * uz + c111 * wz
    c0, c1 = c00 * uy + c01 * wy, c10 * uy + c11 * wy
    s = c0 * ux + c1 * wx
    if not with_grad:
        return s, None
    in_box = ((g_raw >= 0.0) & (g_raw <= limit)).astype(np.float64) / spacing
    gz = ((c001 - c000) * uy + (c011 - c010) * wy) * ux + ((c101 - c100) * uy + (c111 - c110) * wy) * wx
    return s, np.stack([c1 - c0, (c01 - c00) * ux + (c11 - c10) * wx, gz], axis=-1) * in_box


def anchor_signed_distance(
    anchors: ContactAnchors, object_mesh: Any, object_poses: np.ndarray, cache_dir: Path | None = None
) -> np.ndarray:
    """``[T, R]`` signed distance (m, negative inside) of the anchors to the object (0 where inactive)."""
    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    act = np.asarray(anchors.active, bool)
    out = np.zeros(act.shape, np.float64)
    if act.any():
        poses, (t_idx, r_idx) = np.asarray(object_poses, np.float64), np.nonzero(act)
        out[t_idx, r_idx] = _eval_grid_np(
            ObjectSDFGrid.cached(object_mesh, cache_dir),
            np.einsum(
                "nji,nj->ni",
                poses[t_idx, :3, :3],
                np.asarray(anchors.c, np.float64)[t_idx, r_idx] - poses[t_idx, :3, 3],
            ),
        )[0]
    return out


def _finish_np(
    anchors: ContactAnchors,
    c_new: np.ndarray,
    moved: np.ndarray,
    pulled: np.ndarray,
    max_depth_m: float,
    min_depth_m: float | None,
    pull_m: float,
) -> tuple[ContactAnchors, dict]:
    report: dict[str, float] = {
        "max_depth_mm": 1e3 * max_depth_m,
        "moved_frac": float(np.mean(moved > 1e-6)) if moved.size else 0.0,
        "moved_mm_max": float(1e3 * moved.max()) if moved.size else 0.0,
        "pulled_in_frac": float(np.mean(pulled > 1e-6)) if moved.size else 0.0,
    }
    if min_depth_m is not None:
        report.update(min_depth_mm=1e3 * min_depth_m, pull_mm=1e3 * pull_m)
    return replace(anchors, c=c_new, meta={**anchors.meta, "depth_clamp": report}), report


def _step_clamp(
    x: np.ndarray,
    s: np.ndarray,
    g: np.ndarray,
    pulled: np.ndarray,
    bound: float,
    min_depth_m: float | None,
    pull_m: float,
) -> np.ndarray:
    g = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-9)
    out, inward = np.maximum(-s - bound, 0.0), np.zeros(len(x))
    if min_depth_m is not None and pull_m > 0:
        inward = np.minimum(np.maximum(s + min_depth_m, 0.0), pull_m - pulled)
        pulled += inward
    return x + (out - inward)[:, None] * g


def clamp_anchor_depth(
    anchors: ContactAnchors,
    object_mesh: Any,
    object_poses: np.ndarray,
    max_depth_m: float,
    cache_dir: Path | None = None,
    iters: int = 4,
    *,
    min_depth_m: float | None = None,
    pull_m: float = 0.0,
    grid: Any = None,
) -> tuple[ContactAnchors, dict]:
    """Anchors with every active point at most ``max_depth_m`` inside ``object_mesh``."""
    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    grid = ObjectSDFGrid.cached(object_mesh, cache_dir) if grid is None else grid
    act, c_out = np.asarray(anchors.active, bool), np.array(anchors.c, np.float64, copy=True)
    if not act.any():
        return _finish_np(anchors, c_out, np.zeros(0), np.zeros(0), max_depth_m, min_depth_m, pull_m)
    poses, (t_idx, r_idx) = np.asarray(object_poses, np.float64), np.nonzero(act)
    Rt, pt = poses[t_idx, :3, :3], poses[t_idx, :3, 3]
    x0 = np.einsum("nji,nj->ni", Rt, c_out[t_idx, r_idx] - pt)
    x, pulled = x0.copy(), np.zeros(len(x0))
    for _ in range(iters):
        s, g = _eval_grid_np(grid, x, with_grad=True)
        x = _step_clamp(x, s, g, pulled, float(max_depth_m), min_depth_m, pull_m)
    c_out[t_idx, r_idx] = np.einsum("nij,nj->ni", Rt, x) + pt
    return _finish_np(anchors, c_out, np.linalg.norm(x - x0, axis=-1), pulled, max_depth_m, min_depth_m, pull_m)


def clamp_anchor_depth_bodies(
    anchors: ContactAnchors,
    grids: list,
    body_poses: list,
    max_depth_m: float,
    iters: int = 4,
    *,
    min_depth_m: float | None = None,
    pull_m: float = 0.0,
) -> tuple[ContactAnchors, dict]:
    """:func:`clamp_anchor_depth` against an articulated object: the signed distance of a world point is the smallest
    over the rigid bodies (each ``grids[k]``, an :class:`ObjectSDFGrid` in its body frame, moved by ``body_poses[k]
    [T, 4, 4]``), i.e. the depth in their union, and the steps follow its gradient. One body gives the rigid object's
    band (computed in the world frame).
    """
    act, c_out = np.asarray(anchors.active, bool), np.array(anchors.c, np.float64, copy=True)
    if not act.any():
        return _finish_np(anchors, c_out, np.zeros(0), np.zeros(0), max_depth_m, min_depth_m, pull_m)
    t_idx, r_idx = np.nonzero(act)
    poses_b, x0 = [np.asarray(P, np.float64)[t_idx] for P in body_poses], c_out[t_idx, r_idx].copy()
    xw, pulled, n_act = x0.copy(), np.zeros(len(x0)), np.arange(len(x0))
    for _ in range(iters):
        evals = [
            (
                _eval_grid_np(grid, np.einsum("nji,nj->ni", Pb[:, :3, :3], xw - Pb[:, :3, 3]), with_grad=True),
                Pb[:, :3, :3],
            )
            for grid, Pb in zip(grids, poses_b, strict=False)
        ]
        s_stack, g_stack = (
            np.stack([sb for (sb, _), _ in evals]),
            np.stack([np.einsum("nij,nj->ni", Rb, gb) for (_, gb), Rb in evals]),
        )
        best = np.argmin(s_stack, axis=0)
        xw = _step_clamp(
            xw, s_stack[best, n_act], g_stack[best, n_act], pulled, float(max_depth_m), min_depth_m, pull_m
        )
    c_out[t_idx, r_idx] = xw
    return _finish_np(anchors, c_out, np.linalg.norm(xw - x0, axis=-1), pulled, max_depth_m, min_depth_m, pull_m)


__all__ = ["anchor_signed_distance", "clamp_anchor_depth", "clamp_anchor_depth_bodies"]
