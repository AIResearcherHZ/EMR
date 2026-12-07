"""Bound how deep contact anchors lie inside the object.

A mocap hand sinks into the object it holds (GRAB: 30% of the anchors more than 2 mm deep), and an
anchor is a point on that hand, so a robot pad that reaches a deep anchor is itself deep inside the
object. :func:`clamp_anchor_depth` moves every active anchor deeper than a bound out along the
object's distance gradient until it lies at the bound, and can pull a shallow or hovering anchor a
little way in; the push directions are unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.contact.anchors import ContactAnchors


def anchor_signed_distance(anchors: ContactAnchors, object_mesh: Any, object_poses: np.ndarray,
                           cache_dir: Path | None = None) -> np.ndarray:
    """``[T, R]`` signed distance (m, negative inside) of the anchors to the object (0 where inactive)."""
    import torch

    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    sdf = ObjectSDFGrid.cached(object_mesh, cache_dir).torch_sampler(torch.float64)
    Tinv = torch.as_tensor(np.linalg.inv(np.asarray(object_poses, np.float64)))
    c = torch.as_tensor(np.asarray(anchors.c, np.float64))
    local = torch.einsum("tij,trj->tri", Tinv[:, :3, :3], c) + Tinv[:, None, :3, 3]
    return np.where(anchors.active, sdf(local).numpy(), 0.0)


def clamp_anchor_depth(anchors: ContactAnchors, object_mesh: Any, object_poses: np.ndarray, max_depth_m: float,
                       cache_dir: Path | None = None, iters: int = 4, *, min_depth_m: float | None = None,
                       pull_m: float = 0.0, grid: Any = None) -> tuple[ContactAnchors, dict]:
    """Anchors with every active point at most ``max_depth_m`` inside ``object_mesh``.

    The object's signed distance comes from a 2 mm grid (:class:`ObjectSDFGrid`, trilinear); a
    point deeper than the bound steps along the grid gradient by its excess, ``iters`` times (the
    gradient turns near edges).

    ``min_depth_m`` (optional) is the other side of the band: an anchor shallower than it, or
    outside the object (an anchor is a point of the hand, which may hover up to the contact
    threshold above the surface), moves in along the gradient until it lies ``min_depth_m`` deep,
    but by ``pull_m`` at most, so a pad that reaches it touches the object where it can.

    ``grid`` (optional): the :class:`ObjectSDFGrid` to use instead of the mesh's own (e.g. the mesh
    united with the inside of an open object).

    Returns the new anchors and a report (share and size of the moves in both directions).
    """
    import torch

    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    grid = ObjectSDFGrid.cached(object_mesh, cache_dir) if grid is None else grid
    sdf = grid.torch_sampler(torch.float64)
    poses = np.asarray(object_poses, np.float64)
    Tinv = torch.as_tensor(np.linalg.inv(poses))
    act = torch.as_tensor(np.asarray(anchors.active, bool))
    c = torch.as_tensor(np.asarray(anchors.c, np.float64))
    x = torch.einsum("tij,trj->tri", Tinv[:, :3, :3], c) + Tinv[:, None, :3, 3]
    x0 = x.clone()
    x, pulled = _band_steps(x, act, sdf, max_depth_m, iters, min_depth_m, pull_m)
    Tp = torch.as_tensor(poses)
    c_new = torch.einsum("tij,trj->tri", Tp[:, :3, :3], x) + Tp[:, None, :3, 3]
    return _finish(anchors, c, c_new, act, x - x0, pulled, max_depth_m, min_depth_m, pull_m)


def _band_steps(x, act, sdf, max_depth_m, iters, min_depth_m, pull_m):
    """The gradient steps of :func:`clamp_anchor_depth` on points ``x [T, R, 3]`` of the frame ``sdf`` reads:
    ``(x, pulled [T, R])``."""
    import torch

    pulled = torch.zeros(x.shape[:-1], dtype=torch.float64)
    bound = torch.full(x.shape[:-1], float(max_depth_m), dtype=torch.float64)
    for _ in range(iters):
        xg = x.clone().requires_grad_(True)
        s = sdf(xg)
        (g,) = torch.autograd.grad(s.sum(), xg)
        s = s.detach()
        g = g / torch.clamp(g.norm(dim=-1, keepdim=True), min=1e-9)
        out = torch.clamp(-s - bound, min=0.0) * act
        inward = torch.zeros_like(out)
        if min_depth_m is not None and pull_m > 0:
            inward = torch.minimum(torch.clamp(s + min_depth_m, min=0.0), pull_m - pulled) * act
            pulled = pulled + inward
        x = x + (out - inward)[..., None] * g
    return x, pulled


def _finish(anchors, c, c_new, act, dx, pulled, max_depth_m, min_depth_m, pull_m):
    import torch

    c_new = torch.where(act[..., None], c_new, c).numpy()
    sel = np.asarray(anchors.active, bool)
    moved = dx.norm(dim=-1).numpy()[sel]
    pulled = pulled.numpy()[sel]
    report = {"max_depth_mm": 1e3 * max_depth_m, "moved_frac": float(np.mean(moved > 1e-6)) if moved.size else 0.0,
              "moved_mm_max": float(1e3 * moved.max()) if moved.size else 0.0,
              "pulled_in_frac": float(np.mean(pulled > 1e-6)) if moved.size else 0.0}
    if min_depth_m is not None:
        report.update(min_depth_mm=1e3 * min_depth_m, pull_mm=1e3 * pull_m)
    out_anchors = replace(anchors, c=c_new, meta={**anchors.meta, "depth_clamp": report})
    return out_anchors, report


def clamp_anchor_depth_bodies(anchors: ContactAnchors, grids: list, body_poses: list, max_depth_m: float,
                              iters: int = 4, *, min_depth_m: float | None = None,
                              pull_m: float = 0.0) -> tuple[ContactAnchors, dict]:
    """:func:`clamp_anchor_depth` against an articulated object: the signed distance of a world point is
    the smallest over the rigid bodies (each ``grids[k]``, an :class:`ObjectSDFGrid` in its body frame, moved
    by ``body_poses[k] [T, 4, 4]``), i.e. the depth in their union, and the steps follow its gradient.
    One body gives the rigid object's band (computed in the world frame)."""
    import torch

    samplers = [g.torch_sampler(torch.float64) for g in grids]
    inv = [torch.as_tensor(np.linalg.inv(np.asarray(P, np.float64))) for P in body_poses]

    def sdf(xw):
        vals = [f(torch.einsum("tij,trj->tri", Ti[:, :3, :3], xw) + Ti[:, None, :3, 3])
                for f, Ti in zip(samplers, inv, strict=False)]
        return torch.stack(vals).min(0).values

    act = torch.as_tensor(np.asarray(anchors.active, bool))
    c = torch.as_tensor(np.asarray(anchors.c, np.float64))
    x, pulled = _band_steps(c.clone(), act, sdf, max_depth_m, iters, min_depth_m, pull_m)
    return _finish(anchors, c, x, act, x - c, pulled, max_depth_m, min_depth_m, pull_m)


__all__ = ["anchor_signed_distance", "clamp_anchor_depth", "clamp_anchor_depth_bodies"]
