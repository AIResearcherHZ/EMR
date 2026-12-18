"""EMR results -> SuperVisualMimic clips (per-clip ``.npz`` for its depth parkour policies).

SuperVisualMimic (https://github.com/SuperVisualMimic/SuperVisualMimic) trains on one ``.npz`` per clip, named
``<group>__<name>.npz``, with the fields ``mjlab``'s ``MotionLoader`` reads plus box terrain and PHP's direction
command:

* ``fps`` ``(1,)`` float64 (50: the policy's control rate);
* ``joint_names`` ``(n,)``: the joints in the order of the robot's MuJoCo model (``MotionLoader`` asserts it);
* ``root_pos_w``, ``root_quat_w`` (wxyz, sign-continuous, ``w >= 0`` first), ``root_lin_vel_w``,
  ``root_ang_vel_w`` (world frame), ``joint_pos``, ``joint_vel`` (float32);
* ``terrain_boxes`` ``(boxes, variants, 10)`` float32: per box and terrain variant the centre, the yaw-only wxyz
  quaternion and the full size; every box stands on the ground ``z = 0`` (centre at half its height);
* ``vel_cmd`` ``(T, 15)`` float32: one-hot ``0`` stand, ``1..5`` walk (forward, left 45, left 90, right 45,
  right 90 deg/s), ``6..10`` the same at a run, ``11`` backward, ``12..14`` unused.

:func:`export_supervisualmimic_clip` converts one :class:`~emr.tasks.parkour.ParkourResult` (heightfield terrain)
or :class:`~emr.tasks.locomotion.LocomotionResult` (flat ground): joints reordered to the MJCF, the trajectory
resampled (:func:`resample_trajectory`), the floor moved to ``z = 0``, the heightfield fitted with ground-resting
boxes (:func:`heightfield_to_boxes`) and the commands read off the root (:func:`infer_direction_commands`).
:func:`export_supervisualmimic_dir` writes a ``train/`` + ``test/`` clip set with a ``manifest.json``.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import ConvexHull, KDTree, QhullError

from emr.geometry import so3
from emr.geometry.terrain import Heightfield
from emr.paths import show_path
from emr.tasks.locomotion.result import LocomotionResult, load_any
from emr.tasks.parkour.result import ParkourResult

SVM_FPS = 50.0
BOX_POOL_SIZE = 16
NUM_VARIANTS = 10
DIRECTION_DIM = 15
COMMAND_LABELS = (
    "stand",
    "walk_forward",
    "walk_left_45",
    "walk_left_90",
    "walk_right_45",
    "walk_right_90",
    "run_forward",
    "run_left_45",
    "run_left_90",
    "run_right_45",
    "run_right_90",
    "backward",
)
_STAND, _WALK, _RUN, _BACKWARD = 0, 1, 6, 11
_TURN_OFFSET = {0: 0, 1: 1, 2: 2, -1: 3, -2: 4}  # turn notch (left +) -> offset from the gait's forward command


# --------------------------------------------------------------------------- terrain boxes


@dataclass(frozen=True)
class HeightfieldBoxFit:
    """Ground-resting yawed boxes fitted to a heightfield (see :func:`heightfield_to_boxes`).

    Attributes:
        boxes: ``(N, 10)`` variant 0, ``[cx, cy, cz, qw, qx, qy, qz, sx, sy, sz]`` (full sizes, ``cz = sz / 2``),
            in the terrain's xy and with the floor at ``z = 0``.
        variants: ``(N, V, 10)``: variant 0 then the widened ones.
        floor_z: the terrain's floor height (subtract it to put the floor at ``z = 0``).
        height_rmse_m, height_max_err_m: RMSE and maximum height error over the terrain's raised vertices and
            those the boxes cover; the error is measured against the range of heights within one grid cell, so
            a riser placed anywhere in its cell is exact.
        path_height_err_m: maximum of that error within ``path_radius`` of the reference root path (the whole
            terrain without a reference).
        body_sink_m: deepest a reference body point gets inside a box of any variant (0 when clear; 0 without
            a reference).
    """

    boxes: np.ndarray
    variants: np.ndarray
    floor_z: float = 0.0
    height_rmse_m: float = 0.0
    height_max_err_m: float = 0.0
    path_height_err_m: float = 0.0
    body_sink_m: float = 0.0

    @classmethod
    def empty(cls, num_variants: int = NUM_VARIANTS, floor_z: float = 0.0) -> HeightfieldBoxFit:
        """No boxes (flat ground)."""
        return cls(np.zeros((0, 10), np.float32), np.zeros((0, num_variants, 10), np.float32), float(floor_z))

    @property
    def num_boxes(self) -> int:
        return int(self.boxes.shape[0])

    def stats(self) -> dict[str, float | int]:
        return {
            "num_boxes": self.num_boxes,
            "floor_z": round(self.floor_z, 5),
            "height_rmse_m": round(self.height_rmse_m, 5),
            "height_max_err_m": round(self.height_max_err_m, 5),
            "path_height_err_m": round(self.path_height_err_m, 5),
            "body_sink_m": round(self.body_sink_m, 5),
        }


@dataclass
class _Box:
    """A box on the ground: centre xy, yaw, full sizes along its x / y and height; ``group``: its obstacle."""

    cx: float
    cy: float
    yaw: float
    lx: float
    ly: float
    h: float
    group: int

    def axes(self) -> np.ndarray:
        """``(2, 2)``: the box's x and y axes in the world."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, s], [-s, c]])

    def local(self, xy: np.ndarray) -> np.ndarray:
        """``(..., 2)`` world xy in the box's frame."""
        return (np.asarray(xy) - (self.cx, self.cy)) @ self.axes().T

    def vector(self) -> np.ndarray:
        half = 0.5 * self.yaw
        return np.array([self.cx, self.cy, 0.5 * self.h, np.cos(half), 0, 0, np.sin(half), self.lx, self.ly, self.h])


def _min_area_rect(xy: np.ndarray, pad: float) -> tuple[float, float, float, float, float]:
    """``(cx, cy, yaw, lx, ly)`` of the minimum-area rectangle around points ``(n, 2)``, each side ``pad`` longer
    (half a grid cell each way: the points are grid vertices on the obstacle). ``yaw`` in ``(-pi/2, pi/2]``."""
    try:
        hull = xy[ConvexHull(xy).vertices]
        edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
        angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    except (QhullError, ValueError):  # fewer than three points or all on a line
        hull = xy
        d = xy - xy.mean(axis=0)
        major = np.linalg.svd(d, full_matrices=False)[2][0] if len(xy) > 1 else np.array([1.0, 0.0])
        angles = np.array([np.arctan2(major[1], major[0])])
    best = None
    for a in angles:
        rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        p = hull @ rot.T
        lo, hi = p.min(axis=0), p.max(axis=0)
        area = float(np.prod(hi - lo + pad))
        if best is None or area < best[0] - 1e-12:
            best = (area, float(a), lo, hi, rot)
    assert best is not None
    _, yaw, lo, hi, rot = best
    cx, cy = 0.5 * (lo + hi) @ rot
    lx, ly = hi - lo + pad
    yaw = yaw - np.pi if yaw > np.pi / 2 else yaw + np.pi if yaw <= -np.pi / 2 else yaw  # a box is its own flip
    return float(cx), float(cy), yaw, float(lx), float(ly)


def _kmeans_levels(h: np.ndarray, k: int, iters: int = 50) -> np.ndarray:
    """Sorted levels of a 1D k-means of heights ``h`` (least squares; quantile start, deterministic)."""
    levels = np.unique(np.quantile(h, (np.arange(k) + 0.5) / k))
    for _ in range(iters):
        idx = np.searchsorted(0.5 * (levels[1:] + levels[:-1]), h)
        new = np.array([h[idx == j].mean() for j in range(len(levels)) if (idx == j).any()])
        if new.shape == levels.shape and np.allclose(new, levels, atol=1e-6):
            break
        levels = new
    return levels


def _minimax_levels(h: np.ndarray, k: int) -> np.ndarray:
    """At most ``k`` sorted levels that put every height of ``h`` as close as possible to one (minimax): the
    narrowest bands, packed greedily from the lowest height, that cover ``h`` with ``k``, and their mid-heights."""
    u = np.unique(h)

    def bands(width: float) -> list[tuple[float, float]]:
        out, i = [], 0
        while i < len(u):
            j = int(np.searchsorted(u, u[i] + width, side="right"))
            out.append((u[i], u[j - 1]))
            i = j
        return out

    lo, hi = 0.0, float(u[-1] - u[0])
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if len(bands(mid)) <= k else (mid, hi)
    return np.array([0.5 * (a + b) for a, b in bands(hi)])


class _Grid:
    """The heightfield's vertices with heights above the floor (raised vertices kept, dips cut at 0)."""

    def __init__(self, hf: Heightfield, floor_z: float) -> None:
        self.dx = hf.dx
        self.xy = hf.grid_points()[..., :2]
        self.e = np.maximum(hf.hf - floor_z, 0.0)
        footprint = np.ones((3, 3), bool)
        self.lo = ndimage.minimum_filter(self.e, footprint=footprint, mode="nearest")
        self.hi = ndimage.maximum_filter(self.e, footprint=footprint, mode="nearest")

    def raster(self, boxes: Sequence[_Box], sel: Any = Ellipsis) -> np.ndarray:
        """Heights of the union of ``boxes`` at the vertices ``sel``."""
        xy = self.xy[sel]
        out = np.zeros(xy.shape[:-1])
        for b in boxes:
            loc = b.local(xy)
            inside = (np.abs(loc[..., 0]) <= 0.5 * b.lx + 1e-9) & (np.abs(loc[..., 1]) <= 0.5 * b.ly + 1e-9)
            out = np.where(inside, np.maximum(out, b.h), out)
        return out

    def error(self, fit: np.ndarray, sel: Any = Ellipsis) -> np.ndarray:
        """Height error of ``fit`` at ``sel``: its distance to the range of heights within one cell."""
        return np.maximum(fit - self.hi[sel], 0.0) + np.maximum(self.lo[sel] - fit, 0.0)


def _region_boxes(grid: _Grid, mask: np.ndarray, min_fill: float, depth: int = 0) -> list[tuple[_Box, np.ndarray]]:
    """Rectangles (height unset) over a connected vertex region ``mask``, each with its vertices; a region that
    fills less than ``min_fill`` of its rectangle (an L, a triangle) is cut in two across its rectangle."""
    cx, cy, yaw, lx, ly = _min_area_rect(grid.xy[mask], grid.dx)
    box = _Box(cx, cy, yaw, lx, ly, 0.0, -1)
    n = int(mask.sum())
    if depth >= 6 or n < 8 or n * grid.dx**2 >= min_fill * lx * ly:
        return [(box, mask)]
    loc = box.local(grid.xy)
    best = None
    for axis in (0, 1):
        for q in (0.25, 0.375, 0.5, 0.625, 0.75):
            cut = float(np.quantile(loc[..., axis][mask], q))
            parts = [mask & (loc[..., axis] <= cut), mask & (loc[..., axis] > cut)]
            if min(int(p.sum()) for p in parts) < 4:
                continue
            area = sum(float(np.prod(_min_area_rect(grid.xy[p], grid.dx)[3:])) for p in parts)
            if best is None or area < best[0]:
                best = (area, parts)
    if best is None:
        return [(box, mask)]
    out: list[tuple[_Box, np.ndarray]] = []
    for part in best[1]:
        labels, count = ndimage.label(part, structure=np.ones((3, 3)))
        for k in range(1, count + 1):
            out += _region_boxes(grid, labels == k, min_fill, depth + 1)
    return out


def _tier_boxes(
    grid: _Grid, comp: np.ndarray, levels: np.ndarray, group: int, min_fill: float, nested: bool, minimax: bool
) -> list[_Box]:
    """Boxes of an obstacle ``comp`` cut at the midpoints between height ``levels``. ``nested``: per level, boxes
    over the vertices at or above its lower cut (a ramp's or a trapezoid's stacked tiers); else over the vertices
    between its two cuts (flat bands: an obstacle whose bands are not nested, like a slope between two bars).
    Each box is as tall as the mean (``minimax``: the mid-height) of its vertices between the two cuts (a nested
    box with none of those lies under the higher tiers and is left out)."""
    e = grid.e
    cuts = np.concatenate([[-np.inf], 0.5 * (levels[1:] + levels[:-1]), [np.inf]])
    boxes: list[_Box] = []
    for k in range(len(levels)):
        band = comp & (e >= cuts[k]) & (e < cuts[k + 1])
        labels, n = ndimage.label(comp & (e >= cuts[k]) if nested else band, structure=np.ones((3, 3)))
        for j in range(1, n + 1):
            for box, verts in _region_boxes(grid, labels == j, min_fill):
                own = verts & band
                if own.any():
                    h = e[own]
                    box.h, box.group = float(0.5 * (h.min() + h.max()) if minimax else h.mean()), group
                    boxes.append(box)
    return boxes


def _sse(grid: _Grid, boxes: Sequence[_Box], sel: Any) -> float:
    return float(np.sum(grid.error(grid.raster(boxes, sel), sel) ** 2))


def _merge_to(grid: _Grid, boxes: list[_Box], max_boxes: int) -> list[_Box]:
    """Merge pairs of boxes (the pair whose union rectangle adds the least squared height error) until at most
    ``max_boxes`` remain (``boxes`` itself when they fit); the merged box covers both rectangles' corners, at
    their area-weighted height."""
    boxes = list(boxes)
    while len(boxes) > max_boxes:
        centres = np.array([[b.cx, b.cy] for b in boxes])
        best = None
        for i in range(len(boxes)):
            near = np.argsort(np.linalg.norm(centres - centres[i], axis=1))[1:7]
            for j in near[near > i]:
                a, b = boxes[i], boxes[j]
                corners = np.vstack([_corners(a), _corners(b)])
                cx, cy, yaw, lx, ly = _min_area_rect(corners, 0.0)
                area_a, area_b = a.lx * a.ly, b.lx * b.ly
                h = (a.h * area_a + b.h * area_b) / (area_a + area_b)
                merged = _Box(cx, cy, yaw, lx, ly, h, a.group)
                rest = [boxes[k] for k in range(len(boxes)) if k not in (i, j)]
                sel = _near_mask(grid, [a, b, merged])
                cost = _sse(grid, [*rest, merged], sel) - _sse(grid, boxes, sel)
                if best is None or cost < best[0]:
                    best = (cost, i, int(j), merged)
        assert best is not None
        _, i, j, merged = best
        boxes = [boxes[k] for k in range(len(boxes)) if k not in (i, j)] + [merged]
    return boxes


def _corners(b: _Box) -> np.ndarray:
    half = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * (0.5 * b.lx, 0.5 * b.ly)
    return half @ b.axes() + (b.cx, b.cy)


def _near_mask(grid: _Grid, boxes: Sequence[_Box], margin: float = 0.0) -> np.ndarray:
    """Vertices within the axis-aligned bounds of ``boxes`` (plus ``margin`` and one cell)."""
    pts = np.vstack([_corners(b) for b in boxes])
    lo, hi = pts.min(axis=0) - margin - grid.dx, pts.max(axis=0) + margin + grid.dx
    return np.all((grid.xy >= lo) & (grid.xy <= hi), axis=-1)


def _path_tangent(path_xy: np.ndarray, point: np.ndarray, reach: float = 0.5) -> np.ndarray | None:
    """Unit direction of travel of the path where it passes nearest ``point`` (over ``reach`` m of arc either way);
    None when the path does not move there."""
    if len(path_xy) < 2:
        return None
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))])
    i = int(np.argmin(np.linalg.norm(path_xy - point, axis=1)))
    ahead = path_xy[min(int(np.searchsorted(arc, arc[i] + reach)), len(path_xy) - 1)]
    behind = path_xy[max(int(np.searchsorted(arc, arc[i] - reach)) - 1, 0)]
    d = ahead - behind
    n = float(np.linalg.norm(d))
    return d / n if n > 1e-3 else None


def _inside_depth(points: np.ndarray, boxes: Sequence[_Box]) -> np.ndarray:
    """``(P, N)``: how deep each point ``(P, 3)`` is inside each box (negative: outside)."""
    out = np.empty((len(points), len(boxes)))
    for k, b in enumerate(boxes):
        loc = b.local(points[:, :2])
        out[:, k] = np.minimum.reduce(
            [0.5 * b.lx - np.abs(loc[:, 0]), 0.5 * b.ly - np.abs(loc[:, 1]), points[:, 2], b.h - points[:, 2]]
        )
    return out


def _widen(boxes: Sequence[_Box], lateral: np.ndarray, w: float, s: float) -> list[_Box]:
    """``boxes`` each ``w`` longer along its axis nearest to ``lateral`` and moved ``s`` along it
    (``|s| <= w / 2``: every box still covers its own footprint)."""
    out = []
    for b in boxes:
        axes = b.axes()
        a = int(np.argmax(np.abs(axes @ lateral)))
        sign = float(np.sign(axes[a] @ lateral)) or 1.0
        cx, cy = np.array([b.cx, b.cy]) + sign * s * axes[a]
        lx, ly = (b.lx + w, b.ly) if a == 0 else (b.lx, b.ly + w)
        out.append(_Box(float(cx), float(cy), b.yaw, lx, ly, b.h, b.group))
    return out


def _safe_widening(original: Sequence[_Box], widened: Sequence[_Box], points: np.ndarray, clearance: float) -> bool:
    """Whether no reference point comes within ``clearance`` of a slab that widening ``original`` into ``widened``
    adds (beside a box, below its top plus ``clearance``)."""
    for b0, b1 in zip(original, widened, strict=True):
        a = 0 if b1.lx > b0.lx else 1
        if (b1.lx, b1.ly)[a] <= (b0.lx, b0.ly)[a] + 1e-9:
            continue
        loc = b0.local(points[:, :2])
        half0 = 0.5 * np.array([b0.lx, b0.ly])
        centre = float(b0.local(np.array([b1.cx, b1.cy]))[a])
        lo, hi = centre - 0.5 * (b1.lx, b1.ly)[a], centre + 0.5 * (b1.lx, b1.ly)[a]
        across, along = loc[:, a], loc[:, 1 - a]
        beside = (np.abs(along) <= half0[1 - a] + clearance) & (points[:, 2] < b1.h + clearance)
        for p, q in ((lo, -half0[a]), (half0[a], hi)):
            if q - p > 1e-9 and np.any(beside & (across >= p - clearance) & (across <= q + clearance)):
                return False
    return True


def heightfield_to_boxes(
    terrain: Heightfield,
    *,
    reference: np.ndarray | None = None,
    floor_z: float | None = None,
    max_boxes: int = BOX_POOL_SIZE,
    num_variants: int = NUM_VARIANTS,
    min_box_height: float = 0.03,
    min_fill: float = 0.85,
    height_tol: float = 0.01,
    max_widen: float = 0.30,
    clearance: float = 0.10,
    path_radius: float = 0.30,
    path_weight: float = 10.0,
    seed: int = 0,
) -> HeightfieldBoxFit:
    """At most ``max_boxes`` ground-resting yawed boxes whose union approximates the raised part of a heightfield.

    The vertices at least ``min_box_height`` above the floor (``terrain.floor_level()`` unless given) form the
    obstacles (8-connected parts, parts of fewer than 4 vertices dropped). An obstacle is cut at height levels
    (a 1D k-means of its heights, or levels that bound the largest error): one level for a flat-topped box,
    platform or beam (its minimum-area rectangle, half a cell wider than its vertices each way), several for a
    ramp or a trapezoid, as nested tiers or as flat bands (a slope between two bars). Levels go to the obstacles a few
    at a time, each step to the obstacle and rule whose squared height error drops the most per added box
    (errors within ``path_radius`` of the reference root path count ``path_weight`` times), while the boxes fit
    and until an obstacle's height error is within ``height_tol``; a region that fills less than ``min_fill`` of
    its rectangle is cut in two. Too many boxes even then: the pair whose merge costs the least error is merged
    until they fit.

    ``reference`` ``(T, B, 3)``: points of the reference body in the terrain's frame, the root first (link
    origins; see :func:`reference_body_points`). Its root path sets ``path_height_err_m`` and the direction across
    the path; its points keep variants safe. Variant ``k >= 1`` widens each obstacle across the path where the
    reference passes it by ``U(0, max_widen)`` m and moves it across by at most half that, so every box still
    covers its variant 0 footprint (the support under the reference is kept); a widening that brings the added
    part within ``clearance`` of a reference point is halved, twice, then dropped. Without a reference every
    variant is variant 0. Deterministic in ``seed``.
    """
    floor = float(terrain.floor_level() if floor_z is None else floor_z)
    grid = _Grid(terrain, floor)
    ref = None if reference is None else np.asarray(reference, dtype=np.float64) - (0.0, 0.0, floor)
    if ref is None:
        near = np.ones(grid.e.shape, bool)
    else:
        dist, _ = KDTree(ref[:, 0, :2]).query(grid.xy.reshape(-1, 2), distance_upper_bound=path_radius)
        near = np.isfinite(dist).reshape(grid.e.shape)
    weight = np.where(near, path_weight, 1.0)
    comp_labels, n_comp = ndimage.label(grid.e >= min_box_height, structure=np.ones((3, 3)))
    comps = [m for k in range(1, n_comp + 1) if (m := comp_labels == k).sum() >= 4]
    regions = [ndimage.binary_dilation(m, iterations=2) for m in comps]
    cache: dict[tuple[int, int, bool, bool], tuple[list[_Box], float, float]] = {}

    def fit(c: int, k: int, nested: bool, minimax: bool) -> tuple[list[_Box], float, float]:
        """Obstacle ``c`` at ``k`` levels: its boxes, weighted squared and maximum height error around it."""
        if (c, k, nested, minimax) not in cache:
            levels = (_minimax_levels if minimax else _kmeans_levels)(grid.e[comps[c]], k)
            boxes = _tier_boxes(grid, comps[c], levels, c, min_fill, nested, minimax)
            err = grid.error(grid.raster(boxes, regions[c]), regions[c])
            cache[c, k, nested, minimax] = (boxes, float(np.sum(weight[regions[c]] * err**2)), float(err.max()))
        return cache[c, k, nested, minimax]

    def allocate(ways: Sequence[tuple[bool, bool]]) -> list[_Box]:
        """Greedy levels with the rules ``ways`` ``(nested, minimax)``: the boxes, merged down to ``max_boxes``."""
        state = [(1, *ways[0])] * len(comps)
        total = sum(len(fit(c, *state[c])[0]) for c in range(len(comps)))
        while True:
            best = None
            for c, (k0, *way0) in enumerate(state):
                cur, sse0, worst = fit(c, k0, *way0)
                if worst <= height_tol:
                    continue
                for k in range(k0, min(k0 + 4, max_boxes + 1, int(comps[c].sum()) + 1)):
                    for way in ways:
                        nxt, sse1, _ = fit(c, k, *way)
                        added = len(nxt) - len(cur)
                        if sse0 - sse1 <= 1e-9 or total + added > max_boxes:
                            continue
                        score = (sse0 - sse1) / max(added, 1)
                        if best is None or score > best[0]:
                            best = (score, c, (k, *way), added)
            if best is None:
                break
            _, c, state[c], added = best
            total += added
        boxes = [b for c in range(len(comps)) for b in fit(c, *state[c])[0]]
        return sorted(_merge_to(grid, boxes, max_boxes), key=lambda b: b.group)  # variants keep this order

    def path_error(boxes: list[_Box]) -> tuple[float, float]:
        err = grid.error(grid.raster(boxes))
        return float(err[near].max()) if near.any() else 0.0, float(np.sum(weight * err**2))

    # the greedy is myopic: try every rule together and each alone, keep the smallest error along the path
    ways = [(nested, minimax) for minimax in (False, True) for nested in (True, False)]
    boxes = min((allocate(w) for w in (ways, ways[:2], ways[2:])), key=path_error)
    if not boxes:
        return HeightfieldBoxFit.empty(num_variants, floor)

    fitted = grid.raster(boxes)
    support = (grid.e >= min_box_height) | (fitted > 0)
    err = grid.error(fitted)
    rmse, max_err = float(np.sqrt(np.mean(err[support] ** 2))), float(err[support].max())
    path_err = float(err[near].max()) if near.any() else 0.0

    variants = [list(boxes)]
    if ref is None:
        variants *= num_variants
    else:
        path_xy = ref[:, 0, :2]
        points = ref.reshape(-1, 3)
        groups = sorted({b.group for b in boxes})
        lateral: dict[int, np.ndarray | None] = {}
        for g in groups:
            centre = np.mean([[b.cx, b.cy] for b in boxes if b.group == g], axis=0)
            t = _path_tangent(path_xy, centre)
            lateral[g] = None if t is None else np.array([-t[1], t[0]])
        rng = np.random.default_rng(seed)
        for _ in range(1, num_variants):
            variant: list[_Box] = []
            for g in groups:
                own = [b for b in boxes if b.group == g]
                w = float(rng.uniform(0.0, max_widen))
                s = float(rng.uniform(-0.5, 0.5)) * w
                side = lateral[g]
                chosen = own
                if side is not None:
                    for scale in (1.0, 0.5, 0.25):
                        wide = _widen(own, side, scale * w, scale * s)
                        if _safe_widening(own, wide, points, clearance):
                            chosen = wide
                            break
                variant += chosen
            variants.append(variant)
    vectors = np.stack([[b.vector() for b in v] for v in variants], axis=1).astype(np.float32)
    sink = 0.0 if ref is None else max(0.0, *(float(_inside_depth(ref.reshape(-1, 3), v).max()) for v in variants))
    return HeightfieldBoxFit(vectors[:, 0].copy(), vectors, floor, rmse, max_err, path_err, sink)


# --------------------------------------------------------------------------- joints, timing, velocities


def mjcf_joint_names(path: str | os.PathLike[str]) -> tuple[str, ...]:
    """Names of the joints of the bodies of an MJCF, in MuJoCo's order (document order of the body tree, through
    ``<frame>`` and ``<include>``; included files are relative to the main file), free joints left out."""
    path = Path(path)
    names: list[str] = []

    def walk(elem: ET.Element, in_body: bool) -> None:
        for child in elem:
            if child.tag == "include":
                walk(ET.parse(path.parent / str(child.get("file"))).getroot(), in_body)
            elif child.tag in ("worldbody", "body", "frame"):
                walk(child, in_body or child.tag != "frame")
            elif child.tag == "joint" and in_body and child.get("type", "hinge") != "free":
                names.append(str(child.get("name")))

    walk(ET.parse(path).getroot(), False)
    return tuple(names)


def resolve_joint_order(robot: str, joint_names: Sequence[str], joint_order: Sequence[str] | None = None) -> list[str]:
    """The joint order of the exported clip: ``joint_order`` if given, else the robot's MJCF (its config's
    ``mjcf``), else ``joint_names``. It must hold exactly the result's joints."""
    if joint_order is None:
        from emr.robots.humanoid import HumanoidConfig

        mjcf = HumanoidConfig.load(robot).mjcf_path
        joint_order = mjcf_joint_names(mjcf) if mjcf is not None and mjcf.is_file() else tuple(joint_names)
    order = list(joint_order)
    if sorted(order) != sorted(joint_names):
        extra, missing = sorted(set(order) - set(joint_names)), sorted(set(joint_names) - set(order))
        raise ValueError(
            f"{robot}: the target joint order is not a permutation of the result's joints "
            f"(not in the result: {extra}; not in the order: {missing}); pass joint_order"
        )
    return order


def continuous_quat(quat: np.ndarray) -> np.ndarray:
    """Unit wxyz quaternions ``(T, 4)`` with a consistent sign along time, the first with ``w >= 0``."""
    q = so3.quat_norm(np.asarray(quat, dtype=np.float64))
    flips = np.sum(q[1:] * q[:-1], axis=-1) < 0.0
    sign = np.where(np.cumsum(flips) % 2 == 1, -1.0, 1.0)
    q = np.concatenate([q[:1], q[1:] * sign[:, None]])
    return q if q[0, 0] >= 0.0 else -q


def resample_trajectory(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    joint_pos: np.ndarray,
    fps: float,
    target_fps: float,
    method: Literal["cubic", "linear"] = "cubic",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(root_pos, root_quat, joint_pos)`` from ``fps`` to ``target_fps`` over the same span (frames at
    ``k / target_fps`` up to the last source frame): positions and joints by a cubic spline (``"linear"``:
    piecewise linear; under four frames always linear), the wxyz quaternion by slerp (sign-continuous)."""
    pos, jp = np.asarray(root_pos, np.float64), np.asarray(joint_pos, np.float64)
    quat = continuous_quat(root_quat)
    n = len(pos)
    if n < 2 or np.isclose(fps, target_fps):
        return pos.copy(), quat, jp.copy()
    t_src = np.arange(n) / fps
    t = np.arange(int(np.floor((n - 1) / fps * target_fps + 1e-9)) + 1) / target_fps
    if method == "cubic" and n >= 4:
        spline = CubicSpline(t_src, np.concatenate([pos, jp], axis=1), axis=0)
        both = spline(t)
    else:
        both = np.stack([np.interp(t, t_src, col) for col in np.concatenate([pos, jp], axis=1).T], axis=1)
    i = np.minimum((t * fps).astype(int), n - 2)
    s = (t * fps - i)[:, None]
    q = continuous_quat(so3.quat_slerp(quat[i], quat[i + 1], s))
    return both[:, :3], q, both[:, 3:]


def angular_velocity_w(quat: np.ndarray, fps: float) -> np.ndarray:
    """World-frame angular velocity ``(T, 3)`` of wxyz orientations: ``log(R[t+1] R[t-1]^T) / 2 dt`` inside,
    one-sided at the ends."""
    q = continuous_quat(quat)
    if len(q) < 2:
        return np.zeros((len(q), 3))

    def rate(a: np.ndarray, b: np.ndarray, dt: float) -> np.ndarray:
        return so3.quat_log(so3.quat_mul(b, so3.quat_conj(a))) / dt

    dt = 1.0 / fps
    w = np.empty((len(q), 3))
    w[0], w[-1] = rate(q[0], q[1], dt), rate(q[-2], q[-1], dt)
    w[1:-1] = rate(q[:-2], q[2:], 2.0 * dt)
    return w


def _velocity(x: np.ndarray, fps: float) -> np.ndarray:
    return np.gradient(x, 1.0 / fps, axis=0) if len(x) > 1 else np.zeros_like(x)


def active_window(
    root_pos: np.ndarray,
    joint_pos: np.ndarray,
    fps: float,
    pad_s: float,
    *,
    speed: float = 0.15,
    rise: float = 0.03,
    joint_speed: float = 0.4,
    min_s: float = 1.0,
) -> slice:
    """The frames of a clip without its idle ends: from ``pad_s`` before the first moving frame to ``pad_s`` after
    the last (within the clip). A frame moves when its root's horizontal speed exceeds ``speed`` m/s, its root is
    more than ``rise`` m above or below where it starts (for the first) or ends (for the last), or a joint turns
    faster than ``joint_speed`` rad/s. The window is widened about its middle to at least ``min_s`` (a clip that
    never moves: its middle ``min_s``)."""
    pos, jp = np.asarray(root_pos, np.float64), np.asarray(joint_pos, np.float64)
    n = len(pos)
    moving = (np.linalg.norm(_velocity(pos[:, :2], fps), axis=1) > speed) | (
        np.abs(_velocity(jp, fps)).max(axis=1, initial=0.0) > joint_speed
    )
    first = np.flatnonzero(moving | (np.abs(pos[:, 2] - pos[0, 2]) > rise))
    last = np.flatnonzero(moving | (np.abs(pos[:, 2] - pos[-1, 2]) > rise))
    pad = int(round(pad_s * fps))
    lo, hi = (first[0] - pad, last[-1] + 1 + pad) if len(first) and len(last) else (n // 2, n // 2)
    lo, hi = max(int(lo), 0), min(int(hi), n)
    need = min(n, int(round(min_s * fps)) + 1)
    if hi - lo < need:
        lo = min(max((lo + hi - need) // 2, 0), n - need)
        hi = lo + need
    return slice(lo, hi)


# --------------------------------------------------------------------------- direction commands


def infer_direction_commands(
    root_pos: np.ndarray,
    root_quat: np.ndarray,
    fps: float,
    *,
    smooth_s: float = 0.5,
    stand_speed: float = 0.3,
    run_speed: float = 1.5,
    turn_45_dps: float = 22.5,
    turn_90_dps: float = 67.5,
    min_hold_s: float = 0.3,
) -> np.ndarray:
    """PHP's one-hot direction command ``(T, 15)`` float32 of a root trajectory.

    The horizontal root velocity and the heading's yaw rate (the twist of the wxyz quaternion about z, steady
    through flips) are averaged over ``smooth_s``. A frame stands below ``stand_speed`` m/s while turning slower
    than ``turn_45_dps``; it goes backward when its velocity along the heading is below ``-stand_speed`` and
    larger than across it; else it walks below ``run_speed`` (PHP walks at 0.8 m/s and runs at 2.2) and runs
    above, turning 45 deg/s from ``turn_45_dps`` and 90 from ``turn_90_dps`` (left positive). Runs of one command
    shorter than ``min_hold_s`` take the longer neighbouring command."""
    pos, q = np.asarray(root_pos, np.float64), continuous_quat(root_quat)
    n = len(pos)
    win = max(1, int(round(smooth_s * fps)))
    yaw = np.unwrap(2.0 * np.arctan2(q[:, 3], q[:, 0]))
    vel = ndimage.uniform_filter1d(_velocity(pos[:, :2], fps), win, axis=0, mode="nearest")
    rate = np.degrees(ndimage.uniform_filter1d(_velocity(yaw, fps), win, mode="nearest"))
    heading = ndimage.uniform_filter1d(yaw, win, mode="nearest")
    fwd = vel[:, 0] * np.cos(heading) + vel[:, 1] * np.sin(heading)
    side = -vel[:, 0] * np.sin(heading) + vel[:, 1] * np.cos(heading)
    speed = np.hypot(fwd, side)
    notch = np.where(np.abs(rate) >= turn_90_dps, 2, np.where(np.abs(rate) >= turn_45_dps, 1, 0)) * np.sign(rate)
    turn = np.array([_TURN_OFFSET[int(k)] for k in notch], dtype=int)
    gait = np.where(speed < run_speed, _WALK, _RUN) + turn
    cmd = np.where((fwd < -stand_speed) & (-fwd > np.abs(side)), _BACKWARD, gait)
    cmd = np.where((speed < stand_speed) & (notch == 0), _STAND, cmd)
    cmd = _hold(cmd, max(1, int(round(min_hold_s * fps))))
    out = np.zeros((n, DIRECTION_DIM), np.float32)
    out[np.arange(n), cmd] = 1.0
    return out


def _hold(cmd: np.ndarray, min_len: int) -> np.ndarray:
    """``cmd`` with each run shorter than ``min_len`` frames (the shortest first) given its longer neighbour's
    command."""
    cmd = cmd.copy()
    while True:
        starts = np.flatnonzero(np.r_[True, cmd[1:] != cmd[:-1]])
        lengths = np.diff(np.r_[starts, len(cmd)])
        short = np.flatnonzero(lengths < min_len)
        if len(starts) < 2 or not len(short):
            return cmd
        k = int(short[np.argmin(lengths[short])])
        left = lengths[k - 1] if k > 0 else -1
        right = lengths[k + 1] if k + 1 < len(starts) else -1
        nb = k - 1 if left >= right else k + 1
        cmd[starts[k] : starts[k] + lengths[k]] = cmd[starts[nb]]


# --------------------------------------------------------------------------- clips


def reference_body_points(result: LocomotionResult) -> np.ndarray:
    """``(T, L, 3)`` the link origins of the result's robot in the world (root link first), by the robot's URDF;
    the root alone when the robot's model is not installed."""
    from emr.robots.humanoid import HumanoidConfig
    from emr.robots.urdf_xml import URDFKinematics

    root = np.asarray(result.root_pos, np.float64)[:, None]
    urdf = HumanoidConfig.load(result.robot).urdf_path
    if not urdf.is_file():
        return root
    kin = URDFKinematics.from_urdf(urdf, base_link=result.root_link)
    theta = np.zeros((result.num_frames, kin.num_joints))
    for k, name in enumerate(result.joint_names):
        if name in kin.joint_index:
            theta[:, kin.joint_index[name]] = result.dof_pos[:, k]
    base = np.tile(np.eye(4), (result.num_frames, 1, 1))
    base[:, :3, :3] = so3.quat_to_matrix(so3.quat_norm(np.asarray(result.root_quat, np.float64)))
    base[:, :3, 3] = result.root_pos
    links = kin.forward_numpy(theta, base)[:, :, :3, 3]
    i = kin.link_index[result.root_link]
    return np.concatenate([links[:, i : i + 1], np.delete(links, i, axis=1)], axis=1)


def export_supervisualmimic_clip(
    result: LocomotionResult,
    *,
    fps: float = SVM_FPS,
    joint_order: Sequence[str] | None = None,
    max_boxes: int = BOX_POOL_SIZE,
    num_variants: int = NUM_VARIANTS,
    min_box_height: float = 0.03,
    max_widen: float = 0.30,
    seed: int = 0,
    trim_idle_s: float | None = None,
) -> tuple[dict[str, np.ndarray], HeightfieldBoxFit]:
    """The SuperVisualMimic arrays of a result (see the module) and its terrain's box fit.

    A :class:`~emr.tasks.parkour.ParkourResult` with a terrain gets its boxes (:func:`heightfield_to_boxes`, with
    the robot's link origins as the reference) and has its floor moved to ``z = 0``; any other result stands on
    flat ground (no boxes). Joints follow ``joint_order`` (default: the robot's MJCF,
    :func:`resolve_joint_order`); the trajectory is resampled to ``fps``. ``trim_idle_s``: cut the idle ends,
    keeping that many seconds before the first and after the last moving frame (:func:`active_window`; the
    velocities and commands are those of the whole clip)."""
    terrain = result.terrain if isinstance(result, ParkourResult) else None
    if terrain is None:
        fit = HeightfieldBoxFit.empty(num_variants)
    else:
        fit = heightfield_to_boxes(
            terrain,
            reference=reference_body_points(result),
            max_boxes=max_boxes,
            num_variants=num_variants,
            min_box_height=min_box_height,
            max_widen=max_widen,
            seed=seed,
        )
    order = resolve_joint_order(result.robot, result.joint_names, joint_order)
    cols = [list(result.joint_names).index(name) for name in order]
    pos, quat, joints = resample_trajectory(result.root_pos, result.root_quat, result.dof_pos[:, cols], result.fps, fps)
    pos = pos - (0.0, 0.0, fit.floor_z)
    arrays = {
        "fps": np.array([fps], dtype=np.float64),
        "joint_names": np.array(order),
        "root_pos_w": pos.astype(np.float32),
        "root_quat_w": quat.astype(np.float32),
        "root_lin_vel_w": _velocity(pos, fps).astype(np.float32),
        "root_ang_vel_w": angular_velocity_w(quat, fps).astype(np.float32),
        "joint_pos": joints.astype(np.float32),
        "joint_vel": _velocity(joints, fps).astype(np.float32),
        "terrain_boxes": fit.variants.astype(np.float32),
        "vel_cmd": infer_direction_commands(pos, quat, fps),
    }
    if trim_idle_s is not None:
        keep = active_window(pos, joints, fps, trim_idle_s)
        arrays = {k: v if k in ("fps", "joint_names", "terrain_boxes") else v[keep] for k, v in arrays.items()}
    return arrays, fit


def ascii_stem(stem: str) -> str:
    """``stem`` in ASCII letters, digits, ``-`` and single ``_`` (accents folded, other characters dropped)."""
    folded = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9-]+", "_", folded)).strip("_")


def _clip_group(result: LocomotionResult) -> str:
    """The clip's group: its dataset task (``PKO001`` ..., ``flat``) when the human source names one."""
    human = result.meta.get("human_meta")
    task = human.get("task") if isinstance(human, dict) else None
    return str(task) if task else "clip"


def _load_result(path: Path) -> LocomotionResult:
    with np.load(path, allow_pickle=False) as f:
        native = "meta_json" in f.files
    return ParkourResult.load(path) if native else load_any(path)


def _matches(stem: str, patterns: Collection[str]) -> bool:
    return any(p == stem or p in stem for p in patterns)


def export_supervisualmimic_dir(
    inputs: Sequence[str | os.PathLike[str]],
    out_dir: str | os.PathLike[str],
    *,
    prefix: str = "emr",
    ascii_names: bool = True,
    test_fraction: float = 0.1,
    test_clips: Collection[str] = (),
    exclude: Collection[str] = (),
    max_height_err: float | None = None,
    seed: int = 0,
    overwrite: bool = False,
    **clip_kwargs: Any,
) -> dict[str, Any]:
    """Export result files into a SuperVisualMimic clip set ``out_dir/{train,test}/<prefix>__<name>.npz`` and
    ``out_dir/manifest.json``; returns the manifest.

    ``inputs``: result ``.npz`` files or directories of them, in order of preference (a clip stem found twice is
    taken from the first). Stems matching ``exclude`` (exact or substring) are skipped; so is a clip whose
    ``path_height_err_m`` exceeds ``max_height_err``. ``test_clips`` (exact or substring) go to ``test/``, and
    each group (the dataset task, e.g. ``PKO001``) adds evenly spaced clips until about ``test_fraction`` of it
    is there. ``ascii_names`` folds the names to ASCII (with the group first when the folded stem lost it).
    Each clip's variants use ``seed`` mixed with its stem. ``clip_kwargs`` go to
    :func:`export_supervisualmimic_clip`."""
    files: dict[str, Path] = {}
    for item in map(Path, inputs):
        for f in sorted(item.glob("*.npz")) if item.is_dir() else [item]:
            files.setdefault(f.stem, f)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} is not empty (pass overwrite)")
    for split in ("train", "test"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for old in (out / split).glob("*.npz"):
            old.unlink()

    clips: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    used: set[str] = set()
    for stem, path in files.items():
        if _matches(stem, exclude):
            excluded.append({"original": stem, "source": show_path(path.parent), "reason": "excluded"})
            continue
        result = _load_result(path)
        arrays, fit = export_supervisualmimic_clip(result, seed=seed ^ zlib.crc32(stem.encode("utf-8")), **clip_kwargs)
        if max_height_err is not None and fit.path_height_err_m > max_height_err:
            excluded.append(
                {
                    "original": stem,
                    "source": show_path(path.parent),
                    "reason": f"path_height_err_m {fit.path_height_err_m:.3f} > {max_height_err}",
                }
            )
            continue
        group = _clip_group(result)
        name = ascii_stem(stem) if ascii_names else stem.replace("__", "_")
        if ascii_names and group not in name:
            name = f"{ascii_stem(group)}_{name}" if name else ascii_stem(group)
        base, k = name, 1
        while name in used:
            name, k = f"{base}_{k}", k + 1
        used.add(name)
        counts = arrays["vel_cmd"].sum(axis=0)
        clips.append(
            {
                "name": f"{prefix}__{name}",
                "original": stem,
                "source": show_path(path.parent),
                "robot": result.robot,
                "group": group,
                "frames": int(arrays["joint_pos"].shape[0]),
                "duration_s": round(arrays["joint_pos"].shape[0] / float(arrays["fps"][0]), 3),
                "source_frames": result.num_frames,
                "source_fps": result.fps,
                "source_duration_s": round((result.num_frames - 1) / result.fps, 3),
                **fit.stats(),
                "vel_cmd_frames": {COMMAND_LABELS[i]: int(c) for i, c in enumerate(counts[:12]) if c},
                "_arrays": arrays,
            }
        )

    for group in sorted({c["group"] for c in clips}):
        members = sorted((c for c in clips if c["group"] == group), key=lambda c: c["original"])
        forced = [_matches(c["original"], test_clips) for c in members]
        rest = [c for c, f in zip(members, forced, strict=True) if not f]
        need = min(len(rest), max(0, int(round(test_fraction * len(members))) - sum(forced)))
        picks = {int((i + 0.5) * len(rest) / need) for i in range(need)} if need else set()
        for c, f in zip(members, forced, strict=True):
            c["split"] = "test" if f else "train"
        for i in picks:
            rest[i]["split"] = "test"
    for c in clips:
        np.savez(out / c["split"] / f"{c['name']}.npz", **c.pop("_arrays"))

    clips.sort(key=lambda c: (c["split"], c["name"]))
    manifest = {
        "format": "supervisualmimic",
        "fps": clip_kwargs.get("fps", SVM_FPS),
        "max_boxes": clip_kwargs.get("max_boxes", BOX_POOL_SIZE),
        "num_variants": clip_kwargs.get("num_variants", NUM_VARIANTS),
        "trim_idle_s": clip_kwargs.get("trim_idle_s"),
        "prefix": prefix,
        "seed": seed,
        "splits": {s: sum(c["split"] == s for c in clips) for s in ("train", "test")},
        "frames": sum(c["frames"] for c in clips),
        "clips": clips,
        "excluded": excluded,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


__all__ = [
    "BOX_POOL_SIZE",
    "COMMAND_LABELS",
    "DIRECTION_DIM",
    "NUM_VARIANTS",
    "SVM_FPS",
    "HeightfieldBoxFit",
    "active_window",
    "angular_velocity_w",
    "ascii_stem",
    "continuous_quat",
    "export_supervisualmimic_clip",
    "export_supervisualmimic_dir",
    "heightfield_to_boxes",
    "infer_direction_commands",
    "mjcf_joint_names",
    "reference_body_points",
    "resample_trajectory",
    "resolve_joint_order",
]
