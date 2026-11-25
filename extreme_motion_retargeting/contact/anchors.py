"""Contact force targets ("anchors") of the unified hand-contact representation (Sec. 3.1, App. A).

Every source is reduced to at most one contact force target ``C_f = (c_f, d_f, F_f)`` per
semantic region ``f`` and frame (Sec. 3.1): a centre of pressure ``c_f`` on the hand surface
of region ``f``, a unit push direction ``d_f`` into the object and a force ``F_f >= 0``.

:func:`extract_anchors` implements the three steps of App. A on per-vertex contact weights
``w_v`` (Vid-HACO mask, glove pressure or hand-object proximity):

(i)   the contacting vertices of a region are expressed in the region's 2-D pad chart
      (x = bone direction j0 -> j1, z = pad normal, y = z x x, origin j0) and reduced to the
      weighted centroid ``(x_f, y_f) = sum_v w_v (x_v, y_v) / sum_v w_v``;
(ii)  the ``(x_f, y_f)`` track is smoothed with a centred 11-frame moving average, applied
      per contiguous contact segment (no lag, no mixing with non-contact frames);
(iii) the smoothed point is mapped back to 3-D and snapped onto the region's surface,
      giving ``c_f``.

When a cleaned activity mask is given (``active=``, see :mod:`extreme_motion_retargeting.contact.postprocess`), the
segments of step (ii) are those of the cleaned mask: frames it adds (filled blinks, onset
synchronization, pre-roll) get chart values interpolated from the measured frames of the
same segment before smoothing, and frames it removes are dropped.

``d_f`` is the normalized weighted mean of the contacting vertices' outward normals (the
hand's outward normal points into the touched object, i.e. along the push) and the raw force
is the patch weight ``sum_v w_v``. Raw forces are converted to newtons afterwards by
:mod:`extreme_motion_retargeting.contact.force_balance`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from extreme_motion_retargeting.contact._segments import fill_runs, segment_moving_average
from extreme_motion_retargeting.geometry.mesh import closest_point_on_triangles
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import NUM_REGIONS, REGION_BOUNDS, REGION_INDEX, REGIONS

# App. A step (ii): centred 11-frame moving average of the chart centroid.
DEFAULT_SMOOTH_WINDOW: int = 11

_EPS = 1e-12
# Smallest norm accepted for the push direction of an active anchor.
_MIN_DIRECTION_NORM = 1e-9
# Upper bound on the number of (point, triangle) pairs evaluated at once by the snap.
_MAX_PAIRS = 1 << 22


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)


# ----------------------------------------------------------------------------------------
# Container
# ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class ContactAnchors:
    """Per-frame, per-region contact force targets ``C_f = (c_f, d_f, F_f)`` (Sec. 3.1).

    Attributes:
        region_names: names of the region axis (a subset / ordering of ``REGIONS``).
        c: ``[T, R, 3]`` centre of pressure on the hand surface (m).
        d: ``[T, R, 3]`` unit push direction into the object.
        F: ``[T, R]`` force magnitude, ``>= 0`` (N after force synthesis; the raw patch
            weight straight out of :func:`extract_anchors`).
        active: ``[T, R]`` bool, True where the region carries a contact force target.
        fps: frame rate of the clip.
        meta: free-form JSON-serializable metadata (e.g. the force unit).

    At most one anchor exists per region and frame. Entries of inactive (frame, region)
    pairs are zero, and ``d`` is renormalized on active entries.
    """

    region_names: list[str]
    c: np.ndarray
    d: np.ndarray
    F: np.ndarray
    active: np.ndarray
    fps: float = 30.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.region_names = [str(n) for n in self.region_names]
        unknown = [n for n in self.region_names if n not in REGION_INDEX]
        if unknown:
            raise ValueError(f"unknown region names {unknown}; expected names from REGIONS")
        if len(set(self.region_names)) != len(self.region_names):
            raise ValueError("region_names must be unique (at most one anchor per region)")
        self.active = np.array(self.active, dtype=bool)
        t, r = self.active.shape if self.active.ndim == 2 else (-1, -1)
        if r != len(self.region_names):
            raise ValueError(f"active must be [T, R={len(self.region_names)}], got {self.active.shape}")
        self.c = np.array(self.c, dtype=np.float64)
        self.d = np.array(self.d, dtype=np.float64)
        self.F = np.array(self.F, dtype=np.float64)
        if self.c.shape != (t, r, 3) or self.d.shape != (t, r, 3) or self.F.shape != (t, r):
            raise ValueError("c and d must be [T, R, 3] and F must be [T, R]")
        if not (np.isfinite(self.c).all() and np.isfinite(self.d).all() and np.isfinite(self.F).all()):
            raise ValueError("anchors must be finite")
        if (self.F < 0).any():
            raise ValueError("forces must be non-negative (Sec. 3.1: F_f >= 0)")
        if (np.linalg.norm(self.d[self.active], axis=-1) < _MIN_DIRECTION_NORM).any():
            raise ValueError("active anchors need a non-zero push direction d")
        inactive = ~self.active
        self.c[inactive] = 0.0
        self.d[inactive] = 0.0
        self.F[inactive] = 0.0
        self.d[self.active] = _normalize(self.d[self.active])
        self.fps = float(self.fps)

    # --- sizes and lookup ----------------------------------------------------------------

    @property
    def num_frames(self) -> int:
        return self.active.shape[0]

    @property
    def num_regions(self) -> int:
        return self.active.shape[1]

    @property
    def num_anchor_frames(self) -> int:
        """Number of active (frame, region) pairs, |A| of App. G."""
        return int(self.active.sum())

    def region_index(self, name: str) -> int:
        """Column of region ``name`` on the region axis."""
        try:
            return self.region_names.index(name)
        except ValueError as exc:
            raise KeyError(f"region {name!r} is not in {self.region_names}") from exc

    def with_forces(self, F: np.ndarray, **meta: Any) -> ContactAnchors:
        """Copy with forces replaced by ``F[T, R]`` and ``meta`` updated."""
        return replace(self, F=F, meta={**self.meta, **meta})

    # --- I/O -------------------------------------------------------------------------------

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        out = {
            "region_names": np.asarray(self.region_names),
            "c": self.c,
            "d": self.d,
            "F": self.F,
            "active": self.active,
            "fps": np.asarray(self.fps),
            "meta": np.asarray(json.dumps(self.meta)),
        }
        return {prefix + k: v for k, v in out.items()}

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "") -> ContactAnchors:
        return cls(
            region_names=[str(n) for n in data[prefix + "region_names"]],
            c=data[prefix + "c"],
            d=data[prefix + "d"],
            F=data[prefix + "F"],
            active=data[prefix + "active"],
            fps=float(data[prefix + "fps"]),
            meta=json.loads(str(data[prefix + "meta"])),
        )

    def save(self, path: str | Path) -> Path:
        """Save to a compressed ``.npz`` (the suffix is appended if missing); returns the path."""
        path = _npz_path(path)
        np.savez_compressed(path, **self.to_npz_dict())
        return path

    @classmethod
    def load(cls, path: str | Path) -> ContactAnchors:
        """Load a file written by :meth:`save` (the same ``path`` works with or without suffix)."""
        with np.load(_npz_path(path)) as data:
            return cls.from_npz_dict(data)


def _npz_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")


# ----------------------------------------------------------------------------------------
# Pad charts and surface snapping
# ----------------------------------------------------------------------------------------


def region_charts(hand: HumanHandSequence) -> tuple[np.ndarray, np.ndarray]:
    """Pad chart of every region and frame (App. A step i): ``(R[T, 18, 3, 3], origin[T, 18, 3])``.

    Columns of R are x = region bone direction j0 -> j1, y = z x x and z = the region's pad
    (palmar) normal made orthogonal to x; the origin is the keypoint j0.
    ASSUMPTION: the "pad normal" of App. A is the region's palmar direction of
    :mod:`extreme_motion_retargeting.human.hand` (for the palm-type regions the palmar palm normal), not the
    fingertip apex normal, so every region, not only the distal ones, has a chart. Identical to
    :meth:`HumanHandSequence.region_frame`, batched over frames and regions.
    """
    x = hand.region_axes()
    z = hand.palmar_directions()
    z = _normalize(z - np.sum(z * x, axis=-1, keepdims=True) * x)
    rot = np.stack([x, np.cross(z, x), z], axis=-1)
    j0 = np.array([b[0] for b in REGION_BOUNDS])
    return rot, hand.keypoints[:, j0]


def region_faces(hand: HumanHandSequence) -> list[np.ndarray]:
    """Triangle indices of each region's surface patch, one array per region of ``REGIONS``.

    ASSUMPTION: a triangle belongs to a region when all three of its vertices carry that
    region's label (regions with no such triangle fall back to the triangles touching any of
    their vertices). Triangles that are degenerate in the first frame are dropped.
    """
    faces = hand.faces
    tri = hand.vertices[0][faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    extent = np.ptp(hand.vertices[0], axis=0)
    ok = area2 > 1e-12 * float(extent @ extent)
    labels = hand.vertex_region[faces]
    out = []
    for r in range(NUM_REGIONS):
        sel = (labels == r).all(axis=1) & ok
        if not sel.any():
            sel = (labels == r).any(axis=1) & ok
        out.append(np.nonzero(sel)[0])
    return out


def snap_to_region(
    hand: HumanHandSequence,
    region: int,
    frames: np.ndarray,
    points: np.ndarray,
    faces: np.ndarray | None = None,
) -> np.ndarray:
    """Closest point on the surface of ``region`` at ``frames[N]`` to ``points[N, 3]``.

    App. A step (iii): snaps a chart point onto the hand surface of its region. ``faces``
    are the region's triangles (default: :func:`region_faces`). Exact: a triangle is only
    evaluated when its bounding sphere comes closer to the query than the query's nearest
    triangle vertex, which never discards the closest triangle.
    """
    frames = np.asarray(frames, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if faces is None:
        faces = region_faces(hand)[region]
    if faces.size == 0:
        raise ValueError(f"region {REGIONS[region]!r} has no surface triangles")
    tri_faces = hand.faces[faces]
    out = np.empty_like(points)
    chunk = max(1, _MAX_PAIRS // (9 * faces.size))
    for s in range(0, frames.size, chunk):
        tri = hand.vertices[frames[s : s + chunk]][:, tri_faces]  # [n, Fr, 3, 3]
        p = points[s : s + chunk]
        centre = tri.mean(axis=2)
        radius = np.linalg.norm(tri - centre[:, :, None], axis=-1).max(axis=-1)
        bound = np.linalg.norm(tri - p[:, None, None], axis=-1).min(axis=(1, 2))
        qi, fi = np.nonzero(np.linalg.norm(centre - p[:, None], axis=-1) - radius <= bound[:, None] + 1e-12)
        cand = closest_point_on_triangles(
            *(torch.as_tensor(x) for x in (p[qi], tri[qi, fi, 0], tri[qi, fi, 1], tri[qi, fi, 2]))
        ).numpy()
        d2 = np.sum((cand - p[qi]) ** 2, axis=-1)
        order = np.lexsort((d2, qi))
        first = order[np.concatenate([[True], qi[order][1:] != qi[order][:-1]])]
        out[s + qi[first]] = cand[first]
    return out


# ----------------------------------------------------------------------------------------
# Extraction (App. A steps i-iii)
# ----------------------------------------------------------------------------------------


def region_activity(hand: HumanHandSequence, vertex_weights: np.ndarray, min_weight: float = 0.0) -> np.ndarray:
    """Measured activity ``[T, 18]``: the patch weight ``sum_v w_v`` of a region exceeds ``min_weight``.

    ASSUMPTION: default ``min_weight = 0``, i.e. any contacting vertex activates its region.
    """
    return _patch_weights(hand, vertex_weights) > min_weight


def _patch_weights(hand: HumanHandSequence, vertex_weights: np.ndarray) -> np.ndarray:
    """Validated weights ``[T, V]`` summed per region, ``[T, 18]``."""
    w = _check_weights(hand, vertex_weights)
    onehot = np.zeros((hand.num_vertices, NUM_REGIONS))
    onehot[np.arange(hand.num_vertices), hand.vertex_region] = 1.0
    return w @ onehot


def _check_weights(hand: HumanHandSequence, vertex_weights: np.ndarray) -> np.ndarray:
    w = np.asarray(vertex_weights, dtype=np.float64)
    expected = (hand.num_frames, hand.num_vertices)
    if w.shape != expected:
        raise ValueError(f"vertex_weights must be [T={expected[0]}, V={expected[1]}], got {w.shape}")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("vertex_weights must be finite and non-negative")
    return w


def extract_anchors(
    hand: HumanHandSequence,
    vertex_weights: np.ndarray,
    *,
    smooth_window: int = DEFAULT_SMOOTH_WINDOW,
    min_weight: float = 0.0,
    active: np.ndarray | None = None,
) -> ContactAnchors:
    """Contact force targets from per-vertex contact weights (App. A steps i-iii).

    Args:
        hand: the hand mesh sequence (``T`` frames, ``V`` vertices).
        vertex_weights: ``[T, V]`` non-negative contact weights ``w_v`` (1 for a binary
            mask, pressure for a glove, proximity for GRAB).
        smooth_window: length of the centred moving average of step (ii) (odd; 1 disables).
        min_weight: a region is measured in contact in a frame when its patch weight exceeds
            this (see :func:`region_activity`).
        active: optional ``[T, 18]`` cleaned activity (e.g. :func:`extreme_motion_retargeting.contact.postprocess.
            postprocess_activity` of :func:`region_activity`); default: the measured activity.
            Every run of it must contain a measured frame.

    Returns:
        :class:`ContactAnchors` over all 18 regions of ``REGIONS`` with ``F`` set to the raw
        patch weight ``sum_v w_v`` (``meta["force_unit"] = "raw"``); on frames added by
        ``active`` the chart point, chart direction and patch weight are interpolated
        linearly between the measured frames of the same segment (held at the ends).
    """
    if smooth_window < 1 or smooth_window % 2 == 0:
        raise ValueError(f"smooth_window must be a positive odd integer, got {smooth_window}")
    if min_weight < 0:
        raise ValueError("min_weight must be non-negative")
    w_all = _check_weights(hand, vertex_weights)
    totals = _patch_weights(hand, w_all)
    measured_all = totals > min_weight
    t_count = hand.num_frames
    target_all = measured_all if active is None else np.asarray(active, dtype=bool)
    if target_all.shape != (t_count, NUM_REGIONS):
        raise ValueError(f"active must be [T={t_count}, {NUM_REGIONS}], got {target_all.shape}")

    rot, origin = region_charts(hand)
    faces = region_faces(hand)
    c = np.zeros((t_count, NUM_REGIONS, 3))
    d = np.zeros((t_count, NUM_REGIONS, 3))
    force = np.zeros((t_count, NUM_REGIONS))

    for r in np.nonzero(target_all.any(axis=0))[0]:
        idx = np.nonzero(hand.vertex_region == r)[0]
        target = target_all[:, r]
        measured = measured_all[:, r] & target
        t = np.nonzero(measured)[0]
        w = w_all[t][:, idx]  # [n, Vr]
        rot_r = rot[t, r]  # [n, 3, 3]

        # (i) weighted centroid of the contacting vertices in the pad chart.
        local = np.einsum("tvc,tcd->tvd", hand.vertices[t][:, idx] - origin[t, r, None], rot_r)
        centroid = np.einsum("tv,tvd->td", w, local) / totals[t, r, None]

        # Push direction: weighted mean outward normal (points into the object), expressed in
        # the chart so that it can be interpolated into added frames.
        # ASSUMPTION: if the normals cancel (a patch wrapping around the segment), fall back
        # to the chart's pad normal.
        n = np.einsum("tv,tvc->tc", w, hand.vertex_normals[t][:, idx])
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        d_world = np.where(norm > 1e-9 * totals[t, r, None], n / np.maximum(norm, _EPS), rot_r[:, :, 2])
        d_chart = np.einsum("tcd,tc->td", rot_r, d_world)

        values = np.zeros((t_count, 7))
        values[t] = np.concatenate([centroid, d_chart, totals[t, r, None]], axis=1)
        values = fill_runs(values, measured, target)
        tt = np.nonzero(target)[0]

        # (ii) centred moving average of the chart point per (cleaned) contact segment.
        # ASSUMPTION: the chart height z is smoothed with (x, y), so c_f depends on the smoothed
        # chart point only. It is the patch's mean depth below the pad surface and places the
        # 3-D point just beneath the patch, so the closest-point snap of step (iii) lands on the
        # contacted face of the region (palmar, lateral, ...) and not on the opposite face.
        point = segment_moving_average(values[:, :3], target, smooth_window)[tt]

        # (iii) back to 3-D and snap onto the region's surface.
        c[tt, r] = snap_to_region(hand, r, tt, origin[tt, r] + np.einsum("tcd,td->tc", rot[tt, r], point), faces[r])
        d_tt = np.einsum("tcd,td->tc", rot[tt, r], values[tt, 3:6])
        # Interpolating opposite directions can cancel; use the pad normal there.
        degenerate = np.linalg.norm(d_tt, axis=-1) < 1e-6
        d[tt, r] = np.where(degenerate[:, None], rot[tt, r, :, 2], d_tt)
        force[tt, r] = values[tt, 6]

    return ContactAnchors(
        region_names=list(REGIONS),
        c=c,
        d=d,
        F=force,
        active=target_all,
        fps=hand.fps,
        meta={"force_unit": "raw", "smooth_window": int(smooth_window)},
    )


__all__ = [
    "DEFAULT_SMOOTH_WINDOW",
    "ContactAnchors",
    "extract_anchors",
    "region_activity",
    "region_charts",
    "region_faces",
    "snap_to_region",
]
