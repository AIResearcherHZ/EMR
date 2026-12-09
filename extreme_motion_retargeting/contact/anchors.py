"""Contact force targets ("anchors") of the unified hand-contact representation (Sec. 3.1, App. A)."""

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

DEFAULT_SMOOTH_WINDOW: int = 11
_EPS, _MIN_DIRECTION_NORM, _MAX_PAIRS = 1e-12, 1e-9, 1 << 22


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), _EPS)


def _npz_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_name(path.name + ".npz")


@dataclass(eq=False)
class ContactAnchors:
    """Per-frame, per-region contact force targets ``C_f = (c_f, d_f, F_f)`` (Sec. 3.1)."""

    region_names: list[str]
    c: np.ndarray
    d: np.ndarray
    F: np.ndarray
    active: np.ndarray
    fps: float = 30.0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.region_names = [str(n) for n in self.region_names]
        if unknown := [n for n in self.region_names if n not in REGION_INDEX]:
            raise ValueError(f"unknown region names {unknown}; expected names from REGIONS")
        if len(set(self.region_names)) != len(self.region_names):
            raise ValueError("region_names must be unique (at most one anchor per region)")
        self.active = np.array(self.active, dtype=bool)
        t, r = self.active.shape if self.active.ndim == 2 else (-1, -1)
        if r != len(self.region_names):
            raise ValueError(f"active must be [T, R={len(self.region_names)}], got {self.active.shape}")
        self.c, self.d, self.F = (
            np.array(self.c, np.float64),
            np.array(self.d, np.float64),
            np.array(self.F, np.float64),
        )
        if self.c.shape != (t, r, 3) or self.d.shape != (t, r, 3) or self.F.shape != (t, r):
            raise ValueError("c and d must be [T, R, 3] and F must be [T, R]")
        if not (np.isfinite(self.c).all() and np.isfinite(self.d).all() and np.isfinite(self.F).all()):
            raise ValueError("anchors must be finite")
        if (self.F < 0).any():
            raise ValueError("forces must be non-negative (Sec. 3.1: F_f >= 0)")
        if (np.linalg.norm(self.d[self.active], axis=-1) < _MIN_DIRECTION_NORM).any():
            raise ValueError("active anchors need a non-zero push direction d")
        self.c[~self.active], self.d[~self.active], self.F[~self.active] = 0.0, 0.0, 0.0
        self.d[self.active], self.fps = _normalize(self.d[self.active]), float(self.fps)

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

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {
            prefix + k: v
            for k, v in (
                ("region_names", np.asarray(self.region_names)),
                ("c", self.c),
                ("d", self.d),
                ("F", self.F),
                ("active", self.active),
                ("fps", np.asarray(self.fps)),
                ("meta", np.asarray(json.dumps(self.meta))),
            )
        }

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


def region_charts(hand: HumanHandSequence) -> tuple[np.ndarray, np.ndarray]:
    """Pad chart of every region and frame (App. A step i): ``(R[T, 18, 3, 3], origin[T, 18, 3])``."""
    x, z = hand.region_axes(), hand.palmar_directions()
    z = _normalize(z - np.sum(z * x, axis=-1, keepdims=True) * x)
    return np.stack([x, np.cross(z, x), z], axis=-1), hand.keypoints[:, np.array([b[0] for b in REGION_BOUNDS])]


def region_faces(hand: HumanHandSequence) -> list[np.ndarray]:
    """Triangle indices of each region's surface patch, one array per region of ``REGIONS``."""
    tri, extent = hand.vertices[0][hand.faces], np.ptp(hand.vertices[0], axis=0)
    ok = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1) > 1e-12 * float(
        extent @ extent
    )
    labels = hand.vertex_region[hand.faces]
    return [
        np.nonzero(s if (s := (labels == r).all(1) & ok).any() else ((labels == r).any(1) & ok))[0]
        for r in range(NUM_REGIONS)
    ]


def snap_to_region(
    hand: HumanHandSequence, region: int, frames: np.ndarray, points: np.ndarray, faces: np.ndarray | None = None
) -> np.ndarray:
    """Closest point on the surface of ``region`` at ``frames[N]`` to ``points[N, 3]``."""
    frames, points = np.asarray(frames, np.int64), np.asarray(points, np.float64).reshape(-1, 3)
    faces = region_faces(hand)[region] if faces is None else faces
    if faces.size == 0:
        raise ValueError(f"region {REGIONS[region]!r} has no surface triangles")
    tri_faces, out, chunk = hand.faces[faces], np.empty_like(points), max(1, _MAX_PAIRS // (9 * faces.size))
    for s in range(0, frames.size, chunk):
        tri, p = hand.vertices[frames[s : s + chunk]][:, tri_faces], points[s : s + chunk]
        centre = tri.mean(2)
        qi, fi = np.nonzero(
            np.linalg.norm(centre - p[:, None], axis=-1) - np.linalg.norm(tri - centre[:, :, None], axis=-1).max(-1)
            <= np.linalg.norm(tri - p[:, None, None], axis=-1).min((1, 2))[:, None] + 1e-12
        )
        cand = closest_point_on_triangles(
            *(torch.as_tensor(x) for x in (p[qi], tri[qi, fi, 0], tri[qi, fi, 1], tri[qi, fi, 2]))
        ).numpy()
        order = np.lexsort((np.sum((cand - p[qi]) ** 2, axis=-1), qi))
        first = order[np.r_[True, qi[order][1:] != qi[order][:-1]]]
        out[s + qi[first]] = cand[first]
    return out


def _patch_weights(hand: HumanHandSequence, vertex_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(vertex_weights, np.float64)
    if w.shape != (hand.num_frames, hand.num_vertices) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("vertex_weights must be finite, non-negative, and shaped [T, V]")
    onehot = np.zeros((hand.num_vertices, NUM_REGIONS))
    onehot[np.arange(hand.num_vertices), hand.vertex_region] = 1.0
    return w, w @ onehot


def region_activity(hand: HumanHandSequence, vertex_weights: np.ndarray, min_weight: float = 0.0) -> np.ndarray:
    """Measured activity ``[T, 18]``: the patch weight ``sum_v w_v`` of a region exceeds ``min_weight``."""
    return _patch_weights(hand, vertex_weights)[1] > min_weight


def extract_anchors(
    hand: HumanHandSequence,
    vertex_weights: np.ndarray,
    *,
    smooth_window: int = DEFAULT_SMOOTH_WINDOW,
    min_weight: float = 0.0,
    active: np.ndarray | None = None,
) -> ContactAnchors:
    """Contact force targets from per-vertex contact weights (App. A steps i-iii)."""
    if smooth_window < 1 or smooth_window % 2 == 0 or min_weight < 0:
        raise ValueError("smooth_window must be positive odd and min_weight >= 0")
    w_all, totals = _patch_weights(hand, vertex_weights)
    measured_all, t_count = totals > min_weight, hand.num_frames
    target_all = measured_all if active is None else np.asarray(active, bool)
    if target_all.shape != (t_count, NUM_REGIONS):
        raise ValueError(f"active must be [T={t_count}, {NUM_REGIONS}], got {target_all.shape}")
    rot, origin = region_charts(hand)
    faces = region_faces(hand)
    c, d, force = (
        np.zeros((t_count, NUM_REGIONS, 3)),
        np.zeros((t_count, NUM_REGIONS, 3)),
        np.zeros((t_count, NUM_REGIONS)),
    )
    for r in np.nonzero(target_all.any(0))[0]:
        idx, target = np.nonzero(hand.vertex_region == r)[0], target_all[:, r]
        measured = measured_all[:, r] & target
        t = np.nonzero(measured)[0]
        w, rot_r = w_all[t][:, idx], rot[t, r]
        centroid = (
            np.einsum("tv,tvd->td", w, np.einsum("tvc,tcd->tvd", hand.vertices[t][:, idx] - origin[t, r, None], rot_r))
            / totals[t, r, None]
        )
        n = np.einsum("tv,tvc->tc", w, hand.vertex_normals[t][:, idx])
        norm = np.linalg.norm(n, axis=-1, keepdims=True)
        d_world = np.where(norm > 1e-9 * totals[t, r, None], n / np.maximum(norm, _EPS), rot_r[:, :, 2])
        values = np.zeros((t_count, 7))
        values[t] = np.concatenate([centroid, np.einsum("tcd,tc->td", rot_r, d_world), totals[t, r, None]], axis=1)
        values, tt = fill_runs(values, measured, target), np.nonzero(target)[0]
        c[tt, r] = snap_to_region(
            hand,
            r,
            tt,
            origin[tt, r]
            + np.einsum("tcd,td->tc", rot[tt, r], segment_moving_average(values[:, :3], target, smooth_window)[tt]),
            faces[r],
        )
        d_tt = np.einsum("tcd,td->tc", rot[tt, r], values[tt, 3:6])
        d[tt, r] = np.where((np.linalg.norm(d_tt, axis=-1) < 1e-6)[:, None], rot[tt, r, :, 2], d_tt)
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
