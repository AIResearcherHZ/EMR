"""Object fields for the penetration terms of Eq. 12 (``delta_s``) and the hard test of App. D."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import trimesh
from scipy.optimize import linprog

from extreme_motion_retargeting._platform import default_torch_device
from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from extreme_motion_retargeting.geometry.mesh import point_mesh_distance_torch, points_inside_mesh, solid_union
from extreme_motion_retargeting.human.regions import PALM_REGIONS

PSEUDO_EXCLUDED: tuple[str, ...] = tuple(PALM_REGIONS)
DEFAULT_MIN_INRADIUS: float = 0.003


def _pseudo_cloud(
    hand: Any, anchors: Any, exclude: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    R, o = hand.palm_frames()
    keep = np.asarray([r not in set(exclude) for r in anchors.region_names], bool)
    act = np.asarray(anchors.active, bool) & keep[None]
    return (
        np.asarray(R, np.float64),
        np.asarray(o, np.float64),
        np.einsum("tji,trj->tri", R, np.asarray(anchors.c, np.float64) - o[:, None]),
        act,
    )


def _hull_bounds_mm(hull: ConvexHullSDF) -> tuple[np.ndarray, np.ndarray, float, float]:
    n, b = hull.equations[:, :3], hull.equations[:, 3] * 1000.0
    return (
        n,
        b,
        float(-(n @ (hull.vertices.mean(0) * 1000.0) + b).max()),
        0.5 * float((-(hull.vertices * 1000.0) @ n.T - b).max(0).min()),
    )


def hull_inradius(hull: ConvexHullSDF) -> float:
    """Radius (m) of the largest ball inside ``hull``: the deepest any point can sit in it."""
    if hull.is_empty:
        return 0.0
    n, b, lower, upper = _hull_bounds_mm(hull)
    if upper - lower <= 1e-9:
        return max(0.0, lower) / 1000.0
    res = linprog(
        c=[0.0, 0.0, 0.0, -1.0],
        A_ub=np.c_[n, np.ones(len(n))],
        b_ub=-b,
        bounds=[(None, None)] * 3 + [(0.0, None)],
        method="highs",
    )
    return min(max(float(res.x[3]) if res.success else lower, lower, 0.0), upper) / 1000.0


def field_human_depth(field: Any, hand: Any) -> np.ndarray:
    """Deepest human-mesh vertex inside ``field`` per frame, ``[T]`` (m); 0 without vertices."""
    v, T = torch.as_tensor(np.asarray(hand.vertices, np.float64)), int(hand.num_frames)
    if v.ndim != 3 or v.shape[1] == 0:
        return np.zeros(T)
    with torch.no_grad():
        return np.asarray([float(field.penetration(v[t], t).max()) for t in range(T)])


class _PseudoBase:
    kind = "pseudo"
    rotations: np.ndarray
    origins: np.ndarray
    _cache: dict

    @property
    def num_frames(self) -> int:
        return len(self.rotations)

    def _pose_tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = (ref.device, ref.dtype)
        if key not in self._cache:
            self._cache[key] = (
                torch.as_tensor(self.rotations, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.origins, dtype=ref.dtype, device=ref.device),
            )
        return self._cache[key]

    def to_local(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        R, o = self._pose_tensors(points_world)
        return (points_world - o[t]) @ R[t]

    def _hull_penetration(
        self,
        points_world: torch.Tensor,
        t: int,
        hull: ConvexHullSDF | None,
        center: np.ndarray | None = None,
        radius: float = 0.0,
    ) -> torch.Tensor:
        out = points_world.new_zeros(points_world.shape[:-1])
        if hull is None or hull.is_empty:
            return out
        local = self.to_local(points_world, t)
        near = ((local - torch.as_tensor(center, dtype=local.dtype, device=local.device)) ** 2).sum(-1) <= radius**2
        return out.masked_scatter(near, (-hull.lower_bound(local[near])).clamp(min=0.0)) if near.any() else out

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda pts: self.penetration(pts, t)

    def human_penetration(self, hand: Any) -> np.ndarray:
        return field_human_depth(self, hand)


class PseudoObject(_PseudoBase):
    """Convex hull of the clip's anchor centres in the human wrist frame (App. D)."""

    def __init__(self, rotations: np.ndarray, origins: np.ndarray, points_local: np.ndarray) -> None:
        self.rotations, self.origins, self.points_local = (
            np.asarray(rotations, np.float64).reshape(-1, 3, 3),
            np.asarray(origins, np.float64).reshape(-1, 3),
            np.asarray(points_local, np.float64).reshape(-1, 3),
        )
        self.hull, self._cache = ConvexHullSDF(self.points_local), {}
        self.center = (
            np.zeros(3) if self.hull.is_empty else 0.5 * (self.hull.vertices.min(0) + self.hull.vertices.max(0))
        )
        self.radius = (
            0.0 if self.hull.is_empty else float(np.linalg.norm(self.hull.vertices - self.center, axis=-1).max())
        )

    @classmethod
    def from_anchors(cls, hand: Any, anchors: Any, *, exclude: Sequence[str] | None = None) -> "PseudoObject":
        """Accumulate the active anchors of ``anchors`` (per human region) over the clip."""
        R, o, local, act = _pseudo_cloud(hand, anchors, PSEUDO_EXCLUDED if exclude is None else exclude)
        return cls(R, o, local[act])

    @property
    def is_empty(self) -> bool:
        """True when the pseudo-object has no hull (no active anchors)."""
        return self.hull.is_empty

    def signed_distance(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Signed distance to the hull at frame ``t`` (negative inside; outside a lower bound)."""
        return self.hull.lower_bound(self.to_local(points_world, t))

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) of ``points_world[..., 3]`` inside the hull at frame ``t``."""
        return self._hull_penetration(points_world, t, self.hull, self.center, self.radius)

    def hull_mesh(self) -> trimesh.Trimesh:
        """The hull as a mesh in the wrist frame (for visualization)."""
        return trimesh.Trimesh(self.hull.vertices, self.hull.simplices, process=False)


class LocalPseudoObject(_PseudoBase):
    """Pseudo-object whose hull depends on the frame."""

    def __init__(
        self,
        rotations: np.ndarray,
        origins: np.ndarray,
        local: np.ndarray,
        active: np.ndarray,
        *,
        k: int = 0,
        min_points: int = 4,
        min_inradius: float = DEFAULT_MIN_INRADIUS,
    ) -> None:
        if k < 0 or min_inradius < 0:
            raise ValueError("k and min_inradius must be >= 0")
        self.rotations, self.origins = (
            np.asarray(rotations, np.float64).reshape(-1, 3, 3),
            np.asarray(origins, np.float64).reshape(-1, 3),
        )
        local, active, T = np.asarray(local, np.float64), np.asarray(active, bool), len(self.rotations)
        if local.shape[0] != T or active.shape[0] != T:
            raise ValueError("local / active must have one row per frame")
        self.k, self.min_points, self.min_inradius, self._local, self._active, self._cache = (
            int(k),
            int(min_points),
            float(min_inradius),
            local,
            active,
            {},
        )
        min_r_mm, anchor_frames = self.min_inradius * 1000.0, np.flatnonzero(active.any(axis=1))
        self.hulls, self.centers, self.radii, self.num_points, self.inradii = [], [], [], [], []
        built: dict[tuple[int, int], tuple[ConvexHullSDF | None, int, float]] = {}
        used: dict[tuple[int, int], int] = {}
        self.frame_hull, self.frame_range, self.widened = (
            np.full(T, -1, np.int64),
            np.zeros((T, 2), np.int64),
            np.zeros(T, bool),
        )

        def key_of(i0, i1):
            return None if i1 <= i0 else (int(anchor_frames[i0]), int(anchor_frames[i1 - 1]) + 1)

        def valid(key: tuple[int, int] | None) -> bool:
            if key is None:
                return False
            if key not in built:
                pts = local[key[0] : key[1]][active[key[0] : key[1]]]
                hull = ConvexHullSDF(pts) if len(pts) >= max(4, self.min_points) else None
                if hull is None or hull.is_empty:
                    built[key] = (None, len(pts), 0.0)
                else:
                    _, _, lower, upper = _hull_bounds_mm(hull)
                    if min_r_mm > 0.0 and upper < min_r_mm:
                        built[key] = (None, len(pts), max(0.0, upper) / 1000.0)
                    elif lower >= min_r_mm:
                        built[key] = (hull, len(pts), -1.0)
                    else:
                        r = hull_inradius(hull)
                        built[key] = (hull if r >= self.min_inradius else None, len(pts), r)
            return built[key][0] is not None

        def register(key: tuple[int, int] | None) -> int:
            if not valid(key):
                return -1
            if key not in used:
                hull, n_pts, r = built[key]
                assert hull is not None
                c = 0.5 * (hull.vertices.min(0) + hull.vertices.max(0))
                (
                    self.hulls.append(hull),
                    self.centers.append(c),
                    self.radii.append(float(np.linalg.norm(hull.vertices - c, axis=-1).max())),
                )
                self.num_points.append(n_pts), self.inradii.append(hull_inradius(hull) if r < 0.0 else r)
                used[key] = len(self.hulls) - 1
            return used[key]

        for t in range(T):
            a0, b0 = max(0, t - self.k), min(T, t + self.k + 1)
            i0, i1 = (
                int(np.searchsorted(anchor_frames, a0, side="left")),
                int(np.searchsorted(anchor_frames, b0, side="left")),
            )
            key, rng = key_of(i0, i1), (a0, b0)
            if not valid(key) and len(anchor_frames):
                self.widened[t] = True
                if (key := self._nearest_anchor_key(t, i0, i1, anchor_frames, key_of, valid)) is not None:
                    rng = key
            self.frame_hull[t], self.frame_range[t] = register(key), rng

    @staticmethod
    def _nearest_anchor_key(
        t: int, i0: int, i1: int, anchor_frames: np.ndarray, key_of: Callable, valid: Callable
    ) -> tuple[int, int] | None:
        n, steps, last = len(anchor_frames), [(i0, i1)], len(anchor_frames) - (i1 - i0)

        def step_at(m: int) -> tuple[int, int]:
            while len(steps) <= m:
                lo, hi = steps[-1]
                left, right = (
                    (t - int(anchor_frames[lo - 1]) if lo > 0 else None),
                    (int(anchor_frames[hi]) - t if hi < n else None),
                )
                steps.append((lo, hi + 1) if right is not None and (left is None or right <= left) else (lo - 1, hi))
            return steps[m]

        bad, good, m = 0, None, 1
        while m < last and good is None:
            good, bad, m = (m, bad, m) if valid(key_of(*step_at(m))) else (None, m, 2 * m)
        if good is None:
            if last < 1 or not valid(key_of(*step_at(last))):
                return None
            good = last
        while good - bad > 1:
            mid = (good + bad) // 2
            good, bad = (mid, bad) if valid(key_of(*step_at(mid))) else (good, mid)
        return key_of(*step_at(good))

    @classmethod
    def from_anchors(
        cls, hand: Any, anchors: Any, *, exclude: Sequence[str] | None = None, **kwargs: Any
    ) -> "LocalPseudoObject":
        """Per-frame hulls of ``anchors`` (palm excluded as in :meth:`PseudoObject.from_anchors`)."""
        return cls(*_pseudo_cloud(hand, anchors, PSEUDO_EXCLUDED if exclude is None else exclude), **kwargs)

    @property
    def is_empty(self) -> bool:
        """True when no frame has a hull."""
        return not self.hulls

    @property
    def points_local(self) -> np.ndarray:
        """All non-palm anchor centres of the clip in the wrist frame (as :class:`PseudoObject`)."""
        return self._local[self._active]

    def hull_at(self, t: int) -> ConvexHullSDF | None:
        """The pseudo-object hull of frame ``t``, or None."""
        return None if (h := int(self.frame_hull[t])) < 0 else self.hulls[h]

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) inside the hull of frame ``t`` (0 where it has none)."""
        h = int(self.frame_hull[t])
        if h < 0:
            return points_world.new_zeros(points_world.shape[:-1])
        return self._hull_penetration(points_world, t, self.hulls[h], self.centers[h], self.radii[h])

    def info(self) -> dict[str, Any]:
        """Summary for logs: hull count, frames without a hull, widened frames, points and inradius."""
        has_hull, has_anchor = self.frame_hull >= 0, self._active.any(axis=1)
        n_pts, r_mm = (
            np.asarray([self.num_points[h] if h >= 0 else 0 for h in self.frame_hull]),
            np.asarray([self.inradii[h] * 1000.0 for h in self.frame_hull[has_hull]]),
        )
        return {
            "k": self.k,
            "min_points": self.min_points,
            "min_inradius_mm": self.min_inradius * 1000.0,
            "num_hulls": len(self.hulls),
            "frames": int(len(self.frame_hull)),
            "frames_with_anchors": int(has_anchor.sum()),
            "frames_without_hull": int(np.sum(~has_hull)),
            "frames_widened": int(self.widened.sum()),
            "frames_widened_with_anchors": int(np.sum(self.widened & has_anchor)),
            "points_per_frame_median": float(np.median(n_pts)) if len(n_pts) else 0.0,
            "range_frames_median": float(np.median(np.diff(self.frame_range, axis=1))) if len(n_pts) else 0.0,
            "inradius_mm_median": float(np.median(r_mm)) if len(r_mm) else 0.0,
            "inradius_mm_min": float(r_mm.min()) if len(r_mm) else 0.0,
        }


def build_pseudo_object(hand: Any, anchors: Any, config: Any) -> LocalPseudoObject:
    """The solver's pseudo-object: the per-frame :class:`LocalPseudoObject` with the ``pseudo_min_points`` /
    ``pseudo_min_inradius_mm`` of ``config`` (``SolverConfig``).
    """
    return LocalPseudoObject.from_anchors(
        hand,
        anchors,
        k=0,
        min_points=int(config.pseudo_min_points),
        min_inradius=float(config.pseudo_min_inradius_mm) / 1000.0,
    )


class MeshObjectSDF:
    """Penetration depth into a tracked mesh (motion capture, App. D), via a voxel SDF."""

    kind = "mesh"

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        poses: np.ndarray | None = None,
        *,
        voxel: float = 0.0015,
        margin: float = 0.006,
        max_cells: int = 160,
        method: str = "candidates",
        exact_band: float | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if method not in ("candidates", "exact"):
            raise ValueError(f"method must be 'candidates' or 'exact', got {method!r}")
        self.mesh, self.surface_mesh, self.method, self.poses = (
            mesh,
            solid_union(mesh),
            method,
            (np.eye(4)[None] if poses is None else np.asarray(poses, np.float64)).reshape(-1, 4, 4),
        )
        if not len(self.poses):
            raise ValueError("poses must hold at least one pose")
        self.inv_poses, (lo, hi) = (
            np.linalg.inv(self.poses),
            (np.asarray(mesh.bounds[0], np.float64) - margin, np.asarray(mesh.bounds[1], np.float64) + margin),
        )
        voxel = max(float(voxel), float((hi - lo).max()) / (max_cells - 1))
        self.origin, self.voxel, self.shape, self.exact_band = (
            lo,
            voxel,
            tuple(int(s) for s in (np.ceil((hi - lo) / voxel).astype(int) + 1)),
            (max(0.0045, 2.0 * voxel) if exact_band is None else float(exact_band)),
        )
        nodes = np.stack(
            np.meshgrid(*[self.origin[i] + self.voxel * np.arange(self.shape[i]) for i in range(3)], indexing="ij"),
            axis=-1,
        ).reshape(-1, 3)
        dev = torch.device(default_torch_device() if device is None else device)
        V, Fc = (
            torch.as_tensor(np.asarray(self.surface_mesh.vertices), dtype=torch.float64, device=dev),
            torch.as_tensor(np.asarray(self.surface_mesh.faces), dtype=torch.long, device=dev),
        )
        dist = torch.cat(
            [
                point_mesh_distance_torch(torch.as_tensor(nodes[i : i + (1 << 16)], device=dev), V, Fc)[0].cpu()
                for i in range(0, len(nodes), 1 << 16)
            ]
        ).numpy()
        self.grid, self._cache = (
            torch.as_tensor(
                np.where(points_inside_mesh(nodes, self.surface_mesh), -dist, dist).reshape(self.shape),
                dtype=torch.float32,
            ),
            {},
        )

    @property
    def num_frames(self) -> int:
        """Number of poses; 1 means a static object valid for every frame."""
        return len(self.poses)

    def _tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
        key = (ref.device, ref.dtype)
        if key not in self._cache:
            vol = self.grid.permute(2, 1, 0).contiguous()[None, None].to(device=ref.device, dtype=ref.dtype)
            extent = (self.voxel * (torch.as_tensor(self.shape, dtype=torch.float64) - 1.0)).to(
                device=ref.device, dtype=ref.dtype
            )
            self._cache[key] = (
                vol,
                torch.as_tensor(self.inv_poses, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.origin, dtype=ref.dtype, device=ref.device),
                extent,
            )
        return self._cache[key]

    def signed_distance_local(self, x: torch.Tensor) -> torch.Tensor:
        """Trilinear SDF ``[...]`` at object-frame points ``x[..., 3]`` (+inf off the grid)."""
        vol, _, origin, extent = self._tensors(x)
        g = 2.0 * (x - origin) / extent - 1.0
        val = torch.nn.functional.grid_sample(
            vol, g.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True
        ).reshape(x.shape[:-1])
        return torch.where((g.abs() <= 1.0).all(-1), val, torch.full_like(val, float("inf")))

    def signed_distance(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Signed distance ``[...]`` at frame ``t`` (negative inside, +inf off the grid)."""
        inv, n = self._tensors(points_world)[1], len(self.poses)
        if len(inv) > 1 and not -n <= int(t) < n:
            raise IndexError(f"frame {t} out of range for an object with {n} poses")
        T = inv[0] if len(inv) == 1 else inv[int(t)]
        return self.signed_distance_local(points_world @ T[:3, :3].T + T[:3, 3])

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) of ``points_world[..., 3]`` inside the object at frame ``t``."""
        return (-self.signed_distance(points_world, t)).clamp(min=0.0)

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        """Penetration function of frame ``t`` (points -> depth)."""
        return lambda pts: self.penetration(pts, t)


__all__ = [
    "DEFAULT_MIN_INRADIUS",
    "LocalPseudoObject",
    "MeshObjectSDF",
    "PSEUDO_EXCLUDED",
    "PseudoObject",
    "build_pseudo_object",
    "field_human_depth",
    "hull_inradius",
]
