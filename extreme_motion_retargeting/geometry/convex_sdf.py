"""Signed distance to the convex hull of a point set (torch).

Serves the pseudo-object of App. D (convex hull of the clip's contact force targets in the
wrist frame) and the palm body of the palm-finger hard test. Only the inside part
(penetration ``delta_s`` of Eq. 12 / Eq. 18) needs to be exact; see
:meth:`ConvexHullSDF.signed_distance` for the outside value.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import ConvexHull, QhullError

from extreme_motion_retargeting.geometry.mesh import point_mesh_distance_torch

# Cap on (query points x hull facets) per chunk of the plane evaluation (memory bound).
_MAX_PLANE_PAIRS = 1 << 24


class ConvexHullSDF:
    """Signed distance field of ``conv(points)``, negative inside.

    Args:
        points: ``[M, 3]`` array-like (numpy or torch) of hull generator points.
        exact_outside: if True, outside values are the exact Euclidean distance to the hull
            surface (closest point over all hull triangles; cost ``O(#facets)`` per outside
            query). If False (default), outside values are ``max_i (n_i . x + b_i)``, a lower
            bound of the true distance that is exact whenever the closest hull feature is a
            facet interior.

    Inside the hull, ``max_i (n_i . x + b_i)`` (``n_i`` outward unit facet normals) equals
    minus the distance to the boundary exactly, in both modes. ASSUMPTION: the default
    outside value is the plane lower bound (design.md allows it: only penetration enters
    Eq. 12), which keeps the per-candidate cost of the sampler at one matrix product. A degenerate input (fewer
    than 4 points, or all points coplanar / collinear) yields an empty field whose signed
    distance is ``+inf`` everywhere ("no object").
    """

    def __init__(self, points: np.ndarray | torch.Tensor, exact_outside: bool = False) -> None:
        pts = (points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else np.asarray(points))
        pts = pts.astype(np.float64).reshape(-1, 3)
        self.exact_outside = exact_outside
        self.equations: np.ndarray = np.zeros((0, 4))
        self.vertices: np.ndarray = np.zeros((0, 3))
        self.simplices: np.ndarray = np.zeros((0, 3), dtype=np.int64)
        if pts.shape[0] >= 4 and np.isfinite(pts).all():
            try:
                hull = ConvexHull(pts)
            except QhullError:
                hull = None
            if hull is not None:
                self.equations = hull.equations.copy()
                # Re-index the hull triangles onto the hull vertices only.
                self.vertices = pts[hull.vertices]
                remap = np.full(pts.shape[0], -1, dtype=np.int64)
                remap[hull.vertices] = np.arange(hull.vertices.shape[0])
                self.simplices = remap[hull.simplices]
        self._device_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def outer_approximation(self, max_planes: int) -> "ConvexHullSDF":
        """A copy bounded by at most ``max_planes`` planes: the facet normals spread by farthest-point
        sampling, each moved out to the farthest hull vertex, so the new polytope contains the hull
        (plane bounds can only grow). Vertices and triangles are kept for the exact outside distance."""
        out = ConvexHullSDF.__new__(ConvexHullSDF)
        out.__dict__.update(self.__dict__)
        out._device_cache = {}
        n = self.equations[:, :3]
        if len(n) > max_planes:
            idx, d = [0], np.full(len(n), np.inf)
            for _ in range(max_planes - 1):
                d = np.minimum(d, np.linalg.norm(n - n[idx[-1]], axis=-1))
                idx.append(int(d.argmax()))
            keep = n[idx]
            out.equations = np.concatenate([keep, -(self.vertices @ keep.T).max(0)[:, None]], 1)
        return out

    @property
    def is_empty(self) -> bool:
        """True when the input was degenerate and the field is ``+inf`` everywhere."""
        return self.equations.shape[0] == 0

    def _tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (ref.device, ref.dtype)
        if key not in self._device_cache:
            eq = torch.as_tensor(self.equations, dtype=ref.dtype, device=ref.device)
            verts = torch.as_tensor(self.vertices, dtype=ref.dtype, device=ref.device)
            faces = torch.as_tensor(self.simplices, device=ref.device)
            self._device_cache[key] = (eq[:, :3].T.contiguous(), eq[:, 3].contiguous(), verts, faces)
        return self._device_cache[key]

    def lower_bound(self, x: torch.Tensor) -> torch.Tensor:
        """Plane bound ``max_i (n_i . x + b_i)`` ``[...]``: exact inside, a lower bound outside.

        Evaluated in chunks of query points so that memory stays bounded for large batches.
        """
        if self.is_empty:
            return torch.full(x.shape[:-1], float("inf"), dtype=x.dtype, device=x.device)
        normals_t, offsets, _, _ = self._tensors(x)
        flat = x.reshape(-1, 3)
        chunk = max(1, _MAX_PLANE_PAIRS // normals_t.shape[1])
        parts = [torch.addmm(offsets, flat[i : i + chunk], normals_t).amax(dim=-1) for i in range(0, flat.shape[0], chunk)]
        return (torch.cat(parts) if parts else flat.new_zeros(0)).reshape(x.shape[:-1])

    def signed_distance(self, x: torch.Tensor, exact_within: float = float("inf")) -> torch.Tensor:
        """Signed distance ``[...]`` of query points ``x[..., 3]`` (negative inside).

        With ``exact_outside``, only outside points whose plane bound is below
        ``exact_within`` get the exact (expensive) distance; the others keep the bound,
        which already certifies that their true distance is at least ``exact_within``.
        """
        plane = self.lower_bound(x)
        if self.is_empty or not self.exact_outside:
            return plane
        flat_x, flat_plane = x.reshape(-1, 3), plane.reshape(-1)
        outside = torch.nonzero((flat_plane > 0) & (flat_plane < exact_within)).squeeze(-1)
        if outside.numel() == 0:
            return plane
        _, _, verts, faces = self._tensors(x)
        d_out, _, _ = point_mesh_distance_torch(flat_x[outside], verts, faces)
        return flat_plane.index_put((outside,), d_out).reshape(plane.shape)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.signed_distance(x)


__all__ = ["ConvexHullSDF"]
