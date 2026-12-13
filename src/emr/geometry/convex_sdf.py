"""Signed distance to the convex hull of a point set (torch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import ConvexHull, QhullError

if TYPE_CHECKING:
    import torch

_MAX_PLANE_PAIRS = 1 << 24


class ConvexHullSDF:
    """Signed distance field of ``conv(points)``, negative inside."""

    def __init__(self, points: np.ndarray | Any, exact_outside: bool = False) -> None:
        detach = getattr(points, "detach", None)
        pts = (
            (detach().cpu().numpy() if callable(detach) else np.asarray(points))
            .astype(np.float64)
            .reshape(-1, 3)
        )
        self.exact_outside = exact_outside
        self.equations, self.vertices, self.simplices = (
            np.zeros((0, 4)),
            np.zeros((0, 3)),
            np.zeros((0, 3), dtype=np.int64),
        )
        if pts.shape[0] >= 4 and np.isfinite(pts).all():
            try:
                hull = ConvexHull(pts)
            except QhullError:
                hull = None
            if hull is not None:
                self.equations, self.vertices = hull.equations.copy(), pts[hull.vertices]
                remap = np.full(pts.shape[0], -1, dtype=np.int64)
                remap[hull.vertices] = np.arange(hull.vertices.shape[0])
                self.simplices = remap[hull.simplices]
        self._device_cache: dict[
            tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}

    def outer_approximation(self, max_planes: int) -> ConvexHullSDF:
        """A copy bounded by at most ``max_planes`` planes: the facet normals spread by farthest-point sampling, each
        moved out to the farthest hull vertex, so the new polytope contains the hull (plane bounds can only grow).
        Vertices and triangles are kept for the exact outside distance.
        """
        out = ConvexHullSDF.__new__(ConvexHullSDF)
        out.__dict__.update(self.__dict__, _device_cache={})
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
        import torch

        key = (ref.device, ref.dtype)
        if key not in self._device_cache:
            eq = torch.as_tensor(self.equations, dtype=ref.dtype, device=ref.device)
            self._device_cache[key] = (
                eq[:, :3].T.contiguous(),
                eq[:, 3].contiguous(),
                torch.as_tensor(self.vertices, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.simplices, device=ref.device),
            )
        return self._device_cache[key]

    def lower_bound(self, x: torch.Tensor) -> torch.Tensor:
        """Plane bound ``max_i (n_i . x + b_i)`` ``[...]``: exact inside, a lower bound outside."""
        import torch

        if self.is_empty:
            return torch.full(x.shape[:-1], float("inf"), dtype=x.dtype, device=x.device)
        normals_t, offsets, _, _ = self._tensors(x)
        flat, chunk = x.reshape(-1, 3), max(1, _MAX_PLANE_PAIRS // normals_t.shape[1])
        parts = [
            torch.addmm(offsets, flat[i : i + chunk], normals_t).amax(dim=-1) for i in range(0, flat.shape[0], chunk)
        ]
        return (torch.cat(parts) if parts else flat.new_zeros(0)).reshape(x.shape[:-1])

    def signed_distance(self, x: torch.Tensor, exact_within: float = float("inf")) -> torch.Tensor:
        """Signed distance ``[...]`` of query points ``x[..., 3]`` (negative inside)."""
        import torch

        plane = self.lower_bound(x)
        if self.is_empty or not self.exact_outside:
            return plane
        flat_x, flat_plane = x.reshape(-1, 3), plane.reshape(-1)
        outside = torch.nonzero((flat_plane > 0) & (flat_plane < exact_within)).squeeze(-1)
        if outside.numel() == 0:
            return plane
        from emr.geometry.mesh import point_mesh_distance_torch

        _, _, verts, faces = self._tensors(x)
        return flat_plane.index_put((outside,), point_mesh_distance_torch(flat_x[outside], verts, faces)[0]).reshape(
            plane.shape
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.signed_distance(x)


__all__ = ["ConvexHullSDF"]
