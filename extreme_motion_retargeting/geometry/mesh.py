"""Exact point-to-mesh queries, inside tests and surface sampling.

The numerical core (closest point on a triangle, generalized winding number) is written
once in torch so the same code runs on CPU (preprocessing, evaluation, float64) and on GPU
(batched queries); the numpy functions below are thin chunked wrappers that run it on CPU
in float64. Used by the metrics of App. G (Eqs. 15, 17) and by the pad-sample derivation
of the robot model.
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
import weakref

import numpy as np
import torch
import trimesh

from extreme_motion_retargeting._platform import default_torch_device

# Upper bound on the number of (point, triangle) pairs evaluated at once.
_MAX_PAIRS = 1 << 22

# Largest triangle count accepted from trimesh's uniform subdivision (subdivide_to_size splits a
# face into 4 until its longest edge fits, so a sliver of length L gives 4^ceil(log2(L / e))
# triangles whatever its area). Every GRAB object, SHARPA link and OakInk2 object mesh used so far
# stays below this, so their results are unchanged; above it (e.g. the boundary cap of an open
# OakInk2 mesh: about 1e9 triangles and tens of GB) surface_cover_points samples a grid instead.
SUBDIVIDE_FACE_BUDGET = 50_000_000


def uniform_subdivision_faces(vertices: np.ndarray, faces: np.ndarray, max_edge: float) -> float:
    """Triangle count of ``trimesh.remesh.subdivide_to_size(..., max_edge)`` (exact, without running it)."""
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    if not len(tri):
        return 0.0
    longest = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    return float((4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1.0)))).sum())


def _right_triangle_grid(a: np.ndarray, f: np.ndarray, c: np.ndarray, step: float) -> np.ndarray:
    """Grid points of the right triangle ``(a, f, c)`` (right angle at ``f``): the image of
    ``[0, 1]^2`` under ``(u, v) -> a + u (f - a) + u v (c - f)``, with steps in ``u`` and ``v`` such
    that every grid cell has sides of at most ``step``, so every point of the triangle lies within
    ``step`` of a grid point (bilinear cell: distance to the nearest corner <= (alpha + beta) step)."""
    hyp, height = float(np.linalg.norm(c - a)), float(np.linalg.norm(c - f))
    # u-steps: |(f - a) + v (c - f)| / n_u <= |c - a| / n_u (the hypotenuse is the longest side);
    # v-steps: u |c - f| / n_v <= |c - f| / n_v.
    n_u = max(1, math.ceil(hyp / step))
    n_v = max(1, math.ceil(height / step))
    u = np.arange(1, n_u + 1, dtype=np.float64)[:, None, None] / n_u
    v = np.arange(n_v + 1, dtype=np.float64)[None, :, None] / n_v
    pts = a + u * (f - a) + u * v * (c - f)
    return np.concatenate([a[None], pts.reshape(-1, 3)])


def surface_cover_points(
    vertices: np.ndarray, faces: np.ndarray, max_edge: float, max_iter: int = 10, budget: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Points on a mesh's surface such that every surface point lies within ``edge / sqrt(3)`` of one.

    Returns ``(points, used, edge)``. When trimesh's uniform subdivision to ``max_edge`` fits
    ``budget`` triangles (default :data:`SUBDIVIDE_FACE_BUDGET`) this is exactly
    ``sub_v, sub_f = trimesh.remesh.subdivide_to_size(...)``: ``points = sub_v``, ``used =
    np.unique(sub_f)`` and ``edge`` the longest edge of ``sub_f`` (any point of a triangle with
    edges <= e lies within e / sqrt(3) of a vertex). Otherwise each face is split at its altitude
    into two right triangles that are sampled on a grid of cell side ``max_edge / sqrt(3)``
    (:func:`_right_triangle_grid`); then ``used`` is every point and ``edge = max_edge``. The grid
    needs O(area / max_edge^2 + perimeter / max_edge) points, while uniform subdivision of a sliver
    of length ``L`` needs O((L / max_edge)^2).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    budget = SUBDIVIDE_FACE_BUDGET if budget is None else budget
    if uniform_subdivision_faces(verts, faces, max_edge) <= budget:
        sub_v, sub_f = trimesh.remesh.subdivide_to_size(vertices, faces, max_edge=max_edge, max_iter=max_iter)
        sub_v, sub_f = np.asarray(sub_v), np.asarray(sub_f)
        tri = sub_v[sub_f]
        edge = max(float(np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1).max()) for i in range(3))
        return sub_v, np.unique(sub_f), edge
    step = max_edge / math.sqrt(3.0)
    tri = verts[faces]
    lengths = np.stack([np.linalg.norm(tri[:, (i + 1) % 3] - tri[:, i], axis=1) for i in range(3)], axis=1)
    base = lengths.argmax(axis=1)
    out = []
    for t, k in zip(tri, base, strict=True):
        p0, p1, p2 = t[k], t[(k + 1) % 3], t[(k + 2) % 3]  # base p0-p1 is the longest edge
        d = p1 - p0
        dd = float(d @ d)
        # The base is the longest edge, so the foot of the altitude lies on it.
        foot = p0 + (float(np.clip((p2 - p0) @ d / dd, 0.0, 1.0)) if dd > 0 else 0.0) * d
        out.append(_right_triangle_grid(p0, foot, p2, step))
        out.append(_right_triangle_grid(p1, foot, p2, step))
    points = np.concatenate(out) if out else np.zeros((0, 3))
    return points, np.arange(len(points)), float(max_edge)


# Subdivided triangles (or grid points) per batch of surface_cover_batches: about 0.3 GB of working
# memory in trimesh's subdivision, against 7 GB for the 0.26 m^2 of an ARCTIC microwave at once.
COVER_BATCH = 1 << 20


def surface_cover_batches(vertices: np.ndarray, faces: np.ndarray, max_edge: float, max_iter: int = 10,
                          budget: float | None = None, batch: int | None = None):
    """:func:`surface_cover_points` a batch of faces at a time: a generator of its
    ``(points, used, edge)`` for consecutive groups of faces.

    Over all batches, ``points`` (and ``points[used]``) are the same sets of points and the largest
    ``edge`` is the same number as for the whole mesh: a face is subdivided (or sampled) from its
    own vertices only, and an edge shared by two faces is cut at the same midpoints from either
    side. Points on shared edges and the mesh's vertices repeat across batches. The working memory
    is that of ``batch`` (default :data:`COVER_BATCH`) subdivided triangles instead of the whole mesh's.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    budget = SUBDIVIDE_FACE_BUDGET if budget is None else budget
    batch = COVER_BATCH if batch is None else batch
    if not len(faces):
        yield verts.reshape(-1, 3), np.zeros(0, dtype=np.int64), float(max_edge)
        return
    tri = verts[faces]
    longest = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    if uniform_subdivision_faces(verts, faces, max_edge) <= budget:  # the branch surface_cover_points takes
        cum = np.cumsum(4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1.0))))
        start = 0
        while start < len(faces):
            done = cum[start - 1] if start else 0.0
            stop = max(start + 1, int(np.searchsorted(cum, done + batch, side="right")))
            sub_v, sub_f = trimesh.remesh.subdivide_to_size(verts, faces[start:stop], max_edge=max_edge, max_iter=max_iter)
            sub_v, sub_f = np.asarray(sub_v), np.asarray(sub_f)
            sub = sub_v[sub_f]
            edge = max(float(np.linalg.norm(sub[:, i] - sub[:, (i + 1) % 3], axis=1).max()) for i in range(3))
            del sub
            yield sub_v, np.unique(sub_f), edge
            start = stop
        return
    step = max_edge / math.sqrt(3.0)
    base = np.stack([np.linalg.norm(tri[:, (i + 1) % 3] - tri[:, i], axis=1) for i in range(3)], axis=1).argmax(axis=1)
    out, n = [], 0
    for t, k in zip(tri, base, strict=True):
        p0, p1, p2 = t[k], t[(k + 1) % 3], t[(k + 2) % 3]  # as surface_cover_points
        d = p1 - p0
        dd = float(d @ d)
        foot = p0 + (float(np.clip((p2 - p0) @ d / dd, 0.0, 1.0)) if dd > 0 else 0.0) * d
        out += [_right_triangle_grid(p0, foot, p2, step), _right_triangle_grid(p1, foot, p2, step)]
        n += len(out[-1]) + len(out[-2])
        if n >= batch:
            yield np.concatenate(out), np.arange(n), float(max_edge)
            out, n = [], 0
    if out:
        yield np.concatenate(out), np.arange(n), float(max_edge)


def surface_cover_set(vertices: np.ndarray, faces: np.ndarray, max_edge: float, max_iter: int = 10,
                      budget: float | None = None) -> tuple[np.ndarray, float]:
    """``(points[used], edge)`` of :func:`surface_cover_points` as a set of points (their order
    differs and points on edges shared across batches repeat), built from
    :func:`surface_cover_batches`: the memory is the points themselves plus one batch."""
    pts, edge = [], 0.0
    for sub_v, used, e in surface_cover_batches(vertices, faces, max_edge, max_iter=max_iter, budget=budget):
        pts.append(sub_v[used])
        edge = max(edge, e)
    return (np.concatenate(pts) if pts else np.zeros((0, 3))), edge


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    return num / torch.where(den.abs() > 1e-30, den, torch.full_like(den, 1e-30))


def closest_point_on_triangles(
    p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """Closest point to ``p`` on triangles ``(a, b, c)``; all inputs broadcast ``[..., 3]``.

    Voronoi-region method of Ericson, *Real-Time Collision Detection*, Sec. 5.1.5,
    vectorized with ``torch.where`` (regions are applied from lowest to highest priority).
    Triangles must be non-degenerate.
    """
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = p - b
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = p - c
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    denom = va + vb + vc
    v = _safe_div(vb, denom)[..., None]
    w = _safe_div(vc, denom)[..., None]
    out = a + ab * v + ac * w  # face interior

    def select(mask: torch.Tensor, value: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
        return torch.where(mask[..., None], value, current)

    w_bc = _safe_div(d4 - d3, (d4 - d3) + (d5 - d6))[..., None]
    out = select((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), b + (c - b) * w_bc, out)
    out = select((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * _safe_div(d2, d2 - d6)[..., None], out)
    out = select((d6 >= 0) & (d5 <= d6), c.expand_as(out), out)
    out = select((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * _safe_div(d1, d1 - d3)[..., None], out)
    out = select((d3 >= 0) & (d4 <= d3), b.expand_as(out), out)
    out = select((d1 <= 0) & (d2 <= 0), a.expand_as(out), out)
    return out


def _nondegenerate_mask(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Bool ``[F]``: triangles whose area is not negligible relative to the mesh size."""
    tri = vertices[faces]
    area2 = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
    scale_sq = ((vertices.amax(dim=0) - vertices.amin(dim=0)) ** 2).sum()
    return area2 > 1e-12 * scale_sq


def point_mesh_distance_torch(
    points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact unsigned point-to-triangle-mesh distance, chunked over points.

    Args:
        points: ``[P, 3]`` query points.
        vertices: ``[V, 3]`` mesh vertices (same dtype / device as ``points``).
        faces: ``[F, 3]`` long tensor of vertex indices.

    Returns:
        ``(dist[P], closest[P, 3], face_idx[P])``; ``face_idx`` indexes the input faces.
    """
    keep_ids = torch.nonzero(_nondegenerate_mask(vertices, faces)).squeeze(-1)
    tri = vertices[faces[keep_ids]]  # [F', 3, 3]
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    chunk = max(1, _MAX_PAIRS // max(1, tri.shape[0]))
    dists, closest, idx = [], [], []
    for start in range(0, points.shape[0], chunk):
        p = points[start : start + chunk, None, :]
        cand = closest_point_on_triangles(p, a, b, c)  # [p, F', 3]
        d2 = ((cand - p) ** 2).sum(-1)
        best = d2.argmin(dim=1)
        rows = torch.arange(best.shape[0], device=points.device)
        dists.append(d2[rows, best].sqrt())
        closest.append(cand[rows, best])
        idx.append(keep_ids[best])
    if not dists:
        empty = points.new_zeros(0)
        return empty, points.new_zeros(0, 3), faces.new_zeros(0)
    return torch.cat(dists), torch.cat(closest), torch.cat(idx)


def point_mesh_distance(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numpy wrapper of :func:`point_mesh_distance_torch` (CPU, float64).

    Returns ``(dist[P], closest[P, 3], face_idx[P])``.
    """
    d, c, f = point_mesh_distance_torch(
        torch.as_tensor(np.asarray(points, dtype=np.float64)),
        torch.as_tensor(np.asarray(vertices, dtype=np.float64)),
        torch.as_tensor(np.asarray(faces, dtype=np.int64)),
    )
    return d.numpy(), c.numpy(), f.numpy()


def winding_number_torch(points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Generalized winding number ``[P]`` of points w.r.t. a triangle mesh.

    Sum of signed solid angles (Van Oosterom & Strackee) divided by ``4 pi``: ~1 inside
    and ~0 outside a closed, outward-oriented mesh, and degrades gracefully for meshes
    with small holes (Jacobson et al. 2013).
    """
    tri = vertices[faces]
    out = []
    chunk = max(1, _MAX_PAIRS // max(1, tri.shape[0]))
    for start in range(0, points.shape[0], chunk):
        rel = tri[None] - points[start : start + chunk, None, None, :]  # [p, F, 3, 3]
        a, b, c = rel.unbind(-2)
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num = _dot(a, torch.linalg.cross(b, c, dim=-1))
        den = la * lb * lc + _dot(a, b) * lc + _dot(a, c) * lb + _dot(b, c) * la
        out.append(2.0 * torch.atan2(num, den).sum(-1) / (4.0 * math.pi))
    return torch.cat(out) if out else points.new_zeros(0)


def _winding_number_np(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, device: str | torch.device = "cpu"
) -> np.ndarray:
    """:func:`winding_number_torch` in float64 on ``device`` (numpy in and out)."""
    return winding_number_torch(
        torch.as_tensor(np.asarray(points, dtype=np.float64).reshape(-1, 3), device=device),
        torch.as_tensor(np.asarray(vertices, dtype=np.float64), device=device),
        torch.as_tensor(np.asarray(faces, dtype=np.int64), device=device),
    ).cpu().numpy()


def _large_query_device() -> str:
    """Device of the large exact winding-number sums: ``EMR_GEOMETRY_DEVICE`` or cuda if present.

    The sum is the same float64 code on either device (the GPU result differs from the CPU
    one by rounding only, ~1e-15), so this changes the speed of the inside test, not its
    answer.
    """
    return os.environ.get("EMR_GEOMETRY_DEVICE") or default_torch_device()


# Inside test of open meshes: below this many (point, face) pairs the brute-force winding
# number is cheap and is used directly; above it the region grid below is built (once per
# mesh) and only the points it cannot classify get the exact winding number.
_REGION_MIN_PAIRS = 1 << 26
_REGION_MIN_PITCH = 1e-3  # m
_REGION_MAX_CELLS = 1 << 23
_REGION_MARGIN_VOXELS = 2
_REGION_EDGE_FRACTION = 0.25  # subdivision edge length used to find the surface voxels, in voxels
_REGION_SAMPLES = 32  # exact winding numbers per region
_REGION_SIDE_MARGIN = 0.25  # a region is classified only when all samples are this far from 0.5

_REGION_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[bytes, _WindingRegions]]" = (
    weakref.WeakKeyDictionary()
)
# Version of the on-disk copies of the region grid (bump when _WindingRegions changes).
_REGION_DISK_VERSION = 1


class _WindingRegions:
    """Voxel regions of space on which a mesh's winding number is classified once.

    The voxels whose cube the surface passes through form a band; the rest of the grid
    splits into 6-connected regions. A path between two points of one region never
    crosses the surface (it stays inside the surface-free voxel cubes of the region), so
    the winding number varies continuously inside a region and is constant there for a
    closed surface.
    Each region gets the exact winding number at up to ``_REGION_SAMPLES`` voxel centres
    and is classified inside / outside only when all of them agree with a margin of
    ``_REGION_SIDE_MARGIN`` around 0.5; otherwise (e.g. a region leaking through a hole of
    the mesh) it stays unclassified. Points in the band, in unclassified regions or
    outside the grid get the exact winding number, so the test agrees with the brute-force
    one except where a region's winding number crosses 0.5 between samples that all lie
    on one side of it with the margin, which needs a hole larger than the band.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray):
        from scipy import ndimage

        verts = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        ext = verts.max(axis=0) - verts.min(axis=0)
        pitch = _REGION_MIN_PITCH
        while np.prod(np.ceil(ext / pitch) + 2 * _REGION_MARGIN_VOXELS + 1) > _REGION_MAX_CELLS:
            pitch *= 1.25
        self.pitch = pitch
        self.origin = verts.min(axis=0) - _REGION_MARGIN_VOXELS * pitch
        shape = (np.ceil(ext / pitch).astype(np.int64) + 2 * _REGION_MARGIN_VOXELS + 1)
        # Every surface point lies within max_edge / sqrt(3) of a vertex of the subdivided
        # mesh, so marking each voxel whose cube meets a ball of that radius around a vertex
        # marks every voxel cube the surface passes through.
        edge = _REGION_EDGE_FRACTION * pitch
        r = edge / math.sqrt(3.0) / pitch
        band = np.zeros(tuple(shape), dtype=bool)
        # a batch of faces at a time: the whole subdivided surface of a large mesh takes GBs
        for sub_v, _, _ in surface_cover_batches(verts, faces, max_edge=edge, max_iter=32):
            rel = (sub_v - self.origin) / pitch
            lo_i = np.clip(np.rint(rel - r).astype(np.int64), 0, shape - 1)
            hi_i = np.clip(np.rint(rel + r).astype(np.int64), 0, shape - 1)
            for dx in (lo_i[:, 0], hi_i[:, 0]):
                for dy in (lo_i[:, 1], hi_i[:, 1]):
                    for dz in (lo_i[:, 2], hi_i[:, 2]):
                        band[dx, dy, dz] = True
            del sub_v, rel, lo_i, hi_i
        labels, n = ndimage.label(~band)
        self.labels = labels.astype(np.int32)
        # side[k]: 1 inside, 0 outside, -1 unclassified; index 0 is the band.
        self.side = np.full(n + 1, -1, dtype=np.int8)
        if n:
            flat = self.labels.reshape(-1)
            order = np.argsort(flat, kind="stable")
            starts = np.searchsorted(flat[order], np.arange(n + 2))
            rng = np.random.default_rng(0)
            picks, owner = [], []
            for k in range(1, n + 1):
                members = order[starts[k] : starts[k + 1]]
                take = members if len(members) <= _REGION_SAMPLES else rng.choice(members, _REGION_SAMPLES, replace=False)
                picks.append(take)
                owner.append(np.full(len(take), k))
            picks, owner = np.concatenate(picks), np.concatenate(owner)
            centres = self.origin + pitch * np.stack(np.unravel_index(picks, labels.shape), axis=1)
            wn = _winding_number_np(centres, verts, faces)
            hi = np.ones(n + 1, dtype=bool)
            lo = np.ones(n + 1, dtype=bool)
            np.logical_and.at(hi, owner, wn > 0.5 + _REGION_SIDE_MARGIN)
            np.logical_and.at(lo, owner, wn < 0.5 - _REGION_SIDE_MARGIN)
            self.side[1:][hi[1:]] = 1
            self.side[1:][lo[1:]] = 0

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {"origin": np.asarray(self.origin), "pitch": np.asarray(self.pitch), "labels": self.labels,
                "side": self.side}

    @classmethod
    def from_npz_dict(cls, data) -> "_WindingRegions":
        out = cls.__new__(cls)
        out.origin = np.asarray(data["origin"], dtype=np.float64)
        out.pitch = float(data["pitch"])
        out.labels = np.asarray(data["labels"], dtype=np.int32)
        out.side = np.asarray(data["side"], dtype=np.int8)
        return out

    def classify(self, points: np.ndarray) -> np.ndarray:
        """``int8 [P]``: 1 inside, 0 outside, -1 needs the exact test."""
        idx = np.rint((points - self.origin) / self.pitch).astype(np.int64)
        shape = np.asarray(self.labels.shape)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.full(len(points), -1, dtype=np.int8)
        if ok.any():
            i = idx[ok]
            out[ok] = self.side[self.labels[i[:, 0], i[:, 1], i[:, 2]]]
        return out


def _winding_regions(mesh: trimesh.Trimesh, vertices: np.ndarray, faces: np.ndarray) -> _WindingRegions:
    """Cached :class:`_WindingRegions` of ``mesh`` (rebuilt when its geometry changes).

    Kept in memory per mesh object and, for large meshes, on disk
    (:func:`extreme_motion_retargeting.geometry.certified.geometry_cache_path`, keyed by a hash of the geometry
    and the grid parameters); the grid is deterministic, so a loaded copy equals a rebuilt one.
    """
    key = np.ascontiguousarray(vertices).tobytes() + np.ascontiguousarray(faces).tobytes()
    digest = hashlib.sha1(key).digest()
    hit = _REGION_CACHE.get(mesh)
    if hit is not None and hit[0] == digest:
        return hit[1]
    from extreme_motion_retargeting.geometry.certified import load_cached, save_cached

    params = (_REGION_DISK_VERSION, _REGION_MIN_PITCH, _REGION_MAX_CELLS, _REGION_MARGIN_VOXELS,
              _REGION_EDGE_FRACTION, _REGION_SAMPLES, _REGION_SIDE_MARGIN)
    disk_key = hashlib.sha1(digest + repr(params).encode()).hexdigest()[:24]
    regions = None
    data = load_cached("winding_regions", disk_key, len(faces))
    if data is not None:
        regions = _WindingRegions.from_npz_dict(data)
    if regions is None:
        regions = _WindingRegions(vertices, faces)
        save_cached("winding_regions", disk_key, len(faces), regions.to_npz_dict())
    _REGION_CACHE[mesh] = (digest, regions)
    return regions


def _winding_path(num_points: int, num_faces: int) -> str:
    """Branch :func:`winding_inside` takes for a batch of ``num_points`` points.

    ``"brute"``: per-face sum on the CPU; ``"device"``: the same sum on
    :func:`_large_query_device`; ``"regions"``: the cached region grid, then the CPU sum for
    the points it leaves unclassified.
    """
    if num_points * max(1, num_faces) < _REGION_MIN_PAIRS:
        return "brute"
    return "device" if _large_query_device() != "cpu" else "regions"


def winding_inside_path(points: np.ndarray, mesh: trimesh.Trimesh, path: str) -> np.ndarray:
    """:func:`winding_inside` of ``points`` as if they were part of a batch taking ``path``.

    Every branch answers per point, so a subset of a batch gets the same answers here as in
    the whole batch (used to skip points whose answer is not needed). The exact per-face sums
    go through :func:`extreme_motion_retargeting.geometry.certified.exact_winding_inside` (same answers; points
    outside the bounding box are decided from the boundary cap when certified geometry is on).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    from extreme_motion_retargeting.geometry.certified import exact_winding_inside  # the exact sum (certified cap outside the box)

    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    if path == "brute":
        return exact_winding_inside(points, mesh)
    if path == "device":
        return exact_winding_inside(points, mesh, _large_query_device())
    if path != "regions":
        raise ValueError(f"unknown winding path {path!r}")
    side = _winding_regions(mesh, verts, faces).classify(points)
    out = side == 1
    todo = np.flatnonzero(side < 0)
    if len(todo):
        out[todo] = exact_winding_inside(points[todo], mesh)
    return out


def winding_inside(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """Boolean ``[P]``: generalized winding number of ``points`` w.r.t. ``mesh`` > 0.5.

    Same answer as thresholding :func:`winding_number_torch`. Large queries run the sum on
    the GPU when one is available (:func:`_large_query_device`); on CPU the points that a
    cached :class:`_WindingRegions` grid classifies skip the per-face sum.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    # On a GPU the plain sum is faster than building the region grid ("device").
    return winding_inside_path(points, mesh, _winding_path(len(points), len(mesh.faces)))


def watertight_bodies(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh] | None:
    """Connected bodies of a watertight mesh with several shells, else ``None``.

    Callers that test many point batches against the same mesh compute this once and pass
    it to :func:`points_inside_mesh` as ``bodies``.
    """
    if not mesh.is_watertight or mesh.body_count <= 1:
        return None
    return list(mesh.split(only_watertight=False))


def points_inside_mesh(
    points: np.ndarray, mesh: trimesh.Trimesh, bodies: list[trimesh.Trimesh] | None = None
) -> np.ndarray:
    """Boolean ``[P]``: is each point inside ``mesh``?

    Single-shell watertight meshes use ``trimesh``'s exact ray test (``mesh.contains``).
    Watertight meshes made of several shells (``body_count > 1``) are tested body by body
    and OR-ed: trimesh's ray-parity test reports a point inside two overlapping shells as
    outside (even parity); the SHARPA ``right_pinky_MC`` visual mesh is watertight with 4
    shells, and tracked / scanned object meshes often are too. Meshes that are not
    watertight (several SHARPA collision / visual STLs) fall back to the generalized
    winding number thresholded at 0.5.

    Args:
        points: query points ``[P, 3]``.
        mesh: the mesh.
        bodies: optional cached :func:`watertight_bodies` of ``mesh`` (computed when omitted).
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if mesh.is_watertight:
        # ASSUMPTION: a watertight mesh made of several bodies is the union of its solid
        # bodies, so a point is inside when any single-shell body contains it. A hollow
        # solid modelled as a nested inner shell would count as filled.
        if bodies is None:
            bodies = watertight_bodies(mesh)
        if bodies is None:
            return np.asarray(mesh.contains(points), dtype=bool)
        out = np.zeros(len(points), dtype=bool)
        for body in bodies:
            lo, hi = body.bounds
            box = np.all((points >= lo) & (points <= hi), axis=1) & ~out
            if box.any():
                out[np.flatnonzero(box)] = np.asarray(body.contains(points[box]), dtype=bool)
        return out
    # ASSUMPTION: for non-watertight meshes "inside" means generalized winding number > 0.5.
    return winding_inside(points, mesh)


_SOLID_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, trimesh.Trimesh]]" = (
    weakref.WeakKeyDictionary()
)


def solid_union(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Boundary of the solid union of a watertight multi-shell mesh; other meshes unchanged.

    For a watertight mesh with several bodies, the faces of one shell that lie inside
    another are not on the solid's surface, so a distance query over all faces measures the
    depth of an inside point to the nearest buried face instead of to the object's surface
    (App. G, Eq. 18: incursion into the object's signed-distance field). The union is
    computed once per mesh with ``trimesh.boolean.union(..., engine="manifold")`` and
    cached (keyed by the mesh object; recomputed if the mesh data changes).

    ASSUMPTION: ``manifold3d`` (the boolean engine) is used when importable; it is not a
    declared dependency. Without it, or if the boolean fails, a warning is issued and the
    mesh is returned unchanged: the inside test stays correct (:func:`points_inside_mesh`
    unions the bodies) but depths inside overlapping shells are lower bounds.
    Single-shell watertight meshes and open meshes are returned as they are.
    """
    bodies = watertight_bodies(mesh)
    if bodies is None:
        return mesh
    key = mesh.identifier_hash
    hit = _SOLID_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        solid = trimesh.boolean.union(bodies, engine="manifold")
        if not isinstance(solid, trimesh.Trimesh) or not solid.is_watertight or len(solid.faces) == 0:
            raise ValueError("boolean union did not return a watertight mesh")
    except Exception as exc:  # noqa: BLE001 - any engine failure falls back to the input
        warnings.warn(
            f"solid union of a {len(bodies)}-shell mesh failed ({exc}); depths inside "
            "overlapping shells are lower bounds",
            RuntimeWarning,
            stacklevel=2,
        )
        solid = mesh
    _SOLID_CACHE[mesh] = (key, solid)
    return solid


def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform random surface samples: ``(points[n, 3], normals[n, 3])``.

    Normals are the (unit) face normals of the sampled faces, so they are outward iff
    the mesh winding is outward.
    """
    points, face_idx = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
    return np.asarray(points), np.asarray(mesh.face_normals[face_idx])


def sample_surface_spacing(
    mesh: trimesh.Trimesh, spacing: float, seed: int = 0, oversample: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Surface samples with roughly uniform ``spacing`` (meters): ``(points, normals)``.

    Draws ``oversample * area / spacing^2`` random samples, then keeps one sample per
    occupied voxel of edge ``spacing`` (the one closest to the voxel centre), which
    removes clumps and yields a deterministic, near-uniform point set.
    """
    count = max(16, int(math.ceil(oversample * mesh.area / spacing**2)))
    points, normals = sample_surface(mesh, count, seed=seed)
    keep = voxel_downsample_indices(points, spacing)
    return points[keep], normals[keep]


def voxel_downsample_indices(points: np.ndarray, voxel: float) -> np.ndarray:
    """Indices (sorted) of one representative point per occupied voxel of edge ``voxel``."""
    scaled = points / voxel
    cells = np.floor(scaled).astype(np.int64)
    offset = np.linalg.norm(scaled - cells - 0.5, axis=1)
    order = np.lexsort((offset, cells[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)
    return np.sort(order[first])


__all__ = [
    "closest_point_on_triangles",
    "point_mesh_distance_torch",
    "point_mesh_distance",
    "winding_number_torch",
    "winding_inside",
    "winding_inside_path",
    "points_inside_mesh",
    "solid_union",
    "watertight_bodies",
    "sample_surface",
    "sample_surface_spacing",
    "voxel_downsample_indices",
    "SUBDIVIDE_FACE_BUDGET",
    "surface_cover_batches",
    "surface_cover_set",
    "surface_cover_points",
    "uniform_subdivision_faces",
]
