"""Exact point-to-mesh queries, inside tests and surface sampling."""

from __future__ import annotations

import math
import os
import warnings
import weakref

import numpy as np
import torch
import trimesh

from emr._platform import default_torch_device

_MAX_PAIRS, SUBDIVIDE_FACE_BUDGET, COVER_BATCH = 1 << 22, 1_500_000, 1 << 20
_dot = lambda a, b: (a * b).sum(-1)  # noqa: E731
_safe_div = lambda num, den: num / torch.where(den.abs() > 1e-30, den, torch.full_like(den, 1e-30))  # noqa: E731
_SOLID_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, trimesh.Trimesh]] = weakref.WeakKeyDictionary()


def uniform_subdivision_faces(vertices: np.ndarray, faces: np.ndarray, max_edge: float) -> float:
    """Triangle count of ``trimesh.remesh.subdivide_to_size(..., max_edge)`` (exact, without running it)."""
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    if not len(tri):
        return 0.0
    longest = np.max([np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    return float((4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1.0)))).sum())


def _right_triangle_grid(a: np.ndarray, f: np.ndarray, c: np.ndarray, step: float) -> np.ndarray:
    n_u, n_v = (
        max(1, math.ceil(float(np.linalg.norm(c - a)) / step)),
        max(1, math.ceil(float(np.linalg.norm(c - f)) / step)),
    )
    u, v = (
        np.arange(1, n_u + 1, dtype=np.float64)[:, None, None] / n_u,
        np.arange(n_v + 1, dtype=np.float64)[None, :, None] / n_v,
    )
    return np.concatenate([a[None], (a + u * (f - a) + u * v * (c - f)).reshape(-1, 3)])


def surface_cover_points(
    vertices: np.ndarray, faces: np.ndarray, max_edge: float, max_iter: int = 10, budget: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Points on a mesh's surface such that every surface point lies within ``edge / sqrt(3)`` of one."""
    verts, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    budget = SUBDIVIDE_FACE_BUDGET if budget is None else budget
    if uniform_subdivision_faces(verts, faces, max_edge) <= budget:
        sub_v, sub_f = trimesh.remesh.subdivide_to_size(vertices, faces, max_edge=max_edge, max_iter=max_iter)
        sub_v, sub_f = np.asarray(sub_v), np.asarray(sub_f)
        tri = sub_v[sub_f]
        return (
            sub_v,
            np.unique(sub_f),
            (
                max(float(np.linalg.norm(tri[:, i] - tri[:, (i + 1) % 3], axis=1).max()) for i in range(3))
                if len(tri)
                else 0.0
            ),
        )
    points, edge = surface_cover_set(verts, faces, max_edge=max_edge, max_iter=max_iter, budget=budget)
    return points, np.arange(len(points)), edge


def surface_cover_batches(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_edge: float,
    max_iter: int = 10,
    budget: float | None = None,
    batch: int | None = None,
):
    """:func:`surface_cover_points` a batch of faces at a time: a generator of its ``(points, used, edge)`` for
    consecutive groups of faces.
    """
    verts, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    budget, batch = (SUBDIVIDE_FACE_BUDGET if budget is None else budget), (COVER_BATCH if batch is None else batch)
    if not len(faces):
        yield verts.reshape(-1, 3), np.zeros(0, dtype=np.int64), float(max_edge)
        return
    tri = verts[faces]
    lengths = np.stack([np.linalg.norm(tri[:, (i + 1) % 3] - tri[:, i], axis=1) for i in range(3)], axis=1)
    longest = lengths.max(axis=1)
    if float((4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1.0)))).sum()) <= budget:
        cum, start = np.cumsum(4.0 ** np.ceil(np.log2(np.maximum(longest / max_edge, 1.0)))), 0
        while start < len(faces):
            stop = max(start + 1, int(np.searchsorted(cum, (cum[start - 1] if start else 0.0) + batch, side="right")))
            sub_v, sub_f = trimesh.remesh.subdivide_to_size(
                verts, faces[start:stop], max_edge=max_edge, max_iter=max_iter
            )
            sub_v, sub_f = np.asarray(sub_v), np.asarray(sub_f)
            sub = sub_v[sub_f]
            yield (
                sub_v,
                np.unique(sub_f),
                max(float(np.linalg.norm(sub[:, i] - sub[:, (i + 1) % 3], axis=1).max()) for i in range(3)),
            )
            start = stop
        return
    step, base, rows = max_edge / math.sqrt(3.0), lengths.argmax(axis=1), np.arange(len(tri))
    p0, p1, p2 = tri[rows, base], tri[rows, (base + 1) % 3], tri[rows, (base + 2) % 3]
    d = p1 - p0
    dd = (d * d).sum(axis=1)
    foots = (
        p0
        + np.where(dd > 0, np.clip(((p2 - p0) * d).sum(axis=1) / np.where(dd > 0, dd, 1.0), 0.0, 1.0), 0.0)[:, None] * d
    )
    out, n = [], 0
    for a0, a1, ft, c2 in zip(p0, p1, foots, p2, strict=True):
        g0, g1 = _right_triangle_grid(a0, ft, c2, step), _right_triangle_grid(a1, ft, c2, step)
        out.extend((g0, g1))
        n += len(g0) + len(g1)
        if n >= batch:
            yield np.concatenate(out), np.arange(n), float(max_edge)
            out, n = [], 0
    if out:
        yield np.concatenate(out), np.arange(n), float(max_edge)


def surface_cover_set(
    vertices: np.ndarray, faces: np.ndarray, max_edge: float, max_iter: int = 10, budget: float | None = None
) -> tuple[np.ndarray, float]:
    """``(points[used], edge)`` of :func:`surface_cover_points` as a set of points (their order differs and points on
    edges shared across batches repeat), built from :func:`surface_cover_batches`: the memory is the points
    themselves plus one batch.
    """
    pts, edge = [], 0.0
    for sub_v, used, e in surface_cover_batches(vertices, faces, max_edge, max_iter=max_iter, budget=budget):
        pts.append(sub_v[used])
        edge = max(edge, e)
    return (np.concatenate(pts) if pts else np.zeros((0, 3))), edge


def closest_point_on_triangles(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Closest point to ``p`` on triangles ``(a, b, c)``; all inputs broadcast ``[..., 3]``."""
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = _dot(ab, ap), _dot(ac, ap), _dot(ab, bp), _dot(ac, bp), _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    out = a + ab * _safe_div(vb, denom)[..., None] + ac * _safe_div(vc, denom)[..., None]
    sel = lambda mask, val, cur: torch.where(mask[..., None], val, cur)  # noqa: E731
    out = sel(
        (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0),
        b + (c - b) * _safe_div(d4 - d3, (d4 - d3) + (d5 - d6))[..., None],
        out,
    )
    out = sel((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * _safe_div(d2, d2 - d6)[..., None], out)
    out = sel((d6 >= 0) & (d5 <= d6), c.expand_as(out), out)
    out = sel((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * _safe_div(d1, d1 - d3)[..., None], out)
    out = sel((d3 >= 0) & (d4 <= d3), b.expand_as(out), out)
    return sel((d1 <= 0) & (d2 <= 0), a.expand_as(out), out)


def point_mesh_distance_torch(
    points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact unsigned point-to-triangle-mesh distance, chunked over points."""
    tri0 = vertices[faces]
    area2 = torch.linalg.cross(tri0[:, 1] - tri0[:, 0], tri0[:, 2] - tri0[:, 0], dim=-1).norm(dim=-1)
    keep_ids = torch.nonzero(area2 > 1e-12 * ((vertices.amax(dim=0) - vertices.amin(dim=0)) ** 2).sum()).squeeze(-1)
    tri = vertices[faces[keep_ids]]
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    chunk, dists, closest, idx = max(1, _MAX_PAIRS // max(1, tri.shape[0])), [], [], []
    for start in range(0, points.shape[0], chunk):
        p = points[start : start + chunk, None, :]
        cand = closest_point_on_triangles(p, a, b, c)
        d2 = ((cand - p) ** 2).sum(-1)
        best = d2.argmin(dim=1)
        rows = torch.arange(best.shape[0], device=points.device)
        dists.append(d2[rows, best].sqrt())
        closest.append(cand[rows, best])
        idx.append(keep_ids[best])
    return (
        (torch.cat(dists), torch.cat(closest), torch.cat(idx))
        if dists
        else (points.new_zeros(0), points.new_zeros(0, 3), faces.new_zeros(0))
    )


def point_mesh_distance(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numpy wrapper of :func:`point_mesh_distance_torch` (CPU, float64)."""
    d, c, f = point_mesh_distance_torch(
        torch.as_tensor(np.asarray(points, dtype=np.float64)),
        torch.as_tensor(np.asarray(vertices, dtype=np.float64)),
        torch.as_tensor(np.asarray(faces, dtype=np.int64)),
    )
    return d.numpy(), c.numpy(), f.numpy()


def winding_number_torch(points: torch.Tensor, vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Generalized winding number ``[P]`` of points w.r.t. a triangle mesh."""
    tri, out = vertices[faces], []
    chunk = max(1, _MAX_PAIRS // max(1, tri.shape[0]))
    for start in range(0, points.shape[0], chunk):
        a, b, c = (tri[None] - points[start : start + chunk, None, None, :]).unbind(-2)
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        out.append(
            2.0
            * torch.atan2(
                _dot(a, torch.linalg.cross(b, c, dim=-1)),
                la * lb * lc + _dot(a, b) * lc + _dot(a, c) * lb + _dot(b, c) * la,
            ).sum(-1)
            / (4.0 * math.pi)
        )
    return torch.cat(out) if out else points.new_zeros(0)


def _winding_number_np(
    points: np.ndarray, vertices: np.ndarray, faces: np.ndarray, device: str | torch.device = "cpu"
) -> np.ndarray:
    return (
        winding_number_torch(
            torch.as_tensor(np.asarray(points, dtype=np.float64).reshape(-1, 3), device=device),
            torch.as_tensor(np.asarray(vertices, dtype=np.float64), device=device),
            torch.as_tensor(np.asarray(faces, dtype=np.int64), device=device),
        )
        .cpu()
        .numpy()
    )


def _large_query_device() -> str:
    return os.environ.get("EMR_GEOMETRY_DEVICE") or default_torch_device()


def _winding_path(num_points: int, num_faces: int) -> str:
    return "device" if (num_points * max(1, num_faces) >= (1 << 26) and _large_query_device() != "cpu") else "regions"


def winding_inside_path(points: np.ndarray, mesh: trimesh.Trimesh, path: str) -> np.ndarray:
    """:func:`winding_inside` of ``points`` as if they were part of a batch taking ``path``."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not len(points):
        return np.zeros(0, dtype=bool)
    from emr.geometry.certified import exact_winding_inside

    if path in ("brute", "regions", "certified"):
        return exact_winding_inside(points, mesh)
    if path == "device":
        return exact_winding_inside(points, mesh, _large_query_device())
    raise ValueError(f"unknown winding path {path!r}")


def winding_inside(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    """Boolean ``[P]``: generalized winding number of ``points`` w.r.t. ``mesh`` > 0.5."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return winding_inside_path(points, mesh, _winding_path(len(points), len(mesh.faces)))


def watertight_bodies(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh] | None:
    """Connected bodies of a watertight mesh with several shells, else ``None``."""
    return list(mesh.split(only_watertight=False)) if (mesh.is_watertight and mesh.body_count > 1) else None


def points_inside_mesh(
    points: np.ndarray, mesh: trimesh.Trimesh, bodies: list[trimesh.Trimesh] | None = None
) -> np.ndarray:
    """Boolean ``[P]``: is each point inside ``mesh``?"""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not mesh.is_watertight:
        return winding_inside(points, mesh)
    bodies = watertight_bodies(mesh) if bodies is None else bodies
    if bodies is None:
        return np.asarray(mesh.contains(points), dtype=bool)
    out = np.zeros(len(points), dtype=bool)
    for body in bodies:
        lo, hi = body.bounds
        if (box := np.all((points >= lo) & (points <= hi), axis=1) & ~out).any():
            out[np.flatnonzero(box)] = np.asarray(body.contains(points[box]), dtype=bool)
    return out


def closed_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` with every hole closed by a fan from the middle of its rim (MANO's wrist, the missing patches of scanned
    objects), so that it bounds a volume; duplicate vertices are merged first.
    """
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    rim = edges[~np.isin(edges @ (len(v), 1), edges[:, ::-1] @ (len(v), 1))]
    after: dict[int, list[int]] = {}
    for a, b in rim:
        after.setdefault(int(b), []).append(int(a))
    points, faces = [v], [f]
    while after:
        loop = [next(iter(after))]
        while not (loop[1:] and loop[-1] == loop[0]):
            follow = after.get(loop[-1])
            if not follow:
                break
            loop.append(follow.pop())
            if not follow:
                del after[loop[-2]]
        if len(loop) >= 4 and loop[-1] == loop[0]:
            hub = len(v) + len(points) - 1
            points.append(v[loop[1:]].mean(0, keepdims=True))
            faces.append(np.array([(a, b, hub) for a, b in zip(loop[:-1], loop[1:], strict=True)]))
    return trimesh.Trimesh(np.concatenate(points), np.concatenate(faces), process=False)


def solid_union(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Boundary of the solid union of a watertight multi-shell mesh; other meshes unchanged."""
    if (bodies := watertight_bodies(mesh)) is None:
        return mesh
    key, hit = mesh.identifier_hash, _SOLID_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    try:
        solid = trimesh.boolean.union(bodies, engine="manifold")
        if not isinstance(solid, trimesh.Trimesh) or not solid.is_watertight or not len(solid.faces):
            raise ValueError("boolean union did not return a watertight mesh")
    except Exception as exc:
        warnings.warn(
            f"solid union of a {len(bodies)}-shell mesh failed ({exc}); depths inside overlapping shells are lower "
            "bounds",
            RuntimeWarning,
            stacklevel=2,
        )
        solid = mesh
    _SOLID_CACHE[mesh] = (key, solid)
    return solid


def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform random surface samples: ``(points[n, 3], normals[n, 3])``."""
    pts, fi = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[fi])


def sample_surface_spacing(
    mesh: trimesh.Trimesh, spacing: float, seed: int = 0, oversample: float = 4.0
) -> tuple[np.ndarray, np.ndarray]:
    """Surface samples with roughly uniform ``spacing`` (meters): ``(points, normals)``."""
    pts, nrm = sample_surface(mesh, max(16, int(math.ceil(oversample * mesh.area / spacing**2))), seed=seed)
    keep = voxel_downsample_indices(pts, spacing)
    return pts[keep], nrm[keep]


def voxel_downsample_indices(points: np.ndarray, voxel: float) -> np.ndarray:
    """Indices (sorted) of one representative point per occupied voxel of edge ``voxel``."""
    scaled = points / voxel
    cells = np.floor(scaled).astype(np.int64)
    order = np.lexsort((np.linalg.norm(scaled - cells - 0.5, axis=1), cells[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells, first = cells[order], np.ones(len(order), dtype=bool)
    first[1:] = np.any(sorted_cells[1:] != sorted_cells[:-1], axis=1)
    return np.sort(order[first])


__all__ = [
    "closed_mesh",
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
