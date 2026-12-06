"""The real object as a union of convex parts, for the frax solver's collision terms.

The pseudo-object (:mod:`extreme_motion_retargeting.tasks.dexterous.pseudo_object`) is a convex
hull built from the contact anchors, so it never extends beyond them and the robot's fingers
can sink into the object next to an anchor. When the object mesh is known, a convex
decomposition of it (for example CoACD parts) gives the solver the object itself: the depth of
a point is its depth in the deepest part, ``max_k max(0, -max_h (n_kh . x + b_kh))``.

Each part's hull is reduced to at most ``max_planes`` of its own facet planes, whose
intersection contains the part (depths are never under-estimated); how far that intersection
reaches outside the part is reported in :meth:`info`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy.spatial import ConvexHull

from extreme_motion_retargeting.tasks.dexterous.pseudo_object import field_human_depth


def _merged_equations(hull: ConvexHull, tol: float = 1e-9) -> np.ndarray:
    """Unique facet planes ``[h, 4]`` (unit normal, offset) of a hull (coplanar triangles merged)."""
    eq = np.asarray(hull.equations, np.float64)
    n = len(eq)
    keep = np.ones(n, bool)
    # Facet i drops every later facet within tol of it, in index order, if i itself is kept. Only
    # facets whose first coefficients differ by less than tol can match, and those are neighbours
    # within a short run once sorted by that coefficient, so the pairs come from offsets 1, 2, ...
    # of the sorted order (up to the longest run) instead of all n^2 comparisons.
    order = np.argsort(eq[:, 0], kind="stable")
    x0 = eq[order, 0]
    pairs = []
    for k in range(1, n):
        near = np.flatnonzero(x0[k:] - x0[:-k] < tol)
        if len(near) == 0:
            break
        a, b = order[near], order[near + k]
        hit = np.abs(eq[a] - eq[b]).max(1) < tol
        pairs.append(np.stack([np.minimum(a, b)[hit], np.maximum(a, b)[hit]], 1))
    pairs = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    if len(pairs):
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
        starts = np.r_[0, np.flatnonzero(np.diff(pairs[:, 0])) + 1, len(pairs)]
        for s, e in zip(starts[:-1], starts[1:], strict=True):  # earlier facets first, as the greedy pass
            if keep[pairs[s, 0]]:
                keep[pairs[s:e, 1]] = False
    return eq[keep]


def _farthest_normals(normals: np.ndarray, k: int) -> list[int]:
    idx = [0]
    d = np.full(len(normals), np.inf)
    for _ in range(min(k, len(normals)) - 1):
        d = np.minimum(d, np.linalg.norm(normals - normals[idx[-1]], axis=-1))
        idx.append(int(d.argmax()))
    return idx


def reduced_part_planes(vertices: np.ndarray, max_planes: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Planes ``[h <= max_planes, 4]`` of a convex part, its hull vertices and the reduction error (m).

    A subset of the hull's own facet planes, so their intersection contains the part (an outer
    approximation: depths are never under-estimated). Start from facets with spread-out
    normals, then add, one at a time, the facet most violated by a corner of the current
    intersection. The error is how far that intersection reaches outside the hull.
    """
    from scipy.spatial import HalfspaceIntersection

    pts = np.unique(np.asarray(vertices, np.float64), axis=0)
    hull = ConvexHull(pts)
    full = _merged_equations(hull)
    hv = pts[hull.vertices]
    if len(full) <= max_planes:
        return full, hv, 0.0
    inner = hv.mean(0)
    sel = _farthest_normals(full[:, :3], max(8, max_planes // 2))
    err = np.inf
    while True:
        try:
            corners = HalfspaceIntersection(full[sel], inner).intersections
            viol = corners @ full[:, :3].T + full[:, 3]  # [V, F] > 0: corner outside that facet
            err = float(max(0.0, viol.max()))
        except Exception:  # unbounded or degenerate intersection: add the next spread-out facet
            viol = None
        if len(sel) >= max_planes or err <= 1e-6:
            break
        if viol is None:
            extra = [i for i in _farthest_normals(full[:, :3], len(sel) + 1) if i not in sel]
            sel.append(extra[0] if extra else int(np.setdiff1d(np.arange(len(full)), sel)[0]))
            continue
        v, f = np.unravel_index(int(np.argmax(viol)), viol.shape)
        if f in sel:
            break
        sel.append(int(f))
    return full[sel], hv, err


_REDUCED_MEMO = None


def reduced_parts(parts: Sequence[np.ndarray], max_planes: int) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[int]]:
    """:func:`reduced_part_planes` of every part with at least 4 distinct vertices: ``(planes, hull
    vertices, error)`` per kept part, and the kept parts' indices.

    Kept in the disk cache of derived tables (:mod:`extreme_motion_retargeting.array_cache`, one file per
    object, keyed by the parts' vertices, ``max_planes`` and this code): the reduction depends on the
    object only, takes 0.1-9 s (an object given as one hull with thousands of facets) and is asked for
    by both hands of every clip of the object. A stored result is the computed one, bit for bit."""
    global _REDUCED_MEMO
    import scipy

    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo

    parts = [np.asarray(v, np.float64).reshape(-1, 3) for v in parts]

    def build() -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        ids = []
        for i, v in enumerate(parts):
            if len(np.unique(v, axis=0)) < 4:
                continue
            out[f"planes_{i}"], out[f"hull_{i}"], err = reduced_part_planes(v, max_planes)
            out[f"err_{i}"] = np.float64(err)
            ids.append(i)
        out["ids"] = np.asarray(ids, np.int64)
        return out

    code = (build, reduced_part_planes, _merged_equations, _farthest_normals)
    key = array_key(code, parts, int(max_planes), np.__version__, scipy.__version__)
    cache_dir = array_cache_dir()
    if cache_dir is not None:
        if _REDUCED_MEMO is None:
            _REDUCED_MEMO = Memo(limit=32)

        def load_cached() -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[int]]:
            data = cached_arrays("part_planes", key, build)
            kept_ids = [int(i) for i in data["ids"]]
            return [(data[f"planes_{i}"], data[f"hull_{i}"], float(data[f"err_{i}"])) for i in kept_ids], kept_ids

        res, ids = _REDUCED_MEMO.get((str(cache_dir), key), load_cached)
        return [(p.copy(), h.copy(), err) for p, h, err in res], list(ids)
    data = cached_arrays("part_planes", key, build)
    ids = [int(i) for i in data["ids"]]
    return [(data[f"planes_{i}"], data[f"hull_{i}"], float(data[f"err_{i}"])) for i in ids], ids


class ConvexPartsObject:
    """The object as a union of convex parts (object frame) moved by per-frame poses.

    Args:
        parts: vertices ``[Ni, 3]`` of every convex part, in the object frame (meters).
        poses: ``[T, 4, 4]`` object-to-world pose per frame, or ``[T, len(parts), 4, 4]``, one pose
            per part and frame (an articulated object: each part in the frame of its rigid body,
            :mod:`extreme_motion_retargeting.datasets.bodies`).
        max_planes: planes kept per part (see the module docstring).
        near_hand_m: the solver checks, per frame, only the parts within this distance of the
            human hand (:meth:`parts_near`; the robot hand follows it); None checks every part.

    Attributes used by the frax solver: ``equations`` (``[P, H, 4]``, padded with planes that
    never bind), ``part_valid`` (``[P]``), ``rotations`` / ``origins`` (object to world, ``[T, ...]``
    or ``[T, P, ...]`` per part), :meth:`world_planes`, :meth:`spheres` and ``kind = "mesh"`` (so
    the collision weight is ``SolverConfig.w_obj_mesh``).
    """

    kind = "mesh"

    def __init__(self, parts: Sequence[np.ndarray], poses: np.ndarray, *, max_planes: int = 32,
                 near_hand_m: float | None = 0.02) -> None:
        self.near_hand_m = near_hand_m
        self.parts = [np.asarray(v, np.float64).reshape(-1, 3) for v in parts]  # as given (e.g. to add parts)
        poses = np.asarray(poses, np.float64)
        self.per_part = poses.ndim == 4
        if self.per_part and poses.shape[1] != len(parts):
            raise ValueError(f"per-part poses {poses.shape} for {len(parts)} parts")
        poses = poses if self.per_part else poses.reshape(-1, 4, 4)
        reduced, ids = reduced_parts(self.parts, max_planes)  # per part with >= 4 distinct vertices
        eqs, kept, errs = ([r[k] for r in reduced] for k in range(3))
        self.part_ids = [int(i) for i in ids]  # index in ``parts`` of each kept part
        if self.per_part:
            poses = poses[:, ids]
        self.rotations, self.origins = poses[..., :3, :3].copy(), poses[..., :3, 3].copy()
        if not eqs:
            raise ValueError("no convex part with at least 4 distinct vertices")
        self.num_parts = len(eqs)
        self.max_planes = int(max_planes)
        self.equations = np.zeros((self.num_parts, self.max_planes, 4))
        self.equations[..., 3] = -1e3  # padding planes: never the largest value of their part
        for k, e in enumerate(eqs):
            self.equations[k, : len(e)] = e
        self.part_valid = np.ones(self.num_parts)
        self.planes_per_part = [len(e) for e in eqs]
        self.reduction_error = errs
        # width of each part along each plane's normal: its farthest hull point behind the plane
        # (m; inf for the padding planes)
        self.plane_widths = np.full((self.num_parts, self.max_planes), np.inf)
        for k, (e, v) in enumerate(zip(eqs, kept, strict=True)):
            self.plane_widths[k, : len(e)] = np.max(-(v @ e[:, :3].T + e[:, 3]), axis=0)
        self.points_local = np.concatenate(kept)
        lo, hi = self.points_local.min(0), self.points_local.max(0)
        self.center = 0.5 * (lo + hi)
        self.radius = float(np.linalg.norm(self.points_local - self.center, axis=1).max())
        # per-part bounding spheres (part frame), for the per-frame sphere of a per-part object
        self.part_centers = np.stack([0.5 * (k.min(0) + k.max(0)) for k in kept])
        self.part_radii = np.array(
            [np.linalg.norm(k - c, axis=1).max() for k, c in zip(kept, self.part_centers, strict=True)]
        )

    @classmethod
    def from_bodies(cls, body_parts: Sequence[tuple[Sequence[np.ndarray], np.ndarray]],
                    **kw: Any) -> "ConvexPartsObject":
        """From ``(parts, poses)`` per rigid body (parts in the body frame, ``[T, 4, 4]`` body poses):
        every part moves with its body. A single body gives the ordinary one-pose object."""
        if len(body_parts) == 1:
            return cls(list(body_parts[0][0]), body_parts[0][1], **kw)
        parts = [p for ps, _ in body_parts for p in ps]
        poses = np.concatenate([np.repeat(np.asarray(P, np.float64)[:, None], len(ps), 1) for ps, P in body_parts], 1)
        return cls(parts, poses, **kw)

    @property
    def is_empty(self) -> bool:
        return False

    def world_planes(self, t: int) -> np.ndarray:
        """Planes ``[P, H, 4]`` of frame ``t`` in the world frame."""
        R, o = self.rotations[t], self.origins[t]
        if self.per_part:
            n = np.einsum("pij,phj->phi", R, self.equations[..., :3])
            b = self.equations[..., 3] - np.einsum("phi,pi->ph", n, o)
        else:
            n = self.equations[..., :3] @ R.T
            b = self.equations[..., 3] - n @ o
        b = np.where(self.equations[..., 3] <= -1e3 + 1e-9, -1e3, b)  # keep the padding inert
        return np.concatenate([n, b[..., None]], -1)

    def spheres(self) -> tuple[np.ndarray, np.ndarray]:
        """World bounding sphere per frame: centers ``[T, 3]`` and radii ``[T]`` (m)."""
        if not self.per_part:
            return (np.einsum("tij,j->ti", self.rotations, self.center) + self.origins,
                    np.full(len(self.rotations), self.radius))
        c = np.einsum("tpij,pj->tpi", self.rotations, self.part_centers) + self.origins  # [T, P, 3]
        r = self.part_radii[None, :, None]
        cen = 0.5 * ((c - r).min(1) + (c + r).max(1))
        return cen, (np.linalg.norm(c - cen[:, None], axis=-1) + self.part_radii).max(1)

    def parts_near(self, hand: Any) -> np.ndarray:
        """``[T, P]``: parts whose planes put them within ``near_hand_m`` of a human hand vertex
        (a plane bound, so never fewer parts than the exact distance would keep). The solver
        only checks these parts in that frame; all parts when ``near_hand_m`` is None or the
        hand has no vertices."""
        T = len(self.rotations)
        v = np.asarray(getattr(hand, "vertices", np.zeros((0, 0, 3))), np.float64)
        if self.near_hand_m is None or v.ndim != 3 or v.shape[1] == 0:
            return np.ones((T, self.num_parts), bool)
        out = np.zeros((T, self.num_parts), bool)
        P, H = self.equations.shape[:2]
        for t in range(T):
            W = self.world_planes(t).reshape(P * H, 4)
            val = v[t] @ W[:, :3].T  # [V, P * H]: one matrix product (an einsum here took most of the clip setup)
            val += W[:, 3]
            out[t] = val.reshape(-1, P, H).max(-1).min(0) < self.near_hand_m
        return out

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth (m, >= 0) of world points in the union of the parts at frame ``t``."""
        eq = torch.as_tensor(self.world_planes(t), dtype=points_world.dtype, device=points_world.device)
        val = torch.einsum("nj,phj->nph", points_world, eq[..., :3]) + eq[..., 3]
        s = val.max(-1).values.min(-1).values
        return (-s).clamp(min=0.0)

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda pts: self.penetration(pts, t)

    def human_penetration(self, hand: Any) -> np.ndarray:
        """Deepest human-mesh vertex inside the parts, ``[T]`` (m)."""
        return field_human_depth(self, hand)

    def info(self) -> dict[str, Any]:
        return {"parts": self.num_parts, "planes_per_part_max": int(max(self.planes_per_part)),
                "reduction_error_mm_max": 1000.0 * float(max(self.reduction_error))}


PLUG_TOL_M = 3e-3  # the plug's core starts this far below the solid's surface (plus min_depth_m)
PLUG_OVERLAP_M = 6e-3  # the two halves of a cut piece share a slab of twice this width
PLUG_MIN_VOXELS = 64  # pieces smaller than this (0.5 cm^3 at 2 mm) are dropped


_PLUG_PARTS_MEMO = None


def _cavity_plug_parts_uncached(solid: Any, min_depth_m: float = 0.0, *, max_planes: int = 32, max_parts: int = 8,
                                step: int = 2) -> tuple[list[np.ndarray], dict[str, Any]]:
    from scipy import ndimage
    from scipy.spatial import QhullError

    depth = np.asarray(solid.depth_grid())[::step, ::step, ::step]
    pitch = float(solid.pitch) * step
    origin = np.asarray(solid.origin, np.float64)
    core = depth > min_depth_m + PLUG_TOL_M
    report = {"min_depth_mm": 1e3 * float(min_depth_m), "parts": 0, "covered": 0.0, "dropped_pieces": 0}
    if not core.any():
        return [], report
    labels, n = ndimage.label(core)
    queue = sorted((np.argwhere(labels == k + 1) for k in range(n)), key=len, reverse=True)
    shape = np.asarray(depth.shape)
    pad = int(np.ceil(0.006 / pitch))
    parts: list[np.ndarray] = []
    covered = np.zeros(core.shape, bool)
    while queue:
        idx = queue.pop(0)
        if len(idx) < PLUG_MIN_VOXELS:
            report["dropped_pieces"] += 1
            continue
        pts = origin + pitch * idx
        try:
            hv = pts[ConvexHull(pts).vertices]
            planes, hv, _ = reduced_part_planes(hv, max_planes)
        except QhullError:
            report["dropped_pieces"] += 1
            continue
        lo, hi = idx.min(0) - pad, idx.max(0) + pad + 1
        axes = [np.arange(lo[i], hi[i]) for i in range(3)]
        box = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        box = box[np.all((origin + pitch * box) @ planes[:, :3].T + planes[:, 3] <= 0.0, axis=1)]
        within = np.all((box >= 0) & (box < shape), axis=1)
        if bool(within.all()) and float(depth[box[:, 0], box[:, 1], box[:, 2]].min(initial=np.inf)) > 0.0:
            parts.append(hv)
            covered[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            continue
        if len(parts) + len(queue) + 2 > max_parts:
            report["dropped_pieces"] += 1
            continue
        c = idx - idx.mean(0)
        proj = c @ np.linalg.eigh(c.T @ c)[1][:, -1]
        cut = np.median(proj)
        if not (proj > cut).any() or (proj > cut).all():
            report["dropped_pieces"] += 1
            continue
        lap = PLUG_OVERLAP_M / pitch if proj.max() - proj.min() > 6.0 * PLUG_OVERLAP_M / pitch else 0.0
        queue += [idx[proj > cut - lap], idx[proj <= cut + lap]]
    report.update(parts=len(parts), covered=float(covered.sum() / core.sum()))
    return parts, report


def cavity_plug_parts(solid: Any, min_depth_m: float = 0.0, *, max_planes: int = 32, max_parts: int = 8,
                      step: int = 2) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Convex parts that fill the inside of an open, thin-walled object (object frame, meters).

    Returns the parts' hull vertices and a report (parts, share of the core covered). Pocket-free
    solids (``kind == "cavity_fill"``) are cached in memory and :mod:`extreme_motion_retargeting.array_cache`.
    """
    global _PLUG_PARTS_MEMO
    import scipy

    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo

    cache_dir = array_cache_dir()
    if cache_dir is None or not isinstance(getattr(solid, "filled", None), np.ndarray):
        return _cavity_plug_parts_uncached(solid, min_depth_m, max_planes=max_planes, max_parts=max_parts, step=step)
    if _PLUG_PARTS_MEMO is None:
        _PLUG_PARTS_MEMO = Memo(limit=16)
    code = (_cavity_plug_parts_uncached, reduced_part_planes, _merged_equations, _farthest_normals)
    key = array_key(
        code,
        np.asarray(solid.origin, np.float64),
        float(solid.pitch),
        np.asarray(solid.filled.shape, np.int64),
        np.packbits(solid.filled.reshape(-1)),
        float(min_depth_m),
        int(max_planes),
        int(max_parts),
        int(step),
        PLUG_TOL_M,
        PLUG_OVERLAP_M,
        PLUG_MIN_VOXELS,
        np.__version__,
        scipy.__version__,
    )

    def load_or_build() -> tuple[list[np.ndarray], dict[str, Any]]:
        def arrays() -> dict[str, np.ndarray]:
            ps, rep = _cavity_plug_parts_uncached(
                solid, min_depth_m, max_planes=max_planes, max_parts=max_parts, step=step
            )
            return {
                "n_parts": np.int64(len(ps)),
                "covered": np.float64(rep["covered"]),
                "dropped_pieces": np.int64(rep["dropped_pieces"]),
                **{f"part_{i}": np.asarray(p, np.float64) for i, p in enumerate(ps)},
            }

        a = cached_arrays("cavity_plug", key, arrays)
        n_p = int(a["n_parts"])
        ps = [np.asarray(a[f"part_{i}"], np.float64) for i in range(n_p)]
        rep = {
            "min_depth_mm": 1e3 * float(min_depth_m),
            "parts": n_p,
            "covered": float(a["covered"]),
            "dropped_pieces": int(a["dropped_pieces"]),
        }
        return ps, rep

    ps, rep = _PLUG_PARTS_MEMO.get((str(cache_dir), key), load_or_build)
    return [p.copy() for p in ps], dict(rep)


def points_in_object_frame(points_world: np.ndarray, object_poses: np.ndarray) -> np.ndarray:
    """World points ``[T, N, 3]`` in the object's frame (``object_poses [T, 4, 4]`` object to world)."""
    P = np.asarray(object_poses, np.float64)
    return np.einsum("tji,tnj->tni", P[:, :3, :3], np.asarray(points_world, np.float64) - P[:, None, :3, 3])


def plug_signed_distance(solid: Any, min_depth_m: float, points: np.ndarray) -> np.ndarray:
    """Signed distance (m, negative inside) of object-frame ``points [N, 3]`` to the region of a voxel
    solid deeper than ``min_depth_m`` (voxel accuracy; a large positive value when the region is
    empty). With 0 its negative is the solid's own depth (``FilledSolid.depth``), the depth the
    benchmark's Eq. 18 scores."""
    from scipy import ndimage

    region = np.asarray(solid.depth_grid()) > min_depth_m
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if not region.any():
        return np.full(len(pts), 1.0)
    sd = (ndimage.distance_transform_edt(~region) - ndimage.distance_transform_edt(region)) * float(solid.pitch)
    idx = (pts - np.asarray(solid.origin)) / float(solid.pitch)
    hi = np.asarray(region.shape) - 1.0
    beyond = np.linalg.norm(idx - np.clip(idx, 0.0, hi), axis=1) * float(solid.pitch)  # outside the voxel box
    return ndimage.map_coordinates(sd.astype(np.float32), idx.T, order=1, mode="nearest").astype(np.float64) + beyond


_LOAD_PARTS_MEMO = None


def load_object_parts(directory: Any, name: str) -> list[np.ndarray]:
    """Convex parts of object ``name`` from ``directory/<name>/``: the meshes listed in its
    ``collision.json`` (``{"geoms": [{"file": ...}, ...]}``, paths relative to that folder, the
    layout TopoRetarget's importer writes), else its single ``mesh.stl`` / ``mesh.obj`` (a
    convex object)."""
    global _LOAD_PARTS_MEMO
    import json
    from pathlib import Path

    import trimesh

    from extreme_motion_retargeting.prep import Memo

    folder = Path(directory) / name
    sidecar = folder / "collision.json"
    if sidecar.is_file():
        files = [folder / g["file"] for g in json.loads(sidecar.read_text(encoding="utf-8"))["geoms"]]
    else:
        files = [f for f in (folder / "mesh.stl", folder / "mesh.obj") if f.is_file()][:1]
    if not files:
        raise FileNotFoundError(f"no convex parts for object {name!r} under {folder.name}")
    if _LOAD_PARTS_MEMO is None:
        _LOAD_PARTS_MEMO = Memo(limit=64)
    key = (
        str(folder.resolve()),
        tuple((str(f), st.st_mtime_ns, st.st_size) for f, st in ((f, f.stat()) for f in files)),
    )
    loaded = _LOAD_PARTS_MEMO.get(key, lambda: [np.asarray(trimesh.load(f, force="mesh").vertices) for f in files])
    return [v.copy() for v in loaded]


def mirror_convex_parts_object(obj: ConvexPartsObject, poses: np.ndarray) -> ConvexPartsObject:
    """Mirror ``obj`` across the world YZ plane (``MIRROR_X``) onto ``poses`` without rebuilding hulls."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    out = ConvexPartsObject.__new__(ConvexPartsObject)
    out.near_hand_m = obj.near_hand_m
    out.parts = [p @ MIRROR_X for p in obj.parts]
    poses_arr = np.asarray(poses, np.float64)
    out.per_part = poses_arr.ndim == 4
    if out.per_part:
        if poses_arr.shape[1] != len(obj.parts):
            raise ValueError(f"per-part poses {poses_arr.shape} for {len(obj.parts)} parts")
        poses_arr = poses_arr[:, obj.part_ids]
    else:
        poses_arr = poses_arr.reshape(-1, 4, 4)
    out.part_ids = list(obj.part_ids)
    out.rotations = poses_arr[..., :3, :3].copy()
    out.origins = poses_arr[..., :3, 3].copy()
    out.num_parts = obj.num_parts
    out.max_planes = obj.max_planes
    eq = obj.equations.copy()
    valid = eq[..., 3] > -1e3 + 1e-9
    eq[..., 0] = np.where(valid, -eq[..., 0], 0.0)
    out.equations = eq
    out.part_valid = obj.part_valid.copy()
    out.planes_per_part = list(obj.planes_per_part)
    out.reduction_error = list(obj.reduction_error)
    out.plane_widths = obj.plane_widths.copy()
    out.points_local = obj.points_local @ MIRROR_X
    out.center = obj.center @ MIRROR_X
    out.radius = obj.radius
    out.part_centers = obj.part_centers @ MIRROR_X
    out.part_radii = obj.part_radii.copy()
    if hasattr(obj, "body_parts_local"):
        out.body_parts_local = [[p @ MIRROR_X for p in ps] for ps in obj.body_parts_local]
    return out


__all__ = ["ConvexPartsObject", "cavity_plug_parts", "load_object_parts", "mirror_convex_parts_object",
           "plug_signed_distance", "points_in_object_frame", "reduced_part_planes"]
