"""The real object as a union of convex parts, for the frax solver's collision terms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from extreme_motion_retargeting.tasks.dexterous.model import farthest_normals
from extreme_motion_retargeting.tasks.dexterous.pseudo_object import field_human_depth

PLUG_TOL_M, PLUG_OVERLAP_M, PLUG_MIN_VOXELS = 3e-3, 6e-3, 64
_REDUCED_MEMO = _PLUG_PARTS_MEMO = _LOAD_PARTS_MEMO = None


def _merged_equations(hull: ConvexHull, tol: float = 1e-9) -> np.ndarray:
    eq = np.asarray(hull.equations, np.float64)
    n, keep, order = len(eq), np.ones(len(eq), bool), np.argsort(eq[:, 0], kind="stable")
    x0, pairs = eq[order, 0], []
    for k in range(1, n):
        near = np.flatnonzero(x0[k:] - x0[:-k] < tol)
        if not len(near):
            break
        a, b = order[near], order[near + k]
        hit = np.abs(eq[a] - eq[b]).max(1) < tol
        pairs.append(np.stack([np.minimum(a, b)[hit], np.maximum(a, b)[hit]], 1))
    if pairs and len(p := np.concatenate(pairs)):
        p = p[np.lexsort((p[:, 1], p[:, 0]))]
        starts = np.r_[0, np.flatnonzero(np.diff(p[:, 0])) + 1, len(p)]
        for s, e in zip(starts[:-1], starts[1:], strict=True):
            if keep[p[s, 0]]:
                keep[p[s:e, 1]] = False
    return eq[keep]


def reduced_part_planes(vertices: np.ndarray, max_planes: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Planes ``[h <= max_planes, 4]`` of a convex part, its hull vertices and the reduction error (m)."""
    pts = np.unique(np.asarray(vertices, np.float64), axis=0)
    hull = ConvexHull(pts)
    full, hv = _merged_equations(hull), pts[hull.vertices]
    if len(full) <= max_planes:
        return full, hv, 0.0
    inner, sel, err = hv.mean(0), farthest_normals(full[:, :3], max(8, max_planes // 2)).tolist(), np.inf
    while True:
        try:
            viol = HalfspaceIntersection(full[sel], inner).intersections @ full[:, :3].T + full[:, 3]
            err = float(max(0.0, viol.max()))
        except Exception:
            viol = None
        if len(sel) >= max_planes or err <= 1e-6:
            break
        if viol is None:
            extra = [i for i in farthest_normals(full[:, :3], len(sel) + 1).tolist() if i not in sel]
            sel.append(extra[0] if extra else int(np.setdiff1d(np.arange(len(full)), sel)[0]))
            continue
        f = int(np.unravel_index(int(np.argmax(viol)), viol.shape)[1])
        if f in sel:
            break
        sel.append(f)
    return full[sel], hv, err


def reduced_parts(
    parts: Sequence[np.ndarray], max_planes: int
) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], list[int]]:
    """:func:`reduced_part_planes` of every part with at least 4 distinct vertices: ``(planes, hull vertices, error)``
    per kept part, and the kept parts' indices.
    """
    global _REDUCED_MEMO
    import scipy
    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo

    parts = [np.asarray(v, np.float64).reshape(-1, 3) for v in parts]

    def build() -> dict[str, np.ndarray]:
        out, ids = {}, []
        for i, v in enumerate(parts):
            if len(np.unique(v, axis=0)) >= 4:
                out[f"planes_{i}"], out[f"hull_{i}"], err = reduced_part_planes(v, max_planes)
                out[f"err_{i}"] = np.float64(err)
                ids.append(i)
        return {**out, "ids": np.asarray(ids, np.int64)}

    key = array_key(
        (build, reduced_part_planes, _merged_equations, farthest_normals),
        parts,
        int(max_planes),
        np.__version__,
        scipy.__version__,
    )

    def unpack():
        d, kept = cached_arrays("part_planes", key, build), None
        kept = [int(k) for k in d["ids"]]
        return [(d[f"planes_{i}"], d[f"hull_{i}"], float(d[f"err_{i}"])) for i in kept], kept

    if (cache_dir := array_cache_dir()) is None:
        return unpack()
    _REDUCED_MEMO = Memo(limit=32) if _REDUCED_MEMO is None else _REDUCED_MEMO
    res, ids = _REDUCED_MEMO.get((str(cache_dir), key), unpack)
    return [(p.copy(), h.copy(), err) for p, h, err in res], list(ids)


class ConvexPartsObject:
    """The object as a union of convex parts (object frame) moved by per-frame poses."""

    kind = "mesh"

    def __init__(
        self, parts: Sequence[np.ndarray], poses: np.ndarray, *, max_planes: int = 32, near_hand_m: float | None = 0.02
    ) -> None:
        self.near_hand_m, self.parts = near_hand_m, [np.asarray(v, np.float64).reshape(-1, 3) for v in parts]
        poses = np.asarray(poses, np.float64)
        self.per_part = poses.ndim == 4
        if self.per_part and poses.shape[1] != len(parts):
            raise ValueError(f"per-part poses {poses.shape} for {len(parts)} parts")
        reduced, ids = reduced_parts(self.parts, max_planes)
        eqs, kept, errs = ([r[k] for r in reduced] for k in range(3))
        if not eqs:
            raise ValueError("no convex part with at least 4 distinct vertices")
        self.part_ids = [int(i) for i in ids]
        poses = poses[:, ids] if self.per_part else poses.reshape(-1, 4, 4)
        self.rotations, self.origins, self.num_parts, self.max_planes = (
            poses[..., :3, :3].copy(),
            poses[..., :3, 3].copy(),
            len(eqs),
            int(max_planes),
        )
        self.equations, self.plane_widths = (
            np.zeros((self.num_parts, self.max_planes, 4)),
            np.full((self.num_parts, self.max_planes), np.inf),
        )
        self.equations[..., 3] = -1e3
        for k, (e, v) in enumerate(zip(eqs, kept, strict=True)):
            self.equations[k, : len(e)], self.plane_widths[k, : len(e)] = e, np.max(-(v @ e[:, :3].T + e[:, 3]), axis=0)
        self.part_valid, self.planes_per_part, self.reduction_error, self.points_local = (
            np.ones(self.num_parts),
            [len(e) for e in eqs],
            errs,
            np.concatenate(kept),
        )
        self.center = 0.5 * (self.points_local.min(0) + self.points_local.max(0))
        self.radius = float(np.linalg.norm(self.points_local - self.center, axis=1).max())
        self.part_centers = np.stack([0.5 * (k.min(0) + k.max(0)) for k in kept])
        self.part_radii = np.array(
            [np.linalg.norm(k - c, axis=1).max() for k, c in zip(kept, self.part_centers, strict=True)]
        )

    @classmethod
    def from_bodies(
        cls, body_parts: Sequence[tuple[Sequence[np.ndarray], np.ndarray]], **kw: Any
    ) -> "ConvexPartsObject":
        """From ``(parts, poses)`` per rigid body (parts in the body frame, ``[T, 4, 4]`` body poses): every part moves
        with its body. A single body gives the ordinary one-pose object.
        """
        if len(body_parts) == 1:
            return cls(list(body_parts[0][0]), body_parts[0][1], **kw)
        return cls(
            [p for ps, _ in body_parts for p in ps],
            np.concatenate([np.repeat(np.asarray(P, np.float64)[:, None], len(ps), 1) for ps, P in body_parts], 1),
            **kw,
        )

    @property
    def is_empty(self) -> bool:
        """Always False: a parts object has at least one part."""
        return False

    def world_planes(self, t: int) -> np.ndarray:
        """Planes ``[P, H, 4]`` of frame ``t`` in the world frame."""
        R, o = self.rotations[t], self.origins[t]
        n = np.einsum("pij,phj->phi", R, self.equations[..., :3]) if self.per_part else self.equations[..., :3] @ R.T
        b = self.equations[..., 3] - (np.einsum("phi,pi->ph", n, o) if self.per_part else n @ o)
        return np.concatenate([n, np.where(self.equations[..., 3] <= -1e3 + 1e-9, -1e3, b)[..., None]], -1)

    def spheres(self) -> tuple[np.ndarray, np.ndarray]:
        """World bounding sphere per frame: centers ``[T, 3]`` and radii ``[T]`` (m)."""
        if not self.per_part:
            return np.einsum("tij,j->ti", self.rotations, self.center) + self.origins, np.full(
                len(self.rotations), self.radius
            )
        c, r = (
            np.einsum("tpij,pj->tpi", self.rotations, self.part_centers) + self.origins,
            self.part_radii[None, :, None],
        )
        cen = 0.5 * ((c - r).min(1) + (c + r).max(1))
        return cen, (np.linalg.norm(c - cen[:, None], axis=-1) + self.part_radii).max(1)

    def parts_near(self, hand: Any) -> np.ndarray:
        """``[T, P]``: parts whose planes put them within ``near_hand_m`` of a human hand vertex (a plane bound, so
        never fewer parts than the exact distance would keep). The solver only checks these parts in that frame; all
        parts when ``near_hand_m`` is None or the hand has no vertices.
        """
        T, P, H = len(self.rotations), self.num_parts, self.max_planes
        v = np.asarray(getattr(hand, "vertices", np.zeros((0, 0, 3))), np.float64)
        if self.near_hand_m is None or v.ndim != 3 or v.shape[1] == 0:
            return np.ones((T, P), bool)
        thr = float(self.near_hand_m)
        if self.per_part:
            return np.stack(
                [
                    (v[t] @ (W := self.world_planes(t).reshape(P * H, 4))[:, :3].T + W[:, 3])
                    .reshape(-1, P, H)
                    .max(-1)
                    .min(0)
                    < thr
                    for t in range(T)
                ]
            )
        vo = np.einsum("tji,tvj->tvi", self.rotations, v - self.origins[:, None])
        eq_nT, eq_b = np.ascontiguousarray(self.equations[..., :3].reshape(P * H, 3).T), self.equations[..., 3]
        sub = vo[:, ::8]
        out = ((sub.reshape(-1, 3) @ eq_nT).reshape(T, sub.shape[1], P, H) + eq_b).max(-1).min(1) < thr
        rem_t = np.flatnonzero(~out.all(1))
        if len(rem_t) and vo.shape[1] > 1:
            mask_v = np.ones(vo.shape[1], bool)
            mask_v[::8] = False
            vr = vo[rem_t][:, mask_v]
            for a in range(0, len(rem_t), 32):
                sl, vb = rem_t[a : a + 32], vr[a : a + 32]
                if len(undec := np.flatnonzero(~out[sl].all(0))):
                    n_sub = np.ascontiguousarray(self.equations[undec, :, :3].reshape(-1, 3).T)
                    out[sl[:, None], undec] |= (
                        (vb.reshape(-1, 3) @ n_sub).reshape(len(sl), vb.shape[1], len(undec), H) + eq_b[undec]
                    ).max(-1).min(1) < thr
        return out

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth (m, >= 0) of world points in the union of the parts at frame ``t``."""
        eq = torch.as_tensor(self.world_planes(t), dtype=points_world.dtype, device=points_world.device)
        return (
            -(torch.einsum("nj,phj->nph", points_world, eq[..., :3]) + eq[..., 3]).max(-1).values.min(-1).values
        ).clamp(min=0.0)

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        """Penetration function of frame ``t`` (points -> depth)."""
        return lambda pts: self.penetration(pts, t)

    def human_penetration(self, hand: Any) -> np.ndarray:
        """Deepest human-mesh vertex inside the parts, ``[T]`` (m)."""
        return field_human_depth(self, hand)

    def info(self) -> dict[str, Any]:
        """Summary for logs: number of parts, planes per part and the largest reduction error (mm)."""
        return {
            "parts": self.num_parts,
            "planes_per_part_max": int(max(self.planes_per_part)),
            "reduction_error_mm_max": 1000.0 * float(max(self.reduction_error)),
        }


def _cavity_plug_parts_uncached(
    solid: Any, min_depth_m: float = 0.0, *, max_planes: int = 32, max_parts: int = 8, step: int = 2
) -> tuple[list[np.ndarray], dict[str, Any]]:
    from scipy import ndimage

    depth, pitch, origin = (
        np.asarray(solid.depth_grid())[::step, ::step, ::step],
        float(solid.pitch) * step,
        np.asarray(solid.origin, np.float64),
    )
    core, report = (
        depth > min_depth_m + PLUG_TOL_M,
        {"min_depth_mm": 1e3 * float(min_depth_m), "parts": 0, "covered": 0.0, "dropped_pieces": 0},
    )
    if not core.any():
        return [], report
    labels, n = ndimage.label(core)
    queue, shape, pad, parts, covered = (
        sorted((np.argwhere(labels == k + 1) for k in range(n)), key=len, reverse=True),
        np.asarray(depth.shape),
        int(np.ceil(0.006 / pitch)),
        [],
        np.zeros(core.shape, bool),
    )
    while queue:
        if len(idx := queue.pop(0)) < PLUG_MIN_VOXELS:
            report["dropped_pieces"] += 1
            continue
        pts = origin + pitch * idx
        try:
            planes, hv, _ = reduced_part_planes(pts[ConvexHull(pts).vertices], max_planes)
        except QhullError:
            report["dropped_pieces"] += 1
            continue
        box = np.stack(
            np.meshgrid(
                *[np.arange(lo, hi) for lo, hi in zip(idx.min(0) - pad, idx.max(0) + pad + 1, strict=True)],
                indexing="ij",
            ),
            -1,
        ).reshape(-1, 3)
        box = box[np.all((origin + pitch * box) @ planes[:, :3].T + planes[:, 3] <= 0.0, axis=1)]
        if (
            bool(np.all((box >= 0) & (box < shape)))
            and float(depth[box[:, 0], box[:, 1], box[:, 2]].min(initial=np.inf)) > 0.0
        ):
            parts.append(hv)
            covered[idx[:, 0], idx[:, 1], idx[:, 2]] = True
            continue
        c = idx - idx.mean(0)
        proj = c @ np.linalg.eigh(c.T @ c)[1][:, -1]
        if len(parts) + len(queue) + 2 > max_parts or not (proj > (cut := np.median(proj))).any() or (proj > cut).all():
            report["dropped_pieces"] += 1
            continue
        lap = PLUG_OVERLAP_M / pitch if proj.max() - proj.min() > 6.0 * PLUG_OVERLAP_M / pitch else 0.0
        queue += [idx[proj > cut - lap], idx[proj <= cut + lap]]
    report.update(parts=len(parts), covered=float(covered.sum() / core.sum()))
    return parts, report


def cavity_plug_parts(
    solid: Any, min_depth_m: float = 0.0, *, max_planes: int = 32, max_parts: int = 8, step: int = 2
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Convex parts that fill the inside of an open, thin-walled object (object frame, meters)."""
    global _PLUG_PARTS_MEMO
    import scipy
    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo

    if (cache_dir := array_cache_dir()) is None or not isinstance(getattr(solid, "filled", None), np.ndarray):
        return _cavity_plug_parts_uncached(solid, min_depth_m, max_planes=max_planes, max_parts=max_parts, step=step)
    _PLUG_PARTS_MEMO = Memo(limit=16) if _PLUG_PARTS_MEMO is None else _PLUG_PARTS_MEMO
    key = array_key(
        (_cavity_plug_parts_uncached, reduced_part_planes, _merged_equations, farthest_normals),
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

    def load_or_build():
        def arrays():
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
        return [np.asarray(a[f"part_{i}"], np.float64) for i in range(n_p)], {
            "min_depth_mm": 1e3 * float(min_depth_m),
            "parts": n_p,
            "covered": float(a["covered"]),
            "dropped_pieces": int(a["dropped_pieces"]),
        }

    ps, rep = _PLUG_PARTS_MEMO.get((str(cache_dir), key), load_or_build)
    return [p.copy() for p in ps], dict(rep)


def points_in_object_frame(points_world: np.ndarray, object_poses: np.ndarray) -> np.ndarray:
    """World points ``[T, N, 3]`` in the object's frame (``object_poses [T, 4, 4]`` object to world)."""
    P = np.asarray(object_poses, np.float64)
    return np.einsum("tji,tnj->tni", P[:, :3, :3], np.asarray(points_world, np.float64) - P[:, None, :3, 3])


def plug_signed_distance(solid: Any, min_depth_m: float, points: np.ndarray) -> np.ndarray:
    """Signed distance (m, negative inside) of object-frame ``points [N, 3]`` to the region of a voxel solid deeper than
    ``min_depth_m`` (voxel accuracy; a large positive value when the region is empty). With 0 its negative is the
    solid's own depth (``FilledSolid.depth``), the depth the benchmark's Eq. 18 scores.
    """
    from scipy import ndimage

    dg, pts, md = (
        np.asarray(solid.depth_grid(), np.float32),
        np.asarray(points, np.float64).reshape(-1, 3),
        float(min_depth_m),
    )
    memo = getattr(solid, "__dict__", {}).setdefault("_plug_sd_memo", {})
    if (cached := memo.get(md)) is None:
        region, pitch = dg > md, float(solid.pitch)
        if not region.any():
            cached = memo[md] = False
        else:
            reg2 = region[::2, ::2, ::2]
            out_edt, stride = (
                ((ndimage.distance_transform_edt(~reg2) * (2.0 * pitch)).astype(np.float32), 2.0)
                if reg2.any()
                else ((ndimage.distance_transform_edt(~region) * pitch).astype(np.float32), 1.0)
            )
            cached = memo[md] = (-np.maximum(dg - np.float32(md), np.float32(0.0)), out_edt, stride)
    if cached is False:
        return np.full(len(pts), 1.0)
    in_sd, out_edt, stride = cached
    pitch = float(solid.pitch)
    idx = (pts - np.asarray(solid.origin, np.float64)) / pitch
    beyond = np.linalg.norm(idx - np.clip(idx, 0.0, np.asarray(dg.shape, np.float64) - 1.0), axis=1) * pitch
    val = ndimage.map_coordinates(in_sd, idx.T, order=1, mode="nearest").astype(np.float64)
    if (ext := val >= -1e-7).any():
        val[ext] = np.where(
            val[ext] < 0.0,
            val[ext],
            ndimage.map_coordinates(out_edt, (idx[ext] / stride).T, order=1, mode="nearest").astype(np.float64),
        )
    return val + beyond


def load_object_parts(directory: Any, name: str) -> list[np.ndarray]:
    """Convex parts of object ``name`` from ``directory/<name>/``: the meshes listed in its ``collision.json``
    (``{"geoms": [{"file": ...}, ...]}``, paths relative to that folder, the layout TopoRetarget's importer writes),
    else its single ``mesh.stl`` / ``mesh.obj`` (a convex object).
    """
    global _LOAD_PARTS_MEMO
    import trimesh
    from extreme_motion_retargeting.prep import Memo

    folder = Path(directory) / name
    sidecar = folder / "collision.json"
    files = (
        [folder / g["file"] for g in json.loads(sidecar.read_text(encoding="utf-8"))["geoms"]]
        if sidecar.is_file()
        else [f for f in (folder / "mesh.stl", folder / "mesh.obj") if f.is_file()][:1]
    )
    if not files:
        raise FileNotFoundError(f"no convex parts for object {name!r} under {folder.name}")
    if _LOAD_PARTS_MEMO is None:
        _LOAD_PARTS_MEMO = Memo(limit=64)
    key = (
        str(folder.resolve()),
        tuple((str(f), st.st_mtime_ns, st.st_size) for f, st in ((f, f.stat()) for f in files)),
    )
    return [
        v.copy()
        for v in _LOAD_PARTS_MEMO.get(key, lambda: [np.asarray(trimesh.load(f, force="mesh").vertices) for f in files])
    ]


def mirror_convex_parts_object(obj: ConvexPartsObject, poses: np.ndarray) -> ConvexPartsObject:
    """Mirror ``obj`` across the world YZ plane (``MIRROR_X``) onto ``poses`` without rebuilding hulls."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    out = ConvexPartsObject.__new__(ConvexPartsObject)
    out.near_hand_m, out.parts = obj.near_hand_m, [p @ MIRROR_X for p in obj.parts]
    poses_arr = np.asarray(poses, np.float64)
    out.per_part = poses_arr.ndim == 4
    if out.per_part and poses_arr.shape[1] != len(obj.parts):
        raise ValueError(f"per-part poses {poses_arr.shape} for {len(obj.parts)} parts")
    poses_arr = poses_arr[:, obj.part_ids] if out.per_part else poses_arr.reshape(-1, 4, 4)
    out.part_ids, out.rotations, out.origins = (
        list(obj.part_ids),
        poses_arr[..., :3, :3].copy(),
        poses_arr[..., :3, 3].copy(),
    )
    out.num_parts, out.max_planes = obj.num_parts, obj.max_planes
    eq = obj.equations.copy()
    eq[..., 0] = np.where(eq[..., 3] > -1e3 + 1e-9, -eq[..., 0], 0.0)
    out.equations, out.part_valid, out.plane_widths = eq, obj.part_valid.copy(), obj.plane_widths.copy()
    out.planes_per_part, out.reduction_error = list(obj.planes_per_part), list(obj.reduction_error)
    out.points_local, out.center, out.radius = obj.points_local @ MIRROR_X, obj.center @ MIRROR_X, obj.radius
    out.part_centers, out.part_radii = obj.part_centers @ MIRROR_X, obj.part_radii.copy()
    if hasattr(obj, "body_parts_local"):
        out.body_parts_local = [[p @ MIRROR_X for p in ps] for ps in obj.body_parts_local]
    return out


__all__ = [
    "ConvexPartsObject",
    "cavity_plug_parts",
    "load_object_parts",
    "mirror_convex_parts_object",
    "plug_signed_distance",
    "points_in_object_frame",
    "reduced_part_planes",
]
