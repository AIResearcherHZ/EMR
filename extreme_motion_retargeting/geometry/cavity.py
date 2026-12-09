"""Cavity filling of open, thin-walled object meshes for scoring Eq. 18."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage

from extreme_motion_retargeting.geometry.mesh import surface_cover_batches

# Version of the filled solids kept on disk: an entry of another version is rebuilt. 1 = 0.1.9; 2 = 0.2.0 development
# builds, whose coarser surface sampling moved cavity depths by up to 0.4 mm; 3 = the 0.1.9 solids again (see
# CAVITY_SUBDIVIDE_BUDGET), so no version-2 entry is reused.
CAVITY_FILL_VERSION = 3
DEFAULT_PITCH = 1e-3
DEFAULT_MIN_CAVITY_RATIO = 1.0
_MARGIN_VOXELS = 2
# Subdivision budget (triangles) of the shell sampling. 0.1.9's value: dense meshes (GRAB mug, 61k faces at 0.5 mm
# edges) keep the exact uniform subdivision instead of geometry.mesh's coarser grid sampling (1.5M default), so the
# filled solids, and every cavity depth, equal 0.1.9's. The cost is a few seconds once per mesh (cached).
CAVITY_SUBDIVIDE_BUDGET = 50_000_000
_SHELL_MEMO = _WALL_MEMO = None


@dataclass(eq=False)
class FilledSolid:
    """Voxel solid of a mesh with its open cavity filled (object frame, meters)."""

    origin: np.ndarray
    pitch: float
    filled: np.ndarray
    solid_voxels: int
    cavity_voxels: int
    kind: str = "cavity_fill"
    _depth: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def cavity_ratio(self) -> float:
        return float(self.cavity_voxels) / max(1, int(self.solid_voxels))

    @property
    def bounds(self) -> np.ndarray:
        """``[2, 3]`` box of the voxel centres."""
        lo = np.asarray(self.origin, dtype=np.float64)
        return np.stack([lo, lo + self.pitch * (np.asarray(self.filled.shape) - 1)])

    def depth_grid(self) -> np.ndarray:
        """Depth below the filled surface at every voxel centre (m, >= 0)."""
        if self._depth is None:
            self._depth = np.maximum(0.0, (ndimage.distance_transform_edt(self.filled) - 1.0) * self.pitch).astype(
                np.float32
            )
        return self._depth

    def depth(self, points: np.ndarray) -> np.ndarray:
        """Depth ``[N]`` (m, >= 0) of object-frame ``points[N, 3]``; 0 outside the grid."""
        idx = (np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.asarray(self.origin)) / self.pitch
        return np.maximum(
            ndimage.map_coordinates(self.depth_grid(), idx.T, order=1, mode="constant", cval=0.0).astype(np.float64),
            0.0,
        )

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        return {
            f"{prefix}origin": np.asarray(self.origin, dtype=np.float64),
            f"{prefix}pitch": np.asarray(self.pitch),
            f"{prefix}shape": np.asarray(self.filled.shape, dtype=np.int64),
            f"{prefix}bits": np.packbits(self.filled.reshape(-1)),
            f"{prefix}counts": np.asarray([self.solid_voxels, self.cavity_voxels], dtype=np.int64),
            f"{prefix}version": np.asarray(CAVITY_FILL_VERSION),
        }

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "") -> FilledSolid:
        if int(data[f"{prefix}version"]) != CAVITY_FILL_VERSION:
            raise ValueError("stale cavity-fill cache entry")
        shape, counts = tuple(int(s) for s in data[f"{prefix}shape"]), np.asarray(data[f"{prefix}counts"])
        bits = np.unpackbits(np.asarray(data[f"{prefix}bits"]), count=int(np.prod(shape))).astype(bool).reshape(shape)
        return cls(
            np.asarray(data[f"{prefix}origin"], dtype=np.float64),
            float(data[f"{prefix}pitch"]),
            bits,
            int(counts[0]),
            int(counts[1]),
        )


def _shell_key(mesh: trimesh.Trimesh, pitch: float) -> str:
    from extreme_motion_retargeting.array_cache import array_key

    return array_key(
        _shell_solid,
        int(CAVITY_SUBDIVIDE_BUDGET),
        np.asarray(mesh.vertices, np.float64),
        np.asarray(mesh.faces, np.int64),
        float(pitch),
        _MARGIN_VOXELS,
        trimesh.__version__,
    )


def shell_solid(mesh: trimesh.Trimesh, pitch: float = DEFAULT_PITCH) -> tuple[np.ndarray, np.ndarray]:
    """Rasterized and hole-filled solid of ``mesh``: ``(origin[3], occupancy[nx, ny, nz])``."""
    if (src := getattr(mesh, "_emr_mirror_of", None)) is not None:
        return np.asarray(mesh.vertices, dtype=np.float64).min(axis=0) - _MARGIN_VOXELS * pitch, np.ascontiguousarray(
            shell_solid(src, pitch)[1][::-1, :, :]
        )
    from extreme_motion_retargeting.array_cache import array_cache_dir, cached_arrays
    from extreme_motion_retargeting.prep import Memo, fast_prep

    cache_dir = array_cache_dir()
    if cache_dir is None and not fast_prep():
        return _shell_solid(mesh, pitch)
    global _SHELL_MEMO
    _SHELL_MEMO = Memo(limit=8) if _SHELL_MEMO is None else _SHELL_MEMO
    key = _shell_key(mesh, pitch)

    def build() -> tuple[np.ndarray, np.ndarray]:
        a = cached_arrays(
            "shell_solid",
            key,
            lambda: {
                "origin": (s := _shell_solid(mesh, pitch))[0],
                "shape": np.asarray(s[1].shape, np.int64),
                "bits": np.packbits(s[1].reshape(-1)),
            },
        )
        shape = tuple(int(n) for n in a["shape"])
        return np.asarray(a["origin"], np.float64), np.unpackbits(a["bits"], count=int(np.prod(shape))).astype(
            bool
        ).reshape(shape)

    lo, occ = _SHELL_MEMO.get((None if cache_dir is None else str(cache_dir), key), build)
    return lo.copy(), occ.copy()


def _shell_wall_distance(mesh: trimesh.Trimesh, pitch: float, shell: np.ndarray) -> np.ndarray:
    import scipy

    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo, fast_prep

    cache_dir = array_cache_dir()
    if cache_dir is None and not fast_prep():
        return ndimage.distance_transform_edt(~shell)
    global _WALL_MEMO
    _WALL_MEMO = Memo(limit=8) if _WALL_MEMO is None else _WALL_MEMO
    key = array_key(_shell_wall_distance, _shell_key(mesh, pitch), scipy.__version__)

    def build() -> np.ndarray:
        dist = np.asarray(
            cached_arrays("shell_wall_dist", key, lambda: {"dist": ndimage.distance_transform_edt(~shell)})["dist"],
            np.float64,
        )
        dist.setflags(write=False)
        return dist

    return _WALL_MEMO.get((None if cache_dir is None else str(cache_dir), key), build)


def _shell_solid(mesh: trimesh.Trimesh, pitch: float = DEFAULT_PITCH) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    lo, hi = verts.min(axis=0) - _MARGIN_VOXELS * pitch, verts.max(axis=0) + _MARGIN_VOXELS * pitch
    shape = np.ceil((hi - lo) / pitch).astype(np.int64) + 1
    occ = np.zeros(tuple(shape), dtype=bool)
    for sub_v, _, _ in surface_cover_batches(verts, faces, max_edge=0.5 * pitch, budget=CAVITY_SUBDIVIDE_BUDGET):
        ijk = np.clip(np.rint((sub_v - lo) / pitch).astype(np.int64), 0, shape - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return lo, ndimage.binary_fill_holes(occ)


def cavity_voxels(solid: np.ndarray) -> np.ndarray:
    """Voxels outside ``solid`` whose axis rays hit it in at least 5 of the 6 directions."""
    hits = np.zeros(solid.shape, dtype=np.int8)
    for ax in range(3):
        hits += np.maximum.accumulate(solid, axis=ax)
        hits += np.flip(np.maximum.accumulate(np.flip(solid, axis=ax), axis=ax), axis=ax)
    return ~solid & (hits >= 5)


def cavity_fill(mesh: trimesh.Trimesh, pitch: float = DEFAULT_PITCH) -> FilledSolid:
    """:class:`FilledSolid` of ``mesh`` (see the module docstring)."""
    origin, solid = shell_solid(mesh, pitch)
    cav = cavity_voxels(solid)
    return FilledSolid(origin, float(pitch), solid | cav, int(solid.sum()), int(cav.sum()))


def hand_free_solid(
    solid: FilledSolid,
    mesh: trimesh.Trimesh,
    hand_points: np.ndarray,
    *,
    seed_m: float = 6e-3,
    radius_m: float = 10e-3,
    object_poses: np.ndarray | None = None,
) -> tuple[FilledSolid, dict[str, Any]]:
    """The filled solid minus the pocket a hand occupies inside the cavity."""
    pitch = float(solid.pitch)
    b_lo, b_hi = np.asarray(mesh.bounds[0], np.float64), np.asarray(mesh.bounds[1], np.float64)
    if (
        tuple(
            int(s)
            for s in (
                np.ceil(((b_hi + _MARGIN_VOXELS * pitch) - (b_lo - _MARGIN_VOXELS * pitch)) / pitch).astype(np.int64)
                + 1
            )
        )
        != solid.filled.shape
    ):
        raise ValueError("the filled solid was not built from this mesh at this pitch")
    report = {"hand_points_in_air": 0, "wall_distance_mm_max": 0.0, "pocket_cm3": 0.0}
    shape, origin0 = np.asarray(solid.filled.shape, dtype=np.int64), np.asarray(solid.origin, dtype=np.float64)
    box_lo, box_hi = origin0 - 0.5 * pitch - 1e-9, origin0 + (shape - 0.5) * pitch + 1e-9
    if object_poses is not None:
        hp = np.asarray(hand_points, dtype=np.float64)
        if hp.size == 0:
            return solid, report
        poses = np.asarray(object_poses, dtype=np.float64)
        poses = np.broadcast_to(poses, (len(hp), 4, 4)) if poses.ndim == 2 else poses
        R, trans = poses[:, :3, :3], poses[:, :3, 3]
        c_w, half_w = R @ (0.5 * (box_lo + box_hi)) + trans, np.abs(R) @ (0.5 * (box_hi - box_lo))
        if not (near_t := np.all((hp.max(axis=1) >= c_w - half_w) & (hp.min(axis=1) <= c_w + half_w), axis=1)).any():
            return solid, report
        pts = np.einsum("tji,tnj->tni", R[near_t], hp[near_t] - trans[near_t, None]).reshape(-1, 3)
    else:
        pts = np.asarray(hand_points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all((pts >= box_lo) & (pts <= box_hi), axis=1)]
    if not len(pts):
        return solid, report
    origin, shell = shell_solid(mesh, solid.pitch)
    if shell.shape != solid.filled.shape:
        raise ValueError("the filled solid was not built from this mesh at this pitch")
    air = solid.filled & ~shell
    idx = np.rint((pts - origin) / pitch).astype(np.int64)
    idx = idx[np.all((idx >= 0) & (idx < shape), axis=1)]
    idx = idx[air[idx[:, 0], idx[:, 1], idx[:, 2]]]
    report["hand_points_in_air"] = int(len(idx))
    if not len(idx):
        return solid, report
    wall = _shell_wall_distance(mesh, solid.pitch, shell)[idx[:, 0], idx[:, 1], idx[:, 2]] * pitch
    report["wall_distance_mm_max"] = 1e3 * float(wall.max())
    if not len(idx := idx[wall >= seed_m]):
        return solid, report
    r_vox = int(np.ceil(radius_m / pitch)) + 1
    s_lo, s_hi = np.maximum(idx.min(axis=0) - r_vox, 0), np.minimum(idx.max(axis=0) + r_vox + 1, shape)
    sub_sl = tuple(slice(int(s_lo[d]), int(s_hi[d])) for d in range(3))
    seeds_sub = np.ones(tuple(int(s_hi[d] - s_lo[d]) for d in range(3)), dtype=bool)
    sub_idx = idx - s_lo
    seeds_sub[sub_idx[:, 0], sub_idx[:, 1], sub_idx[:, 2]] = False
    pocket = np.zeros(shell.shape, dtype=bool)
    pocket[sub_sl] = air[sub_sl] & (ndimage.distance_transform_edt(seeds_sub) * pitch <= radius_m)
    report["pocket_cm3"] = float(pocket.sum()) * pitch**3 * 1e6
    return FilledSolid(
        solid.origin,
        solid.pitch,
        solid.filled & ~pocket,
        solid.solid_voxels,
        solid.cavity_voxels - int(pocket.sum()),
        kind="hand_free",
    ), report


def penetration_solid_per_frame(
    surface_world: np.ndarray, solid: FilledSolid, object_poses: np.ndarray | None = None
) -> np.ndarray:
    """Eq. 18 against a :class:`FilledSolid`: ``max_s depth_s`` per frame (m, ``[T]``)."""
    surface_world = np.asarray(surface_world, dtype=np.float64)
    T, ns = surface_world.shape[:2]
    poses = (
        np.broadcast_to(np.eye(4), (T, 4, 4)) if object_poses is None else np.asarray(object_poses, dtype=np.float64)
    )
    poses = np.broadcast_to(poses, (T, 4, 4)) if poses.ndim == 2 else poses
    if poses.shape != (T, 4, 4):
        raise ValueError(f"object_poses must be [T={T}, 4, 4], got {poses.shape}")
    R, t = poses[:, :3, :3], poses[:, :3, 3]
    x = surface_world - t[:, None]
    local = (
        x[..., 0, None] * R[:, None, 0] + x[..., 1, None] * R[:, None, 1] + x[..., 2, None] * R[:, None, 2]
    ).reshape(-1, 3)
    lo, hi = solid.bounds
    cand, pen = np.flatnonzero(np.all((local >= lo) & (local <= hi), axis=1)), np.zeros(T)
    if len(cand):
        np.maximum.at(pen, cand // ns, solid.depth(local[cand]))
    return pen


__all__ = [
    "CAVITY_FILL_VERSION",
    "DEFAULT_MIN_CAVITY_RATIO",
    "DEFAULT_PITCH",
    "FilledSolid",
    "cavity_fill",
    "cavity_voxels",
    "hand_free_solid",
    "penetration_solid_per_frame",
    "shell_solid",
]
