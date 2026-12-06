"""Cavity filling of open, thin-walled object meshes for scoring Eq. 18.

Several GRAB contact meshes (cup, mug, bowl, wineglass, teapot, ...) are open thin shells:
the cavity of a cup is outside the mesh. Eq. 18 measured against the shell is then capped
at about half the wall thickness, and a robot link that passes through the wall into the
cavity scores 0. :func:`cavity_fill` builds a voxel solid of such a mesh with its open
cavity filled, and :meth:`FilledSolid.depth` gives the depth of a point below the surface
of that filled solid.

Method (object frame, voxel pitch ``h``, default 1 mm):

1. The surface is rasterized (subdivided to edges of at most ``h / 2``; every voxel that
   holds a surface point is set) and enclosed voxels are filled
   (``scipy.ndimage.binary_fill_holes``): the solid ``S`` of the shell. Rasterizing needs no
   inside test, so open (non-watertight) meshes such as GRAB's bowl work too.
2. ASSUMPTION: a voxel outside ``S`` belongs to the cavity when at least 5 of the 6
   axis-aligned rays from it hit ``S``: it is enclosed on every side but one (the opening).
   A handle loop, the gap between legs or wings, or a torus hole leaves at least two rays
   free and stays empty.
3. The filled solid is ``F = S | cavity``; the depth is the Euclidean distance transform of
   ``F`` minus one pitch (a voxel whose centre is within one pitch of the boundary scores
   0, which offsets the up-to-one-voxel outward bias of the rasterization), interpolated
   trilinearly.

An object counts as having an open cavity when the cavity holds at least
``min_cavity_ratio`` (default 1) times the shell's own voxels. On the 51 GRAB objects this
selects bowl, coffeemug, cup, fryingpan, mug, teapot and wineglass (ratios 1.7-3.9 at 1 mm);
every other object stays at or below 0.3 (flute). On solid objects (apple, banana, airplane,
spheremedium, cubesmall) the voxel depth matches the exact Eq. 18 depth to a mean of
-0.2-0.0 mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh
from scipy import ndimage

from extreme_motion_retargeting.geometry.mesh import surface_cover_batches

CAVITY_FILL_VERSION = 1
DEFAULT_PITCH = 1e-3
DEFAULT_MIN_CAVITY_RATIO = 1.0
_MARGIN_VOXELS = 2


@dataclass(eq=False)
class FilledSolid:
    """Voxel solid of a mesh with its open cavity filled (object frame, meters).

    Attributes:
        origin: ``[3]`` centre of voxel ``(0, 0, 0)``.
        pitch: voxel size.
        filled: ``[nx, ny, nz]`` bool, shell solid plus cavity.
        solid_voxels: voxels of the shell's own solid.
        cavity_voxels: voxels added as cavity.
        kind: label recorded as the penetration source.
    """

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
            edt = ndimage.distance_transform_edt(self.filled)
            self._depth = np.maximum(0.0, (edt - 1.0) * self.pitch).astype(np.float32)
        return self._depth

    def depth(self, points: np.ndarray) -> np.ndarray:
        """Depth ``[N]`` (m, >= 0) of object-frame ``points[N, 3]``; 0 outside the grid."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        idx = (pts - np.asarray(self.origin)) / self.pitch
        out = ndimage.map_coordinates(self.depth_grid(), idx.T, order=1, mode="constant", cval=0.0)
        return np.maximum(out.astype(np.float64), 0.0)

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
        shape = tuple(int(s) for s in data[f"{prefix}shape"])
        bits = np.unpackbits(np.asarray(data[f"{prefix}bits"]), count=int(np.prod(shape))).astype(bool)
        counts = np.asarray(data[f"{prefix}counts"])
        return cls(np.asarray(data[f"{prefix}origin"], dtype=np.float64), float(data[f"{prefix}pitch"]),
                   bits.reshape(shape), int(counts[0]), int(counts[1]))


def shell_solid(mesh: trimesh.Trimesh, pitch: float = DEFAULT_PITCH) -> tuple[np.ndarray, np.ndarray]:
    """Rasterized and hole-filled solid of ``mesh``: ``(origin[3], occupancy[nx, ny, nz])``."""
    from extreme_motion_retargeting.array_cache import array_cache_dir
    from extreme_motion_retargeting.prep import fast_prep

    cache_dir = array_cache_dir()
    if cache_dir is None and not fast_prep():
        return _shell_solid(mesh, pitch)
    return _shell_solid_cached(mesh, pitch, cache_dir)


_SHELL_MEMO = None


def _shell_key(mesh: trimesh.Trimesh, pitch: float) -> str:
    from extreme_motion_retargeting.array_cache import array_key
    from extreme_motion_retargeting.geometry import mesh as M

    return array_key(_shell_solid, surface_cover_batches, int(M.SUBDIVIDE_FACE_BUDGET),
                     np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64),
                     float(pitch), _MARGIN_VOXELS, trimesh.__version__)


def _shell_solid_cached(mesh: trimesh.Trimesh, pitch: float, cache_dir: Any = None) -> tuple[np.ndarray, np.ndarray]:
    global _SHELL_MEMO
    from extreme_motion_retargeting.array_cache import cached_arrays
    from extreme_motion_retargeting.prep import Memo

    if _SHELL_MEMO is None:
        _SHELL_MEMO = Memo(limit=8)
    key = _shell_key(mesh, pitch)
    memo_key = (None if cache_dir is None else str(cache_dir), key)

    def build() -> tuple[np.ndarray, np.ndarray]:
        def arrays() -> dict[str, np.ndarray]:
            lo, occ = _shell_solid(mesh, pitch)
            return {"origin": lo, "shape": np.asarray(occ.shape, np.int64), "bits": np.packbits(occ.reshape(-1))}

        a = cached_arrays("shell_solid", key, arrays)
        shape = tuple(int(n) for n in a["shape"])
        occ = np.unpackbits(a["bits"], count=int(np.prod(shape))).astype(bool).reshape(shape)
        return np.asarray(a["origin"], np.float64), occ

    lo, occ = _SHELL_MEMO.get(memo_key, build)
    return lo.copy(), occ.copy()


def _shell_wall_distance(mesh: trimesh.Trimesh, pitch: float, shell: np.ndarray) -> np.ndarray:
    """``distance_transform_edt(~shell)`` (voxels), cached in memory and ``array_cache``."""
    import scipy

    from extreme_motion_retargeting.array_cache import array_cache_dir, array_key, cached_arrays
    from extreme_motion_retargeting.prep import Memo, fast_prep

    cache_dir = array_cache_dir()
    if cache_dir is None and not fast_prep():
        return ndimage.distance_transform_edt(~shell)
    global _WALL_MEMO
    if _WALL_MEMO is None:
        _WALL_MEMO = Memo(limit=8)
    key = array_key(_shell_wall_distance, _shell_key(mesh, pitch), scipy.__version__)
    memo_key = (None if cache_dir is None else str(cache_dir), key)

    def build() -> np.ndarray:
        dist = np.asarray(
            cached_arrays("shell_wall_dist", key, lambda: {"dist": ndimage.distance_transform_edt(~shell)})["dist"],
            dtype=np.float64,
        )
        dist.setflags(write=False)
        return dist

    return _WALL_MEMO.get(memo_key, build)


_WALL_MEMO = None


def _shell_solid(mesh: trimesh.Trimesh, pitch: float = DEFAULT_PITCH) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    lo = verts.min(axis=0) - _MARGIN_VOXELS * pitch
    hi = verts.max(axis=0) + _MARGIN_VOXELS * pitch
    shape = np.ceil((hi - lo) / pitch).astype(np.int64) + 1
    occ = np.zeros(tuple(shape), dtype=bool)
    for sub_v, _, _ in surface_cover_batches(verts, faces, max_edge=0.5 * pitch):  # bounded memory for large meshes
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


def hand_free_solid(solid: FilledSolid, mesh: trimesh.Trimesh, hand_points: np.ndarray, *, seed_m: float = 6e-3,
                    radius_m: float = 10e-3, object_poses: np.ndarray | None = None) -> tuple[FilledSolid, dict[str, Any]]:
    """The filled solid minus the pocket a hand occupies inside the cavity.

    A hand on an open object is found inside the filled solid for two reasons. Either it reaches
    into the cavity (a thumb hooked into a mug, fingers inside a bowl): then part of its surface
    is in the cavity's air well away from the wall. Or a mocap hand pressed against the outside
    has sunk through the thin wall: then its points in the air lie just behind the wall. Points of
    ``hand_points`` (``[N, 3]`` in object frame, or world-frame ``[T, V, 3]`` when ``object_poses``
    is provided) that are in the cavity's air at least ``seed_m`` from the wall mark the first
    case; the air within ``radius_m`` of them (a finger's thickness: it reaches the pad that
    touches the inner wall) is the pocket. The returned solid is the filled solid without that
    pocket: what a hand that follows this clip should treat as the object. Without such points it
    is the filled solid itself.

    Returns the solid and a report (points in the air, their largest distance to the wall, pocket
    volume).
    """
    pitch = float(solid.pitch)
    b_lo, b_hi = np.asarray(mesh.bounds[0], dtype=np.float64), np.asarray(mesh.bounds[1], dtype=np.float64)
    expect_shape = tuple(int(s) for s in (np.ceil(((b_hi + _MARGIN_VOXELS * pitch) - (b_lo - _MARGIN_VOXELS * pitch))
                                                  / pitch).astype(np.int64) + 1))
    if expect_shape != solid.filled.shape:
        raise ValueError("the filled solid was not built from this mesh at this pitch")
    report = {"hand_points_in_air": 0, "wall_distance_mm_max": 0.0, "pocket_cm3": 0.0}
    shape = np.asarray(solid.filled.shape, dtype=np.int64)
    origin0 = np.asarray(solid.origin, dtype=np.float64)
    box_lo = origin0 - 0.5 * pitch - 1e-9
    box_hi = origin0 + (shape - 0.5) * pitch + 1e-9
    if object_poses is not None:
        hp = np.asarray(hand_points, dtype=np.float64)
        if hp.size == 0:
            return solid, report
        poses = np.asarray(object_poses, dtype=np.float64)
        poses = np.broadcast_to(poses, (len(hp), 4, 4)) if poses.ndim == 2 else poses
        R, trans = poses[:, :3, :3], poses[:, :3, 3]
        c_w = R @ (0.5 * (box_lo + box_hi)) + trans
        half_w = np.abs(R) @ (0.5 * (box_hi - box_lo))
        h_lo, h_hi = hp.min(axis=1), hp.max(axis=1)
        near_t = np.all((h_hi >= c_w - half_w) & (h_lo <= c_w + half_w), axis=1)
        if not near_t.any():
            return solid, report
        pts = np.einsum("tji,tnj->tni", R[near_t], hp[near_t] - trans[near_t, None]).reshape(-1, 3)
    else:
        pts = np.asarray(hand_points, dtype=np.float64).reshape(-1, 3)
        if not len(pts):
            return solid, report
    in_box = np.all((pts >= box_lo) & (pts <= box_hi), axis=1)
    if not in_box.any():
        return solid, report
    pts = pts[in_box]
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
    idx = idx[wall >= seed_m]
    if not len(idx):
        return solid, report
    r_vox = int(np.ceil(radius_m / pitch)) + 1
    s_lo = np.maximum(idx.min(axis=0) - r_vox, 0)
    s_hi = np.minimum(idx.max(axis=0) + r_vox + 1, shape)
    sub_sl = tuple(slice(int(s_lo[d]), int(s_hi[d])) for d in range(3))
    seeds_sub = np.ones(tuple(int(s_hi[d] - s_lo[d]) for d in range(3)), dtype=bool)
    sub_idx = idx - s_lo
    seeds_sub[sub_idx[:, 0], sub_idx[:, 1], sub_idx[:, 2]] = False
    pocket = np.zeros(shell.shape, dtype=bool)
    pocket[sub_sl] = air[sub_sl] & (ndimage.distance_transform_edt(seeds_sub) * pitch <= radius_m)
    report["pocket_cm3"] = float(pocket.sum()) * pitch ** 3 * 1e6
    return FilledSolid(solid.origin, solid.pitch, solid.filled & ~pocket, solid.solid_voxels,
                       solid.cavity_voxels - int(pocket.sum()), kind="hand_free"), report


def penetration_solid_per_frame(
    surface_world: np.ndarray, solid: FilledSolid, object_poses: np.ndarray | None = None
) -> np.ndarray:
    """Eq. 18 against a :class:`FilledSolid`: ``max_s depth_s`` per frame (m, ``[T]``)."""
    surface_world = np.asarray(surface_world, dtype=np.float64)
    T, ns = surface_world.shape[:2]
    if object_poses is None:
        poses = np.broadcast_to(np.eye(4), (T, 4, 4))
    else:
        poses = np.asarray(object_poses, dtype=np.float64)
        poses = np.broadcast_to(poses, (T, 4, 4)) if poses.ndim == 2 else poses
    if poses.shape != (T, 4, 4):
        raise ValueError(f"object_poses must be [T={T}, 4, 4], got {poses.shape}")
    R, t = poses[:, :3, :3], poses[:, :3, 3]
    # R^T (x - t) per frame, summed over j in einsum's order (same values, about 1.5x faster)
    x = surface_world - t[:, None]
    local = (x[..., 0, None] * R[:, None, 0] + x[..., 1, None] * R[:, None, 1]
             + x[..., 2, None] * R[:, None, 2]).reshape(-1, 3)
    lo, hi = solid.bounds
    cand = np.flatnonzero(np.all((local >= lo) & (local <= hi), axis=1))
    pen = np.zeros(T)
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
