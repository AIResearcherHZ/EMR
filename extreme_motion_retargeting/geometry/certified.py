"""Certified shortcuts for the exact mesh queries of contact extraction and Eq. 18.

The GRAB contact rule (App. I) and Eq. 18 only need a few decisions per point: is the
hand-object distance at most 4.5 mm, is the point inside the object, can it beat the frame's
deepest penetration found so far. This module gives per-object structures that settle most
of these decisions with *conservative* bounds and leaves every other point to the exact code,
so the results equal the exact code's by construction (no approximation is ever returned):

* :class:`SurfaceBounds`: bounds of the unsigned point-to-mesh distance. The mesh is
  subdivided until every edge is at most ``edge`` (0.5 mm by default); its vertices lie on the
  surface, so the distance ``d_s`` to the nearest one is an upper bound of the true distance,
  and every surface point lies within ``cover = max_edge / sqrt(3)`` of a vertex, so
  ``d_s - cover`` is a lower bound (the vertices are kept as float32 offsets; their rounding,
  a few 1e-8 m, widens both bounds). A decision ``distance <= threshold`` is certified when the
  upper bound is at most ``threshold - tol`` or the lower bound exceeds ``threshold + tol``
  (``tol`` = :data:`DIST_TOL`, far above the rounding of either computation).

* :class:`WindingCap`: the generalized winding number of an *open* mesh outside its bounding
  box. The net boundary of the mesh (edges whose oriented uses do not cancel) is closed with a
  fan of triangles ("cap") around one centre. Mesh minus cap has no boundary, so its winding
  number is an integer, constant off the two surfaces and 0 outside the bounding box (which
  is connected and reaches infinity). Outside the box the mesh's winding number therefore
  equals the cap's, a sum over a few triangles instead of all faces; the decision ``> 0.5`` is
  taken from the cap when it is at least :data:`WIND_TOL` from 0.5 (the two sums differ by
  rounding only, ~1e-12) and from the exact sum otherwise.

* :class:`ChainRegions`: the same identity inside the box. Mesh minus cap is a closed chain,
  so its winding number ``n`` is an integer, constant on each connected region of space that
  the two surfaces do not cross. The voxels whose cube the chain's surface meets form a band
  (marked conservatively, as in :class:`extreme_motion_retargeting.geometry.mesh._WindingRegions`); each other region
  gets ``n`` from a few exact sums (all samples must agree on the integer). A point in such a
  region has winding number ``w_cap + n`` exactly; a point in the band is joined by a straight
  segment to the centre of a nearby region voxel, and ``n`` changes by +-1 at every signed
  crossing of the segment with a chain triangle (Moller-Trumbore in float64; any crossing
  within 1e-6 of a triangle edge or of a segment end, or a near-parallel triangle, leaves the
  point to the exact sum). The decision is taken when ``w_cap + n`` is at least
  :data:`WIND_TOL` from 0.5.

Structures are built once per mesh and cached in memory (per mesh object) and on disk under
:func:`geometry_cache_dir` (keyed by a hash of the geometry and the parameters; meshes with at
least :data:`DISK_MIN_FACES` faces only, so small test meshes never write to it). Set
``EMR_CERTIFIED_GEOMETRY=0`` to run the plain exact code instead (for timing and checks).
"""

from __future__ import annotations

import hashlib
import math
import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import cKDTree

CERTIFIED_VERSION = 2
SAMPLE_EDGE = 5e-4  # m, edge length of the subdivided surface of SurfaceBounds
DIST_TOL = 1e-7  # m, slack of every certified distance decision (rounding is ~1e-15 m)
WIND_TOL = 1e-8  # winding-number slack of the cap decision
DISK_MIN_FACES = 10_000
GEOMETRY_CACHE_SUBDIR = "geometry"
_ENV_SWITCH = "EMR_CERTIFIED_GEOMETRY"
_ENV_CACHE = "EMR_GEOMETRY_CACHE"


def certified_enabled() -> bool:
    """False when ``EMR_CERTIFIED_GEOMETRY`` is ``0`` / ``off`` / ``false`` (plain exact code)."""
    return os.environ.get(_ENV_SWITCH, "1").strip().lower() not in ("0", "off", "false", "no")


def geometry_cache_dir() -> Path | None:
    """Disk cache of the per-mesh structures: ``$EMR_GEOMETRY_CACHE`` (``off`` disables), else
    ``<CACHE_DIR>/geometry`` (:mod:`extreme_motion_retargeting.paths`)."""
    value = os.environ.get(_ENV_CACHE)
    if value is not None and value.strip().lower() in ("", "0", "off", "none", "false"):
        return None
    if value:
        return Path(value)
    from extreme_motion_retargeting.paths import CACHE_DIR

    return CACHE_DIR / GEOMETRY_CACHE_SUBDIR


def _cache_path(kind: str, key: str) -> Path | None:
    base = geometry_cache_dir()
    return None if base is None else base / f"{kind}_{key}.npz"


def load_cached(kind: str, key: str, num_faces: int) -> dict[str, np.ndarray] | None:
    """Arrays of a cached structure, or None (no cache, small mesh, missing or unreadable)."""
    if num_faces < DISK_MIN_FACES:
        return None
    path = _cache_path(kind, key)
    if path is None or not path.is_file():
        return None
    try:
        with np.load(path) as data:
            return {k: data[k] for k in data.files}
    except (OSError, ValueError, KeyError):
        return None


def save_cached(kind: str, key: str, num_faces: int, arrays: dict[str, np.ndarray]) -> None:
    """Store a structure atomically (best effort: an unwritable cache only costs a rebuild)."""
    if num_faces < DISK_MIN_FACES:
        return
    path = _cache_path(kind, key)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except OSError:
        pass


def geometry_key(vertices: np.ndarray, faces: np.ndarray, *params: Any) -> str:
    """Hash of a mesh and the certificate parameters (with the certificate format version), for cache file names."""
    h = hashlib.sha1(np.ascontiguousarray(vertices, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    h.update(repr((CERTIFIED_VERSION,) + params).encode())
    return h.hexdigest()[:24]


class SurfaceBounds:
    """Conservative bounds of the unsigned distance from points to a triangle mesh.

    Args:
        samples: ``[N, 3]`` points within ``slack`` of the surface (vertices of the subdivided
            mesh, stored as float32 offsets from ``origin``).
        cover: every surface point lies within ``cover`` of an exact (unrounded) sample.
        slack: largest distance between a stored sample and its exact position (rounding).
    """

    def __init__(self, samples: np.ndarray, cover: float, slack: float = 0.0) -> None:
        self.samples = np.asarray(samples, dtype=np.float64)
        self.cover = float(cover)
        self.slack = float(slack)
        self.tree = cKDTree(self.samples)

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, edge: float = SAMPLE_EDGE) -> SurfaceBounds:
        verts = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        from extreme_motion_retargeting.geometry.mesh import surface_cover_set

        # The cover radius uses the longest edge actually produced: any point of a triangle with
        # edges <= e lies within e / sqrt(3) of one of its vertices (surface_cover_points). The
        # points come a batch of faces at a time (subdividing a large mesh at once takes GBs);
        # the bounds depend on the set of samples only, so repeated points are dropped.
        exact, longest = surface_cover_set(verts, faces, max_edge=edge, max_iter=64)
        exact = np.unique(exact, axis=0)
        # Stored (and used) as float32 offsets from the box corner; the rounding enters the
        # bounds through ``slack`` (a few 1e-8 m), so a cached copy behaves like a fresh one.
        origin = exact.min(axis=0)
        offsets = (exact - origin).astype(np.float32)
        rounded = origin + offsets.astype(np.float64)
        slack = float(np.linalg.norm(rounded - exact, axis=1).max()) * (1.0 + 1e-6)
        out = cls(rounded, longest / math.sqrt(3.0), slack)
        out._origin, out._offsets = origin, offsets
        return out

    def bounds(self, points: np.ndarray, reach: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(lower[P], upper[P])`` with ``lower <= distance <= upper`` (both padded by DIST_TOL).

        With ``reach``, the sample search stops at that radius (much faster for points far from
        the surface): points without a sample within ``reach`` get ``lower = reach - cover``
        (still a valid lower bound) and ``upper = inf``.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros(0), np.zeros(0)
        pad = self.slack + DIST_TOL
        if reach is None:
            d, _ = self.tree.query(points)
            return np.maximum(d - self.cover - pad, 0.0), d + pad
        d, _ = self.tree.query(points, distance_upper_bound=float(reach))
        far = ~np.isfinite(d)
        lower = np.where(far, reach - self.cover - pad, d - self.cover - pad)
        return np.maximum(lower, 0.0), np.where(far, np.inf, d + pad)

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        origin = getattr(self, "_origin", self.samples.min(axis=0))
        offsets = getattr(self, "_offsets", (self.samples - origin).astype(np.float32))
        return {"origin": origin, "offsets": offsets, "cover": np.asarray(self.cover), "slack": np.asarray(self.slack)}

    @classmethod
    def from_npz_dict(cls, data: dict[str, np.ndarray]) -> SurfaceBounds:
        origin = np.asarray(data["origin"], dtype=np.float64)
        offsets = np.asarray(data["offsets"], dtype=np.float32)
        out = cls(origin + offsets.astype(np.float64), float(data["cover"]), float(data["slack"]))
        out._origin, out._offsets = origin, offsets
        return out


_BOUNDS_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, SurfaceBounds]]" = weakref.WeakKeyDictionary()


def surface_bounds(mesh: trimesh.Trimesh, edge: float = SAMPLE_EDGE) -> SurfaceBounds:
    """:class:`SurfaceBounds` of all faces of ``mesh`` (cached in memory and on disk)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    key = geometry_key(verts, faces, "surface_bounds", float(edge))
    hit = _BOUNDS_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    data = load_cached("surface_bounds", key, len(faces))
    if data is not None:
        sb = SurfaceBounds.from_npz_dict(data)
    else:
        sb = SurfaceBounds.build(verts, faces, edge)
        save_cached("surface_bounds", key, len(faces), sb.to_npz_dict())
    _BOUNDS_CACHE[mesh] = (key, sb)
    return sb


class WindingCap:
    """Fan cap of the net boundary of a triangle mesh (see the module docstring)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        verts = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64)
        used = verts[np.unique(faces)] if len(faces) else verts[:0]
        self.lower = used.min(axis=0) if len(used) else np.zeros(3)
        self.upper = used.max(axis=0) if len(used) else np.zeros(3)
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        key = np.sort(e, axis=1)
        sign = np.where(e[:, 0] < e[:, 1], 1, -1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        net = np.zeros(len(uk), dtype=np.int64)
        np.add.at(net, inv.reshape(-1), sign)
        nz = np.flatnonzero(net)
        # Directed boundary edges a -> b, repeated by |net|: i -> j where net > 0, j -> i where < 0.
        rep = np.abs(net[nz])
        a = np.where(net[nz] > 0, uk[nz, 0], uk[nz, 1]).repeat(rep)
        b = np.where(net[nz] > 0, uk[nz, 1], uk[nz, 0]).repeat(rep)
        self.num_boundary_edges = int(len(a))
        if len(a):
            centre = verts[np.unique(np.concatenate([a, b]))].mean(axis=0)  # inside the bounding box
            self.cap_vertices = np.concatenate([verts, centre[None]])
            self.cap_faces = np.stack([np.full(len(a), len(verts)), a, b], axis=1)
        else:
            self.cap_vertices = np.zeros((0, 3))
            self.cap_faces = np.zeros((0, 3), dtype=np.int64)

    def outside_box(self, points: np.ndarray) -> np.ndarray:
        """Bool ``[P]``: strictly outside the bounding box of the mesh (and of the cap)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return np.any((points < self.lower) | (points > self.upper), axis=1)

    def decide(self, points: np.ndarray) -> np.ndarray:
        """``int8 [P]`` for points outside the box: 1 / 0 the exact sum's ``> 0.5``, -1 undecided."""
        from extreme_motion_retargeting.geometry.mesh import _winding_number_np

        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(self.cap_faces) == 0:
            return np.zeros(len(points), dtype=np.int8)
        w = _winding_number_np(points, self.cap_vertices, self.cap_faces)
        out = np.where(w > 0.5, 1, 0).astype(np.int8)
        out[np.abs(w - 0.5) <= WIND_TOL] = -1
        return out


_CAP_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, WindingCap]]" = weakref.WeakKeyDictionary()


def winding_cap(mesh: trimesh.Trimesh) -> WindingCap:
    """:class:`WindingCap` of ``mesh`` (cached in memory; cheap to build)."""
    key = geometry_key(np.asarray(mesh.vertices), np.asarray(mesh.faces), "winding_cap")
    hit = _CAP_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    cap = WindingCap(mesh.vertices, mesh.faces)
    _CAP_CACHE[mesh] = (key, cap)
    return cap


def exact_winding_inside(points: np.ndarray, mesh: trimesh.Trimesh, device: str = "cpu") -> np.ndarray:
    """``winding_number(points) > 0.5`` of the exact per-face sum, with the
    :class:`WindingCap` shortcut outside the bounding box and :class:`ChainRegions` inside it
    (when certified geometry is enabled); points neither certifies get the exact sum."""
    from extreme_motion_retargeting.geometry.mesh import _winding_number_np

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    out = np.zeros(len(points), dtype=bool)
    todo = np.arange(len(points))
    use = False
    if certified_enabled() and len(points):
        if len(faces) >= CERT_MIN_FACES:
            use = True
        else:
            spent = _BRUTE_PAIRS.get(mesh, 0)
            use = spent >= LAZY_PAIRS or _chain_ready(mesh, verts, faces)
            if not use:
                _BRUTE_PAIRS[mesh] = spent + len(points) * len(faces)
    if use:
        cap = winding_cap(mesh)
        dec = np.full(len(points), -1, dtype=np.int8)
        far = np.flatnonzero(cap.outside_box(points))
        if len(far):
            dec[far] = cap.decide(points[far])
        inner = np.flatnonzero(dec < 0)
        if len(inner) >= _CHAIN_MIN_POINTS:
            dec[inner] = chain_regions(mesh).decide(points[inner], cap)
        out = dec == 1
        todo = np.flatnonzero(dec < 0)
    if len(todo):
        out[todo] = _winding_number_np(points[todo], verts, faces, device) > 0.5
    return out


# Grid of ChainRegions: same rule as extreme_motion_retargeting.geometry.mesh._WindingRegions.
_CHAIN_MIN_PITCH = 1e-3
_CHAIN_MAX_CELLS = 1 << 23
_CHAIN_MARGIN_VOXELS = 2
_CHAIN_EDGE_FRACTION = 0.25
_CHAIN_SAMPLES = 4
_CHAIN_SEARCH = 3  # voxels: how far a band point looks for a region voxel
_CROSS_EPS = 1e-6
_CHAIN_MIN_POINTS = 1  # use the chain regions for any number of points (built once per mesh)
# Meshes with at least this many faces use the cap and chain regions from the first query
# (every GRAB object has at least 30k faces). Smaller meshes (e.g. the robot's link meshes in
# Eq. 15) first use the plain sum and switch once it has cost LAZY_PAIRS point-face pairs on
# that mesh (about 2 s of sums on one core, the order of a chain grid's build time: 2-10 s for
# the SHARPA link meshes), or at once when the mesh's grid is already at hand (in memory or in
# the disk cache), so short queries never pay for a chain grid while long benches amortize it.
CERT_MIN_FACES = 20000
LAZY_PAIRS = 10_000_000
_BRUTE_PAIRS: "weakref.WeakKeyDictionary[trimesh.Trimesh, int]" = weakref.WeakKeyDictionary()


class ChainRegions:
    """Integer winding regions of mesh minus its boundary cap (see the module docstring)."""

    def __init__(self, origin: np.ndarray, pitch: float, labels: np.ndarray, n: np.ndarray,
                 chain_vertices: np.ndarray, chain_faces: np.ndarray) -> None:
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        self.labels = np.asarray(labels, dtype=np.int32)
        self.n = np.asarray(n, dtype=np.int64)  # per region; index 0 (band) and unknown = INT_MIN
        self.chain_vertices = np.asarray(chain_vertices, dtype=np.float64)
        self.chain_faces = np.asarray(chain_faces, dtype=np.int64)
        tri = self.chain_vertices[self.chain_faces]
        self._v0, self._e1, self._e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        self._tri_lo, self._tri_hi = tri.min(axis=1), tri.max(axis=1)
        self._tree = None
        off = np.stack(np.meshgrid(*[np.arange(-_CHAIN_SEARCH, _CHAIN_SEARCH + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
        self._offsets = off[np.argsort(np.linalg.norm(off, axis=1), kind="stable")]

    @classmethod
    def build(cls, mesh: trimesh.Trimesh, cap: WindingCap, stream: bool = True) -> ChainRegions:
        """``stream`` False collects all cover points before marking the band (the same band; tests)."""
        from scipy import ndimage

        from extreme_motion_retargeting.geometry.mesh import (
            SUBDIVIDE_FACE_BUDGET,
            _winding_number_np,
            surface_cover_batches,
            surface_cover_set,
            uniform_subdivision_faces,
        )

        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        cv = cap.cap_vertices if len(cap.cap_faces) else verts
        chain_f = np.concatenate([faces, cap.cap_faces[:, [0, 2, 1]]]) if len(cap.cap_faces) else faces
        lo, hi = cv[np.unique(chain_f)].min(axis=0), cv[np.unique(chain_f)].max(axis=0)
        ext = hi - lo
        pitch = _CHAIN_MIN_PITCH
        while np.prod(np.ceil(ext / pitch) + 2 * _CHAIN_MARGIN_VOXELS + 1) > _CHAIN_MAX_CELLS:
            pitch *= 1.25
        origin = lo - _CHAIN_MARGIN_VOXELS * pitch
        shape = np.ceil(ext / pitch).astype(np.int64) + 2 * _CHAIN_MARGIN_VOXELS + 1
        # Every surface point is within max_edge / sqrt(3) of a vertex of the subdivided chain:
        # mark every voxel whose cube meets a ball of that radius around a vertex.
        # (the points a batch of faces at a time: subdividing a large chain at once takes GBs)
        max_edge = _CHAIN_EDGE_FRACTION * pitch
        if stream and uniform_subdivision_faces(cv, chain_f, max_edge) > SUBDIVIDE_FACE_BUDGET:
            # The sampled branch of surface_cover_batches: every batch's edge is max_edge, so the
            # radius is known up front and the band is marked a batch at a time (a mesh of long thin
            # triangles, e.g. a HUMOTO board, gives 10^8+ points: GBs if collected first). Marking
            # is a set union, so the band equals the one from the collected points.
            edge = max_edge
            batches = (sub_v[used] for sub_v, used, _ in surface_cover_batches(cv, chain_f, max_edge, max_iter=64))
        else:
            points, edge = surface_cover_set(cv, chain_f, max_edge=max_edge, max_iter=64)
            batches = iter([points])
            del points
        r = edge / math.sqrt(3.0) / pitch + 1e-9
        band = np.zeros(tuple(shape), dtype=bool)
        # r < 0.5 voxel, so the ball spans at most two voxels per axis: lo and hi cover it.
        assert r < 0.5
        for points in batches:
            for k in range(0, len(points), 1 << 20):
                rel = (points[k : k + (1 << 20)] - origin) / pitch
                lo_i = np.clip(np.floor(rel - r + 0.5).astype(np.int64), 0, shape - 1)
                hi_i = np.clip(np.floor(rel + r + 0.5).astype(np.int64), 0, shape - 1)
                for dx in (lo_i[:, 0], hi_i[:, 0]):
                    for dy in (lo_i[:, 1], hi_i[:, 1]):
                        for dz in (lo_i[:, 2], hi_i[:, 2]):
                            band[dx, dy, dz] = True
            del points
        labels, count = ndimage.label(~band)
        n = np.full(count + 1, np.iinfo(np.int64).min, dtype=np.int64)
        if count:
            flat = labels.reshape(-1)
            order = np.argsort(flat, kind="stable")
            starts = np.searchsorted(flat[order], np.arange(count + 2))
            rng = np.random.default_rng(0)
            picks, owner = [], []
            for k in range(1, count + 1):
                members = order[starts[k] : starts[k + 1]]
                take = members if len(members) <= _CHAIN_SAMPLES else rng.choice(members, _CHAIN_SAMPLES, replace=False)
                picks.append(take)
                owner.append(np.full(len(take), k))
            picks, owner = np.concatenate(picks), np.concatenate(owner)
            centres = origin + pitch * np.stack(np.unravel_index(picks, labels.shape), axis=1)
            val = _winding_number_np(centres, verts, faces) - (
                _winding_number_np(centres, cap.cap_vertices, cap.cap_faces) if len(cap.cap_faces) else 0.0)
            k_int = np.rint(val).astype(np.int64)
            good = np.abs(val - k_int) < 1e-2
            for k in range(1, count + 1):
                sel = owner == k
                if good[sel].all() and len(np.unique(k_int[sel])) == 1:
                    n[k] = k_int[sel][0]
        return cls(origin, pitch, labels, n, cv, chain_f)

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {"origin": self.origin, "pitch": np.asarray(self.pitch), "labels": self.labels, "n": self.n,
                "chain_vertices": self.chain_vertices, "chain_faces": self.chain_faces}

    @classmethod
    def from_npz_dict(cls, d: dict[str, np.ndarray]) -> ChainRegions:
        return cls(d["origin"], float(d["pitch"]), d["labels"], d["n"], d["chain_vertices"], d["chain_faces"])

    def _known(self, idx: np.ndarray) -> np.ndarray:
        shape = np.asarray(self.labels.shape)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.full(len(idx), np.iinfo(np.int64).min, dtype=np.int64)
        if ok.any():
            i = idx[ok]
            out[ok] = self.n[self.labels[i[:, 0], i[:, 1], i[:, 2]]]
        return out

    def _crossings(self, start: np.ndarray, end: np.ndarray) -> tuple[int, bool]:
        """Signed crossings of the segment ``start -> end`` with the chain: +1 where it enters a
        triangle's back side (the winding number grows by one), -1 for the front side.

        ``ok`` is False (the caller falls back to the exact sum) when a candidate triangle is
        nearly parallel to the segment or the crossing test is within ``_CROSS_EPS`` of
        deciding the other way (near an edge of the triangle or an end of the segment).
        """
        if self._tree is None:
            self._tree = trimesh.Trimesh(self.chain_vertices, self.chain_faces, process=False).triangles_tree
        lo = np.minimum(start, end) - 1e-9
        hi = np.maximum(start, end) + 1e-9
        cand = np.fromiter(self._tree.intersection(np.concatenate([lo, hi])), dtype=np.int64)
        if len(cand) == 0:
            return 0, True
        d = end - start
        v0, e1, e2 = self._v0[cand], self._e1[cand], self._e2[cand]
        pvec = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        scale = np.linalg.norm(d) * np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
        if (np.abs(det) <= _CROSS_EPS * scale).any():
            return 0, False
        tvec = start - v0
        u = np.einsum("ij,ij->i", tvec, pvec) / det
        qvec = np.cross(tvec, e1)
        v = (qvec @ d) / det
        t = np.einsum("ij,ij->i", e2, qvec) / det
        w = 1.0 - u - v
        e = _CROSS_EPS
        miss = (u < -e) | (v < -e) | (w < -e) | (t < -e) | (t > 1.0 + e)
        hit = (u > e) & (v > e) & (w > e) & (t > e) & (t < 1.0 - e)
        if not np.all(miss | hit):
            return 0, False
        # det = e1 . (d x e2) = -d . (e1 x e2): det > 0 when the segment enters the back side.
        return int(np.sum(np.sign(det[hit]))), True

    def decide(self, points: np.ndarray, cap: WindingCap) -> np.ndarray:
        """``int8 [P]``: the exact sum's ``> 0.5`` for points the regions certify, else -1."""
        from extreme_motion_retargeting.geometry.mesh import _winding_number_np

        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(points), -1, dtype=np.int8)
        if len(points) == 0:
            return out
        idx = np.rint((points - self.origin) / self.pitch).astype(np.int64)
        n = self._known(idx)
        unknown = np.iinfo(np.int64).min
        start = np.full((len(points), 3), np.nan)
        base = np.full(len(points), unknown, dtype=np.int64)
        need = np.flatnonzero(n == unknown)
        for o in self._offsets[1:]:
            if len(need) == 0:
                break
            nb = idx[need] + o
            kn = self._known(nb)
            got = kn != unknown
            if got.any():
                sel = need[got]
                base[sel] = kn[got]
                start[sel] = self.origin + self.pitch * nb[got]
                need = need[~got]
        val = np.full(len(points), np.nan)
        direct = np.flatnonzero(n != unknown)
        val[direct] = n[direct]
        for i in np.flatnonzero((n == unknown) & (base != unknown)):
            k, ok = self._crossings(start[i], points[i])
            if ok:
                val[i] = base[i] + k
        have = np.flatnonzero(np.isfinite(val))
        if len(have):
            wcap = _winding_number_np(points[have], cap.cap_vertices, cap.cap_faces) if len(cap.cap_faces) else 0.0
            w = wcap + val[have]
            dec = np.where(w > 0.5, 1, 0).astype(np.int8)
            dec[np.abs(w - 0.5) <= WIND_TOL] = -1
            out[have] = dec
        return out


_CHAIN_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, ChainRegions]]" = weakref.WeakKeyDictionary()


# Chain grids of the meshes below DISK_MIN_FACES (not kept on disk) by geometry key, so equal
# meshes loaded as separate objects (e.g. the four SHARPA MP links) share one build.
_CHAIN_SMALL: dict[str, ChainRegions] = {}
_CHAIN_KEYS: "weakref.WeakKeyDictionary[trimesh.Trimesh, str]" = weakref.WeakKeyDictionary()


def _chain_key(verts: np.ndarray, faces: np.ndarray) -> str:
    return geometry_key(verts, faces, "chain_regions", _CHAIN_MIN_PITCH, _CHAIN_MAX_CELLS, _CHAIN_MARGIN_VOXELS,
                        _CHAIN_EDGE_FRACTION, _CHAIN_SAMPLES)


def _chain_ready(mesh: trimesh.Trimesh, verts: np.ndarray, faces: np.ndarray) -> bool:
    """Whether :func:`chain_regions` of ``mesh`` needs no build (in memory or in the disk cache).
    Only decides which exact path runs, never an answer."""
    if mesh in _CHAIN_CACHE:
        return True
    key = _CHAIN_KEYS.get(mesh)
    if key is None:
        key = _CHAIN_KEYS[mesh] = _chain_key(verts, faces)
    if key in _CHAIN_SMALL:
        return True
    path = _cache_path("chain_regions", key) if len(faces) >= DISK_MIN_FACES else None
    return path is not None and path.is_file()


def chain_regions(mesh: trimesh.Trimesh) -> ChainRegions:
    """:class:`ChainRegions` of ``mesh`` (cached in memory and on disk)."""
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    key = _chain_key(verts, faces)
    hit = _CHAIN_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    reg = _CHAIN_SMALL.get(key)
    if reg is None:
        data = load_cached("chain_regions", key, len(faces))
        if data is not None:
            reg = ChainRegions.from_npz_dict(data)
        else:
            reg = ChainRegions.build(mesh, winding_cap(mesh))
            save_cached("chain_regions", key, len(faces), reg.to_npz_dict())
        if len(faces) < DISK_MIN_FACES:
            _CHAIN_SMALL[key] = reg
    _CHAIN_CACHE[mesh] = (key, reg)
    return reg


UPPER_GRID_PITCH = 2e-3  # m


class UpperGrid:
    """Cell-wise upper bound of the distance to a triangle set over a box (Eq. 18 ordering).

    Cell ``i`` covers ``[origin + i h, origin + (i + 1) h]``; its value is an upper bound of the
    distance from its centre ``c`` (the exact distance to some triangle) plus the half diagonal
    ``h sqrt(3) / 2`` and :data:`DIST_TOL`, rounded up to float32, so it bounds the distance of
    every point of the cell (the distance is 1-Lipschitz).
    """

    def __init__(self, origin: np.ndarray, pitch: float, values: np.ndarray) -> None:
        self.origin = np.asarray(origin, dtype=np.float64)
        self.pitch = float(pitch)
        self.values = np.asarray(values, dtype=np.float32)

    @classmethod
    def build(cls, upper_fn, lower: np.ndarray, upper: np.ndarray, pitch: float = UPPER_GRID_PITCH) -> UpperGrid:
        lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
        shape = np.maximum(np.ceil((upper - lower) / pitch).astype(np.int64), 1)
        centres = lower + pitch * (np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
                                   .reshape(-1, 3) + 0.5)
        val = np.asarray(upper_fn(centres), dtype=np.float64) + pitch * math.sqrt(3.0) / 2.0 + DIST_TOL
        v32 = val.astype(np.float32)
        v32 = np.where(v32.astype(np.float64) < val, np.nextafter(v32, np.float32(np.inf)), v32)
        return cls(lower, pitch, v32.reshape(tuple(shape)))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """Upper bound ``[P]`` for points inside the box (others: +inf)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        idx = np.floor((points - self.origin) / self.pitch).astype(np.int64)
        shape = np.asarray(self.values.shape)
        # Points on the box's upper faces belong to the last cell.
        idx = np.where(idx == shape, shape - 1, idx)
        ok = np.all((idx >= 0) & (idx < shape), axis=1)
        out = np.full(len(points), np.inf)
        i = idx[ok]
        out[ok] = self.values[i[:, 0], i[:, 1], i[:, 2]].astype(np.float64)
        return out

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {"origin": self.origin, "pitch": np.asarray(self.pitch), "values": self.values}


_UPPER_CACHE: "weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, UpperGrid]]" = weakref.WeakKeyDictionary()


def upper_grid(mesh: trimesh.Trimesh, upper_fn, key_extra: str = "") -> UpperGrid:
    """:class:`UpperGrid` over ``mesh.bounds`` built with ``upper_fn(points) -> upper bounds``
    (cached in memory and on disk; ``key_extra`` names the triangle set ``upper_fn`` uses)."""
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    key = geometry_key(verts, faces, "upper_grid", UPPER_GRID_PITCH, key_extra)
    hit = _UPPER_CACHE.get(mesh)
    if hit is not None and hit[0] == key:
        return hit[1]
    data = load_cached("upper_grid", key, len(faces))
    if data is not None:
        grid = UpperGrid(data["origin"], float(data["pitch"]), data["values"])
    else:
        lo, hi = mesh.bounds
        grid = UpperGrid.build(upper_fn, lo, hi)
        save_cached("upper_grid", key, len(faces), grid.to_npz_dict())
    _UPPER_CACHE[mesh] = (key, grid)
    return grid


__all__ = [
    "CERTIFIED_VERSION",
    "DIST_TOL",
    "SAMPLE_EDGE",
    "ChainRegions",
    "SurfaceBounds",
    "UpperGrid",
    "upper_grid",
    "chain_regions",
    "WIND_TOL",
    "WindingCap",
    "exact_winding_inside",
    "winding_cap",
    "certified_enabled",
    "geometry_cache_dir",
    "geometry_key",
    "load_cached",
    "save_cached",
    "surface_bounds",
]
