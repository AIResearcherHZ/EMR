"""Certified shortcuts for the exact mesh queries of contact extraction and Eq. 18."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

CERTIFIED_VERSION, DISK_MIN_FACES, CERT_MIN_FACES, LAZY_PAIRS = 3, 200, 64, 65_536
SAMPLE_EDGE, DIST_TOL, WIND_TOL, SOUP_TIE_TOL, UPPER_GRID_PITCH = 5e-4, 1e-7, 1e-8, 0.005, 2e-3
_CHAIN_MIN_PITCH, _CHAIN_MAX_CELLS, _CHAIN_MARGIN_VOXELS, _CHAIN_EDGE_FRACTION, _CHAIN_SAMPLES = (
    2.5e-3,
    1 << 20,
    2,
    0.25,
    4,
)
GEOMETRY_CACHE_SUBDIR, _ENV_SWITCH, _ENV_CACHE = "geometry", "EMR_CERTIFIED_GEOMETRY", "EMR_GEOMETRY_CACHE"
_MIRROR_VEC = np.array([-1.0, 1.0, 1.0], dtype=np.float64)


def certified_enabled() -> bool:
    """False when ``EMR_CERTIFIED_GEOMETRY`` is ``0`` / ``off`` / ``false`` (plain exact code)."""
    return os.environ.get(_ENV_SWITCH, "1").strip().lower() not in ("0", "off", "false", "no")


def geometry_cache_dir() -> Path | None:
    """Disk cache of the per-mesh structures: ``$EMR_GEOMETRY_CACHE`` (``off`` disables), else ``<CACHE_DIR>/geometry``
    (:mod:`extreme_motion_retargeting.paths`).
    """
    if (v := os.environ.get(_ENV_CACHE)) is not None:
        return None if v.strip().lower() in ("", "0", "off", "none", "false") else Path(v)
    from extreme_motion_retargeting.paths import CACHE_DIR

    return CACHE_DIR / GEOMETRY_CACHE_SUBDIR


def _cache_path(kind: str, key: str) -> Path | None:
    return None if (b := geometry_cache_dir()) is None else b / f"{kind}_{key}.npz"


def load_cached(kind: str, key: str, num_faces: int) -> dict[str, np.ndarray] | None:
    """Arrays of a cached structure, or None (no cache, small mesh, missing or unreadable)."""
    if num_faces < DISK_MIN_FACES or (path := _cache_path(kind, key)) is None or not path.is_file():
        return None
    with contextlib.suppress(OSError, ValueError, KeyError), np.load(path) as data:
        return {k: data[k] for k in data.files}
    return None


def save_cached(kind: str, key: str, num_faces: int, arrays: dict[str, np.ndarray]) -> None:
    """Store a structure atomically (best effort: an unwritable cache only costs a rebuild)."""
    if num_faces >= DISK_MIN_FACES and (path := _cache_path(kind, key)) is not None:
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.npz")
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, path)


def geometry_key(vertices: np.ndarray, faces: np.ndarray, *params: Any) -> str:
    """Hash of a mesh and the certificate parameters (with the certificate format version), for cache file names."""
    h = hashlib.sha1(np.ascontiguousarray(vertices, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes() + repr((CERTIFIED_VERSION,) + params).encode())
    return h.hexdigest()[:24]


def _subdivide_large_tris(tri: np.ndarray, max_edge: float, max_splits: int = 3) -> np.ndarray:
    for _ in range(max_splits):
        if not (
            big := np.max([np.linalg.norm(tri[:, (i + 1) % 3] - tri[:, i], axis=1) for i in range(3)], axis=0)
            > max_edge
        ).any():
            break
        keep, t = tri[~big], tri[big]
        m01, m12, m20 = 0.5 * (t[:, 0] + t[:, 1]), 0.5 * (t[:, 1] + t[:, 2]), 0.5 * (t[:, 2] + t[:, 0])
        sub = np.concatenate(
            [
                np.stack([t[:, 0], m01, m20], 1),
                np.stack([m01, t[:, 1], m12], 1),
                np.stack([m20, m12, t[:, 2]], 1),
                np.stack([m01, m12, m20], 1),
            ]
        )
        tri = np.concatenate([keep, sub], 0) if len(keep) else sub
    return tri


def _moments(
    tri: np.ndarray, n_vec: np.ndarray, cent: np.ndarray, starts: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, ...]:
    owner, p_c = (
        np.repeat(np.arange(len(starts), dtype=np.int64), counts),
        np.add.reduceat(cent, starts, axis=0) / counts[:, None],
    )
    d, dc = tri - p_c[owner][:, None, :], cent - p_c[owner]
    R_c, M0 = np.sqrt(np.maximum.reduceat((d * d).sum(-1).max(axis=1), starts)), np.add.reduceat(n_vec, starts, axis=0)
    m1 = np.add.reduceat(dc[:, :, None] * n_vec[:, None, :], starts, axis=0)
    Q6 = np.column_stack(
        [
            m1[:, 0, 0],
            m1[:, 1, 1],
            m1[:, 2, 2],
            m1[:, 0, 1] + m1[:, 1, 0],
            m1[:, 0, 2] + m1[:, 2, 0],
            m1[:, 1, 2] + m1[:, 2, 1],
        ]
    )
    m2 = np.add.reduceat(
        ((9.0 * dc[:, :, None] * dc[:, None, :] + np.einsum("fmi,fmj->fij", d, d)) / 12.0)[:, :, :, None]
        * n_vec[:, None, None, :],
        starts,
        axis=0,
    )
    V2 = 2.0 * np.einsum("ckmk->cm", m2) + np.einsum("ciim->cm", m2)
    O10 = np.column_stack(
        [
            m2[:, 0, 0, 0],
            m2[:, 1, 1, 1],
            m2[:, 2, 2, 2],
            m2[:, 0, 0, 1] + m2[:, 0, 1, 0] + m2[:, 1, 0, 0],
            m2[:, 0, 0, 2] + m2[:, 0, 2, 0] + m2[:, 2, 0, 0],
            m2[:, 1, 1, 0] + m2[:, 1, 0, 1] + m2[:, 0, 1, 1],
            m2[:, 1, 1, 2] + m2[:, 1, 2, 1] + m2[:, 2, 1, 1],
            m2[:, 2, 2, 0] + m2[:, 2, 0, 2] + m2[:, 0, 2, 2],
            m2[:, 2, 2, 1] + m2[:, 2, 1, 2] + m2[:, 1, 2, 2],
            m2[:, 0, 1, 2] + m2[:, 0, 2, 1] + m2[:, 1, 0, 2] + m2[:, 1, 2, 0] + m2[:, 2, 0, 1] + m2[:, 2, 1, 0],
        ]
    )
    return p_c, R_c, M0, m1[:, 0, 0] + m1[:, 1, 1] + m1[:, 2, 2], Q6, V2, O10


def _multipole_chunk(
    q: torch.Tensor,
    p_c: torch.Tensor,
    th2: torch.Tensor,
    M0: torch.Tensor,
    trM1: torch.Tensor,
    Q6: torch.Tensor,
    V2: torch.Tensor,
    O10: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    tri_t: torch.Tensor,
    flag_surface: bool = False,
) -> torch.Tensor:
    inv_4pi = 0.07957747154594767
    rx, ry, rz = p_c[:, 0][None] - q[:, 0:1], p_c[:, 1][None] - q[:, 1:2], p_c[:, 2][None] - q[:, 2:3]
    rx2, ry2, rz2 = rx * rx, ry * ry, rz * rz
    r2 = rx2 + ry2 + rz2
    far = r2 > th2[None]
    inv_r = torch.where(far, torch.rsqrt(r2.clamp_min(1e-24)), torch.zeros_like(r2))
    inv_r2 = inv_r * inv_r
    inv_r3, inv_r5, inv_r7 = inv_r2 * inv_r, inv_r2 * inv_r2 * inv_r, inv_r2 * inv_r2 * inv_r2 * inv_r
    t0 = (rx * M0[:, 0] + ry * M0[:, 1] + rz * M0[:, 2] + trM1) * inv_r3
    t1 = (
        -3.0
        * (
            rx2 * Q6[:, 0]
            + ry2 * Q6[:, 1]
            + rz2 * Q6[:, 2]
            + rx * ry * Q6[:, 3]
            + rx * rz * Q6[:, 4]
            + ry * rz * Q6[:, 5]
        )
        - 1.5 * (rx * V2[:, 0] + ry * V2[:, 1] + rz * V2[:, 2])
    ) * inv_r5
    rM2 = (
        rx2 * rx * O10[:, 0]
        + ry2 * ry * O10[:, 1]
        + rz2 * rz * O10[:, 2]
        + rx2 * ry * O10[:, 3]
        + rx2 * rz * O10[:, 4]
        + ry2 * rx * O10[:, 5]
        + ry2 * rz * O10[:, 6]
        + rz2 * rx * O10[:, 7]
        + rz2 * ry * O10[:, 8]
        + rx * ry * rz * O10[:, 9]
    )
    w = (t0 + t1 + 7.5 * rM2 * inv_r7).sum(dim=1) * inv_4pi
    if (near_idx := (~far).nonzero()).shape[0] > 0:
        np_i, nc_i = near_idx[:, 0], near_idx[:, 1]
        cnts = counts[nc_i]
        p_rep = torch.repeat_interleave(np_i, cnts)
        offs = torch.arange(int(cnts.sum()), dtype=torch.long) - torch.repeat_interleave(
            torch.cumsum(cnts, 0) - cnts, cnts
        )
        t_sel, qp = tri_t[torch.repeat_interleave(starts[nc_i], cnts) + offs], q[p_rep]
        a, b, c = t_sel[:, 0] - qp, t_sel[:, 1] - qp, t_sel[:, 2] - qp
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        num, den = (
            (a * torch.linalg.cross(b, c, dim=-1)).sum(-1),
            la * lb * lc + (a * b).sum(-1) * lc + (a * c).sum(-1) * lb + (b * c).sum(-1) * la,
        )
        ang = 2.0 * torch.atan2(num, den) * inv_4pi
        if flag_surface:
            cut = 1e-8 * (la * lb * lc) + 1e-30
            ang = torch.where((num.abs() <= cut) & (den <= cut), float("nan"), ang)
        w.index_add_(0, p_rep, ang)
    return w


class FastWindingSoup:
    """Approximate generalized winding number of a triangle soup: a 2nd-order multipole (Barnes-Hut) sum over a grid of
    face clusters, exact near the surface.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, grid_div: float = 20.0) -> None:
        self.verts, self.faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
        if not len(self.faces):
            self.C = 0
            return
        tri, lo, hi = self.verts[self.faces], self.verts.min(axis=0), self.verts.max(axis=0)
        rt0 = np.sqrt(((tri - tri.mean(axis=1)[:, None]) ** 2).sum(-1).max(axis=1))
        pitch = max(max(float((hi - lo).max()), 1e-6) / float(grid_div), float(np.median(rt0)) * 2.0, 1e-4)
        tri = _subdivide_large_tris(tri, max_edge=1.8 * pitch, max_splits=3)
        n_vec, cent = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri.mean(axis=1)
        ijk, rt = (
            np.maximum(0, np.floor((cent - lo) / pitch).astype(np.int64)),
            np.sqrt(((tri - cent[:, None]) ** 2).sum(-1).max(axis=1)),
        )
        code = ((ijk[:, 0] * 2048 + ijk[:, 1]) * 2048 + ijk[:, 2]) * 2 + (rt > 1.6 * pitch).astype(np.int64)
        order = np.argsort(code, kind="stable")
        tri, n_vec, cent, s_code = np.ascontiguousarray(tri[order]), n_vec[order], cent[order], code[order]
        starts = np.flatnonzero(np.r_[True, s_code[1:] != s_code[:-1]])
        counts = np.diff(np.r_[starts, len(tri)])
        p_c, self.R_c, M0, trM1, Q6, V2, O10 = _moments(tri, n_vec, cent, starts, counts)
        self.C, self.starts, self.counts = (
            len(starts),
            torch.as_tensor(starts, dtype=torch.long),
            torch.as_tensor(counts, dtype=torch.long),
        )
        self.tri_t, self.p_c, self.M0, self.trM1, self.Q6, self.V2, self.O10 = (
            torch.as_tensor(x, dtype=torch.float64) for x in (tri, p_c, M0, trM1, Q6, V2, O10)
        )

    def _winding_raw(self, points: np.ndarray, beta: float = 2.2, flag_surface: bool = False) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(pts) or self.C == 0:
            return np.zeros(len(pts), dtype=np.float64)
        pts_t, th2, out = (
            torch.as_tensor(np.ascontiguousarray(pts), dtype=torch.float64),
            torch.as_tensor((float(beta) * self.R_c) ** 2, dtype=torch.float64),
            torch.empty(len(pts), dtype=torch.float64),
        )
        for s in range(0, len(pts), 256):
            out[s : s + 256] = _multipole_chunk(
                pts_t[s : s + 256],
                self.p_c,
                th2,
                self.M0,
                self.trM1,
                self.Q6,
                self.V2,
                self.O10,
                self.starts,
                self.counts,
                self.tri_t,
                flag_surface=flag_surface,
            )
        return out.numpy()

    def winding(self, points: np.ndarray, beta: float = 2.2) -> np.ndarray:
        """Winding number at ``points`` (far clusters by their multipole once more than ``beta`` cluster radii away)."""
        return self._winding_raw(points, beta=beta, flag_surface=False)

    def decide(self, points: np.ndarray, tol: float = SOUP_TIE_TOL, flag_surface: bool = False) -> np.ndarray:
        """Per point: 1 inside, 0 outside, -1 undecided (winding within ``tol`` of 0.5)."""
        w = self._winding_raw(points, flag_surface=flag_surface)
        return np.where(np.isnan(w) | (np.abs(w - 0.5) <= tol), -1, np.where(w > 0.5, 1, 0)).astype(np.int8)

    def inside(self, points: np.ndarray, tol: float = SOUP_TIE_TOL) -> np.ndarray:
        """Inside test: :meth:`decide`, with the undecided points settled by the exact winding sum."""
        from extreme_motion_retargeting.geometry.mesh import _winding_number_np

        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        dec = self.decide(pts, tol=tol)
        out = dec == 1
        if len(todo := np.flatnonzero(dec < 0)):
            out[todo] = _winding_number_np(pts[todo], self.verts, self.faces) > 0.5
        return out


class SurfaceBounds:
    """Conservative bounds of the unsigned distance from points to a triangle mesh."""

    def __init__(self, samples: np.ndarray, cover: float, slack: float = 0.0) -> None:
        self.samples = np.asarray(samples, dtype=np.float64)
        self.cover, self.slack, self.tree = float(cover), float(slack), cKDTree(self.samples)

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, edge: float = SAMPLE_EDGE) -> SurfaceBounds:
        from extreme_motion_retargeting.geometry.mesh import surface_cover_set

        exact, longest = surface_cover_set(
            np.asarray(vertices, np.float64), np.asarray(faces, np.int64), max_edge=edge, max_iter=64
        )
        exact = np.unique(exact, axis=0)
        origin = exact.min(axis=0)
        offsets = (exact - origin).astype(np.float32)
        rounded = origin + offsets.astype(np.float64)
        out = cls(
            rounded, longest / math.sqrt(3.0), float(np.linalg.norm(rounded - exact, axis=1).max()) * (1.0 + 1e-6)
        )
        out._origin, out._offsets = origin, offsets
        return out

    def bounds(self, points: np.ndarray, reach: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(lower[P], upper[P])`` with ``lower <= distance <= upper`` (both padded by DIST_TOL)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            return np.zeros(0), np.zeros(0)
        pad = self.slack + DIST_TOL
        if reach is None:
            d, _ = self.tree.query(points)
            return np.maximum(d - self.cover - pad, 0.0), d + pad
        d, _ = self.tree.query(points, distance_upper_bound=float(reach))
        far = ~np.isfinite(d)
        return np.maximum(np.where(far, reach - self.cover - pad, d - self.cover - pad), 0.0), np.where(
            far, np.inf, d + pad
        )

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        origin = getattr(self, "_origin", self.samples.min(axis=0))
        return {
            "origin": origin,
            "offsets": getattr(self, "_offsets", (self.samples - origin).astype(np.float32)),
            "cover": np.asarray(self.cover),
            "slack": np.asarray(self.slack),
        }

    @classmethod
    def from_npz_dict(cls, data: dict[str, np.ndarray]) -> SurfaceBounds:
        origin, offsets = np.asarray(data["origin"], dtype=np.float64), np.asarray(data["offsets"], dtype=np.float32)
        out = cls(origin + offsets.astype(np.float64), float(data["cover"]), float(data["slack"]))
        out._origin, out._offsets = origin, offsets
        return out


class WindingCap:
    """Fan cap of the net boundary of a triangle mesh (see the module docstring)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        verts, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
        used = verts[np.unique(faces)] if len(faces) else verts[:0]
        self.lower, self.upper = (used.min(axis=0), used.max(axis=0)) if len(used) else (np.zeros(3), np.zeros(3))
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        uk, inv = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
        net = np.zeros(len(uk), dtype=np.int64)
        np.add.at(net, inv.reshape(-1), np.where(e[:, 0] < e[:, 1], 1, -1))
        nz = np.flatnonzero(net)
        rep = np.abs(net[nz])
        a, b = (
            np.where(net[nz] > 0, uk[nz, 0], uk[nz, 1]).repeat(rep),
            np.where(net[nz] > 0, uk[nz, 1], uk[nz, 0]).repeat(rep),
        )
        self.num_boundary_edges, self._soup = int(len(a)), None
        self.cap_vertices, self.cap_faces = (
            (
                np.concatenate([verts, verts[np.unique(np.concatenate([a, b]))].mean(axis=0)[None]]),
                np.stack([np.full(len(a), len(verts)), a, b], axis=1),
            )
            if len(a)
            else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        )

    def outside_box(self, points: np.ndarray) -> np.ndarray:
        """Bool ``[P]``: strictly outside the bounding box of the mesh (and of the cap)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        return np.any((points < self.lower) | (points > self.upper), axis=1)

    def winding_and_tol(self, points: np.ndarray) -> tuple[np.ndarray, float]:
        """Winding number of the cap at ``points`` and its error bound: the exact sum for small caps, the multipole soup
        otherwise.
        """
        from extreme_motion_retargeting.geometry.mesh import _winding_number_np

        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(self.cap_faces):
            return np.zeros(len(points)), WIND_TOL
        if len(self.cap_faces) * len(points) < 200_000 or len(self.cap_faces) < 48:
            return _winding_number_np(points, self.cap_vertices, self.cap_faces), WIND_TOL
        if self._soup is None:
            self._soup = FastWindingSoup(self.cap_vertices, self.cap_faces, grid_div=6)
        return self._soup.winding(points), SOUP_TIE_TOL

    def decide(self, points: np.ndarray) -> np.ndarray:
        """``int8 [P]`` for points outside the box: 1 / 0 the exact sum's ``> 0.5``, -1 undecided."""
        from extreme_motion_retargeting.geometry.mesh import _winding_number_np

        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(self.cap_faces):
            return np.zeros(len(points), dtype=np.int8)
        w, tol = self.winding_and_tol(points)
        out, amb = np.where(w > 0.5, 1, 0).astype(np.int8), np.flatnonzero(np.abs(w - 0.5) <= tol)
        if len(amb) and tol > WIND_TOL:
            w_ex = _winding_number_np(points[amb], self.cap_vertices, self.cap_faces)
            out[amb] = np.where(np.abs(w_ex - 0.5) <= WIND_TOL, -1, np.where(w_ex > 0.5, 1, 0)).astype(np.int8)
        elif len(amb):
            out[amb] = -1
        return out


class ChainRegions:
    """Integer winding regions of mesh minus its boundary cap (see the module docstring)."""

    def __init__(
        self,
        origin: np.ndarray,
        pitch: float,
        labels: np.ndarray,
        n: np.ndarray,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> None:
        self.origin, self.pitch, self.labels, self.n = (
            np.asarray(origin, dtype=np.float64),
            float(pitch),
            np.asarray(labels, dtype=np.int32),
            np.asarray(n, dtype=np.int64),
        )
        self.vertices, self.faces, self._soup = (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int64),
            None,
        )

    @classmethod
    def build(cls, mesh: trimesh.Trimesh, cap: WindingCap, stream: bool = True) -> ChainRegions:
        """``stream`` False collects all cover points before marking the band (the same band; tests)."""
        from scipy import ndimage
        from extreme_motion_retargeting.geometry.mesh import (
            SUBDIVIDE_FACE_BUDGET,
            surface_cover_batches,
            surface_cover_set,
            uniform_subdivision_faces,
        )

        verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
        cv, chain_f = (
            (cap.cap_vertices, np.concatenate([faces, cap.cap_faces[:, [0, 2, 1]]]))
            if len(cap.cap_faces)
            else (verts, faces)
        )
        used_v = cv[np.unique(chain_f)] if len(chain_f) else cv[:1]
        lo, ext, pitch = used_v.min(axis=0), used_v.max(axis=0) - used_v.min(axis=0), _CHAIN_MIN_PITCH
        while np.prod(np.ceil(ext / pitch) + 2 * _CHAIN_MARGIN_VOXELS + 1) > _CHAIN_MAX_CELLS:
            pitch *= 1.25
        origin, shape, max_edge = (
            lo - _CHAIN_MARGIN_VOXELS * pitch,
            np.ceil(ext / pitch).astype(np.int64) + 2 * _CHAIN_MARGIN_VOXELS + 1,
            _CHAIN_EDGE_FRACTION * pitch,
        )
        if stream and uniform_subdivision_faces(cv, chain_f, max_edge) > SUBDIVIDE_FACE_BUDGET:
            edge, batches = (
                max_edge,
                (sub_v[used] for sub_v, used, _ in surface_cover_batches(cv, chain_f, max_edge, max_iter=64)),
            )
        else:
            pts, edge = surface_cover_set(cv, chain_f, max_edge=max_edge, max_iter=64)
            batches = iter([pts])
        r, band = edge / math.sqrt(3.0) / pitch + 1e-9, np.zeros(tuple(shape), dtype=bool)
        for pts in batches:
            for k in range(0, len(pts), 1 << 20):
                rel = (pts[k : k + (1 << 20)] - origin) / pitch
                lo_i, hi_i = (
                    np.clip(np.floor(rel - r + 0.5).astype(np.int64), 0, shape - 1),
                    np.clip(np.floor(rel + r + 0.5).astype(np.int64), 0, shape - 1),
                )
                for dx in (lo_i[:, 0], hi_i[:, 0]):
                    for dy in (lo_i[:, 1], hi_i[:, 1]):
                        for dz in (lo_i[:, 2], hi_i[:, 2]):
                            band[dx, dy, dz] = True
        labels, count = ndimage.label(~band)
        n, soup = np.full(count + 1, np.iinfo(np.int64).min, dtype=np.int64), FastWindingSoup(verts, faces)
        if count:
            flat = labels.reshape(-1)
            order = np.argsort(flat, kind="stable")
            starts, rng, picks, owner = (
                np.searchsorted(flat[order], np.arange(count + 2)),
                np.random.default_rng(0),
                [],
                [],
            )
            for k in range(1, count + 1):
                members = order[starts[k] : starts[k + 1]]
                take = members if len(members) <= _CHAIN_SAMPLES else rng.choice(members, _CHAIN_SAMPLES, replace=False)
                picks.append(take)
                owner.append(np.full(len(take), k))
            picks_a, owner_a = np.concatenate(picks), np.concatenate(owner)
            centres = origin + pitch * np.stack(np.unravel_index(picks_a, labels.shape), axis=1)
            val = soup.winding(centres) - cap.winding_and_tol(centres)[0]
            k_int, good = np.rint(val).astype(np.int64), np.abs(val - np.rint(val)) < 2e-2
            for k in range(1, count + 1):
                sel = owner_a == k
                if good[sel].all() and len(np.unique(k_int[sel])) == 1:
                    n[k] = k_int[sel][0]
        out = cls(origin, pitch, labels, n, verts, faces)
        out._soup = soup
        return out

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {
            "origin": self.origin,
            "pitch": np.asarray(self.pitch),
            "labels": self.labels,
            "n": self.n,
            "vertices": self.vertices,
            "faces": self.faces,
        }

    @classmethod
    def from_npz_dict(cls, d: dict[str, np.ndarray]) -> ChainRegions:
        return cls(d["origin"], float(d["pitch"]), d["labels"], d["n"], d["vertices"], d["faces"])

    def decide(self, points: np.ndarray, cap: WindingCap) -> np.ndarray:
        """``int8 [P]``: the exact sum's ``> 0.5`` for points the regions certify, else -1."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(points), -1, dtype=np.int8)
        if not len(points):
            return out
        idx, shape, unknown = (
            np.rint((points - self.origin) / self.pitch).astype(np.int64),
            np.asarray(self.labels.shape),
            np.iinfo(np.int64).min,
        )
        ok, n = np.all((idx >= 0) & (idx < shape), axis=1), np.full(len(idx), unknown, dtype=np.int64)
        if ok.any():
            n[ok] = self.n[self.labels[idx[ok, 0], idx[ok, 1], idx[ok, 2]]]
        if len(direct := np.flatnonzero(n != unknown)):
            wcap, tol = cap.winding_and_tol(points[direct])
            w = wcap + n[direct]
            out[direct] = np.where(np.abs(w - 0.5) <= tol, -1, np.where(w > 0.5, 1, 0)).astype(np.int8)
        if len(band := np.flatnonzero(n == unknown)):
            if self._soup is None:
                self._soup = FastWindingSoup(self.vertices, self.faces)
            out[band] = self._soup.decide(points[band], flag_surface=True)
        return out


class UpperGrid:
    """Cell-wise upper bound of the distance to a triangle set over a box (Eq. 18 ordering)."""

    def __init__(self, origin: np.ndarray, pitch: float, values: np.ndarray) -> None:
        self.origin, self.pitch, self.values = (
            np.asarray(origin, dtype=np.float64),
            float(pitch),
            np.asarray(values, dtype=np.float32),
        )

    @classmethod
    def build(cls, upper_fn, lower: np.ndarray, upper: np.ndarray, pitch: float = UPPER_GRID_PITCH) -> UpperGrid:
        lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
        shape = np.maximum(np.ceil((upper - lower) / pitch).astype(np.int64), 1)
        centres = lower + pitch * (
            np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1).reshape(-1, 3) + 0.5
        )
        val = np.asarray(upper_fn(centres), dtype=np.float64) + pitch * math.sqrt(3.0) / 2.0 + DIST_TOL
        v32 = val.astype(np.float32)
        return cls(
            lower,
            pitch,
            np.where(v32.astype(np.float64) < val, np.nextafter(v32, np.float32(np.inf)), v32).reshape(tuple(shape)),
        )

    def __call__(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        idx, shape = np.floor((points - self.origin) / self.pitch).astype(np.int64), np.asarray(self.values.shape)
        idx = np.where(idx == shape, shape - 1, idx)
        ok, out = np.all((idx >= 0) & (idx < shape), axis=1), np.full(len(points), np.inf)
        out[ok] = self.values[idx[ok, 0], idx[ok, 1], idx[ok, 2]].astype(np.float64)
        return out

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return {"origin": self.origin, "pitch": np.asarray(self.pitch), "values": self.values}


_SOUP_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, FastWindingSoup]] = weakref.WeakKeyDictionary()
_BOUNDS_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, dict[float, tuple[str, SurfaceBounds]]] = (
    weakref.WeakKeyDictionary()
)
_CAP_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, WindingCap]] = weakref.WeakKeyDictionary()
_BRUTE_PAIRS: weakref.WeakKeyDictionary[trimesh.Trimesh, int] = weakref.WeakKeyDictionary()
_CHAIN_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, ChainRegions]] = weakref.WeakKeyDictionary()
_CHAIN_SMALL: dict[str, ChainRegions] = {}
_CHAIN_KEYS: weakref.WeakKeyDictionary[trimesh.Trimesh, str] = weakref.WeakKeyDictionary()
_UPPER_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, UpperGrid]] = weakref.WeakKeyDictionary()


def fast_winding_soup(mesh: trimesh.Trimesh) -> FastWindingSoup:
    """:class:`FastWindingSoup` of ``mesh`` (cached in memory per mesh)."""
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    key = geometry_key(verts, faces, "fast_soup")
    if (hit := _SOUP_CACHE.get(mesh)) is None or hit[0] != key:
        hit = _SOUP_CACHE[mesh] = (key, FastWindingSoup(verts, faces))
    return hit[1]


def surface_bounds(mesh: trimesh.Trimesh, edge: float = SAMPLE_EDGE) -> SurfaceBounds:
    """:class:`SurfaceBounds` of all faces of ``mesh`` (cached in memory and on disk)."""
    edge_f, verts, faces = (
        float(edge),
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )
    key, per_mesh = geometry_key(verts, faces, "surface_bounds", edge_f), _BOUNDS_CACHE.setdefault(mesh, {})
    if edge_f in per_mesh and per_mesh[edge_f][0] == key:
        return per_mesh[edge_f][1]
    if (data := load_cached("surface_bounds", key, len(faces))) is not None:
        sb = SurfaceBounds.from_npz_dict(data)
    elif (src := getattr(mesh, "_emr_mirror_of", None)) is not None:
        src_sb = surface_bounds(src, edge_f)
        sb = SurfaceBounds(src_sb.samples * _MIRROR_VEC, src_sb.cover, src_sb.slack)
    else:
        sb = SurfaceBounds.build(verts, faces, edge_f)
        save_cached("surface_bounds", key, len(faces), sb.to_npz_dict())
    per_mesh[edge_f] = (key, sb)
    return sb


def winding_cap(mesh: trimesh.Trimesh) -> WindingCap:
    """:class:`WindingCap` of ``mesh`` (cached in memory; cheap to build)."""
    key = geometry_key(np.asarray(mesh.vertices), np.asarray(mesh.faces), "winding_cap")
    if (hit := _CAP_CACHE.get(mesh)) is None or hit[0] != key:
        hit = _CAP_CACHE[mesh] = (key, WindingCap(mesh.vertices, mesh.faces))
    return hit[1]


def _chain_key(verts: np.ndarray, faces: np.ndarray) -> str:
    return geometry_key(
        verts, faces, "chain_regions", _CHAIN_MIN_PITCH, _CHAIN_MAX_CELLS, _CHAIN_MARGIN_VOXELS, _CHAIN_EDGE_FRACTION
    )


def _chain_ready(mesh: trimesh.Trimesh, verts: np.ndarray, faces: np.ndarray) -> bool:
    if mesh in _CHAIN_CACHE or ((src := getattr(mesh, "_emr_mirror_of", None)) is not None and src in _CHAIN_CACHE):
        return True
    key = _CHAIN_KEYS.get(mesh) or _CHAIN_KEYS.setdefault(mesh, _chain_key(verts, faces))
    return key in _CHAIN_SMALL or (
        len(faces) >= DISK_MIN_FACES and (path := _cache_path("chain_regions", key)) is not None and path.is_file()
    )


def chain_regions(mesh: trimesh.Trimesh) -> ChainRegions:
    """:class:`ChainRegions` of ``mesh`` (cached in memory and on disk)."""
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    key = _chain_key(verts, faces)
    if (hit := _CHAIN_CACHE.get(mesh)) is not None and hit[0] == key:
        return hit[1]
    if (reg := _CHAIN_SMALL.get(key)) is None:
        data = load_cached("chain_regions", key, len(faces))
        reg = ChainRegions.from_npz_dict(data) if data is not None else ChainRegions.build(mesh, winding_cap(mesh))
        if data is None:
            save_cached("chain_regions", key, len(faces), reg.to_npz_dict())
        if len(faces) < DISK_MIN_FACES:
            _CHAIN_SMALL[key] = reg
    _CHAIN_CACHE[mesh] = (key, reg)
    return reg


def exact_winding_inside(points: np.ndarray, mesh: trimesh.Trimesh, device: str = "cpu") -> np.ndarray:
    """``winding_number(points) > 0.5`` of the exact per-face sum, with the :class:`WindingCap` shortcut outside the
    bounding box and :class:`ChainRegions` inside it (when certified geometry is enabled); points neither certifies get
    the exact sum.
    """
    from extreme_motion_retargeting.geometry.mesh import _winding_number_np

    points, verts, faces = (
        np.asarray(points, dtype=np.float64).reshape(-1, 3),
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int64),
    )
    if not len(points):
        return np.zeros(0, dtype=bool)
    use = False
    if certified_enabled() and device == "cpu":
        spent = _BRUTE_PAIRS.get(mesh, 0)
        use = len(faces) >= CERT_MIN_FACES or spent >= LAZY_PAIRS or _chain_ready(mesh, verts, faces)
        if not use:
            _BRUTE_PAIRS[mesh] = spent + len(points) * len(faces)
    if not use:
        return _winding_number_np(points, verts, faces, device) > 0.5
    target = src if (src := getattr(mesh, "_emr_mirror_of", None)) is not None else mesh
    q = points * _MIRROR_VEC if target is not mesh else points
    cap, dec = winding_cap(target), np.full(len(q), -1, dtype=np.int8)
    if len(far := np.flatnonzero(cap.outside_box(q))):
        dec[far] = cap.decide(q[far])
    if len(inner := np.flatnonzero(dec < 0)):
        dec[inner] = chain_regions(target).decide(q[inner], cap)
    out = dec == 1
    if len(todo := np.flatnonzero(dec < 0)):
        out[todo] = _winding_number_np(points[todo], verts, faces, device) > 0.5
    return out


def upper_grid(mesh: trimesh.Trimesh, upper_fn, key_extra: str = "") -> UpperGrid:
    """:class:`UpperGrid` over ``mesh.bounds`` built with ``upper_fn(points) -> upper bounds`` (cached in memory and on
    disk; ``key_extra`` names the triangle set ``upper_fn`` uses).
    """
    verts, faces = np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)
    key = geometry_key(verts, faces, "upper_grid", UPPER_GRID_PITCH, key_extra)
    if (hit := _UPPER_CACHE.get(mesh)) is not None and hit[0] == key:
        return hit[1]
    data = load_cached("upper_grid", key, len(faces))
    grid = (
        UpperGrid(data["origin"], float(data["pitch"]), data["values"])
        if data is not None
        else UpperGrid.build(upper_fn, *mesh.bounds)
    )
    if data is None:
        save_cached("upper_grid", key, len(faces), grid.to_npz_dict())
    _UPPER_CACHE[mesh] = (key, grid)
    return grid


__all__ = [
    "CERTIFIED_VERSION",
    "DIST_TOL",
    "FastWindingSoup",
    "SAMPLE_EDGE",
    "ChainRegions",
    "SurfaceBounds",
    "UpperGrid",
    "WIND_TOL",
    "WindingCap",
    "certified_enabled",
    "chain_regions",
    "exact_winding_inside",
    "fast_winding_soup",
    "geometry_cache_dir",
    "geometry_key",
    "load_cached",
    "save_cached",
    "surface_bounds",
    "upper_grid",
    "winding_cap",
]
