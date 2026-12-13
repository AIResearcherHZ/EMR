"""Static terrain: heightfields and their signed distance (numpy and JAX).

:class:`Heightfield` is PARC's terrain record (``MSTerrainData``): heights ``hf [nx, ny]`` (m) at the grid points
``min_point + (i, j) * dx``. Its surface is the triangle mesh human-humanoid-tools writes as ``<clip>_terrain.obj``:
two triangles per cell, ``(v00, v10, v11)`` and ``(v00, v11, v01)`` (``vab`` the vertex ``(i + a, j + b)``), so
:meth:`Heightfield.height` interpolates linearly on those triangles and :meth:`Heightfield.mesh` is that OBJ. The
solid terrain is everything below the surface.

Signed distance (:func:`terrain_sdf`, numpy or JAX): for a point ``p`` the exact Euclidean distance to the surface
triangles of a window of ``(2 window + 1)^2`` cells around ``p`` (the cell under it and ``window`` cells on each
side), negative below the surface. Within ``window`` cells of a point this is the exact distance to the mesh, so a
point near a box wall sees the wall and not only the floor below it; farther surfaces are not seen (the value then
overestimates, which only matters for points already that far away). The gradient is the unit direction from the
closest surface point (the face normal on the surface). Points beyond the grid are evaluated at the nearest grid
point (the border is the capture floor). The solver passes the heightfield as data (:func:`pack_heightfield`,
padded to a bucket shape), so one compiled program serves every clip of that bucket.
:func:`required_sdf_window` gives the window a query of a given reach needs (a sphere larger than one cell must
not use ``window = 1``).

Planar patches (:func:`segment_terrain`, numpy, once per clip): the grid cells are split into *support* cells (both
triangles tilted less than ``steep_deg``: floor, tops, slopes) and *steep* cells (the one-cell ramps a heightfield
makes of every vertical wall). Support cells are grown into planar patches (neighbours whose normals agree within
``normal_tol_deg`` and whose planes agree within ``offset_tol``), each with a least-squares plane; steep cells are
grouped by their horizontal direction into wall patches with a horizontal normal. A :class:`TerrainPatch` is a
``floor`` (level, at the floor height), a ``support`` (level, raised), a ``slope`` (tilted more than 5 deg), a
``beam`` (a raised support at most ``beam_max_width_cells`` wide, with its centre line) or a ``wall``. The mesh edges
between two patches that meet in a convex dihedral (box rims, ridges, outer wall corners) are sampled every
``edge_spacing`` (:attr:`TerrainSegmentation.convex_edges`: points of the terrain mesh itself, so their signed
distance is 0); grid vertices where convex edges of several patch pairs meet are the corners.
:func:`audit_human_terrain_misfit` measures how well a human motion agrees with its terrain per terrain class.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PAD_BUCKET = 512  # packed heightfields are padded to multiples of this many grid points per axis (one shape for
# all hhtools clips, up to 139 x 424: one compiled program per process; the signed distance reads a window only)
PLANAR_TOL_DEG = 8.0  # neighbouring cells whose normals agree within this are one planar patch (segment_terrain)
STEEP_DEG = 50.0  # a surface tilted this much or more is steep, not a support (segment_terrain's cell classes)
PLANAR_OFFSET = 0.015  # m: a surface within this of a plane lies in it (segment_terrain's patch growing)
# a face whose normal is this close to horizontal is a wall (n_z below it: tilted more than 72.5 deg); a smooth surface
# between STEEP_DEG and that tilt (the upper part of a curved ramp) is a steep slope, on which a sole bears
WALL_NZ = 0.30


@dataclass
class Heightfield:
    """A heightfield: ``hf[i, j]`` is the terrain height (m) at ``min_point + (i, j) * dx``."""

    hf: np.ndarray
    min_point: np.ndarray
    dx: float

    def __post_init__(self) -> None:
        self.hf = np.asarray(self.hf, dtype=np.float64)
        self.min_point = np.asarray(self.min_point, dtype=np.float64).reshape(2)
        self.dx = float(self.dx)
        if self.hf.ndim != 2 or min(self.hf.shape) < 2 or not self.dx > 0 or not np.isfinite(self.hf).all():
            raise ValueError(f"a heightfield needs a finite [nx >= 2, ny >= 2] grid and dx > 0, got {self.hf.shape}")

    @classmethod
    def from_ms_terrain_data(cls, d: dict[str, Any]) -> Heightfield:
        """From PARC's ``terrain_data`` dict (``hf``, ``min_point``, ``dx``)."""
        return cls(d["hf"], d["min_point"], float(np.asarray(d["dx"]).item()))

    @classmethod
    def flat(
        cls, center: Sequence[float] = (0.0, 0.0), half: float = 5.0, z: float = 0.0, dx: float = 0.25
    ) -> Heightfield:
        """A flat square of half size ``half`` (m) at height ``z``."""
        n = int(round(2 * half / dx)) + 1
        return cls(np.full((n, n), float(z)), np.asarray(center, dtype=np.float64) - half, dx)

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.hf.shape[0]), int(self.hf.shape[1]))

    @property
    def max_point(self) -> np.ndarray:
        return self.min_point + (np.asarray(self.shape) - 1) * self.dx

    def grid_points(self) -> np.ndarray:
        """``[nx, ny, 3]`` the surface vertices."""
        xs = self.min_point[0] + np.arange(self.shape[0]) * self.dx
        ys = self.min_point[1] + np.arange(self.shape[1]) * self.dx
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        return np.stack([gx, gy, self.hf], axis=-1)

    def floor_level(self) -> float:
        """The floor height: the median of the outermost ring of grid points (obstacles stay off the border)."""
        h = self.hf
        return float(np.median(np.concatenate([h[0], h[-1], h[1:-1, 0], h[1:-1, -1]])))

    def grid_meta(self) -> np.ndarray:
        """``[min_x, min_y, dx, nx, ny]``: the grid of :func:`terrain_sdf`'s heights."""
        return np.array([*self.min_point, self.dx, *self.shape], dtype=np.float64)

    def height(self, xy: np.ndarray) -> np.ndarray:
        """Surface height ``[...]`` at ``xy [..., 2]`` (beyond the grid: at the nearest grid point)."""
        xy = np.asarray(xy, dtype=np.float64)
        return surface_height(np, xy.reshape(-1, 2), self.hf, self.grid_meta()).reshape(xy.shape[:-1])

    def normal(self, xy: np.ndarray) -> np.ndarray:
        """Unit upward normal ``[..., 3]`` of the surface triangle under ``xy [..., 2]`` (the triangle
        :meth:`height` interpolates on; beyond the grid: the border triangle's)."""
        xy = np.asarray(xy, dtype=np.float64)
        return surface_normal(np, xy.reshape(-1, 2), self.hf, self.grid_meta()).reshape((*xy.shape[:-1], 3))

    def clearance(self, points: np.ndarray) -> np.ndarray:
        """Height ``[...]`` of points ``[..., 3]`` above the surface (vertical, m)."""
        p = np.asarray(points, dtype=np.float64)
        return p[..., 2] - self.height(p[..., :2])

    def sdf(self, points: np.ndarray, window: int = 2, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance ``[...]`` and its unit gradient ``[..., 3]`` of points ``[..., 3]`` (see the module)."""
        p = np.asarray(points, dtype=np.float64)
        flat = p.reshape(-1, 3)
        phi, nrm = np.empty(len(flat)), np.empty((len(flat), 3))
        meta = self.grid_meta()
        for s in range(0, len(flat), chunk):
            phi[s : s + chunk], nrm[s : s + chunk] = terrain_sdf(np, flat[s : s + chunk], self.hf, meta, window)
        return phi.reshape(p.shape[:-1]), nrm.reshape(p.shape)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """``(vertices [nx * ny, 3], faces [2 (nx - 1)(ny - 1), 3])``: the surface triangles (vertex ``i * ny + j``;
        the ``<clip>_terrain.obj`` of human-humanoid-tools up to the face order)."""
        nx, ny = self.shape
        ix, iy = np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij")
        v00, v01 = (ix * ny + iy).ravel(), (ix * ny + iy + 1).ravel()
        v10, v11 = ((ix + 1) * ny + iy).ravel(), ((ix + 1) * ny + iy + 1).ravel()
        faces = np.concatenate([np.stack([v00, v10, v11], -1), np.stack([v00, v11, v01], -1)])
        return self.grid_points().reshape(-1, 3), faces.astype(np.int64)

    def scaled(self, scale: float) -> Heightfield:
        """The heightfield scaled by ``scale`` about the origin in x, y and z (the floor z = 0 stays)."""
        s = float(scale)
        return Heightfield(self.hf * s, self.min_point * s, self.dx * s)

    def shifted(self, offset: Sequence[float]) -> Heightfield:
        """The heightfield moved by ``offset`` ``(x, y, z)`` (m)."""
        o = np.asarray(offset, dtype=np.float64).reshape(3)
        return Heightfield(self.hf + o[2], self.min_point + o[:2], self.dx)

    def to_dict(self) -> dict[str, np.ndarray]:
        """Arrays to store with a result (``terrain_hf``, ``terrain_min_point``, ``terrain_dx``)."""
        return {
            "terrain_hf": self.hf,
            "terrain_min_point": self.min_point,
            "terrain_dx": np.asarray(self.dx, dtype=np.float64),
        }

    @classmethod
    def from_dict(cls, d: Any) -> Heightfield | None:
        """Inverse of :meth:`to_dict` (None when ``d`` has no heightfield)."""
        if "terrain_hf" not in d:
            return None
        return cls(np.asarray(d["terrain_hf"]), np.asarray(d["terrain_min_point"]), float(np.asarray(d["terrain_dx"])))


def read_obj_mesh(path: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices [V, 3], faces [F, 3])`` of a triangle OBJ (``v`` and ``f`` lines; polygons fanned)."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
                faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3), np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def heightfield_from_mesh(vertices: np.ndarray, dx: float | None = None) -> Heightfield:
    """The heightfield of a mesh whose vertices fill a regular xy grid (hhtools' ``<clip>_terrain.obj``)."""
    v = np.asarray(vertices, dtype=np.float64)
    xs, ys = np.unique(np.round(v[:, 0], 6)), np.unique(np.round(v[:, 1], 6))
    dx = float(np.median(np.diff(xs))) if dx is None else float(dx)
    ix = np.rint((v[:, 0] - xs[0]) / dx).astype(np.int64)
    iy = np.rint((v[:, 1] - ys[0]) / dx).astype(np.int64)
    hf = np.full((ix.max() + 1, iy.max() + 1), np.nan)
    hf[ix, iy] = v[:, 2]
    if np.isnan(hf).any():
        raise ValueError("the mesh vertices do not fill a regular grid")
    return Heightfield(hf, np.array([xs[0], ys[0]]), dx)


def pack_heightfield(
    hf: Heightfield | None, shape: tuple[int, int] | None = None, window: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """``(heights [NX, NY], meta [5])`` for :func:`terrain_sdf` in the solver: the heights padded (edge values) to
    ``shape`` (default: each axis rounded up to :data:`PAD_BUCKET`), so clips of similar size share one compiled
    program. None packs a flat floor at z = 0. Grids narrower than the SDF window are widened with their edge."""
    hf = Heightfield.flat() if hf is None else hf
    need = 2 * int(window) + 2
    if min(hf.shape) < need:
        hf = Heightfield(
            np.pad(hf.hf, ((0, max(need - hf.shape[0], 0)), (0, max(need - hf.shape[1], 0))), mode="edge"),
            hf.min_point,
            hf.dx,
        )
    nx, ny = hf.shape
    if shape is None:
        shape = (-(-nx // PAD_BUCKET) * PAD_BUCKET, -(-ny // PAD_BUCKET) * PAD_BUCKET)
    if shape[0] < nx or shape[1] < ny:
        raise ValueError(f"heightfield {hf.shape} does not fit {shape}")
    return np.pad(hf.hf, ((0, shape[0] - nx), (0, shape[1] - ny)), mode="edge"), hf.grid_meta()


def _as_int(xp: Any, x: Any) -> Any:
    return x.astype(np.int64) if xp is np else x.astype(xp.int32)


def surface_height(xp: Any, xy: Any, heights: Any, meta: Any) -> Any:
    """Surface height ``[P]`` at ``xy [P, 2]`` (numpy or JAX; ``heights`` and ``meta`` as :func:`terrain_sdf`)."""
    nx, ny = _as_int(xp, meta[3]), _as_int(xp, meta[4])
    f = (xy - meta[:2]) / meta[2]
    fx = xp.clip(f[:, 0], 0.0, nx - 1.0)
    fy = xp.clip(f[:, 1], 0.0, ny - 1.0)
    ix = xp.clip(_as_int(xp, xp.floor(fx)), 0, nx - 2)
    iy = xp.clip(_as_int(xp, xp.floor(fy)), 0, ny - 2)
    u, v = fx - ix, fy - iy
    h00, h10, h11, h01 = heights[ix, iy], heights[ix + 1, iy], heights[ix + 1, iy + 1], heights[ix, iy + 1]
    return xp.where(u >= v, h00 + u * (h10 - h00) + v * (h11 - h10), h00 + v * (h01 - h00) + u * (h11 - h01))


def surface_normal(xp: Any, xy: Any, heights: Any, meta: Any) -> Any:
    """Unit upward normal ``[P, 3]`` of the surface triangle under ``xy [P, 2]`` (the triangle
    :func:`surface_height` interpolates on; numpy or JAX, arguments as :func:`terrain_sdf`)."""
    nx, ny = _as_int(xp, meta[3]), _as_int(xp, meta[4])
    f = (xy - meta[:2]) / meta[2]
    fx = xp.clip(f[:, 0], 0.0, nx - 1.0)
    fy = xp.clip(f[:, 1], 0.0, ny - 1.0)
    ix = xp.clip(_as_int(xp, xp.floor(fx)), 0, nx - 2)
    iy = xp.clip(_as_int(xp, xp.floor(fy)), 0, ny - 2)
    lower = (fx - ix) >= (fy - iy)
    h00, h10, h11, h01 = heights[ix, iy], heights[ix + 1, iy], heights[ix + 1, iy + 1], heights[ix, iy + 1]
    gx = xp.where(lower, h10 - h00, h11 - h01) / meta[2]
    gy = xp.where(lower, h11 - h10, h01 - h00) / meta[2]
    n = xp.stack([-gx, -gy, xp.ones_like(gx)], axis=-1)
    return n / xp.linalg.norm(n, axis=-1, keepdims=True)


def _dot(a: Any, b: Any) -> Any:
    return (a * b).sum(axis=-1)


def closest_on_triangles(xp: Any, p: Any, a: Any, b: Any, c: Any) -> Any:
    """Closest points ``[..., 3]`` of triangles ``(a, b, c)`` to points ``p`` (Ericson, Real-Time Collision Detection
    5.1.5; every region evaluated, then selected)."""

    def div(n: Any, d: Any) -> Any:
        return n / xp.where(xp.abs(d) > 1e-30, d, 1.0)

    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    bp = p - b
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    cp = p - c
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    out = a + ab * div(vb, denom)[..., None] + ac * div(vc, denom)[..., None]  # inside the face
    e, f = d4 - d3, d5 - d6
    regions = (  # Ericson's order: the first region that holds wins, so they are applied last to first
        ((d1 <= 0) & (d2 <= 0), a),
        ((d3 >= 0) & (d4 <= d3), b),
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * div(d1, d1 - d3)[..., None]),
        ((d6 >= 0) & (d5 <= d6), c),
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * div(d2, d2 - d6)[..., None]),
        ((va <= 0) & (e >= 0) & (f >= 0), b + (c - b) * div(e, e + f)[..., None]),
    )
    for cond, val in regions[::-1]:
        out = xp.where(cond[..., None], val, out)
    return out


def _tri_d2_local_jax(
    xp: Any, px: Any, py: Any, pz: Any, abx: Any, aby: Any, abz: Any, acx: Any, acy: Any, acz: Any
) -> tuple[Any, Any, Any, Any]:
    """Exact squared distance and offset ``(px-cx, py-cy, pz-cz)`` to triangle ``(0, ab, ac)`` via 2-scalar barycentric
    Ericson 5.1.5."""
    d1 = abx * px + aby * py + abz * pz
    d2 = acx * px + acy * py + acz * pz
    g11 = abx * abx + aby * aby + abz * abz
    g12 = abx * acx + aby * acy + abz * acz
    g22 = acx * acx + acy * acy + acz * acz
    d3, d4, d5, d6 = d1 - g11, d2 - g12, d1 - g12, d2 - g22
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    denom = va + vb + vc
    inv_den = 1.0 / xp.where(xp.abs(denom) > 1e-30, denom, 1.0)
    ub, uc = vb * inv_den, vc * inv_den
    e, f = d4 - d3, d5 - d6
    t_bc = e / xp.where(xp.abs(e + f) > 1e-30, e + f, 1.0)
    c_bc = (va <= 0) & (e >= 0) & (f >= 0)
    ub, uc = xp.where(c_bc, 1.0 - t_bc, ub), xp.where(c_bc, t_bc, uc)
    t_ac = d2 / xp.where(xp.abs(d2 - d6) > 1e-30, d2 - d6, 1.0)
    c_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    ub, uc = xp.where(c_ac, 0.0, ub), xp.where(c_ac, t_ac, uc)
    c_c = (d6 >= 0) & (d5 <= d6)
    ub, uc = xp.where(c_c, 0.0, ub), xp.where(c_c, 1.0, uc)
    t_ab = d1 / xp.where(xp.abs(d1 - d3) > 1e-30, d1 - d3, 1.0)
    c_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    ub, uc = xp.where(c_ab, t_ab, ub), xp.where(c_ab, 0.0, uc)
    c_b = (d3 >= 0) & (d4 <= d3)
    ub, uc = xp.where(c_b, 1.0, ub), xp.where(c_b, 0.0, uc)
    c_a = (d1 <= 0) & (d2 <= 0)
    ub, uc = xp.where(c_a, 0.0, ub), xp.where(c_a, 0.0, uc)
    ex, ey, ez = px - (ub * abx + uc * acx), py - (ub * aby + uc * acy), pz - (ub * abz + uc * acz)
    return ex * ex + ey * ey + ez * ez, ex, ey, ez


def terrain_sdf_jax(
    points: Any,
    heights: Any,
    meta: Any,
    window: int = 2,
    *,
    need_grad: bool = True,
    flat_w: Any = None,
    active_mask: Any = None,
) -> tuple[Any, Any]:
    """Exact heightfield SDF in JAX using grid-local barycentric Ericson in an L1-cache-friendly cell loop.

    When ``need_grad=False``, only signed distances ``phi`` are computed and the second return value is ``None``.
    When ``flat_w`` (from :func:`window_flat_table`) is provided, points whose ``(2w+1)^2`` cell window is completely
    flat take an exact O(1) path (``phi = z - h``, ``grad = [0, 0, 1]``) and only non-flat (and ``active_mask``)
    points enter the Ericson loop.
    """
    import jax
    import jax.numpy as jnp

    w = int(window)
    cells = 2 * w + 1
    min_x, min_y, dx = meta[0], meta[1], meta[2]
    nx, ny = meta[3].astype(jnp.int32), meta[4].astype(jnp.int32)
    hi_x, hi_y = min_x + (nx - 1) * dx, min_y + (ny - 1) * dx
    r = jnp.arange(cells + 1, dtype=jnp.int32)
    cis = jnp.repeat(jnp.arange(cells, dtype=jnp.int32), cells)
    cjs = jnp.tile(jnp.arange(cells, dtype=jnp.int32), cells)

    def _eval_ericson(pts: Any) -> tuple[Any, Any]:
        qx = jnp.clip(pts[:, 0], min_x, hi_x)
        qy = jnp.clip(pts[:, 1], min_y, hi_y)
        qz = pts[:, 2]
        fx, fy = (qx - min_x) / dx, (qy - min_y) / dx
        i0 = jnp.clip(jnp.floor(fx).astype(jnp.int32) - w, 0, nx - 1 - cells)
        j0 = jnp.clip(jnp.floor(fy).astype(jnp.int32) - w, 0, ny - 1 - cells)
        h = heights[(i0[:, None] + r)[:, :, None], (j0[:, None] + r)[:, None, :]]
        x0_base, y0_base = min_x + i0 * dx, min_y + j0 * dx
        n_p = pts.shape[0]

        def cell_step(k: Any, carry: Any) -> Any:
            bd2, bex, bey, bez, bnx, bny, bnz = carry
            ci, cj = cis[k], cjs[k]
            px, py = qx - (x0_base + ci * dx), qy - (y0_base + cj * dx)
            h00, h10, h11, h01 = h[:, ci, cj], h[:, ci + 1, cj], h[:, ci + 1, cj + 1], h[:, ci, cj + 1]
            pz, d10, d11, d01 = qz - h00, h10 - h00, h11 - h00, h01 - h00

            d2_1, ex1, ey1, ez1 = _tri_d2_local_jax(jnp, px, py, pz, dx, 0.0, d10, dx, dx, d11)
            m1 = d2_1 < bd2
            bd2 = jnp.where(m1, d2_1, bd2)
            if need_grad:
                bex, bey, bez = jnp.where(m1, ex1, bex), jnp.where(m1, ey1, bey), jnp.where(m1, ez1, bez)
                bnx, bny, bnz = jnp.where(m1, -d10, bnx), jnp.where(m1, d10 - d11, bny), jnp.where(m1, dx, bnz)

            d2_2, ex2, ey2, ez2 = _tri_d2_local_jax(jnp, px, py, pz, dx, dx, d11, 0.0, dx, d01)
            m2 = d2_2 < bd2
            bd2 = jnp.where(m2, d2_2, bd2)
            if need_grad:
                bex, bey, bez = jnp.where(m2, ex2, bex), jnp.where(m2, ey2, bey), jnp.where(m2, ez2, bez)
                bnx, bny, bnz = jnp.where(m2, d01 - d11, bnx), jnp.where(m2, -d01, bny), jnp.where(m2, dx, bnz)
            return bd2, bex, bey, bez, bnx, bny, bnz

        z = jnp.zeros(n_p, dtype=pts.dtype)
        init = (jnp.full(n_p, jnp.inf, dtype=pts.dtype), z, z, z, z, z, jnp.ones(n_p, dtype=pts.dtype))
        bd2, bex, bey, bez, bnx, bny, bnz = jax.lax.fori_loop(0, cells * cells, cell_step, init)
        ic_abs = jnp.clip(jnp.floor(fx).astype(jnp.int32), 0, nx - 2)
        jc_abs = jnp.clip(jnp.floor(fy).astype(jnp.int32), 0, ny - 2)
        u, v = fx - ic_abs, fy - jc_abs
        ic, jc = ic_abs - i0, jc_abs - j0
        ar = jnp.arange(n_p, dtype=jnp.int32)
        sh00, sh10, sh11, sh01 = h[ar, ic, jc], h[ar, ic + 1, jc], h[ar, ic + 1, jc + 1], h[ar, ic, jc + 1]
        sh = jnp.where(
            u >= v, sh00 + u * (sh10 - sh00) + v * (sh11 - sh10), sh00 + v * (sh01 - sh00) + u * (sh11 - sh01)
        )
        sign = jnp.where(qz < sh, -1.0, 1.0)
        phi = sign * jnp.sqrt(bd2)
        if not need_grad:
            return phi, None
        fnorm = jnp.sqrt(bnx * bnx + bny * bny + bnz * bnz)
        gx, gy, gz = sign * bex + 1e-6 * bnx / fnorm, sign * bey + 1e-6 * bny / fnorm, sign * bez + 1e-6 * bnz / fnorm
        gnorm = jnp.sqrt(gx * gx + gy * gy + gz * gz)
        return phi, jnp.stack([gx / gnorm, gy / gnorm, gz / gnorm], axis=-1)

    if flat_w is None and active_mask is None:
        return _eval_ericson(points)

    p_len = points.shape[0]
    qx = jnp.clip(points[:, 0], min_x, hi_x)
    qy = jnp.clip(points[:, 1], min_y, hi_y)
    qz = points[:, 2]
    i0 = jnp.clip(jnp.floor((qx - min_x) / dx).astype(jnp.int32) - w, 0, nx - 1 - cells)
    j0 = jnp.clip(jnp.floor((qy - min_y) / dx).astype(jnp.int32) - w, 0, ny - 1 - cells)
    phi_flat = qz - heights[i0, j0]
    grad_flat = (
        jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=points.dtype), (p_len, 3)) if need_grad else None
    )
    nf = ~flat_w[i0, j0] if flat_w is not None else jnp.ones(p_len, dtype=bool)
    if active_mask is not None:
        nf = nf & active_mask
    nf_cnt = jnp.sum(nf)

    def _ret_flat() -> tuple[Any, Any]:
        return (phi_flat, grad_flat) if need_grad else (phi_flat, jnp.zeros((), dtype=points.dtype))

    def _eval_full() -> tuple[Any, Any]:
        phi_s, grad_s = _eval_ericson(points)
        if not need_grad:
            return phi_s, jnp.zeros((), dtype=points.dtype)
        return phi_s, grad_s

    phi_res, grad_res = jax.lax.cond(nf_cnt == 0, _ret_flat, _eval_full)
    return (phi_res, grad_res) if need_grad else (phi_res, None)


def terrain_sdf(xp: Any, points: Any, heights: Any, meta: Any, window: int = 2) -> tuple[Any, Any]:
    """Signed distance ``[P]`` and unit gradient ``[P, 3]`` of points ``[P, 3]`` to a heightfield surface (see the
    module): ``xp`` is ``numpy`` or ``jax.numpy``; ``heights [NX, NY]`` and ``meta = [min_x, min_y, dx, nx, ny]`` come
    from :func:`pack_heightfield` or a :class:`Heightfield` (the grid is the first ``nx x ny`` heights, with at least
    ``2 window + 2`` points per axis)."""
    if xp is not np:
        return terrain_sdf_jax(points, heights, meta, window, need_grad=True)
    w = int(window)
    cells = 2 * w + 1
    min_x, min_y, dx = float(meta[0]), float(meta[1]), float(meta[2])
    nx, ny = int(meta[3]), int(meta[4])
    qx = np.clip(points[:, 0], min_x, min_x + (nx - 1) * dx)
    qy = np.clip(points[:, 1], min_y, min_y + (ny - 1) * dx)
    qz = points[:, 2]
    fx, fy = (qx - min_x) / dx, (qy - min_y) / dx
    i0 = np.clip(np.floor(fx).astype(np.int64) - w, 0, nx - 1 - cells)
    j0 = np.clip(np.floor(fy).astype(np.int64) - w, 0, ny - 1 - cells)
    r = np.arange(cells + 1)
    h = heights[(i0[:, None] + r)[:, :, None], (j0[:, None] + r)[:, None, :]]
    flat = h.max(axis=(1, 2)) == h.min(axis=(1, 2))
    phi_out = np.empty(len(qx), dtype=np.float64)
    grad_out = np.zeros((len(qx), 3), dtype=np.float64)
    if flat.any():
        phi_out[flat] = qz[flat] - h[flat, 0, 0]
        grad_out[flat, 2] = 1.0
    nf = ~flat
    if not nf.any():
        return phi_out, grad_out
    qx_n, qy_n, qz_n = qx[nf], qy[nf], qz[nf]
    fx_n, fy_n, i0_n, j0_n, h_n = fx[nf], fy[nf], i0[nf], j0[nf], h[nf]
    x0_base, y0_base = min_x + i0_n * dx, min_y + j0_n * dx
    p_len = len(qx_n)
    bd2 = np.full(p_len, np.inf, dtype=np.float64)
    bex = np.zeros(p_len, dtype=np.float64)
    bey = np.zeros(p_len, dtype=np.float64)
    bez = np.zeros(p_len, dtype=np.float64)
    bnx = np.zeros(p_len, dtype=np.float64)
    bny = np.zeros(p_len, dtype=np.float64)
    bnz = np.ones(p_len, dtype=np.float64)
    for ci in range(cells):
        px = qx_n - (x0_base + ci * dx)
        for cj in range(cells):
            py = qy_n - (y0_base + cj * dx)
            h00, h10, h11, h01 = h_n[:, ci, cj], h_n[:, ci + 1, cj], h_n[:, ci + 1, cj + 1], h_n[:, ci, cj + 1]
            pz, d10, d11, d01 = qz_n - h00, h10 - h00, h11 - h00, h01 - h00
            d2_1, ex1, ey1, ez1 = _tri_d2_local_jax(np, px, py, pz, dx, 0.0, d10, dx, dx, d11)
            m1 = d2_1 < bd2
            if m1.any():
                bd2[m1], bex[m1], bey[m1], bez[m1] = d2_1[m1], ex1[m1], ey1[m1], ez1[m1]
                bnx[m1], bny[m1], bnz[m1] = -d10[m1], d10[m1] - d11[m1], dx
            d2_2, ex2, ey2, ez2 = _tri_d2_local_jax(np, px, py, pz, dx, dx, d11, 0.0, dx, d01)
            m2 = d2_2 < bd2
            if m2.any():
                bd2[m2], bex[m2], bey[m2], bez[m2] = d2_2[m2], ex2[m2], ey2[m2], ez2[m2]
                bnx[m2], bny[m2], bnz[m2] = d01[m2] - d11[m2], -d01[m2], dx
    ic_abs = np.clip(np.floor(fx_n).astype(np.int64), 0, nx - 2)
    jc_abs = np.clip(np.floor(fy_n).astype(np.int64), 0, ny - 2)
    u, v = fx_n - ic_abs, fy_n - jc_abs
    ic, jc = ic_abs - i0_n, jc_abs - j0_n
    ar = np.arange(p_len)
    sh00, sh10, sh11, sh01 = h_n[ar, ic, jc], h_n[ar, ic + 1, jc], h_n[ar, ic + 1, jc + 1], h_n[ar, ic, jc + 1]
    sh = np.where(u >= v, sh00 + u * (sh10 - sh00) + v * (sh11 - sh10), sh00 + v * (sh01 - sh00) + u * (sh11 - sh01))
    sign = np.where(qz_n < sh, -1.0, 1.0)
    phi_out[nf] = sign * np.sqrt(bd2)
    fnorm = np.sqrt(bnx * bnx + bny * bny + bnz * bnz)
    gx, gy, gz = sign * bex + 1e-6 * bnx / fnorm, sign * bey + 1e-6 * bny / fnorm, sign * bez + 1e-6 * bnz / fnorm
    gnorm = np.sqrt(gx * gx + gy * gy + gz * gz)
    grad_out[nf] = np.stack([gx / gnorm, gy / gnorm, gz / gnorm], axis=-1)
    return phi_out, grad_out


def window_max_table(heights: np.ndarray, window: int = 1) -> np.ndarray:
    """Precomputed sliding-window max ``[NX - k + 1, NY - k + 1]`` (``k = 2*window + 2``) for O(1)
    :func:`window_max_height` / :func:`clearance_key` lookups."""
    h = np.asarray(heights, dtype=np.float64)
    k = 2 * int(window) + 2
    m0 = np.maximum.reduce([h[d : h.shape[0] - (k - 1 - d)] for d in range(k)])
    return np.maximum.reduce([m0[:, d : m0.shape[1] - (k - 1 - d)] for d in range(k)])


def window_flat_table(heights: np.ndarray, window: int = 1, max_h: np.ndarray | None = None) -> np.ndarray:
    """Precomputed boolean sliding-window flatness table ``[NX - k + 1, NY - k + 1]``: True where all ``k x k``
    vertices of a :func:`terrain_sdf` window have identical height."""
    h = np.asarray(heights, dtype=np.float64)
    hi = window_max_table(h, window) if max_h is None else np.asarray(max_h, dtype=np.float64)
    lo = -window_max_table(-h, window)
    return hi == lo


def window_max_height(
    xp: Any, points: Any, heights: Any, meta: Any, window: int = 2, max_h: Any = None
) -> Any:
    """The highest grid height ``[P]`` of each point's :func:`terrain_sdf` window: ``z - window_max_height`` is a
    lower bound of a point's distance to the window's surface when positive (a cheap ranking of many points)."""
    w = int(window)
    cells = 2 * w + 1
    nx, ny = _as_int(xp, meta[3]), _as_int(xp, meta[4])
    hi = meta[:2] + (xp.stack([nx, ny]) - 1) * meta[2]
    f = (xp.clip(points[:, :2], meta[:2], hi) - meta[:2]) / meta[2]
    i0 = xp.clip(_as_int(xp, xp.floor(f[:, 0])) - w, 0, nx - 1 - cells)
    j0 = xp.clip(_as_int(xp, xp.floor(f[:, 1])) - w, 0, ny - 1 - cells)
    if max_h is not None:
        return max_h[i0, j0]
    r = xp.arange(cells + 1)
    return heights[(i0[:, None] + r)[:, :, None], (j0[:, None] + r)[:, None, :]].max(axis=(1, 2))


def clearance_key(
    xp: Any, points: Any, heights: Any, meta: Any, window: int = 1, max_h: Any = None
) -> Any:
    """A cheap stand-in ``[P]`` for the signed distance, to rank many points before the exact
    :func:`terrain_sdf` of the few lowest: below the surface under a point, ``z - h`` (negative, the depth); above
    the highest grid point of its window, ``z - max`` (a lower bound of the distance); in between (beside a step,
    within about a cell of it), ``min(z - h, dx / 2)``."""
    h = surface_height(xp, points[:, :2], heights, meta)
    top = window_max_height(xp, points, heights, meta, window, max_h=max_h)
    z = points[:, 2]
    return xp.where(z < h, z - h, xp.where(z < top, xp.minimum(z - h, 0.5 * meta[2]), z - top))


def pack_fast_terrain(
    hf: Heightfield | None, shape: tuple[int, int] | None = None, window: int = 3, planar_tol: float = 3e-4
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precomputed 2D acceleration tables for :func:`hybrid_terrain_sdf` (same shape as :func:`pack_heightfield`).

    Returns ``(heights, meta, is_planar, hf_max1, hf_max2)`` all padded to ``heights.shape``:
    - ``is_planar [NX, NY]`` (bool): True for cells whose 3x3 cell neighbourhood lies on one plane within
      ``planar_tol`` (m), so the exact 3D Euclidean SDF within one cell of the surface is simply
      ``(z - surface_height(x, y)) * n_z``;
    - ``hf_max1 [NX, NY]`` / ``hf_max2 [NX, NY]``: maximum grid height over the 3x3 (``window=1``) and 5x5
      (``window=2``) cell neighbourhoods around each cell.
    """
    from scipy.ndimage import maximum_filter

    heights, meta = pack_heightfield(hf, shape=shape, window=window)
    nx, ny = int(meta[3]), int(meta[4])
    grid = heights[:nx, :ny]
    # Pad by 1 with edge values so sloped borders are conservatively flagged non-planar.
    gp = np.pad(grid, 1, mode="edge")
    dxx = np.abs(gp[2:, 1:-1] - 2.0 * gp[1:-1, 1:-1] + gp[:-2, 1:-1])  # [nx, ny]
    dyy = np.abs(gp[1:-1, 2:] - 2.0 * gp[1:-1, 1:-1] + gp[1:-1, :-2])  # [nx, ny]
    dxy = np.abs(grid[1:, 1:] - grid[1:, :-1] - grid[:-1, 1:] + grid[:-1, :-1])  # [nx - 1, ny - 1]
    nonplanar_v = (dxx > planar_tol) | (dyy > planar_tol)
    nonplanar_c = dxy > planar_tol
    nonplanar_v[:-1, :-1] |= nonplanar_c
    nonplanar_v[1:, :-1] |= nonplanar_c
    nonplanar_v[:-1, 1:] |= nonplanar_c
    nonplanar_v[1:, 1:] |= nonplanar_c
    # A cell (i, j) is planar over its 3x3 cell window (4x4 vertices) when none of its 5x5 surrounding vertices
    # (or 4x4 vertices + 1-ring) has non-zero curvature.
    is_planar_c = ~maximum_filter(nonplanar_v, size=5, mode="nearest")[:-1, :-1]

    def _cell_window_max(w: int) -> np.ndarray:
        span = 2 * w + 2
        pad = np.pad(grid, ((w, w + 1), (w, w + 1)), mode="edge")
        out = np.full((nx - 1, ny - 1), -np.inf, dtype=np.float64)
        for di in range(span):
            for dj in range(span):
                out = np.maximum(out, pad[di : di + nx - 1, dj : dj + ny - 1])
        return out

    hf_max1_c = _cell_window_max(1)
    hf_max2_c = _cell_window_max(2)

    s0, s1 = heights.shape
    is_planar = np.zeros((s0, s1), dtype=bool)
    is_planar[: nx - 1, : ny - 1] = is_planar_c
    hf_max1 = np.pad(hf_max1_c, ((0, s0 - (nx - 1)), (0, s1 - (ny - 1))), mode="edge").astype(np.float32)
    hf_max2 = np.pad(hf_max2_c, ((0, s0 - (nx - 1)), (0, s1 - (ny - 1))), mode="edge").astype(np.float32)
    return heights, meta, is_planar, hf_max1, hf_max2


def terrain_sdf_2x2(xp: Any, points: Any, heights: Any, meta: Any) -> tuple[Any, Any]:
    """Exact signed distance ``[P]`` and unit gradient ``[P, 3]`` against the 2x2 cell block (8 triangles) centred on
    each point's nearest grid vertex. Exact to machine precision for all points within ``0.5 * dx`` of the surface,
    with 2.25x fewer triangles than ``terrain_sdf(..., window=1)``."""
    min_point, dx = meta[:2], meta[2]
    nx, ny = _as_int(xp, meta[3]), _as_int(xp, meta[4])
    hi = min_point + (xp.stack([nx, ny]) - 1) * dx
    xy = xp.clip(points[:, :2], min_point, hi)
    q = xp.concatenate([xy, points[:, 2:3]], axis=1)
    f = (xy - min_point) / dx
    i0 = xp.clip(_as_int(xp, xp.rint(f[:, 0])) - 1, 0, nx - 3)
    j0 = xp.clip(_as_int(xp, xp.rint(f[:, 1])) - 1, 0, ny - 3)
    r = xp.arange(3)
    gi, gj = i0[:, None] + r, j0[:, None] + r  # [P, 3]
    h = heights[gi[:, :, None], gj[:, None, :]]  # [P, 3, 3]
    gx, gy = min_point[0] + gi * dx, min_point[1] + gj * dx
    n_pts = points.shape[0]
    shp = (n_pts, 2, 2)

    def vert(a: int, b: int) -> Any:
        return xp.stack(
            [
                xp.broadcast_to(gx[:, a : a + 2, None], shp),
                xp.broadcast_to(gy[:, None, b : b + 2], shp),
                h[:, a : a + 2, b : b + 2],
            ],
            axis=-1,
        )

    v00, v10, v11, v01 = vert(0, 0), vert(1, 0), vert(1, 1), vert(0, 1)
    a = xp.concatenate([v00, v00], axis=2).reshape(n_pts, 8, 3)
    b = xp.concatenate([v10, v11], axis=2).reshape(n_pts, 8, 3)
    c = xp.concatenate([v11, v01], axis=2).reshape(n_pts, 8, 3)
    qb = q[:, None, :]
    cp = closest_on_triangles(xp, qb, a, b, c)
    d2 = _dot(qb - cp, qb - cp)  # [P, 8]
    k = xp.argmin(d2, axis=1)[:, None]

    def take(arr: Any) -> Any:
        return xp.take_along_axis(arr, k[:, :, None], axis=1)[:, 0]

    dtype = points.dtype
    face = xp.cross(take(b) - take(a), take(c) - take(a))
    face = face / xp.linalg.norm(face, axis=-1, keepdims=True)
    dist = xp.sqrt(xp.take_along_axis(d2, k, axis=1)[:, 0])
    one = xp.asarray(1.0, dtype=dtype)
    sign = xp.where(q[:, 2] < surface_height(xp, xy, heights, meta), -one, one)
    g = sign[:, None] * (q - take(cp)) + xp.asarray(1e-6, dtype=dtype) * face
    return sign * dist, g / xp.linalg.norm(g, axis=-1, keepdims=True)


def hybrid_terrain_sdf(
    points: Any,
    heights: Any,
    meta: Any,
    is_planar: Any,
    hf_max: Any,
    *,
    k_exact: int = 64,
    reach: float = 0.04,
    exact_window: int = 0,
    radii: Any = None,
) -> tuple[Any, Any]:
    """Fast JAX exact-near-surface signed distance ``[P]`` and unit gradient ``[P, 3]`` using :func:`pack_fast_terrain`.

    On planar cells (~90% of parkour terrains), returns the exact analytical distance ``(z - h(x, y)) * n_z`` and
    triangle normal in O(1) flops. Only non-planar points within ``reach`` (plus optional sphere ``radii``) of
    ``hf_max`` invoke exact triangle SDF (:func:`terrain_sdf_2x2` when ``exact_window == 0``, else
    :func:`terrain_sdf`), gated by ``jax.lax.cond`` so frames away from edges pay zero triangle tests.
    """
    import jax
    import jax.numpy as jnp

    dtype = points.dtype
    nx_i, ny_i = meta[3].astype(jnp.int32), meta[4].astype(jnp.int32)
    dx = meta[2].astype(dtype)
    f = (points[:, :2] - meta[:2].astype(dtype)) / dx
    fx = jnp.clip(f[:, 0], jnp.asarray(0.0, dtype=dtype), (nx_i - 1).astype(dtype))
    fy = jnp.clip(f[:, 1], jnp.asarray(0.0, dtype=dtype), (ny_i - 1).astype(dtype))
    ix = jnp.clip(jnp.floor(fx).astype(jnp.int32), 0, nx_i - 2)
    iy = jnp.clip(jnp.floor(fy).astype(jnp.int32), 0, ny_i - 2)
    u, v = fx - ix.astype(dtype), fy - iy.astype(dtype)
    h00 = heights[ix, iy].astype(dtype)
    h10 = heights[ix + 1, iy].astype(dtype)
    h11 = heights[ix + 1, iy + 1].astype(dtype)
    h01 = heights[ix, iy + 1].astype(dtype)
    lower = u >= v
    h_surf = jnp.where(lower, h00 + u * (h10 - h00) + v * (h11 - h10), h00 + v * (h01 - h00) + u * (h11 - h01))
    gx = jnp.where(lower, h10 - h00, h11 - h01) / dx
    gy = jnp.where(lower, h11 - h10, h01 - h00) / dx
    one = jnp.asarray(1.0, dtype=dtype)
    inv_norm = jax.lax.rsqrt(gx * gx + gy * gy + one)
    n_pl = jnp.stack([-gx * inv_norm, -gy * inv_norm, inv_norm], axis=-1)
    dz = points[:, 2] - h_surf
    phi_pl = dz * inv_norm
    planar = is_planar[ix, iy]
    top = hf_max[ix, iy].astype(dtype)
    r_pad = jnp.asarray(0.0, dtype=dtype) if radii is None else jnp.asarray(radii, dtype=dtype)
    reach_d = jnp.asarray(reach, dtype=dtype)
    needs_ex = (~planar) & (points[:, 2] - r_pad < top + reach_d)

    # Priority key: deeply penetrating points (dz < 0) ALWAYS win over floating capsule spheres (r_pad > 0),
    # followed by grazing points / overlapping spheres near walls.
    zero = jnp.asarray(0.0, dtype=dtype)
    ckey = jnp.where(
        dz < zero,
        dz - jnp.asarray(2.0, dtype=dtype),
        jnp.where(
            points[:, 2] - r_pad < top,
            jnp.minimum(dz, jnp.asarray(0.5, dtype=dtype) * dx) - r_pad,
            points[:, 2] - r_pad - top,
        ),
    )
    key = jnp.where(needs_ex, ckey - jnp.asarray(10.0, dtype=dtype), jnp.asarray(1e3, dtype=dtype))
    k = min(int(k_exact), int(points.shape[0]))
    h_q = heights if heights.dtype == dtype else heights.astype(dtype)
    m_q = meta if meta.dtype == dtype else meta.astype(dtype)

    def do_exact(_unused: None) -> tuple[Any, Any]:
        if k >= int(points.shape[0]):
            pe, ne = (
                terrain_sdf_2x2(jnp, points, h_q, m_q)
                if exact_window == 0
                else terrain_sdf(jnp, points, h_q, m_q, exact_window)
            )
            return jnp.where(needs_ex, pe.astype(dtype), phi_pl), jnp.where(needs_ex[:, None], ne.astype(dtype), n_pl)
        _, idx = jax.lax.top_k(-key, k)
        pe, ne = (
            terrain_sdf_2x2(jnp, points[idx], h_q, m_q)
            if exact_window == 0
            else terrain_sdf(jnp, points[idx], h_q, m_q, exact_window)
        )
        use = needs_ex[idx]
        return (
            phi_pl.at[idx].set(jnp.where(use, pe.astype(dtype), phi_pl[idx])),
            n_pl.at[idx].set(jnp.where(use[:, None], ne.astype(dtype), n_pl[idx])),
        )

    phi, n = jax.lax.cond(jnp.any(needs_ex), do_exact, lambda _: (phi_pl, n_pl), None)
    safe = (~planar) & (~needs_ex)
    phi = jnp.where(safe, jnp.maximum(phi, points[:, 2] - top), phi)
    return phi, n


PATCH_KINDS = ("floor", "support", "slope", "wall", "beam")
SLOPE_MIN_DEG = 5.0  # a support patch tilted more than this is a slope
TERRAIN_CLASSES = ("floor", "flat_top", "slope", "edge")  # classes of :func:`audit_human_terrain_misfit`


def required_sdf_window(radius: float, dx: float, margin: float = 0.002, extra: float = 0.0) -> int:
    """The :func:`terrain_sdf` window (cells) with which a query of reach ``radius + margin + extra`` (m) is exact:
    a window of ``w`` cells sees every surface within ``w * dx`` of the point, so a sphere of radius ``r`` needs
    ``ceil((r + margin + extra) / dx)`` (at least 1). ``extra`` is for motion between two evaluations
    (``v_max * dt``). With ``window = 1`` a sphere larger than one cell can overlap a wall beside it unseen."""
    return max(1, int(np.ceil((float(radius) + float(margin) + float(extra)) / float(dx) - 1e-9)))


@dataclass
class TerrainPatch:
    """A planar patch of a heightfield (:func:`segment_terrain`).

    Attributes:
        patch_id: index in :attr:`TerrainSegmentation.patches`.
        kind: ``"floor"``, ``"support"``, ``"slope"``, ``"wall"`` or ``"beam"``.
        normal: ``[3]`` unit outward normal of the fitted plane (walls: horizontal).
        offset: plane offset ``d`` (``normal @ x = d`` on the plane).
        centroid: ``[3]`` area-weighted centre of the patch cells.
        area: surface area (m^2).
        cells: ``[M, 2]`` grid cells ``(i, j)`` of the patch (cell ``(i, j)`` spans grid points ``i..i+1, j..j+1``).
        bounds_2d: ``(min_xy, max_xy)`` of the cells.
        tangent1, tangent2: ``[3]`` unit tangents, ``tangent1 x tangent2 = normal`` (a beam: ``tangent1`` its axis;
            a wall: ``tangent1`` horizontal, ``tangent2`` up).
        beam_axis: ``[3]`` unit centre-line direction of a beam (else None).
        z_range: lowest and highest grid height of the cells.
        grid_min, dx, grid_cells: the grid of ``cells`` (the heightfield's ``min_point``, ``dx`` and cell counts).
    """

    patch_id: int
    kind: str
    normal: np.ndarray
    offset: float
    centroid: np.ndarray
    area: float
    cells: np.ndarray
    bounds_2d: tuple[np.ndarray, np.ndarray]
    tangent1: np.ndarray
    tangent2: np.ndarray
    beam_axis: np.ndarray | None = None
    z_range: tuple[float, float] = (0.0, 0.0)
    grid_min: np.ndarray = field(default_factory=lambda: np.zeros(2))
    dx: float = 1.0
    grid_cells: tuple[int, int] = (1, 1)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def tilt_deg(self) -> float:
        """Angle of the normal from vertical (deg)."""
        return float(np.degrees(np.arccos(np.clip(self.normal[2], -1.0, 1.0))))

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Signed distance ``[...]`` of points ``[..., 3]`` to the patch plane (positive on the outer side)."""
        return np.asarray(points, dtype=np.float64) @ self.normal - self.offset

    def project(self, points: np.ndarray) -> np.ndarray:
        """Points ``[..., 3]`` projected onto the patch plane (along the normal)."""
        p = np.asarray(points, dtype=np.float64)
        return p - self.signed_distance(p)[..., None] * self.normal

    def local_coords(self, points: np.ndarray) -> np.ndarray:
        """``[..., 2]`` coordinates of points along ``(tangent1, tangent2)`` from the centroid."""
        r = np.asarray(points, dtype=np.float64) - self.centroid
        return np.stack([r @ self.tangent1, r @ self.tangent2], axis=-1)

    def from_local(self, uv: np.ndarray) -> np.ndarray:
        """Plane points ``[..., 3]`` of local coordinates ``[..., 2]`` (inverse of :meth:`local_coords` on the plane,
        through the centroid's projection)."""
        uv = np.asarray(uv, dtype=np.float64)
        return self.project(self.centroid) + uv[..., :1] * self.tangent1 + uv[..., 1:2] * self.tangent2

    def _maps(self, pad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
        """Local cell mask of the patch with ``pad`` cells around it, and the distances (m, cell centres) of every
        local cell to the nearest patch cell and to the nearest other cell."""
        got = self._cache.get("maps")
        if got is None or got[3] < pad:
            from scipy.ndimage import distance_transform_edt

            lo = self.cells.min(axis=0) - pad
            shape = self.cells.max(axis=0) - lo + 1 + pad
            mask = np.zeros(shape, dtype=bool)
            mask[self.cells[:, 0] - lo[0], self.cells[:, 1] - lo[1]] = True
            got = (mask, distance_transform_edt(~mask) * self.dx, distance_transform_edt(mask) * self.dx, pad, lo)
            self._cache["maps"] = got
        return got

    def contains_xy(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Whether ``xy [..., 2]`` lies over the patch cells grown by ``margin`` (m; negative: shrunk). Resolved to
        the grid cell: a point counts with the cell it is in (beyond the grid: the border cell)."""
        xy = np.asarray(xy, dtype=np.float64)
        pad = int(np.ceil(abs(margin) / self.dx)) + 2
        mask, d_out, d_in, _, lo = self._maps(pad)
        ij = np.floor((xy - self.grid_min) / self.dx).astype(np.int64)
        ij = np.clip(ij, 0, np.asarray(self.grid_cells) - 1) - lo
        ok = np.all((ij >= 0) & (ij < np.asarray(mask.shape)), axis=-1)
        ic = np.clip(ij, 0, np.asarray(mask.shape) - 1)
        i, j = ic[..., 0], ic[..., 1]
        if margin >= 0:
            inside = mask[i, j] | (d_out[i, j] - 0.5 * self.dx <= margin)
        else:
            inside = mask[i, j] & (d_in[i, j] - 0.5 * self.dx >= -margin)
        return ok & inside

    def contains(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """Whether the projections of points ``[..., 3]`` onto the plane lie on the patch grown by ``margin`` (a
        wall: also within its height range)."""
        q = self.project(points)
        ok = self.contains_xy(q[..., :2], margin)
        if self.kind == "wall":
            ok &= (q[..., 2] >= self.z_range[0] - margin) & (q[..., 2] <= self.z_range[1] + margin)
        return ok


def _fps_add(
    sel: list[np.ndarray], cands: np.ndarray, spacing: float, budget: int, center: np.ndarray
) -> int:
    """Greedy farthest-point picks from ``cands [N, 3]`` appended to ``sel``: the candidate farthest from every
    selected point each time (the first one nearest to ``center`` when nothing is selected), while it is at least
    ``spacing`` away and ``budget`` lasts. Returns the number added."""
    if budget <= 0 or not len(cands):
        return 0
    if sel:
        s = np.asarray(sel)
        d = np.full(len(cands), np.inf)
        for k in range(0, len(s), 64):
            d = np.minimum(d, np.linalg.norm(cands[:, None, :] - s[None, k : k + 64], axis=-1).min(axis=1))
    else:
        d = np.full(len(cands), np.inf)
    added = 0
    while added < budget:
        if not sel:
            k = int(np.argmin(np.linalg.norm(cands[:, :2] - center[:2], axis=-1)))
        else:
            k = int(np.argmax(d))
            if not d[k] >= spacing:
                break
        sel.append(cands[k])
        d = np.minimum(d, np.linalg.norm(cands - cands[k], axis=-1))
        added += 1
    return added


@dataclass
class TerrainSegmentation:
    """Planar patches, convex edges and corners of a heightfield (:func:`segment_terrain`).

    Attributes:
        patches: the patches (``patches[k].patch_id == k``).
        cell_patch_id: ``[nx - 1, ny - 1]`` int32 patch of every grid cell.
        convex_edges: ``[E, 3]`` points every ``edge_spacing`` along the mesh edges between two patches that meet in
            a convex dihedral (on the terrain mesh).
        convex_edge_normals: ``[E, 2, 3]`` the normals of the two patches of each edge point.
        convex_edge_patches: ``[E, 2]`` their patch ids.
        corners: ``[C, 3]`` grid vertices where convex edges of at least two patch pairs meet.
        heightfield: the segmented heightfield.
    """

    patches: list[TerrainPatch]
    cell_patch_id: np.ndarray
    convex_edges: np.ndarray
    convex_edge_normals: np.ndarray
    convex_edge_patches: np.ndarray
    corners: np.ndarray
    heightfield: Heightfield
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def kinds(self) -> np.ndarray:
        """``[P]`` the kind of every patch."""
        return np.array([p.kind for p in self.patches])

    @property
    def normals(self) -> np.ndarray:
        """``[P, 3]`` the normal of every patch."""
        return np.stack([p.normal for p in self.patches])

    def cell_centers(self) -> np.ndarray:
        """``[nx - 1, ny - 1, 3]`` the cell centres (z: the mean of the cell's four heights)."""
        if "centers" not in self._cache:
            self._cache["centers"] = _cell_centers(self.heightfield)
        return self._cache["centers"]

    def patch_at_xy(self, xy: np.ndarray) -> np.ndarray:
        """Patch ids ``[...]`` of the cells under ``xy [..., 2]`` (beyond the grid: the border cell)."""
        hf = self.heightfield
        ij = np.floor((np.asarray(xy, dtype=np.float64) - hf.min_point) / hf.dx).astype(np.int64)
        ij = np.clip(ij, 0, np.asarray(self.cell_patch_id.shape) - 1)
        return self.cell_patch_id[ij[..., 0], ij[..., 1]]

    def _cell_z_range(self) -> tuple[np.ndarray, np.ndarray]:
        if "z_range" not in self._cache:
            h = self.heightfield.hf
            z = np.stack([h[:-1, :-1], h[1:, :-1], h[1:, 1:], h[:-1, 1:]])
            self._cache["z_range"] = (z.min(axis=0), z.max(axis=0))
        return self._cache["z_range"]

    def nearby_patches(self, point: np.ndarray, radius: float) -> list[TerrainPatch]:
        """The patches with a cell within ``radius`` (plus 0.71 cells) of ``point [3]``, nearest first; a cell
        counts by its centre horizontally and by its height range vertically (a wall cell spans its wall)."""
        hf, p = self.heightfield, np.asarray(point, dtype=np.float64).reshape(3)
        r = float(radius) + 0.71 * hf.dx
        shape = np.asarray(self.cell_patch_id.shape)
        lo = np.clip(np.floor((p[:2] - r - hf.min_point) / hf.dx).astype(np.int64), 0, shape - 1)
        hi = np.clip(np.floor((p[:2] + r - hf.min_point) / hf.dx).astype(np.int64), 0, shape - 1) + 1
        c = self.cell_centers()[lo[0] : hi[0], lo[1] : hi[1]].reshape(-1, 3)
        ids = self.cell_patch_id[lo[0] : hi[0], lo[1] : hi[1]].ravel()
        z_lo, z_hi = (z[lo[0] : hi[0], lo[1] : hi[1]].ravel() for z in self._cell_z_range())
        dz = np.maximum(np.maximum(z_lo - p[2], p[2] - z_hi), 0.0)
        d = np.sqrt(np.sum((c[:, :2] - p[:2]) ** 2, axis=-1) + dz**2)
        near = d <= r
        if not near.any():
            return []
        best = np.full(len(self.patches), np.inf)
        np.minimum.at(best, ids[near], d[near])
        order = np.argsort(best, kind="stable")
        return [self.patches[k] for k in order if np.isfinite(best[k])]

    def vote_patch(
        self,
        points: np.ndarray,
        load_dirs: np.ndarray | None = None,
        reach: float = 0.12,
        tol: float = 0.06,
        weights: Sequence[float] = (1.0, 1.0, 1.0, 0.3),
    ) -> tuple[int, dict[int, float]]:
        """The patch a contact interval bears on, by a vote over its frames: for every patch within ``reach`` of
        the contact points ``[K, 3]``, ``a1 * share of frames within tol of its plane + a2 * share whose projection
        lies on the patch grown by one cell + a3 * mean max(0, normal . load_dir)`` (``load_dirs [K, 3]``: unit
        vectors from the contact point up the limb, ankle to knee or wrist to elbow; a limb pushes on a surface
        along its own axis), minus ``a4`` for a wall patch when a non-wall patch scores within 20 % of it. Returns
        the winner (-1 when no patch is in reach) and every candidate's score."""
        x = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        u = None if load_dirs is None else np.asarray(load_dirs, dtype=np.float64).reshape(-1, 3)
        a1, a2, a3, a4 = (float(w) for w in weights)
        cand: dict[int, TerrainPatch] = {}
        for k in np.unique(np.linspace(0, len(x) - 1, min(len(x), 8)).round().astype(np.int64)):
            for p in self.nearby_patches(x[k], reach):
                cand[p.patch_id] = p
        scores: dict[int, float] = {}
        for pid, p in cand.items():
            s = a1 * float(np.mean(np.abs(p.signed_distance(x)) < tol)) + a2 * float(
                np.mean(p.contains(x, self.heightfield.dx))
            )
            if u is not None:
                s += a3 * float(np.mean(np.maximum(u @ p.normal, 0.0)))
            scores[pid] = s
        if not scores:
            return -1, scores
        best_support = max((s for pid, s in scores.items() if cand[pid].kind != "wall"), default=None)
        if best_support is not None:
            for pid in scores:
                if cand[pid].kind == "wall" and best_support >= 0.8 * scores[pid]:
                    scores[pid] -= a4
        return max(scores, key=lambda k: (scores[k], -k)), scores

    def _candidates(self) -> dict[str, np.ndarray]:
        """Sampling candidates per tier (grid-anchored, so they do not move with the query)."""
        if "cands" not in self._cache:
            hf, kinds = self.heightfield, self.kinds
            c = self.cell_centers().reshape(-1, 3).copy()
            ids = self.cell_patch_id.ravel()
            k = kinds[ids]
            on = (k != "wall") & (k != "floor")
            c_surf = c.copy()
            c_surf[:, 2] = hf.height(c[:, :2])
            edges = self.convex_edges
            if len(edges):  # thin the 1 cm edge samples to about 5 cm
                _, first = np.unique(np.floor(edges / 0.05).astype(np.int64), axis=0, return_index=True)
                edges = edges[np.sort(first)]
            self._cache["cands"] = {
                "corner": self.corners,
                "edge": edges,
                "support": c_surf[on],
                "wall": c[k == "wall"],
                "floor": c_surf[k == "floor"],
            }
        return self._cache["cands"]

    def sample_terrain_vertices(
        self,
        center: np.ndarray,
        radius: float,
        n_vertices: int,
        priority_points: np.ndarray | None = None,
        edge_spacing: float = 0.10,
        support_spacing: float = 0.15,
        return_kinds: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """``[n_vertices, 3]`` terrain vertices for an interaction mesh around ``center`` (``[2]`` or ``[3]``; the
        horizontal distance to it counts): the ``priority_points`` first (contact anchors, taken as given), then
        corners and convex-edge points (``edge_spacing`` apart, at most half of the rest), obstacle patches
        (supports, slopes and beams, ``support_spacing`` apart), a coarse row on walls, then the floor. Each tier is
        a farthest-point sample of grid-anchored candidates, so the result is deterministic and does not jitter
        with ``center``; a tier that leaves room is refilled at closer spacing and, on an empty or tiny terrain,
        with a spiral on the surface around ``center``. No point repeats. ``return_kinds`` adds ``[n_vertices]``
        tier codes (0 priority, 1 corner, 2 edge, 3 support, 4 wall, 5 floor, 6 fill)."""
        n = int(n_vertices)
        c = np.asarray(center, dtype=np.float64).reshape(-1)
        c = np.array([c[0], c[1], c[2] if len(c) > 2 else 0.0])
        sel: list[np.ndarray] = []
        kinds: list[int] = []
        if priority_points is not None:
            for p in np.asarray(priority_points, dtype=np.float64).reshape(-1, 3)[:n]:
                sel.append(p)
                kinds.append(0)
        cands = self._candidates()
        near = {k: v[np.linalg.norm(v[:, :2] - c[:2], axis=-1) <= radius] if len(v) else v for k, v in cands.items()}

        def tier(name: str, code: int, spacing: float, share: float) -> None:
            room = n - len(sel)
            got = _fps_add(sel, near[name], spacing, int(np.ceil(share * room)) if room > 0 else 0, c)
            kinds.extend([code] * got)

        room = n - len(sel)
        tier("corner", 1, 0.03, 0.25)
        got = _fps_add(sel, near["edge"], edge_spacing, max(int(np.ceil(0.5 * room)) - (len(sel) - (n - room)), 0), c)
        kinds.extend([2] * got)
        tier("support", 3, support_spacing, 0.6)
        tier("wall", 4, 0.2, 0.25)
        tier("floor", 5, support_spacing, 1.0)
        for name, code in (("edge", 2), ("support", 3), ("floor", 5), ("wall", 4)):  # refill at closer spacing
            got = _fps_add(sel, near[name], 0.02, n - len(sel), c)
            kinds.extend([code] * got)
        k = 0
        while len(sel) < n:  # spiral fill on the surface (golden angle), skipping points already taken
            k += 1
            r = radius * np.sqrt(k / (n + 1.0))
            a = k * 2.399963229728653
            xy = c[:2] + r * np.array([np.cos(a), np.sin(a)])
            p = np.array([xy[0], xy[1], float(self.heightfield.height(xy))])
            if not sel or np.linalg.norm(np.asarray(sel) - p, axis=-1).min() > 1e-3 or k > 8 * n:
                sel.append(p)
                kinds.append(6)
        out = np.asarray(sel, dtype=np.float64).reshape(n, 3)
        return (out, np.asarray(kinds, dtype=np.int64)) if return_kinds else out


def _cell_centers(hf: Heightfield) -> np.ndarray:
    h, (nx, ny) = hf.hf, hf.shape
    xs = hf.min_point[0] + (np.arange(nx - 1) + 0.5) * hf.dx
    ys = hf.min_point[1] + (np.arange(ny - 1) + 0.5) * hf.dx
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([gx, gy, 0.25 * (h[:-1, :-1] + h[1:, :-1] + h[1:, 1:] + h[:-1, 1:])], axis=-1)


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane ``z = a x + b y + c`` of points ``[N, 3]``: unit normal (up) and offset."""
    c = points.mean(axis=0)
    r = points - c
    if len(points) < 3 or np.linalg.matrix_rank(r[:, :2], tol=1e-9) < 2:
        return np.array([0.0, 0.0, 1.0]), float(c[2])
    ab = np.linalg.lstsq(r[:, :2], r[:, 2], rcond=None)[0]
    n = np.array([-ab[0], -ab[1], 1.0])
    n /= np.linalg.norm(n)
    return n, float(n @ c)


def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    g = coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _relabel(labels: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, int]:
    """Labels of the ``keep`` cells renumbered 0.. in order of first appearance, -1 elsewhere."""
    out = np.full(len(labels), -1, dtype=np.int64)
    if keep.any():
        vals, first, inv = np.unique(labels[keep], return_index=True, return_inverse=True)
        rank = np.empty(len(vals), dtype=np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(len(vals))
        out[keep] = rank[inv]
        return out, len(vals)
    return out, 0


def _split_nonplanar(
    lab: np.ndarray,
    count: int,
    centers: np.ndarray,
    normals: np.ndarray,
    shape: tuple[int, int],
    cos_tol: float,
    tol: float,
) -> tuple[np.ndarray, int]:
    """Region growing links neighbours, so a gently curved surface can chain into one patch: patches whose cells do
    not fit one plane (``1.5 tol`` of it, normals within the tolerance) are split into the connected sets that fit
    their best plane and the rest, repeatedly."""
    from scipy.ndimage import label

    order = np.argsort(lab, kind="stable")
    bounds = np.searchsorted(lab[order], np.arange(count + 1))
    new = lab.copy()
    nxt = count
    for k in range(count):
        stack = [order[bounds[k] : bounds[k + 1]]]
        first, rounds = True, 0
        while stack:
            cur = stack.pop()
            rounds += 1
            fits = len(cur) < 4 or rounds > 4096
            if not fits:
                n, d = _fit_plane(centers[cur])
                res, ang = np.abs(centers[cur] @ n - d), normals[cur] @ n
                inl = (res < 1.5 * tol) & (ang > cos_tol)
                fits = bool(inl.all())
            if fits:
                if not first:
                    new[cur] = nxt
                    nxt += 1
                first = False
                continue
            if not inl.any():  # no cell fits the mean plane: start from the cell nearest the centroid
                seed = cur[np.argmin(np.linalg.norm(centers[cur] - centers[cur].mean(axis=0), axis=-1))]
                inl = (normals[cur] @ normals[seed] > cos_tol) & (
                    np.abs((centers[cur] - centers[seed]) @ normals[seed]) < tol
                )
            for _ in range(2):
                n, d = _fit_plane(centers[cur[inl]])
                again = (np.abs(centers[cur] @ n - d) < tol) & (normals[cur] @ n > cos_tol)
                if not again.any():
                    break
                inl = again
            if inl.all():
                inl[np.argmax(np.abs(centers[cur] @ n - d))] = False
            i, j = np.divmod(cur, shape[1])
            lo = np.array([i.min(), j.min()])
            for part in (inl, ~inl):
                m = np.zeros((i.max() - lo[0] + 1, j.max() - lo[1] + 1), dtype=bool)
                m[i[part] - lo[0], j[part] - lo[1]] = True
                cc, ncc = label(m)
                ids = cc[i[part] - lo[0], j[part] - lo[1]]
                stack.extend(cur[part][ids == c] for c in range(1, ncc + 1))
    return _relabel(new, new >= 0)


def segment_terrain(
    hf: Heightfield,
    normal_tol_deg: float = PLANAR_TOL_DEG,
    offset_tol: float = PLANAR_OFFSET,
    steep_deg: float = STEEP_DEG,
    beam_max_width_cells: int = 3,
    edge_spacing: float = 0.01,
    wall_nz: float = WALL_NZ,
) -> TerrainSegmentation:
    """Planar patches, convex edges and corners of a heightfield (see the module; numpy, about 0.05 s for a
    110 x 424 grid).

    A cell is steep when one of its two triangles is tilted ``steep_deg`` or more, except on a ramp: a cell whose
    triangles have ``n_z`` of at least ``wall_nz`` and agree, and whose two neighbours up and down its fall line
    agree with it within ``normal_tol_deg`` (the upper part of a curved ramp; a step's riser is a lone tilted cell
    between level ones) is a support cell. Planar support cells (both
    triangles within ``normal_tol_deg`` of each other) are grown into patches over the 4-neighbourhood (cell normals
    within ``normal_tol_deg``, the neighbour's centre within ``offset_tol`` of the cell's plane) and each patch gets
    the least-squares plane of its grid vertices; creased support cells (a crease runs along their diagonal) join
    the neighbouring patch whose plane they are closest to. Steep cells are grouped over the 4-neighbourhood by
    their horizontal direction (within 30 deg) into walls: horizontal normal (the area-weighted mean direction of
    the cells within 15 deg of the mean), placed at the middle of the ramp. Fragments of fewer than 4 cells join a
    neighbouring patch the same way, or the riser beside them when they are tilted. A raised support patch at most
    ``beam_max_width_cells`` wide and at least three times as long is a beam. Edges and corners: see
    :class:`TerrainSegmentation`."""
    h, dx, (nx, ny) = hf.hf, hf.dx, hf.shape
    cx, cy = nx - 1, ny - 1
    n_cells = cx * cy
    h00, h10, h11, h01 = h[:-1, :-1], h[1:, :-1], h[1:, 1:], h[:-1, 1:]
    full = np.full((cx, cy), dx)
    c1 = np.stack([-(h10 - h00), -(h11 - h10), full], axis=-1).reshape(-1, 3) * dx  # twice the triangle area vectors
    c2 = np.stack([-(h11 - h01), -(h01 - h00), full], axis=-1).reshape(-1, 3) * dx
    a1, a2 = np.linalg.norm(c1, axis=-1), np.linalg.norm(c2, axis=-1)
    n1, n2 = c1 / a1[:, None], c2 / a2[:, None]
    steep = np.minimum(n1[:, 2], n2[:, 2]) <= np.cos(np.radians(steep_deg))
    cos_tol = float(np.cos(np.radians(normal_tol_deg)))
    cn = c1 + c2
    cn /= np.linalg.norm(cn, axis=-1, keepdims=True)
    # the steep cells of a ramp: their neighbours along the fall line (the grid axis nearer to it) on both sides
    # keep their tilt
    ramp = steep & (np.minimum(n1[:, 2], n2[:, 2]) >= wall_nz) & (_dot(n1, n2) >= cos_tol)
    if ramp.any():
        ci_, cj_ = np.divmod(np.arange(n_cells), cy)
        along_x = np.abs(cn[:, 0]) >= np.abs(cn[:, 1])
        for sgn in (-1, 1):
            ni, nj = ci_ + sgn * along_x, cj_ + sgn * ~along_x
            inside = (ni >= 0) & (ni < cx) & (nj >= 0) & (nj < cy)
            nb = np.clip(ni, 0, cx - 1) * cy + np.clip(nj, 0, cy - 1)
            ramp &= inside & (_dot(cn, cn[nb]) >= cos_tol)
        steep &= ~ramp
    creased = ~steep & (_dot(n1, n2) < cos_tol)
    planar = ~steep & ~creased
    area = 0.5 * (a1 + a2)
    centers = _cell_centers(hf).reshape(-1, 3)
    idx = np.arange(n_cells).reshape(cx, cy)
    pa = np.concatenate([idx[:-1, :].ravel(), idx[:, :-1].ravel()])  # every 4-neighbour pair (a, b)
    pb = np.concatenate([idx[1:, :].ravel(), idx[:, 1:].ravel()])

    def grow(member: np.ndarray) -> np.ndarray:
        nm = cn[pa] + cn[pb]
        nm /= np.linalg.norm(nm, axis=-1, keepdims=True)
        ok = member[pa] & member[pb] & (_dot(cn[pa], cn[pb]) > cos_tol)
        ok &= np.abs(_dot(nm, centers[pa] - centers[pb])) < offset_tol
        return _components(n_cells, pa[ok], pb[ok])

    # ---- support patches: planar cells grown, split where they do not fit one plane, planes fitted
    lab, count = _relabel(grow(planar), planar)
    lab, count = _split_nonplanar(lab, count, centers, cn, (cx, cy), cos_tol, offset_tol)
    grid = hf.grid_points().reshape(-1, 3)
    ci, cj = np.divmod(np.arange(n_cells), cy)
    vert = np.stack([ci * ny + cj, (ci + 1) * ny + cj, (ci + 1) * ny + cj + 1, ci * ny + cj + 1], axis=-1)

    def fit(cells: np.ndarray) -> tuple[np.ndarray, float]:
        return _fit_plane(grid[np.unique(vert[cells])])

    def groups(labels: np.ndarray, k: int) -> list[np.ndarray]:
        order = np.argsort(labels, kind="stable")
        b = np.searchsorted(labels[order], np.arange(k + 1))
        return [order[b[i] : b[i + 1]] for i in range(k)]

    planes = [fit(c) for c in groups(lab, count)]
    # ---- loose support cells (creased cells and fragments of fewer than 4 cells): to the neighbouring patch whose
    # plane is closest; else, tilted ones beside a steep cell are part of that riser; else patches of their own
    core = planar.copy()
    if count:
        small = planar & (np.bincount(lab[planar], minlength=count)[np.maximum(lab, 0)] < 4)
        if not small[planar].all():  # (a terrain of fragments only keeps them)
            lab[small] = -1
            core &= ~small
        pn, pd = np.stack([p[0] for p in planes]), np.array([p[1] for p in planes])
        thr = max(offset_tol, 0.35 * dx)
        for _ in range(3):
            todo = ~steep & (lab < 0)
            # s: a loose cell, t: a labelled neighbour of it
            m1, m2 = todo[pa] & (lab[pb] >= 0), todo[pb] & (lab[pa] >= 0)
            ss = np.concatenate([pa[m1], pb[m2]])
            lt = np.concatenate([lab[pb[m1]], lab[pa[m2]]])
            res = np.abs(_dot(pn[lt], centers[ss]) - pd[lt])
            best = np.full(n_cells, np.inf)
            np.minimum.at(best, ss, res)
            pick = np.full(n_cells, -1, dtype=np.int64)
            sel = res <= best[ss]
            pick[ss[sel]] = lt[sel]
            got = todo & (best < thr)
            if not got.any():
                break
            lab[got] = pick[got]
        for _ in range(2):
            riser = ~steep & (lab < 0) & (cn[:, 2] < np.cos(np.radians(20.0)))
            beside = np.zeros(n_cells, dtype=bool)
            beside[pa[steep[pb]]] = True
            beside[pb[steep[pa]]] = True
            if not (riser & beside).any():
                break
            steep = steep | (riser & beside)
    rest = ~steep & (lab < 0)
    if rest.any():
        extra, n_extra = _relabel(grow(rest), rest)
        lab[rest] = extra[rest] + count
    lab, count = _relabel(lab, lab >= 0)
    # the plane of a patch: its planar core cells (all its cells when it has none)
    planes = [fit(c[core[c]] if core[c].any() else c) for c in groups(lab, count)]
    # ---- walls: steep cells grouped by horizontal direction
    hd = cn[:, :2] / np.maximum(np.linalg.norm(cn[:, :2], axis=-1, keepdims=True), 1e-12)
    ok = steep[pa] & steep[pb] & (_dot(hd[pa], hd[pb]) > np.cos(np.radians(30.0)))
    wlab, wcount = _relabel(_components(n_cells, pa[ok], pb[ok]), steep)
    if wcount:
        size = np.bincount(wlab[steep], minlength=wcount)
        best = np.full(n_cells, -2.0)
        pick = np.full(n_cells, -1, dtype=np.int64)
        for s, t in ((pa, pb), (pb, pa)):  # single cells (corner chamfers) join the wall they face most
            m = steep[s] & steep[t] & (size[np.maximum(wlab[s], 0)] == 1) & (size[np.maximum(wlab[t], 0)] > 1)
            ss, tt = s[m], t[m]
            dot = _dot(hd[ss], hd[tt])
            o = np.argsort(dot, kind="stable")
            better = dot[o] > best[ss[o]]
            best[ss[o][better]], pick[ss[o][better]] = dot[o][better], wlab[tt[o][better]]
        wlab[pick >= 0] = pick[pick >= 0]
        wlab, wcount = _relabel(wlab, steep)
    cell_pid = np.where(steep, wlab + count, lab)
    assert (cell_pid >= 0).all()
    # ---- patches
    floor = hf.floor_level()
    patches: list[TerrainPatch] = []
    z_cells = np.stack([h00.ravel(), h10.ravel(), h11.ravel(), h01.ravel()], axis=-1)
    for k, cells in enumerate(groups(cell_pid, count + wcount)):
        w = area[cells]
        cen = (centers[cells] * w[:, None]).sum(axis=0) / w.sum()
        ij = np.stack(np.divmod(cells, cy), axis=-1)
        beam_axis = None
        if k < count:
            n, d = planes[k]
            tilt = np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0)))
            level = tilt <= SLOPE_MIN_DEG
            kind = "slope" if not level else "floor" if abs(cen[2] - floor) <= max(offset_tol, 0.02) else "support"
            t1 = np.array([1.0, 0.0, 0.0]) - n[0] * n
            if kind != "floor" and len(cells) >= 2:
                r = centers[cells, :2] - cen[:2]
                evals, evecs = np.linalg.eigh(r.T @ r)
                major, minor = evecs[:, 1], evecs[:, 0]
                length, width = np.ptp(r @ major) + dx, np.ptp(r @ minor) + dx
                # (a band of a curved ramp is no beam: a sloped beam falls along its length, the band across it)
                falls_along = level or abs(major @ n[:2]) >= abs(minor @ n[:2])
                narrow = width <= (beam_max_width_cells + 0.5) * dx and length >= 3.0 * width and length >= 4.0 * dx
                if narrow and falls_along:
                    kind = "beam"
                    beam_axis = np.array([major[0], major[1], -(n[0] * major[0] + n[1] * major[1]) / n[2]])
                    beam_axis /= np.linalg.norm(beam_axis)
                    if beam_axis[np.argmax(np.abs(beam_axis))] < 0:
                        beam_axis = -beam_axis
                    t1 = beam_axis.copy()
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
        else:
            kind = "wall"
            hn = (hd[cells] * w[:, None]).sum(axis=0)
            if np.linalg.norm(hn) < 1e-9 * w.sum():  # directions cancel (a spike): across the cells' long axis
                r = centers[cells, :2] - cen[:2]
                hn = np.linalg.eigh(r.T @ r + 1e-12 * np.eye(2))[1][:, 0]
            hn = hn / np.linalg.norm(hn)
            main = hd[cells] @ hn > np.cos(np.radians(15.0))  # without the corner chamfers that joined the wall
            if main.any():
                hn = (hd[cells][main] * w[main, None]).sum(axis=0)
                hn = hn / np.linalg.norm(hn)
            else:
                main[:] = True
            n = np.array([hn[0], hn[1], 0.0])
            d = float((centers[cells][main] @ n * w[main]).sum() / w[main].sum())
            t1 = np.cross([0.0, 0.0, 1.0], n)
            t2 = np.array([0.0, 0.0, 1.0])
        patches.append(
            TerrainPatch(
                k,
                kind,
                n,
                float(d),
                cen,
                float(w.sum()),
                ij,
                (hf.min_point + ij.min(axis=0) * dx, hf.min_point + (ij.max(axis=0) + 1) * dx),
                t1,
                t2,
                beam_axis,
                (float(z_cells[cells].min()), float(z_cells[cells].max())),
                hf.min_point.copy(),
                dx,
                (cx, cy),
            )
        )
    # ---- convex edges between patches and corners
    pn = np.stack([p.normal for p in patches])
    ea, eb = pa, pb
    n_x = (cx - 1) * cy  # the first n_x pairs are x-neighbours (i, j)-(i + 1, j), the rest y-neighbours
    ai, aj = np.divmod(ea, cy)
    is_x = np.arange(len(ea)) < n_x
    v0 = np.where(is_x, (ai + 1) * ny + aj, ai * ny + aj + 1)  # the shared mesh edge's grid vertices
    v1 = (ai + 1) * ny + aj + 1
    ida, idb = cell_pid[ea], cell_pid[eb]
    mid = 0.5 * (grid[v0] + grid[v1])
    eps = 0.02 * dx
    convex = (
        (ida != idb)
        & (_dot(pn[ida], centers[eb] - mid) < -eps)
        & (_dot(pn[idb], centers[ea] - mid) < -eps)
        & (_dot(pn[ida], pn[idb]) < cos_tol)
    )
    e0, e1, ida, idb, v0, v1 = grid[v0[convex]], grid[v1[convex]], ida[convex], idb[convex], v0[convex], v1[convex]
    if len(e0):
        steps = np.maximum(np.rint(np.linalg.norm(e1 - e0, axis=-1) / edge_spacing).astype(np.int64), 1)
        k = np.arange(steps.max() + 1)
        t = np.minimum(k[None, :] / steps[:, None], 1.0)
        valid = k[None, :] <= steps[:, None]
        pts = (e0[:, None, :] + t[..., None] * (e1 - e0)[:, None, :])[valid]
        owner = np.broadcast_to(np.arange(len(e0))[:, None], valid.shape)[valid]
        _, first = np.unique(np.rint(pts / 1e-5).astype(np.int64), axis=0, return_index=True)
        first = np.sort(first)
        edges, owner = pts[first], owner[first]
        edge_patches = np.stack([ida[owner], idb[owner]], axis=-1).astype(np.int32)
        edge_normals = pn[edge_patches]
        key = np.minimum(ida, idb) * len(patches) + np.maximum(ida, idb)
        vk = np.unique(np.stack([np.concatenate([v0, v1]), np.concatenate([key, key])], axis=-1), axis=0)
        verts, pairs_at = np.unique(vk[:, 0], return_counts=True)
        corners = grid[verts[pairs_at >= 2]]
    else:
        edges, edge_normals = np.zeros((0, 3)), np.zeros((0, 2, 3))
        edge_patches, corners = np.zeros((0, 2), dtype=np.int32), np.zeros((0, 3))
    return TerrainSegmentation(
        patches, cell_pid.reshape(cx, cy).astype(np.int32), edges, edge_normals, edge_patches, corners, hf
    )


def audit_human_terrain_misfit(
    motion: Any,
    terrain: Heightfield | None,
    ankle_height: float,
    seg: TerrainSegmentation | None = None,
    joints: Sequence[str] = ("left_foot", "right_foot"),
    speed: float = 0.3,
    deep: float = 0.03,
    max_height: float = 0.15,
    edge_radius: float | None = None,
    threshold_pct: float = 10.0,
) -> dict[str, Any]:
    """How well a human motion agrees with its terrain, per terrain class.

    Stance frames of the ankles ``joints`` come from speed alone (slower than ``speed`` m/s; the distance to a
    terrain that may be wrong is no evidence), without the frames more than ``max_height`` above the surface (a
    slow foot in the air). The misfit is the ankle joint's exact signed distance to the terrain minus
    ``ankle_height`` (the subject's ankle height above the sole): about 0 where the recording and the heightfield
    agree, positive for a raised heel, negative where the terrain is where the foot is. The class is that of the
    closest surface point: ``edge`` within ``edge_radius`` (default one cell) of a convex edge or on a wall,
    else ``floor``, ``flat_top`` (a raised level patch or beam) or ``slope``.

    Returns per class ``n`` (stance frames), ``p1_mm`` / ``p50_mm`` / ``p99_mm`` and ``pct_deeper_3cm`` (None
    without frames), ``non_floor_pct_deeper_3cm`` over the three non-floor classes, and ``flagged``: more than
    ``threshold_pct`` of the slope stance frames (at least 5) or of the non-floor stance frames (at least 10) is
    deeper than ``deep``."""
    from scipy.spatial import cKDTree

    hf = terrain if terrain is not None else Heightfield.flat()
    seg = seg if seg is not None else segment_terrain(hf)
    fps = float(motion.fps)
    window = min(required_sdf_window(ankle_height + max_height, hf.dx), (min(hf.shape) - 2) // 2)
    radius = hf.dx if edge_radius is None else float(edge_radius)
    tree = cKDTree(seg.convex_edges) if len(seg.convex_edges) else None
    kinds = seg.kinds
    vals: dict[str, list[np.ndarray]] = {c: [] for c in TERRAIN_CLASSES}
    for name in joints:
        p = np.asarray(motion.positions[:, motion.index(name)], dtype=np.float64)
        v = np.zeros(len(p))
        if len(p) > 1:
            d = np.linalg.norm(np.diff(p, axis=0), axis=-1) * fps
            v[1:-1], v[0], v[-1] = 0.5 * (d[1:] + d[:-1]), d[0], d[-1]
        slow = v < speed
        if not slow.any():
            continue
        q = p[slow]
        phi, g = hf.sdf(q, window=max(window, 1))
        misfit = phi - ankle_height
        keep = misfit <= max_height
        q, phi, g, misfit = q[keep], phi[keep], g[keep], misfit[keep]
        cp = q - phi[:, None] * g
        k = kinds[seg.patch_at_xy(cp[:, :2])]
        cls = np.where(k == "floor", "floor", np.where(k == "slope", "slope", "flat_top")).astype("<U8")
        edge = k == "wall"
        if tree is not None and len(cp):
            edge |= tree.query(cp)[0] <= radius
        cls[edge] = "edge"
        for c in TERRAIN_CLASSES:
            vals[c].append(misfit[cls == c])
    out: dict[str, Any] = {"ankle_height": float(ankle_height), "threshold_pct": float(threshold_pct)}
    pooled = {c: np.concatenate(v) if v else np.zeros(0) for c, v in vals.items()}
    for c, m in pooled.items():
        out[c] = (
            {
                "n": int(len(m)),
                "p1_mm": float(np.percentile(m, 1) * 1e3),
                "p50_mm": float(np.percentile(m, 50) * 1e3),
                "p99_mm": float(np.percentile(m, 99) * 1e3),
                "pct_deeper_3cm": float(100.0 * np.mean(m < -deep)),
            }
            if len(m)
            else {"n": 0, "p1_mm": None, "p50_mm": None, "p99_mm": None, "pct_deeper_3cm": None}
        )
    non_floor = np.concatenate([pooled[c] for c in ("flat_top", "slope", "edge")])
    out["non_floor_pct_deeper_3cm"] = float(100.0 * np.mean(non_floor < -deep)) if len(non_floor) else None
    slope = pooled["slope"]
    out["flagged"] = bool(
        (len(slope) >= 5 and 100.0 * np.mean(slope < -deep) > threshold_pct)
        or (len(non_floor) >= 10 and 100.0 * np.mean(non_floor < -deep) > threshold_pct)
    )
    return out


__all__ = [
    "PAD_BUCKET",
    "PATCH_KINDS",
    "PLANAR_OFFSET",
    "PLANAR_TOL_DEG",
    "SLOPE_MIN_DEG",
    "STEEP_DEG",
    "TERRAIN_CLASSES",
    "WALL_NZ",
    "Heightfield",
    "TerrainPatch",
    "TerrainSegmentation",
    "audit_human_terrain_misfit",
    "clearance_key",
    "closest_on_triangles",
    "heightfield_from_mesh",
    "hybrid_terrain_sdf",
    "pack_fast_terrain",
    "pack_heightfield",
    "read_obj_mesh",
    "required_sdf_window",
    "segment_terrain",
    "surface_height",
    "surface_normal",
    "terrain_sdf",
    "terrain_sdf_2x2",
    "terrain_sdf_jax",
    "window_flat_table",
    "window_max_height",
    "window_max_table",
]
