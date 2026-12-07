"""Collision sphere sets fitted to a robot link's collision geometry (numpy / scipy only).

A link's collision geometry is a list of convex *parts*, all in the link frame:

* :class:`SpherePart` and :class:`CapsulePart` are kept exactly: a sphere is copied, a capsule
  becomes a chain of spheres whose union contains it (:func:`capsule_spheres`);
* :class:`HullPart` (a mesh's convex hull, a box, a circumscribed cylinder) is covered greedily:

  candidates
      grid points inside each hull (spacing ``grid``), each with the radius of the largest
      sphere inscribed in that hull at that point (its smallest plane distance, exact for a convex
      hull) plus ``inflate``. A candidate sphere therefore reaches at most ``inflate`` beyond its
      hull: the *inflation bound*.
  targets
      area-weighted samples of the surface of the union of the link's parts (samples inside
      another part are dropped), minus those already covered by the exact spheres.
  greedy
      repeatedly take the candidate that covers the most uncovered targets (a target is covered
      when it lies inside the sphere or at most ``tol`` outside it) until ``target_frac`` of the
      targets are covered or ``max_spheres`` spheres are taken.

Coverage of a sphere set is measured on an independent, denser surface sample: the *gap* of a
surface point is its signed distance to the union of spheres, ``min_k |p - c_k| - r_k`` (> 0: the
point lies outside the union by that much, under-coverage).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial import ConvexHull, cKDTree

# ---------------------------------------------------------------------------------------- parts


@dataclass(frozen=True)
class SpherePart:
    """A sphere primitive of a link's geometry."""
    center: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class CapsulePart:
    """A segment ``p0 -> p1`` swept by a ball of ``radius``."""

    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius: float


@dataclass(frozen=True, eq=False)
class HullPart:
    """The convex hull of ``vertices`` ``[N, 3]``."""

    vertices: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "vertices", np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3))


Part = SpherePart | CapsulePart | HullPart


def box_vertices(half_size: Sequence[float], pos: Sequence[float] = (0, 0, 0),
                 rot: np.ndarray | None = None) -> np.ndarray:
    """The 8 corners of a box (half sizes, center ``pos``, rotation ``rot`` box -> link)."""
    hx, hy, hz = (float(x) for x in half_size)
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    rot = np.eye(3) if rot is None else np.asarray(rot, dtype=float)
    return corners @ rot.T + np.asarray(pos, dtype=float)


def cylinder_vertices(radius: float, half_length: float, pos: Sequence[float] = (0, 0, 0),
                      rot: np.ndarray | None = None, segments: int = 32) -> np.ndarray:
    """Vertices of a prism circumscribing a cylinder along its local z axis (it contains the
    cylinder; the excess is ``radius * (1 / cos(pi / segments) - 1)``, 0.5% of the radius for 32)."""
    rc = float(radius) / np.cos(np.pi / segments)
    a = 2 * np.pi * (np.arange(segments) + 0.5) / segments
    ring = np.stack([rc * np.cos(a), rc * np.sin(a)], axis=1)
    pts = np.concatenate([np.c_[ring, np.full(segments, -half_length)], np.c_[ring, np.full(segments, half_length)]])
    rot = np.eye(3) if rot is None else np.asarray(rot, dtype=float)
    return pts @ rot.T + np.asarray(pos, dtype=float)


# ------------------------------------------------------------------------------- hull helpers


def hull_planes(vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals ``N [F, 3]`` and offsets ``d [F]`` with ``N x <= d`` inside."""
    eq = ConvexHull(vertices).equations  # n.x + off <= 0 inside
    return eq[:, :3], -eq[:, 3]


def hull_surface_samples(vertices: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` area-weighted samples of the surface of the convex hull of ``vertices``."""
    h = ConvexHull(vertices)
    tri = vertices[h.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    face = rng.choice(len(tri), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[face]
    return t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])


def capsule_spheres(p0: np.ndarray, p1: np.ndarray, r: float,
                    spacing: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Spheres whose union contains the capsule ``p0 -> p1`` of radius ``r``: centers evenly along
    the segment at most ``spacing`` apart (default ``r``), each of radius ``sqrt(r^2 + (s/2)^2)``
    for the actual spacing ``s``, so they reach at most that minus ``r`` beyond the capsule."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    length = float(np.linalg.norm(p1 - p0))
    spacing = r if spacing is None else spacing
    n = max(1, int(np.ceil(length / spacing)) + 1) if length > 1e-9 else 1
    t = np.linspace(0, 1, n) if n > 1 else np.array([0.5])
    s = length / (n - 1) if n > 1 else 0.0
    centers = p0[None] + t[:, None] * (p1 - p0)[None]
    return centers, np.full(n, np.sqrt(r * r + (s / 2) ** 2))


def _unit_sphere(n: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def capsule_surface_samples(p0: np.ndarray, p1: np.ndarray, r: float, n: int,
                            rng: np.random.Generator) -> np.ndarray:
    """Area-uniform samples of a capsule surface (cylinder side and the two hemispherical caps)."""
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-12:
        return p0 + r * _unit_sphere(n, rng)
    a = axis / length
    tmp = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, tmp)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    side, caps = 2 * np.pi * r * length, 4 * np.pi * r * r
    n_side = int(round(n * side / (side + caps)))
    phi, t = rng.random(n_side) * 2 * np.pi, rng.random(n_side)
    pts_side = p0 + t[:, None] * axis + r * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    v = _unit_sphere(n - n_side, rng)
    base = np.where((v @ a)[:, None] >= 0, p1[None], p0[None])
    return np.concatenate([pts_side, base + r * v])


def part_surface_samples(part: Part, n: int, rng: np.random.Generator) -> np.ndarray:
    """``[n, 3]`` random points on the surface of a part (sphere, capsule or convex hull)."""
    if isinstance(part, SpherePart):
        return np.asarray(part.center) + part.radius * _unit_sphere(n, rng)
    if isinstance(part, CapsulePart):
        return capsule_surface_samples(np.asarray(part.p0), np.asarray(part.p1), part.radius, n, rng)
    return hull_surface_samples(part.vertices, n, rng)


def part_area(part: Part) -> float:
    if isinstance(part, SpherePart):
        return 4 * np.pi * part.radius ** 2
    if isinstance(part, CapsulePart):
        length = float(np.linalg.norm(np.subtract(part.p1, part.p0)))
        return 2 * np.pi * part.radius * length + 4 * np.pi * part.radius ** 2
    return float(ConvexHull(part.vertices).area)


def _segment_distance(points: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    d = p1 - p0
    den = float(d @ d)
    t = np.zeros(len(points)) if den < 1e-24 else np.clip((points - p0) @ d / den, 0.0, 1.0)
    return np.linalg.norm(points - (p0 + t[:, None] * d), axis=1)


def part_depth(points: np.ndarray, part: Part, planes: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Signed depth of points in a part (> 0 inside; for a hull the smallest plane distance, which
    is the exact depth inside and a lower bound of the distance outside, negated). ``planes``: the hull's
    :func:`hull_planes`, if already computed."""
    if isinstance(part, SpherePart):
        return part.radius - np.linalg.norm(points - np.asarray(part.center), axis=1)
    if isinstance(part, CapsulePart):
        return part.radius - _segment_distance(points, np.asarray(part.p0, float), np.asarray(part.p1, float))
    normals, offsets = hull_planes(part.vertices) if planes is None else planes
    return (offsets[None] - points @ normals.T).min(axis=1)


def union_surface_samples(parts: Sequence[Part], n_total: int, rng: np.random.Generator,
                          eps: float = 1e-4, min_per_part: int = 16) -> np.ndarray:
    """Area-weighted samples of the surface of the union of ``parts`` (samples more than ``eps``
    inside another part are dropped)."""
    areas = np.array([part_area(p) for p in parts])
    counts = np.maximum(min_per_part, np.round(n_total * areas / areas.sum()).astype(int))
    planes = [None if isinstance(p, (SpherePart, CapsulePart)) else hull_planes(p.vertices) for p in parts]
    out = []
    for k, (part, c) in enumerate(zip(parts, counts, strict=True)):
        pts = part_surface_samples(part, int(c), rng)
        for j, other in enumerate(parts):
            if j != k and len(pts):
                pts = pts[part_depth(pts, other, planes[j]) <= eps]
        out.append(pts)
    return np.concatenate(out) if out else np.zeros((0, 3))


# ----------------------------------------------------------------------------------- coverage


def coverage_gap(points: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """``[P]`` distance of each point outside the union of spheres (<= 0: covered)."""
    gap = np.full(len(points), np.inf)
    for s in range(0, len(centers), 64):
        c, r = centers[s:s + 64], radii[s:s + 64]
        gap = np.minimum(gap, (np.linalg.norm(points[:, None] - c[None], axis=-1) - r[None]).min(axis=1))
    return gap


def coverage_stats(gap: np.ndarray) -> dict[str, float]:
    """Summary of coverage gaps (m) in mm: shares of points covered / within 1, 2, 5 mm, and the
    under-coverage percentiles and maximum."""
    if len(gap) == 0:
        return {"n_points": 0}
    g = 1000.0 * np.asarray(gap)
    under = np.clip(g, 0, None)
    return {
        "n_points": int(len(g)),
        "frac_covered": float((g <= 0).mean()),
        "frac_within_1mm": float((g <= 1).mean()),
        "frac_within_2mm": float((g <= 2).mean()),
        "frac_within_5mm": float((g <= 5).mean()),
        "under_p50_mm": float(np.percentile(under, 50)),
        "under_p99_mm": float(np.percentile(under, 99)),
        "under_max_mm": float(under.max()),
    }


# ---------------------------------------------------------------------------------------- fit


@dataclass(frozen=True)
class FitSettings:
    """Settings of one link's fit (see the module docstring).

    Attributes:
        grid: candidate grid spacing (m).
        inflate: radius added to each inscribed candidate sphere (m), the inflation bound.
        tol: a surface target counts as covered at most this far outside a sphere (m).
        target_frac: stop when this share of the targets is covered.
        max_spheres: at most this many greedy spheres per link (exact primitives not counted).
        n_targets: surface targets of the greedy fit.
        min_radius: smallest candidate radius (m), inflation included.
        capsule_spacing: largest center spacing of capsule chains (m; at most the capsule radius).
        n_check: surface samples of the independent coverage check.
        seed: random seed (targets and check samples use different streams).
    """

    grid: float = 0.006
    inflate: float = 0.003
    tol: float = 0.002
    target_frac: float = 0.99
    max_spheres: int = 16
    n_targets: int = 6000
    min_radius: float = 0.004
    capsule_spacing: float = 0.03
    n_check: int = 20000
    seed: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


@dataclass
class LinkSpheres:
    """Spheres of one link and their fit report."""

    centers: np.ndarray
    radii: np.ndarray
    kinds: list[str] = field(default_factory=list)  # "sphere", "capsule" or "hull" per sphere
    report: dict = field(default_factory=dict)


def _grid_candidates(vertices: np.ndarray, normals: np.ndarray, offsets: np.ndarray, grid: float,
                     inflate: float, min_radius: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    ext = hi - lo
    h = min(grid, max(1e-3, 0.5 * float(np.sort(ext)[0])))  # thin hulls get points too
    axes = [np.arange(a + 0.5 * ((b - a) % h), b + 1e-9, h) for a, b in zip(lo, hi, strict=True)]
    axes = [x if len(x) else np.array([(a + b) / 2]) for x, a, b in zip(axes, lo, hi, strict=True)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    depth = (offsets[None] - g @ normals.T).min(axis=1)
    keep = depth > max(0.0, min_radius - inflate)
    if not keep.any():  # degenerate sliver: its vertex mean
        c = vertices.mean(axis=0, keepdims=True)
        return c, np.array([max(0.0, float((offsets - normals @ c[0]).min())) + inflate])
    return g[keep], depth[keep] + inflate


def greedy_cover(hulls: Sequence[np.ndarray], targets: np.ndarray, settings: FitSettings,
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy sphere cover of ``targets`` by inscribed candidates of the ``hulls``.

    Returns the centers, radii and each sphere's inflation bound (radius minus the depth of its
    center in its own hull, <= ``settings.inflate``).
    """
    cands, rads, depth = [], [], []
    for v in hulls:
        normals, offsets = hull_planes(v)
        c, r = _grid_candidates(v, normals, offsets, settings.grid, settings.inflate, settings.min_radius)
        cands.append(c)
        rads.append(r)
        depth.append((offsets[None] - c @ normals.T).min(axis=1))
    centers, radii, depths = np.concatenate(cands), np.concatenate(rads), np.concatenate(depth)
    if len(targets) == 0:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    tree = cKDTree(targets)
    hits = tree.query_ball_point(centers, radii + settings.tol, return_sorted=False)
    rows = np.concatenate([np.full(len(h), k) for k, h in enumerate(hits)])
    cols = np.concatenate([np.asarray(h, dtype=np.int64) for h in hits])
    if len(rows) == 0:
        raise RuntimeError("no candidate sphere reaches any surface target")
    a = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(centers), len(targets)))
    uncovered = np.ones(len(targets), dtype=np.float32)
    chosen: list[int] = []
    while len(chosen) < settings.max_spheres:
        gain = a @ uncovered
        k = int(np.argmax(gain))
        if gain[k] <= 0:
            break
        chosen.append(k)
        uncovered[a[k].indices] = 0.0
        if 1.0 - uncovered.mean() >= settings.target_frac:
            break
    idx = np.array(chosen, dtype=np.int64)
    return centers[idx], radii[idx], radii[idx] - np.maximum(depths[idx], 0.0)


_DEFAULT_FIT_SETTINGS = FitSettings()


def fit_link(parts: Sequence[Part], settings: FitSettings = _DEFAULT_FIT_SETTINGS) -> LinkSpheres:
    """Sphere set of one link's collision parts (module docstring) and its report: sphere counts,
    the settings, the inflation bound (largest reach of a sphere beyond the part it was fitted to,
    mm) and the coverage gap statistics on ``settings.n_check`` independent surface samples."""
    if not parts:
        raise ValueError("no collision parts")
    rng_targets = np.random.default_rng(settings.seed)
    rng_check = np.random.default_rng(settings.seed + 1_000_003)
    centers, radii, kinds, reach = [], [], [], []
    for p in parts:
        if isinstance(p, SpherePart):
            centers.append(np.asarray(p.center, dtype=float)[None])
            radii.append(np.array([p.radius]))
            kinds.append("sphere")
            reach.append(0.0)
        elif isinstance(p, CapsulePart):
            c, r = capsule_spheres(np.asarray(p.p0), np.asarray(p.p1), p.radius,
                                   spacing=min(p.radius, settings.capsule_spacing))
            centers.append(c)
            radii.append(r)
            kinds += ["capsule"] * len(r)
            reach.append(float(r[0] - p.radius))
    hulls = [p.vertices for p in parts if isinstance(p, HullPart)]
    n_exact = sum(len(r) for r in radii)
    report: dict = {"parts": {"sphere": sum(isinstance(p, SpherePart) for p in parts),
                              "capsule": sum(isinstance(p, CapsulePart) for p in parts), "hull": len(hulls)}}
    if hulls:
        targets = union_surface_samples(parts, settings.n_targets, rng_targets)
        if n_exact:
            targets = targets[coverage_gap(targets, np.concatenate(centers), np.concatenate(radii)) > settings.tol]
        c, r, bound = greedy_cover(hulls, targets, settings)
        centers.append(c)
        radii.append(r)
        kinds += ["hull"] * len(r)
        reach.append(float(bound.max()) if len(bound) else 0.0)
        report["targets"] = int(len(targets))
    c_all = np.concatenate(centers) if centers else np.zeros((0, 3))
    r_all = np.concatenate(radii) if radii else np.zeros(0)
    check = union_surface_samples(parts, settings.n_check, rng_check)
    report.update({
        "spheres": int(len(r_all)),
        "settings": settings.to_dict(),
        "inflation_bound_mm": float(1000.0 * max(reach)) if reach else 0.0,
        "coverage": coverage_stats(coverage_gap(check, c_all, r_all)),
    })
    return LinkSpheres(c_all, r_all, kinds, report)


def spheres_overlap(centers_a: np.ndarray, radii_a: np.ndarray, centers_b: np.ndarray, radii_b: np.ndarray,
                    margin: float = 0.0) -> float:
    """Smallest signed distance between two sphere sets (< 0: they overlap)."""
    d = np.linalg.norm(centers_a[:, None] - centers_b[None], axis=-1) - radii_a[:, None] - radii_b[None]
    return float(d.min() - margin)


# ------------------------------------------------------------------------------ floor points


def fibonacci_directions(n: int, offset: float = 0.5) -> np.ndarray:
    """``[n, 3]`` unit vectors spread evenly over the sphere (Fibonacci lattice; ``offset`` in
    ``(0, 1)`` shifts the lattice, so two offsets give two different direction sets)."""
    k = np.arange(n) + offset
    z = 1.0 - 2.0 * k / n
    phi = np.pi * (3.0 - np.sqrt(5.0)) * k
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def support_points(vertices: np.ndarray, tol: float = 0.001, n_dirs: int = 50_000,
                   n_check: int = 400_000) -> tuple[np.ndarray, dict]:
    """Few vertices of a convex hull that bound it from below in every orientation.

    The lowest point of a convex hull along a direction ``u`` (unit, e.g. world down expressed in
    the link frame) is a vertex, at ``max_v u . v`` (the support function). This picks, greedily, a
    subset ``S`` of the hull vertices with ``max_v u . v - max_{s in S} u . s <= tol`` for every
    ``u`` of ``n_dirs`` directions spread over the sphere: a floor constraint on the points of
    ``S`` then keeps the whole hull above the floor up to ``tol``, in any orientation of the link.

    Returns the indices of ``S`` into ``vertices`` and a report: the number of hull vertices and of
    points, ``tol`` and the largest support error on ``n_check`` other directions (mm).
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    hull_idx = ConvexHull(v).vertices
    hv = v[hull_idx]
    dirs = fibonacci_directions(n_dirs)
    s = dirs @ hv.T  # [D, H] support values per vertex
    best = s.max(axis=1)
    cur = np.full(len(dirs), -np.inf)
    chosen: list[int] = []
    while True:
        viol = best - cur > tol
        if not viol.any():
            break
        # the vertex that is within tol of the support in the most still-violated directions
        gain = (s[viol] >= best[viol, None] - tol).sum(axis=0)
        k = int(np.argmax(gain))
        chosen.append(k)
        cur = np.maximum(cur, s[:, k])
    sel = np.asarray(chosen, dtype=np.int64)
    check = fibonacci_directions(n_check, offset=0.25)
    err = np.zeros(len(check))
    for a in range(0, len(check), 50_000):  # in chunks: [n_check, H] would be large
        c = check[a:a + 50_000]
        err[a:a + 50_000] = (c @ hv.T).max(axis=1) - (c @ hv[sel].T).max(axis=1)
    report = {"hull_vertices": int(len(hv)), "points": int(len(sel)), "tol_mm": 1000.0 * tol,
              "n_dirs": int(n_dirs), "n_check": int(n_check), "max_error_mm": float(1000.0 * err.max())}
    return hull_idx[sel], report


__all__ = [
    "CapsulePart",
    "FitSettings",
    "HullPart",
    "LinkSpheres",
    "Part",
    "SpherePart",
    "box_vertices",
    "capsule_spheres",
    "capsule_surface_samples",
    "coverage_gap",
    "coverage_stats",
    "cylinder_vertices",
    "fibonacci_directions",
    "fit_link",
    "greedy_cover",
    "hull_planes",
    "hull_surface_samples",
    "part_depth",
    "part_surface_samples",
    "spheres_overlap",
    "support_points",
    "union_surface_samples",
]
