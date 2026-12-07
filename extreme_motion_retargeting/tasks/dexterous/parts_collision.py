"""Simulator-aligned convex-hull collision geometry, convex-parts SDF grids and clearance projection.

In MuJoCo (and downstream physics simulators such as DMA / TopoRetarget), every ``<collision>`` mesh of
the robot hand collides as its convex hull against the object's convex decomposition (``--object-parts``).
For hands whose CAD link meshes are hollow or recessed shells (e.g. Wuji Hand 2.2, whose STL shells sit
4--15 mm inside their own convex hulls) and objects whose convex parts fill concavities, sampling the
concave hand STL surface or polishing against the concave object mesh leaves multi-millimeter penetration
in the simulator.

This module provides the opt-in convex-parts geometry shared across all stages when configured:

* :func:`robot_hull_collision`: per-collision-element convex-hull samples and facet planes of the robot
  hand (cached on disk via :mod:`extreme_motion_retargeting.array_cache`), for the keypoint prior, the
  main frax SQP solve, the surface polish and the final clearance projection;
* :func:`parts_sdf_grid`: regular signed-distance grid (:class:`ObjectSDFGrid`) of the union of an
  object's convex parts (internal seams removed, exact half-space inside test, cached on disk), for
  anchor depth clamping and the surface polish;
* :func:`make_parts_projector` / :func:`project_parts_trajectory`: compiled JAX + ElastiQP sequential
  clearance projection enforcing bidirectional non-penetration (hand link hulls in object part planes
  and object part hulls in hand link planes) plus cross-finger self-collision clearance, while preserving
  temporal smoothness and active contact-pad reach.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from extreme_motion_retargeting.tasks.dexterous.object_parts import _merged_equations, reduced_part_planes

INSIDE_CHUNK = 100_000
CHUNK = 64
PART_BUCKETS = (8, 16, 32, 64)
_PARTS_GRID_MEMO = None


def part_bucket(n: int) -> int:
    """Smallest bucket of :data:`PART_BUCKETS` (or next power of two above them) holding ``n`` parts."""
    for b in PART_BUCKETS:
        if n <= b:
            return b
    return 1 << int(math.ceil(math.log2(max(n, 1))))


def _farthest_points(points: np.ndarray, k: int, mandatory: np.ndarray | None = None) -> np.ndarray:
    """Up to ``k`` spread-out points from ``points [N, 3]``, keeping ``mandatory`` first when they fit."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if mandatory is not None and len(mandatory) > 0:
        mand = np.unique(np.asarray(mandatory, np.float64).reshape(-1, 3), axis=0)
        if len(mand) >= k:
            return _farthest_points(mand, k, None)
        if len(pts) <= k - len(mand):
            return np.vstack([mand, pts])
        rem = k - len(mand)
        d = np.min(np.sum((pts[:, None] - mand[None]) ** 2, -1), 1)
        chosen = []
        for _ in range(rem):
            j = int(np.argmax(d))
            chosen.append(pts[j])
            d = np.minimum(d, np.sum((pts - pts[j]) ** 2, -1))
        return np.vstack([mand, np.stack(chosen)]) if chosen else mand
    if len(pts) <= k:
        return pts.copy()
    sel = [int(np.argmin(np.sum((pts - pts.mean(0)) ** 2, 1)))]
    d = np.sum((pts - pts[sel[0]]) ** 2, 1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, np.sum((pts - pts[j]) ** 2, 1))
    return pts[np.asarray(sel)]


def hull_samples_and_planes(vertices: np.ndarray, *, n_samples: int = 384, max_planes: int = 32,
                            edge_step: float = 0.0015, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boundary samples ``[<= n_samples, 3]`` (hull vertices + edges + faces) and outer facet planes
    ``[<= max_planes, 4]`` of the convex hull of ``vertices``."""
    import trimesh

    pts = np.unique(np.asarray(vertices, np.float64).reshape(-1, 3), axis=0)
    planes, hv, _ = reduced_part_planes(pts, max_planes)
    hull = ConvexHull(hv)
    ch = trimesh.Trimesh(vertices=hv, faces=hull.simplices, process=False)
    edges = hv[ch.edges_unique]
    elen = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
    extra = [hv]
    for (a, b), length in zip(edges, elen, strict=True):
        n = int(length / max(edge_step, 1e-4))
        if n > 1:
            t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
            extra.append((1.0 - t) * a + t * b)
    sp, _ = trimesh.sample.sample_surface(ch, max(2048, 8 * int(n_samples)), seed=seed)
    extra.append(np.asarray(sp, np.float64))
    pool = np.vstack(extra)
    corners = _farthest_points(hv, min(len(hv), max(16, int(n_samples) // 4)))
    samples = _farthest_points(pool, int(n_samples), mandatory=corners)
    return samples, planes


def robot_hull_collision(robot: Any, excluded_links: Sequence[str] = (), *, samples_per_geom: int = 384,
                         max_planes: int = 40, surface_spacing: float = 0.002) -> dict[str, np.ndarray]:
    """Convex-hull collision representation of ``robot``'s non-excluded URDF collision elements.

    Returns a dictionary of numpy arrays (cached on disk by URDF / mesh / code digest):
    * ``surf_local [Ns, 3]``, ``surf_link [Ns]`` (sorted ascending): link-frame convex-hull samples for
      :class:`~extreme_motion_retargeting.tasks.dexterous.model.HandModel` and
      :class:`~extreme_motion_retargeting.tasks.dexterous.interaction_mesh.InteractionMeshRetargeter`;
    * ``geom_link [G]``, ``geom_pts [G, S, 3]``, ``geom_mask [G, S]``, ``geom_eq [G, H, 4]``,
      ``geom_center [G, 3]``, ``geom_radius [G]``: per-geom convex hulls for :func:`make_parts_projector`.
    """
    import scipy

    from extreme_motion_retargeting.array_cache import array_key, cached_arrays
    from extreme_motion_retargeting.geometry.mesh import voxel_downsample_indices

    tree = robot.kinematics
    excl = tuple(sorted(set(str(x) for x in excluded_links)))
    urdf_bytes = robot.config.urdf_path.read_bytes()
    mesh_blobs = []
    for link in tree.link_names:
        for spec in tree.collision[link]:
            if spec.mesh_path is not None:
                mesh_blobs.append(spec.mesh_path.read_bytes())

    def build() -> dict[str, np.ndarray]:
        S, H = int(samples_per_geom), int(max_planes)
        g_link, g_pts, g_mask, g_eq, g_cen, g_rad = [], [], [], [], [], []
        s_pts, s_link = [], []
        excl_set = set(excl)
        for li, lname in enumerate(tree.link_names):
            if lname in excl_set or not tree.collision[lname]:
                continue
            link_pool, link_hv = [], []
            for k, spec in enumerate(tree.collision[lname]):
                mesh = spec.load()
                verts = np.asarray(mesh.vertices, np.float64)
                if len(np.unique(verts, axis=0)) < 4:
                    continue
                pts, eq = hull_samples_and_planes(verts, n_samples=S, max_planes=H, seed=17 * li + k)
                hv = verts[ConvexHull(np.unique(verts, axis=0)).vertices]
                p_pad = np.repeat(pts[:1], S, axis=0)
                p_pad[: len(pts)] = pts
                m_pad = np.zeros(S, bool)
                m_pad[: len(pts)] = True
                e_pad = np.zeros((H, 4), np.float64)
                e_pad[:, 3] = -1e3
                e_pad[: len(eq)] = eq
                cen = 0.5 * (hv.min(0) + hv.max(0))
                rad = float(np.linalg.norm(hv - cen, axis=1).max())
                g_link.append(li)
                g_pts.append(p_pad)
                g_mask.append(m_pad)
                g_eq.append(e_pad)
                g_cen.append(cen)
                g_rad.append(rad)
                link_pool.append(pts)
                link_hv.append(hv)
            if link_pool:
                all_p = np.vstack(link_pool)
                hv_all = np.unique(np.vstack(link_hv), axis=0)
                keep = voxel_downsample_indices(all_p, surface_spacing)
                merged = np.unique(np.vstack([hv_all, all_p[keep]]), axis=0)
                s_pts.append(merged)
                s_link.append(np.full(len(merged), li, np.int64))
        return {
            "surf_local": np.vstack(s_pts),
            "surf_link": np.concatenate(s_link),
            "geom_link": np.asarray(g_link, np.int64),
            "geom_pts": np.stack(g_pts),
            "geom_mask": np.stack(g_mask),
            "geom_eq": np.stack(g_eq),
            "geom_center": np.stack(g_cen),
            "geom_radius": np.asarray(g_rad, np.float64),
        }

    code = (build, hull_samples_and_planes, _farthest_points, reduced_part_planes, _merged_equations)
    key = array_key(code, str(robot.config.name), excl, int(samples_per_geom), int(max_planes),
                    float(surface_spacing), urdf_bytes, *mesh_blobs, np.__version__, scipy.__version__)
    return cached_arrays("robot_hulls", key, build)


def object_part_samples(parts: Sequence[np.ndarray], part_ids: Sequence[int], *,
                        n_samples: int = 384) -> tuple[np.ndarray, np.ndarray]:
    """Boundary samples ``[P, n_samples, 3]`` and validity mask ``[P, n_samples]`` of the kept parts of a
    :class:`~extreme_motion_retargeting.tasks.dexterous.object_parts.ConvexPartsObject` (cached on disk)."""
    import scipy

    from extreme_motion_retargeting.array_cache import array_key, cached_arrays

    kept = [np.asarray(parts[int(i)], np.float64).reshape(-1, 3) for i in part_ids]
    S = int(n_samples)

    def build() -> dict[str, np.ndarray]:
        p_out, m_out = [], []
        for k, v in enumerate(kept):
            pts, _ = hull_samples_and_planes(v, n_samples=S, max_planes=8, seed=k)
            pad = np.repeat(pts[:1], S, axis=0)
            pad[: len(pts)] = pts
            mk = np.zeros(S, bool)
            mk[: len(pts)] = True
            p_out.append(pad)
            m_out.append(mk)
        return {"pts": np.stack(p_out), "mask": np.stack(m_out)}

    code = (build, hull_samples_and_planes, _farthest_points)
    data = cached_arrays("part_samples", array_key(code, kept, S, np.__version__, scipy.__version__), build)
    return data["pts"], data["mask"]


def _part_body_groups(obj: Any) -> tuple[int, ...]:
    """Rigid-body group id per kept part of ``obj`` (0 for all parts of a rigid object; identical-pose
    groups for a per-part articulated object)."""
    P = obj.num_parts
    if not getattr(obj, "per_part", False) or P <= 1:
        return (0,) * P
    groups = [-1] * P
    gid = 0
    for i in range(P):
        if groups[i] >= 0:
            continue
        groups[i] = gid
        for j in range(i + 1, P):
            if groups[j] < 0 and np.allclose(obj.rotations[:, i], obj.rotations[:, j], atol=1e-7) \
                    and np.allclose(obj.origins[:, i], obj.origins[:, j], atol=1e-7):
                groups[j] = gid
        gid += 1
    return tuple(groups)


def part_outer_geometry(
    obj: Any, *, n_samples: int = 384, seam_eps: float = 2e-4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seam-filtered outer boundary samples ``(pts [P, S, 3], mask [P, S])`` and outer-facet plane mask
    ``outer_planes [P, H]`` for ``obj`` (:class:`ConvexPartsObject`), cached on disk.

    Internal CoACD cut faces shared between parts of the same rigid body are marked ``False`` in
    ``outer_planes`` so penetrating hand samples exit through true exterior facets rather than being
    pushed sideways across internal seams, and buried internal-seam samples are omitted from ``pts``.
    """
    import scipy
    import trimesh

    from extreme_motion_retargeting.array_cache import array_key, cached_arrays

    kept = [np.asarray(obj.parts[int(i)], np.float64).reshape(-1, 3) for i in obj.part_ids]
    eqs = np.asarray(obj.equations, np.float64)
    groups = _part_body_groups(obj)
    S = int(n_samples)
    P, H = eqs.shape[:2]

    def build() -> dict[str, np.ndarray]:
        hvs, full_eqs, lo_b, hi_b = [], [], [], []
        for v in kept:
            u = np.unique(v, axis=0)
            hull = ConvexHull(u)
            hv = u[hull.vertices]
            hvs.append(hv)
            full_eqs.append(_merged_equations(hull))
            lo_b.append(hv.min(0))
            hi_b.append(hv.max(0))

        def buried_in_siblings(pts_q: np.ndarray, p_idx: int, eps: float) -> np.ndarray:
            hit = np.zeros(len(pts_q), bool)
            gp = groups[p_idx]
            for q_idx in range(P):
                if q_idx == p_idx or groups[q_idx] != gp:
                    continue
                in_box = np.all((pts_q >= lo_b[q_idx] - eps) & (pts_q <= hi_b[q_idx] + eps), axis=1)
                if not in_box.any():
                    continue
                sub = np.flatnonzero(in_box & ~hit)
                if len(sub):
                    eq_q = full_eqs[q_idx]
                    inside_q = (pts_q[sub] @ eq_q[:, :3].T + eq_q[:, 3]).max(1) < -eps
                    hit[sub[inside_q]] = True
            return hit

        p_out, m_out, out_pl = [], [], np.zeros((P, H), bool)
        for p_idx, hv in enumerate(hvs):
            hull = ConvexHull(hv)
            ch = trimesh.Trimesh(vertices=hv, faces=hull.simplices, process=False)
            edges = hv[ch.edges_unique]
            elen = np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1)
            pool_list = [hv]
            for (a, b), length in zip(edges, elen, strict=True):
                n = int(length / 0.0012)
                if n > 1:
                    t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
                    pool_list.append((1.0 - t) * a + t * b)
            sp, _ = trimesh.sample.sample_surface(ch, max(2048, 8 * S), seed=p_idx)
            pool_list.append(np.asarray(sp, np.float64))
            pool = np.vstack(pool_list)
            keep_p = ~buried_in_siblings(pool, p_idx, seam_eps)
            hv_keep = hv[~buried_in_siblings(hv, p_idx, seam_eps)]
            src = pool[keep_p] if int(keep_p.sum()) >= 16 else pool
            corners = _farthest_points(hv_keep if len(hv_keep) >= 4 else hv, min(len(hv), max(16, S // 4)))
            pts = _farthest_points(src, S, mandatory=corners if len(hv_keep) >= 4 else None)
            pad = np.repeat(pts[:1], S, axis=0)
            pad[: len(pts)] = pts
            mk = np.zeros(S, bool)
            mk[: len(pts)] = True
            p_out.append(pad)
            m_out.append(mk)

            # Classify each reduced facet plane of part p_idx as outer vs internal seam
            eq_p = eqs[p_idx]
            valid_h = eq_p[:, 3] > -500.0
            outer_h = np.zeros(H, bool)
            for h_idx in np.flatnonzero(valid_h):
                n_h, b_h = eq_p[h_idx, :3], eq_p[h_idx, 3]
                on_face = hv[np.abs(hv @ n_h + b_h) < 1e-4]
                if len(on_face) == 0:
                    on_face = hv[np.argsort(np.abs(hv @ n_h + b_h))[:3]]
                cen_f = on_face.mean(0, keepdims=True)
                probe = np.vstack([cen_f, 0.8 * on_face + 0.2 * cen_f, 0.5 * (on_face + cen_f)]) + 5e-4 * n_h
                buried_frac = float(np.mean(buried_in_siblings(probe, p_idx, 1e-4)))
                outer_h[h_idx] = buried_frac <= 0.75
            if not outer_h.any():
                outer_h = valid_h.copy()
            out_pl[p_idx] = outer_h

        return {"pts": np.stack(p_out), "mask": np.stack(m_out), "outer": out_pl}

    code = (build, _farthest_points, _merged_equations)
    key = array_key(code, kept, eqs, groups, S, float(seam_eps), np.__version__, scipy.__version__)
    data = cached_arrays("part_outer", key, build)
    return data["pts"], data["mask"], data["outer"]


def build_parts_sdf_grid(parts: Sequence[np.ndarray], *, spacing: float = 0.002, margin: float = 0.03,
                         surface_samples: int = 300_000, seam_eps: float = 2e-4) -> Any:
    """Build an :class:`~extreme_motion_retargeting.human.penetration_fix.ObjectSDFGrid` of the union of
    convex ``parts`` (object frame, meters), removing internal seam faces between overlapping parts."""
    import trimesh

    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid

    hulls, eqs, lo_list, hi_list = [], [], [], []
    for v in parts:
        pts = np.unique(np.asarray(v, np.float64).reshape(-1, 3), axis=0)
        if len(pts) < 4:
            continue
        h = ConvexHull(pts)
        ch = trimesh.Trimesh(vertices=pts, faces=h.simplices, process=False)
        eq = _merged_equations(h)
        hulls.append(ch)
        eqs.append(eq)
        lo_list.append(pts.min(0))
        hi_list.append(pts.max(0))
    if not hulls:
        raise ValueError("no valid convex part with >= 4 distinct vertices for parts_sdf_grid")
    lo = np.min(np.stack(lo_list), axis=0) - margin
    hi = np.max(np.stack(hi_list), axis=0) + margin
    axes = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)

    areas = np.array([max(float(ch.area), 1e-12) for ch in hulls])
    counts = np.maximum(256, np.round(surface_samples * areas / areas.sum()).astype(int))
    outer_chunks, all_chunks = [], []
    for p_idx, (ch, cnt) in enumerate(zip(hulls, counts, strict=True)):
        sp, _ = trimesh.sample.sample_surface(ch, int(cnt), seed=p_idx)
        sp = np.asarray(sp, np.float64)
        all_chunks.append(sp)
        keep = np.ones(len(sp), bool)
        for q_idx, (lo_q, hi_q, eq_q) in enumerate(zip(lo_list, hi_list, eqs, strict=True)):
            if q_idx == p_idx:
                continue
            in_box = np.all((sp >= lo_q - seam_eps) & (sp <= hi_q + seam_eps), axis=1)
            if not in_box.any():
                continue
            sub = np.flatnonzero(in_box)
            inside_q = (sp[sub] @ eq_q[:, :3].T + eq_q[:, 3]).max(1) < -seam_eps
            keep[sub[inside_q]] = False
        if keep.any():
            outer_chunks.append(sp[keep])
    boundary = np.vstack(outer_chunks) if outer_chunks else np.vstack(all_chunks)
    dist, _ = cKDTree(boundary).query(G)

    inside = np.zeros(len(G), bool)
    band = np.flatnonzero(dist < margin)
    for a in range(0, len(band), INSIDE_CHUNK):
        part_idx = band[a:a + INSIDE_CHUNK]
        gp = G[part_idx]
        hit = np.zeros(len(gp), bool)
        for lo_q, hi_q, eq_q in zip(lo_list, hi_list, eqs, strict=True):
            cand = np.flatnonzero(~hit & np.all((gp >= lo_q) & (gp <= hi_q), axis=1))
            if len(cand):
                hit[cand] |= (gp[cand] @ eq_q[:, :3].T + eq_q[:, 3]).max(1) <= 0.0
        inside[part_idx] = hit
    vals = np.where(inside, -dist, dist).reshape([len(a) for a in axes])
    return ObjectSDFGrid(origin=lo.astype(np.float64), spacing=float(spacing), values=vals.astype(np.float32))


def parts_sdf_grid(parts: Sequence[np.ndarray], cache_dir: Path | None, **kw: Any) -> Any:
    """Cached :func:`build_parts_sdf_grid` (mirrors :meth:`ObjectSDFGrid.cached`)."""
    from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid
    from extreme_motion_retargeting.prep import fast_prep

    if cache_dir is None:
        return build_parts_sdf_grid(parts, **kw)
    h = hashlib.sha1(b"parts_sdf_v1")
    h.update(str(len(parts)).encode())
    for p in parts:
        arr = np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3))
        h.update(str(arr.shape).encode() + arr.tobytes())
    h.update(repr(sorted(kw.items())).encode())
    path = Path(cache_dir) / f"parts_sdf_{h.hexdigest()[:20]}.npz"
    if fast_prep():
        global _PARTS_GRID_MEMO
        if _PARTS_GRID_MEMO is None:
            from extreme_motion_retargeting.prep import Memo

            _PARTS_GRID_MEMO = Memo(limit=8)
        if path.is_file():
            return _PARTS_GRID_MEMO.get(str(path.resolve()), lambda: ObjectSDFGrid._read(path))
    if path.is_file():
        return ObjectSDFGrid._read(path)

    def store() -> ObjectSDFGrid:
        grid = build_parts_sdf_grid(parts, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + f".tmp{np.random.randint(1 << 30)}.npz")
        np.savez_compressed(tmp, origin=grid.origin, spacing=grid.spacing, values=grid.values)
        tmp.replace(path)
        return grid

    if fast_prep():
        from extreme_motion_retargeting.prep import build_lock

        with build_lock(path):
            return ObjectSDFGrid._read(path) if path.is_file() else store()
    return store()


# --------------------------------------------------------------------------- JAX + ElastiQP projector
STEP_T_M, STEP_ROT_RAD, STEP_JOINT_RAD = 0.003, 0.05, 0.10
TOTAL_T_M, TOTAL_ROT_RAD, TOTAL_JOINT_RAD = 0.012, 0.18, 0.40
NEAR_SKIP_M = 0.003  # plane-sphere separation bound above which no sample can approach or penetrate
PAIR_BAND_M = 0.012  # (geom, part) plane-sphere gap threshold for active rows
MAX_PAIRS = 48  # closest (hand geom, object part) pairs evaluated sample-by-sample per iteration
ROWS_PER_DIR = 4  # deepest samples kept per (geom, part) in each of the two directions
MAX_PEN_ROWS = 128  # bidirectional penetration rows passed to ElastiQP
ROW_PENALTY = 1e7  # ElastiQP L1 penalty on non-penetration and self-collision rows


def _smallest(x, k: int):
    import jax.numpy as jnp

    vals, idx = [], []
    ar = jnp.arange(x.shape[-1])
    for _ in range(int(k)):
        j = jnp.argmin(x, -1)
        vals.append(jnp.take_along_axis(x, j[..., None], -1)[..., 0])
        idx.append(j)
        x = jnp.where(ar == j[..., None], jnp.inf, x)
    return jnp.stack(vals, -1), jnp.stack(idx, -1)


def exit_planes(V, outer=None):
    """Plane each sample inside a convex part leaves it through: the nearest one (largest plane value of
    ``V [B, M, H]``, samples ``M`` of part ``b``) among the part's outer facets ``outer [B, H]`` (True = on the
    union's boundary, :func:`part_outer_geometry`); all planes for a part without outer facets or with
    ``outer`` None. An internal cut face shared with a sibling part is no exit: pushing a sample out through it
    moves it into the sibling, and which face is nearest flips from frame to frame. Returns ``[B, M]``."""
    import jax.numpy as jnp

    if outer is None:
        return jnp.argmax(V, -1)
    ok = outer | ~jnp.any(outer, -1, keepdims=True)
    return jnp.argmax(jnp.where(ok[:, None, :], V, -jnp.inf), -1)


def bidirectional_rows(fm: Any, hull_data: dict, x, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_cen, o_rad,
                       o_outer=None, n_pairs: int = MAX_PAIRS, rows_per_dir: int = ROWS_PER_DIR,
                       max_rows: int = MAX_PEN_ROWS):
    """Evaluate bidirectional convex-hull clearance rows at frax state ``x`` for one frame.

    Returns ``(phi [N_qp], G_unit [N_qp, nv], valid [N_qp], near_any, min_phi)`` where ``phi`` is the
    signed clearance (m, negative when penetrating) and ``G_unit @ v <= phi + tol`` is the linearized
    non-penetration row ``phi(x) + d(phi)/dv @ v >= -tol``. Exposed for ``jax.jvp`` Jacobian testing.
    """
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.dexterous.solver import skew

    P, Jv, Jw, orig = fm.kin(x)

    def jpt(lk, p):
        return Jv[lk] - skew(p - orig[lk]) @ Jw[lk]

    g_link = jnp.asarray(hull_data["geom_link"])
    g_pts = jnp.asarray(hull_data["geom_pts"])
    g_mask = jnp.asarray(hull_data["geom_mask"])
    g_eq = jnp.asarray(hull_data["geom_eq"])
    g_cen = jnp.asarray(hull_data["geom_center"])
    g_rad = jnp.asarray(hull_data["geom_radius"])
    G = g_link.shape[0]
    P_pad = Rp.shape[0]
    Bp = min(int(n_pairs), G * P_pad)
    M_dir = int(rows_per_dir)
    N_cand = 2 * Bp * M_dir
    N_qp = min(int(max_rows), N_cand)

    Tg = P[g_link]  # [G, 4, 4]
    Rg, pg = Tg[:, :3, :3], Tg[:, :3, 3]
    hc_w = jnp.einsum("gij,gj->gi", Rg, g_cen) + pg  # [G, 3]
    oc_w = jnp.einsum("pij,pj->pi", Rp, o_cen) + tp  # [P_pad, 3]

    # Exact plane-sphere lower bound per (geom, part) pair so large palm/wrist spheres never steal slots
    hc_in_p = jnp.einsum("pji,gpj->gpi", Rp, hc_w[:, None] - tp[None, :])  # [G, P_pad, 3]
    b1 = jnp.max(jnp.einsum("gpi,phi->gph", hc_in_p, o_eq[:, :, :3]) + o_eq[None, :, :, 3], axis=-1) - g_rad[:, None]
    oc_in_g = jnp.einsum("gji,gpj->gpi", Rg, oc_w[None, :] - pg[:, None])  # [G, P_pad, 3]
    b2 = jnp.max(jnp.einsum("gpi,ghi->gph", oc_in_g, g_eq[:, :, :3]) + g_eq[:, None, :, 3], axis=-1) - o_rad[None, :]
    pbound = jnp.where(part_ok[None, :] > 0, jnp.maximum(b1, b2), jnp.inf)  # [G, P_pad]
    min_pbound = jnp.min(pbound)

    neg_s, flat_ids = jax.lax.top_k(-pbound.reshape(-1), Bp)
    pair_ok = (-neg_s) < PAIR_BAND_M
    gi = flat_ids // P_pad  # [Bp]
    pi = flat_ids % P_pad  # [Bp]

    Rg_b, pg_b = Rg[gi], pg[gi]  # [Bp, 3, 3], [Bp, 3]
    Rp_b, tp_b = Rp[pi], tp[pi]

    # Direction 1: hand hull samples in object part planes (exact part hulls, matching MuJoCo mj_collideGeoms)
    hp_b = g_pts[gi]  # [Bp, Sh, 3]
    hm_b = g_mask[gi]  # [Bp, Sh]
    Xw = jnp.einsum("bij,bsj->bsi", Rg_b, hp_b) + pg_b[:, None]  # [Bp, Sh, 3]
    Xp = jnp.einsum("bji,bsj->bsi", Rp_b, Xw - tp_b[:, None])  # part frame
    oeq_b = o_eq[pi]  # [Bp, Ho, 4]
    V1 = Xp[:, :, None, 0] * oeq_b[:, None, :, 0] + Xp[:, :, None, 1] * oeq_b[:, None, :, 1] \
        + Xp[:, :, None, 2] * oeq_b[:, None, :, 2] + oeq_b[:, None, :, 3]  # [Bp, Sh, Ho]
    v1_all = jnp.max(V1, -1)  # exact inside / depth test: every plane of the part
    phi1, s1 = _smallest(jnp.where(hm_b & pair_ok[:, None], v1_all, jnp.inf), M_dir)  # [Bp, M_dir]
    h1 = exit_planes(jnp.take_along_axis(V1, s1[..., None], 1), None if o_outer is None else jnp.asarray(o_outer)[pi])
    pw1 = jnp.take_along_axis(Xw, s1[..., None], 1)  # [Bp, M_dir, 3]
    n_loc1 = jnp.take_along_axis(oeq_b[:, None, :, :3], h1[:, :, None, None], 2)[..., 0, :]  # [Bp, M_dir, 3]
    n_push1 = jnp.einsum("bij,bmj->bmi", Rp_b, n_loc1)
    ok1 = pair_ok[:, None] & jnp.isfinite(phi1) & (phi1 < PAIR_BAND_M)

    # Direction 2: outer object part hull samples in hand geom hull planes
    op_b = o_pts[pi]  # [Bp, So, 3]
    om_b = o_mask[pi]  # [Bp, So]
    Yw = jnp.einsum("bij,bsj->bsi", Rp_b, op_b) + tp_b[:, None]  # [Bp, So, 3]
    Yl = jnp.einsum("bji,bsj->bsi", Rg_b, Yw - pg_b[:, None])  # link frame
    heq_b = g_eq[gi]  # [Bp, Hh, 4]
    V2 = Yl[:, :, None, 0] * heq_b[:, None, :, 0] + Yl[:, :, None, 1] * heq_b[:, None, :, 1] \
        + Yl[:, :, None, 2] * heq_b[:, None, :, 2] + heq_b[:, None, :, 3]  # [Bp, So, Hh]
    v2_all = jnp.max(V2, -1)
    phi2, s2 = _smallest(jnp.where(om_b & pair_ok[:, None], v2_all, jnp.inf), M_dir)  # [Bp, M_dir]
    h2 = jnp.argmax(jnp.take_along_axis(V2, s2[..., None], 1), -1)  # [Bp, M_dir]
    pw2 = jnp.take_along_axis(Yw, s2[..., None], 1)  # [Bp, M_dir, 3]
    n_loc2 = jnp.take_along_axis(heq_b[:, None, :, :3], h2[:, :, None, None], 2)[..., 0, :]  # [Bp, M_dir, 3]
    # Outward normal of hand points INTO object, so push-out normal (out of object) is -R_g @ n_loc2
    n_push2 = -jnp.einsum("bij,bmj->bmi", Rg_b, n_loc2)
    ok2 = pair_ok[:, None] & jnp.isfinite(phi2) & (phi2 < PAIR_BAND_M)

    links_b = jnp.broadcast_to(g_link[gi][:, None], (Bp, M_dir))
    phi_all = jnp.concatenate([phi1.reshape(-1), phi2.reshape(-1)])  # [N_cand]
    ok_all = jnp.concatenate([ok1.reshape(-1), ok2.reshape(-1)])
    pw_all = jnp.concatenate([pw1.reshape(-1, 3), pw2.reshape(-1, 3)])
    np_all = jnp.concatenate([n_push1.reshape(-1, 3), n_push2.reshape(-1, 3)])
    lk_all = jnp.concatenate([links_b.reshape(-1), links_b.reshape(-1)])

    score = jnp.where(ok_all, phi_all, 1.0)
    if N_qp < N_cand:
        _, sel = jax.lax.top_k(-score, N_qp)
    else:
        sel = jnp.arange(N_cand)
    phi_q = jnp.where(ok_all[sel], phi_all[sel], 1.0)
    valid_q = ok_all[sel]
    G_q = -jnp.einsum("ri,rik->rk", np_all[sel], jpt(lk_all[sel], pw_all[sel]))
    G_q = jnp.where(valid_q[:, None], G_q, 0.0)
    min_phi = jnp.min(jnp.where(ok_all, phi_all, 0.0))
    return phi_q, G_q, valid_q, min_pbound < NEAR_SKIP_M, min_phi


def make_parts_projector(fm: Any, hull_data: dict, st: Any, m_mm: float = 6.0, m_self_mm: float | None = None):
    """Build jitted ``chunk(carry, frs, mask, statics, tol_m, iters_i32, w_gap_scale, w_act_mm)``
    for sequential convex-parts projection (returning ``delta`` and active-row ``H`` for ``info_smooth``).
    ``m_mm``: the palm-finger margin; ``m_self_mm``: the finger-finger margin (None = ``m_mm``)."""
    import elastiqp.jax as eqp
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.dexterous import model as M
    from extreme_motion_retargeting.tasks.dexterous.solver import segment_params, skew

    model = fm.m
    rb = model.robot
    nv, nj = model.nv, model.n_joints
    q_lo, q_hi = jnp.asarray(model.q_lower), jnp.asarray(model.q_upper)
    pad_link = jnp.asarray(model.pad_link)
    cap_link = jnp.asarray(model.cap_link)
    ci, cj = jnp.asarray(model.self_pairs[:, 0]), jnp.asarray(model.self_pairs[:, 1])
    n_fp = model.n_finger_pairs
    per = len(model.self_pairs) // n_fp
    m_m = 1e-3 * float(m_mm)
    m_self_m = m_m if m_self_mm is None else 1e-3 * float(m_self_mm)
    reach_m = max(1e-3 * float(st.surface_reach_mm), 0.010)
    w_gap = float(st.parts_project_w_gap)
    w_fid = jnp.concatenate([jnp.full(3, float(st.parts_project_wt) * M.MM),
                             jnp.full(3, float(st.parts_project_wr)),
                             jnp.full(nj, float(st.parts_project_wj))])
    w_fid2 = w_fid ** 2
    H_prior = jnp.diag(w_fid2)
    lam_vel = float(st.parts_project_smooth)
    step_cap = jnp.concatenate([jnp.full(3, STEP_T_M), jnp.full(3, STEP_ROT_RAD), jnp.full(nj, STEP_JOINT_RAD)])
    total_cap = jnp.concatenate([jnp.full(3, TOTAL_T_M), jnp.full(3, TOTAL_ROT_RAD), jnp.full(nj, TOTAL_JOINT_RAD)])
    G_count = int(hull_data["geom_link"].shape[0])
    g_link_arr = jnp.asarray(hull_data["geom_link"])
    g_cen_arr = jnp.asarray(hull_data["geom_center"])
    g_rad_arr = jnp.asarray(hull_data["geom_radius"])
    g_eq_arr = jnp.asarray(hull_data["geom_eq"])

    def self_rows_at(P, Jv, Jw, orig, gap_ref, palm_ref_m):
        def jpt(lk, p):
            return Jv[lk] - skew(p - orig[lk]) @ Jw[lk]

        Tc = P[cap_link]
        p0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], model.cap_p0) + Tc[:, :3, 3]
        p1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], model.cap_p1) + Tc[:, :3, 3]
        sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
        pa = p0[ci] + sa[:, None] * (p1[ci] - p0[ci])
        pb = p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
        dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-30)
        gap = dist - model.cap_r[ci] - model.cap_r[cj]
        k = jnp.argmin(gap.reshape(n_fp, per), -1) + per * jnp.arange(n_fp)
        nrm = (pa[k] - pb[k]) / dist[k][:, None]
        G_cap = -jnp.einsum("pi,pik->pk", nrm, jpt(cap_link[ci[k]], pa[k]) - jpt(cap_link[cj[k]], pb[k]))
        h_cap = gap[k] - gap_ref

        sel_palm = model.palm_select(P)
        h_palm = model.palm_gap_mm(P, sel_palm) * 1e-3 - palm_ref_m
        local, _, plane = sel_palm
        lk = model.palm_test_link
        Tk = P[lk]
        Xw = jnp.einsum("cij,cj->ci", Tk[:, :3, :3], local) + Tk[:, :3, 3]
        lpl = model.palm_link
        Rp_l, pp_l = P[lpl][:3, :3], P[lpl][:3, 3]
        dpp = Jv[lpl] - skew(pp_l - orig[lpl]) @ Jw[lpl]
        dXp = jnp.einsum("ji,cjk->cik", Rp_l, jpt(lk, Xw) - dpp[None] + skew(Xw - pp_l) @ Jw[lpl][None])
        G_palm = -jnp.einsum("ci,cik->ck", model.palm_eq[plane][:, :3], dXp)
        return jnp.concatenate([G_cap, G_palm]), jnp.concatenate([h_cap, h_palm])

    n_palm = len(model.palm_test_link)

    def build_chunk(p_pad: int):
        Bp = min(MAX_PAIRS, G_count * p_pad)
        N_qp = min(MAX_PEN_ROWS, 2 * Bp * ROWS_PER_DIR)
        n_rows = N_qp + n_fp + n_palm
        qp_pen = jnp.concatenate([jnp.full(n_rows, ROW_PENALTY), jnp.full(2 * nv, 1e3 * ROW_PENALTY)])

        def solve_frame(carry, fr, statics, tol_m, iters_i32, w_gap_scale, w_act_mm):
            delta_prev, has_prev = carry
            q0 = fr["q_ref"]
            Rp, tp, part_ok = fr["Rp"], fr["tp"], fr["part_ok"]
            o_pts, o_mask, o_eq, o_cen, o_rad, o_outer = statics
            x0 = M.card_to_x(q0)

            # Fast plane-sphere lower bound at x0
            P0 = model.poses(x0)
            Tg0 = P0[g_link_arr]
            Rg0, pg0 = Tg0[:, :3, :3], Tg0[:, :3, 3]
            hc0 = jnp.einsum("gij,gj->gi", Rg0, g_cen_arr) + pg0
            oc0 = jnp.einsum("pij,pj->pi", Rp, o_cen) + tp
            hc_in_p = jnp.einsum("pji,gpj->gpi", Rp, hc0[:, None] - tp[None, :])
            b1 = (jnp.max(jnp.einsum("gpi,phi->gph", hc_in_p, o_eq[:, :, :3]) + o_eq[None, :, :, 3], axis=-1)
                  - g_rad_arr[:, None])
            oc_in_g = jnp.einsum("gji,gpj->gpi", Rg0, oc0[None, :] - pg0[:, None])
            b2 = (jnp.max(jnp.einsum("gpi,ghi->gph", oc_in_g, g_eq_arr[:, :, :3]) + g_eq_arr[:, None, :, 3], axis=-1)
                  - o_rad[None, :])
            min_pb = jnp.min(jnp.where(part_ok[None, :] > 0, jnp.maximum(b1, b2), jnp.inf))

            def far_skip(_):
                return (jnp.zeros(nv), jnp.zeros(())), (q0, jnp.zeros(nv), H_prior, jnp.zeros((), bool),
                                                        jnp.zeros(()), jnp.zeros(()))

            def near_check(_):
                _, _, _, _, min_phi0 = bidirectional_rows(
                    fm, hull_data, x0, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_cen, o_rad, o_outer,
                    n_pairs=Bp, rows_per_dir=ROWS_PER_DIR, max_rows=N_qp)
                pen0_mm = jnp.maximum(-min_phi0 * M.MM, 0.0)

                def already_clear(_):
                    return (jnp.zeros(nv), jnp.zeros(())), (q0, jnp.zeros(nv), H_prior, jnp.zeros((), bool),
                                                            pen0_mm, pen0_mm)

                def project_active(_):
                    ref_pad = {"c": fr["c"], "alpha": fr["alpha"], "psi": fr["psi"]}
                    idx0 = model.select(P0, ref_pad, solver=True)
                    s_loc0, n_loc0 = model.selected_local(idx0)
                    T_pad0 = P0[pad_link]
                    s_w0 = jnp.einsum("fij,fj->fi", T_pad0[:, :3, :3], s_loc0) + T_pad0[:, :3, 3]
                    dist0 = jnp.sqrt(jnp.sum((s_w0 - fr["c"]) ** 2, -1) + 1e-18)
                    taper = jnp.clip(1.0 - dist0 / reach_m, 0.0, 1.0) ** 2
                    wg = (w_gap * w_gap_scale) * fr["rho"] * fr["act"] * taper  # [F], C^1 smooth at reach_m
                    gap_ref = jnp.minimum(model.self_gaps_mm(P0) * 1e-3, m_self_m + 3e-4)  # [n_fp] meters
                    palm_ref_m = jnp.minimum(model.palm_gap_mm(P0, model.palm_select(P0)) * 1e-3, m_m)

                    def body_iter(_, c_it):
                        x, delta = c_it
                        phi_q, G_pen, valid_q, _, _ = bidirectional_rows(
                            fm, hull_data, x, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_cen, o_rad, o_outer,
                            n_pairs=Bp, rows_per_dir=ROWS_PER_DIR, max_rows=N_qp)
                        h_pen = jnp.where(valid_q, phi_q + tol_m, 1.0)
                        P, Jv, Jw, orig = fm.kin(x)

                        def jpt(lk, p):
                            return Jv[lk] - skew(p - orig[lk]) @ Jw[lk]

                        G_self, h_self = self_rows_at(P, Jv, Jw, orig, gap_ref, palm_ref_m)
                        w_seq = has_prev * lam_vel
                        H = jnp.diag((1.0 + w_seq) * w_fid2 + 1e-6)
                        g = w_fid2 * delta + w_seq * w_fid2 * (delta - delta_prev)
                        Tp = P[pad_link]
                        s_w = jnp.einsum("fij,fj->fi", Tp[:, :3, :3], s_loc0) + Tp[:, :3, 3]
                        n_w = jnp.einsum("fij,fj->fi", Tp[:, :3, :3], n_loc0)
                        diff = s_w - fr["c"]
                        Jp_pad = jpt(pad_link, s_w)
                        # Point-to-plane normal pull + tangential pull so rounded pads slide smoothly into pockets
                        r_n = wg * M.MM * jnp.sum(n_w * diff, -1)
                        J_n = wg[:, None] * M.MM * jnp.einsum("fi,fik->fk", n_w, Jp_pad)
                        r_t = (0.35 * wg[:, None] * M.MM * diff).reshape(-1)
                        J_t = (0.35 * wg[:, None, None] * M.MM * Jp_pad).reshape(-1, nv)
                        H = H + J_n.T @ J_n + J_t.T @ J_t
                        g = g + J_n.T @ r_n + J_t.T @ r_t

                        scale = 1e-4
                        room_lo = jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])
                        room_hi = jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])
                        lb = jnp.maximum(jnp.maximum(-total_cap - delta, room_lo), -step_cap)
                        ub = jnp.maximum(jnp.minimum(jnp.minimum(total_cap - delta, room_hi), step_cap), lb)
                        Ga = jnp.concatenate([G_pen, G_self, jnp.eye(nv), -jnp.eye(nv)])
                        ha = jnp.concatenate([h_pen, h_self, ub, -lb])
                        v = eqp.solve(scale * H, scale * g, Ga, ha, penalty=qp_pen, eps_abs=1e-7).x
                        v = jnp.clip(v, lb, ub)
                        xn = rb.integrate(x, v, 1.0)
                        xn = xn.at[7:].set(jnp.clip(xn[7:], q_lo, q_hi))
                        return xn, delta + v

                    xf, df = jax.lax.fori_loop(0, iters_i32, body_iter, (x0, jnp.zeros(nv)))
                    phi_f, G_pen_f, valid_f, _, min_phi_after = bidirectional_rows(
                        fm, hull_data, xf, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_cen, o_rad, o_outer,
                        n_pairs=Bp, rows_per_dir=ROWS_PER_DIR, max_rows=N_qp)
                    Pf, Jvf, Jwf, Of = fm.kin(xf)
                    G_self_f, h_self_f = self_rows_at(Pf, Jvf, Jwf, Of, gap_ref, palm_ref_m)

                    # Information matrix pins ONLY active non-penetration & self-collision normals; sustained grasp
                    # closure has ~0 second difference so info_smooth preserves it while filtering onset/offset steps.
                    m_pen_mm = (phi_f + tol_m) * M.MM
                    wr_pen = (w_act_mm * M.MM) * valid_f * jax.nn.sigmoid((0.30 - m_pen_mm) / 0.12)
                    Jp = wr_pen[:, None] * G_pen_f
                    m_self_mm = h_self_f * M.MM
                    wr_self = (500.0 * M.MM) * jax.nn.sigmoid((0.25 - m_self_mm) / 0.10)
                    Js = wr_self[:, None] * G_self_f
                    Tpf = Pf[pad_link]
                    s_wf = jnp.einsum("fij,fj->fi", Tpf[:, :3, :3], s_loc0) + Tpf[:, :3, 3]
                    n_wf = jnp.einsum("fij,fj->fi", Tpf[:, :3, :3], n_loc0)
                    Jpf_pad = Jvf[pad_link] - skew(s_wf - Of[pad_link]) @ Jwf[pad_link]
                    Jn_f = (0.08 * wg)[:, None] * M.MM * jnp.einsum("fi,fik->fk", n_wf, Jpf_pad)
                    H_info = H_prior + Jp.T @ Jp + Js.T @ Js + Jn_f.T @ Jn_f

                    qf = M.x_to_card(xf)
                    qf = qf.at[3:6].set(M.aa_nearest(qf[3:6], q0[3:6]))
                    return (df, jnp.ones(())), (qf, df, H_info, jnp.ones((), bool), pen0_mm,
                                                jnp.maximum(-min_phi_after * M.MM, 0.0))

                has_pad_pull = (w_gap * w_gap_scale > 0.0) & jnp.any(fr["act"] > 0.0)
                return jax.lax.cond((min_phi0 >= -tol_m) & ~has_pad_pull, already_clear, project_active, None)

            has_pad_outer = (w_gap * w_gap_scale > 0.0) & jnp.any(fr["act"] > 0.0)
            return jax.lax.cond((min_pb > -tol_m + 1e-3) & ~has_pad_outer, far_skip, near_check, None)

        @jax.jit
        def run_chunk(carry, frs, mask, statics, tol_m, iters_i32, w_gap_scale, w_act_mm):
            def body(c, inp):
                fr, mk = inp
                return jax.lax.cond(
                    mk,
                    lambda: solve_frame(c, fr, statics, tol_m, iters_i32, w_gap_scale, w_act_mm),
                    lambda: (c, (fr["q_ref"], jnp.zeros(nv), H_prior, jnp.zeros((), bool),
                                 jnp.zeros(()), jnp.zeros(()))),
                )

            return jax.lax.scan(body, carry, (frs, mask))

        return run_chunk

    return build_chunk


def _prepare_part_statics(obj: Any, n_samples: int = 384) -> tuple[int, tuple]:
    """Static padded part arrays ``(o_pts, o_mask, o_eq, o_cen, o_rad, o_outer)`` for ``obj``."""
    import jax.numpy as jnp

    P_real = obj.num_parts
    P_pad = part_bucket(P_real)
    pts, mask, outer = part_outer_geometry(obj, n_samples=n_samples)
    S = pts.shape[1]
    H = obj.equations.shape[1]
    o_pts = np.zeros((P_pad, S, 3), np.float64)
    o_mask = np.zeros((P_pad, S), bool)
    o_eq = np.zeros((P_pad, H, 4), np.float64)
    o_eq[..., 3] = -1e3
    o_cen = np.zeros((P_pad, 3), np.float64)
    o_rad = np.zeros(P_pad, np.float64)
    o_outer = np.zeros((P_pad, H), bool)
    o_pts[:P_real], o_mask[:P_real], o_eq[:P_real] = pts, mask, obj.equations
    o_cen[:P_real], o_rad[:P_real], o_outer[:P_real] = obj.part_centers, obj.part_radii, outer
    return P_pad, (jnp.asarray(o_pts), jnp.asarray(o_mask), jnp.asarray(o_eq),
                   jnp.asarray(o_cen), jnp.asarray(o_rad), jnp.asarray(o_outer))


def _prepare_part_frames(obj: Any, T: int, P_pad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame ``(Rp [T, P_pad, 3, 3], tp [T, P_pad, 3], part_ok [T, P_pad])``."""
    P_real = obj.num_parts
    Rp = np.repeat(np.eye(3)[None, None], T, axis=0)
    Rp = np.repeat(Rp, P_pad, axis=1)
    tp = np.zeros((T, P_pad, 3), np.float64)
    if obj.per_part:
        Rp[:, :P_real] = obj.rotations[:T]
        tp[:, :P_real] = obj.origins[:T]
    else:
        Rp[:, :P_real] = obj.rotations[:T, None]
        tp[:, :P_real] = obj.origins[:T, None]
    part_ok = np.zeros((T, P_pad), np.float64)
    part_ok[:, :P_real] = 1.0
    return Rp, tp, part_ok


def _run_pass(chunk_fn: Any, q_in: np.ndarray, fr: dict, Rp: np.ndarray, tp: np.ndarray, part_ok: np.ndarray,
              statics: tuple, tol_m: float, iters: int, w_gap_scale: float, w_act_mm: float,
              nv: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import jax
    import jax.numpy as jnp

    T = len(q_in)
    carry = (jnp.zeros(nv), jnp.zeros(()))
    qs, ds, hs, ps, p0s, p1s = [], [], [], [], [], []
    base = {"q_ref": np.asarray(q_in, np.float64), "Rp": Rp, "tp": tp, "part_ok": part_ok,
            "act": np.asarray(fr["active"][:T], np.float64), "c": np.asarray(fr["c"][:T], np.float64),
            "alpha": np.asarray(fr["alpha"][:T], np.float64), "psi": np.asarray(fr["psi"][:T], np.float64),
            "rho": np.asarray(fr["rho"][:T], np.float64)}
    tol_j = jnp.asarray(tol_m, jnp.float64)
    it_j = jnp.asarray(int(iters), jnp.int32)
    wg_j = jnp.asarray(float(w_gap_scale), jnp.float64)
    wa_j = jnp.asarray(float(w_act_mm), jnp.float64)
    for a in range(0, T, CHUNK):
        n = min(CHUNK, T - a)
        idx = np.r_[np.arange(a, a + n), np.full(CHUNK - n, min(a + n, T) - 1)]
        sub = {k: jnp.asarray(v[idx]) for k, v in base.items()}
        mask = jnp.asarray(np.arange(CHUNK) < n)
        carry, (q_c, d_c, h_c, pr_c, b0, b1) = chunk_fn(carry, sub, mask, statics, tol_j, it_j, wg_j, wa_j)
        qs.append(np.asarray(q_c)[:n])
        ds.append(np.asarray(d_c)[:n])
        hs.append(np.asarray(h_c)[:n])
        ps.append(np.asarray(pr_c)[:n])
        p0s.append(np.asarray(b0)[:n])
        p1s.append(np.asarray(b1)[:n])
    jax.block_until_ready(carry)
    return (np.concatenate(qs), np.concatenate(ds), np.concatenate(hs), np.concatenate(ps),
            np.concatenate(p0s), np.concatenate(p1s))


def project_parts_trajectory(cache: Any, fm: Any, hull_data: dict, st: Any, q: np.ndarray, fr: dict, obj: Any,
                             lower: np.ndarray, upper: np.ndarray, m_mm: float = 6.0,
                             m_self_mm: float | None = None) -> tuple[np.ndarray, dict, float]:
    """Run the sequential convex-parts clearance projection over ``q [T, 6 + nj]``.

    Pass 1 solves penetrating frames to a slightly tighter tolerance (``max(0, tol - 0.15 mm)``) and
    smooths the tangent displacement ``delta`` across the whole clip via
    :func:`~extreme_motion_retargeting.tasks.dexterous.surface_polish.info_smooth` (keeping active
    clearance normals stiff while ramping smoothly in and out of contact). When ``parts_project_passes >= 2``,
    pass 2 acts only on any residual frames still exceeding ``tol - 0.03 mm`` (with ``w_gap = 0`` and stiff
    active-normal pinning) so non-violating frames remain completely untouched.

    Returns ``(q_projected, diagnostics_dict, compile_seconds)``.
    """
    import time

    import jax
    import jax.numpy as jnp
    import torch

    from extreme_motion_retargeting.geometry.rotations import axis_angle_nearest
    from extreme_motion_retargeting.tasks.dexterous import model as M
    from extreme_motion_retargeting.tasks.dexterous.surface_polish import apply_change, info_smooth, make_apply

    T = len(q)
    nv = fm.m.nv
    nj = fm.m.n_joints
    P_pad, statics = _prepare_part_statics(obj)
    Rp, tp, part_ok = _prepare_part_frames(obj, T, P_pad)

    iters1 = int(st.parts_project_iters)
    n_passes = max(1, int(st.parts_project_passes))
    iters2 = max(3, (iters1 + 1) // 2)
    sig = ("proj_v2", P_pad, float(st.parts_project_wt), float(st.parts_project_wr),
           float(st.parts_project_wj), float(st.parts_project_smooth), float(st.parts_project_w_gap), float(m_mm),
           None if m_self_mm is None else float(m_self_mm))

    compile_s = 0.0
    progs = cache.lookup(sig)
    if progs is None:
        t_c = time.perf_counter()
        cache.make_room()
        chunk_fn = make_parts_projector(fm, hull_data, st, m_mm=m_mm, m_self_mm=m_self_mm)(P_pad)
        apply_fn = make_apply(fm)
        idx = np.zeros(CHUNK, int)
        dummy = {"q_ref": jnp.asarray(q[idx]), "Rp": jnp.asarray(Rp[idx]), "tp": jnp.asarray(tp[idx]),
                 "part_ok": jnp.asarray(part_ok[idx]), "act": jnp.asarray(fr["active"][idx], jnp.float64),
                 "c": jnp.asarray(fr["c"][idx], jnp.float64), "alpha": jnp.asarray(fr["alpha"][idx], jnp.float64),
                 "psi": jnp.asarray(fr["psi"][idx], jnp.float64), "rho": jnp.asarray(fr["rho"][idx], jnp.float64)}
        jax.block_until_ready(
            chunk_fn(
                (jnp.zeros(nv), jnp.zeros(())),
                dummy,
                jnp.zeros(CHUNK, bool),
                statics,
                jnp.asarray(1e-3 * float(st.parts_project_tol_mm)),
                jnp.asarray(iters1, jnp.int32),
                jnp.asarray(1.0),
                jnp.asarray(800.0),
            )
        )
        apply_change(apply_fn, q[:1], np.zeros((1, nv)))
        progs = {"chunk": chunk_fn, "apply": apply_fn}
        cache[sig] = progs
        compile_s += time.perf_counter() - t_c

    chunk_fn, apply_fn = progs["chunk"], progs["apply"]
    tol_mm = float(st.parts_project_tol_mm)
    lam_info = float(getattr(st, "parts_project_info_lambda", 2000.0))
    w_prior = np.r_[np.full(3, max(float(st.parts_project_wt), 30.0) * M.MM),
                    np.full(3, float(st.parts_project_wr)),
                    np.full(nj, max(float(st.parts_project_wj), 1000.0))]

    def _unwrap_aa(q_arr: np.ndarray) -> np.ndarray:
        if len(q_arr) > 1:
            wm = torch.as_tensor(q_arr[:, 3:6], dtype=torch.float64)
            for t in range(1, len(q_arr)):
                wm[t] = axis_angle_nearest(wm[t], wm[t - 1])
            q_arr[:, 3:6] = wm.numpy()
        q_arr[:, 6:] = np.clip(q_arr[:, 6:], lower, upper)
        return q_arr

    cushion = 0.10 if (n_passes > 1 and lam_info > 0) else 0.0
    tol1_m = 1e-3 * max(0.0, tol_mm - cushion)
    q_cur, delta1, H1, proj1, p0, p1 = _run_pass(chunk_fn, q, fr, Rp, tp, part_ok, statics,
                                                 tol1_m, iters1, 1.0, 300.0, nv)
    if bool(proj1.any()):
        if lam_info > 0.0:
            v1 = info_smooth(delta1, H1, proj1, w_prior, lam_info)
            q_cur = _unwrap_aa(apply_change(apply_fn, q, v1))
        else:
            q_cur = _unwrap_aa(q_cur)
    else:
        q_cur = q.copy()

    if n_passes > 1 and bool(proj1.any()):
        tol2_m = 1e-3 * max(0.0, tol_mm - 0.03)
        q2, delta2, H2, proj2, p2_before, p2_after = _run_pass(
            chunk_fn, q_cur, fr, Rp, tp, part_ok, statics, tol2_m, iters2, 0.0, 500.0, nv
        )
        if bool(proj2.any()):
            if lam_info > 0.0:
                v2 = info_smooth(delta2, H2, proj2, w_prior, max(500.0, 0.5 * lam_info))
                q_cur = _unwrap_aa(apply_change(apply_fn, q_cur, v2))
                p1 = p2_after
            else:
                q_cur = _unwrap_aa(q2)
                p1 = p2_after
        else:
            p1 = p2_before

    info = {
        "tol_mm": tol_mm,
        "passes": n_passes,
        "projected_frames_pass1": int(proj1.sum()),
        "depth_mm_max_before": float(p0.max()) if len(p0) else 0.0,
        "depth_mm_max_after": float(p1.max()) if len(p1) else 0.0,
        "depth_mm_mean_before": float(np.maximum(p0, 0.0).mean()) if len(p0) else 0.0,
        "depth_mm_mean_after": float(np.maximum(p1, 0.0).mean()) if len(p1) else 0.0,
    }
    return q_cur, info, compile_s


__all__ = [
    "bidirectional_rows",
    "exit_planes",
    "build_parts_sdf_grid",
    "hull_samples_and_planes",
    "make_parts_projector",
    "object_part_samples",
    "part_bucket",
    "part_outer_geometry",
    "parts_sdf_grid",
    "project_parts_trajectory",
    "robot_hull_collision",
]
