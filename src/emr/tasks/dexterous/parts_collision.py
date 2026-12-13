"""Simulator-aligned convex-hull collision geometry, convex-parts SDF grids and clearance projection."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scipy.spatial import ConvexHull, cKDTree

from emr.solvers.jax_setup import configure_jax_env
from emr.tasks.dexterous import model as model_mod
from emr.tasks.dexterous.object_parts import _merged_equations, reduced_part_planes

configure_jax_env()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

INSIDE_CHUNK, CHUNK, ROW_PENALTY = 100_000, 64, 1e7
PART_BUCKETS = (32, 64)
_PARTS_GRID_MEMO = None
STEP_T_M, STEP_ROT_RAD, STEP_JOINT_RAD = 0.003, 0.05, 0.10
TOTAL_T_M, TOTAL_ROT_RAD, TOTAL_JOINT_RAD = 0.012, 0.18, 0.40
NEAR_SKIP_M, PAIR_BAND_M = 0.003, 0.012
MAX_PAIRS, ROWS_PER_DIR, MAX_PEN_ROWS = 48, 4, 128
# Convex-parts projection: samples per hand hull / object part, closest pairs, rows per pair and direction, penetration
# rows per iteration and sample groups (0: every sample is tested at every iteration; k > 0: the samples are split into
# k spatially compact groups, the pairs and their candidate samples are chosen from the groups' bounding spheres at the
# frame's start and again whenever the iterations converge, :func:`pair_candidates`, and the iterations test only the
# candidates). Rows: 4 per pair and direction and 128 per iteration, as in 0.1.9.2 (with 3 / 64 a frame with many
# penetrating samples converges before its deepest ones are cleared, e.g. 4.8 mm left on an ARCTIC ketchup frame);
# pairs: 32 (48 costs about 40% more time and changed nothing measured).
PROJ_COUNTS = (384, 32, 4, 128, 32)
DENSE_GROUPS = 6  # per pair and direction, every sample of the groups reaching deepest is a candidate


def part_bucket(n: int) -> int:
    """Smallest bucket of :data:`PART_BUCKETS` (or next power of two above them) holding ``n`` parts."""
    return next((b for b in PART_BUCKETS if n <= b), 1 << int(math.ceil(math.log2(max(n, 1)))))


def _farthest_points(points: np.ndarray, k: int, mandatory: np.ndarray | None = None) -> np.ndarray:
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if mandatory is None or not len(mandatory):
        return pts.copy() if len(pts) <= k else pts[model_mod.farthest_point_indices(pts, k, start_centroid=True)]
    mand = np.unique(np.asarray(mandatory, np.float64).reshape(-1, 3), axis=0)
    if len(mand) >= k or len(pts) <= k - len(mand):
        return _farthest_points(mand, k, None) if len(mand) >= k else np.vstack([mand, pts])
    d, chosen = np.min(np.sum((pts[:, None] - mand[None]) ** 2, -1), 1), []
    for _ in range(k - len(mand)):
        j = int(np.argmax(d))
        chosen.append(pts[j])
        d = np.minimum(d, np.sum((pts - pts[j]) ** 2, 1))
    return np.vstack([mand, np.stack(chosen)]) if chosen else mand


def _sample_hull_pool(hv: np.ndarray, n_samples: int, edge_step: float, seed: int) -> np.ndarray:
    import trimesh

    ch = trimesh.Trimesh(vertices=hv, faces=ConvexHull(hv).simplices, process=False)
    edges = hv[ch.edges_unique]
    extra = [
        hv,
        *(
            (1.0 - t) * a + t * b
            for (a, b), ln in zip(edges, np.linalg.norm(edges[:, 1] - edges[:, 0], axis=1), strict=True)
            if (n := int(ln / max(edge_step, 1e-4))) > 1
            for t in (np.linspace(0.0, 1.0, n + 1)[1:-1, None],)
        ),
    ]
    return np.vstack(
        [*extra, np.asarray(trimesh.sample.sample_surface(ch, max(2048, 8 * int(n_samples)), seed=seed)[0], np.float64)]
    )


def hull_samples_and_planes(
    vertices: np.ndarray, *, n_samples: int = 384, max_planes: int = 32, edge_step: float = 0.0015, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Boundary samples ``[<= n_samples, 3]`` (hull vertices + edges + faces) and outer facet planes ``[<= max_planes,
    4]`` of the convex hull of ``vertices``.
    """
    planes, hv, _ = reduced_part_planes(np.unique(np.asarray(vertices, np.float64).reshape(-1, 3), axis=0), max_planes)
    return _farthest_points(
        _sample_hull_pool(hv, n_samples, edge_step, seed),
        int(n_samples),
        mandatory=_farthest_points(hv, min(len(hv), max(16, int(n_samples) // 4))),
    ), planes


def robot_hull_collision(
    robot: Any,
    excluded_links: Sequence[str] = (),
    *,
    samples_per_geom: int = 384,
    max_planes: int = 40,
    surface_spacing: float = 0.002,
) -> dict[str, np.ndarray]:
    """Convex-hull collision representation of ``robot``'s non-excluded URDF collision elements."""
    import scipy

    from emr.array_cache import array_key, cached_arrays
    from emr.geometry.mesh import voxel_downsample_indices

    tree, excl = robot.kinematics, tuple(sorted({str(x) for x in excluded_links}))
    blobs = [
        robot.config.urdf_path.read_bytes(),
        *(
            spec.mesh_path.read_bytes()
            for link in tree.link_names
            for spec in tree.collision[link]
            if spec.mesh_path is not None
        ),
    ]

    def build() -> dict[str, np.ndarray]:
        S, H, excl_set = int(samples_per_geom), int(max_planes), set(excl)
        g_link, g_pts, g_mask, g_eq, g_cen, g_rad, s_pts, s_link = [], [], [], [], [], [], [], []
        for li, lname in enumerate(tree.link_names):
            if lname in excl_set or not tree.collision[lname]:
                continue
            link_pool, link_hv = [], []
            for k, spec in enumerate(tree.collision[lname]):
                if len(u := np.unique(np.asarray(spec.load().vertices, np.float64), axis=0)) < 4:
                    continue
                pts, eq = hull_samples_and_planes(u, n_samples=S, max_planes=H, seed=17 * li + k)
                hv, p_pad, m_pad, e_pad = (
                    u[ConvexHull(u).vertices],
                    np.repeat(pts[:1], S, axis=0),
                    np.zeros(S, bool),
                    np.zeros((H, 4), np.float64),
                )
                e_pad[:, 3], p_pad[: len(pts)], m_pad[: len(pts)], e_pad[: len(eq)] = -1e3, pts, True, eq
                cen = 0.5 * (hv.min(0) + hv.max(0))
                (
                    g_link.append(li),
                    g_pts.append(p_pad),
                    g_mask.append(m_pad),
                    g_eq.append(e_pad),
                    g_cen.append(cen),
                    g_rad.append(float(np.linalg.norm(hv - cen, axis=1).max())),
                )
                link_pool.append(pts), link_hv.append(hv)
            if link_pool:
                merged = np.unique(
                    np.vstack(
                        [
                            np.unique(np.vstack(link_hv), axis=0),
                            (all_p := np.vstack(link_pool))[voxel_downsample_indices(all_p, surface_spacing)],
                        ]
                    ),
                    axis=0,
                )
                s_pts.append(merged), s_link.append(np.full(len(merged), li, np.int64))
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

    return cached_arrays(
        "robot_hulls",
        array_key(
            (
                build,
                hull_samples_and_planes,
                _sample_hull_pool,
                _farthest_points,
                reduced_part_planes,
                _merged_equations,
            ),
            str(robot.config.name),
            excl,
            int(samples_per_geom),
            int(max_planes),
            float(surface_spacing),
            *blobs,
            np.__version__,
            scipy.__version__,
        ),
        build,
    )


def _buried_in_hulls(
    pts_q: np.ndarray,
    lo_b: Sequence[np.ndarray],
    hi_b: Sequence[np.ndarray],
    eqs: Sequence[np.ndarray],
    eps: float = 0.0,
    *,
    skip: int = -1,
    groups: Sequence[int] | None = None,
    inclusive: bool = False,
) -> np.ndarray:
    hit = np.zeros(len(pts_q), bool)
    for q_idx, (lo_q, hi_q, eq_q) in enumerate(zip(lo_b, hi_b, eqs, strict=True)):
        if q_idx == skip or (groups is not None and skip >= 0 and groups[q_idx] != groups[skip]):
            continue
        if len(sub := np.flatnonzero(~hit & np.all((pts_q >= lo_q - eps) & (pts_q <= hi_q + eps), axis=1))):
            mx = (pts_q[sub] @ eq_q[:, :3].T + eq_q[:, 3]).max(1)
            hit[sub[(mx <= -eps) if inclusive else (mx < -eps)]] = True
    return hit


def _part_body_groups(obj: Any) -> tuple[int, ...]:
    P = obj.num_parts
    if not getattr(obj, "per_part", False) or P <= 1:
        return (0,) * P
    groups, gid = [-1] * P, 0
    for i in range(P):
        if groups[i] < 0:
            for j in range(i, P):
                if groups[j] < 0 and (
                    j == i
                    or (
                        np.allclose(obj.rotations[:, i], obj.rotations[:, j], atol=1e-7)
                        and np.allclose(obj.origins[:, i], obj.origins[:, j], atol=1e-7)
                    )
                ):
                    groups[j] = gid
            gid += 1
    return tuple(groups)


def part_outer_geometry(
    obj: Any, *, n_samples: int = 384, seam_eps: float = 2e-4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seam-filtered outer boundary samples ``(pts [P, S, 3], mask [P, S])`` and outer-facet plane mask ``outer_planes
    [P, H]`` for ``obj`` (:class:`ConvexPartsObject`), cached on disk.
    """
    import scipy

    from emr.array_cache import array_key, cached_arrays

    kept = [np.asarray(obj.parts[int(i)], np.float64).reshape(-1, 3) for i in obj.part_ids]
    eqs, groups, S = np.asarray(obj.equations, np.float64), _part_body_groups(obj), int(n_samples)
    P, H = eqs.shape[:2]

    def build() -> dict[str, np.ndarray]:
        uniq = [np.unique(v, axis=0) for v in kept]
        ulls = [(u, ConvexHull(u)) for u in uniq]
        hvs, full_eqs = [u[h.vertices] for u, h in ulls], [_merged_equations(h) for _, h in ulls]
        lo_b, hi_b = [hv.min(0) for hv in hvs], [hv.max(0) for hv in hvs]

        def buried(pts_q, p_idx, eps):
            return _buried_in_hulls(pts_q, lo_b, hi_b, full_eqs, eps, skip=p_idx, groups=groups)

        p_out, m_out, out_pl = [], [], np.zeros((P, H), bool)
        for p_idx, hv in enumerate(hvs):
            pool = _sample_hull_pool(hv, S, 0.0012, p_idx)
            keep_p, hv_keep = ~buried(pool, p_idx, seam_eps), hv[~buried(hv, p_idx, seam_eps)]
            corners = _farthest_points(hv_keep if len(hv_keep) >= 4 else hv, min(len(hv), max(16, S // 4)))
            pts = _farthest_points(
                pool[keep_p] if int(keep_p.sum()) >= 16 else pool, S, mandatory=corners if len(hv_keep) >= 4 else None
            )
            pad, mk = np.repeat(pts[:1], S, axis=0), np.zeros(S, bool)
            pad[: len(pts)], mk[: len(pts)] = pts, True
            p_out.append(pad), m_out.append(mk)
            eq_p, valid_h, outer_h = eqs[p_idx], eqs[p_idx, :, 3] > -500.0, np.zeros(H, bool)
            for h_idx in np.flatnonzero(valid_h):
                n_h, b_h = eq_p[h_idx, :3], eq_p[h_idx, 3]
                d_f = np.abs(hv @ n_h + b_h)
                on_f = hv[d_f < 1e-4] if np.any(d_f < 1e-4) else hv[np.argsort(d_f)[:3]]
                cen_f = on_f.mean(0, keepdims=True)
                outer_h[h_idx] = (
                    float(
                        np.mean(
                            buried(
                                np.vstack([cen_f, 0.8 * on_f + 0.2 * cen_f, 0.5 * (on_f + cen_f)]) + 5e-4 * n_h,
                                p_idx,
                                1e-4,
                            )
                        )
                    )
                    <= 0.75
                )
            out_pl[p_idx] = outer_h if outer_h.any() else valid_h.copy()
        return {"pts": np.stack(p_out), "mask": np.stack(m_out), "outer": out_pl}

    data = cached_arrays(
        "part_outer",
        array_key(
            (build, _buried_in_hulls, _sample_hull_pool, _farthest_points, _merged_equations),
            kept,
            eqs,
            groups,
            S,
            float(seam_eps),
            np.__version__,
            scipy.__version__,
        ),
        build,
    )
    return data["pts"], data["mask"], data["outer"]


def build_parts_sdf_grid(
    parts: Sequence[np.ndarray],
    *,
    spacing: float = 0.002,
    margin: float = 0.03,
    surface_samples: int = 300_000,
    seam_eps: float = 2e-4,
) -> Any:
    """Build an :class:`~emr.human.penetration_fix.ObjectSDFGrid` of the union of convex
    ``parts`` (object frame, meters), removing internal seam faces between overlapping parts.
    """
    import trimesh

    from emr.human.penetration_fix import ObjectSDFGrid

    valid = [
        (pts, ConvexHull(pts))
        for v in parts
        if len(pts := np.unique(np.asarray(v, np.float64).reshape(-1, 3), axis=0)) >= 4
    ]
    if not valid:
        raise ValueError("no valid convex part with >= 4 distinct vertices for parts_sdf_grid")
    hulls, eqs = (
        [trimesh.Trimesh(vertices=pts, faces=h.simplices, process=False) for pts, h in valid],
        [_merged_equations(h) for _, h in valid],
    )
    lo_list, hi_list = [pts.min(0) for pts, _ in valid], [pts.max(0) for pts, _ in valid]
    lo, hi = np.min(np.stack(lo_list), axis=0) - margin, np.max(np.stack(hi_list), axis=0) + margin
    axes = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    areas = np.array([max(float(ch.area), 1e-12) for ch in hulls])
    counts, outer_chunks, all_chunks = (
        np.maximum(256, np.round(surface_samples * areas / areas.sum()).astype(int)),
        [],
        [],
    )
    for p_idx, (ch, cnt) in enumerate(zip(hulls, counts, strict=True)):
        sp = np.asarray(trimesh.sample.sample_surface(ch, int(cnt), seed=p_idx)[0], np.float64)
        all_chunks.append(sp)
        if np.any(keep := ~_buried_in_hulls(sp, lo_list, hi_list, eqs, seam_eps, skip=p_idx)):
            outer_chunks.append(sp[keep])
    dist, _ = cKDTree(np.vstack(outer_chunks or all_chunks)).query(G)
    inside, band = np.zeros(len(G), bool), np.flatnonzero(dist < margin)
    for a in range(0, len(band), INSIDE_CHUNK):
        part_idx = band[a : a + INSIDE_CHUNK]
        inside[part_idx] = _buried_in_hulls(G[part_idx], lo_list, hi_list, eqs, 0.0, inclusive=True)
    return ObjectSDFGrid(
        origin=lo.astype(np.float64),
        spacing=float(spacing),
        values=np.where(inside, -dist, dist).reshape([len(a) for a in axes]).astype(np.float32),
    )


def parts_sdf_grid(parts: Sequence[np.ndarray], cache_dir: Path | None, **kw: Any) -> Any:
    """Cached :func:`build_parts_sdf_grid` (mirrors :meth:`ObjectSDFGrid.cached`)."""
    global _PARTS_GRID_MEMO
    from emr.human.penetration_fix import ObjectSDFGrid
    from emr.prep import Memo, build_lock, fast_prep

    if cache_dir is None:
        return build_parts_sdf_grid(parts, **kw)
    h = hashlib.sha1(
        b"parts_sdf_v1"
        + str(len(parts)).encode()
        + b"".join(
            str(a.shape).encode() + a.tobytes()
            for a in (np.ascontiguousarray(np.asarray(p, np.float64).reshape(-1, 3)) for p in parts)
        )
        + repr(sorted(kw.items())).encode()
    )
    path = Path(cache_dir) / f"parts_sdf_{h.hexdigest()[:20]}.npz"
    _PARTS_GRID_MEMO = Memo(limit=2) if _PARTS_GRID_MEMO is None else _PARTS_GRID_MEMO
    if path.is_file():
        return _PARTS_GRID_MEMO.get(str(path.resolve()), lambda: ObjectSDFGrid._read(path))

    def store() -> ObjectSDFGrid:
        grid = build_parts_sdf_grid(parts, **kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + f".tmp{np.random.randint(1 << 30)}.npz")
        np.savez_compressed(tmp, origin=grid.origin, spacing=grid.spacing, values=grid.values)
        tmp.replace(path)
        return grid

    if fast_prep():
        with build_lock(path):
            return ObjectSDFGrid._read(path) if path.is_file() else store()
    return store()


def exit_planes(V, outer=None):
    """Plane each sample inside a convex part leaves it through: the nearest one (largest plane value of ``V [B, M,
    H]``, samples ``M`` of part ``b``) among the part's outer facets ``outer [B, H]`` (True = on the union's
    boundary, :func:`part_outer_geometry`); all planes for a part without outer facets or with ``outer`` None.
    """
    return (
        jnp.argmax(V, -1)
        if outer is None
        else jnp.argmax(jnp.where((outer | ~jnp.any(outer, -1, keepdims=True))[:, None, :], V, -jnp.inf), -1)
    )


def _pair_bounds(Rg, pg, g_cen, g_rad, g_eq, Rp, tp, o_cen, o_rad, o_eq, part_ok):
    hc_w, oc_w = jnp.einsum("gij,gj->gi", Rg, g_cen) + pg, jnp.einsum("pij,pj->pi", Rp, o_cen) + tp
    b1 = (
        jnp.max(
            jnp.einsum("gpi,phi->gph", jnp.einsum("pji,gpj->gpi", Rp, hc_w[:, None] - tp[None, :]), o_eq[:, :, :3])
            + o_eq[None, :, :, 3],
            -1,
        )
        - g_rad[:, None]
    )
    b2 = (
        jnp.max(
            jnp.einsum("gpi,ghi->gph", jnp.einsum("gji,gpj->gpi", Rg, oc_w[None, :] - pg[:, None]), g_eq[:, :, :3])
            + g_eq[:, None, :, 3],
            -1,
        )
        - o_rad[None, :]
    )
    return jnp.where(part_ok[None, :] > 0, jnp.maximum(b1, b2), jnp.inf)


def bidirectional_rows(
    fm: Any,
    hull_data: dict,
    x,
    Rp,
    tp,
    part_ok,
    o_pts,
    o_mask,
    o_eq,
    o_cen,
    o_rad,
    o_outer=None,
    n_pairs: int = MAX_PAIRS,
    rows_per_dir: int = ROWS_PER_DIR,
    max_rows: int = MAX_PEN_ROWS,
    *,
    kin_x=None,
    select: tuple | None = None,
):
    """Evaluate bidirectional convex-hull clearance rows at frax state ``x`` for one frame. ``select``: the pairs and
    per pair and direction the candidate samples to test, :func:`pair_candidates` (default: the ``n_pairs`` closest
    pairs at ``x``, every sample).
    """
    P, Jv, Jw, orig = fm.kin(x) if kin_x is None else kin_x
    g_link, g_pts, g_mask, g_eq, g_cen, g_rad = (
        jnp.asarray(hull_data[k])
        for k in ("geom_link", "geom_pts", "geom_mask", "geom_eq", "geom_center", "geom_radius")
    )
    P_pad, M_dir = Rp.shape[0], int(rows_per_dir)
    Bp = min(int(n_pairs), g_link.shape[0] * P_pad)
    N_cand, N_qp, Rg, pg = 2 * Bp * M_dir, min(int(max_rows), 2 * Bp * M_dir), P[g_link][:, :3, :3], P[g_link][:, :3, 3]
    pbound = _pair_bounds(Rg, pg, g_cen, g_rad, g_eq, Rp, tp, o_cen, o_rad, o_eq, part_ok)
    if select is None:
        neg_s, flat_ids = jax.lax.top_k(-pbound.reshape(-1), Bp)
        pair_ok, gi, pi = (-neg_s) < PAIR_BAND_M, flat_ids // P_pad, flat_ids % P_pad
        g_pts_b, g_mask_b, o_pts_b, o_mask_b = g_pts[gi], g_mask[gi], o_pts[pi], o_mask[pi]
    else:
        gi, pi, pair_ok, c1, c2, m1, m2 = select
        Bp = gi.shape[0]
        g_pts_b, g_mask_b, o_pts_b, o_mask_b = (
            jnp.take_along_axis(g_pts[gi], c1[..., None], 1),
            jnp.take_along_axis(g_mask[gi], c1, 1) & m1,
            jnp.take_along_axis(o_pts[pi], c2[..., None], 1),
            jnp.take_along_axis(o_mask[pi], c2, 1) & m2,
        )

    def dir_rows(pts_a, mask_a, Ra, pa, Rb, pb, eq_b, outer_b, sign: float):
        Pw = jnp.einsum("bij,bsj->bsi", Ra, pts_a) + pa[:, None]
        V = (
            jnp.einsum("bsi,bhi->bsh", jnp.einsum("bji,bsj->bsi", Rb, Pw - pb[:, None]), eq_b[:, :, :3])
            + eq_b[:, None, :, 3]
        )
        phi, s = model_mod.smallest(jnp.where(mask_a & pair_ok[:, None], jnp.max(V, -1), jnp.inf), M_dir)
        h = exit_planes(jnp.take_along_axis(V, s[..., None], 1), outer_b)
        return (
            phi,
            pair_ok[:, None] & jnp.isfinite(phi) & (phi < PAIR_BAND_M),
            jnp.take_along_axis(Pw, s[..., None], 1),
            sign
            * jnp.einsum(
                "bij,bmj->bmi", Rb, jnp.take_along_axis(eq_b[:, None, :, :3], h[:, :, None, None], 2)[..., 0, :]
            ),
        )

    phi1, ok1, pw1, np1 = dir_rows(
        g_pts_b,
        g_mask_b,
        Rg[gi],
        pg[gi],
        Rp[pi],
        tp[pi],
        o_eq[pi],
        None if o_outer is None else jnp.asarray(o_outer)[pi],
        1.0,
    )
    phi2, ok2, pw2, np2 = dir_rows(o_pts_b, o_mask_b, Rp[pi], tp[pi], Rg[gi], pg[gi], g_eq[gi], None, -1.0)
    links_b = jnp.broadcast_to(g_link[gi][:, None], (Bp, M_dir)).reshape(-1)
    phi_all, ok_all, pw_all, np_all, lk_all = (
        jnp.concatenate([phi1.ravel(), phi2.ravel()]),
        jnp.concatenate([ok1.ravel(), ok2.ravel()]),
        jnp.concatenate([pw1.reshape(-1, 3), pw2.reshape(-1, 3)]),
        jnp.concatenate([np1.reshape(-1, 3), np2.reshape(-1, 3)]),
        jnp.concatenate([links_b, links_b]),
    )
    sel = jax.lax.top_k(-jnp.where(ok_all, phi_all, 1.0), N_qp)[1] if N_qp < N_cand else jnp.arange(N_cand)
    valid_q, lk_s, pw_s = ok_all[sel], lk_all[sel], pw_all[sel]
    return (
        jnp.where(valid_q, phi_all[sel], 1.0),
        jnp.where(
            valid_q[:, None],
            -jnp.einsum("ri,rik->rk", np_all[sel], Jv[lk_s] - model_mod.skew(pw_s - orig[lk_s]) @ Jw[lk_s]),
            0.0,
        ),
        valid_q,
        jnp.min(pbound) < NEAR_SKIP_M,
        jnp.min(jnp.where(ok_all, phi_all, 0.0)),
    )


def spatial_groups(pts: np.ndarray, mask: np.ndarray, n_groups: int) -> np.ndarray:
    """``[N, S]`` permutations of each row of samples ``pts [N, S, 3]`` (valid where ``mask [N, S]``) into ``n_groups``
    consecutive blocks of ``S / n_groups``: each block a spatially compact set of valid samples (median splits along
    the widest axis, sizes as equal as possible), padded with the row's masked samples.
    """
    N, S = mask.shape
    if S % int(n_groups):
        raise ValueError(f"{S} samples do not split into {n_groups} equal groups")
    per, out = S // int(n_groups), np.zeros((N, S), np.int64)

    def split(idx: np.ndarray, x: np.ndarray, n: int) -> list:
        if n == 1:
            return [idx]
        ax = int(np.argmax(np.ptp(x[idx], axis=0))) if len(idx) else 0
        o, k = idx[np.argsort(x[idx, ax], kind="stable")], n // 2
        cut = int(round(len(idx) * k / n))
        return split(o[:cut], x, k) + split(o[cut:], x, n - k)

    for r in range(N):
        valid, pad = np.flatnonzero(mask[r]), list(np.flatnonzero(~mask[r]))
        for g, idx in enumerate(split(valid, pts[r], int(n_groups))):
            out[r, g * per : (g + 1) * per] = np.concatenate([idx, [pad.pop() for _ in range(per - len(idx))]])
    return out


def group_spheres(pts, mask, n_groups: int) -> tuple:
    """Bounding spheres of the ``n_groups`` consecutive sample groups of ``pts [N, S, 3]`` (valid where
    ``mask [N, S]``; ordered by :func:`spatial_groups`): ``(center [N, k, 3], radius [N, k], nearest [N, k])``, the
    centroid of a group's valid samples, their largest distance to it (-1 for a group without one) and the index
    within the group of the sample nearest the centroid.
    """
    N, S = mask.shape
    per = S // int(n_groups)
    p, m = jnp.reshape(pts, (N, int(n_groups), per, 3)), jnp.reshape(mask, (N, int(n_groups), per))
    cnt = jnp.sum(m, -1)
    cen = jnp.sum(p * m[..., None], 2) / jnp.maximum(cnt, 1)[..., None]
    d = jnp.linalg.norm(p - cen[:, :, None], axis=-1)
    return cen, jnp.where(cnt > 0, jnp.max(jnp.where(m, d, 0.0), -1), -1.0), jnp.argmin(jnp.where(m, d, jnp.inf), -1)


def pair_candidates(
    fm: Any,
    hull_data: dict,
    x,
    Rp,
    tp,
    part_ok,
    o_pts,
    o_mask,
    o_eq,
    o_cen,
    o_rad,
    n_pairs: int,
    k: int,
    *,
    kin_x=None,
    hull_groups: tuple | None = None,
    part_groups: tuple | None = None,
) -> tuple:
    """The ``n_pairs`` closest (hand hull, object part) pairs at frax state ``x`` and, per pair and direction, the
    candidate samples, :func:`bidirectional_rows`' ``select``: ``(gi, pi, pair_ok, cand_hand [B, C], cand_object
    [B, C], mask_hand, mask_object)``. The ``k`` sample groups of each convex (samples ordered by
    :func:`spatial_groups`) are ranked by their bounding spheres (:func:`group_spheres`; ``hull_groups`` /
    ``part_groups`` when precomputed): the plane value of the centre minus the radius bounds every sample of the
    group from below, as the planes' normals are unit vectors. Every sample of the :data:`DENSE_GROUPS` groups
    reaching deepest into the other convex is a candidate, and of each other group the sample nearest its centre:
    dense around the contact, sparse elsewhere. No sample is tested here: the rows test only the candidates, which
    keeps the deepest points that truncating the sample lists would lose at a fraction of a full test's cost.
    """
    P, _, _, _ = fm.kin(x) if kin_x is None else kin_x
    g_link, g_pts, g_mask, g_eq, g_cen, g_rad = (
        jnp.asarray(hull_data[key])
        for key in ("geom_link", "geom_pts", "geom_mask", "geom_eq", "geom_center", "geom_radius")
    )
    P_pad = Rp.shape[0]
    Bp, Rg, pg = min(int(n_pairs), g_link.shape[0] * P_pad), P[g_link][:, :3, :3], P[g_link][:, :3, 3]
    pbound = _pair_bounds(Rg, pg, g_cen, g_rad, g_eq, Rp, tp, o_cen, o_rad, o_eq, part_ok)
    neg_s, flat_ids = jax.lax.top_k(-pbound.reshape(-1), Bp)
    pair_ok, gi, pi = (-neg_s) < PAIR_BAND_M, flat_ids // P_pad, flat_ids % P_pad

    n_g = int(k)
    hg = group_spheres(g_pts, g_mask, n_g) if hull_groups is None else hull_groups
    og = group_spheres(o_pts, o_mask, n_g) if part_groups is None else part_groups

    def pick(groups, per, Ra, pa, Rb, pb, eq_b):
        cen, rad, near = groups
        X = jnp.einsum("bji,bsj->bsi", Rb, jnp.einsum("bij,bsj->bsi", Ra, cen) + pa[:, None] - pb[:, None])
        low = jnp.max(jnp.einsum("bsi,bhi->bsh", X, eq_b[:, :, :3]) + eq_b[:, None, :, 3], -1) - rad
        top = model_mod.smallest(jnp.where(rad >= 0.0, low, jnp.inf), min(DENSE_GROUPS, n_g))[1]
        dense = (top[..., None] * per + jnp.arange(per)).reshape(top.shape[0], -1)
        sparse_ok = (rad >= 0.0) & ~jnp.any(top[:, :, None] == jnp.arange(n_g)[None, None], 1)
        return (
            jnp.concatenate([dense, near + per * jnp.arange(n_g)], -1),
            jnp.concatenate([jnp.ones(dense.shape, bool), sparse_ok], -1),
        )

    (c1, m1), (c2, m2) = (
        pick(tuple(a[gi] for a in hg), g_pts.shape[1] // n_g, Rg[gi], pg[gi], Rp[pi], tp[pi], o_eq[pi]),
        pick(tuple(a[pi] for a in og), o_pts.shape[1] // n_g, Rp[pi], tp[pi], Rg[gi], pg[gi], g_eq[gi]),
    )
    return gi, pi, pair_ok, c1, c2, m1, m2


def make_parts_projector(
    fm: Any,
    hull_data: dict,
    st: Any,
    m_mm: float = 6.0,
    m_self_mm: float | None = None,
    *,
    counts: tuple[int, int, int, int, int] | None = None,
):
    """Build jitted ``chunk(carry, frs, mask, statics, tol_m, iters_i32, w_gap_scale, w_act_mm)`` for sequential
    convex-parts projection (returning ``delta`` and active-row ``H`` for ``info_smooth``). ``m_mm``: the palm-finger
    margin; ``m_self_mm``: the finger-finger margin (None = ``m_mm``). ``counts``: :data:`PROJ_COUNTS` (default).
    """
    import elastiqp.jax as eqp

    n_samp, n_pairs, rows_dir, pen_rows, n_groups = (int(c) for c in (PROJ_COUNTS if counts is None else counts))

    model, rb = fm.m, fm.m.robot
    nv, nj = model.nv, model.n_joints
    q_lo, q_hi = jnp.asarray(model.q_lower), jnp.asarray(model.q_upper)
    pad_link, cap_link = jnp.asarray(model.pad_link), jnp.asarray(model.cap_link)
    n_fp, n_palm = model.n_finger_pairs, len(model.palm_test_link)
    m_m = 1e-3 * float(m_mm)
    m_self_m, reach_m, w_gap = (
        (m_m if m_self_mm is None else 1e-3 * float(m_self_mm)),
        max(1e-3 * float(st.surface_reach_mm), 0.010),
        float(st.parts_project_w_gap),
    )
    w_fid2 = (
        jnp.concatenate(
            [
                jnp.full(3, float(st.parts_project_wt) * model_mod.MM),
                jnp.full(3, float(st.parts_project_wr)),
                jnp.full(nj, float(st.parts_project_wj)),
            ]
        )
        ** 2
    )
    H_prior, lam_vel = jnp.diag(w_fid2), float(st.parts_project_smooth)
    step_cap = jnp.concatenate([jnp.full(3, STEP_T_M), jnp.full(3, STEP_ROT_RAD), jnp.full(nj, STEP_JOINT_RAD)])
    total_cap = jnp.concatenate([jnp.full(3, TOTAL_T_M), jnp.full(3, TOTAL_ROT_RAD), jnp.full(nj, TOTAL_JOINT_RAD)])
    eye_box, G_count = jnp.vstack([jnp.eye(nv), -jnp.eye(nv)]), int(hull_data["geom_link"].shape[0])
    g_pts_np, g_mask_np = np.asarray(hull_data["geom_pts"])[:, :n_samp], np.asarray(hull_data["geom_mask"])[:, :n_samp]
    if n_groups > 0:
        order = spatial_groups(g_pts_np, g_mask_np, n_groups)
        g_pts_np, g_mask_np = np.take_along_axis(g_pts_np, order[..., None], 1), np.take_along_axis(g_mask_np, order, 1)
    hull_proj = {**hull_data, "geom_pts": g_pts_np, "geom_mask": g_mask_np}
    hull_groups = group_spheres(g_pts_np, g_mask_np, n_groups) if n_groups > 0 else None
    g_link_arr, g_cen_arr, g_rad_arr, g_eq_arr = (
        jnp.asarray(hull_proj[k]) for k in ("geom_link", "geom_center", "geom_radius", "geom_eq")
    )

    def self_rows_at(P, Jv, Jw, orig, gap_ref, palm_ref_m):
        gap_m, nrm, pa, pb, ci_k, cj_k = model.closest_finger_capsules(P)
        la, lb_c, sel_palm = cap_link[ci_k], cap_link[cj_k], model.palm_select(P)
        G_cap = -jnp.einsum(
            "pi,pik->pk",
            nrm,
            (Jv[la] - model_mod.skew(pa - orig[la]) @ Jw[la]) - (Jv[lb_c] - model_mod.skew(pb - orig[lb_c]) @ Jw[lb_c]),
        )
        return jnp.concatenate([G_cap, -model.palm_jacobian_m(P, Jv, Jw, orig, sel_palm)]), jnp.concatenate(
            [gap_m - gap_ref, model.palm_gap_mm(P, sel_palm) * 1e-3 - palm_ref_m]
        )

    def build_chunk(p_pad: int):
        Bp = min(n_pairs, G_count * p_pad)
        N_qp = min(pen_rows, 2 * Bp * rows_dir)
        qp_pen = jnp.concatenate([jnp.full(N_qp + n_fp + n_palm, ROW_PENALTY), jnp.full(2 * nv, 1e3 * ROW_PENALTY)])

        def solve_frame(carry, fr, statics, part_groups, tol_m, iters_i32, w_gap_scale, w_act_mm):
            delta_prev, has_prev = carry
            q0, Rp, tp, part_ok = fr["q_ref"], fr["Rp"], fr["tp"], fr["part_ok"]
            o_pts, o_mask, o_eq, o_cen, o_rad, o_outer = statics

            def eval_rows(x_q, kx, sel):
                return bidirectional_rows(
                    fm,
                    hull_proj,
                    x_q,
                    Rp,
                    tp,
                    part_ok,
                    o_pts,
                    o_mask,
                    o_eq,
                    o_cen,
                    o_rad,
                    o_outer,
                    n_pairs=Bp,
                    rows_per_dir=rows_dir,
                    max_rows=N_qp,
                    kin_x=kx,
                    select=sel,
                )

            x0 = model_mod.card_to_x(q0)
            P0 = model.poses(x0)
            min_pb = jnp.min(
                _pair_bounds(
                    P0[g_link_arr][:, :3, :3],
                    P0[g_link_arr][:, :3, 3],
                    g_cen_arr,
                    g_rad_arr,
                    g_eq_arr,
                    Rp,
                    tp,
                    o_cen,
                    o_rad,
                    o_eq,
                    part_ok,
                )
            )
            has_pull = (w_gap * w_gap_scale > 0.0) & jnp.any(fr["act"] > 0.0)

            def z_skip(p_mm):
                return (
                    (jnp.zeros(nv), jnp.zeros(())),
                    (q0, jnp.zeros(nv), H_prior, jnp.zeros((), bool), p_mm, p_mm),
                )

            def near_check(_):
                kin0 = fm.kin(x0)
                sel0 = (
                    pair_candidates(
                        fm,
                        hull_proj,
                        x0,
                        Rp,
                        tp,
                        part_ok,
                        o_pts,
                        o_mask,
                        o_eq,
                        o_cen,
                        o_rad,
                        Bp,
                        n_groups,
                        kin_x=kin0,
                        hull_groups=hull_groups,
                        part_groups=part_groups,
                    )
                    if n_groups > 0
                    else None
                )
                phi0, G_pen0, valid0, _, min_phi0 = eval_rows(x0, kin0, sel0)
                pen0_mm = jnp.maximum(-min_phi0 * model_mod.MM, 0.0)

                def project_active(_):
                    s_loc0, n_loc0 = model.selected_local(
                        model.select(P0, {"c": fr["c"], "alpha": fr["alpha"], "psi": fr["psi"]}, solver=True)
                    )
                    T_pad0 = P0[pad_link]
                    dist0 = jnp.sqrt(
                        jnp.sum(
                            (jnp.einsum("fij,fj->fi", T_pad0[:, :3, :3], s_loc0) + T_pad0[:, :3, 3] - fr["c"]) ** 2, -1
                        )
                        + 1e-18
                    )
                    wg = (
                        (w_gap * w_gap_scale) * fr["rho"] * fr["act"] * (jnp.clip(1.0 - dist0 / reach_m, 0.0, 1.0) ** 2)
                    )
                    gap_ref, palm_ref_m, w_seq = (
                        jnp.minimum(model.self_gaps_mm(P0) * 1e-3, m_self_m + 3e-4),
                        jnp.minimum(model.palm_gap_mm(P0, model.palm_select(P0)) * 1e-3, m_m),
                        has_prev * lam_vel,
                    )
                    H_base = jnp.diag((1.0 + w_seq) * w_fid2 + 1e-6)

                    def eval_it(x_q, sel):
                        kx = fm.kin(x_q)
                        r_ = eval_rows(x_q, kx, sel)
                        return (kx, *r_[:3], r_[4])

                    def body_fn(c_it):
                        x, delta, it_c, _, sel = c_it
                        (P, Jv, Jw, orig), phi_q, G_pen, valid_q, mp_cur = jax.lax.cond(
                            it_c == 0, lambda _: (kin0, phi0, G_pen0, valid0, min_phi0), lambda _: eval_it(x, sel), None
                        )
                        h_pen = jnp.where(valid_q, phi_q + tol_m, 1.0)
                        G_self, h_self = self_rows_at(P, Jv, Jw, orig, gap_ref, palm_ref_m)
                        Tp = P[pad_link]
                        s_w, n_w = (
                            jnp.einsum("fij,fj->fi", Tp[:, :3, :3], s_loc0) + Tp[:, :3, 3],
                            jnp.einsum("fij,fj->fi", Tp[:, :3, :3], n_loc0),
                        )
                        diff, Jp_pad = s_w - fr["c"], Jv[pad_link] - model_mod.skew(s_w - orig[pad_link]) @ Jw[pad_link]
                        r_n, J_n = (
                            wg * model_mod.MM * jnp.sum(n_w * diff, -1),
                            wg[:, None] * model_mod.MM * jnp.einsum("fi,fik->fk", n_w, Jp_pad),
                        )
                        r_t, J_t = (
                            (0.35 * wg[:, None] * model_mod.MM * diff).reshape(-1),
                            (0.35 * wg[:, None, None] * model_mod.MM * Jp_pad).reshape(-1, nv),
                        )
                        Hs, gs = (
                            1e-4 * (H_base + J_n.T @ J_n + J_t.T @ J_t),
                            1e-4 * (w_fid2 * delta + w_seq * w_fid2 * (delta - delta_prev) + J_n.T @ r_n + J_t.T @ r_t),
                        )
                        lb = jnp.maximum(
                            jnp.maximum(-total_cap - delta, jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])),
                            -step_cap,
                        )
                        ub = jnp.maximum(
                            jnp.minimum(
                                jnp.minimum(total_cap - delta, jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])),
                                step_cap,
                            ),
                            lb,
                        )

                        def admm(_):
                            return jnp.clip(
                                eqp.solve(
                                    Hs,
                                    gs,
                                    jnp.concatenate([G_pen, G_self, eye_box]),
                                    jnp.concatenate([h_pen, h_self, ub, -lb]),
                                    penalty=qp_pen,
                                    eps_abs=1e-6,
                                ).x,
                                lb,
                                ub,
                            )

                        def try_b(_):
                            bo = model_mod.solve_box_kkt(Hs, gs, lb, ub, 1e-6)
                            return jax.lax.cond(
                                bo[1]
                                & jnp.all(G_pen @ bo[0] <= h_pen + 1e-7)
                                & jnp.all(G_self @ bo[0] <= h_self + 1e-7),
                                lambda _: bo[0],
                                admm,
                                None,
                            )

                        v = jax.lax.cond(mp_cur >= -tol_m, try_b, admm, None)
                        xi = rb.integrate(x, v, 1.0)
                        xn = xi.at[7:].set(jnp.clip(xi[7:], q_lo, q_hi))
                        return (
                            xn,
                            delta + v,
                            it_c + 1,
                            (mp_cur >= -tol_m) & (jnp.max(jnp.abs(v) / step_cap) <= 0.025),
                            sel,
                        )

                    def iterate(x, delta, it_c, sel):
                        return jax.lax.while_loop(
                            lambda c_it: (c_it[2] < iters_i32) & ~c_it[3],
                            body_fn,
                            (x, delta, it_c, jnp.zeros((), bool), sel),
                        )[:3]

                    if n_groups > 0:
                        # The candidates were chosen at the frame's start: once the iterations converge on them,
                        # choose afresh at the result and keep iterating within the same iteration budget while the
                        # new candidates still find a penetration.
                        def rounds(o):
                            x, delta, it_c, _, sel, _ = o
                            x, delta, it_c = iterate(x, delta, it_c, sel)
                            kx = fm.kin(x)
                            sel_n = pair_candidates(
                                fm,
                                hull_proj,
                                x,
                                Rp,
                                tp,
                                part_ok,
                                o_pts,
                                o_mask,
                                o_eq,
                                o_cen,
                                o_rad,
                                Bp,
                                n_groups,
                                kin_x=kx,
                                hull_groups=hull_groups,
                                part_groups=part_groups,
                            )
                            rows_n = eval_rows(x, kx, sel_n)
                            return x, delta, it_c, rows_n[4] >= -tol_m, sel_n, (kx, rows_n)

                        xf, df, _, _, _, (kin_f, rows_f) = jax.lax.while_loop(
                            lambda o: (o[2] < iters_i32) & ~o[3],
                            rounds,
                            (
                                x0,
                                jnp.zeros(nv),
                                jnp.int32(0),
                                jnp.zeros((), bool),
                                sel0,
                                (kin0, (phi0, G_pen0, valid0, jnp.zeros((), bool), min_phi0)),
                            ),
                        )
                    else:
                        xf, df, _ = iterate(x0, jnp.zeros(nv), jnp.int32(0), None)
                        kin_f = fm.kin(xf)
                        rows_f = eval_rows(xf, kin_f, None)
                    Pf, Jvf, Jwf, Of = kin_f
                    phi_f, G_pen_f, valid_f, _, min_phi_after = rows_f
                    G_self_f, h_self_f = self_rows_at(Pf, Jvf, Jwf, Of, gap_ref, palm_ref_m)
                    Jp = (
                        (w_act_mm * model_mod.MM)
                        * valid_f
                        * jax.nn.sigmoid((0.30 - (phi_f + tol_m) * model_mod.MM) / 0.12)
                    )[:, None] * G_pen_f
                    Js = ((500.0 * model_mod.MM) * jax.nn.sigmoid((0.25 - h_self_f * model_mod.MM) / 0.10))[
                        :, None
                    ] * G_self_f
                    Tpf = Pf[pad_link]
                    s_wf, n_wf = (
                        jnp.einsum("fij,fj->fi", Tpf[:, :3, :3], s_loc0) + Tpf[:, :3, 3],
                        jnp.einsum("fij,fj->fi", Tpf[:, :3, :3], n_loc0),
                    )
                    Jn_f = (
                        (0.08 * wg)[:, None]
                        * model_mod.MM
                        * jnp.einsum(
                            "fi,fik->fk", n_wf, Jvf[pad_link] - model_mod.skew(s_wf - Of[pad_link]) @ Jwf[pad_link]
                        )
                    )
                    qf = model_mod.x_to_card(xf)
                    return (df, jnp.ones(())), (
                        qf.at[3:6].set(model_mod.aa_nearest(qf[3:6], q0[3:6])),
                        df,
                        H_prior + Jp.T @ Jp + Js.T @ Js + Jn_f.T @ Jn_f,
                        jnp.ones((), bool),
                        pen0_mm,
                        jnp.maximum(-min_phi_after * model_mod.MM, 0.0),
                    )

                return jax.lax.cond((min_phi0 >= -tol_m) & ~has_pull, lambda _: z_skip(pen0_mm), project_active, None)

            return jax.lax.cond((min_pb > -tol_m + 1e-3) & ~has_pull, lambda _: z_skip(jnp.zeros(())), near_check, None)

        def chunk(carry, frs, mask, statics, tol_m, iters_i32, w_gap_scale, w_act_mm):
            part_groups = group_spheres(statics[0], statics[1], n_groups) if n_groups > 0 else None
            return jax.lax.scan(
                lambda c, inp: jax.lax.cond(
                    inp[1],
                    lambda: solve_frame(c, inp[0], statics, part_groups, tol_m, iters_i32, w_gap_scale, w_act_mm),
                    lambda: (
                        c,
                        (inp[0]["q_ref"], jnp.zeros(nv), H_prior, jnp.zeros((), bool), jnp.zeros(()), jnp.zeros(())),
                    ),
                ),
                carry,
                (frs, mask),
            )

        return jax.jit(chunk)

    return build_chunk


def _prepare_part_statics(
    obj: Any, n_samples: int = 384, *, max_samples: int | None = None, groups: int = 0
) -> tuple[int, tuple]:
    P_real, P_pad = obj.num_parts, part_bucket(obj.num_parts)
    pts, mask, outer = part_outer_geometry(obj, n_samples=n_samples)
    if max_samples is not None and pts.shape[1] > max_samples:
        pts, mask = pts[:, :max_samples], mask[:, :max_samples]
    if groups > 0:
        order = spatial_groups(pts, mask, groups)
        pts, mask = np.take_along_axis(pts, order[..., None], 1), np.take_along_axis(mask, order, 1)
    S, H_real = pts.shape[1], obj.equations.shape[1]
    H = max(H_real, int(getattr(obj, "max_planes", 32)) or 32)
    o_pts, o_mask, o_eq, o_cen, o_rad, o_outer = (
        np.zeros((P_pad, S, 3)),
        np.zeros((P_pad, S), bool),
        np.zeros((P_pad, H, 4)),
        np.zeros((P_pad, 3)),
        np.zeros(P_pad),
        np.zeros((P_pad, H), bool),
    )
    o_eq[..., 3] = -1e3
    (
        o_pts[:P_real],
        o_mask[:P_real],
        o_eq[:P_real, :H_real],
        o_cen[:P_real],
        o_rad[:P_real],
        o_outer[:P_real, :H_real],
    ) = pts, mask, obj.equations, obj.part_centers, obj.part_radii, outer
    return P_pad, tuple(jnp.asarray(x) for x in (o_pts, o_mask, o_eq, o_cen, o_rad, o_outer))


def _prepare_part_frames(obj: Any, T: int, P_pad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P_real, Rp, tp, part_ok = (
        obj.num_parts,
        np.tile(np.eye(3), (T, P_pad, 1, 1)),
        np.zeros((T, P_pad, 3)),
        np.zeros((T, P_pad)),
    )
    Rp[:, :P_real], tp[:, :P_real], part_ok[:, :P_real] = (
        (obj.rotations[:T] if obj.per_part else obj.rotations[:T, None]),
        (obj.origins[:T] if obj.per_part else obj.origins[:T, None]),
        1.0,
    )
    return Rp, tp, part_ok


def _run_pass(
    chunk_fn: Any,
    q_in: np.ndarray,
    fr: dict,
    Rp: np.ndarray,
    tp: np.ndarray,
    part_ok: np.ndarray,
    statics: tuple,
    tol_m: float,
    iters: int,
    w_gap_scale: float,
    w_act_mm: float,
    nv: int,
):
    T, carry, outs = len(q_in), (jnp.zeros(nv), jnp.zeros(())), ([], [], [], [], [], [])
    base = {
        "q_ref": np.asarray(q_in, np.float64),
        "Rp": Rp,
        "tp": tp,
        "part_ok": part_ok,
        "act": np.asarray(fr["active"][:T], np.float64),
        "c": np.asarray(fr["c"][:T], np.float64),
        "alpha": np.asarray(fr["alpha"][:T], np.float64),
        "psi": np.asarray(fr["psi"][:T], np.float64),
        "rho": np.asarray(fr["rho"][:T], np.float64),
    }
    args_j = (
        jnp.asarray(tol_m, jnp.float64),
        jnp.asarray(int(iters), jnp.int32),
        jnp.asarray(float(w_gap_scale), jnp.float64),
        jnp.asarray(float(w_act_mm), jnp.float64),
    )
    for a in range(0, T, CHUNK):
        n = min(CHUNK, T - a)
        idx = np.r_[np.arange(a, a + n), np.full(CHUNK - n, min(a + n, T) - 1)]
        carry, res = chunk_fn(
            carry,
            {k: jnp.asarray(v[idx]) for k, v in base.items()},
            jnp.asarray(np.arange(CHUNK) < n),
            statics,
            *args_j,
        )
        for lst, arr in zip(outs, res, strict=True):
            lst.append(np.asarray(arr)[:n])
    jax.block_until_ready(carry)
    return tuple(np.concatenate(lst) for lst in outs)


def project_parts_trajectory(
    cache: Any,
    fm: Any,
    hull_data: dict,
    st: Any,
    q: np.ndarray,
    fr: dict,
    obj: Any,
    lower: np.ndarray,
    upper: np.ndarray,
    m_mm: float = 6.0,
    m_self_mm: float | None = None,
) -> tuple[np.ndarray, dict, float]:
    """Run the sequential convex-parts clearance projection over ``q [T, 6 + nj]``."""
    from emr.tasks.dexterous.surface_polish import apply_change, info_smooth, make_apply

    T, nv, nj, (P_pad, statics) = (
        len(q),
        fm.m.nv,
        fm.m.n_joints,
        _prepare_part_statics(obj, max_samples=PROJ_COUNTS[0], groups=PROJ_COUNTS[4]),
    )
    Rp, tp, part_ok = _prepare_part_frames(obj, T, P_pad)
    iters1, n_passes = int(st.parts_project_iters), max(1, int(st.parts_project_passes))
    sig = (
        "proj_v4",
        PROJ_COUNTS,
        DENSE_GROUPS,
        P_pad,
        statics[2].shape[1],
        float(st.parts_project_wt),
        float(st.parts_project_wr),
        float(st.parts_project_wj),
        float(st.parts_project_smooth),
        float(st.parts_project_w_gap),
        float(m_mm),
        None if m_self_mm is None else float(m_self_mm),
    )
    compile_s, progs = 0.0, cache.lookup(sig)
    if progs is None:
        t_c, z = time.perf_counter(), np.zeros(CHUNK, int)
        cache.make_room()
        chunk_fn, apply_fn = (
            make_parts_projector(fm, hull_data, st, m_mm=m_mm, m_self_mm=m_self_mm)(P_pad),
            make_apply(fm),
        )
        dummy = {
            "q_ref": jnp.asarray(q[z]),
            "Rp": jnp.asarray(Rp[z]),
            "tp": jnp.asarray(tp[z]),
            "part_ok": jnp.asarray(part_ok[z]),
            **{
                k: jnp.asarray(fr[fk][z], jnp.float64)
                for k, fk in (("act", "active"), ("c", "c"), ("alpha", "alpha"), ("psi", "psi"), ("rho", "rho"))
            },
        }
        jax.block_until_ready(
            chunk_fn(
                (jnp.zeros(nv), jnp.zeros(())),
                dummy,
                jnp.zeros(CHUNK, bool),
                statics,
                # typed as _run_pass passes them: a weakly typed scalar here is another signature, and the first
                # real call would compile the program a second time inside the timed solve
                jnp.asarray(1e-3 * float(st.parts_project_tol_mm), jnp.float64),
                jnp.asarray(iters1, jnp.int32),
                jnp.asarray(1.0, jnp.float64),
                jnp.asarray(800.0, jnp.float64),
            )
        )
        apply_change(apply_fn, q[:1], np.zeros((1, nv)))
        progs = cache[sig] = {"chunk": chunk_fn, "apply": apply_fn}
        compile_s = time.perf_counter() - t_c

    chunk_fn, apply_fn, tol_mm, lam_info = (
        progs["chunk"],
        progs["apply"],
        float(st.parts_project_tol_mm),
        float(getattr(st, "parts_project_info_lambda", 2000.0)),
    )
    w_prior = np.r_[
        np.full(3, max(float(st.parts_project_wt), 30.0) * model_mod.MM),
        np.full(3, float(st.parts_project_wr)),
        np.full(nj, max(float(st.parts_project_wj), 1000.0)),
    ]

    def finish_q(qa):
        return np.concatenate(
            [qa[:, :3], model_mod.unwrap_rotvec(qa[:, 3:6]), np.clip(qa[:, 6:], lower, upper)], axis=1
        )

    q_cur, delta1, H1, proj1, p0, p1 = _run_pass(
        chunk_fn,
        q,
        fr,
        Rp,
        tp,
        part_ok,
        statics,
        1e-3 * max(0.0, tol_mm - (0.10 if (n_passes > 1 and lam_info > 0) else 0.0)),
        iters1,
        1.0,
        300.0,
        nv,
    )
    q_cur = (
        finish_q(
            apply_change(apply_fn, q, info_smooth(delta1, H1, proj1, w_prior, lam_info)) if lam_info > 0.0 else q_cur
        )
        if bool(proj1.any())
        else q.copy()
    )
    if n_passes > 1 and bool(proj1.any()):
        q2, delta2, H2, proj2, p2_before, p2_after = _run_pass(
            chunk_fn,
            q_cur,
            fr,
            Rp,
            tp,
            part_ok,
            statics,
            1e-3 * max(0.0, tol_mm - 0.03),
            max(3, (iters1 + 1) // 2),
            0.0,
            500.0,
            nv,
        )
        q_cur, p1 = (
            (
                finish_q(
                    apply_change(apply_fn, q_cur, info_smooth(delta2, H2, proj2, w_prior, max(500.0, 0.5 * lam_info)))
                    if lam_info > 0.0
                    else q2
                ),
                p2_after,
            )
            if bool(proj2.any())
            else (q_cur, p2_before)
        )
    return (
        q_cur,
        {
            "tol_mm": tol_mm,
            "passes": n_passes,
            "projected_frames_pass1": int(proj1.sum()),
            "depth_mm_max_before": float(p0.max()) if len(p0) else 0.0,
            "depth_mm_max_after": float(p1.max()) if len(p1) else 0.0,
            "depth_mm_mean_before": float(np.maximum(p0, 0.0).mean()) if len(p0) else 0.0,
            "depth_mm_mean_after": float(np.maximum(p1, 0.0).mean()) if len(p1) else 0.0,
        },
        compile_s,
    )


__all__ = [
    "bidirectional_rows",
    "build_parts_sdf_grid",
    "exit_planes",
    "group_spheres",
    "hull_samples_and_planes",
    "make_parts_projector",
    "pair_candidates",
    "part_bucket",
    "part_outer_geometry",
    "parts_sdf_grid",
    "project_parts_trajectory",
    "robot_hull_collision",
    "spatial_groups",
]
