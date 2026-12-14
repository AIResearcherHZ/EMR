"""Terrain heightfields: the windowed signed distance against brute force, its gradient, NumPy vs JAX, packing,
the cheap ranking key and the scaling convention; planar patches, convex edges and corners of synthetic boxes,
ramps, trapezoids, beams, curved ramps and real clips, the interaction-mesh vertex sample, the patch vote, the window
a query needs, the human-versus-terrain audit, and where a foot's sole bears on slopes, ramps and walls."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from emr.geometry.terrain import (
    WALL_NZ,
    Heightfield,
    TerrainSegmentation,
    audit_human_terrain_misfit,
    clearance_key,
    closest_on_triangles,
    heightfield_from_mesh,
    hybrid_terrain_sdf,
    pack_fast_terrain,
    pack_heightfield,
    required_sdf_window,
    segment_terrain,
    surface_height,
    surface_normal,
    terrain_sdf,
    terrain_sdf_2x2,
    window_max_height,
)


def _box_terrain() -> Heightfield:
    """A 2 x 2 m floor at z = 0 with a 0.5 m box and a 0.3 m ramp (dx = 0.05)."""
    n = 41
    hf = np.zeros((n, n))
    hf[15:25, 15:25] = 0.5
    hf[28:38, 5:15] = np.linspace(0.0, 0.3, 10)[:, None]
    return Heightfield(hf, (-1.0, -1.0), 0.05)


def _brute_sdf(t: Heightfield, p: np.ndarray) -> np.ndarray:
    v, f = t.mesh()
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    out = np.empty(len(p))
    for i, q in enumerate(p):
        cp = closest_on_triangles(np, np.broadcast_to(q, a.shape), a, b, c)
        d = np.linalg.norm(cp - q, axis=-1).min()
        out[i] = d if q[2] >= t.height(q[:2]) else -d
    return out


def test_sdf_matches_brute_force_near_the_surface():
    t = _box_terrain()
    rng = np.random.default_rng(0)
    p = np.column_stack([rng.uniform(-0.6, 0.9, 400), rng.uniform(-0.8, 0.6, 400), rng.uniform(-0.05, 0.6, 400)])
    phi, grad = t.sdf(p, window=2)
    ref = _brute_sdf(t, p)
    near = np.abs(ref) < 0.09  # within the window's reach
    assert near.sum() > 100
    assert np.allclose(phi[near], ref[near], atol=1e-9)
    assert np.allclose(np.linalg.norm(grad, axis=-1), 1.0)
    # outside the window the value is still a valid upper bound of the distance with the right sign
    assert np.all(np.sign(phi) == np.sign(ref)) and np.all(np.abs(phi) >= np.abs(ref) - 1e-9)


def test_sdf_gradient_is_the_finite_difference():
    t = _box_terrain()
    p = np.array([[-0.3, 0.0, 0.31], [0.04, -0.2, 0.2], [-0.2, -0.1, 0.03], [0.6, -0.55, 0.25]])
    _, g = t.sdf(p)
    eps = 1e-6
    fd = np.stack([(t.sdf(p + eps * e)[0] - t.sdf(p - eps * e)[0]) / (2 * eps) for e in np.eye(3)], axis=-1)
    assert np.allclose(g, fd, atol=1e-5)


def test_numpy_and_jax_agree_and_packing_keeps_values():
    jnp = pytest.importorskip("jax.numpy")
    from emr.solvers import enable_x64

    enable_x64()  # the solver's precision
    t = _box_terrain()
    hts, meta = pack_heightfield(t, window=1)
    assert hts.shape == (512, 512) and np.array_equal(hts[:41, :41], t.hf)
    rng = np.random.default_rng(1)
    p = np.column_stack([rng.uniform(-1.0, 1.0, 200), rng.uniform(-1.0, 1.0, 200), rng.uniform(-0.1, 0.7, 200)])
    phi_np, g_np = terrain_sdf(np, p, t.hf, meta, 1)
    phi_j, g_j = terrain_sdf(jnp, jnp.asarray(p), jnp.asarray(hts), jnp.asarray(meta), 1)
    assert np.allclose(phi_np, np.asarray(phi_j)) and np.allclose(g_np, np.asarray(g_j))
    assert np.allclose(surface_height(np, p[:, :2], t.hf, meta), np.asarray(surface_height(jnp, p[:, :2], hts, meta)))
    with pytest.raises(ValueError):
        pack_heightfield(t, (32, 32))
    assert pack_heightfield(None)[0].max() == 0.0  # no terrain: a flat floor


def test_clearance_key_ranks_points_inside_and_beside_steps_first():
    t = _box_terrain()
    meta = t.grid_meta()
    top = np.array([-0.2, -0.2, 0.52])  # 2 cm above the box top
    inside = np.array([-0.24, -0.2, 0.45])  # 5 cm inside the box, near its side
    beside = np.array([-0.27, -0.2, 0.3])  # beside the box wall, outside
    high = np.array([0.5, 0.8, 1.2])
    k = clearance_key(np, np.stack([top, inside, beside, high]), t.hf, meta, 1)
    assert k[1] < 0 < k[0] and k[1] == pytest.approx(0.45 - 0.5)
    assert k[2] <= 0.5 * t.dx and k[3] > 1.0
    assert np.all(t.sdf(np.stack([top, high]))[0] >= k[[0, 3]] - 1e-9)  # a lower bound above the window
    assert np.all(window_max_height(np, np.stack([top]), t.hf, meta, 1) == 0.5)


def test_scaling_mesh_roundtrip_and_storage():
    t = _box_terrain()
    s = t.scaled(0.75)
    assert s.dx == pytest.approx(0.0375) and s.hf.max() == pytest.approx(0.375)
    assert s.height(np.array([[-0.15, -0.15]]))[0] == pytest.approx(0.375)  # the box scales about the origin
    v, _ = t.mesh()
    back = heightfield_from_mesh(v)
    assert back.dx == pytest.approx(t.dx) and np.allclose(back.hf, t.hf) and np.allclose(back.min_point, t.min_point)
    again = Heightfield.from_dict(t.to_dict())
    assert again is not None and np.array_equal(again.hf, t.hf) and Heightfield.from_dict({}) is None
    assert t.floor_level() == 0.0
    with pytest.raises(ValueError):
        Heightfield(np.zeros((1, 5)), (0, 0), 0.1)


# ------------------------------------------------------------------------------- patches, edges and corners


def _grid(nx: int = 81, ny: int = 81, dx: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Heights of zeros and the grid coordinates of an ``nx x ny`` floor around the origin."""
    xs = (np.arange(nx) - nx // 2) * dx
    ys = (np.arange(ny) - ny // 2) * dx
    return np.zeros((nx, ny)), xs, ys


def _terrain(h: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> Heightfield:
    return Heightfield(h, (xs[0], ys[0]), float(xs[1] - xs[0]))


def _box(height: float = 0.5, half: float = 0.5) -> Heightfield:
    """A box of ``height`` on |x|, |y| <= half (its walls are the one-cell ramps outside that square)."""
    h, xs, ys = _grid()
    h[np.ix_(np.abs(xs) <= half + 1e-9, np.abs(ys) <= half + 1e-9)] = height
    return _terrain(h, xs, ys)


def _trapezoid(height: float = 0.4, run: float = 0.6, top: float = 0.4, half_width: float = 0.5) -> Heightfield:
    """A ramp up along x over ``run``, a flat top of length ``top`` and a ramp down, ``2 half_width`` wide."""
    h, xs, ys = _grid()
    prof = np.clip(np.minimum(xs + run + top / 2, top / 2 + run - xs) / run, 0.0, 1.0) * height
    h[:, np.abs(ys) <= half_width + 1e-9] = prof[:, None]
    return _terrain(h, xs, ys)


def _by_kind(seg: TerrainSegmentation, kind: str) -> list:
    return [p for p in seg.patches if p.kind == kind]


def _check_frames(seg: TerrainSegmentation) -> None:
    hf = seg.heightfield
    assert seg.cell_patch_id.shape == (hf.shape[0] - 1, hf.shape[1] - 1) and seg.cell_patch_id.dtype == np.int32
    assert seg.cell_patch_id.min() == 0 and seg.cell_patch_id.max() == len(seg.patches) - 1
    cells = 0
    for k, p in enumerate(seg.patches):
        assert p.patch_id == k and np.all(seg.cell_patch_id[p.cells[:, 0], p.cells[:, 1]] == k)
        frame = np.stack([p.tangent1, p.tangent2, p.normal])
        assert np.allclose(frame @ frame.T, np.eye(3), atol=1e-9)
        assert np.allclose(np.cross(p.tangent1, p.tangent2), p.normal, atol=1e-9)
        assert p.signed_distance(p.project(p.centroid + [0.3, -0.2, 0.7])) == pytest.approx(0.0, abs=1e-12)
        assert p.area > 0 and np.all(p.bounds_2d[0] < p.bounds_2d[1])
        cells += len(p.cells)
    assert cells == seg.cell_patch_id.size  # every cell is in exactly one patch
    if len(seg.convex_edges):  # edge samples are points of the terrain mesh
        assert np.abs(hf.sdf(seg.convex_edges)[0]).max() < 1e-9
        assert seg.convex_edge_normals.shape == (len(seg.convex_edges), 2, 3)
        assert np.allclose(seg.convex_edge_normals, seg.normals[seg.convex_edge_patches])


def test_required_window_closes_the_blind_spot_of_large_spheres():
    assert required_sdf_window(0.02, 0.0384) == 1
    assert required_sdf_window(0.079, 0.0384) == 3 and required_sdf_window(0.1194, 0.0408) == 3
    assert required_sdf_window(0.079, 0.0384, extra=0.05) == 4
    # an 11 cm sphere 10 cm beside a box wall: window 1 does not reach the wall, the required window does
    t = _box()
    p = np.array([[0.63, 0.0, 0.2]])
    exact = t.sdf(p, window=8)[0][0]
    # the wall is a one-cell ramp from (0.5, top) to (0.55, floor)
    assert exact == pytest.approx((0.63 - 0.55 + 0.05 * 0.2 / 0.5) * np.cos(np.arctan(0.1)), abs=1e-9)
    assert t.sdf(p, window=1)[0][0] == pytest.approx(0.2)  # the floor: "clear" for a sphere that is in the wall
    assert t.sdf(p, window=1)[0][0] > 0.11 > exact
    assert t.sdf(p, window=required_sdf_window(0.11, t.dx))[0][0] == pytest.approx(exact, abs=1e-12)


def test_flat_floor_is_one_patch_without_edges():
    seg = segment_terrain(Heightfield.flat(half=2.0, z=0.1, dx=0.25))
    _check_frames(seg)
    assert [p.kind for p in seg.patches] == ["floor"]
    p = seg.patches[0]
    assert np.allclose(p.normal, [0, 0, 1]) and p.offset == pytest.approx(0.1) and p.area == pytest.approx(16.0)
    assert len(seg.convex_edges) == 0 and len(seg.corners) == 0 and p.beam_axis is None
    assert np.all(seg.patch_at_xy(np.array([[0.3, -1.2], [50.0, 50.0]])) == 0)  # beyond the grid: the border


def test_box_has_a_top_four_walls_a_rim_and_four_corners():
    t = _box()
    seg = segment_terrain(t)
    _check_frames(seg)
    assert sorted(p.kind for p in seg.patches) == ["floor", "support", "wall", "wall", "wall", "wall"]
    top = _by_kind(seg, "support")[0]
    assert np.allclose(top.normal, [0, 0, 1]) and top.offset == pytest.approx(0.5)
    assert top.area == pytest.approx(1.0) and np.allclose(top.centroid, [0, 0, 0.5], atol=1e-9)
    assert np.allclose(top.bounds_2d[0], [-0.5, -0.5]) and np.allclose(top.bounds_2d[1], [0.5, 0.5])
    walls = _by_kind(seg, "wall")
    dirs = np.round(np.stack([w.normal for w in walls]), 6)
    assert {tuple(d) for d in dirs.tolist()} == {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)}
    for w in walls:  # horizontal normal, at the middle of the one-cell ramp, spanning floor to top
        assert w.normal[2] == 0.0 and w.offset == pytest.approx(0.525, abs=2e-3) and w.z_range == (0.0, 0.5)
        assert np.allclose(w.tangent2, [0, 0, 1])
    # the rim: every sample at the top height on the square's outline, about 1 cm apart, between the top and a wall
    e = seg.convex_edges
    rim = np.isclose(e[:, 2], 0.5)
    assert rim.sum() >= 400 and np.allclose(np.abs(e[rim, :2]).max(axis=1), 0.5)
    top_pairs = (seg.convex_edge_patches[rim] == top.patch_id).any(axis=1)
    assert top_pairs.all()
    from scipy.spatial import cKDTree

    d = cKDTree(e).query(e, k=2)[0][:, 1]
    assert d.max() < 0.0125 and np.median(d) == pytest.approx(0.01, abs=1e-6)
    assert not np.any(np.isclose(e[:, 2], 0.0) & (np.abs(e[:, :2]).max(axis=1) > 0.56))  # the wall feet are concave
    c = seg.corners[np.isclose(seg.corners[:, 2], 0.5)]
    assert {tuple(x) for x in np.round(c[:, :2], 6).tolist()} == {(0.5, 0.5), (0.5, -0.5), (-0.5, 0.5), (-0.5, -0.5)}
    # lookups
    assert seg.patches[seg.patch_at_xy(np.array([0.1, 0.2]))].kind == "support"
    assert seg.patches[seg.patch_at_xy(np.array([0.52, 0.0]))].kind == "wall"
    near = seg.nearby_patches(np.array([0.45, 0.0, 0.55]), 0.12)
    assert near[0].patch_id == top.patch_id and {p.kind for p in near} == {"support", "wall"}
    assert seg.nearby_patches(np.array([0.0, 0.0, 3.0]), 0.2) == []


def test_patch_helpers_measure_and_contain():
    seg = segment_terrain(_box())
    top = _by_kind(seg, "support")[0]
    pts = np.array([[0.2, 0.1, 0.8], [0.7, 0.0, 0.45]])
    assert np.allclose(top.signed_distance(pts), [0.3, -0.05])
    assert np.allclose(top.project(pts), [[0.2, 0.1, 0.5], [0.7, 0.0, 0.5]])
    assert np.allclose(top.from_local(top.local_coords(pts)), top.project(pts))
    xy = np.array([[0.0, 0.0], [0.47, 0.0], [0.53, 0.0], [0.62, 0.0], [0.9, 0.0]])
    assert top.contains_xy(xy).tolist() == [True, True, False, False, False]
    assert top.contains_xy(xy, margin=0.05).tolist() == [True, True, True, False, False]
    assert top.contains_xy(xy, margin=0.15).tolist() == [True, True, True, True, False]
    assert top.contains_xy(xy, margin=-0.1).tolist() == [True, False, False, False, False]
    wall = next(w for w in _by_kind(seg, "wall") if w.normal[0] > 0.9)
    assert wall.contains(np.array([[0.6, 0.1, 0.25]])).all()  # beside the wall, at its height
    assert not wall.contains(np.array([[0.6, 0.1, 0.9]])).any()  # above it
    assert not wall.contains(np.array([[0.6, 0.9, 0.25]])).any()  # past its end


def test_slope_gets_its_fitted_plane_and_a_ridge():
    h, xs, ys = _grid()
    ang = np.radians(30.0)
    on = np.abs(ys) <= 0.5 + 1e-9
    h[:, on] = (np.clip(xs + 0.6, 0.0, 1.2) * np.tan(ang))[:, None]  # rises along x, drops off at x = 0.6
    h[xs > 0.6 + 1e-9, :] = 0.0
    seg = segment_terrain(_terrain(h, xs, ys))
    _check_frames(seg)
    (slope,) = _by_kind(seg, "slope")
    assert slope.tilt_deg == pytest.approx(30.0, abs=1e-6)
    assert np.allclose(slope.normal, [-np.sin(ang), 0, np.cos(ang)], atol=1e-9)
    assert slope.signed_distance(np.array([-0.6, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-9)
    # (the low cells of its side faces are not steep and join it)
    assert slope.area == pytest.approx(1.2 * 1.0 / np.cos(ang), rel=1e-2) and slope.beam_axis is None
    assert not _by_kind(seg, "support") and len(_by_kind(seg, "floor")) == 1
    # the ridge at the top of the slope (against the end wall) is convex; the foot of the slope is concave
    top_z = 1.2 * np.tan(ang)
    ridge = np.isclose(seg.convex_edges[:, 0], 0.6) & np.isclose(seg.convex_edges[:, 2], top_z)
    assert ridge.sum() >= 100
    pairs = seg.convex_edge_patches[ridge]
    assert np.all((pairs == slope.patch_id).any(axis=1))
    assert not np.any(np.isclose(seg.convex_edges[:, 0], -0.6) & np.isclose(seg.convex_edges[:, 2], 0.0))


def test_trapezoid_has_two_slopes_a_top_and_convex_shoulders():
    seg = segment_terrain(_trapezoid())
    _check_frames(seg)
    slopes, tops = _by_kind(seg, "slope"), _by_kind(seg, "support")
    assert len(slopes) == 2 and len(tops) == 1 and len(_by_kind(seg, "floor")) == 1
    ang = np.degrees(np.arctan(0.4 / 0.6))
    assert all(p.tilt_deg == pytest.approx(ang, abs=1e-6) for p in slopes)
    assert sorted(np.sign(p.normal[0]) for p in slopes) == [-1.0, 1.0]
    assert tops[0].offset == pytest.approx(0.4) and tops[0].area == pytest.approx(0.4 * 1.0)
    e, pairs = seg.convex_edges, seg.convex_edge_patches
    for sx in (-0.2, 0.2):  # the shoulders: slope against top, at the top height
        m = np.isclose(e[:, 0], sx) & np.isclose(e[:, 2], 0.4)
        assert m.sum() >= 100
        assert np.all((pairs[m] == tops[0].patch_id).any(axis=1))
        assert np.all(np.isin(pairs[m], [tops[0].patch_id, *[p.patch_id for p in slopes]]))
    for sx in (-0.8, 0.8):  # the feet of the ramps are concave: no samples
        assert not np.any(np.isclose(e[:, 0], sx) & np.isclose(e[:, 2], 0.0) & (np.abs(e[:, 1]) < 0.45))
    assert len(seg.corners) >= 4


def test_narrow_raised_strip_is_a_beam_with_its_axis():
    h, xs, ys = _grid()
    h[np.ix_(np.abs(xs) <= 0.05 + 1e-9, np.abs(ys) <= 1.0 + 1e-9)] = 0.35  # 3 grid points (2 cells) wide, 2 m long
    seg = segment_terrain(_terrain(h, xs, ys))
    _check_frames(seg)
    (beam,) = _by_kind(seg, "beam")
    assert np.allclose(beam.beam_axis, [0, 1, 0], atol=1e-9) and np.allclose(beam.tangent1, beam.beam_axis)
    assert np.allclose(beam.normal, [0, 0, 1]) and beam.offset == pytest.approx(0.35)
    assert beam.area == pytest.approx(0.1 * 2.0)
    assert not _by_kind(seg, "support")
    # a wide box is no beam, and a wider strip stops being one
    assert not _by_kind(segment_terrain(_box()), "beam")
    h2, xs, ys = _grid()
    h2[np.ix_(np.abs(xs) <= 0.15 + 1e-9, np.abs(ys) <= 1.0 + 1e-9)] = 0.35  # 6 cells wide
    assert not _by_kind(segment_terrain(_terrain(h2, xs, ys)), "beam")
    assert _by_kind(segment_terrain(_terrain(h2, xs, ys), beam_max_width_cells=6), "beam")


def test_creased_cells_join_their_patch_and_curved_ground_is_split():
    # a slope that is not aligned with the grid: the cells its edges cut through do not become patches
    h, xs, ys = _grid()
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    u = (gx + gy) / np.sqrt(2.0)
    h[:] = np.clip(u, 0.0, 1.0) * np.tan(np.radians(25.0))
    seg = segment_terrain(_terrain(h, xs, ys))
    _check_frames(seg)
    kinds = sorted(p.kind for p in seg.patches)
    assert kinds == ["floor", "slope", "support"]
    (slope,) = _by_kind(seg, "slope")
    assert slope.tilt_deg == pytest.approx(25.0, abs=0.05)
    assert np.allclose(slope.normal[:2] / np.linalg.norm(slope.normal[:2]), [-np.sqrt(0.5)] * 2, atol=1e-3)
    # a bowl: neighbours agree within the tolerance everywhere, yet no patch may be far from a plane
    h2 = 0.6 * (gx**2 + gy**2) / 4.0
    seg2 = segment_terrain(_terrain(h2, xs, ys))
    _check_frames(seg2)
    centers = seg2.cell_centers()
    for p in seg2.patches:
        if p.kind != "wall" and len(p.cells) >= 4:
            res = np.abs(p.signed_distance(centers[p.cells[:, 0], p.cells[:, 1]]))
            assert res.max() < 0.05
    assert len(seg2.patches) > 4


def test_segmentation_is_fast_on_the_largest_clip_grid():
    rng = np.random.default_rng(0)
    h = np.zeros((110, 424))
    for _ in range(40):  # boxes and ramps
        i, j = rng.integers(5, 95), rng.integers(5, 400)
        a, b = rng.integers(4, 14), rng.integers(4, 20)
        if rng.random() < 0.5:
            h[i : i + a, j : j + b] = rng.uniform(0.2, 1.3)
        else:
            h[i : i + a, j : j + b] = np.linspace(0.0, rng.uniform(0.2, 0.5), b)[None, :]
    t = Heightfield(h, (-2.0, -8.0), 0.0384)
    segment_terrain(t)
    dt = float("inf")
    seg = None
    for _ in range(3):
        t0 = time.perf_counter()
        seg = segment_terrain(t)
        dt = min(dt, time.perf_counter() - t0)
    assert seg is not None
    _check_frames(seg)
    assert dt < 0.5, f"segment_terrain took {dt:.3f} s"
    assert len(seg.convex_edges) > 1000 and len(seg.corners) > 20


def test_vote_separates_a_hand_on_the_top_from_a_hand_on_the_wall():
    seg = segment_terrain(_box())
    top = _by_kind(seg, "support")[0]
    wall = next(w for w in _by_kind(seg, "wall") if w.normal[0] > 0.9)
    up = np.tile([0.0, 0.0, 1.0], (6, 1))
    out = np.tile([1.0, 0.0, 0.0], (6, 1))
    near_rim = np.tile([0.47, 0.0, 0.5], (6, 1))  # on the top, 3 cm behind the rim
    assert seg.vote_patch(near_rim, up)[0] == top.patch_id
    on_wall = np.tile([0.525, 0.0, 0.25], (6, 1))
    pid, scores = seg.vote_patch(on_wall, out)
    assert pid == wall.patch_id and scores[pid] > 2.0
    # at the rim itself the load direction decides
    rim = np.tile([0.5, 0.0, 0.5], (6, 1))
    assert seg.vote_patch(rim, up)[0] == top.patch_id and seg.vote_patch(rim, out)[0] == wall.patch_id
    assert seg.vote_patch(np.tile([0.0, 0.0, 5.0], (3, 1)), None)[0] == -1  # nothing in reach


def test_terrain_vertex_sample_is_deterministic_ordered_and_padded():
    seg = segment_terrain(_box())
    center = np.array([0.9, 0.1, 1.0])
    anchors = np.array([[0.45, 0.1, 0.5], [0.9, 0.2, 0.0]])
    v, kinds = seg.sample_terrain_vertices(center, 1.0, 48, priority_points=anchors, return_kinds=True)
    assert v.shape == (48, 3) and kinds.shape == (48,)
    assert np.array_equal(v[:2], anchors) and kinds[:2].tolist() == [0, 0]
    assert np.array_equal(v, seg.sample_terrain_vertices(center, 1.0, 48, priority_points=anchors))
    from scipy.spatial.distance import pdist

    assert pdist(v).min() > 1e-3  # no vertex twice
    assert np.all(np.linalg.norm(v[2:, :2] - center[:2], axis=1) <= 1.0 + 1e-9)
    assert np.abs(seg.heightfield.sdf(v[kinds != 4])[0]).max() < 1e-9  # on the terrain (walls: mid ramp)
    # every tier is there: corners, edges, the box top, walls, floor; corners and edges come right after the anchors
    assert {1, 2, 3, 4, 5} <= set(kinds.tolist())
    first = {k: int(np.flatnonzero(kinds == k)[0]) for k in (1, 2, 3, 5)}
    assert first[1] < first[2] < first[3] < first[5]
    n_edge = int(np.isin(kinds, [1, 2]).sum())
    assert 8 <= n_edge <= 30  # edges do not crowd out the surfaces
    # more anchors than vertices: the first n; a tiny budget still works
    many = np.column_stack([np.linspace(-0.4, 0.4, 60), np.zeros(60), np.full(60, 0.5)])
    assert np.array_equal(seg.sample_terrain_vertices(center, 1.0, 16, priority_points=many), many[:16])
    assert seg.sample_terrain_vertices(center, 1.0, 3).shape == (3, 3)
    # a flat floor: a plain spread under the body, padded even when the grid is coarser than the radius
    flat = segment_terrain(Heightfield.flat(half=3.0, dx=0.25))
    f, fk = flat.sample_terrain_vertices(np.array([0.2, 0.3]), 1.2, 48, return_kinds=True)
    assert f.shape == (48, 3) and np.allclose(f[:, 2], 0.0) and set(fk.tolist()) <= {5, 6}
    assert pdist(f).min() > 1e-3 and np.all(np.linalg.norm(f[:, :2] - [0.2, 0.3], axis=1) <= 1.2 + 1e-9)
    tiny = segment_terrain(Heightfield.flat(half=1.0, dx=1.0))
    g = tiny.sample_terrain_vertices(np.zeros(3), 1.2, 48)
    assert g.shape == (48, 3) and pdist(g).min() > 1e-3


def _feet_motion(left: np.ndarray, right: np.ndarray, fps: float = 30.0) -> SimpleNamespace:
    names = ("left_foot", "right_foot")
    return SimpleNamespace(fps=fps, positions=np.stack([left, right], axis=1), index=names.index)


def test_audit_finds_a_human_inside_its_slope_and_passes_a_consistent_one():
    h, xs, ys = _grid()
    ang = np.radians(30.0)
    h[:, np.abs(ys) <= 0.5 + 1e-9] = (np.clip(xs + 0.6, 0.0, 1.2) * np.tan(ang))[:, None]
    t = _terrain(h, xs, ys)
    seg = segment_terrain(t)
    n = np.array([-np.sin(ang), 0.0, np.cos(ang)])
    ankle = 0.12
    frames = 40
    on_floor = np.tile([-1.5, 0.0, ankle], (frames, 1))
    base = np.array([0.0, 0.0, 0.6 * np.tan(ang)])  # a point of the slope, far from its edges
    good = _feet_motion(on_floor, np.tile(base + ankle * n, (frames, 1)))
    a = audit_human_terrain_misfit(good, t, ankle, seg)
    assert a["floor"]["n"] == frames and a["slope"]["n"] == frames and a["flat_top"]["n"] == 0
    assert abs(a["floor"]["p50_mm"]) < 1e-6 and abs(a["slope"]["p50_mm"]) < 1e-6
    assert a["slope"]["pct_deeper_3cm"] == 0.0 and not a["flagged"]
    # the same stance with the ankle 9 cm closer to the slope than a foot allows (the hhtools slope fault)
    deep = base + (ankle - 0.09) * n
    bad = _feet_motion(on_floor, np.tile(deep, (frames, 1)))
    b = audit_human_terrain_misfit(bad, t, ankle)
    assert b["slope"]["p50_mm"] == pytest.approx(-90.0, abs=1e-6) and b["slope"]["p1_mm"] == pytest.approx(-90.0)
    assert b["slope"]["pct_deeper_3cm"] == 100.0 and b["non_floor_pct_deeper_3cm"] == 100.0 and b["flagged"]
    assert abs(b["floor"]["p50_mm"]) < 1e-6 and b["floor"]["pct_deeper_3cm"] == 0.0
    # a moving foot is no stance; a slow foot high in the air is not counted either
    moving = on_floor + np.linspace(0, 2.0, frames)[:, None] * [1.0, 0.0, 0.0]
    c = audit_human_terrain_misfit(_feet_motion(moving, on_floor + [0, 0, 0.5]), t, ankle, seg)
    assert c["floor"]["n"] == 0 and c["slope"]["n"] == 0 and not c["flagged"]
    # a stance at a box rim is an edge, on the box a flat top
    box = _box()
    d = audit_human_terrain_misfit(
        _feet_motion(np.tile([0.49, 0.0, 0.5 + ankle], (frames, 1)), np.tile([0.0, 0.0, 0.5 + ankle], (frames, 1))),
        box,
        ankle,
    )
    assert d["edge"]["n"] == frames and d["flat_top"]["n"] == frames and abs(d["flat_top"]["p50_mm"]) < 1e-6


def _real_terrains() -> list:
    from emr.datasets import parc_ms

    root = parc_ms.default_parkour_dir()
    if not (root.is_dir() and any(root.glob("*/*.pkl"))):
        return []
    return [parc_ms.load_parkour_clip(c, fps=30) for c in ("PKO010_斜面跑酷_04_", "PKO003_长方形越障_高_10_")]


def test_real_clips_segment_into_their_obstacles():
    clips = _real_terrains()
    if not clips:
        pytest.skip("hhtools parkour mocap not downloaded")
    slope_clip, box_clip = clips
    for clip in clips:
        t0 = time.perf_counter()
        seg = segment_terrain(clip.terrain)
        assert time.perf_counter() - t0 < 0.5
        _check_frames(seg)
        assert len(_by_kind(seg, "floor")) == 1 and len(seg.convex_edges) > 200 and len(seg.corners) >= 4
    seg = segment_terrain(slope_clip.terrain)
    slopes = [p for p in _by_kind(seg, "slope") if p.area > 0.1]
    ramps = [p for p in slopes if p.tilt_deg < 45.0]  # the wedges of the slope course, and their steep backs
    assert len(ramps) >= 4 and all(30.0 < p.tilt_deg < 40.0 for p in ramps)
    assert all(50.0 < p.tilt_deg < 60.0 and p.normal[2] >= WALL_NZ for p in slopes if p not in ramps)
    seg = segment_terrain(box_clip.terrain)
    tops = _by_kind(seg, "support")
    assert len(tops) == 1 and tops[0].tilt_deg < 1.0 and not _by_kind(seg, "slope")
    assert tops[0].offset == pytest.approx(clip.terrain.hf.max(), abs=5e-3)
    # the slope clip's own fault: its stance on the slopes is inside them
    from emr.tasks.parkour.contacts import stance_ankle_height

    a = audit_human_terrain_misfit(
        slope_clip.motion, slope_clip.terrain, stance_ankle_height(slope_clip.motion, slope_clip.terrain)
    )
    assert a["flagged"] and a["slope"]["pct_deeper_3cm"] > 40.0 and a["slope"]["p50_mm"] < -50.0
    assert abs(a["floor"]["p50_mm"]) < 6.0 and a["floor"]["pct_deeper_3cm"] < 2.0


# ---- surface normals, curved ramps and the foot's sole on them


def _quarter_pipe(radius: float = 1.2, top_deg: float = 80.0) -> Heightfield:
    """A quarter pipe rising along y from y = -1 (a circle of ``radius`` up to ``top_deg``), then a level top."""
    h, xs, ys = _grid(41, 101)
    run = radius * np.sin(np.radians(top_deg))
    s = np.clip(ys + 1.0, 0.0, run)
    h[:] = (radius - np.sqrt(radius**2 - s**2))[None, :]
    return _terrain(h, xs, ys)


def test_surface_normal_is_the_triangle_normal_under_the_point():
    h, xs, ys = _grid()
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    h[:] = 0.3 * gx - 0.2 * gy  # a tilted plane: one normal everywhere
    t = _terrain(h, xs, ys)
    xy = np.random.default_rng(0).uniform(-1.5, 1.5, (50, 2))
    want = np.array([-0.3, 0.2, 1.0]) / np.linalg.norm([-0.3, 0.2, 1.0])
    assert np.allclose(t.normal(xy), want, atol=1e-12) and t.normal(xy[0]).shape == (3,)
    # on a box: level on the top and the floor, the riser's own tilt in the cell beside the top
    box = _box(height=0.5)
    n = box.normal(np.array([[0.0, 0.0], [1.5, 0.0], [0.52, 0.0]]))
    assert np.allclose(n[:2], [0.0, 0.0, 1.0]) and n[2, 0] == pytest.approx(0.5 / np.hypot(0.5, 0.05))
    # NumPy and JAX agree
    jnp = pytest.importorskip("jax.numpy")
    hf_j = jnp.asarray(box.hf)
    meta = jnp.asarray([box.min_point[0], box.min_point[1], box.dx, box.shape[0], box.shape[1]])
    pts = np.random.default_rng(1).uniform(-1.0, 1.0, (40, 2))
    meta_np = np.array([box.min_point[0], box.min_point[1], box.dx, box.shape[0], box.shape[1]])
    assert np.allclose(np.asarray(surface_normal(jnp, jnp.asarray(pts), hf_j, meta)),
                       surface_normal(np, pts, box.hf, meta_np), atol=1e-6)  # fmt: skip


def test_curved_ramp_is_slope_bands_up_to_the_wall_limit_and_a_riser_stays_a_wall():
    seg = segment_terrain(_quarter_pipe())
    _check_frames(seg)
    slopes = _by_kind(seg, "slope")
    # the part steeper than the 50 deg limit of a support is still a slope where it is smooth, in planar bands
    # (none a beam: a band falls across its length), up to the wall limit; past it, the top is a wall
    assert any(50.0 < p.tilt_deg < 72.5 for p in slopes) and all(p.normal[2] >= WALL_NZ for p in slopes)
    assert not _by_kind(seg, "beam") and len(slopes) >= 4
    (wall,) = _by_kind(seg, "wall")
    assert np.allclose(wall.normal, [0.0, -1.0, 0.0]) and wall.z_range[1] > 0.8
    centers = seg.cell_centers()
    for p in slopes:  # each band is planar
        assert np.abs(p.signed_distance(centers[p.cells[:, 0], p.cells[:, 1]])).max() < 0.02
    # a step's riser is one tilted cell between two level ones (here 58 deg): a wall, not a ramp
    step = segment_terrain(_box(height=0.08))
    assert len(_by_kind(step, "wall")) == 4 and len(_by_kind(step, "support")) == 1 and not _by_kind(step, "slope")


def _ramp_terrain(deg: float = 36.0) -> Heightfield:
    """Floor, then a planar ramp up along x from x = 0 at ``deg`` to x = 0.8, then a level top."""
    h, xs, ys = _grid()
    h[:] = (np.clip(xs, 0.0, 0.8) * np.tan(np.radians(deg)))[:, None]
    return _terrain(h, xs, ys)


def test_a_standing_foot_bears_under_its_ankle_and_a_pressed_one_on_the_nearest_surface():
    from emr.tasks.parkour.scene import foot_soles

    t, gap, band = _ramp_terrain(), 0.09, 0.06
    tan = np.tan(np.radians(36.0))
    # on the slope, the ankle its stance height above it (vertically) and 5 cm inside it: the sole is on the
    # vertical through the ankle, not on the slope normal (uphill of it)
    a = np.array([[0.4, 0.0, 0.4 * tan + gap], [0.4, 0.0, 0.4 * tan - 0.05]])
    sole, clear, stand = foot_soles(a, t, gap, band)
    assert stand.all() and np.allclose(sole[:, :2], a[:, :2]) and np.allclose(sole[:, 2], 0.4 * tan)
    assert clear[0] == pytest.approx(0.0, abs=1e-9) and clear[1] < -0.05
    # on the floor 2 cm before the ramp's foot, with the forefoot over it: on the floor
    sole, clear, stand = foot_soles(np.array([[-0.02, 0.0, gap]]), t, gap, band)
    assert stand[0] and sole[0, 2] == pytest.approx(0.0) and clear[0] == pytest.approx(0.0, abs=1e-9)
    # beside a box, pressed against its side half-way up: the sole is on the side, not on the floor below
    box = _box(height=0.5)
    sole, _, stand = foot_soles(np.array([[0.6, 0.0, 0.25]]), box, gap, band)
    assert not stand[0] and sole[0, 0] == pytest.approx(0.525, abs=0.03) and sole[0, 2] == pytest.approx(0.25, abs=0.03)
    # over the box's rim, the heel out over the floor: the sole bears on the rim
    sole, _, stand = foot_soles(np.array([[0.56, 0.0, 0.5 + 0.06]]), box, gap, band)
    assert not stand[0] and sole[0, 0] == pytest.approx(0.5, abs=0.03) and sole[0, 2] == pytest.approx(0.5, abs=0.03)


def _foot_episode(terrain: Heightfield, ankle: np.ndarray, shin: np.ndarray, pelvis: np.ndarray | None = None):
    """The scene's foot episode of a fixed ankle and shin over 12 frames (left foot, terrain scale 1)."""
    from emr.tasks.parkour.config import SceneSpec
    from emr.tasks.parkour.scene import _episode

    n = 12
    cp = np.tile(np.asarray(ankle, dtype=np.float64), (n, 1))
    up = np.tile(np.asarray(shin, dtype=np.float64) / np.linalg.norm(shin), (n, 1))
    hinge = np.tile(np.cross(up[0], [0.0, 0.0, 1.0]) if abs(up[0, 2]) < 0.99 else [0.0, 1.0, 0.0], (n, 1))
    pel = None if pelvis is None else np.tile(np.asarray(pelvis, dtype=np.float64), (n, 1))
    seg = segment_terrain(terrain)
    ep = _episode(0, 0, n, cp, up, hinge, seg, 1.0, 0.09, SceneSpec(), pel, 0.35)
    return ep, seg


def test_a_foot_on_a_steep_ramp_is_on_its_band_and_a_wall_needs_a_push_and_no_dangling():
    qp = _quarter_pipe()
    # on the quarter pipe where it is 60 deg steep, the sole pressed on it: a slope contact with that band's normal
    s = 1.2 * np.sin(np.radians(60.0))
    surf = np.array([0.0, -1.0 + s, 1.2 - 1.2 * np.cos(np.radians(60.0))])
    n60 = np.array([0.0, -np.sin(np.radians(60.0)), np.cos(np.radians(60.0))])
    ep, seg = _foot_episode(qp, surf + 0.08 * n60, n60 + np.array([0.0, 0.0, 0.6]))
    assert ep is not None and seg.patches[ep.patch_id].kind == "slope"
    assert ep.normal[2] >= WALL_NZ and np.degrees(np.arccos(ep.normal @ n60)) < 8.0
    # a box's side: the shin pushing into it is a wall contact; a shin along it is not; nor a foot that dangles
    # below a body sitting on the top
    box = _box(height=0.8)
    ankle = np.array([0.6, 0.0, 0.4])
    ep, seg = _foot_episode(box, ankle, [1.0, 0.0, 0.3])
    assert ep is not None and seg.patches[ep.patch_id].kind == "wall" and np.allclose(ep.normal, [1.0, 0.0, 0.0])
    assert _foot_episode(box, ankle, [0.1, 0.0, 1.0])[0] is None
    assert _foot_episode(box, ankle, [1.0, 0.0, 0.3], pelvis=[0.35, 0.0, 0.95])[0] is None
    # and on the floor beside a ramp, the foot is on the floor, at its ankle
    ep, seg = _foot_episode(_ramp_terrain(), [-0.03, 0.0, 0.09], [0.0, 0.0, 1.0])
    assert seg.patches[ep.patch_id].kind == "floor" and np.allclose(ep.point, [-0.03, 0.0, 0.0], atol=1e-9)


def test_a_sole_on_a_curved_ramp_spans_its_bands_but_not_a_crest():
    from emr.tasks.parkour.anchors import _bears

    qp = _quarter_pipe()
    seg = segment_terrain(qp)
    s = 1.2 * np.sin(np.radians(45.0))
    band = seg.patches[int(seg.patch_at_xy(np.array([[0.0, -1.0 + s]]))[0])]
    assert band.kind == "slope"
    xy = np.array([0.0, band.bounds_2d[1][1] - 0.03])  # 3 cm below the band's upper edge
    above = seg.patches[int(seg.patch_at_xy(np.array([[0.0, band.bounds_2d[1][1] + 0.03]]))[0])]
    assert above.kind == "slope" and above.tilt_deg > band.tilt_deg + 4.0  # the next band, steeper
    up_ramp = np.array([0.0, band.normal[2], -band.normal[1]])  # up the fall line, in the band's plane
    c = band.project(np.array([xy[0], xy[1], float(qp.height(xy[None])[0])]))
    # a 24 cm sole up the fall line with its centre on the band: its toe reaches into the next band
    off = np.array([[-0.08, 0.04], [-0.08, -0.04], [0.16, 0.04], [0.16, -0.04], [0.04, 0.0]])
    lat = np.cross(band.normal, up_ramp)
    pts = c + off[:, :1] * up_ramp + off[:, 1:] * lat
    assert not band.contains(pts, -0.005).all() and _bears(band, qp, pts, -0.005).all()
    # a wedge's crest: a sole over it does not bear on the slope
    t = _ramp_terrain()
    sseg = segment_terrain(t)
    (slope,) = [p for p in sseg.patches if p.kind == "slope"]
    f = np.array([np.cos(np.radians(36.0)), 0.0, np.sin(np.radians(36.0))])
    c = slope.project(np.array([0.75, 0.0, 0.75 * np.tan(np.radians(36.0))]))
    pts = c + off[:, :1] * f + off[:, 1:] * np.array([0.0, 1.0, 0.0])
    assert not _bears(slope, t, pts, -0.005).all()


def test_pack_fast_terrain_and_hybrid_sdf_match_exact_in_f32_and_f64():
    jnp = pytest.importorskip("jax.numpy")
    from emr.solvers import enable_x64

    enable_x64()
    t = _box_terrain()
    hts, meta, is_planar, hf_max1, hf_max2 = pack_fast_terrain(t, shape=(64, 64), window=2)
    assert hts.shape == (64, 64) and hf_max1.dtype == np.float32 and hf_max2.dtype == np.float32
    assert is_planar.shape == (64, 64) and is_planar.dtype == bool
    assert hf_max1.shape == (64, 64) and hf_max2.shape == (64, 64)
    # Interior floor cell is planar; box rim cell is non-planar
    assert bool(is_planar[4, 4]) and not bool(is_planar[15, 15])
    # Flat fallback when terrain is None
    hts0, _, pl0, _, _ = pack_fast_terrain(None, shape=(64, 64))
    assert hts0.max() == 0.0 and bool(pl0[:40, :40].all())

    rng = np.random.default_rng(7)
    pts = np.column_stack([rng.uniform(-0.8, 0.8, 300), rng.uniform(-0.8, 0.8, 300), rng.uniform(-0.05, 0.65, 300)])
    phi_ref, g_ref = t.sdf(pts, window=2)

    # Exact 2x2 narrow-phase agrees with brute/window-2 SDF inside its 1-cell half-width (dx=0.05 -> 0.024 m)
    for dt, atol in ((jnp.float64, 1e-9), (jnp.float32, 2e-5)):
        p_j = jnp.asarray(pts, dtype=dt)
        phi2, g2 = terrain_sdf_2x2(jnp, p_j, jnp.asarray(hts, dtype=dt), jnp.asarray(meta, dtype=dt))
        assert phi2.dtype == dt and g2.dtype == dt
        near = np.abs(phi_ref) < 0.024
        assert near.sum() > 20
        assert np.allclose(np.asarray(phi2)[near], phi_ref[near], atol=atol)

    # Hybrid SDF preserves float32 dtype, matches exact SDF near surface, and prioritizes penetrating points
    # over floating large-radius spheres when k_exact < P.
    p32 = jnp.asarray(pts, dtype=jnp.float32)
    h32, m32 = jnp.asarray(hts, dtype=jnp.float32), jnp.asarray(meta, dtype=jnp.float32)
    pl_j, hm2 = jnp.asarray(is_planar), jnp.asarray(hf_max2, dtype=jnp.float32)
    phi_h, g_h = hybrid_terrain_sdf(p32, h32, m32, pl_j, hm2, k_exact=128, reach=0.04, exact_window=0)
    assert phi_h.dtype == jnp.float32 and g_h.dtype == jnp.float32
    near = np.abs(phi_ref) < 0.024
    assert np.allclose(np.asarray(phi_h)[near], phi_ref[near], atol=2e-4)
    assert np.allclose(np.linalg.norm(np.asarray(g_h), axis=-1), 1.0, atol=1e-4)

    # Priority test: 1 penetrating point inside box wall + 10 floating r=0.15 spheres beside wall, with k_exact=2
    p_pen = np.array([[-0.24, -0.20, 0.45]])  # dz = -0.05 inside box rim
    p_flt = np.tile(np.array([[-0.30, -0.20, 0.56]]), (10, 1))
    p_mix = jnp.asarray(np.vstack([p_flt, p_pen]), dtype=jnp.float32)
    r_mix = jnp.asarray([0.15] * 10 + [0.0], dtype=jnp.float32)
    phi_m, _ = hybrid_terrain_sdf(p_mix, h32, m32, pl_j, hm2, k_exact=2, reach=0.04, exact_window=0, radii=r_mix)
    ref_pen = float(t.sdf(p_pen, window=2)[0][0])
    assert abs(float(phi_m[-1]) - ref_pen) < 1e-4
