"""Certified shortcuts (extreme_motion_retargeting.geometry.certified) give the exact code's answers.

Distance bounds must bracket the exact distance; the contact mask and Eq. 18 built on them
must equal the plain exact computations (``EMR_CERTIFIED_GEOMETRY=0``) bit for bit, for
watertight and open meshes, with the winding-number branch forced to each of its paths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest
import trimesh

from extreme_motion_retargeting.contact.sources import ProximityContact
from extreme_motion_retargeting.eval.metrics import penetration_per_frame
from extreme_motion_retargeting.geometry import certified as C
from extreme_motion_retargeting.geometry import mesh as M


def _sphere() -> trimesh.Trimesh:
    return trimesh.creation.icosphere(subdivisions=3, radius=0.02)


def _open_box() -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=(0.04, 0.03, 0.02))
    keep = box.face_normals[:, 2] < 0.9
    out = trimesh.Trimesh(box.vertices, box.faces[keep], process=False)
    assert not out.is_watertight
    return out


def _leaky_sphere() -> trimesh.Trimesh:
    s = _sphere()
    out = trimesh.Trimesh(s.vertices, s.faces[s.triangles_center[:, 2] < 0.012], process=False)
    assert not out.is_watertight
    return out


MESHES = {"sphere": _sphere, "open_box": _open_box, "leaky_sphere": _leaky_sphere}


def _points(m: trimesh.Trimesh, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Uniform points around the mesh plus points just off the surface on both sides, at
    distances straddling the 4.5 mm GRAB threshold and the bound's cover radius."""
    rng = np.random.default_rng(seed)
    lo, hi = m.bounds
    box = rng.uniform(lo - 0.01, hi + 0.01, size=(n, 3))
    surf, fi = trimesh.sample.sample_surface(m, n // 4, seed=seed)
    offs = [-6e-3, -4.6e-3, -4.4e-3, -1e-3, -1e-5, 0.0, 1e-5, 2e-4, 1e-3, 4.4e-3, 4.5e-3, 4.6e-3, 6e-3]
    near = np.concatenate([surf + m.face_normals[fi] * d for d in offs])
    return np.concatenate([box, near])


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("EMR_GEOMETRY_CACHE", str(tmp_path / "geometry"))
    monkeypatch.setenv("EMR_GEOMETRY_DEVICE", "cpu")
    monkeypatch.setattr(C, "CERT_MIN_FACES", 0)
    C._BRUTE_PAIRS.clear()
    M._REGION_CACHE.clear()
    C._BOUNDS_CACHE.clear()
    C._CAP_CACHE.clear()
    C._CHAIN_CACHE.clear()


@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("edge", [5e-4, 2e-3])
def test_distance_bounds_bracket_exact(name, edge):
    m = MESHES[name]()
    pts = _points(m)
    exact, _, _ = M.point_mesh_distance(pts, m.vertices, m.faces)
    sb = C.SurfaceBounds.build(m.vertices, m.faces, edge)
    lower, upper = sb.bounds(pts)
    assert sb.cover <= edge / np.sqrt(3.0) + 1e-12
    assert (lower <= exact).all() and (exact <= upper).all()
    # The bounds are tight: within the cover radius (plus the tolerance) of each other.
    assert (upper - lower <= sb.cover + 2 * (C.DIST_TOL + sb.slack) + 1e-15).all()
    assert sb.slack < 1e-7


def test_surface_bounds_disk_cache_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(C, "DISK_MIN_FACES", 0)
    m = _sphere()
    first = C.surface_bounds(m)
    assert list((tmp_path / "geometry").glob("surface_bounds_*.npz"))
    C._BOUNDS_CACHE.clear()
    again = C.surface_bounds(m)
    assert again is not first
    np.testing.assert_array_equal(again.samples, first.samples)
    assert (again.cover, again.slack) == (first.cover, first.slack)
    pts = _points(m, seed=2)
    for x, y in zip(again.bounds(pts), first.bounds(pts), strict=True):
        np.testing.assert_array_equal(x, y)


@dataclass
class _Hand:
    """The parts of a HumanHandSequence that ProximityContact reads."""

    vertices: np.ndarray

    @property
    def num_frames(self) -> int:
        return self.vertices.shape[0]

    @property
    def num_vertices(self) -> int:
        return self.vertices.shape[1]


def _rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("min_pairs", [None, 0, 1 << 14])
def test_contact_mask_equals_thresholded_signed_distance(monkeypatch, name, min_pairs):
    """Every vertex decision equals ``signed_distance <= 4.5 mm``; ``min_pairs`` forces the
    winding-number branch per chunk (default: brute force on these small meshes; 0: region
    grid everywhere; 2^14: region grid for full chunks, brute force for the last one)."""
    if min_pairs is not None:
        monkeypatch.setattr(M, "_REGION_MIN_PAIRS", min_pairs)
    monkeypatch.setattr("extreme_motion_retargeting.contact.sources._QUERY_CHUNK", 512)
    m = MESHES[name]()
    rng = np.random.default_rng(3)
    T = 6
    poses = np.repeat(np.eye(4)[None], T, axis=0)
    for t in range(T):
        poses[t, :3, :3] = _rotation(rng)
        poses[t, :3, 3] = rng.normal(scale=0.05, size=3)
    local = _points(m, n=800, seed=0)[:1400]
    world = np.stack([local @ poses[t, :3, :3].T + poses[t, :3, 3] for t in range(T)])
    src = ProximityContact.grab(m, poses)
    hand = _Hand(world)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    ref = src.vertex_weights(hand)
    np.testing.assert_array_equal(ref, (src.signed_distance(hand) <= src.threshold).astype(float))
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    got = src.vertex_weights(hand)
    np.testing.assert_array_equal(got, ref)
    assert 0 < ref.sum() < ref.size


@pytest.mark.parametrize("name", list(MESHES))
@pytest.mark.parametrize("min_pairs", [None, 0])
def test_penetration_equals_exact(monkeypatch, name, min_pairs):
    """Eq. 18 per frame equals the exact version bit for bit (deep, shallow and no-contact frames)."""
    if min_pairs is not None:
        monkeypatch.setattr(M, "_REGION_MIN_PAIRS", min_pairs)
    m = MESHES[name]()
    rng = np.random.default_rng(5)
    T, ns = 8, 600
    surf, fi = trimesh.sample.sample_surface(m, ns, seed=1)
    frames = []
    for t in range(T):
        depth = [0.0, -2e-3, 1e-4, 3e-3, 1e-2, 6e-3, -1e-4, 2e-2][t]  # > 0: moved inward along -normal
        frames.append(surf - m.face_normals[fi] * depth + rng.normal(scale=1e-3, size=(ns, 3)))
    surface_world = np.stack(frames)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    ref = penetration_per_frame(surface_world, m)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    got = penetration_per_frame(surface_world, m)
    np.testing.assert_array_equal(got, ref)
    assert (ref > 0).any()


def _flipped_patch() -> trimesh.Trimesh:
    """Leaky sphere with a third of its faces flipped (inconsistent orientation, boundary
    edges with net multiplicity 2)."""
    m = _leaky_sphere()
    f = np.asarray(m.faces).copy()
    f[::3] = f[::3, ::-1]
    return trimesh.Trimesh(m.vertices, f, process=False)


@pytest.mark.parametrize("make", [_open_box, _leaky_sphere, _flipped_patch, _sphere])
def test_winding_cap_matches_brute_force_outside_box(make):
    m = make()
    cap = C.WindingCap(m.vertices, m.faces)
    rng = np.random.default_rng(7)
    lo, hi = m.bounds
    pts = rng.uniform(lo - 0.02, hi + 0.02, size=(6000, 3))
    # Points just outside each face of the box, where the cap is closest to them.
    for ax in range(3):
        for side, val in ((-1, lo[ax]), (1, hi[ax])):
            q = rng.uniform(lo, hi, size=(300, 3))
            q[:, ax] = val + side * rng.uniform(1e-6, 2e-3, size=300)
            pts = np.concatenate([pts, q])
    out = cap.outside_box(pts)
    assert out.sum() > 1000
    ref = M._winding_number_np(pts[out], m.vertices, m.faces) > 0.5
    dec = cap.decide(pts[out])
    assert (dec >= 0).all()
    np.testing.assert_array_equal(dec == 1, ref)
    # exact_winding_inside (cap outside the box, exact sum inside) equals the brute force everywhere.
    np.testing.assert_array_equal(C.exact_winding_inside(pts, m), M._winding_number_np(pts, m.vertices, m.faces) > 0.5)


@pytest.mark.parametrize("name", list(MESHES))
def test_mesh_query_ball_distance_identical(monkeypatch, name):
    """Eq. 17 / 18 distances: the centroid-ball candidates give the full scan's values exactly."""
    from extreme_motion_retargeting.eval.metrics import _MeshQuery

    m = MESHES[name]()
    pts = _points(m, n=2000, seed=11)
    q = _MeshQuery(np.asarray(m.vertices), np.asarray(m.faces))
    ub = q.upper_bound(pts)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    ref = q.distance(pts, ub)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    np.testing.assert_array_equal(q.distance(pts, ub), ref)
    exact, _, _ = M.point_mesh_distance(pts, m.vertices, m.faces)
    np.testing.assert_allclose(ref, exact, rtol=0, atol=1e-15)


def test_distance_bounds_with_reach():
    m = _open_box()
    pts = _points(m, seed=4)
    exact, _, _ = M.point_mesh_distance(pts, m.vertices, m.faces)
    sb = C.SurfaceBounds.build(m.vertices, m.faces)
    reach = 4.5e-3 + sb.cover + 1e-6
    lower, upper = sb.bounds(pts, reach=reach)
    assert (lower <= exact).all() and (exact <= upper).all()
    far = ~np.isfinite(upper)
    assert far.any() and (lower[far] > 4.5e-3).all()


@pytest.mark.parametrize("make", [_open_box, _leaky_sphere, _flipped_patch])
def test_chain_regions_match_brute_force(make):
    """Inside the box: region points and band points joined by a checked segment get the exact
    sum's answer; most points are certified."""
    m = make()
    pts = _points(m, n=3000, seed=9)
    ref = M._winding_number_np(pts, m.vertices, m.faces) > 0.5
    cap = C.winding_cap(m)
    inner = ~cap.outside_box(pts)
    dec = C.chain_regions(m).decide(pts[inner], cap)
    ok = dec >= 0
    np.testing.assert_array_equal(dec[ok] == 1, ref[inner][ok])
    assert ok.mean() > 0.8
    np.testing.assert_array_equal(C.exact_winding_inside(pts, m), ref)


def test_small_mesh_switches_after_budget(monkeypatch):
    """Below CERT_MIN_FACES the plain sum runs until LAZY_PAIRS pairs were spent, then the cap and
    chain regions take over; the answers never change."""
    monkeypatch.setattr(C, "CERT_MIN_FACES", 10**9)
    monkeypatch.setattr(C, "_CHAIN_SMALL", {})  # no grid of an equal mesh built by another test
    m = _leaky_sphere()
    pts = _points(m, n=1000, seed=13)
    ref = M._winding_number_np(pts, m.vertices, m.faces) > 0.5
    monkeypatch.setattr(C, "LAZY_PAIRS", 2 * len(pts) * len(m.faces))
    for i in range(4):
        np.testing.assert_array_equal(C.exact_winding_inside(pts, m), ref)
        assert (m in C._CHAIN_CACHE) == (i >= 2)


def test_contact_mask_follows_trimesh_distance_on_fine_mesh(monkeypatch):
    """trimesh's closest_point overestimates the distance by up to a few micrometres on fine
    meshes (tolerances in its per-triangle routine, tie rule); the mask must follow trimesh, not
    the exact distance, for vertices right at the 4.5 mm threshold."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=0.03)
    rng = np.random.default_rng(21)
    surf, fi = trimesh.sample.sample_surface(m, 4000, seed=3)
    offs = 4.5e-3 + rng.uniform(-5e-6, 5e-6, size=len(surf))
    local = surf + m.face_normals[fi] * offs[:, None]
    src = ProximityContact.grab(m, None)
    hand = _Hand(local[None])
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "0")
    ref = src.vertex_weights(hand)
    monkeypatch.setenv("EMR_CERTIFIED_GEOMETRY", "1")
    np.testing.assert_array_equal(src.vertex_weights(hand), ref)
    exact, _, _ = M.point_mesh_distance(local, m.vertices, m.faces)
    assert 0 < ref.sum() < ref.size and (exact <= 4.5e-3).sum() >= ref.sum()


@pytest.mark.parametrize("name", list(MESHES))
def test_upper_grid_bounds_distance(name):
    from extreme_motion_retargeting.eval.metrics import _MeshQuery

    m = MESHES[name]()
    q = _MeshQuery(np.asarray(m.vertices), np.asarray(m.faces))
    grid = C.UpperGrid.build(lambda c: q.upper_bound(c, k=1), *m.bounds, pitch=3e-3)
    rng = np.random.default_rng(17)
    pts = rng.uniform(*m.bounds, size=(5000, 3))
    pts = np.concatenate([pts, m.bounds])  # box corners, incl. the upper faces
    exact, _, _ = M.point_mesh_distance(pts, m.vertices, m.faces)
    ub = grid(pts)
    assert np.isfinite(ub).all() and (exact <= ub).all()
    assert (q.distance(pts) <= ub).all()


# --------------------------------------------------------------------------- bounded subdivision
def _trough() -> trimesh.Trimesh:
    """Open half-tube 0.2 m long and 10 mm wide: its boundary cap is a few 0.2 m long slivers,
    the shape whose uniform subdivision exploded on open OakInk2 meshes."""
    tube = trimesh.creation.cylinder(radius=0.005, height=0.2, sections=16)
    keep = (np.abs(tube.face_normals[:, 2]) < 0.5) & (tube.triangles_center[:, 1] > 0)
    out = trimesh.Trimesh(tube.vertices, tube.faces[keep], process=False)
    out.remove_unreferenced_vertices()
    assert not out.is_watertight
    return out


def test_surface_cover_points_is_trimesh_below_budget():
    m = _open_box()
    pts, used, edge = M.surface_cover_points(m.vertices, m.faces, 2e-3)
    sub_v, sub_f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=2e-3)
    np.testing.assert_array_equal(pts, sub_v)
    np.testing.assert_array_equal(used, np.unique(sub_f))
    t = np.asarray(sub_v)[sub_f]
    assert edge == max(float(np.linalg.norm(t[:, i] - t[:, (i + 1) % 3], axis=1).max()) for i in range(3))


def test_surface_cover_points_grid_covers_slivers_cheaply():
    """Above the budget: every surface point lies within edge / sqrt(3) of a returned point, with
    far fewer points than uniform subdivision's triangles on the sliver-heavy cap."""
    from scipy.spatial import cKDTree

    m = _trough()
    cap = C.winding_cap(m)
    assert len(cap.cap_faces)
    verts, faces = cap.cap_vertices, np.concatenate([m.faces, cap.cap_faces])
    e = 0.5e-3
    uniform = M.uniform_subdivision_faces(verts, faces, e)
    pts, used, edge = M.surface_cover_points(verts, faces, e, budget=0)
    assert edge == e
    assert len(pts) < uniform / 20
    surf = trimesh.Trimesh(verts, faces, process=False)
    q, _ = trimesh.sample.sample_surface(surf, 20000, seed=3)
    q = np.concatenate([q, verts[faces].mean(axis=1), 0.5 * (verts[faces[:, 0]] + verts[faces[:, 1]])])
    d, _ = cKDTree(pts[used]).query(q)
    assert d.max() <= e / np.sqrt(3.0) + 1e-12


@pytest.mark.parametrize("make", [_trough, _open_box, _leaky_sphere])
def test_region_grids_on_the_grid_path_match_brute_force(monkeypatch, make):
    """With every subdivision forced onto the grid path, the chain regions, the open-mesh region
    grid and the certified inside test still give the exact sum's answers."""
    monkeypatch.setattr(M, "SUBDIVIDE_FACE_BUDGET", 0)
    m = make()
    pts = _points(m, n=3000, seed=21)
    ref = M._winding_number_np(pts, m.vertices, m.faces) > 0.5
    cap = C.winding_cap(m)
    inner = ~cap.outside_box(pts)
    dec = C.chain_regions(m).decide(pts[inner], cap)
    ok = dec >= 0
    np.testing.assert_array_equal(dec[ok] == 1, ref[inner][ok])
    assert ok.mean() > 0.5
    np.testing.assert_array_equal(C.exact_winding_inside(pts, m), ref)
    np.testing.assert_array_equal(M.winding_inside_path(pts, m, "regions"), ref)


def _rows(points: np.ndarray) -> np.ndarray:
    return np.unique(np.asarray(points, np.float64).reshape(-1, 3), axis=0)


def test_surface_cover_batches_give_the_same_points():
    """Batches of faces yield the same set of points as the whole mesh at once, on both branches
    (subdivision below the budget, grids above it), and so the same shell and region voxels."""
    m = _open_box()
    for budget in (None, 0):
        whole, used, edge = M.surface_cover_points(m.vertices, m.faces, 2e-3, budget=budget)
        parts = list(M.surface_cover_batches(m.vertices, m.faces, 2e-3, budget=budget, batch=64))
        assert len(parts) > 3
        np.testing.assert_array_equal(_rows(np.concatenate([p for p, _, _ in parts])), _rows(whole))
        np.testing.assert_array_equal(_rows(np.concatenate([p[u] for p, u, _ in parts])), _rows(whole[used]))
        assert max(e for _, _, e in parts) == edge
    one = list(M.surface_cover_batches(m.vertices, m.faces, 2e-3))
    assert len(one) == 1
    np.testing.assert_array_equal(_rows(one[0][0]), _rows(M.surface_cover_points(m.vertices, m.faces, 2e-3)[0]))
    pts, edge = M.surface_cover_set(m.vertices, m.faces, 2e-3)
    whole, used, e = M.surface_cover_points(m.vertices, m.faces, 2e-3)
    np.testing.assert_array_equal(_rows(pts), _rows(whole[used]))
    assert edge == e
    verts, faces = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    ref = M._WindingRegions(verts, faces)
    old = M.COVER_BATCH
    try:
        M.COVER_BATCH = 256
        small = M._WindingRegions(verts, faces)
    finally:
        M.COVER_BATCH = old
    np.testing.assert_array_equal(small.labels, ref.labels)
    np.testing.assert_array_equal(small.side, ref.side)
    # the certified structures: the same samples and the same chain regions from small batches
    cap = C.winding_cap(m)
    sb, cr = C.SurfaceBounds.build(verts, faces), C.ChainRegions.build(m, cap)
    whole, used, e = M.surface_cover_points(verts, faces, C.SAMPLE_EDGE, max_iter=64)
    np.testing.assert_array_equal(_rows(sb._origin + sb._offsets.astype(np.float64)),
                                  _rows(whole[used].min(axis=0) + (whole[used] - whole[used].min(axis=0)).astype(np.float32).astype(np.float64)))
    assert sb.cover == e / np.sqrt(3.0)
    try:
        M.COVER_BATCH = 256
        sb2, cr2 = C.SurfaceBounds.build(verts, faces), C.ChainRegions.build(m, cap)
    finally:
        M.COVER_BATCH = old
    np.testing.assert_array_equal(sb2.samples, sb.samples)
    assert (sb2.cover, sb2.slack) == (sb.cover, sb.slack)
    np.testing.assert_array_equal(cr2.labels, cr.labels)
    np.testing.assert_array_equal(cr2.n, cr.n)


def test_chain_band_streamed_equals_collected(monkeypatch) -> None:
    """A mesh on the sampled cover branch (forced here by a zero face budget) marks the band a batch at a
    time; the regions equal those built from all the cover points at once."""
    import numpy as np
    import trimesh

    from extreme_motion_retargeting.geometry import mesh as gm
    from extreme_motion_retargeting.geometry.certified import ChainRegions, winding_cap

    m = trimesh.creation.box(extents=(0.24, 0.34, 0.008))  # a board: long thin triangles
    monkeypatch.setattr(gm, "SUBDIVIDE_FACE_BUDGET", 0)
    monkeypatch.setattr(gm, "COVER_BATCH", 1 << 14)  # many batches
    cap = winding_cap(m)
    a = ChainRegions.build(m, cap).to_npz_dict()
    b = ChainRegions.build(m, cap, stream=False).to_npz_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k
