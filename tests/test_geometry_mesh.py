"""Tests for extreme_motion_retargeting.geometry.mesh, extreme_motion_retargeting.geometry.convex_sdf and
extreme_motion_retargeting.geometry.segments."""

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from extreme_motion_retargeting.geometry.mesh import (
    point_mesh_distance,
    points_inside_mesh,
    sample_surface,
    sample_surface_spacing,
    solid_union,
    voxel_downsample_indices,
    watertight_bodies,
)
from extreme_motion_retargeting.geometry.segments import point_segment_distance, segment_segment_distance
from extreme_motion_retargeting.paths import ASSETS_DIR

MESH_DIR = ASSETS_DIR / "robots" / "sharpa_wave" / "meshes"


@pytest.mark.parametrize(
    "mesh",
    [
        trimesh.creation.icosphere(subdivisions=2, radius=0.05),
        trimesh.creation.box(extents=(0.04, 0.02, 0.01)),
        trimesh.load(MESH_DIR / "DP_HB1_4F.STL", force="mesh"),  # not watertight
    ],
    ids=["sphere", "box", "sharpa_dp"],
)
def test_point_mesh_distance_matches_trimesh(mesh: trimesh.Trimesh) -> None:
    rng = np.random.default_rng(0)
    lo, hi = mesh.bounds
    pts = rng.uniform(lo - 0.02, hi + 0.02, size=(400, 3))
    d, closest, face = point_mesh_distance(pts, mesh.vertices, mesh.faces)
    _, d_ref, _ = trimesh.proximity.closest_point(mesh, pts)
    # trimesh's per-triangle projection is slightly inexact on the tiny sliver triangles of
    # the SHARPA STLs (verified against a constrained QP): ours must never be larger, agree
    # to 1e-9 on almost all points and to 0.05 mm everywhere.
    assert np.all(d <= d_ref + 1e-12)
    assert np.mean(np.abs(d - d_ref) < 1e-9) > 0.9
    np.testing.assert_allclose(d, d_ref, atol=5e-5)
    np.testing.assert_allclose(np.linalg.norm(closest - pts, axis=1), d, atol=1e-12)
    # The closest point lies on the reported face (zero distance to that triangle).
    d_face, _, _ = point_mesh_distance(closest, mesh.vertices, mesh.faces[face[:1]].repeat(1, 0))
    assert d_face[0] < 1e-9


def test_points_inside_mesh_watertight_and_open() -> None:
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    rng = np.random.default_rng(1)
    pts = rng.uniform(-2, 2, size=(2000, 3))
    truth = np.all(np.abs(pts) < 1.0, axis=1)
    margin = np.abs(np.abs(pts).max(axis=1) - 1.0) > 0.05
    assert np.array_equal(points_inside_mesh(pts, box)[margin], truth[margin])
    sphere = trimesh.creation.icosphere(subdivisions=3)
    open_sphere = trimesh.Trimesh(sphere.vertices, sphere.faces[5:], process=False)  # small hole
    assert not open_sphere.is_watertight
    r = np.linalg.norm(pts, axis=1)
    sel = np.abs(r - 1.0) > 0.1
    assert np.array_equal(points_inside_mesh(pts, open_sphere)[sel], (r < 1.0)[sel])


def test_sample_surface_and_spacing() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.02)
    pts, nrm = sample_surface(sphere, 500, seed=0)
    assert pts.shape == (500, 3) and np.allclose(np.linalg.norm(nrm, axis=1), 1.0)
    assert np.all(np.einsum("ij,ij->i", pts, nrm) > 0)  # outward
    pts2, _ = sample_surface(sphere, 500, seed=0)
    assert np.array_equal(pts, pts2)  # deterministic
    p, n = sample_surface_spacing(sphere, 0.002, seed=0)
    cells = np.floor(p / 0.002).astype(int)
    assert len(np.unique(cells, axis=0)) == len(p)  # one sample per voxel
    expected = sphere.area / 0.002**2
    assert 0.5 * expected < len(p) < 3.0 * expected
    idx = voxel_downsample_indices(np.zeros((5, 3)), 0.1)
    assert idx.tolist() == [0]


def test_convex_hull_sdf_cube() -> None:
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    sdf = ConvexHullSDF(corners)
    exact = ConvexHullSDF(corners, exact_outside=True)
    rng = np.random.default_rng(2)
    x = torch.as_tensor(rng.uniform(-2.5, 2.5, size=(3000, 3)))
    a = x.abs()
    inside = (a < 1).all(-1)
    truth_inside = -(1 - a.amax(-1))
    truth_outside = (a - 1).clamp_min(0).norm(dim=-1)
    for f in (sdf, exact):
        assert torch.allclose(f(x)[inside], truth_inside[inside], atol=1e-12)
    assert torch.allclose(exact(x)[~inside], truth_outside[~inside], atol=1e-12)
    # Plane maximum is a lower bound outside.
    assert torch.allclose(sdf(x)[~inside], (a - 1).amax(-1)[~inside], atol=1e-12)
    assert (sdf(x) <= exact(x) + 1e-12).all()
    # Lazy exactness: only points with a bound below `exact_within` are exact.
    lazy = exact.signed_distance(x, exact_within=0.5)
    near = (~inside) & ((a - 1).amax(-1) < 0.5)
    assert torch.allclose(lazy[near], truth_outside[near], atol=1e-12)
    assert (lazy[~near & ~inside] >= 0.5).all()
    # Batched shape and float32.
    assert sdf(x.float().reshape(10, 300, 3)).shape == (10, 300)


@pytest.mark.parametrize(
    "points",
    [
        np.zeros((0, 3)),
        np.random.default_rng(0).normal(size=(3, 3)),
        np.c_[np.random.default_rng(0).normal(size=(20, 2)), np.zeros(20)],
    ],
    ids=["empty", "three_points", "coplanar"],
)
def test_convex_hull_sdf_degenerate(points: np.ndarray) -> None:
    sdf = ConvexHullSDF(points, exact_outside=True)
    assert sdf.is_empty
    out = sdf(torch.zeros(4, 3))
    assert out.shape == (4,) and torch.isinf(out).all()


def test_segment_distances_against_dense_sampling() -> None:
    g = torch.Generator().manual_seed(3)
    p0, p1, q0, q1 = (torch.randn(200, 3, generator=g, dtype=torch.float64) for _ in range(4))
    # Include parallel and degenerate (zero-length) segments.
    q1[:20] = q0[:20] + (p1[:20] - p0[:20])
    p1[20:30] = p0[20:30]
    q1[30:40] = q0[30:40]  # zero-length second segment (regression: was |p0 - q0|)
    p1[40:45], q1[40:45] = p0[40:45], q0[40:45]  # both zero-length
    s = torch.linspace(0, 1, 401, dtype=torch.float64)
    a = p0[:, None] + s[None, :, None] * (p1 - p0)[:, None]
    b = q0[:, None] + s[None, :, None] * (q1 - q0)[:, None]
    brute = torch.cdist(a, b).amin(dim=(1, 2))
    d = segment_segment_distance(p0, p1, q0, q1)
    assert (d <= brute + 1e-12).all() and torch.allclose(d, brute, atol=2e-3)
    # Hand-made case: point (0.5, 1, 0) above the unit segment on x, in both argument orders.
    seg = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]], dtype=torch.float64)
    pt = torch.tensor([0.5, 1.0, 0.0], dtype=torch.float64)
    assert torch.isclose(segment_segment_distance(seg[0], seg[1], pt, pt), torch.tensor(1.0, dtype=torch.float64))
    assert torch.isclose(segment_segment_distance(pt, pt, seg[0], seg[1]), torch.tensor(1.0, dtype=torch.float64))
    pd = point_segment_distance(q0, p0, p1)
    assert torch.allclose(pd, torch.cdist(q0[:, None], a).squeeze(1).amin(-1), atol=2e-3)


def _two_overlapping_boxes() -> trimesh.Trimesh:
    b1 = trimesh.creation.box((0.04, 0.04, 0.04))
    b2 = trimesh.creation.box((0.04, 0.04, 0.04)).apply_translation((0.02, 0.0, 0.0))
    mesh = trimesh.util.concatenate([b1, b2])
    assert mesh.is_watertight and mesh.body_count == 2
    return mesh


def test_points_inside_mesh_overlapping_watertight_shells() -> None:
    mesh = _two_overlapping_boxes()
    pts = np.array([[0.01, 0.0, 0.0], [-0.015, 0.0, 0.0], [0.035, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.03, 0, 0]])
    assert not mesh.contains(pts[:1])[0]  # even ray parity inside both shells
    expected = [True, True, True, False, False]
    assert points_inside_mesh(pts, mesh).tolist() == expected
    assert points_inside_mesh(pts, mesh, watertight_bodies(mesh)).tolist() == expected
    # Single-shell meshes keep the plain ray test.
    assert watertight_bodies(trimesh.creation.box((0.04, 0.04, 0.04))) is None


def test_solid_union_removes_buried_faces() -> None:
    mesh = _two_overlapping_boxes()
    solid = solid_union(mesh)
    assert solid is not mesh and solid.is_watertight and solid.body_count == 1
    assert np.allclose(solid.bounds, [[-0.02, -0.02, -0.02], [0.04, 0.02, 0.02]])
    assert solid.volume == pytest.approx(0.06 * 0.04 * 0.04, rel=1e-6)  # float32 engine
    assert solid_union(mesh) is solid  # cached
    pts = np.array([[0.01, 0.0, 0.0], [0.005, 0.0, 0.0], [-0.015, 0.0, 0.0]])
    assert np.allclose(point_mesh_distance(pts, solid.vertices, solid.faces)[0], [0.02, 0.02, 0.005], atol=1e-8)
    single = trimesh.creation.box((0.04, 0.04, 0.04))
    assert solid_union(single) is single


def test_solid_union_falls_back_with_warning(monkeypatch) -> None:
    mesh = _two_overlapping_boxes()

    def boom(*args, **kwargs):
        raise ImportError("no boolean engine")

    monkeypatch.setattr(trimesh.boolean, "union", boom)
    with pytest.warns(RuntimeWarning, match="lower bounds"):
        assert solid_union(mesh) is mesh
    # The inside test does not depend on the union.
    assert points_inside_mesh(np.array([[0.01, 0.0, 0.0]]), mesh)[0]


def test_convex_hull_outer_approximation_contains_the_hull():
    """A plane-capped hull keeps at most the cap, contains every hull vertex, touches the hull on every
    plane, and never lowers the plane bound (so a gap test against it is conservative)."""
    from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(400, 3)) * np.array([0.03, 0.02, 0.01])
    hull = ConvexHullSDF(pts)
    approx = hull.outer_approximation(32)
    assert len(hull.equations) > 32 and len(approx.equations) == 32
    v = hull.vertices @ approx.equations[:, :3].T + approx.equations[:, 3]
    assert v.max() <= 1e-12 and np.allclose(v.max(0), 0.0, atol=1e-12)
    q = torch.as_tensor(rng.normal(size=(200, 3)) * 0.02)
    assert (approx.lower_bound(q) <= hull.lower_bound(q) + 1e-12).all()
    assert hull.outer_approximation(10_000).equations.shape == hull.equations.shape
