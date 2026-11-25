"""Fast inside test of open meshes (extreme_motion_retargeting.geometry.mesh.winding_inside) vs. the brute force."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.geometry import mesh as M


def _open_box() -> trimesh.Trimesh:
    """Closed box with one face (two triangles) removed: open, not watertight."""
    box = trimesh.creation.box(extents=(0.04, 0.03, 0.02))
    keep = np.ones(len(box.faces), dtype=bool)
    keep[np.flatnonzero(box.face_normals[:, 2] > 0.9)] = False
    out = trimesh.Trimesh(box.vertices, box.faces[keep], process=False)
    assert not out.is_watertight
    return out


def _leaky_sphere() -> trimesh.Trimesh:
    """Sphere with a cap cut off (a large hole the region grid must not classify across)."""
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.02)
    keep = s.triangles_center[:, 2] < 0.012
    out = trimesh.Trimesh(s.vertices, s.faces[keep], process=False)
    assert not out.is_watertight
    return out


def _unmerged_sphere() -> trimesh.Trimesh:
    """Closed sphere whose triangles do not share vertices: not watertight, no real hole."""
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.02)
    out = trimesh.Trimesh(s.vertices[s.faces].reshape(-1, 3), np.arange(3 * len(s.faces)).reshape(-1, 3), process=False)
    assert not out.is_watertight
    return out


def _queries(m: trimesh.Trimesh, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo, hi = m.bounds
    box = rng.uniform(lo - 0.005, hi + 0.005, size=(3000, 3))
    surf, fi = trimesh.sample.sample_surface(m, 500, seed=seed)
    near = np.concatenate([surf + m.face_normals[fi] * d for d in (-2e-3, -5e-4, 5e-4, 2e-3)])
    return np.concatenate([box, near])


@pytest.mark.parametrize(
    "make, classified", [(_open_box, False), (_leaky_sphere, False), (_unmerged_sphere, True)]
)
def test_region_grid_matches_brute_force(monkeypatch, make, classified):
    monkeypatch.setattr(M, "_REGION_MIN_PAIRS", 0)
    monkeypatch.setenv("EMR_GEOMETRY_DEVICE", "cpu")
    M._REGION_CACHE.clear()
    m = make()
    pts = _queries(m)
    ref = M._winding_number_np(pts, m.vertices, m.faces) > 0.5
    got = M.winding_inside(pts, m)
    np.testing.assert_array_equal(got, ref)
    regions = M._REGION_CACHE[m][1]
    side = regions.classify(pts)
    if classified:
        assert (side >= 0).mean() > 0.5, "a closed surface should leave most points to the grid"
    else:
        # A large hole joins inside and outside into one region, which stays unclassified.
        assert (regions.side[1:] < 0).any()
    # Classified points agree with the exact answer on their own.
    np.testing.assert_array_equal(side[side >= 0] == 1, ref[side >= 0])
    assert M.points_inside_mesh(pts, m).tolist() == ref.tolist()


def test_region_cache_reused_and_rebuilt(monkeypatch):
    monkeypatch.setattr(M, "_REGION_MIN_PAIRS", 0)
    monkeypatch.setenv("EMR_GEOMETRY_DEVICE", "cpu")
    M._REGION_CACHE.clear()
    m = _open_box()
    pts = _queries(m, seed=1)
    M.winding_inside(pts, m)
    first = M._REGION_CACHE[m][1]
    M.winding_inside(pts, m)
    assert M._REGION_CACHE[m][1] is first
    m.vertices = m.vertices * 1.5  # geometry change: the grid must be rebuilt
    got = M.winding_inside(pts, m)
    assert M._REGION_CACHE[m][1] is not first
    np.testing.assert_array_equal(got, M._winding_number_np(pts, m.vertices, m.faces) > 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_large_query_on_gpu_matches_cpu(monkeypatch):
    monkeypatch.setattr(M, "_REGION_MIN_PAIRS", 0)
    monkeypatch.delenv("EMR_GEOMETRY_DEVICE", raising=False)
    m = _leaky_sphere()
    pts = _queries(m, seed=2)
    ref = M._winding_number_np(pts, m.vertices, m.faces) > 0.5
    np.testing.assert_array_equal(M.winding_inside(pts, m), ref)
