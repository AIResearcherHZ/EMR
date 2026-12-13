"""Fast inside test of open meshes (emr.geometry.mesh.winding_inside) vs. brute force."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from emr.geometry import certified, mesh


def _open_box() -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=(0.04, 0.03, 0.02))
    keep = np.ones(len(box.faces), dtype=bool)
    keep[np.flatnonzero(box.face_normals[:, 2] > 0.9)] = False
    out = trimesh.Trimesh(box.vertices, box.faces[keep], process=False)
    assert not out.is_watertight
    return out


def _leaky_sphere() -> trimesh.Trimesh:
    s = trimesh.creation.icosphere(subdivisions=3, radius=0.02)
    out = trimesh.Trimesh(s.vertices, s.faces[s.triangles_center[:, 2] < 0.012], process=False)
    assert not out.is_watertight
    return out


def _unmerged_sphere() -> trimesh.Trimesh:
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


@pytest.mark.parametrize("make", [_open_box, _leaky_sphere, _unmerged_sphere])
def test_region_grid_matches_brute_force(monkeypatch, make):
    monkeypatch.setattr(certified, "CERT_MIN_FACES", 0)
    monkeypatch.setenv("EMR_GEOMETRY_DEVICE", "cpu")
    certified._CHAIN_CACHE.clear()
    m = make()
    pts = _queries(m)
    ref = mesh._winding_number_np(pts, m.vertices, m.faces) > 0.5
    got = mesh.winding_inside(pts, m)
    np.testing.assert_array_equal(got, ref)
    assert mesh.points_inside_mesh(pts, m).tolist() == ref.tolist()


def test_region_cache_reused_and_rebuilt(monkeypatch):
    monkeypatch.setattr(certified, "CERT_MIN_FACES", 0)
    monkeypatch.setenv("EMR_GEOMETRY_DEVICE", "cpu")
    certified._CHAIN_CACHE.clear()
    certified._CHAIN_SMALL.clear()
    m = _open_box()
    pts = _queries(m, seed=1)
    mesh.winding_inside(pts, m)
    first = certified._CHAIN_CACHE[m][1]
    mesh.winding_inside(pts, m)
    assert certified._CHAIN_CACHE[m][1] is first
    m.vertices = m.vertices * 1.5
    got = mesh.winding_inside(pts, m)
    assert certified._CHAIN_CACHE[m][1] is not first
    np.testing.assert_array_equal(got, mesh._winding_number_np(pts, m.vertices, m.faces) > 0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_large_query_on_gpu_matches_cpu(monkeypatch):
    monkeypatch.delenv("EMR_GEOMETRY_DEVICE", raising=False)
    m = _leaky_sphere()
    pts = _queries(m, seed=2)
    ref = mesh._winding_number_np(pts, m.vertices, m.faces) > 0.5
    np.testing.assert_array_equal(mesh.winding_inside(pts, m), ref)
