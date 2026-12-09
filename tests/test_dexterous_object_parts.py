"""extreme_motion_retargeting.tasks.dexterous.object_parts: the real object as convex parts.

Plane reduction (outer approximation within its reported error), the depth of the union of
parts against a hand-computed box, the JAX object value used by the frax solver against the
torch depth, and a short synthetic episode solved with the parts.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
import trimesh

from extreme_motion_retargeting.eval.bench import cut_clip, evaluate_clip, make_clip
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject, reduced_part_planes

from extreme_motion_retargeting.tasks.dexterous import model as M  # configures JAX first
from extreme_motion_retargeting.tasks.dexterous import solver as FS

import jax.numpy as jnp


def box(lo, hi) -> np.ndarray:
    return trimesh.creation.box(bounds=np.asarray([lo, hi], float)).vertices


def test_reduced_planes_contain_the_part():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05).vertices
    eq, _, err = reduced_part_planes(sphere, 32)
    assert len(eq) <= 32 and np.allclose(np.linalg.norm(eq[:, :3], axis=1), 1.0)
    assert (sphere @ eq[:, :3].T + eq[:, 3]).max() <= 1e-9  # outer approximation
    assert 0.0 < err < 0.01
    cube, _, err_c = reduced_part_planes(box([0, 0, 0], [1, 1, 1]), 32)
    assert len(cube) == 6 and err_c == 0.0


def test_union_depth_of_two_boxes():
    parts = [box([0, 0, 0], [0.1, 0.1, 0.1]), box([0.1, 0, 0], [0.2, 0.1, 0.1])]
    pose = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    obj = ConvexPartsObject(parts, pose[None])
    pts = (
        np.asarray([[0.05, 0.05, 0.05], [0.15, 0.05, 0.02], [0.15, 0.05, 0.095], [0.3, 0.05, 0.05], [0.1, 0.05, 0.02]])
        + pose[:3, 3]
    )
    depth = obj.penetration(torch.as_tensor(pts), 0).numpy()
    # Depth inside the deepest part. A point on the seam between two parts is on the surface of
    # both, so it scores 0 although the union's depth there is 2 cm: the decomposition's seams
    # under-estimate depth (the solver's barrier sees each part separately).
    np.testing.assert_allclose(depth, [0.05, 0.02, 0.005, 0.0, 0.0], atol=1e-12)


def test_jax_object_value_matches_torch_depth():
    rng = np.random.default_rng(0)
    parts = [
        trimesh.creation.icosphere(2, 0.04).vertices + c for c in ([0, 0, 0], [0.05, 0.01, 0.0], [0.0, 0.06, 0.02])
    ]
    obj = ConvexPartsObject(parts, np.eye(4)[None], max_planes=24)
    W = obj.world_planes(0)
    ref = {
        "obj_n": jnp.asarray(W[..., :3].reshape(-1, 3)),
        "obj_b": jnp.asarray(W[..., 3].reshape(-1)),
        "obj_parts": jnp.asarray(obj.part_valid),
    }
    X = rng.uniform(-0.06, 0.1, (500, 3))
    v = M.object_value(jnp.asarray(X) @ ref["obj_n"].T + ref["obj_b"][None], ref)
    np.testing.assert_allclose(
        np.maximum(-np.asarray(v), 0.0), obj.penetration(torch.as_tensor(X), 0).numpy(), atol=1e-12
    )
    # The binding plane reproduces the value.
    k = np.asarray(M.binding_plane(jnp.asarray(X) @ ref["obj_n"].T + ref["obj_b"][None], ref))
    np.testing.assert_allclose(
        np.sum(X * np.asarray(ref["obj_n"])[k], -1) + np.asarray(ref["obj_b"])[k], np.asarray(v), atol=1e-12
    )
    # One part: the value is the hull's plain plane maximum (the pseudo-object path).
    one = {"obj_n": ref["obj_n"][:24], "obj_b": ref["obj_b"][:24], "obj_parts": jnp.ones(1)}
    V1 = jnp.asarray(X) @ one["obj_n"].T + one["obj_b"][None]
    np.testing.assert_allclose(np.asarray(M.object_value(V1, one)), np.asarray(jnp.max(V1, -1)), atol=0)


def test_episode_with_object_parts():
    """A short synthetic episode solved against the object's (single, convex) part: finite,
    inside the joint limits, the hard tests hold and the object is reported as a mesh."""
    full = make_clip("tripod_sphere", 0, "pressure")
    ep, anchors = cut_clip(full.episode, full.anchors, slice(24, 40))
    clip = type(full)(full.preset, full.seed, full.mode, ep, anchors)
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    obj = ConvexPartsObject([np.asarray(ep.object_mesh.vertices)], ep.object_poses)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        res = FS.FraxRetargeter(robot, SolverConfig()).retarget(clip.hand, clip.anchors, obj)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    assert np.isfinite(res.q).all() and (res.q[:, 6:] >= lo - 1e-9).all() and (res.q[:, 6:] <= hi + 1e-9).all()
    assert res.object_info["kind"] == "mesh" and res.object_info["parts"]["parts"] == 1
    assert res.diagnostics["feasible_frames"] == pytest.approx(1.0)
    assert evaluate_clip(robot, res.q, clip).summary()["contact_rate"] is not None


def test_episode_with_parts_selected_per_frame():
    """The object split into two convex halves, one part checked per frame (the nearest): the
    solve runs, and the parts near the human hand are a subset of all parts."""
    from dataclasses import replace

    full = make_clip("tripod_sphere", 0, "pressure")
    ep, anchors = cut_clip(full.episode, full.anchors, slice(24, 36))
    clip = type(full)(full.preset, full.seed, full.mode, ep, anchors)
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    v = np.asarray(ep.object_mesh.vertices)
    halves = [v[v[:, 0] <= 1e-9], v[v[:, 0] >= -1e-9]]
    obj = ConvexPartsObject(halves, ep.object_poses, near_hand_m=0.02)
    near = obj.parts_near(clip.hand)
    assert near.shape == (clip.num_frames, 2) and near.any()
    st = replace(FS.frax_settings("fast"), object_parts_per_frame=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        res = FS.FraxRetargeter(robot, SolverConfig(), settings=st).retarget(clip.hand, clip.anchors, obj)
    assert np.isfinite(res.q).all() and res.object_info["parts"]["parts"] == 2


def test_reduced_parts_from_the_cache_are_the_computed_ones(tmp_path, monkeypatch):
    """The parts' reduced planes read from the disk cache equal :func:`reduced_part_planes` bit for bit;
    parts with fewer than 4 distinct vertices are left out; another ``max_planes`` is another entry."""
    from extreme_motion_retargeting import array_cache
    from extreme_motion_retargeting.tasks.dexterous.object_parts import reduced_part_planes, reduced_parts

    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    rng = np.random.default_rng(0)
    ball = rng.normal(size=(400, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)
    parts = [
        0.03 * ball,
        rng.normal(size=(3, 3)),
        0.02 * rng.random((30, 3)) + 0.1,
    ]  # many facets; too few points; a few facets
    direct = [reduced_part_planes(parts[i], 16) for i in (0, 2)]
    for _ in range(2):  # built and stored, then read
        reduced, ids = reduced_parts(parts, 16)
        assert ids == [0, 2]
        for (planes, hull, err), (p0, h0, e0) in zip(reduced, direct, strict=True):
            assert planes.tobytes() == p0.tobytes() and hull.tobytes() == h0.tobytes() and err == e0
    assert len(list((tmp_path / "derived").glob("part_planes_*.npz"))) == 1
    reduced_parts(parts, 8)
    assert len(list((tmp_path / "derived").glob("part_planes_*.npz"))) == 2
    obj = ConvexPartsObject(parts, np.tile(np.eye(4), (2, 1, 1)), max_planes=16)
    assert obj.num_parts == 2 and obj.planes_per_part == [len(d[0]) for d in direct]


def test_merged_equations_matches_the_greedy_scan():
    """The facet merge by neighbours in sorted order keeps the facets of the direct greedy scan (facet i,
    if kept, drops every later facet within the tolerance of it), in the same order."""
    from scipy.spatial import ConvexHull

    from extreme_motion_retargeting.tasks.dexterous.object_parts import _merged_equations

    def greedy(eq, tol=1e-9):
        keep = np.ones(len(eq), bool)
        for i in range(len(eq)):
            if keep[i]:
                keep[i + 1 :] &= ~(np.abs(eq[i + 1 :] - eq[i]).max(1) < tol)
        return eq[keep]

    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(*[np.linspace(-0.02, 0.02, 6)] * 3), -1).reshape(
        -1, 3
    )  # a box: many coplanar triangles
    ball = rng.normal(size=(600, 3))
    ball /= np.linalg.norm(ball, axis=1, keepdims=True)  # no coplanar facets
    prism = np.r_[
        np.c_[np.cos(np.linspace(0, 2 * np.pi, 40)), np.sin(np.linspace(0, 2 * np.pi, 40)), np.zeros(40)],
        np.c_[np.cos(np.linspace(0, 2 * np.pi, 40)), np.sin(np.linspace(0, 2 * np.pi, 40)), np.ones(40)],
    ]
    for name, pts in (("box", grid), ("ball", 0.03 * ball), ("prism", 0.05 * prism), ("few", rng.normal(size=(8, 3)))):
        hull = ConvexHull(np.unique(pts, axis=0))
        ref = greedy(np.asarray(hull.equations, np.float64))
        out = _merged_equations(hull)
        assert out.tobytes() == ref.tobytes(), name
    assert len(_merged_equations(ConvexHull(grid))) == 6
