"""tasks.dexterous.interaction_mesh: the keypoints + object mesh solver (TopoRetarget's method)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial import Delaunay

from emr.robots import RobotHand
from emr.tasks.dexterous.interaction_mesh import (
    InteractionMeshRetargeter,
    _all_pairs_sq_distance,
    keypoint_row_weights,
    laplacian_topology,
    nearest_sq_distance,
    palm_frame,
    sample_object_points,
)
from emr.tasks.dexterous.object_parts import ConvexPartsObject


def test_laplacian_matches_the_tetrahedra_reference():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(40, 3)) * 0.05
    adj = [set() for _ in range(len(P))]
    for t in Delaunay(P).simplices:
        for a in range(4):
            for b in range(a + 1, 4):
                adj[t[a]].add(t[b])
                adj[t[b]].add(t[a])
    ref = np.zeros((len(P), len(P)))
    for i, js in enumerate(adj):
        js = sorted(js)
        w = np.exp(-30.0 * np.linalg.norm(P[js] - P[i], axis=1))
        ref[i, js] = -w / w.sum()
        ref[i, i] = 1.0
    L = laplacian_topology(P, 30.0)
    np.testing.assert_allclose(L, ref, atol=1e-14)
    np.testing.assert_allclose(L.sum(1), 0.0, atol=1e-12)


def test_palm_frame_is_a_rotation_aligned_with_the_palm():
    rng = np.random.default_rng(1)
    kp = rng.normal(size=(21, 3)) * 0.04
    R = palm_frame(kp)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) > 0
    x = kp[0] - kp[9]
    n = R[:, 1]  # the palm normal is orthogonal to the plane of keypoints 0, 5, 9
    np.testing.assert_allclose([np.dot(n, kp[5] - kp[0]), np.dot(n, kp[9] - kp[0])], 0.0, atol=1e-12)
    assert np.dot(R[:, 0], x) > 0.99 * np.linalg.norm(x - np.dot(x, n) * n)


def test_object_samples_lie_on_the_surface_and_favour_the_fingertips():
    box = trimesh.creation.box(extents=(0.2, 0.2, 0.2)).subdivide().subdivide()
    tips = np.tile([[0.1, 0.0, 0.0]], (5, 1))  # all fingertips at the +x face
    pts = sample_object_points(box, tips, 400, seed=0, sigma=0.01, alpha=30.0)
    np.testing.assert_allclose(np.abs(pts).max(1), 0.1, atol=1e-9)
    assert np.mean(pts[:, 0] > 0.099) > 0.3  # the +x face is 1/6 of the area
    np.testing.assert_array_equal(pts, sample_object_points(box, tips, 400, seed=0, sigma=0.01, alpha=30.0))


@pytest.fixture(scope="module")
def solver():
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    return InteractionMeshRetargeter(robot)


def _robot_keypoints(im: InteractionMeshRetargeter, q_joints: np.ndarray, T: int) -> np.ndarray:
    """The robot's own keypoints at the given joints, root at the world origin (``[T, 21, 3]``)."""
    import jax.numpy as jnp

    x = jnp.asarray(np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q_joints])
    P = np.asarray(im.model.poses(x))
    return np.repeat(P[im.kp_link][None, :, :3, 3], T, 0)


def test_the_robots_own_keypoints_are_tracked(solver):
    m = solver.model
    q = 0.5 * (np.asarray(m.q_lower) + np.asarray(m.q_upper))
    T = 64  # a still hand: the solution leaves the rest pose under the smoothness term and settles
    kp = _robot_keypoints(solver, q, T)
    far = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    poses = np.repeat(np.eye(4)[None], T, 0)
    poses[:, :3, 3] = [1.0, 0.0, 0.0]  # 1 m away: no contact
    parts = ConvexPartsObject([far.vertices], poses, near_hand_m=None)
    res = solver.retarget(kp, far, poses, parts, fps=30.0)
    import jax.numpy as jnp

    P = np.asarray(m.poses_card(jnp.asarray(res.q[-1])))
    kp_res = P[solver.kp_link][:, :3, 3]  # the solved robot's keypoints, world frame
    ref = kp[0]

    def e(k):
        return k[[4, 8, 12, 16, 20]] - k[[1, 5, 9, 13, 17]]

    cos = np.sum(e(kp_res) * e(ref), 1) / np.linalg.norm(e(kp_res), axis=1) / np.linalg.norm(e(ref), axis=1)
    assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() < 5.0
    assert np.linalg.norm(kp_res - ref, axis=1).max() < 0.01


def test_fingers_stay_out_of_the_object(solver):
    m = solver.model
    q = np.asarray(m.q_lower) + 0.6 * (np.asarray(m.q_upper) - np.asarray(m.q_lower))
    T = 6
    kp = _robot_keypoints(solver, q, T)
    tips = kp[0, [8, 12, 16]]
    box = trimesh.creation.box(extents=(0.08, 0.08, 0.08))
    poses = np.repeat(np.eye(4)[None], T, 0)
    poses[:, :3, 3] = tips.mean(0)  # the box swallows the index to ring fingertips of the source
    parts = ConvexPartsObject([box.vertices], poses, near_hand_m=None)
    res = solver.retarget(kp, box, poses, parts, fps=30.0)
    import jax.numpy as jnp

    x = jnp.asarray(np.r_[res.q[-1, :3], np.asarray(_aa_to_quat(res.q[-1, 3:6])), res.q[-1, 6:]])
    P = np.asarray(m.poses(x))
    surf_link = np.asarray(m.surf_link)
    X = np.einsum("nij,nj->ni", P[surf_link][:, :3, :3], np.asarray(m.surf)) + P[surf_link][:, :3, 3]
    depth = np.min(0.04 - np.abs(X - poses[-1, :3, 3]), 1)  # > 0 inside the box
    excluded = [solver.model.link_names.index(n) for n in solver.kmap.collision_excluded]
    depth = depth[~np.isin(surf_link, excluded)]
    assert depth.max() < 0.004  # pen_tolerance 1 mm plus the sample spacing of the solver's subset


def _aa_to_quat(w):
    from scipy.spatial.transform import Rotation

    x, y, z, s = Rotation.from_rotvec(w).as_quat()
    return np.array([s, x, y, z])


def test_nearest_sq_distance_is_the_all_pairs_minimum_bit_for_bit():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(100, 3)) * 0.05
    c = rng.normal(size=3)
    sphere = rng.normal(size=(600, 3))
    sphere = c + sphere / np.linalg.norm(sphere, axis=1, keepdims=True)
    grid = np.stack(np.meshgrid(*[np.arange(7.0)] * 3), -1).reshape(-1, 3)
    cases = {
        "random": (rng.normal(size=(3000, 3)) * 0.05, rng.normal(size=(875, 3)) * 0.05),
        "repeated targets": (rng.normal(size=(2000, 3)) * 0.05, np.repeat(T, 9, 0)),
        "targets one rounding apart": (
            rng.normal(size=(2000, 3)) * 0.05,
            np.repeat(T, 12, 0) + rng.normal(size=(1200, 3)) * 1e-15,
        ),
        "points on targets": (np.r_[T, T + 1e-12, rng.normal(size=(200, 3))], np.repeat(T, 3, 0)),
        "equidistant targets": (np.r_[c[None], rng.normal(size=(200, 3))], sphere),
        "lattice ties": (grid[:-1] + 0.5, grid),
        "fewer targets than neighbours": (rng.normal(size=(300, 3)), rng.normal(size=(5, 3))),
    }
    for name, (P, Tg) in cases.items():
        assert np.array_equal(nearest_sq_distance(P, Tg), _all_pairs_sq_distance(P, Tg)), name


def test_output_filter_overshoot_is_clipped_to_the_joint_limits():
    """The output Savitzky-Golay filter overshoots a joint resting on a stop: the joints go back inside the
    limits, the base columns stay as they are."""
    from types import SimpleNamespace

    lo, hi = np.array([0.0, -0.5]), np.array([1.0, 0.5])
    fake = SimpleNamespace(model=SimpleNamespace(q_lower=lo, q_upper=hi))
    q = np.array([[0.1, 0.2, 0.3, 0.01, 0.02, 0.03, 1.017, -0.6], [0.1, 0.2, 0.3, 0.01, 0.02, 0.03, 0.5, 0.0]])
    out = InteractionMeshRetargeter._clip_joints(fake, q)
    np.testing.assert_array_equal(out[:, :6], q[:, :6])
    np.testing.assert_array_equal(out[:, 6:], [[1.0, -0.5], [0.5, 0.0]])
    assert q[0, 6] == 1.017  # the input is not changed


def test_keypoint_prior_hands_its_unclipped_solve_to_frax():
    """The keypoints method reports the clipped trajectory; a frax variant on it as a prior starts from the
    filtered solve before the clip (``info["q_init"]``), as it did before the clip existed."""
    from types import SimpleNamespace

    from emr.tasks.dexterous.interaction_mesh import InteractionMeshResult
    from emr.tasks.dexterous.pipeline import DexterousPipeline

    filtered = np.zeros((2, 8))
    filtered[0, 6] = 1.017
    clipped = filtered.copy()
    clipped[0, 6] = 1.0
    res = InteractionMeshResult(
        q=clipped,
        q_solver=filtered,
        palm_rotation=np.tile(np.eye(3), (2, 1, 1)),
        palm_origin=np.zeros((2, 3)),
        object_points_local=np.zeros((0, 3)),
        timing={"fps": 30.0, "solve_s": 1.0},
        q_raw=filtered,
        q_filtered=filtered,
    )
    solver = SimpleNamespace(retarget=lambda *a, **k: res)
    clip = SimpleNamespace(
        episode=SimpleNamespace(object_bodies=None, object_mesh=None, object_poses=None),
        anchors=None,
        hand=SimpleNamespace(keypoints=np.zeros((2, 21, 3)), fps=30.0),
    )
    run = DexterousPipeline.run_keypoints(
        SimpleNamespace(keypoints=solver), clip, SimpleNamespace(info=dict), score=False
    )
    assert run.q is clipped and run.info["q_init"] is filtered
    res.q_filtered = None  # a path that does not clip: the start is the output
    run = DexterousPipeline.run_keypoints(
        SimpleNamespace(keypoints=solver), clip, SimpleNamespace(info=dict), score=False
    )
    assert run.info["q_init"] is clipped


def _cube_planes(n_frames: int, half: float = 0.02) -> dict:
    """One axis-aligned cube of half-size ``half`` at the origin (plus one padded, unused part) as
    :meth:`InteractionMeshRetargeter.part_planes` lays it out."""
    eq = np.array(
        [[1, 0, 0, -half], [-1, 0, 0, -half], [0, 1, 0, -half], [0, -1, 0, -half], [0, 0, 1, -half], [0, 0, -1, -half]],
        float,
    )
    planes = np.zeros((n_frames, 2, 6, 4))
    planes[..., 3] = -1e3
    planes[:, 0] = eq
    return {"planes": planes, "part_ok": np.tile([1.0, 0.0], (n_frames, 1))}


def test_keypoint_row_weights_favour_keypoints_at_the_object():
    lm = np.full((3, 21, 3), 0.5)  # frame 0: every keypoint far from the cube
    lm[1, 4] = [0.02, 0.0, 0.0]  # frame 1: the thumb tip on a face
    lm[2, 4], lm[2, 8] = [0.025, 0.0, 0.0], [0.0, 0.0, 0.021]  # frame 2: 5 mm and 1 mm off the cube
    planes, n_rows = _cube_planes(3), 71
    np.testing.assert_array_equal(keypoint_row_weights(lm, planes, 0.0, 0.01, n_rows), 1.0)
    raw = keypoint_row_weights(lm, planes, 5.0, 0.01, n_rows, normalize=False)
    assert raw.shape == (3, n_rows)
    np.testing.assert_allclose(raw[0], 1.0, atol=1e-12)  # exp(-480) vanishes
    assert raw[1, 4] == pytest.approx(np.sqrt(6.0)) and raw[2, 8] > raw[2, 4] > 1.0
    np.testing.assert_array_equal(raw[:, 21:], 1.0)  # object samples' rows keep weight 1
    w = keypoint_row_weights(lm, planes, 5.0, 0.01, n_rows)
    np.testing.assert_allclose((w**2).mean(-1), 1.0, atol=1e-12)  # the term's total weight is kept
    np.testing.assert_allclose(w[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(w[1] / w[1, 0], raw[1] / raw[1, 0], atol=1e-12)  # ratios as without normalising
