from __future__ import annotations

import numpy as np
import pytest


def test_band_assembly_matches_dense():
    from scipy.linalg import solveh_banded

    from extreme_motion_retargeting.tasks.hoi.body_solver import _Band

    rng = np.random.default_rng(0)
    T, n = 7, 5
    band = _Band(T, n)
    Hd = rng.normal(size=(T, n, n))
    Hd = Hd @ Hd.transpose(0, 2, 1) + 10.0 * np.eye(n)
    Hn = 0.1 * rng.normal(size=(T - 1, n, n))
    acc = 0.3 * rng.random(T - 2)
    dense = np.zeros((T * n, T * n))
    for t in range(T):
        dense[t * n : (t + 1) * n, t * n : (t + 1) * n] = Hd[t]
    for t in range(T - 1):
        dense[t * n : (t + 1) * n, (t + 1) * n : (t + 2) * n] = Hn[t]
        dense[(t + 1) * n : (t + 2) * n, t * n : (t + 1) * n] = Hn[t].T
    static = np.zeros((band.u + 1, T * n))
    for t in range(T - 2):
        for i in range(n):
            dense[t * n + i, (t + 2) * n + i] = dense[(t + 2) * n + i, t * n + i] = acc[t]
            static[2 * n, t * n + i] = acc[t]
    ab = band.assemble(static, Hd, Hn)
    np.testing.assert_allclose(ab, static + band.blocks(Hd) + band.next_blocks(Hn), rtol=0, atol=0)
    g = rng.normal(size=T * n)
    np.testing.assert_allclose(solveh_banded(ab, g, lower=True), np.linalg.solve(dense, g), rtol=1e-9, atol=1e-12)


def test_row_sums_match_einsum():
    from extreme_motion_retargeting.tasks.hoi.body_solver import _active_rows, _normal

    rng = np.random.default_rng(1)
    T = 6
    P = 9
    n = 4
    J = rng.normal(size=(T, P, n))
    r = rng.normal(size=(T, P))
    on = rng.random((T, P)) < 0.3
    on[2] = False
    H, g = _active_rows(J, on, 7.0, r)
    np.testing.assert_allclose(H, np.einsum("tpi,tp,tpj->tij", J, on * 7.0, J), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g, np.einsum("tpi,tp,tp->ti", J, on * 7.0, r), rtol=1e-12, atol=1e-12)
    Jk = rng.normal(size=(T, 2, 3, n))
    w = rng.random((T, 2, 3))
    rk = rng.normal(size=(T, 2, 3))
    Hn, gn = _normal(Jk, w, rk)
    np.testing.assert_allclose(Hn, np.einsum("tkri,tkr,tkrj->tij", Jk, w, Jk), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gn, np.einsum("tkri,tkr,tkr->ti", Jk, w, rk), rtol=1e-12, atol=1e-12)


def test_lowest_point_from_hull_points():
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.hoi.object_stage import hull_points, lowest_vertices
    from extreme_motion_retargeting.tasks.hoi.types import ObjectPart

    rng = np.random.default_rng(2)
    v = rng.normal(size=(400, 3)) * np.array([0.05, 0.03, 0.08])
    T = 12
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, :3] = Rotation.random(T, random_state=3).as_matrix()
    poses[:, :3, 3] = rng.normal(size=(T, 3))
    part = ObjectPart(name="part", vertices=v, faces=np.zeros((0, 3), dtype=np.int64), poses=poses)
    assert len(hull_points(part)) < len(v)
    low = lowest_vertices([part], poses[:, None])
    world = np.einsum("tij,vj->tvi", poses[:, :3, :3], v) + poses[:, None, :3, 3]
    np.testing.assert_allclose(low, world[np.arange(T), np.argmin(world[:, :, 2], axis=1)], rtol=0, atol=1e-12)


@pytest.fixture(scope="module")
def stage():
    pytest.importorskip("frax")
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver

    try:
        return BodySolver("unitree_g1_sharpa_wave", {})
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_reduced_rows(stage):
    limits = stage.hard[0]
    assert limits.num_rows == 2 * (len(stage.active) - 6)


def test_rest_pose_tables_from_the_cache_are_the_computed_ones(stage, tmp_path, monkeypatch):
    from extreme_motion_retargeting import array_cache

    model = stage.model
    robot = model.robot
    q0 = np.asarray(robot.default_configuration)
    frames = np.asarray(robot.joint_to_world_transforms(q0))
    distances = np.asarray(robot.self_collision_distances(q0))
    assert model.zero_pose_transforms().tobytes() == frames.tobytes()
    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    for _ in range(2):
        model._zero_tfs = None
        assert model.zero_pose_transforms().tobytes() == frames.tobytes()
        assert model.zero_pose_sc_distances().tobytes() == distances.tobytes()
    assert not model.zero_pose_transforms().flags.writeable
    assert len(list((tmp_path / "derived").glob("zero_pose*.npz"))) == 2
