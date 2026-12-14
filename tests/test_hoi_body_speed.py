from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def _random_q(stage, T: int, seed: int = 0) -> np.ndarray:
    r = stage.robot
    rng = np.random.default_rng(seed)
    q = np.tile(np.asarray(r.default_configuration, dtype=np.float64), (T, 1))
    q[:, :2] += 0.05 * rng.standard_normal((T, 2))
    q[:, 3:7] = Rotation.from_rotvec(0.15 * rng.standard_normal((T, 3))).as_quat(scalar_first=True)
    q[:, 7:] = np.clip(q[:, 7:] + 0.25 * rng.standard_normal((T, r.nq - 7)), stage.loco.q_min, stage.loco.q_max)
    return q


def _synthetic_frames(stage, T: int = 40) -> dict[str, np.ndarray]:
    q_stand = np.asarray(stage.robot.default_configuration, dtype=np.float64).copy()
    tfs0 = np.asarray(stage.robot.joint_to_world_transforms(q_stand))
    fj, fp = stage.loco.floor_point_joints, stage.loco.floor_points
    q_stand[2] -= float((np.einsum("pj,pj->p", tfs0[fj, 2, :3], fp) + tfs0[fj, 2, 3]).min())
    tfs0 = np.asarray(stage.robot.joint_to_world_transforms(q_stand))
    n_poses = len(stage.loco.pose_joints)
    poses = np.zeros((T, n_poses, 7), dtype=np.float64)
    poses[:, :, 3] = 1.0
    cfg_frames = stage.loco.config.frames
    for i, f in enumerate(cfg_frames):
        j = stage.model.link_joint_index(f.robot)
        poses[:, i, :3] = tfs0[j, :3, 3]
        poses[:, i, 3:] = Rotation.from_matrix(tfs0[j, :3, :3] @ f.rot_offset_matrix().T).as_quat(scalar_first=True)
    hip_c = stage.model.link_position(stage.loco.config.scaling.robot_hip_center, tfs0)
    for i in range(len(cfg_frames), n_poses):
        poses[:, i, :3] = hip_c
    t = np.linspace(0.0, 2.0 * np.pi, T)
    palms = np.asarray(stage.palm_poses(np.tile(q_stand, (T, 1))), dtype=np.float64)
    palm_pos = palms[:, :, :3, 3].copy()
    palm_pos[:, 0, 0] += 0.05 * np.sin(t)
    palm_pos[:, 1, 0] += 0.05 * np.sin(t)
    ex = stage._row_example()
    out = {k: np.broadcast_to(v, (T,) + v.shape).copy() for k, v in ex.items()}
    out["hand_r"].fill(-1e3)
    out["hand_gr"].fill(-1e3)
    out["hand_fr"].fill(-1e3)
    out["obj_r"].fill(-1e3)
    out["obj_gr"].fill(-1e3)
    out["obj_frame"].fill(stage.table.world)
    out["tab_lo"].fill(-1e3)
    out["tab_hi"].fill(1e3)
    out["tab_top"].fill(-1e3)
    out.update(
        poses=np.ascontiguousarray(poses),
        params=np.tile(np.array([1.0, 1.0, 0.0], dtype=np.float64), (T, 1)),
        contact=np.ones((T, 2), dtype=np.float64),
        palm_pos=np.ascontiguousarray(palm_pos),
        palm_rmat=np.ascontiguousarray(palms[:, :, :3, :3]),
        palm_w=np.ones((T, 2), dtype=np.float64),
        rel_c=np.zeros(T, dtype=np.float64),
        rel_pos=np.zeros((T, 3), dtype=np.float64),
        rel_rmat=np.tile(np.eye(3), (T, 1, 1)),
        rel_w=np.zeros(T, dtype=np.float64),
        fore_dir=np.tile(np.array([1.0, 0.0, 0.0]), (T, 2, 1)),
        fore_w=np.zeros((T, 2), dtype=np.float64),
    )
    return out


@pytest.fixture(scope="module")
def stage():
    pytest.importorskip("frax")
    from emr.tasks.hoi.body_solver import BodySolver

    try:
        return BodySolver("unitree_g1_sharpa_wave", {})
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_block_constants_and_map_count():
    from emr.solvers.block_programs import map_count
    from emr.tasks.hoi.body_solver import LIN_BLOCKS

    assert LIN_BLOCKS == (128, 256)
    mc = map_count()
    if mc is not None:
        with open("/proc/self/maps", "rb") as f:
            expected = sum(1 for _ in f)
        assert abs(mc - expected) <= 32


def test_null_vectors_householder_equivalence_and_speed():
    from emr.tasks.hoi.posture_rows import null_vectors

    rng = np.random.default_rng(42)
    for shape in ((6, 7), (15, 6, 7), (2, 64, 6, 7)):
        A = rng.standard_normal(shape)
        nv = null_vectors(A)
        assert nv.shape == shape[:-2] + (7,)
        np.testing.assert_allclose(np.linalg.norm(nv, axis=-1), 1.0, atol=1e-13)
        np.testing.assert_allclose(np.einsum("...ij,...j->...i", A, nv), 0.0, atol=1e-12)
        nv_svd = np.linalg.svd(A)[2][..., -1, :]
        np.testing.assert_allclose(
            nv[..., :, None] * nv[..., None, :], nv_svd[..., :, None] * nv_svd[..., None, :], atol=1e-11
        )

    A_deg = rng.standard_normal((8, 6, 7))
    A_deg[:, 5] = A_deg[:, 0] - 0.5 * A_deg[:, 2]
    nv_deg = null_vectors(A_deg)
    np.testing.assert_allclose(np.linalg.norm(nv_deg, axis=-1), 1.0, atol=1e-13)
    np.testing.assert_allclose(np.einsum("tij,tj->ti", A_deg, nv_deg), 0.0, atol=1e-12)

    big = rng.standard_normal((1248, 6, 7))
    _ = null_vectors(big)
    _ = np.linalg.svd(big)[2][..., -1, :]
    # Use high-resolution perf_counter (Windows process_time has 15.6 ms ticks that quantize short calls to 0.0).
    qr_times, svd_times = [], []
    for _ in range(9):
        c0 = time.perf_counter()
        for _ in range(5):
            _ = null_vectors(big)
        qr_times.append(time.perf_counter() - c0)
        c1 = time.perf_counter()
        for _ in range(5):
            _ = np.linalg.svd(big)[2][..., -1, :]
        svd_times.append(time.perf_counter() - c1)
    assert float(np.median(qr_times)) < 0.70 * float(np.median(svd_times))


def test_band_assemble_exact_and_fast():
    from emr.tasks.hoi.body_solver import _Band

    rng = np.random.default_rng(7)
    T, n = 120, 35
    band = _Band(T, n)
    static = rng.standard_normal((band.u + 1, T * n))
    Hd = rng.standard_normal((T, n, n))
    Hd = 0.5 * (Hd + Hd.transpose(0, 2, 1))
    Hn = rng.standard_normal((T - 1, n, n))
    np.testing.assert_allclose(
        band.assemble(static, Hd, Hn), static + band.blocks(Hd) + band.next_blocks(Hn), rtol=0, atol=0
    )
    np.testing.assert_allclose(band.assemble(static, Hd, None), static + band.blocks(Hd), rtol=0, atol=0)


def test_reduced_diff_ik_qp_equivalence(stage):
    import jax
    import jax.numpy as jnp

    from emr.tasks.hoi.body_solver import _frax_parts

    F = _frax_parts()
    fr = _synthetic_frames(stage, T=8)
    first = jax.tree.map(lambda x: jnp.asarray(x[0]), fr)
    row = stage.loco.preprocess(first)
    row.update({k: first[k] for k in first if k not in ("poses", "params", "contact")})
    solver = F["ReducedDiffIKSolver"](
        stage.robot,
        stage.tasks,
        stage.hard,
        stage.active,
        regularization=stage.regularization,
        solver_tol=stage.solver_tol,
    )
    q0 = jnp.asarray(_random_q(stage, T=1, seed=21)[0])
    P, c, G, h, A, b, cost = solver._qp_reduced(q0, row)
    P_ref, c_ref, G_ref, h_ref, _, _, cost_ref = solver._qp(q0, row)
    idx = stage.active
    np.testing.assert_allclose(np.asarray(P), np.asarray(P_ref)[np.ix_(idx, idx)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c), np.asarray(c_ref)[idx], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(G), np.asarray(G_ref)[:, idx], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h), np.asarray(h_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(cost), float(cost_ref), rtol=1e-12, atol=1e-12)
    assert A is None and b is None


def test_project_gated_skips_clean_and_repairs_violated_window(stage):
    fr = _synthetic_frames(stage, T=44)
    q_ik, _ = stage.sweep(fr, 30.0)
    qs, _ = stage.refine(q_ik, {**fr, "trunk_rmat": stage.trunk_targets(fr)}, np.ones((44, 2)), 30.0)
    q_clean, t_clean = stage.project(qs, fr, 30.0, foot_w=np.ones((44, 2)))
    assert q_clean.shape == qs.shape and t_clean["projection_frames"] == 0
    np.testing.assert_array_equal(q_clean, qs)

    qs_bad = qs.copy()
    qs_bad[20:24, 2] -= 0.04
    q_fixed, t_fixed = stage.project(qs_bad, fr, 30.0, foot_w=np.ones((44, 2)))
    assert t_fixed["projection_frames"] > 0
    np.testing.assert_array_equal(q_fixed[:12], qs_bad[:12])
    np.testing.assert_array_equal(q_fixed[34:], qs_bad[34:])
    assert float(np.min(q_fixed[20:24, 2] - qs_bad[20:24, 2])) > 0.01


def test_limit_rows_ease_into_the_limit(stage):
    """A joint limit lowered into the joint's smoothed path: without the limit rows (``smooth_w_limit_deg`` 0) the
    smoothing runs past it and the final clip stops the joint dead at the limit (an acceleration kink); with them the
    joint eases into and out of the limit."""
    T = 44
    fr = _synthetic_frames(stage, T=T)
    fr = {**fr, "trunk_rmat": stage.trunk_targets(fr)}
    q, _ = stage.sweep(fr, 30.0)
    nqf = stage.robot.nq_floating
    j = stage.joint_names.index("left_shoulder_pitch_joint")
    q_max = stage.loco.q_max
    w0, hi0 = stage.cfg["smooth_w_limit_deg"], float(q_max[j])
    acc = {}
    try:
        stage.cfg["smooth_w_limit_deg"] = 0.0
        free = stage.refine(q, fr, np.ones((T, 2)), 30.0)[0][:, nqf + j]
        q_max[j] = free.min() + 0.6 * (free.max() - free.min())
        for w in (0.0, 30.0):
            stage.cfg["smooth_w_limit_deg"] = w
            col = stage.refine(q, fr, np.ones((T, 2)), 30.0)[0][:, nqf + j]
            assert (col <= q_max[j] + 1e-12).all() and (col >= q_max[j] - 1e-9).sum() >= 3
            acc[w] = float(np.abs(np.diff(col, 2)).max())
    finally:
        stage.cfg["smooth_w_limit_deg"], q_max[j] = w0, hi0
    assert acc[30.0] < 0.5 * acc[0.0], acc
