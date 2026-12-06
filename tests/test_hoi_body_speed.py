"""Equivalence, safety and speed tests of the HOI ``BodyStage`` speedups (``hand_first`` and ``hand_first_fast``)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


def _ref_narrow(stage, tfs: np.ndarray, gaps: np.ndarray, mask: np.ndarray, narrow: float):
    a, b = np.asarray(stage.sc.blocks["a"]), np.asarray(stage.sc.blocks["b"])
    out = np.zeros_like(mask)
    hmin = np.full(len(mask), np.inf)
    idx = np.flatnonzero(mask)
    idx = idx[gaps[:, idx].min(0) - stage._sc_extra < narrow + 1e-6]
    for pair in idx:
        la, lb, off, extra = stage._pair_table(int(pair))
        fr = np.flatnonzero(gaps[:, pair] - extra < narrow + 1e-6)
        if not len(fr) or not off.size:
            continue
        Ta, Tb = tfs[fr, a[pair]], tfs[fr, b[pair]]
        pa = np.matmul(la, Ta[:, :3, :3].transpose(0, 2, 1))
        pb = np.matmul(lb, Tb[:, :3, :3].transpose(0, 2, 1)) + (Tb[:, :3, 3] - Ta[:, :3, 3])[:, None]
        d2 = (pa * pa).sum(-1)[:, :, None] + (pb * pb).sum(-1)[:, None, :] - 2.0 * np.matmul(pa, pb.transpose(0, 2, 1))
        hmin[pair] = (np.sqrt(np.maximum(d2, 0.0)) - off).min()
        out[pair] = hmin[pair] < narrow
    return out, hmin


def _random_q(stage, T: int, seed: int = 0) -> np.ndarray:
    r = stage.robot
    rng = np.random.default_rng(seed)
    q = np.tile(np.asarray(r.default_configuration, dtype=np.float64), (T, 1))
    q[:, :2] += 0.05 * rng.standard_normal((T, 2))
    q[:, 3:7] = Rotation.from_rotvec(0.15 * rng.standard_normal((T, 3))).as_quat(scalar_first=True)
    q[:, 7:] = np.clip(
        q[:, 7:] + 0.25 * rng.standard_normal((T, r.nq - 7)),
        stage.loco.q_min,
        stage.loco.q_max,
    )
    return q


def _synthetic_frames(stage, T: int = 40, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    q_stand = np.asarray(stage.robot.default_configuration, dtype=np.float64).copy()
    tfs0, _ = stage._transforms(q_stand[None])
    fj = stage.loco.floor_point_joints
    fp = stage.loco.floor_points
    z_min = float((np.einsum("pj,pj->p", tfs0[0, fj, 2, :3], fp) + tfs0[0, fj, 2, 3]).min())
    q_stand[2] -= z_min
    tfs0, _ = stage._transforms(q_stand[None])

    n_poses = len(stage.loco.pose_joints)
    poses = np.zeros((T, n_poses, 7), dtype=np.float64)
    poses[:, :, 3] = 1.0
    cfg_frames = stage.loco.config.frames
    for i, f in enumerate(cfg_frames):
        j = stage.model.link_joint_index(f.robot)
        poses[:, i, :3] = tfs0[0, j, :3, 3]
        R_hum = tfs0[0, j, :3, :3] @ f.rot_offset_matrix().T
        poses[:, i, 3:] = Rotation.from_matrix(R_hum).as_quat(scalar_first=True)
    hip_c = stage.model.link_position(stage.loco.config.scaling.robot_hip_center, tfs0[0])
    for i in range(len(cfg_frames), n_poses):
        poses[:, i, :3] = hip_c

    t = np.linspace(0.0, 2.0 * np.pi, T)
    palms = np.asarray(stage.palm_poses(np.tile(q_stand, (T, 1))), dtype=np.float64)
    palm_pos = palms[:, :, :3, 3].copy()
    palm_pos[:, 0, 0] += 0.06 * np.sin(t)
    palm_pos[:, 1, 0] += 0.06 * np.sin(t)
    palm_pos[:, 0, 1] += 0.04 * (1.0 - np.cos(t))
    palm_pos[:, 1, 1] -= 0.04 * (1.0 - np.cos(t))
    palm_rmat = palms[:, :, :3, :3].copy()
    n_fingers = len(stage.finger_q)
    fq_act = stage.finger_q - stage.robot.nq_floating
    fingers = np.clip(
        np.zeros((T, n_fingers), dtype=np.float64) + 0.005 * rng.standard_normal((1, n_fingers)),
        stage.loco.q_min[fq_act],
        stage.loco.q_max[fq_act],
    )
    params = np.tile(np.array([1.0, 1.0, 0.0], dtype=np.float64), (T, 1))
    return {
        "poses": np.ascontiguousarray(poses),
        "params": np.ascontiguousarray(params),
        "contact": np.ones((T, 2), dtype=np.float64),
        "palm_pos": np.ascontiguousarray(palm_pos),
        "palm_rmat": np.ascontiguousarray(palm_rmat),
        "palm_w": np.ones((T, 2), dtype=np.float64),
        "fingers": np.ascontiguousarray(fingers),
        "head_pos": np.zeros((T, 1, 3), dtype=np.float64),
        "head_rmat": np.tile(np.eye(3), (T, 1, 1, 1)),
        "head_w": np.zeros((T, 1), dtype=np.float64),
    }


@pytest.fixture(scope="module")
def stage():
    pytest.importorskip("frax")
    from extreme_motion_retargeting.tasks.hoi.body_stage import BodyStage
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS

    try:
        return BodyStage("unitree_g1_sharpa_wave", dict(DEFAULTS))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))


def test_coarsened_slot_and_block_constants(stage):
    from extreme_motion_retargeting.solvers.block_programs import map_count
    from extreme_motion_retargeting.tasks.hoi.body_stage import LIN_BLOCKS, SC_BIG_SLOTS, SC_SLOT_SIZES, SC_SMALL_SLOTS

    assert SC_SMALL_SLOTS == (64, 256) and SC_BIG_SLOTS == (16, 64, 256)
    assert SC_SLOT_SIZES == (16, 64, 256)
    assert LIN_BLOCKS == (128, 256)
    # Verify all typical clip link-pair counts (1..40) map to a single canonical sc_key -> 0 steady-state recompiles
    ctrl = np.flatnonzero(stage.sc_controllable)
    keys = set()
    for count in (1, 5, 15, 25, 31, 36):
        mask = np.zeros(stage.sc.num_link_pairs, dtype=bool)
        mask[ctrl[:count]] = True
        _, sc_key, _ = stage._sc_slots(mask)
        keys.add(sc_key)
    assert len(keys) == 1
    mc = map_count()
    if mc is not None:
        with open("/proc/self/maps", "rb") as f:
            expected = sum(1 for _ in f)
        assert abs(mc - expected) <= 32


def test_null_vectors_householder_equivalence_and_speed():
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import null_vectors

    rng = np.random.default_rng(42)
    for shape in ((6, 7), (15, 6, 7), (2, 64, 6, 7)):
        A = rng.standard_normal(shape)
        nv = null_vectors(A)
        assert nv.shape == shape[:-2] + (7,)
        np.testing.assert_allclose(np.linalg.norm(nv, axis=-1), 1.0, atol=1e-13)
        res = np.einsum("...ij,...j->...i", A, nv)
        np.testing.assert_allclose(res, 0.0, atol=1e-12)
        _, _, vt = np.linalg.svd(A)
        nv_svd = vt[..., -1, :]
        P_qr = nv[..., :, None] * nv[..., None, :]
        P_svd = nv_svd[..., :, None] * nv_svd[..., None, :]
        np.testing.assert_allclose(P_qr, P_svd, atol=1e-11)

    # Degenerate / rank-deficient 6x7 case: still returns unit null vector with A @ n == 0
    A_deg = rng.standard_normal((8, 6, 7))
    A_deg[:, 5] = A_deg[:, 0] - 0.5 * A_deg[:, 2]
    nv_deg = null_vectors(A_deg)
    np.testing.assert_allclose(np.linalg.norm(nv_deg, axis=-1), 1.0, atol=1e-13)
    np.testing.assert_allclose(np.einsum("tij,tj->ti", A_deg, nv_deg), 0.0, atol=1e-12)

    # Speed check on 1,248 matrices (624 frames x 2 arms), CPU time median of 11 reps
    big = rng.standard_normal((1248, 6, 7))
    _ = null_vectors(big)
    _ = np.linalg.svd(big)[2][..., -1, :]
    qr_times, svd_times = [], []
    for _ in range(11):
        c0 = time.process_time()
        _ = null_vectors(big)
        qr_times.append(time.process_time() - c0)
        c1 = time.process_time()
        _ = np.linalg.svd(big)[2][..., -1, :]
        svd_times.append(time.process_time() - c1)
    assert float(np.median(qr_times)) < 0.65 * float(np.median(svd_times))


def test_band_assemble_exact_and_fast():
    from extreme_motion_retargeting.tasks.hoi.body_stage import _Band

    rng = np.random.default_rng(7)
    T, n = 120, 35
    band = _Band(T, n)
    static = rng.standard_normal((band.u + 1, T * n))
    Hd = rng.standard_normal((T, n, n))
    Hd = 0.5 * (Hd + Hd.transpose(0, 2, 1))
    Hn = rng.standard_normal((T - 1, n, n))

    ab = band.assemble(static, Hd, Hn)
    ref = static + band.blocks(Hd) + band.next_blocks(Hn)
    np.testing.assert_allclose(ab, ref, rtol=0, atol=0)

    ab_no_hn = band.assemble(static, Hd, None)
    ref_no_hn = static + band.blocks(Hd)
    np.testing.assert_allclose(ab_no_hn, ref_no_hn, rtol=0, atol=0)


def test_solve_select_false_skips_pair_selection(stage):
    fr = _synthetic_frames(stage, T=24, seed=1)
    q_sel, info_sel = stage.solve(fr, 30.0, second=False, select=True)
    q_nosel, info_nosel = stage.solve(fr, 30.0, second=False, select=False)
    np.testing.assert_allclose(q_nosel, q_sel, rtol=0, atol=0)
    assert "sc_link_pairs" in info_sel
    assert "sc_link_pairs" not in info_nosel
    assert stage._last_mask is None


def test_vectorized_narrow_and_root_poses_tfs_reuse(stage):
    q = _random_q(stage, T=36, seed=3)
    tfs, _ = stage._transforms(q)
    gaps = stage._bound_gaps(tfs)
    mask0 = (gaps.min(0) < 0.12) & stage.sc_controllable
    assert mask0.any()

    ref_out, ref_hmin = _ref_narrow(stage, tfs[::2], gaps[::2], mask0, 0.04)
    got_out = stage._narrow(tfs[::2], gaps[::2], mask0, 0.04)
    got_hmin = stage._last_hmin.copy()

    np.testing.assert_array_equal(got_out, ref_out)
    finite = np.isfinite(ref_hmin) | np.isfinite(got_hmin)
    np.testing.assert_allclose(got_hmin[finite], ref_hmin[finite], rtol=1e-12, atol=1e-12)

    pel_direct = stage._root_poses(q)
    pel_reused = stage._root_poses(q, tfs=tfs)
    np.testing.assert_allclose(pel_reused, pel_direct, rtol=0, atol=1e-14)


def test_fused_lin_outputs_and_smooth(stage):
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi import head_still
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import torso_program
    from extreme_motion_retargeting.tasks.hoi.leg_rows import hip_centre_program, hip_links

    T = 28
    q = _random_q(stage, T, seed=5)
    pos = np.zeros((T, 2, 3))
    rmat = np.tile(np.eye(3), (T, 2, 1, 1))
    trot = np.tile(np.eye(3), (T, 2, 1, 1))
    prog, _ = stage._linearize_program(T)
    outs = [np.asarray(x) for x in prog["lin"](jnp.asarray(q), jnp.asarray(pos), jnp.asarray(rmat), jnp.asarray(trot))]
    assert len(outs) == 15
    p_hc, J_hc, R_torso = outs[12], outs[13], outs[14]

    hips = [stage.model.link_joint_index(h) for h in hip_links(stage)]
    hc_prog = hip_centre_program(stage.robot, hips, stage.active, T)
    p_ref, J_ref = (np.asarray(x) for x in hc_prog(jnp.asarray(q)))
    rt_prog = torso_program(stage.robot, stage.torso_joint, T)
    R_ref = np.asarray(rt_prog(jnp.asarray(q)))

    np.testing.assert_allclose(p_hc, p_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(J_hc, J_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(R_torso, R_ref, rtol=1e-13, atol=1e-13)

    # Full smooth call with leg, elbow and head_still rows active
    fr = _synthetic_frames(stage, T=T, seed=6)
    q_ik, _ = stage.solve(fr, 30.0, second=True)
    sfr = {
        **fr,
        "arm_dir": np.tile(np.array([0.0, 0.0, -1.0]), (T, 2, 2, 1)),
        "pelvis_xy": np.zeros((T, 2)),
        "hip_xy": np.zeros((T, 2)),
        "knee_flex": np.full((T, 2), 0.25),
        "elbow_dir_h": np.tile(np.array([0.0, 0.2, -0.98]) / np.hypot(0.2, 0.98), (T, 2, 1)),
        "elbow_torso_h": np.tile(np.eye(3), (T, 1, 1)),
        "elbow_w": np.ones((T, 2)),
        "trunk_rmat": stage.trunk_targets(fr),
        head_still.KEY_W: np.ones(T),
        head_still.KEY_H: np.zeros((T, 3)),
    }
    qs, ts = stage.smooth(q_ik, sfr, np.ones((T, 2)), 30.0)
    assert qs.shape == q_ik.shape
    assert np.isfinite(qs).all()
    assert ts["smooth_s"] >= 0.0


def test_windowed_resolve_continuity_and_prefix_invariance(stage):
    T = 48
    fr = _synthetic_frames(stage, T=T, seed=9)
    q0, _ = stage.solve(fr, 30.0, second=True)

    # Perturb palm targets only inside [20:32]
    fr_mod = {k: np.array(v, copy=True) for k, v in fr.items()}
    bump = np.zeros(T)
    bump[22:30] = np.sin(np.linspace(0.0, np.pi, 8)) * 0.03
    fr_mod["palm_pos"][:, 0, 2] += bump

    win = np.zeros(T, dtype=bool)
    win[14:38] = True
    q_win, info_win = stage.resolve(fr_mod, 30.0, q0, window=win)
    assert q_win.shape == q0.shape
    assert info_win["resolve_passes"] >= 1
    # Prefix before window is strictly untouched
    np.testing.assert_array_equal(q_win[:14], q0[:14])
    # Inside perturbed region, trajectory responds toward shifted target
    assert np.max(np.abs(q_win[22:30] - q0[22:30])) > 1e-3
    # No joint-space jump anywhere across boundaries
    nqf = stage.robot.nq_floating
    max_step = float(np.max(np.abs(np.diff(q_win[:, nqf:], axis=0))))
    assert max_step < 0.35

    # Empty window is a fast no-op
    q_empty, info_empty = stage.resolve(fr_mod, 30.0, q0, window=np.zeros(T, dtype=bool))
    np.testing.assert_array_equal(q_empty, q0)
    assert info_empty["resolve_passes"] == 0


def test_pass2_warm_improves_two_step_tracking():
    pytest.importorskip("frax")
    from extreme_motion_retargeting.tasks.hoi.body_stage import BodyStage
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS

    try:
        st_ref = BodyStage("unitree_g1_sharpa_wave", {**DEFAULTS, "steps_per_frame": 3, "pass2_warm": False})
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    st_cold2 = BodyStage("unitree_g1_sharpa_wave", {**DEFAULTS, "steps_per_frame": 2, "pass2_warm": False})
    st_warm2 = BodyStage("unitree_g1_sharpa_wave", {**DEFAULTS, "steps_per_frame": 2, "pass2_warm": True})

    fr = _synthetic_frames(st_ref, T=36, seed=11)
    # Add rapid pelvis/hip dip across all frames (incl. hip_center aux joints) so 2-step cold lags behind 3-step reference
    dip = 0.12 * np.sin(np.linspace(0.0, 3.0 * np.pi, 36)) ** 2
    fr["poses"][:, :, 2] -= dip[:, None]
    fr["palm_pos"][:, :, 2] -= dip[:, None]

    q_ref, _ = st_ref.solve(fr, 30.0, second=True)
    q_cold2, _ = st_cold2.solve(fr, 30.0, second=True)
    q_warm2, _ = st_warm2.solve(fr, 30.0, second=True)

    nqf = st_ref.robot.nq_floating
    err_cold = float(np.sqrt(np.mean((q_cold2[:, nqf:] - q_ref[:, nqf:]) ** 2)))
    err_warm = float(np.sqrt(np.mean((q_warm2[:, nqf:] - q_ref[:, nqf:]) ** 2)))
    assert err_warm < err_cold


def test_reduced_diff_ik_qp_equivalence(stage):
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.body_stage import _frax_parts

    F = _frax_parts()
    fr = _synthetic_frames(stage, T=8, seed=19)
    first = jax.tree.map(lambda x: jnp.asarray(x[0]), fr)
    row = stage.loco.preprocess(first)
    for k in ("palm_pos", "palm_rmat", "palm_w", "fingers", "head_pos", "head_rmat", "head_w"):
        row[k] = first[k]
    ctrl = np.flatnonzero(stage.sc_controllable)
    mask = np.zeros(stage.sc.num_link_pairs, dtype=bool)
    mask[ctrl[:10]] = True
    sc, _, sc_tables = stage._sc_slots(mask)
    row_sc = {**row, "sc": jax.tree.map(jnp.asarray, sc_tables)}
    cons = stage.full_constraints + (sc,)
    solver = F["ReducedDiffIKSolver"](
        stage.robot, stage.tasks, cons, stage.active,
        regularization=stage.regularization, solver_tol=stage.solver_tol,
    )
    q0 = jnp.asarray(_random_q(stage, T=1, seed=21)[0])
    P, c, G, h, A, b, cost = solver._qp_reduced(q0, row_sc)
    P_ref, c_ref, G_ref, h_ref, _, _, cost_ref = solver._qp(q0, row_sc)
    idx = stage.active
    np.testing.assert_allclose(np.asarray(P), np.asarray(P_ref)[np.ix_(idx, idx)], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c), np.asarray(c_ref)[idx], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(G), np.asarray(G_ref)[:, idx], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(h), np.asarray(h_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(cost), float(cost_ref), rtol=1e-12, atol=1e-12)
    assert A is None and b is None


def test_track_gated_skips_clean_and_repairs_violated_window(stage):
    fr = _synthetic_frames(stage, T=44, seed=15)
    t = np.linspace(0.0, 2.0 * np.pi, 44)
    fr["palm_pos"][:, 0, 1] -= 0.05 + 0.08 * (1.0 - np.cos(t))
    fr["palm_pos"][:, 1, 1] += 0.05 + 0.08 * (1.0 - np.cos(t))
    q_ik, _ = stage.solve(fr, 30.0, second=True)

    cfg_orig = stage.cfg
    try:
        stage.cfg = {**cfg_orig, "track_gated": True, "track_steps": 1}
        qs, _ = stage.smooth(q_ik, {**fr, "palm_w": fr["palm_w"]}, np.ones((44, 2)), 30.0)
        q_clean, t_clean = stage.track(qs, fr, 30.0)
        assert q_clean.shape == qs.shape
        np.testing.assert_array_equal(q_clean, qs)
        assert t_clean["track_s"] >= 0.0

        qs_bad = qs.copy()
        qs_bad[20:24, 2] -= 0.04
        q_fixed, _ = stage.track(qs_bad, fr, 30.0)
        np.testing.assert_array_equal(q_fixed[:12], qs_bad[:12])
        np.testing.assert_array_equal(q_fixed[34:], qs_bad[34:])
        assert float(np.min(q_fixed[20:24, 2] - qs_bad[20:24, 2])) > 0.01

        fr_sc = {k: np.array(v, copy=True) for k, v in fr.items()}
        fr_sc["palm_pos"][20:24, 0, 1] = 0.01
        fr_sc["palm_pos"][20:24, 1, 1] = -0.01
        q_ik_sc, _ = stage.solve(fr_sc, 30.0, second=False)
        qs_sc = qs.copy()
        qs_sc[20:24] = q_ik_sc[20:24]
        q_sc_fixed, _ = stage.track(qs_sc, fr_sc, 30.0)
        np.testing.assert_array_equal(q_sc_fixed[:12], qs_sc[:12])
        np.testing.assert_array_equal(q_sc_fixed[34:], qs_sc[34:])
        assert np.max(np.abs(q_sc_fixed[20:24] - qs_sc[20:24])) > 1e-3
    finally:
        stage.cfg = cfg_orig
