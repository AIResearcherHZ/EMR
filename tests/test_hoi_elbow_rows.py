"""Elbow posture rows of the hand_first smoothing (``tasks/hoi/elbow_rows.py``): on by default and off at
weight 0, the null vector keeps the palm, the row Jacobian matches finite differences, the normal equations equal the dense
``A^T W A`` / ``-A^T W r``, and the torso-frame target transfer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation


@pytest.fixture(scope="module")
def stage():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.body_stage import BodyStage

    return BodyStage("unitree_g1_sharpa_wave", dict(DEFAULTS))


def _q(stage, T: int, seed: int = 0) -> np.ndarray:
    """Random configurations around the default pose with bent elbows."""
    r = stage.robot
    rng = np.random.default_rng(seed)
    q = np.tile(np.asarray(r.default_configuration, dtype=np.float64), (T, 1))
    q[:, 7:] += 0.2 * rng.standard_normal((T, r.nq - 7))
    names = list(stage.joint_names)
    for sd in ("left", "right"):
        q[:, 7 + names.index(f"{sd}_elbow_joint")] = 0.9
    q[:, 3:7] = Rotation.from_rotvec(0.2 * rng.standard_normal((T, 3))).as_quat(scalar_first=True)
    return q


FINAL = {"smooth_w_elbow_cm": 0.0}  # the smoothing without elbow rows (the other elbow keys are then unused)


def test_final_settings_add_nothing(stage):
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import SmoothElbowRows, rows_on, smooth_frames
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS

    assert rows_on(DEFAULTS)  # on by default
    assert not rows_on({**DEFAULTS, **FINAL})
    body = SimpleNamespace()  # not touched when off
    assert smooth_frames({**DEFAULTS, **FINAL}, body, np.eye(3), np.zeros((3, 2))) == {}
    cfg = stage.cfg
    try:
        stage.cfg = {**cfg, **FINAL}
        assert SmoothElbowRows.build(stage, 3, {"elbow_dir_h": np.zeros((3, 2, 3))}) is None
    finally:
        stage.cfg = cfg
    # free-frame scale: blend 1 keeps the weight, blend 0 takes smooth_elbow_free_scale
    b2 = SimpleNamespace(positions=np.random.default_rng(0).standard_normal((3, 4, 3)), rotations=np.tile(np.eye(3), (3, 4, 1, 1)),
                         index=lambda n: {"left_shoulder": 0, "left_elbow": 1, "right_shoulder": 2, "right_elbow": 3, "spine3": 0}[n])
    out = smooth_frames({**DEFAULTS, "smooth_elbow_free_scale": 0.3}, b2, np.eye(3), np.array([[1.0, 0.0]] * 3))
    np.testing.assert_allclose(out["elbow_w"], [[0.3, 1.0]] * 3)  # palm order (right, left) -> arm order (left, right)


def test_null_vector_keeps_the_palm_and_row_jacobian_matches_fd(stage):
    """A step along the arm's palm null vector moves the palm by O(eps^2) only; the elbow residual moves as
    ``(J_E - J_S) d`` predicts."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.elbow_rows import ARM_SIDES, PALM_SIDES, arm_columns, null_vectors, residuals

    T = 2
    r = stage.robot
    prog, _ = stage._linearize_program(T)
    q = _q(stage, T)
    pos = np.zeros((T, 2, 3))
    rmat = np.tile(np.eye(3), (T, 2, 1, 1))
    trot = jnp.asarray(rmat)  # pelvis, torso orientation targets (unused here)
    e, Jp, _, _, _, Pa, Ja, *_ = (np.asarray(x) for x in prog["lin"](jnp.asarray(q), jnp.asarray(pos), jnp.asarray(rmat), trot))
    cols = arm_columns(stage.joint_names, stage.active, r.nv_floating)
    u = np.tile(np.array([0.0, 0.0, -1.0]), (T, 2, 1))
    eps = 1e-5
    for k, sd in enumerate(ARM_SIDES):
        pk = PALM_SIDES.index(sd)
        nv = null_vectors(Jp[:, pk][:, :, cols[k]])
        np.testing.assert_allclose(np.linalg.norm(nv, axis=1), 1.0, atol=1e-12)
        for t in range(T):
            d = np.zeros(len(stage.active))
            d[cols[k]] = eps * nv[t]
            v = np.zeros(r.nv)
            v[stage.active] = d
            q2 = np.asarray(r.integrate(jnp.asarray(q[t]), jnp.asarray(v), 1.0))
            e2, _, _, _, _, Pa2, *_ = (np.asarray(x)[0] for x in prog["lin"](
                jnp.asarray(np.tile(q2, (T, 1))), jnp.asarray(pos), jnp.asarray(rmat), trot))
            assert np.abs(e2[pk, :3] - e[t, pk, :3]).max() < 1e-9  # palm position: second order only
            assert np.abs(e2[pk, 3:] - e[t, pk, 3:]).max() < 1e-9  # palm rotation
            moved = np.linalg.norm(Pa2[k, 1] - Pa[t, k, 1])
            assert moved > 1e-7  # the elbow does move (~0.03-0.1 m per rad of the unit null step)
            r0 = residuals(Pa[t, k, 0], Pa[t, k, 1], u[t, k])
            r1 = residuals(Pa2[k, 0], Pa2[k, 1], u[t, k])
            Jv = Ja[t, k, 1] - Ja[t, k, 0]
            np.testing.assert_allclose((Pa2[k, 1] - Pa2[k, 0]) - (Pa[t, k, 1] - Pa[t, k, 0]), Jv @ d, atol=1e-11)
            vh = (Pa[t, k, 1] - Pa[t, k, 0]) / np.linalg.norm(Pa[t, k, 1] - Pa[t, k, 0])
            Jr = (np.eye(3) - np.outer(u[t, k], vh)) @ Jv
            np.testing.assert_allclose(r1 - r0, Jr @ d, atol=1e-11)


def test_normal_equations_equal_dense_rows():
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import add_elbow_rows, null_vectors, residuals

    rng = np.random.default_rng(1)
    T, n = 3, 20
    cols = np.array([[6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19]])
    Pa = rng.standard_normal((T, 2, 3, 3))
    Ja = rng.standard_normal((T, 2, 3, 3, n))
    Jp = rng.standard_normal((T, 2, 6, n))
    u = rng.standard_normal((T, 2, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    w = rng.uniform(1, 3, (T, 2))
    Hb, g0 = np.zeros((T, n, n)), np.zeros((T, n))
    add_elbow_rows(Hb, g0, Pa, Ja, Jp, cols, u, w)
    H2, g2 = np.zeros((T, n, n)), np.zeros((T, n))
    for t in range(T):
        for k in range(2):
            v = Pa[t, k, 1] - Pa[t, k, 0]
            Jr = (np.eye(3) - np.outer(u[t, k], v / np.linalg.norm(v))) @ (Ja[t, k, 1] - Ja[t, k, 0])
            nv = null_vectors(Jp[t, 1 - k][:, cols[k]])  # palm order (right, left), arm order (left, right)
            N = np.zeros((n, n))
            N[np.ix_(cols[k], cols[k])] = np.outer(nv, nv)
            A = Jr @ N
            rr = residuals(Pa[t, k, 0], Pa[t, k, 1], u[t, k])
            H2[t] += w[t, k] ** 2 * A.T @ A
            g2[t] -= w[t, k] ** 2 * A.T @ rr
    np.testing.assert_allclose(Hb, H2, atol=1e-10)
    np.testing.assert_allclose(g0, g2, atol=1e-10)
    Hb, g0 = np.zeros((T, n, n)), np.zeros((T, n))
    add_elbow_rows(Hb, g0, Pa, Ja, Jp, cols, u, np.zeros((T, 2)))
    assert not Hb.any() and not g0.any()


def test_torso_target_transfer():
    """The human direction in the human torso frame lands at the same torso coordinates on the robot."""
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import target_dirs

    rng = np.random.default_rng(2)
    T = 4
    Rh = Rotation.from_rotvec(rng.standard_normal((T, 3))).as_matrix()
    Rr = Rotation.from_rotvec(rng.standard_normal((T, 3))).as_matrix()
    u = rng.standard_normal((T, 2, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    out = target_dirs({"elbow_dir_h": u, "elbow_torso_h": Rh}, Rr)
    np.testing.assert_allclose(np.einsum("tji,tkj->tki", Rr, out), np.einsum("tji,tkj->tki", Rh, u), atol=1e-12)
    np.testing.assert_allclose(target_dirs({"elbow_dir_h": u}, None), u)


def test_hold_keeps_stiffness_without_pull_and_start_iter_skips():
    """``hold``: same normal matrix, zero right-hand side (the target is the current direction); before
    ``smooth_elbow_start_iter`` nothing is added."""
    from extreme_motion_retargeting.tasks.hoi.elbow_rows import SmoothElbowRows, add_elbow_rows

    rng = np.random.default_rng(3)
    T, n = 3, 20
    cols = np.array([[6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19]])
    Pa = rng.standard_normal((T, 2, 3, 3))
    Ja = rng.standard_normal((T, 2, 3, 3, n))
    Jp = rng.standard_normal((T, 2, 6, n))
    w = rng.uniform(1, 3, (T, 2))
    cur = Pa[:, :, 1] - Pa[:, :, 0]
    cur /= np.linalg.norm(cur, axis=-1, keepdims=True)
    Hb, g0 = np.zeros((T, n, n)), np.zeros((T, n))
    add_elbow_rows(Hb, g0, Pa, Ja, Jp, cols, cur, w)
    assert np.abs(g0).max() < 1e-12 and np.abs(Hb).max() > 0

    rows = SmoothElbowRows.__new__(SmoothElbowRows)
    rows.start_iter, rows.hold_iters = 1, 1
    calls = []
    rows.add = lambda *a, hold=False: calls.append(hold)  # noqa: E731
    for it in range(4):
        rows.add_at(it, 4, None, None, None, None, None, None)
    assert calls == [False, False, True]
