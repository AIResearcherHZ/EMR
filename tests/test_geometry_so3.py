"""Unit tests for backend-agnostic SO(3) / quaternion primitives (:mod:`emr.geometry.so3`)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr.geometry import so3


def test_import_so3_pulls_in_neither_torch_nor_jax():
    """Importing ``emr.geometry.so3`` must stay pure-NumPy so low-memory paths stay lean."""
    code = "import sys, emr.geometry.so3; print(int('torch' in sys.modules), int('jax' in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]


def test_rodrigues_and_matrix_to_rotvec_roundtrip_and_boundaries():
    rng = np.random.default_rng(7)
    axes = rng.normal(size=(32, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    angles = np.concatenate([[0.0, 1e-10, 1e-7, 1e-5, 1e-3, 0.5, 2.5, np.pi - 1e-3], rng.uniform(0.0, 3.0, 24)])
    rotvecs = axes * angles[:, None]

    rmat = so3.rodrigues(rotvecs)
    ref = Rotation.from_rotvec(rotvecs).as_matrix()
    np.testing.assert_allclose(rmat, ref, atol=1e-12)
    np.testing.assert_allclose(rmat @ np.swapaxes(rmat, -1, -2), np.broadcast_to(np.eye(3), rmat.shape), atol=1e-12)

    recovered = so3.matrix_to_rotvec(rmat)
    np.testing.assert_allclose(recovered, rotvecs, atol=1e-9)
    # Single-matrix input shape [3, 3] -> [3]
    np.testing.assert_allclose(so3.matrix_to_rotvec(rmat[4]), rotvecs[4], atol=1e-10)


def test_quaternion_exp_mul_log_matrix_and_slerp():
    rng = np.random.default_rng(11)
    rv0 = rng.normal(scale=0.8, size=(16, 3))
    rv1 = rng.normal(scale=0.8, size=(16, 3))
    rv0[0] = 0.0
    rv1[1] = rv0[1] + 1e-9

    q0 = so3.quat_exp(rv0)
    q1 = so3.quat_exp(rv1)
    np.testing.assert_allclose(np.linalg.norm(q0, axis=-1), 1.0, atol=1e-14)
    np.testing.assert_allclose(so3.quat_norm(3.0 * q0), q0, atol=1e-14)
    np.testing.assert_allclose(so3.quat_log(q0), rv0, atol=1e-12)
    np.testing.assert_allclose(so3.quat_log(-q0), rv0, atol=1e-12)
    rm0 = so3.quat_to_matrix(q0)
    np.testing.assert_allclose(rm0, so3.rodrigues(rv0), atol=1e-12)
    np.testing.assert_allclose(so3.quat_to_matrix(so3.matrix_to_quat(rm0)), rm0, atol=1e-12)
    # 180-degree rotations exercise all Shepperd branches
    for axis in np.eye(3):
        rm_pi = so3.rodrigues(np.pi * axis)
        np.testing.assert_allclose(so3.quat_to_matrix(so3.matrix_to_quat(rm_pi)), rm_pi, atol=1e-12)

    # Relative log matches R0^T R1
    rel = so3.quat_log_rel(q0, q1)
    r_rel = np.swapaxes(so3.quat_to_matrix(q0), -1, -2) @ so3.quat_to_matrix(q1)
    np.testing.assert_allclose(so3.rodrigues(rel), r_rel, atol=1e-11)
    # Sign-flip invariance on q1
    np.testing.assert_allclose(so3.quat_log_rel(q0, -q1), rel, atol=1e-12)

    # Slerp endpoints and midpoint (including sign-flipped hemisphere)
    np.testing.assert_allclose(
        so3.quat_to_matrix(so3.quat_slerp(q0[3], -q1[3], 0.0)), so3.quat_to_matrix(q0[3]), atol=1e-12
    )
    np.testing.assert_allclose(
        so3.quat_to_matrix(so3.quat_slerp(q0[3], -q1[3], 1.0)), so3.quat_to_matrix(q1[3]), atol=1e-12
    )
    q_mid = so3.quat_slerp(q0[3], -q1[3], 0.5)
    q_mid_ref = so3.quat_mul(q0[3], so3.quat_exp(0.5 * rel[3]))
    np.testing.assert_allclose(so3.quat_to_matrix(q_mid), so3.quat_to_matrix(q_mid_ref), atol=1e-12)


def test_right_jacobian_inv_matches_finite_differences():
    rng = np.random.default_rng(19)
    phis = np.vstack(
        [np.zeros(3), np.array([1e-6, -2e-6, 1e-6]), np.array([5e-4, 5e-4, -5e-4]), rng.normal(scale=0.9, size=(5, 3))]
    )
    jr_inv = so3.right_jacobian_inv(phis)
    eps = 1e-7
    for idx, phi in enumerate(phis):
        r0 = so3.rodrigues(phi)
        fd = np.zeros((3, 3))
        for k in range(3):
            dw = np.zeros(3)
            dw[k] = eps
            p_plus = so3.matrix_to_rotvec(r0 @ so3.rodrigues(dw))
            p_minus = so3.matrix_to_rotvec(r0 @ so3.rodrigues(-dw))
            fd[:, k] = (p_plus - p_minus) / (2.0 * eps)
        np.testing.assert_allclose(jr_inv[idx], fd, atol=1e-6)


def test_axis_angle_nearest_preserves_rotation():
    rng = np.random.default_rng(23)
    w = rng.normal(scale=0.6, size=(12, 3))
    w_ref = w + rng.normal(scale=0.1, size=(12, 3))
    # Shift w by 2*pi along its own axis (same SO(3) element, far chart)
    th = np.linalg.norm(w, axis=-1, keepdims=True)
    w_shifted = w - 2.0 * np.pi * (w / th)
    recharted = so3.axis_angle_nearest(w_shifted, w_ref)
    np.testing.assert_allclose(recharted, w, atol=1e-12)
    np.testing.assert_allclose(so3.rodrigues(recharted), so3.rodrigues(w), atol=1e-12)


def test_numpy_and_jax_parity_and_finite_grad():
    from emr.solvers.jax_setup import configure_jax_env, enable_x64

    configure_jax_env()
    enable_x64()
    import jax
    import jax.numpy as jnp

    rng = np.random.default_rng(31)
    rv = rng.normal(scale=0.7, size=(8, 3))
    rv[0] = 0.0
    rv[1] = [1e-6, 0.0, 0.0]
    rv2 = rng.normal(scale=0.7, size=(8, 3))

    q0_np, q1_np = so3.quat_exp(rv), so3.quat_exp(rv2)
    q0_j, q1_j = so3.quat_exp(jnp.asarray(rv), jnp), so3.quat_exp(jnp.asarray(rv2), jnp)

    np.testing.assert_allclose(np.asarray(so3.skew(jnp.asarray(rv), jnp)), so3.skew(rv), atol=1e-15)
    np.testing.assert_allclose(np.asarray(so3.rodrigues(jnp.asarray(rv), jnp)), so3.rodrigues(rv), atol=1e-14)
    np.testing.assert_allclose(np.asarray(q0_j), q0_np, atol=1e-14)
    np.testing.assert_allclose(np.asarray(so3.quat_mul(q0_j, q1_j, jnp)), so3.quat_mul(q0_np, q1_np), atol=1e-14)
    np.testing.assert_allclose(np.asarray(so3.quat_norm(2.5 * q0_j, jnp)), so3.quat_norm(2.5 * q0_np), atol=1e-14)
    np.testing.assert_allclose(np.asarray(so3.quat_log(q0_j, jnp)), so3.quat_log(q0_np), atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(so3.quat_log_rel(q0_j, q1_j, jnp)), so3.quat_log_rel(q0_np, q1_np), atol=1e-13
    )
    np.testing.assert_allclose(np.asarray(so3.quat_to_matrix(q0_j, jnp)), so3.quat_to_matrix(q0_np), atol=1e-14)
    np.testing.assert_allclose(
        np.asarray(so3.matrix_to_quat(so3.rodrigues(jnp.asarray(rv), jnp), jnp)),
        so3.matrix_to_quat(so3.rodrigues(rv)),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(so3.quat_slerp(q0_j[2], q1_j[2], 0.35, jnp)), so3.quat_slerp(q0_np[2], q1_np[2], 0.35), atol=1e-14
    )
    np.testing.assert_allclose(
        np.asarray(so3.matrix_to_rotvec(so3.rodrigues(jnp.asarray(rv), jnp), jnp)),
        so3.matrix_to_rotvec(so3.rodrigues(rv)),
        atol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(so3.right_jacobian_inv(jnp.asarray(rv), jnp)), so3.right_jacobian_inv(rv), atol=1e-14
    )

    # Zero-angle gradients must be finite (no NaN from double-where branches)
    for fn in (
        lambda x: jnp.sum(so3.rodrigues(x, jnp) ** 2),
        lambda x: jnp.sum(so3.quat_exp(x, jnp) ** 2),
        lambda x: jnp.sum(so3.quat_log(so3.quat_exp(x, jnp), jnp) ** 2),
        lambda x: jnp.sum(so3.right_jacobian_inv(x, jnp) ** 2),
    ):
        g = np.asarray(jax.grad(fn)(jnp.zeros(3, dtype=jnp.float64)))
        assert np.isfinite(g).all(), pytest.fail(f"non-finite grad at zero: {g}")
