"""Tests for extreme_motion_retargeting.geometry.rotations (Eq. 7, Eq. 11 helpers)."""

import math

import pytest
import torch

from extreme_motion_retargeting.geometry.rotations import (
    axis_angle_chart_difference,
    axis_angle_nearest,
    axis_angle_to_matrix,
    invert_transform,
    make_transform,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    palm_frame_from_keypoints,
    quaternion_to_axis_angle,
    quaternion_to_matrix,
    rotation_difference_axis_angle,
    skew,
    so3_exp,
    so3_log,
    transform_points,
)

torch.manual_seed(0)
DT = torch.float64


def _random_axes(n: int) -> torch.Tensor:
    u = torch.randn(n, 3, dtype=DT)
    return u / u.norm(dim=-1, keepdim=True)


def _axis_angles(angles: torch.Tensor) -> torch.Tensor:
    return _random_axes(angles.shape[0]) * angles[:, None]


@pytest.mark.parametrize(
    "angles",
    [
        torch.rand(500, dtype=DT) * (math.pi - 1e-3),
        torch.logspace(-12, -3, 50, dtype=DT),
        math.pi - torch.logspace(-9, -3, 50, dtype=DT),
    ],
    ids=["generic", "near_zero", "near_pi"],
)
def test_axis_angle_round_trip(angles: torch.Tensor) -> None:
    w = _axis_angles(angles)
    w2 = matrix_to_axis_angle(axis_angle_to_matrix(w))
    # Near pi the log map is ill-conditioned by ~1/(pi - angle); compare via matrices too.
    assert torch.allclose(axis_angle_to_matrix(w2), axis_angle_to_matrix(w), atol=1e-12)
    assert torch.allclose(w2, w, atol=1e-6)


def test_exactly_pi_round_trip_matrix() -> None:
    w = _axis_angles(torch.full((20,), math.pi, dtype=DT))
    R = axis_angle_to_matrix(w)
    w2 = matrix_to_axis_angle(R)
    assert torch.allclose(w2.norm(dim=-1), torch.full((20,), math.pi, dtype=DT), atol=1e-7)
    assert torch.allclose(axis_angle_to_matrix(w2), R, atol=1e-12)


def test_matches_matrix_exp_and_is_orthonormal() -> None:
    w = _axis_angles(torch.rand(100, dtype=DT) * 3.0)
    R = axis_angle_to_matrix(w)
    assert torch.allclose(R, torch.linalg.matrix_exp(skew(w)), atol=1e-12)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=DT).expand(100, 3, 3), atol=1e-12)
    assert torch.allclose(torch.linalg.det(R), torch.ones(100, dtype=DT))
    assert so3_exp is not None and torch.allclose(so3_log(so3_exp(w)), w, atol=1e-9)


def test_quaternion_round_trip_random_matrices() -> None:
    Q, _ = torch.linalg.qr(torch.randn(200, 3, 3, dtype=DT))
    Q = Q * torch.linalg.det(Q)[:, None, None]  # make proper rotations
    assert torch.allclose(quaternion_to_matrix(matrix_to_quaternion(Q)), Q, atol=1e-12)


def test_gradients_finite_at_identity_and_pi() -> None:
    w = torch.zeros(4, 3, dtype=DT, requires_grad=True)
    axis_angle_to_matrix(w).sum().backward()
    assert torch.isfinite(w.grad).all()
    R = torch.eye(3, dtype=DT).repeat(4, 1, 1).requires_grad_(True)
    matrix_to_axis_angle(R).sum().backward()
    assert torch.isfinite(R.grad).all()
    w = _axis_angles(torch.full((4,), math.pi - 1e-4, dtype=DT)).requires_grad_(True)
    matrix_to_axis_angle(axis_angle_to_matrix(w)).sum().backward()
    assert torch.isfinite(w.grad).all()


def test_rotation_difference_is_chart_independent() -> None:
    w_prev = _axis_angles(torch.rand(50, dtype=DT) * 3.0)
    delta = _axis_angles(torch.rand(50, dtype=DT) * 0.3)
    w = matrix_to_axis_angle(axis_angle_to_matrix(w_prev) @ axis_angle_to_matrix(delta))
    assert torch.allclose(rotation_difference_axis_angle(w, w_prev), delta, atol=1e-9)
    # Another chart of the same rotation: (theta - 2 pi) u.
    theta = w.norm(dim=-1, keepdim=True)
    w_alt = w / theta * (theta - 2 * math.pi)
    assert torch.allclose(rotation_difference_axis_angle(w_alt, w_prev), delta, atol=1e-9)


def test_axis_angle_nearest() -> None:
    w = _axis_angles(torch.rand(50, dtype=DT) * 3.0)
    ref = w / w.norm(dim=-1, keepdim=True) * (w.norm(dim=-1, keepdim=True) + 2 * math.pi + 0.1)
    out = axis_angle_nearest(w, ref)
    assert torch.allclose(axis_angle_to_matrix(out), axis_angle_to_matrix(w), atol=1e-10)
    assert ((out - ref).norm(dim=-1) <= (w - ref).norm(dim=-1) + 1e-12).all()
    assert torch.allclose((out - ref).norm(dim=-1), torch.full((50,), 0.1, dtype=DT), atol=1e-10)


def test_axis_angle_chart_difference() -> None:
    w_prev = _axis_angles(torch.rand(50, dtype=DT) * 3.0)
    step = torch.randn(50, 3, dtype=DT) * 0.01
    w = w_prev + step
    assert torch.allclose(axis_angle_chart_difference(w, w_prev), step, atol=1e-12)
    # Another chart of the same rotation gives the same difference (wrap-around is free).
    theta = w.norm(dim=-1, keepdim=True)
    w_alt = w / theta * (theta - 2 * math.pi)
    assert torch.allclose(axis_angle_chart_difference(w_alt, w_prev), step, atol=1e-9)
    # A perpendicular step at a large angle: the chart difference keeps the vector norm,
    # while the geodesic difference is shorter (the two readings of Eq. 11 differ).
    w_prev = torch.tensor([[3.0, 0.0, 0.0]], dtype=DT)
    step = torch.tensor([[0.0, 0.016, 0.0]], dtype=DT)
    chart = axis_angle_chart_difference(w_prev + step, w_prev).norm()
    geodesic = rotation_difference_axis_angle(w_prev + step, w_prev).norm()
    assert torch.isclose(chart, torch.tensor(0.016, dtype=DT)) and geodesic < 0.7 * chart


def test_quaternion_to_axis_angle_normalizes() -> None:
    # Non-unit quaternions in both the small-angle and the atan2 branch (regression).
    q = torch.tensor([[0.1, 0.0, 0.0, 0.0005], [2.0, 0.0, 0.0, 2.0], [-3.0, 0.3, -0.6, 0.9]], dtype=DT)
    via_matrix = matrix_to_axis_angle(quaternion_to_matrix(q))
    assert torch.allclose(quaternion_to_axis_angle(q), via_matrix, atol=1e-12)


def test_transforms() -> None:
    R = axis_angle_to_matrix(_axis_angles(torch.rand(10, dtype=DT) * 3.0))
    t = torch.randn(10, 3, dtype=DT)
    T = make_transform(R, t)
    p = torch.randn(10, 7, 3, dtype=DT)
    q = transform_points(T, p)
    assert torch.allclose(q, (R[:, None] @ p[..., None]).squeeze(-1) + t[:, None], atol=1e-12)
    assert torch.allclose(transform_points(invert_transform(T), q), p, atol=1e-12)
    assert torch.allclose(invert_transform(T), torch.linalg.inv(T), atol=1e-12)


def test_palm_frame_is_rotation() -> None:
    pts = torch.randn(4, 3, dtype=DT)
    W = palm_frame_from_keypoints(*pts)
    assert torch.allclose(W.T @ W, torch.eye(3, dtype=DT), atol=1e-12)
    assert torch.isclose(torch.linalg.det(W), torch.tensor(1.0, dtype=DT))
    f = (pts[2] - pts[0]) / (pts[2] - pts[0]).norm()
    assert torch.allclose(W[:, 0], f)
