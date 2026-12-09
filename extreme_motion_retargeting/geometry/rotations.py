"""Batched, autograd-safe SO(3) / SE(3) utilities in torch."""

from __future__ import annotations

import math

import torch

_SMALL_ANGLE_SQ = 1e-6


def skew(v: torch.Tensor) -> torch.Tensor:
    """Cross-product matrix ``[v]_x`` of ``v[..., 3]`` -> ``[..., 3, 3]``."""
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), dim=-1).reshape(*v.shape[:-1], 3, 3)


def axis_angle_to_matrix(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula ``exp([w]_x)`` for ``w[..., 3]`` -> ``R[..., 3, 3]``."""
    tsq = (w * w).sum(-1)
    small = tsq < _SMALL_ANGLE_SQ
    tsq_safe = torch.where(small, torch.ones_like(tsq), tsq)
    theta = tsq_safe.sqrt()
    a = torch.where(small, 1.0 - tsq / 6.0 + tsq**2 / 120.0, theta.sin() / theta)
    b = torch.where(small, 0.5 - tsq / 24.0 + tsq**2 / 720.0, (1.0 - theta.cos()) / tsq_safe)
    k = skew(w)
    return (
        torch.eye(3, dtype=w.dtype, device=w.device).expand_as(k)
        + a[..., None, None] * k
        + b[..., None, None] * (k @ k)
    )


def _sqrt_positive(x: torch.Tensor) -> torch.Tensor:
    pos = x > 0
    return torch.where(pos, torch.where(pos, x, torch.ones_like(x)).sqrt(), torch.zeros_like(x))


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix ``[..., 3, 3]`` -> unit quaternion ``(w, x, y, z)`` ``[..., 4]``."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = R.reshape(*R.shape[:-2], 9).unbind(-1)
    q_abs = _sqrt_positive(
        torch.stack(
            (1.0 + m00 + m11 + m22, 1.0 + m00 - m11 - m22, 1.0 - m00 + m11 - m22, 1.0 - m00 - m11 + m22), dim=-1
        )
    )
    cands = torch.stack(
        (
            torch.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), dim=-1),
        ),
        dim=-2,
    ) / (2.0 * q_abs[..., None].clamp_min(0.1))
    q = torch.gather(cands, -2, q_abs.argmax(dim=-1)[..., None, None].expand(*q_abs.shape[:-1], 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Quaternion ``(w, x, y, z)`` ``[..., 4]`` (normalized internally) -> ``[..., 3, 3]``."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def quaternion_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    """Quaternion ``[..., 4]`` (normalized internally) -> axis-angle ``[..., 3]``, angle in ``[0, pi]``."""
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[..., :1] < 0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    n_sq = (v * v).sum(-1)
    small = n_sq < _SMALL_ANGLE_SQ
    n, w_safe = torch.where(small, torch.ones_like(n_sq), n_sq).sqrt(), w.clamp_min(0.5)
    return (
        v
        * torch.where(small, (2.0 / w_safe) * (1.0 - n_sq / (3.0 * w_safe**2)), 2.0 * torch.atan2(n, w) / n)[..., None]
    )


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Log map ``R[..., 3, 3]`` -> ``w[..., 3]``, robust near angles 0 and pi."""
    return quaternion_to_axis_angle(matrix_to_quaternion(R))


so3_exp, so3_log = axis_angle_to_matrix, matrix_to_axis_angle


def rotation_difference_axis_angle(w: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation difference: axis-angle of ``R(w_prev)^T R(w)``."""
    return matrix_to_axis_angle(axis_angle_to_matrix(w_prev).transpose(-1, -2) @ axis_angle_to_matrix(w))


def axis_angle_nearest(w: torch.Tensor, w_ref: torch.Tensor) -> torch.Tensor:
    """Re-chart ``w`` to the equivalent axis-angle vector closest to ``w_ref``."""
    tsq = (w * w).sum(-1, keepdim=True)
    small = tsq < _SMALL_ANGLE_SQ
    theta = torch.where(small, torch.ones_like(tsq), tsq).sqrt()
    u = w / theta
    return torch.where(
        small,
        w,
        u * (theta + 2.0 * math.pi * torch.round(((u * w_ref).sum(-1, keepdim=True) - theta) / (2.0 * math.pi))),
    )


def axis_angle_chart_difference(w: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
    """Vector difference in the axis-angle chart nearest ``w_prev``: the literal Eq. 11 ``(-)``."""
    return axis_angle_nearest(w, w_prev) - w_prev


def make_transform(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Homogeneous transform ``[..., 4, 4]`` from ``R[..., 3, 3]`` and ``t[..., 3]``."""
    T = torch.zeros(*torch.broadcast_shapes(R.shape[:-2], t.shape[:-1]), 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1.0
    return T


def invert_transform(T: torch.Tensor) -> torch.Tensor:
    """Inverse of a rigid transform ``[..., 4, 4]`` (uses ``R^T``, not a general inverse)."""
    R_t = T[..., :3, :3].transpose(-1, -2)
    return make_transform(R_t, -(R_t @ T[..., :3, 3:]).squeeze(-1))


def transform_points(T: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Apply ``T[..., 4, 4]`` to points ``p[..., K, 3]`` -> ``[..., K, 3]`` (broadcast)."""
    return p @ T[..., :3, :3].transpose(-1, -2) + T[..., None, :3, 3]


def palm_frame_from_keypoints(
    wrist: torch.Tensor, index_mcp: torch.Tensor, middle_mcp: torch.Tensor, pinky_mcp: torch.Tensor
) -> torch.Tensor:
    """Palm frame ``W = [f, a, f x a]`` of Eq. 7 as a rotation matrix ``[..., 3, 3]``."""
    f = (middle_mcp - wrist) / (middle_mcp - wrist).norm(dim=-1, keepdim=True)
    a = pinky_mcp - index_mcp - ((pinky_mcp - index_mcp) * f).sum(-1, keepdim=True) * f
    a = a / a.norm(dim=-1, keepdim=True)
    return torch.stack((f, a, torch.linalg.cross(f, a, dim=-1)), dim=-1)


__all__ = [
    "skew",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "matrix_to_quaternion",
    "quaternion_to_matrix",
    "quaternion_to_axis_angle",
    "so3_exp",
    "so3_log",
    "rotation_difference_axis_angle",
    "axis_angle_nearest",
    "axis_angle_chart_difference",
    "make_transform",
    "invert_transform",
    "transform_points",
    "palm_frame_from_keypoints",
]
