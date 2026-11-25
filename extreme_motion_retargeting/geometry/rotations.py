"""Batched, autograd-safe SO(3) / SE(3) utilities in torch.

Conventions: rotation matrices act on column vectors, quaternions are ``(w, x, y, z)``,
axis-angle vectors ``w = theta * u`` with ``theta in [0, pi]`` for outputs of the log map.
All functions accept arbitrary leading batch dimensions.

Used by the wrist parameterization ``q = [t, omega, theta]`` (Sec. 3), the wrist
initialization ``omega_init = log(W^H (W^R)^T)`` (Eq. 7) and the rotation difference
``omega (-) omega^-`` of the smoothness term (Eq. 11).
"""

from __future__ import annotations

import math

import torch

# Below this squared angle the Taylor expansions are used (theta < ~1e-3 rad). The
# expansions are accurate to O(theta^6), far below float32 resolution there.
_SMALL_ANGLE_SQ = 1e-6


def skew(v: torch.Tensor) -> torch.Tensor:
    """Cross-product matrix ``[v]_x`` of ``v[..., 3]`` -> ``[..., 3, 3]``."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (zero, -z, y, z, zero, -x, -y, x, zero), dim=-1
    ).reshape(*v.shape[:-1], 3, 3)


def axis_angle_to_matrix(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula ``exp([w]_x)`` for ``w[..., 3]`` -> ``R[..., 3, 3]``.

    ``R = I + A [w]_x + B [w]_x^2`` with ``A = sin(t)/t`` and ``B = (1 - cos t)/t^2``;
    both coefficients switch to their Taylor series near ``t = 0`` so that values and
    gradients are finite at the identity.
    """
    theta_sq = (w * w).sum(-1)
    small = theta_sq < _SMALL_ANGLE_SQ
    theta_sq_safe = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = theta_sq_safe.sqrt()
    a = torch.where(small, 1.0 - theta_sq / 6.0 + theta_sq**2 / 120.0, theta.sin() / theta)
    b = torch.where(
        small, 0.5 - theta_sq / 24.0 + theta_sq**2 / 720.0, (1.0 - theta.cos()) / theta_sq_safe
    )
    k = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(k)
    return eye + a[..., None, None] * k + b[..., None, None] * (k @ k)


def _sqrt_positive(x: torch.Tensor) -> torch.Tensor:
    """``sqrt(max(x, 0))`` with a zero (not NaN) gradient at and below zero."""
    positive = x > 0
    return torch.where(positive, torch.where(positive, x, torch.ones_like(x)).sqrt(), torch.zeros_like(x))


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Rotation matrix ``[..., 3, 3]`` -> unit quaternion ``(w, x, y, z)`` ``[..., 4]``.

    Shepperd's method: of the four algebraically equivalent formulas the one with the
    largest pivot is selected, which keeps the result well conditioned for every angle,
    including rotations by ~pi.
    """
    m = R.reshape(*R.shape[:-2], 9)
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m.unbind(-1)
    q_abs = _sqrt_positive(
        torch.stack(
            (
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ),
            dim=-1,
        )
    )
    # Row i is 2 * q_abs[i] * q, i.e. the quaternion scaled by its i-th pivot.
    candidates = torch.stack(
        (
            torch.stack((q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), dim=-1),
            torch.stack((m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20), dim=-1),
            torch.stack((m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21), dim=-1),
            torch.stack((m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2), dim=-1),
        ),
        dim=-2,
    )
    candidates = candidates / (2.0 * q_abs[..., None].clamp_min(0.1))
    best = q_abs.argmax(dim=-1)
    q = torch.gather(candidates, -2, best[..., None, None].expand(*best.shape, 1, 4)).squeeze(-2)
    return q / q.norm(dim=-1, keepdim=True)


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Quaternion ``(w, x, y, z)`` ``[..., 4]`` (normalized internally) -> ``[..., 3, 3]``."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


def quaternion_to_axis_angle(q: torch.Tensor) -> torch.Tensor:
    """Quaternion ``[..., 4]`` (normalized internally) -> axis-angle ``[..., 3]``, angle in ``[0, pi]``.

    The angle is ``2 atan2(|v|, w)`` (well conditioned near 0 and near pi); near the
    identity the series ``w_aa = (2 / w) v (1 - |v|^2 / (3 w^2))`` keeps gradients finite.
    """
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[..., :1] < 0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    n_sq = (v * v).sum(-1)
    small = n_sq < _SMALL_ANGLE_SQ
    n = torch.where(small, torch.ones_like(n_sq), n_sq).sqrt()
    angle = 2.0 * torch.atan2(n, w)
    scale_large = angle / n
    w_safe = w.clamp_min(0.5)  # w > 0.99 whenever `small` holds
    scale_small = (2.0 / w_safe) * (1.0 - n_sq / (3.0 * w_safe**2))
    return v * torch.where(small, scale_small, scale_large)[..., None]


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Log map ``R[..., 3, 3]`` -> ``w[..., 3]``, robust near angles 0 and pi."""
    return quaternion_to_axis_angle(matrix_to_quaternion(R))


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential map; identical to :func:`axis_angle_to_matrix`."""
    return axis_angle_to_matrix(w)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """SO(3) logarithm map; identical to :func:`matrix_to_axis_angle`."""
    return matrix_to_axis_angle(R)


def rotation_difference_axis_angle(w: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
    """Geodesic rotation difference: axis-angle of ``R(w_prev)^T R(w)``.

    One reading of the ``omega (-) omega^-`` of Eq. 11.
    The result is expressed in the frame of ``w_prev`` and its norm is the geodesic angle
    between the two rotations, so it is independent of the axis-angle chart in which ``w``
    and ``w_prev`` are given. It agrees with :func:`axis_angle_chart_difference` to first
    order only near the identity; see there for the literal reading of Eq. 11.
    """
    R = axis_angle_to_matrix(w)
    R_prev = axis_angle_to_matrix(w_prev)
    return matrix_to_axis_angle(R_prev.transpose(-1, -2) @ R)


def axis_angle_nearest(w: torch.Tensor, w_ref: torch.Tensor) -> torch.Tensor:
    """Re-chart ``w`` to the equivalent axis-angle vector closest to ``w_ref``.

    A rotation by ``theta`` about ``u`` is also represented by ``(theta + 2 pi k) u`` for
    every integer ``k``; the representative closest to ``w_ref`` uses
    ``k = round((u . w_ref - theta) / (2 pi))``. Chaining this frame to frame yields a
    continuous axis-angle trajectory, e.g. for temporal filtering of the wrist rotation.
    Vectors with a near-zero angle are returned unchanged.
    """
    theta_sq = (w * w).sum(-1, keepdim=True)
    small = theta_sq < _SMALL_ANGLE_SQ
    theta = torch.where(small, torch.ones_like(theta_sq), theta_sq).sqrt()
    u = w / theta
    k = torch.round(((u * w_ref).sum(-1, keepdim=True) - theta) / (2.0 * math.pi))
    return torch.where(small, w, u * (theta + 2.0 * math.pi * k))


def axis_angle_chart_difference(w: torch.Tensor, w_prev: torch.Tensor) -> torch.Tensor:
    """Vector difference in the axis-angle chart nearest ``w_prev``: the literal Eq. 11 ``(-)``.

    Eq. 11 defines ``omega (-) omega^-`` as "the rotation difference in the axis-angle chart
    nearest ``omega^-``", and the Tab. 5 footnote weights the "full 6-DoF base step", i.e. a
    vector step in parameter space. This returns ``axis_angle_nearest(w, w_prev) - w_prev``:
    ``w`` is re-charted to its representative closest to ``w_prev`` (so a wrap-around by
    ``2 pi`` costs nothing) and the plain vector difference is taken. Unlike the geodesic
    :func:`rotation_difference_axis_angle`, its norm for a fixed geodesic step grows with
    ``|w_prev|`` (by up to ~2x in the squared penalty at ``|w_prev|`` near ``pi``).

    ASSUMPTION: which of the two readings Eq. 11 uses is left to the costs module; this
    function implements the literal one. A near-zero ``w`` is not re-charted (see
    :func:`axis_angle_nearest`).
    """
    return axis_angle_nearest(w, w_prev) - w_prev


def make_transform(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Homogeneous transform ``[..., 4, 4]`` from ``R[..., 3, 3]`` and ``t[..., 3]``."""
    batch = torch.broadcast_shapes(R.shape[:-2], t.shape[:-1])
    T = torch.zeros(*batch, 4, 4, dtype=R.dtype, device=R.device)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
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
    """Palm frame ``W = [f, a, f x a]`` of Eq. 7 as a rotation matrix ``[..., 3, 3]``.

    ``f`` points from the wrist (robot: hand centre) to the middle knuckle, ``a`` from the
    index to the pinky knuckle made orthogonal to ``f``; the columns of ``W`` are the axes.
    """
    f = middle_mcp - wrist
    f = f / f.norm(dim=-1, keepdim=True)
    a = pinky_mcp - index_mcp
    a = a - (a * f).sum(-1, keepdim=True) * f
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
