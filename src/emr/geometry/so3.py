"""Backend-agnostic (NumPy / JAX) SO(3) rotation and unit-quaternion ``(w, x, y, z)`` primitives.

All functions accept an array namespace ``xp`` (default ``numpy``; pass ``jax.numpy`` inside JIT kernels) and
import neither ``torch`` nor ``jax`` at module import time so low-memory NumPy and teleop paths stay lean.
PyTorch autograd-specific rotation helpers remain in :mod:`emr.geometry.rotations`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def skew(v: Any, xp: Any = np) -> Any:
    """Cross-product matrix ``[v]_x`` for ``v[..., 3]`` -> ``[..., 3, 3]``."""
    z = xp.zeros_like(v[..., 0])
    return xp.stack(
        [
            xp.stack([z, -v[..., 2], v[..., 1]], axis=-1),
            xp.stack([v[..., 2], z, -v[..., 0]], axis=-1),
            xp.stack([-v[..., 1], v[..., 0], z], axis=-1),
        ],
        axis=-2,
    )


def rodrigues(rotvec: Any, xp: Any = np) -> Any:
    """Rotation matrix ``exp([rotvec]_x)`` for axis-angle vectors ``[..., 3]`` -> ``[..., 3, 3]``."""
    v = xp.asarray(rotvec, dtype=xp.float64) if xp is np else rotvec
    th2 = xp.sum(v * v, axis=-1)
    small = th2 < 1e-16
    th2_safe = xp.where(small, 1.0, th2)
    th = xp.sqrt(th2_safe)
    s = xp.where(small, 1.0 - th2 / 6.0, xp.sin(th) / th)
    c = xp.where(small, 0.5 - th2 / 24.0, (1.0 - xp.cos(th)) / th2_safe)
    k = skew(v, xp)
    eye = xp.eye(3, dtype=v.dtype)
    return eye + s[..., None, None] * k + c[..., None, None] * (k @ k)


def quat_norm(q: Any, xp: Any = np, *, eps: float = 1e-12) -> Any:
    """Normalize quaternion(s) ``(w, x, y, z)`` ``[..., 4]`` with floor ``eps``."""
    return q / xp.maximum(xp.linalg.norm(q, axis=-1, keepdims=True), eps)


def quat_conj(q: Any, xp: Any = np) -> Any:
    """Conjugate of quaternion ``(w, x, y, z)`` ``[..., 4]``."""
    return xp.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_mul(a: Any, b: Any, xp: Any = np) -> Any:
    """Hamilton product ``a * b`` of quaternions ``(w, x, y, z)`` ``[..., 4]``."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return xp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_exp(rotvec: Any, xp: Any = np) -> Any:
    """Exponential map from rotation vector ``[..., 3]`` to unit quaternion ``(w, x, y, z)`` ``[..., 4]``."""
    th2 = xp.sum(rotvec * rotvec, axis=-1)
    th = xp.sqrt(th2 + 1e-30)
    half = 0.5 * th
    w = xp.cos(half)
    small = th < 1e-4
    s = xp.where(small, 0.5 - th2 / 48.0, xp.sin(half) / xp.where(small, 1.0, th))
    return xp.concatenate([w[..., None], s[..., None] * rotvec], axis=-1)


def quat_log(q: Any, xp: Any = np) -> Any:
    """Principal rotation vector ``log(q)`` (``|rotvec| <= pi``) of unit quaternion ``(w, x, y, z)`` ``[..., 4]``."""
    qp = q * xp.where(q[..., :1] < 0.0, -1.0, 1.0)
    v = qp[..., 1:]
    s2 = xp.sum(v * v, axis=-1, keepdims=True)
    small = s2 < 1e-16
    s = xp.sqrt(xp.where(small, 1.0, s2))
    w = xp.clip(qp[..., :1], -1.0, 1.0)
    return xp.where(small, 2.0 / xp.maximum(w, 0.5), 2.0 * xp.arctan2(s, w) / s) * v


def quat_log_rel(q_prev: Any, q_cur: Any, xp: Any = np) -> Any:
    """Relative rotation vector ``log(q_prev^-1 * q_cur)`` in ``q_prev``'s frame for ``[..., 4]`` -> ``[..., 3]``."""
    qr = quat_mul(quat_conj(q_prev, xp), q_cur, xp)
    qr = xp.where(qr[..., :1] < 0.0, -qr, qr)
    v = qr[..., 1:]
    vn = xp.sqrt(xp.sum(v * v, axis=-1) + 1e-30)
    w = xp.clip(qr[..., 0], 0.0, 1.0)
    ang = 2.0 * xp.arctan2(vn, w)
    small = vn < 1e-7
    k = xp.where(small, 2.0, ang / xp.where(small, 1.0, vn))
    return k[..., None] * v


def quat_to_matrix(q: Any, xp: Any = np) -> Any:
    """Rotation matrix ``[..., 3, 3]`` of a unit quaternion ``(w, x, y, z)`` ``[..., 4]``."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    row0 = xp.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1)
    row1 = xp.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1)
    row2 = xp.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1)
    return xp.stack([row0, row1, row2], axis=-2)


def quat_slerp(q0: Any, q1: Any, s: Any, xp: Any = np) -> Any:
    """Short-arc spherical linear interpolation of unit quaternions ``(w, x, y, z)`` ``[..., 4]`` at share ``s``."""
    d = xp.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = xp.where(d < 0.0, -q1, q1)
    d = xp.clip(xp.abs(d), 0.0, 1.0)
    th = xp.arccos(d)
    sn = xp.sin(th)
    lin = sn < 1e-6
    sn_safe = xp.where(lin, 1.0, sn)
    a = xp.where(lin, 1.0 - s, xp.sin((1.0 - s) * th) / sn_safe)
    b = xp.where(lin, s, xp.sin(s * th) / sn_safe)
    q = a * q0 + b * q1
    return q / xp.linalg.norm(q, axis=-1, keepdims=True)


def matrix_to_quat(r: Any, xp: Any = np) -> Any:
    """Unit quaternion ``(w, x, y, z)`` ``[..., 4]`` of rotation matrix ``[..., 3, 3]`` (Shepperd's method)."""
    r00, r11, r22 = r[..., 0, 0], r[..., 1, 1], r[..., 2, 2]
    tr = r00 + r11 + r22
    ww = 1.0 + tr
    xx = 1.0 + 2.0 * r00 - tr
    yy = 1.0 + 2.0 * r11 - tr
    zz = 1.0 + 2.0 * r22 - tr
    wx, wy, wz = r[..., 2, 1] - r[..., 1, 2], r[..., 0, 2] - r[..., 2, 0], r[..., 1, 0] - r[..., 0, 1]
    xy, xz, yz = r[..., 0, 1] + r[..., 1, 0], r[..., 0, 2] + r[..., 2, 0], r[..., 1, 2] + r[..., 2, 1]
    q_w = xp.stack([ww, wx, wy, wz], axis=-1)
    q_x = xp.stack([wx, xx, xy, xz], axis=-1)
    q_y = xp.stack([wy, xy, yy, yz], axis=-1)
    q_z = xp.stack([wz, xz, yz, zz], axis=-1)
    q = xp.where(
        ((ww >= xx) & (ww >= yy) & (ww >= zz))[..., None],
        q_w,
        xp.where(
            ((xx >= yy) & (xx >= zz))[..., None],
            q_x,
            xp.where((yy >= zz)[..., None], q_y, q_z),
        ),
    )
    return quat_norm(q, xp)


def matrix_to_rotvec(r: Any, xp: Any = np) -> Any:
    """Log map from rotation matrix ``[..., 3, 3]`` to rotation vector ``[..., 3]`` (smooth near identity)."""
    w = xp.stack(
        [
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ],
        axis=-1,
    )
    s = 0.5 * xp.sqrt(xp.sum(w * w, axis=-1) + 1e-18)
    c = xp.clip(0.5 * (r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1.0), -1.0, 1.0)
    ang = xp.arctan2(s, c)
    small = s <= 1e-6
    k = xp.where(small, 0.5 + ang * ang / 12.0, ang / (2.0 * xp.where(small, 1.0, s)))
    return k[..., None] * w


def right_jacobian_inv(phi: Any, xp: Any = np) -> Any:
    """Exact inverse right Jacobian ``J_r^{-1}(phi)`` of SO(3): ``d/dw log(exp(phi) exp(w))|_0``."""
    th2 = xp.sum(phi * phi, axis=-1)
    th = xp.sqrt(th2 + 1e-24)
    small = th < 1e-3
    th_s = xp.where(small, 1.0, th)
    coef = xp.where(
        small,
        (1.0 / 12.0) + th2 * ((1.0 / 720.0) + th2 / 30240.0),
        1.0 / (th_s * th_s) - (1.0 + xp.cos(th_s)) / (2.0 * th_s * xp.sin(th_s)),
    )
    sk = skew(phi, xp)
    eye = xp.broadcast_to(xp.eye(3, dtype=phi.dtype), phi.shape[:-1] + (3, 3))
    return eye + 0.5 * sk + coef[..., None, None] * (sk @ sk)


def axis_angle_nearest(w: Any, w_ref: Any, xp: Any = np) -> Any:
    """Re-chart rotation vector ``w[..., 3]`` to the equivalent representation closest to ``w_ref[..., 3]``."""
    th2 = xp.sum(w * w, axis=-1, keepdims=True)
    small = th2 < 1e-12
    th = xp.sqrt(xp.where(small, 1.0, th2))
    axis = w / th
    turns = xp.round((xp.sum(axis * w_ref, axis=-1, keepdims=True) - th) / (2.0 * math.pi))
    return xp.where(small, w, axis * (th + 2.0 * math.pi * turns))


__all__ = [
    "axis_angle_nearest",
    "matrix_to_quat",
    "matrix_to_rotvec",
    "quat_conj",
    "quat_exp",
    "quat_log",
    "quat_log_rel",
    "quat_mul",
    "quat_norm",
    "quat_slerp",
    "quat_to_matrix",
    "right_jacobian_inv",
    "rodrigues",
    "skew",
]
