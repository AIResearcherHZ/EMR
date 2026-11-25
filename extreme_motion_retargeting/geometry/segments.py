"""Batched point-segment and segment-segment distances (torch) for capsule tests.

Capsule-to-capsule gap ``h_ij = dist(seg_i, seg_j) - r_i - r_j`` is the self-collision
clearance of Eq. 12.
"""

from __future__ import annotations

import torch

_EPS = 1e-12


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(-1)


def point_segment_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance ``[...]`` from points ``p[..., 3]`` to segments ``[a, b]`` (broadcast)."""
    ab = b - a
    t = (_dot(p - a, ab) / _dot(ab, ab).clamp_min(_EPS)).clamp(0.0, 1.0)
    return (a + t[..., None] * ab - p).norm(dim=-1)


def segment_segment_distance(
    p0: torch.Tensor, p1: torch.Tensor, q0: torch.Tensor, q1: torch.Tensor
) -> torch.Tensor:
    """Minimum distance ``[...]`` between segments ``[p0, p1]`` and ``[q0, q1]`` (broadcast).

    Closed-form clamped solution (Ericson, *Real-Time Collision Detection*, Sec. 5.1.9),
    including its special cases: parallel segments, and either or both segments of zero
    length (then the result reduces to a point-segment or point-point distance).
    """
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e = _dot(d1, d1), _dot(d2, d2)
    b, c, f = _dot(d1, d2), _dot(d1, r), _dot(d2, r)
    a_safe, e_safe = a.clamp_min(_EPS), e.clamp_min(_EPS)
    q_point = e <= _EPS  # [q0, q1] degenerates to a point
    denom = a * e - b * b
    parallel = denom <= _EPS * a_safe * e_safe
    s = torch.where(parallel, torch.zeros_like(denom), (b * f - c * e) / torch.where(parallel, torch.ones_like(denom), denom))
    s = s.clamp(0.0, 1.0)
    t = (b * s + f) / e_safe
    # Re-clamp t and recompute s for the clamped t.
    s = torch.where(t < 0, (-c / a_safe).clamp(0.0, 1.0), torch.where(t > 1, ((b - c) / a_safe).clamp(0.0, 1.0), s))
    t = t.clamp(0.0, 1.0)
    # Zero-length [q0, q1]: t = 0 and s is the clamped projection of q0 onto [p0, p1]. (A
    # zero-length [p0, p1] needs no override: a = b = c = 0 makes s = 0 above.)
    s = torch.where(q_point, (-c / a_safe).clamp(0.0, 1.0), s)
    t = torch.where(q_point, torch.zeros_like(t), t)
    return (p0 + s[..., None] * d1 - q0 - t[..., None] * d2).norm(dim=-1)


__all__ = ["point_segment_distance", "segment_segment_distance"]
