"""Batched point-segment and segment-segment distances (torch) for capsule tests."""

from __future__ import annotations

import torch

_EPS = 1e-12
_dot = lambda a, b: (a * b).sum(-1)  # noqa: E731


def point_segment_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance ``[...]`` from points ``p[..., 3]`` to segments ``[a, b]`` (broadcast)."""
    ab = b - a
    return (a + (_dot(p - a, ab) / _dot(ab, ab).clamp_min(_EPS)).clamp(0.0, 1.0)[..., None] * ab - p).norm(dim=-1)


def segment_segment_distance(p0: torch.Tensor, p1: torch.Tensor, q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
    """Minimum distance ``[...]`` between segments ``[p0, p1]`` and ``[q0, q1]`` (broadcast)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b, c, f = _dot(d1, d1), _dot(d2, d2), _dot(d1, d2), _dot(d1, r), _dot(d2, r)
    a_safe, e_safe, q_point = a.clamp_min(_EPS), e.clamp_min(_EPS), e <= _EPS
    denom = a * e - b * b
    parallel = denom <= _EPS * a_safe * e_safe
    s = torch.where(
        parallel, torch.zeros_like(denom), (b * f - c * e) / torch.where(parallel, torch.ones_like(denom), denom)
    ).clamp(0.0, 1.0)
    t = (b * s + f) / e_safe
    s = torch.where(t < 0, (-c / a_safe).clamp(0.0, 1.0), torch.where(t > 1, ((b - c) / a_safe).clamp(0.0, 1.0), s))
    s, t = (
        torch.where(q_point, (-c / a_safe).clamp(0.0, 1.0), s),
        torch.where(q_point, torch.zeros_like(t), t.clamp(0.0, 1.0)),
    )
    return (p0 + s[..., None] * d1 - q0 - t[..., None] * d2).norm(dim=-1)


__all__ = ["point_segment_distance", "segment_segment_distance"]
