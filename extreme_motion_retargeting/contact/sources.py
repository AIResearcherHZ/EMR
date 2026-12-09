"""Per-vertex contact sources (App. A "data sources")."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import trimesh

from extreme_motion_retargeting.geometry.certified import certified_enabled, surface_bounds
from extreme_motion_retargeting.geometry.mesh import _winding_path, points_inside_mesh, solid_union, winding_inside_path
from extreme_motion_retargeting.human.hand import HumanHandSequence

SourceKind = Literal["video", "pressure", "proximity"]
SOURCE_KINDS: tuple[str, ...] = ("video", "pressure", "proximity")
DEFAULT_PROXIMITY_THRESHOLD, GRAB_PROXIMITY_THRESHOLD = 0.010, 0.0045
_QUERY_CHUNK = 4096


@runtime_checkable
class ContactSource(Protocol):
    """Anything that yields per-vertex contact weights for a hand sequence."""

    kind: SourceKind

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray: ...


@dataclass(eq=False)
class PrecomputedContact:
    """Contact weights computed elsewhere (a Vid-HACO run, registered glove taxels, ...)."""

    weights: np.ndarray
    kind: SourceKind = "video"

    def __post_init__(self) -> None:
        if self.kind not in SOURCE_KINDS:
            raise ValueError(f"unknown source kind {self.kind!r}; expected one of {SOURCE_KINDS}")
        self.weights = np.asarray(self.weights, np.float64)
        if self.weights.ndim != 2 or not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("weights must be finite, non-negative, and 2D [T, V]")

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        if self.weights.shape != (hand.num_frames, hand.num_vertices):
            raise ValueError(f"weights are {self.weights.shape}, the hand needs {(hand.num_frames, hand.num_vertices)}")
        return self.weights.copy()


class ProximityContact:
    """Geometric contact: ``w_v = 1`` where the signed hand-object distance is at most ``threshold`` (vertices inside
    the object count as contacting).
    """

    kind: SourceKind = "proximity"

    def __init__(
        self,
        object_mesh: trimesh.Trimesh,
        object_poses: np.ndarray | None = None,
        threshold: float = DEFAULT_PROXIMITY_THRESHOLD,
    ) -> None:
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        self.object_mesh, self.threshold = object_mesh, float(threshold)
        self.object_poses = None if object_poses is None else np.asarray(object_poses, np.float64)
        if self.object_poses is not None and self.object_poses.shape[1:] != (4, 4):
            raise ValueError(f"object_poses must be [T, 4, 4], got {self.object_poses.shape}")

    @classmethod
    def grab(cls, object_mesh: trimesh.Trimesh, object_poses: np.ndarray | None = None) -> ProximityContact:
        """Proximity contact with the paper's GRAB rule (App. I, 4.5 mm)."""
        return cls(object_mesh, object_poses, threshold=GRAB_PROXIMITY_THRESHOLD)

    def _points_in_object_frame(self, hand: HumanHandSequence) -> np.ndarray:
        if self.object_poses is None:
            return hand.vertices
        if self.object_poses.shape[0] != hand.num_frames:
            raise ValueError("object_poses and the hand must have the same number of frames")
        return np.einsum(
            "tvc,tcd->tvd", hand.vertices - self.object_poses[:, None, :3, 3], self.object_poses[:, :3, :3]
        )

    def signed_distance(self, hand: HumanHandSequence) -> np.ndarray:
        """Signed hand-vertex to object distance ``[T, V]`` (negative inside)."""
        pts, (lo, hi) = self._points_in_object_frame(hand).reshape(-1, 3), self.object_mesh.bounds
        near, out = (
            np.all((pts >= lo - self.threshold) & (pts <= hi + self.threshold), 1),
            np.full(pts.shape[0], np.inf),
        )
        if near.any():
            q, surface = pts[near], solid_union(self.object_mesh)
            dist, inside = np.empty(len(q)), np.empty(len(q), bool)
            for start in range(0, len(q), _QUERY_CHUNK):
                part = q[start : start + _QUERY_CHUNK]
                dist[start : start + len(part)] = trimesh.proximity.closest_point(surface, part)[1]
                inside[start : start + len(part)] = points_inside_mesh(part, surface)
            out[near] = np.where(inside, -dist, dist)
        return out.reshape(hand.num_frames, hand.num_vertices)

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        """``1[signed_distance <= threshold]`` ``[T, V]``."""
        return (
            self.contact_mask(hand) if certified_enabled() else (self.signed_distance(hand) <= self.threshold)
        ).astype(np.float64)

    def contact_mask(self, hand: HumanHandSequence) -> np.ndarray:
        """``signed_distance(hand) <= threshold`` ``[T, V]`` without computing every distance."""
        from trimesh import tol as _tol

        pts, (lo, hi) = self._points_in_object_frame(hand).reshape(-1, 3), self.object_mesh.bounds
        near, out = (
            np.flatnonzero(np.all((pts >= lo - self.threshold) & (pts <= hi + self.threshold), 1)),
            np.zeros(pts.shape[0], bool),
        )
        if len(near):
            q, surface = pts[near], solid_union(self.object_mesh)
            sb = surface_bounds(surface)
            lower, upper = sb.bounds(q, reach=self.threshold + sb.cover + 1e-6)
            hit = (
                np.sqrt(
                    (upper + (float(surface.edges_unique_length.max()) if len(surface.faces) else 0.0)) ** 2
                    + _tol.merge
                )
                * (1.0 + 1e-12)
                <= self.threshold
            )
            unsure = np.flatnonzero(~hit & (lower <= self.threshold))
            for start in range(0, len(unsure), _QUERY_CHUNK):
                part = unsure[start : start + _QUERY_CHUNK]
                hit[part] = trimesh.proximity.closest_point(surface, q[part])[1] <= self.threshold
            need, inside = np.flatnonzero(~hit), np.zeros(len(q), bool)
            if len(need):
                if surface.is_watertight:
                    inside[need] = points_inside_mesh(q[need], surface)
                else:
                    for k in np.unique(need // _QUERY_CHUNK):
                        sel = need[(need // _QUERY_CHUNK) == k]
                        inside[sel] = winding_inside_path(
                            q[sel],
                            surface,
                            _winding_path(min(_QUERY_CHUNK, len(q) - int(k) * _QUERY_CHUNK), len(surface.faces)),
                        )
            out[near] = hit | inside
        return out.reshape(hand.num_frames, hand.num_vertices)


class BodiesProximityContact:
    """:class:`ProximityContact` against an object made of several rigid bodies (an articulated object,
    :mod:`extreme_motion_retargeting.datasets.bodies`): the object is their union, so a vertex is in contact when it is
    in contact with any body, and its signed distance is the smallest over the bodies.
    """

    kind: SourceKind = "proximity"

    def __init__(self, bodies: list, threshold: float = DEFAULT_PROXIMITY_THRESHOLD) -> None:
        if not bodies:
            raise ValueError("need at least one body")
        self.parts, self.threshold = (
            [ProximityContact(b.mesh, b.poses, threshold=threshold) for b in bodies],
            float(threshold),
        )

    def signed_distance(self, hand: HumanHandSequence) -> np.ndarray:
        return np.min([p.signed_distance(hand) for p in self.parts], axis=0)

    def contact_mask(self, hand: HumanHandSequence) -> np.ndarray:
        return np.any([p.contact_mask(hand) for p in self.parts], axis=0)

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        return np.max([p.vertex_weights(hand) for p in self.parts], axis=0)


def proximity_contact(
    bodies: list, threshold: float = DEFAULT_PROXIMITY_THRESHOLD
) -> ProximityContact | BodiesProximityContact:
    """Proximity contact against an object's bodies: :class:`ProximityContact` for one body,
    :class:`BodiesProximityContact` for several.
    """
    return (
        ProximityContact(bodies[0].mesh, bodies[0].poses, threshold=threshold)
        if len(bodies) == 1
        else BodiesProximityContact(bodies, threshold=threshold)
    )


__all__ = [
    "BodiesProximityContact",
    "DEFAULT_PROXIMITY_THRESHOLD",
    "GRAB_PROXIMITY_THRESHOLD",
    "SOURCE_KINDS",
    "ContactSource",
    "PrecomputedContact",
    "ProximityContact",
    "SourceKind",
    "proximity_contact",
]
