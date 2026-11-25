"""Per-vertex contact sources (App. A "data sources").

A :class:`ContactSource` turns a demonstration into per-frame, per-vertex contact weights
``w_v`` on the hand mesh, which :func:`extreme_motion_retargeting.contact.anchors.extract_anchors` reduces to
contact force targets. ``kind`` tells the pipeline how forces are obtained:

* ``"video"``: binary contact mask (Vid-HACO, ``w_v = 1``), forces from grasp balance,
  temporal pre-roll;
* ``"pressure"``: glove / motion-capture taxel pressure, forces from the pressure;
* ``"proximity"``: geometric hand-object proximity (GRAB, or HACO-style labelling of a
  tracked mesh), forces from grasp balance.
"""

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

# Sec. 3.2: HACO's 10 mm distance threshold for labelling a vertex as contacting (the rule
# that labels Vid-HACO's training data; the default of the design contract).
DEFAULT_PROXIMITY_THRESHOLD: float = 0.010
# App. I: the geometric contact rule used for GRAB, contact probability 1 - d / 9 mm
# thresholded at 0.5, i.e. contact where d <= 4.5 mm.
GRAB_PROXIMITY_THRESHOLD: float = 0.0045


@runtime_checkable
class ContactSource(Protocol):
    """Anything that yields per-vertex contact weights for a hand sequence."""

    kind: SourceKind

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        """Non-negative contact weights ``[T, V]`` for ``hand``."""
        ...


def _check_kind(kind: str) -> None:
    if kind not in SOURCE_KINDS:
        raise ValueError(f"unknown source kind {kind!r}; expected one of {SOURCE_KINDS}")


@dataclass(eq=False)
class PrecomputedContact:
    """Contact weights computed elsewhere (a Vid-HACO run, registered glove taxels, ...).

    Attributes:
        weights: ``[T, V]`` non-negative per-vertex weights.
        kind: source kind (default ``"video"``).
    """

    weights: np.ndarray
    kind: SourceKind = "video"

    def __post_init__(self) -> None:
        _check_kind(self.kind)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        if self.weights.ndim != 2:
            raise ValueError(f"weights must be [T, V], got {self.weights.shape}")
        if not np.isfinite(self.weights).all() or (self.weights < 0).any():
            raise ValueError("weights must be finite and non-negative")

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        expected = (hand.num_frames, hand.num_vertices)
        if self.weights.shape != expected:
            raise ValueError(f"weights are {self.weights.shape}, the hand needs {expected}")
        return self.weights.copy()


# Query points per trimesh closest-point call in ProximityContact.signed_distance.
_QUERY_CHUNK = 4096


class ProximityContact:
    """Geometric contact: ``w_v = 1`` where the signed hand-object distance is at most
    ``threshold`` (vertices inside the object count as contacting).

    The default threshold is HACO's 10 mm labelling rule (Sec. 3.2). For GRAB use
    :meth:`grab`, the paper's GRAB rule (App. I: ``1 - d / 9 mm >= 0.5``, i.e. 4.5 mm).
    ASSUMPTION: the weights are binary, as for a Vid-HACO mask (App. A: "GRAB provides
    contact from hand-object proximity in place of pressure").

    Args:
        object_mesh: object surface in the object frame (watertight for an exact inside
            test; otherwise the generalized winding number is used). A watertight mesh with
            several overlapping shells is treated as their solid union
            (:func:`extreme_motion_retargeting.geometry.mesh.solid_union`).
        object_poses: ``[T, 4, 4]`` object-to-world transforms, or ``None`` when the mesh
            is static and already in the world frame.
        threshold: contact distance (default 10 mm, the HACO rule of Sec. 3.2).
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
        self.object_mesh = object_mesh
        self.object_poses = None if object_poses is None else np.asarray(object_poses, dtype=np.float64)
        if self.object_poses is not None and self.object_poses.shape[1:] != (4, 4):
            raise ValueError(f"object_poses must be [T, 4, 4], got {self.object_poses.shape}")
        self.threshold = float(threshold)

    @classmethod
    def grab(cls, object_mesh: trimesh.Trimesh, object_poses: np.ndarray | None = None) -> ProximityContact:
        """Proximity contact with the paper's GRAB rule (App. I, 4.5 mm)."""
        return cls(object_mesh, object_poses, threshold=GRAB_PROXIMITY_THRESHOLD)

    def _points_in_object_frame(self, hand: HumanHandSequence) -> np.ndarray:
        if self.object_poses is None:
            return hand.vertices
        if self.object_poses.shape[0] != hand.num_frames:
            raise ValueError("object_poses and the hand must have the same number of frames")
        rot, trans = self.object_poses[:, :3, :3], self.object_poses[:, :3, 3]
        return np.einsum("tvc,tcd->tvd", hand.vertices - trans[:, None], rot)  # R^T (x - t)

    def signed_distance(self, hand: HumanHandSequence) -> np.ndarray:
        """Signed hand-vertex to object distance ``[T, V]`` (negative inside).

        Exact for vertices within ``threshold`` of the object's bounding box; the others
        are reported as ``+inf`` (they cannot be in contact).
        """
        pts = self._points_in_object_frame(hand).reshape(-1, 3)
        lo, hi = self.object_mesh.bounds
        near = np.all((pts >= lo - self.threshold) & (pts <= hi + self.threshold), axis=1)
        out = np.full(pts.shape[0], np.inf)
        if near.any():
            q = pts[near]
            # Overlapping watertight shells: measure to the solid union's surface (no buried faces).
            surface = solid_union(self.object_mesh)
            # Chunked: trimesh gathers the candidate triangles of all query points in one
            # array, which for a long clip held close to a dense mesh (s1/duck_lift: ~0.36 M
            # points, 97 k faces) exceeds 40 GB. The result does not depend on the chunking.
            dist = np.empty(len(q))
            inside = np.empty(len(q), dtype=bool)
            for start in range(0, len(q), _QUERY_CHUNK):
                part = q[start : start + _QUERY_CHUNK]
                dist[start : start + len(part)] = trimesh.proximity.closest_point(surface, part)[1]
                inside[start : start + len(part)] = points_inside_mesh(part, surface)
            out[near] = np.where(inside, -dist, dist)
        return out.reshape(hand.num_frames, hand.num_vertices)

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        """``1[signed_distance <= threshold]`` ``[T, V]``.

        Equal to thresholding :meth:`signed_distance`, but computed through
        :meth:`contact_mask`, which runs the exact queries only where a conservative bound
        cannot decide (``EMR_CERTIFIED_GEOMETRY=0`` thresholds :meth:`signed_distance`).
        """
        if not certified_enabled():
            return (self.signed_distance(hand) <= self.threshold).astype(np.float64)
        return self.contact_mask(hand).astype(np.float64)

    def contact_mask(self, hand: HumanHandSequence) -> np.ndarray:
        """``signed_distance(hand) <= threshold`` ``[T, V]`` without computing every distance.

        A vertex is in contact iff it lies inside the object or within ``threshold`` of its
        surface (as :meth:`signed_distance` measures it, with trimesh's closest-point query).
        :func:`extreme_motion_retargeting.geometry.certified.surface_bounds` bounds the exact distance from both
        sides, which bounds trimesh's value too (see the comment in the code); only vertices
        whose bounds straddle the threshold get the trimesh query itself, and only vertices
        farther than the threshold get the inside test, through the same branch :meth:`signed_distance` takes
        for their chunk (:func:`extreme_motion_retargeting.geometry.mesh.points_inside_mesh`; for open meshes the
        winding-number branch is chosen per chunk of ``_QUERY_CHUNK`` points, exactly as
        there). Every answer is the exact code's.
        """
        pts = self._points_in_object_frame(hand).reshape(-1, 3)
        lo, hi = self.object_mesh.bounds
        near = np.flatnonzero(np.all((pts >= lo - self.threshold) & (pts <= hi + self.threshold), axis=1))
        out = np.zeros(pts.shape[0], dtype=bool)
        if len(near):
            q = pts[near]
            surface = solid_union(self.object_mesh)
            sb = surface_bounds(surface)
            # Samples beyond threshold + cover cannot change any decision: stop the search there.
            lower, upper = sb.bounds(q, reach=self.threshold + sb.cover + 1e-6)
            # The decision is the one trimesh's closest_point gives, which is not the exact
            # distance: it returns a point on a triangle (so never less than the exact distance,
            # and ``lower > threshold`` decides "far"), but its per-triangle routine has
            # tolerances and it may prefer a second candidate whose squared distance is within
            # tol.merge. Its result is at most sqrt((exact + longest edge)^2 + tol.merge): the
            # nearest triangle is always a candidate and any point on it is within its longest
            # edge of the nearest one. Only that bound below the threshold decides "hit".
            longest = float(surface.edges_unique_length.max()) if len(surface.faces) else 0.0
            from trimesh import tol as _tol

            hit = np.sqrt((upper + longest) ** 2 + _tol.merge) * (1.0 + 1e-12) <= self.threshold
            unsure = np.flatnonzero(~hit & (lower <= self.threshold))
            for start in range(0, len(unsure), _QUERY_CHUNK):
                part = unsure[start : start + _QUERY_CHUNK]
                hit[part] = trimesh.proximity.closest_point(surface, q[part])[1] <= self.threshold
            need = np.flatnonzero(~hit)  # in contact iff inside
            inside = np.zeros(len(q), dtype=bool)
            if len(need):
                if surface.is_watertight:
                    inside[need] = points_inside_mesh(q[need], surface)
                else:
                    # signed_distance tests chunk k = q[k*C:(k+1)*C] with winding_inside, whose
                    # branch depends on the chunk size: reproduce it per chunk.
                    chunk_id = need // _QUERY_CHUNK
                    for k in np.unique(chunk_id):
                        sel = need[chunk_id == k]
                        size = min(_QUERY_CHUNK, len(q) - int(k) * _QUERY_CHUNK)
                        inside[sel] = winding_inside_path(q[sel], surface, _winding_path(size, len(surface.faces)))
            out[near] = hit | inside
        return out.reshape(hand.num_frames, hand.num_vertices)


class BodiesProximityContact:
    """:class:`ProximityContact` against an object made of several rigid bodies (an articulated
    object, :mod:`extreme_motion_retargeting.datasets.bodies`): the object is their union, so a
    vertex is in contact when it is in contact with any body, and its signed distance is the
    smallest over the bodies.

    Args:
        bodies: :class:`extreme_motion_retargeting.datasets.bodies.RigidBody` list (mesh in the
            body frame, ``[T, 4, 4]`` body-to-world poses).
        threshold: contact distance (default 10 mm, as :class:`ProximityContact`).
    """

    kind: SourceKind = "proximity"

    def __init__(self, bodies: list, threshold: float = DEFAULT_PROXIMITY_THRESHOLD) -> None:
        if not bodies:
            raise ValueError("need at least one body")
        self.parts = [ProximityContact(b.mesh, b.poses, threshold=threshold) for b in bodies]
        self.threshold = float(threshold)

    def signed_distance(self, hand: HumanHandSequence) -> np.ndarray:
        return np.min([p.signed_distance(hand) for p in self.parts], axis=0)

    def contact_mask(self, hand: HumanHandSequence) -> np.ndarray:
        return np.any([p.contact_mask(hand) for p in self.parts], axis=0)

    def vertex_weights(self, hand: HumanHandSequence) -> np.ndarray:
        return np.max([p.vertex_weights(hand) for p in self.parts], axis=0)


def proximity_contact(bodies: list, threshold: float = DEFAULT_PROXIMITY_THRESHOLD) -> ProximityContact | BodiesProximityContact:
    """Proximity contact against an object's bodies: :class:`ProximityContact` for one body,
    :class:`BodiesProximityContact` for several."""
    if len(bodies) == 1:
        return ProximityContact(bodies[0].mesh, bodies[0].poses, threshold=threshold)
    return BodiesProximityContact(bodies, threshold=threshold)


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
