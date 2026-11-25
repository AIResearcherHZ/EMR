"""Human hand mesh sequence shared by every demonstration source (Sec. 3.1, App. A, C, D).

``HumanHandSequence`` holds a MANO-like hand mesh per frame, its 21 keypoints and a
per-vertex semantic region label (see :mod:`extreme_motion_retargeting.human.regions`). It provides the human-side
quantities used by the initializer (palm frame W of Eq. 7, bone directions and thumb pad
normal of Eq. 8) and by the style term (palmar apex a^H, pad normal n^H and region long axes
e^H of Eq. 10).

Palmar geometry conventions (shared with the robot side, ``extreme_motion_retargeting.robots.hand_model``):

* The *palmar direction* of a finger region is the outward normal of its palmar face,
  orthogonal to the region's long axis j0 -> j1. It is the normalized mean outward normal of
  the region's palmar-face vertices (``vertex_palmar``), with the long-axis component
  removed. Palm-type regions use the palmar palm normal of the palm frame (Eq. 7).
* ASSUMPTION: the *pad apex* of a fingertip (a^H of Eq. 10) follows the same rule as the
  robot pad apex (``extreme_motion_retargeting.robots.pad_geometry._pad_apex``), implemented here by
  :func:`pad_apex_index`: among the palmar-face samples of the distal pad that lie in the
  distal ``APEX_DISTAL_FRACTION`` (2/3) of the pad's own axial extent along DIP -> TIP, take
  the plateau of samples within ``APEX_PLATEAU_TOL`` (1 mm) of the largest protrusion along
  the palmar direction, and return the sample nearest the plateau centroid. The plateau
  makes the choice robust to near-ties between mesh rings.
* ASSUMPTION: the pad normal n^H is the normalized mean outward vertex normal over the
  palmar-face distal vertices within ``PAD_NORMAL_RADIUS`` (3 mm, the robot's
  ``belly_radius``) of the apex, neighbourhood fixed at frame 0; the robot belly axis uses
  the same rule.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from extreme_motion_retargeting.human.regions import (
    BONES,
    FINGER_REGIONS,
    FINGERS,
    INDEX_MCP,
    KNUCKLE_KEYPOINTS,
    MIDDLE_MCP,
    NUM_FINGERS,
    NUM_KEYPOINTS,
    NUM_REGIONS,
    PINKY_MCP,
    REGION_BOUNDS,
    REGION_INDEX,
    TIP_KEYPOINTS,
    WRIST,
    distal_region,
    finger_index,
    region_index,
)

# ASSUMPTION: radius of the vertex neighbourhood averaged for the pad normal; equal to the
# robot's ``GeometryParams.belly_radius`` so that n^H and the robot belly axis b_i of Eq. 10
# are defined by the same rule.
PAD_NORMAL_RADIUS: float = 0.003
# ASSUMPTION: the apex is searched in the distal two thirds of the pad's axial extent and
# chosen at the centroid of a 1 mm protrusion plateau; equal to the robot's
# ``GeometryParams.apex_distal_fraction`` and ``apex_plateau_tol``.
APEX_DISTAL_FRACTION: float = 2.0 / 3.0
APEX_PLATEAU_TOL: float = 0.001
# ASSUMPTION: palm points beyond this fraction of the wrist -> knuckle-line distance form the
# upper palm (the knuckle pad band, about the distal quarter of the metacarpals).
UPPER_PALM_FRACTION: float = 0.75
# ASSUMPTION: a vertex is on the palmar face of its region when its outward normal in the
# reference pose makes less than ~72 deg with the region's reference palmar direction.
PALMAR_FACE_COS: float = 0.3

_EPS = 1e-12


def _normalize(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _side_sign(side: str) -> float:
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return 1.0 if side == "right" else -1.0


# ----------------------------------------------------------------------------------------
# Batched geometry helpers (leading dimensions are arbitrary)
# ----------------------------------------------------------------------------------------


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals for ``vertices[..., V, 3]`` and ``faces[F, 3]``.

    The faces must be wound counter-clockwise seen from outside, so normals are outward.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    lead, num_v = vertices.shape[:-2], vertices.shape[-2]
    v = vertices.reshape(-1, num_v, 3)
    fn = np.cross(v[:, faces[:, 1]] - v[:, faces[:, 0]], v[:, faces[:, 2]] - v[:, faces[:, 0]])
    num_f = faces.shape[0]
    rows = faces.reshape(-1)
    cols = np.repeat(np.arange(num_f), 3)
    incidence = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(num_v, num_f))
    acc = incidence @ fn.transpose(1, 0, 2).reshape(num_f, -1)  # [V, B*3]
    normals = acc.reshape(num_v, -1, 3).transpose(1, 0, 2)
    return _normalize(normals).reshape(*lead, num_v, 3)


def palm_frames_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Palm frame W = [f, a, f x a] of Eq. 7 for ``keypoints[..., 21, 3]``.

    f points from the wrist to the middle knuckle (MCP); a points from the index knuckle to
    the pinky knuckle, made orthogonal to f. Returns rotation matrices ``[..., 3, 3]`` whose
    columns are (f, a, f x a). For a right hand the third column is the palmar normal.
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    f = _normalize(kp[..., MIDDLE_MCP, :] - kp[..., WRIST, :])
    a = kp[..., PINKY_MCP, :] - kp[..., INDEX_MCP, :]
    a = _normalize(a - np.sum(a * f, axis=-1, keepdims=True) * f)
    return np.stack([f, a, np.cross(f, a)], axis=-1)


def bone_directions_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Unit directions ``[..., 20, 3]`` of the hand bones in :data:`BONES` order (App. C)."""
    kp = np.asarray(keypoints, dtype=np.float64)
    i, j = np.array(BONES).T
    return _normalize(kp[..., j, :] - kp[..., i, :])


def region_axes_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Unit long axes j0 -> j1 ``[..., 18, 3]`` of every region (e^H of Eq. 10)."""
    kp = np.asarray(keypoints, dtype=np.float64)
    j0, j1 = np.array(REGION_BOUNDS).T
    return _normalize(kp[..., j1, :] - kp[..., j0, :])


def fallback_palmar_directions(keypoints: np.ndarray, side: str = "right") -> np.ndarray:
    """Keypoint-only palmar directions ``[..., 18, 3]``.

    ASSUMPTION: without a palmar-face vertex mask, a finger region's palmar direction is
    ``(-a) x e`` (orthogonal to the region axis e), i.e. the finger is taken to flex about the
    radial direction -a of the palm frame. This is exact for the four fingers when they do not
    abduct and only approximate for the thumb. Palm-type regions use the palmar palm normal.
    """
    kp = np.asarray(keypoints, dtype=np.float64)
    sign = _side_sign(side)
    w = palm_frames_from_keypoints(kp)
    axes = region_axes_from_keypoints(kp)
    radial = -w[..., :, 1][..., None, :]
    finger = sign * np.cross(radial, axes[..., : len(FINGER_REGIONS), :])
    finger = _normalize(finger)
    palm_normal = sign * w[..., :, 2][..., None, :]
    palm = np.broadcast_to(palm_normal, (*kp.shape[:-2], NUM_REGIONS - len(FINGER_REGIONS), 3))
    return np.concatenate([finger, palm], axis=-2)


def palmar_face_averaging_matrix(
    vertex_region: np.ndarray, vertex_palmar: np.ndarray
) -> np.ndarray:
    """Matrix ``M[18, V]`` with M[r, v] = 1 for the palmar-face vertices of region r."""
    vertex_region = np.asarray(vertex_region, dtype=np.int64)
    mask = np.asarray(vertex_palmar, dtype=bool)
    m = np.zeros((NUM_REGIONS, vertex_region.shape[0]))
    m[vertex_region[mask], np.nonzero(mask)[0]] = 1.0
    return m


def palmar_directions_from_mesh(
    keypoints: np.ndarray,
    vertex_normals: np.ndarray,
    vertex_region: np.ndarray,
    vertex_palmar: np.ndarray | None,
    side: str = "right",
) -> np.ndarray:
    """Palmar direction ``[..., 18, 3]`` of every region (see the module docstring).

    Finger regions: mean outward normal of the region's palmar-face vertices with the
    component along the region axis removed. Palm-type regions: palmar palm normal (Eq. 7).
    Regions without palmar-face vertices (or ``vertex_palmar is None``) fall back to
    :func:`fallback_palmar_directions`.
    """
    fallback = fallback_palmar_directions(keypoints, side)
    if vertex_palmar is None:
        return fallback
    m = palmar_face_averaging_matrix(vertex_region, vertex_palmar)
    mean_n = np.einsum("rv,...vc->...rc", m, np.asarray(vertex_normals, dtype=np.float64))
    axes = region_axes_from_keypoints(keypoints)
    ortho = mean_n - np.sum(mean_n * axes, axis=-1, keepdims=True) * axes
    norm = np.linalg.norm(ortho, axis=-1, keepdims=True)
    out = np.where(norm > 1e-9, ortho / np.maximum(norm, _EPS), fallback)
    n_fr = len(FINGER_REGIONS)
    out[..., n_fr:, :] = fallback[..., n_fr:, :]
    return out


def pad_apex_index(
    points: np.ndarray,
    axis: np.ndarray,
    palmar: np.ndarray,
    candidate: np.ndarray | None = None,
    distal_fraction: float = APEX_DISTAL_FRACTION,
    plateau_tol: float = APEX_PLATEAU_TOL,
) -> int:
    """Index of the pad apex among the samples ``points[N, 3]`` of one distal pad (Eq. 10).

    Same rule as the robot pad apex (``extreme_motion_retargeting.robots.pad_geometry._pad_apex``): with
    t = points . axis, the candidates are the ``candidate`` (palmar-face) samples with
    t >= t_max - distal_fraction (t_max - t_min); among them, the plateau of samples whose
    protrusion points . palmar is within ``plateau_tol`` of the maximum is formed, and the
    plateau sample nearest the plateau centroid is returned.

    Args:
        points: pad samples (one region's vertices).
        axis: unit long axis of the pad (base -> tip).
        palmar: unit palmar direction of the pad.
        candidate: optional ``[N]`` bool palmar-face mask; all samples if ``None`` or if
            no palmar sample lies in the distal window.
        distal_fraction: fraction of the axial extent searched, from the tip.
        plateau_tol: protrusion tolerance (m) of the plateau.
    """
    points = np.asarray(points, dtype=np.float64)
    t = points @ np.asarray(axis, dtype=np.float64)
    distal = t >= t.max() - distal_fraction * (t.max() - t.min())
    cand = distal if candidate is None else distal & np.asarray(candidate, dtype=bool)
    if not cand.any():
        cand = distal
    ids = np.flatnonzero(cand)
    height = points[ids] @ np.asarray(palmar, dtype=np.float64)
    plateau = ids[height >= height.max() - plateau_tol]
    centroid = points[plateau].mean(axis=0)
    return int(plateau[np.argmin(np.linalg.norm(points[plateau] - centroid, axis=1))])


def find_tip_apex_vertices(
    vertices: np.ndarray,
    keypoints: np.ndarray,
    vertex_region: np.ndarray,
    palmar_dirs: np.ndarray,
    vertex_palmar: np.ndarray | None = None,
) -> np.ndarray:
    """Palmar apex vertex index ``[5]`` of each fingertip for a single frame.

    ``palmar_dirs`` is ``[18, 3]`` (or ``[5, 3]`` for the distal regions only). Each apex is
    :func:`pad_apex_index` over the distal region's vertices, with the pad axis along
    DIP/IP -> TIP and the palmar-face mask ``vertex_palmar`` (if given) as candidates.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    keypoints = np.asarray(keypoints, dtype=np.float64)
    vertex_region = np.asarray(vertex_region)
    palmar_dirs = np.asarray(palmar_dirs, dtype=np.float64)
    axes = region_axes_from_keypoints(keypoints)
    out = np.empty(NUM_FINGERS, dtype=np.int64)
    for k, finger in enumerate(FINGERS):
        r = REGION_INDEX[distal_region(finger)]
        p = palmar_dirs[r] if palmar_dirs.shape[0] == NUM_REGIONS else palmar_dirs[k]
        idx = np.nonzero(vertex_region == r)[0]
        if idx.size == 0:
            raise ValueError(f"no vertex is labelled {distal_region(finger)!r}")
        cand = None if vertex_palmar is None else np.asarray(vertex_palmar, dtype=bool)[idx]
        out[k] = idx[pad_apex_index(vertices[idx], axes[r], p, cand)]
    return out


def label_palm_points(
    points: np.ndarray,
    keypoints: np.ndarray,
    upper_fraction: float = UPPER_PALM_FRACTION,
) -> np.ndarray:
    """Region indices (``palm``, ``upper_palm`` or ``pinky_base``) for palm points ``[N, 3]``.

    ASSUMPTION (the paper shows the regions in Fig. 11 but does not define them):
    points are expressed in the palm frame of Eq. 7 (x along wrist -> middle MCP, y towards
    the pinky). The knuckle line x_k(y) is interpolated linearly through the four MCPs.
    ``pinky_base``: the points on the ulnar side of the midline between the ring and pinky
    MCPs, i.e. the strip over the whole pinky metacarpal from the wrist up to the knuckle.
    It takes precedence over ``upper_palm`` because SHARPA routes it to its pinky
    metacarpal body (App. D), whose palmar pad reaches the pinky knuckle. ``upper_palm``:
    the remaining points with x >= upper_fraction * x_k(y) (the knuckle band of the index,
    middle and ring metacarpals). Everything else is ``palm``.
    """
    points = np.asarray(points, dtype=np.float64)
    keypoints = np.asarray(keypoints, dtype=np.float64)
    w = palm_frames_from_keypoints(keypoints)
    origin = keypoints[WRIST]
    local = (points - origin) @ w
    knuckles = (keypoints[list(KNUCKLE_KEYPOINTS)] - origin) @ w
    order = np.argsort(knuckles[:, 1])
    x_front = np.interp(local[:, 1], knuckles[order, 1], knuckles[order, 0])
    y_split = 0.5 * (knuckles[2, 1] + knuckles[3, 1])  # ring / pinky midline
    pinky = local[:, 1] >= y_split
    upper = (local[:, 0] >= upper_fraction * x_front) & ~pinky
    labels = np.full(points.shape[0], REGION_INDEX["palm"], dtype=np.int64)
    labels[upper] = REGION_INDEX["upper_palm"]
    labels[pinky] = REGION_INDEX["pinky_base"]
    return labels


def palmar_face_mask(
    vertex_normals: np.ndarray,
    vertex_region: np.ndarray,
    reference_dirs: np.ndarray,
    cos_threshold: float = PALMAR_FACE_COS,
) -> np.ndarray:
    """Palmar-face mask ``[V]`` from reference-pose normals and per-region palmar directions."""
    ref = np.asarray(reference_dirs, dtype=np.float64)[np.asarray(vertex_region)]
    return np.sum(np.asarray(vertex_normals) * ref, axis=-1) > cos_threshold


# ----------------------------------------------------------------------------------------
# Sequence container
# ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class HumanHandSequence:
    """A hand mesh sequence with keypoints and semantic region labels (numpy, SI units).

    Attributes:
        keypoints: ``[T, 21, 3]`` MANO/OpenPose keypoints (see :mod:`extreme_motion_retargeting.human.regions`).
        vertices: ``[T, V, 3]`` surface vertices.
        faces: ``[F, 3]`` triangle indices (outward, counter-clockwise winding).
        vertex_normals: ``[T, V, 3]`` outward unit vertex normals.
        vertex_region: ``[V]`` index into ``REGIONS`` of every vertex.
        fps: frame rate.
        tip_apex_vertex: ``[5]`` palmar pad apex vertex per fingertip (thumb .. pinky).
        side: ``"right"`` or ``"left"``.
        vertex_palmar: optional ``[V]`` bool, True on the palmar face of the vertex's region.
        meta: free-form metadata (JSON serializable).
    """

    keypoints: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray
    vertex_region: np.ndarray
    fps: float
    tip_apex_vertex: np.ndarray
    side: str = "right"
    vertex_palmar: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.keypoints = np.asarray(self.keypoints, dtype=np.float64)
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        self.vertex_normals = np.asarray(self.vertex_normals, dtype=np.float64)
        self.vertex_region = np.asarray(self.vertex_region, dtype=np.int64)
        self.tip_apex_vertex = np.asarray(self.tip_apex_vertex, dtype=np.int64)
        self.fps = float(self.fps)
        _side_sign(self.side)
        t, v = self.vertices.shape[:2]
        if self.keypoints.shape != (t, NUM_KEYPOINTS, 3):
            raise ValueError(f"keypoints must be [T={t}, 21, 3], got {self.keypoints.shape}")
        if self.vertices.shape != (t, v, 3) or self.vertex_normals.shape != (t, v, 3):
            raise ValueError("vertices and vertex_normals must both be [T, V, 3]")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must be [F, 3], got {self.faces.shape}")
        if self.vertex_region.shape != (v,):
            raise ValueError(f"vertex_region must be [V={v}], got {self.vertex_region.shape}")
        if self.vertex_region.min() < 0 or self.vertex_region.max() >= NUM_REGIONS:
            raise ValueError("vertex_region values must index REGIONS")
        if self.tip_apex_vertex.shape != (NUM_FINGERS,):
            raise ValueError("tip_apex_vertex must have one vertex per finger")
        if self.vertex_palmar is not None:
            self.vertex_palmar = np.asarray(self.vertex_palmar, dtype=bool)
            if self.vertex_palmar.shape != (v,):
                raise ValueError("vertex_palmar must be [V]")

    # --- sizes -----------------------------------------------------------------------------

    @property
    def num_frames(self) -> int:
        return self.vertices.shape[0]

    @property
    def num_vertices(self) -> int:
        return self.vertices.shape[1]

    def _kp(self, t: int | None) -> np.ndarray:
        return self.keypoints if t is None else self.keypoints[t]

    # --- palm frame and bones (Eq. 7, App. C) --------------------------------------------

    def palm_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """W of Eq. 7 for all frames: ``(R[T, 3, 3], origin[T, 3])`` with origin = wrist."""
        return palm_frames_from_keypoints(self.keypoints), self.keypoints[:, WRIST].copy()

    def palm_frame(self, t: int) -> tuple[np.ndarray, np.ndarray]:
        """W = [f, a, f x a] of Eq. 7 at frame ``t``: ``(R[3, 3], origin[3])``."""
        return palm_frames_from_keypoints(self.keypoints[t]), self.keypoints[t, WRIST].copy()

    def palmar_normal(self, t: int | None = None) -> np.ndarray:
        """Palmar palm normal ``[(T,) 3]`` (third column of W, sign-corrected for the side)."""
        return _side_sign(self.side) * palm_frames_from_keypoints(self._kp(t))[..., :, 2]

    def bone_directions(self, t: int | None = None) -> np.ndarray:
        """Unit bone directions ``[(T,) 20, 3]`` in :data:`extreme_motion_retargeting.human.regions.BONES` order."""
        return bone_directions_from_keypoints(self._kp(t))

    def region_axes(self, t: int | None = None) -> np.ndarray:
        """Unit region long axes j0 -> j1 ``[(T,) 18, 3]`` (e^H of Eq. 10)."""
        return region_axes_from_keypoints(self._kp(t))

    def fingertips(self, t: int | None = None) -> np.ndarray:
        """TIP keypoints ``[(T,) 5, 3]`` (g_TIP of Eq. 9)."""
        return self._kp(t)[..., list(TIP_KEYPOINTS), :]

    # --- regions -------------------------------------------------------------------------

    def region_vertices(self, region: str | int) -> np.ndarray:
        """Indices of the vertices labelled ``region``."""
        return np.nonzero(self.vertex_region == region_index(region))[0]

    def palmar_directions(self, t: int | None = None) -> np.ndarray:
        """Palmar direction ``[(T,) 18, 3]`` of every region (module docstring)."""
        normals = self.vertex_normals if t is None else self.vertex_normals[t]
        return palmar_directions_from_mesh(
            self._kp(t), normals, self.vertex_region, self.vertex_palmar, self.side
        )

    def palmar_direction(self, t: int, region: str | int) -> np.ndarray:
        """Palmar direction ``[3]`` of ``region`` at frame ``t``."""
        return self.palmar_directions(t)[region_index(region)]

    def region_frame(self, t: int, region: str | int) -> tuple[np.ndarray, np.ndarray]:
        """Pad chart of ``region`` at frame ``t`` (App. A step i): ``(R[3, 3], origin[3])``.

        Columns of R: x = region long axis j0 -> j1, y = z x x, z = palmar direction (pad
        normal side). The origin is the keypoint j0.
        """
        r = region_index(region)
        x = self.region_axes(t)[r]
        z = self.palmar_direction(t, r)
        z = _normalize(z - (z @ x) * x)
        return np.stack([x, np.cross(z, x), z], axis=-1), self.keypoints[t, REGION_BOUNDS[r][0]].copy()

    # --- fingertip pads (Eq. 8, Eq. 10) ---------------------------------------------------

    def palmar_apex(self, t: int | None = None) -> np.ndarray:
        """Palmar apex a^H ``[(T,) 5, 3]`` of each fingertip (Eq. 10)."""
        v = self.vertices if t is None else self.vertices[t]
        return v[..., self.tip_apex_vertex, :]

    @cached_property
    def _pad_weights(self) -> np.ndarray:
        """``[5, V]`` indicator of the apex neighbourhood (palmar distal vertices, frame 0)."""
        w = np.zeros((NUM_FINGERS, self.num_vertices))
        v0 = self.vertices[0]
        for k, finger in enumerate(FINGERS):
            idx = self.region_vertices(distal_region(finger))
            if self.vertex_palmar is not None:
                idx = idx[self.vertex_palmar[idx]]
            d = np.linalg.norm(v0[idx] - v0[self.tip_apex_vertex[k]], axis=-1)
            w[k, idx[d <= PAD_NORMAL_RADIUS]] = 1.0
            w[k, self.tip_apex_vertex[k]] = 1.0
        return w

    def pad_normals(self, t: int | None = None) -> np.ndarray:
        """Outward pad normal n^H ``[(T,) 5, 3]`` at each fingertip apex (Eq. 8, Eq. 10)."""
        normals = self.vertex_normals if t is None else self.vertex_normals[t]
        return _normalize(np.einsum("kv,...vc->...kc", self._pad_weights, normals))

    def pad_normal(self, t: int, finger: str | int) -> np.ndarray:
        """Outward pad normal ``[3]`` of ``finger`` at frame ``t``."""
        return self.pad_normals(t)[finger_index(finger)]

    # --- I/O -----------------------------------------------------------------------------

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Arrays for ``np.savez`` (keys optionally prefixed)."""
        out = {
            "keypoints": self.keypoints,
            "vertices": self.vertices,
            "faces": self.faces,
            "vertex_normals": self.vertex_normals,
            "vertex_region": self.vertex_region,
            "fps": np.asarray(self.fps),
            "tip_apex_vertex": self.tip_apex_vertex,
            "side": np.asarray(self.side),
            "meta": np.asarray(json.dumps(self.meta)),
        }
        if self.vertex_palmar is not None:
            out["vertex_palmar"] = self.vertex_palmar
        return {prefix + k: v for k, v in out.items()}

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "") -> HumanHandSequence:
        """Inverse of :meth:`to_npz_dict` (``data`` is a mapping such as ``np.load(...)``)."""
        palmar_key = prefix + "vertex_palmar"
        return cls(
            keypoints=data[prefix + "keypoints"],
            vertices=data[prefix + "vertices"],
            faces=data[prefix + "faces"],
            vertex_normals=data[prefix + "vertex_normals"],
            vertex_region=data[prefix + "vertex_region"],
            fps=float(data[prefix + "fps"]),
            tip_apex_vertex=data[prefix + "tip_apex_vertex"],
            side=str(data[prefix + "side"]),
            vertex_palmar=data[palmar_key] if palmar_key in data else None,
            meta=json.loads(str(data[prefix + "meta"])),
        )

    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz``."""
        np.savez_compressed(path, **self.to_npz_dict())

    @classmethod
    def load(cls, path: str | Path) -> HumanHandSequence:
        """Load a sequence written by :meth:`save`."""
        with np.load(path) as data:
            return cls.from_npz_dict(data)


__all__ = [
    "APEX_DISTAL_FRACTION",
    "APEX_PLATEAU_TOL",
    "PAD_NORMAL_RADIUS",
    "HumanHandSequence",
    "bone_directions_from_keypoints",
    "compute_vertex_normals",
    "fallback_palmar_directions",
    "find_tip_apex_vertices",
    "label_palm_points",
    "palm_frames_from_keypoints",
    "palmar_directions_from_mesh",
    "palmar_face_mask",
    "palmar_face_averaging_matrix",
    "pad_apex_index",
    "region_axes_from_keypoints",
]
