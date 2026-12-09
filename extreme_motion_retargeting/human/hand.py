"""Human hand mesh sequence shared by every demonstration source (Sec. 3.1, App. A, C, D)."""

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

PAD_NORMAL_RADIUS, APEX_DISTAL_FRACTION, APEX_PLATEAU_TOL, UPPER_PALM_FRACTION, PALMAR_FACE_COS, _EPS = (
    0.003,
    2.0 / 3.0,
    0.001,
    0.75,
    0.3,
    1e-12,
)
_INCIDENCE_CACHE: dict[tuple[int, bytes], sp.csr_matrix] = {}


def _normalize(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _side_sign(side: str) -> float:
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    return 1.0 if side == "right" else -1.0


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals for ``vertices[..., V, 3]`` and ``faces[F, 3]``."""
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)
    lead, num_v, num_f = vertices.shape[:-2], vertices.shape[-2], faces.shape[0]
    v = vertices.reshape(-1, num_v, 3)
    fn, ikey = (
        np.cross(v[:, faces[:, 1]] - v[:, faces[:, 0]], v[:, faces[:, 2]] - v[:, faces[:, 0]]),
        (num_v, np.ascontiguousarray(faces).tobytes()),
    )
    if ikey not in _INCIDENCE_CACHE:
        if len(_INCIDENCE_CACHE) >= 16:
            _INCIDENCE_CACHE.clear()
        _INCIDENCE_CACHE[ikey] = sp.csr_matrix(
            (np.ones(num_f * 3), (faces.reshape(-1), np.repeat(np.arange(num_f), 3))), shape=(num_v, num_f)
        )
    return _normalize(
        (_INCIDENCE_CACHE[ikey] @ fn.transpose(1, 0, 2).reshape(num_f, -1)).reshape(num_v, -1, 3).transpose(1, 0, 2)
    ).reshape(*lead, num_v, 3)


def palm_frames_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Palm frame W = [f, a, f x a] of Eq. 7 for ``keypoints[..., 21, 3]``."""
    kp = np.asarray(keypoints, dtype=np.float64)
    f, a = _normalize(kp[..., MIDDLE_MCP, :] - kp[..., WRIST, :]), kp[..., PINKY_MCP, :] - kp[..., INDEX_MCP, :]
    a = _normalize(a - np.sum(a * f, axis=-1, keepdims=True) * f)
    return np.stack([f, a, np.cross(f, a)], axis=-1)


def bone_directions_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Unit directions ``[..., 20, 3]`` of the hand bones in :data:`BONES` order (App. C)."""
    kp, (i, j) = np.asarray(keypoints, dtype=np.float64), np.array(BONES).T
    return _normalize(kp[..., j, :] - kp[..., i, :])


def region_axes_from_keypoints(keypoints: np.ndarray) -> np.ndarray:
    """Unit long axes j0 -> j1 ``[..., 18, 3]`` of every region (e^H of Eq. 10)."""
    kp, (j0, j1) = np.asarray(keypoints, dtype=np.float64), np.array(REGION_BOUNDS).T
    return _normalize(kp[..., j1, :] - kp[..., j0, :])


def fallback_palmar_directions(keypoints: np.ndarray, side: str = "right") -> np.ndarray:
    """Keypoint-only palmar directions ``[..., 18, 3]``."""
    kp, sign = np.asarray(keypoints, dtype=np.float64), _side_sign(side)
    w, axes = palm_frames_from_keypoints(kp), region_axes_from_keypoints(kp)
    return np.concatenate(
        [
            _normalize(sign * np.cross(-w[..., :, 1][..., None, :], axes[..., : len(FINGER_REGIONS), :])),
            np.broadcast_to(sign * w[..., :, 2][..., None, :], (*kp.shape[:-2], NUM_REGIONS - len(FINGER_REGIONS), 3)),
        ],
        axis=-2,
    )


def palmar_face_averaging_matrix(vertex_region: np.ndarray, vertex_palmar: np.ndarray) -> np.ndarray:
    """Matrix ``M[18, V]`` with M[r, v] = 1 for the palmar-face vertices of region r."""
    vr, mask = np.asarray(vertex_region, dtype=np.int64), np.asarray(vertex_palmar, dtype=bool)
    m = np.zeros((NUM_REGIONS, vr.shape[0]))
    m[vr[mask], np.nonzero(mask)[0]] = 1.0
    return m


def palmar_directions_from_mesh(
    keypoints: np.ndarray,
    vertex_normals: np.ndarray,
    vertex_region: np.ndarray,
    vertex_palmar: np.ndarray | None,
    side: str = "right",
) -> np.ndarray:
    """Palmar direction ``[..., 18, 3]`` of every region (see the module docstring)."""
    fallback = fallback_palmar_directions(keypoints, side)
    if vertex_palmar is None:
        return fallback
    mean_n, axes = (
        np.einsum(
            "rv,...vc->...rc",
            palmar_face_averaging_matrix(vertex_region, vertex_palmar),
            np.asarray(vertex_normals, dtype=np.float64),
        ),
        region_axes_from_keypoints(keypoints),
    )
    ortho = mean_n - np.sum(mean_n * axes, axis=-1, keepdims=True) * axes
    norm = np.linalg.norm(ortho, axis=-1, keepdims=True)
    out = np.where(norm > 1e-9, ortho / np.maximum(norm, _EPS), fallback)
    out[..., len(FINGER_REGIONS) :, :] = fallback[..., len(FINGER_REGIONS) :, :]
    return out


def pad_apex_index(
    points: np.ndarray,
    axis: np.ndarray,
    palmar: np.ndarray,
    candidate: np.ndarray | None = None,
    distal_fraction: float = APEX_DISTAL_FRACTION,
    plateau_tol: float = APEX_PLATEAU_TOL,
) -> int:
    """Index of the pad apex among the samples ``points[N, 3]`` of one distal pad (Eq. 10)."""
    points = np.asarray(points, dtype=np.float64)
    t = points @ np.asarray(axis, dtype=np.float64)
    distal = t >= t.max() - distal_fraction * (t.max() - t.min())
    cand = distal if candidate is None else distal & np.asarray(candidate, dtype=bool)
    ids = np.flatnonzero(cand if cand.any() else distal)
    height = points[ids] @ np.asarray(palmar, dtype=np.float64)
    plateau = ids[height >= height.max() - plateau_tol]
    return int(plateau[np.argmin(np.linalg.norm(points[plateau] - points[plateau].mean(axis=0), axis=1))])


def find_tip_apex_vertices(
    vertices: np.ndarray,
    keypoints: np.ndarray,
    vertex_region: np.ndarray,
    palmar_dirs: np.ndarray,
    vertex_palmar: np.ndarray | None = None,
) -> np.ndarray:
    """Palmar apex vertex index ``[5]`` of each fingertip for a single frame."""
    vertices, keypoints, vr, pdirs = (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(keypoints, dtype=np.float64),
        np.asarray(vertex_region),
        np.asarray(palmar_dirs, dtype=np.float64),
    )
    axes, out = region_axes_from_keypoints(keypoints), np.empty(NUM_FINGERS, dtype=np.int64)
    for k, finger in enumerate(FINGERS):
        r = REGION_INDEX[distal_region(finger)]
        if (idx := np.nonzero(vr == r)[0]).size == 0:
            raise ValueError(f"no vertex is labelled {distal_region(finger)!r}")
        out[k] = idx[
            pad_apex_index(
                vertices[idx],
                axes[r],
                pdirs[r] if pdirs.shape[0] == NUM_REGIONS else pdirs[k],
                None if vertex_palmar is None else np.asarray(vertex_palmar, dtype=bool)[idx],
            )
        ]
    return out


def label_palm_points(
    points: np.ndarray, keypoints: np.ndarray, upper_fraction: float = UPPER_PALM_FRACTION
) -> np.ndarray:
    """Region indices (``palm``, ``upper_palm`` or ``pinky_base``) for palm points ``[N, 3]``."""
    points, kp = np.asarray(points, dtype=np.float64), np.asarray(keypoints, dtype=np.float64)
    w, origin = palm_frames_from_keypoints(kp), kp[WRIST]
    local, knuckles = (points - origin) @ w, (kp[list(KNUCKLE_KEYPOINTS)] - origin) @ w
    order, pinky, labels = (
        np.argsort(knuckles[:, 1]),
        local[:, 1] >= 0.5 * (knuckles[2, 1] + knuckles[3, 1]),
        np.full(points.shape[0], REGION_INDEX["palm"], dtype=np.int64),
    )
    labels[
        (local[:, 0] >= upper_fraction * np.interp(local[:, 1], knuckles[order, 1], knuckles[order, 0])) & ~pinky
    ] = REGION_INDEX["upper_palm"]
    labels[pinky] = REGION_INDEX["pinky_base"]
    return labels


def palmar_face_mask(
    vertex_normals: np.ndarray,
    vertex_region: np.ndarray,
    reference_dirs: np.ndarray,
    cos_threshold: float = PALMAR_FACE_COS,
) -> np.ndarray:
    """Palmar-face mask ``[V]`` from reference-pose normals and per-region palmar directions."""
    return (
        np.sum(
            np.asarray(vertex_normals) * np.asarray(reference_dirs, dtype=np.float64)[np.asarray(vertex_region)],
            axis=-1,
        )
        > cos_threshold
    )


@dataclass(eq=False)
class HumanHandSequence:
    """A hand mesh sequence with keypoints and semantic region labels (numpy, SI units)."""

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
        self.keypoints, self.vertices, self.faces, self.vertex_normals = (
            np.asarray(self.keypoints, dtype=np.float64),
            np.asarray(self.vertices, dtype=np.float64),
            np.asarray(self.faces, dtype=np.int64),
            np.asarray(self.vertex_normals, dtype=np.float64),
        )
        self.vertex_region, self.tip_apex_vertex, self.fps = (
            np.asarray(self.vertex_region, dtype=np.int64),
            np.asarray(self.tip_apex_vertex, dtype=np.int64),
            float(self.fps),
        )
        _side_sign(self.side)
        t, v = self.vertices.shape[:2]
        if self.keypoints.shape != (t, NUM_KEYPOINTS, 3):
            raise ValueError(f"keypoints must be [T={t}, 21, 3], got {self.keypoints.shape}")
        if self.vertices.shape != (t, v, 3) or self.vertex_normals.shape != (t, v, 3):
            raise ValueError("vertices and vertex_normals must both be [T, V, 3]")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must be [F, 3], got {self.faces.shape}")
        if self.vertex_region.shape != (v,) or self.vertex_region.min() < 0 or self.vertex_region.max() >= NUM_REGIONS:
            raise ValueError("vertex_region must be [V] indexing REGIONS")
        if self.tip_apex_vertex.shape != (NUM_FINGERS,):
            raise ValueError("tip_apex_vertex must have one vertex per finger")
        if self.vertex_palmar is not None:
            self.vertex_palmar = np.asarray(self.vertex_palmar, dtype=bool)
            if self.vertex_palmar.shape != (v,):
                raise ValueError("vertex_palmar must be [V]")

    @property
    def num_frames(self) -> int:
        return self.vertices.shape[0]

    @property
    def num_vertices(self) -> int:
        return self.vertices.shape[1]

    def _kp(self, t: int | None) -> np.ndarray:
        return self.keypoints if t is None else self.keypoints[t]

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

    def region_vertices(self, region: str | int) -> np.ndarray:
        """Indices of the vertices labelled ``region``."""
        return np.nonzero(self.vertex_region == region_index(region))[0]

    def palmar_directions(self, t: int | None = None) -> np.ndarray:
        """Palmar direction ``[(T,) 18, 3]`` of every region (module docstring)."""
        return palmar_directions_from_mesh(
            self._kp(t),
            self.vertex_normals if t is None else self.vertex_normals[t],
            self.vertex_region,
            self.vertex_palmar,
            self.side,
        )

    def palmar_direction(self, t: int, region: str | int) -> np.ndarray:
        """Palmar direction ``[3]`` of ``region`` at frame ``t``."""
        return self.palmar_directions(t)[region_index(region)]

    def palmar_apex(self, t: int | None = None) -> np.ndarray:
        """Palmar apex a^H ``[(T,) 5, 3]`` of each fingertip (Eq. 10)."""
        return (self.vertices if t is None else self.vertices[t])[..., self.tip_apex_vertex, :]

    def pad_normals(self, t: int | None = None) -> np.ndarray:
        """Outward pad normal n^H ``[(T,) 5, 3]`` at each fingertip apex (Eq. 8, Eq. 10)."""
        return _normalize(
            np.einsum(
                "kv,...vc->...kc", self._pad_weights, self.vertex_normals if t is None else self.vertex_normals[t]
            )
        )

    def pad_normal(self, t: int, finger: str | int) -> np.ndarray:
        """Outward pad normal ``[3]`` of ``finger`` at frame ``t``."""
        return self.pad_normals(t)[finger_index(finger)]

    def region_frame(self, t: int, region: str | int) -> tuple[np.ndarray, np.ndarray]:
        """Pad chart of ``region`` at frame ``t`` (App. A step i): ``(R[3, 3], origin[3])``."""
        r = region_index(region)
        x, z = self.region_axes(t)[r], self.palmar_direction(t, r)
        z = _normalize(z - (z @ x) * x)
        return np.stack([x, np.cross(z, x), z], axis=-1), self.keypoints[t, REGION_BOUNDS[r][0]].copy()

    @cached_property
    def _pad_weights(self) -> np.ndarray:
        w, v0 = np.zeros((NUM_FINGERS, self.num_vertices)), self.vertices[0]
        for k, finger in enumerate(FINGERS):
            idx = self.region_vertices(distal_region(finger))
            idx = idx if self.vertex_palmar is None else idx[self.vertex_palmar[idx]]
            w[k, idx[np.linalg.norm(v0[idx] - v0[self.tip_apex_vertex[k]], axis=-1) <= PAD_NORMAL_RADIUS]] = 1.0
            w[k, self.tip_apex_vertex[k]] = 1.0
        return w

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
            **({"vertex_palmar": self.vertex_palmar} if self.vertex_palmar is not None else {}),
        }
        return {prefix + k: v for k, v in out.items()}

    @classmethod
    def from_npz_dict(cls, data: Any, prefix: str = "") -> HumanHandSequence:
        """Inverse of :meth:`to_npz_dict` (``data`` is a mapping such as ``np.load(...)``)."""
        pk = prefix + "vertex_palmar"
        return cls(
            keypoints=data[prefix + "keypoints"],
            vertices=data[prefix + "vertices"],
            faces=data[prefix + "faces"],
            vertex_normals=data[prefix + "vertex_normals"],
            vertex_region=data[prefix + "vertex_region"],
            fps=float(data[prefix + "fps"]),
            tip_apex_vertex=data[prefix + "tip_apex_vertex"],
            side=str(data[prefix + "side"]),
            vertex_palmar=data[pk] if pk in data else None,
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
