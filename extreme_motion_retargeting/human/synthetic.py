"""Procedural right hand and scripted grasp episodes (stand-in for MANO / GRAB data).

The hand is a 16-bone linear-blend-skinned surface (one palm/root bone plus three bones per
finger, like MANO) made of swept elliptical tubes per finger with a hemispherical tip cap and
a rounded-box palm. Every vertex carries one of the 18 semantic regions of
:mod:`extreme_motion_retargeting.human.regions`, a palmar-face flag and outward normals.

Hand frame (meters): origin at the wrist keypoint, x towards the fingers, y towards the
thumb (radial), z dorsal; the palm faces -z. With this convention the palm frame W of Eq. 7
is close to (x, -y, -z).

Episodes (:func:`make_episode`) grasp an analytic object (sphere, cylinder, box): approach,
close every grasping finger by a 1-D search on its flexion synergy (or joint by joint, MCP
then PIP then DIP, for the wrapping power grasp) until the finger surface reaches the object
SDF and squeezes ``squeeze`` (1-2 mm, a soft-pad model) into it, hold,
lift (the object moves rigidly with the hand), lower, release and retreat. Per-vertex
contact weights follow the 10 mm rule of Sec. 3.2 (``"binary"``, video-like) or a glove-like
pressure proxy (``"pressure"``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh

from extreme_motion_retargeting.human.hand import (
    PALMAR_FACE_COS,
    HumanHandSequence,
    compute_vertex_normals,
    find_tip_apex_vertices,
    label_palm_points,
    palmar_directions_from_mesh,
)
from extreme_motion_retargeting.human.regions import (
    FINGER_KEYPOINTS,
    FINGERS,
    NUM_FINGERS,
    NUM_KEYPOINTS,
    REGION_INDEX,
    PALM_REGIONS,
    REGIONS,
    WRIST,
)

NUM_BONES = 1 + 3 * NUM_FINGERS  # root (palm) + 3 per finger, bone 1 + 3k + s
# Columns of a finger's joint vector theta[..., k, :]:
#   fingers: (MCP flexion, MCP abduction, PIP flexion, DIP flexion)
#   thumb:   (CMC flexion, CMC abduction, MCP flexion, IP flexion)
# Flexion rotates about the bone-frame +y axis and curls the finger towards its pad (-z);
# abduction rotates about the bone-frame +z axis (towards the thumb for the four fingers).
JOINT_NAMES: dict[str, tuple[str, str, str, str]] = {
    "thumb": ("cmc_flex", "cmc_abd", "mcp_flex", "ip_flex"),
    **{f: ("mcp_flex", "mcp_abd", "pip_flex", "dip_flex") for f in FINGERS[1:]},
}

FPS = 30.0
# Contact weight rules.
BINARY_CONTACT_THRESHOLD = 0.010  # Sec. 3.2: HACO 10 mm vertex-contact rule.
# ASSUMPTION: glove-like pressure proxy, linear in the depth below a 2 mm shell around the
# object (w = 1 on the object surface, growing with penetration).
PRESSURE_SHELL = 0.002

ContactMode = Literal["binary", "pressure"]


def _rot(axis: int, angle: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[..., 3, 3]`` about coordinate ``axis`` by ``angle[...]``."""
    angle = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(angle), np.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.zeros((*angle.shape, 3, 3))
    r[..., axis, axis] = 1.0
    r[..., i, i] = c
    r[..., j, j] = c
    r[..., i, j] = -s
    r[..., j, i] = s
    return r


def _transform(r: np.ndarray | None = None, t: np.ndarray | None = None) -> np.ndarray:
    """Homogeneous transforms ``[..., 4, 4]`` from rotations and/or translations."""
    lead = np.shape(r)[:-2] if r is not None else np.shape(t)[:-1]
    out = np.zeros((*lead, 4, 4))
    out[..., :3, :3] = np.eye(3) if r is None else r
    if t is not None:
        out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def _apply(tf: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply ``tf[..., 4, 4]`` to ``points[..., N, 3]``."""
    return points @ np.swapaxes(tf[..., :3, :3], -1, -2) + tf[..., None, :3, 3]


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------------------------------
# Hand shape
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HandShape:
    """Anthropometric parameters of the procedural right hand (meters, radians).

    ASSUMPTION: a small adult hand. Nominal wrist -> middle MCP is 77 mm and middle MCP ->
    fingertip 92 mm, so wrist -> middle fingertip is about 0.169 m (typical adult-male hand
    lengths are about 0.19 m). App. C says the robot's fingers are about 40 mm longer than
    the human's; what is matched here is the total wrist -> middle fingertip offset to the
    SHARPA Wave (about 0.203 m to its middle fingertip frame, i.e. about 35 mm), consistent
    with App. C's robot palm sitting 25-36 mm behind the human palm. Most of that offset
    comes from the shorter palm (SHARPA: about 99 mm from the hand centre to the middle
    knuckle); the finger chains are about as long as SHARPA's (about 93 mm). The split was
    kept because the grasp presets are tuned to it.
    """

    # Proximal joint (thumb CMC, finger MCP) positions in the hand frame, thumb .. pinky.
    joint_bases: tuple[tuple[float, float, float], ...] = (
        (0.024, 0.020, -0.007),
        (0.074, 0.021, 0.000),
        (0.077, 0.000, 0.001),
        (0.072, -0.018, 0.000),
        (0.065, -0.034, -0.002),
    )
    # Bone lengths base -> tip (thumb: metacarpal, proximal, distal; fingers: phalanges).
    # The last length ends at the TIP keypoint, which is the distal end of the tip surface.
    lengths: tuple[tuple[float, float, float], ...] = (
        (0.044, 0.031, 0.027),
        (0.041, 0.023, 0.021),
        (0.044, 0.026, 0.022),
        (0.042, 0.025, 0.021),
        (0.033, 0.019, 0.019),
    )
    # Tube radius at the base joint, the two inner joints and the tip.
    radii: tuple[tuple[float, float, float, float], ...] = (
        (0.0115, 0.0102, 0.0094, 0.0088),
        (0.0095, 0.0085, 0.0078, 0.0072),
        (0.0098, 0.0088, 0.0080, 0.0074),
        (0.0092, 0.0082, 0.0075, 0.0070),
        (0.0082, 0.0074, 0.0068, 0.0064),
    )
    # Rest splay of the four fingers about the hand z axis (positive towards the thumb).
    splay: tuple[float, float, float, float] = (0.07, 0.0, -0.07, -0.16)
    # Rest direction of the thumb metacarpal and the direction its pad faces (hand frame).
    thumb_axis: tuple[float, float, float] = (0.80, 0.52, -0.28)
    thumb_pad: tuple[float, float, float] = (0.0, -0.80, -0.60)
    # Palm block: wrist-side end (x), dorsal and palmar surface heights (z), margins.
    palm_back: float = -0.012
    palm_top: float = 0.011
    palm_bottom: float = -0.016
    palm_front_margin: float = 0.004
    palm_side_margin: float = 0.003

    def scaled(
        self, rng: np.random.Generator, global_std: float = 0.03, bone_std: float = 0.02
    ) -> HandShape:
        """Random anthropometric variation (global scale and per-bone length jitter)."""
        g = 1.0 + global_std * rng.standard_normal()
        lengths = np.asarray(self.lengths) * g * (1.0 + bone_std * rng.standard_normal((5, 3)))
        return replace(
            self,
            joint_bases=tuple(map(tuple, np.asarray(self.joint_bases) * g)),
            lengths=tuple(map(tuple, lengths)),
            radii=tuple(map(tuple, np.asarray(self.radii) * g)),
            palm_back=self.palm_back * g,
            palm_top=self.palm_top * g,
            palm_bottom=self.palm_bottom * g,
        )

    def rest_rotations(self) -> np.ndarray:
        """Bone frame ``[5, 3, 3]`` of each proximal bone at zero joint angles."""
        x = _unit(np.asarray(self.thumb_axis))
        p = np.asarray(self.thumb_pad, dtype=np.float64)
        z = -_unit(p - (p @ x) * x)
        thumb = np.stack([x, np.cross(z, x), z], axis=-1)
        return np.concatenate([thumb[None], _rot(2, np.asarray(self.splay))], axis=0)


# ----------------------------------------------------------------------------------------
# Skinned hand
# ----------------------------------------------------------------------------------------

# Mesh resolution.
_RING_POINTS = 16
_RINGS_PER_BONE = (7, 5, 5)
_CAP_RINGS = 4
_PALM_SUBDIVISIONS = 3
_PALM_POWER = 4.0  # L^p superellipsoid exponent of the palm block (rounded box)
_BASE_RING_DEPTH = 0.6  # depth (in base radii) of the first finger ring inside the palm
# ASSUMPTION: blend width (fraction of the local radius) of the skinning weights at joints.
_BLEND_HALF_WIDTH = 0.6
# ASSUMPTION: elliptical finger cross-section, flatter on the dorsal side, with a palmar pulp
# bulge on the distal segment: a raised-cosine bump of relative height _PULP_BULGE centred
# at u = _PULP_CENTER along DIP/IP -> TIP (mid-segment) so that the pad apex is well defined
# and lies well inside the apex search window of extreme_motion_retargeting.human.hand.pad_apex_index.
_PALMAR_SCALE = 1.05
_DORSAL_SCALE = 0.92
_PULP_BULGE = 0.18
_PULP_CENTER = 0.5
_PULP_HALF_WIDTH = 0.25
# Relative margin of the analytic inside tests used to remove buried vertices.
_INSIDE_TOL = 1e-6


@dataclass(eq=False)
class SyntheticHand:
    """Linear-blend-skinned procedural hand (all arrays in the hand frame at rest).

    Attributes:
        shape: the parameters it was built from.
        rest_rotations: ``[5, 3, 3]`` proximal bone frames at zero joint angles.
        rest_vertices: ``[V, 3]``; faces: ``[F, 3]``.
        skin_weights: ``[V, 16]`` LBS weights (bone 0 palm, bone 1 + 3k + s finger k segment s).
        vertex_region: ``[V]``; vertex_palmar: ``[V]``; vertex_finger: ``[V]`` (-1 for palm).
        vertex_axis_point: ``[V, 3]`` centre of the cross-section the vertex was swept around
            (the palm centre for palm vertices); used to check normal orientation.
        tip_apex_vertex: ``[5]`` palmar pad apex vertices (rule of :mod:`extreme_motion_retargeting.human.hand`).
    """

    shape: HandShape
    rest_rotations: np.ndarray
    rest_vertices: np.ndarray
    faces: np.ndarray
    skin_weights: np.ndarray
    vertex_region: np.ndarray
    vertex_palmar: np.ndarray
    vertex_finger: np.ndarray
    vertex_axis_point: np.ndarray
    tip_apex_vertex: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.int64))

    @property
    def num_vertices(self) -> int:
        return self.rest_vertices.shape[0]

    def bone_transforms(self, theta: np.ndarray) -> np.ndarray:
        """Bone frames ``[..., 16, 4, 4]`` in the hand frame for joints ``theta[..., 5, 4]``.

        Chain per finger k: B1 = Trans(base_k) R0_k Rz(abd) Ry(flex0); B2 = B1 Trans(L1 x)
        Ry(flex1); B3 = B2 Trans(L2 x) Ry(flex2). Bone frames: x along the bone, z dorsal.
        """
        theta = np.asarray(theta, dtype=np.float64)
        lead = theta.shape[:-2]
        lengths = np.asarray(self.shape.lengths)

        def child(parent: np.ndarray, length: np.ndarray, angle: np.ndarray) -> np.ndarray:
            offset = np.zeros((*lead, NUM_FINGERS, 3))
            offset[..., 0] = length
            return parent @ _transform(_rot(1, angle), offset)

        r1 = self.rest_rotations @ _rot(2, theta[..., 1]) @ _rot(1, theta[..., 0])
        b1 = _transform(r1, np.broadcast_to(np.asarray(self.shape.joint_bases), (*lead, 5, 3)))
        b2 = child(b1, lengths[:, 0], theta[..., 2])
        b3 = child(b2, lengths[:, 1], theta[..., 3])
        out = np.zeros((*lead, NUM_BONES, 4, 4))
        out[..., 0, :, :] = np.eye(4)
        out[..., 1:, :, :] = np.stack([b1, b2, b3], axis=-3).reshape(*lead, NUM_BONES - 1, 4, 4)
        return out

    @cached_property
    def _inv_rest_bones(self) -> np.ndarray:
        """``B_b(0)^-1`` for the LBS transforms G_b = B_b(theta) B_b(0)^-1."""
        return np.linalg.inv(self.bone_transforms(np.zeros((NUM_FINGERS, 4))))

    def keypoints_from_bones(self, bones: np.ndarray) -> np.ndarray:
        """21 keypoints ``[..., 21, 3]`` from bone frames ``[..., 16, 4, 4]``."""
        lead = bones.shape[:-3]
        kp = np.zeros((*lead, NUM_KEYPOINTS, 3))
        kp[..., WRIST, :] = bones[..., 0, :3, 3]
        lengths = np.asarray(self.shape.lengths)
        for k, finger in enumerate(FINGERS):
            ids = FINGER_KEYPOINTS[finger]
            for s in range(3):
                kp[..., ids[s], :] = bones[..., 1 + 3 * k + s, :3, 3]
            b3 = bones[..., 3 + 3 * k, :, :]
            kp[..., ids[3], :] = b3[..., :3, 3] + lengths[k, 2] * b3[..., :3, 0]
        return kp

    def pose(
        self,
        theta: np.ndarray,
        wrist: np.ndarray | None = None,
        vertex_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Skinned vertices ``[..., V', 3]`` and keypoints ``[..., 21, 3]``.

        Args:
            theta: ``[..., 5, 4]`` joint angles.
            wrist: optional ``[..., 4, 4]`` hand-to-world transforms.
            vertex_ids: optional subset of vertices to evaluate.
        """
        bones = self.bone_transforms(theta)
        rel = bones @ self._inv_rest_bones
        weights = self.skin_weights if vertex_ids is None else self.skin_weights[vertex_ids]
        rest = self.rest_vertices if vertex_ids is None else self.rest_vertices[vertex_ids]
        blend = np.einsum("vb,...bij->...vij", weights, rel[..., :3, :])  # [..., V, 3, 4]
        verts = np.einsum("...vij,vj->...vi", blend[..., :3], rest) + blend[..., 3]
        kp = self.keypoints_from_bones(bones)
        if wrist is not None:
            verts = _apply(wrist, verts)
            kp = _apply(wrist, kp)
        return verts, kp

    def sequence(
        self, theta: np.ndarray, wrist: np.ndarray, fps: float = FPS, meta: dict | None = None
    ) -> HumanHandSequence:
        """Posed :class:`HumanHandSequence` for ``theta[T, 5, 4]`` and ``wrist[T, 4, 4]``."""
        verts, kp = self.pose(theta, wrist)
        return HumanHandSequence(
            keypoints=kp,
            vertices=verts,
            faces=self.faces,
            vertex_normals=compute_vertex_normals(verts, self.faces),
            vertex_region=self.vertex_region,
            fps=fps,
            tip_apex_vertex=self.tip_apex_vertex,
            side="right",
            vertex_palmar=self.vertex_palmar,
            meta=dict(meta or {}),
        )


def _tube_profile(shape: HandShape, k: int, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cross-section half-axes of finger ``k``'s tube at axial positions ``s`` (m).

    Returns ``(r_y, r_palmar, r_dorsal)``: the half-axis along the bone y axis and the
    palmar (-z) and dorsal (+z) half-axes. The tube ends in a hemispherical cap of the tip
    radius whose extreme point is the TIP keypoint at ``s = sum(lengths)``.
    """
    lengths = np.asarray(shape.lengths[k])
    radii = np.asarray(shape.radii[k])
    r_tip = radii[3]
    s_end = lengths.sum() - r_tip  # axial position where the cap starts
    dip = lengths[0] + lengths[1]
    s = np.asarray(s, dtype=np.float64)
    s_body = np.minimum(s, s_end)
    r = np.interp(s_body, [0.0, lengths[0], dip, s_end], radii)
    u = (s_body - dip) / lengths[2]
    bump = np.where(
        np.abs(u - _PULP_CENTER) < _PULP_HALF_WIDTH,
        0.5 * (1.0 + np.cos(np.pi * (u - _PULP_CENTER) / _PULP_HALF_WIDTH)),
        0.0,
    )
    cap = np.sqrt(np.clip(1.0 - (np.maximum(s - s_end, 0.0) / r_tip) ** 2, 0.0, 1.0))
    r_y = cap * r
    return r_y, _PALMAR_SCALE * (1.0 + _PULP_BULGE * bump) * r_y, _DORSAL_SCALE * r_y


def _finger_tube(shape: HandShape, k: int, rest_rot: np.ndarray) -> dict[str, np.ndarray]:
    """Swept tube of finger ``k`` at rest: vertices, faces, skinning and labels."""
    base = np.asarray(shape.joint_bases[k])
    lengths = np.asarray(shape.lengths[k])
    radii = np.asarray(shape.radii[k])
    x_ax, y_ax, z_ax = rest_rot[:, 0], rest_rot[:, 1], rest_rot[:, 2]
    joints_s = np.array([0.0, lengths[0], lengths[0] + lengths[1]])
    r_tip = radii[3]
    s_end = lengths.sum() - r_tip  # axial position where the hemispherical cap starts

    # Axial stations: one ring inside the palm, rings along each bone, then the cap rings
    # at s_end + r_tip sin(alpha).
    seg_ends = np.array([lengths[0], lengths[0] + lengths[1], s_end])
    starts = np.array([0.0, seg_ends[0], seg_ends[1]])
    alpha = 0.5 * np.pi * np.arange(1, _CAP_RINGS + 1) / (_CAP_RINGS + 1)
    s_all = np.concatenate([
        [-_BASE_RING_DEPTH * radii[0]],
        *[np.linspace(starts[b], seg_ends[b], n, endpoint=(b == 2)) for b, n in enumerate(_RINGS_PER_BONE)],
        s_end + r_tip * np.sin(alpha),
    ])
    r_y, r_palmar, r_dorsal = _tube_profile(shape, k, s_all)
    phi = 2.0 * np.pi * np.arange(_RING_POINTS) / _RING_POINTS
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    ys = r_y[:, None] * cos_p[None]
    zs = np.where(sin_p[None] < 0, r_palmar[:, None], r_dorsal[:, None]) * sin_p[None]

    n_rings = s_all.shape[0]
    centers = base + s_all[:, None] * x_ax
    verts = centers[:, None] + ys[..., None] * y_ax + zs[..., None] * z_ax
    verts = verts.reshape(-1, 3)
    tip = base + lengths.sum() * x_ax
    verts = np.concatenate([verts, tip[None]])
    axis_pts = np.concatenate([np.repeat(centers, _RING_POINTS, axis=0), (tip - r_tip * x_ax)[None]])
    s_vert = np.concatenate([np.repeat(s_all, _RING_POINTS), [lengths.sum()]])

    # Faces: quads between consecutive rings (outward winding) and a fan to the tip vertex.
    m = np.arange(_RING_POINTS)
    i = np.arange(n_rings - 1)[:, None]
    a = i * _RING_POINTS + m
    b = i * _RING_POINTS + (m + 1) % _RING_POINTS
    c = b + _RING_POINTS
    d = a + _RING_POINTS
    quads = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], axis=1).reshape(-1, 3)
    last = (n_rings - 1) * _RING_POINTS
    tip_idx = n_rings * _RING_POINTS
    fan = np.stack([last + m, last + (m + 1) % _RING_POINTS, np.full_like(m, tip_idx)], -1)
    faces = np.concatenate([quads, fan])

    # Skinning: rigid to the bone of the nearest joint's child side, blended across each
    # joint from the parent bone (palm for the base joint) to the child bone.
    weights = np.zeros((s_vert.shape[0], NUM_BONES))
    near = np.argmin(np.abs(s_vert[:, None] - joints_s[None]), axis=1)
    h = _BLEND_HALF_WIDTH * radii[near]
    child_w = _smoothstep((s_vert - joints_s[near] + h) / (2.0 * h))
    parent = np.where(near == 0, 0, 3 * k + near)  # palm for the base joint
    child = 1 + 3 * k + near
    rows = np.arange(s_vert.shape[0])
    np.add.at(weights, (rows, parent), 1.0 - child_w)
    np.add.at(weights, (rows, child), child_w)

    # Palmar face: cross-section direction within ~72 deg of the bone's -z (pad side).
    radial = (verts - axis_pts) @ np.stack([y_ax, z_ax], -1)
    palmar = -radial[:, 1] > PALMAR_FACE_COS * np.linalg.norm(radial, axis=1)
    palmar[-1] = False  # tip vertex
    return {
        "vertices": verts,
        "faces": faces,
        "weights": weights,
        "axis_points": axis_pts,
        "palmar": palmar,
    }


def _inside_tube(shape: HandShape, k: int, rest_rot: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``[N]`` bool: ``points[N, 3]`` (hand frame, rest pose) lie strictly inside tube ``k``."""
    q = (points - np.asarray(shape.joint_bases[k])) @ rest_rot
    s, y, z = q[:, 0], q[:, 1], q[:, 2]
    r_y, r_palmar, r_dorsal = _tube_profile(shape, k, s)
    r_z = np.where(z < 0.0, r_palmar, r_dorsal)
    s0 = -_BASE_RING_DEPTH * shape.radii[k][0]
    along = (s > s0) & (s < float(np.sum(shape.lengths[k])))
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (y / r_y) ** 2 + (z / r_z) ** 2
    return along & (rho < 1.0 - _INSIDE_TOL)


def _palm_span(shape: HandShape) -> tuple[float, float]:
    """Ulnar and radial y bounds ``(y_lo, y_hi)`` of the palm block."""
    bases = np.asarray(shape.joint_bases)[1:]
    radii = np.asarray(shape.radii)[1:, 0]
    return (
        float(bases[3, 1] - radii[3] - shape.palm_side_margin),
        float(bases[0, 1] + radii[0] + shape.palm_side_margin),
    )


def _palm_front(shape: HandShape, y: np.ndarray) -> np.ndarray:
    """x of the palm block's front edge (knuckle line plus margin) at lateral position ``y``."""
    bases = np.asarray(shape.joint_bases)[1:]
    order = np.argsort(bases[:, 1])
    return np.interp(y, bases[order, 1], bases[order, 0]) + shape.palm_front_margin


def _palm_block(shape: HandShape) -> dict[str, np.ndarray]:
    """Rounded-box palm in the hand frame whose front edge follows the knuckle line.

    The block is the unit L^p ball (p = ``_PALM_POWER``) under the map u -> (x, y, z) with
    x = back + (u_x + 1) / 2 (front(y) - back) and y, z affine in u_y, u_z.
    """
    sphere = trimesh.creation.icosphere(subdivisions=_PALM_SUBDIVISIONS)
    u = np.asarray(sphere.vertices)
    u = u / np.sum(np.abs(u) ** _PALM_POWER, axis=1, keepdims=True) ** (1.0 / _PALM_POWER)
    y_lo, y_hi = _palm_span(shape)
    y = 0.5 * (y_hi + y_lo) + 0.5 * (y_hi - y_lo) * u[:, 1]
    z = 0.5 * (shape.palm_top + shape.palm_bottom) + 0.5 * (shape.palm_top - shape.palm_bottom) * u[:, 2]
    x_front = _palm_front(shape, y)
    x = shape.palm_back + 0.5 * (u[:, 0] + 1.0) * (x_front - shape.palm_back)
    verts = np.stack([x, y, z], axis=1)
    center = 0.5 * np.array(
        [shape.palm_back + x_front.max(), y_hi + y_lo, shape.palm_top + shape.palm_bottom]
    )
    return {"vertices": verts, "faces": np.asarray(sphere.faces), "center": center}


def _inside_palm(shape: HandShape, points: np.ndarray) -> np.ndarray:
    """``[N]`` bool: ``points[N, 3]`` (hand frame) lie strictly inside the palm block."""
    y_lo, y_hi = _palm_span(shape)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    u = np.stack([
        2.0 * (x - shape.palm_back) / (_palm_front(shape, y) - shape.palm_back) - 1.0,
        (2.0 * y - (y_hi + y_lo)) / (y_hi - y_lo),
        (2.0 * z - (shape.palm_top + shape.palm_bottom)) / (shape.palm_top - shape.palm_bottom),
    ], axis=1)
    return np.sum(np.abs(u) ** _PALM_POWER, axis=1) < 1.0 - _INSIDE_TOL


def build_hand(shape: HandShape | None = None) -> SyntheticHand:
    """Build the rest-pose skinned hand mesh with region labels and pad apices.

    The palm block and the five finger tubes overlap at the knuckles and the thumb base.
    ASSUMPTION: instead of stitching them into one closed surface, every vertex that lies
    inside another part at rest is removed together with its faces, so the mesh is the
    visible outer surface of the union (with small open seams of about one ring spacing).
    App. A averages contact positions and normals over the hand *surface*; buried vertices
    would otherwise add interior points and inward-facing normals to those averages.
    """
    shape = shape or HandShape()
    rest_rot = shape.rest_rotations()
    palm = _palm_block(shape)
    n_palm = palm["vertices"].shape[0]
    w_palm = np.zeros((n_palm, NUM_BONES))
    w_palm[:, 0] = 1.0
    palm["weights"] = w_palm
    palm["axis_points"] = np.broadcast_to(palm["center"], (n_palm, 3))
    palm["palmar"] = compute_vertex_normals(palm["vertices"], palm["faces"])[:, 2] < -PALMAR_FACE_COS
    parts = [palm] + [_finger_tube(shape, k, rest_rot[k]) for k in range(NUM_FINGERS)]

    sizes = np.array([p["vertices"].shape[0] for p in parts])
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    verts = np.concatenate([p["vertices"] for p in parts])
    faces = np.concatenate([p["faces"] + o for p, o in zip(parts, offsets, strict=True)]).astype(np.int64)
    part = np.repeat(np.arange(-1, NUM_FINGERS), sizes)

    # Remove the buried vertices and every face touching one; drop unreferenced vertices.
    hidden = (part != -1) & _inside_palm(shape, verts)
    for k in range(NUM_FINGERS):
        hidden |= (part != k) & _inside_tube(shape, k, rest_rot[k], verts)
    faces = faces[~hidden[faces].any(axis=1)]
    keep = np.zeros(verts.shape[0], dtype=bool)
    keep[faces.reshape(-1)] = True
    faces = (np.cumsum(keep) - 1)[faces]
    verts = verts[keep]
    skin = np.concatenate([p["weights"] for p in parts])[keep]
    palmar = np.concatenate([p["palmar"] for p in parts])[keep]

    # Region labels: argmax skinning bone (as in the MANO adapter); palm-bone vertices are
    # carved into palm / upper_palm / pinky_base (extreme_motion_retargeting.human.hand.label_palm_points).
    hand = SyntheticHand(
        shape=shape,
        rest_rotations=rest_rot,
        rest_vertices=verts,
        faces=faces,
        skin_weights=skin,
        vertex_region=np.zeros(verts.shape[0], dtype=np.int64),
        vertex_palmar=palmar,
        vertex_finger=part[keep],
        vertex_axis_point=np.concatenate([p["axis_points"] for p in parts])[keep],
    )
    _, kp_rest = hand.pose(np.zeros((NUM_FINGERS, 4)))
    dominant = np.argmax(skin, axis=1)
    region = np.where(dominant > 0, dominant - 1, 0)
    on_palm = dominant == 0
    region[on_palm] = label_palm_points(verts[on_palm], kp_rest)
    hand.vertex_region = region
    normals = compute_vertex_normals(verts, faces)
    dirs = palmar_directions_from_mesh(kp_rest, normals, region, palmar)
    hand.tip_apex_vertex = find_tip_apex_vertices(verts, kp_rest, region, dirs, palmar)
    return hand


# ----------------------------------------------------------------------------------------
# Analytic objects
# ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnalyticObject:
    """Sphere (radius,), cylinder (radius, height; axis z) or box (full extents), centred."""

    kind: Literal["sphere", "cylinder", "box"]
    size: tuple[float, ...]

    def sdf(self, points: np.ndarray) -> np.ndarray:
        """Exact signed distance (negative inside) of ``points[..., 3]`` in the object frame."""
        p = np.asarray(points, dtype=np.float64)
        if self.kind == "sphere":
            return np.linalg.norm(p, axis=-1) - self.size[0]
        if self.kind == "cylinder":
            r, h = self.size
            q = np.stack([np.linalg.norm(p[..., :2], axis=-1) - r, np.abs(p[..., 2]) - 0.5 * h], -1)
        elif self.kind == "box":
            q = np.abs(p) - 0.5 * np.asarray(self.size)
        else:
            raise ValueError(f"unknown object kind {self.kind!r}")
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
        return outside + np.minimum(q.max(axis=-1), 0.0)

    def mesh(self) -> trimesh.Trimesh:
        """Watertight triangle mesh in the object frame."""
        if self.kind == "sphere":
            return trimesh.creation.icosphere(subdivisions=4, radius=self.size[0])
        if self.kind == "cylinder":
            return trimesh.creation.cylinder(radius=self.size[0], height=self.size[1], sections=64)
        return trimesh.creation.box(extents=self.size)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "size": [float(s) for s in self.size]}


# ----------------------------------------------------------------------------------------
# Grasp planning
# ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class GraspPlan:
    """A grasp expressed in the hand frame, before closing the fingers.

    Attributes:
        obj: the object.
        object_in_hand: ``[4, 4]`` object pose in the hand frame at the grasp.
        object_in_world: ``[4, 4]`` object rest pose in the world (before the random yaw).
        approach: unit direction (hand frame) along which the hand moves towards the object.
        open_theta / closed_theta: ``[5, 4]`` synergy end points per finger.
        closure: per finger, ``None`` to search the closure, or a fixed closure in [0, 1].
        sequential: fingers whose closure is searched joint by joint (MCP, then PIP, then
            DIP, each until its distal part is squeezed into the object, as in a wrapping
            power grasp) instead of along the linear open -> closed synergy.
        placed_squeeze: depth (m) by which the plan's object placement already presses a
            finger with a fixed closure into the object, per finger index (for the meta).
        palm_target: if set, the object is first slid along ``approach`` until the minimum
            signed distance of the ``seat_regions`` of the open hand equals this value (palm
            contact, negative = squeeze).
        seat_regions: regions that seat against the object; they are excluded from the
            finger closure searches.
        expected_regions: regions that must be in contact during the hold.
        forbidden_fingers: fingers that must stay free of contact.
    """

    obj: AnalyticObject
    object_in_hand: np.ndarray
    object_in_world: np.ndarray
    approach: np.ndarray
    open_theta: np.ndarray
    closed_theta: np.ndarray
    closure: list[float | None]
    sequential: tuple[str, ...] = ()
    placed_squeeze: dict[int, float] = field(default_factory=dict)
    palm_target: float | None = None
    seat_regions: tuple[str, ...] = PALM_REGIONS
    expected_regions: tuple[str, ...] = ()
    forbidden_fingers: tuple[str, ...] = ()


def _object_sdf_in_hand(
    obj: AnalyticObject, object_in_hand: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    """Signed distance to the object of points given in the hand frame."""
    inv = np.linalg.inv(object_in_hand)
    return lambda pts: obj.sdf(_apply(inv, pts))


def _search_closure(
    hand: SyntheticHand,
    plan: GraspPlan,
    theta_of: Callable[[np.ndarray], np.ndarray],
    vertex_ids: np.ndarray,
    squeeze: float,
    n_grid: int = 41,
    n_bisect: int = 30,
) -> float | None:
    """1-D search of a closure s in [0, 1] until ``vertex_ids`` are ``squeeze`` inside the object.

    ``theta_of(s[n]) -> [n, 5, 4]`` maps closures to hand joint angles. Returns s* with
    min_v sdf(v(s*)) = -squeeze (first crossing on a grid, refined by bisection), or
    ``None`` if the vertices never get that deep over the whole range.
    """
    sdf = _object_sdf_in_hand(plan.obj, plan.object_in_hand)

    def gap(s: np.ndarray) -> np.ndarray:
        verts, _ = hand.pose(theta_of(s), vertex_ids=vertex_ids)
        return sdf(verts).min(axis=1) + squeeze

    grid = np.linspace(0.0, 1.0, n_grid)
    g = gap(grid)
    hit = np.nonzero(g <= 0.0)[0]
    if hit.size == 0:
        return None
    if hit[0] == 0:
        return 0.0  # already squeezed into the object at the start of the range
    lo, hi = grid[hit[0] - 1], grid[hit[0]]
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(np.array([mid]))[0] > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


# Joint columns driven by each stage of a sequential closure, and the first segment they
# move: MCP (flexion and abduction) moves segments >= 0, PIP >= 1, DIP >= 2.
_SEQUENTIAL_STAGES: tuple[tuple[tuple[int, ...], int], ...] = (((0, 1), 0), ((2,), 1), ((3,), 2))


def _close_finger(hand: SyntheticHand, plan: GraspPlan, k: int, squeeze: float) -> tuple[np.ndarray, bool]:
    """Per-joint closure fractions ``[4]`` of finger ``k`` and whether it reached the object.

    Synergy fingers search one closure s for all four joints (theta = open + s (closed -
    open)); fingers in ``plan.sequential`` search the MCP, PIP and DIP closures in turn,
    each stage stopping when the segments it moves are ``squeeze`` inside the object (a
    stage that never reaches the object closes fully). Seat regions are ignored.
    """
    seat = np.isin(hand.vertex_region, [REGION_INDEX[r] for r in plan.seat_regions])
    finger = (hand.vertex_finger == k) & ~seat
    delta = plan.closed_theta[k] - plan.open_theta[k]
    frac = np.zeros(4)

    def theta_of(cols: tuple[int, ...]) -> Callable[[np.ndarray], np.ndarray]:
        def fn(s: np.ndarray) -> np.ndarray:
            theta = np.repeat(plan.open_theta[None], len(s), axis=0)
            f = np.repeat(frac[None], len(s), axis=0)
            f[:, list(cols)] = np.asarray(s)[:, None]
            theta[:, k] = plan.open_theta[k] + f * delta
            return theta
        return fn

    if FINGERS[k] not in plan.sequential:
        s = _search_closure(hand, plan, theta_of((0, 1, 2, 3)), np.nonzero(finger)[0], squeeze)
        frac[:] = 1.0 if s is None else s
        return frac, s is not None
    reached = False
    for cols, first_segment in _SEQUENTIAL_STAGES:
        moving = finger & np.isin(hand.vertex_region, [3 * k + seg for seg in range(first_segment, 3)])
        s = _search_closure(hand, plan, theta_of(cols), np.nonzero(moving)[0], squeeze)
        frac[list(cols)] = 1.0 if s is None else s
        reached |= s is not None
    return frac, reached


def _seat_object(hand: SyntheticHand, plan: GraspPlan, n_bisect: int = 40) -> None:
    """Slide the object along the approach until the seat regions' gap is ``palm_target``.

    The object is moved by ``-lam * approach`` in the hand frame (equivalently the hand moves
    by ``+lam * approach``); the first crossing of the target on a grid of lam is refined by
    bisection.
    """
    if plan.palm_target is None:
        return
    seat = np.isin(hand.vertex_region, [REGION_INDEX[r] for r in plan.seat_regions])
    palm, _ = hand.pose(plan.open_theta, vertex_ids=np.nonzero(seat)[0])
    inv = np.linalg.inv(plan.object_in_hand)

    def gap(lam: np.ndarray) -> np.ndarray:
        local = _apply(inv, palm[None] + np.asarray(lam)[:, None, None] * plan.approach)
        return plan.obj.sdf(local).min(axis=1) - plan.palm_target

    grid = np.linspace(-0.05, 0.15, 201)
    g = gap(grid)
    cross = np.nonzero((g[:-1] > 0.0) & (g[1:] <= 0.0))[0]
    if cross.size == 0:
        raise ValueError("cannot seat the object against the palm along the approach")
    lo, hi = grid[cross[0]], grid[cross[0] + 1]
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap(np.array([mid]))[0] > 0.0 else (lo, mid)
    plan.object_in_hand = plan.object_in_hand.copy()
    plan.object_in_hand[:3, 3] -= 0.5 * (lo + hi) * plan.approach


# ----------------------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------------------

_DEG = np.pi / 180.0


def _synergy(mcp: float, pip: float, dip: float, abd: float = 0.0) -> np.ndarray:
    return np.array([mcp, abd, pip, dip]) * _DEG


# Regions the power grasp must touch during the hold: the four fingers wrap the handle with
# all three phalanges (sequential closure), the thumb pad closes over it, the palm seats.
POWER_EXPECTED_REGIONS: tuple[str, ...] = (
    "thumb_distal",
    *(f"{f}_{s}" for f in FINGERS[1:] for s in ("proximal", "middle", "distal")),
    "palm",
)


def _plan_power_cylinder(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    radius = 0.025 * (1.0 + jitter * rng.uniform(-1.0, 1.0))
    height = 0.16
    obj = AnalyticObject("cylinder", (radius, height))
    # Handle axis (object z) along the hand's radial axis y, tilted towards the fingers on
    # the radial side like a natural power grasp; the thenar seats against it with the palm.
    tilt = 20.0 * _DEG
    z_o = np.array([np.sin(tilt), np.cos(tilt), 0.0])
    x_o = np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    r_oh = np.stack([x_o, np.cross(z_o, x_o), z_o], axis=-1)
    center = np.array([0.055, 0.0, hand.shape.palm_bottom - radius - 0.010])
    open_theta = np.stack([_synergy(-40, 0, 0, abd=-10), *[_synergy(0, 0, 0)] * 4])
    closed_theta = np.stack([_synergy(30, 60, 60, abd=40), *[_synergy(85, 100, 70)] * 4])
    return GraspPlan(
        obj=obj,
        object_in_hand=_transform(r_oh, center),
        object_in_world=_transform(None, np.array([0.0, 0.0, 0.5 * height])),
        approach=np.array([0.0, 0.0, -1.0]),
        open_theta=open_theta,
        closed_theta=closed_theta,
        closure=[None] * 5,
        sequential=FINGERS[1:],
        palm_target=-0.001,
        seat_regions=PALM_REGIONS + ("thumb_proximal",),
        expected_regions=POWER_EXPECTED_REGIONS,
    )


def _plan_tripod_sphere(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    radius = 0.024 * (1.0 + jitter * rng.uniform(-1.0, 1.0))
    obj = AnalyticObject("sphere", (radius,))
    open_theta = np.stack([
        _synergy(-25, 0, 0),
        _synergy(10, 5, 5),
        _synergy(10, 5, 5),
        _synergy(20, 30, 20, abd=-15),
        _synergy(25, 35, 25, abd=-20),
    ])
    closed_theta = np.stack([
        _synergy(40, 45, 30),
        _synergy(75, 70, 40),
        _synergy(75, 70, 40),
        _synergy(25, 25, 15, abd=-15),
        _synergy(30, 25, 15, abd=-20),
    ])
    plan = GraspPlan(
        obj=obj,
        object_in_hand=np.eye(4),
        object_in_world=_transform(None, np.array([0.0, 0.0, 0.12])),
        approach=np.array([0.0, 0.0, -1.0]),
        open_theta=open_theta,
        closed_theta=closed_theta,
        closure=[None, None, None, 1.0, 1.0],
        expected_regions=("thumb_distal", "index_distal", "middle_distal"),
        forbidden_fingers=("ring", "pinky"),
    )
    # Place the sphere where the thumb, index and middle pads meet at mid closure: centre =
    # mean of (apex + r * pad normal) over the three pads.
    theta = open_theta + 0.55 * (closed_theta - open_theta)
    verts, _ = hand.pose(theta)
    normals = compute_vertex_normals(verts, hand.faces)
    apex = verts[hand.tip_apex_vertex[:3]]
    center = np.mean(apex + radius * normals[hand.tip_apex_vertex[:3]], axis=0)
    plan.object_in_hand = _transform(None, center)
    return plan


# Lateral-pinch card: length along the index middle phalanx and centre position along it (as
# a fraction of the phalanx length). ASSUMPTION: hand-tuned so that the card presses the
# middle phalanx rather than the larger proximal phalanx at the curled PIP joint.
LATERAL_BOX_LENGTH = 0.020
LATERAL_BOX_CENTER = 0.65


def _plan_lateral_pinch_box(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    scale = 1.0 + jitter * rng.uniform(-1.0, 1.0)
    extents = (LATERAL_BOX_LENGTH * scale, 0.050 * scale, 0.004)
    obj = AnalyticObject("box", extents)
    index_curl = _synergy(55, 85, 45)
    open_theta = np.stack([
        _synergy(-30, 0, 0),
        index_curl,
        _synergy(65, 90, 50),
        _synergy(70, 90, 50),
        _synergy(75, 90, 50),
    ])
    closed_theta = open_theta.copy()
    # Thumb closure flexes the IP joint enough for the pad (not the IP side) to land first.
    closed_theta[0] = _synergy(30, 20, 40)
    theta = open_theta.copy()
    bones = hand.bone_transforms(theta)
    verts, _ = hand.pose(theta)
    # Radial (lateral) face of the index middle phalanx: the most radial vertex of the
    # index_middle region in its bone frame, half way along the segment.
    b_mid = bones[1 + 3 * 1 + 1]
    ids = np.nonzero(hand.vertex_region == REGION_INDEX["index_middle"])[0]
    local = _apply(np.linalg.inv(b_mid), verts[ids])
    l_mid = hand.shape.lengths[1][1]
    near_mid = np.abs(local[:, 0] - 0.5 * l_mid) < 0.25 * l_mid
    side = local[near_mid][np.argmax(local[near_mid, 1])]
    squeeze = rng.uniform(0.001, 0.002)
    # Box frame: x along the phalanx, z (thin axis) along the radial normal (bone +y), y
    # palmar (bone -z); the box centre is shifted dorsally, so the box sticks out of the
    # fist on the dorsal side of the curled phalanx.
    center_local = np.array([LATERAL_BOX_CENTER * l_mid, side[1] + 0.5 * extents[2] - squeeze,
                             0.5 * extents[1] - hand.shape.radii[1][1]])
    r_box = b_mid[:3, :3] @ np.stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], axis=-1)
    center = _apply(b_mid, center_local[None])[0]
    return GraspPlan(
        obj=obj,
        object_in_hand=_transform(r_box, center),
        object_in_world=_transform(None, np.array([0.0, 0.0, 0.10])),
        approach=b_mid[:3, 1].copy(),
        open_theta=open_theta,
        closed_theta=closed_theta,
        closure=[None, 0.0, 0.0, 0.0, 0.0],
        placed_squeeze={1: squeeze},
        expected_regions=("thumb_distal", "index_middle"),
        forbidden_fingers=("ring", "pinky"),
    )


def _plan_palm_press_box(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    scale = 1.0 + jitter * rng.uniform(-1.0, 1.0)
    extents = (0.20 * scale, 0.13 * scale, 0.05)
    obj = AnalyticObject("box", extents)
    center = np.array([0.075, -0.005, hand.shape.palm_bottom - 0.5 * extents[2] - 0.010])
    open_theta = np.stack([
        _synergy(-25, 0, 0),
        *[_synergy(-5, 0, 0)] * 4,
    ])
    closed_theta = np.stack([
        _synergy(-25, 0, 0),
        *[_synergy(45, 10, 5)] * 4,
    ])
    return GraspPlan(
        obj=obj,
        object_in_hand=_transform(None, center),
        object_in_world=_transform(None, np.array([0.0, 0.0, 0.5 * extents[2]])),
        approach=np.array([0.0, 0.0, -1.0]),
        open_theta=open_theta,
        closed_theta=closed_theta,
        closure=[0.0, None, None, None, None],
        palm_target=-0.0015,
        seat_regions=PALM_REGIONS + ("thumb_proximal",),
        expected_regions=("palm", "index_distal", "middle_distal", "ring_distal", "pinky_distal"),
    )


# preset(hand, rng, jitter) -> GraspPlan; ``jitter`` is the relative object-size variation.
PRESETS: dict[str, Callable[[SyntheticHand, np.random.Generator, float], GraspPlan]] = {
    "power_cylinder": _plan_power_cylinder,
    "tripod_sphere": _plan_tripod_sphere,
    "lateral_pinch_box": _plan_lateral_pinch_box,
    "palm_press_box": _plan_palm_press_box,
}

# Phase durations in frames at 30 fps (ASSUMPTION: the paper gives no script; ~3 s clips).
PHASES: tuple[tuple[str, int], ...] = (
    ("approach", 15),
    ("close", 12),
    ("hold", 6),
    ("lift", 15),
    ("hold_lifted", 6),
    ("lower", 15),
    ("release", 9),
    ("retreat", 12),
)
LIFT_HEIGHT = 0.08
APPROACH_DISTANCE = 0.08
# ASSUMPTION: the pre-grasp pose is the closest offset along the approach at which the open
# hand is at least this far from the object (so approach frames carry no 10 mm contact).
PREGRASP_CLEARANCE = 0.013
# Relative object-size variation at ``variation = 1``.
OBJECT_SIZE_JITTER = 0.08


# ----------------------------------------------------------------------------------------
# Episodes
# ----------------------------------------------------------------------------------------


def contact_weights(signed_distance: np.ndarray, mode: ContactMode = "binary") -> np.ndarray:
    """Per-vertex contact weights from hand-to-object signed distances ``[T, V]``.

    ``"binary"``: w = 1 if d <= 10 mm (HACO rule, Sec. 3.2; video-like, App. A w_v = 1).
    ``"pressure"``: w = max(0, (2 mm - d) / 2 mm), a glove-like pressure proxy (ASSUMPTION).
    """
    d = np.asarray(signed_distance, dtype=np.float64)
    if mode == "binary":
        return (d <= BINARY_CONTACT_THRESHOLD).astype(np.float64)
    if mode == "pressure":
        return np.maximum(0.0, (PRESSURE_SHELL - d) / PRESSURE_SHELL)
    raise ValueError(f"unknown contact mode {mode!r}")


@dataclass(eq=False)
class SyntheticEpisode:
    """A scripted grasp episode.

    Attributes:
        hand: the posed hand sequence (world frame).
        weights: ``[T, V]`` per-vertex contact weights (``meta["contact_mode"]``).
        object_mesh: object mesh in the object frame.
        object_poses: ``[T, 4, 4]`` object-to-world transforms.
        meta: JSON-serializable description (preset, seed, object, phases, closures, ...).
        signed_distance: ``[T, V]`` signed distance of every hand vertex to the object.
        obj: the analytic object (exact SDF in the object frame).
        joint_angles: ``[T, 5, 4]`` synthetic joint angles (column order of JOINT_NAMES).
        wrist_poses: ``[T, 4, 4]`` hand-frame-to-world transforms.
    """

    hand: HumanHandSequence
    weights: np.ndarray
    object_mesh: trimesh.Trimesh
    object_poses: np.ndarray
    meta: dict[str, Any]
    signed_distance: np.ndarray | None = None
    obj: AnalyticObject | None = None
    joint_angles: np.ndarray | None = None
    wrist_poses: np.ndarray | None = None

    @property
    def phases(self) -> list[str]:
        """Phase name of every frame."""
        return list(self.meta["phase_per_frame"])

    def frames(self, phase: str) -> np.ndarray:
        """Frame indices of ``phase``."""
        return np.nonzero(np.asarray(self.phases) == phase)[0]

    def region_contact(self, threshold: float = 0.0) -> np.ndarray:
        """``[T, 18]`` bool: some vertex of the region has weight > ``threshold``."""
        out = np.zeros((self.weights.shape[0], len(REGIONS)), dtype=bool)
        for r in range(len(REGIONS)):
            ids = self.hand.vertex_region == r
            if ids.any():
                out[:, r] = (self.weights[:, ids] > threshold).any(axis=1)
        return out

    def object_mesh_world(self, t: int) -> trimesh.Trimesh:
        """Object mesh at frame ``t`` in the world frame."""
        mesh = self.object_mesh.copy()
        mesh.apply_transform(self.object_poses[t])
        return mesh

    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz`` (hand arrays prefixed with ``hand_``)."""
        arrays = self.hand.to_npz_dict(prefix="hand_")
        arrays.update(
            weights=self.weights,
            object_poses=self.object_poses,
            object_vertices=np.asarray(self.object_mesh.vertices),
            object_faces=np.asarray(self.object_mesh.faces),
            meta=np.asarray(json.dumps(self.meta)),
        )
        for key in ("signed_distance", "joint_angles", "wrist_poses"):
            if getattr(self, key) is not None:
                arrays[key] = getattr(self, key)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> SyntheticEpisode:
        """Load an episode written by :meth:`save`."""
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            obj_info = meta.get("object")
            return cls(
                hand=HumanHandSequence.from_npz_dict(data, prefix="hand_"),
                weights=data["weights"],
                object_mesh=trimesh.Trimesh(data["object_vertices"], data["object_faces"], process=False),
                object_poses=data["object_poses"],
                meta=meta,
                obj=AnalyticObject(obj_info["kind"], tuple(obj_info["size"])) if obj_info else None,
                **{k: data[k] for k in ("signed_distance", "joint_angles", "wrist_poses") if k in data},
            )


def _phase_schedule() -> tuple[np.ndarray, np.ndarray]:
    """Per-frame phase names and normalized progress tau in (0, 1] within each phase."""
    names = np.concatenate([[name] * n for name, n in PHASES])
    tau = np.concatenate([np.arange(1, n + 1) / n for _, n in PHASES])
    return names, tau


def _motion_profile(
    phase: np.ndarray, tau: np.ndarray, pregrasp: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hand back-off ``lam`` along -approach, closure fraction ``sigma`` and lift per frame."""
    lam, sigma, lift = (np.zeros(phase.shape[0]) for _ in range(3))
    for name, lam_fn, sigma_fn, lift_fn in (
        ("approach", lambda x: pregrasp + APPROACH_DISTANCE * (1.0 - _smoothstep(x)), 0.0, 0.0),
        # The hand reaches the grasp pose at 60 % of the closing phase.
        ("close", lambda x: pregrasp * (1.0 - _smoothstep(x / 0.6)), _smoothstep, 0.0),
        ("hold", 0.0, 1.0, 0.0),
        ("lift", 0.0, 1.0, lambda x: LIFT_HEIGHT * _smoothstep(x)),
        ("hold_lifted", 0.0, 1.0, LIFT_HEIGHT),
        ("lower", 0.0, 1.0, lambda x: LIFT_HEIGHT * (1.0 - _smoothstep(x))),
        # The hand starts backing off once the fingers are 40 % open.
        ("release", lambda x: pregrasp * _smoothstep((x - 0.4) / 0.6), lambda x: 1.0 - _smoothstep(x), 0.0),
        ("retreat", lambda x: pregrasp + APPROACH_DISTANCE * _smoothstep(x), 0.0, 0.0),
    ):
        m = phase == name
        for out, fn in ((lam, lam_fn), (sigma, sigma_fn), (lift, lift_fn)):
            out[m] = fn(tau[m]) if callable(fn) else fn
    return lam, sigma, lift


def _pregrasp_offset(hand: SyntheticHand, plan: GraspPlan) -> float:
    """Smallest back-off along the approach at which the open hand clears the object."""
    sdf = _object_sdf_in_hand(plan.obj, plan.object_in_hand)
    open_verts, _ = hand.pose(plan.open_theta)
    offsets = np.arange(0.0, 0.2, 0.0025)
    clearance = sdf(open_verts[None] - offsets[:, None, None] * plan.approach).min(axis=1)
    ok = np.nonzero(clearance >= PREGRASP_CLEARANCE)[0]
    if ok.size == 0:
        raise ValueError("the open hand cannot clear the object along the approach")
    return float(offsets[ok[0]])


def make_episode(
    preset: str,
    seed: int = 0,
    contact_mode: ContactMode = "binary",
    variation: float = 1.0,
) -> SyntheticEpisode:
    """Generate a scripted grasp episode (30 fps, 90 frames, world frame z up).

    Args:
        preset: one of :data:`PRESETS` (``power_cylinder``, ``tripod_sphere``,
            ``lateral_pinch_box``, ``palm_press_box``).
        seed: RNG seed; the episode is a deterministic function of its arguments.
        contact_mode: ``"binary"`` or ``"pressure"`` (see :func:`contact_weights`).
        variation: scale of the seeded random variations (bone lengths +-3 % globally and
            +-2 % per bone, object size +-8 %); 0 gives the nominal hand and object. The
            world yaw of the object and the 1-2 mm pad squeeze are always randomized.

    ``meta["closure"]`` is ``[5][4]``: the closure fraction of every joint column between
    the open and closed synergy end points. ``meta["squeeze"]`` is the depth (m) each
    finger was actually pressed into the object (``None`` for fingers with a fixed closure
    that the plan did not place in contact, or that never reached the object), and
    ``meta["palm_squeeze"]`` the seat depth of the palm (``None`` without palm seating).
    """
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    rng = np.random.default_rng(seed)
    shape = HandShape().scaled(rng, global_std=0.03 * variation, bone_std=0.02 * variation)
    hand = build_hand(shape)
    plan = PRESETS[preset](hand, rng, OBJECT_SIZE_JITTER * variation)
    plan.object_in_world = _transform(_rot(2, rng.uniform(-np.pi, np.pi))) @ plan.object_in_world
    _seat_object(hand, plan)

    # Close each finger: fixed closure or 1-D search on the object SDF (soft-pad squeeze).
    # ``squeeze`` records the depth actually applied per finger: the searched depth, the
    # plan's placement depth, or None for a fixed closure that was not placed in contact.
    draws = rng.uniform(0.001, 0.002, NUM_FINGERS)
    closure = np.ones((NUM_FINGERS, 4))
    squeeze: list[float | None] = [None] * NUM_FINGERS
    reached: list[str] = []
    for k, fixed in enumerate(plan.closure):
        if fixed is not None:
            closure[k] = fixed
            continue
        closure[k], hit = _close_finger(hand, plan, k, float(draws[k]))
        if hit:
            reached.append(FINGERS[k])
            squeeze[k] = float(draws[k])
    for k, depth in plan.placed_squeeze.items():
        squeeze[k] = float(depth)
    grasp_theta = plan.open_theta + closure * (plan.closed_theta - plan.open_theta)
    pregrasp = _pregrasp_offset(hand, plan)

    phase, tau = _phase_schedule()
    lam, sigma, lift = _motion_profile(phase, tau, pregrasp)
    theta = plan.open_theta + sigma[:, None, None] * (grasp_theta - plan.open_theta)
    hand_at_grasp = plan.object_in_world @ np.linalg.inv(plan.object_in_hand)
    back_off = _transform(None, -lam[:, None] * plan.approach)
    up = _transform(None, lift[:, None] * np.array([0.0, 0.0, 1.0]))
    wrist = up @ hand_at_grasp @ back_off
    object_poses = up @ plan.object_in_world

    seq = hand.sequence(theta, wrist, FPS, meta={"source": "synthetic", "preset": preset, "seed": int(seed)})
    dist = plan.obj.sdf(_apply(np.linalg.inv(object_poses), seq.vertices))
    meta = {
        "preset": preset,
        "seed": int(seed),
        "variation": float(variation),
        "fps": FPS,
        "contact_mode": contact_mode,
        "object": plan.obj.to_dict(),
        "phase_per_frame": phase.tolist(),
        "phases": [[name, n] for name, n in PHASES],
        "closure": closure.tolist(),
        "squeeze": squeeze,
        "palm_squeeze": None if plan.palm_target is None else -float(plan.palm_target),
        "fingers_reaching_object": reached,
        "expected_regions": list(plan.expected_regions),
        "forbidden_fingers": list(plan.forbidden_fingers),
        "pregrasp_offset": pregrasp,
        "joint_names": {f: list(JOINT_NAMES[f]) for f in FINGERS},
        "bone_lengths": [list(map(float, x)) for x in shape.lengths],
    }
    return SyntheticEpisode(
        hand=seq,
        weights=contact_weights(dist, contact_mode),
        object_mesh=plan.obj.mesh(),
        object_poses=object_poses,
        meta=meta,
        signed_distance=dist,
        obj=plan.obj,
        joint_angles=theta,
        wrist_poses=wrist,
    )


__all__ = [
    "AnalyticObject",
    "GraspPlan",
    "HandShape",
    "JOINT_NAMES",
    "PRESETS",
    "PHASES",
    "SyntheticEpisode",
    "SyntheticHand",
    "build_hand",
    "contact_weights",
    "make_episode",
]
