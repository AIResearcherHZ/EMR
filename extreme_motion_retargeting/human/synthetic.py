"""Procedural right hand and scripted grasp episodes (stand-in for MANO / GRAB data)."""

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
    PALM_REGIONS,
    REGION_INDEX,
    REGIONS,
    WRIST,
)

NUM_BONES, FPS, BINARY_CONTACT_THRESHOLD, PRESSURE_SHELL = 1 + 3 * NUM_FINGERS, 30.0, 0.010, 0.002
JOINT_NAMES: dict[str, tuple[str, str, str, str]] = {
    "thumb": ("cmc_flex", "cmc_abd", "mcp_flex", "ip_flex"),
    **dict.fromkeys(FINGERS[1:], ("mcp_flex", "mcp_abd", "pip_flex", "dip_flex")),
}
ContactMode = Literal["binary", "pressure"]
_RING_POINTS, _RINGS_PER_BONE, _CAP_RINGS, _PALM_SUBDIVISIONS = 16, (7, 5, 5), 4, 3
_PALM_POWER, _BASE_RING_DEPTH, _BLEND_HALF_WIDTH, _DEG = 4.0, 0.6, 0.6, np.pi / 180.0
_PALMAR_SCALE, _DORSAL_SCALE, _PULP_BULGE, _PULP_CENTER, _PULP_HALF_WIDTH, _INSIDE_TOL = (
    1.05,
    0.92,
    0.18,
    0.5,
    0.25,
    1e-6,
)
LATERAL_BOX_LENGTH, LATERAL_BOX_CENTER, LIFT_HEIGHT, APPROACH_DISTANCE, PREGRASP_CLEARANCE, OBJECT_SIZE_JITTER = (
    0.020,
    0.65,
    0.08,
    0.08,
    0.013,
    0.08,
)
POWER_EXPECTED_REGIONS: tuple[str, ...] = (
    "thumb_distal",
    *(f"{f}_{s}" for f in FINGERS[1:] for s in ("proximal", "middle", "distal")),
    "palm",
)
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
_SEQUENTIAL_STAGES: tuple[tuple[tuple[int, ...], int], ...] = (((0, 1), 0), ((2,), 1), ((3,), 2))


def _rot(axis: int, angle: np.ndarray) -> np.ndarray:
    angle = np.asarray(angle, dtype=np.float64)
    c, s, (i, j) = np.cos(angle), np.sin(angle), ((1, 2), (2, 0), (0, 1))[axis]
    r = np.zeros((*angle.shape, 3, 3))
    r[..., axis, axis], r[..., i, i], r[..., j, j], r[..., i, j], r[..., j, i] = 1.0, c, c, -s, s
    return r


def _transform(r: np.ndarray | None = None, t: np.ndarray | None = None) -> np.ndarray:
    out = np.zeros((*(np.shape(r)[:-2] if r is not None else np.shape(t)[:-1]), 4, 4))
    out[..., :3, :3], out[..., 3, 3] = (np.eye(3) if r is None else r), 1.0
    if t is not None:
        out[..., :3, 3] = t
    return out


def _apply(tf: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ np.swapaxes(tf[..., :3, :3], -1, -2) + tf[..., None, :3, 3]


def _smoothstep(x: np.ndarray) -> np.ndarray:
    return (c := np.clip(x, 0.0, 1.0)) * c * (3.0 - 2.0 * c)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _synergy(mcp: float, pip: float, dip: float, abd: float = 0.0) -> np.ndarray:
    return np.array([mcp, abd, pip, dip]) * _DEG


@dataclass(frozen=True)
class HandShape:
    """Anthropometric parameters of the procedural right hand (meters, radians)."""

    joint_bases: tuple[tuple[float, float, float], ...] = (
        (0.024, 0.020, -0.007),
        (0.074, 0.021, 0.000),
        (0.077, 0.000, 0.001),
        (0.072, -0.018, 0.000),
        (0.065, -0.034, -0.002),
    )
    lengths: tuple[tuple[float, float, float], ...] = (
        (0.044, 0.031, 0.027),
        (0.041, 0.023, 0.021),
        (0.044, 0.026, 0.022),
        (0.042, 0.025, 0.021),
        (0.033, 0.019, 0.019),
    )
    radii: tuple[tuple[float, float, float, float], ...] = (
        (0.0115, 0.0102, 0.0094, 0.0088),
        (0.0095, 0.0085, 0.0078, 0.0072),
        (0.0098, 0.0088, 0.0080, 0.0074),
        (0.0092, 0.0082, 0.0075, 0.0070),
        (0.0082, 0.0074, 0.0068, 0.0064),
    )
    splay: tuple[float, float, float, float] = (0.07, 0.0, -0.07, -0.16)
    thumb_axis: tuple[float, float, float] = (0.80, 0.52, -0.28)
    thumb_pad: tuple[float, float, float] = (0.0, -0.80, -0.60)
    palm_back: float = -0.012
    palm_top: float = 0.011
    palm_bottom: float = -0.016
    palm_front_margin: float = 0.004
    palm_side_margin: float = 0.003

    def scaled(self, rng: np.random.Generator, global_std: float = 0.03, bone_std: float = 0.02) -> HandShape:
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
        x, p = _unit(np.asarray(self.thumb_axis)), np.asarray(self.thumb_pad, dtype=np.float64)
        z = -_unit(p - (p @ x) * x)
        return np.concatenate(
            [np.stack([x, np.cross(z, x), z], axis=-1)[None], _rot(2, np.asarray(self.splay))], axis=0
        )


@dataclass(eq=False)
class SyntheticHand:
    """Linear-blend-skinned procedural hand (all arrays in the hand frame at rest)."""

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

    @cached_property
    def _inv_rest_bones(self) -> np.ndarray:
        return np.linalg.inv(self.bone_transforms(np.zeros((NUM_FINGERS, 4))))

    def bone_transforms(self, theta: np.ndarray) -> np.ndarray:
        """Bone frames ``[..., 16, 4, 4]`` in the hand frame for joints ``theta[..., 5, 4]``."""
        theta, lengths = np.asarray(theta, dtype=np.float64), np.asarray(self.shape.lengths)
        lead = theta.shape[:-2]

        def child(par, ln, ang):  # next phalanx frame: bend by ang about y, then move ln along x
            offset = np.pad(
                np.broadcast_to(ln, (*lead, NUM_FINGERS))[..., None], ((0, 0),) * (len(lead) + 1) + ((0, 2),)
            )
            return par @ _transform(_rot(1, ang), offset)

        b1 = _transform(
            self.rest_rotations @ _rot(2, theta[..., 1]) @ _rot(1, theta[..., 0]),
            np.broadcast_to(np.asarray(self.shape.joint_bases), (*lead, 5, 3)),
        )
        b2 = child(b1, lengths[:, 0], theta[..., 2])
        b3 = child(b2, lengths[:, 1], theta[..., 3])
        out = np.zeros((*lead, NUM_BONES, 4, 4))
        out[..., 0, :, :], out[..., 1:, :, :] = (
            np.eye(4),
            np.stack([b1, b2, b3], axis=-3).reshape(*lead, NUM_BONES - 1, 4, 4),
        )
        return out

    def keypoints_from_bones(self, bones: np.ndarray) -> np.ndarray:
        """21 keypoints ``[..., 21, 3]`` from bone frames ``[..., 16, 4, 4]``."""
        kp, lengths = np.zeros((*bones.shape[:-3], NUM_KEYPOINTS, 3)), np.asarray(self.shape.lengths)
        kp[..., WRIST, :] = bones[..., 0, :3, 3]
        for k, finger in enumerate(FINGERS):
            ids, b3 = FINGER_KEYPOINTS[finger], bones[..., 3 + 3 * k, :, :]
            kp[..., list(ids[:3]), :] = bones[..., 1 + 3 * k : 4 + 3 * k, :3, 3]
            kp[..., ids[3], :] = b3[..., :3, 3] + lengths[k, 2] * b3[..., :3, 0]
        return kp

    def pose(
        self, theta: np.ndarray, wrist: np.ndarray | None = None, vertex_ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Skinned vertices ``[..., V', 3]`` and keypoints ``[..., 21, 3]``."""
        bones = self.bone_transforms(theta)
        w = self.skin_weights if vertex_ids is None else self.skin_weights[vertex_ids]
        r = self.rest_vertices if vertex_ids is None else self.rest_vertices[vertex_ids]
        blend = np.einsum("vb,...bij->...vij", w, (bones @ self._inv_rest_bones)[..., :3, :])
        verts, kp = np.einsum("...vij,vj->...vi", blend[..., :3], r) + blend[..., 3], self.keypoints_from_bones(bones)
        return (_apply(wrist, verts), _apply(wrist, kp)) if wrist is not None else (verts, kp)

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
    lengths, radii, s = np.asarray(shape.lengths[k]), np.asarray(shape.radii[k]), np.asarray(s, dtype=np.float64)
    r_tip, dip, s_end = radii[3], lengths[0] + lengths[1], lengths.sum() - radii[3]
    s_body = np.minimum(s, s_end)
    r, u = np.interp(s_body, [0.0, lengths[0], dip, s_end], radii), (s_body - dip) / lengths[2]
    bump = np.where(
        np.abs(u - _PULP_CENTER) < _PULP_HALF_WIDTH,
        0.5 * (1.0 + np.cos(np.pi * (u - _PULP_CENTER) / _PULP_HALF_WIDTH)),
        0.0,
    )
    r_y = np.sqrt(np.clip(1.0 - (np.maximum(s - s_end, 0.0) / r_tip) ** 2, 0.0, 1.0)) * r
    return r_y, _PALMAR_SCALE * (1.0 + _PULP_BULGE * bump) * r_y, _DORSAL_SCALE * r_y


def _finger_tube(shape: HandShape, k: int, rest_rot: np.ndarray) -> dict[str, np.ndarray]:
    base, lengths, radii = np.asarray(shape.joint_bases[k]), np.asarray(shape.lengths[k]), np.asarray(shape.radii[k])
    x_ax, y_ax, z_ax = rest_rot[:, 0], rest_rot[:, 1], rest_rot[:, 2]
    joints_s, r_tip, s_end = np.array([0.0, lengths[0], lengths[0] + lengths[1]]), radii[3], lengths.sum() - radii[3]
    ends = np.array([lengths[0], lengths[0] + lengths[1], s_end])
    s_all = np.concatenate(
        [
            [-_BASE_RING_DEPTH * radii[0]],
            *[np.linspace(joints_s[b], ends[b], n, endpoint=(b == 2)) for b, n in enumerate(_RINGS_PER_BONE)],
            s_end + r_tip * np.sin(0.5 * np.pi * np.arange(1, _CAP_RINGS + 1) / (_CAP_RINGS + 1)),
        ]
    )
    r_y, r_pal, r_dor = _tube_profile(shape, k, s_all)
    phi = 2.0 * np.pi * np.arange(_RING_POINTS) / _RING_POINTS
    ys, zs = (
        r_y[:, None] * np.cos(phi)[None],
        np.where(np.sin(phi)[None] < 0, r_pal[:, None], r_dor[:, None]) * np.sin(phi)[None],
    )
    nr, centers, tip = len(s_all), base + s_all[:, None] * x_ax, base + lengths.sum() * x_ax
    verts = np.concatenate([(centers[:, None] + ys[..., None] * y_ax + zs[..., None] * z_ax).reshape(-1, 3), tip[None]])
    axis_pts, s_vert = (
        np.concatenate([np.repeat(centers, _RING_POINTS, axis=0), (tip - r_tip * x_ax)[None]]),
        np.concatenate([np.repeat(s_all, _RING_POINTS), [lengths.sum()]]),
    )
    m, i = np.arange(_RING_POINTS), np.arange(nr - 1)[:, None]
    a, b = i * _RING_POINTS + m, i * _RING_POINTS + (m + 1) % _RING_POINTS
    c, d = b + _RING_POINTS, a + _RING_POINTS
    faces = np.concatenate(
        [
            np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)], axis=1).reshape(-1, 3),
            np.stack(
                [
                    (nr - 1) * _RING_POINTS + m,
                    (nr - 1) * _RING_POINTS + (m + 1) % _RING_POINTS,
                    np.full_like(m, nr * _RING_POINTS),
                ],
                -1,
            ),
        ]
    )
    weights, near = np.zeros((len(s_vert), NUM_BONES)), np.argmin(np.abs(s_vert[:, None] - joints_s[None]), axis=1)
    h = _BLEND_HALF_WIDTH * radii[near]
    cw, rows = _smoothstep((s_vert - joints_s[near] + h) / (2.0 * h)), np.arange(len(s_vert))
    np.add.at(weights, (rows, np.where(near == 0, 0, 3 * k + near)), 1.0 - cw)
    np.add.at(weights, (rows, 1 + 3 * k + near), cw)
    radial = (verts - axis_pts) @ np.stack([y_ax, z_ax], -1)
    palmar = -radial[:, 1] > PALMAR_FACE_COS * np.linalg.norm(radial, axis=1)
    palmar[-1] = False
    return {"vertices": verts, "faces": faces, "weights": weights, "axis_points": axis_pts, "palmar": palmar}


def _inside_tube(shape: HandShape, k: int, rest_rot: np.ndarray, points: np.ndarray) -> np.ndarray:
    q = (points - np.asarray(shape.joint_bases[k])) @ rest_rot
    r_y, r_pal, r_dor = _tube_profile(shape, k, q[:, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = (q[:, 1] / r_y) ** 2 + (q[:, 2] / np.where(q[:, 2] < 0.0, r_pal, r_dor)) ** 2
    return (
        (q[:, 0] > -_BASE_RING_DEPTH * shape.radii[k][0])
        & (q[:, 0] < float(np.sum(shape.lengths[k])))
        & (rho < 1.0 - _INSIDE_TOL)
    )


def _palm_span(shape: HandShape) -> tuple[float, float]:
    bases, radii = np.asarray(shape.joint_bases)[1:], np.asarray(shape.radii)[1:, 0]
    return float(bases[3, 1] - radii[3] - shape.palm_side_margin), float(
        bases[0, 1] + radii[0] + shape.palm_side_margin
    )


def _palm_front(shape: HandShape, y: np.ndarray) -> np.ndarray:
    bases = np.asarray(shape.joint_bases)[1:]
    order = np.argsort(bases[:, 1])
    return np.interp(y, bases[order, 1], bases[order, 0]) + shape.palm_front_margin


def _palm_block(shape: HandShape) -> dict[str, np.ndarray]:
    sphere = trimesh.creation.icosphere(subdivisions=_PALM_SUBDIVISIONS)
    u = np.asarray(sphere.vertices)
    u = u / np.sum(np.abs(u) ** _PALM_POWER, axis=1, keepdims=True) ** (1.0 / _PALM_POWER)
    y_lo, y_hi = _palm_span(shape)
    y = 0.5 * (y_hi + y_lo) + 0.5 * (y_hi - y_lo) * u[:, 1]
    z = 0.5 * (shape.palm_top + shape.palm_bottom) + 0.5 * (shape.palm_top - shape.palm_bottom) * u[:, 2]
    xf = _palm_front(shape, y)
    return {
        "vertices": np.stack([shape.palm_back + 0.5 * (u[:, 0] + 1.0) * (xf - shape.palm_back), y, z], axis=1),
        "faces": np.asarray(sphere.faces),
        "center": 0.5 * np.array([shape.palm_back + xf.max(), y_hi + y_lo, shape.palm_top + shape.palm_bottom]),
    }


def _inside_palm(shape: HandShape, points: np.ndarray) -> np.ndarray:
    y_lo, y_hi = _palm_span(shape)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    u = np.stack(
        [
            2.0 * (x - shape.palm_back) / (_palm_front(shape, y) - shape.palm_back) - 1.0,
            (2.0 * y - (y_hi + y_lo)) / (y_hi - y_lo),
            (2.0 * z - (shape.palm_top + shape.palm_bottom)) / (shape.palm_top - shape.palm_bottom),
        ],
        axis=1,
    )
    return np.sum(np.abs(u) ** _PALM_POWER, axis=1) < 1.0 - _INSIDE_TOL


def build_hand(shape: HandShape | None = None) -> SyntheticHand:
    """Build the rest-pose skinned hand mesh with region labels and pad apices."""
    shape = shape or HandShape()
    rest_rot, palm = shape.rest_rotations(), _palm_block(shape)
    w_palm = np.zeros((len(palm["vertices"]), NUM_BONES))
    w_palm[:, 0] = 1.0
    palm.update(
        weights=w_palm,
        axis_points=np.broadcast_to(palm["center"], (len(palm["vertices"]), 3)),
        palmar=compute_vertex_normals(palm["vertices"], palm["faces"])[:, 2] < -PALMAR_FACE_COS,
    )
    parts = [palm] + [_finger_tube(shape, k, rest_rot[k]) for k in range(NUM_FINGERS)]
    sizes = np.array([len(p["vertices"]) for p in parts])
    verts = np.concatenate([p["vertices"] for p in parts])
    faces = np.concatenate(
        [p["faces"] + o for p, o in zip(parts, np.r_[0, np.cumsum(sizes)[:-1]], strict=True)]
    ).astype(np.int64)
    part = np.repeat(np.arange(-1, NUM_FINGERS), sizes)
    hidden = ((part != -1) & _inside_palm(shape, verts)) | np.logical_or.reduce(
        [(part != k) & _inside_tube(shape, k, rest_rot[k], verts) for k in range(NUM_FINGERS)]
    )
    faces = faces[~hidden[faces].any(axis=1)]
    keep = np.zeros(len(verts), dtype=bool)
    keep[faces.reshape(-1)] = True
    faces, verts = (np.cumsum(keep) - 1)[faces], verts[keep]
    skin, palmar = (
        np.concatenate([p["weights"] for p in parts])[keep],
        np.concatenate([p["palmar"] for p in parts])[keep],
    )
    hand = SyntheticHand(
        shape,
        rest_rot,
        verts,
        faces,
        skin,
        np.zeros(len(verts), dtype=np.int64),
        palmar,
        part[keep],
        np.concatenate([p["axis_points"] for p in parts])[keep],
    )
    _, kp_rest = hand.pose(np.zeros((NUM_FINGERS, 4)))
    dom = np.argmax(skin, axis=1)
    region = np.where(dom > 0, dom - 1, 0)
    region[dom == 0] = label_palm_points(verts[dom == 0], kp_rest)
    hand.vertex_region = region
    hand.tip_apex_vertex = find_tip_apex_vertices(
        verts,
        kp_rest,
        region,
        palmar_directions_from_mesh(kp_rest, compute_vertex_normals(verts, faces), region, palmar),
        palmar,
    )
    return hand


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
        if self.kind not in ("cylinder", "box"):
            raise ValueError(f"unknown object kind {self.kind!r}")
        q = (
            np.stack([np.linalg.norm(p[..., :2], axis=-1) - self.size[0], np.abs(p[..., 2]) - 0.5 * self.size[1]], -1)
            if self.kind == "cylinder"
            else (np.abs(p) - 0.5 * np.asarray(self.size))
        )
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)

    def mesh(self) -> trimesh.Trimesh:
        """Watertight triangle mesh in the object frame."""
        return (
            trimesh.creation.icosphere(subdivisions=4, radius=self.size[0])
            if self.kind == "sphere"
            else (
                trimesh.creation.cylinder(radius=self.size[0], height=self.size[1], sections=64)
                if self.kind == "cylinder"
                else trimesh.creation.box(extents=self.size)
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "size": [float(s) for s in self.size]}


@dataclass(eq=False)
class GraspPlan:
    """A grasp expressed in the hand frame, before closing the fingers."""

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


def _bisect_zero(gap_fn: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, n: int) -> float:
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gap_fn(np.array([mid]))[0] > 0.0 else (lo, mid)
    return 0.5 * (lo + hi)


def _search_closure(
    hand: SyntheticHand,
    plan: GraspPlan,
    theta_of: Callable[[np.ndarray], np.ndarray],
    vertex_ids: np.ndarray,
    squeeze: float,
    n_grid: int = 41,
    n_bisect: int = 30,
) -> float | None:
    inv = np.linalg.inv(plan.object_in_hand)
    gap = lambda s: plan.obj.sdf(_apply(inv, hand.pose(theta_of(s), vertex_ids=vertex_ids)[0])).min(axis=1) + squeeze  # noqa: E731
    grid = np.linspace(0.0, 1.0, n_grid)
    hit = np.nonzero(gap(grid) <= 0.0)[0]
    return (
        None if hit.size == 0 else (0.0 if hit[0] == 0 else _bisect_zero(gap, grid[hit[0] - 1], grid[hit[0]], n_bisect))
    )


def _close_finger(hand: SyntheticHand, plan: GraspPlan, k: int, squeeze: float) -> tuple[np.ndarray, bool]:
    finger = (hand.vertex_finger == k) & ~np.isin(hand.vertex_region, [REGION_INDEX[r] for r in plan.seat_regions])
    delta, frac = plan.closed_theta[k] - plan.open_theta[k], np.zeros(4)

    def theta_of(cols: tuple[int, ...]) -> Callable[[np.ndarray], np.ndarray]:
        def fn(s: np.ndarray) -> np.ndarray:
            theta, f = np.repeat(plan.open_theta[None], len(s), axis=0), np.repeat(frac[None], len(s), axis=0)
            f[:, list(cols)] = np.asarray(s)[:, None]
            theta[:, k] = plan.open_theta[k] + f * delta
            return theta

        return fn

    if FINGERS[k] not in plan.sequential:
        s = _search_closure(hand, plan, theta_of((0, 1, 2, 3)), np.nonzero(finger)[0], squeeze)
        frac[:] = 1.0 if s is None else s
        return frac, s is not None
    reached = False
    for cols, seg0 in _SEQUENTIAL_STAGES:
        s = _search_closure(
            hand,
            plan,
            theta_of(cols),
            np.nonzero(finger & np.isin(hand.vertex_region, [3 * k + seg for seg in range(seg0, 3)]))[0],
            squeeze,
        )
        frac[list(cols)] = 1.0 if s is None else s
        reached |= s is not None
    return frac, reached


def _seat_object(hand: SyntheticHand, plan: GraspPlan, n_bisect: int = 40) -> None:
    if plan.palm_target is None:
        return
    palm, _ = hand.pose(
        plan.open_theta,
        vertex_ids=np.nonzero(np.isin(hand.vertex_region, [REGION_INDEX[r] for r in plan.seat_regions]))[0],
    )
    inv = np.linalg.inv(plan.object_in_hand)

    def gap(lam):  # palm-object gap minus the target, with the object moved lam along the approach
        return (
            plan.obj.sdf(_apply(inv, palm[None] + np.asarray(lam)[:, None, None] * plan.approach)).min(axis=1)
            - plan.palm_target
        )

    grid = np.linspace(-0.05, 0.15, 201)
    g = gap(grid)
    if (cross := np.nonzero((g[:-1] > 0.0) & (g[1:] <= 0.0))[0]).size == 0:
        raise ValueError("cannot seat the object against the palm along the approach")
    plan.object_in_hand = plan.object_in_hand.copy()
    plan.object_in_hand[:3, 3] -= _bisect_zero(gap, grid[cross[0]], grid[cross[0] + 1], n_bisect) * plan.approach


def _plan_power_cylinder(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    r, h, tilt = 0.025 * (1.0 + jitter * rng.uniform(-1.0, 1.0)), 0.16, 20.0 * _DEG
    z_o, x_o = np.array([np.sin(tilt), np.cos(tilt), 0.0]), np.array([np.cos(tilt), -np.sin(tilt), 0.0])
    return GraspPlan(
        AnalyticObject("cylinder", (r, h)),
        _transform(
            np.stack([x_o, np.cross(z_o, x_o), z_o], axis=-1),
            np.array([0.055, 0.0, hand.shape.palm_bottom - r - 0.010]),
        ),
        _transform(None, np.array([0.0, 0.0, 0.5 * h])),
        np.array([0.0, 0.0, -1.0]),
        np.stack([_synergy(-40, 0, 0, abd=-10), *[_synergy(0, 0, 0)] * 4]),
        np.stack([_synergy(30, 60, 60, abd=40), *[_synergy(85, 100, 70)] * 4]),
        [None] * 5,
        sequential=FINGERS[1:],
        palm_target=-0.001,
        seat_regions=PALM_REGIONS + ("thumb_proximal",),
        expected_regions=POWER_EXPECTED_REGIONS,
    )


def _plan_tripod_sphere(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    r = 0.024 * (1.0 + jitter * rng.uniform(-1.0, 1.0))
    open_t = np.stack(
        [
            _synergy(-25, 0, 0),
            _synergy(10, 5, 5),
            _synergy(10, 5, 5),
            _synergy(20, 30, 20, abd=-15),
            _synergy(25, 35, 25, abd=-20),
        ]
    )
    closed_t = np.stack(
        [
            _synergy(40, 45, 30),
            _synergy(75, 70, 40),
            _synergy(75, 70, 40),
            _synergy(25, 25, 15, abd=-15),
            _synergy(30, 25, 15, abd=-20),
        ]
    )
    verts, _ = hand.pose(open_t + 0.55 * (closed_t - open_t))
    nrm, apex = compute_vertex_normals(verts, hand.faces), hand.tip_apex_vertex[:3]
    return GraspPlan(
        AnalyticObject("sphere", (r,)),
        _transform(None, np.mean(verts[apex] + r * nrm[apex], axis=0)),
        _transform(None, np.array([0.0, 0.0, 0.12])),
        np.array([0.0, 0.0, -1.0]),
        open_t,
        closed_t,
        [None, None, None, 1.0, 1.0],
        expected_regions=("thumb_distal", "index_distal", "middle_distal"),
        forbidden_fingers=("ring", "pinky"),
    )


def _plan_lateral_pinch_box(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    s = 1.0 + jitter * rng.uniform(-1.0, 1.0)
    ext = (LATERAL_BOX_LENGTH * s, 0.050 * s, 0.004)
    open_t = np.stack(
        [_synergy(-30, 0, 0), _synergy(55, 85, 45), _synergy(65, 90, 50), _synergy(70, 90, 50), _synergy(75, 90, 50)]
    )
    closed_t = np.r_[[_synergy(30, 20, 40)], open_t[1:]]
    b_mid, (verts, _) = hand.bone_transforms(open_t)[5], hand.pose(open_t)
    local, l_mid = (
        _apply(np.linalg.inv(b_mid), verts[hand.vertex_region == REGION_INDEX["index_middle"]]),
        hand.shape.lengths[1][1],
    )
    near_mid, squeeze = local[np.abs(local[:, 0] - 0.5 * l_mid) < 0.25 * l_mid], rng.uniform(0.001, 0.002)
    c_loc = np.array(
        [
            LATERAL_BOX_CENTER * l_mid,
            near_mid[np.argmax(near_mid[:, 1]), 1] + 0.5 * ext[2] - squeeze,
            0.5 * ext[1] - hand.shape.radii[1][1],
        ]
    )
    return GraspPlan(
        AnalyticObject("box", ext),
        _transform(
            b_mid[:3, :3] @ np.stack([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]], axis=-1), _apply(b_mid, c_loc[None])[0]
        ),
        _transform(None, np.array([0.0, 0.0, 0.10])),
        b_mid[:3, 1].copy(),
        open_t,
        closed_t,
        [None, 0.0, 0.0, 0.0, 0.0],
        placed_squeeze={1: squeeze},
        expected_regions=("thumb_distal", "index_middle"),
        forbidden_fingers=("ring", "pinky"),
    )


def _plan_palm_press_box(hand: SyntheticHand, rng: np.random.Generator, jitter: float) -> GraspPlan:
    s = 1.0 + jitter * rng.uniform(-1.0, 1.0)
    ext = (0.20 * s, 0.13 * s, 0.05)
    return GraspPlan(
        AnalyticObject("box", ext),
        _transform(None, np.array([0.075, -0.005, hand.shape.palm_bottom - 0.5 * ext[2] - 0.010])),
        _transform(None, np.array([0.0, 0.0, 0.5 * ext[2]])),
        np.array([0.0, 0.0, -1.0]),
        np.stack([_synergy(-25, 0, 0), *[_synergy(-5, 0, 0)] * 4]),
        np.stack([_synergy(-25, 0, 0), *[_synergy(45, 10, 5)] * 4]),
        [0.0, None, None, None, None],
        palm_target=-0.0015,
        seat_regions=PALM_REGIONS + ("thumb_proximal",),
        expected_regions=("palm", "index_distal", "middle_distal", "ring_distal", "pinky_distal"),
    )


PRESETS: dict[str, Callable[[SyntheticHand, np.random.Generator, float], GraspPlan]] = {
    "power_cylinder": _plan_power_cylinder,
    "tripod_sphere": _plan_tripod_sphere,
    "lateral_pinch_box": _plan_lateral_pinch_box,
    "palm_press_box": _plan_palm_press_box,
}


def contact_weights(signed_distance: np.ndarray, mode: ContactMode = "binary") -> np.ndarray:
    """Per-vertex contact weights from hand-to-object signed distances ``[T, V]``."""
    d = np.asarray(signed_distance, dtype=np.float64)
    if mode not in ("binary", "pressure"):
        raise ValueError(f"unknown contact mode {mode!r}")
    return (
        (d <= BINARY_CONTACT_THRESHOLD).astype(np.float64)
        if mode == "binary"
        else np.maximum(0.0, (PRESSURE_SHELL - d) / PRESSURE_SHELL)
    )


@dataclass(eq=False)
class SyntheticEpisode:
    """A scripted grasp episode."""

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
        return np.stack(
            [
                (self.weights[:, ids] > threshold).any(axis=1)
                if (ids := (self.hand.vertex_region == r)).any()
                else np.zeros(len(self.weights), dtype=bool)
                for r in range(len(REGIONS))
            ],
            axis=1,
        )

    def object_mesh_world(self, t: int) -> trimesh.Trimesh:
        """Object mesh at frame ``t`` in the world frame."""
        mesh = self.object_mesh.copy()
        mesh.apply_transform(self.object_poses[t])
        return mesh

    def save(self, path: str | Path) -> None:
        """Save to a compressed ``.npz`` (hand arrays prefixed with ``hand_``)."""
        opt = {k: v for k in ("signed_distance", "joint_angles", "wrist_poses") if (v := getattr(self, k)) is not None}
        np.savez_compressed(
            path,
            **self.hand.to_npz_dict(prefix="hand_"),
            weights=self.weights,
            object_poses=self.object_poses,
            object_vertices=np.asarray(self.object_mesh.vertices),
            object_faces=np.asarray(self.object_mesh.faces),
            meta=np.asarray(json.dumps(self.meta)),
            **opt,
        )

    @classmethod
    def load(cls, path: str | Path) -> SyntheticEpisode:
        """Load an episode written by :meth:`save`."""
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            oi = meta.get("object")
            return cls(
                HumanHandSequence.from_npz_dict(data, prefix="hand_"),
                data["weights"],
                trimesh.Trimesh(data["object_vertices"], data["object_faces"], process=False),
                data["object_poses"],
                meta,
                obj=AnalyticObject(oi["kind"], tuple(oi["size"])) if oi else None,
                **{k: data[k] for k in ("signed_distance", "joint_angles", "wrist_poses") if k in data},
            )


def _motion_profile(phase: np.ndarray, tau: np.ndarray, pregrasp: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lam, sigma, lift = (np.zeros(len(phase)) for _ in range(3))
    for name, lam_fn, sigma_fn, lift_fn in (
        ("approach", lambda x: pregrasp + APPROACH_DISTANCE * (1.0 - _smoothstep(x)), 0.0, 0.0),
        ("close", lambda x: pregrasp * (1.0 - _smoothstep(x / 0.6)), _smoothstep, 0.0),
        ("hold", 0.0, 1.0, 0.0),
        ("lift", 0.0, 1.0, lambda x: LIFT_HEIGHT * _smoothstep(x)),
        ("hold_lifted", 0.0, 1.0, LIFT_HEIGHT),
        ("lower", 0.0, 1.0, lambda x: LIFT_HEIGHT * (1.0 - _smoothstep(x))),
        ("release", lambda x: pregrasp * _smoothstep((x - 0.4) / 0.6), lambda x: 1.0 - _smoothstep(x), 0.0),
        ("retreat", lambda x: pregrasp + APPROACH_DISTANCE * _smoothstep(x), 0.0, 0.0),
    ):
        m = phase == name
        for out, fn in ((lam, lam_fn), (sigma, sigma_fn), (lift, lift_fn)):
            out[m] = fn(tau[m]) if callable(fn) else fn
    return lam, sigma, lift


def make_episode(
    preset: str, seed: int = 0, contact_mode: ContactMode = "binary", variation: float = 1.0
) -> SyntheticEpisode:
    """Generate a scripted grasp episode (30 fps, 90 frames, world frame z up)."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}")
    rng = np.random.default_rng(seed)
    shape = HandShape().scaled(rng, global_std=0.03 * variation, bone_std=0.02 * variation)
    hand = build_hand(shape)
    plan = PRESETS[preset](hand, rng, OBJECT_SIZE_JITTER * variation)
    plan.object_in_world = _transform(_rot(2, rng.uniform(-np.pi, np.pi))) @ plan.object_in_world
    _seat_object(hand, plan)
    draws, closure, squeeze, reached = (
        rng.uniform(0.001, 0.002, NUM_FINGERS),
        np.ones((NUM_FINGERS, 4)),
        [None] * NUM_FINGERS,
        [],
    )
    for k, fixed in enumerate(plan.closure):
        if fixed is not None:
            closure[k] = fixed
        else:
            closure[k], hit = _close_finger(hand, plan, k, float(draws[k]))
            if hit:
                reached.append(FINGERS[k])
                squeeze[k] = float(draws[k])
    for k, depth in plan.placed_squeeze.items():
        squeeze[k] = float(depth)
    open_verts, _ = hand.pose(plan.open_theta)
    offsets = np.arange(0.0, 0.2, 0.0025)
    if (
        ok := np.nonzero(
            plan.obj.sdf(
                _apply(np.linalg.inv(plan.object_in_hand), open_verts[None] - offsets[:, None, None] * plan.approach)
            ).min(axis=1)
            >= PREGRASP_CLEARANCE
        )[0]
    ).size == 0:
        raise ValueError("the open hand cannot clear the object along the approach")
    grasp_theta, pregrasp = plan.open_theta + closure * (plan.closed_theta - plan.open_theta), float(offsets[ok[0]])
    phase, tau = (
        np.concatenate([[name] * n for name, n in PHASES]),
        np.concatenate([np.arange(1, n + 1) / n for _, n in PHASES]),
    )
    lam, sigma, lift = _motion_profile(phase, tau, pregrasp)
    theta = plan.open_theta + sigma[:, None, None] * (grasp_theta - plan.open_theta)
    up = _transform(None, lift[:, None] * np.array([0.0, 0.0, 1.0]))
    wrist, object_poses = (
        up
        @ (plan.object_in_world @ np.linalg.inv(plan.object_in_hand))
        @ _transform(None, -lam[:, None] * plan.approach),
        up @ plan.object_in_world,
    )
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
