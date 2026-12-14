"""Robot geometry of the parkour task: contact surfaces, terrain-collision envelopes, hull planes and keypoints.

Everything is measured on the robot's visual meshes (the MuJoCo evaluation model with its visual geoms,
:func:`~emr.eval.robot_model.compile_eval_model`; body frames equal the frax link frames) and
stored in link frames. :func:`build_parkour_robot_geometry` returns a :class:`ParkourRobotGeometry`:

* per foot, a :class:`RobotFootSpec`: the sole is the face of the foot's convex hull that faces down at the zero
  pose (a supporting plane: every point of the foot is on its inner side, so sole points planted on a surface never
  ask the rest of the foot to enter it). It gives the sole normal, centre, length, width, the ankle height above
  it, the four corners, the outline, and the sole points (corners plus an interior grid);
* per hand, a :class:`RobotHandSpec`: the same construction on the palm side of the hand link (the palm faces the
  body's mid-plane at the zero pose; G1's rubber hand rests on the heel of the palm and the fingertips, RP1's hand
  on the inner face of its hand mount). The palm points are on the hand's surface, not at the wrist;
* per link, a :class:`LinkGeometry`: envelope points (vertices of the convex hull of all visual geoms of the link,
  reduced so that every mesh vertex stays within ``envelope_tol`` of their hull, plus hull-surface samples so that
  no place of the surface is farther than a gap from a point) and :class:`LinkHullPlanes` (at most 32 half-spaces
  that contain the hull, and a bounding sphere), for rows that keep terrain edges out of the link;
* the capsules of the capsule self-collision file (shins, thighs, forearms, upper arms, ...);
* the 21 body vertices of the interaction mesh as ``(joint index, local offset)`` pairs.

:func:`audit_mesh_coverage` re-reads the meshes and measures, per link, how far any visual-mesh vertex lies outside
the hull of the envelope points (the fault of the first solver: RP1's foot points missed 47.8 mm of the upper foot).

The build needs MuJoCo (the optional ``eval`` extra); its result is cached on disk
(:mod:`emr.array_cache`), so later start-ups read arrays only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emr.array_cache import array_key, cached_arrays
from emr.robots.humanoid import HumanoidModel, resolve_sphere_source
from emr.tasks.parkour.interaction_mesh import BODY_VERTEX_NAMES

MAX_HULL_PLANES = 32
SIDES: tuple[str, str] = ("left", "right")
FOOT_ANCHORS: tuple[str, ...] = ("heel_l", "heel_r", "toe_l", "toe_r", "center")
HAND_ANCHORS: tuple[str, ...] = ("palm_heel_l", "palm_heel_r", "palm_front_l", "palm_front_r", "palm_center")
# trunk proportions of the PARC humanoid (rest pose): the torso joint and the head centre along the trunk, as
# fractions of the hip line -> shoulder line distance (the torso joint from the hip line, the head centre from the
# shoulder line)
PARC_TORSO_FRACTION = 0.236151 / (0.236151 + 0.24350)
PARC_HEAD_FRACTION = (0.223894 + 0.175 - 0.24350) / (0.236151 + 0.24350)
_PAD_OFFSET = 1.0e3


# --------------------------------------------------------------------------------------------- small geometry
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _hull(points: np.ndarray) -> Any:
    from scipy.spatial import ConvexHull, QhullError

    try:
        return ConvexHull(points)
    except QhullError:
        return ConvexHull(points, qhull_options="QJ")


def closest_on_triangles(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Distance ``[P]`` from points ``p [P, 3]`` to the nearest of the triangles ``tri [F, 3, 3]``."""
    out = np.full(len(p), np.inf)
    a, b, c = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    ab, ac = b - a, c - a
    for s in range(0, len(p), max(1, 200_000 // max(len(tri), 1))):
        q = p[s : s + max(1, 200_000 // max(len(tri), 1)), None]
        ap = q - a
        d1, d2 = np.sum(ab * ap, -1), np.sum(ac * ap, -1)
        bp = q - b
        d3, d4 = np.sum(ab * bp, -1), np.sum(ac * bp, -1)
        cp = q - c
        d5, d6 = np.sum(ab * cp, -1), np.sum(ac * cp, -1)
        vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
        den = va + vb + vc
        den = np.where(np.abs(den) > 1e-30, den, 1.0)
        v, w = vb / den, vc / den

        def safe(n: np.ndarray, d: np.ndarray) -> np.ndarray:
            return np.clip(n / np.where(np.abs(d) > 1e-30, d, 1.0), 0.0, 1.0)

        # the regions of Ericson's closest-point test, later conditions overriding the face interior
        t_ab, t_ac, t_bc = safe(d1, d1 - d3), safe(d2, d2 - d6), safe(d4 - d3, (d4 - d3) + (d5 - d6))
        bary = np.stack([v, w], -1)
        bary = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], np.stack([1 - t_bc, t_bc], -1), bary)
        bary = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], np.stack([0 * t_ac, t_ac], -1), bary)
        bary = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], np.stack([t_ab, 0 * t_ab], -1), bary)
        bary = np.where(((d6 >= 0) & (d5 <= d6))[..., None], np.array([0.0, 1.0]), bary)
        bary = np.where(((d3 >= 0) & (d4 <= d3))[..., None], np.array([1.0, 0.0]), bary)
        bary = np.where(((d1 <= 0) & (d2 <= 0))[..., None], np.array([0.0, 0.0]), bary)
        close = a + bary[..., :1] * ab + bary[..., 1:] * ac
        out[s : s + len(q)] = np.linalg.norm(q - close, axis=-1).min(axis=1)
    return out


def hull_outside_distance(x: np.ndarray, hull_points: np.ndarray) -> np.ndarray:
    """``[P]`` distance by which each point of ``x [P, 3]`` lies outside the convex hull of ``hull_points`` (exact;
    0 inside and on the surface)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    h = _hull(np.asarray(hull_points, dtype=np.float64))
    out = np.zeros(len(x))
    n, c = h.equations[:, :3], h.equations[:, 3]
    val = np.full(len(x), -np.inf)
    for s in range(0, len(x), 65536):
        val[s : s + 65536] = (x[s : s + 65536] @ n.T + c).max(axis=1)
    if (outside := val > 1e-9).any():
        out[outside] = closest_on_triangles(x[outside], h.points[h.simplices])
    return out


def _surface_samples(points: np.ndarray, simplices: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Samples of a triangle surface no farther apart than about ``spacing`` (a barycentric grid per triangle) and the
    triangle each one is on."""
    pts, face = [], []
    for f, tri in enumerate(points[simplices]):
        edge = max(np.linalg.norm(tri[1] - tri[0]), np.linalg.norm(tri[2] - tri[1]), np.linalg.norm(tri[0] - tri[2]))
        k = max(1, int(np.ceil(edge / spacing)))
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        u, v = i[keep] / k, j[keep] / k
        pts.append(tri[0] + u[:, None] * (tri[1] - tri[0]) + v[:, None] * (tri[2] - tri[0]))
        face.append(np.full(len(u), f))
    return np.concatenate(pts), np.concatenate(face)


def reduce_envelope(vertices: np.ndarray, tol: float, gap: float) -> np.ndarray:
    """Envelope points of a link from all its mesh vertices ``[V, 3]``.

    First the fewest vertices of the convex hull whose own hull leaves every mesh vertex within ``tol`` (greedy: the
    vertex farthest outside is added until none is), then samples of the hull surface until no place of it is
    farther than ``gap`` from a point (a terrain edge cannot pass between points wider apart than its own depth)."""
    full = _hull(vertices)
    hv = full.points[full.vertices]
    seed = {int(np.argmax(hv @ d)) for d in np.concatenate([np.eye(3), -np.eye(3)])}
    idx = sorted(seed)
    while len(idx) < min(12, len(hv)):  # a spread start
        d = np.linalg.norm(hv[:, None] - hv[idx][None], axis=-1).min(axis=1)
        idx.append(int(np.argmax(d)))
    for _ in range(len(hv)):
        if len(idx) >= len(hv):
            break
        h = _hull(hv[idx])
        val = (hv @ h.equations[:, :3].T + h.equations[:, 3]).max(axis=1)
        if val.max() <= 0.5 * tol:
            exact = np.zeros(len(hv))
            if (out := val > 1e-9).any():
                exact[out] = closest_on_triangles(hv[out], h.points[h.simplices])
            if exact.max() <= tol:
                break
            val = exact
        chosen: list[int] = []
        for k in np.argsort(-val)[:64]:  # the worst vertices, a few at a time, apart from each other
            if val[k] <= 0.25 * tol or len(chosen) >= 8:
                break
            if all(np.linalg.norm(hv[k] - hv[c]) > 0.01 for c in chosen):
                chosen.append(int(k))
        idx = sorted(set(idx) | set(chosen))
    h = _hull(hv[idx])
    env = h.points[h.vertices]
    if gap > 0:
        samples, _ = _surface_samples(full.points, full.simplices, 0.5 * gap)
        d = np.linalg.norm(samples[:, None] - env[None], axis=-1).min(axis=1)
        extra = []
        while d.max() > gap:
            k = int(np.argmax(d))
            extra.append(samples[k])
            d = np.minimum(d, np.linalg.norm(samples - samples[k], axis=-1))
        if extra:
            env = np.concatenate([env, np.asarray(extra)])
    return env


def reduce_hull_planes(vertices: np.ndarray, max_planes: int = MAX_HULL_PLANES) -> tuple[np.ndarray, np.ndarray, float]:
    """At most ``max_planes`` half-spaces ``normals [M, 3]``, ``offsets [M]`` (``n . x <= d`` inside) that contain the
    convex hull of ``vertices``, and their slack: the largest depth at which a point of the hull's surface appears
    inside them (0 when every facet is kept).

    Every plane is a facet of the hull, so the polytope can only be larger than the hull. Facets are added greedily:
    the facet under the surface point that is currently deepest inside the planes chosen so far."""
    h = _hull(vertices)
    eq, inv = np.unique(np.round(h.equations, 9), axis=0, return_inverse=True)
    n, d = eq[:, :3], -eq[:, 3]
    if len(n) <= max_planes:
        return n, d, 0.0
    extent = float(np.linalg.norm(np.ptp(h.points[h.vertices], axis=0)))
    samples, _ = _surface_samples(h.points, h.simplices, max(extent / 40.0, 0.004))
    samples = np.concatenate([samples, h.points[h.vertices]])
    tri = h.points[h.simplices]
    area = np.zeros(len(n))
    np.add.at(
        area, np.ravel(inv), 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    )
    chosen = [int(np.argmax(area))]
    cur = samples @ n[chosen[0]] - d[chosen[0]]  # value of every sample under the chosen planes (<= 0)
    while len(chosen) < max_planes:
        k = int(np.argmin(cur))  # the sample deepest inside the current planes
        if cur[k] > -1e-5:
            break
        cand = n @ samples[k] - d + 1e-9 * area / max(area.max(), 1e-12)  # the sample's own facet(s), largest first
        cand[chosen] = -np.inf
        f = int(np.argmax(cand))
        chosen.append(f)
        cur = np.maximum(cur, samples @ n[f] - d[f])
    return n[chosen], d[chosen], float(max(0.0, -cur.min()))


# --------------------------------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class LinkHullPlanes:
    """Half-spaces that contain a link's convex hull, in the link frame: a point ``x`` is inside when
    ``normals @ x <= offsets`` for every plane.

    ``slack`` is how far the planes over-estimate the hull (m): a point on the hull's surface is at most that deep
    inside them. ``center`` / ``radius``: a sphere that contains the hull (a cheap rejection test)."""

    link: str
    joint: int
    normals: np.ndarray
    offsets: np.ndarray
    center: np.ndarray
    radius: float
    slack: float = 0.0

    def signed_distance(self, x: np.ndarray) -> np.ndarray:
        """``max_i (n_i . x - d_i)`` for points ``x [..., 3]`` in the link frame: negative inside (the depth to the
        nearest plane), positive outside (a lower bound of the distance, exact in front of a face)."""
        return (np.asarray(x, dtype=np.float64) @ self.normals.T - self.offsets).max(axis=-1)

    def padded(self, m: int = MAX_HULL_PLANES) -> tuple[np.ndarray, np.ndarray]:
        """``normals [m, 3]``, ``offsets [m]`` padded with planes that never bind (zero normal, large offset)."""
        k = len(self.offsets)
        n, d = np.zeros((m, 3)), np.full(m, _PAD_OFFSET)
        n[:k], d[:k] = self.normals, self.offsets
        return n, d


@dataclass(frozen=True)
class LinkGeometry:
    """Terrain-collision geometry of one link (link frame): ``envelope [E, 3]`` points whose hull covers every visual
    mesh vertex of the link within ``outside`` (m), and the hull ``planes``."""

    link: str
    joint: int
    envelope: np.ndarray
    planes: LinkHullPlanes
    outside: float
    mesh_vertices: int


@dataclass(frozen=True)
class _ContactFace:
    """A flat contact face of a link (sole or palm) in the link frame.

    ``normal``: unit outward normal (out of the link, into the surface it touches: down for a sole at the zero
    pose). ``axes``: columns forward, left, up of the face frame (up = ``-normal``; left = up x forward; forward =
    heel to toe / palm heel to fingers). ``center``: the centroid of the outline, on the face. ``height``: distance
    of the link origin behind the face (the ankle height above the sole). ``corners [4, 3]``: rear-left, rear-right,
    front-left, front-right points of the outline. ``rear`` / ``front``: the ends of the face on its centre line
    (the heel and the toe of a sole). ``outline [K, 3]``: the convex outline of the face.
    ``points [S, 3]``: the corners followed by an interior grid, all on the face."""

    side: str
    link: str
    joint: int
    normal: np.ndarray
    axes: np.ndarray
    center: np.ndarray
    length: float
    width: float
    height: float
    corners: np.ndarray
    rear: np.ndarray
    front: np.ndarray
    outline: np.ndarray
    points: np.ndarray
    spacing: float
    envelope: np.ndarray
    planes: LinkHullPlanes

    def _anchors(self, names: tuple[str, ...]) -> dict[str, np.ndarray]:
        return dict(zip(names, [*self.corners, self.center], strict=True))


@dataclass(frozen=True)
class RobotFootSpec(_ContactFace):
    """Sole of a foot link (see :class:`_ContactFace`): ``corners`` are heel-left, heel-right, toe-left, toe-right
    (on a rounded heel or toe they sit where the outline turns, not on a bounding box);
    ``points`` the sole points; ``envelope`` the hull points of the whole foot, upper housing included."""

    @property
    def ankle_height(self) -> float:
        return self.height

    @property
    def sole_points(self) -> np.ndarray:
        return self.points

    @property
    def anchors(self) -> dict[str, np.ndarray]:
        """``heel_l``, ``heel_r``, ``toe_l``, ``toe_r``, ``center`` (link frame)."""
        return self._anchors(FOOT_ANCHORS)

    @property
    def heel(self) -> np.ndarray:
        """The rear end of the sole on its centre line (the heel body vertex)."""
        return self.rear

    @property
    def toe(self) -> np.ndarray:
        """The front end of the sole on its centre line (the toe body vertex)."""
        return self.front


@dataclass(frozen=True)
class RobotHandSpec(_ContactFace):
    """Palm of a hand link (see :class:`_ContactFace`): ``corners`` are palm-heel-left, palm-heel-right,
    palm-front-left, palm-front-right (heel = the wrist end, front = the finger end); ``points`` the palm points;
    ``height`` the distance of the wrist link origin behind the palm plane.

    The face is taken on the part of the hand link past the wrist housing (``palm_start`` of
    :func:`build_parkour_robot_geometry`), so the palm points are on the hand and not on the wrist motor."""

    @property
    def palm_points(self) -> np.ndarray:
        return self.points

    @property
    def palm_center(self) -> np.ndarray:
        return self.center

    @property
    def anchors(self) -> dict[str, np.ndarray]:
        """``palm_heel_l``, ``palm_heel_r``, ``palm_front_l``, ``palm_front_r``, ``palm_center`` (link frame)."""
        return self._anchors(HAND_ANCHORS)


@dataclass(frozen=True)
class LinkCapsules:
    """Capsules of the capsule self-collision file, in link frames: ``p0``, ``p1 [C, 3]``, ``radius [C]``.
    ``shrink [C]``: how much smaller each radius is than the geometry's bounding capsule (m; add it back for a
    capsule that contains the link)."""

    links: tuple[str, ...]
    joints: np.ndarray
    p0: np.ndarray
    p1: np.ndarray
    radius: np.ndarray
    shrink: np.ndarray

    def of(self, link: str) -> np.ndarray:
        """Indices of the capsules of ``link``."""
        return np.flatnonzero(np.asarray(self.links) == link)


@dataclass(frozen=True)
class ParkourRobotGeometry:
    """Contact and collision geometry of a humanoid for the parkour task (module docstring). ``feet`` / ``hands``
    are keyed by ``"left"`` / ``"right"``, ``links`` by link name (every link with visual geometry, feet and hands
    included)."""

    robot: str
    feet: dict[str, RobotFootSpec]
    hands: dict[str, RobotHandSpec]
    links: dict[str, LinkGeometry]
    capsules: LinkCapsules
    keypoint_joints: np.ndarray
    keypoint_offsets: np.ndarray
    links_without_geometry: tuple[str, ...] = ()
    keypoint_names: tuple[str, ...] = BODY_VERTEX_NAMES
    params: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ tables for the solver
    def keypoint_table(self) -> tuple[np.ndarray, np.ndarray]:
        """``(joint_indices [21], local_offsets [21, 3])`` of the interaction-mesh body vertices
        (:data:`~emr.tasks.parkour.interaction_mesh.BODY_VERTEX_NAMES`): the frax joint whose
        frame is the vertex's link, and the vertex in that frame."""
        return self.keypoint_joints, self.keypoint_offsets

    def anchor_table(self) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        """Names ``<side>_<anchor>``, joint indices ``[20]`` and local offsets ``[20, 3]`` of the foot anchors
        (:data:`FOOT_ANCHORS`) then the hand anchors (:data:`HAND_ANCHORS`), left before right."""
        names, joints, offs = [], [], []
        for specs in (self.feet, self.hands):
            for side in SIDES:
                for name, p in specs[side].anchors.items():
                    names.append(f"{side}_{name}")
                    joints.append(specs[side].joint)
                    offs.append(p)
        return tuple(names), np.asarray(joints, dtype=np.int64), np.asarray(offs)

    def envelope_table(self, links: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(joint_indices [P], points [P, 3], link_ids [P])`` of the envelope points of ``links`` (default all, in
        the order of ``self.links``; ``link_ids`` index that order)."""
        names = list(self.links) if links is None else list(links)
        order = {k: i for i, k in enumerate(self.links)}
        j = np.concatenate([np.full(len(self.links[k].envelope), self.links[k].joint) for k in names])
        ids = np.concatenate([np.full(len(self.links[k].envelope), order[k]) for k in names])
        return j.astype(np.int64), np.concatenate([self.links[k].envelope for k in names]), ids.astype(np.int64)

    def hull_table(self, links: Any = None, m: int = MAX_HULL_PLANES) -> dict[str, np.ndarray]:
        """Fixed-shape hull planes of ``links`` (default all): ``joints [L]``, ``normals [L, m, 3]``, ``offsets [L,
        m]`` (padded with planes that never bind), ``centers [L, 3]``, ``radii [L]``, ``slack [L]``."""
        names = list(self.links) if links is None else list(links)
        planes = [self.links[k].planes for k in names]
        padded = [p.padded(m) for p in planes]
        return {
            "joints": np.asarray([p.joint for p in planes], dtype=np.int64),
            "normals": np.stack([n for n, _ in padded]),
            "offsets": np.stack([d for _, d in padded]),
            "centers": np.stack([p.center for p in planes]),
            "radii": np.asarray([p.radius for p in planes]),
            "slack": np.asarray([p.slack for p in planes]),
        }

    def effector_links(self) -> dict[str, str]:
        """``{"left_foot": link, "right_foot": link, "left_hand": link, "right_hand": link}``."""
        return {f"{s}_{k}": spec[s].link for k, spec in (("foot", self.feet), ("hand", self.hands)) for s in SIDES}

    @staticmethod
    def world_points(transforms: np.ndarray, joints: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """World positions ``[..., P, 3]`` of link-frame points from joint frames ``transforms [..., J, 4, 4]``
        (``robot.joint_to_world_transforms``)."""
        tf = np.asarray(transforms)[..., np.asarray(joints), :, :]
        return tf[..., :3, 3] + np.einsum("...pab,pb->...pa", tf[..., :3, :3], np.asarray(offsets))

    def keypoints_world(self, transforms: np.ndarray) -> np.ndarray:
        """``[..., 21, 3]`` world positions of the body vertices."""
        return self.world_points(transforms, self.keypoint_joints, self.keypoint_offsets)


@dataclass(frozen=True)
class CoverageAudit:
    """Result of :func:`audit_mesh_coverage` (lengths in mm).

    ``outside_mm``: per link, the largest distance of a visual-mesh vertex outside the hull of the link's envelope
    points (the audited quantity). ``plane_outside_mm``: the same against the hull planes (they must contain the
    mesh). ``plane_slack_mm``: how far the planes over-estimate the hull. ``gap_mm``: the largest distance from a
    vertex of the mesh's hull to the nearest envelope point (how sparse the points are). ``contact_offset_mm``: the
    largest distance of a sole / palm point from the link's hull surface (they must lie on it)."""

    robot: str
    tol_mm: float
    outside_mm: dict[str, float]
    plane_outside_mm: dict[str, float]
    plane_slack_mm: dict[str, float]
    gap_mm: dict[str, float]
    contact_offset_mm: dict[str, float]
    mesh_vertices: dict[str, int]
    missing_links: tuple[str, ...]

    @property
    def worst_link(self) -> str:
        return max(self.outside_mm, key=self.outside_mm.__getitem__)

    @property
    def worst_mm(self) -> float:
        return max(self.outside_mm.values())

    @property
    def failures(self) -> list[str]:
        bad = [f"{k}: mesh {v:.2f} mm outside the envelope" for k, v in self.outside_mm.items() if v > self.tol_mm]
        bad += [f"{k}: mesh {v:.2f} mm outside the planes" for k, v in self.plane_outside_mm.items() if v > self.tol_mm]
        bad += [
            f"{k}: contact points {v:.2f} mm off the hull" for k, v in self.contact_offset_mm.items() if v > self.tol_mm
        ]
        bad += [f"{k}: visual geometry without envelope" for k in self.missing_links]
        return bad

    @property
    def passed(self) -> bool:
        return not self.failures

    def summary(self) -> str:
        return (
            f"{self.robot}: {len(self.outside_mm)} links, {sum(self.mesh_vertices.values())} mesh vertices; worst gap "
            f"{self.worst_mm:.3f} mm ({self.worst_link}), planes {max(self.plane_outside_mm.values()):.3f} mm, "
            f"contact points {max(self.contact_offset_mm.values()):.3f} mm off the hull; tolerance {self.tol_mm:g} mm: "
            f"{'pass' if self.passed else 'FAIL ' + '; '.join(self.failures)}"
        )


# --------------------------------------------------------------------------------------------- mesh access
def link_visual_vertices(model: HumanoidModel) -> dict[str, np.ndarray]:
    """``{link: [V, 3]}``: every vertex of the visual geoms of each link, in the link frame (meshes: all their
    vertices; primitives: surface samples). Compiles the MuJoCo evaluation model with its visual geoms."""
    from emr.eval.robot_model import _mesh_vertices, _mujoco, compile_eval_model, geom_points

    mujoco = _mujoco()
    m, geoms = compile_eval_model(model.config)
    names = set(model.config.link_names)
    sphere = _unit(np.random.default_rng(0).normal(size=(96, 3)))
    out: dict[str, list[np.ndarray]] = {}
    for g in geoms.visual:
        body = m.body(int(m.geom_bodyid[g])).name
        if body not in names:
            continue
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            v = _mesh_vertices(m, g)
        else:
            p, r = geom_points(m, g)
            v = np.concatenate([c + rad * sphere if rad > 0 else c[None] for c, rad in zip(p, r, strict=True)])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, m.geom_quat[g])
        out.setdefault(body, []).append(v @ rot.reshape(3, 3).T + m.geom_pos[g])
    return {k: np.concatenate(v) for k, v in out.items()}


def _polygon_inside(poly: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Signed distance-like value of points ``uv [N, 2]`` to a convex counter-clockwise polygon ``[K, 2]``: the largest
    edge half-plane value (negative inside, its magnitude the distance to the nearest edge line)."""
    e = np.roll(poly, -1, axis=0) - poly
    nrm = _unit(np.stack([e[:, 1], -e[:, 0]], axis=-1))
    return ((uv[:, None] - poly[None]) * nrm[None]).sum(-1).max(axis=1)


def _centre_line_end(poly: np.ndarray, v: float, sign: float) -> np.ndarray:
    """Where the line ``left = v`` leaves a convex polygon ``[K, 2]`` (forward, left) at its front (``sign`` 1) or
    rear (-1) end."""
    a, b = poly, np.roll(poly, -1, axis=0)
    den = b[:, 1] - a[:, 1]
    t = np.where(np.abs(den) > 1e-12, (v - a[:, 1]) / np.where(np.abs(den) > 1e-12, den, 1.0), -1.0)
    u = (a[:, 0] + t * (b[:, 0] - a[:, 0]))[(t >= 0.0) & (t <= 1.0)]
    return np.array([sign * np.max(sign * u) if len(u) else sign * np.max(sign * poly[:, 0]), v])


def contact_face(
    vertices: np.ndarray,
    direction: np.ndarray,
    forward: np.ndarray,
    *,
    band: float = 0.0015,
    cone_deg: float = 30.0,
    spacing: float = 0.02,
    max_points: int = 30,
) -> dict[str, Any]:
    """The flat contact face of a link's convex hull that faces ``direction`` (link frame; module docstring).

    The face's normal is ``direction`` itself or the normal of one of the largest flat parts of the hull within
    ``cone_deg`` of it, whichever gives the larger outline (weighted by the squared cosine to ``direction``): a flat
    sole or a hand that rests on its palm heel and fingertips gets its own plane, a rounded link the plane across
    ``direction``. The plane is a supporting plane of the hull (it passes through the outermost hull vertex along
    the normal). The outline is the hull of the vertices within ``band`` of that plane. ``forward``
    (projected on the face) orients the face frame. The interior grid has ``spacing`` (enlarged until the points are
    at most ``max_points``) and stays half a spacing inside the outline."""
    from scipy.spatial import ConvexHull, QhullError

    h = _hull(vertices)
    hv = h.points[h.vertices]
    n_f, tri = h.equations[:, :3], h.points[h.simplices]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
    direction = _unit(np.asarray(direction, dtype=np.float64))
    cand = np.flatnonzero(n_f @ direction > np.cos(np.radians(cone_deg)))
    if len(cand) == 0:
        raise ValueError("no hull facet faces the contact direction")
    off = -h.equations[:, 3]
    # candidate normals: the direction itself and the planes of the largest flat parts of the hull that face it
    scored = []
    for f in cand:
        same = cand[(n_f[cand] @ n_f[f] > np.cos(np.radians(3.0))) & (np.abs(off[cand] - off[f]) < 2 * band)]
        scored.append(
            (float(area[same].sum() * (n_f[f] @ direction)), _unit((area[same, None] * n_f[same]).sum(axis=0)))
        )
    normals = [direction]
    for _, nrm in sorted(scored, key=lambda x: -x[0]):
        if len(normals) > 6:
            break
        if all(nrm @ m < np.cos(np.radians(3.0)) for m in normals):
            normals.append(nrm)

    def outline_of(nrm: np.ndarray) -> tuple[float, float, np.ndarray]:
        dist = float((hv @ nrm).max())  # supporting: every hull vertex has nrm . x <= dist
        pts = hv[hv @ nrm >= dist - band]
        e1 = _unit(np.cross(nrm, np.eye(3)[int(np.argmin(np.abs(nrm)))]))
        flat = np.stack([pts @ e1, pts @ np.cross(nrm, e1)], axis=-1)
        try:
            size = float(ConvexHull(flat).volume) if len(pts) >= 3 else 0.0  # the area of a 2D hull
        except QhullError:
            size = 0.0
        return size * float(nrm @ direction) ** 2, dist, pts

    _, d, layer, normal = max(((*outline_of(m), m) for m in normals), key=lambda x: x[0])
    if len(layer) < 3:
        raise ValueError("the contact face has fewer than three hull vertices")
    up = -normal
    fwd = np.asarray(forward, dtype=np.float64)
    fwd = _unit(fwd - (fwd @ up) * up)
    left = np.cross(up, fwd)
    axes = np.stack([fwd, left, up], axis=-1)
    uv = np.stack([layer @ fwd, layer @ left], axis=-1)
    poly = uv[ConvexHull(uv).vertices]  # counter-clockwise in (forward, left)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    half = 0.5 * (hi - lo)
    mid = 0.5 * (lo + hi)
    rel = (poly - mid) / half
    corners = np.stack(
        [poly[np.argmax(rel @ np.array(s))] for s in ((-1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (1.0, -1.0))]
    )
    x, y = poly[:, 0], poly[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    centroid = np.array([((x + np.roll(x, -1)) * cross).sum(), ((y + np.roll(y, -1)) * cross).sum()]) / (
        3.0 * cross.sum()
    )
    step = float(spacing)
    while True:
        gu = centroid[0] + step * np.arange(
            np.floor((lo[0] - centroid[0]) / step), np.ceil((hi[0] - centroid[0]) / step) + 1
        )
        gv = centroid[1] + step * np.arange(
            np.floor((lo[1] - centroid[1]) / step), np.ceil((hi[1] - centroid[1]) / step) + 1
        )
        grid = np.stack(np.meshgrid(gu, gv, indexing="ij"), axis=-1).reshape(-1, 2)
        grid = grid[_polygon_inside(poly, grid) <= -0.5 * step]
        if len(grid) + 4 <= max_points or step > 4 * spacing:
            break
        step *= 1.03

    def lift(p: np.ndarray) -> np.ndarray:  # (forward, left) coordinates on the face -> link frame
        return p[..., :1] * fwd + p[..., 1:] * left + d * normal

    return {
        "normal": normal,
        "axes": axes,
        "center": lift(centroid),
        "length": float(hi[0] - lo[0]),
        "width": float(hi[1] - lo[1]),
        "height": d,
        "corners": lift(corners),
        "rear": lift(_centre_line_end(poly, centroid[1], -1.0)),
        "front": lift(_centre_line_end(poly, centroid[1], 1.0)),
        "outline": lift(poly),
        "points": np.concatenate([lift(corners), lift(grid)]),
        "spacing": step,
    }


# --------------------------------------------------------------------------------------------- build
def _keypoint_entry(model: HumanoidModel, name: str) -> tuple[str, np.ndarray]:
    kp = model.config.evaluation.get("keypoints", {})
    if name not in kp:
        raise ValueError(
            f"{model.name}: the robot config has no evaluation keypoint {name!r} (needed for the body vertices)"
        )
    e = kp[name]
    return (
        (e, np.zeros(3))
        if isinstance(e, str)
        else (e["body"], np.asarray(e.get("offset", (0, 0, 0)), dtype=np.float64))
    )


def _capsule_source(model: HumanoidModel, capsules: str | None) -> Path | None:
    source = capsules if capsules is not None else f"config:robots/collision/{model.name}_capsules.yml"
    try:
        return resolve_sphere_source(source)
    except (FileNotFoundError, ValueError):
        if capsules is not None:
            raise
        return None


def _load_capsules(model: HumanoidModel, path: Path | None) -> LinkCapsules:
    if path is None:
        z = np.zeros((0, 3))
        return LinkCapsules((), np.zeros(0, dtype=np.int64), z, z, np.zeros(0), np.zeros(0))
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    meta = (data.get("meta") or {}).get("links") or {}
    links, joints, p0, p1, rad, shrink = [], [], [], [], [], []
    for link, entries in data["capsules"].items():
        for e in entries:
            links.append(link)
            joints.append(model.link_joint_index(link))
            p0.append(e["p0"])
            p1.append(e["p1"])
            rad.append(float(e["radius"]))
            shrink.append(1e-3 * float((meta.get(link) or {}).get("shrink_mm", 0.0)))
    return LinkCapsules(
        tuple(links),
        np.asarray(joints, dtype=np.int64),
        np.asarray(p0, dtype=np.float64).reshape(-1, 3),
        np.asarray(p1, dtype=np.float64).reshape(-1, 3),
        np.asarray(rad),
        np.asarray(shrink),
    )


def _keypoints(
    model: HumanoidModel, feet: dict[str, dict], hands: dict[str, dict], torso_fraction: float, head_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Joint index and link-frame offset of the 21 body vertices. Shoulders, elbows, wrists, hips, knees and ankles
    are the robot config's evaluation keypoints. Pelvis, torso and head are placed with the human's trunk
    proportions at the zero pose (pelvis: the middle of the hips, in the root link; torso: ``torso_fraction`` of the
    way from the hip line to the shoulder line; head: ``head_fraction`` of that distance past the shoulder line,
    both in the torso link), so a robot with a human's proportions scores zero. Heels and toes are the rear and
    front ends of the sole on its centre line, palms the palm centres."""
    tfs = model.zero_pose_transforms()

    def world(link: str, off: np.ndarray) -> np.ndarray:
        tf = tfs[model.link_joint_index(link)]
        return tf[:3, 3] + tf[:3, :3] @ off

    def local(link: str, p: np.ndarray) -> np.ndarray:
        tf = tfs[model.link_joint_index(link)]
        return tf[:3, :3].T @ (p - tf[:3, 3])

    hip = 0.5 * (world(*_keypoint_entry(model, "l_hip")) + world(*_keypoint_entry(model, "r_hip")))
    sho = 0.5 * (world(*_keypoint_entry(model, "l_shoulder")) + world(*_keypoint_entry(model, "r_shoulder")))
    root, torso = _keypoint_entry(model, "pelvis")[0], _keypoint_entry(model, "torso")[0]
    table: dict[str, tuple[str, np.ndarray]] = {
        "pelvis": (root, local(root, hip)),
        "torso": (torso, local(torso, hip + torso_fraction * (sho - hip))),
        "head": (torso, local(torso, sho + head_fraction * (sho - hip))),
    }
    for s in SIDES:
        for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
            table[f"{s[0]}_{part}"] = _keypoint_entry(model, f"{s[0]}_{part}")
        table[f"{s[0]}_heel"] = (feet[s]["link"], feet[s]["rear"])
        table[f"{s[0]}_toe"] = (feet[s]["link"], feet[s]["front"])
        table[f"{s[0]}_palm"] = (hands[s]["link"], hands[s]["center"])
    return (
        np.asarray([model.link_joint_index(table[k][0]) for k in BODY_VERTEX_NAMES], dtype=np.int64),
        np.asarray([table[k][1] for k in BODY_VERTEX_NAMES], dtype=np.float64),
    )


def _effector_link(model: HumanoidModel, name: str) -> str:
    return model.config.joint_to_child[model.config.end_effectors[name].parent_joint]


def _build_arrays(model: HumanoidModel, p: dict[str, Any]) -> dict[str, np.ndarray]:
    verts = link_visual_vertices(model)
    tfs = model.zero_pose_transforms()
    arr: dict[str, np.ndarray] = {}
    links = [k for k in model.config.link_names if k in verts]
    effectors = {f"{s}_{k}": _effector_link(model, f"{s}_{k}") for k in ("foot", "hand") for s in SIDES}
    for link in links:
        v = verts[link]
        gap = p["effector_gap"] if link in effectors.values() else p["body_gap"]
        env = reduce_envelope(v, p["envelope_tol"], gap)
        n, d, slack = reduce_hull_planes(v, int(p["max_planes"]))
        lo, hi = v.min(axis=0), v.max(axis=0)
        center = 0.5 * (lo + hi)
        arr[f"link/{link}/envelope"] = env
        arr[f"link/{link}/normals"], arr[f"link/{link}/offsets"] = n, d
        arr[f"link/{link}/sphere"] = np.r_[center, np.linalg.norm(v - center, axis=-1).max()]
        arr[f"link/{link}/stats"] = np.array([hull_outside_distance(v, env).max(), slack, len(v)])
    for name, link in effectors.items():
        if link not in verts:
            raise ValueError(f"{model.name}: the {name} link {link!r} has no visual geometry")
        side, kind = name.split("_")
        rot = tfs[model.link_joint_index(link), :3, :3]
        if kind == "foot":  # the sole faces down and the toes forward at the zero pose
            direction, forward = rot.T @ np.array([0.0, 0.0, -1.0]), rot.T @ np.array([1.0, 0.0, 0.0])
        else:
            # the hand points along its end-effector offset; the palm faces the body's mid-plane at the zero pose
            forward = _unit(np.asarray(model.config.end_effectors[name].offset, dtype=np.float64))
            over = p["palm_normals"].get(side) if p["palm_normals"] else None
            medial = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
            direction = np.asarray(over, dtype=np.float64) if over is not None else rot.T @ medial
            direction = _unit(direction - (direction @ forward) * forward)
        v = verts[link]
        if kind == "hand":
            # the hand proper: what lies farther past the wrist joint than the wrist housing reaches behind it
            along = v @ forward
            start = p["palm_start"]
            if start is None:
                start = float(np.linalg.norm(v[along < 0], axis=-1).max()) if (along < 0).any() else 0.0
            if (keep := along >= min(start, 0.6 * along.max())).sum() >= 4:
                v = v[keep]
        face = contact_face(
            v,
            direction,
            forward,
            band=p["sole_band"] if kind == "foot" else p["palm_band"],
            spacing=p["sole_spacing"] if kind == "foot" else p["palm_spacing"],
            max_points=int(p["sole_max_points"] if kind == "foot" else p["palm_max_points"]),
        )
        for k, val in face.items():
            arr[f"{kind}/{side}/{k}"] = np.asarray(val, dtype=np.float64)
    arr["links"] = np.asarray(links)
    arr["missing"] = np.asarray([k for k in model.config.link_names if k not in verts], dtype=str)
    return arr


def build_parkour_robot_geometry(
    model: HumanoidModel,
    *,
    capsules: str | None = None,
    envelope_tol: float = 0.001,
    effector_gap: float = 0.02,
    body_gap: float = 0.04,
    max_planes: int = MAX_HULL_PLANES,
    sole_spacing: float = 0.02,
    sole_max_points: int = 30,
    palm_spacing: float = 0.02,
    palm_max_points: int = 16,
    sole_band: float = 0.0015,
    palm_band: float = 0.003,
    palm_start: float | None = None,
    palm_normals: dict[str, Any] | None = None,
    torso_fraction: float = PARC_TORSO_FRACTION,
    head_fraction: float = PARC_HEAD_FRACTION,
    cache: bool = True,
) -> ParkourRobotGeometry:
    """Contact and terrain-collision geometry of ``model`` (module docstring), measured on its visual meshes.

    ``capsules``: the capsule file (``config:...``; default the robot's ``robots/collision/<robot>_capsules.yml``,
    none when it does not exist). ``envelope_tol`` (m): how far a mesh vertex may lie outside the hull of a link's
    envelope points. ``effector_gap`` / ``body_gap`` (m): the largest distance from a place on a link's hull to its
    nearest envelope point, for feet and hands / for the other links. ``sole_spacing`` / ``palm_spacing`` and the
    ``*_max_points``: the interior grids. ``sole_band`` / ``palm_band`` (m): hull vertices this close to the face's
    plane belong to its outline. ``palm_start`` (m): the palm is taken on the part of the hand link farther than this
    along the hand from the wrist joint (default: as far as the wrist housing reaches behind the joint).
    ``palm_normals``: ``{"left": [3], "right": [3]}`` palm normals in the hand link frames, to override the
    zero-pose rule (the palm faces the body's mid-plane). ``torso_fraction`` / ``head_fraction``: the human trunk
    proportions of the pelvis / torso / head body vertices (default the PARC humanoid). ``cache=False`` rebuilds."""
    from emr.eval.robot_model import evaluation_model_path

    p = {
        "envelope_tol": float(envelope_tol),
        "effector_gap": float(effector_gap),
        "body_gap": float(body_gap),
        "max_planes": int(max_planes),
        "sole_spacing": float(sole_spacing),
        "sole_max_points": int(sole_max_points),
        "palm_spacing": float(palm_spacing),
        "palm_max_points": int(palm_max_points),
        "sole_band": float(sole_band),
        "palm_band": float(palm_band),
        "palm_start": None if palm_start is None else float(palm_start),
        "palm_normals": {k: [float(x) for x in v] for k, v in (palm_normals or {}).items()},
    }
    if cache:
        model_path = evaluation_model_path(model.config)
        files = sorted(
            (f.relative_to(model_path.parent).as_posix(), f.stat().st_size)
            for f in model_path.parent.rglob("*")
            if f.is_file()
        )
        key = array_key(model.name, model_path, model.config.urdf_path, files, p, Path(__file__))
        arr = cached_arrays("parkour_robot_geom", key, lambda: _build_arrays(model, p))
    else:
        arr = _build_arrays(model, p)

    def planes(link: str) -> LinkHullPlanes:
        s = arr[f"link/{link}/sphere"]
        return LinkHullPlanes(
            link,
            model.link_joint_index(link),
            arr[f"link/{link}/normals"],
            arr[f"link/{link}/offsets"],
            s[:3],
            float(s[3]),
            float(arr[f"link/{link}/stats"][1]),
        )

    links = {
        str(k): LinkGeometry(
            str(k),
            model.link_joint_index(str(k)),
            arr[f"link/{k}/envelope"],
            planes(str(k)),
            float(arr[f"link/{k}/stats"][0]),
            int(arr[f"link/{k}/stats"][2]),
        )
        for k in arr["links"]
    }
    raw: dict[str, dict[str, dict]] = {"foot": {}, "hand": {}}
    specs: dict[str, dict[str, Any]] = {"foot": {}, "hand": {}}
    for kind, cls in (("foot", RobotFootSpec), ("hand", RobotHandSpec)):
        for side in SIDES:
            link = _effector_link(model, f"{side}_{kind}")
            f = {k.split("/")[-1]: v for k, v in arr.items() if k.startswith(f"{kind}/{side}/")}
            raw[kind][side] = {**f, "link": link}
            specs[kind][side] = cls(
                side,
                link,
                model.link_joint_index(link),
                f["normal"],
                f["axes"],
                f["center"],
                float(f["length"]),
                float(f["width"]),
                float(f["height"]),
                f["corners"],
                f["rear"],
                f["front"],
                f["outline"],
                f["points"],
                float(f["spacing"]),
                links[link].envelope,
                links[link].planes,
            )
    kj, ko = _keypoints(model, raw["foot"], raw["hand"], float(torso_fraction), float(head_fraction))
    return ParkourRobotGeometry(
        model.name,
        specs["foot"],
        specs["hand"],
        links,
        _load_capsules(model, _capsule_source(model, capsules)),
        kj,
        ko,
        tuple(str(k) for k in arr["missing"]),
        params={**p, "torso_fraction": float(torso_fraction), "head_fraction": float(head_fraction)},
    )


def audit_mesh_coverage(
    model: HumanoidModel, geom: ParkourRobotGeometry, tol_mm: float = 3.0, raise_on_fail: bool = False
) -> CoverageAudit:
    """Check ``geom`` against every vertex of every visual mesh of ``model`` (re-read from the evaluation model, not
    from the cache): per link, the largest distance of a mesh vertex outside the hull of the link's envelope points
    must not exceed ``tol_mm``; the hull planes must contain the mesh within ``tol_mm``; the sole and palm points
    must lie on the link's hull surface within ``tol_mm``; every link with visual geometry must have an envelope.
    ``raise_on_fail`` raises ``ValueError`` with the failing links."""
    verts = link_visual_vertices(model)
    outside, plane_out, slack, gap, counts = {}, {}, {}, {}, {}
    for link, v in verts.items():
        if link not in geom.links:
            continue
        lg = geom.links[link]
        outside[link] = 1e3 * float(hull_outside_distance(v, lg.envelope).max())
        plane_out[link] = 1e3 * float(max(0.0, lg.planes.signed_distance(v).max()))
        slack[link] = 1e3 * lg.planes.slack
        h = _hull(v)
        hv = h.points[h.vertices]
        gap[link] = 1e3 * float(np.linalg.norm(hv[:, None] - lg.envelope[None], axis=-1).min(axis=1).max())
        counts[link] = len(v)
    contact = {}
    for kind, specs in (("foot", geom.feet), ("hand", geom.hands)):
        for side, spec in specs.items():
            pts = np.concatenate([spec.points, spec.center[None]])
            h = _hull(verts[spec.link])
            inside = -(pts @ h.equations[:, :3].T + h.equations[:, 3]).max(axis=1)  # depth inside the hull, >= 0
            out = hull_outside_distance(pts, verts[spec.link])
            contact[f"{side}_{kind}"] = 1e3 * float(np.maximum(inside, out).max())
    audit = CoverageAudit(
        geom.robot,
        float(tol_mm),
        outside,
        plane_out,
        slack,
        gap,
        contact,
        counts,
        tuple(k for k in verts if k not in geom.links),
    )
    if raise_on_fail and not audit.passed:
        raise ValueError(f"{geom.robot}: mesh coverage audit failed: " + "; ".join(audit.failures))
    return audit


__all__ = [
    "FOOT_ANCHORS",
    "HAND_ANCHORS",
    "MAX_HULL_PLANES",
    "CoverageAudit",
    "LinkCapsules",
    "LinkGeometry",
    "LinkHullPlanes",
    "ParkourRobotGeometry",
    "RobotFootSpec",
    "RobotHandSpec",
    "audit_mesh_coverage",
    "build_parkour_robot_geometry",
    "closest_on_triangles",
    "contact_face",
    "hull_outside_distance",
    "link_visual_vertices",
    "reduce_envelope",
    "reduce_hull_planes",
]
