"""Stage 1 of the parkour solver: the robot's contact anchors and its root path.

* :func:`plan_anchors`: every contact episode of the scene (:mod:`.scene`) becomes a :class:`RobotAnchor` on the
  same terrain patch. A foot's anchor is the point of the patch plane under the robot's ankle and a heading in the
  plane; it is moved (and, if needed, turned) as little as possible so that the robot's whole sole lies in the patch
  (on a slope: or on the ramp's tangent plane under it, into the next band of a curved ramp; a foot on a beam ends
  centred on it and along it), that the ankle's roll range covers the shin's lean across the
  foot (a foot on a steep sideways slope is turned towards the shin's lean, so the ankle's pitch takes it) and that
  the two feet keep a sole's width between them. A footprint that fits nowhere keeps the closest point and the mode
  ``edge``. A hand's anchor is the palm centre on the patch, kept a palm's half width from the rim.
  V6: a foothold also keeps the robot's ankle housing and the bottom of its shin clear of the terrain around it (a
  riser, a box side, the crease at the foot of a ramp), and where the leg leans across the foot further than the
  ankle rolls, the anchor's ``sole_normal`` is turned from the patch normal towards the leg by the excess and its
  ``corner_height`` lifts the far edge of the sole off the patch (:func:`feasible_sole`): the sole bears on one edge
  instead of the hip twisting the foot flat.
* :func:`plan_root`: a smooth whole-clip shift of the reference root path (a smoothing spline, one banded solve per
  iteration) so that every hip is within reach of its foot's anchor and every shoulder of its hand's, and the pelvis
  clears the terrain; it is close to affine in flight. Anchors that stay out of reach are flagged ``relaxed``.
* :func:`contact_targets`: the per-frame arrays of the contact rows (:mod:`.costs`, :mod:`.traj_opt`): smooth C2
  envelopes (:func:`smootherstep`) that rise over the approach and fall over the release, so no contact weight
  jumps between two frames, and the stance transitions whose slip the trajectory optimisation holds.
* :func:`hanging_feet`: the frames in which the body hangs from a foot (hooked on a wall top above the hip), which
  a sole cannot bear: its rows are weakened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emr.geometry.terrain import PLANAR_OFFSET
from emr.tasks.parkour.config import EFFECTOR_NAMES, AnchorSpec
from emr.tasks.parkour.scene import ContactEpisode, ParkourScene, contact_mode

# rows of the four contact points a mode keeps: sole corners (heel left, heel right, toe left, toe right), palm
# corners (palm heel left / right, palm front left / right)
MODE_MASK = {
    "flat": (1.0, 1.0, 1.0, 1.0),
    "edge": (1.0, 1.0, 1.0, 1.0),
    "toe": (0.0, 0.0, 1.0, 1.0),
    "heel": (1.0, 1.0, 0.0, 0.0),
    "palm": (1.0, 1.0, 1.0, 1.0),
    "hand_edge": (1.0, 1.0, 0.0, 0.0),
}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rot(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * (axis @ v) * (1 - np.cos(a))


def smootherstep(x: np.ndarray | float) -> np.ndarray:
    """The quintic smootherstep ``x^3 (10 - 15 x + 6 x^2)`` of ``x`` clipped to [0, 1]: 0 at 0, 1 at 1, and its first
    and second derivatives 0 at both ends (C2): a weight that rises along it has no kink and no jump of its rate."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def leg_roll(up: np.ndarray, normal: np.ndarray, heading: np.ndarray) -> float:
    """The roll (rad, signed) the ankle needs for a leg along ``up`` (ankle to hip) over a sole with the normal
    ``normal`` and the forward axis ``heading``: the leg's lean across the foot, ``atan2(up . lat, up . n)`` with
    ``lat = n x heading`` (the foot's left; an ankle pitch about ``lat`` then a roll about the forward axis). 0 for a
    leg that does not stand over the sole (``up . n < 0.2``: no lean to speak of, as in incomplete data)."""
    lat = np.cross(normal, heading)
    if up @ normal < 0.2:
        return 0.0
    return float(np.arctan2(up @ lat, up @ normal))


def feasible_sole(
    up: np.ndarray, normal: np.ndarray, heading: np.ndarray, offsets: np.ndarray, roll_budget: float, tilt_max: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """The sole a foot can bear on with its ankle in range: ``(sole_normal [3], corner_height [4], tilt)``.

    ``offsets [4, 2]``: the sole's corners along (forward, left) from the ankle (:meth:`EffectorDims.plane_offsets`).
    While the leg's lean across the foot (:func:`leg_roll`) is within ``roll_budget`` (rad), the sole lies flat on the
    patch: ``sole_normal = normal`` and every corner at height 0. Past it the ankle cannot roll the sole flat at this
    heading (a 36 deg cross-slope against a 15 deg roll), so the sole normal is turned about the heading towards the
    leg by the excess ``tilt`` (at most ``tilt_max``) and the corners aim at the heights of that plane above the patch
    plane (along ``normal``), the lowest at 0: the edge on the side the leg leans to bears on the patch and the other
    is lifted by ``width * sin(tilt)``. Turned that way, a rigid sole at those heights has exactly that normal, so
    its corner rows and its facing row agree."""
    roll = leg_roll(up, normal, heading)
    excess = abs(roll) - roll_budget
    if excess <= 0.0:
        return np.array(normal, dtype=np.float64), np.zeros(4), 0.0
    tilt = float(min(excess, tilt_max))
    sgn = 1.0 if roll >= 0.0 else -1.0
    lat = np.cross(normal, heading)
    sole_n = np.cos(tilt) * normal + sgn * np.sin(tilt) * lat
    # a corner at y along the turned left axis (cos t lat - sgn sin t n) sits -sgn y sin t along n
    h = -sgn * np.asarray(offsets, dtype=np.float64)[:4, 1] * np.sin(tilt)
    return _unit(sole_n), h - h.min(), tilt


@dataclass(frozen=True)
class EffectorDims:
    """The bearing surface of a robot effector in its link frame: ``corners [4, 3]`` (the contact points),
    ``center [3]``, ``normal [3]`` (out of the sole / palm), ``forward [3]`` and ``left [3]`` (in the surface),
    ``height`` (the link origin's height above the surface), ``length`` / ``width`` of the surface, ``joint`` (the
    frax joint index of the link)."""

    link: str
    joint: int
    corners: np.ndarray
    center: np.ndarray
    normal: np.ndarray
    forward: np.ndarray
    left: np.ndarray
    height: float
    length: float
    width: float

    def plane_offsets(self) -> np.ndarray:
        """``[5, 2]`` the corners and the centre along (forward, left) from the link origin."""
        pts = np.concatenate([self.corners, self.center[None]])
        return np.stack([pts @ self.forward, pts @ self.left], axis=-1)


@dataclass(frozen=True)
class RobotDims:
    """Robot dimensions the anchors and the root path need: the four effectors' surfaces
    (:data:`~.config.EFFECTOR_NAMES` order), the ``leg`` and ``arm`` chain lengths, the hips' and shoulders'
    offsets from the pelvis in the pelvis frame at the zero pose (``[2, 3]``, left then right), the distance from a
    wrist to its palm centre, the ankles' pitch and roll ranges (rad) and the pelvis' radius. ``faces``: per
    effector its bearing faces (the first is the one in ``effectors``; a stub hand has a second, its far end)."""

    effectors: tuple[EffectorDims, ...]
    leg: float
    arm: float
    hips: np.ndarray
    shoulders: np.ndarray
    hand_reach: float
    ankle_pitch: tuple[float, float]
    ankle_roll: tuple[float, float]
    pelvis_radius: float = 0.1
    faces: tuple[tuple[EffectorDims, ...], ...] = ()


@dataclass
class RobotAnchor:
    """A contact anchor of the robot, frames ``[start, stop)``.

    ``point``: on the patch (the point under the ankle's link origin for a foot, the palm centre for a hand).
    ``normal``: the local unit normal of the terrain there. ``heading``: the planned unit direction of the foot
    (fingers) in the plane. ``mode``: the contact mode. ``moved``: how far the anchor is from the human's contact
    point (m), ``turned``: by how much its heading is turned from the limb's plane (deg). ``relaxed``: out of reach
    after the root path adjustment (its rows are weakened), with ``reach_gap`` (m) left. ``fits``: the footprint
    lies in the patch. ``face``: the effector's bearing face (:attr:`RobotDims.faces`). ``source``: the human's
    contact point the anchor was placed from. ``sole_normal``: the normal the sole or palm bears with (the patch
    normal, or for a foot whose leg leans across it past the ankle's roll range that normal turned towards the leg by
    ``sole_tilt`` deg: :func:`feasible_sole`), ``corner_height [4]``: the heights of its corners above the patch plane
    (0 when it lies flat), ``ankle_gap``: how far (m) the ankle housing and the shin's foot end are still short of
    their clearance from the terrain (0: clear)."""

    effector: int
    start: int
    stop: int
    patch_id: int
    point: np.ndarray
    normal: np.ndarray
    heading: np.ndarray
    mode: str = "flat"
    moved: float = 0.0
    turned: float = 0.0
    fits: bool = True
    relaxed: bool = False
    reach_gap: float = 0.0
    lift: float = 0.05
    approach: np.ndarray | None = None
    clearance: np.ndarray | None = None
    face: int = 0
    source: np.ndarray | None = None
    sole_normal: np.ndarray | None = None
    corner_height: np.ndarray | None = None
    approach_height: np.ndarray | None = None
    shift: np.ndarray | None = None
    approach_gate: np.ndarray | None = None
    depart: np.ndarray | None = None
    depart_height: np.ndarray | None = None
    sole_tilt: float = 0.0
    ankle_gap: float = 0.0

    def __post_init__(self) -> None:
        if self.source is None:
            self.source = np.array(self.point, dtype=np.float64)
        if self.sole_normal is None:
            self.sole_normal = np.array(self.normal, dtype=np.float64)
        if self.corner_height is None:
            self.corner_height = np.zeros(4)

    @property
    def name(self) -> str:
        return EFFECTOR_NAMES[self.effector]

    def to_dict(self) -> dict[str, Any]:
        """The anchor as the evaluation reads it (``effector``, ``start``, ``stop``, ``patch_id``, ``point``) plus
        its normal, heading, mode and flags."""
        assert self.sole_normal is not None and self.corner_height is not None
        return {
            "effector": self.name,
            "start": int(self.start),
            "stop": int(self.stop),
            "patch_id": int(self.patch_id),
            "point": [float(x) for x in self.point],
            "normal": [float(x) for x in self.normal],
            "heading": [float(x) for x in self.heading],
            "mode": self.mode,
            "face": int(self.face),
            "moved_mm": round(float(self.moved) * 1e3, 1),
            "turned_deg": round(float(self.turned), 1),
            "fits": bool(self.fits),
            "relaxed": bool(self.relaxed),
            "reach_gap_mm": round(float(self.reach_gap) * 1e3, 1),
            "sole_normal": [float(x) for x in self.sole_normal],
            "sole_tilt_deg": round(float(self.sole_tilt), 1),
            "corner_height_mm": [round(float(x) * 1e3, 1) for x in self.corner_height],
            "ankle_gap_mm": round(float(self.ankle_gap) * 1e3, 1),
        }


@dataclass
class AnchorPlan:
    """The anchors of a clip and its root path shift ``root_shift [T, 3]``."""

    anchors: list[RobotAnchor]
    root_shift: np.ndarray
    stats: dict[str, Any] = field(default_factory=dict)


def _offset_grid(radius: float, step: float) -> np.ndarray:
    n = int(np.ceil(radius / step))
    g = np.arange(-n, n + 1) * step
    uv = np.stack(np.meshgrid(g, g, indexing="ij"), axis=-1).reshape(-1, 2)
    d = np.linalg.norm(uv, axis=-1)
    keep = d <= radius + 1e-9
    return uv[keep][np.argsort(d[keep], kind="stable")]


def _bears(patch: Any, terrain: Any, pts: np.ndarray, margin: float) -> np.ndarray:
    """Whether the points of footprints ``[..., 5, 3]`` (corners, then the centre: :meth:`EffectorDims.plane_offsets`)
    bear on a patch: their projections lie on it (grown by ``margin``), or, on a slope whose surface under the
    footprint's centre is on the patch, the terrain under them keeps to the tangent plane there (within
    :data:`~emr.geometry.terrain.PLANAR_OFFSET` along its normal). The segmentation splits a
    curved ramp into planar bands, narrower than a sole up its fall line: a sole on it spans two of them, and the
    tangent plane leaves the terrain where a crest or a step ends the ramp."""
    ok = patch.contains(pts, margin)
    if patch.kind != "slope":
        return ok
    q = patch.project(pts)
    surf = q.copy()
    surf[..., 2] = terrain.height(q[..., :2].reshape(-1, 2)).reshape(q.shape[:-1])
    m = terrain.normal(q[..., 4, :2])
    off = np.abs(np.sum((surf - surf[..., 4:5, :]) * m[..., None, :], axis=-1))
    return ok | (patch.contains(q[..., 4:5, :], 0.0) & (off <= PLANAR_OFFSET))


def _local_plane(terrain: Any, pts: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The plane of the true surface under points ``[K, 3]`` of a patch plane: the surface points under them
    (vertical) and their least-squares plane's normal. The patch normal is kept when the points do not span a
    plane, when the fit turns more than 20 deg from it, or when it turns more than 3 deg and the surface is not
    smooth under the points (more than 4 mm from the fit: the footprint reaches over an edge, where a curved ramp
    is smooth)."""
    surf = pts.copy()
    surf[:, 2] = terrain.height(pts[:, :2])
    c = surf.mean(axis=0)
    _, s, vt = np.linalg.svd(surf - c)
    n = vt[2] * (1.0 if vt[2] @ normal >= 0 else -1.0)
    turn = np.degrees(np.arccos(np.clip(n @ normal, -1, 1)))
    if s[1] < 1e-4 or turn > 20.0 or (turn > 3.0 and np.abs((surf - c) @ n).max() > 0.004):
        n = normal
    return surf, n


def ankle_gap(
    terrain: Any, base: np.ndarray, normal: np.ndarray, up: np.ndarray, dims: EffectorDims, spec: AnchorSpec
) -> np.ndarray:
    """``[K]`` how far (m) footholds ``base [K, 3]`` (points of the patch plane under the ankle) leave the robot's
    ankle housing and the foot end of its shin short of their clearance from the terrain: the ankle (the link origin,
    ``dims.height`` along ``normal``) keeps ``spec.ankle_clear`` (at most 85 % of that height: the patch itself is
    that far), and a point ``spec.shin_probe`` from it along the leg ``up`` keeps ``spec.shin_clear``. The sole's
    footprint test sees only the patch: this sees a riser, a box side or a ramp's crease beside the foot. A leg that
    does not stand over the patch (``up . normal < 0.2``) is probed along the normal."""
    base = np.asarray(base, dtype=np.float64).reshape(-1, 3)
    up = up if up @ normal >= 0.2 else np.asarray(normal, dtype=np.float64)
    if not len(base):
        return np.zeros(0)
    clear_a = min(float(spec.ankle_clear), 0.85 * float(dims.height))
    ankle = base + float(dims.height) * normal
    shin = ankle + float(spec.shin_probe) * up
    phi = terrain.sdf(np.concatenate([ankle, shin]), window=2)[0]
    k = len(base)
    return np.maximum(clear_a - phi[:k], 0.0) + np.maximum(float(spec.shin_clear) - phi[k:], 0.0)


def _signed_turn(a: np.ndarray, b: np.ndarray, n: np.ndarray) -> float:
    """The turn (deg) about ``n`` from ``a`` to ``b`` (both projected on the plane of ``n``)."""
    a = a - (a @ n) * n
    b = b - (b @ n) * n
    return float(np.degrees(np.arctan2(np.cross(a, b) @ n, a @ b)))


def _place_foot(
    ep: ContactEpisode,
    scene: ParkourScene,
    dims: EffectorDims,
    robot: RobotDims,
    up: np.ndarray,
    spec: AnchorSpec,
    grid: np.ndarray,
    pelvis_fwd: np.ndarray | None = None,
) -> RobotAnchor:
    patch, n = scene.seg.patches[ep.patch_id], ep.normal
    off = dims.plane_offsets()  # [5, 2]
    roll = min(abs(robot.ankle_roll[0]), abs(robot.ankle_roll[1]))
    budget = roll + np.radians(spec.roll_leg_slack)
    tilt_max = np.radians(spec.sole_tilt_max)
    wall = patch.kind == "wall"
    slope = patch.kind == "slope"
    best: tuple[float, float, np.ndarray, np.ndarray, bool, float] | None = None
    fallback: tuple[float, float, np.ndarray, np.ndarray, bool, float] | None = None
    # the headings tried: within max_turn (max_turn_slope on a slope) of the human's foot. On a slope (V6) the
    # leg's lean across the foot past the ankle's roll range is borne by a tilted sole (feasible_sole), and the
    # foot is turned only within twist_max_slope of the runner's pelvis heading (or towards it, when the human's
    # own foot is turned further): the robot's hip is not twisted to lay the sole flat across the slope. Each
    # heading costs turn_cost per degree it is turned and tilt_cost per degree its sole tilts past tilt_free.
    top = float(min(spec.max_turn, spec.max_turn_slope) if slope else spec.max_turn)
    degs = np.arange(-top, top + 0.1, 5.0)
    twist0 = _signed_turn(pelvis_fwd, ep.heading, n) if (slope and pelvis_fwd is not None) else 0.0
    cands: list[tuple[float, float, np.ndarray]] = []
    for deg in degs:
        f = _unit(_rot(ep.heading, n, float(deg)))
        if slope and pelvis_fwd is not None:
            tw = abs(twist0 + deg)
            if tw > max(spec.twist_max_slope, abs(twist0)) + 1e-6:
                continue  # turned away from the pelvis past the limit
            pre = spec.twist_cost * max(tw - spec.twist_max_slope, 0.0)  # still past the limit: turn back
        else:
            pre = 0.0
        # the sole's tilt at this heading (deg; past sole_tilt_max as well, so the least of those is preferred)
        over = 0.0 if wall else float(np.degrees(max(abs(leg_roll(up, n, f)) - budget, 0.0)))
        pre += spec.turn_cost * abs(deg) + spec.tilt_cost * max(over - spec.tilt_free, 0.0) + 1e-4 * over
        cands.append((pre, float(deg), f))
    cands.sort(key=lambda c: c[0])
    for cost_turn, deg, f in cands:
        lat = np.cross(n, f)
        if best is not None and cost_turn >= best[0]:
            break
        if wall:
            cand = (cost_turn, deg, ep.point, f, True, 0.0)
            best = cand if best is None or cand[0] < best[0] else best
            continue
        base = ep.point[None] + grid[:, :1] * f + grid[:, 1:] * lat  # [K, 3]
        pts = base[:, None, :] + off[None, :, :1] * f + off[None, :, 1:] * lat  # [K, 5, 3]
        inside = _bears(patch, scene.terrain, pts, -spec.footprint_margin)
        ok = np.flatnonzero(inside.all(axis=1))
        if len(ok):
            # the nearest footprint whose ankle housing and shin also clear the terrain around it; one that does
            # not pays clear_cost per metre it is short (a foot that has no clear place keeps the least short one)
            gap = ankle_gap(scene.terrain, base[ok], n, up, dims, spec)
            cost = np.linalg.norm(grid[ok], axis=-1) + spec.clear_cost * gap
            j = int(np.argmin(cost))
            cand = (float(cost[j]) + cost_turn, deg, base[int(ok[j])], f, True, float(gap[j]))
            best = cand if best is None or cand[0] < best[0] else best
        elif fallback is None:
            # the footprint fits nowhere: the closest point whose ankle and centre are on the patch, most corners in
            # (at the cheapest heading)
            score = inside.sum(axis=1) + 4.0 * inside[:, 4] - 20.0 * np.linalg.norm(grid, axis=-1)
            k = int(np.argmax(score))
            gap_k = float(ankle_gap(scene.terrain, base[k : k + 1], n, up, dims, spec)[0])
            fallback = (float(np.linalg.norm(grid[k])) + cost_turn, deg, base[k], f, False, gap_k)
    chosen = best if best is not None else fallback
    assert chosen is not None
    cost, deg, point, f, fits, gap = chosen
    point = patch.project(point)
    normal = n
    if not wall and fits:
        lat = np.cross(n, f)
        surf, normal = _local_plane(scene.terrain, point[None] + off[:, :1] * f + off[:, 1:] * lat, n)
        point = point + ((surf.mean(axis=0) - point) @ normal) * normal
        f = _unit(f - (f @ normal) * normal)
    mode = contact_mode(ep, robot.ankle_pitch, near_edge=not fits)
    # the sole the ankle can bear with at this heading (V6): flat on the patch, or turned towards the leg by what
    # the leg leans across the foot past the roll range (plus roll_leg_slack: the leg may lean that much more)
    sole_n, heights, tilt = np.array(normal, dtype=np.float64), np.zeros(4), 0.0
    if not wall:
        sole_n, heights, tilt = feasible_sole(up, normal, f, off[:4], budget, tilt_max)
    return RobotAnchor(
        ep.effector, ep.start, ep.stop, ep.patch_id, point, normal, f, mode,
        moved=float(np.linalg.norm(point - ep.point)), turned=float(deg), fits=bool(fits),
        sole_normal=sole_n, corner_height=heights, sole_tilt=float(np.degrees(tilt)), ankle_gap=float(gap),
    )  # fmt: skip


_HAND_RIM = 0.005  # the margin a hand's footprint keeps from the rim of its patch (m)


def _place_hand(
    ep: ContactEpisode, scene: ParkourScene, dims: EffectorDims, spec: AnchorSpec, grid: np.ndarray
) -> RobotAnchor:
    patch, n = scene.seg.patches[ep.patch_id], ep.normal
    f = ep.heading
    lat = np.cross(n, f)
    inset = max(0.5 * dims.width, 0.01)
    point, fits = ep.point, True
    if patch.kind != "wall":
        base = ep.point[None] + grid[:, :1] * f + grid[:, 1:] * lat
        centre_in = patch.contains(base, -inset)
        # the nearest place whose whole footprint (its length along the heading, its width across) lies on the
        # patch: a palm over the patch's rim bears on the face beyond it as well; else the centre inset as before
        sgn = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
        corner = 0.5 * (sgn[:, :1] * dims.length * f + sgn[:, 1:] * dims.width * lat)  # [4, 3]
        whole = patch.contains((base[:, None, :] + corner[None]).reshape(-1, 3), -_HAND_RIM).reshape(-1, 4).all(-1)
        ok = np.flatnonzero(centre_in & whole)
        if not len(ok):
            ok = np.flatnonzero(centre_in)
        fits = bool(len(ok))
        if not fits:
            ok = np.flatnonzero(patch.contains(base, 0.0))
        if len(ok):
            point = base[int(ok[0])]
        point = patch.project(point)
        surf = point.copy()
        surf[2] = float(scene.terrain.height(point[None, :2])[0])
        point = point + ((surf - point) @ n) * n
    return RobotAnchor(
        ep.effector, ep.start, ep.stop, ep.patch_id, point, n, f, "palm" if fits else "hand_edge",
        moved=float(np.linalg.norm(point - ep.point)), fits=fits,
    )  # fmt: skip


def _separate_feet(anchors: list[RobotAnchor], robot: RobotDims, scene: ParkourScene, spec: AnchorSpec) -> None:
    """Move two foot anchors that are held at the same time on one patch apart, so the feet keep their clearance.

    The feet need ``separation`` across them or a sole's length along them (an ellipse). The later anchor is moved
    out along the line between the two; where its footprint then leaves the patch (two feet side by side on a
    beam), both are moved by half, then by as much of that as fits. Where the patch is too narrow for the two
    soles, they are moved apart across it all the same, as long as the middle of each sole stays on the patch: the
    feet stand where the human's do along the beam, with their outer edges over its sides. Only when not even
    that fits the later one goes in front of or behind the other (a tandem stance). An anchor pair none of these
    fits is left as it is; the solver's self-collision rows then keep the feet apart and off their anchors."""
    feet = sorted((a for a in anchors if a.effector < 2), key=lambda a: a.start)
    d = robot.effectors[0]
    need_w = d.width + spec.separation_gap if spec.separation is None else spec.separation
    gap = need_w - d.width
    need_l = d.length + 0.03
    shifts = sorted(np.arange(-0.1, 0.1001, 0.01), key=abs)

    def fits(an: RobotAnchor, point: np.ndarray, share: float = 1.0) -> bool:
        patch = scene.seg.patches[an.patch_id]
        off = share * robot.effectors[an.effector].plane_offsets()
        pts = point[None] + off[:, :1] * an.heading + off[:, 1:] * np.cross(an.normal, an.heading)
        return patch.kind == "wall" or bool(_bears(patch, scene.terrain, pts, -spec.footprint_margin).all())

    for i, b in enumerate(feet):
        for a in feet[:i]:
            if a.effector == b.effector or min(a.stop, b.stop) - max(a.start, b.start) <= 0:
                continue
            if a.patch_id != b.patch_id:
                continue
            patch = scene.seg.patches[b.patch_id]
            f = _unit(a.heading + b.heading) if np.linalg.norm(a.heading + b.heading) > 0.5 else a.heading
            lat = np.cross(a.normal, f)
            r = b.point - a.point
            x, y = float(r @ f) / need_l, float(r @ lat) / need_w
            m = np.hypot(x, y)
            if m >= 1.0:
                continue
            # the left foot goes to the left of the right foot when they coincide
            if m < 1e-6:
                x, y, m = 0.0, (1.0 if b.effector == 0 else -1.0), 1.0
            move = (1.0 / m - 1.0) * (x * need_l * f + y * need_w * lat)
            ahead = 1.0 if r @ f >= 0 else -1.0
            side = 0.5 * (r @ lat) * lat
            front = a.point + ahead * need_l * f + side - b.point
            back = a.point - ahead * need_l * f + side - b.point
            none = np.zeros(3)
            # in full, shared, then shared in part (the feet then rest against each other, a little off their
            # anchors), and only when not even half of it fits one behind the other
            options = [(move, none), (0.5 * move, -0.5 * move)]
            options += [(0.5 * k * move, -0.5 * k * move) for k in (0.9, 0.8, 0.7, 0.6, 0.5)]
            # over the sides of the patch: across, the two a sole's width and the gap apart, about their middle
            # or as near to it as the patch is; along, each where it is
            sgn = 1.0 if r @ lat >= 0 else -1.0
            half = 0.5 * (r @ lat)
            # (with less of the gap between them where the patch is narrower still)
            over = [
                ((sgn * 0.5 * w - half + c) * lat, (half - sgn * 0.5 * w + c) * lat)
                for w in (need_w, need_w - 0.25 * gap, need_w - 0.5 * gap)
                for c in shifts
            ]
            tandem = [(front, none), (back, none), (front - side, none), (back - side, none)]  # in line too
            tries = [(o, 1.0) for o in options] + [(o, 0.25) for o in over] + [(o, 1.0) for o in tandem]
            # two feet the human has side by side, which the clamping into a narrow patch has put in line (both
            # on a beam's centre line): across first, so that neither is pushed along the patch
            assert b.source is not None and a.source is not None
            rh = b.source - a.source
            if abs(rh @ lat) > abs(rh @ f) and abs(r @ lat) < abs(r @ f):
                sgn = 1.0 if rh @ lat >= 0 else -1.0
                over = [
                    ((sgn * 0.5 * w - half + c) * lat, (half - sgn * 0.5 * w + c) * lat)
                    for w in (need_w, need_w - 0.25 * gap, need_w - 0.5 * gap)
                    for c in shifts
                ]
                tries = [(o, 1.0) for o in over[: len(shifts)]] + [(o, 0.25) for o in over] + tries
            for (mb, ma), share in tries:
                nb, na = patch.project(b.point + mb), patch.project(a.point + ma)
                is_over = share < 1.0
                if fits(b, nb, share) and (not ma.any() or fits(a, na, share)):
                    b.moved += float(np.linalg.norm(nb - b.point))
                    a.moved += float(np.linalg.norm(na - a.point))
                    b.point, a.point = nb, na
                    if is_over:
                        b.fits = fits(b, nb)
                        a.fits = fits(a, na)
                    break
            else:
                b.fits = False  # crowded: reported with the anchors that do not fit


def plan_anchors(scene: ParkourScene, robot: RobotDims, spec: AnchorSpec) -> list[RobotAnchor]:
    """The robot's anchors of the scene's episodes (module docstring)."""
    from emr.tasks.parkour.scene import _PARENT

    grid = _offset_grid(spec.search, spec.search_step)
    out: list[RobotAnchor] = []
    last: dict[int, RobotAnchor] = {}
    for ep in scene.episodes:
        dims = robot.effectors[ep.effector]
        name = EFFECTOR_NAMES[ep.effector]
        trim = 2 if ep.stop - ep.start > 5 else 0
        sl = slice(ep.start + trim, ep.stop - trim)
        top = name.replace("foot", "thigh") if ep.effector < 2 else _PARENT[name]  # a leg: to the hip
        up = _unit(np.median(scene.joint(top)[sl] - scene.joint(name)[sl], axis=0))
        if ep.effector < 2:
            # the runner's pelvis heading over the contact (from the hips and the spine, as the pelvis frames)
            left = np.median(scene.joint("left_thigh")[sl] - scene.joint("right_thigh")[sl], axis=0)
            spine = np.median(scene.joint("torso")[sl] - scene.joint("pelvis")[sl], axis=0)
            pel_f = np.cross(left, spine)
            pel_f = _unit(pel_f) if np.linalg.norm(pel_f) > 1e-9 else None
            an = _place_foot(ep, scene, dims, robot, up, spec, grid, pel_f)
        else:
            # a stub hand bears on its far end where the forearm stands on the surface (within 45 deg of its
            # normal), else on its side; a contact that goes on from the last one keeps that one's face
            faces = robot.faces[ep.effector] if robot.faces else (dims,)
            prev = last.get(ep.effector)
            if prev is not None and ep.start - prev.stop <= 2:
                face = prev.face
            else:
                face = int(len(faces) > 1 and float(up @ ep.normal) > np.cos(np.radians(45.0)))
            an = _place_hand(ep, scene, faces[face], spec, grid)
            an.face = face
            last[ep.effector] = an
        # the height the effector comes down from in the approach: the human's own, bounded
        an.source = np.array(ep.point, dtype=np.float64)
        a0 = max(ep.start - 6, 0)
        h = float((scene.joint(name)[a0] - an.point) @ an.normal) - (scene.ankle_height * scene.terrain_scale)
        an.lift = float(np.clip(h, 0.02, 0.12))
        out.append(an)
    _separate_feet(out, robot, scene, spec)
    for an in out:
        _approach_path(an, scene, robot.effectors[an.effector], spec)
    return out


def _approach_path(an: RobotAnchor, scene: ParkourScene, dims: EffectorDims, spec: AnchorSpec) -> None:
    """The way an effector comes to its anchor (V6: the human's own way, shifted onto the anchor), over the
    ``spec.approach`` frames before the contact:

    * ``an.approach [n, 3]``: per frame the human ankle's / wrist's offset along the patch from where it is at the
      touch-down (at most ``approach_reach``);
    * ``an.approach_height [n]``: its height above that point along the patch normal (not below the patch);
    * ``an.shift [3]``: the anchor's offset along the patch from the human's own contact point, which
      :func:`contact_targets` brings in along the approach's envelope (the effector starts on the human's way and
      ends on the anchor, with no pull towards it in mid-air);
    * ``an.clearance [n]``: the height above the patch plane the sole keeps there, the terrain under the footprint
      plus ``spec.clear`` (a foot pulled straight to an anchor in a notch runs into the notch's side and stays
      outside; the human's foot comes over the side and down);
    * ``an.approach_gate [n]``: how far the human's limb (ankle to hip, wrist to elbow) points away from the patch,
      ``max(cos, 0)^2`` of its angle with the patch normal: 1 for a limb that comes down onto the patch, 0 for one
      upside down (a foot over the head in a flip), whose heading and face are left free;
    * ``an.depart [m, 3]`` / ``an.depart_height [m]``: the way out after the contact (the release), the human's
      offsets from where it is at the contact's last frame, along the patch and above it."""
    from emr.tasks.parkour.scene import _PARENT

    a0 = max(an.start - int(spec.approach), 0)
    if an.start - a0 < 1 or scene.seg.patches[an.patch_id].kind == "wall":
        return
    n = an.normal
    joint = scene.joint(an.name)
    path = joint[a0 : an.start] - joint[an.start]
    an.approach_height = np.maximum(path @ n, 0.0)
    top = an.name.replace("foot", "thigh") if an.effector < 2 else _PARENT[an.name]
    limb = scene.joint(top)[a0 : an.start] - joint[a0 : an.start]
    cos = (limb @ n) / np.maximum(np.linalg.norm(limb, axis=-1), 1e-9)
    an.approach_gate = np.maximum(cos, 0.0) ** 2
    path = path - (path @ n)[:, None] * n
    size = np.linalg.norm(path, axis=-1, keepdims=True)
    path = path * np.minimum(1.0, spec.approach_reach / np.maximum(size, 1e-9))
    src = an.point if an.source is None else np.asarray(an.source, dtype=np.float64)
    shift = an.point - src
    an.shift = shift - (shift @ n) * n
    off = dims.plane_offsets()
    lat = np.cross(n, an.heading)
    pts = (an.point + path)[:, None, :] + off[None, :, :1] * an.heading + off[None, :, 1:] * lat  # [n, 5, 3]
    surf = scene.terrain.height(pts.reshape(-1, 3)[:, :2]).reshape(pts.shape[:2])
    rise = ((surf - pts[..., 2]) * n[2]).max(axis=1)
    an.approach = path
    an.clearance = np.where(rise > 0.01, rise + spec.clear, 0.0)
    # the way out (the release): the human's offsets from where it leaves, along the patch and above it
    b1 = min(an.stop + int(spec.approach), len(joint))
    if b1 > an.stop:
        out_path = joint[an.stop : b1] - joint[an.stop - 1]
        an.depart_height = np.maximum(out_path @ n, 0.0)
        out_path = out_path - (out_path @ n)[:, None] * n
        size = np.linalg.norm(out_path, axis=-1, keepdims=True)
        an.depart = out_path * np.minimum(1.0, spec.approach_reach / np.maximum(size, 1e-9))


def _smooth_shift(target: np.ndarray, weight: np.ndarray, lam: np.ndarray, mu: float) -> np.ndarray:
    """``argmin sum_t weight_t |x_t - target_t|^2 + sum_t lam_t |x_{t-1} - 2 x_t + x_{t+1}|^2 + mu |x_t|^2`` per
    coordinate (pentadiagonal, one banded solve)."""
    from scipy.linalg import solveh_banded

    t = len(target)
    if t < 3:
        return target * (weight / (weight + mu))[:, None]
    ab = np.zeros((3, t))
    ab[0] = weight + mu
    for k in range(1, t - 1):  # second difference at k touches k-1, k, k+1 with (1, -2, 1)
        w = lam[k]
        ab[0, k - 1] += w
        ab[0, k] += 4 * w
        ab[0, k + 1] += w
        ab[1, k - 1] += -2 * w
        ab[1, k] += -2 * w
        ab[2, k - 1] += w
    return solveh_banded(ab, weight[:, None] * target, lower=True)


def plan_root(
    scene: ParkourScene,
    anchors: list[RobotAnchor],
    robot: RobotDims,
    pelvis: np.ndarray,
    pelvis_rot: np.ndarray,
    trunk_rot: np.ndarray,
    spec: AnchorSpec,
    ramp: int = 6,
) -> AnchorPlan:
    """The root path shift (module docstring). ``pelvis [T, 3]``: the reference pelvis path (robot world),
    ``pelvis_rot`` / ``trunk_rot [T, 3, 3]``: the pelvis' and trunk's frames (columns forward, left, up)."""
    t_len = len(pelvis)
    # per frame the reach constraints: (offset of the hip / shoulder from the pelvis, target, limit)
    cons: list[list[tuple[np.ndarray, np.ndarray, float, int]]] = [[] for _ in range(t_len)]
    for k, an in enumerate(anchors):
        d = robot.effectors[an.effector]
        side = an.effector % 2
        for t in range(max(an.start - ramp // 2, 0), an.stop):
            if an.effector < 2:
                off = pelvis_rot[t] @ robot.hips[side]
                tgt = an.point + an.normal * d.height
                lim = spec.reach * robot.leg
            else:
                off = trunk_rot[t] @ robot.shoulders[side]
                tgt = an.point
                lim = spec.hand_reach * robot.arm + 0.7 * robot.hand_reach
            cons[t].append((off, tgt, lim, k))
    need = robot.pelvis_radius + spec.clearance

    def project(shift: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The least extra shift per frame that meets its constraints, and each anchor's worst gap at ``shift``."""
        extra = np.zeros((t_len, 3))
        gap = np.zeros(len(anchors))
        phi, grad = scene.terrain.sdf(pelvis + shift, window=3)
        for t in range(t_len):
            x = pelvis[t] + shift[t]
            for off, tgt, lim, k in cons[t]:
                gap[k] = max(gap[k], float(np.linalg.norm(tgt - (x + off))) - lim)
            for _ in range(3):
                for off, tgt, lim, _k in cons[t]:
                    r = tgt - (x + extra[t] + off)
                    dist = float(np.linalg.norm(r))
                    if dist > lim:
                        extra[t] += r * (1.0 - lim / dist)
            if phi[t] < need:
                extra[t] += grad[t] * (need - phi[t])
        return extra, gap

    shift = np.zeros((t_len, 3))
    lam = np.where(scene.flight, spec.smooth_flight, spec.smooth)
    weight = np.array([1.0 if c else 0.0 for c in cons]) + 1e-3
    target = np.zeros((t_len, 3))
    gap = np.zeros(len(anchors))
    for _ in range(max(spec.iterations, 1)):
        extra, gap = project(shift)
        target = target + extra
        norm = np.linalg.norm(target, axis=-1, keepdims=True)
        target = target * np.minimum(1.0, spec.max_shift / np.maximum(norm, 1e-12))
        shift = _smooth_shift(target, weight, lam, spec.decay)
    _, gap = project(shift)
    for k, an in enumerate(anchors):
        an.reach_gap = float(max(gap[k], 0.0))
        an.relaxed = bool(gap[k] > spec.relax_gap)
    stats = {
        "root_shift_max_mm": float(np.linalg.norm(shift, axis=-1).max() * 1e3),
        "relaxed": [f"{a.name}[{a.start},{a.stop})" for a in anchors if a.relaxed],
        "not_fitting": [f"{a.name}[{a.start},{a.stop})" for a in anchors if not a.fits],
    }
    return AnchorPlan(anchors, shift, stats)


def contact_targets(
    anchors: list[RobotAnchor], frames: int, ramp: int = 10, ramp_hand: int | None = None, release: int = 5
) -> dict[str, np.ndarray]:
    """Per-frame arrays of the contact rows (:mod:`.costs`, :mod:`.traj_opt`).

    The envelopes, each in [0, 1] and C2 in time (:func:`smootherstep`), so that no contact weight jumps between two
    frames (no snap onto a surface at touch-down, no drop at lift-off):

    * ``env_n [T, 4]``: the corners on the patch: rises over the ``ramp`` frames before a contact (``ramp_hand`` for a
      hand), 1 in it, and falls over the ``release`` frames after it (at most half the gap to the effector's next
      contact): the effector is held through the whole contact and leaves along the human's own way;
    * ``env_t [T, 4]``: the anchor in the plane: the square of the approach's rise (the foot keeps its own way until
      late), then as ``env_n``;
    * ``env_f [T, 4]``: the face turned to its bearing normal: rises over the first half of the approach (the
      effector comes down face first), then as ``env_n``;
    * ``env_y [T, 4]``: the heading: as ``env_t``. In the approach ``env_f`` and ``env_y`` are scaled by the
      anchor's ``approach_gate`` (free while the human's limb is upside down, as in a flip);
    * ``slip_w [T - 1, 4]``: per pair of frames of one contact the weight of its zero slip (1).

    The targets: ``point`` / ``normal`` / ``heading [T, 4, 3]``, ``sole_normal [T, 4, 3]`` (the anchor's bearing
    normal: :func:`feasible_sole`), ``corner_height [T, 4, 4]`` (the corners' heights above the plane: the anchor's
    own plus the approach / departure height), ``mask [T, 4, 4]`` (the mode's contact points). In the approach and
    the release the point and height follow the human ankle's / wrist's own way (:func:`_approach_path`; shifted
    onto the anchor as the approach rises). And as before ``on [T, 4]`` (in an episode), ``act [T, 4]`` (the
    approach's rise, 1 in an episode, the release's fall), ``height [T, 4]`` (the approach / departure height above
    the plane), ``scale [T, 4]`` (1, 0.25 for a relaxed anchor), ``index [T, 4]`` (the anchor's index, -1 without
    one)."""
    out = {
        "on": np.zeros((frames, 4), dtype=bool),
        "act": np.zeros((frames, 4)),
        "point": np.zeros((frames, 4, 3)),
        "normal": np.tile([0.0, 0.0, 1.0], (frames, 4, 1)),
        "sole_normal": np.tile([0.0, 0.0, 1.0], (frames, 4, 1)),
        "heading": np.tile([1.0, 0.0, 0.0], (frames, 4, 1)),
        "mask": np.ones((frames, 4, 4)),
        "height": np.zeros((frames, 4)),
        "corner_height": np.zeros((frames, 4, 4)),
        "scale": np.ones((frames, 4)),
        "index": np.full((frames, 4), -1, dtype=np.int64),
        "env_n": np.zeros((frames, 4)),
        "env_t": np.zeros((frames, 4)),
        "env_f": np.zeros((frames, 4)),
        "env_y": np.zeros((frames, 4)),
        "slip_w": np.zeros((max(frames - 1, 0), 4)),
    }
    order = sorted(enumerate(anchors), key=lambda ka: ka[1].start)
    next_start = {}
    for i, (k, an) in enumerate(order):
        later = [b.start for _, b in order[i + 1 :] if b.effector == an.effector]
        next_start[k] = min(later) if later else frames
    last_stop = [0, 0, 0, 0]
    for k, an in order:
        e = an.effector
        ramp_e = ramp if e < 2 or ramp_hand is None else ramp_hand
        a0 = max(an.start - ramp_e, last_stop[e])
        n_rel = int(max(min(int(release), (next_start[k] - an.stop) // 2, frames - an.stop), 0))
        sl = slice(a0, an.stop + n_rel)
        out["point"][sl, e], out["normal"][sl, e], out["heading"][sl, e] = an.point, an.normal, an.heading
        out["sole_normal"][sl, e] = an.normal if an.sole_normal is None else an.sole_normal
        out["mask"][sl, e] = MODE_MASK[an.mode]
        out["scale"][sl, e] = 0.25 if an.relaxed else 1.0
        out["index"][sl, e] = k
        out["on"][an.start : an.stop, e] = True
        out["act"][an.start : an.stop, e] = 1.0
        for key in ("env_n", "env_t", "env_f", "env_y"):  # the contact: full weight
            out[key][an.start : an.stop, e] = 1.0
        if an.stop - an.start > 1:
            out["slip_w"][an.start : an.stop - 1, e] = 1.0
        n = an.start - a0
        if n > 0:  # the approach
            x = (np.arange(n) + 1.0 + (ramp_e - n)) / (ramp_e + 1.0)
            rise = smootherstep(x)
            out["act"][a0 : an.start, e] = rise
            out["env_n"][a0 : an.start, e] = rise
            out["env_t"][a0 : an.start, e] = rise * rise
            out["env_f"][a0 : an.start, e] = smootherstep(2.0 * x)
            out["env_y"][a0 : an.start, e] = rise * rise
            out["height"][a0 : an.start, e] = (1.0 - rise) * an.lift
            if an.approach_gate is not None:  # face and heading free while the human's limb is upside down
                m = min(n, len(an.approach_gate))
                out["env_f"][an.start - m : an.start, e] *= an.approach_gate[-m:]
                out["env_y"][an.start - m : an.start, e] *= an.approach_gate[-m:]
            if an.approach is not None:  # the human's own way to the contact, shifted onto the anchor as it rises
                m = min(n, len(an.approach))
                left = (1.0 - rise[-m:])[:, None] * (np.zeros(3) if an.shift is None else an.shift)
                out["point"][an.start - m : an.start, e] = an.point + an.approach[-m:] - left
                if an.approach_height is not None:
                    out["height"][an.start - m : an.start, e] = an.approach_height[-m:]
                out["height"][an.start - m : an.start, e] = np.maximum(
                    out["height"][an.start - m : an.start, e], an.clearance[-m:]
                )
        if n_rel > 0:  # the release, after the contact: falling along the human's own way out
            fall = smootherstep(np.arange(n_rel, 0, -1) / (n_rel + 1.0))
            r = slice(an.stop, an.stop + n_rel)
            out["act"][r, e] = fall
            out["env_n"][r, e] = fall
            out["env_t"][r, e] = fall
            out["env_f"][r, e] = fall
            out["env_y"][r, e] = fall
            if an.depart is not None:
                m = min(n_rel, len(an.depart))
                out["point"][an.stop : an.stop + m, e] = an.point + an.depart[:m]
                out["height"][an.stop : an.stop + m, e] = an.depart_height[:m]
        heights = np.zeros(4) if an.corner_height is None else np.asarray(an.corner_height, dtype=np.float64)
        out["corner_height"][sl, e] = heights[None, :] + out["height"][sl, e][:, None]
        last_stop[e] = an.stop + n_rel
    return out


def swing_clearance(
    scene: ParkourScene, tg: dict[str, np.ndarray], robot: RobotDims, spec: AnchorSpec
) -> tuple[np.ndarray, np.ndarray]:
    """The height a foot in the air keeps: ``floor [T, 2]``, the least height of its sole's corners, and its
    weight ``[T, 2]`` in [0, 1] (0 in contact, fading over the approach).

    The scaled human's foot passes obstacles by little or, where the clip does not fit its terrain, through them;
    the robot's foot then arrives at their side and stays there, as the terrain rows only stop it. So the foot is
    asked to be above the terrain under the human ankle's way *ahead*: per frame the highest terrain within
    ``swing_radius`` of the ankle's position (the footprint) plus ``clear``, and of the
    ``swing_ahead`` frames to come the same less ``swing_climb`` per frame (what the foot can still climb then).
    Terrain more than ``swing_lift`` above the human's own ankle is beside the foot, not under it (the foot of a
    wall): there the terrain straight under the ankle counts, and the height asked is never more than
    ``swing_lift`` above the human's ankle. After a contact the weight comes back over ``swing_ahead`` frames."""
    from scipy.ndimage import maximum_filter

    hf = scene.terrain
    k = int(np.ceil(spec.swing_radius / hf.dx))
    i, j = np.mgrid[-k : k + 1, -k : k + 1]
    high = type(hf)(maximum_filter(hf.hf, footprint=(i * i + j * j) <= k * k, mode="nearest"), hf.min_point, hf.dx)
    t_len = len(tg["on"])
    floor = np.zeros((t_len, 2))
    weight = np.zeros((t_len, 2))
    for e in range(2):
        ankle = scene.joint(EFFECTOR_NAMES[e])
        top = ankle[:, 2] + spec.swing_lift - robot.effectors[e].height
        need = high.height(ankle[:, :2]) + spec.clear
        need = np.minimum(np.where(need > top, hf.height(ankle[:, :2]) + spec.clear, need), top)
        env = need.copy()
        for d in range(1, int(spec.swing_ahead) + 1):
            env[:-d] = np.maximum(env[:-d], need[d:] - d * spec.swing_climb)
        floor[:, e] = env
        since = np.full(t_len, float(spec.swing_ahead))  # frames since the last contact
        for t in range(t_len):
            since[t] = 0.0 if tg["on"][t, e] else (since[t - 1] + 1.0 if t else since[t])
        back = np.minimum(since / max(float(spec.swing_ahead), 1.0), 1.0)
        weight[:, e] = np.where(tg["on"][:, e], 0.0, (1.0 - tg["act"][:, e]) ** 2 * back**2)
    return floor, weight


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The ``[start, stop)`` runs of true values of a 1-D mask."""
    m = np.r_[False, np.asarray(mask, dtype=bool), False]
    edges = np.flatnonzero(m[1:] != m[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def taper_contacts(
    tg: dict[str, np.ndarray],
    root: np.ndarray,
    pelvis_rot: np.ndarray,
    trunk_rot: np.ndarray,
    robot: RobotDims,
    spec: AnchorSpec,
) -> None:
    """Ease the contacts off where the root path leaves them. ``tg``: :func:`contact_targets` (changed in place:
    ``scale``), ``root [T, 3]`` / ``pelvis_rot`` / ``trunk_rot [T, 3, 3]``: the planned root path.

    A contact at full weight that the limb cannot reach from the root path holds the body back until its last
    frame, and the body then covers the gap at once. So per frame the weight of a contact falls from 1 at a hip
    to ankle (shoulder to hand) distance of the limb's length to ``spec.hang_scale`` at ``1 + spec.reach_gate``
    times it; within an episode the weight is smoothed over five frames (after a running minimum over three), and
    over the last ``spec.release`` frames of every episode it falls further (to 0.3 on the last), so that no
    contact goes from full weight to none in one frame."""
    t_len = len(root)
    on = tg["on"]
    for e in range(4):
        d = robot.effectors[e]
        if e < 2:
            origin = root + np.einsum("tab,b->ta", pelvis_rot, robot.hips[e])
            limb = robot.leg
        else:
            origin = root + np.einsum("tab,b->ta", trunk_rot, robot.shoulders[e - 2])
            limb = robot.arm + float(np.linalg.norm(d.center))  # to the centre of the bearing face, past the wrist
        target = tg["point"][:, e] + tg["normal"][:, e] * d.height
        dist = np.linalg.norm(origin - target, axis=-1)
        gate = np.ones(t_len)
        if spec.reach_gate > 0:
            x = np.clip((dist / limb - 1.0) / spec.reach_gate, 0.0, 1.0)
            gate = 1.0 - (1.0 - spec.hang_scale) * x * x * (3.0 - 2.0 * x)
        for a, b in _runs(on[:, e]):
            g = gate[a:b]
            if len(g) >= 3:
                g = np.minimum(np.minimum(g, np.r_[g[1:], g[-1]]), np.r_[g[0], g[:-1]])
                pad = np.r_[g[0], g[0], g, g[-1], g[-1]]
                g = np.convolve(pad, np.full(5, 0.2), mode="valid")
            n_rel = min(int(spec.release), b - a - 1)
            if n_rel > 0:
                g = g.copy()
                g[-n_rel:] *= np.linspace(1.0, 0.3, n_rel + 1)[1:]
            tg["scale"][a:b, e] = np.minimum(tg["scale"][a:b, e], g)


def hanging_feet(
    tg: dict[str, np.ndarray], root: np.ndarray, pelvis_rot: np.ndarray, robot: RobotDims, spec: AnchorSpec
) -> None:
    """Weaken the foot contacts the body hangs from. ``tg``: :func:`contact_targets` (changed in place), ``root
    [T, 3]`` / ``pelvis_rot [T, 3, 3]``: the planned root path.

    A foot bears on its sole only from above. Where the hip is at or below its foot's plane (within a tenth of
    the leg: a foot hooked on a wall top while the body climbs or hangs), the rows of that contact are weakened to
    ``spec.hang_scale`` and its facing and heading rows are dropped (``tg["flat"] [T, 4]`` is 0 there): the body
    follows the root path and the foot stays near its anchor as far as the leg reaches. (Hands are left alone:
    released, the body had nothing to hang from and fell behind further.)"""
    tg["flat"] = np.ones(tg["on"].shape)
    for e in (0, 1):
        d = robot.effectors[e]
        for t in np.flatnonzero(tg["on"][:, e]):
            n = tg["normal"][t, e]
            v = root[t] + pelvis_rot[t] @ robot.hips[e] - (tg["point"][t, e] + n * d.height)
            if float(v @ n) < 0.1 * robot.leg:
                tg["scale"][t, e] = min(tg["scale"][t, e], spec.hang_scale)
                tg["flat"][t, e] = 0.0


__all__ = [
    "MODE_MASK",
    "AnchorPlan",
    "EffectorDims",
    "RobotAnchor",
    "RobotDims",
    "ankle_gap",
    "contact_targets",
    "feasible_sole",
    "leg_roll",
    "smootherstep",
    "swing_clearance",
    "plan_anchors",
    "plan_root",
    "hanging_feet",
    "taper_contacts",
]
