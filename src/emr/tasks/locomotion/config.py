"""JSON IK configs of the locomotion task (``configs/locomotion/<human>_to_<robot>.json``).

One config per (human model, robot) pair, GMR style. It holds everything the frax differential IK
needs besides the robot model:

``frames``
    The tracked robot links, each with the human joint it follows (``human``; ``human_rot`` when
    the rotation comes from another joint, e.g. the ankle position with the toe orientation),
    position / rotation weights, how its target position is scaled (``position``, below) and a
    rotation offset ``rot_offset_wxyz``: the target link rotation is ``R_human @ R_offset``.
    Exactly one frame tracks the robot's root link.
``scaling``
    One uniform scale ``s`` per subject: the robot's leg plus upper-body chain length over the
    human's rest-pose leg plus upper-body length (``leg`` / ``upper`` chains of robot links and human
    joints, each averaged over its listed chains; a chain point given as a list is the mean of those
    points). Target positions: ``hc`` is the mean of the ``hip_center`` human joints;
    ``position = "upper"`` -> ``s * hc + s * (p - hc)``; ``"leg"`` -> ``s * p``; ``"root"`` -> ``s * hc
    + R_target @ root_offset``, with ``root_offset`` the robot's root link origin relative to the mean
    of the ``robot_hip_center`` links in the root frame, at the robot's zero pose.
``floor``
    All targets drop by ``dz = s * (h_ankle + floor_z) - robot.ankle_height`` so that the feet meet
    the floor, with ``h_ankle`` the subject's rest-pose ankle height above the sole (mean over
    ``human_ankles``). ``constraint`` keeps the robot's collision spheres ``margin`` above z = 0 with
    a CBF of gain ``gain`` (``max_rows``: only that many lowest spheres per step; null: all). With
    ``link_points`` (default true), a link for which the sphere set lists ``floor_points`` (feet,
    ``scripts/setup/fit_collision_spheres.py``: hull vertices that bound the true foot geometry from
    below) is kept above the floor by those points instead of its spheres. ``body_points`` (the registered
    configs set it; off when absent or not ``enabled``) does the same for the other links:
    ``{"source": "config:robots/collision/<robot>_floor_points.yml", "rows_per_link": 4}``
    (``scripts/setup/fit_floor_points.py``: support points
    of each link's render geometry, the evaluation geometry plus its visual meshes, e.g. G1's rubber hands);
    every link of the file is kept above the floor by its ``rows_per_link`` lowest points per step instead of
    its spheres.
``gain``, ``joint_limits``, ``damping``
    Tracking gain (1/s); joint-limit CBF gain and per-joint limit overrides (rad); joint speed
    limits: the robot's (URDF) unless ``velocity_overrides`` (rad/s per joint) say otherwise, bounding
    each frame (every IK step of a frame integrates the frame time, so each step gets the limit
    divided by ``steps_per_frame``); velocity damping, a default plus named joint groups.
``self_collision``
    Rows kept per step, CBF gain and margin; used when self-collision avoidance is switched on.
    ``selection = "spheres"`` (frax's ``SelfCollisionConstraint``) keeps the ``max_rows`` closest
    sphere pairs; ``"links"`` keeps, for the ``max_rows`` closest link pairs, each one's closest
    sphere pair (one row per link pair, cheaper for dense fitted sphere sets). ``extra_pairs``:
    link pairs added to the sphere set's pairs for the solve (pairs a fitted set drops because
    their spheres overlap at the zero pose). ``zero_pose_clearance`` (``"links"`` only): each sphere
    pair keeps ``min(margin, d0)`` instead of ``margin``, with ``d0`` its signed distance at the zero
    pose, so pairs that overlap there may not overlap more than they do at the zero pose.
    ``penalty``: elastic relaxation penalty of the rows (default frax's). ``pairs_per_link``
    (selection ``"links"``, default 1): sphere-pair rows kept per selected link pair, its closest
    ones, for the ``multi_links`` closest link pairs (default: all selected); the others keep one.
    ``"capsules"`` (the registered configs' selection; needs ``capsules``, e.g.
    ``"config:robots/collision/unitree_g1_capsules.yml"``, ``scripts/setup/fit_collision_capsules.py``): one or
    two capsules per link instead of the spheres, the ``max_rows`` closest capsule pairs of the same link pairs
    (closed-form segment distances); ``zero_pose_clearance`` works per capsule pair (a zero-pose overlap is kept
    only for links whose spheres overlap there too; else the capsules may touch, not overlap), ``pairs_per_link`` /
    ``multi_links`` do not apply. ``correction_steps`` (``"capsules"``, default 2; 0: off) / ``correction_tol``
    (m, default 5e-4): extra IK steps after a frame's steps while a capsule pair still overlaps past ``tol`` (the
    rows are linear in the pose, so a fast approach can end a frame inside the other capsule); the step holds the
    tracked links where they are and integrates ``1 / gain``, so the rows close the overlap.
``smoothing``
    Zero-phase Gaussian smoothing (s) of the tracked human rotations / positions before the solve
    (offline only).
``solver``
    QP tolerance, first-frame convergence settings, the bucket that clip lengths are padded to for
    compilation, and ``steps_per_frame``: differential-IK steps per frame (frax: 1; a second step
    on the same frame reduces the CBFs' one-step linearization error at about twice the cost).
``base`` / ``joint_map``
    A config may derive from another one: ``base`` names it (relative to the config root, e.g.
    ``"locomotion/smplx_to_unitree_g1.json"``), every other top-level key replaces the base's key
    of the same name, and ``joint_map`` renames the human joints throughout (frames ``human`` /
    ``human_rot``, scaling ``hip_center`` and ``leg`` / ``upper`` human chains, floor
    ``human_ankles``, contact ``ankles`` / ``toes``, arm chains and calibrated bones). For a body
    model with the same canonical frame and zero pose as the base's (SOMA and SMPL-X: T-pose, frames
    along x left / y up / z forward) the rotation offsets carry over unchanged.
``arm_frames``
    Off unless ``enabled``. For each ``chains`` entry ``[shoulder, elbow, wrist]`` (human joints) the
    rotation targets of the frames that track the shoulder and the elbow are rebuilt from the arm's
    bone directions and elbow plane (:mod:`~emr.tasks.locomotion.arms`), so
    the upper arm and forearm differ by a hinge rotation as on the robot; the hand keeps its joint
    rotation. ``forward`` is the body's forward axis in the shoulder's rest frame (default +z, SMPL-X
    and SOMA), ``blend_deg`` the elbow bend below which the hinge axis blends into the shoulder
    rotation's own (default 20).
``rest_calibration``
    Off unless ``enabled``; needs ``arm_frames``. The rotation offsets assume that the body model's
    zero pose is the canonical T-pose (arms level along x). SOMA's is; SMPL-X's template is not (its
    upper arms hang below level and its forearms are slightly bent). ``bones`` maps the shoulder of an
    ``arm_frames`` chain to ``[elbow, [x, y, z]]``: the canonical direction the offsets assume for the
    upper-arm bone. The arm frames of that chain are then built on this direction and the subject's
    rest bones (the forearm direction is the rest forearm bone carried by the elbow rotation), so the
    subject's rest arm counts as the canonical straight arm, as SOMA's does.
``contact_lock``
    Human foot contacts and the no-slip stance task (offline only; off unless ``enabled``). The human
    feet are labelled in contact where the ankle or toe joint is within ``height_margin`` of the
    clip's floor level for that joint (``floor_percentile`` over both feet and all frames) and slower
    than ``speed_thresh`` (m/s); contacts shorter than ``min_frames`` frames are dropped.
    The stance task is built when ``no_slip_weight > 0`` or ``plant_weight > 0`` (either alone builds
    it; both 0: no stance task). ``no_slip_weight`` (0: no no-slip rows) gives it rows that hold each
    robot foot's bearing area while its human foot is in contact: the horizontal velocity of the
    weighted mean of the foot's floor points is driven to zero, each point weighted by
    ``exp(-(z - z_lowest) / no_slip_sigma)`` normalised over the foot.
    The foot may still turn about the vertical through that area (a foot pivoting on the ball at
    push-off). The weight stays full to the end of each contact and ramps down over ``blend_frames``
    frames after it. Needs floor points on the feet (one floor-point link per human foot; a sphere
    set without floor points leaves the task out, with a warning); ``no_slip_points`` (0: all) keeps
    that many per foot, by farthest-point sampling.
    ``plant_weight`` (0: no plant rows; also with ``no_slip_weight`` 0): the same task draws the
    bearing points (same weights) to the height ``plant_margin`` (default the floor margin) with gain
    ``plant_gain`` (default ``gain``), so that a foot whose human foot is in contact stays on the
    floor, e.g. when the human stands on tiptoe higher than the robot's ankle can follow;
    ``plant_sigma`` (default ``no_slip_sigma``) is the height scale of its point weights.
    ``speed_fade`` (m/s, default 0.3; 0 turns it off, the v0.1.9 behaviour) gates the stance weights at
    push-off: from the slowest frame of a contact on, the weight falls smoothly to 0 as the human foot's slower
    contact point speeds up from ``speed_thresh - speed_fade`` to ``speed_thresh``. The stance rows otherwise hold the
    foot while the human foot already rolls forward, and the tracking task makes up the lag in one or two frames after
    the label ends (a twitch at lift-off). HOI pins it to 0 (``tasks/hoi/config.py``).
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths

POSITION_MODES: tuple[str, ...] = ("upper", "leg", "root")
SELF_COLLISION_SELECTIONS: tuple[str, ...] = ("spheres", "links", "capsules")
ChainPoint = str | tuple[str, ...]


def _point(p: Any) -> ChainPoint:
    return tuple(p) if isinstance(p, (list, tuple)) else str(p)


@dataclass(frozen=True)
class FrameSpec:
    """One tracked robot link."""

    robot: str
    human: str
    pos_weight: float
    rot_weight: float
    position: str = "upper"
    rot_offset_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    human_rot: str | None = None
    local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def rot_joint(self) -> str:
        return self.human_rot if self.human_rot is not None else self.human

    def rot_offset_matrix(self) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        return Rotation.from_quat(np.asarray(self.rot_offset_wxyz, dtype=float), scalar_first=True).as_matrix()

    def local_transform(self) -> np.ndarray:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, 3] = self.local_offset
        return tf


@dataclass(frozen=True)
class ChainSpec:
    """Robot link chains and human joint chains whose mean lengths give a scale."""

    robot: tuple[tuple[ChainPoint, ...], ...]
    human: tuple[tuple[ChainPoint, ...], ...]


@dataclass(frozen=True)
class ScalingSpec:
    """Uniform per-subject scale from the ``leg`` and ``upper`` chains (see the module docstring)."""

    leg: ChainSpec
    upper: ChainSpec
    hip_center: tuple[str, ...] = ("left_hip", "right_hip")
    robot_hip_center: tuple[str, ...] = ()


@dataclass(frozen=True)
class FloorSpec:
    """Floor settings of a locomotion config (``floor``): the human ankles and the floor constraint."""

    human_ankles: tuple[str, ...] = ("left_ankle", "right_ankle")
    constraint: bool = True
    gain: float = 30.0
    margin: float = 0.0
    max_rows: int | None = None
    link_points: bool = True
    point_max_rows: int | None = None  # foot floor points: keep only this many lowest per step (None: all; ablation)
    body_points: str | None = None  # floor points of the other links (source; None: their spheres)
    body_rows_per_link: int = 4  # floor rows per link: its lowest points each step


@dataclass(frozen=True)
class SelfCollisionSpec:
    """Self-collision settings of a locomotion config (``self_collision``)."""

    max_rows: int | None = 64
    gain: float = 30.0
    margin: float = 0.0
    selection: str = "spheres"
    extra_pairs: tuple[tuple[str, str], ...] = ()
    zero_pose_clearance: bool = False
    penalty: float | None = None  # elastic relaxation penalty of the rows (None: frax's default)
    pairs_per_link: int = 1  # selection "links": closest sphere pairs kept per selected link pair
    multi_links: int | None = None  # ... for this many closest link pairs (None: all selected)
    capsules: str | None = None  # selection "capsules": source of the capsule YAML
    # selection "capsules": up to correction_steps extra IK steps after a frame's steps while a capsule pair still
    # overlaps by more than correction_tol (m, past its margin). The CBF rows are linear in the pose, so a fast
    # approach can end a frame inside the other capsule although every IK step met its row; the extra step keeps the
    # constraints and the stance terms, drops the tracking pull and integrates 1 / gain, so the rows close the overlap
    # (0: off). A step is itself linear in the pose: on a deep overlap it can leave a residual past correction_tol,
    # which the second step closes (it runs only then)
    correction_steps: int = 2
    correction_tol: float = 5e-4


@dataclass(frozen=True)
class SolverSpec:
    """Solver settings of a locomotion config (``solver``)."""

    solver_tol: float = 1e-5
    converge_max_iters: int = 300
    converge_tol: float = 1e-3
    bucket: int = 1024
    steps_per_frame: int = 1
    # root velocity smoothing on the root translation only, weight * |v_root - v_ref|^2 per IK step (0: off): v_ref is
    # the root target's velocity in a frame's first IK step and 0 in the later (correction) steps, so the root's
    # deviation from its target decays first-order (no overshoot, the human's own motion passes)
    root_smooth_weight: float = 0.0
    # SCA-local acceleration smoothing (0: off): near a capsule pair (clearance h below sca_smooth_near, m) the joints
    # of its two chains get sca_smooth_weight * clip(1 - h / near, 0, 1) * |v - v_prev|^2 (v_prev: the same IK step's
    # velocity in the previous frame), held for a few frames by sca_smooth_decay per frame.
    # It needs the capsule self-collision pairs and is left out without them (self-collision off).
    sca_smooth_weight: float = 0.0
    sca_smooth_near: float = 0.01
    sca_smooth_decay: float = 0.85
    # near-cap acceleration smoothing (0: off): a joint whose speed in an IK step of the previous frame reached
    # cap_smooth_near of its velocity limit is active by clip((|v| / v_max - near) / (1 - near), 0, 1); its kinematic
    # chain (ancestors and descendants) gets cap_smooth_weight * activity * |v - v_prev|^2 and the root translation
    # cap_smooth_root_weight * (the largest activity) * |v - v_prev|^2, held for a few frames by cap_smooth_decay per
    # frame. A joint pinned at its cap then eases into and out of it, and the base does not jump to make up the lag.
    cap_smooth_weight: float = 0.0
    cap_smooth_root_weight: float = 0.0
    cap_smooth_near: float = 0.9
    cap_smooth_decay: float = 0.85
    # tracking-error inertia (0: off, frax's one-frame catch-up, the tracking gain times dt being 1): each frame's
    # FrameTask targets keep this share of the tracking error each tracked link had at the end of the frame before
    # (the targets move with the human by their own motion, and the error left over decays by this factor per frame),
    # with the task weights scaled by 1 / sqrt(1 - share) so that a steady error pulls exactly as before. A link held
    # back by a constraint (a self-collision pair, a joint at its speed cap, the stance ramp) then catches up over a
    # few frames instead of in the frame it is let go. The links of a stance leg and the root (the frames on the chain
    # from the root to a foot) keep only lag_keep * (1 - the foot's contact weight): a planted foot's chain is moved
    # by the stance rows, not by the catch-up of an earlier error. The registered configs use 0.5 (the error halves
    # each frame)
    lag_keep: float = 0.0


@dataclass(frozen=True)
class ArmFramesSpec:
    """Upper-arm and forearm rotation targets from the bones and the elbow plane (``arm_frames``)."""

    enabled: bool = False
    chains: tuple[tuple[str, str, str], ...] = (
        ("left_shoulder", "left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow", "right_wrist"),
    )
    forward: tuple[float, float, float] = (0.0, 0.0, 1.0)
    blend_deg: float = 20.0


@dataclass(frozen=True)
class RestCalibrationSpec:
    """Rest-pose calibration of the arm frames (``rest_calibration``)."""

    enabled: bool = False
    # arm_frames shoulder -> (elbow, canonical direction of the upper-arm bone shoulder -> elbow)
    bones: dict[str, tuple[str, tuple[float, float, float]]] = field(default_factory=dict)


@dataclass(frozen=True)
class ContactLockSpec:
    """Foot contact lock settings of a locomotion config (``contact_lock``)."""

    enabled: bool = False
    ankles: tuple[str, ...] = ("left_ankle", "right_ankle")
    toes: tuple[str, ...] = ("left_foot", "right_foot")
    height_margin: float = 0.03
    speed_thresh: float = 0.3
    floor_percentile: float = 5.0
    min_frames: int = 3
    blend_frames: int = 3
    ramp_in_frames: int = 0  # cosine ramp up over the first frames of each contact (0: full weight at once)
    # stance target lock: in each contact the ankle position targets hold their horizontal position (the anchor: the
    # contact's mean) instead of drifting with the human ankle: the anchor's offset from the ankle is faded in over the
    # target_lock_frames frames before the contact and out over those after it (0: off), and over the first / last
    # target_lock_settle frames of the contact the target still follows the ankle, fading out / in, so it comes to
    # rest and leaves with continuous velocity (see LocomotionRetargeter.lock_stance_targets). The registered G1 / H2
    # configs use it together with the no-slip rows (no_slip_weight 200) and the plant rows.
    target_lock_frames: int = 0
    target_lock_settle: int = 3
    # push-off speed gate of the stance weights (m/s; 0: off, the v0.1.9 behaviour): from a contact's slowest frame
    # on, its weight falls (smoothstep) from 1 to 0 as the human foot's slower contact point speeds up from
    # speed_thresh - speed_fade to speed_thresh, so a foot pushing off is let go as it starts to move instead of being
    # held to the label's end and snapping after it (see LocomotionRetargeter.contact_gate). HOI pins it to 0.
    # push-off speed gate of the stance weights (m/s; 0: off, the v0.1.9 behaviour): from a contact's slowest frame
    # on, its weight falls (smoothstep) from 1 to 0 as the human foot's slower contact point speeds up from
    # speed_thresh - speed_fade to speed_thresh, so a foot pushing off is let go as it starts to move instead of being
    # held to the label's end and snapping after it (see LocomotionRetargeter.contact_gate)
    speed_fade: float = 0.3
    no_slip_weight: float = 0.0
    no_slip_sigma: float = 0.01
    no_slip_points: int = 0
    plant_weight: float = 0.0
    plant_gain: float | None = None
    plant_margin: float | None = None
    plant_sigma: float | None = None


def _body_points(bp: Any) -> dict[str, Any]:
    """``FloorSpec`` fields of ``floor.constraint.body_points`` (None or ``enabled: false``: off)."""
    if bp is None or not bp.get("enabled", True):
        return {}
    msg = "floor.constraint.body_points needs a 'source' and rows_per_link >= 1"
    if not isinstance(bp.get("source"), str):
        raise ValueError(msg)
    rows = int(bp.get("rows_per_link", 4))
    if rows < 1:
        raise ValueError(msg)
    return {"body_points": bp["source"], "body_rows_per_link": rows}


@dataclass(frozen=True)
class LocomotionConfig:
    """A parsed locomotion IK config (see the module docstring)."""

    name: str
    human_model: str
    robot: str
    frames: tuple[FrameSpec, ...]
    scaling: ScalingSpec
    floor: FloorSpec
    gain: float = 30.0
    joint_limit_gain: float = 10.0
    joint_limit_overrides: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_velocity_overrides: dict[str, float] = field(default_factory=dict)
    damping: float = 10.0
    damping_groups: dict[str, tuple[tuple[str, ...], float]] = field(default_factory=dict)
    self_collision: SelfCollisionSpec = SelfCollisionSpec()
    sigma_rot: float = 0.0
    sigma_pos: float = 0.0
    solver: SolverSpec = SolverSpec()
    contact_lock: ContactLockSpec = ContactLockSpec()
    arm_frames: ArmFramesSpec = ArmFramesSpec()
    rest_calibration: RestCalibrationSpec = RestCalibrationSpec()
    description: str = ""
    path: str | None = None  # relative to the config root

    @property
    def root_frame(self) -> int:
        return next(i for i, f in enumerate(self.frames) if f.position == "root")

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> LocomotionConfig:
        frames = tuple(
            FrameSpec(
                f["robot"],
                f["human"],
                float(f["pos_weight"]),
                float(f["rot_weight"]),
                f.get("position", "upper"),
                tuple(float(x) for x in f.get("rot_offset_wxyz", (1, 0, 0, 0))),
                f.get("human_rot"),
            )
            for f in data["frames"]
        )
        for f in frames:
            if f.position not in POSITION_MODES or abs(np.linalg.norm(f.rot_offset_wxyz) - 1.0) > 1e-6:
                raise ValueError(
                    f"frame {f.robot}: position must be in {POSITION_MODES} and rot_offset_wxyz a unit quaternion"
                )
        if sum(f.position == "root" for f in frames) != 1 or len({f.robot for f in frames}) != len(frames):
            raise ValueError("exactly one frame must use position 'root' and no robot link may be tracked twice")
        s = data.get("scaling", {})
        if s.get("leg") is None or s.get("upper") is None or not s.get("robot_hip_center"):
            raise ValueError("scaling needs 'leg', 'upper' chains and 'robot_hip_center'")
        scaling = ScalingSpec(
            *(
                ChainSpec(
                    tuple(tuple(_point(p) for p in c) for c in d["robot"]),
                    tuple(tuple(_point(p) for p in c) for c in d["human"]),
                )
                for d in (s["leg"], s["upper"])
            ),
            tuple(s.get("hip_center", ("left_hip", "right_hip"))),
            tuple(s["robot_hip_center"]),
        )
        fl = data.get("floor", {})
        con = data.get("floor", {}).get("constraint", {})
        floor = FloorSpec(
            tuple(fl.get("human_ankles", ("left_ankle", "right_ankle"))),
            bool(con.get("enabled", True)),
            float(con.get("gain", data.get("gain", 30.0))),
            float(con.get("margin", 0.0)),
            con.get("max_rows"),
            bool(con.get("link_points", True)),
            con.get("point_max_rows"),
            **_body_points(con.get("body_points")),
        )

        sc = data.get("self_collision", {})
        cl = data.get("contact_lock", {})
        so = data.get("solver", {})
        af = data.get("arm_frames", {})
        rc = data.get("rest_calibration", {})
        sel = sc.get("selection", "spheres")
        for bad, msg in (
            (
                sel not in SELF_COLLISION_SELECTIONS,
                f"self_collision selection must be one of {SELF_COLLISION_SELECTIONS}",
            ),
            (
                bool(sc.get("zero_pose_clearance")) and sel not in ("links", "capsules"),
                "self_collision zero_pose_clearance needs selection 'links' or 'capsules'",
            ),
            (
                sel == "capsules" and not isinstance(sc.get("capsules"), str),
                "self_collision selection 'capsules' needs a 'capsules' source",
            ),
            (float(cl.get("no_slip_sigma", 0.01)) <= 0, "contact_lock no_slip_sigma must be > 0"),
            (int(so.get("steps_per_frame", 1)) < 1, "solver steps_per_frame must be >= 1"),
            (any(len(c) != 3 for c in af.get("chains", ())), "arm_frames chains are [shoulder, elbow, wrist] triples"),
            (not 0.0 < float(af.get("blend_deg", 20.0)) < 90.0, "arm_frames blend_deg must be in (0, 90)"),
        ):
            if bad:
                raise ValueError(msg)

        rc_bones: dict[str, tuple[str, tuple[float, float, float]]] = {}
        for joint, spec in rc.get("bones", {}).items():
            if len(spec) != 2 or len(spec[1]) != 3 or not np.linalg.norm(spec[1]) > 0:
                raise ValueError(f"rest_calibration bone {joint!r} is [elbow, [x, y, z]]")
            b0, b1, b2 = (float(x) for x in spec[1])
            rc_bones[str(joint)] = (str(spec[0]), (b0, b1, b2))
        if rc.get("enabled", False):
            if not af.get("enabled", False):
                raise ValueError("rest_calibration needs arm_frames")
            arms = {str(c[0]): str(c[1]) for c in af.get("chains", ArmFramesSpec.chains)}
            if any(arms.get(j) != ch for j, (ch, _) in rc_bones.items()):
                raise ValueError("rest_calibration bone is not the [shoulder, elbow] of an arm_frames chain")

        lim = data.get("joint_limits", {})
        damp = data.get("damping", {})
        sm = data.get("smoothing", {})
        cl_ints = {
            "min_frames",
            "blend_frames",
            "ramp_in_frames",
            "target_lock_frames",
            "target_lock_settle",
            "no_slip_points",
        }
        cl_kw = {
            k: (
                bool(cl[k])
                if k == "enabled"
                else tuple(cl[k])
                if k in ("ankles", "toes")
                else int(cl[k])
                if k in cl_ints
                else (None if cl.get(k) is None else float(cl[k]))
                if (k.startswith("plant_") and k != "plant_weight")
                else float(cl[k])
            )
            for k in cl
            if k in ContactLockSpec.__dataclass_fields__
        }
        return cls(
            data.get("name", Path(path).stem if path else "locomotion"),
            data["human_model"],
            data["robot"],
            frames,
            scaling,
            floor,
            float(data.get("gain", 30.0)),
            float(lim.get("gain", 10.0)),
            {k: (float(v[0]), float(v[1])) for k, v in lim.get("overrides", {}).items()},
            {k: float(v) for k, v in lim.get("velocity_overrides", {}).items()},
            float(damp.get("default", 10.0)),
            {k: (tuple(v["joints"]), float(v["value"])) for k, v in damp.get("groups", {}).items()},
            SelfCollisionSpec(
                sc.get("max_rows", 64),
                float(sc.get("gain", 30.0)),
                float(sc.get("margin", 0.0)),
                sel,
                tuple((str(a), str(b)) for a, b in sc.get("extra_pairs", [])),
                bool(sc.get("zero_pose_clearance", False)),
                None if sc.get("penalty") is None else float(sc["penalty"]),
                int(sc.get("pairs_per_link", 1)),
                None if sc.get("multi_links") is None else int(sc["multi_links"]),
                sc.get("capsules"),
                int(sc.get("correction_steps", SelfCollisionSpec.correction_steps)),
                float(sc.get("correction_tol", SelfCollisionSpec.correction_tol)),
            ),
            float(sm.get("sigma_rot", 0.0)),
            float(sm.get("sigma_pos", 0.0)),
            SolverSpec(
                **{
                    k: (int(so[k]) if k in ("converge_max_iters", "bucket", "steps_per_frame") else float(so[k]))
                    for k in so
                    if k in SolverSpec.__dataclass_fields__
                }
            ),
            ContactLockSpec(**cl_kw),
            ArmFramesSpec(
                bool(af.get("enabled", False)),
                tuple(tuple(str(j) for j in c) for c in af.get("chains", ArmFramesSpec.chains)),
                tuple(float(x) for x in af.get("forward", ArmFramesSpec.forward)),
                float(af.get("blend_deg", 20.0)),
            ),
            RestCalibrationSpec(bool(rc.get("enabled", False)), rc_bones),
            data.get("description", ""),
            path,
        )


def resolve_locomotion_config(config: str | os.PathLike[str], robot: str | None = None) -> Path:
    """Path of a locomotion config: a registered ``(human, robot)`` pair is looked up by passing the
    human model as ``config`` and the robot; otherwise a file (relative paths: to the working
    directory, else to the config root)."""
    from emr import params

    if robot is not None:
        return params.task_config_path("locomotion", str(config), robot)
    p = Path(config)
    path = paths.CONFIG_DIR / p if (not p.is_absolute() and not p.exists()) else p
    if not path.is_file():
        raise FileNotFoundError(f"locomotion config not found: {paths.show_path(path)}")
    return path


def apply_joint_map(data: dict[str, Any], joint_map: dict[str, str]) -> dict[str, Any]:
    """A copy of a raw config dict with its human joint names renamed by ``joint_map`` (names not in
    the map are kept)."""
    out = copy.deepcopy(data)

    def ren(x: Any) -> Any:
        return [ren(v) for v in x] if isinstance(x, list) else (joint_map.get(x, x) if isinstance(x, str) else x)

    for f in out.get("frames", []):
        f["human"] = ren(f["human"])
        if f.get("human_rot") is not None:
            f["human_rot"] = ren(f["human_rot"])
    # Human joint fields left at their defaults are written out, so that they are renamed too.
    sc = out.setdefault("scaling", {})
    sc["hip_center"] = ren(list(sc.get("hip_center", ScalingSpec.hip_center)))
    for key in ("leg", "upper"):
        if isinstance(sc.get(key), dict) and "human" in sc[key]:
            sc[key]["human"] = ren(sc[key]["human"])
    fl = out.setdefault("floor", {})
    fl["human_ankles"] = ren(list(fl.get("human_ankles", FloorSpec.human_ankles)))
    cl = out.setdefault("contact_lock", {})
    cl["ankles"], cl["toes"] = (
        ren(list(cl.get("ankles", ContactLockSpec.ankles))),
        ren(list(cl.get("toes", ContactLockSpec.toes))),
    )
    af = out.setdefault("arm_frames", {})
    af["chains"] = [ren(list(c)) for c in af.get("chains", ArmFramesSpec.chains)]
    rc = out.get("rest_calibration")
    if isinstance(rc, dict) and "bones" in rc:
        rc["bones"] = {ren(j): [ren(s[0]), s[1]] for j, s in rc["bones"].items()}
    return out


def resolve_config_dict(data: dict[str, Any], _depth: int = 0) -> dict[str, Any]:
    """The raw config dict with its ``base`` merged in and its ``joint_map`` applied."""
    if "base" not in data:
        return data
    if _depth > 4:
        raise ValueError("config 'base' chain is too deep")
    base_path = paths.CONFIG_DIR / data["base"]
    if not base_path.is_file():
        raise FileNotFoundError(f"base config not found: {data['base']}")
    base = resolve_config_dict(json.loads(base_path.read_text(encoding="utf-8")), _depth + 1)
    jm = data.get("joint_map", {})
    out = apply_joint_map(base, jm) if jm else dict(base)
    out.update({k: v for k, v in data.items() if k not in ("base", "joint_map")})
    out["base"] = data["base"]
    return out


def load_locomotion_config(config: str | os.PathLike[str], robot: str | None = None) -> LocomotionConfig:
    """Parse a locomotion config: ``load_locomotion_config("smplx", "unitree_g1")`` or a path."""
    path = resolve_locomotion_config(config, robot)
    rel = (
        path.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix()
        if path.resolve().is_relative_to(paths.CONFIG_DIR.resolve())
        else path.name
    )
    return LocomotionConfig.from_dict(resolve_config_dict(json.loads(path.read_text(encoding="utf-8"))), rel)


__all__ = [
    "POSITION_MODES",
    "SELF_COLLISION_SELECTIONS",
    "ArmFramesSpec",
    "ChainSpec",
    "ContactLockSpec",
    "FloorSpec",
    "FrameSpec",
    "LocomotionConfig",
    "RestCalibrationSpec",
    "ScalingSpec",
    "SelfCollisionSpec",
    "SolverSpec",
    "apply_joint_map",
    "load_locomotion_config",
    "resolve_config_dict",
    "resolve_locomotion_config",
]
