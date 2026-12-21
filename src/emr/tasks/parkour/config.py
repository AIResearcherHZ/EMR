"""Parkour configs (``configs/parkour/<human>_to_<robot>.json``).

A parkour config stands on its own (it has no locomotion base). It names the robot, its pelvis and torso links and
the four contact effectors, and holds one section per stage of the solver:

* ``scene`` (:class:`SceneSpec`, :mod:`.scene`): the terrain scale, the contact episodes of the human on the terrain
  patches and the contact modes;
* ``anchors`` (:class:`AnchorSpec`, :mod:`.anchors`): the robot's contact anchors on the patches (footprint
  clamping, heading) and the whole-clip root path adjustment;
* ``solver`` and ``weights`` (:class:`SolverSpec`, :class:`WeightSpec`, :mod:`.solver`, :mod:`.costs`): the
  trust-region SQP per frame, its hard rows and the weights of the levelled objective;
* ``traj_opt`` (:class:`TrajOptSpec`, :mod:`.traj_opt`): stage 3, the whole-clip (or long-window) trajectory
  optimisation: a banded augmented-Lagrangian Gauss-Newton over every frame at once;
* ``refine`` (:class:`RefineSpec`, :mod:`.refine`): the V5 stage 3 (smoothing, projection and guard), used only when
  ``traj_opt`` is off;
* ``joint_limits`` and ``self_collision``: the robot's limits and the capsule self-collision pairs.

A hand effector has a ``surface``: ``"palm"`` (the flat palm facet of the hand link, :mod:`.robot_geom`) or
``"stub"`` (a hand without a palm, as RP1's: it bears on the side of its end that faces the body's mid-plane or on
its far end, whichever the forearm's direction at the contact asks for).

Every length is in metres at the robot's scale unless a field says otherwise.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from emr import paths

EFFECTOR_KINDS = ("foot", "hand")
EFFECTOR_NAMES = ("left_foot", "right_foot", "left_hand", "right_hand")
TERRAIN_SCALES = ("leg", "chain")


def _clean(d: dict[str, Any]) -> dict[str, Any]:
    """A config section without its notes."""
    return {k: v for k, v in d.items() if k != "note" and not k.endswith("_note")}


def _section(cls: type, d: dict[str, Any], name: str) -> Any:
    d = _clean(d)
    known = {f.name for f in fields(cls)}
    if bad := sorted(set(d) - known):
        raise ValueError(f"parkour config section {name!r}: unknown keys {bad}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


@dataclass(frozen=True)
class EffectorSpec:
    """A contact effector: ``name`` (one of :data:`EFFECTOR_NAMES`), ``kind`` (``"foot"`` / ``"hand"``), ``human``
    (the PARC body whose position is the human's ankle or wrist), ``robot`` (the robot links that bear the
    contact; the first is the sole or palm link) and ``surface`` (a hand's, one of :data:`HAND_SURFACES`)."""

    name: str
    kind: str
    human: str
    robot: tuple[str, ...]
    surface: str = "palm"

    @property
    def side(self) -> str:
        return self.name.split("_")[0]


@dataclass(frozen=True)
class SceneSpec:
    """Stage 0 (:mod:`.scene`). Lengths in the human's scale are marked.

    ``enter`` / ``leave``: an effector is in contact while its contact point is within ``enter`` of the terrain and
    slower than ``speed`` (m/s), and stays in until it is past ``leave`` or faster than ``speed_leave`` (human
    scale). ``ballistic_g``: a frame whose pelvis accelerates downwards with more than this share of gravity is in
    free fall and bears no contact. ``min_frames`` / ``fill_gaps``: episodes shorter than this are dropped, gaps up
    to this are filled. ``vote_reach`` / ``vote_tol``: the reach and tolerance of the patch vote (human scale).
    ``wall_margin``: a wall patch is taken only when its vote beats the best support patch by this much.
    ``smooth``: the human's joint positions are low-pass filtered with a Gaussian of this many seconds before the
    clip is subsampled (0: off). ``wall_push``: a foot contact on a wall is kept only when the shin points this much
    (cosine) along the wall's outward normal, ``foot_slide``: and when its point travels at most this far (human
    scale).
    ``edge_inset``: the distance a contact keeps from the rim of its patch (human scale; times the terrain scale).
    ``toe_deg`` / ``edge_deg``: a foot whose shin leans more than ``toe_deg`` from the patch normal past the ankle
    range lands on its toes or heel. ``ramp``: frames of a foot's approach (``ramp_hand``: of a hand's), over which
    its contact weights rise along the C2 smootherstep (:func:`~.anchors.smootherstep`); ``release``: the frames after
    a contact over which they fall again, along the human's own way out (at most half the gap to the next contact).
    ``mesh_ramp``: the frames over which a contact comes into the interaction mesh and the root plan. ``hand_slide``:
    a hand contact whose point travels farther than this from its mean is cut into several (human scale; 0: off).
    ``hand_reach``: a hand counts as a contact only within this distance of its patch (human scale)."""

    enter: float = 0.035
    leave: float = 0.06
    speed: float = 0.6
    speed_leave: float = 1.0
    hand_enter: float = 0.05
    hand_leave: float = 0.08
    hand_speed: float = 0.5
    hand_speed_leave: float = 0.9
    ballistic_g: float = 0.75
    min_frames: int = 4
    fill_gaps: int = 3
    hand_min_frames: int = 4
    hand_slide: float = 0.08
    vote_reach: float = 0.12
    vote_tol: float = 0.06
    wall_margin: float = 0.5
    wall_push: float = 0.45
    foot_slide: float = 0.15
    edge_inset: float = 0.08
    ramp: int = 10
    mesh_ramp: int = 6
    ramp_hand: int = 12
    release: int = 5
    hands: bool = True
    hand_floor: bool = True
    ankle_height: float | None = None
    smooth: float = 0.025
    ankle_height_default: float = 0.12


@dataclass(frozen=True)
class AnchorSpec:
    """Stage 1 (:mod:`.anchors`).

    ``search``: the radius within which an anchor is moved so that its footprint lies in its patch (step
    ``search_step``). ``footprint_margin``: the distance the footprint keeps from the rim of the patch.
    ``beam_snap_deg``: a foot on a beam points along the beam when its heading is within this angle of it.
    ``roll_use``: the share of the ankle roll range a slope may ask for; a steeper sideways slope turns the foot's
    heading towards the fall line. ``separation``: the least distance of the two feet's anchors across the feet
    (None: the sole's width plus ``separation_gap``, the room of the ankle housings and the self-collision margin).
    ``reach``: the share of a straight limb's length an anchor may be from its hip or shoulder. ``max_shift``: the
    most the root path is moved for reach; an anchor still more than ``relax_gap`` out of reach is flagged relaxed
    and its rows are weakened. ``smooth``: the weight of the root shift's second difference (``smooth_flight`` in
    flight), ``decay`` that of the shift itself (it fades away from the contacts that need it). ``hang_scale``: the
    weight left to a foot contact the body hangs from (:func:`~.anchors.hanging_feet`). ``max_turn``: the most a
    foot anchor's heading is turned (deg). ``reach_gate`` / ``release``: the easing of contacts the root path leaves
    (:func:`~.anchors.taper_contacts`): the share of the limb's length over which a contact's weight falls to
    ``hang_scale``, and the frames over which every contact is released (0: off; the contact envelopes of
    :func:`~.anchors.contact_targets` release every contact over ``SceneSpec.release`` frames).

    Ankle clearance (V6): a foothold is placed where the robot's ankle housing (its link origin, ``height`` above the
    sole) keeps ``ankle_clear`` from the terrain and a point ``shin_probe`` up the leg keeps ``shin_clear``; a
    candidate short of either costs ``clear_cost`` metres of displacement per metre it is short (a foot tucked
    against a riser, a box side or the crease at the foot of a ramp is moved off it). Ankle-roll-feasible soles
    (V6): where the leg leans across the foot (about its forward axis) more than the ankle's roll range plus
    ``roll_leg_slack`` (deg), the planned sole normal is turned from the patch normal towards the leg by the excess
    (at most ``sole_tilt_max`` deg) and its corners aim at the heights of that plane above the patch: the edge on
    the side the leg leans to bears on the patch, the other edge is lifted, and the hip is not twisted to lay the
    sole flat. On a slope the foot's heading is turned (within ``max_turn_slope``) only as far as it keeps within
    ``twist_max_slope`` (deg) of the runner's pelvis heading, or towards it: of those headings the cheapest is taken
    (``tilt_cost`` metres per degree the sole tilts past ``tilt_free``, ``turn_cost`` per degree turned,
    ``twist_cost`` per degree still past ``twist_max_slope``)."""

    search: float = 0.2
    search_step: float = 0.01
    footprint_margin: float = 0.005
    beam_snap_deg: float = 40.0
    roll_use: float = 0.7
    roll_slack: float = 10.0
    max_turn_slope: float = 25.0
    approach: int = 12
    approach_reach: float = 2.0
    clear: float = 0.03
    swing_radius: float = 0.08
    swing_ahead: int = 6
    swing_climb: float = 0.05
    swing_lift: float = 0.1
    separation_gap: float = 0.06
    separation: float | None = None
    reach: float = 0.96
    hand_reach: float = 0.97
    max_shift: float = 0.15
    relax_gap: float = 0.1
    smooth: float = 30.0
    smooth_flight: float = 300.0
    decay: float = 0.001
    clearance: float = 0.05
    iterations: int = 6
    hang_scale: float = 0.02
    max_turn: float = 90.0
    reach_gate: float = 0.08
    release: int = 0
    ankle_clear: float = 0.035
    shin_clear: float = 0.045
    shin_probe: float = 0.12
    clear_cost: float = 10.0
    roll_leg_slack: float = 7.0
    sole_tilt_max: float = 25.0
    twist_max_slope: float = 20.0
    tilt_free: float = 6.0
    tilt_cost: float = 0.01
    turn_cost: float = 0.002
    twist_cost: float = 0.012


@dataclass(frozen=True)
class SolverSpec:
    """Stage 2 (:mod:`.solver`): trust-region SQP per frame.

    ``max_iters`` / ``first_iters``: the most iterations per frame (of the first frame). ``restarts``: a frame whose
    trust region has collapsed while its pelvis is still more than ``restart_dist`` from the root path starts again
    from the first radius, this many times (a step that the rows' curvature spoils is not the end of the way).
    ``recover_dist``: a frame that still ends this far from the root path is solved again from its pose carried onto
    the path, and that solve is taken when it meets the hard rows with a lower merit; a frame that ends with no step
    accepted while the path moves on is solved again the same way. The pace of the root, per frame: the pelvis ends
    within ``pace`` times the root path's own step (that step floored at ``pace_floor``, the allowance at most
    ``pace_max``, m) of where that step carries it from the previous pose, moves at most ``step_max`` and
    ``pace_ratio`` times the human's own step in all, and the root turns at most ``pace_turn`` times the path's own
    turn (between ``turn_floor`` and ``turn_max``, deg): a body that fell behind catches up over the next frames
    instead of in one. ``lag_release``: the lag behind the root path (m) at which a frame's contacts are down to
    half their weight (0: never eased). ``radius``: the first trust-region radius (rad, m per iteration);
    ``radius_max`` / ``radius_min`` its bounds, ``shrink`` its factor on a rejected step. ``tol``: a step smaller
    than this ends the frame. ``margin``: the distance every point keeps from the terrain (the contacts rest at it).
    ``slack``: how far a row may fall short of that before it counts in the merit function (m; the rows of the QP
    still ask for all of it). ``penalty``: the weight of a violated hard row in the merit function (per metre).
    ``qp_penalty`` / ``qp_tol``: ElastiQP's elastic penalty and tolerance. ``points_per_link`` / ``foot_points``:
    the closest envelope points per link (per foot or hand) that get a terrain row, taken from the ``near_points``
    points nearest the terrain (``sub_near_points`` at an in-between pose). ``substeps``: the poses between two
    frames that are held out of the terrain too (0: off); ``sub_points`` rows per link for each. ``edge_points``:
    terrain edge points near the robot per frame; ``edge_rows`` rows per link. ``capsule_samples``: points along
    each capsule axis with a terrain row (0: off). ``self_rows``: closest capsule pairs with a row.
    ``velocity_scale``: share of the robot's joint velocity limits allowed per frame. ``limit_margin``: distance
    kept from the joint limits (rad). ``sdf_window``: cells of the exact distance. ``yaw_latch``: the heading a foot
    keeps over its contact is the one it touched down with, within this angle (deg) of its anchor's heading.
    ``warm_iters``: the most iterations per frame when stage 3 is the trajectory optimisation
    (:class:`TrajOptSpec`): stage 2 is then its warm start."""

    max_iters: int = 40
    restarts: int = 2
    restart_dist: float = 0.15
    recover_dist: float = 0.2
    lag_release: float = 0.12
    pace: float = 1.1
    pace_floor: float = 0.02
    pace_ratio: float = 2.35
    pace_max: float = 0.075
    step_max: float = 0.15
    pace_turn: float = 1.6
    turn_floor: float = 8.0
    turn_max: float = 45.0
    first_iters: int = 80
    radius: float = 0.1
    radius_max: float = 0.2
    radius_min: float = 1e-3
    shrink: float = 0.35
    tol: float = 5e-4
    margin: float = 0.0015
    slack: float = 0.0003
    yaw_latch: float = 180.0
    penalty: float = 100000.0
    qp_penalty: float = 1e6
    qp_tol: float = 1e-6
    points_per_link: int = 6
    foot_points: int = 12
    near_points: int = 1024
    sub_near_points: int = 512
    substeps: int = 3
    sub_points: int = 2
    edge_points: int = 256
    edge_rows: int = 2
    edge_margin: float = 0.001
    capsule_samples: int = 3
    self_rows: int = 24
    velocity_scale: float = 1.0
    limit_margin: float = 0.002
    sdf_window: int = 2
    block: int = 64
    warm_iters: int = 16


@dataclass(frozen=True)
class WeightSpec:
    """Weights of the levelled objective (:mod:`.costs`). Level 1: ``contact_normal`` (sole / palm points on the
    patch plane), ``contact_tangent`` (the anchor), ``contact_yaw`` (the latched heading), ``facing`` (the
    sole / palm turned to the patch, rad), ``approach`` (the weak
    heading prior and the height ramp before touch-down). Level 2: ``mesh`` (the interaction mesh). Level 3:
    ``pelvis_rot`` / ``torso_rot`` (geodesic), ``bone`` (bone directions), ``root`` (the root path: the pelvis stays
    within a few centimetres of it, so a limb that an obstacle or a joint limit holds back cannot leave the body
    behind the human). Level 4: ``posture`` (neutral ankles and wrists in the air), ``posture_all`` (every joint
    towards the rest pose), ``velocity`` (joint steps between frames), ``accel`` (the change of the joint step from
    the last frame's: a joint that goes back and forth), times ``accel_distal`` on the ankles and wrists of
    ``posture_joints`` and ``accel_yaw`` on the hips' and waist's yaw (joints no target holds firmly) and
    ``accel_root`` on the root (its translation counted with five radians a metre, its rotation in the body frame),
    ``damping`` (the step of an iteration)."""

    contact_normal: float = 100000.0
    contact_tangent: float = 30000.0
    contact_yaw: float = 5000.0
    hand_normal: float = 50000.0
    hand_tangent: float = 20000.0
    approach: float = 500.0
    swing_clear: float = 20000.0
    facing: float = 300.0
    heading_prior: float = 30.0
    mesh: float = 100.0
    pelvis_rot: float = 200.0
    torso_rot: float = 50.0
    bone: float = 8.0
    root: float = 2000.0
    posture: float = 1.0
    posture_all: float = 0.02
    velocity: float = 0.3
    accel: float = 4.0
    accel_distal: float = 3.0
    accel_yaw: float = 2.0
    accel_root: float = 20.0
    damping: float = 0.002


@dataclass(frozen=True)
class RefineSpec:
    """Stage 3 (:mod:`.refine`): ``passes`` rounds of smoothing and projection, then the guard.

    Smoothing: ``accel`` is the weight of the acceleration against ``hold`` (staying at the round's start), ``root``
    and ``hold_root`` the root's shares of them (its translation counted with ``POS_SCALE``); ``anchor`` holds the
    contact points of the active anchors. Projection onto the hard rows: at most ``iters`` SQP iterations per frame,
    from the smoothed pose or the last feasible one (the lower merit), ``prox`` the weight of staying at the
    smoothed pose (the root's times ``hold_root``), ``couple_vel`` / ``couple`` the weights of the step and the
    change of the step of the projection's correction of the smoothed trajectory (``couple_root``: the root's share
    of both); a frame that ends with a hard row short by more than ``flag_tol`` goes back to stage 2. Guard:
    ``substeps`` poses between frames checked; a frame whose true or swept penetration grows by more than
    ``guard_tol`` over stage 2's, that leaves stage 2's pace by more than ``pace_tol`` or whose capsules come closer
    than stage 2's goes part of the way back to stage 2, with a raised-cosine ramp of ``blend_frames`` frames on
    either side; ``guard_passes`` halvings of its share before it goes back all the way."""

    enabled: bool = True
    accel: float = 32.0
    hold: float = 1.0
    hold_root: float = 10.0
    anchor: float = 2000.0
    root: float = 1.0
    passes: int = 3
    iters: int = 8
    prox: float = 3000.0
    couple_vel: float = 0.0
    couple: float = 300.0
    couple_root: float = 1.0
    flag_tol: float = 0.0025
    substeps: int = 4
    guard_tol: float = 0.0005
    pace_tol: float = 0.01
    guard_passes: int = 4
    blend_frames: float = 6.0


@dataclass(frozen=True)
class TrajOptSpec:
    """Stage 3 (:mod:`.traj_opt`): the trajectory optimisation over the whole clip (V6), or over windows of
    ``window_size`` frames that overlap by ``overlap`` when the clip is longer (each window starts from the frames
    the previous one has settled, held fixed, so the motion rows run across the seam).

    One Gauss-Newton system for every frame at once, block-banded (:func:`~.traj_opt.block_banded_solve`):

    * temporal rows in the tangent space (:func:`~.costs.motion_step`: root translation times ``ROOT_SCALE``, root
      rotation, joints): the acceleration (``acc``) and the jerk (``jerk``), times ``acc_distal`` on the ankles and
      wrists, ``acc_yaw`` on the hips' and the waist's yaw and ``acc_root`` on the root (the root's against the
      root plan's own acceleration: a take-off or a flip is the human's motion, not a buzz); an acceleration above
      ``acc_cap`` (rad/s^2; ``acc_cap_root`` m/s^2 on the root translation, ``acc_cap_root_rot`` rad/s^2 on the
      root's rotation: a flip turns the whole body over at 50-70 rad/s^2) costs ``cap`` on its excess;
    * the contacts: zero slip of a planted sole or palm between frames (``slip_pos`` on its centre along the patch,
      ``slip_yaw`` on its heading; per metre and per frame, so heavy: half a millimetre of slide per frame has to
      outweigh the motion rows; times ``hand_slip`` on a hand, which may roll on its palm), the anchor as a
      moderate prior (``anchor``, ``hand_anchor``) free within ``anchor_free`` (``hand_anchor_free``) of it and held
      by a one-sided barrier (``anchor_barrier``) beyond, the corners at their planned heights (``normal``,
      ``hand_normal``), the face turned to its bearing normal (``facing``, ``hand_facing``) and the heading
      (``heading``), each weighted by its smooth contact envelope (:func:`~.anchors.contact_targets`);
    * the per-frame tracking rows of stage 2 (interaction mesh, trunk orientation, bones, root path, swing
      clearance, posture: :class:`WeightSpec`);
    * the hard rows as an augmented Lagrangian: the terrain against the links' envelope points, sole corners and
      capsule spines, the poses between frames (they couple two frames), the terrain edges in the links' hulls, the
      capsule self-collision (its penalty times ``self_gain``: a limb held on a contact is not pushed through the
      body), the joint limits, the joint speed limits and the root's pace. Their penalty rises over
      the stages of ``rho`` (``inner`` Gauss-Newton steps each, on the exact merit with Levenberg-Marquardt damping),
      multipliers carried for the rows of fixed identity (limits, speed, pace), up to ``lam_max``; a row aims at
      ``cushion`` past its bound.

    Then a polish: frames whose dense visual meshes (what the evaluation measures, :func:`~.refine.dense_depth`)
    still enter the terrain by more than ``polish_tol`` get that much more margin, and the whole system runs
    ``polish_iters`` more steps (at most ``polish_rounds`` rounds), so the correction is spread over the neighbouring
    frames. ``step_max``: the largest tangent step of a frame in one iteration. ``chunk``: frames per vectorised
    call. ``direct``: when True (default), solve in a single fused global trajectory optimisation pass
    (:mod:`.fast_opt`) instead of sequential per-frame Stage 2 + Stage 3.

    The direct pass: windows of the larger of ``window_size`` and ``direct_window`` frames (overlapping by the larger
    of ``overlap`` and 60); a joint acceleration above ``direct_spike`` (rad/s^2) after the solve has its span
    re-initialised and re-solved (kept only when that lowers the spike and keeps the root on its path); frames whose
    swept clearance is violated by more than ``direct_polish_tol`` (m) get a polish, which frees them and
    ``direct_polish_span`` frames either side in a short local window (0: the whole window), at most
    ``direct_polish_rounds`` rounds.
    ``direct_max_compiled``: the most window-length kernel sets one optimizer keeps compiled (the least recently
    used is dropped first)."""

    enabled: bool = True
    window_size: int = 600
    overlap: int = 60
    acc: float = 5000.0
    jerk: float = 5000.0
    acc_root: float = 0.5
    acc_distal: float = 3.0
    acc_yaw: float = 2.0
    acc_cap: float = 25.0
    acc_cap_root: float = 15.0
    acc_cap_root_rot: float = 60.0
    cap: float = 100000.0
    slip_pos: float = 5.0e7
    slip_yaw: float = 1.0e6
    hand_slip: float = 0.04
    anchor: float = 3000.0
    anchor_free: float = 0.04
    hand_anchor_free: float = 0.015
    anchor_barrier: float = 100000.0
    normal: float = 100000.0
    hand_normal: float = 50000.0
    hand_anchor: float = 10000.0
    facing: float = 300.0
    hand_facing: float = 3000.0
    heading: float = 2000.0
    rho: tuple[float, ...] = (20000.0, 100000.0, 400000.0, 1500000.0)
    inner: int = 4
    cushion: float = 0.0005
    lam_max: float = 10000.0
    self_gain: float = 20.0
    lm: float = 0.001
    step_max: float = 0.3
    polish_tol: float = 0.001
    polish_iters: int = 4
    polish_rounds: int = 2
    chunk: int = 32
    direct: bool = True
    direct_window: int = 1024
    direct_spike: float = 95.0
    direct_polish_tol: float = 0.0014
    direct_polish_span: int = 12
    direct_polish_rounds: int = 3
    direct_max_compiled: int = 6


@dataclass(frozen=True)
class SelfCollisionSpec:
    """Capsule self-collision (the fields :func:`~emr.tasks.locomotion.constraints.
    build_capsule_self_collision` reads)."""

    capsules: str | None = None
    margin: float = 0.002
    extra_pairs: tuple[tuple[str, str], ...] = ()
    zero_pose_clearance: bool = True
    max_rows: int | None = 24
    gain: float = 1.0
    penalty: float | None = None


@dataclass(frozen=True)
class ParkourConfig:
    """A parkour config (module docstring)."""

    name: str
    human_model: str
    robot: str
    path: str | None = None
    fps: float = 30.0
    terrain_scale: str | float = "leg"
    pelvis_link: str = "pelvis"
    torso_link: str = "torso_link"
    effectors: tuple[EffectorSpec, ...] = ()
    joint_limit_overrides: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_velocity_overrides: dict[str, float] = field(default_factory=dict)
    posture_joints: tuple[str, ...] = ()
    scene: SceneSpec = SceneSpec()
    anchors: AnchorSpec = AnchorSpec()
    solver: SolverSpec = SolverSpec()
    weights: WeightSpec = WeightSpec()
    refine: RefineSpec = RefineSpec()
    traj_opt: TrajOptSpec = TrajOptSpec()
    self_collision: SelfCollisionSpec = SelfCollisionSpec()
    # read by resolve_humanoid_limits_and_damping
    damping: float = 0.0
    damping_groups: dict[str, Any] = field(default_factory=dict)

    def effector(self, name: str) -> EffectorSpec:
        for e in self.effectors:
            if e.name == name:
                return e
        raise KeyError(f"{self.name} has no effector {name!r}")


HAND_SURFACES = ("palm", "stub")


def check_terrain_scale(value: Any) -> str | float:
    """``"leg"``, ``"chain"`` or a positive number."""
    if isinstance(value, str):
        if value in TERRAIN_SCALES:
            return value
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"terrain_scale must be one of {TERRAIN_SCALES} or a number, not {value!r}") from None
    value = float(value)
    if not value > 0:
        raise ValueError("terrain_scale must be positive")
    return value


def resolve_parkour_config(config: str | os.PathLike[str], robot: str | None = None) -> Path:
    """Path of a parkour config: ``(human, robot)`` from the registry when ``robot`` is given, else a file (relative
    paths: to the working directory, else to the config root)."""
    from emr import params

    if robot is not None:
        return params.task_config_path("parkour", str(config), robot)
    p = Path(config)
    path = paths.CONFIG_DIR / p if (not p.is_absolute() and not p.exists()) else p
    if not path.is_file():
        raise FileNotFoundError(f"parkour config not found: {paths.show_path(path)}")
    return path


def parkour_config_from_dict(data: dict[str, Any], path: str | None = None) -> ParkourConfig:
    """Parse a raw parkour config dict."""
    raw = _clean(dict(data))
    raw.pop("description", None)
    for key in ("name", "human_model", "robot"):
        if key not in raw:
            raise ValueError(f"parkour config needs {key!r}")
    effs = []
    for e in raw.pop("effectors", []):
        e = _clean(e)
        if e.get("kind") not in EFFECTOR_KINDS:
            raise ValueError(f"effector {e.get('name')}: kind must be one of {EFFECTOR_KINDS}")
        if e.get("name") not in EFFECTOR_NAMES:
            raise ValueError(f"effector name must be one of {EFFECTOR_NAMES}, not {e.get('name')!r}")
        surface = e.get("surface", "palm")
        if surface not in HAND_SURFACES or (e["kind"] != "hand" and surface != "palm"):
            raise ValueError(f"effector {e['name']}: surface must be one of {HAND_SURFACES} (hands only)")
        effs.append(EffectorSpec(e["name"], e["kind"], e["human"], tuple(e["robot"]), surface))
    if [e.name for e in effs] != list(EFFECTOR_NAMES):
        raise ValueError(f"a parkour config needs the effectors {EFFECTOR_NAMES} in this order")
    links = _clean(raw.pop("links", {}))
    limits = _clean(raw.pop("joint_limits", {}))
    sc = _clean(raw.pop("self_collision", {}))
    if "extra_pairs" in sc:
        sc["extra_pairs"] = tuple((str(a), str(b)) for a, b in sc["extra_pairs"])
    out = ParkourConfig(
        name=str(raw.pop("name")),
        human_model=str(raw.pop("human_model")),
        robot=str(raw.pop("robot")),
        path=path,
        fps=float(raw.pop("fps", 30.0)),
        terrain_scale=check_terrain_scale(raw.pop("terrain_scale", "leg")),
        pelvis_link=str(links.get("pelvis", "pelvis")),
        torso_link=str(links.get("torso", "torso_link")),
        effectors=tuple(effs),
        joint_limit_overrides={k: (float(a), float(b)) for k, (a, b) in limits.get("overrides", {}).items()},
        joint_velocity_overrides={k: float(v) for k, v in limits.get("velocity_overrides", {}).items()},
        posture_joints=tuple(raw.pop("posture_joints", ())),
        scene=_section(SceneSpec, raw.pop("scene", {}), "scene"),
        anchors=_section(AnchorSpec, raw.pop("anchors", {}), "anchors"),
        solver=_section(SolverSpec, raw.pop("solver", {}), "solver"),
        weights=_section(WeightSpec, raw.pop("weights", {}), "weights"),
        refine=_section(RefineSpec, raw.pop("refine", {}), "refine"),
        traj_opt=_section(TrajOptSpec, raw.pop("traj_opt", {}), "traj_opt"),
        self_collision=SelfCollisionSpec(**sc),
    )
    if raw:
        raise ValueError(f"parkour config {out.name}: unknown keys {sorted(raw)}")
    return out


def load_parkour_config(config: str | os.PathLike[str], robot: str | None = None) -> ParkourConfig:
    """Parse a parkour config: ``load_parkour_config("parc", "unitree_g1")`` or a path."""
    path = resolve_parkour_config(config, robot)
    rel = (
        path.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix()
        if path.resolve().is_relative_to(paths.CONFIG_DIR.resolve())
        else path.name
    )
    return parkour_config_from_dict(json.loads(path.read_text(encoding="utf-8")), rel)


__all__ = [
    "EFFECTOR_KINDS",
    "EFFECTOR_NAMES",
    "HAND_SURFACES",
    "AnchorSpec",
    "EffectorSpec",
    "ParkourConfig",
    "RefineSpec",
    "SceneSpec",
    "SelfCollisionSpec",
    "SolverSpec",
    "TrajOptSpec",
    "WeightSpec",
    "check_terrain_scale",
    "load_parkour_config",
    "parkour_config_from_dict",
    "resolve_parkour_config",
]
