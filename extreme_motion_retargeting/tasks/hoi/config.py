"""Configuration and robot-mapping helpers for the HOI methods.

Holds the typed :class:`HOIConfig` dataclass of ``hand_first``, its plain ordered-dict view :data:`DEFAULTS`
(``HOIConfig().to_dict()``, the keys ``--set`` overrides and the stage helpers read), the lean
:class:`TwoStageConfig` of ``two_stage`` with its view :data:`TWO_STAGE_DEFAULTS` (the names up to 0.1.8,
``ArchBConfig``, ``ARCH_B_DEFAULTS`` and ``ARCH_B_TO_HAND_FIRST`` stay as aliases), and the helpers
that adapt a body's locomotion configuration for whole-body HOI (:func:`robot_settings`,
:func:`load_body_config`, :func:`torso_link`, :func:`foot_links`, :func:`arm_links`).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

HUMAN_MODEL = "smplx"  # the HOI clips' body model
TORSO_HUMAN_JOINT = "spine3"  # the locomotion frame tracking this human joint is the robot torso
FOOT_EFFECTORS = ("left_foot", "right_foot")
FINGER_MODES = ("frozen", "track", "joint")
TOPO_MODES = ("full", "decimated")


@dataclass
class HOIConfig:
    """Typed settings of :class:`~extreme_motion_retargeting.tasks.hoi.pipeline.HOIPipeline`.

    The field order sets the key order of :data:`DEFAULTS` and of the stored ``meta["settings"]``.
    """

    # stage 2: floating hands
    hand: str | None = None
    preset: str = "keypoints"
    object_parts: str | None = None
    object_parts_arctic: str | None = None
    object_parts_humoto: str | None = None
    object_max_planes: int = 32
    delta_max_mm_with_parts: float = 4.5
    near_m: float = 0.05
    far_m: float = 0.25
    near_rot_sigma_frames: float = 6.0
    near_pos_sigma_frames: float = 3.0
    free_sigma_frames: float = 6.0
    contact_ramp: int = 10
    # stage 3: whole body, per-frame passes
    body_config: str | None = None
    sigma_rot: float | None = None
    sigma_pos: float | None = None
    steps_per_frame: int = 3
    palm_pos_weight: float = 300.0
    palm_rot_weight: float = 100.0
    palm_free_scale: float = 0.1
    palm_gain: float | None = None
    plant_weight: float = 1000.0
    no_slip_weight: float = 5000.0
    init_contact_lock: bool = False
    # stance target lock of the feet (0: off, the former no-slip hold): see BodyStage.__init__. Default since the jitter
    # check of 2026-12-08: the stance foot comes to rest and leaves with continuous velocity (H2 swing-foot snaps)
    stance_lock_frames: int = 8
    stance_lock_settle: int = 5
    stance_ramp_frames: int = 4
    pelvis_pos_weight: float | None = 300.0
    torso_rot_weight: float | None = 200.0
    elbow_pos_weight: float = 0.0
    sc_select_m: float = 0.05
    sc_hand_hand_margin_m: float | None = -0.003
    sc_small_block: int = 16
    sc_narrow_m: float = 0.02
    sc_max_rows: int | None = None
    sc_substep_reuse: bool = False
    floor_sphere_rows: int | None = 16
    floor_point_rows: int | None = None
    floor_rows_safe_m: float = 0.03
    pass1_steps: int | None = 1
    pass2_warm: bool = False
    qp_ruiz: bool = True
    # stage 3: whole-trajectory smoothing (BodyStage.smooth)
    smooth: bool = True
    smooth_iters: int = 4
    smooth_w_acc: float = 1.4
    smooth_w_pelvis_acc: float = 8.0
    smooth_w_rot_acc: float = 1.0
    smooth_w_palm_mm: float = 3.0
    smooth_w_palm_deg: float = 3.0
    smooth_w_foot_mm: float = 5.0
    smooth_w_swing_mm: float = 0.3
    smooth_w_prior: float = 5.0
    smooth_prior_waist: float = 40.0
    smooth_prior_base_rot: float = 40.0
    smooth_w_pelvis_mm: float = 1.0
    smooth_w_vel: float = 0.0
    smooth_w_trunk_deg: float = 10.0
    arm_dir_held_scale: float = 3.0
    arm_dir_held_sigma_frames: float = 8.0
    smooth_w_arm_dir_cm: float = 2.0
    smooth_w_floor_mm: float = 30.0
    smooth_w_self_mm: float = 1.0
    smooth_w_limit_deg: float = 30.0  # joint-limit rows in the smoothing (0: off, the former clip only)
    smooth_active_rounds: int = 3
    smooth_sc_bind_m: float = 0.002
    smooth_sc_palm_scale: float = 1.0
    smooth_damping: float = 30.0
    # leg posture rows of the smoothing (tasks/hoi/leg_rows.py)
    smooth_pelvis_point: str = "hip_centre"
    smooth_w_knee_deg: float = 2.0
    knee_sigma_frames: float = 2.0
    # elbow posture rows of the smoothing (tasks/hoi/elbow_rows.py)
    smooth_w_elbow_cm: float = 5.0
    smooth_elbow_free_scale: float = 0.3
    smooth_elbow_extra_iters: int = 2
    smooth_elbow_hold_iters: int = 2
    smooth_elbow_start_iter: int = 0
    smooth_elbow_bind_scale: float = 0.0
    # head stillness rows of the smoothing (tasks/hoi/head_still.py)
    smooth_w_head_vel: float = 200.0
    smooth_head_still_mps: float = 0.05
    smooth_head_moving_mps: float = 0.10
    smooth_head_still_arm_acc: float = 1.1
    # stage 3: pass 3 tracking
    track_w_joint: float = 300.0
    track_w_pelvis: float = 1000.0
    track_palm_scale: float = 1.0
    track_steps: int = 2
    track_gated: bool = False
    # free fingers in the whole-body passes
    finger_mode: str = "frozen"
    joint_w_finger: float = 10.0
    joint_pads: int = 8
    joint_w_pad: float = 300.0
    joint_pad_near_mm: float = 3.0
    joint_pad_far_mm: float = 15.0
    joint_pad_sigma_frames: float = 2.0
    joint_palm_scale: float = 1.0
    joint_obj_rows: int = 24
    joint_obj_allow_mm: float = 2.0
    joint_obj_gain: float | None = 10.0
    joint_obj_penalty: float | None = None
    joint_obj_spheres: str = "fingers"
    joint_obj_columns: str = "fingers"
    joint_w_finger_vel: float = 3.0
    joint_smooth_finger_acc: float = 0.3
    joint_smooth_finger_prior: float = 5.0
    track_w_finger: float = 30.0
    # head phases and body-object interaction mesh
    head_relation: bool = True
    head_near_m: float = 0.20
    head_far_m: float = 0.30
    head_sigma_frames: float = 2.0
    head_clearance_m: float = 0.003
    head_max_offset_m: float = 0.08
    head_max_push_m: float = 0.12
    head_fit_median_m: float = 0.03
    head_rounds: int = 2
    head_preplace: bool = False
    head_repush_resolve_mm: float = 10.0
    head_pin_pos_weight: float = 1000.0
    head_pin_rot_weight: float = 300.0
    head_pin_sigma_frames: float = 4.0
    smooth_w_head_mm: float = 10.0
    head_hull_points: int = 200
    head_robot_hull_points: int | None = 200
    head_slabs: int = 6
    object_topology: bool = True
    topo_mode: str = "full"
    topo_stride: int = 4
    topo_object_points: int = 40
    topo_decay_k: float = 5.0
    topo_reg: float = 0.005
    topo_sigma_frames: float = 3.0
    topo_max_m: float = 0.25
    topo_lift_m: tuple[float, float] = (0.01, 0.04)
    topo_head: bool = True
    head_anchor: str = "eyes"
    head_turn: float = 1.0
    head_offset_sigma_frames: float = 6.0
    head_clear_sigma_frames: float = 6.0
    # stage 4
    rest_speed_mps: float = 0.01
    rest_ramp_frames: int = 8
    rest_ramp: str = "smooth"  # "smooth" (half-cosine ramp, merged short gaps) or "linear" (former): see rest_hold
    feedback: str = "shift"

    def __post_init__(self) -> None:
        if self.topo_mode not in TOPO_MODES:
            raise ValueError(f"hand_first topo_mode {self.topo_mode!r}: one of {TOPO_MODES}")
        if int(self.topo_stride) < 1:
            raise ValueError(f"hand_first topo_stride {self.topo_stride!r}: must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Ordered plain dictionary matching :data:`DEFAULTS`."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, overrides: dict[str, Any] | None = None, *, robot: str | None = None) -> HOIConfig:
        """Build a validated config from ``overrides`` and resolve robot-specific defaults."""
        valid = {f.name for f in dataclasses.fields(cls)}
        raw = dict(overrides or {})
        unknown = set(raw) - valid
        if unknown:
            raise KeyError(f"hand_first: unknown settings {sorted(unknown)}")
        if "topo_lift_m" in raw and isinstance(raw["topo_lift_m"], list):
            raw["topo_lift_m"] = tuple(raw["topo_lift_m"])
        cfg = cls(**raw)
        if robot is not None:
            for key, value in robot_settings(robot).items():
                cur = getattr(cfg, key)
                if cur is None:
                    setattr(cfg, key, value)
                elif key == "hand" and cur != value:
                    raise ValueError(f"hand_first: hand {cur!r} is not {robot}'s hand {value!r}")
        return cfg

    @classmethod
    def fast(cls, overrides: dict[str, Any] | None = None, *, robot: str | None = None) -> HOIConfig:
        """The settings of ``hand_first_fast`` (:class:`~extreme_motion_retargeting.tasks.hoi.pipeline.HOIFastPipeline`):
        the same cascade with the ``keypoints_fast`` floating hands, 2 IK steps per frame (pass 2 warm-started
        along pass 1's motion, at most 40 self-collision rows chosen once per frame, no overlap allowed between
        the two hands' collision spheres (their finger poses are less exact), 16 foot floor points), 2
        smoothing iterations (plus one for the elbows), pass 3 only on the frames where the smoothed trajectory
        breaks a hard row or a head pin holds (the smoothing then keeps the floor margin and the swing feet a
        little stiffer), one head re-push round with the object placed before pass 2, 64-point head hulls
        and the object topology solved on every 4th frame. ``qp_ruiz`` False (no Ruiz scaling of the body
        QPs) also selects the cheaper pair selection and tracking checks of
        :class:`~extreme_motion_retargeting.tasks.hoi.body_stage.BodyStage`. ``overrides``: further settings
        on top."""
        from extreme_motion_retargeting.tasks.hoi.floating import KEYPOINTS_FAST_PRESET

        base: dict[str, Any] = {
            "preset": KEYPOINTS_FAST_PRESET,
            "steps_per_frame": 2,
            "sc_max_rows": 40,
            "sc_hand_hand_margin_m": 0.0,
            "sc_substep_reuse": True,
            "floor_point_rows": 16,
            "pass2_warm": True,
            "qp_ruiz": False,
            "smooth_iters": 2,
            "smooth_active_rounds": 2,
            "smooth_w_knee_deg": 2.5,
            "smooth_elbow_extra_iters": 1,
            "smooth_elbow_hold_iters": 1,
            "track_steps": 1,
            "track_gated": True,
            "head_rounds": 1,
            "head_preplace": True,
            "head_hull_points": 64,
            "head_robot_hull_points": 64,
            "topo_mode": "decimated",
            "topo_stride": 4,
            # the jitter fixes made default for hand_first on 2026-12-08 were not measured on hand_first_fast: it
            # keeps the former settings
            "stance_lock_frames": 0,
            "rest_ramp": "linear",
            "rest_ramp_frames": 4,
            "smooth_w_limit_deg": 0.0,
        }
        if overrides:
            base.update(overrides)
        return cls.from_dict(base, robot=robot)


DEFAULTS: dict[str, Any] = HOIConfig().to_dict()


@dataclass
class TwoStageConfig:
    """Typed settings of :class:`~extreme_motion_retargeting.tasks.hoi.two_stage.TwoStagePipeline` (``two_stage``):
    its hand stage (``tasks/hoi/hand_stage.py``), body solve (``tasks/hoi/body_solver.py``) and held object
    (``tasks/hoi/held_object.py``). A setting left at None takes the stage's or the robot's own default.
    """

    # hand stage
    hand: str | None = None
    preset: str = "keypoints"
    object_parts: str | None = None
    object_parts_arctic: str | None = None
    object_parts_humoto: str | None = None
    object_max_planes: int = 32
    delta_max_mm_with_parts: float = 4.5
    near_m: float = 0.05
    far_m: float = 0.25
    near_rot_sigma_frames: float = 6.0
    near_pos_sigma_frames: float = 3.0
    free_sigma_frames: float = 6.0
    contact_ramp: int = 10
    wrist_rows: bool | None = None
    topology_stride: int | None = None
    hold_keyframe_stride: int | None = None
    refit: bool = True
    refit_mm: float = 3.0
    refit_deg: float = 2.0
    refit_sigma_frames: float = 2.0
    # body: causal sweep
    body_config: str | None = None
    sweep_steps: int = 2
    palm_pos_weight: float = 300.0
    palm_rot_weight: float = 100.0
    palm_free_scale: float = 0.1
    plant_weight: float = 1000.0
    no_slip_weight: float = 5000.0
    pelvis_pos_weight: float = 300.0
    torso_rot_weight: float = 200.0
    forearm_weight: float | None = None
    sc_select_m: float = 0.05
    sc_hand_hand_margin_m: float = -0.003
    floor_sphere_rows: int = 16
    floor_rows_safe_m: float = 0.03
    # body: banded refine and gated projection
    refine_iters: int = 3
    refine_w_acc: float = 1.4
    refine_w_pelvis_acc: float = 8.0
    refine_w_rot_acc: float = 1.0
    refine_w_palm_mm: float = 3.0
    refine_w_palm_deg: float = 3.0
    refine_w_foot_mm: float = 5.0
    refine_w_prior: float = 5.0
    refine_w_trunk_deg: float = 10.0
    refine_w_arm_dir_cm: float = 2.0
    refine_w_elbow_cm: float = 5.0
    refine_w_knee_deg: float = 2.0
    refine_w_floor_mm: float = 30.0
    refine_w_self_mm: float = 1.0
    refine_damping: float = 30.0
    projection: bool = True
    projection_median: int | None = None  # running median of the projection's correction (frames; None: BODY_DEFAULTS, 3)
    # held object and head
    object_rows: bool = True
    object_spheres: int = 24
    head_relation: bool = True
    head_near_m: float = 0.20
    head_far_m: float = 0.30
    head_max_offset_m: float = 0.08
    head_clearance_m: float = 0.003
    rest_speed_mps: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        """Ordered plain dictionary matching :data:`TWO_STAGE_DEFAULTS`."""
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, overrides: dict[str, Any] | None = None, *, robot: str | None = None) -> TwoStageConfig:
        """Build a validated config from ``overrides`` and resolve the robot's ``hand`` / ``body_config``."""
        valid = {f.name for f in dataclasses.fields(cls)}
        raw = dict(overrides or {})
        unknown = set(raw) - valid
        if unknown:
            raise KeyError(f"two_stage: unknown settings {sorted(unknown)}")
        cfg = cls(**raw)
        if robot is not None:
            for key, value in robot_settings(robot).items():
                cur = getattr(cfg, key)
                if cur is None:
                    setattr(cfg, key, value)
                elif key == "hand" and cur != value:
                    raise ValueError(f"two_stage: hand {cur!r} is not {robot}'s hand {value!r}")
        return cfg


TWO_STAGE_DEFAULTS: dict[str, Any] = TwoStageConfig().to_dict()

TWO_STAGE_TO_HAND_FIRST: dict[str, str] = {
    "sweep_steps": "steps_per_frame",
    "refine_iters": "smooth_iters",
    "refine_w_acc": "smooth_w_acc",
    "refine_w_pelvis_acc": "smooth_w_pelvis_acc",
    "refine_w_rot_acc": "smooth_w_rot_acc",
    "refine_w_palm_mm": "smooth_w_palm_mm",
    "refine_w_palm_deg": "smooth_w_palm_deg",
    "refine_w_foot_mm": "smooth_w_foot_mm",
    "refine_w_prior": "smooth_w_prior",
    "refine_w_trunk_deg": "smooth_w_trunk_deg",
    "refine_w_arm_dir_cm": "smooth_w_arm_dir_cm",
    "refine_w_elbow_cm": "smooth_w_elbow_cm",
    "refine_w_knee_deg": "smooth_w_knee_deg",
    "refine_w_floor_mm": "smooth_w_floor_mm",
    "refine_w_self_mm": "smooth_w_self_mm",
    "refine_damping": "smooth_damping",
}

# The names of the two-stage settings up to 0.1.8 (the method's development name was ``arch_b``), kept as aliases.
ArchBConfig = TwoStageConfig
ARCH_B_DEFAULTS = TWO_STAGE_DEFAULTS
ARCH_B_TO_HAND_FIRST = TWO_STAGE_TO_HAND_FIRST


def robot_settings(robot: str) -> dict[str, str]:
    """The robot-configuration settings of a humanoid-with-hands ``robot``: ``hand`` (its hand) and
    ``body_config`` (the locomotion config ``smplx_to_<its body>``)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    hoi = HOIRobotConfig.load(robot)
    return {"hand": hoi.hand, "body_config": f"{HUMAN_MODEL}_to_{hoi.body}"}


# HOI's own floor and self-collision settings for the body, in place of the locomotion defaults: floor rows on the
# spheres of every link other than the feet (the locomotion floor ``body_points`` are turned off) and link-pair
# sphere self-collision ("links") instead of the locomotion capsule self-collision, whose capsule YAMLs have no hand
# links.
HOI_BODY_SELF_COLLISION: dict[str, dict[str, Any]] = {
    "unitree_g1": {"max_rows": 64, "gain": 30.0, "margin": 0.002, "selection": "links",
                   "extra_pairs": (("torso_link", "left_shoulder_yaw_link"), ("torso_link", "right_shoulder_yaw_link")),
                   "zero_pose_clearance": True, "penalty": 1e8, "pairs_per_link": 4, "multi_links": 4},
    # H2: the 6 mm margin of its locomotion config (thigh capsules), G1's relaxation penalty (frax's default, 1e6,
    # lets the rows give way 100x more readily) and zero-pose clearance (as smplx_to_unitree_h2.json)
    "unitree_h2": {"max_rows": 64, "gain": 30.0, "margin": 0.006, "selection": "links", "pairs_per_link": 4,
                   "multi_links": 4, "zero_pose_clearance": True, "penalty": 1e8},
    # RP1: H2's settings (its locomotion config's capsule margin is 6 mm too); pairs nearer than the margin at the
    # zero pose (elbows bent 90 deg, hands by the hips) keep their zero-pose clearance
    "roboparty_rp1": {"max_rows": 64, "gain": 30.0, "margin": 0.006, "selection": "links", "pairs_per_link": 4,
                      "multi_links": 4, "zero_pose_clearance": True, "penalty": 1e8},
}


# Locomotion joint-limit overrides HOI leaves out: HOI keeps the robot's own limits for these joints.
HOI_UNLOCKED_JOINTS = ("head_pitch_joint", "head_yaw_joint")
# HOI's stance and smoothing settings in place of the locomotion defaults: the no-slip stance task without the stance
# target lock (target_lock_frames 0, no_slip_weight 600, no ramp-in, a 2-frame blend, no push-off speed gate
# (speed_fade 0); HOI's own no_slip_weight / plant_weight and stance_lock_* settings apply on top) and no root velocity
# or SCA-local smoothing (both weights 0).
HOI_BODY_CONTACT_LOCK = {"target_lock_frames": 0, "no_slip_weight": 600.0, "ramp_in_frames": 0, "blend_frames": 2,
                         "speed_fade": 0.0}
HOI_BODY_SOLVER = {"root_smooth_weight": 0.0, "sca_smooth_weight": 0.0}


def load_body_config(body_config: str) -> Any:
    """The locomotion config named by the ``body_config`` setting (``smplx_to_unitree_g1``), with HOI's floor and
    self-collision settings (``HOI_BODY_SELF_COLLISION``) in place of the locomotion defaults, without the
    locomotion limits of ``HOI_UNLOCKED_JOINTS`` and with HOI's stance / smoothing settings
    (``HOI_BODY_CONTACT_LOCK``, ``HOI_BODY_SOLVER``)."""
    from extreme_motion_retargeting.tasks.locomotion.config import SelfCollisionSpec, load_locomotion_config

    human, _, body_robot = str(body_config).partition("_to_")
    lcfg = load_locomotion_config(human, body_robot) if body_robot else load_locomotion_config(body_config)
    if lcfg.robot not in HOI_BODY_SELF_COLLISION:
        raise ValueError(f"{lcfg.name}: no HOI body self-collision settings for {lcfg.robot!r}")
    floor = dataclasses.replace(lcfg.floor, body_points=None)
    # HOI drops the locomotion head lock (H2 head joints held at 0): the head joints keep the robot's own limits
    limits = {k: v for k, v in lcfg.joint_limit_overrides.items() if k not in HOI_UNLOCKED_JOINTS}
    return dataclasses.replace(lcfg, floor=floor, joint_limit_overrides=limits,
                               self_collision=SelfCollisionSpec(**HOI_BODY_SELF_COLLISION[lcfg.robot]),
                               contact_lock=dataclasses.replace(lcfg.contact_lock, **HOI_BODY_CONTACT_LOCK),
                               solver=dataclasses.replace(lcfg.solver, **HOI_BODY_SOLVER))


def torso_link(lcfg: Any) -> str:
    """The robot torso: the link of the locomotion frame that tracks the human ``spine3`` (G1 / H2: ``torso_link``)."""
    links = [f.robot for f in lcfg.frames if f.human == TORSO_HUMAN_JOINT]
    if len(links) != 1:
        raise ValueError(f"{lcfg.name}: {len(links)} frames track {TORSO_HUMAN_JOINT}, the torso needs one")
    return links[0]


def foot_links(model_config: Any) -> tuple[str, str]:
    """(left, right) foot links: the foot end effectors' links (G1: ankle_roll_link, H2: ankle_pitch_link),
    as the evaluator's foot samples."""
    ee = model_config.end_effectors
    return tuple(model_config.joint_to_child[ee[k].parent_joint] for k in FOOT_EFFECTORS)


def arm_links() -> tuple[str, str, str]:
    """Shoulder, elbow and wrist points of an arm (link suffixes): the evaluator's arm segments
    (``eval.hoi.ROBOT_SEGMENTS``: upper arm shoulder_roll -> elbow, forearm elbow -> wrist_roll)."""
    from extreme_motion_retargeting.eval.hoi import ROBOT_SEGMENTS

    ua, fa = ROBOT_SEGMENTS["upper_arm"], ROBOT_SEGMENTS["forearm"]
    assert ua[1] == fa[0]
    return ua[0], ua[1], fa[1]


__all__ = [
    "ARCH_B_DEFAULTS",
    "ARCH_B_TO_HAND_FIRST",
    "DEFAULTS",
    "FINGER_MODES",
    "FOOT_EFFECTORS",
    "HOI_BODY_CONTACT_LOCK",
    "HOI_BODY_SELF_COLLISION",
    "HOI_BODY_SOLVER",
    "HOI_UNLOCKED_JOINTS",
    "HUMAN_MODEL",
    "TOPO_MODES",
    "TORSO_HUMAN_JOINT",
    "TWO_STAGE_DEFAULTS",
    "TWO_STAGE_TO_HAND_FIRST",
    "ArchBConfig",
    "HOIConfig",
    "TwoStageConfig",
    "arm_links",
    "foot_links",
    "load_body_config",
    "robot_settings",
    "torso_link",
]
