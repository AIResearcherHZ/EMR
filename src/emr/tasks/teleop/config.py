"""Derived configurations for streaming locomotion and dexterous teleoperation."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from emr import params
from emr.tasks.dexterous.config import TaskConfig, load_task_config
from emr.tasks.locomotion.config import FrameSpec, LocomotionConfig, load_locomotion_config
from emr.tasks.teleop.filters import HAND_KEYPOINT_KALMAN, SE3KalmanParams
from emr.tasks.teleop.types import HandInputMode, HandSide, TeleopMode

if TYPE_CHECKING:
    from emr.robots.config import RobotConfig
    from emr.robots.humanoid import HumanoidConfig

FrameRole = Literal["root", "chest", "left_hand", "right_hand", "left_foot", "right_foot", "limb"]
_F4 = ("index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class HandKeypointSpec:
    """21-keypoint robot hand link correspondence without importing JAX."""

    links: tuple[str, ...]
    palm_links: tuple[str, str]
    collision_excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.links) != 21:
            raise ValueError(f"HandKeypointSpec requires 21 links, got {len(self.links)}")


HAND_KEYPOINT_SPECS: dict[str, HandKeypointSpec] = {
    "sharpa_wave": HandKeypointSpec(
        (
            "right_hand_C_MC",
            "right_thumb_MC",
            "right_thumb_MCP_VL",
            "right_thumb_DP",
            "right_thumb_fingertip",
            *(lk for f in _F4 for lk in (f"right_{f}_PP", f"right_{f}_MP", f"right_{f}_DP", f"right_{f}_fingertip")),
        ),
        ("right_index_MCP_VL", "right_middle_MCP_VL"),
        ("right_thumb_CMC_VL", *(f"right_{f}_MCP_VL" for f in _F4)),
    ),
    "unitree_dex5": HandKeypointSpec(
        (
            "base_link00",
            "Link_12R",
            "Link_13R",
            "Link_14R",
            "thumb_tip_R",
            *(
                lk
                for k, f in zip((2, 3, 4, 5), _F4, strict=True)
                for lk in (f"Link_{k}2R", f"Link_{k}3R", f"Link_{k}4R", f"{f}_tip_R")
            ),
        ),
        ("Link_22R", "Link_32R"),
        ("Link_11R", *(f"Link_{k}1R" for k in (2, 3, 4, 5))),
    ),
    "wuji_hand2": HandKeypointSpec(
        (
            "r_mount",
            "r_thumb_proximal_abd",
            "r_thumb_middle",
            "r_thumb_distal",
            "r_thumb_tip",
            *(
                lk
                for f in ("index_finger", "middle_finger", "ring_finger", "pinky")
                for lk in (f"r_{f}_proximal_abd", f"r_{f}_middle", f"r_{f}_distal", f"r_{f}_tip")
            ),
        ),
        ("r_index_finger_proximal", "r_middle_finger_proximal"),
        (
            "r_thumb_proximal",
            "r_index_finger_proximal",
            "r_middle_finger_proximal",
            "r_ring_finger_proximal",
            "r_pinky_proximal",
        ),
    ),
    "rp_hand": HandKeypointSpec(
        (
            "base_link",
            "finger11_link",
            "finger12_link",
            "finger13_link",
            "thumb_tip_R",
            *(
                lk
                for k, f in zip((2, 3, 4, 5), _F4, strict=True)
                for lk in (f"finger{k}1_link", f"finger{k}2_link", f"{f}_dip_R", f"{f}_tip_R")
            ),
        ),
        ("finger21_link", "finger31_link"),
    ),
    "linker_hand_l20": HandKeypointSpec(
        (
            "wrist_site",
            "thumb_metacarpals",
            "thumb_proximal",
            "thumb_distal",
            "thumb_tip",
            *(lk for f in _F4 for lk in (f"{f}_proximal", f"{f}_middle", f"{f}_distal", f"{f}_tip")),
        ),
        ("index_proximal", "middle_proximal"),
        ("thumb_metacarpals_base1", "thumb_metacarpals_base2", *(f"{f}_metacarpals" for f in _F4)),
    ),
    "linker_hand_o6": HandKeypointSpec(
        (
            "rh_hand_base_link",
            "rh_thumb_metacarpals",
            "rh_thumb_distal",
            "rh_thumb_ip_site",
            "rh_thumb_tip",
            *(lk for f in _F4 for lk in (f"rh_{f}_proximal", f"rh_{f}_distal", f"rh_{f}_dip_site", f"rh_{f}_tip")),
        ),
        ("rh_index_proximal", "rh_middle_proximal"),
    ),
    "brainco_revo2": HandKeypointSpec(
        (
            "right_base_link",
            "right_thumb_proximal_link",
            "right_thumb_distal_link",
            "right_thumb_ip_site",
            "right_thumb_tip_link",
            *(
                lk
                for f in _F4
                for lk in (
                    f"right_{f}_proximal_link",
                    f"right_{f}_distal_link",
                    f"right_{f}_dip_site",
                    f"right_{f}_tip_link",
                )
            ),
        ),
        ("right_index_proximal_link", "right_middle_proximal_link"),
    ),
}
SHIPPED_LOCOMOTION_ROBOTS: tuple[str, ...] = (
    "unitree_g1",
    "unitree_h2",
    "tienkung",
    "agibot_x2",
    "agibot_a3",
    "booster_k1",
    "booster_t1",
    "roboparty_rp1",
    "limx_oli",
    "fourier_n1",
    "engineai_pm01",
    "engineai_t800",
    "unitree_r1",
    "unitree_r1_air",
)
LOCOMOTION_SUBSTEPS: dict[str, int] = {"booster_t1": 6, "booster_k1": 6}
LOCOMOTION_FOOT_ROT_CUTOFF_HZ: dict[str, float | None] = {"roboparty_rp1": None}
"""Foot orientation filter cutoff (``input_foot_rot_min_cutoff_hz``) of the humanoids that differ from the default
4 Hz; None turns the filter off. RoboParty RP1 keeps it off: in ``five_point`` / ``four_point`` the lagging foot
orientation straightened its knees by about 15 deg in walking (limb error 8.7 -> 11.9 deg at 4 Hz)."""
SHIPPED_DEXTEROUS_ROBOTS: tuple[str, ...] = (
    "sharpa_wave",
    "unitree_dex5",
    "linker_hand_l20",
    "linker_hand_o6",
    "brainco_revo2",
    "rp_hand",
)
_ROLE_JOINTS: tuple[tuple[FrameRole, frozenset[str]], ...] = (
    ("left_hand", frozenset({"left_wrist", "LeftHand"})),
    ("right_hand", frozenset({"right_wrist", "RightHand"})),
    ("left_foot", frozenset({"left_ankle", "left_foot", "LeftFoot", "LeftToeBase"})),
    ("right_foot", frozenset({"right_ankle", "right_foot", "RightFoot", "RightToeBase"})),
    ("chest", frozenset({"spine1", "spine2", "spine3", "Spine1", "Spine2", "Chest"})),
)
_LEG_LIMB_JOINTS = frozenset(
    {"left_hip", "right_hip", "left_knee", "right_knee", "LeftLeg", "RightLeg", "LeftShin", "RightShin"}
)
_REFRAME_KEYS = frozenset(
    {
        "mode",
        "ee_pos_weight",
        "ee_rot_weight",
        "foot_pos_weight",
        "root_pos_weight",
        "root_rot_weight",
        "chest_rot_weight",
        "limb_rot_weight_scale",
        "leg_limb_rot_weight_scale",
    }
)


def classify_frame_role(frame: FrameSpec) -> FrameRole:
    """The role of a frame task in teleoperation: root, left / right hand, left / right foot, chest or limb."""
    return (
        "root"
        if frame.position == "root"
        else next((r for r, ns in _ROLE_JOINTS if frame.human in ns or frame.rot_joint in ns), "limb")
    )


def _check_dz(obj: Any, *names: str) -> None:
    for nm in names:
        dz = getattr(obj, nm)
        if dz is not None and not (len(dz) == 2 and 0.0 <= dz[0] < dz[1] < math.inf):
            raise ValueError(f"{nm} must be None or (inner, outer) with 0 <= inner < outer")


@dataclass(frozen=True)
class TeleopFrameSpec:
    """Tracked robot frame in streaming locomotion IK, supporting link-local offsets."""

    robot: str
    human: str
    pos_weight: float
    rot_weight: float
    role: FrameRole
    position: str = "upper"
    rot_offset_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    human_rot: str | None = None
    local_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if (
            self.pos_weight < 0.0
            or self.rot_weight < 0.0
            or abs(np.linalg.norm(self.rot_offset_wxyz) - 1.0) > 1e-6
            or len(self.local_offset) != 3
            or not np.all(np.isfinite(self.local_offset))
        ):
            raise ValueError(f"frame {self.robot}: invalid weights, rot_offset_wxyz, or local_offset")

    @property
    def rot_joint(self) -> str:
        return self.human_rot if self.human_rot is not None else self.human

    def rot_offset_matrix(self) -> np.ndarray:
        return FrameSpec.rot_offset_matrix(self)  # type: ignore[arg-type]

    def local_transform(self) -> np.ndarray:
        return FrameSpec.local_transform(self)  # type: ignore[arg-type]


def _derive_teleop_frames(
    base: LocomotionConfig,
    robot_cfg: HumanoidConfig,
    *,
    mode: TeleopMode,
    ee_pos_weight: float,
    ee_rot_weight: float,
    foot_pos_weight: float | None,
    root_pos_weight: float | None,
    root_rot_weight: float | None,
    chest_rot_weight: float,
    limb_rot_weight_scale: float,
    leg_limb_rot_weight_scale: float,
) -> tuple[TeleopFrameSpec, ...]:
    derived = []
    by_link_rot = {f.robot: f.rot_offset_wxyz for f in base.frames}
    has_hand = {"left_hand": False, "right_hand": False}
    for f in base.frames:
        role = classify_frame_role(f)
        if role in has_hand:
            has_hand[role] = True
        if (mode == "five_point" and role == "limb") or (
            mode in ("four_point", "anchor5") and role in ("limb", "chest")
        ):
            continue
        if role == "root":
            pw = max(f.pos_weight, ee_pos_weight) if root_pos_weight is None else root_pos_weight
            rw = f.rot_weight if root_rot_weight is None else root_rot_weight
        elif role == "chest":
            pw = 0.0
            rw = chest_rot_weight if f.rot_weight > 0.0 else 0.0
        elif role in ("left_hand", "right_hand"):
            pw = ee_pos_weight if f.pos_weight > 0.0 else 0.0
            rw = ee_rot_weight if f.rot_weight > 0.0 else 0.0
        elif role in ("left_foot", "right_foot"):
            # full mode tracks the thighs and shins too: feet at twice the hands' weight, so those orientation
            # targets bend the knees without pulling the feet off their targets
            fpw = (
                max((2.0 if mode == "full" else 1.0) * ee_pos_weight, f.pos_weight)
                if foot_pos_weight is None
                else foot_pos_weight
            )
            pw = fpw if f.pos_weight > 0.0 else 0.0
            rw = ee_rot_weight if f.rot_weight > 0.0 else 0.0
        else:
            sc = (
                leg_limb_rot_weight_scale
                if (f.human in _LEG_LIMB_JOINTS or f.rot_joint in _LEG_LIMB_JOINTS)
                else limb_rot_weight_scale
            )
            pw = f.pos_weight * sc
            rw = f.rot_weight * sc
        derived.append(
            TeleopFrameSpec(f.robot, f.human, float(pw), float(rw), role, f.position, f.rot_offset_wxyz, f.human_rot)
        )
    hand_human = {
        "left_hand": "LeftHand" if base.human_model == "soma" else "left_wrist",
        "right_hand": "RightHand" if base.human_model == "soma" else "right_wrist",
    }
    for sr in ("left_hand", "right_hand"):
        if not has_hand[sr]:
            ee = robot_cfg.end_effectors[sr]
            link = robot_cfg.joint_to_child[ee.parent_joint]
            derived.append(
                TeleopFrameSpec(
                    link,
                    hand_human[sr],
                    float(ee_pos_weight),
                    0.0,
                    sr,
                    "upper",
                    by_link_rot.get(link, (1.0, 0.0, 0.0, 0.0)),
                    local_offset=ee.offset,
                )
            )
    return tuple(derived)


@dataclass(frozen=True)
class LocomotionTeleopConfig:
    """Streaming locomotion retargeting configuration derived from EMR's humanoid & IK configs.

    Online-robustness fields: ``gain`` None closes 95 % of the task error per frame (``0.95 / dt``), a number caps
    it; ``max_step_dt`` (s) caps the frame interval a timestamp gap is integrated over; ``joint_accel_limit``
    (rad/s^2, None off) bounds the frame-to-frame joint acceleration by a soft constraint of relaxation penalty
    ``joint_accel_penalty``; ``input_rot_gate_rad`` (None off) holds a tracked rotation that jumped further than
    this from its last accepted value, for at most ``input_gate_hold_s`` (a tracker flip); ``self_collision_margin``
    (m, None: the locomotion config's) is the self-collision clearance; ``workspace_clamp`` projects hand targets
    into each arm's reach.

    Smoothing and weight fields: ``joint_accel_weight`` / ``root_accel_weight`` weight the change of the frame's
    joint / root velocity from the previous frame's (a frame-level reference shared by all substeps; scaled by
    ``30 dt`` below 30 Hz so a slow stream is not held back); ``limb_rot_weight_scale``
    scales the base config's arm and chest-limb orientation weights, ``leg_limb_rot_weight_scale`` its thigh and shin
    orientation weights (strong enough that a trunk-root robot follows the human knee bend instead of standing on a
    straight knee); ``foot_pos_weight`` is the foot position weight, None: ``ee_pos_weight`` in the sparse modes and
    twice it in full mode, so the leg orientation targets do not pull the feet off their targets.

    Input-filter options, all off by default: ``input_pos_isotropic`` gives the One-Euro position filter one
    cutoff per tracked point from its 3-D speed; ``input_pos_gate_m`` (None off) replaces a tracked position further
    than this (plus ``input_pos_gate_speed_gain`` times its last step) from both its last value and its
    constant-velocity prediction by that prediction, for at most ``input_pos_gate_hold_s`` (a tracker spike), before
    the One-Euro filter sees it (:class:`~.filters.CausalPositionGate`); ``input_pos_deadzone_m`` and
    ``input_rot_deadzone_rad`` ``(inner, outer)`` hold a filtered position / orientation while it moves less than
    ``inner`` and follow it fully beyond ``outer`` (stationary micro-jitter); ``input_kalman`` (None: One-Euro)
    filters tracked poses with the adaptive SE(3) Kalman filter instead, whose own gate replaces
    ``input_rot_gate_rad``. :data:`ROBUST_LOCOMOTION_INPUT_FILTER` (One-Euro + gate + deadzone) and
    :data:`HYBRID_LOCOMOTION_INPUT_FILTER` (SE(3) Kalman + deadzone) hold tuned presets.

    Foot orientation: ``input_foot_rot_min_cutoff_hz`` (default 4 Hz; :meth:`from_robot` takes the robot's entry in
    :data:`LOCOMOTION_FOOT_ROT_CUTOFF_HZ` when it is not given; None: the foot trackers' orientation goes through the
    shared input filter, the earlier behaviour) filters the orientation of the two foot trackers with their own
    causal One-Euro SO(3) filter (cutoff ``input_foot_rot_min_cutoff_hz + input_foot_rot_beta * speed``) in place of
    the shared one. A human foot turns flat within one or two frames at touch-down and lift-off; followed at the
    end-effector gain, that is a one-frame jerk of the robot foot. 4 Hz cuts large spikes in walking from 5.6 to 3.2
    per 100 frames (12 humanoids x 3 modes) with hand / foot / limb error unchanged; 2 Hz cuts them to 1.6 but
    lags enough to bend the knees differently in sparse modes and to tip fast side kicks into another hip solution.

    Pelvis height: ``root_z_weight_scale`` (default 1) multiplies the pelvis position weight along the vertical only.
    5 holds the pelvis at its target when the hands pull the torso up (overhead reaches), which halves the knee
    dips that follow on a straight stance leg, but adds large joint jerks in fast fight / dance moves (opt-in).

    Hip gimbal: each leg's three hip joints form a gimbal whose first and third axes line up at one value of the
    middle joint (hip roll: +-90 deg on Unitree G1, -60 deg on the right leg of Unitree H2, whose hip yaw axis is
    tilted). Past that value the hip is on its other, twisted branch: the same foot pose with hip pitch and yaw turned
    by about 180 deg. A fast side kick can carry the leg there, and the step-by-step solve then stays twisted until
    the leg comes down. ``hip_gimbal_margin_deg`` (default 10) keeps the middle hip joint that far on the near side
    of its singular value (a narrower joint range in teleop only); None: the full joint range, the earlier
    behaviour."""

    robot: str
    mode: TeleopMode
    human_model: str
    base_config: LocomotionConfig
    robot_config: HumanoidConfig
    frames: tuple[TeleopFrameSpec, ...]
    fps: float = 60.0
    max_step_dt: float = 0.1
    gain: float | None = None
    substeps: int = 3
    ee_pos_weight: float = 200.0
    ee_rot_weight: float = 80.0
    foot_pos_weight: float | None = None
    root_pos_weight: float | None = None
    root_rot_weight: float | None = None
    chest_rot_weight: float = 60.0
    limb_rot_weight_scale: float = 0.25
    leg_limb_rot_weight_scale: float = 1.5
    posture_weight: float = 8.0
    posture_gain: float = 20.0
    nullspace_posture: bool = True
    ee_damping_scale: float = 0.2
    limb_damping_scale: float = 0.25
    ee_pos_tol_m: float = 0.015
    ee_rot_tol_deg: float = 3.0
    workspace_clamp: bool = True
    self_collision: bool = True
    self_collision_margin: float | None = 0.01
    floor_constraint: bool = True
    causal_stance_lock: bool = False
    input_pos_min_cutoff_hz: float = 1.8
    input_pos_beta: float = 25.0
    input_rot_min_cutoff_hz: float = 1.8
    input_rot_beta: float = 10.0
    input_d_cutoff_hz: float = 10.0
    input_rot_gate_rad: float | None = 1.5
    input_gate_hold_s: float = 0.5
    input_pos_isotropic: bool = False
    input_pos_gate_m: float | None = None
    input_pos_gate_hold_s: float = 0.075
    input_pos_gate_speed_gain: float = 0.25
    input_pos_deadzone_m: tuple[float, float] | None = None
    input_rot_deadzone_rad: tuple[float, float] | None = None
    input_kalman: SE3KalmanParams | None = None
    output_vel_limit_scale: float = 1.0
    joint_accel_weight: float = 60.0
    root_accel_weight: float = 2.0
    joint_accel_limit: float | None = 400.0
    joint_accel_penalty: float = 1e5
    input_foot_rot_min_cutoff_hz: float | None = 4.0
    input_foot_rot_beta: float = 0.0
    root_z_weight_scale: float = 1.0
    hip_gimbal_margin_deg: float | None = 10.0

    def __post_init__(self) -> None:
        if (
            self.mode not in ("full", "five_point", "four_point", "anchor5")
            or not (0.0 < self.fps < math.inf)
            or not (0.0 < self.max_step_dt < math.inf)
            or (self.gain is not None and not (0.0 < self.gain < math.inf))
        ):
            raise ValueError("invalid mode, fps, max_step_dt, or gain")
        if (
            self.substeps < 1
            or min(
                self.ee_pos_weight,
                self.ee_pos_tol_m,
                self.ee_rot_tol_deg,
                self.output_vel_limit_scale,
                self.joint_accel_penalty,
            )
            <= 0.0
            or min(
                self.ee_rot_weight,
                self.posture_weight,
                self.posture_gain,
                self.limb_rot_weight_scale,
                self.leg_limb_rot_weight_scale,
                self.joint_accel_weight,
                self.root_accel_weight,
                self.input_gate_hold_s,
                self.input_pos_gate_hold_s,
                self.input_pos_gate_speed_gain,
            )
            < 0.0
        ):
            raise ValueError("invalid substeps, weights, tolerances, or scales")
        if (
            (self.joint_accel_limit is not None and not self.joint_accel_limit > 0.0)
            or (self.self_collision_margin is not None and not self.self_collision_margin >= 0.0)
            or (self.input_rot_gate_rad is not None and not self.input_rot_gate_rad > 0.0)
            or (self.input_pos_gate_m is not None and not self.input_pos_gate_m > 0.0)
        ):
            raise ValueError("invalid optional limit, margin, or gate threshold")
        if self.input_foot_rot_min_cutoff_hz is not None and not 0.0 < self.input_foot_rot_min_cutoff_hz < math.inf:
            raise ValueError("input_foot_rot_min_cutoff_hz must be None or finite and > 0")
        if not 0.0 <= self.input_foot_rot_beta < math.inf:
            raise ValueError("input_foot_rot_beta must be finite and >= 0")
        if not 0.0 < self.root_z_weight_scale < math.inf:
            raise ValueError("root_z_weight_scale must be finite and > 0")
        if self.hip_gimbal_margin_deg is not None and not 0.0 <= self.hip_gimbal_margin_deg < 90.0:
            raise ValueError("hip_gimbal_margin_deg must be None or in [0, 90)")
        _check_dz(self, "input_pos_deadzone_m", "input_rot_deadzone_rad")
        if sum(f.role == "root" for f in self.frames) != 1 or (
            {"left_hand", "right_hand", "left_foot", "right_foot"} - {f.role for f in self.frames}
        ):
            raise ValueError(f"{self.robot}: teleop config requires one root frame and all four EE roles")

    @property
    def root_frame_index(self) -> int:
        return next(i for i, f in enumerate(self.frames) if f.role == "root")

    def frames_by_role(self, role: FrameRole) -> tuple[TeleopFrameSpec, ...]:
        return tuple(f for f in self.frames if f.role == role)

    def replace(self, **changes: Any) -> LocomotionTeleopConfig:
        u = dataclasses.replace(self, **changes)
        return (
            dataclasses.replace(
                u,
                frames=_derive_teleop_frames(
                    u.base_config, u.robot_config, **{k: getattr(u, k) for k in _REFRAME_KEYS}
                ),
            )
            if ("frames" not in changes and (_REFRAME_KEYS & set(changes)))
            else u
        )

    @classmethod
    def from_robot(
        cls,
        robot: str = "unitree_g1",
        *,
        mode: TeleopMode = "full",
        human_model: str = "smplx",
        locomotion_config: LocomotionConfig | str | Path | None = None,
        fps: float = 60.0,
        gain: float | None = None,
        substeps: int | None = None,
        ee_pos_weight: float = 200.0,
        ee_rot_weight: float = 80.0,
        foot_pos_weight: float | None = None,
        root_pos_weight: float | None = None,
        root_rot_weight: float | None = None,
        chest_rot_weight: float = 60.0,
        limb_rot_weight_scale: float = 0.25,
        leg_limb_rot_weight_scale: float = 1.5,
        **kwargs: Any,
    ) -> LocomotionTeleopConfig:
        """``substeps`` None: the robot's entry in :data:`LOCOMOTION_SUBSTEPS`, else 3. ``input_foot_rot_min_cutoff_hz``
        not given: the robot's entry in :data:`LOCOMOTION_FOOT_ROT_CUTOFF_HZ`, else 4 Hz."""
        from emr.robots.humanoid import HumanoidConfig

        rcfg = HumanoidConfig.load(robot)
        if "input_foot_rot_min_cutoff_hz" not in kwargs:
            kwargs["input_foot_rot_min_cutoff_hz"] = LOCOMOTION_FOOT_ROT_CUTOFF_HZ.get(rcfg.name, 4.0)
        base = (
            load_locomotion_config(human_model, rcfg.name)
            if locomotion_config is None
            else (
                locomotion_config
                if isinstance(locomotion_config, LocomotionConfig)
                else load_locomotion_config(locomotion_config)
            )
        )
        fkw = {
            "mode": mode,
            "ee_pos_weight": ee_pos_weight,
            "ee_rot_weight": ee_rot_weight,
            "foot_pos_weight": foot_pos_weight,
            "root_pos_weight": root_pos_weight,
            "root_rot_weight": root_rot_weight,
            "chest_rot_weight": chest_rot_weight,
            "limb_rot_weight_scale": limb_rot_weight_scale,
            "leg_limb_rot_weight_scale": leg_limb_rot_weight_scale,
        }
        return cls(
            robot=rcfg.name,
            human_model=base.human_model,
            base_config=base,
            robot_config=rcfg,
            frames=_derive_teleop_frames(base, rcfg, **fkw),
            fps=fps,
            gain=gain,
            substeps=LOCOMOTION_SUBSTEPS.get(rcfg.name, 3) if substeps is None else substeps,
            **fkw,
            **kwargs,
        )


@dataclass(frozen=True)
class DexterousTeleopConfig:
    """Streaming dexterous hand retargeting configuration derived from EMR's hand & task configs.

    Input-filter options, all off by default: ``input_kp_isotropic`` gives the One-Euro keypoint filters one
    cutoff per keypoint from its 3-D speed; ``input_kp_gate_m`` (None off) replaces a wrist-relative keypoint
    further than this (plus ``input_kp_gate_speed_gain`` times its last step) from both its last value and its
    constant-velocity prediction by that prediction, for at most ``input_kp_gate_hold_s`` (a fingertip spike);
    ``input_kp_deadzone_m`` and ``wrist_rot_deadzone_rad`` ``(inner, outer)`` hold a filtered keypoint / wrist
    orientation while it moves less than ``inner`` and follow it fully beyond ``outer``; ``input_kp_palm_local``
    filters the wrist-relative keypoints in the raw palm frame instead of the world axes; ``input_kalman`` (None:
    One-Euro) filters wrist position, wrist-relative keypoints and palm orientation with the adaptive Kalman filters
    instead (see :data:`HAND_KEYPOINT_KALMAN`). :data:`ROBUST_DEXTEROUS_INPUT_FILTER` and
    :data:`HYBRID_DEXTEROUS_INPUT_FILTER` hold tuned presets.

    Rate caps: ``vel_cap_wrist_m_s`` bounds wrist translation by Euclidean norm; ``vel_cap_wrist_rad_s`` (None off)
    bounds commanded wrist angular speed via geodesic SLERP; ``vel_cap_theta_rad_s`` and ``acc_cap_theta_rad_s2``
    bound finger joint speed and acceleration (the effective finger speed near stops is also bounded by
    ``sqrt(2 * acc_cap * stop_dist)`` when ``acc_cap_theta_rad_s2`` is set)."""

    robot: str
    robot_config: RobotConfig
    task_config: TaskConfig
    keypoint_map: HandKeypointSpec
    side: HandSide = "right"
    bimanual: bool = False
    input_mode: HandInputMode = "keypoints"
    fps: float = 60.0
    sqp_iters: int = 6
    first_frame_iters: int = 20
    qp_tol: float = 1e-5
    tip_pos_weight: float = 25.0
    pinch_weight: float = 80.0
    pinch_activate_m: float = 0.060
    bone_dir_weight: float = 20.0
    pad_normal_weight: float = 40.0
    init_prior_weight: float = 5.0
    wrist_pos_weight: float = 80.0
    wrist_rot_weight: float = 500.0
    self_collision_weight: float = 45.0
    self_clearance_mm: float = 5.0
    bimanual_collision_weight: float = 45.0
    bimanual_clearance_mm: float = 6.0
    input_kp_min_cutoff_hz: float = 5.0
    input_kp_beta: float = 0.5
    wrist_rot_min_cutoff_hz: float = 5.0
    wrist_rot_beta: float = 0.3
    input_kp_isotropic: bool = False
    input_kp_gate_m: float | None = None
    input_kp_gate_hold_s: float = 0.075
    input_kp_gate_speed_gain: float = 0.25
    input_kp_deadzone_m: tuple[float, float] | None = None
    wrist_rot_deadzone_rad: tuple[float, float] | None = None
    input_kp_palm_local: bool = False
    input_kalman: SE3KalmanParams | None = None
    vel_cap_theta_rad_s: float = 12.0
    vel_cap_wrist_m_s: float = 1.5
    vel_cap_wrist_rad_s: float | None = 25.0
    acc_cap_theta_rad_s2: float | None = 120.0

    def __post_init__(self) -> None:
        if (
            self.side not in ("right", "left")
            or self.input_mode not in ("keypoints", "mano")
            or not (0.0 < self.fps < math.inf)
            or self.sqp_iters < 1
            or self.first_frame_iters < 1
            or self.pinch_activate_m <= 0.0
        ):
            raise ValueError("invalid side, input_mode, fps, sqp_iters, first_frame_iters, or pinch_activate_m")
        if (
            not (0.0 < self.vel_cap_theta_rad_s < math.inf)
            or not (0.0 < self.vel_cap_wrist_m_s < math.inf)
            or (self.vel_cap_wrist_rad_s is not None and not (0.0 < self.vel_cap_wrist_rad_s < math.inf))
        ):
            raise ValueError("invalid velocity caps")
        if (
            (self.input_kp_gate_m is not None and not self.input_kp_gate_m > 0.0)
            or self.input_kp_gate_hold_s < 0.0
            or self.input_kp_gate_speed_gain < 0.0
        ):
            raise ValueError("invalid input_kp_gate settings")
        _check_dz(self, "input_kp_deadzone_m", "wrist_rot_deadzone_rad")

    @property
    def thumb_map_path(self) -> str | None:
        return self.task_config.objective.init_thumb_map

    def replace(self, **changes: Any) -> DexterousTeleopConfig:
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_robot(
        cls,
        robot: str = "sharpa_wave",
        *,
        side: HandSide = "right",
        bimanual: bool = False,
        input_mode: HandInputMode = "keypoints",
        task_config: TaskConfig | str | Path | None = None,
        **kwargs: Any,
    ) -> DexterousTeleopConfig:
        """``substeps`` None: the robot's entry in :data:`LOCOMOTION_SUBSTEPS`, else 3. ``input_foot_rot_min_cutoff_hz``
        not given: the robot's entry in :data:`LOCOMOTION_FOOT_ROT_CUTOFF_HZ`, else 4 Hz."""
        from emr.robots.config import RobotConfig

        rcfg = RobotConfig.load(robot)
        tcfg = (
            load_task_config(params.task_config_path("dexterous", "mano", rcfg.name))
            if task_config is None
            else (task_config if isinstance(task_config, TaskConfig) else load_task_config(task_config))
        )
        if rcfg.name not in HAND_KEYPOINT_SPECS:
            raise KeyError(f"no 21-keypoint map registered for hand {rcfg.name!r}")
        obj = tcfg.objective
        return cls(
            rcfg.name,
            rcfg,
            tcfg,
            HAND_KEYPOINT_SPECS[rcfg.name],
            side,
            bimanual,
            input_mode,
            self_collision_weight=float(kwargs.pop("self_collision_weight", obj.w_self)),
            self_clearance_mm=float(kwargs.pop("self_clearance_mm", min(obj.m_mm, 5.0))),
            **kwargs,
        )


ROBUST_LOCOMOTION_INPUT_FILTER: dict[str, Any] = {
    "input_pos_isotropic": True,
    "input_pos_beta": 100.0,
    "input_rot_beta": 12.0,
    "input_d_cutoff_hz": 3.0,
    "input_pos_gate_m": 0.15,
    "input_pos_deadzone_m": (0.001, 0.003),
    "input_rot_deadzone_rad": (math.radians(0.25), math.radians(0.75)),
}
HYBRID_LOCOMOTION_INPUT_FILTER: dict[str, Any] = {
    "input_kalman": SE3KalmanParams(),
    "input_pos_deadzone_m": (0.001, 0.003),
    "input_rot_deadzone_rad": (math.radians(0.25), math.radians(0.75)),
}
ROBUST_DEXTEROUS_INPUT_FILTER: dict[str, Any] = {
    "input_kp_isotropic": True,
    "input_kp_palm_local": True,
    "input_kp_min_cutoff_hz": 12.0,
    "input_kp_beta": 0.05,
    "wrist_rot_min_cutoff_hz": 20.0,
    "input_kp_gate_m": 0.025,
}
HYBRID_DEXTEROUS_INPUT_FILTER: dict[str, Any] = {"input_kalman": HAND_KEYPOINT_KALMAN, "input_kp_palm_local": True}
ANCHOR1_LOCOMOTION_TELEOP_PRESET: dict[str, Any] = {
    "fps": 50.0,
    "ee_pos_weight": 260.0,
    "foot_pos_weight": 320.0,
    "ee_rot_weight": 100.0,
    "root_z_weight_scale": 2.0,
    "causal_stance_lock": True,
    "input_foot_rot_min_cutoff_hz": 6.0,
    "joint_accel_weight": 45.0,
    "input_kalman": SE3KalmanParams(),
    "input_pos_deadzone_m": (0.0008, 0.0025),
    "input_rot_deadzone_rad": (math.radians(0.20), math.radians(0.60)),
}
ANCHOR1_REVO2_TELEOP_PRESET: dict[str, Any] = {
    "fps": 50.0,
    "bimanual": True,
    "pinch_weight": 100.0,
    "input_kalman": HAND_KEYPOINT_KALMAN,
    "input_kp_palm_local": True,
}


def anchor1_hprime_teleop_config(
    robot: str = "unitree_g1",
    *,
    human_model: str = "soma",
    **overrides: Any,
) -> LocomotionTeleopConfig:
    """Derive a ``mode='anchor5'`` config for retargeting pre-calibrated Anchor 1 ``H'_5`` targets directly.

    Because Anchor 1 ``H'_5`` poses are already calibrated to Unitree G1 scale and link frames, every
    frame's rotation offset is reset to identity ``(1, 0, 0, 0)``. Pair with
    ``CalibrationData(1.0, 1.0, 0.0)`` when streaming :class:`~emr.tasks.teleop.types.Anchor5Frame`
    targets from an Anchor 1 ``hprime.npz`` or :class:`~emr.tasks.teleop.anchor1.Anchor1SparseTeleop`.
    """
    cfg_kw: dict[str, Any] = {**ANCHOR1_LOCOMOTION_TELEOP_PRESET, **overrides}
    cfg = LocomotionTeleopConfig.from_robot(robot, mode="anchor5", human_model=human_model, **cfg_kw)
    identity_frames = tuple(
        dataclasses.replace(f, rot_offset_wxyz=(1.0, 0.0, 0.0, 0.0)) for f in cfg.frames
    )
    return dataclasses.replace(cfg, frames=identity_frames)


load_locomotion_teleop_config = LocomotionTeleopConfig.from_robot
load_dexterous_teleop_config = DexterousTeleopConfig.from_robot
__all__ = [
    "ANCHOR1_LOCOMOTION_TELEOP_PRESET",
    "ANCHOR1_REVO2_TELEOP_PRESET",
    "DexterousTeleopConfig",
    "FrameRole",
    "HAND_KEYPOINT_SPECS",
    "HYBRID_DEXTEROUS_INPUT_FILTER",
    "HYBRID_LOCOMOTION_INPUT_FILTER",
    "HandKeypointSpec",
    "LOCOMOTION_FOOT_ROT_CUTOFF_HZ",
    "LOCOMOTION_SUBSTEPS",
    "LocomotionTeleopConfig",
    "ROBUST_DEXTEROUS_INPUT_FILTER",
    "ROBUST_LOCOMOTION_INPUT_FILTER",
    "SHIPPED_DEXTEROUS_ROBOTS",
    "SHIPPED_LOCOMOTION_ROBOTS",
    "TeleopFrameSpec",
    "anchor1_hprime_teleop_config",
    "classify_frame_role",
    "load_dexterous_teleop_config",
    "load_locomotion_teleop_config",
]
