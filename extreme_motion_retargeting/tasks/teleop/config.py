"""Derived configurations for streaming locomotion and dexterous teleoperation."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import params
from extreme_motion_retargeting.tasks.dexterous.config import TaskConfig, load_task_config
from extreme_motion_retargeting.tasks.locomotion.config import FrameSpec, LocomotionConfig, load_locomotion_config
from extreme_motion_retargeting.tasks.teleop.filters import HAND_KEYPOINT_KALMAN, SE3KalmanParams
from extreme_motion_retargeting.tasks.teleop.types import HandInputMode, HandSide, TeleopMode

if TYPE_CHECKING:
    from extreme_motion_retargeting.robots.config import RobotConfig
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

FrameRole = Literal["root", "chest", "left_hand", "right_hand", "left_foot", "right_foot", "limb"]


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
        links=(
            "right_hand_C_MC",
            "right_thumb_MC",
            "right_thumb_MCP_VL",
            "right_thumb_DP",
            "right_thumb_fingertip",
            *(
                link
                for f in ("index", "middle", "ring", "pinky")
                for link in (f"right_{f}_PP", f"right_{f}_MP", f"right_{f}_DP", f"right_{f}_fingertip")
            ),
        ),
        palm_links=("right_index_MCP_VL", "right_middle_MCP_VL"),
        collision_excluded=(
            "right_thumb_CMC_VL",
            *(f"right_{f}_MCP_VL" for f in ("index", "middle", "ring", "pinky")),
        ),
    ),
    "unitree_dex5": HandKeypointSpec(
        links=(
            "base_link00",
            "Link_12R",
            "Link_13R",
            "Link_14R",
            "thumb_tip_R",
            *(
                link
                for k, f in zip((2, 3, 4, 5), ("index", "middle", "ring", "pinky"), strict=True)
                for link in (f"Link_{k}2R", f"Link_{k}3R", f"Link_{k}4R", f"{f}_tip_R")
            ),
        ),
        palm_links=("Link_22R", "Link_32R"),
        collision_excluded=("Link_11R", *(f"Link_{k}1R" for k in (2, 3, 4, 5))),
    ),
    "wuji_hand2": HandKeypointSpec(
        links=(
            "r_mount",
            "r_thumb_proximal_abd",
            "r_thumb_middle",
            "r_thumb_distal",
            "r_thumb_tip",
            *(
                link
                for f in ("index_finger", "middle_finger", "ring_finger", "pinky")
                for link in (f"r_{f}_proximal_abd", f"r_{f}_middle", f"r_{f}_distal", f"r_{f}_tip")
            ),
        ),
        palm_links=("r_index_finger_proximal", "r_middle_finger_proximal"),
        collision_excluded=(
            "r_thumb_proximal",
            "r_index_finger_proximal",
            "r_middle_finger_proximal",
            "r_ring_finger_proximal",
            "r_pinky_proximal",
        ),
    ),
    "rp_hand": HandKeypointSpec(
        links=(
            "base_link",
            "finger11_link",
            "finger12_link",
            "finger13_link",
            "thumb_tip_R",
            *(
                link
                for k, f in zip((2, 3, 4, 5), ("index", "middle", "ring", "pinky"), strict=True)
                for link in (f"finger{k}1_link", f"finger{k}2_link", f"{f}_dip_R", f"{f}_tip_R")
            ),
        ),
        palm_links=("finger21_link", "finger31_link"),
        collision_excluded=(),
    ),
    "linker_hand_l20": HandKeypointSpec(
        links=(
            "wrist_site",
            "thumb_metacarpals",
            "thumb_proximal",
            "thumb_distal",
            "thumb_tip",
            *(
                link
                for f in ("index", "middle", "ring", "pinky")
                for link in (f"{f}_proximal", f"{f}_middle", f"{f}_distal", f"{f}_tip")
            ),
        ),
        palm_links=("index_proximal", "middle_proximal"),
        collision_excluded=(
            "thumb_metacarpals_base1",
            "thumb_metacarpals_base2",
            *(f"{f}_metacarpals" for f in ("index", "middle", "ring", "pinky")),
        ),
    ),
    "linker_hand_o6": HandKeypointSpec(
        links=(
            "rh_hand_base_link",
            "rh_thumb_metacarpals",
            "rh_thumb_distal",
            "rh_thumb_ip_site",
            "rh_thumb_tip",
            *(
                link
                for f in ("index", "middle", "ring", "pinky")
                for link in (f"rh_{f}_proximal", f"rh_{f}_distal", f"rh_{f}_dip_site", f"rh_{f}_tip")
            ),
        ),
        palm_links=("rh_index_proximal", "rh_middle_proximal"),
        collision_excluded=(),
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
)

LOCOMOTION_SUBSTEPS: dict[str, int] = {"booster_t1": 6, "booster_k1": 6}
"""QP substeps per frame of the humanoids that need more than the default 3. Booster T1 and K1 use the trunk as their
root (no waist pitch / roll), so their hips also take the human lower spine's turn against the pelvis and reach their
speed limit in fast turns; each substep's floor rows are linear in the joint step, and with 3 substeps a turning T1 foot
corner went up to 4.2 mm below the floor on 4 of 7347 frames of LAFAN1 ``fight1_subject2`` (6 substeps: -0.1 mm at
most, p50 step latency 2.1 -> 2.8 ms). K1 has the same trunk-root legs."""

LOCOMOTION_FOOT_ROT_CUTOFF_HZ: dict[str, float | None] = {"roboparty_rp1": None}
"""Foot orientation filter cutoff (``input_foot_rot_min_cutoff_hz``) of the humanoids that differ from the default
4 Hz; None turns the filter off. RoboParty RP1 keeps it off: in ``five_point`` / ``four_point`` the lagging foot
orientation straightened its knees by about 15 deg in walking (limb error 8.7 -> 11.9 deg at 4 Hz)."""

SHIPPED_DEXTEROUS_ROBOTS: tuple[str, ...] = (
    "sharpa_wave",
    "unitree_dex5",
    "linker_hand_l20",
    "linker_hand_o6",
)

_CHEST_JOINTS = frozenset({"spine1", "spine2", "spine3", "Spine1", "Spine2", "Chest"})
_LEFT_HAND_JOINTS = frozenset({"left_wrist", "LeftHand"})
_RIGHT_HAND_JOINTS = frozenset({"right_wrist", "RightHand"})
_LEFT_FOOT_JOINTS = frozenset({"left_ankle", "left_foot", "LeftFoot", "LeftToeBase"})
_RIGHT_FOOT_JOINTS = frozenset({"right_ankle", "right_foot", "RightFoot", "RightToeBase"})
_LEG_LIMB_JOINTS = frozenset(
    {"left_hip", "right_hip", "left_knee", "right_knee", "LeftLeg", "RightLeg", "LeftShin", "RightShin"}
)


def classify_frame_role(frame: FrameSpec) -> FrameRole:
    """The role of a frame task in teleoperation: root, left / right hand, left / right foot, chest or limb."""
    if frame.position == "root":
        return "root"
    joints = (frame.human, frame.rot_joint)
    if any(j in _LEFT_HAND_JOINTS for j in joints):
        return "left_hand"
    if any(j in _RIGHT_HAND_JOINTS for j in joints):
        return "right_hand"
    if any(j in _LEFT_FOOT_JOINTS for j in joints):
        return "left_foot"
    if any(j in _RIGHT_FOOT_JOINTS for j in joints):
        return "right_foot"
    if any(j in _CHEST_JOINTS for j in joints):
        return "chest"
    return "limb"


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
        if self.pos_weight < 0.0 or self.rot_weight < 0.0:
            raise ValueError(f"frame {self.robot}: weights must be >= 0")
        if abs(np.linalg.norm(self.rot_offset_wxyz) - 1.0) > 1e-6:
            raise ValueError(f"frame {self.robot}: rot_offset_wxyz must be unit length")
        if len(self.local_offset) != 3 or not np.all(np.isfinite(self.local_offset)):
            raise ValueError(f"frame {self.robot}: local_offset must be 3 finite floats")

    @property
    def rot_joint(self) -> str:
        return self.human_rot if self.human_rot is not None else self.human

    def rot_offset_matrix(self) -> np.ndarray:
        return Rotation.from_quat(np.asarray(self.rot_offset_wxyz, dtype=np.float64), scalar_first=True).as_matrix()

    def local_transform(self) -> np.ndarray:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, 3] = self.local_offset
        return tf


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
    derived: list[TeleopFrameSpec] = []
    by_link_rot_offset = {f.robot: f.rot_offset_wxyz for f in base.frames}
    has_hand = {"left_hand": False, "right_hand": False}

    for f in base.frames:
        role = classify_frame_role(f)
        if role in has_hand:
            has_hand[role] = True
        if mode == "five_point" and role == "limb":
            continue
        if mode == "four_point" and role in ("limb", "chest"):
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
            if foot_pos_weight is None:
                # full mode tracks the thighs and shins too: feet at twice the hands' weight, so those orientation
                # targets bend the knees without pulling the feet off their targets
                fpw = max((2.0 if mode == "full" else 1.0) * ee_pos_weight, f.pos_weight)
            else:
                fpw = foot_pos_weight
            pw = fpw if f.pos_weight > 0.0 else 0.0
            rw = ee_rot_weight if f.rot_weight > 0.0 else 0.0
        else:
            is_leg_limb = f.human in _LEG_LIMB_JOINTS or f.rot_joint in _LEG_LIMB_JOINTS
            scale = leg_limb_rot_weight_scale if is_leg_limb else limb_rot_weight_scale
            pw = f.pos_weight * scale
            rw = f.rot_weight * scale
        derived.append(
            TeleopFrameSpec(
                robot=f.robot,
                human=f.human,
                pos_weight=float(pw),
                rot_weight=float(rw),
                role=role,
                position=f.position,
                rot_offset_wxyz=f.rot_offset_wxyz,
                human_rot=f.human_rot,
            )
        )

    hand_human = {
        "left_hand": "LeftHand" if base.human_model == "soma" else "left_wrist",
        "right_hand": "RightHand" if base.human_model == "soma" else "right_wrist",
    }
    for side_role in ("left_hand", "right_hand"):
        if not has_hand[side_role]:
            ee = robot_cfg.end_effectors[side_role]
            link = robot_cfg.joint_to_child[ee.parent_joint]
            rot_off = by_link_rot_offset.get(link, (1.0, 0.0, 0.0, 0.0))
            derived.append(
                TeleopFrameSpec(
                    robot=link,
                    human=hand_human[side_role],
                    pos_weight=float(ee_pos_weight),
                    rot_weight=0.0,
                    role=side_role,
                    position="upper",
                    rot_offset_wxyz=rot_off,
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
    dips that follow on a straight stance leg, but adds large joint jerks in fast fight / dance moves (opt-in)."""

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

    def __post_init__(self) -> None:
        if self.mode not in ("full", "five_point", "four_point"):
            raise ValueError(f"mode must be 'full', 'five_point', or 'four_point', got {self.mode!r}")
        if self.fps <= 0.0 or not math.isfinite(self.fps):
            raise ValueError("fps must be finite and > 0")
        if not 0.0 < self.max_step_dt < math.inf:
            raise ValueError("max_step_dt must be finite and > 0")
        if self.gain is not None and (self.gain <= 0.0 or not math.isfinite(self.gain)):
            raise ValueError("gain must be None or finite and > 0")
        if self.substeps < 1:
            raise ValueError("substeps must be >= 1")
        if self.ee_pos_weight <= 0.0 or self.ee_rot_weight < 0.0:
            raise ValueError("ee_pos_weight must be > 0 and ee_rot_weight >= 0")
        if self.ee_pos_tol_m <= 0.0 or self.ee_rot_tol_deg <= 0.0:
            raise ValueError("EE tolerances must be > 0")
        if self.posture_weight < 0.0 or self.posture_gain < 0.0:
            raise ValueError("posture_weight and posture_gain must be >= 0")
        if self.limb_rot_weight_scale < 0.0 or self.leg_limb_rot_weight_scale < 0.0:
            raise ValueError("limb_rot_weight_scale and leg_limb_rot_weight_scale must be >= 0")
        if self.joint_accel_weight < 0.0 or self.root_accel_weight < 0.0 or self.output_vel_limit_scale <= 0.0:
            raise ValueError("joint_accel_weight and root_accel_weight must be >= 0 and output_vel_limit_scale > 0")
        if self.joint_accel_limit is not None and not self.joint_accel_limit > 0.0:
            raise ValueError("joint_accel_limit must be None or > 0")
        if self.joint_accel_penalty <= 0.0:
            raise ValueError("joint_accel_penalty must be > 0")
        if self.self_collision_margin is not None and not self.self_collision_margin >= 0.0:
            raise ValueError("self_collision_margin must be None or >= 0")
        if (self.input_rot_gate_rad is not None and not self.input_rot_gate_rad > 0.0) or self.input_gate_hold_s < 0.0:
            raise ValueError("input_rot_gate_rad must be None or > 0 and input_gate_hold_s >= 0")
        if (self.input_pos_gate_m is not None and not self.input_pos_gate_m > 0.0) or self.input_pos_gate_hold_s < 0.0:
            raise ValueError("input_pos_gate_m must be None or > 0 and input_pos_gate_hold_s >= 0")
        if self.input_pos_gate_speed_gain < 0.0:
            raise ValueError("input_pos_gate_speed_gain must be >= 0")
        if self.input_foot_rot_min_cutoff_hz is not None and not 0.0 < self.input_foot_rot_min_cutoff_hz < math.inf:
            raise ValueError("input_foot_rot_min_cutoff_hz must be None or finite and > 0")
        if not 0.0 <= self.input_foot_rot_beta < math.inf:
            raise ValueError("input_foot_rot_beta must be finite and >= 0")
        if not 0.0 < self.root_z_weight_scale < math.inf:
            raise ValueError("root_z_weight_scale must be finite and > 0")
        for name in ("input_pos_deadzone_m", "input_rot_deadzone_rad"):
            dz = getattr(self, name)
            if dz is not None and not (len(dz) == 2 and 0.0 <= dz[0] < dz[1] < math.inf):
                raise ValueError(f"{name} must be None or (inner, outer) with 0 <= inner < outer")
        if sum(f.role == "root" for f in self.frames) != 1:
            raise ValueError("exactly one frame must have role 'root'")
        roles = {f.role for f in self.frames}
        missing = {"left_hand", "right_hand", "left_foot", "right_foot"} - roles
        if missing:
            raise ValueError(f"{self.robot}: teleop config missing EE roles {sorted(missing)}")

    @property
    def root_frame_index(self) -> int:
        return next(i for i, f in enumerate(self.frames) if f.role == "root")

    def frames_by_role(self, role: FrameRole) -> tuple[TeleopFrameSpec, ...]:
        return tuple(f for f in self.frames if f.role == role)

    def replace(self, **changes: Any) -> LocomotionTeleopConfig:
        reframe_keys = {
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
        updated = dataclasses.replace(self, **changes)
        if "frames" not in changes and (reframe_keys & set(changes)):
            frames = _derive_teleop_frames(
                updated.base_config,
                updated.robot_config,
                mode=updated.mode,
                ee_pos_weight=updated.ee_pos_weight,
                ee_rot_weight=updated.ee_rot_weight,
                foot_pos_weight=updated.foot_pos_weight,
                root_pos_weight=updated.root_pos_weight,
                root_rot_weight=updated.root_rot_weight,
                chest_rot_weight=updated.chest_rot_weight,
                limb_rot_weight_scale=updated.limb_rot_weight_scale,
                leg_limb_rot_weight_scale=updated.leg_limb_rot_weight_scale,
            )
            updated = dataclasses.replace(updated, frames=frames)
        return updated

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
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

        robot_cfg = HumanoidConfig.load(robot)
        if substeps is None:
            substeps = LOCOMOTION_SUBSTEPS.get(robot_cfg.name, 3)
        if "input_foot_rot_min_cutoff_hz" not in kwargs:
            kwargs["input_foot_rot_min_cutoff_hz"] = LOCOMOTION_FOOT_ROT_CUTOFF_HZ.get(robot_cfg.name, 4.0)
        if locomotion_config is None:
            base = load_locomotion_config(human_model, robot_cfg.name)
        elif isinstance(locomotion_config, LocomotionConfig):
            base = locomotion_config
        else:
            base = load_locomotion_config(locomotion_config)
        frames = _derive_teleop_frames(
            base,
            robot_cfg,
            mode=mode,
            ee_pos_weight=ee_pos_weight,
            ee_rot_weight=ee_rot_weight,
            foot_pos_weight=foot_pos_weight,
            root_pos_weight=root_pos_weight,
            root_rot_weight=root_rot_weight,
            chest_rot_weight=chest_rot_weight,
            limb_rot_weight_scale=limb_rot_weight_scale,
            leg_limb_rot_weight_scale=leg_limb_rot_weight_scale,
        )
        return cls(
            robot=robot_cfg.name,
            mode=mode,
            human_model=base.human_model,
            base_config=base,
            robot_config=robot_cfg,
            frames=frames,
            fps=fps,
            gain=gain,
            substeps=substeps,
            ee_pos_weight=ee_pos_weight,
            ee_rot_weight=ee_rot_weight,
            foot_pos_weight=foot_pos_weight,
            root_pos_weight=root_pos_weight,
            root_rot_weight=root_rot_weight,
            chest_rot_weight=chest_rot_weight,
            limb_rot_weight_scale=limb_rot_weight_scale,
            leg_limb_rot_weight_scale=leg_limb_rot_weight_scale,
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
        if self.side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {self.side!r}")
        if self.input_mode not in ("keypoints", "mano"):
            raise ValueError(f"input_mode must be 'keypoints' or 'mano', got {self.input_mode!r}")
        if self.fps <= 0.0 or not math.isfinite(self.fps):
            raise ValueError("fps must be finite and > 0")
        if self.sqp_iters < 1 or self.first_frame_iters < 1:
            raise ValueError("sqp_iters and first_frame_iters must be >= 1")
        if self.pinch_activate_m <= 0.0:
            raise ValueError("pinch_activate_m must be > 0")
        if not (0.0 < self.vel_cap_theta_rad_s < math.inf) or not (0.0 < self.vel_cap_wrist_m_s < math.inf):
            raise ValueError("vel_cap_theta_rad_s and vel_cap_wrist_m_s must be finite and > 0")
        if self.vel_cap_wrist_rad_s is not None and not (0.0 < self.vel_cap_wrist_rad_s < math.inf):
            raise ValueError("vel_cap_wrist_rad_s must be None or finite and > 0")
        if (self.input_kp_gate_m is not None and not self.input_kp_gate_m > 0.0) or self.input_kp_gate_hold_s < 0.0:
            raise ValueError("input_kp_gate_m must be None or > 0 and input_kp_gate_hold_s >= 0")
        if self.input_kp_gate_speed_gain < 0.0:
            raise ValueError("input_kp_gate_speed_gain must be >= 0")
        for name in ("input_kp_deadzone_m", "wrist_rot_deadzone_rad"):
            dz = getattr(self, name)
            if dz is not None and not (len(dz) == 2 and 0.0 <= dz[0] < dz[1] < math.inf):
                raise ValueError(f"{name} must be None or (inner, outer) with 0 <= inner < outer")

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
        from extreme_motion_retargeting.robots.config import RobotConfig

        rcfg = RobotConfig.load(robot)
        if task_config is None:
            tcfg = load_task_config(params.task_config_path("dexterous", "mano", rcfg.name))
        elif isinstance(task_config, TaskConfig):
            tcfg = task_config
        else:
            tcfg = load_task_config(task_config)
        if rcfg.name not in HAND_KEYPOINT_SPECS:
            raise KeyError(f"no 21-keypoint map registered for hand {rcfg.name!r}")
        kmap = HAND_KEYPOINT_SPECS[rcfg.name]
        obj = tcfg.objective
        return cls(
            robot=rcfg.name,
            robot_config=rcfg,
            task_config=tcfg,
            keypoint_map=kmap,
            side=side,
            bimanual=bimanual,
            input_mode=input_mode,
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
"""Robust locomotion input filter (isotropic One-Euro + position spike gate + soft deadzone), as
:class:`LocomotionTeleopConfig` overrides."""

HYBRID_LOCOMOTION_INPUT_FILTER: dict[str, Any] = {
    "input_kalman": SE3KalmanParams(),
    "input_pos_deadzone_m": (0.001, 0.003),
    "input_rot_deadzone_rad": (math.radians(0.25), math.radians(0.75)),
}
"""Hybrid locomotion input filter: the adaptive SE(3) Kalman filter (low lag + Mahalanobis/flip joint gating)
paired with the robust filter's soft deadzones to suppress stationary micro-tremor."""

ROBUST_DEXTEROUS_INPUT_FILTER: dict[str, Any] = {
    "input_kp_isotropic": True,
    "input_kp_palm_local": True,
    "input_kp_min_cutoff_hz": 12.0,
    "input_kp_beta": 0.05,
    "wrist_rot_min_cutoff_hz": 20.0,
    "input_kp_gate_m": 0.025,
}
"""Robust dexterous input filter (isotropic One-Euro + palm-local keypoints + fingertip spike gate), as
:class:`DexterousTeleopConfig` overrides."""

HYBRID_DEXTEROUS_INPUT_FILTER: dict[str, Any] = {
    "input_kalman": HAND_KEYPOINT_KALMAN,
    "input_kp_palm_local": True,
}
"""Hybrid dexterous input filter: the adaptive Kalman filter (``HAND_KEYPOINT_KALMAN``) paired with the robust
filter's palm-local keypoint filtering so wrist turns never pass through the finger filter."""


def load_locomotion_teleop_config(
    robot: str = "unitree_g1",
    *,
    mode: TeleopMode = "full",
    human_model: str = "smplx",
    **kwargs: Any,
) -> LocomotionTeleopConfig:
    """Shorthand for :meth:`LocomotionTeleopConfig.from_robot`."""
    return LocomotionTeleopConfig.from_robot(robot, mode=mode, human_model=human_model, **kwargs)


def load_dexterous_teleop_config(
    robot: str = "sharpa_wave",
    *,
    side: HandSide = "right",
    bimanual: bool = False,
    input_mode: HandInputMode = "keypoints",
    **kwargs: Any,
) -> DexterousTeleopConfig:
    """Shorthand for :meth:`DexterousTeleopConfig.from_robot`."""
    return DexterousTeleopConfig.from_robot(
        robot,
        side=side,
        bimanual=bimanual,
        input_mode=input_mode,
        **kwargs,
    )


__all__ = [
    "DexterousTeleopConfig",
    "FrameRole",
    "HAND_KEYPOINT_SPECS",
    "HYBRID_DEXTEROUS_INPUT_FILTER",
    "HYBRID_LOCOMOTION_INPUT_FILTER",
    "HandKeypointSpec",
    "LocomotionTeleopConfig",
    "ROBUST_DEXTEROUS_INPUT_FILTER",
    "ROBUST_LOCOMOTION_INPUT_FILTER",
    "SHIPPED_DEXTEROUS_ROBOTS",
    "SHIPPED_LOCOMOTION_ROBOTS",
    "TeleopFrameSpec",
    "classify_frame_role",
    "load_dexterous_teleop_config",
    "load_locomotion_teleop_config",
]
