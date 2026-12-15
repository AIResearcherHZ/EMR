"""Streaming humanoid whole-body, five-point, and four-point teleoperation retargeting."""

from __future__ import annotations

import gc
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from emr.solvers.jax_setup import configure_jax_env, enable_x64, trim_heap

configure_jax_env()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from frax.ik import FloorConstraint, SelfCollisionConstraint  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from emr.robots.humanoid import HumanoidModel, load_humanoid  # noqa: E402
from emr.tasks.locomotion.constraints import (  # noqa: E402
    CapsuleSelfCollision,
    LinkPairSelfCollision,
    NoSlipTask,
    NullspacePostureTask,
    build_capsule_self_collision,
    build_noslip_task,
    build_sole_floor_specs,
    resolve_humanoid_limits_and_damping,
)
from emr.tasks.locomotion.engine import chain_length  # noqa: E402
from emr.tasks.locomotion.offsets import SMPLX_TO_WORLD  # noqa: E402
from emr.tasks.locomotion.result import LocomotionResult  # noqa: E402
from emr.tasks.teleop._locomotion_kernel import (  # noqa: E402
    _infer_four_point_fwd_xp,
    build_locomotion_kernel,
)
from emr.tasks.teleop.config import LocomotionTeleopConfig, classify_frame_role  # noqa: E402
from emr.tasks.teleop.filters import (  # noqa: E402
    FlatLayout,
    SE3KalmanParams,
    make_chunked_scan,
    quat_slerp_step,
)
from emr.tasks.teleop.types import (  # noqa: E402
    FIVE_POINT_JOINTS,
    FOUR_POINT_JOINTS,
    Anchor5Frame,
    CalibrationData,
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    LatencyStats,
    LocomotionStepResult,
    Pose,
    TeleopMode,
    normalize_quat_wxyz,
)

if TYPE_CHECKING:
    from emr.human.body import HumanMotion

_EE_ROLES: tuple[str, str, str, str] = ("left_hand", "right_hand", "left_foot", "right_foot")
_EE_DAMPING_TOKENS = ("wrist", "ankle", "hand", "foot", "toe")
_LIMB_DAMPING_TOKENS = ("shoulder", "elbow", "arm", "hip", "knee")
_RATIOS = {"smplx": (0.670, 1.588, 0.891, 2.113), "soma": (0.754, 1.724, 0.901, 2.082)}
# Share of each human segment in its group's length (rest poses of 12 LAFAN1 subjects): the "arm" group is the
# hip center -> shoulder -> elbow -> wrist chain the ratios above count as the upper body, the "leg" group hip -> knee
# -> ankle. A config's scaling chains are measured as the sum of their segments' shares, so a chain that ends at the
# elbow (Booster K1, Fourier N1) or repeats the legs (leg-only scale: Booster T1, EngineAI PM01 / T800) gets the
# matching human length instead of the full arm's.
_HUMAN_SEGMENT_SHARES: dict[str, dict[tuple[str, str], tuple[str, float]]] = {
    "smplx": {
        ("hip_center", "shoulder"): ("arm", 0.510),
        ("shoulder", "elbow"): ("arm", 0.250),
        ("elbow", "wrist"): ("arm", 0.240),
        ("hip", "knee"): ("leg", 0.483),
        ("knee", "ankle"): ("leg", 0.517),
    },
    "soma": {
        ("hip_center", "shoulder"): ("arm", 0.483),
        ("shoulder", "elbow"): ("arm", 0.293),
        ("elbow", "wrist"): ("arm", 0.224),
        ("hip", "knee"): ("leg", 0.507),
        ("knee", "ankle"): ("leg", 0.493),
    },
}
_STD_CHAINS = {
    "leg": (("hip", "knee"), ("knee", "ankle")),
    "arm": (("hip_center", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist")),
}
_HUMAN_JOINT_KIND = {
    **{f"{s}_{k}": k for s in ("left", "right") for k in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")},
    **{
        f"{s}{n}": k
        for s in ("Left", "Right")
        for n, k in (
            ("Leg", "hip"),
            ("Shin", "knee"),
            ("Foot", "ankle"),
            ("Arm", "shoulder"),
            ("ForeArm", "elbow"),
            ("Hand", "wrist"),
        )
    },
}


def _human_chain_group_lengths(
    chains: Sequence[Sequence[str | Sequence[str]]], human_model: str
) -> tuple[float, float] | None:
    """Mean length of ``chains`` as ``(leg, arm)`` multiples of the standard human leg and upper-body chains, or
    None when a segment is not in :data:`_HUMAN_SEGMENT_SHARES`. A standard chain counts exactly 1 of its group."""
    shares = _HUMAN_SEGMENT_SHARES.get(human_model, _HUMAN_SEGMENT_SHARES["smplx"])
    totals = []
    for chain in chains:
        kinds = ["hip_center" if not isinstance(p, str) else _HUMAN_JOINT_KIND.get(p, p) for p in chain]
        segs = tuple(zip(kinds[:-1], kinds[1:], strict=True))
        if any(s not in shares for s in segs):
            return None
        gl = {
            g: (1.0 if gs == std else sum(shares[s][1] for s in gs))
            for g, std in _STD_CHAINS.items()
            for gs in (tuple(s for s in segs if shares[s][0] == g),)
        }
        totals.append((gl["leg"], gl["arm"]))
    return float(np.mean([t[0] for t in totals])), float(np.mean([t[1] for t in totals]))


def hip_gimbal_ranges(robot: Any, margin: float) -> list[tuple[int, float, float]]:
    """``(actuated index, lower, upper)`` of each leg's middle hip joint: the range of the middle joint that keeps
    ``margin`` (rad) from the values where the gimbal's first and third axes line up, on the side of 0 (the default
    pose). A leg's hip joints are the first three of the last six revolute joints on its foot's chain; a leg whose
    first / second or second / third hip axes are not about perpendicular (|cos| > 0.1) is left out.

    The third axis turns about the second with the middle joint, so with both others perpendicular to the second it
    lines up with the first at ``theta = phi`` and against it at ``phi + pi``, ``phi`` the angle from the third axis
    to the first about the second at the default pose."""
    q0 = np.asarray(robot.default_configuration, dtype=np.float64)
    tfs = np.asarray(robot.joint_to_world_transforms(q0))
    axes = np.asarray(robot.joint_axes, dtype=np.float64)
    rev = np.asarray(robot.revolute_mask, dtype=bool)
    n_base = len(robot.joint_names) - robot.num_actuated_joints
    out = []
    for side in ("left", "right"):
        chain = [int(j) for j in np.asarray(getattr(robot, f"{side}_foot_parent_chain")) if j >= n_base and rev[j]]
        if len(chain) < 6:
            continue
        a1, a2, a3 = (_unit_vec(tfs[j, :3, :3] @ axes[j]) for j in chain[-6:-3])
        if abs(float(a1 @ a2)) > 0.1 or abs(float(a2 @ a3)) > 0.1:
            continue
        phi = math.atan2(float(np.cross(a3, a1) @ a2), float(a3 @ a1))
        sing = [(phi + k * math.pi + math.pi) % (2.0 * math.pi) - math.pi for k in (0, 1)]
        lo = max((s for s in sing if s < 0.0), default=-math.pi)
        hi = min((s for s in sing if s > 0.0), default=math.pi)
        out.append((chain[-5] - n_base, lo + margin, hi - margin))
    return out


def _unit_vec(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _rmat_np(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(normalize_quat_wxyz(q), scalar_first=True).as_matrix()


class LocomotionTeleopRetargeter:
    """Strictly causal streaming humanoid whole-body, five-point, and four-point differential-IK retargeter."""

    config: LocomotionTeleopConfig
    calibration: CalibrationData

    def __init__(
        self,
        robot: str = "unitree_g1",
        config: LocomotionTeleopConfig | None = None,
        *,
        mode: TeleopMode = "full",
        human_model: str = "smplx",
        calibration: CalibrationData | None = None,
        **overrides: Any,
    ) -> None:
        configure_jax_env()
        enable_x64()
        self.config = (
            LocomotionTeleopConfig.from_robot(robot, mode=mode, human_model=human_model, **overrides)
            if config is None
            else (config.replace(**overrides) if overrides else config)
        )
        base = self.config.base_config
        self._model: HumanoidModel = load_humanoid(
            self.config.robot_config,
            spheres="none" if (not self.config.floor_constraint and not self.config.self_collision) else None,
            extra_pairs=base.self_collision.extra_pairs if self.config.self_collision else (),
        )
        self._robot, self._zero_tfs = (
            self._model.robot,
            np.asarray(self._model.zero_pose_transforms(), dtype=np.float64),
        )
        self._setup_reference_geometry()
        self._default_root_to_hc = -self._rot_offsets[self._root_idx] @ self._root_offset
        self.calibration = (
            CalibrationData(1.0, 1.0, 0.0, spine_offset_robot=self._spine_offset_robot.copy())
            if calibration is None
            else calibration
        )
        self._rest_arm_dirs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._full_nmap_cache: tuple[Any, np.ndarray | None] = (None, None)
        self._compiled_scan = None
        self._compile_s = 0.0
        self._is_compiled = False
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self._build_fused_kernel()
        self.reset()

    def _setup_reference_geometry(self) -> None:
        cfg = self.config
        base = self.config.base_config
        rcfg = self.config.robot_config
        m = self._model
        tfs0 = self._zero_tfs
        self._frame_joints = np.array([m.link_joint_index(f.robot) for f in cfg.frames], dtype=np.int64)
        self._frame_offsets = np.stack([f.local_transform() for f in cfg.frames])
        self._rot_offsets = np.stack([f.rot_offset_matrix() for f in cfg.frames])
        self._base_pos_weights = np.array([f.pos_weight for f in cfg.frames], dtype=np.float64)
        self._base_rot_weights = np.array([f.rot_weight for f in cfg.frames], dtype=np.float64)
        self._root_idx = cfg.root_frame_index
        self._leg_mask = np.array([f.position == "leg" for f in cfg.frames], dtype=bool)
        self._upper_foot_mask = np.array(
            [f.position == "upper" and f.role in ("left_foot", "right_foot") for f in cfg.frames], dtype=bool
        )
        self._is_left_foot_mask = np.array([f.role == "left_foot" for f in cfg.frames], dtype=bool)

        root_tf = tfs0[m.link_joint_index(rcfg.root_link)]
        hc_zero = m.link_position(base.scaling.robot_hip_center, tfs0)
        self._root_pos_zero = root_tf[:3, 3].copy()
        self._root_rot_zero = root_tf[:3, :3].copy()
        self._hip_center_z_zero = float(hc_zero[2])
        self._root_offset = root_tf[:3, :3].T @ (root_tf[:3, 3] - hc_zero)
        self._hip_l_from_hc_zero, self._hip_r_from_hc_zero = (
            self._root_rot_zero.T @ (m.link_position(base.scaling.leg.robot[0][0], tfs0) - hc_zero),
            self._root_rot_zero.T @ (m.link_position(base.scaling.leg.robot[1][0], tfs0) - hc_zero),
        )
        self._robot_leg_length = float(
            np.mean([chain_length([m.link_position(p, tfs0) for p in c]) for c in base.scaling.leg.robot])
        )
        self._robot_upper_length = float(
            np.mean([chain_length([m.link_position(p, tfs0) for p in c]) for c in base.scaling.upper.robot])
        )
        # straight-leg hip -> ankle distance (the knees are straight at the zero pose): the reach the hip target is
        # held within, so a stance knee keeps a few degrees of bend instead of locking at its straight limit
        self._robot_leg_reach = float(
            np.mean(
                [
                    np.linalg.norm(m.link_position(c[0], tfs0) - m.link_position(c[-1], tfs0))
                    for c in base.scaling.leg.robot
                ]
            )
        )
        self._robot_ankle_z = float(rcfg.ankle_height)

        cs_list = cfg.frames_by_role("chest")
        if cs_list:
            self._chest_frame_idx = next(i for i, f in enumerate(cfg.frames) if f.role == "chest")
            chest_tf = tfs0[m.link_joint_index(cs_list[0].robot)]
            chest_pos_zero = chest_tf[:3, 3]
            self._chest_rot_zero = chest_tf[:3, :3].copy()
            self._chest_rot_offset = cs_list[0].rot_offset_matrix()
            self._spine_offset_robot = (chest_pos_zero - hc_zero).astype(np.float64)
            self._root_to_chest_local = self._root_rot_zero.T @ (chest_pos_zero - self._root_pos_zero)
        else:
            self._chest_frame_idx, chest_pos_zero, self._chest_rot_zero, self._chest_rot_offset = (
                self._root_idx,
                self._root_pos_zero.copy(),
                self._root_rot_zero.copy(),
                self._rot_offsets[self._root_idx].copy(),
            )
            self._spine_offset_robot = np.array([0.0, 0.0, 0.22])
            self._root_to_chest_local = np.zeros(3)

        arm0 = self._arm_points_zero(0)
        arm1 = self._arm_points_zero(1)
        self._chest_to_sh_l_local = self._chest_rot_zero.T @ (arm0[0] - chest_pos_zero)
        self._chest_to_sh_r_local = self._chest_rot_zero.T @ (arm1[0] - chest_pos_zero)
        self._shoulder_z_above_hc = float(0.5 * (arm0[0][2] + arm1[0][2]) - hc_zero[2])
        self._arm_max_reach_l = 0.985 * chain_length(arm0)
        self._arm_max_reach_r = 0.985 * chain_length(arm1)

        ee_p = []
        ee_r = []
        ee_hr = []
        for role in _EE_ROLES:
            r_idx = [i for i, f in enumerate(cfg.frames) if f.role == role]
            pc = [i for i in r_idx if cfg.frames[i].pos_weight > 0.0]
            rc = [i for i in r_idx if cfg.frames[i].rot_weight > 0.0]
            pi = pc[0] if pc else r_idx[0]
            ee_p.append(pi)
            ee_r.append(rc[0] if rc else pi)
            ee_hr.append(bool(rc))
        self._ee_pos_frame_idx = np.array(ee_p, dtype=np.int64)
        self._ee_rot_frame_idx = np.array(ee_r, dtype=np.int64)
        self._ee_has_rot = np.array(ee_hr, dtype=bool)
        self._left_foot_pos_idx = int(ee_p[2])
        self._right_foot_pos_idx = int(ee_p[3])
        self._left_foot_rot_idx = int(ee_r[2])
        self._right_foot_rot_idx = int(ee_r[3])

        fwd_z = np.cross(
            tfs0[self._frame_joints[self._left_foot_pos_idx], :3, 3]
            - tfs0[self._frame_joints[self._right_foot_pos_idx], :3, 3],
            [0.0, 0.0, 1.0],
        )
        n_xy = float(np.linalg.norm(fwd_z[:2]))
        self._fwd_zero_xy = (fwd_z[:2] / n_xy).astype(np.float64) if n_xy > 1e-6 else np.array([1.0, 0.0])
        self._fwd_zero_3d, self._yaw_zero, self._root_zero_human_base = (
            np.array([self._fwd_zero_xy[0], self._fwd_zero_xy[1], 0.0]),
            float(math.atan2(self._fwd_zero_xy[1], self._fwd_zero_xy[0])),
            self._root_rot_zero @ self._rot_offsets[self._root_idx].T,
        )

    def _hand_frame_zero(self, hand_role: str) -> tuple[int, np.ndarray]:
        """The frax joint and zero-pose position of the tracked point of one hand (its first position frame, else
        the robot config's end effector)."""
        m = self._model
        tfs0 = self._zero_tfs
        cfg = self.config
        specs = [f for f in cfg.frames_by_role(hand_role) if f.pos_weight > 0.0] or list(cfg.frames_by_role(hand_role))
        if specs:
            j = m.link_joint_index(specs[0].robot)
            return j, (tfs0[j] @ specs[0].local_transform())[:3, 3]
        ee = cfg.robot_config.end_effectors[hand_role]
        j = m.link_joint_index(cfg.robot_config.joint_to_child[ee.parent_joint])
        return j, (tfs0[j] @ ee.transform())[:3, 3]

    def _arm_points_zero(self, side: int) -> list[np.ndarray]:
        """Zero-pose shoulder, elbow, wrist and tracked hand point of one arm (``side`` 0 left, 1 right).

        The anchor is the robot's own arm: its evaluation keypoints (``l_/r_shoulder``, ``_elbow``, ``_wrist``);
        without them the upper-body scaling chain, if every link of it after the hip center lies on this hand's
        kinematic chain; else the origins of the joints that move this hand and not the other one. The scaling
        chain is not trusted blindly because leg-only scaling configs (Booster T1, EngineAI PM01 / T800) repeat
        the leg chains there, which put the "shoulder" at the knee."""
        m = self._model
        tfs0 = self._zero_tfs
        kp = self.config.robot_config.evaluation.get("keypoints") or {}
        hand_role, other_role = ("left_hand", "right_hand") if side == 0 else ("right_hand", "left_hand")
        j_hand, hand_pt = self._hand_frame_zero(hand_role)
        names = [f"{'l' if side == 0 else 'r'}_{k}" for k in ("shoulder", "elbow", "wrist")]
        if all(n in kp for n in names):
            pts = [
                m.link_position(kp[n], tfs0)
                if isinstance(kp[n], str)
                else (
                    tfs0[m.link_joint_index(kp[n]["body"]), :3, :3]
                    @ np.asarray(kp[n].get("offset", (0.0, 0.0, 0.0)), dtype=np.float64)
                    + tfs0[m.link_joint_index(kp[n]["body"]), :3, 3]
                )
                for n in names
            ]
        else:
            vm = np.asarray(self._robot.velocity_mask, dtype=bool)
            chain = self.config.base_config.scaling.upper.robot[side]
            links = [p for p in chain[1:] if isinstance(p, str)]
            if (
                links
                and len(links) == len(chain) - 1
                and all(np.all(vm[j_hand] >= vm[m.link_joint_index(p)]) for p in links)
            ):
                pts = [m.link_position(p, tfs0) for p in links]
            else:
                arm_cols = vm[j_hand] & ~vm[self._hand_frame_zero(other_role)[0]]
                pts = [
                    tfs0[j, :3, 3]
                    for j in sorted(
                        (j for j in range(len(tfs0)) if np.all(vm[j_hand] >= vm[j]) and np.any(vm[j] & arm_cols)),
                        key=lambda j: int(np.sum(vm[j] & arm_cols)),
                    )
                ] or [tfs0[j_hand, :3, 3]]
        if float(np.linalg.norm(hand_pt - pts[-1])) > 1e-6:
            pts.append(hand_pt)
        return [np.asarray(p, dtype=np.float64) for p in pts]

    def _build_posture_task(self) -> NullspacePostureTask:
        cfg = self.config
        robot = self._robot
        vm = np.asarray(self._robot.velocity_mask, dtype=bool)
        ee_fi = [i for i, f in enumerate(cfg.frames) if f.role in _EE_ROLES]
        slot_by_f = {fi: slot for slot, fi in enumerate(ee_fi)}
        chest_specs = cfg.frames_by_role("chest")
        if chest_specs:
            waist_mask = vm[self._model.link_joint_index(chest_specs[0].robot), robot.nv_floating :]
            used_mask = waist_mask.copy()
        else:
            bc = [f for f in cfg.base_config.frames if classify_frame_role(f) == "chest"]
            waist_mask = vm[
                self._model.link_joint_index(bc[0].robot if bc else cfg.robot_config.root_link), robot.nv_floating :
            ]
            # No chest orientation task in four_point: keep waist out of arm nullspace blocks
            # and leave it in decoupled_act_cols for upright posture regularization.
            used_mask = np.zeros(robot.nv - robot.nv_floating, dtype=bool)
        for foot_role in ("left_foot", "right_foot"):
            used_mask |= np.any(
                vm[[self._model.link_joint_index(f.robot) for f in cfg.frames_by_role(foot_role)], robot.nv_floating :],
                axis=0,
            )
        arm_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for hand_role in ("left_hand", "right_hand"):
            rf = [i for i, f in enumerate(cfg.frames) if f.role == hand_role]
            arm_mask = np.any(vm[[self._frame_joints[i] for i in rf], robot.nv_floating :], axis=0) & ~waist_mask
            used_mask |= arm_mask
            arm_blocks.append(
                (
                    np.asarray(
                        [
                            6 * slot_by_f[fi] + k
                            for fi in rf
                            for k in ((0, 1, 2) if cfg.frames[fi].pos_weight > 0.0 else ())
                            + ((3, 4, 5) if cfg.frames[fi].rot_weight > 0.0 else ())
                        ],
                        dtype=np.int64,
                    ),
                    np.flatnonzero(arm_mask),
                )
            )
        dec_cols = np.flatnonzero(~used_mask)
        dec_w = (
            np.where(waist_mask[dec_cols], max(float(cfg.posture_weight), 30.0), float(cfg.posture_weight))
            if (not chest_specs and np.any(waist_mask))
            else None
        )
        return NullspacePostureTask(
            robot,
            self._frame_joints[ee_fi],
            self._frame_offsets[ee_fi],
            weight=cfg.posture_weight,
            gain=cfg.posture_gain,
            q_nominal=np.clip(np.zeros(robot.nv - robot.nv_floating), self._q_min, self._q_max),
            nullspace=cfg.nullspace_posture,
            # projector damping (m^2): 1e-4 let the projector flip near a straight arm (four- / five-point walking),
            # a saw-tooth on the elbow and wrist of RoboParty RP1 and Fourier N1; 5e-4 keeps its first-order pull
            # on the hands small enough that the trajectory stays the same at 20-90 Hz
            mu=5e-4,
            arm_blocks=arm_blocks,
            decoupled_act_cols=dec_cols,
            decoupled_weights=dec_w,
        )

    def _build_fused_kernel(self) -> None:
        cfg = self.config
        base = self.config.base_config
        robot = self._robot
        m = self._model
        nq = robot.nq
        nv = robot.nv
        nv_fb = robot.nv_floating
        m_tr = len(cfg.frames)
        mode = cfg.mode
        n_act = nv - nv_fb

        q_min, q_max, v_max, reg_diag = resolve_humanoid_limits_and_damping(m, base)
        knee_flex = np.array(
            [
                0.0
                if "knee" not in jn.lower()
                else (1.0 if (q_max[i] > 0.2 and q_max[i] >= -q_min[i]) else (-1.0 if q_min[i] < -0.2 else 0.0))
                for i, jn in enumerate(m.joint_names)
            ]
        )
        if mode != "full":
            # no knee targets: keep every knee bent at least 0.05 rad, in its own flexion direction (RoboParty RP1's
            # left knee flexes negative)
            q_min, q_max = (
                np.where(knee_flex > 0.0, np.maximum(q_min, 0.05), q_min),
                np.where(knee_flex < 0.0, np.minimum(q_max, -0.05), q_max),
            )
        if cfg.hip_gimbal_margin_deg is not None:
            # stay off the twisted branch of each hip gimbal: the middle hip joint keeps the margin from the values
            # where the first and third hip axes line up
            q_min, q_max = q_min.copy(), q_max.copy()
            for k_mid, lo_mid, hi_mid in hip_gimbal_ranges(robot, math.radians(cfg.hip_gimbal_margin_deg)):
                q_min[k_mid], q_max[k_mid] = max(q_min[k_mid], lo_mid), min(q_max[k_mid], hi_mid)
        self._q_min = q_min
        self._q_max = q_max
        v_max = v_max * cfg.output_vel_limit_scale
        self._v_max = v_max
        for j_name in m.joint_names:
            idx = m.joint_index(j_name)
            low = j_name.lower()
            reg_diag[idx] *= (
                cfg.ee_damping_scale
                if any(t in low for t in _EE_DAMPING_TOKENS)
                else (cfg.limb_damping_scale if any(t in low for t in _LIMB_DAMPING_TOKENS) else 1.0)
            )

        q_default = np.asarray(robot.default_configuration, dtype=np.float64).copy()
        for i in np.flatnonzero(knee_flex):
            q_default[robot.nq_floating + i] = np.clip(0.12 * knee_flex[i], q_min[i], q_max[i])
        q_default[robot.nq_floating :] = np.clip(q_default[robot.nq_floating :], q_min, q_max)
        self._q_default = q_default

        fl = base.floor
        foot_specs = []
        bp_j_list = []
        bp_p_list = []
        floor_sph_con = None
        if cfg.floor_constraint and robot.has_collision_data:
            lp = m.floor_points() if fl.link_points else {}
            bp = m.load_body_floor_points(fl.body_points, exclude=tuple(lp))
            sph_idxs = (
                np.flatnonzero(~np.isin(m.sphere_links(), [m.link_joint_index(k) for k in (*lp, *bp)]))
                if (lp or bp)
                else None
            )
            if sph_idxs is None or len(sph_idxs) > 0:
                floor_sph_con = FloorConstraint(
                    robot, sphere_idxs=sph_idxs, max_rows=fl.max_rows, gain=fl.gain, margin=fl.margin
                )
            foot_specs = build_sole_floor_specs(m, lp, n_ext=12, n_rem=3)
            for link, pts in bp.items():
                bp_j_list.append(m.link_joint_index(link))
                bp_p_list.append(pts[int(np.argmin(pts[:, 2]))])
        bp_joints = np.asarray(bp_j_list, dtype=np.int32)
        bp_pts = np.stack(bp_p_list) if bp_p_list else np.zeros((0, 3))
        k_body = len(bp_joints)
        n_foot_rows = sum(len(ext) + kr for _, ext, _, kr in foot_specs)
        n_sph_rows = floor_sph_con.num_rows if floor_sph_con is not None else 0

        sc_caps: CapsuleSelfCollision | None = None
        sc_other: Any = None
        if cfg.self_collision and robot.has_sc_data:
            sc = base.self_collision
            sc_m: Any = sc.margin if cfg.self_collision_margin is None else cfg.self_collision_margin
            if sc.selection == "capsules":
                sc_caps = build_capsule_self_collision(m, sc, margin=float(sc_m), zero_tfs=self._zero_tfs)
            elif sc.selection == "links":
                sc_other = LinkPairSelfCollision(
                    robot,
                    max_rows=sc.max_rows,
                    gain=sc.gain,
                    margin=np.minimum(sc_m, m.zero_pose_sc_distances()) if sc.zero_pose_clearance else sc_m,
                    penalty=sc.penalty,
                    pairs_per_link=sc.pairs_per_link,
                    multi_links=sc.multi_links,
                )
            else:
                sc_other = SelfCollisionConstraint(robot, max_rows=sc.max_rows, gain=sc.gain, margin=sc_m)
        k_sc = min(12, len(sc_caps.pairs)) if sc_caps is not None else 0
        n_sc_other = sc_other.num_rows if sc_other is not None else 0

        ns_task = self._build_posture_task() if cfg.posture_weight > 0.0 else None
        fp_ns = m.floor_points() if (cfg.causal_stance_lock and robot.has_collision_data) else {}
        noslip_task: NoSlipTask | None = (
            build_noslip_task(m, fp_ns, base.contact_lock, base.gain, fl.margin, min_weight=100.0)
            if (fp_ns and len(fp_ns) == len(base.contact_lock.ankles))
            else None
        )

        has_acc_lim = cfg.joint_accel_limit is not None
        accel_lim = float(cfg.joint_accel_limit or 0.0)
        n_ineq = 2 * n_act + n_sph_rows + n_foot_rows + k_body + k_sc + n_sc_other
        pen_arr = np.concatenate(
            [
                np.full(n_p, p)
                for n_p, p in (
                    (2 * n_act, 1e6),
                    (n_sph_rows, float(floor_sph_con.penalty) if floor_sph_con else 0.0),
                    (n_foot_rows + k_body, 1e6),
                    (k_sc, float(sc_caps.penalty) if sc_caps else 0.0),
                    (n_sc_other, float(sc_other.penalty) if sc_other else 0.0),
                )
                if n_p > 0
            ]
        )
        diag_idx = np.arange(nv)
        # frame-to-frame velocity smoothing |v_frame - v_frame_prev|^2 (the reference is the previous frame's total
        # velocity minus this frame's substeps so far), weighted per velocity coordinate at >= 30 Hz and by
        # 30 dt less below 30 Hz, so a slow stream is not held back; it enters each substep's QP through
        # AccelSmoothSolver's per-step "lam_local" term
        acc_reg = np.zeros(nv)
        eye_act = np.hstack([np.zeros((n_act, nv_fb)), np.eye(n_act)])
        acc_reg[:3], acc_reg[nv_fb:] = cfg.root_accel_weight, cfg.joint_accel_weight
        G_box = np.vstack([eye_act, -eye_act])

        self._arm_chains = tuple(base.arm_frames.chains if (mode == "full" and base.arm_frames.enabled) else ())
        self._rot_set = frozenset(f.rot_joint for f in cfg.frames)
        self._pos_set = frozenset(f.human for f in cfg.frames)
        pg_idx_in_full = spec_p_in_pg = spec_r_in_full = hip_in_pg = np.zeros(0, dtype=np.int32)
        chain_specs: list[Any] = []
        role_map = np.zeros(0, dtype=np.int32)
        slerp_root_mask = np.zeros(0, dtype=bool)
        if mode == "full":
            self._pos_gate_names = tuple(
                dict.fromkeys(
                    [f.human for f in cfg.frames]
                    + list(base.scaling.hip_center)
                    + [n for c in self._arm_chains for n in c]
                )
            )
            self._full_joint_names = tuple(
                dict.fromkeys(list(self._pos_gate_names) + [f.rot_joint for f in cfg.frames])
            )
            n_pg = len(self._pos_gate_names)
            n_pose = m_tr + 1
            n_raw_poses = len(self._full_joint_names)
            pg_idx_in_full = np.array([self._full_joint_names.index(n) for n in self._pos_gate_names], dtype=np.int32)
            spec_p_in_pg = np.array([self._pos_gate_names.index(f.human) for f in cfg.frames], dtype=np.int32)
            spec_r_in_full = np.array([self._full_joint_names.index(f.rot_joint) for f in cfg.frames], dtype=np.int32)
            hip_in_pg = np.array([self._pos_gate_names.index(h) for h in base.scaling.hip_center], dtype=np.int32)
            rc = base.rest_calibration
            chain_specs = [
                (
                    self._pos_gate_names.index(s_n),
                    self._pos_gate_names.index(e_n),
                    self._pos_gate_names.index(w_n),
                    self._full_joint_names.index(s_n),
                    self._full_joint_names.index(e_n),
                    np.array([i for i, f in enumerate(cfg.frames) if f.rot_joint == s_n], dtype=np.int32),
                    np.array([i for i, f in enumerate(cfg.frames) if f.rot_joint == e_n], dtype=np.int32),
                    rc.bones[s_n][1] if (rc.enabled and s_n in rc.bones) else None,
                )
                for s_n, e_n, w_n in self._arm_chains
            ]
        else:
            self._pos_gate_names = self._full_joint_names = ()
            is_5 = mode == "five_point"
            n_pg, n_pose, n_raw_poses = (5, 6, 6) if is_5 else (4, 5, 5)
            rm_d = {
                "left_hand": 0,
                "right_hand": 1,
                "left_foot": 2,
                "right_foot": 3,
                **({"chest": 4, "root": 5} if is_5 else {"root": 4}),
            }
            role_map = np.array([rm_d.get(s.role, 4) for s in cfg.frames], dtype=np.int32)
            slerp_root_mask = np.array(
                [
                    is_5 and s.role == "root" and not bool(cfg.frames_by_role("chest")) and s.rot_joint != s.human
                    for s in cfg.frames
                ],
                dtype=bool,
            )

        self._n_raw_poses, self._raw_dim = n_raw_poses, 7 * n_raw_poses + 15 + 8 * len(self._arm_chains)
        self._raw_buf = np.zeros(self._raw_dim, dtype=np.float64)

        kf: SE3KalmanParams | None = cfg.input_kalman
        has_pos_gate = cfg.input_pos_gate_m is not None
        has_rot_gate = kf is None and cfg.input_rot_gate_rad is not None
        # foot orientation filter: its own One-Euro SO(3) filter on the two foot rotation rows (frame rows in full,
        # tracker rows 2-3 in the sparse modes), in place of the shared input filter's output
        foot_fc = cfg.input_foot_rot_min_cutoff_hz
        foot_rows = np.array(
            [self._left_foot_rot_idx, self._right_foot_rot_idx] if mode == "full" else [2, 3], dtype=np.int32
        )
        lay = FlatLayout(
            {
                "q": nq,
                "ws_x": nv,
                "ws_z": n_ineq,
                "v_prev": nv,
                "solved": 1,
                "filt_init": 1,
                "rp_init": 1,
                "rr_init": 1,
                "contact_ema": 2,
                "prev_foot": 6,
                "foot_init": 1,
                "fwd4": 2,
                "prev_ee_tgt": 12,
                "prev_rq": 4,
            },
            {"pg_x": 3 * (n_pg + 1), "pg_raw": 3 * (n_pg + 1), "pg_v": 3 * (n_pg + 1), "pg_h": n_pg + 1, "pg_init": 2}
            if has_pos_gate
            else {},
            {"rg_q": 4 * n_pose, "rg_h": n_pose} if has_rot_gate else {},
            {**FlatLayout.euro_slots("oe", n_pose), **FlatLayout.so3_euro_slots("so", n_pose)}
            if kf is None
            else {**FlatLayout.cv_kf_slots("kp", n_pose), **FlatLayout.so3_kf_slots("kq", n_pose)},
            FlatLayout.so3_euro_slots("fr", 2) if foot_fc is not None else {},
        )
        self._layout = lay
        self._state_idx = lay.idx
        self._state_dim = lay.dim
        sl = lay.sl
        put = lay.put

        frame_joints_j = self._frame_joints
        frame_offsets_j = jnp.asarray(self._frame_offsets)
        rot_offsets_j = jnp.asarray(self._rot_offsets)
        base_pos_w_j = jnp.asarray(self._base_pos_weights)
        base_rot_w_j = jnp.asarray(self._base_rot_weights)
        root_idx = self._root_idx
        chest_idx = self._chest_frame_idx
        lf_idx = self._left_foot_pos_idx
        rf_idx = self._right_foot_pos_idx
        lh_idx = int(self._ee_pos_frame_idx[0])
        rh_idx = int(self._ee_pos_frame_idx[1])
        ee_pos_idx_j = self._ee_pos_frame_idx
        ee_rot_idx_j = self._ee_rot_frame_idx
        ee_has_rot_j = jnp.asarray(self._ee_has_rot)
        leg_mask_j = jnp.asarray(self._leg_mask)
        uf_mask_j = jnp.asarray(self._upper_foot_mask)
        is_lf_j = jnp.asarray(self._is_left_foot_mask)
        root_off_j = jnp.asarray(self._root_offset)
        r_root_zero_j = jnp.asarray(self._root_rot_zero)
        r_chest_zero_j = jnp.asarray(self._chest_rot_zero)
        r_chest_off_j = jnp.asarray(self._chest_rot_offset)
        r2chest_j = jnp.asarray(self._root_to_chest_local)
        ch2sh_l_j = jnp.asarray(self._chest_to_sh_l_local)
        ch2sh_r_j = jnp.asarray(self._chest_to_sh_r_local)
        hip_l_hc_j = jnp.asarray(self._hip_l_from_hc_zero)
        hip_r_hc_j = jnp.asarray(self._hip_r_from_hc_zero)
        r_leg_len = self._robot_leg_length
        r_leg_reach = self._robot_leg_reach
        r_ankle_z = self._robot_ankle_z
        r_hip_z_aa = float(self._hip_center_z_zero - self._robot_ankle_z)
        r_sh_z_hc = float(self._shoulder_z_above_hc)
        r_max_l = self._arm_max_reach_l
        r_max_r = self._arm_max_reach_r
        r_arm_mean = 0.5 * (self._arm_max_reach_l + self._arm_max_reach_r)
        fwd_z3_j = jnp.asarray(self._fwd_zero_3d)
        r0_hbase_j = jnp.asarray(self._root_zero_human_base)
        yaw_zero = self._yaw_zero
        lf_rot_idx = self._left_foot_rot_idx
        rf_rot_idx = self._right_foot_rot_idx
        jl_gain = float(base.joint_limit_gain)
        fl_gain = float(fl.gain)
        fl_margin = float(fl.margin)
        solver_tol = float(base.solver.solver_tol)
        init_gain = float(base.gain)
        gain_cap = cfg.gain
        substeps_cfg = int(cfg.substeps)
        base_subs = 1 if int(cfg.substeps) <= 3 else 2
        root_z_scale = float(cfg.root_z_weight_scale)

        self._step_body, self._compiled_step = build_locomotion_kernel(
            SimpleNamespace(
                robot=robot,
                cfg=cfg,
                base=base,
                mode=mode,
                m_tr=m_tr,
                nv=nv,
                nv_fb=nv_fb,
                n_act=n_act,
                n_ineq=n_ineq,
                n_pg=n_pg,
                n_pose=n_pose,
                n_raw_poses=n_raw_poses,
                lay=lay,
                sl=sl,
                put=put,
                q_min=q_min,
                q_max=q_max,
                v_max=v_max,
                reg_diag=reg_diag,
                q_default=q_default,
                acc_reg=acc_reg,
                G_box=G_box,
                pen_arr=pen_arr,
                diag_idx=diag_idx,
                has_acc_lim=has_acc_lim,
                accel_lim=accel_lim,
                jl_gain=jl_gain,
                fl_gain=fl_gain,
                fl_margin=fl_margin,
                solver_tol=solver_tol,
                init_gain=init_gain,
                gain_cap=gain_cap,
                substeps_cfg=substeps_cfg,
                base_subs=base_subs,
                root_z_scale=root_z_scale,
                ns_task=ns_task,
                noslip_task=noslip_task,
                floor_sph_con=floor_sph_con,
                foot_specs=foot_specs,
                bp_joints=bp_joints,
                bp_pts=bp_pts,
                k_body=k_body,
                sc_caps=sc_caps,
                sc_other=sc_other,
                k_sc=k_sc,
                kf=kf,
                has_pos_gate=has_pos_gate,
                has_rot_gate=has_rot_gate,
                foot_fc=foot_fc,
                foot_rows=foot_rows,
                pg_idx_in_full=pg_idx_in_full,
                spec_p_in_pg=spec_p_in_pg,
                spec_r_in_full=spec_r_in_full,
                hip_in_pg=hip_in_pg,
                chain_specs=chain_specs,
                role_map=role_map,
                slerp_root_mask=slerp_root_mask,
                frame_joints_j=frame_joints_j,
                frame_offsets_j=frame_offsets_j,
                rot_offsets_j=rot_offsets_j,
                base_pos_w_j=base_pos_w_j,
                base_rot_w_j=base_rot_w_j,
                root_idx=root_idx,
                chest_idx=chest_idx,
                lf_idx=lf_idx,
                rf_idx=rf_idx,
                lh_idx=lh_idx,
                rh_idx=rh_idx,
                lf_rot_idx=lf_rot_idx,
                rf_rot_idx=rf_rot_idx,
                ee_pos_idx_j=ee_pos_idx_j,
                ee_rot_idx_j=ee_rot_idx_j,
                ee_has_rot_j=ee_has_rot_j,
                leg_mask_j=leg_mask_j,
                uf_mask_j=uf_mask_j,
                is_lf_j=is_lf_j,
                root_off_j=root_off_j,
                r_root_zero_j=r_root_zero_j,
                r_chest_zero_j=r_chest_zero_j,
                r_chest_off_j=r_chest_off_j,
                r2chest_j=r2chest_j,
                ch2sh_l_j=ch2sh_l_j,
                ch2sh_r_j=ch2sh_r_j,
                hip_l_hc_j=hip_l_hc_j,
                hip_r_hc_j=hip_r_hc_j,
                r_leg_len=r_leg_len,
                r_leg_reach=r_leg_reach,
                r_ankle_z=r_ankle_z,
                r_hip_z_aa=r_hip_z_aa,
                r_sh_z_hc=r_sh_z_hc,
                r_max_l=r_max_l,
                r_max_r=r_max_r,
                r_arm_mean=r_arm_mean,
                fwd_z3_j=fwd_z3_j,
                r0_hbase_j=r0_hbase_j,
                yaw_zero=yaw_zero,
            )
        )

    @property
    def compiled_cache_size(self) -> int:
        return int(self._compiled_step._cache_size())

    @property
    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._q_min.copy(), self._q_max.copy()

    def calibrate_from_motion(self, motion: HumanMotion) -> CalibrationData:
        base = self.config.base_config
        jm = FIVE_POINT_JOINTS.get(motion.human_model, FIVE_POINT_JOINTS["smplx"])
        h_leg = float(np.mean([chain_length([motion.rest_point(p) for p in c]) for c in base.scaling.leg.human]))
        h_up = float(np.mean([chain_length([motion.rest_point(p) for p in c]) for c in base.scaling.upper.human]))
        scale = float(np.clip((self._robot_leg_length + self._robot_upper_length) / max(h_leg + h_up, 1e-6), 0.4, 2.0))
        h_ankle = float(np.mean([motion.rest_height(a) for a in base.floor.human_ankles]))
        hc_rest = motion.rest_point(base.scaling.hip_center)
        r2hc = hc_rest - motion.rest_point(jm["root"]) if jm["root"] in motion.joint_names else None
        spine_w = (
            scale * (SMPLX_TO_WORLD @ (motion.rest_point(jm["chest"]) - hc_rest))
            if jm["chest"] in motion.joint_names
            else self._spine_offset_robot.copy()
        )
        self._rest_arm_dirs.clear()
        if base.arm_frames.enabled:
            for chain in base.arm_frames.chains:
                if all(n in motion.joint_names for n in chain):
                    si, ei, wi, rp = *(motion.index(n) for n in chain), motion.rest_positions
                    self._rest_arm_dirs[chain[0]] = (_unit_vec(rp[ei] - rp[si]), _unit_vec(rp[wi] - rp[ei]))
        self.calibration = CalibrationData(
            scale,
            scale,
            self._robot_ankle_z - scale * h_ankle,
            float(motion.floor_z),
            h_leg,
            h_up,
            h_ankle,
            spine_w,
            root_to_hip_center=r2hc,
        )
        return self.calibration

    def _sparse_human_lengths(self, leg_std: float, upper_std: float) -> tuple[float, float]:
        """Human ``(leg, upper)`` chain lengths of the config's scaling chains, from the standard leg and upper-body
        lengths a sparse frame estimates (``leg_std``: hip -> knee -> ankle, ``upper_std``: hip center -> shoulder ->
        elbow -> wrist). Configs whose upper chain ends at the elbow or repeats the legs get their own length, so the
        sparse scale matches the scale of the full-body calibration (:meth:`calibrate_from_motion`)."""
        base = self.config.base_config
        hm = self.config.human_model
        leg = _human_chain_group_lengths(base.scaling.leg.human, hm)
        up = _human_chain_group_lengths(base.scaling.upper.human, hm)
        return (
            (leg_std, upper_std)
            if (leg is None or up is None)
            else (leg[0] * leg_std + leg[1] * upper_std, up[0] * leg_std + up[1] * upper_std)
        )

    def calibrate_from_frame(
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame | Anchor5Frame, *, floor_z: float | None = None
    ) -> CalibrationData:
        """One-shot calibration from a standing frame.

        A full-body frame gives the subject's chain lengths and hip center directly. A five-point frame uses the
        chest height above the ankles; an :class:`Anchor5Frame` or :class:`FourPointFrame` (hands + feet, no chest
        tracker) uses ``root_pos`` / ``pelvis.pos`` height when provided, or estimates standing root height from hand
        height and span."""
        base = self.config.base_config
        hm = self.config.human_model
        r_sum = self._robot_leg_length + self._robot_upper_length
        hip_c, ch_c, hc_r, ch_r = _RATIOS.get(hm, _RATIOS["smplx"])
        self._rest_arm_dirs.clear()
        if isinstance(frame, Anchor5Frame):
            frame = frame.to_four_point_frame()
        if isinstance(frame, FourPointFrame):
            ankle_z = min(float(frame.left_foot.pos[2]), float(frame.right_foot.pos[2]))
            b_tp = float(
                np.clip((float(np.linalg.norm(frame.left_hand.pos - frame.right_hand.pos)) - 0.75) / 0.40, 0.0, 1.0)
            )
            h_root = (
                max(float(frame.root_pos[2]) - ankle_z, 0.30)
                if frame.root_pos is not None
                else max(
                    max(0.5 * (float(frame.left_hand.pos[2]) + float(frame.right_hand.pos[2])) - ankle_z, 0.30)
                    / ((1.0 - b_tp) * 1.15 + b_tp * 1.46),
                    0.30,
                )
            )
            h_hc = hc_r * h_root
            h_leg, h_up = self._sparse_human_lengths(h_hc, (ch_r - hc_r) * h_root)
            xy = (
                frame.root_pos[:2]
                if frame.root_pos is not None
                else 0.5 * (frame.left_foot.pos[:2] + frame.right_foot.pos[:2])
            )
            p_hc = np.array([xy[0], xy[1], ankle_z + h_hc], dtype=np.float64)
            if frame.root_rot is not None:
                rq = frame.root_rot
            else:
                fwd = _infer_four_point_fwd_xp(
                    frame.left_hand.pos,
                    frame.right_hand.pos,
                    frame.left_foot.pos,
                    frame.right_foot.pos,
                    _rmat_np(frame.left_foot.quat_wxyz) @ self._rot_offsets[self._left_foot_rot_idx],
                    _rmat_np(frame.right_foot.quat_wxyz) @ self._rot_offsets[self._right_foot_rot_idx],
                    self._fwd_zero_3d,
                    self._fwd_zero_xy.copy(),
                    np,
                )
                dy = float(math.atan2(fwd[1], fwd[0])) - self._yaw_zero
                c = math.cos(dy)
                s = math.sin(dy)
                rq = normalize_quat_wxyz(
                    Rotation.from_matrix(
                        np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ self._root_zero_human_base
                    ).as_quat(scalar_first=True),
                    canonical=True,
                )
            root_pos_ref = frame.root_pos
            chest_pos_ref = None
        else:
            five = self._full_to_five_point(frame) if isinstance(frame, FullBodyFrame) else frame
            ankle_z = min(float(five.left_foot.pos[2]), float(five.right_foot.pos[2]))
            h_chest = max(
                float(five.chest.pos[2]) - min(float(five.left_foot.pos[2]), float(five.right_foot.pos[2])), 0.30
            )
            h_hc = hip_c * h_chest
            h_leg, h_up = self._sparse_human_lengths(h_hc, (ch_c - hip_c) * h_chest)
            xy = five.root_pos[:2] if five.root_pos is not None else five.chest.pos[:2]
            p_hc = np.array([xy[0], xy[1], ankle_z + h_hc], dtype=np.float64)
            if isinstance(frame, FullBodyFrame):
                js = frame.joints

                def f_pt(pt: str | tuple[str, ...]) -> np.ndarray:
                    return np.mean([js[n].pos for n in ((pt,) if isinstance(pt, str) else pt)], axis=0)

                if all(
                    n in js
                    for chs in (base.scaling.leg.human, base.scaling.upper.human)
                    for c in chs
                    for pt in c
                    for n in ((pt,) if isinstance(pt, str) else pt)
                ):
                    h_leg = float(np.mean([chain_length([f_pt(p) for p in c]) for c in base.scaling.leg.human]))
                    h_up = float(np.mean([chain_length([f_pt(p) for p in c]) for c in base.scaling.upper.human]))
                if all(h in js for h in base.scaling.hip_center):
                    p_hc = f_pt(tuple(base.scaling.hip_center))
                if base.arm_frames.enabled:
                    for chain in base.arm_frames.chains:
                        if all(n in js for n in chain):
                            sp, ep, wp = (js[n] for n in chain)
                            self._rest_arm_dirs[chain[0]] = (
                                _unit_vec(_rmat_np(sp.quat_wxyz).T @ (ep.pos - sp.pos)),
                                _unit_vec(_rmat_np(ep.quat_wxyz).T @ (wp.pos - ep.pos)),
                            )
            rq = five.root_rot
            root_pos_ref = five.root_pos
            chest_pos_ref = five.chest.pos

        scale = float(np.clip(r_sum / max(h_leg + h_up, 0.5), 0.4, 2.0))
        z_floor = ankle_z - self._robot_ankle_z if floor_z is None else float(floor_z)
        ankle_h = ankle_z - z_floor
        r_root = _rmat_np(rq)
        spine_off = (
            self._spine_offset_robot.copy()
            if chest_pos_ref is None
            else (r_root @ self._rot_offsets[self._root_idx] @ self._root_rot_zero.T).T
            @ (scale * (chest_pos_ref - p_hc))
        )
        self.calibration = CalibrationData(
            scale,
            scale,
            float(self._robot_ankle_z - scale * ankle_h),
            z_floor,
            h_leg,
            h_up,
            ankle_h,
            spine_off,
            root_to_hip_center=None if root_pos_ref is None else r_root.T @ (p_hc - root_pos_ref),
        )
        return self.calibration

    def _make_initial_state_vec(self, q_init: np.ndarray, explicit_q0: bool) -> jax.Array:
        sv = np.zeros(self._state_dim, dtype=np.float64)
        sv[slice(*self._state_idx["q"])], sv[slice(*self._state_idx["fwd4"])] = q_init, self._fwd_zero_xy
        if explicit_q0:
            sv[self._state_idx["solved"][0]] = 1.0
        for key in ("prev_rq", "rg_q", "so_qf", "so_qr", "so_qo", "kq_q", "kq_lr", "kq_qo"):
            if key in self._state_idx:
                sv[self._state_idx[key][0] : self._state_idx[key][1] : 4] = 1.0
        return jnp.asarray(sv)

    def reset(self, q0: np.ndarray | None = None) -> None:
        self._prev_timestamp = None
        self._step_index = 0
        self._latencies_ms.clear()
        if q0 is None:
            q_init = self._q_default.copy()
            explicit = False
        else:
            arr = np.asarray(q0, dtype=np.float64)
            if arr.shape != (self._robot.nq,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"q0 must be finite with shape ({self._robot.nq},), got {arr.shape}")
            q_init = arr.copy()
            explicit = True
            q_init[3:7], q_init[7:] = normalize_quat_wxyz(q_init[3:7]), np.clip(q_init[7:], self._q_min, self._q_max)
        self._q_prev, self._explicit_q0, self._state_vec = (
            q_init.copy(),
            explicit,
            self._make_initial_state_vec(q_init, explicit),
        )

    def warmup(self) -> float:
        if self._is_compiled:
            return self._compile_s
        dummy = np.zeros(self._raw_dim, dtype=np.float64)
        mo = 7 * self._n_raw_poses
        dummy[3:mo:7] = 1.0
        dummy[mo : mo + 9], dummy[mo + 9 : mo + 12], dummy[mo + 12 : mo + 15] = (
            [1.0 / self.config.fps, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, self._robot_ankle_z],
            self._spine_offset_robot,
            (
                self._default_root_to_hc
                if self.calibration.root_to_hip_center is None
                else self.calibration.root_to_hip_center
            ),
        )
        t0 = time.perf_counter()
        jax.block_until_ready(self._compiled_step(self._make_initial_state_vec(self._q_default, False), dummy)[1])
        self._compile_s = time.perf_counter() - t0
        self._is_compiled = True
        gc.collect()
        trim_heap()
        return self._compile_s

    def _sparse_poses(self, frame: FullBodyFrame, jm: Mapping[str, str]) -> tuple[Pose, ...]:
        js = frame.joints

        def rot_joint(pk: str, rk: str | None) -> Any:
            rn = jm[rk or pk]
            return js[rn] if rn in js else js[jm[pk]]

        return tuple(
            Pose._fast(js[jm[pk]].pos, rot_joint(pk, rk).quat_wxyz)
            for pk, rk in (
                ("left_hand", None),
                ("right_hand", None),
                ("left_ankle", "left_toe"),
                ("right_ankle", "right_toe"),
            )
        )

    def _full_to_five_point(self, frame: FullBodyFrame) -> FivePointFrame:
        jm = FIVE_POINT_JOINTS.get(self.config.human_model, FIVE_POINT_JOINTS["smplx"])
        lh, rh, lf, rf = self._sparse_poses(frame, jm)
        rp = frame.joints[jm["root"]]
        return FivePointFrame(
            lh, rh, lf, rf, frame.joints.get(jm["chest"], rp), rp.quat_wxyz, rp.pos, timestamp=frame.timestamp
        )

    def _pack_raw_input(
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame | Anchor5Frame, step_dt: float, buf: np.ndarray
    ) -> None:
        mode = self.config.mode
        n_rp = self._n_raw_poses
        p_view = buf[: 7 * n_rp].reshape(n_rp, 7)
        has_rp = 1.0
        has_rr = 1.0
        has_hips = 1.0
        if mode == "full":
            if not isinstance(frame, FullBodyFrame):
                raise TypeError("LocomotionTeleopRetargeter in mode='full' requires FullBodyFrame inputs")
            nmap = frame._name_map
            f_names = self._full_joint_names
            idx_arr = None
            if nmap is not None and frame._pos_arr is not None and frame._quat_arr is not None:
                c_key, c_idx = self._full_nmap_cache
                if c_key is nmap or (
                    c_key is not None
                    and len(nmap) == len(c_key)
                    and c_idx is not None
                    and all(nmap.get(n) == int(c_idx[i]) for i, n in enumerate(f_names))
                ):
                    idx_arr = c_idx
                elif all(n in nmap for n in f_names):
                    idx_arr = np.array([nmap[n] for n in f_names], dtype=np.intp)
                    self._full_nmap_cache = (nmap, idx_arr)
            if idx_arr is not None and frame._pos_arr is not None and frame._quat_arr is not None:
                p_view[:, :3], p_view[:, 3:7], all_present = frame._pos_arr[idx_arr], frame._quat_arr[idx_arr], True
            else:
                js = frame.joints
                all_present = True
                jm = FIVE_POINT_JOINTS.get(self.config.human_model, FIVE_POINT_JOINTS["smplx"])
                for i, nm in enumerate(f_names):
                    jp = js.get(nm)
                    if jp is not None:
                        p_view[i, :3], p_view[i, 3:7] = jp.pos, jp.quat_wxyz
                    else:
                        all_present, p_view[i, :3] = False, 0.0
                        if nm in self._rot_set:
                            if (
                                nm in ("spine1", "spine2", "Spine1", "Spine2")
                                and jm["root"] in js
                                and jm["chest"] in js
                            ):
                                p_view[i, 3:7] = quat_slerp_step(
                                    js[jm["root"]].quat_wxyz, js[jm["chest"]].quat_wxyz, 0.35
                                )
                            else:
                                raise KeyError(f"FullBodyFrame missing joint {nm!r}")
                        elif nm in self._pos_set:
                            raise KeyError(f"FullBodyFrame missing joint {nm!r}")
                        else:
                            p_view[i, 3:7] = [1.0, 0.0, 0.0, 0.0]
                has_hips = 1.0 if all(h in js for h in self.config.base_config.scaling.hip_center) else 0.0
            arm_off = 7 * n_rp + 15
            for ci, c_names in enumerate(self._arm_chains):
                am = buf[arm_off + 8 * ci : arm_off + 8 * (ci + 1)]
                am[0] = 1.0 if (all_present or all(n in frame.joints for n in c_names)) else 0.0
                rd = self._rest_arm_dirs.get(c_names[0])
                if rd is not None:
                    am[1], am[2:5], am[5:8] = 1.0, rd[0], rd[1]
                else:
                    am[1:] = 0.0
        elif mode == "five_point":
            fp = self._full_to_five_point(frame) if isinstance(frame, FullBodyFrame) else frame
            if not isinstance(fp, FivePointFrame):
                raise TypeError(
                    "LocomotionTeleopRetargeter in mode='five_point' requires FullBodyFrame or FivePointFrame"
                )
            for k_i, ps in enumerate((fp.left_hand, fp.right_hand, fp.left_foot, fp.right_foot, fp.chest)):
                p_view[k_i, :3], p_view[k_i, 3:7] = ps.pos, ps.quat_wxyz
            has_rp, p_view[5, :3], p_view[5, 3:7] = (
                (0.0 if fp.root_pos is None else 1.0),
                (fp.chest.pos if fp.root_pos is None else fp.root_pos),
                fp.root_rot,
            )
        else:
            if isinstance(frame, FullBodyFrame):
                jm4 = FOUR_POINT_JOINTS.get(self.config.human_model, FOUR_POINT_JOINTS["smplx"])
                rp = frame.joints.get(jm4["root"]) if mode == "anchor5" else None
                fr4 = FourPointFrame(
                    *self._sparse_poses(frame, jm4),
                    root_rot=None if rp is None else rp.quat_wxyz,
                    root_pos=None if rp is None else rp.pos,
                    timestamp=frame.timestamp,
                )
            elif isinstance(frame, Anchor5Frame):
                fr4 = frame.to_four_point_frame()
            elif isinstance(frame, FivePointFrame):
                fr4 = FourPointFrame(
                    frame.left_hand,
                    frame.right_hand,
                    frame.left_foot,
                    frame.right_foot,
                    frame.root_rot,
                    frame.root_pos,
                    frame.timestamp,
                )
            elif isinstance(frame, FourPointFrame):
                fr4 = frame
            else:
                raise TypeError(
                    f"LocomotionTeleopRetargeter in mode={mode!r} requires FullBodyFrame, FivePointFrame, "
                    "FourPointFrame, or Anchor5Frame"
                )
            for k_i, ps in enumerate((fr4.left_hand, fr4.right_hand, fr4.left_foot, fr4.right_foot)):
                p_view[k_i, :3], p_view[k_i, 3:7] = ps.pos, ps.quat_wxyz
            has_rp = 0.0 if fr4.root_pos is None else 1.0
            has_rr = 0.0 if fr4.root_rot is None else 1.0
            p_view[4, :3], p_view[4, 3:7] = (
                (0.5 * (fr4.left_foot.pos + fr4.right_foot.pos) if fr4.root_pos is None else fr4.root_pos),
                ([1.0, 0.0, 0.0, 0.0] if fr4.root_rot is None else fr4.root_rot),
            )

        cal = self.calibration
        mo = 7 * n_rp
        buf[mo : mo + 9] = [
            step_dt,
            has_rp,
            has_rr,
            has_hips,
            cal.leg_scale,
            cal.upper_scale,
            cal.floor_dz,
            cal.human_floor_z,
            cal.human_ankle_height or (self._robot_ankle_z / cal.leg_scale),
        ]
        buf[mo + 9 : mo + 12], buf[mo + 12 : mo + 15] = (
            (self._spine_offset_robot if cal.spine_offset_robot is None else cal.spine_offset_robot),
            (self._default_root_to_hc if cal.root_to_hip_center is None else cal.root_to_hip_center),
        )

    def _resolve_dt(
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame | Anchor5Frame, dt: float | None
    ) -> float:
        if dt is not None:
            if dt <= 0.0 or not math.isfinite(dt):
                raise ValueError(f"dt must be finite and > 0, got {dt}")
            step_dt = float(dt)
        elif (
            frame.timestamp is not None and self._prev_timestamp is not None and frame.timestamp > self._prev_timestamp
        ):
            step_dt = float(frame.timestamp - self._prev_timestamp)
        else:
            step_dt = 1.0 / self.config.fps
        if frame.timestamp is not None and (
            self._prev_timestamp is None or float(frame.timestamp) > self._prev_timestamp
        ):
            self._prev_timestamp = float(frame.timestamp)
        return min(step_dt, self.config.max_step_dt)

    def step(
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame | Anchor5Frame, dt: float | None = None
    ) -> LocomotionStepResult:
        """Retarget one streaming human body frame (full-body, five-point, four-point, or anchor5) to the humanoid."""
        if not self._is_compiled:
            self.warmup()
        t_start = time.perf_counter()
        self._pack_raw_input(frame, self._resolve_dt(frame, dt), self._raw_buf)
        self._state_vec, flat_out = self._compiled_step(self._state_vec, self._raw_buf)
        out_np = np.asarray(flat_out)
        nq = self._robot.nq
        n_act = self._robot.nv - self._robot.nv_floating
        q_np = out_np[:nq].copy()
        joint_vel = out_np[nq : nq + n_act].copy()
        base_o = nq + n_act
        self._q_prev = q_np
        ee_p = out_np[base_o : base_o + 12].reshape(4, 3).copy()
        ee_q = out_np[base_o + 12 : base_o + 28].reshape(4, 4).copy()
        ee_pe = out_np[base_o + 28 : base_o + 32]
        ee_re = out_np[base_o + 32 : base_o + 36]
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self._latencies_ms.append(latency_ms)
        self._step_index += 1
        return LocomotionStepResult(
            q_np,
            joint_vel,
            {r: Pose._fast(ee_p[i], ee_q[i]) for i, r in enumerate(_EE_ROLES)},
            {r: float(ee_pe[i]) for i, r in enumerate(_EE_ROLES)},
            {r: float(ee_re[i]) for i, r in enumerate(_EE_ROLES) if self._ee_has_rot[i]},
            latency_ms,
            bool(out_np[base_o + 36] > 0.5),
            self._step_index - 1,
        )

    def retarget_stream(
        self, frames: Sequence[FullBodyFrame | FivePointFrame | FourPointFrame | Anchor5Frame], dt: float | None = None
    ) -> LocomotionResult:
        fps_eff = (1.0 / float(dt)) if (dt is not None and dt > 0.0) else float(self.config.fps)
        self.reset()
        cal = self.calibration
        meta = {
            "mode": self.config.mode,
            "human_model": self.config.human_model,
            "config": self.config.base_config.path or self.config.base_config.name,
            "clip_params": {
                "leg_scale": float(cal.leg_scale),
                "upper_scale": float(cal.upper_scale),
                "floor_dz": float(cal.floor_dz),
            },
        }
        n_f = len(frames)
        if not n_f:
            return LocomotionResult(
                self.config.robot,
                fps_eff,
                np.zeros((0, self._robot.nq)),
                list(self._model.joint_names),
                self.config.robot_config.root_link,
                {"compile_s": self.latency_stats().compile_s, "solve_s": 0.0, "frames": 0.0, "fps": 0.0},
                meta,
            )
        if not self._is_compiled:
            self.warmup()
        blk = 128
        n_pad = ((n_f + blk - 1) // blk) * blk
        raw_mat = np.zeros((n_pad, self._raw_dim), dtype=np.float64)
        for i, fr in enumerate(frames):
            self._pack_raw_input(fr, self._resolve_dt(fr, dt), raw_mat[i])
        if n_pad > n_f:
            raw_mat[n_f:] = raw_mat[n_f - 1]
        if self._compiled_scan is None:
            self._compiled_scan = make_chunked_scan(self._step_body, self._robot.nq)
            jax.block_until_ready(self._compiled_scan(self._state_vec, raw_mat[:blk], jnp.int32(1))[1])
        t0 = time.perf_counter()
        sv_cur = self._state_vec
        q_blks = []
        for b0 in range(0, n_pad, blk):
            sv_cur, qb = self._compiled_scan(sv_cur, raw_mat[b0 : b0 + blk], jnp.int32(min(blk, n_f - b0)))
            q_blks.append(qb)
        q_arr = np.asarray(jnp.concatenate(q_blks, axis=0), dtype=np.float64)[:n_f].copy()
        solve_s = max(time.perf_counter() - t0, 1e-12)
        self._state_vec = sv_cur
        self._q_prev = q_arr[-1].copy()
        self._step_index = n_f
        self._latencies_ms.extend([(solve_s * 1000.0) / n_f] * n_f)
        st = self.latency_stats()
        return LocomotionResult(
            self.config.robot,
            fps_eff,
            q_arr,
            list(self._model.joint_names),
            self.config.robot_config.root_link,
            {
                "compile_s": st.compile_s,
                "solve_s": solve_s,
                "frames": float(n_f),
                "fps": n_f / solve_s,
                "mean_ms": st.mean_ms,
                "p50_ms": st.p50_ms,
                "p95_ms": st.p95_ms,
                "hz": st.hz,
            },
            meta,
        )

    def latency_stats(self) -> LatencyStats:
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=self._compile_s)


__all__ = ["LocomotionTeleopRetargeter", "NullspacePostureTask"]
