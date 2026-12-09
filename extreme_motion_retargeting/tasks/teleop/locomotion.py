"""Streaming humanoid whole-body, five-point, and four-point teleoperation retargeting."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import elastiqp.jax as eqp
import jax
import jax.numpy as jnp
import numpy as np
from frax.ik import FloorConstraint, SelfCollisionConstraint
from frax.ik.tasks import offset_transforms_and_jacobians
from frax.utils.rotation_utils import orientation_error_quat, quat_wxyz_to_rmat, rmat_to_quat_wxyz
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.robots.humanoid import HumanoidModel, load_humanoid
from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64
from extreme_motion_retargeting.tasks.locomotion.arms import bone_arm_rotations
from extreme_motion_retargeting.tasks.locomotion.constraints import (
    CapsuleSelfCollision,
    LinkPairSelfCollision,
    NoSlipTask,
    NullspacePostureTask,
    build_capsule_self_collision,
    build_noslip_task,
    build_sole_floor_specs,
    resolve_humanoid_limits_and_damping,
    sole_floor_rows,
)
from extreme_motion_retargeting.tasks.locomotion.engine import chain_length
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
from extreme_motion_retargeting.tasks.teleop.config import LocomotionTeleopConfig, classify_frame_role
from extreme_motion_retargeting.tasks.teleop.filters import (
    FlatLayout,
    SE3KalmanParams,
    flat_euro_step_xp,
    flat_se3_kf_step_xp,
    flat_so3_euro_step_xp,
    make_chunked_scan,
    pos_gate_step_xp,
    quat_norm_xp,
    quat_slerp_step,
    quat_slerp_xp,
    rot_gate_step_xp,
)
from extreme_motion_retargeting.tasks.teleop.types import (
    FIVE_POINT_JOINTS,
    FOUR_POINT_JOINTS,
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
    from extreme_motion_retargeting.human.body import HumanMotion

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


def _ss01(u: Any, xp: Any) -> Any:
    uc = xp.clip(u, 0.0, 1.0)
    return uc * uc * (3.0 - 2.0 * uc)


def _infer_four_point_fwd_xp(
    lh_p: Any, rh_p: Any, lf_p: Any, rf_p: Any, r_lfw: Any, r_rfw: Any, fwd_z3: Any, fallback_fwd: Any, xp: Any
) -> Any:
    flf = (r_lfw @ fwd_z3)[:2]
    frf = (r_rfw @ fwd_z3)[:2]
    mfz = xp.minimum(lf_p[2], rf_p[2])
    nlf = xp.linalg.norm(flf)
    nrf = xp.linalg.norm(frf)
    ffwd = xp.where(
        nlf > 1e-4, (1.0 - 0.65 * _ss01((lf_p[2] - mfz - 0.04) / 0.16, xp)) * flf / xp.maximum(nlf, 1e-12), 0.0
    ) + xp.where(
        nrf > 1e-4, (1.0 - 0.65 * _ss01((rf_p[2] - mfz - 0.04) / 0.16, xp)) * frf / xp.maximum(nrf, 1e-12), 0.0
    )
    nfoot = xp.linalg.norm(ffwd)
    fdir = xp.where(nfoot > 1e-4, ffwd / xp.maximum(nfoot, 1e-12), fallback_fwd)
    lr_v = lh_p - rh_p
    hfwd = xp.stack([lr_v[1], -lr_v[0]])
    nhand = xp.linalg.norm(hfwd)
    hdir = hfwd / xp.maximum(nhand, 1e-12)
    wh = 0.25 * _ss01((nhand - 0.22) / 0.15, xp) * _ss01((xp.sum(hdir * fdir) - 0.15) / 0.35, xp)
    cand = (1.0 - wh) * fdir + wh * hdir
    ncand = xp.linalg.norm(cand)
    return xp.where((nhand > 1e-4) & (ncand > 1e-4), cand / xp.maximum(ncand, 1e-12), fdir)


def _jax_spine_arc(r_rw: jax.Array, r_cw: jax.Array, r_rz: jax.Array, r_cz: jax.Array, d_sp: jax.Array) -> jax.Array:
    dr_r = r_rw @ r_rz.T
    qr = rmat_to_quat_wxyz((r_rw @ r_rz.T).T @ (r_cw @ r_cz.T))
    qp = qr * jnp.where(qr[0] < 0.0, -1.0, 1.0)
    ha = jnp.arctan2(jnp.linalg.norm(qp[1:]), jnp.clip(qp[0], 0.0, 1.0))
    qq = jnp.concatenate([jnp.array([1.0 + jnp.clip(qp[0], 0.0, 1.0)], dtype=qp.dtype), qp[1:]])
    return jnp.where(ha < 1e-4, 1.0 - ha * ha / 6.0, jnp.sin(ha) / ha) * (
        (dr_r @ quat_wxyz_to_rmat(qq / jnp.maximum(jnp.linalg.norm(qq), 1e-12))) @ d_sp
    )


def _jax_proj_ball(pt: jax.Array, ctr: jax.Array, rad: jax.Array | float) -> jax.Array:
    d = pt - ctr
    return ctr + jnp.minimum(1.0, rad / jnp.maximum(jnp.linalg.norm(d), 1e-12)) * d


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

        def lean_substep(
            q_cur: jax.Array,
            ws_x: jax.Array,
            ws_z: jax.Array,
            f_pos: jax.Array,
            f_rmat: jax.Array,
            w_pos: jax.Array,
            gain_s: Any,
            acc_sc: jax.Array,
            v_ref_loc: jax.Array,
            v_lo_act: jax.Array,
            v_hi_act: jax.Array,
            dt_s: Any,
            vd_act: jax.Array,
            idx_sub: jax.Array,
            n_tot: jax.Array,
            contact_w: jax.Array,
            use_acc_band: bool,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            tfs = robot.joint_to_world_transforms(q_cur)
            jv, jw = robot._joint_jacobians(tfs)
            tfs_f, jv_f, jw_f = offset_transforms_and_jacobians(
                tfs[frame_joints_j], jv[frame_joints_j], jw[frame_joints_j], frame_offsets_j
            )
            v_des_f = jnp.concatenate(
                [
                    -gain_s * (tfs_f[:, :3, 3] - f_pos),
                    -gain_s * jax.vmap(orientation_error_quat)(tfs_f[:, :3, :3], f_rmat),
                ],
                axis=1,
            ).reshape(-1)
            w_pos3 = w_pos if w_pos.ndim == 2 else jnp.repeat(w_pos[:, None], 3, 1)
            wf = jnp.concatenate([w_pos3, jnp.repeat(base_rot_w_j[:, None], 3, 1)], 1).reshape(-1)
            wj_f = wf[:, None] * jnp.concatenate([jv_f, jw_f], axis=1).reshape(6 * m_tr, nv)
            P = (wj_f.T @ wj_f).at[diag_idx, diag_idx].add(jnp.asarray(reg_diag) + acc_sc)
            c = -(wj_f.T @ (wf * v_des_f)) - acc_sc * v_ref_loc

            vm_j = jnp.asarray(v_max)
            rem_n = jnp.maximum(n_tot - idx_sub, 1).astype(jnp.float64) if (use_acc_band and substeps_cfg > 1) else 1.0
            v_cap_lo, v_cap_hi = (
                (jnp.minimum(-vm_j - vd_act, 0.0) / rem_n, jnp.maximum(vm_j - vd_act, 0.0) / rem_n)
                if (use_acc_band and substeps_cfg > 1)
                else (-vm_j, vm_j)
            )
            if ns_task is not None:
                P, c = ns_task.add_to_qp(
                    P,
                    c,
                    q_cur,
                    tfs,
                    jv,
                    jw,
                    gain_scale=jnp.minimum(
                        float(substeps_cfg) / jnp.maximum(n_tot.astype(jnp.float64), 1.0), 0.95 / (ns_task.gain * dt_s)
                    )
                    if (use_acc_band and substeps_cfg > 1 and ns_task.gain > 0.0)
                    else 1.0,
                )
            if noslip_task is not None:
                P, c = noslip_task.add_to_qp(P, c, contact_w, tfs, jv, jw)

            jl_g = jnp.minimum(jl_gain, 1.0 / dt_s)
            q_act = q_cur[robot.nq_floating :]
            lb_jl = jnp.maximum(v_cap_lo, jl_g * (jnp.asarray(q_min) - q_act))
            ub_jl = jnp.maximum(jnp.minimum(v_cap_hi, jl_g * (jnp.asarray(q_max) - q_act)), lb_jl)
            lb_eff = jnp.clip(jnp.maximum(lb_jl, v_lo_act), lb_jl, ub_jl) if (has_acc_lim and use_acc_band) else lb_jl
            ub_eff = jnp.clip(jnp.minimum(ub_jl, v_hi_act), lb_eff, ub_jl) if (has_acc_lim and use_acc_band) else ub_jl
            G_list = [jnp.asarray(G_box)]
            h_list = [jnp.concatenate([ub_eff, -lb_eff])]

            if floor_sph_con is not None:
                g_sp, h_sp = floor_sph_con.rows(q_cur, None)
                G_list.append(g_sp)
                h_list.append(h_sp * jnp.minimum(1.0, 1.0 / (float(floor_sph_con.gain) * dt_s)))

            fl_cap = jnp.minimum(fl_gain, 1.0 / dt_s)
            fl_g_parts = []
            fl_d_parts = []
            if foot_specs:
                fl_g_parts, hf, fl_d_parts = sole_floor_rows(tfs, jv, jw, foot_specs, fl_cap, fl_margin)
                G_list.extend(fl_g_parts)
                h_list.extend(hf)
            if k_body > 0:
                bp_j = jnp.asarray(bp_joints)
                bp_p = jnp.asarray(bp_pts)
                tfs_b = tfs[bp_j]
                zb = tfs_b[:, 2, 3] + jnp.einsum("kb,kb->k", tfs_b[:, 2, :3], bp_p)
                rb = jnp.einsum("kab,kb->ka", tfs_b[:, :2, :3], bp_p)
                g_b = -(jv[bp_j, 2] + rb[:, 1:2] * jw[bp_j, 0] - rb[:, 0:1] * jw[bp_j, 1])
                G_list.append(g_b)
                h_list.append(fl_cap * (zb - fl_margin))
                fl_g_parts.append(g_b)
                fl_d_parts.append(zb - fl_margin)

            g_sc_row = d_sc_row = None
            if k_sc > 0 and sc_caps is not None:
                sc_cap = jnp.minimum(float(sc_caps.gain), 1.0 / dt_s)
                g_sc_row, h_sc, _ = sc_caps.active_rows(tfs, jv, jw, k_rows=k_sc, eff_gain=sc_cap)
                G_list.append(g_sc_row)
                h_list.append(h_sc)
                d_sc_row = h_sc / jnp.maximum(sc_cap, 1e-12)
            if sc_other is not None:
                g_so, h_so = sc_other.rows(q_cur, None)
                G_list.append(g_so)
                h_list.append(h_so * jnp.minimum(1.0, 1.0 / (float(sc_other.gain) * dt_s)))

            res = eqp.solve(
                P,
                c,
                jnp.concatenate(G_list, axis=0),
                jnp.concatenate(h_list, axis=0),
                penalty=jnp.asarray(pen_arr),
                eps_abs=solver_tol,
                warm_start=(ws_x, jnp.zeros(0, dtype=q_cur.dtype), ws_z),
                target_kappa=0.0,
                ruiz=False,
            )
            min_fz = (
                jnp.min(jnp.concatenate(fl_d_parts) - (jnp.concatenate(fl_g_parts, axis=0) @ res.x) * dt_s)
                if fl_g_parts
                else jnp.float64(1.0)
            )
            min_sc = (
                jnp.min(d_sc_row - (g_sc_row @ res.x) * dt_s)
                if (g_sc_row is not None and d_sc_row is not None)
                else jnp.float64(1.0)
            )
            return (
                robot.integrate(q_cur, res.x, dt_s),
                res.x,
                res.z,
                res.converged,
                jnp.where(use_acc_band & ((min_fz < -0.0001) | (min_sc < -0.0002)), jnp.int32(substeps_cfg), n_tot),
            )

        def apply_pos_gate(
            sv: jax.Array, p_main: jax.Array, p_opt: jax.Array | None, dt_in: jax.Array, has_opt: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            pg_i = sl(sv, "pg_init")
            gx = sl(sv, "pg_x", (n_pg + 1, 3))
            gxr = sl(sv, "pg_raw", (n_pg + 1, 3))
            gv = sl(sv, "pg_v", (n_pg + 1, 3))
            gh = sl(sv, "pg_h")
            gm = float(cfg.input_pos_gate_m)
            gh_s = cfg.input_pos_gate_hold_s
            gs = cfg.input_pos_gate_speed_gain
            nm = p_main.shape[0]
            u0 = pg_i[0] > 0.5
            po_m, rx_m, vn_m, hn_m, _ = pos_gate_step_xp(
                p_main, gx[:nm], gxr[:nm], gv[:nm], gh[:nm], dt_in, gm, gh_s, gs, xp=jnp
            )
            pm = jnp.where(u0, po_m, p_main)
            gx_n = gx.at[:nm].set(pm)
            gxr_n = gxr.at[:nm].set(jnp.where(u0, rx_m, p_main))
            gv_n = gv.at[:nm].set(jnp.where(u0, vn_m, 0.0))
            gh_n = gh.at[:nm].set(jnp.where(u0, hn_m, 0.0))
            if p_opt is not None:
                po_r, rx_r, vn_r, hn_r, _ = pos_gate_step_xp(
                    p_opt,
                    gx[nm : nm + 1],
                    gxr[nm : nm + 1],
                    gv[nm : nm + 1],
                    gh[nm : nm + 1],
                    dt_in,
                    gm,
                    gh_s,
                    gs,
                    xp=jnp,
                )
                ur = (pg_i[1] > 0.5) & has_opt
                pr = jnp.where(ur, po_r, p_opt)
                gx_n, gxr_n, gv_n, gh_n = (
                    gx_n.at[nm : nm + 1].set(pr),
                    gxr_n.at[nm : nm + 1].set(jnp.where(ur, rx_r, p_opt)),
                    gv_n.at[nm : nm + 1].set(jnp.where(ur, vn_r, 0.0)),
                    gh_n.at[nm : nm + 1].set(jnp.where(ur, hn_r, 0.0)),
                )
                p_ret = jnp.concatenate([pm, pr], axis=0)
                pg_in = jnp.array([1.0, jnp.where(has_opt, 1.0, 0.0)])
            else:
                p_ret = pm
                pg_in = pg_i.at[0].set(1.0)
            return put(sv, pg_x=gx_n, pg_raw=gxr_n, pg_v=gv_n, pg_h=gh_n, pg_init=pg_in), p_ret

        def step_body(sv: jax.Array, raw_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            pose_end = 7 * n_raw_poses
            raw_poses = raw_in[:pose_end].reshape(n_raw_poses, 7)
            meta = raw_in[pose_end : pose_end + 15]
            arm_meta = raw_in[pose_end + 15 :]
            dt_in = meta[0]
            has_rp_in = meta[1] > 0.5
            has_rr_in = meta[2] > 0.5
            has_hips_in = meta[3] > 0.5
            cal_vec = meta[4:8]
            ankle_h_cal = meta[8]
            delta_spine = meta[9:12]
            r2hc = meta[12:15]
            f_init = sl(sv, "filt_init")[0] > 0.5
            rp_init = sl(sv, "rp_init")[0] > 0.5
            rr_init = sl(sv, "rr_init")[0] > 0.5

            if mode == "full":
                sv, p_gated = (
                    apply_pos_gate(sv, raw_poses[pg_idx_in_full, :3], None, dt_in, jnp.bool_(False))
                    if has_pos_gate
                    else (sv, raw_poses[pg_idx_in_full, :3])
                )
                p_tr = p_gated[spec_p_in_pg]
                q_full_n = quat_norm_xp(raw_poses[:, 3:7], jnp)
                p_chan = jnp.concatenate(
                    [p_tr, jnp.where(has_hips_in, jnp.mean(p_gated[hip_in_pg], axis=0), p_tr[root_idx])[None, :]],
                    axis=0,
                )
                q_tr = q_full_n[spec_r_in_full]
                for ci, (s_pg, e_pg, w_pg, s_fl, e_fl, up_sl, fo_sl, ref_dir) in enumerate(chain_specs):
                    cm = arm_meta[8 * ci : 8 * (ci + 1)]
                    rs_m = quat_wxyz_to_rmat(q_full_n[s_fl])
                    re_m = quat_wxyz_to_rmat(q_full_n[e_fl])
                    ps_v = p_gated[s_pg]
                    pe_v = p_gated[e_pg]
                    pw_v = p_gated[w_pg]
                    r_up, r_fo = bone_arm_rotations(
                        jnp.stack([rs_m, re_m, re_m]),
                        jnp.stack([ps_v, pe_v, pw_v]),
                        (0, 1, 2),
                        base.arm_frames.forward,
                        base.arm_frames.blend_deg,
                        reference=ref_dir,
                        rest_d0=jnp.where(cm[1] > 0.5, cm[2:5], rs_m.T @ (pe_v - ps_v)),
                        rest_d0f=jnp.where(cm[1] > 0.5, cm[5:8], re_m.T @ (pw_v - pe_v)),
                        xp=jnp,
                    )
                    if len(up_sl):
                        q_tr = q_tr.at[up_sl].set(jnp.where(cm[0] > 0.5, rmat_to_quat_wxyz(r_up)[None, :], q_tr[up_sl]))
                    if len(fo_sl):
                        q_tr = q_tr.at[fo_sl].set(jnp.where(cm[0] > 0.5, rmat_to_quat_wxyz(r_fo)[None, :], q_tr[fo_sl]))
                q_chan = jnp.concatenate([q_tr, q_tr[root_idx : root_idx + 1]], axis=0)
                imask = jnp.full((n_pose, 2), f_init)
            else:
                p_chan = raw_poses[:, :3]
                q_chan = quat_norm_xp(raw_poses[:, 3:7], jnp)
                if has_pos_gate:
                    sv, p_chan = apply_pos_gate(sv, p_chan[:n_pg], p_chan[n_pg : n_pg + 1], dt_in, has_rp_in)
                imask = jnp.full((n_pose, 2), f_init).at[n_pg, 0].set(rp_init & has_rp_in)
                if mode == "four_point":
                    imask = imask.at[4, 1].set(rr_init & has_rr_in)

            if has_rot_gate:
                qg_n, rh_n = rot_gate_step_xp(
                    q_chan,
                    sl(sv, "rg_q", (n_pose, 4)),
                    sl(sv, "rg_h"),
                    dt_in,
                    float(cfg.input_rot_gate_rad),
                    cfg.input_gate_hold_s,
                    xp=jnp,
                )
                q_chan = jnp.where(imask[:, 1:2], qg_n, q_chan)
                sv = put(sv, rg_q=q_chan, rg_h=jnp.where(imask[:, 1], rh_n, 0.0))

            if kf is not None:
                sv, pf, qf = flat_se3_kf_step_xp(
                    sv,
                    lay,
                    "kp",
                    "kq",
                    n_pose,
                    p_chan,
                    q_chan,
                    dt_in,
                    kf,
                    cfg.input_pos_deadzone_m,
                    cfg.input_rot_deadzone_rad,
                    imask[:, 0],
                    imask[:, 1],
                    jnp,
                )
            else:
                sv, pf = flat_euro_step_xp(
                    sv,
                    lay,
                    "oe",
                    n_pose,
                    p_chan,
                    dt_in,
                    cfg.input_pos_min_cutoff_hz,
                    cfg.input_pos_beta,
                    cfg.input_d_cutoff_hz,
                    cfg.input_pos_isotropic,
                    cfg.input_pos_deadzone_m,
                    imask[:, 0],
                    jnp,
                )
                sv, qf = flat_so3_euro_step_xp(
                    sv,
                    lay,
                    "so",
                    n_pose,
                    q_chan,
                    dt_in,
                    cfg.input_rot_min_cutoff_hz,
                    cfg.input_rot_beta,
                    cfg.input_d_cutoff_hz,
                    cfg.input_rot_deadzone_rad,
                    imask[:, 1],
                    jnp,
                )
            if foot_fc is not None:
                sv, qf_feet = flat_so3_euro_step_xp(
                    sv,
                    lay,
                    "fr",
                    2,
                    q_chan[foot_rows],
                    dt_in,
                    float(foot_fc),
                    float(cfg.input_foot_rot_beta),
                    cfg.input_d_cutoff_hz,
                    None,
                    imask[foot_rows, 1],
                    jnp,
                )
                qf = qf.at[foot_rows].set(qf_feet)
            sv = put(
                sv,
                filt_init=jnp.array([1.0]),
                rp_init=jnp.array([jnp.where(has_rp_in, 1.0, 0.0)]),
                rr_init=jnp.array([jnp.where(has_rr_in, 1.0, 0.0)]),
            )

            if mode == "full":
                pos_h = pf[:m_tr]
                quat_h = qf[:m_tr]
                anchor_h = pf[m_tr]
                raw_root_q = qf[root_idx]
                foot_pos_h = jnp.stack([pf[lf_idx], pf[rf_idx]], axis=0)
            elif mode == "five_point":
                rp_filt = jnp.where(has_rp_in, pf[5], pf[4])
                pos_h = pf.at[5].set(rp_filt)[role_map]
                quat_h = qf[role_map]
                if np.any(slerp_root_mask):
                    quat_h = jnp.where(
                        jnp.asarray(slerp_root_mask)[:, None], quat_slerp_xp(qf[5], qf[4], 0.5, jnp)[None, :], quat_h
                    )
                anchor_h = rp_filt
                cp_h = pf[4]
                cq_h = qf[4]
                raw_root_q = qf[5]
                foot_pos_h = jnp.stack([pf[2], pf[3]], axis=0)
            else:
                prev_fwd4 = sl(sv, "fwd4")
                fwd_inf = _infer_four_point_fwd_xp(
                    pf[0],
                    pf[1],
                    pf[2],
                    pf[3],
                    quat_wxyz_to_rmat(qf[2]) @ rot_offsets_j[lf_rot_idx],
                    quat_wxyz_to_rmat(qf[3]) @ rot_offsets_j[rf_rot_idx],
                    fwd_z3_j,
                    prev_fwd4,
                    jnp,
                )
                sv = put(sv, fwd4=jnp.where(has_rr_in, prev_fwd4, fwd_inf))
                dyaw = jnp.arctan2(fwd_inf[1], fwd_inf[0]) - yaw_zero
                cy = jnp.cos(dyaw)
                sy = jnp.sin(dyaw)
                q_inf = rmat_to_quat_wxyz(jnp.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ r0_hbase_j)
                rr_filt = jnp.where(has_rr_in, qf[4], q_inf * jnp.where(q_inf[0] < 0.0, -1.0, 1.0))
                rp_filt = jnp.where(has_rp_in, pf[4], 0.5 * (pf[2] + pf[3]))
                pos_h = pf.at[4].set(rp_filt)[role_map]
                quat_h = qf.at[4].set(rr_filt)[role_map]
                anchor_h = rp_filt
                raw_root_q = rr_filt
                foot_pos_h = jnp.stack([pf[2], pf[3]], axis=0)

            if noslip_task is not None:
                cl = base.contact_lock
                spd = jnp.where(
                    sl(sv, "foot_init")[0] > 0.5,
                    jnp.linalg.norm(foot_pos_h - sl(sv, "prev_foot", (2, 3)), axis=-1) / dt_in,
                    0.0,
                )
                alp = jnp.minimum(1.0, dt_in * 15.0)
                contact_w = (1.0 - alp) * sl(sv, "contact_ema") + alp * (
                    (foot_pos_h[:, 2] <= cal_vec[3] + ankle_h_cal + cl.height_margin) & (spd <= cl.speed_thresh)
                ).astype(jnp.float64)
                sv = put(sv, contact_ema=contact_w, prev_foot=foot_pos_h, foot_init=jnp.array([1.0]))
            else:
                contact_w = jnp.zeros(2)

            s_leg = cal_vec[0]
            s_up = cal_vec[1]
            dz = cal_vec[2]
            z_floor = cal_vec[3]
            rmats = jax.vmap(quat_wxyz_to_rmat)(quat_h) @ rot_offsets_j
            leg_targets = jnp.stack(
                [s_leg * pos_h[:, 0], s_leg * pos_h[:, 1], s_leg * (pos_h[:, 2] - z_floor) + dz], axis=-1
            )
            lf_tgt = leg_targets[lf_idx]
            rf_tgt = leg_targets[rf_idx]
            z_min = jnp.minimum(lf_tgt[2], rf_tgt[2]) + 0.25 * r_leg_len
            eta_leg = 0.995 * r_leg_reach
            hip_l_off = rmats[root_idx] @ hip_l_hc_j
            hip_r_off = rmats[root_idx] @ hip_r_hc_j
            lf_gr = lf_tgt[2] <= (r_ankle_z + 0.06)
            rf_gr = rf_tgt[2] <= (r_ankle_z + 0.06)

            def clamp_hips(hc: jax.Array) -> jax.Array:
                h0 = hc.at[2].set(jnp.maximum(hc[2], z_min))
                h = jnp.where(
                    lf_gr,
                    _jax_proj_ball(h0 + hip_l_off, lf_tgt, eta_leg) - hip_l_off,
                    h0,
                )
                h = jnp.where(rf_gr, _jax_proj_ball(h + hip_r_off, rf_tgt, eta_leg) - hip_r_off, h)
                return h.at[2].set(jnp.maximum(h[2], z_min))

            r_root_raw = quat_wxyz_to_rmat(raw_root_q)
            root_ro = rmats[root_idx] @ root_off_j
            hc_k = anchor_h + (0.0 if mode == "full" else r_root_raw @ r2hc)
            hips_k = jnp.array([s_leg * hc_k[0], s_leg * hc_k[1], s_leg * (hc_k[2] - z_floor) + dz])
            # a known hip center's root target is held within the stance legs' reach as well (the scaled human legs
            # can be longer than the robot's); the hand and limb targets stay where the human put them
            t_known = (hips_k[None, :] + s_up * (pos_h - hc_k[None, :])).at[root_idx].set(clamp_hips(hips_k) + root_ro)
            if mode == "full":
                upper_tgt = t_known
                root_w_mul = 1.0
            elif mode == "five_point":
                chest_r = jnp.array(
                    [
                        s_leg * cp_h[0],
                        s_leg * cp_h[1],
                        s_leg * (cp_h[2] - z_floor) + dz + (s_up - s_leg) * jnp.linalg.norm(delta_spine),
                    ]
                )
                hips_5 = clamp_hips(
                    chest_r
                    - _jax_spine_arc(
                        r_root_raw @ rot_offsets_j[root_idx],
                        quat_wxyz_to_rmat(cq_h) @ r_chest_off_j,
                        r_root_zero_j,
                        r_chest_zero_j,
                        delta_spine,
                    )
                )
                t_5pt = (
                    jnp.where(
                        uf_mask_j[:, None],
                        jnp.where(is_lf_j[:, None], lf_tgt[None, :], rf_tgt[None, :]),
                        chest_r[None, :] + s_up * (pos_h - cp_h[None, :]),
                    )
                    .at[root_idx]
                    .set(hips_5 + root_ro)
                )
                upper_tgt = jnp.where(has_rp_in, t_known, t_5pt)
                root_w_mul = jnp.where(has_rp_in, 1.0, 0.85)
            else:
                # Four-point causal pelvis inference (no chest tracker, no root_pos): center over the feet
                # horizontally at standing hip height above the lower foot, yield vertically if the hands drop
                # below standing shoulder reach, and clamp to leg reach.
                f_mid_xy = 0.5 * (lf_tgt[:2] + rf_tgt[:2])
                z_st4 = jnp.minimum(lf_tgt[2], rf_tgt[2]) + r_hip_z_aa
                h_mid_z4 = 0.5 * (leg_targets[lh_idx, 2] + leg_targets[rh_idx, 2])
                hips_4 = clamp_hips(
                    jnp.array(
                        [
                            f_mid_xy[0],
                            f_mid_xy[1],
                            z_st4 - jnp.maximum((z_st4 + r_sh_z_hc) - h_mid_z4 - 0.98 * r_arm_mean, 0.0),
                        ]
                    )
                )
                hc_h4 = jnp.array([hips_4[0] / s_leg, hips_4[1] / s_leg, (hips_4[2] - dz) / s_leg + z_floor])
                t_4pt = (
                    jnp.where(
                        uf_mask_j[:, None],
                        jnp.where(is_lf_j[:, None], lf_tgt[None, :], rf_tgt[None, :]),
                        hips_4[None, :] + s_up * (pos_h - hc_h4[None, :]),
                    )
                    .at[root_idx]
                    .set(hips_4 + root_ro)
                )
                upper_tgt = jnp.where(has_rp_in, t_known, t_4pt)
                root_w_mul = jnp.where(has_rp_in, 1.0, 0.75)

            targets = jnp.where(leg_mask_j[:, None], leg_targets, upper_tgt)
            w_pos = base_pos_w_j.at[root_idx].multiply(root_w_mul)
            if root_z_scale != 1.0:
                # per-axis weights: the pelvis height held root_z_scale times stiffer than its horizontal position
                w_pos = jnp.repeat(w_pos[:, None], 3, axis=1).at[root_idx, 2].multiply(root_z_scale)
            if cfg.workspace_clamp:
                p_torso = targets[root_idx] + rmats[root_idx] @ r2chest_j
                targets = (
                    targets.at[lh_idx]
                    .set(_jax_proj_ball(targets[lh_idx], p_torso + rmats[chest_idx] @ ch2sh_l_j, r_max_l))
                    .at[rh_idx]
                    .set(_jax_proj_ball(targets[rh_idx], p_torso + rmats[chest_idx] @ ch2sh_r_j, r_max_r))
                )

            q_cur = sl(sv, "q")
            ws_x = sl(sv, "ws_x")
            ws_z = sl(sv, "ws_z")
            v_prev = sl(sv, "v_prev")
            was_solved = sl(sv, "solved")[0] > 0.5

            def init_converge(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                q0 = (
                    jnp.asarray(q_default).at[:3].set(targets[root_idx]).at[3:7].set(rmat_to_quat_wxyz(rmats[root_idx]))
                )
                dt0 = 1.0 / init_gain
                znv = jnp.zeros(nv)
                zact = jnp.zeros(n_act)
                i1 = jnp.int32(1)
                return jax.lax.fori_loop(
                    0,
                    22,
                    lambda _i, c_i: lean_substep(
                        c_i[0],
                        c_i[1],
                        c_i[2],
                        targets,
                        rmats,
                        w_pos,
                        init_gain,
                        znv,
                        znv,
                        zact,
                        zact,
                        dt0,
                        zact,
                        jnp.int32(0),
                        i1,
                        contact_w,
                        False,
                    )[:3],
                    (q0, jnp.zeros(nv), jnp.zeros(n_ineq)),
                )

            q_cur, ws_x, ws_z = jax.lax.cond(~was_solved, init_converge, lambda _: (q_cur, ws_x, ws_z), None)
            cur_ee_t = targets[ee_pos_idx_j]
            cur_rq = rmat_to_quat_wxyz(rmats[root_idx])
            p_jmp = jnp.where(
                was_solved, jnp.max(jnp.linalg.norm(cur_ee_t - sl(sv, "prev_ee_tgt", (4, 3)), axis=-1)), 0.0
            )
            r_jmp = jnp.where(
                was_solved, 2.0 * jnp.arccos(jnp.clip(jnp.abs(jnp.dot(cur_rq, sl(sv, "prev_rq"))), 0.0, 1.0)), 0.0
            )
            n_plan = jnp.where(
                (dt_in > 0.025)
                | (p_jmp > (0.040 if substeps_cfg >= 6 else 0.075))
                | (r_jmp > (0.060 if substeps_cfg >= 6 else 0.140)),
                jnp.int32(substeps_cfg),
                jnp.int32(base_subs),
            )
            gain_s = 0.95 / dt_in if gain_cap is None else jnp.minimum(0.95 / dt_in, float(gain_cap))
            acc_sc = jnp.asarray(acc_reg) * jnp.minimum(1.0, 1.0 / (30.0 * dt_in))
            v_lo_act = v_prev[nv_fb:] - accel_lim * dt_in
            v_hi_act = v_prev[nv_fb:] + accel_lim * dt_in

            if substeps_cfg == 1:
                q_cur, ws_x, ws_z, ok1, _ = lean_substep(
                    q_cur,
                    ws_x,
                    ws_z,
                    targets,
                    rmats,
                    w_pos,
                    gain_s,
                    acc_sc,
                    v_prev,
                    v_lo_act,
                    v_hi_act,
                    dt_in,
                    jnp.zeros(n_act),
                    jnp.int32(0),
                    jnp.int32(1),
                    contact_w,
                    True,
                )
                v_done = ws_x
                qp_ok = jnp.asarray(ok1, dtype=jnp.bool_)
            else:
                vd0 = jnp.zeros(nv)
                ok0 = jnp.bool_(True)
                n_cur = n_plan
                for s_i in range(base_subs):
                    q_cur, vs_i, ws_z, oks_i, n_cur = lean_substep(
                        q_cur,
                        ws_x,
                        ws_z,
                        targets,
                        rmats,
                        w_pos,
                        gain_s,
                        acc_sc,
                        v_prev - vd0,
                        v_lo_act - vd0[nv_fb:],
                        v_hi_act - vd0[nv_fb:],
                        dt_in,
                        vd0[nv_fb:],
                        jnp.int32(s_i),
                        n_cur,
                        contact_w,
                        True,
                    )
                    ws_x, vd0, ok0 = vs_i, vd0 + vs_i, ok0 & jnp.asarray(oks_i, dtype=jnp.bool_)

                def rem_b(idx_r: Any, c_r: Any) -> Any:
                    qc, wx, wz, vd, ok = c_r
                    qn, vs, wzn, oks, _ = lean_substep(
                        qc,
                        wx,
                        wz,
                        targets,
                        rmats,
                        w_pos,
                        gain_s,
                        acc_sc,
                        v_prev - vd,
                        v_lo_act - vd[nv_fb:],
                        v_hi_act - vd[nv_fb:],
                        dt_in,
                        vd[nv_fb:],
                        idx_r,
                        jnp.int32(substeps_cfg),
                        contact_w,
                        True,
                    )
                    return qn, vs, wzn, vd + vs, ok & jnp.asarray(oks, dtype=jnp.bool_)

                q_cur, ws_x, ws_z, v_done, qp_ok = jax.lax.cond(
                    n_cur > base_subs,
                    lambda st: jax.lax.fori_loop(base_subs, substeps_cfg, rem_b, st),
                    lambda s: s,
                    (q_cur, ws_x, ws_z, vd0, ok0),
                )

            tfs_tr = robot.joint_to_world_transforms(q_cur)[frame_joints_j] @ frame_offsets_j
            ee_p = tfs_tr[ee_pos_idx_j, :3, 3]
            ee_r = tfs_tr[ee_rot_idx_j, :3, :3]
            ee_q = quat_norm_xp(jax.vmap(rmat_to_quat_wxyz)(ee_r), jnp)
            ee_q = ee_q * jnp.where(ee_q[:, :1] < 0.0, -1.0, 1.0)
            ee_pe = jnp.linalg.norm(ee_p - cur_ee_t, axis=-1)
            rel_q = jax.vmap(rmat_to_quat_wxyz)(jnp.einsum("kab,kac->kbc", ee_r, rmats[ee_rot_idx_j]))
            ee_re = jnp.where(
                ee_has_rot_j,
                jnp.degrees(2.0 * jnp.arctan2(jnp.linalg.norm(rel_q[:, 1:], axis=-1), jnp.abs(rel_q[:, 0]))),
                0.0,
            )
            conv_ok = qp_ok & jnp.all(ee_pe <= float(cfg.ee_pos_tol_m)) & jnp.all(ee_re <= float(cfg.ee_rot_tol_deg))
            sv = put(
                sv,
                q=q_cur,
                ws_x=ws_x,
                ws_z=ws_z,
                v_prev=v_done,
                solved=jnp.array([1.0]),
                prev_ee_tgt=cur_ee_t,
                prev_rq=cur_rq,
            )
            return sv, jnp.concatenate(
                [
                    q_cur,
                    v_done[nv_fb:],
                    ee_p.reshape(-1),
                    ee_q.reshape(-1),
                    ee_pe,
                    ee_re,
                    jnp.array([jnp.where(conv_ok, 1.0, 0.0)]),
                ]
            )

        self._step_body = step_body
        self._compiled_step = jax.jit(step_body, donate_argnums=(0,))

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
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame, *, floor_z: float | None = None
    ) -> CalibrationData:
        """One-shot calibration from a standing frame.

        A full-body frame gives the subject's chain lengths and hip center directly. A five-point frame uses the
        chest height above the ankles; a four-point frame (hands + feet, no chest tracker) uses ``root_pos``
        height when provided, or estimates standing root height from hand height and span."""
        base = self.config.base_config
        hm = self.config.human_model
        r_sum = self._robot_leg_length + self._robot_upper_length
        hip_c, ch_c, hc_r, ch_r = _RATIOS.get(hm, _RATIOS["smplx"])
        self._rest_arm_dirs.clear()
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
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame, step_dt: float, buf: np.ndarray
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
                fr4 = FourPointFrame(
                    *self._sparse_poses(
                        frame, FOUR_POINT_JOINTS.get(self.config.human_model, FOUR_POINT_JOINTS["smplx"])
                    ),
                    timestamp=frame.timestamp,
                )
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
                    "LocomotionTeleopRetargeter in mode='four_point' requires FullBodyFrame, FivePointFrame, "
                    "or FourPointFrame"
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

    def _resolve_dt(self, frame: FullBodyFrame | FivePointFrame | FourPointFrame, dt: float | None) -> float:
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
        self, frame: FullBodyFrame | FivePointFrame | FourPointFrame, dt: float | None = None
    ) -> LocomotionStepResult:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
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
            {r: float(ee_re[i]) for i, r in enumerate(_EE_ROLES)},
            latency_ms,
            bool(out_np[base_o + 36] > 0.5),
            self._step_index - 1,
        )

    def retarget_stream(
        self, frames: Sequence[FullBodyFrame | FivePointFrame | FourPointFrame], dt: float | None = None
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
