"""Streaming humanoid whole-body, five-point, and four-point teleoperation retargeting."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from extreme_motion_retargeting.robots.humanoid import HumanoidModel, load_humanoid, resolve_sphere_source
from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64
from extreme_motion_retargeting.tasks.locomotion.engine import chain_length, farthest_points
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
from extreme_motion_retargeting.tasks.teleop.config import LocomotionTeleopConfig, classify_frame_role
from extreme_motion_retargeting.tasks.teleop.filters import (
    CausalCVKalmanFilter,
    CausalPoseFilter,
    CausalPositionGate,
    CausalSE3KalmanFilter,
    CausalSO3ESKF,
    CausalSO3Filter,
    OneEuroFilter,
    quat_slerp_step,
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

import jax
import jax.numpy as jnp
from frax.ik import DiffIKSolver, FloorConstraint, JointLimits, SelfCollisionConstraint
from frax.ik.constraints import InequalityConstraint
from frax.ik.solver import SolverState
from frax.ik.tasks import Task, offset_transforms_and_jacobians
from frax.utils.rotation_utils import orientation_error_quat, quat_wxyz_to_rmat, rmat_to_quat_wxyz

from extreme_motion_retargeting.tasks.locomotion.constraints import (
    AccelSmoothSolver,
    CapsuleSelfCollision,
    LinkPairSelfCollision,
    LinkPointFloorConstraint,
    NoSlipTask,
    PointFloorConstraint,
)

if TYPE_CHECKING:
    from extreme_motion_retargeting.human.body import HumanMotion

_EE_ROLES: tuple[str, str, str, str] = ("left_hand", "right_hand", "left_foot", "right_foot")
_EE_DAMPING_TOKENS: tuple[str, ...] = ("wrist", "ankle", "hand", "foot", "toe")
_LIMB_DAMPING_TOKENS: tuple[str, ...] = ("shoulder", "elbow", "arm", "hip", "knee")
_HIP_CENTER_PER_CHEST_HEIGHT: dict[str, float] = {"smplx": 0.670, "soma": 0.754}
_LIMB_CHAINS_PER_CHEST_HEIGHT: dict[str, float] = {"smplx": 1.588, "soma": 1.724}
_HIP_CENTER_PER_ROOT_HEIGHT: dict[str, float] = {"smplx": 0.891, "soma": 0.901}
_LIMB_CHAINS_PER_ROOT_HEIGHT: dict[str, float] = {"smplx": 2.113, "soma": 2.082}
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
_STANDARD_HUMAN_CHAINS: dict[str, tuple[tuple[str, str], ...]] = {
    "leg": (("hip", "knee"), ("knee", "ankle")),
    "arm": (("hip_center", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist")),
}
_HUMAN_JOINT_KIND: dict[str, str] = {
    **{f"{s}_{k}": k for s in ("left", "right") for k in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")},
    **{f"{s}{n}": k for s in ("Left", "Right") for n, k in
       (("Leg", "hip"), ("Shin", "knee"), ("Foot", "ankle"), ("Arm", "shoulder"), ("ForeArm", "elbow"),
        ("Hand", "wrist"))},
}


def _human_chain_group_lengths(
    chains: Sequence[Sequence[str | Sequence[str]]],
    human_model: str,
) -> tuple[float, float] | None:
    """Mean length of ``chains`` as ``(leg, arm)`` multiples of the standard human leg and upper-body chains, or
    None when a segment is not in :data:`_HUMAN_SEGMENT_SHARES`. A standard chain counts exactly 1 of its group."""
    shares = _HUMAN_SEGMENT_SHARES.get(human_model, _HUMAN_SEGMENT_SHARES["smplx"])
    totals: list[tuple[float, float]] = []
    for chain in chains:
        kinds = [
            "hip_center" if not isinstance(p, str) else _HUMAN_JOINT_KIND.get(p, p)
            for p in chain
        ]
        segs = tuple(zip(kinds[:-1], kinds[1:], strict=True))
        if any(s not in shares for s in segs):
            return None
        group_len = {"leg": 0.0, "arm": 0.0}
        for group, standard in _STANDARD_HUMAN_CHAINS.items():
            if tuple(s for s in segs if shares[s][0] == group) == standard:
                group_len[group] = 1.0
            else:
                group_len[group] = sum(shares[s][1] for s in segs if shares[s][0] == group)
        totals.append((group_len["leg"], group_len["arm"]))
    return float(np.mean([t[0] for t in totals])), float(np.mean([t[1] for t in totals]))


class _StreamingKernelState(NamedTuple):
    q: jax.Array
    qp_warm_start: tuple[jax.Array, jax.Array, jax.Array]
    v_prev: jax.Array


def _knee_flex_sign(joint_name: str, lower: float, upper: float) -> float:
    """+1 / -1: the flexion direction of a knee joint (the side of zero its range extends to), 0: not a knee."""
    if "knee" not in joint_name.lower():
        return 0.0
    if upper > 0.2 and upper >= -lower:
        return 1.0
    return -1.0 if lower < -0.2 else 0.0


def _unit_vec(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def _ortho_frame(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    a_u = _unit_vec(a)
    n_u = _unit_vec(n - np.sum(n * a_u, axis=-1, keepdims=True) * a_u)
    return np.stack([a_u, n_u, np.cross(a_u, n_u)], axis=-1)


def _quat_to_rmat_np(q: np.ndarray) -> np.ndarray:
    qn = normalize_quat_wxyz(q)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        [
            np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1),
            np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1),
            np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1),
        ],
        axis=-2,
    )


def _rmat_to_quat_np(r: np.ndarray) -> np.ndarray:
    m00, m01, m02 = r[0, 0], r[0, 1], r[0, 2]
    m10, m11, m12 = r[1, 0], r[1, 1], r[1, 2]
    m20, m21, m22 = r[2, 0], r[2, 1], r[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], dtype=np.float64)
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s], dtype=np.float64)
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s], dtype=np.float64)
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s], dtype=np.float64)
    return normalize_quat_wxyz(q, canonical=True)


def _single_frame_bone_arm_rotations(
    rs: np.ndarray,
    re: np.ndarray,
    ps: np.ndarray,
    pe: np.ndarray,
    pw: np.ndarray,
    *,
    forward: Sequence[float] = (0.0, 0.0, 1.0),
    blend_deg: float = 20.0,
    reference: Sequence[float] | None = None,
    rest_upper_dir: np.ndarray | None = None,
    rest_fore_dir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    fwd = np.asarray(forward, dtype=np.float64)
    d0 = _unit_vec(rest_upper_dir) if rest_upper_dir is not None else _unit_vec(rs.T @ (pe - ps))
    n0 = _unit_vec(np.cross(d0, fwd))
    u = rs @ d0
    if reference is None:
        rest = _ortho_frame(d0, n0)
        v = re @ d0
    else:
        ref = _unit_vec(np.asarray(reference, dtype=np.float64))
        rest = _ortho_frame(ref, np.cross(ref, fwd))
        d0f = _unit_vec(rest_fore_dir) if rest_fore_dir is not None else _unit_vec(re.T @ (pw - pe))
        v = re @ d0f
    own = rs @ n0
    plane = np.cross(u, v)
    plane_norm = float(np.linalg.norm(plane))
    plane_u = _unit_vec(plane)
    c = float(np.sum(plane_u * own))
    trust = float(np.clip(abs(c) / 0.5, 0.0, 1.0))
    sign_c = 1.0 if c >= 0.0 else -1.0
    plane_adj = plane_norm * (trust * sign_c * plane_u + (1.0 - trust) * own)
    adj_norm = float(np.linalg.norm(plane_adj))
    k = math.sin(math.radians(blend_deg))
    w = k * (max(0.0, min(1.0, 1.0 - adj_norm / max(k, 1e-12))) ** 2)
    hinge = plane_adj + w * own
    r_upper = _ortho_frame(u, hinge) @ rest.T
    r_fore = _ortho_frame(v, hinge) @ rest.T
    return r_upper, r_fore


def _numpy_segment_closest_points(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    s = np.where(e > eps, s, np.clip(-c / np.where(a > eps, a, 1.0), 0.0, 1.0))
    s = np.where(a > eps, s, 0.0)
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)
    tc = np.clip(t, 0.0, 1.0)
    s = np.where((t != tc) & (a > eps), np.clip((tc * b - c) / np.where(a > eps, a, 1.0), 0.0, 1.0), s)
    return a0 + s[..., None] * d1, b0 + tc[..., None] * d2


def _numpy_capsule_zero_distances(
    zero_tfs: np.ndarray,
    joint_idx: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    radius: np.ndarray,
    pairs: np.ndarray,
) -> np.ndarray:
    tfs = zero_tfs[joint_idx]
    rot, pos = tfs[:, :3, :3], tfs[:, :3, 3]
    w0 = pos + np.einsum("cab,cb->ca", rot, p0)
    w1 = pos + np.einsum("cab,cb->ca", rot, p1)
    ia, ib = pairs[:, 0], pairs[:, 1]
    pa, pb = _numpy_segment_closest_points(w0[ia], w1[ia], w0[ib], w1[ib])
    dist = np.sqrt(np.maximum(np.sum((pb - pa) ** 2, axis=-1), 1e-18))
    return dist - radius[ia] - radius[ib]


def _jax_spine_arc_displacement(
    r_root_world: jax.Array,
    r_chest_world: jax.Array,
    r_root_zero: jax.Array,
    r_chest_zero: jax.Array,
    delta_spine: jax.Array,
) -> jax.Array:
    dr_root = r_root_world @ r_root_zero.T
    dr_chest = r_chest_world @ r_chest_zero.T
    rel_rmat = dr_root.T @ dr_chest
    q_rel = rmat_to_quat_wxyz(rel_rmat)
    sign = jnp.where(q_rel[0] < 0.0, -1.0, 1.0)
    q_pos = q_rel * sign
    sin_half = jnp.linalg.norm(q_pos[1:])
    cos_half = jnp.clip(q_pos[0], 0.0, 1.0)
    theta = 2.0 * jnp.arctan2(sin_half, cos_half)
    half_angle = 0.5 * theta
    sinc = jnp.where(half_angle < 1e-4, 1.0 - (half_angle * half_angle) / 6.0, jnp.sin(half_angle) / half_angle)
    q_quarter_unnorm = jnp.concatenate([jnp.array([1.0 + cos_half], dtype=q_pos.dtype), q_pos[1:]])
    q_quarter = q_quarter_unnorm / jnp.maximum(jnp.linalg.norm(q_quarter_unnorm), 1e-12)
    r_mid = dr_root @ quat_wxyz_to_rmat(q_quarter)
    return sinc * (r_mid @ delta_spine)


def _jax_project_ball(point: jax.Array, center: jax.Array, radius: jax.Array) -> jax.Array:
    delta = point - center
    dist = jnp.linalg.norm(delta)
    scale = jnp.minimum(1.0, radius / jnp.maximum(dist, 1e-12))
    return center + scale * delta


class _RotationGate:
    """Causal gate against tracker orientation flips: a rotation more than ``max_step_rad`` away from the last
    accepted one is replaced by it for at most ``hold_s`` seconds, after which the measurement is the new truth."""

    def __init__(self, max_step_rad: float, hold_s: float) -> None:
        self.max_step_rad = max_step_rad
        self.hold_s = hold_s
        self.reset()

    def reset(self) -> None:
        self._quat: np.ndarray | None = None
        self._held = np.zeros(0)

    def step(self, quat: np.ndarray, dt: float) -> np.ndarray:
        if self._quat is None:
            self._quat = np.array(quat, dtype=np.float64)
            self._held = np.zeros(len(quat))
            return self._quat.copy()
        angle = 2.0 * np.arccos(np.clip(np.abs(np.sum(quat * self._quat, axis=-1)), 0.0, 1.0))
        held = self._held + dt
        reject = (angle > self.max_step_rad) & (held <= self.hold_s)
        self._quat = np.where(reject[:, None], self._quat, quat)
        self._held = np.where(reject, held, 0.0)
        return self._quat.copy()


@jax.tree_util.register_static
class _CappedGainConstraint(InequalityConstraint):
    """Barrier constraint with its gain capped at ``1 / ref["dt"]``, so one integration step of ``dt`` cannot
    overshoot the barrier at any frame interval."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.robot = inner.robot
        self.num_rows = inner.num_rows
        self.penalty = inner.penalty
        self.gain = float(inner.gain)

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        g, h = self.inner.rows(q, ref)
        return g, h * jnp.minimum(1.0, 1.0 / (self.gain * ref["dt"]))


@jax.tree_util.register_static
class _StepJointLimits(JointLimits):
    """:class:`JointLimits` whose position-barrier gain is capped at ``1 / ref["dt"]``; the velocity bounds are
    untouched."""

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        gain = jnp.minimum(self.gain, 1.0 / ref["dt"])
        pos = q[self.robot.nq_floating :]
        up, lo = self.upper_idxs, self.lower_idxs
        upper = jnp.minimum(self.v_max[up], gain * (self.q_max[up] - pos[up]))
        lower = jnp.maximum(self.v_min[lo], gain * (self.q_min[lo] - pos[lo]))
        return self.G, jnp.concatenate([upper, -lower])


@jax.tree_util.register_static
class _JointAccelLimit(InequalityConstraint):
    """Soft band ``ref["v_lo"] <= v <= ref["v_hi"]`` on the actuated joints. Substep ``k`` gets the band of the
    previous frame's velocity ``+- a_max * dt`` minus the velocity of substeps ``0..k-1``, so the frame velocity
    (the sum of the substep velocities) changes by at most ``a_max * dt``. The rows are scaled by ``1 / (30 dt)``:
    the tracking pull grows with the ``0.95 / dt`` task gain, and so does the band's relaxation penalty, which
    stays below the joint-limit and collision penalties up to 300 Hz."""

    def __init__(self, robot: Any, penalty: float) -> None:
        n = robot.nv - robot.nv_floating
        eye = np.hstack([np.zeros((n, robot.nv_floating)), np.eye(n)])
        self.robot = robot
        self.nv_floating = robot.nv_floating
        self.G = np.vstack([eye, -eye])
        self.num_rows = 2 * n
        self.penalty = penalty

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        scale = 1.0 / (30.0 * ref["dt"])
        h = jnp.concatenate([ref["v_hi"][self.nv_floating :], -ref["v_lo"][self.nv_floating :]])
        return scale * self.G, scale * h


@jax.tree_util.register_static
class OffsetFrameTask(Task):
    """Frame tracking task with rigid link-local offsets; gain and per-frame weights come from each step's ref."""

    def __init__(self, robot: Any, joints: np.ndarray | Sequence[int], offsets: np.ndarray) -> None:
        self.robot = robot
        self.joints = np.asarray(joints, dtype=np.int64)
        n = len(self.joints)
        self.offsets = np.broadcast_to(np.asarray(offsets, dtype=np.float64), (n, 4, 4)).copy()
        self.num_rows = 6 * n

    def linearize(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(tfs)
        tfs_f, jv_f, jw_f = offset_transforms_and_jacobians(
            tfs[self.joints],
            jv[self.joints],
            jw[self.joints],
            self.offsets,
        )
        gain = ref["gain"]
        pos_err = tfs_f[:, :3, 3] - ref["frame_pos"]
        rot_err = jax.vmap(orientation_error_quat)(tfs_f[:, :3, :3], ref["frame_rmat"])
        v_des = jnp.concatenate([-gain * pos_err, -gain * rot_err], axis=1).reshape(-1)
        jac = jnp.concatenate([jv_f, jw_f], axis=1).reshape(self.num_rows, -1)
        w_pos = ref["weight_pos"]
        wp = w_pos if w_pos.ndim == 2 else jnp.repeat(w_pos[:, None], 3, axis=1)
        wr = jnp.repeat(ref["weight_rot"][:, None], 3, axis=1)
        weights = jnp.concatenate([wp, wr], axis=1).reshape(-1)
        return jac, v_des, weights


@jax.tree_util.register_static
class NullspacePostureTask(Task):
    """Joint posture regularization toward ``q_nominal``. With ``nullspace``, each arm block's posture error is
    projected into the damped nullspace of that arm's own hand rows, so posture exerts no first-order pull on the
    hands; actuated columns in no block get plain posture rows."""

    def __init__(
        self,
        robot: Any,
        ee_joints: np.ndarray | Sequence[int],
        ee_offsets: np.ndarray,
        *,
        weight: float = 2.0,
        gain: float = 20.0,
        q_nominal: np.ndarray | None = None,
        nullspace: bool = True,
        mu: float = 1e-4,
        arm_blocks: Sequence[tuple[np.ndarray, np.ndarray]] = (),
        decoupled_act_cols: np.ndarray | None = None,
        decoupled_weights: np.ndarray | None = None,
    ) -> None:
        self.robot = robot
        self.ee_joints = np.asarray(ee_joints, dtype=np.int64)
        n_ee = len(self.ee_joints)
        self.ee_offsets = np.broadcast_to(np.asarray(ee_offsets, dtype=np.float64), (n_ee, 4, 4)).copy()
        self.weight = float(weight)
        self.gain = float(gain)
        self.n_act = int(robot.nv - robot.nv_floating)
        self.q_nominal = (
            np.zeros(self.n_act, dtype=np.float64)
            if q_nominal is None
            else np.asarray(q_nominal, dtype=np.float64).copy()
        )
        if self.q_nominal.shape != (self.n_act,):
            raise ValueError(f"q_nominal must have shape ({self.n_act},), got {self.q_nominal.shape}")
        self.mu = float(mu)
        self.arm_blocks = tuple(
            (np.asarray(r_idx, dtype=np.int64), np.asarray(c_idx, dtype=np.int64))
            for r_idx, c_idx in arm_blocks
            if len(r_idx) > 0 and len(c_idx) > 0
        )
        self.nullspace = bool(nullspace) and len(self.arm_blocks) > 0
        self.decoupled_act_cols = (
            np.zeros(0, dtype=np.int64)
            if decoupled_act_cols is None
            else np.asarray(decoupled_act_cols, dtype=np.int64)
        )
        if self.nullspace:
            self.num_rows = sum(len(c_idx) for _, c_idx in self.arm_blocks) + len(self.decoupled_act_cols)
            arm_rows = sum(len(c_idx) for _, c_idx in self.arm_blocks)
            dec_w = (
                np.full(len(self.decoupled_act_cols), self.weight, dtype=np.float64)
                if decoupled_weights is None
                else np.asarray(decoupled_weights, dtype=np.float64).copy()
            )
            self.row_weights = np.concatenate([np.full(arm_rows, self.weight, dtype=np.float64), dec_w])
        else:
            self.num_rows = self.n_act
            self.row_weights = np.full(self.num_rows, self.weight, dtype=np.float64)

    def linearize(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        err = q[self.robot.nq_floating :] - jnp.asarray(self.q_nominal, dtype=q.dtype)
        nv = self.robot.nv
        nv_fb = self.robot.nv_floating
        weights = jnp.asarray(self.row_weights, dtype=q.dtype)

        if not self.nullspace:
            zeros_fb = jnp.zeros((self.n_act, nv_fb), dtype=q.dtype)
            jac = jnp.concatenate([zeros_fb, jnp.eye(self.n_act, dtype=q.dtype)], axis=1)
            return jac, -self.gain * err, weights

        tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(tfs)
        _, jv_ee, jw_ee = offset_transforms_and_jacobians(
            tfs[self.ee_joints],
            jv[self.ee_joints],
            jw[self.ee_joints],
            self.ee_offsets,
        )
        j_all = jnp.concatenate([jv_ee, jw_ee], axis=1).reshape(-1, nv)

        rows_j: list[jax.Array] = []
        rows_v: list[jax.Array] = []
        for row_idx, act_cols in self.arm_blocks:
            d_arm = len(act_cols)
            j_arm = j_all[np.ix_(row_idx, nv_fb + act_cols)]
            gram = j_arm @ j_arm.T + self.mu * jnp.eye(len(row_idx), dtype=q.dtype)
            proj = jnp.eye(d_arm, dtype=q.dtype) - j_arm.T @ jnp.linalg.solve(gram, j_arm)
            rows_j.append(jnp.zeros((d_arm, nv), dtype=q.dtype).at[:, nv_fb + act_cols].set(proj))
            rows_v.append(-self.gain * (proj @ err[act_cols]))
        d_dec = len(self.decoupled_act_cols)
        if d_dec > 0:
            rows_j.append(
                jnp.zeros((d_dec, nv), dtype=q.dtype).at[jnp.arange(d_dec), nv_fb + self.decoupled_act_cols].set(1.0)
            )
            rows_v.append(-self.gain * err[self.decoupled_act_cols])
        return jnp.concatenate(rows_j, axis=0), jnp.concatenate(rows_v, axis=0), weights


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

        if config is None:
            self.config = LocomotionTeleopConfig.from_robot(
                robot,
                mode=mode,
                human_model=human_model,
                **overrides,
            )
        else:
            self.config = config.replace(**overrides) if overrides else config

        base = self.config.base_config
        extra_pairs = base.self_collision.extra_pairs if self.config.self_collision else ()
        spheres = "none" if (not self.config.floor_constraint and not self.config.self_collision) else None
        self._model: HumanoidModel = load_humanoid(
            self.config.robot_config,
            spheres=spheres,
            extra_pairs=extra_pairs,
        )
        self._robot = self._model.robot
        self._zero_tfs = np.asarray(self._model.zero_pose_transforms(), dtype=np.float64)

        self._setup_reference_geometry()
        self._default_root_to_hc = -self._rot_offsets[self._root_idx] @ self._root_offset
        self.calibration = (
            CalibrationData(
                leg_scale=1.0,
                upper_scale=1.0,
                floor_dz=0.0,
                spine_offset_robot=self._spine_offset_robot.copy(),
            )
            if calibration is None
            else calibration
        )

        self._rest_arm_dirs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._build_filters()
        self._build_solver()
        self._compile_s = 0.0
        self._is_compiled = False
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self.reset()

    def _setup_reference_geometry(self) -> None:
        cfg = self.config
        base = cfg.base_config
        rcfg = cfg.robot_config
        m = self._model
        tfs0 = self._zero_tfs

        self._frame_joints = np.array([m.link_joint_index(f.robot) for f in cfg.frames], dtype=np.int64)
        self._frame_offsets = np.stack([f.local_transform() for f in cfg.frames], axis=0)
        self._rot_offsets = np.stack([f.rot_offset_matrix() for f in cfg.frames], axis=0)
        self._base_pos_weights = np.array([f.pos_weight for f in cfg.frames], dtype=np.float64)
        self._base_rot_weights = np.array([f.rot_weight for f in cfg.frames], dtype=np.float64)
        self._root_idx = cfg.root_frame_index
        self._leg_mask = np.array([f.position == "leg" for f in cfg.frames], dtype=bool)
        self._upper_foot_mask = np.array(
            [f.position == "upper" and f.role in ("left_foot", "right_foot") for f in cfg.frames],
            dtype=bool,
        )
        self._is_left_foot_mask = np.array([f.role == "left_foot" for f in cfg.frames], dtype=bool)

        root_tf = tfs0[m.link_joint_index(rcfg.root_link)]
        self._root_pos_zero = root_tf[:3, 3].copy()
        self._root_rot_zero = root_tf[:3, :3].copy()
        hip_center_zero = m.link_position(base.scaling.robot_hip_center, tfs0)
        self._hip_center_z_zero = float(hip_center_zero[2])
        self._root_offset = root_tf[:3, :3].T @ (root_tf[:3, 3] - hip_center_zero)

        l_hip_zero = m.link_position(base.scaling.leg.robot[0][0], tfs0)
        r_hip_zero = m.link_position(base.scaling.leg.robot[1][0], tfs0)
        self._hip_l_from_hc_zero = self._root_rot_zero.T @ (l_hip_zero - hip_center_zero)
        self._hip_r_from_hc_zero = self._root_rot_zero.T @ (r_hip_zero - hip_center_zero)

        self._robot_leg_length = float(
            np.mean([chain_length([m.link_position(p, tfs0) for p in c]) for c in base.scaling.leg.robot])
        )
        self._robot_upper_length = float(
            np.mean([chain_length([m.link_position(p, tfs0) for p in c]) for c in base.scaling.upper.robot])
        )
        # straight-leg hip -> ankle distance (the knees are straight at the zero pose): the reach the hip target is
        # held within, so a stance knee keeps a few degrees of bend instead of locking at its straight limit
        self._robot_leg_reach = float(
            np.mean([np.linalg.norm(m.link_position(c[0], tfs0) - m.link_position(c[-1], tfs0)) for c in base.scaling.leg.robot])
        )
        self._robot_ankle_z = float(rcfg.ankle_height)

        chest_frames = cfg.frames_by_role("chest")
        if chest_frames:
            chest_spec = chest_frames[0]
            self._chest_frame_idx = next(i for i, f in enumerate(cfg.frames) if f.role == "chest")
            chest_tf = tfs0[m.link_joint_index(chest_spec.robot)]
            chest_pos_zero = chest_tf[:3, 3]
            self._chest_rot_zero = chest_tf[:3, :3].copy()
            self._chest_rot_offset = chest_spec.rot_offset_matrix()
            self._spine_offset_robot = (chest_pos_zero - hip_center_zero).astype(np.float64)
            self._root_to_chest_local = self._root_rot_zero.T @ (chest_pos_zero - self._root_pos_zero)
        else:
            self._chest_frame_idx = self._root_idx
            chest_pos_zero = self._root_pos_zero.copy()
            self._chest_rot_zero = self._root_rot_zero.copy()
            self._chest_rot_offset = self._rot_offsets[self._root_idx].copy()
            self._spine_offset_robot = np.array([0.0, 0.0, 0.22], dtype=np.float64)
            self._root_to_chest_local = np.zeros(3, dtype=np.float64)

        arm_lengths: list[float] = []
        sh_positions_zero: list[np.ndarray] = []
        for side in (0, 1):
            arm_pts = self._arm_points_zero(side)
            sh_positions_zero.append(arm_pts[0])
            arm_lengths.append(chain_length(arm_pts))

        self._chest_to_sh_l_local = self._chest_rot_zero.T @ (sh_positions_zero[0] - chest_pos_zero)
        self._chest_to_sh_r_local = self._chest_rot_zero.T @ (sh_positions_zero[1] - chest_pos_zero)
        self._shoulder_z_above_hc = float(0.5 * (sh_positions_zero[0][2] + sh_positions_zero[1][2]) - hip_center_zero[2])
        self._arm_max_reach_l = 0.985 * float(arm_lengths[0])
        self._arm_max_reach_r = 0.985 * float(arm_lengths[1])

        ee_pos_idx: list[int] = []
        ee_rot_idx: list[int] = []
        ee_has_rot: list[bool] = []
        for role in _EE_ROLES:
            role_indices = [i for i, f in enumerate(cfg.frames) if f.role == role]
            pos_candidates = [i for i in role_indices if cfg.frames[i].pos_weight > 0.0]
            rot_candidates = [i for i in role_indices if cfg.frames[i].rot_weight > 0.0]
            p_i = pos_candidates[0] if pos_candidates else role_indices[0]
            ee_pos_idx.append(p_i)
            if rot_candidates:
                ee_rot_idx.append(rot_candidates[0])
                ee_has_rot.append(True)
            else:
                ee_rot_idx.append(p_i)
                ee_has_rot.append(False)

        self._ee_pos_frame_idx = np.array(ee_pos_idx, dtype=np.int64)
        self._ee_rot_frame_idx = np.array(ee_rot_idx, dtype=np.int64)
        self._ee_has_rot = np.array(ee_has_rot, dtype=bool)
        self._left_foot_pos_idx = int(self._ee_pos_frame_idx[2])
        self._right_foot_pos_idx = int(self._ee_pos_frame_idx[3])
        self._left_foot_rot_idx = int(self._ee_rot_frame_idx[2])
        self._right_foot_rot_idx = int(self._ee_rot_frame_idx[3])

        lf_zero = tfs0[self._frame_joints[self._left_foot_pos_idx], :3, 3]
        rf_zero = tfs0[self._frame_joints[self._right_foot_pos_idx], :3, 3]
        fwd_zero = np.cross(lf_zero - rf_zero, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        fwd_xy_norm = float(np.linalg.norm(fwd_zero[:2]))
        if fwd_xy_norm > 1e-6:
            self._fwd_zero_xy = (fwd_zero[:2] / fwd_xy_norm).astype(np.float64)
        else:
            self._fwd_zero_xy = np.array([1.0, 0.0], dtype=np.float64)
        self._fwd_zero_3d = np.array([self._fwd_zero_xy[0], self._fwd_zero_xy[1], 0.0], dtype=np.float64)
        self._yaw_zero = float(math.atan2(self._fwd_zero_xy[1], self._fwd_zero_xy[0]))
        self._root_zero_human_base = self._root_rot_zero @ self._rot_offsets[self._root_idx].T

    def _hand_frame_zero(self, hand_role: str) -> tuple[int, np.ndarray]:
        """The frax joint and zero-pose position of the tracked point of one hand (its first position frame, else
        the robot config's end effector)."""
        m, tfs0, cfg = self._model, self._zero_tfs, self.config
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
        m, tfs0 = self._model, self._zero_tfs
        hand_role, other_role = ("left_hand", "right_hand") if side == 0 else ("right_hand", "left_hand")
        j_hand, hand_pt = self._hand_frame_zero(hand_role)
        kp = self.config.robot_config.evaluation.get("keypoints") or {}
        prefix = "l" if side == 0 else "r"
        names = [f"{prefix}_{k}" for k in ("shoulder", "elbow", "wrist")]
        if all(n in kp for n in names):
            pts = [self._keypoint_zero(kp[n]) for n in names]
        else:
            vm = np.asarray(self._robot.velocity_mask, dtype=bool)
            chain = self.config.base_config.scaling.upper.robot[side]
            links = [p for p in chain[1:] if isinstance(p, str)]
            # a link is on the hand's chain when every velocity coordinate that moves it also moves the hand
            on_chain = all(np.all(vm[j_hand] >= vm[m.link_joint_index(p)]) for p in links)
            if links and len(links) == len(chain) - 1 and on_chain:
                pts = [m.link_position(p, tfs0) for p in links]
            else:
                j_other, _ = self._hand_frame_zero(other_role)
                arm_cols = vm[j_hand] & ~vm[j_other]
                joints = [j for j in range(len(tfs0)) if np.all(vm[j_hand] >= vm[j]) and np.any(vm[j] & arm_cols)]
                joints.sort(key=lambda j: int(np.sum(vm[j] & arm_cols)))
                pts = [tfs0[j, :3, 3] for j in joints] or [tfs0[j_hand, :3, 3]]
        if float(np.linalg.norm(hand_pt - pts[-1])) > 1e-6:
            pts.append(hand_pt)
        return [np.asarray(p, dtype=np.float64) for p in pts]

    def _keypoint_zero(self, spec: str | Mapping[str, Any]) -> np.ndarray:
        """Zero-pose position of an evaluation keypoint: a link name, or ``{"body": link, "offset": [x, y, z]}``."""
        if isinstance(spec, str):
            return self._model.link_position(spec, self._zero_tfs)
        tf = self._zero_tfs[self._model.link_joint_index(spec["body"])]
        return tf[:3, :3] @ np.asarray(spec.get("offset", (0.0, 0.0, 0.0)), dtype=np.float64) + tf[:3, 3]

    def _build_filters(self) -> None:
        cfg = self.config
        kf = cfg.input_kalman
        self._pose_filter: CausalPoseFilter
        self._root_rot_filter: CausalSO3Filter | CausalSO3ESKF
        self._root_pos_filter: OneEuroFilter | CausalCVKalmanFilter
        if kf is None:
            self._pose_filter = CausalPoseFilter(
                pos_min_cutoff_hz=cfg.input_pos_min_cutoff_hz,
                pos_beta=cfg.input_pos_beta,
                rot_min_cutoff_hz=cfg.input_rot_min_cutoff_hz,
                rot_beta=cfg.input_rot_beta,
                d_cutoff_hz=cfg.input_d_cutoff_hz,
                pos_isotropic=cfg.input_pos_isotropic,
                pos_deadzone=cfg.input_pos_deadzone_m,
                rot_deadzone_rad=cfg.input_rot_deadzone_rad,
            )
            self._root_rot_filter = CausalSO3Filter(
                cfg.input_rot_min_cutoff_hz,
                cfg.input_rot_beta,
                cfg.input_d_cutoff_hz,
                deadzone_rad=cfg.input_rot_deadzone_rad,
            )
            self._root_pos_filter = OneEuroFilter(
                cfg.input_pos_min_cutoff_hz,
                cfg.input_pos_beta,
                cfg.input_d_cutoff_hz,
                isotropic=cfg.input_pos_isotropic,
                deadzone=cfg.input_pos_deadzone_m,
            )
        else:
            self._pose_filter = CausalSE3KalmanFilter(
                kf,
                pos_deadzone=cfg.input_pos_deadzone_m,
                rot_deadzone_rad=cfg.input_rot_deadzone_rad,
            )
            self._root_rot_filter = CausalSO3ESKF(kf, deadzone_rad=cfg.input_rot_deadzone_rad)
            self._root_pos_filter = CausalCVKalmanFilter(kf, deadzone=cfg.input_pos_deadzone_m)
        self._foot_rot_filter: CausalSO3Filter | None = (
            None
            if cfg.input_foot_rot_min_cutoff_hz is None
            else CausalSO3Filter(cfg.input_foot_rot_min_cutoff_hz, cfg.input_foot_rot_beta, cfg.input_d_cutoff_hz)
        )
        gate_rad = cfg.input_rot_gate_rad if kf is None else None
        self._rot_gate = _RotationGate(math.inf if gate_rad is None else gate_rad, cfg.input_gate_hold_s)
        gate_args = (cfg.input_pos_gate_m, cfg.input_pos_gate_hold_s, cfg.input_pos_gate_speed_gain)
        self._pos_gate = None if cfg.input_pos_gate_m is None else CausalPositionGate(*gate_args)
        self._root_pos_gate = None if cfg.input_pos_gate_m is None else CausalPositionGate(*gate_args)
        base = cfg.base_config
        chains = base.arm_frames.chains if base.arm_frames.enabled else ()
        names = [f.human for f in cfg.frames] + list(base.scaling.hip_center) + [n for c in chains for n in c]
        self._input_joint_names = tuple(dict.fromkeys(names))

    def _build_damping(self) -> np.ndarray:
        cfg = self.config
        base = cfg.base_config
        reg = np.full(self._robot.nv, base.damping, dtype=np.float64)
        for joints, value in base.damping_groups.values():
            reg[[self._model.joint_index(j) for j in joints]] = value
        for j_name in self._model.joint_names:
            idx = self._model.joint_index(j_name)
            low = j_name.lower()
            if any(tok in low for tok in _EE_DAMPING_TOKENS):
                reg[idx] *= cfg.ee_damping_scale
            elif any(tok in low for tok in _LIMB_DAMPING_TOKENS):
                reg[idx] *= cfg.limb_damping_scale
        return reg

    def _build_capsule_self_collision(self, margin: float) -> CapsuleSelfCollision:
        import yaml

        sc = self.config.base_config.self_collision
        assert sc.capsules is not None
        data = yaml.safe_load(resolve_sphere_source(sc.capsules).read_text(encoding="utf-8"))
        caps = data["capsules"]
        exclude = {tuple(sorted(p)) for p in (data.get("exclude_pairs") or ())}
        owner: list[int] = []
        p0_list: list[Sequence[float]] = []
        p1_list: list[Sequence[float]] = []
        radii: list[float] = []
        by_link: dict[str, list[int]] = {}
        for link, entries in caps.items():
            for entry in entries:
                by_link.setdefault(link, []).append(len(owner))
                owner.append(self._model.link_joint_index(link))
                p0_list.append(entry["p0"])
                p1_list.append(entry["p1"])
                radii.append(float(entry["radius"]))
        link_pairs = {
            tuple(sorted(p))
            for p in (*self._model.config.pairs_for(self._model.spheres), *sc.extra_pairs)
        } - exclude
        pairs = [(i, j) for a, b in sorted(link_pairs) for i in by_link[a] for j in by_link[b]]
        joint_arr = np.asarray(owner, dtype=np.int64)
        p0_arr = np.asarray(p0_list, dtype=np.float64)
        p1_arr = np.asarray(p1_list, dtype=np.float64)
        r_arr = np.asarray(radii, dtype=np.float64)
        pair_arr = np.asarray(pairs, dtype=np.int64)
        pair_margin: float | np.ndarray = margin
        if sc.zero_pose_clearance:
            d0 = _numpy_capsule_zero_distances(self._zero_tfs, joint_arr, p0_arr, p1_arr, r_arr, pair_arr)
            pair_margin = np.minimum(margin, d0)
        return CapsuleSelfCollision(
            self._robot,
            joint_arr,
            p0_arr,
            p1_arr,
            r_arr,
            pair_arr,
            max_rows=sc.max_rows,
            gain=sc.gain,
            penalty=sc.penalty,
            margin=pair_margin,
        )

    def _load_body_floor_points(self, exclude_links: Sequence[str]) -> dict[str, np.ndarray]:
        fl = self.config.base_config.floor
        if fl.body_points is None:
            return {}
        import yaml

        text = resolve_sphere_source(fl.body_points).read_text(encoding="utf-8")
        raw = yaml.safe_load(text).get("floor_points") or {}
        excluded = set(exclude_links)
        return {
            link: np.asarray(pts, dtype=np.float64).reshape(-1, 3)
            for link, pts in raw.items()
            if link not in excluded
        }

    def _build_posture_task(self) -> NullspacePostureTask:
        cfg = self.config
        robot = self._robot
        ee_frame_indices = [i for i, f in enumerate(cfg.frames) if f.role in _EE_ROLES]
        slot_by_frame = {frame_i: slot for slot, frame_i in enumerate(ee_frame_indices)}

        vm = np.asarray(robot.velocity_mask, dtype=bool)
        chest_specs = cfg.frames_by_role("chest")
        if chest_specs:
            j_chest = self._model.link_joint_index(chest_specs[0].robot)
            waist_mask = vm[j_chest, robot.nv_floating :]
            used_mask = waist_mask.copy()
        else:
            base_chest = [f for f in cfg.base_config.frames if classify_frame_role(f) == "chest"]
            j_chest = (
                self._model.link_joint_index(base_chest[0].robot)
                if base_chest
                else self._model.link_joint_index(cfg.robot_config.root_link)
            )
            waist_mask = vm[j_chest, robot.nv_floating :]
            # No chest orientation task in four_point: keep waist out of arm nullspace blocks
            # and leave it in decoupled_act_cols for upright posture regularization.
            used_mask = np.zeros(robot.nv - robot.nv_floating, dtype=bool)

        arm_blocks: list[tuple[np.ndarray, np.ndarray]] = []
        for foot_role in ("left_foot", "right_foot"):
            f_joints = [self._model.link_joint_index(f.robot) for f in cfg.frames_by_role(foot_role)]
            used_mask |= np.any(vm[f_joints, robot.nv_floating :], axis=0)

        for hand_role in ("left_hand", "right_hand"):
            role_frames = [i for i, f in enumerate(cfg.frames) if f.role == hand_role]
            h_joints = [self._frame_joints[i] for i in role_frames]
            arm_act_mask = np.any(vm[h_joints, robot.nv_floating :], axis=0) & ~waist_mask
            used_mask |= arm_act_mask
            act_cols = np.flatnonzero(arm_act_mask)
            row_list: list[int] = []
            for frame_i in role_frames:
                base_row = 6 * slot_by_frame[frame_i]
                if cfg.frames[frame_i].pos_weight > 0.0:
                    row_list.extend([base_row, base_row + 1, base_row + 2])
                if cfg.frames[frame_i].rot_weight > 0.0:
                    row_list.extend([base_row + 3, base_row + 4, base_row + 5])
            arm_blocks.append((np.asarray(row_list, dtype=np.int64), act_cols))

        decoupled_cols = np.flatnonzero(~used_mask)
        decoupled_weights: np.ndarray | None = None
        if not chest_specs and np.any(waist_mask):
            waist_w = max(float(cfg.posture_weight), 30.0)
            decoupled_weights = np.where(waist_mask[decoupled_cols], waist_w, float(cfg.posture_weight))
        q_nom = np.clip(np.zeros(robot.nv - robot.nv_floating, dtype=np.float64), self._q_min, self._q_max)

        return NullspacePostureTask(
            robot,
            self._frame_joints[ee_frame_indices],
            self._frame_offsets[ee_frame_indices],
            weight=cfg.posture_weight,
            gain=cfg.posture_gain,
            q_nominal=q_nom,
            nullspace=cfg.nullspace_posture,
            # projector damping (m^2): 1e-4 let the projector flip near a straight arm (four- / five-point walking),
            # a saw-tooth on the elbow and wrist of RoboParty RP1 and Fourier N1; 5e-4 keeps its first-order pull
            # on the hands small enough that the trajectory stays the same at 20-90 Hz
            mu=5e-4,
            arm_blocks=arm_blocks,
            decoupled_act_cols=decoupled_cols,
            decoupled_weights=decoupled_weights,
        )

    def _build_solver(self) -> None:
        cfg = self.config
        base = cfg.base_config
        robot = self._robot

        q_min = np.array(robot.actuated_joint_lower_limits, dtype=np.float64)
        q_max = np.array(robot.actuated_joint_upper_limits, dtype=np.float64)
        for name, (lo, hi) in base.joint_limit_overrides.items():
            idx = self._model.joint_index(name) - robot.nv_floating
            q_min[idx], q_max[idx] = lo, hi
        knee_flex = np.array(
            [_knee_flex_sign(j_name, q_min[i], q_max[i]) for i, j_name in enumerate(self._model.joint_names)]
        )
        if cfg.mode in ("five_point", "four_point"):
            # no knee targets: keep every knee bent at least 0.05 rad, in its own flexion direction (RoboParty RP1's
            # left knee flexes negative)
            q_min = np.where(knee_flex > 0.0, np.maximum(q_min, 0.05), q_min)
            q_max = np.where(knee_flex < 0.0, np.minimum(q_max, -0.05), q_max)
        self._q_min = q_min
        self._q_max = q_max

        v_max = np.array(robot.actuated_joint_max_velocities, dtype=np.float64)
        for name, vel in base.joint_velocity_overrides.items():
            v_max[self._model.joint_index(name) - robot.nv_floating] = vel
        v_max = v_max * cfg.output_vel_limit_scale
        self._v_max = v_max
        v_max_sub = v_max / float(cfg.substeps)

        shared_constraints: list[Any] = []
        if cfg.floor_constraint and robot.has_collision_data:
            fl = base.floor
            link_points = self._model.floor_points() if fl.link_points else {}
            body_points = self._load_body_floor_points(tuple(link_points))
            floor_sphere_idxs: np.ndarray | None = None
            if link_points or body_points:
                owners = self._model.sphere_links()
                replaced = [self._model.link_joint_index(k) for k in (*link_points, *body_points)]
                floor_sphere_idxs = np.flatnonzero(~np.isin(owners, replaced))
            if floor_sphere_idxs is None or len(floor_sphere_idxs) > 0:
                shared_constraints.append(
                    FloorConstraint(
                        robot,
                        sphere_idxs=floor_sphere_idxs,
                        max_rows=fl.max_rows,
                        gain=fl.gain,
                        margin=fl.margin,
                    )
                )
            if link_points:
                fp_joints = np.concatenate(
                    [np.full(len(pts), self._model.link_joint_index(k)) for k, pts in link_points.items()]
                )
                fp_pts = np.concatenate(list(link_points.values()), axis=0)
                shared_constraints.append(
                    PointFloorConstraint(
                        robot,
                        fp_joints,
                        fp_pts,
                        max_rows=fl.point_max_rows,
                        gain=fl.gain,
                        margin=fl.margin,
                    )
                )
            if body_points:
                shared_constraints.append(
                    LinkPointFloorConstraint(
                        robot,
                        [self._model.link_joint_index(k) for k in body_points],
                        list(body_points.values()),
                        rows_per_link=fl.body_rows_per_link,
                        gain=fl.gain,
                        margin=fl.margin,
                    )
                )

        if cfg.self_collision and robot.has_sc_data:
            sc = base.self_collision
            sc_margin: float | np.ndarray = (
                sc.margin if cfg.self_collision_margin is None else cfg.self_collision_margin
            )
            if sc.selection == "capsules":
                shared_constraints.append(self._build_capsule_self_collision(float(sc_margin)))
            elif sc.selection == "links":
                if sc.zero_pose_clearance:
                    sc_margin = np.minimum(sc_margin, self._model.zero_pose_sc_distances())
                shared_constraints.append(
                    LinkPairSelfCollision(
                        robot,
                        max_rows=sc.max_rows,
                        gain=sc.gain,
                        margin=sc_margin,
                        penalty=sc.penalty,
                        pairs_per_link=sc.pairs_per_link,
                        multi_links=sc.multi_links,
                    )
                )
            else:
                shared_constraints.append(
                    SelfCollisionConstraint(
                        robot,
                        max_rows=sc.max_rows,
                        gain=sc.gain,
                        margin=sc_margin,
                    )
                )

        barriers = [_CappedGainConstraint(c) for c in shared_constraints]
        step_constraints = [
            _StepJointLimits(robot, q_min, q_max, v_max_sub, gain=base.joint_limit_gain),
            *barriers,
        ]
        if cfg.joint_accel_limit is not None:
            step_constraints.append(_JointAccelLimit(robot, penalty=cfg.joint_accel_penalty))
        init_constraints = [_StepJointLimits(robot, q_min, q_max, v_max, gain=base.joint_limit_gain), *barriers]

        tasks: list[Task] = [OffsetFrameTask(robot, self._frame_joints, self._frame_offsets)]

        if cfg.posture_weight > 0.0:
            tasks.append(self._build_posture_task())

        self._has_stance_lock = False
        if cfg.causal_stance_lock and robot.has_collision_data:
            foot_points = self._model.floor_points()
            cl = base.contact_lock
            if foot_points and len(foot_points) == len(cl.ankles):
                feet = list(foot_points)
                sole = [foot_points[f][farthest_points(foot_points[f], cl.no_slip_points)] for f in feet]
                tasks.append(
                    NoSlipTask(
                        robot,
                        np.concatenate(
                            [np.full(len(p), self._model.link_joint_index(f)) for f, p in zip(feet, sole, strict=True)]
                        ),
                        np.concatenate(sole, axis=0),
                        np.concatenate([np.full(len(p), i) for i, p in enumerate(sole)]),
                        weight=max(cl.no_slip_weight, 100.0),
                        sigma=cl.no_slip_sigma,
                        plant_weight=cl.plant_weight,
                        plant_gain=base.gain if cl.plant_gain is None else cl.plant_gain,
                        plant_margin=base.floor.margin if cl.plant_margin is None else cl.plant_margin,
                        plant_sigma=cl.plant_sigma,
                    )
                )
                self._has_stance_lock = True

        regularization = self._build_damping()
        # frame-to-frame velocity smoothing |v_frame - v_frame_prev|^2 (the reference is the previous frame's total
        # velocity minus this frame's substeps so far), weighted per velocity coordinate at >= 30 Hz and by
        # 30 dt less below 30 Hz, so a slow stream is not held back; it enters each substep's QP through
        # AccelSmoothSolver's per-step "lam_local" term
        acc_reg = np.zeros(robot.nv, dtype=np.float64)
        acc_reg[:3] = cfg.root_accel_weight
        acc_reg[robot.nv_floating :] = cfg.joint_accel_weight

        self._solver = AccelSmoothSolver(
            robot,
            tasks,
            step_constraints,
            regularization=regularization,
            damping=0.0,
            solver_tol=base.solver.solver_tol,
        )
        self._init_solver = DiffIKSolver(
            robot,
            tasks,
            init_constraints,
            regularization=regularization,
            damping=0.0,
            solver_tol=base.solver.solver_tol,
        )

        substeps = int(cfg.substeps)
        gain_cap = cfg.gain
        accel_limit = 0.0 if cfg.joint_accel_limit is None else float(cfg.joint_accel_limit)
        init_gain = float(base.gain)
        frame_joints_np = self._frame_joints
        frame_offsets_np = self._frame_offsets
        rot_offsets_np = self._rot_offsets
        root_idx = self._root_idx
        chest_frame_idx = self._chest_frame_idx
        lf_pos_idx = self._left_foot_pos_idx
        rf_pos_idx = self._right_foot_pos_idx
        lh_pos_idx = int(self._ee_pos_frame_idx[0])
        rh_pos_idx = int(self._ee_pos_frame_idx[1])
        ee_pos_idx_np = self._ee_pos_frame_idx
        ee_rot_idx_np = self._ee_rot_frame_idx
        ee_has_rot_np = self._ee_has_rot
        leg_mask_np = self._leg_mask
        upper_foot_mask_np = self._upper_foot_mask
        is_lf_mask_np = self._is_left_foot_mask

        root_off_np = self._root_offset
        r_root_zero_np = self._root_rot_zero
        r_chest_zero_np = self._chest_rot_zero
        r_chest_off_np = self._chest_rot_offset
        root_to_chest_np = self._root_to_chest_local
        chest_to_sh_l_np = self._chest_to_sh_l_local
        chest_to_sh_r_np = self._chest_to_sh_r_local
        hip_l_hc_np = self._hip_l_from_hc_zero
        hip_r_hc_np = self._hip_r_from_hc_zero
        r_leg_len = self._robot_leg_length
        r_leg_reach = self._robot_leg_reach
        r_ankle_z = self._robot_ankle_z
        r_hip_z_above_ankle = float(self._hip_center_z_zero - r_ankle_z)
        r_sh_z_above_hc = float(self._shoulder_z_above_hc)
        r_max_l = self._arm_max_reach_l
        r_max_r = self._arm_max_reach_r
        r_arm_mean = 0.5 * (r_max_l + r_max_r)
        q_default_np = np.asarray(robot.default_configuration, dtype=np.float64).copy()
        for i in np.flatnonzero(knee_flex):
            q_default_np[robot.nq_floating + i] = np.clip(0.12 * knee_flex[i], q_min[i], q_max[i])
        q_default_np[robot.nq_floating :] = np.clip(q_default_np[robot.nq_floating :], q_min, q_max)
        base_pos_w_np = self._base_pos_weights
        root_z_scale = float(cfg.root_z_weight_scale)
        base_rot_w_np = self._base_rot_weights

        solver = self._solver
        init_solver = self._init_solver

        def build_jax_targets(
            pos_h: jax.Array,
            quat_h: jax.Array,
            anchor_h: jax.Array,
            chest_pose_h: jax.Array,
            raw_root_quat_h: jax.Array,
            cal_vec: jax.Array,
            delta_spine: jax.Array,
            root_to_hc_local: jax.Array,
            has_root_pos: jax.Array,
            is_sparse: jax.Array,
            is_four_point: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            s_leg, s_up, dz, z_floor = cal_vec[0], cal_vec[1], cal_vec[2], cal_vec[3]
            rmats_h = jax.vmap(quat_wxyz_to_rmat)(quat_h)
            rmats = rmats_h @ jnp.asarray(rot_offsets_np, dtype=pos_h.dtype)

            leg_targets = jnp.stack(
                [
                    s_leg * pos_h[:, 0],
                    s_leg * pos_h[:, 1],
                    s_leg * (pos_h[:, 2] - z_floor) + dz,
                ],
                axis=-1,
            )
            lf_tgt = leg_targets[lf_pos_idx]
            rf_tgt = leg_targets[rf_pos_idx]

            r_root_raw_h = quat_wxyz_to_rmat(raw_root_quat_h)
            hc_from_root = anchor_h + jnp.where(
                is_sparse,
                r_root_raw_h @ root_to_hc_local,
                jnp.zeros(3, dtype=pos_h.dtype),
            )
            hips_known = jnp.array(
                [
                    s_leg * hc_from_root[0],
                    s_leg * hc_from_root[1],
                    s_leg * (hc_from_root[2] - z_floor) + dz,
                ],
                dtype=pos_h.dtype,
            )
            targets_known = hips_known[None, :] + s_up * (pos_h - hc_from_root[None, :])
            targets_known = targets_known.at[root_idx].set(
                hips_known + rmats[root_idx] @ jnp.asarray(root_off_np, dtype=pos_h.dtype)
            )

            chest_p_h = chest_pose_h[:3]
            chest_q_h = chest_pose_h[3:7]
            spine_norm = jnp.linalg.norm(delta_spine)
            chest_r = jnp.array(
                [
                    s_leg * chest_p_h[0],
                    s_leg * chest_p_h[1],
                    s_leg * (chest_p_h[2] - z_floor) + dz + (s_up - s_leg) * spine_norm,
                ],
                dtype=pos_h.dtype,
            )
            r_root_world = r_root_raw_h @ jnp.asarray(rot_offsets_np[root_idx], dtype=pos_h.dtype)
            r_chest_world = quat_wxyz_to_rmat(chest_q_h) @ jnp.asarray(r_chest_off_np, dtype=pos_h.dtype)
            arc_disp = _jax_spine_arc_displacement(
                r_root_world,
                r_chest_world,
                jnp.asarray(r_root_zero_np, dtype=pos_h.dtype),
                jnp.asarray(r_chest_zero_np, dtype=pos_h.dtype),
                delta_spine,
            )
            z_min = jnp.minimum(lf_tgt[2], rf_tgt[2]) + 0.25 * r_leg_len
            eta_leg = 0.995 * r_leg_reach
            hip_l_off = rmats[root_idx] @ jnp.asarray(hip_l_hc_np, dtype=pos_h.dtype)
            hip_r_off = rmats[root_idx] @ jnp.asarray(hip_r_hc_np, dtype=pos_h.dtype)
            lf_grounded = lf_tgt[2] <= (r_ankle_z + 0.06)
            rf_grounded = rf_tgt[2] <= (r_ankle_z + 0.06)

            def _clamp_hips(hips_cand: jax.Array) -> jax.Array:
                h = hips_cand.at[2].set(jnp.maximum(hips_cand[2], z_min))
                h = jnp.where(
                    lf_grounded,
                    _jax_project_ball(h + hip_l_off, lf_tgt, jnp.asarray(eta_leg, dtype=pos_h.dtype)) - hip_l_off,
                    h,
                )
                h = jnp.where(
                    rf_grounded,
                    _jax_project_ball(h + hip_r_off, rf_tgt, jnp.asarray(eta_leg, dtype=pos_h.dtype)) - hip_r_off,
                    h,
                )
                return h.at[2].set(jnp.maximum(h[2], z_min))

            # a known hip center's root target is held within the stance legs' reach as well (the scaled human legs
            # can be longer than the robot's); the hand and limb targets stay where the human put them
            targets_known = targets_known.at[root_idx].add(_clamp_hips(hips_known) - hips_known)

            hips_inf_5pt = _clamp_hips(chest_r - arc_disp)
            targets_inf_5pt = chest_r[None, :] + s_up * (pos_h - chest_p_h[None, :])
            upper_foot_tgt = jnp.where(jnp.asarray(is_lf_mask_np)[:, None], lf_tgt[None, :], rf_tgt[None, :])
            targets_inf_5pt = jnp.where(jnp.asarray(upper_foot_mask_np)[:, None], upper_foot_tgt, targets_inf_5pt)
            targets_inf_5pt = targets_inf_5pt.at[root_idx].set(
                hips_inf_5pt + rmats[root_idx] @ jnp.asarray(root_off_np, dtype=pos_h.dtype)
            )

            # Four-point causal pelvis inference (no chest tracker, no root_pos):
            # center over feet horizontally at standing hip height above lower foot,
            # yield vertically if hands drop below standing shoulder reach, and clamp to leg reach.
            foot_mid_xy = 0.5 * (lf_tgt[:2] + rf_tgt[:2])
            z_stand_4pt = jnp.minimum(lf_tgt[2], rf_tgt[2]) + r_hip_z_above_ankle
            hand_mid_z_4pt = 0.5 * (leg_targets[lh_pos_idx, 2] + leg_targets[rh_pos_idx, 2])
            low_hand_drop = jnp.maximum((z_stand_4pt + r_sh_z_above_hc) - hand_mid_z_4pt - 0.98 * r_arm_mean, 0.0)
            hips_inf_4pt = _clamp_hips(
                jnp.array([foot_mid_xy[0], foot_mid_xy[1], z_stand_4pt - low_hand_drop], dtype=pos_h.dtype)
            )
            hc_h_4pt = jnp.array(
                [
                    hips_inf_4pt[0] / s_leg,
                    hips_inf_4pt[1] / s_leg,
                    (hips_inf_4pt[2] - dz) / s_leg + z_floor,
                ],
                dtype=pos_h.dtype,
            )
            targets_inf_4pt = hips_inf_4pt[None, :] + s_up * (pos_h - hc_h_4pt[None, :])
            targets_inf_4pt = jnp.where(jnp.asarray(upper_foot_mask_np)[:, None], upper_foot_tgt, targets_inf_4pt)
            targets_inf_4pt = targets_inf_4pt.at[root_idx].set(
                hips_inf_4pt + rmats[root_idx] @ jnp.asarray(root_off_np, dtype=pos_h.dtype)
            )

            targets_inf = jnp.where(is_four_point, targets_inf_4pt, targets_inf_5pt)
            targets = jnp.where(has_root_pos, targets_known, targets_inf)
            targets = jnp.where(jnp.asarray(leg_mask_np)[:, None], leg_targets, targets)

            if cfg.workspace_clamp:
                p_root_tgt = targets[root_idx]
                r_root_tgt = rmats[root_idx]
                r_torso_tgt = rmats[chest_frame_idx]
                p_torso_est = p_root_tgt + r_root_tgt @ jnp.asarray(root_to_chest_np, dtype=pos_h.dtype)
                p_sh_l = p_torso_est + r_torso_tgt @ jnp.asarray(chest_to_sh_l_np, dtype=pos_h.dtype)
                p_sh_r = p_torso_est + r_torso_tgt @ jnp.asarray(chest_to_sh_r_np, dtype=pos_h.dtype)
                targets = targets.at[lh_pos_idx].set(
                    _jax_project_ball(targets[lh_pos_idx], p_sh_l, jnp.asarray(r_max_l, dtype=pos_h.dtype))
                )
                targets = targets.at[rh_pos_idx].set(
                    _jax_project_ball(targets[rh_pos_idx], p_sh_r, jnp.asarray(r_max_r, dtype=pos_h.dtype))
                )

            base_wp = jnp.asarray(base_pos_w_np, dtype=pos_h.dtype)
            inf_root_scale = jnp.where(is_four_point, 0.75, 0.85)
            root_scale = jnp.where(has_root_pos, 1.0, inf_root_scale)
            pos_w = base_wp.at[root_idx].multiply(root_scale)
            if root_z_scale != 1.0:
                # per-axis weights: the pelvis height held root_z_scale times stiffer than its horizontal position
                pos_w = jnp.repeat(pos_w[:, None], 3, axis=1).at[root_idx, 2].multiply(root_z_scale)
            return targets, rmats, pos_w

        def compute_ee_metrics(
            q_val: jax.Array,
            frame_pos: jax.Array,
            frame_rmat: jax.Array,
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            tfs = robot.joint_to_world_transforms(q_val)
            tfs_tracked = tfs[frame_joints_np] @ jnp.asarray(frame_offsets_np, dtype=q_val.dtype)
            ee_pos = tfs_tracked[ee_pos_idx_np, :3, 3]
            ee_rmat = tfs_tracked[ee_rot_idx_np, :3, :3]
            ee_quat = jax.vmap(rmat_to_quat_wxyz)(ee_rmat)
            ee_pos_err = jnp.linalg.norm(ee_pos - frame_pos[ee_pos_idx_np], axis=-1)
            rel_rmat = jnp.einsum("kab,kac->kbc", ee_rmat, frame_rmat[ee_rot_idx_np])
            rel_quat = jax.vmap(rmat_to_quat_wxyz)(rel_rmat)
            sin_half = jnp.linalg.norm(rel_quat[:, 1:], axis=-1)
            cos_half = jnp.abs(rel_quat[:, 0])
            raw_deg = jnp.degrees(2.0 * jnp.arctan2(sin_half, cos_half))
            ee_rot_err = jnp.where(jnp.asarray(ee_has_rot_np), raw_deg, 0.0)
            return ee_pos, ee_quat, ee_pos_err, ee_rot_err

        @jax.jit
        def compiled_init(
            pos_h: jax.Array,
            quat_h: jax.Array,
            anchor_h: jax.Array,
            chest_pose_h: jax.Array,
            raw_root_quat_h: jax.Array,
            cal_vec: jax.Array,
            delta_spine: jax.Array,
            root_to_hc_local: jax.Array,
            flags_dt: jax.Array,
            contact_w: jax.Array,
        ) -> _StreamingKernelState:
            has_root_pos = flags_dt[0] > 0.5
            is_sparse = flags_dt[1] > 0.5
            is_four_point = flags_dt[3] > 0.5
            f_pos, f_rmat, w_pos = build_jax_targets(
                pos_h,
                quat_h,
                anchor_h,
                chest_pose_h,
                raw_root_quat_h,
                cal_vec,
                delta_spine,
                root_to_hc_local,
                has_root_pos,
                is_sparse,
                is_four_point,
            )
            q0 = jnp.asarray(q_default_np, dtype=jnp.float64)
            q0 = q0.at[:3].set(f_pos[root_idx])
            q0 = q0.at[3:7].set(rmat_to_quat_wxyz(f_rmat[root_idx]))
            s0 = init_solver.init(q0)
            ref0 = {
                "frame_pos": f_pos,
                "frame_rmat": f_rmat,
                "weight_pos": w_pos,
                "weight_rot": jnp.asarray(base_rot_w_np, dtype=jnp.float64),
                "gain": jnp.float64(init_gain),
                "contact": contact_w,
                "dt": jnp.float64(1.0 / init_gain),
            }
            conv_state, _ = init_solver.converge(s0, ref0, max_iters=35, dt_max=1.0 / init_gain, tol=1e-3)
            x0, y0, z0 = conv_state.qp_warm_start
            z0 = jnp.concatenate([z0, jnp.zeros(solver.n_ineq - init_solver.n_ineq, dtype=z0.dtype)])
            v_zero = jnp.zeros((substeps, robot.nv), dtype=jnp.float64)
            return _StreamingKernelState(q=conv_state.q, qp_warm_start=(x0, y0, z0), v_prev=v_zero)

        @jax.jit
        def compiled_step(
            state: _StreamingKernelState,
            pos_h: jax.Array,
            quat_h: jax.Array,
            anchor_h: jax.Array,
            chest_pose_h: jax.Array,
            raw_root_quat_h: jax.Array,
            cal_vec: jax.Array,
            delta_spine: jax.Array,
            root_to_hc_local: jax.Array,
            flags_dt: jax.Array,
            contact_w: jax.Array,
        ) -> tuple[_StreamingKernelState, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            has_root_pos = flags_dt[0] > 0.5
            is_sparse = flags_dt[1] > 0.5
            dt = flags_dt[2]
            is_four_point = flags_dt[3] > 0.5
            f_pos, f_rmat, w_pos = build_jax_targets(
                pos_h,
                quat_h,
                anchor_h,
                chest_pose_h,
                raw_root_quat_h,
                cal_vec,
                delta_spine,
                root_to_hc_local,
                has_root_pos,
                is_sparse,
                is_four_point,
            )
            substep_gain = 0.95 / dt if gain_cap is None else jnp.minimum(0.95 / dt, gain_cap)
            acc_scaled = jnp.asarray(acc_reg, dtype=jnp.float64) * jnp.minimum(1.0, 1.0 / (30.0 * dt))

            w_rot = jnp.asarray(base_rot_w_np, dtype=jnp.float64)
            q_cur = state.q
            ws_cur = state.qp_warm_start
            qp_conv = jnp.bool_(True)
            v_steps: list[jax.Array] = []
            v_frame_prev = jnp.sum(state.v_prev, axis=0)
            v_done = jnp.zeros(robot.nv, dtype=jnp.float64)

            for _ in range(substeps):
                ref = {
                    "frame_pos": f_pos,
                    "frame_rmat": f_rmat,
                    "weight_pos": w_pos,
                    "weight_rot": w_rot,
                    "gain": substep_gain,
                    "lam_local": acc_scaled,
                    "v_ref_local": v_frame_prev - v_done,
                    "v_lo": v_frame_prev - accel_limit * dt - v_done,
                    "v_hi": v_frame_prev + accel_limit * dt - v_done,
                    "contact": contact_w,
                    "dt": dt,
                }
                next_s, v_step, info = solver.step(SolverState(q=q_cur, qp_warm_start=ws_cur), ref, dt)
                q_cur = next_s.q
                ws_cur = next_s.qp_warm_start
                qp_conv = qp_conv & jnp.asarray(info.qp_converged, dtype=jnp.bool_)
                v_steps.append(v_step)
                v_done = v_done + v_step

            v_out = jnp.stack(v_steps, axis=0)
            ee_pos, ee_quat, ee_pos_err, ee_rot_err = compute_ee_metrics(q_cur, f_pos, f_rmat)
            next_state = _StreamingKernelState(q=q_cur, qp_warm_start=ws_cur, v_prev=v_out)
            return next_state, ee_pos, ee_quat, ee_pos_err, ee_rot_err, qp_conv

        self._compiled_init = compiled_init
        self._compiled_step = compiled_step

    @property
    def compiled_cache_size(self) -> int:
        return int(self._compiled_step._cache_size())

    @property
    def joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        return self._q_min.copy(), self._q_max.copy()

    def calibrate_from_motion(self, motion: HumanMotion) -> CalibrationData:
        base = self.config.base_config
        jm = FIVE_POINT_JOINTS.get(motion.human_model, FIVE_POINT_JOINTS["smplx"])
        human_leg = float(
            np.mean([chain_length([motion.rest_point(p) for p in c]) for c in base.scaling.leg.human])
        )
        human_upper = float(
            np.mean([chain_length([motion.rest_point(p) for p in c]) for c in base.scaling.upper.human])
        )
        scale = (self._robot_leg_length + self._robot_upper_length) / max(human_leg + human_upper, 1e-6)
        scale = float(np.clip(scale, 0.4, 2.0))
        human_ankle = float(np.mean([motion.rest_height(a) for a in base.floor.human_ankles]))

        hc_rest = motion.rest_point(base.scaling.hip_center)
        root_to_hc = hc_rest - motion.rest_point(jm["root"]) if jm["root"] in motion.joint_names else None
        if jm["chest"] in motion.joint_names:
            spine_world = scale * (SMPLX_TO_WORLD @ (motion.rest_point(jm["chest"]) - hc_rest))
        else:
            spine_world = self._spine_offset_robot.copy()

        self._rest_arm_dirs.clear()
        if base.arm_frames.enabled:
            for chain in base.arm_frames.chains:
                if all(name in motion.joint_names for name in chain):
                    s_i, e_i, w_i = (motion.index(n) for n in chain)
                    d_up = _unit_vec(motion.rest_positions[e_i] - motion.rest_positions[s_i])
                    d_fore = _unit_vec(motion.rest_positions[w_i] - motion.rest_positions[e_i])
                    self._rest_arm_dirs[chain[0]] = (d_up, d_fore)

        self.calibration = CalibrationData(
            leg_scale=scale,
            upper_scale=scale,
            floor_dz=self._robot_ankle_z - scale * human_ankle,
            human_floor_z=float(motion.floor_z),
            human_leg_length=human_leg,
            human_upper_length=human_upper,
            human_ankle_height=human_ankle,
            spine_offset_robot=spine_world,
            root_to_hip_center=root_to_hc,
        )
        return self.calibration

    def _sparse_human_lengths(self, leg_std: float, upper_std: float) -> tuple[float, float]:
        """Human ``(leg, upper)`` chain lengths of the config's scaling chains, from the standard leg and upper-body
        lengths a sparse frame estimates (``leg_std``: hip -> knee -> ankle, ``upper_std``: hip center -> shoulder ->
        elbow -> wrist). Configs whose upper chain ends at the elbow or repeats the legs get their own length, so the
        sparse scale matches the scale of the full-body calibration (:meth:`calibrate_from_motion`)."""
        base, hm = self.config.base_config, self.config.human_model
        leg = _human_chain_group_lengths(base.scaling.leg.human, hm)
        up = _human_chain_group_lengths(base.scaling.upper.human, hm)
        if leg is None or up is None:
            return leg_std, upper_std
        return leg[0] * leg_std + leg[1] * upper_std, up[0] * leg_std + up[1] * upper_std

    def calibrate_from_frame(
        self,
        frame: FullBodyFrame | FivePointFrame | FourPointFrame,
        *,
        floor_z: float | None = None,
    ) -> CalibrationData:
        """One-shot calibration from a standing frame.

        A full-body frame gives the subject's chain lengths and hip center directly. A five-point frame uses the
        chest height above the ankles; a four-point frame (hands + feet, no chest tracker) uses ``root_pos``
        height when provided, or estimates standing root height from hand height and span."""
        base = self.config.base_config
        hm = self.config.human_model
        if isinstance(frame, FourPointFrame):
            self._rest_arm_dirs.clear()
            ankle_z = min(float(frame.left_foot.pos[2]), float(frame.right_foot.pos[2]))
            if frame.root_pos is not None:
                h_root = max(float(frame.root_pos[2]) - ankle_z, 0.30)
            else:
                hand_span = float(np.linalg.norm(frame.left_hand.pos - frame.right_hand.pos))
                h_hands = max(0.5 * (float(frame.left_hand.pos[2]) + float(frame.right_hand.pos[2])) - ankle_z, 0.30)
                t_pose_blend = float(np.clip((hand_span - 0.75) / 0.40, 0.0, 1.0))
                divisor = (1.0 - t_pose_blend) * 1.15 + t_pose_blend * 1.46
                h_root = max(h_hands / divisor, 0.30)
            hc_ratio = _HIP_CENTER_PER_ROOT_HEIGHT.get(hm, _HIP_CENTER_PER_ROOT_HEIGHT["smplx"])
            chain_ratio = _LIMB_CHAINS_PER_ROOT_HEIGHT.get(hm, _LIMB_CHAINS_PER_ROOT_HEIGHT["smplx"])
            h_hc = hc_ratio * h_root
            h_leg, h_up = self._sparse_human_lengths(h_hc, (chain_ratio - hc_ratio) * h_root)
            foot_mid_xy = 0.5 * (frame.left_foot.pos[:2] + frame.right_foot.pos[:2])
            p_hc = np.array([foot_mid_xy[0], foot_mid_xy[1], ankle_z + h_hc], dtype=np.float64)
            p_root = frame.root_pos
            if p_root is not None:
                p_hc[:2] = p_root[:2]
            scale = float(
                np.clip((self._robot_leg_length + self._robot_upper_length) / max(h_leg + h_up, 0.5), 0.4, 2.0)
            )
            z_floor = ankle_z - self._robot_ankle_z if floor_z is None else float(floor_z)
            ankle_h = ankle_z - z_floor
            root_q_cal = (
                frame.root_rot
                if frame.root_rot is not None
                else self._infer_four_point_root_rot(
                    frame.left_hand.pos,
                    frame.right_hand.pos,
                    frame.left_foot.pos,
                    frame.left_foot.quat_wxyz,
                    frame.right_foot.pos,
                    frame.right_foot.quat_wxyz,
                    update_state=False,
                )
            )
            r_root = _quat_to_rmat_np(root_q_cal)
            self.calibration = CalibrationData(
                leg_scale=scale,
                upper_scale=scale,
                floor_dz=float(self._robot_ankle_z - scale * ankle_h),
                human_floor_z=z_floor,
                human_leg_length=h_leg,
                human_upper_length=h_up,
                human_ankle_height=ankle_h,
                spine_offset_robot=self._spine_offset_robot.copy(),
                root_to_hip_center=None if p_root is None else r_root.T @ (p_hc - p_root),
            )
            return self.calibration

        five = self._full_to_five_point(frame) if isinstance(frame, FullBodyFrame) else frame
        ankle_z = min(float(five.left_foot.pos[2]), float(five.right_foot.pos[2]))
        h_chest = max(float(five.chest.pos[2]) - ankle_z, 0.30)
        hip_ratio = _HIP_CENTER_PER_CHEST_HEIGHT.get(hm, _HIP_CENTER_PER_CHEST_HEIGHT["smplx"])
        chain_ratio = _LIMB_CHAINS_PER_CHEST_HEIGHT.get(hm, _LIMB_CHAINS_PER_CHEST_HEIGHT["smplx"])
        h_hc = hip_ratio * h_chest
        h_leg, h_up = self._sparse_human_lengths(h_hc, (chain_ratio - hip_ratio) * h_chest)
        p_hc = np.array([five.chest.pos[0], five.chest.pos[1], ankle_z + h_hc], dtype=np.float64)
        p_root = five.root_pos
        if p_root is not None:
            p_hc[:2] = p_root[:2]

        self._rest_arm_dirs.clear()
        if isinstance(frame, FullBodyFrame):
            joints = frame.joints

            def frame_pt(pt: str | tuple[str, ...]) -> np.ndarray:
                return np.mean([joints[n].pos for n in ((pt,) if isinstance(pt, str) else pt)], axis=0)

            def has_chains(chains: tuple[tuple[str | tuple[str, ...], ...], ...]) -> bool:
                return all(n in joints for c in chains for pt in c for n in ((pt,) if isinstance(pt, str) else pt))

            if has_chains(base.scaling.leg.human) and has_chains(base.scaling.upper.human):
                h_leg = float(np.mean([chain_length([frame_pt(p) for p in c]) for c in base.scaling.leg.human]))
                h_up = float(np.mean([chain_length([frame_pt(p) for p in c]) for c in base.scaling.upper.human]))
            if all(h in joints for h in base.scaling.hip_center):
                p_hc = frame_pt(tuple(base.scaling.hip_center))
            if base.arm_frames.enabled:
                for chain in base.arm_frames.chains:
                    if all(n in joints for n in chain):
                        s_p, e_p, w_p = (joints[n] for n in chain)
                        d_up = _unit_vec(_quat_to_rmat_np(s_p.quat_wxyz).T @ (e_p.pos - s_p.pos))
                        d_fore = _unit_vec(_quat_to_rmat_np(e_p.quat_wxyz).T @ (w_p.pos - e_p.pos))
                        self._rest_arm_dirs[chain[0]] = (d_up, d_fore)

        scale = float(
            np.clip((self._robot_leg_length + self._robot_upper_length) / max(h_leg + h_up, 0.5), 0.4, 2.0)
        )
        z_floor = ankle_z - self._robot_ankle_z if floor_z is None else float(floor_z)
        ankle_h = ankle_z - z_floor
        r_root = _quat_to_rmat_np(five.root_rot)
        root_to_robot_zero = r_root @ self._rot_offsets[self._root_idx] @ self._root_rot_zero.T
        self.calibration = CalibrationData(
            leg_scale=scale,
            upper_scale=scale,
            floor_dz=float(self._robot_ankle_z - scale * ankle_h),
            human_floor_z=z_floor,
            human_leg_length=h_leg,
            human_upper_length=h_up,
            human_ankle_height=ankle_h,
            spine_offset_robot=root_to_robot_zero.T @ (scale * (five.chest.pos - p_hc)),
            root_to_hip_center=None if p_root is None else r_root.T @ (p_hc - p_root),
        )
        return self.calibration

    def reset(self, q0: np.ndarray | None = None) -> None:
        self._pose_filter.reset()
        self._root_rot_filter.reset()
        self._root_pos_filter.reset()
        if self._foot_rot_filter is not None:
            self._foot_rot_filter.reset()
        self._rot_gate.reset()
        for gate in (self._pos_gate, self._root_pos_gate):
            if gate is not None:
                gate.reset()
        self._gate_names_seen: list[str] = []
        self._prev_timestamp: float | None = None
        self._prev_foot_pos: np.ndarray | None = None
        self._prev_four_point_fwd = self._fwd_zero_xy.copy()
        self._contact_ema = np.zeros(2, dtype=np.float64)
        self._step_index = 0
        self._latencies_ms.clear()

        if q0 is None:
            q_init = np.asarray(self._robot.default_configuration, dtype=np.float64).copy()
            self._explicit_q0 = False
        else:
            arr = np.asarray(q0, dtype=np.float64)
            if arr.shape != (self._robot.nq,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"q0 must be finite with shape ({self._robot.nq},), got {arr.shape}")
            q_init = arr.copy()
            q_init[3:7] = normalize_quat_wxyz(q_init[3:7])
            q_init[7:] = np.clip(q_init[7:], self._q_min, self._q_max)
            self._explicit_q0 = True

        self._q_prev = q_init.copy()
        self._kernel_state: _StreamingKernelState | None = None

    def _root_to_hip_center(self) -> np.ndarray:
        r2hc = self.calibration.root_to_hip_center
        return self._default_root_to_hc if r2hc is None else r2hc

    def _make_kernel_state(self, q_np: np.ndarray) -> _StreamingKernelState:
        nv = self._robot.nv
        ws = (np.zeros(nv), np.zeros(self._solver.n_eq), np.zeros(self._solver.n_ineq))
        return _StreamingKernelState(
            q=np.asarray(q_np, dtype=np.float64),
            qp_warm_start=ws,
            v_prev=np.zeros((self.config.substeps, nv)),
        )

    def warmup(self) -> float:
        if self._is_compiled:
            return self._compile_s
        m_frames = len(self.config.frames)
        pos_h = np.zeros((m_frames, 3), dtype=np.float64)
        quat_h = np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (m_frames, 4)).copy()
        anchor_h = np.zeros(3, dtype=np.float64)
        chest_pose_h = np.array([0.0, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        raw_root_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        cal_vec = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
        delta_spine = np.ascontiguousarray(self._spine_offset_robot, dtype=np.float64)
        r2hc = np.ascontiguousarray(self._root_to_hip_center(), dtype=np.float64)
        flags_dt = np.array(
            [
                1.0,
                1.0 if self.config.mode in ("five_point", "four_point") else 0.0,
                1.0 / self.config.fps,
                1.0 if self.config.mode == "four_point" else 0.0,
            ],
            dtype=np.float64,
        )
        contact_w = np.zeros(2, dtype=np.float64)

        t0 = time.perf_counter()
        s_init = self._compiled_init(
            pos_h,
            quat_h,
            anchor_h,
            chest_pose_h,
            raw_root_q,
            cal_vec,
            delta_spine,
            r2hc,
            flags_dt,
            contact_w,
        )
        out = self._compiled_step(
            s_init,
            pos_h,
            quat_h,
            anchor_h,
            chest_pose_h,
            raw_root_q,
            cal_vec,
            delta_spine,
            r2hc,
            flags_dt,
            contact_w,
        )
        jax.block_until_ready(out)
        self._compile_s = time.perf_counter() - t0
        self._is_compiled = True
        return self._compile_s

    def _full_to_four_point(self, frame: FullBodyFrame) -> FourPointFrame:
        jm = FOUR_POINT_JOINTS.get(self.config.human_model, FOUR_POINT_JOINTS["smplx"])

        def pair_pose(pos_k: str, rot_k: str | None = None) -> Pose:
            p = frame.joints[jm[pos_k]].pos
            rk = jm[rot_k or pos_k]
            q = frame.joints[rk].quat_wxyz if rk in frame.joints else frame.joints[jm[pos_k]].quat_wxyz
            return Pose(p, q)

        return FourPointFrame(
            left_hand=pair_pose("left_hand"),
            right_hand=pair_pose("right_hand"),
            left_foot=pair_pose("left_ankle", "left_toe"),
            right_foot=pair_pose("right_ankle", "right_toe"),
            root_rot=None,
            root_pos=None,
            timestamp=frame.timestamp,
        )

    def _full_to_five_point(self, frame: FullBodyFrame) -> FivePointFrame:
        jm = FIVE_POINT_JOINTS.get(self.config.human_model, FIVE_POINT_JOINTS["smplx"])

        def pair_pose(pos_k: str, rot_k: str | None = None) -> Pose:
            p = frame.joints[jm[pos_k]].pos
            rk = jm[rot_k or pos_k]
            q = frame.joints[rk].quat_wxyz if rk in frame.joints else frame.joints[jm[pos_k]].quat_wxyz
            return Pose(p, q)

        root_pose = frame.joints[jm["root"]]
        chest_pose = frame.joints[jm["chest"]] if jm["chest"] in frame.joints else root_pose
        return FivePointFrame(
            left_hand=pair_pose("left_hand"),
            right_hand=pair_pose("right_hand"),
            left_foot=pair_pose("left_ankle", "left_toe"),
            right_foot=pair_pose("right_ankle", "right_toe"),
            chest=chest_pose,
            root_rot=root_pose.quat_wxyz,
            root_pos=root_pose.pos,
            timestamp=frame.timestamp,
        )

    def _resolve_joint_quat(self, frame: FullBodyFrame, name: str) -> np.ndarray:
        if name in frame.joints:
            return frame.joints[name].quat_wxyz
        jm = FIVE_POINT_JOINTS.get(self.config.human_model, FIVE_POINT_JOINTS["smplx"])
        r_name, c_name = jm["root"], jm["chest"]
        if name in ("spine1", "spine2", "Spine1", "Spine2") and r_name in frame.joints and c_name in frame.joints:
            return quat_slerp_step(frame.joints[r_name].quat_wxyz, frame.joints[c_name].quat_wxyz, 0.35)
        raise KeyError(f"FullBodyFrame missing joint {name!r}")

    def _gated_joint_positions(self, frame: FullBodyFrame, dt: float) -> Mapping[str, np.ndarray]:
        """Positions of the joints the full-body inputs read, through the position gate when it is on, so a spiked
        wrist corrupts neither its target nor the bone-derived arm rotations."""
        names = [n for n in self._input_joint_names if n in frame.joints]
        if self._pos_gate is None:
            return {n: frame.joints[n].pos for n in names}
        if names != self._gate_names_seen:
            self._pos_gate.reset()
            self._gate_names_seen = names
        return dict(zip(names, self._pos_gate.step(np.stack([frame.joints[n].pos for n in names]), dt), strict=True))

    def _extract_full_inputs(
        self,
        frame: FullBodyFrame,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
        cfg = self.config
        base = cfg.base_config
        m_frames = len(cfg.frames)
        jpos = self._gated_joint_positions(frame, dt)
        raw = np.empty((m_frames + 1, 7), dtype=np.float64)
        for i, spec in enumerate(cfg.frames):
            raw[i, :3] = jpos[spec.human]
            raw[i, 3:7] = self._resolve_joint_quat(frame, spec.rot_joint)

        hip_names = base.scaling.hip_center
        if all(h in frame.joints for h in hip_names):
            hip_pos = np.mean([jpos[h] for h in hip_names], axis=0)
        else:
            hip_pos = raw[self._root_idx, :3]
        raw[m_frames, :3] = hip_pos
        raw[m_frames, 3:7] = raw[self._root_idx, 3:7]

        if base.arm_frames.enabled:
            rc = base.rest_calibration
            for chain in base.arm_frames.chains:
                if not all(n in frame.joints for n in chain):
                    continue
                s_name, e_name, w_name = chain
                ref_dir = rc.bones[s_name][1] if (rc.enabled and s_name in rc.bones) else None
                cached_dirs = self._rest_arm_dirs.get(s_name)
                r_up, r_fore = _single_frame_bone_arm_rotations(
                    _quat_to_rmat_np(frame.joints[s_name].quat_wxyz),
                    _quat_to_rmat_np(frame.joints[e_name].quat_wxyz),
                    jpos[s_name],
                    jpos[e_name],
                    jpos[w_name],
                    forward=base.arm_frames.forward,
                    blend_deg=base.arm_frames.blend_deg,
                    reference=ref_dir,
                    rest_upper_dir=None if cached_dirs is None else cached_dirs[0],
                    rest_fore_dir=None if cached_dirs is None else cached_dirs[1],
                )
                q_up = _rmat_to_quat_np(r_up)
                q_fore = _rmat_to_quat_np(r_fore)
                for i, spec in enumerate(cfg.frames):
                    if spec.rot_joint == s_name:
                        raw[i, 3:7] = q_up
                    elif spec.rot_joint == e_name:
                        raw[i, 3:7] = q_fore

        raw[:, 3:7] = self._rot_gate.step(raw[:, 3:7], dt)
        filtered = self._pose_filter.step_array(raw, dt)
        if self._foot_rot_filter is not None:
            feet = [self._left_foot_rot_idx, self._right_foot_rot_idx]
            filtered[feet, 3:7] = self._foot_rot_filter.step(raw[feet, 3:7], dt)
        pos_h = filtered[:m_frames, :3]
        quat_h = filtered[:m_frames, 3:7]
        hips_h = filtered[m_frames, :3]
        chest_pose_h = filtered[self._chest_frame_idx]
        raw_root_quat = quat_h[self._root_idx]
        foot_pos_h = np.stack([pos_h[self._left_foot_pos_idx], pos_h[self._right_foot_pos_idx]], axis=0)
        return pos_h, quat_h, hips_h, chest_pose_h, raw_root_quat, True, foot_pos_h

    def _filter_trackers(self, tracker_raw: np.ndarray, dt: float) -> np.ndarray:
        """Input filter of the sparse tracker rows (hands 0-1, feet 2-3, then the chest in ``five_point``); the feet's
        orientation through the foot orientation filter when it is on."""
        tracker_filt = self._pose_filter.step_array(tracker_raw, dt)
        if self._foot_rot_filter is not None:
            tracker_filt[2:4, 3:7] = self._foot_rot_filter.step(tracker_raw[2:4, 3:7], dt)
        return tracker_filt

    def _extract_five_point_inputs(
        self,
        frame: FivePointFrame,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
        cfg = self.config
        m_frames = len(cfg.frames)
        tracker_raw = np.empty((5, 7), dtype=np.float64)
        tracker_raw[0, :3], tracker_raw[0, 3:7] = frame.left_hand.pos, frame.left_hand.quat_wxyz
        tracker_raw[1, :3], tracker_raw[1, 3:7] = frame.right_hand.pos, frame.right_hand.quat_wxyz
        tracker_raw[2, :3], tracker_raw[2, 3:7] = frame.left_foot.pos, frame.left_foot.quat_wxyz
        tracker_raw[3, :3], tracker_raw[3, 3:7] = frame.right_foot.pos, frame.right_foot.quat_wxyz
        tracker_raw[4, :3], tracker_raw[4, 3:7] = frame.chest.pos, frame.chest.quat_wxyz
        if self._pos_gate is not None:
            tracker_raw[:, :3] = self._pos_gate.step(tracker_raw[:, :3], dt)

        gated = self._rot_gate.step(np.vstack([tracker_raw[:, 3:7], frame.root_rot]), dt)
        tracker_raw[:, 3:7] = gated[:5]
        tracker_filt = self._filter_trackers(tracker_raw, dt)
        root_rot_filt = self._root_rot_filter.step(gated[5], dt)

        has_root_pos = frame.root_pos is not None
        if has_root_pos:
            assert frame.root_pos is not None
            root_pos = frame.root_pos if self._root_pos_gate is None else self._root_pos_gate.step(frame.root_pos, dt)
            root_pos_filt = self._root_pos_filter.step(root_pos, dt)
        else:
            self._root_pos_filter.reset()
            if self._root_pos_gate is not None:
                self._root_pos_gate.reset()
            root_pos_filt = tracker_filt[4, :3]

        lh_p, lh_q = tracker_filt[0, :3], tracker_filt[0, 3:7]
        rh_p, rh_q = tracker_filt[1, :3], tracker_filt[1, 3:7]
        lf_p, lf_q = tracker_filt[2, :3], tracker_filt[2, 3:7]
        rf_p, rf_q = tracker_filt[3, :3], tracker_filt[3, 3:7]
        chest_p, chest_q = tracker_filt[4, :3], tracker_filt[4, 3:7]

        pos_h = np.empty((m_frames, 3), dtype=np.float64)
        quat_h = np.empty((m_frames, 4), dtype=np.float64)
        has_chest_frame = bool(cfg.frames_by_role("chest"))

        for i, spec in enumerate(cfg.frames):
            if spec.role == "root":
                pos_h[i] = root_pos_filt
                if not has_chest_frame and spec.rot_joint != spec.human:
                    quat_h[i] = quat_slerp_step(root_rot_filt, chest_q, 0.5)
                else:
                    quat_h[i] = root_rot_filt
            elif spec.role == "chest":
                pos_h[i], quat_h[i] = chest_p, chest_q
            elif spec.role == "left_hand":
                pos_h[i], quat_h[i] = lh_p, lh_q
            elif spec.role == "right_hand":
                pos_h[i], quat_h[i] = rh_p, rh_q
            elif spec.role == "left_foot":
                pos_h[i], quat_h[i] = lf_p, lf_q
            elif spec.role == "right_foot":
                pos_h[i], quat_h[i] = rf_p, rf_q
            else:
                pos_h[i], quat_h[i] = chest_p, chest_q

        foot_pos_h = np.stack([lf_p, rf_p], axis=0)
        return pos_h, quat_h, root_pos_filt, tracker_filt[4], root_rot_filt, has_root_pos, foot_pos_h

    @staticmethod
    def _smoothstep01(u: float) -> float:
        uc = min(max(u, 0.0), 1.0)
        return uc * uc * (3.0 - 2.0 * uc)

    def _infer_four_point_root_rot(
        self,
        lh_p: np.ndarray,
        rh_p: np.ndarray,
        lf_p: np.ndarray,
        lf_q: np.ndarray,
        rf_p: np.ndarray,
        rf_q: np.ndarray,
        *,
        update_state: bool = True,
    ) -> np.ndarray:
        """Infer upright human pelvis quaternion causally from hands and feet alone (no pelvis tracker).

        Primary yaw comes from the horizontal projection of both foot forward axes (weighting the lower /
        stance foot higher when the other foot is lifted). A smooth secondary cue from uncrossed hand
        separation ``cross(left_hand - right_hand, +z)`` is blended in when hands are wide and agree with
        foot facing. Pitch and roll stay upright in the robot zero-pose convention.
        """
        r_lf_w = _quat_to_rmat_np(lf_q) @ self._rot_offsets[self._left_foot_rot_idx]
        r_rf_w = _quat_to_rmat_np(rf_q) @ self._rot_offsets[self._right_foot_rot_idx]
        f_lf_raw = (r_lf_w @ self._fwd_zero_3d)[:2]
        f_rf_raw = (r_rf_w @ self._fwd_zero_3d)[:2]
        n_lf = float(np.linalg.norm(f_lf_raw))
        n_rf = float(np.linalg.norm(f_rf_raw))

        min_fz = min(float(lf_p[2]), float(rf_p[2]))
        w_lf = 1.0 - 0.65 * self._smoothstep01((float(lf_p[2]) - min_fz - 0.04) / 0.16)
        w_rf = 1.0 - 0.65 * self._smoothstep01((float(rf_p[2]) - min_fz - 0.04) / 0.16)

        foot_fwd = np.zeros(2, dtype=np.float64)
        if n_lf > 1e-4:
            foot_fwd += w_lf * (f_lf_raw / n_lf)
        if n_rf > 1e-4:
            foot_fwd += w_rf * (f_rf_raw / n_rf)
        n_foot = float(np.linalg.norm(foot_fwd))
        if n_foot > 1e-4:
            foot_dir = foot_fwd / n_foot
        else:
            foot_dir = self._prev_four_point_fwd.copy()

        lr = lh_p - rh_p
        hand_fwd = np.array([lr[1], -lr[0]], dtype=np.float64)
        n_hand = float(np.linalg.norm(hand_fwd))
        fwd = foot_dir
        if n_hand > 1e-4:
            hand_dir = hand_fwd / n_hand
            align = float(np.dot(hand_dir, foot_dir))
            w_hand = 0.25 * self._smoothstep01((n_hand - 0.22) / 0.15) * self._smoothstep01((align - 0.15) / 0.35)
            cand = (1.0 - w_hand) * foot_dir + w_hand * hand_dir
            n_cand = float(np.linalg.norm(cand))
            if n_cand > 1e-4:
                fwd = cand / n_cand

        if update_state:
            self._prev_four_point_fwd = fwd.copy()

        dyaw = float(math.atan2(fwd[1], fwd[0])) - self._yaw_zero
        c, s = math.cos(dyaw), math.sin(dyaw)
        r_yaw = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_human = r_yaw @ self._root_zero_human_base
        return _rmat_to_quat_np(r_human)

    def _extract_four_point_inputs(
        self,
        frame: FourPointFrame,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, np.ndarray]:
        cfg = self.config
        m_frames = len(cfg.frames)
        tracker_raw = np.empty((4, 7), dtype=np.float64)
        tracker_raw[0, :3], tracker_raw[0, 3:7] = frame.left_hand.pos, frame.left_hand.quat_wxyz
        tracker_raw[1, :3], tracker_raw[1, 3:7] = frame.right_hand.pos, frame.right_hand.quat_wxyz
        tracker_raw[2, :3], tracker_raw[2, 3:7] = frame.left_foot.pos, frame.left_foot.quat_wxyz
        tracker_raw[3, :3], tracker_raw[3, 3:7] = frame.right_foot.pos, frame.right_foot.quat_wxyz
        if self._pos_gate is not None:
            tracker_raw[:, :3] = self._pos_gate.step(tracker_raw[:, :3], dt)

        if frame.root_rot is not None:
            gated = self._rot_gate.step(np.vstack([tracker_raw[:, 3:7], frame.root_rot]), dt)
            tracker_raw[:, 3:7] = gated[:4]
            tracker_filt = self._filter_trackers(tracker_raw, dt)
            root_rot_filt = self._root_rot_filter.step(gated[4], dt)
        else:
            tracker_raw[:, 3:7] = self._rot_gate.step(tracker_raw[:, 3:7], dt)
            tracker_filt = self._filter_trackers(tracker_raw, dt)
            self._root_rot_filter.reset()
            root_rot_filt = self._infer_four_point_root_rot(
                tracker_filt[0, :3],
                tracker_filt[1, :3],
                tracker_filt[2, :3],
                tracker_filt[2, 3:7],
                tracker_filt[3, :3],
                tracker_filt[3, 3:7],
                update_state=True,
            )

        lh_p, lh_q = tracker_filt[0, :3], tracker_filt[0, 3:7]
        rh_p, rh_q = tracker_filt[1, :3], tracker_filt[1, 3:7]
        lf_p, lf_q = tracker_filt[2, :3], tracker_filt[2, 3:7]
        rf_p, rf_q = tracker_filt[3, :3], tracker_filt[3, 3:7]

        has_root_pos = frame.root_pos is not None
        if has_root_pos:
            assert frame.root_pos is not None
            root_pos = frame.root_pos if self._root_pos_gate is None else self._root_pos_gate.step(frame.root_pos, dt)
            root_pos_filt = self._root_pos_filter.step(root_pos, dt)
        else:
            self._root_pos_filter.reset()
            if self._root_pos_gate is not None:
                self._root_pos_gate.reset()
            root_pos_filt = 0.5 * (lf_p + rf_p)

        pos_h = np.empty((m_frames, 3), dtype=np.float64)
        quat_h = np.empty((m_frames, 4), dtype=np.float64)
        for i, spec in enumerate(cfg.frames):
            if spec.role == "root":
                pos_h[i], quat_h[i] = root_pos_filt, root_rot_filt
            elif spec.role == "left_hand":
                pos_h[i], quat_h[i] = lh_p, lh_q
            elif spec.role == "right_hand":
                pos_h[i], quat_h[i] = rh_p, rh_q
            elif spec.role == "left_foot":
                pos_h[i], quat_h[i] = lf_p, lf_q
            elif spec.role == "right_foot":
                pos_h[i], quat_h[i] = rf_p, rf_q
            else:
                pos_h[i], quat_h[i] = root_pos_filt, root_rot_filt

        chest_dummy = np.concatenate([root_pos_filt, root_rot_filt])
        foot_pos_h = np.stack([lf_p, rf_p], axis=0)
        return pos_h, quat_h, root_pos_filt, chest_dummy, root_rot_filt, has_root_pos, foot_pos_h

    def _causal_contact_weights(self, foot_pos_h: np.ndarray, dt: float) -> np.ndarray:
        if not self._has_stance_lock:
            return np.zeros(2, dtype=np.float64)
        cl = self.config.base_config.contact_lock
        ankle_ref = self.calibration.human_ankle_height or (self._robot_ankle_z / self.calibration.leg_scale)
        floor_thresh = self.calibration.human_floor_z + ankle_ref + cl.height_margin
        if self._prev_foot_pos is None:
            speed = np.zeros(2, dtype=np.float64)
        else:
            speed = np.linalg.norm(foot_pos_h - self._prev_foot_pos, axis=-1) / dt
        self._prev_foot_pos = foot_pos_h.copy()
        in_contact = ((foot_pos_h[:, 2] <= floor_thresh) & (speed <= cl.speed_thresh)).astype(np.float64)
        alpha = min(1.0, dt * 15.0)
        self._contact_ema = (1.0 - alpha) * self._contact_ema + alpha * in_contact
        return self._contact_ema.copy()

    def step(
        self,
        frame: FullBodyFrame | FivePointFrame | FourPointFrame,
        dt: float | None = None,
    ) -> LocomotionStepResult:
        if not self._is_compiled:
            self.warmup()

        t_start = time.perf_counter()

        if dt is not None:
            if dt <= 0.0 or not math.isfinite(dt):
                raise ValueError(f"dt must be finite and > 0, got {dt}")
            step_dt = float(dt)
        elif (
            frame.timestamp is not None
            and self._prev_timestamp is not None
            and frame.timestamp > self._prev_timestamp
        ):
            step_dt = float(frame.timestamp - self._prev_timestamp)
        else:
            step_dt = 1.0 / self.config.fps

        if frame.timestamp is not None:
            ts = float(frame.timestamp)
            if self._prev_timestamp is None or ts > self._prev_timestamp:
                self._prev_timestamp = ts
        step_dt = min(step_dt, self.config.max_step_dt)

        mode = self.config.mode
        is_four_point = mode == "four_point"
        is_sparse = mode in ("five_point", "four_point")
        if mode == "full":
            if not isinstance(frame, FullBodyFrame):
                raise TypeError("LocomotionTeleopRetargeter in mode='full' requires FullBodyFrame inputs")
            pos_h, quat_h, anchor_h, chest_pose_h, raw_root_q, has_rp, foot_pos_h = self._extract_full_inputs(
                frame, step_dt
            )
        elif mode == "five_point":
            fp_frame = self._full_to_five_point(frame) if isinstance(frame, FullBodyFrame) else frame
            if not isinstance(fp_frame, FivePointFrame):
                raise TypeError("LocomotionTeleopRetargeter in mode='five_point' requires FullBodyFrame or FivePointFrame")
            pos_h, quat_h, anchor_h, chest_pose_h, raw_root_q, has_rp, foot_pos_h = self._extract_five_point_inputs(
                fp_frame, step_dt
            )
        else:
            if isinstance(frame, FullBodyFrame):
                four_frame = self._full_to_four_point(frame)
            elif isinstance(frame, FivePointFrame):
                four_frame = FourPointFrame(
                    left_hand=frame.left_hand,
                    right_hand=frame.right_hand,
                    left_foot=frame.left_foot,
                    right_foot=frame.right_foot,
                    root_rot=frame.root_rot,
                    root_pos=frame.root_pos,
                    timestamp=frame.timestamp,
                )
            elif isinstance(frame, FourPointFrame):
                four_frame = frame
            else:
                raise TypeError(
                    "LocomotionTeleopRetargeter in mode='four_point' requires FullBodyFrame, FivePointFrame, or FourPointFrame"
                )
            pos_h, quat_h, anchor_h, chest_pose_h, raw_root_q, has_rp, foot_pos_h = self._extract_four_point_inputs(
                four_frame, step_dt
            )

        contact_w = np.ascontiguousarray(self._causal_contact_weights(foot_pos_h, step_dt), dtype=np.float64)
        cal = self.calibration
        cal_vec = np.array([cal.leg_scale, cal.upper_scale, cal.floor_dz, cal.human_floor_z], dtype=np.float64)
        delta_spine = np.ascontiguousarray(
            self._spine_offset_robot if cal.spine_offset_robot is None else cal.spine_offset_robot,
            dtype=np.float64,
        )
        r2hc = np.ascontiguousarray(self._root_to_hip_center(), dtype=np.float64)
        flags_dt = np.array(
            [1.0 if has_rp else 0.0, 1.0 if is_sparse else 0.0, step_dt, 1.0 if is_four_point else 0.0],
            dtype=np.float64,
        )
        pos_h_c = np.ascontiguousarray(pos_h, dtype=np.float64)
        quat_h_c = np.ascontiguousarray(quat_h, dtype=np.float64)
        anchor_h_c = np.ascontiguousarray(anchor_h, dtype=np.float64)
        chest_c = np.ascontiguousarray(chest_pose_h, dtype=np.float64)
        root_q_c = np.ascontiguousarray(raw_root_q, dtype=np.float64)

        if self._kernel_state is None:
            if self._explicit_q0:
                self._kernel_state = self._make_kernel_state(self._q_prev)
            else:
                self._kernel_state = self._compiled_init(
                    pos_h_c,
                    quat_h_c,
                    anchor_h_c,
                    chest_c,
                    root_q_c,
                    cal_vec,
                    delta_spine,
                    r2hc,
                    flags_dt,
                    contact_w,
                )
                self._q_prev = np.asarray(self._kernel_state.q, dtype=np.float64)

        next_state, ee_pos, ee_quat, ee_pos_err, ee_rot_err, qp_conv = self._compiled_step(
            self._kernel_state,
            pos_h_c,
            quat_h_c,
            anchor_h_c,
            chest_c,
            root_q_c,
            cal_vec,
            delta_spine,
            r2hc,
            flags_dt,
            contact_w,
        )
        self._kernel_state = next_state

        q_np = np.asarray(next_state.q, dtype=np.float64)
        ee_pos_np = np.asarray(ee_pos, dtype=np.float64)
        ee_quat_np = np.asarray(ee_quat, dtype=np.float64)
        ee_pos_err_np = np.asarray(ee_pos_err, dtype=np.float64)
        ee_rot_err_np = np.asarray(ee_rot_err, dtype=np.float64)
        qp_conv_bool = bool(qp_conv)

        joint_vel = (q_np[7:] - self._q_prev[7:]) / step_dt
        self._q_prev = q_np

        ee_poses = {role: Pose(ee_pos_np[i], ee_quat_np[i]) for i, role in enumerate(_EE_ROLES)}
        ee_pos_error_m = {role: float(ee_pos_err_np[i]) for i, role in enumerate(_EE_ROLES)}
        ee_rot_error_deg = {role: float(ee_rot_err_np[i]) for i, role in enumerate(_EE_ROLES)}
        converged = bool(
            qp_conv_bool
            and np.all(ee_pos_err_np <= self.config.ee_pos_tol_m)
            and np.all(ee_rot_err_np <= self.config.ee_rot_tol_deg)
        )

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        self._latencies_ms.append(latency_ms)
        idx = self._step_index
        self._step_index += 1

        return LocomotionStepResult(
            q=q_np,
            joint_vel=joint_vel,
            ee_poses=ee_poses,
            ee_pos_error_m=ee_pos_error_m,
            ee_rot_error_deg=ee_rot_error_deg,
            latency_ms=latency_ms,
            converged=converged,
            step_index=idx,
        )

    def retarget_stream(
        self,
        frames: Sequence[FullBodyFrame | FivePointFrame | FourPointFrame],
        dt: float | None = None,
    ) -> LocomotionResult:
        fps_eff = (1.0 / float(dt)) if (dt is not None and dt > 0.0) else float(self.config.fps)
        self.reset()
        if len(frames) == 0:
            q_empty = np.zeros((0, self._robot.nq), dtype=np.float64)
            stats = self.latency_stats()
            return LocomotionResult(
                robot=self.config.robot,
                fps=fps_eff,
                q=q_empty,
                joint_names=list(self._model.joint_names),
                root_link=self.config.robot_config.root_link,
                timing={"compile_s": stats.compile_s, "solve_s": 0.0, "frames": 0.0, "fps": 0.0},
                meta={
                    "mode": self.config.mode,
                    "human_model": self.config.human_model,
                    "config": self.config.base_config.path or self.config.base_config.name,
                    "clip_params": {
                        "leg_scale": float(self.calibration.leg_scale),
                        "upper_scale": float(self.calibration.upper_scale),
                        "floor_dz": float(self.calibration.floor_dz),
                    },
                },
            )

        if not self._is_compiled:
            self.warmup()

        t0 = time.perf_counter()
        results = [self.step(f, dt=dt) for f in frames]
        solve_s = max(time.perf_counter() - t0, 1e-12)
        q_arr = np.stack([r.q for r in results], axis=0)
        stats = self.latency_stats()

        return LocomotionResult(
            robot=self.config.robot,
            fps=fps_eff,
            q=q_arr,
            joint_names=list(self._model.joint_names),
            root_link=self.config.robot_config.root_link,
            timing={
                "compile_s": stats.compile_s,
                "solve_s": solve_s,
                "frames": float(len(results)),
                "fps": len(results) / solve_s,
                "mean_ms": stats.mean_ms,
                "p50_ms": stats.p50_ms,
                "p95_ms": stats.p95_ms,
                "hz": stats.hz,
            },
            meta={
                "mode": self.config.mode,
                "human_model": self.config.human_model,
                "config": self.config.base_config.path or self.config.base_config.name,
                "clip_params": {
                    "leg_scale": float(self.calibration.leg_scale),
                    "upper_scale": float(self.calibration.upper_scale),
                    "floor_dz": float(self.calibration.floor_dz),
                },
            },
        )

    def latency_stats(self) -> LatencyStats:
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=self._compile_s)


__all__ = [
    "LocomotionTeleopRetargeter",
    "NullspacePostureTask",
    "OffsetFrameTask",
]
