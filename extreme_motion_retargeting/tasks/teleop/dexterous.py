"""Strictly causal single-frame streaming retargeter for dexterous robot hands."""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.human.hand import PAD_NORMAL_RADIUS, palm_frames_from_keypoints
from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path
from extreme_motion_retargeting.human.regions import (
    BONES,
    FINGER_KEYPOINTS,
    FINGER_REGIONS,
    FINGERS,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    REGION_BOUNDS,
    TIP_KEYPOINTS,
    WRIST,
)
from extreme_motion_retargeting.paths import REPO_ROOT
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS
from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env
from extreme_motion_retargeting.tasks.dexterous.bimanual import LEFT_NEGATED_JOINTS, ROBOT_LOCAL_MIRROR, _segment_distance
from extreme_motion_retargeting.tasks.dexterous.init import FUSED_HINGE, LONG_FINGERS, fused_rest_bends
from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap, default_thumb_map, thumb_joint_indices
from extreme_motion_retargeting.tasks.teleop.config import SHIPPED_DEXTEROUS_ROBOTS, DexterousTeleopConfig
from extreme_motion_retargeting.tasks.teleop.filters import (
    CausalCVKalmanFilter,
    CausalJointLimiter,
    CausalPositionGate,
    CausalSO3ESKF,
    CausalSO3Filter,
    OneEuroFilter,
    quat_slerp_step,
)
from extreme_motion_retargeting.tasks.teleop.types import (
    CalibrationData,
    DexterousStepResult,
    HandInputMode,
    HandSide,
    HandTeleopFrame,
    LatencyStats,
    Pose,
)

configure_jax_env()

_MM = 1000.0
_SQRT_HALF = math.sqrt(0.5)
_PALM_MAX_PTS = 128
_PALM_CANDS = 8
_PAIR_INDICES = tuple((i, j) for i in range(5) for j in range(i + 1, 5))
_THUMB_BONE_INDICES = (1, 2, 3)
_MAX_STREAM_DT = 0.1
# Weights of the acceleration rows (per mm, per rad, per rad): each step is pulled toward the constant-velocity
# prediction of the last two commands (wrist translation, wrist rotation, joints). Without them only the joint
# limiter's acceleration box bounds a step's change of velocity; a solve that wants more than the box lands on
# its far side every frame, and the command oscillates bang-bang between the box's two ends (period 2, amplitude
# a_cap dt^2) even on a smooth input.
_ACC_W_T, _ACC_W_R, _ACC_W_J = 8.0, 60.0, 600.0
_JOINT_STOP_RAD = 0.085
# Finger-finger self rows: one hinge row per capsule pair. False: one row per finger pair, on the pair's closest
# capsules; neighbouring fingers sit within the clearance on most frames, the closest capsule pair hops as the
# fingers curl, the row's point and direction jump with it, and the joints twitch (SHARPA Wave on a fast GRAB
# clip: 9.2 -> 2.1 one-frame twitches per 100 frames, 22.6 -> 3.5 zigzags; self-penetration and tip error unchanged).
_SELF_ROWS_ALL = True
_DIP_KEYPOINTS = tuple(FINGER_KEYPOINTS[f][2] for f in FINGERS)
_BASE_KEYPOINTS = tuple(FINGER_KEYPOINTS[f][0] for f in FINGERS)
_PROX_NEXT_KEYPOINTS = tuple(FINGER_KEYPOINTS[f][1] for f in FINGERS)


def _farthest_point_indices(points: np.ndarray, k: int) -> np.ndarray:
    n = len(points)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    center = points.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(points - center, axis=1)))
    selected = [first]
    dist = np.linalg.norm(points - points[first], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(dist))
        selected.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(points - points[nxt], axis=1))
    return np.asarray(selected, dtype=np.int64)


def _kinematic_normals_np(kp: np.ndarray) -> np.ndarray:
    w_h = palm_frames_from_keypoints(kp)
    f_palm = w_h[:, 0]
    a_ulnar = w_h[:, 1]
    p_palmar = w_h[:, 2]

    e_dist = kp[list(TIP_KEYPOINTS)] - kp[list(_DIP_KEYPOINTS)]
    e_dist = e_dist / np.maximum(np.linalg.norm(e_dist, axis=-1, keepdims=True), 1e-12)
    e_prox = kp[list(_PROX_NEXT_KEYPOINTS)] - kp[list(_BASE_KEYPOINTS)]
    e_prox = e_prox / np.maximum(np.linalg.norm(e_prox, axis=-1, keepdims=True), 1e-12)

    u_opp = 0.80 * a_ulnar + 0.60 * p_palmar
    u_opp = u_opp - np.dot(u_opp, e_dist[0]) * e_dist[0]
    u_opp = u_opp / max(float(np.linalg.norm(u_opp)), 1e-12)

    bend = e_dist[0] - e_prox[0]
    bend = bend - np.dot(bend, e_dist[0]) * e_dist[0]
    bend_norm = float(np.linalg.norm(bend))
    bend_unit = bend / max(bend_norm, 1e-12)
    if np.dot(bend_unit, u_opp) < 0.0:
        bend_unit = -bend_unit
    w_b = float(np.clip((bend_norm - 0.25) / 0.35, 0.0, 1.0))
    n_thumb = (1.0 - 0.5 * w_b) * u_opp + 0.5 * w_b * bend_unit
    n_thumb = n_thumb / max(float(np.linalg.norm(n_thumb)), 1e-12)

    normals = np.empty((5, 3), dtype=np.float64)
    normals[0] = n_thumb
    for idx in range(1, 5):
        ep = e_prox[idx]
        proj = ep - np.dot(ep, p_palmar) * p_palmar
        proj_n = float(np.linalg.norm(proj))
        f_i = proj / proj_n if proj_n > 0.3 else f_palm
        r_i = -np.cross(p_palmar, f_i)
        n_i = np.cross(r_i, e_dist[idx])
        normals[idx] = n_i / max(float(np.linalg.norm(n_i)), 1e-12)
    return normals


def _pulp_from_keypoints_np(kp: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Pad centres from 21 keypoints (design note 4.1.2).

    A keypoint fingertip is the nail end, 8-16 mm from the pad that touches things (GRAB). The pad
    centre is taken at the middle of the distal phalanx, 0.42 of its length out along the palmar
    normal.
    """
    tip = kp[list(TIP_KEYPOINTS)]
    dip = kp[list(_DIP_KEYPOINTS)]
    length = np.linalg.norm(tip - dip, axis=-1, keepdims=True)
    return 0.5 * (tip + dip) + 0.42 * length * normals


def _finger_lengths_np(kp: np.ndarray) -> np.ndarray:
    """Knuckle -> PIP -> DIP -> keypoint tip length of each finger.

    Measured to the tip although the robot's ends at its pad: the smaller scale lands the robot pads
    where the human pads are (GRAB, free space: 9-13 mm contact error, against 21-26 mm when measured
    to the pad).
    """
    ids = np.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])
    return np.linalg.norm(np.diff(kp[ids], axis=1), axis=-1).sum(axis=1)


def _check_palm(kp: np.ndarray) -> None:
    """Reject keypoints without a palm frame (e.g. a lost track sent as zeros) before any state changes."""
    f = kp[MIDDLE_MCP] - kp[WRIST]
    a = kp[PINKY_MCP] - kp[INDEX_MCP]
    f_len = float(np.linalg.norm(f))
    if f_len < 0.005 or float(np.linalg.norm(np.cross(f / max(f_len, 1e-12), a))) < 0.005:
        raise ValueError("keypoints have no palm frame (wrist, index/middle/pinky knuckles collapsed); frame skipped")


def _aa_nearest_np(w: np.ndarray, w_ref: np.ndarray) -> np.ndarray:
    th2 = float(np.dot(w, w))
    if th2 < 1e-12:
        r_ref = float(np.linalg.norm(w_ref))
        if r_ref > 1e-9:
            k0 = round(r_ref / (2.0 * math.pi))
            return (2.0 * math.pi * k0 / r_ref) * w_ref
        return w.copy()
    th = math.sqrt(th2)
    u = w / th
    k = round((float(np.dot(u, w_ref)) - th) / (2.0 * math.pi))
    return u * (th + 2.0 * math.pi * k)


def _braking_box(lim: CausalJointLimiter, dt: float, v_cap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions reachable next step under the limiter's speed/acceleration caps.

    Near a position limit the speed toward it is also capped so that ``acc_max`` can still stop the
    motion at the limit whatever the later step lengths (``v dt + v^2 / (2 acc) <= room``); otherwise
    the limit clamp stops it in one step, an acceleration spike.
    """
    assert lim._q is not None and lim._v is not None
    q, v = lim._q, lim._v
    v_lo, v_hi = -v_cap, v_cap.copy()
    if lim.acc_max is not None:
        acc = np.broadcast_to(lim.acc_max, q.shape)
        dv = acc * dt
        v_lo = np.maximum(v - dv, v_lo)
        v_hi = np.minimum(v + dv, v_hi)
        if lim.q_max is not None and lim.q_min is not None:
            room_hi = np.maximum(np.broadcast_to(lim.q_max, q.shape) - q, 0.0)
            room_lo = np.maximum(q - np.broadcast_to(lim.q_min, q.shape), 0.0)
            v_hi = np.minimum(v_hi, np.sqrt(2.0 * acc * room_hi + dv * dv) - dv)
            v_lo = np.maximum(v_lo, dv - np.sqrt(2.0 * acc * room_lo + dv * dv))
            v_lo = np.minimum(v_lo, v_hi)
    lo = lim._clamp_pos(q + v_lo * dt)
    hi = lim._clamp_pos(q + v_hi * dt)
    return lo, np.maximum(hi, lo)


def _predict_command(hist: Sequence[tuple[np.ndarray, float]], dt: float, nq: int) -> tuple[np.ndarray, float]:
    """Constant-velocity extrapolation of the last two commanded solver-frame states ``(x, dt)`` by ``dt``.

    ``x`` is ``[t(3), quat wxyz(4), theta]``; the rotation is extrapolated by its body-frame increment. Returns the
    prediction and 1.0, or zeros and 0.0 with fewer than two commands since the last reset.
    """
    if len(hist) < 2:
        return np.zeros(nq, dtype=np.float64), 0.0
    (x0, _), (x1, dt1) = hist[-2], hist[-1]
    ratio = dt / max(dt1, 1e-9)
    x_pred = x1 + ratio * (x1 - x0)
    r0 = Rotation.from_quat(x0[3:7], scalar_first=True)
    r1 = Rotation.from_quat(x1[3:7], scalar_first=True)
    r_pred = r1 * Rotation.from_rotvec(ratio * (r0.inv() * r1).as_rotvec())
    x_pred[3:7] = r_pred.as_quat(scalar_first=True)
    return x_pred, 1.0


class TeleopKernelState(NamedTuple):
    """Per-hand state carried from one step of the dexterous teleop kernel to the next."""
    x: np.ndarray
    q_init_prev: np.ndarray
    ws_x: np.ndarray
    ws_z: np.ndarray
    finger_scale: np.ndarray
    frame_idx: np.ndarray
    omega_out: np.ndarray


class TeleopKernelInput(NamedTuple):
    """Per-step inputs of the dexterous teleop kernel."""
    kp: np.ndarray
    pulp: np.ndarray
    normals: np.ndarray
    is_left: np.ndarray
    explicit_reset: np.ndarray
    jump_reset: np.ndarray
    pos_jump_thresh: np.ndarray
    rot_jump_cos: np.ndarray
    k_steady: np.ndarray
    k_first: np.ndarray
    locked_scale: np.ndarray
    scale_locked: np.ndarray
    lo_t: np.ndarray
    hi_t: np.ndarray
    lo_th: np.ndarray
    hi_th: np.ndarray
    oh_p0: np.ndarray
    oh_p1: np.ndarray
    oh_r: np.ndarray
    has_oh: np.ndarray
    x_pred: np.ndarray | None = None
    has_pred: np.ndarray | None = None


@dataclass(frozen=True)
class _MeshApexMap:
    apex_indices: np.ndarray
    normal_weights: np.ndarray


def teleop_unsupported_reason(robot: str) -> str | None:
    """Why ``robot`` cannot be teleoperated (None when it can): a hand whose passive joints follow polynomial
    couplings (``RobotConfig.joint_coupling``, e.g. the RP Hand), which the streaming kinematics, built on linear
    URDF mimic laws, cannot move. Such a hand is retargeted offline only."""
    from extreme_motion_retargeting.robots.config import RobotConfig

    rcfg = RobotConfig.load(robot)
    poly = sorted(n for n, c in rcfg.joint_coupling.items() if any(float(v) != 0.0 for v in c.polycoef[2:]))
    if not poly:
        return None
    return (f"{rcfg.name}: polynomial joint couplings are not supported by teleop ({', '.join(poly)} follow "
            "quadratic laws; the streaming kinematics move followers by linear URDF mimic laws only). This hand "
            "is offline-only: retarget its motions with scripts/retarget/dexterous.py, or teleoperate one of "
            f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)}.")


class DexterousTeleopRetargeter:
    """Strictly causal, object-mesh-free single-frame streaming retargeter for dexterous robot hands.

    ``mano_flat_hand_mean``: the convention of MANO frames (``HandTeleopFrame.mano_pose``): True when the hand
    pose is relative to the flat hand (GRAB, ARCTIC and OakInk2 store theirs so), False (the default, the
    MANO / smplx default) when it is relative to MANO's mean hand pose. A frame in the other convention is
    off by MANO's mean pose (several cm at the fingertips)."""

    config: DexterousTeleopConfig
    calibration: CalibrationData

    def __init__(
        self,
        robot: str | DexterousTeleopConfig = "sharpa_wave",
        config: DexterousTeleopConfig | None = None,
        *,
        side: HandSide = "right",
        bimanual: bool = False,
        input_mode: HandInputMode = "keypoints",
        calibration: CalibrationData | None = None,
        warmup: bool = False,
        mano_flat_hand_mean: bool = False,
        **overrides: Any,
    ) -> None:
        import torch

        from extreme_motion_retargeting.robots import RobotHand
        from extreme_motion_retargeting.solvers.jax_setup import enable_x64

        enable_x64()

        if isinstance(robot, DexterousTeleopConfig):
            cfg = robot.replace(**overrides) if overrides else robot
        elif config is not None:
            cfg = config.replace(**overrides) if overrides else config
        else:
            cfg = DexterousTeleopConfig.from_robot(
                robot,
                side=side,
                bimanual=bimanual,
                input_mode=input_mode,
                **overrides,
            )
        self.config = cfg

        self._robot_hand = RobotHand.from_config(cfg.robot, dtype=torch.float64, device="cpu")
        rh = self._robot_hand
        kin = rh.kinematics
        nonlinear = sorted(j for j, (_, law) in rh.joint_coupling.items() if len(law) > 2 and any(law[2:]))
        if nonlinear:  # the streaming FK copies linear URDF mimic laws only
            raise ValueError(teleop_unsupported_reason(cfg.robot)
                             or f"{cfg.robot}: polynomial joint couplings are not supported by teleop: {nonlinear}")
        self._mano_flat_hand_mean = bool(mano_flat_hand_mean)

        self._nj = int(rh.n_joints)
        self._nv = 6 + self._nj
        self._nq = 7 + self._nj
        self._num_caps = int(len(rh.capsules))

        p_rest = rh.link_poses(torch.zeros((1, rh.dof), dtype=torch.float64))[0].detach().cpu().numpy()
        li = rh.link_index
        klinks = cfg.keypoint_map.links
        mid_pts_r = np.stack([p_rest[li[klinks[k]], :3, 3] for k in (0, 9, 10, 11, 12)], axis=0)
        self._robot_mid_ray_len = float(np.sum(np.linalg.norm(np.diff(mid_pts_r, axis=0), axis=-1)))

        tactile_local = np.zeros((5, 3), dtype=np.float64)
        pad_depth = np.zeros(5, dtype=np.float64)
        for f_i in range(5):
            pad_idx = int(rh.tip_pad_index[f_i])
            mask = (rh.pad_valid[pad_idx] & rh.pad_palmar_mask[pad_idx] & rh.pad_tactile_mask[pad_idx]).cpu().numpy()
            if not mask.any():
                mask = (rh.pad_valid[pad_idx] & rh.pad_tactile_mask[pad_idx]).cpu().numpy()
            pts = rh.pad_points_local[pad_idx].detach().cpu().numpy()
            tactile_local[f_i] = pts[mask].mean(axis=0) if mask.any() else rh.apex_local[f_i].detach().cpu().numpy()
            if mask.any():
                pad_depth[f_i] = np.linalg.norm(pts[mask] - tactile_local[f_i], axis=-1).min()
        self._tactile_local = tactile_local
        self._pad_depth = pad_depth
        self._tactile_link = rh.tip_link_index.detach().cpu().numpy().astype(np.int64)

        knuckle_rest_r = np.zeros((5, 3), dtype=np.float64)
        finger_len_r = np.zeros(5, dtype=np.float64)
        for f_i, fname in enumerate(FINGERS):
            fspec = rh.config.fingers[fname]
            # Segment origins (proximal, middle, distal; a fused finger has no middle) and the pad point.
            pts = [p_rest[li[fspec.segment_links[seg]], :3, 3] for seg in fspec.segments]
            l_dist = li[fspec.segment_links["distal"]]
            pts.append(p_rest[l_dist, :3, :3] @ tactile_local[f_i] + pts[-1])
            knuckle_rest_r[f_i] = pts[0] - p_rest[0, :3, 3]
            finger_len_r[f_i] = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:], strict=True))
        self._knuckle_rest_r = knuckle_rest_r
        self._finger_len_r = finger_len_r

        if cfg.thumb_map_path is not None:
            tp = Path(cfg.thumb_map_path)
            tmap = ThumbAffineMap.load(tp if tp.is_absolute() else REPO_ROOT / tp)
        else:
            tmap = default_thumb_map(rh)
        self._thumb_map = tmap

        self._q_lower = rh.q_lower.detach().cpu().numpy().copy()
        self._q_upper = rh.q_upper.detach().cpu().numpy().copy()
        left_sign = np.ones(self._nj, dtype=np.float64)
        for jname in LEFT_NEGATED_JOINTS.get(cfg.robot, ()):
            left_sign[rh.joint_index[jname]] = -1.0
        self._left_joint_sign = left_sign
        self._robot_local_mirror = ROBOT_LOCAL_MIRROR.get(cfg.robot, np.diag([1.0, -1.0, 1.0])).astype(np.float64)

        self._calibration_explicit = calibration is not None
        self.calibration = calibration or CalibrationData(leg_scale=1.0, upper_scale=1.0, floor_dz=0.0, hand_scale=1.0)
        self._locked_finger_scale = np.full(5, self.calibration.hand_scale, dtype=np.float64)
        self._scale_locked = bool(calibration is not None and abs(calibration.hand_scale - 1.0) > 1e-9)

        self._mano_adapters: dict[str, Any] = {}
        self._mesh_apex_cache: dict[tuple[int, str], _MeshApexMap] = {}
        self._compile_s: float = 0.0
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self._step_index: int = 0

        self._step_jit, self._n_ineq = self._build_kernel()
        self._state: dict[HandSide, TeleopKernelState] = {}
        self._wrist_pos_filters: dict[HandSide, OneEuroFilter | CausalCVKalmanFilter] = {}
        self._rel_kp_filters: dict[HandSide, OneEuroFilter | CausalCVKalmanFilter] = {}
        self._wrist_rot_filters: dict[HandSide, CausalSO3Filter | CausalSO3ESKF] = {}
        self._kp_gates: dict[HandSide, CausalPositionGate | None] = {}
        self._joint_limiters: dict[HandSide, CausalJointLimiter] = {}
        self._wrist_limiters: dict[HandSide, CausalJointLimiter] = {}
        self._prev_raw_kp: dict[HandSide, np.ndarray | None] = {"right": None, "left": None}
        self._prev_raw_palm: dict[HandSide, np.ndarray | None] = {"right": None, "left": None}
        self._prev_wrist_quat: dict[HandSide, np.ndarray | None] = {"right": None, "left": None}
        self._prev_omega_cmd: dict[HandSide, np.ndarray | None] = {"right": None, "left": None}
        self._prev_target_wrist: dict[HandSide, np.ndarray | None] = {"right": None, "left": None}
        self._recovering_jump: dict[HandSide, int] = {"right": 0, "left": 0}
        self._last_world_caps: dict[HandSide, tuple[np.ndarray, np.ndarray] | None] = {"right": None, "left": None}
        self._last_timestamp: dict[HandSide, float | None] = {"right": None, "left": None}
        self._cmd_hist: dict[HandSide, list[tuple[np.ndarray, float]]] = {"right": [], "left": []}
        self._cap_radii = rh.capsule_radius.detach().cpu().numpy().copy()

        self._kin_parents = kin._parent.tolist()
        self._kin_origin = kin._origin.detach().cpu().numpy().copy()
        self._kin_axis = kin._axis.detach().cpu().numpy().copy()
        self._kin_src = kin._src.detach().cpu().numpy().copy()
        self._kin_mult = kin._mult.detach().cpu().numpy().copy()
        self._kin_offset = kin._offset.detach().cpu().numpy().copy()
        self._kin_kind = kin._kind.detach().cpu().numpy().copy()
        self._cap_link = rh.capsule_link_index.detach().cpu().numpy().copy()
        self._cap_p0 = rh.capsule_p0.detach().cpu().numpy().copy()
        self._cap_p1 = rh.capsule_p1.detach().cpu().numpy().copy()

        self.reset()
        if warmup:
            self.warmup()

    def _make_initial_state(self) -> TeleopKernelState:
        x0 = np.zeros(self._nq, dtype=np.float64)
        x0[3] = 1.0
        x0[7:] = np.clip(0.0, self._q_lower, self._q_upper)
        q_init0 = np.zeros(self._nv, dtype=np.float64)
        q_init0[6:] = x0[7:]
        return TeleopKernelState(
            x=x0,
            q_init_prev=q_init0,
            ws_x=np.zeros(self._nv, dtype=np.float64),
            ws_z=np.zeros(self._n_ineq, dtype=np.float64),
            finger_scale=self._locked_finger_scale.copy(),
            frame_idx=np.asarray(0, dtype=np.int32),
            omega_out=np.zeros(3, dtype=np.float64),
        )

    def _make_side_filters(self, side: HandSide) -> None:
        cfg = self.config
        kf = cfg.input_kalman
        dz = cfg.input_kp_deadzone_m
        dz_cm = None if dz is None else (100.0 * dz[0], 100.0 * dz[1])
        dz_mm = None if dz is None else (_MM * dz[0], _MM * dz[1])
        if kf is None:
            # ``input_kp_beta`` is per cm/s (the wrist filter's unit). One-Euro's beta is not scale invariant, so the
            # wrist-relative keypoints, filtered in mm, take it divided by 10: the same speed then opens both filters
            # equally (with the raw value the finger filter opened 10x sooner and passed the keypoint noise through).
            self._wrist_pos_filters[side] = OneEuroFilter(
                cfg.input_kp_min_cutoff_hz,
                cfg.input_kp_beta,
                isotropic=cfg.input_kp_isotropic,
                deadzone=dz_cm,
            )
            self._rel_kp_filters[side] = OneEuroFilter(
                cfg.input_kp_min_cutoff_hz,
                cfg.input_kp_beta * 100.0 / _MM,
                isotropic=cfg.input_kp_isotropic,
                deadzone=dz_mm,
            )
            self._wrist_rot_filters[side] = CausalSO3Filter(
                cfg.wrist_rot_min_cutoff_hz,
                cfg.wrist_rot_beta,
                deadzone_rad=cfg.wrist_rot_deadzone_rad,
            )
        else:
            self._wrist_pos_filters[side] = CausalCVKalmanFilter(kf.pos_scaled(100.0), deadzone=dz_cm)
            self._rel_kp_filters[side] = CausalCVKalmanFilter(kf.pos_scaled(_MM), deadzone=dz_mm)
            self._wrist_rot_filters[side] = CausalSO3ESKF(kf, deadzone_rad=cfg.wrist_rot_deadzone_rad)
        self._kp_gates[side] = (
            None
            if cfg.input_kp_gate_m is None
            else CausalPositionGate(cfg.input_kp_gate_m, cfg.input_kp_gate_hold_s, cfg.input_kp_gate_speed_gain)
        )

        lo, hi = self._q_lower, self._q_upper
        if side == "left":
            s = self._left_joint_sign
            lo, hi = np.minimum(s * lo, s * hi), np.maximum(s * lo, s * hi)
        self._joint_limiters[side] = CausalJointLimiter(
            vel_max=cfg.vel_cap_theta_rad_s,
            acc_max=cfg.acc_cap_theta_rad_s2,
            q_min=lo,
            q_max=hi,
        )
        self._wrist_limiters[side] = CausalJointLimiter(vel_max=cfg.vel_cap_wrist_m_s, isotropic=True)
        self._prev_raw_kp[side] = None
        self._prev_raw_palm[side] = None
        self._prev_wrist_quat[side] = None
        self._prev_omega_cmd[side] = None
        self._prev_target_wrist[side] = None
        self._recovering_jump[side] = 0
        self._last_world_caps[side] = None
        self._last_timestamp[side] = None
        self._cmd_hist[side] = []

    def reset(self, side: HandSide | None = None) -> None:
        if side is None:
            for s in ("right", "left"):
                self._state[s] = self._make_initial_state()
                self._make_side_filters(s)
            self._latencies_ms.clear()
            self._step_index = 0
            return
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right', 'left', or None, got {side!r}")
        self._state[side] = self._make_initial_state()
        self._make_side_filters(side)

    def calibrate(self, frame: HandTeleopFrame | Sequence[HandTeleopFrame]) -> CalibrationData:
        frames = [frame] if isinstance(frame, HandTeleopFrame) else list(frame)
        if not frames:
            raise ValueError("calibrate requires at least one HandTeleopFrame")

        mid_scales: list[float] = []
        per_finger_scales: list[np.ndarray] = []
        for fr in frames:
            kp, _, _ = self._extract_raw_hand(fr, fr.side)
            l_mid_h = float(np.sum(np.linalg.norm(np.diff(kp[[0, 9, 10, 11, 12]], axis=0), axis=-1)))
            mid_scales.append(float(np.clip(self._robot_mid_ray_len / max(l_mid_h, 1e-6), 0.65, 1.45)))
            f_lens = _finger_lengths_np(kp)
            per_finger_scales.append(np.clip(self._finger_len_r / np.maximum(f_lens, 1e-6), 0.75, 1.65))

        self.calibration = dataclasses.replace(self.calibration, hand_scale=float(np.mean(mid_scales)))
        self._locked_finger_scale = np.mean(per_finger_scales, axis=0).astype(np.float64)
        self._scale_locked = True
        for s in ("right", "left"):
            self._state[s] = self._state[s]._replace(finger_scale=self._locked_finger_scale.copy())
        return self.calibration

    def warmup(self) -> float:
        import jax

        saved_states = {s: self._state[s] for s in ("right", "left")}
        dummy_kp = np.zeros((21, 3), dtype=np.float64)
        for f_i in range(5):
            base_y = 0.04 - 0.02 * f_i
            for s_i in range(4):
                dummy_kp[1 + 4 * f_i + s_i] = [0.06 + 0.025 * (s_i + 1), base_y, 0.0]

        inp = TeleopKernelInput(
            kp=dummy_kp,
            pulp=dummy_kp[list(TIP_KEYPOINTS)],
            normals=np.tile([0.0, 0.0, 1.0], (5, 1)),
            is_left=np.asarray(0.0, dtype=np.float64),
            explicit_reset=np.asarray(1.0, dtype=np.float64),
            jump_reset=np.asarray(0.0, dtype=np.float64),
            pos_jump_thresh=np.asarray(0.05, dtype=np.float64),
            rot_jump_cos=np.asarray(math.cos(0.85), dtype=np.float64),
            k_steady=np.asarray(1, dtype=np.int32),
            k_first=np.asarray(1, dtype=np.int32),
            locked_scale=self._locked_finger_scale.copy(),
            scale_locked=np.asarray(float(self._scale_locked), dtype=np.float64),
            lo_t=np.full(3, -1e3, dtype=np.float64),
            hi_t=np.full(3, 1e3, dtype=np.float64),
            lo_th=self._q_lower.copy(),
            hi_th=self._q_upper.copy(),
            oh_p0=np.zeros((self._num_caps, 3), dtype=np.float64),
            oh_p1=np.zeros((self._num_caps, 3), dtype=np.float64),
            oh_r=self._cap_radii.copy(),
            has_oh=np.asarray(0.0, dtype=np.float64),
            x_pred=np.zeros(self._nq, dtype=np.float64),
            has_pred=np.asarray(0.0, dtype=np.float64),
        )
        t0 = time.perf_counter()
        out = self._step_jit(self._make_initial_state(), inp)
        jax.block_until_ready(out[1])
        elapsed = time.perf_counter() - t0
        if self._compile_s == 0.0:
            self._compile_s = float(elapsed)
        self._state = saved_states
        return self._compile_s

    def latency_stats(self) -> LatencyStats:
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=self._compile_s)

    def _get_mano_adapter(self, side: HandSide) -> Any:
        if side in self._mano_adapters:
            return self._mano_adapters[side]
        try:
            right_path = resolve_mano_path(None)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc} See docs/ASSETS.md for MANO model installation instructions.") from exc
        if side == "right":
            adapter = ManoAdapter(model_dir=right_path, flat_hand_mean=self._mano_flat_hand_mean)
            self._mano_adapters[side] = ("direct", adapter)
            return self._mano_adapters[side]

        left_candidates = [
            right_path.with_name("MANO_LEFT.pkl"),
            right_path.with_name("MANO_LEFT.npz"),
        ]
        left_path = next((c for c in left_candidates if c.is_file()), None)
        if left_path is not None:
            import smplx

            model = smplx.MANO(
                model_path=str(left_path),
                is_rhand=False,
                use_pca=False,
                flat_hand_mean=self._mano_flat_hand_mean,
                ext=left_path.suffix.lstrip("."),
            )
            adapter = ManoAdapter(model=model)
            self._mano_adapters[side] = ("direct", adapter)
            return self._mano_adapters[side]

        raise FileNotFoundError(
            f"MANO left hand model MANO_LEFT.pkl not found next to {right_path}. See docs/ASSETS.md for MANO setup."
        )

    def _extract_mesh_pulp_and_normals(
        self,
        kp: np.ndarray,
        verts: np.ndarray,
        v_nrm: np.ndarray | None,
        side: HandSide,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        kp_c = kp @ MIRROR_X if side == "left" else kp
        verts_c = verts @ MIRROR_X if side == "left" else verts

        if len(verts_c) == 5:
            if v_nrm is None:
                return verts.copy(), None
            return verts.copy(), v_nrm / np.maximum(np.linalg.norm(v_nrm, axis=-1, keepdims=True), 1e-12)

        cache_key = (len(verts_c), side)
        mapping = self._mesh_apex_cache.get(cache_key)
        if mapping is None:
            kin_nrm = _kinematic_normals_np(kp_c)
            apex_ids = np.zeros(5, dtype=np.int64)
            weights = np.zeros((5, len(verts_c)), dtype=np.float64)

            a_pts = kp_c[list(_DIP_KEYPOINTS)]
            b_pts = kp_c[list(TIP_KEYPOINTS)]
            seg_vecs = b_pts - a_pts
            seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=-1), 1e-9)
            seg_axes = seg_vecs / seg_lens[:, None]

            all_dist = np.empty((5, len(verts_c)), dtype=np.float64)
            all_s = np.empty((5, len(verts_c)), dtype=np.float64)
            all_rad = np.empty((5, len(verts_c), 3), dtype=np.float64)
            for f_i in range(5):
                rel = verts_c - a_pts[f_i]
                s_val = rel @ seg_axes[f_i]
                s_clamped = np.clip(s_val, 0.0, seg_lens[f_i])
                rad_vec = rel - s_clamped[:, None] * seg_axes[f_i]
                all_s[f_i] = s_val
                all_rad[f_i] = rad_vec
                all_dist[f_i] = np.linalg.norm(rad_vec, axis=-1)

            nearest_finger = np.argmin(all_dist, axis=0)
            for f_i in range(5):
                L_i = seg_lens[f_i]
                r_vec = all_rad[f_i]
                r_len = np.maximum(all_dist[f_i], 1e-12)
                palmar_cos = (r_vec @ kin_nrm[f_i]) / r_len
                cand = (
                    (nearest_finger == f_i)
                    & (all_s[f_i] >= 0.30 * L_i)
                    & (all_s[f_i] <= 1.05 * L_i)
                    & (all_dist[f_i] <= 0.85 * L_i)
                    & (palmar_cos > 0.2)
                )
                if not np.any(cand):
                    cand = nearest_finger == f_i
                ids = np.flatnonzero(cand)
                heights = verts_c[ids] @ kin_nrm[f_i]
                plateau = ids[heights >= heights.max() - 0.001]
                centroid = verts_c[plateau].mean(axis=0)
                apex_v = int(plateau[np.argmin(np.linalg.norm(verts_c[plateau] - centroid, axis=1))])
                apex_ids[f_i] = apex_v
                d_apex = np.linalg.norm(verts_c[ids] - verts_c[apex_v], axis=-1)
                weights[f_i, ids[d_apex <= PAD_NORMAL_RADIUS]] = 1.0
                weights[f_i, apex_v] = 1.0

            mapping = _MeshApexMap(apex_indices=apex_ids, normal_weights=weights)
            self._mesh_apex_cache[cache_key] = mapping

        pulp_w = verts[mapping.apex_indices].copy()
        if v_nrm is None:
            return pulp_w, None
        raw_n = mapping.normal_weights @ v_nrm
        return pulp_w, raw_n / np.maximum(np.linalg.norm(raw_n, axis=-1, keepdims=True), 1e-12)

    def _extract_raw_hand(
        self,
        frame: HandTeleopFrame,
        side: HandSide,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Keypoints plus mesh pad centres / normals when the frame has a mesh. Changes no state."""
        if frame.keypoints is not None:
            kp = frame.keypoints
            _check_palm(kp)
            if frame.vertices is not None:
                return kp, *self._extract_mesh_pulp_and_normals(kp, frame.vertices, frame.vertex_normals, side)
            return kp, None, None

        assert frame.mano_pose is not None
        mp = frame.mano_pose
        if mp.size == 45:
            go = np.zeros((1, 3), dtype=np.float64)
            hp = mp.reshape(1, 45)
            tr = np.zeros((1, 3), dtype=np.float64) if frame.mano_trans is None else frame.mano_trans.reshape(1, 3)
        elif mp.size == 48:
            go = mp[:3].reshape(1, 3)
            hp = mp[3:48].reshape(1, 45)
            tr = np.zeros((1, 3), dtype=np.float64) if frame.mano_trans is None else frame.mano_trans.reshape(1, 3)
        else:
            go = mp[:3].reshape(1, 3)
            hp = mp[3:48].reshape(1, 45)
            tr = mp[48:51].reshape(1, 3) if frame.mano_trans is None else frame.mano_trans.reshape(1, 3)

        _, adapter = self._get_mano_adapter(side)
        verts_seq, kp_seq = adapter.forward(go, hp, frame.mano_betas, tr)
        from extreme_motion_retargeting.human.hand import compute_vertex_normals

        vn_seq = compute_vertex_normals(verts_seq, adapter.faces)
        kp = kp_seq[0]
        _check_palm(kp)
        return kp, *self._extract_mesh_pulp_and_normals(kp, verts_seq[0], vn_seq[0], side)

    @staticmethod
    def _pad_inputs(
        kp: np.ndarray, pulp: np.ndarray | None, nrm: np.ndarray | None, side: HandSide
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pad centres and palmar pad normals (world): the mesh's when given, else from the keypoints."""
        if pulp is not None and nrm is not None:
            return pulp, nrm
        kin = _kinematic_normals_np(kp @ MIRROR_X) @ MIRROR_X if side == "left" else _kinematic_normals_np(kp)
        return (_pulp_from_keypoints_np(kp, kin) if pulp is None else pulp), (kin if nrm is None else nrm)

    def _filter_keypoints(
        self,
        kp_raw: np.ndarray,
        side: HandSide,
        dt: float,
        reset: bool,
    ) -> tuple[np.ndarray, bool]:
        kp_in = kp_raw
        kp_in_c = kp_in @ MIRROR_X if side == "left" else kp_in
        w_raw = palm_frames_from_keypoints(kp_in_c)
        prev_raw = self._prev_raw_kp[side]
        prev_palm = self._prev_raw_palm[side]
        pos_jump_thresh = max(0.04, 3.0 * dt)
        rot_jump_thresh = max(0.85, 22.0 * dt)
        raw_jumped = False
        if prev_raw is not None and prev_palm is not None:
            pos_delta = float(np.linalg.norm(kp_in[0] - prev_raw[0]))
            cos_rot = min(max(0.5 * (float(np.trace(w_raw @ prev_palm.T)) - 1.0), -1.0), 1.0)
            if pos_delta > pos_jump_thresh or math.acos(cos_rot) > rot_jump_thresh:
                raw_jumped = True
        self._prev_raw_kp[side] = kp_in.copy()
        self._prev_raw_palm[side] = w_raw.copy()

        wf = self._wrist_pos_filters[side]
        rf = self._rel_kp_filters[side]
        rot_f = self._wrist_rot_filters[side]
        gate = self._kp_gates[side]
        use_kalman = self.config.input_kalman is not None
        if reset or (raw_jumped and not use_kalman):
            wf.reset()
            rf.reset()
            rot_f.reset()
            if gate is not None:
                gate.reset()

        rel = kp_in - kp_in[0]
        if gate is not None:
            rel = gate.step(rel, dt)
        wrist_cm = wf.step(kp_in[0] * 100.0, dt) / 100.0
        if self.config.input_kp_palm_local:
            kp_filt = wrist_cm + self._filter_palm_local(rel, side, dt)
        else:
            rel_mm = rf.step(rel * _MM, dt) / _MM

            kp_c = (wrist_cm + rel_mm) @ MIRROR_X if side == "left" else (wrist_cm + rel_mm)
            w_h = palm_frames_from_keypoints(kp_c)
            q_w = Rotation.from_matrix(w_h).as_quat(scalar_first=True)
            q_w_filt = rot_f.step(q_w, dt)
            r_delta = Rotation.from_quat(q_w_filt, scalar_first=True).as_matrix() @ w_h.T
            if side == "left":
                r_delta = MIRROR_X @ r_delta @ MIRROR_X
            kp_filt = wrist_cm + rel_mm @ r_delta.T

        if use_kalman:
            assert isinstance(wf, CausalCVKalmanFilter) and isinstance(rot_f, CausalSO3ESKF)
            cold_restart = bool(np.any(wf.resynced) or np.any(rot_f.resynced))
        else:
            cold_restart = raw_jumped

        return kp_filt, cold_restart

    def _filter_palm_local(self, rel: np.ndarray, side: HandSide, dt: float) -> np.ndarray:
        """Wrist-relative keypoints filtered in the raw palm frame, mapped back by the filtered palm orientation:
        a hand turn then moves no keypoint in the frame the keypoint filter sees."""
        rel_c = rel @ MIRROR_X if side == "left" else rel
        w_raw = palm_frames_from_keypoints(rel_c)
        local = self._rel_kp_filters[side].step(rel_c @ w_raw * _MM, dt) / _MM
        q_w_filt = self._wrist_rot_filters[side].step(Rotation.from_matrix(w_raw).as_quat(scalar_first=True), dt)
        rel_f = local @ Rotation.from_quat(q_w_filt, scalar_first=True).as_matrix().T
        return rel_f @ MIRROR_X if side == "left" else rel_f

    def _limit_wrist_rot(
        self,
        side: HandSide,
        quat_sol: np.ndarray,
        omega_sol: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        prev_q = self._prev_wrist_quat[side]
        prev_w = self._prev_omega_cmd[side]
        cap = self.config.vel_cap_wrist_rad_s
        if prev_q is None or cap is None:
            q_cmd = quat_sol.copy()
            w_cmd = omega_sol.copy() if prev_w is None else _aa_nearest_np(omega_sol, prev_w)
        else:
            dot = float(np.clip(abs(float(np.dot(prev_q, quat_sol))), 0.0, 1.0))
            ang = 2.0 * math.acos(dot)
            max_ang = cap * dt
            if ang > max_ang and ang > 1e-12:
                q_cmd = quat_slerp_step(prev_q, quat_sol, max_ang / ang)
                w_p = Rotation.from_quat(q_cmd, scalar_first=True).as_rotvec()
                w_cmd = _aa_nearest_np(w_p, prev_w if prev_w is not None else omega_sol)
            else:
                q_cmd = quat_sol.copy()
                w_cmd = _aa_nearest_np(omega_sol, prev_w) if prev_w is not None else omega_sol.copy()
        self._prev_wrist_quat[side] = q_cmd.copy()
        self._prev_omega_cmd[side] = w_cmd.copy()
        return q_cmd, w_cmd

    def _kinematic_step_bounds(
        self,
        side: HandSide,
        dt: float,
        reset: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Boxes (solver frame) on next wrist translation and joints that keep the command within the caps.

        Solving inside them makes the post-hoc limiters a no-op, so the solver's collision and pinch
        rows hold for the command that is sent. Open on a reset.
        """
        wlim = self._wrist_limiters[side]
        jlim = self._joint_limiters[side]
        if reset or wlim._q is None or jlim._q is None:
            return np.full(3, -1e3), np.full(3, 1e3), self._q_lower.copy(), self._q_upper.copy()

        t_lo, t_hi = _braking_box(wlim, dt, np.broadcast_to(wlim.vel_max, (3,)).astype(np.float64))
        th_cap = np.broadcast_to(jlim.vel_max, (self._nj,)).astype(np.float64)
        if jlim.acc_max is not None:
            th_cap = np.minimum(th_cap, np.sqrt(2.0 * jlim.acc_max * _JOINT_STOP_RAD))
        th_lo, th_hi = _braking_box(jlim, dt, th_cap)
        if side == "left":
            t_lo, t_hi = np.array([-t_hi[0], t_lo[1], t_lo[2]]), np.array([-t_lo[0], t_hi[1], t_hi[2]])
            s = self._left_joint_sign
            th_lo, th_hi = np.minimum(s * th_lo, s * th_hi), np.maximum(s * th_lo, s * th_hi)
        th_lo = np.clip(th_lo, self._q_lower, self._q_upper)
        th_hi = np.clip(th_hi, th_lo, self._q_upper)
        return t_lo, t_hi, th_lo, th_hi

    def _fk_numpy(self, q: np.ndarray, side: HandSide) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if side == "left":
            t_c = q[:3] @ MIRROR_X
            r_l = Rotation.from_rotvec(q[3:6]).as_matrix()
            r_c = MIRROR_X @ r_l @ self._robot_local_mirror.T
            th_c = q[6:] * self._left_joint_sign
        else:
            t_c = q[:3]
            r_c = Rotation.from_rotvec(q[3:6]).as_matrix()
            th_c = q[6:]

        qj = th_c[self._kin_src] * self._kin_mult + self._kin_offset
        t0 = np.eye(4, dtype=np.float64)
        t0[:3, :3] = r_c
        t0[:3, 3] = t_c
        poses = [t0]
        for k, parent_idx in enumerate(self._kin_parents):
            kind = int(self._kin_kind[k])
            motion = np.eye(4, dtype=np.float64)
            if kind == 1:
                motion[:3, :3] = Rotation.from_rotvec(self._kin_axis[k] * qj[k]).as_matrix()
            elif kind == 2:
                motion[:3, 3] = self._kin_axis[k] * qj[k]
            poses.append(poses[parent_idx] @ (self._kin_origin[k] @ motion))
        p_arr = np.stack(poses, axis=0)

        t_tips = p_arr[self._tactile_link]
        tac_c = np.einsum("fij,fj->fi", t_tips[:, :3, :3], self._tactile_local) + t_tips[:, :3, 3]
        t_caps = p_arr[self._cap_link]
        cp0_c = np.einsum("cij,cj->ci", t_caps[:, :3, :3], self._cap_p0) + t_caps[:, :3, 3]
        cp1_c = np.einsum("cij,cj->ci", t_caps[:, :3, :3], self._cap_p1) + t_caps[:, :3, 3]
        if side == "left":
            return tac_c @ MIRROR_X, cp0_c @ MIRROR_X, cp1_c @ MIRROR_X
        return tac_c, cp0_c, cp1_c

    def _capsules_gap_mm(self, ra: np.ndarray, rb: np.ndarray, la: np.ndarray, lb: np.ndarray) -> float:
        """Smallest gap (mm, negative = overlap) between the right capsules ``ra-rb`` and the left ``la-lb``."""
        dist = _segment_distance(ra[:, None], rb[:, None], la[None], lb[None])
        return float(np.min(dist - self._cap_radii[:, None] - self._cap_radii[None, :]) * _MM)

    def _solve_one_hand(
        self,
        raw: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        side: HandSide,
        dt: float,
        reset: bool,
        oh_caps: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, Pose, np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
        import jax

        if reset:
            self.reset(side)

        kp_raw, pulp_raw, nrm_raw = raw
        kp_filt, cold_restart = self._filter_keypoints(kp_raw, side, dt, reset)
        if self._prev_target_wrist[side] is not None:
            delta_w = kp_filt[0] - self._prev_target_wrist[side]
            dist_w = float(np.linalg.norm(delta_w))
            max_step_w = 0.95 * self.config.vel_cap_wrist_m_s * dt
            if dist_w > max_step_w and dist_w > 1e-12:
                shift_w = delta_w * (max_step_w / dist_w - 1.0)
                kp_filt = kp_filt + shift_w[None, :]
        self._prev_target_wrist[side] = kp_filt[0].copy()
        if cold_restart:
            self._recovering_jump[side] = 45
        recovering = self._recovering_jump[side] > 0
        if pulp_raw is not None:
            pulp_raw = pulp_raw + (kp_filt[list(TIP_KEYPOINTS)] - kp_raw[list(TIP_KEYPOINTS)])
        pulp_filt, nrm = self._pad_inputs(kp_filt, pulp_raw, nrm_raw, side)

        if oh_caps is not None:
            oh_p0, oh_p1 = oh_caps
            has_oh = 1.0
        else:
            oh_p0 = np.zeros((self._num_caps, 3), dtype=np.float64)
            oh_p1 = np.zeros((self._num_caps, 3), dtype=np.float64)
            has_oh = 0.0

        lo_t_c, hi_t_c, lo_th_c, hi_th_c = self._kinematic_step_bounds(side, dt, reset)
        x_pred, has_pred = _predict_command(self._cmd_hist[side], dt, self._nq)

        inp = TeleopKernelInput(
            kp=np.ascontiguousarray(kp_filt, dtype=np.float64),
            pulp=np.ascontiguousarray(pulp_filt, dtype=np.float64),
            normals=np.ascontiguousarray(nrm, dtype=np.float64),
            is_left=np.asarray(1.0 if side == "left" else 0.0, dtype=np.float64),
            explicit_reset=np.asarray(1.0 if reset else 0.0, dtype=np.float64),
            jump_reset=np.asarray(1.0 if recovering else 0.0, dtype=np.float64),
            pos_jump_thresh=np.asarray(max(0.04, 3.0 * dt), dtype=np.float64),
            rot_jump_cos=np.asarray(math.cos(min(max(0.85, 22.0 * dt), math.pi - 1e-3)), dtype=np.float64),
            k_steady=np.asarray(self.config.sqp_iters, dtype=np.int32),
            k_first=np.asarray(self.config.first_frame_iters, dtype=np.int32),
            locked_scale=self._locked_finger_scale.copy(),
            scale_locked=np.asarray(float(self._scale_locked), dtype=np.float64),
            lo_t=lo_t_c,
            hi_t=hi_t_c,
            lo_th=lo_th_c,
            hi_th=hi_th_c,
            oh_p0=np.ascontiguousarray(oh_p0, dtype=np.float64),
            oh_p1=np.ascontiguousarray(oh_p1, dtype=np.float64),
            oh_r=self._cap_radii.copy(),
            has_oh=np.asarray(has_oh, dtype=np.float64),
            x_pred=x_pred,
            has_pred=np.asarray(has_pred, dtype=np.float64),
        )

        (
            raw_state, q_ik_j, quat_out_j, tips_j, tip_err_j, pinch_err_j, cp0_j, cp1_j, p_open_j, v_pinch_j, j_best_j,
            continued_j,
        ) = self._step_jit(self._state[side], inp)
        jax.block_until_ready(q_ik_j)

        q_ik = np.asarray(q_ik_j, dtype=np.float64)
        quat_sol = np.asarray(quat_out_j, dtype=np.float64)
        t_cmd = self._wrist_limiters[side].step(q_ik[:3], dt)
        quat_cmd, omega_cmd = self._limit_wrist_rot(side, quat_sol, q_ik[3:6], dt)
        th_cmd = self._joint_limiters[side].step(q_ik[6:], dt)
        q_cmd = np.concatenate([t_cmd, omega_cmd, th_cmd])

        if recovering:
            t_c = t_cmd @ MIRROR_X if side == "left" else t_cmd
            th_c = th_cmd * self._left_joint_sign if side == "left" else th_cmd
            q_init_cur = np.asarray(raw_state.q_init_prev, dtype=np.float64)
            wrist_arrived = float(np.linalg.norm(t_c - q_init_cur[:3])) < 0.025
            rot_arrived = float(np.max(np.abs(omega_cmd - q_ik[3:6]))) < 1e-6
            th_clipped = float(np.max(np.abs(th_cmd - q_ik[6:]))) > 1e-6 or bool(
                np.any((th_c <= lo_th_c + 1e-5) | (th_c >= hi_th_c - 1e-5))
                and float(np.max(np.abs(th_c - q_init_cur[6:]))) > 0.1
            )
            if wrist_arrived and rot_arrived and not th_clipped:
                self._recovering_jump[side] = 0
            else:
                self._recovering_jump[side] -= 1

        x_sync = np.asarray(raw_state.x, dtype=np.float64).copy()
        x_sync[:3] = t_cmd @ MIRROR_X if side == "left" else t_cmd
        if self._prev_wrist_quat[side] is not None and np.max(np.abs(quat_cmd - quat_sol)) > 1e-12:
            # the rotation rate cap moved the command: the next solve starts (and is smoothed) from what was sent
            r_cmd = Rotation.from_quat(quat_cmd, scalar_first=True).as_matrix()
            if side == "left":
                r_cmd = MIRROR_X @ r_cmd @ self._robot_local_mirror.T
            q_sync = Rotation.from_matrix(r_cmd).as_quat(scalar_first=True)
            x_sync[3:7] = q_sync if float(np.dot(q_sync, x_sync[3:7])) >= 0.0 else -q_sync
        x_sync[7:] = th_cmd * self._left_joint_sign if side == "left" else th_cmd
        hist = self._cmd_hist[side]
        if recovering or float(continued_j) < 0.5:  # a reset or a jump: no velocity to carry over
            hist.clear()
        hist.append((x_sync.copy(), dt))
        del hist[:-2]
        new_state = jax.tree_util.tree_map(np.asarray, raw_state)._replace(x=x_sync, omega_out=omega_cmd.copy())
        self._state[side] = new_state
        if not self._scale_locked and not self._calibration_explicit:
            mean_sc = float(np.clip(np.mean(new_state.finger_scale), 0.65, 1.45))
            self.calibration = dataclasses.replace(self.calibration, hand_scale=mean_sc)

        if np.max(np.abs(q_cmd - q_ik)) > 1e-9:
            tips_w, cp0_w, cp1_w = self._fk_numpy(q_cmd, side)
            p_open_w = np.asarray(p_open_j, dtype=np.float64)
            v_pinch_w = np.asarray(v_pinch_j, dtype=np.float64)
            j_best = int(j_best_j)
            tip_err = float(np.mean(np.linalg.norm(tips_w - p_open_w, axis=-1)))
            pinch_err = float(np.linalg.norm((tips_w[j_best] - tips_w[0]) - v_pinch_w))
            wrist_pose = Pose(t_cmd, quat_cmd)
        else:
            tips_w = np.asarray(tips_j, dtype=np.float64).copy()
            cp0_w = np.asarray(cp0_j, dtype=np.float64).copy()
            cp1_w = np.asarray(cp1_j, dtype=np.float64).copy()
            tip_err = float(tip_err_j)
            pinch_err = float(pinch_err_j)
            wrist_pose = Pose(t_cmd, quat_cmd)

        self._last_world_caps[side] = (cp0_w, cp1_w)
        return q_cmd, wrist_pose, tips_w, tip_err, pinch_err, (cp0_w, cp1_w)

    def _step_dt(self, frame: HandTeleopFrame, dt: float | None) -> float:
        """``dt`` if given, else the gap to this hand's previous frame timestamp, else ``1 / fps``.

        A gap longer than ``_MAX_STREAM_DT`` (a dropout) counts as that long, so the speed caps
        still bound the first command after it.
        """
        if dt is None:
            dt = 1.0 / self.config.fps
            prev = self._last_timestamp[frame.side]
            if frame.timestamp is not None and prev is not None and frame.timestamp > prev:
                dt = min(frame.timestamp - prev, _MAX_STREAM_DT)
        dt = float(dt)
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        return dt

    def _result(
        self,
        out: tuple[np.ndarray, Pose, np.ndarray, float, float, Any],
        side: HandSide,
        t0: float,
        **extra: Any,
    ) -> DexterousStepResult:
        q_cmd, wrist_pose, tips_w, tip_err, pinch_err, _ = out
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._latencies_ms.append(elapsed_ms)
        self._step_index += 1
        fields: dict[str, Any] = {
            "q": q_cmd,
            "wrist_pose": wrist_pose,
            "joint_pos": q_cmd[6:].copy(),
            "fingertip_pos": tips_w,
            "tip_pos_error_m": tip_err,
            "pinch_error_m": pinch_err,
            "latency_ms": elapsed_ms,
            "side": side,
            "step_index": self._step_index - 1,
        }
        fields.update(extra)
        return DexterousStepResult(**fields)

    def step(
        self,
        frame: HandTeleopFrame | Mapping[HandSide, HandTeleopFrame],
        dt: float | None = None,
        *,
        reset: bool = False,
    ) -> DexterousStepResult:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        if isinstance(frame, Mapping):
            if "right" in frame and "left" in frame:
                return self.step_bimanual(frame["right"], frame["left"], dt=dt, reset=reset)
            if "right" in frame or "left" in frame:
                return self.step(frame["right"] if "right" in frame else frame["left"], dt=dt, reset=reset)
            raise ValueError("bimanual frame mapping must contain 'right' and/or 'left'")

        side = frame.side
        step_dt = self._step_dt(frame, dt)
        t0 = time.perf_counter()
        raw = self._extract_raw_hand(frame, side)
        out = self._solve_one_hand(raw, side, step_dt, reset, oh_caps=None)
        if frame.timestamp is not None:
            ts = float(frame.timestamp)
            prev_ts = self._last_timestamp[side]
            if prev_ts is None or ts > prev_ts:
                self._last_timestamp[side] = ts
        return self._result(out, side, t0)

    def step_bimanual(
        self,
        right_frame: HandTeleopFrame,
        left_frame: HandTeleopFrame,
        dt: float | None = None,
        *,
        reset: bool = False,
    ) -> DexterousStepResult:
        """Retarget both hands; the right hand avoids the left's previous capsules, the left the right's new ones."""
        if right_frame.side != "right" or left_frame.side != "left":
            raise ValueError("step_bimanual takes a right-hand frame and a left-hand frame")
        step_dt = self._step_dt(right_frame, dt)
        t0 = time.perf_counter()
        raw_r = self._extract_raw_hand(right_frame, "right")
        raw_l = self._extract_raw_hand(left_frame, "left")
        oh_left = None if reset else self._last_world_caps["left"]
        out_r = self._solve_one_hand(raw_r, "right", step_dt, reset, oh_caps=oh_left)
        out_l = self._solve_one_hand(raw_l, "left", step_dt, reset, oh_caps=out_r[5])
        for side_k, fr_k in (("right", right_frame), ("left", left_frame)):
            if fr_k.timestamp is not None:
                ts = float(fr_k.timestamp)
                prev_ts = self._last_timestamp[side_k]
                if prev_ts is None or ts > prev_ts:
                    self._last_timestamp[side_k] = ts

        q_l, wp_l, tips_l, tip_err_l, pinch_err_l, caps_l = out_l
        caps_r = out_r[5]
        return self._result(
            out_r,
            "right",
            t0,
            tip_pos_error_m=0.5 * (out_r[3] + tip_err_l),
            pinch_error_m=max(out_r[4], pinch_err_l),
            left_q=q_l,
            left_wrist_pose=wp_l,
            left_joint_pos=q_l[6:].copy(),
            left_fingertip_pos=tips_l,
            hand_gap_mm=self._capsules_gap_mm(caps_r[0], caps_r[1], caps_l[0], caps_l[1]),
        )

    def retarget_stream(
        self,
        frames: Iterable[HandTeleopFrame | Mapping[HandSide, HandTeleopFrame]],
        dt: float | None = None,
    ) -> list[DexterousStepResult]:
        return [self.step(fr, dt=dt) for fr in frames]

    def _build_kernel(self) -> tuple[Any, int]:
        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        rh = self._robot_hand
        kin = rh.kinematics
        cfg = self.config

        num_j_all = len(kin.joints)
        num_links = len(kin.link_names)
        nj = self._nj
        nv = self._nv
        parents = tuple(int(p) for p in kin._parent.tolist())

        anc_np = np.zeros((num_links, num_j_all), dtype=np.float64)
        for k in range(num_j_all):
            c = k + 1
            anc_np[c] = anc_np[parents[k]]
            anc_np[c, k] = 1.0
        c_act_np = np.zeros((num_j_all, nj), dtype=np.float64)
        for k in range(num_j_all):
            if int(kin._kind[k]) != 0:
                c_act_np[k, int(kin._src[k])] = float(kin._mult[k])

        origin_np = kin._origin.detach().cpu().numpy().copy()
        axis_np = kin._axis.detach().cpu().numpy().copy()
        src_np = kin._src.detach().cpu().numpy().copy()
        mult_np = kin._mult.detach().cpu().numpy().copy()
        off_np = kin._offset.detach().cpu().numpy().copy()
        kind_np = kin._kind.detach().cpu().numpy().copy()

        w_r_np = rh.rest_palm_frame().detach().cpu().double().numpy().copy()
        q_lo_np = self._q_lower.copy()
        q_hi_np = self._q_upper.copy()
        flex_sign = float(rh.config.flexion_sign)
        flex_idx_np = np.asarray([rh.flexion_joint_index[f] for f in LONG_FINGERS], dtype=np.int64)
        # Eq. 5 hinges (MCP, PIP, DIP; FUSED_HINGE: a fused finger's PIP, the chord PIP -> tip) by
        # the theta column they drive, as GeometricInitializer groups them. With every flexion joint
        # actuated, three hinges per finger and distinct columns (SHARPA Wave, Dex5-1) each column
        # copies its hinge; otherwise (URDF mimic followers, fused fingers: Linker Hand) it takes the
        # least-squares fit of its hinges under their linear laws, theta = flex_w @ phi + flex_b.
        fused_np = np.asarray([rh.config.fingers[f].segments == FUSED_SEGMENTS for f in LONG_FINGERS])
        flex_groups: dict[int, list[tuple[int, float, float]]] = {}
        for i, fname in enumerate(LONG_FINGERS):
            for h, jname in enumerate(rh.config.fingers[fname].flexion_joints):
                col, law = rh.joint_coupling[jname]
                hinge = FUSED_HINGE if fused_np[i] and h == 1 else h
                flex_groups.setdefault(int(col), []).append((4 * i + hinge, float(law[0]), float(law[1])))
        flex_plain = (
            not fused_np.any()
            and flex_idx_np.shape == (len(LONG_FINGERS), 3)
            and len(set(flex_idx_np.ravel().tolist())) == flex_idx_np.size
            and all(len(g) == 1 and g[0][1:] == (0.0, 1.0) for g in flex_groups.values())
        )
        flex_cols_np = np.asarray(sorted(flex_groups), dtype=np.int64)
        flex_w_np = np.zeros((len(flex_cols_np), 4 * len(LONG_FINGERS)), dtype=np.float64)
        flex_b_np = np.zeros(len(flex_cols_np), dtype=np.float64)
        for c_i, col in enumerate(flex_cols_np):
            hinges = flex_groups[int(col)]
            den = sum(c1 * c1 for _, _, c1 in hinges)
            for idx, c0, c1 in hinges:
                flex_w_np[c_i, idx] += c1 / den
                flex_b_np[c_i] -= c1 * c0 / den
        fused_bend_np = fused_rest_bends(rh, "decomposed") if fused_np.any() else np.zeros((len(LONG_FINGERS), 2))
        abd_fingers = [f for f in LONG_FINGERS if rh.abduction_joint_index[f]]  # no Eq. 6 term without one
        abd_idx_np = np.asarray([rh.abduction_joint_index[f][0] for f in abd_fingers], dtype=np.int64)
        abd_sign_np = np.asarray([rh.abduction_sign[f] for f in abd_fingers], dtype=np.float64)
        thumb_idx_np = thumb_joint_indices(rh)
        thumb_a_np = self._thumb_map.A.copy()
        thumb_b_np = self._thumb_map.b.copy()
        pinky_cmc_idx = rh.joint_index.get("right_pinky_CMC", -1)

        tactile_link_np = self._tactile_link.copy()
        tactile_local_np = self._tactile_local.copy()
        belly_local_np = rh.belly_local.detach().cpu().numpy().copy()
        knuckle_rest_np = self._knuckle_rest_r.copy()
        finger_len_r_np = self._finger_len_r.copy()

        pad_link_all = rh.pad_link_index.detach().cpu().numpy()
        long_axis_all = rh.long_axis_local.detach().cpu().numpy()
        style_link_np = np.zeros(len(FINGER_REGIONS), dtype=np.int64)
        style_axis_np = np.zeros((len(FINGER_REGIONS), 3), dtype=np.float64)
        style_valid_np = np.zeros(len(FINGER_REGIONS), dtype=np.float64)
        for r_i, r_name in enumerate(FINGER_REGIONS):
            p_i = rh.region_pad_index.get(r_name)
            if p_i is not None:
                style_link_np[r_i] = int(pad_link_all[p_i])
                style_axis_np[r_i] = long_axis_all[p_i]
                style_valid_np[r_i] = 1.0

        cap_link_np = rh.capsule_link_index.detach().cpu().numpy().copy()
        cap_p0_np = rh.capsule_p0.detach().cpu().numpy().copy()
        cap_p1_np = rh.capsule_p1.detach().cpu().numpy().copy()
        cap_r_np = rh.capsule_radius.detach().cpu().numpy().copy()
        self_pairs_np = rh.self_pairs.detach().cpu().numpy().copy()
        self_pair_id_np = rh.self_pair_id.detach().cpu().numpy().copy()
        n_finger_pairs = len(rh.finger_pairs)
        cap_segs = rh.capsule_segments
        self_rows_all = bool(_SELF_ROWS_ALL)
        recess_pair_np = np.asarray(
            [
                1.0
                if (cap_segs[a] == "distal" and cap_segs[b] == "distal")
                else (0.75 if {cap_segs[a], cap_segs[b]} == {"distal", "middle"} else 0.0)
                for a, b in self_pairs_np
            ],
            dtype=np.float64,
        )

        palm_link_idx = int(rh.palm_link_index)
        palm_eq_np = np.asarray(rh.palm_hull.equations, dtype=np.float64).copy()
        coarse_ids = _farthest_point_indices(palm_eq_np[:, :3], 64)
        palm_eq_coarse_np = palm_eq_np[coarse_ids].copy()
        palm_test_link_np = rh.palm_test_link_index.detach().cpu().numpy().copy()
        palm_axis_np = rh.palm_test_axis_local.detach().cpu().numpy().copy()
        palm_cover_np = rh.palm_test_cover_radius.detach().cpu().numpy().copy()
        raw_palm_pts = rh.palm_test_points_local.detach().cpu().numpy()
        sub_palm_pts = np.stack(
            [raw_palm_pts[c, _farthest_point_indices(raw_palm_pts[c], _PALM_MAX_PTS)] for c in range(len(raw_palm_pts))],
            axis=0,
        )

        bones_a_np = np.asarray([b[0] for b in BONES], dtype=np.int64)
        bones_b_np = np.asarray([b[1] for b in BONES], dtype=np.int64)
        reg_a_np = np.asarray([REGION_BOUNDS[r][0] for r in range(len(FINGER_REGIONS))], dtype=np.int64)
        reg_b_np = np.asarray([REGION_BOUNDS[r][1] for r in range(len(FINGER_REGIONS))], dtype=np.int64)

        pair_i_np = np.asarray([p[0] for p in _PAIR_INDICES], dtype=np.int64)
        pair_j_np = np.asarray([p[1] for p in _PAIR_INDICES], dtype=np.int64)
        pair_prio_np = np.asarray(
            [1.0 if p[0] == 0 else (0.35 if p[1] - p[0] == 1 else 0.15) for p in _PAIR_INDICES],
            dtype=np.float64,
        )

        mirror_x_np = MIRROR_X.astype(np.float64)
        robot_mirror_np = self._robot_local_mirror.copy()
        left_sign_np = self._left_joint_sign.copy()

        n_palm_rows = len(palm_test_link_np)
        n_hh_rows = 2 * len(cap_link_np)
        n_ineq = n_palm_rows + n_hh_rows + 2 * nv

        w_tip0 = float(cfg.tip_pos_weight)
        w_pinch0 = float(cfg.pinch_weight)
        d_act = float(cfg.pinch_activate_m)
        d_inner = min(0.015, 0.5 * d_act)
        w_bone0 = float(cfg.bone_dir_weight)
        w_pad0 = float(cfg.pad_normal_weight)
        w_init0 = float(cfg.init_prior_weight)
        w_wpos = float(cfg.wrist_pos_weight)
        w_wrot = float(cfg.wrist_rot_weight)
        w_self0 = float(cfg.self_collision_weight)
        # capped by the task config's finger-finger margin: a clearance wider than the hand's fingers stand apart
        # at rest keeps the self rows active on every frame, and the solve then flips between finger pairs
        m_self_mm = min(float(cfg.self_clearance_mm), float(cfg.task_config.objective.self_margin_mm))
        w_hh0 = float(cfg.bimanual_collision_weight)
        m_hh_mm = float(cfg.bimanual_clearance_mm)
        qp_tol = float(cfg.qp_tol)
        w_acc_t, w_acc_r, w_acc_j = _ACC_W_T, _ACC_W_R, _ACC_W_J

        def skew(v: Any) -> Any:
            z = jnp.zeros_like(v[..., 0])
            vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
            return jnp.stack(
                [
                    jnp.stack([z, -vz, vy], axis=-1),
                    jnp.stack([vz, z, -vx], axis=-1),
                    jnp.stack([-vy, vx, z], axis=-1),
                ],
                axis=-2,
            )

        def unit_vec(v: Any, eps: float = 1e-12) -> Any:
            return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), eps)

        def smoothstep01(u: Any) -> Any:
            uc = jnp.clip(u, 0.0, 1.0)
            return uc * uc * (3.0 - 2.0 * uc)

        def rodrigues(w: Any) -> Any:
            th2 = jnp.sum(w * w, axis=-1, keepdims=True)
            small = th2 < 1e-12
            th = jnp.sqrt(jnp.where(small, 1.0, th2))
            s = jnp.where(small, 1.0 - th2 / 6.0, jnp.sin(th) / th)
            c = jnp.where(small, 0.5 - th2 / 24.0, (1.0 - jnp.cos(th)) / th2)
            k_mat = skew(w)
            eye = jnp.broadcast_to(jnp.eye(3, dtype=w.dtype), k_mat.shape)
            return eye + s[..., None] * k_mat + c[..., None] * (k_mat @ k_mat)

        def quat_exp(w: Any) -> Any:
            th2 = jnp.dot(w, w)
            small = th2 < 1e-12
            th = jnp.sqrt(jnp.where(small, 1.0, th2))
            hs = jnp.where(small, 0.5 - th2 / 48.0, jnp.sin(0.5 * th) / th)
            ch = jnp.where(small, 1.0 - th2 / 8.0, jnp.cos(0.5 * th))
            return jnp.concatenate([ch[None], hs * w])

        def quat_mul(a: Any, b: Any) -> Any:
            aw, ax, ay, az = a[0], a[1], a[2], a[3]
            bw, bx, by, bz = b[0], b[1], b[2], b[3]
            return jnp.array(
                [
                    aw * bw - ax * bx - ay * by - az * bz,
                    aw * bx + ax * bw + ay * bz - az * by,
                    aw * by - ax * bz + ay * bw + az * bx,
                    aw * bz + ax * by - ay * bx + az * bw,
                ],
                dtype=a.dtype,
            )

        def quat_to_rmat(q: Any) -> Any:
            qn = q / jnp.maximum(jnp.linalg.norm(q), 1e-12)
            w, x, y, z = qn[0], qn[1], qn[2], qn[3]
            return jnp.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
                    [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
                    [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
                ],
                dtype=q.dtype,
            )

        def rmat_to_quat(r_mat: Any) -> Any:
            tr = jnp.trace(r_mat)
            cands = jnp.stack(
                [
                    jnp.array(
                        [1.0 + tr, r_mat[2, 1] - r_mat[1, 2], r_mat[0, 2] - r_mat[2, 0], r_mat[1, 0] - r_mat[0, 1]]
                    ),
                    jnp.array(
                        [
                            r_mat[2, 1] - r_mat[1, 2],
                            1.0 + 2.0 * r_mat[0, 0] - tr,
                            r_mat[0, 1] + r_mat[1, 0],
                            r_mat[0, 2] + r_mat[2, 0],
                        ]
                    ),
                    jnp.array(
                        [
                            r_mat[0, 2] - r_mat[2, 0],
                            r_mat[0, 1] + r_mat[1, 0],
                            1.0 + 2.0 * r_mat[1, 1] - tr,
                            r_mat[1, 2] + r_mat[2, 1],
                        ]
                    ),
                    jnp.array(
                        [
                            r_mat[1, 0] - r_mat[0, 1],
                            r_mat[0, 2] + r_mat[2, 0],
                            r_mat[1, 2] + r_mat[2, 1],
                            1.0 + 2.0 * r_mat[2, 2] - tr,
                        ]
                    ),
                ]
            )
            idx_max = jnp.argmax(jnp.array([tr, r_mat[0, 0], r_mat[1, 1], r_mat[2, 2]]))
            q = cands[idx_max]
            q = q / jnp.maximum(jnp.linalg.norm(q), 1e-12)
            return jnp.where(q[0] < 0.0, -q, q)

        def quat_to_aa(q: Any) -> Any:
            qn = q / jnp.maximum(jnp.linalg.norm(q), 1e-12)
            qn = jnp.where(qn[0] < 0.0, -qn, qn)
            v = qn[1:]
            s2 = jnp.dot(v, v)
            small = s2 < 1e-16
            s = jnp.sqrt(jnp.where(small, 1.0, s2))
            scale = jnp.where(small, 2.0 / jnp.maximum(qn[0], 0.5), 2.0 * jnp.arctan2(s, qn[0]) / s)
            return scale * v

        def aa_nearest(w: Any, w_ref: Any) -> Any:
            th2 = jnp.dot(w, w)
            small = th2 < 1e-12
            th = jnp.sqrt(jnp.where(small, 1.0, th2))
            u = w / th
            k = jnp.round((jnp.dot(u, w_ref) - th) / (2.0 * math.pi))
            r_ref = jnp.linalg.norm(w_ref)
            k0 = jnp.round(r_ref / (2.0 * math.pi))
            ident = jnp.where(r_ref > 1e-9, (2.0 * math.pi * k0 / jnp.maximum(r_ref, 1e-9)) * w_ref, w)
            return jnp.where(small, ident, u * (th + 2.0 * math.pi * k))

        def seg_params_and_dist(p0: Any, p1: Any, q0: Any, q1: Any) -> tuple[Any, Any, Any]:
            eps = 1e-12
            d1, d2, r = p1 - p0, q1 - q0, p0 - q0
            a = jnp.sum(d1 * d1, axis=-1)
            e = jnp.sum(d2 * d2, axis=-1)
            b = jnp.sum(d1 * d2, axis=-1)
            c = jnp.sum(d1 * r, axis=-1)
            f = jnp.sum(d2 * r, axis=-1)
            a_s, e_s = jnp.maximum(a, eps), jnp.maximum(e, eps)
            q_pt = e <= eps
            denom = a * e - b * b
            par = denom <= eps * a_s * e_s
            s = jnp.where(par, 0.0, (b * f - c * e) / jnp.where(par, 1.0, denom))
            s = jnp.clip(s, 0.0, 1.0)
            t = (b * s + f) / e_s
            s = jnp.where(t < 0.0, jnp.clip(-c / a_s, 0.0, 1.0), jnp.where(t > 1.0, jnp.clip((b - c) / a_s, 0.0, 1.0), s))
            t = jnp.clip(t, 0.0, 1.0)
            s = jnp.where(q_pt, jnp.clip(-c / a_s, 0.0, 1.0), s)
            t = jnp.where(q_pt, 0.0, t)
            diff = p0 + s[..., None] * d1 - q0 - t[..., None] * d2
            dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-30)
            return s, t, dist

        def smallest_two_per_row(vals: Any) -> tuple[Any, Any]:
            idx0 = jnp.argmin(vals, axis=-1)
            v0 = jnp.take_along_axis(vals, idx0[:, None], axis=-1)[:, 0]
            masked = jnp.where(jnp.arange(vals.shape[-1])[None, :] == idx0[:, None], jnp.inf, vals)
            idx1 = jnp.argmin(masked, axis=-1)
            v1 = jnp.take_along_axis(masked, idx1[:, None], axis=-1)[:, 0]
            return jnp.stack([v0, v1], axis=-1), jnp.stack([idx0, idx1], axis=-1)

        @jax.jit
        def step_jit(state: TeleopKernelState, inp: TeleopKernelInput) -> tuple[Any, ...]:
            origin_j = jnp.asarray(origin_np)
            axis_j = jnp.asarray(axis_np)
            src_j = jnp.asarray(src_np)
            mult_j = jnp.asarray(mult_np)
            off_j = jnp.asarray(off_np)
            kind_j = jnp.asarray(kind_np)
            anc_j = jnp.asarray(anc_np)
            c_act_j = jnp.asarray(c_act_np)
            q_lo_j = jnp.asarray(q_lo_np)
            q_hi_j = jnp.asarray(q_hi_np)
            mirror_x = jnp.asarray(mirror_x_np)
            robot_mirror = jnp.asarray(robot_mirror_np)
            left_sign = jnp.asarray(left_sign_np)

            def fk_only(t_w: Any, r_w: Any, theta: Any) -> Any:
                qj = theta[src_j] * mult_j + off_j
                rev = (kind_j == 1).astype(theta.dtype)
                pris = (kind_j == 2).astype(theta.dtype)
                r_loc = rodrigues(axis_j * (qj * rev)[:, None])
                t_loc = axis_j * (qj * pris)[:, None]
                tm = jnp.zeros((num_j_all, 4, 4), dtype=theta.dtype)
                tm = tm.at[:, :3, :3].set(r_loc).at[:, :3, 3].set(t_loc).at[:, 3, 3].set(1.0)
                local = origin_j @ tm
                t0 = jnp.eye(4, dtype=theta.dtype).at[:3, :3].set(r_w).at[:3, 3].set(t_w)
                poses = [t0]
                for k, p_idx in enumerate(parents):
                    poses.append(poses[p_idx] @ local[k])
                return jnp.stack(poses, axis=0)

            def fk_and_jac(x_state: Any) -> tuple[Any, Any, Any, Any]:
                t_w = x_state[:3]
                r_w = quat_to_rmat(x_state[3:7])
                theta = x_state[7:]
                qj = theta[src_j] * mult_j + off_j
                rev = (kind_j == 1).astype(theta.dtype)
                pris = (kind_j == 2).astype(theta.dtype)
                r_loc = rodrigues(axis_j * (qj * rev)[:, None])
                t_loc = axis_j * (qj * pris)[:, None]
                tm = jnp.zeros((num_j_all, 4, 4), dtype=theta.dtype)
                tm = tm.at[:, :3, :3].set(r_loc).at[:, :3, 3].set(t_loc).at[:, 3, 3].set(1.0)
                local = origin_j @ tm
                t0 = jnp.eye(4, dtype=theta.dtype).at[:3, :3].set(r_w).at[:3, 3].set(t_w)
                poses = [t0]
                j_frames = []
                for k, p_idx in enumerate(parents):
                    tp = poses[p_idx]
                    j_frames.append(tp @ origin_j[k])
                    poses.append(tp @ local[k])
                p_all = jnp.stack(poses, axis=0)
                jf_all = jnp.stack(j_frames, axis=0)
                j_orig = jf_all[:, :3, 3]
                j_axis = jnp.einsum("kij,kj->ki", jf_all[:, :3, :3], axis_j)
                o_links = p_all[:, :3, 3]

                jt_base = jnp.broadcast_to(jnp.eye(3, dtype=theta.dtype), (num_links, 3, 3))
                jw_base_v = -skew(o_links - t_w[None, :]) @ r_w[None, :, :]
                cross_o = jnp.cross(j_axis[None, :, :], o_links[:, None, :] - j_orig[None, :, :])
                jv_joints = anc_j[:, :, None] * (rev[None, :, None] * cross_o + pris[None, :, None] * j_axis[None, :, :])
                jv_th = jnp.einsum("lkd,kn->ldn", jv_joints, c_act_j)
                jv_all = jnp.concatenate([jt_base, jw_base_v, jv_th], axis=-1)

                jw_zero = jnp.zeros((num_links, 3, 3), dtype=theta.dtype)
                jw_rot = jnp.broadcast_to(r_w, (num_links, 3, 3))
                jw_joints = anc_j[:, :, None] * (rev[None, :, None] * j_axis[None, :, :])
                jw_th = jnp.einsum("lkd,kn->ldn", jw_joints, c_act_j)
                jw_all = jnp.concatenate([jw_zero, jw_rot, jw_th], axis=-1)
                return p_all, jv_all, jw_all, o_links

            is_left = inp.is_left > 0.5
            kp = jnp.where(is_left, inp.kp @ mirror_x, inp.kp)
            pulp_in = jnp.where(is_left, inp.pulp @ mirror_x, inp.pulp)
            nrm_in = jnp.where(is_left, inp.normals @ mirror_x, inp.normals)
            oh_p0_c = jnp.where(is_left, inp.oh_p0 @ mirror_x, inp.oh_p0)
            oh_p1_c = jnp.where(is_left, inp.oh_p1 @ mirror_x, inp.oh_p1)

            f_palm = unit_vec(kp[MIDDLE_MCP] - kp[WRIST])
            a_raw = kp[PINKY_MCP] - kp[INDEX_MCP]
            a_ulnar = unit_vec(a_raw - jnp.dot(a_raw, f_palm) * f_palm)
            p_palmar = jnp.cross(f_palm, a_ulnar)
            w_h = jnp.stack([f_palm, a_ulnar, p_palmar], axis=-1)

            base_ids = jnp.asarray(_BASE_KEYPOINTS)
            n_h = unit_vec(nrm_in)
            pulp_h = pulp_in

            finger_len_r = jnp.asarray(finger_len_r_np)
            finger_ids = jnp.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])
            len_h = jnp.sum(jnp.linalg.norm(jnp.diff(kp[finger_ids], axis=1), axis=-1), axis=1)
            inst_gamma = jnp.clip(finger_len_r / jnp.maximum(len_h, 1e-6), 0.75, 1.65)
            ema_gamma = jnp.where(
                state.frame_idx == 0,
                inst_gamma,
                jnp.where(state.frame_idx < 15, 0.80 * state.finger_scale + 0.20 * inst_gamma, state.finger_scale),
            )
            gamma = jnp.where(inp.scale_locked > 0.5, inp.locked_scale, ema_gamma)

            w_r = jnp.asarray(w_r_np)
            r_init = w_h @ w_r.T
            quat_init = rmat_to_quat(r_init)
            omega_init = quat_to_aa(quat_init)

            bones_h = unit_vec(kp[jnp.asarray(bones_b_np)] - kp[jnp.asarray(bones_a_np)])
            theta_init = jnp.zeros(nj, dtype=kp.dtype)

            flex_rows = []
            for f_i, fname in enumerate(LONG_FINGERS):
                base_b = 4 * FINGERS.index(fname)
                e0_b = bones_h[base_b]
                e1_b = bones_h[base_b + 1]
                e2_b = bones_h[base_b + 2]
                e3_b = bones_h[base_b + 3]
                phi1 = jnp.arctan2(jnp.dot(e1_b, p_palmar), jnp.dot(e1_b, f_palm))
                phi0 = jnp.arctan2(jnp.dot(e0_b, p_palmar), jnp.dot(e0_b, f_palm))
                mcp_fe = phi1 - phi0
                pip_fe = jnp.arccos(jnp.clip(jnp.dot(e1_b, e2_b), -1.0, 1.0))
                dip_fe = jnp.arccos(jnp.clip(jnp.dot(e2_b, e3_b), -1.0, 1.0))
                if flex_plain:
                    flex_rows.append(jnp.stack([mcp_fe, pip_fe, dip_fe]))
                    continue
                if fused_np[f_i]:  # relative to the robot's rest bends (GeometricInitializer)
                    _, pip_k, _, tip_k = FINGER_KEYPOINTS[fname]
                    chord = unit_vec(kp[tip_k] - kp[pip_k])
                    chord_fe = jnp.arccos(jnp.clip(jnp.dot(e1_b, chord), -1.0, 1.0)) - fused_bend_np[f_i, 1]
                    mcp_fe = mcp_fe - fused_bend_np[f_i, 0]
                else:
                    chord_fe = jnp.zeros((), dtype=kp.dtype)
                flex_rows.append(jnp.stack([mcp_fe, pip_fe, dip_fe, chord_fe]))
            flex_mat = jnp.stack(flex_rows, axis=0)
            if flex_plain:
                theta_init = theta_init.at[jnp.asarray(flex_idx_np)].set(flex_sign * flex_mat)
            else:
                th_flex = jnp.asarray(flex_w_np) @ (flex_sign * flex_mat.reshape(-1)) + jnp.asarray(flex_b_np)
                theta_init = theta_init.at[jnp.asarray(flex_cols_np)].set(th_flex)

            if len(abd_fingers):
                mid_lat = jnp.arcsin(jnp.clip(jnp.dot(bones_h[4 * FINGERS.index("middle") + 1], a_ulnar), -1.0, 1.0))
                abd_vals = []
                for fname in abd_fingers:
                    if fname == "middle":
                        abd_vals.append(jnp.zeros((), dtype=kp.dtype))
                    else:
                        b_i = 4 * FINGERS.index(fname) + 1
                        lat_i = jnp.arcsin(jnp.clip(jnp.dot(bones_h[b_i], a_ulnar), -1.0, 1.0))
                        abd_vals.append(mid_lat - lat_i)
                abd_vec = jnp.stack(abd_vals)
                theta_init = theta_init.at[jnp.asarray(abd_idx_np)].set(jnp.asarray(abd_sign_np) * abd_vec)

            thumb_vecs = jnp.concatenate([bones_h[jnp.asarray(_THUMB_BONE_INDICES)], n_h[0:1]], axis=0)
            x_thumb = (thumb_vecs @ r_init).reshape(12)
            th_thumb = jnp.asarray(thumb_a_np) @ x_thumb + jnp.asarray(thumb_b_np)
            theta_init = theta_init.at[jnp.asarray(thumb_idx_np)].set(th_thumb)

            d_thumb_pinky = jnp.linalg.norm(pulp_h[4] - pulp_h[0])
            if pinky_cmc_idx >= 0:
                cup = 0.35 * smoothstep01((0.080 - d_thumb_pinky) / 0.050)
                theta_init = theta_init.at[pinky_cmc_idx].set(cup)
            theta_init = jnp.clip(theta_init, q_lo_j, q_hi_j)

            knuckle_rest = jnp.asarray(knuckle_rest_np)
            p_open = (
                kp[WRIST][None, :]
                + gamma[:, None] * (kp[base_ids] - kp[WRIST][None, :])
                + gamma[:, None] * (pulp_h - kp[base_ids])
            )
            p_init_zero = fk_only(jnp.zeros(3, dtype=kp.dtype), r_init, theta_init)
            tac_link = jnp.asarray(tactile_link_np)
            tac_loc = jnp.asarray(tactile_local_np)
            tac_w_zero = (
                jnp.einsum("fij,fj->fi", p_init_zero[tac_link, :3, :3], tac_loc) + p_init_zero[tac_link, :3, 3]
            )
            knuckle_h_mid = 0.5 * (kp[INDEX_MCP] + kp[MIDDLE_MCP])
            knuckle_r_mid = 0.5 * (knuckle_rest[1] + knuckle_rest[2])
            t_knuckle = knuckle_h_mid - r_init @ knuckle_r_mid
            t_tips = jnp.mean(p_open - tac_w_zero, axis=0)
            t_init = 0.65 * t_knuckle + 0.35 * t_tips

            p_open_anchored = t_init[None, :] + (knuckle_rest @ r_init.T) + gamma[:, None] * (pulp_h - kp[base_ids])

            pair_i = jnp.asarray(pair_i_np)
            pair_j = jnp.asarray(pair_j_np)
            pair_prio = jnp.asarray(pair_prio_np)
            tips_kp = kp[jnp.asarray(TIP_KEYPOINTS)]
            v_pad_pairs = pulp_h[pair_j] - pulp_h[pair_i]
            v_tip_pairs = tips_kp[pair_j] - tips_kp[pair_i]
            d_tip_pairs = jnp.linalg.norm(v_tip_pairs, axis=-1)
            b_tip = smoothstep01((jnp.linalg.norm(v_pad_pairs, axis=-1) - d_tip_pairs) / 0.005) * smoothstep01(
                (0.014 - d_tip_pairs) / 0.006
            )
            v_h_pairs = (1.0 - b_tip)[:, None] * v_pad_pairs + b_tip[:, None] * v_tip_pairs
            d_h_pairs = jnp.linalg.norm(v_h_pairs, axis=-1)
            g_pinch_raw = smoothstep01((d_act - d_h_pairs) / jnp.maximum(d_act - d_inner, 1e-6))
            pinch_enabled = jnp.where(w_pinch0 > 0.0, 1.0, 0.0)
            g_pinch = pinch_enabled * g_pinch_raw
            scale_pair = (1.0 - g_pinch) * 0.5 * (gamma[pair_i] + gamma[pair_j]) + g_pinch * 1.0
            v_target_pairs = scale_pair[:, None] * v_h_pairs
            w_pair = pair_prio * w_pinch0 * g_pinch

            j_best_p0 = jnp.argmin(d_h_pairs[:4])
            f_best_opp = j_best_p0 + 1
            g_approach = pinch_enabled * smoothstep01((0.085 - d_h_pairs[j_best_p0]) / 0.060)
            v_best_opp = v_target_pairs[j_best_p0]
            mid_pinch_open = 0.5 * (p_open_anchored[0] + p_open_anchored[f_best_opp])
            p_pinch_consistent = p_open_anchored.at[0].set(
                (1.0 - g_approach) * p_open_anchored[0] + g_approach * (mid_pinch_open - 0.5 * v_best_opp)
            )
            p_target = p_pinch_consistent.at[f_best_opp].set(
                (1.0 - g_approach) * p_open_anchored[f_best_opp] + g_approach * (mid_pinch_open + 0.5 * v_best_opp)
            )

            finger_gate = jnp.zeros(5, dtype=kp.dtype)
            pg = pair_prio * g_pinch
            finger_gate = finger_gate.at[pair_i].max(pg)
            finger_gate = finger_gate.at[pair_j].max(pg)

            w_tip_vec = w_tip0 * (1.0 - 0.50 * finger_gate)
            w_pad_vec = w_pad0 * (1.0 - 0.85 * finger_gate)
            w_bone_finger = w_bone0 * (1.0 - 0.85 * finger_gate)
            w_bone_reg = jnp.repeat(w_bone_finger, 3) * jnp.asarray(style_valid_np)
            w_init_eff = w_init0 * (1.0 - 0.85 * jnp.max(finger_gate))
            w_wpos_eff = w_wpos * (1.0 - 0.65 * jnp.max(finger_gate))
            w_wrot_eff = w_wrot * (1.0 - 0.65 * jnp.max(finger_gate))

            e_reg_h = unit_vec(kp[jnp.asarray(reg_b_np)] - kp[jnp.asarray(reg_a_np)])

            q_init_cur = jnp.concatenate([t_init, omega_init, theta_init])
            dt_init = t_init - state.q_init_prev[:3]
            dth_init = theta_init - state.q_init_prev[6:]
            r_init_prev = rodrigues(state.q_init_prev[3:6])
            cos_dw = 0.5 * (jnp.trace(r_init @ r_init_prev.T) - 1.0)

            is_reset = (
                (state.frame_idx == 0)
                | (inp.explicit_reset > 0.5)
                | (inp.jump_reset > 0.5)
                | (jnp.linalg.norm(dt_init) > inp.pos_jump_thresh)
                | (cos_dw < inp.rot_jump_cos)
                | (jnp.max(jnp.abs(dth_init)) > 1.0)
            )
            has_prev = jnp.where(is_reset, 0.0, 1.0)

            lo_t = inp.lo_t
            hi_t = inp.hi_t
            lo_th = inp.lo_th
            hi_th = inp.hi_th

            r_prev = quat_to_rmat(state.x[3:7])
            r_sm_target = (r_init @ r_init_prev.T) @ r_prev
            t_sm_target = jnp.clip(state.x[:3] + dt_init, lo_t, hi_t)
            th_sm_target = jnp.clip(state.x[7:] + dth_init, lo_th, hi_th)

            x_warm = jnp.concatenate([t_sm_target, rmat_to_quat(r_sm_target), th_sm_target])
            x_init = jnp.concatenate([jnp.clip(t_init, lo_t, hi_t), quat_init, jnp.clip(theta_init, lo_th, hi_th)])
            x0 = jnp.where(is_reset, x_init, x_warm)

            tr_step = jnp.concatenate(
                [jnp.full(3, 0.025, dtype=kp.dtype), jnp.full(3, 0.15, dtype=kp.dtype), jnp.full(nj, 0.20, dtype=kp.dtype)]
            )
            cost_scale = 1e-4
            lm_diag = jnp.concatenate(
                [jnp.full(3, 4.0, dtype=kp.dtype), jnp.full(3, 0.25, dtype=kp.dtype), jnp.full(nj, 0.15, dtype=kp.dtype)]
            )

            belly_loc = jnp.asarray(belly_local_np)
            style_link = jnp.asarray(style_link_np)
            style_axis = jnp.asarray(style_axis_np)
            cap_link = jnp.asarray(cap_link_np)
            cap_p0 = jnp.asarray(cap_p0_np)
            cap_p1 = jnp.asarray(cap_p1_np)
            cap_r = jnp.asarray(cap_r_np)
            self_ci = jnp.asarray(self_pairs_np[:, 0])
            self_cj = jnp.asarray(self_pairs_np[:, 1])
            self_pid = jnp.asarray(self_pair_id_np)
            recess_pair = jnp.asarray(recess_pair_np)

            palm_eq = jnp.asarray(palm_eq_np)
            palm_eq_coarse = jnp.asarray(palm_eq_coarse_np)
            palm_test_link = jnp.asarray(palm_test_link_np)
            palm_axis = jnp.asarray(palm_axis_np)
            palm_cover = jnp.asarray(palm_cover_np)
            palm_pts = jnp.asarray(sub_palm_pts)

            pen_ineq = jnp.concatenate(
                [
                    jnp.full(n_palm_rows + n_hh_rows, 1e7, dtype=kp.dtype),
                    jnp.full(2 * nv, 1e9, dtype=kp.dtype),
                ]
            )

            use_pred = inp.x_pred is not None and inp.has_pred is not None  # inputs built without the prediction
            if use_pred:
                has_acc = has_prev * inp.has_pred
                t_pred = jnp.clip(inp.x_pred[:3], lo_t, hi_t)
                r_pred = quat_to_rmat(inp.x_pred[3:7])
                th_pred = jnp.clip(inp.x_pred[7:], lo_th, hi_th)
                j_acc_rows = jnp.diag(
                    has_acc
                    * jnp.concatenate(
                        [
                            jnp.full(3, w_acc_t * _MM, dtype=kp.dtype),
                            jnp.full(3, w_acc_r, dtype=kp.dtype),
                            jnp.full(nj, w_acc_j, dtype=kp.dtype),
                        ]
                    )
                )

            ws_x0 = jnp.where(is_reset, jnp.zeros_like(state.ws_x), state.ws_x)
            ws_z0 = jnp.where(is_reset, jnp.zeros_like(state.ws_z), state.ws_z)

            def palm_constraints(p_all: Any, jpt_fn: Any) -> tuple[Any, Any]:
                p_stop = jax.lax.stop_gradient(p_all)
                t_palm = p_stop[palm_link_idx]
                rp_s, pp_s = t_palm[:3, :3], t_palm[:3, 3]
                tk_s = p_stop[palm_test_link]
                xa_w = jnp.einsum("cij,ckj->cki", tk_s[:, :3, :3], palm_axis) + tk_s[:, None, :3, 3]
                xa_p = jnp.einsum("ji,ckj->cki", rp_s, xa_w - pp_s[None, None, :])
                va = jnp.einsum("cjk,hk->cjh", xa_p, palm_eq[:, :3]) + palm_eq[None, None, :, 3]
                lba = jnp.max(va, axis=-1)
                ja = jnp.argmin(lba, axis=-1)
                ar_c = jnp.arange(n_palm_rows)
                coarse = lba[ar_c, ja] - palm_cover
                coarse_out = (palm_axis[ar_c, ja], palm_cover, jnp.argmax(va[ar_c, ja], axis=-1))

                def refine_palm(_: Any) -> tuple[Any, Any, Any]:
                    xs_w = jnp.einsum("cij,csj->csi", tk_s[:, :3, :3], palm_pts) + tk_s[:, None, :3, 3]
                    xs_p = jnp.einsum("ji,csj->csi", rp_s, xs_w - pp_s[None, None, :])
                    cq = jnp.max(
                        jnp.einsum("csk,hk->csh", xs_p, palm_eq_coarse[:, :3]) + palm_eq_coarse[None, None, :, 3],
                        axis=-1,
                    )
                    cands = []
                    cq_work = cq
                    for _ in range(_PALM_CANDS):
                        j_min = jnp.argmin(cq_work, axis=-1)
                        cands.append(j_min)
                        cq_work = cq_work.at[ar_c, j_min].set(jnp.inf)
                    cand_idx = jnp.stack(cands, axis=-1)
                    xc = jnp.take_along_axis(xs_p, cand_idx[..., None], axis=1)
                    val_f = jnp.einsum("ckj,hj->ckh", xc, palm_eq[:, :3]) + palm_eq[None, None, :, 3]
                    lb_f = jnp.max(val_f, axis=-1)
                    j_best = jnp.argmin(lb_f, axis=-1)
                    pt_idx = jnp.take_along_axis(cand_idx, j_best[:, None], axis=1)[:, 0]
                    pl_idx = jnp.argmax(val_f[ar_c, j_best], axis=-1)
                    return palm_pts[ar_c, pt_idx], jnp.zeros_like(palm_cover), pl_idx

                loc_pt, off_r, pl_id = jax.lax.cond(
                    jnp.min(coarse) * _MM < 8.0,
                    refine_palm,
                    lambda _: coarse_out,
                    None,
                )
                tk = p_all[palm_test_link]
                xw = jnp.einsum("cij,cj->ci", tk[:, :3, :3], loc_pt) + tk[:, :3, 3]
                rp, pp = p_all[palm_link_idx, :3, :3], p_all[palm_link_idx, :3, 3]
                xp = jnp.einsum("ji,cj->ci", rp, xw - pp[None, :])
                n_pl = palm_eq[pl_id, :3]
                b_pl = palm_eq[pl_id, 3]
                gap_mm = (jnp.sum(xp * n_pl, axis=-1) + b_pl - off_r) * _MM

                j_lk = jpt_fn(palm_test_link, xw)
                j_plm = jpt_fn(jnp.full(n_palm_rows, palm_link_idx, dtype=jnp.int64), xw)
                dx_p = jnp.einsum("ji,cjk->cik", rp, j_lk - j_plm)
                g_palm = -_MM * jnp.einsum("ci,cik->ck", n_pl, dx_p)
                h_palm = gap_mm - 4.2
                return g_palm, h_palm

            def gn_body(_iter_i: Any, carry: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
                x_cur, ws_x, ws_z = carry
                p_all, jv_all, jw_all, o_links = fk_and_jac(x_cur)

                def jpt(l_ids: Any, pts_w: Any) -> Any:
                    return jv_all[l_ids] - skew(pts_w - o_links[l_ids]) @ jw_all[l_ids]

                def jdir(l_ids: Any, dirs_w: Any) -> Any:
                    return -skew(dirs_w) @ jw_all[l_ids]

                t_cur = x_cur[:3]
                r_cur = p_all[0, :3, :3]
                th_cur = x_cur[7:]

                t_tip = p_all[tac_link]
                p_tac = jnp.einsum("fij,fj->fi", t_tip[:, :3, :3], tac_loc) + t_tip[:, :3, 3]
                j_tac = jpt(tac_link, p_tac)

                r_tip = (w_tip_vec[:, None] * (p_tac - p_target) * _MM).reshape(-1)
                j_tip_rows = (w_tip_vec[:, None, None] * _MM * j_tac).reshape(15, nv)

                v_r_pairs = p_tac[pair_j] - p_tac[pair_i]
                r_pinch = (w_pair[:, None] * (v_r_pairs - v_target_pairs) * _MM).reshape(-1)
                j_pinch_rows = (w_pair[:, None, None] * _MM * (j_tac[pair_j] - j_tac[pair_i])).reshape(30, nv)

                belly_w = jnp.einsum("fij,fj->fi", t_tip[:, :3, :3], belly_loc)
                r_pad = (w_pad_vec[:, None] * _SQRT_HALF * (belly_w - n_h)).reshape(-1)
                j_pad_rows = (w_pad_vec[:, None, None] * _SQRT_HALF * jdir(tac_link, belly_w)).reshape(15, nv)

                axes_w = jnp.einsum("rij,rj->ri", p_all[style_link, :3, :3], style_axis)
                r_bone = (w_bone_reg[:, None] * _SQRT_HALF * (axes_w - e_reg_h)).reshape(-1)
                j_bone_rows = (w_bone_reg[:, None, None] * _SQRT_HALF * jdir(style_link, axes_w)).reshape(45, nv)

                rot_err_init = quat_to_aa(rmat_to_quat(r_init.T @ r_cur))
                r_prior = jnp.concatenate(
                    [
                        w_wpos_eff * _MM * (t_cur - t_init),
                        w_wrot_eff * rot_err_init,
                        jnp.full(nj, w_init_eff, dtype=kp.dtype) * (th_cur - theta_init),
                    ]
                )
                j_prior_diag = jnp.concatenate(
                    [
                        jnp.full(3, w_wpos_eff * _MM, dtype=kp.dtype),
                        jnp.full(3, w_wrot_eff, dtype=kp.dtype),
                        jnp.full(nj, w_init_eff, dtype=kp.dtype),
                    ]
                )
                j_prior_rows = jnp.diag(j_prior_diag)

                rot_err_sm = quat_to_aa(rmat_to_quat(r_sm_target.T @ r_cur))
                w_st, w_sr, w_sj = 8.0, 20.0, 10.0
                r_smooth = has_prev * jnp.concatenate(
                    [
                        w_st * _MM * (t_cur - t_sm_target),
                        w_sr * rot_err_sm,
                        jnp.full(nj, w_sj, dtype=kp.dtype) * (th_cur - th_sm_target),
                    ]
                )
                j_smooth_diag = has_prev * jnp.concatenate(
                    [
                        jnp.full(3, w_st * _MM, dtype=kp.dtype),
                        jnp.full(3, w_sr, dtype=kp.dtype),
                        jnp.full(nj, w_sj, dtype=kp.dtype),
                    ]
                )
                j_smooth_rows = jnp.diag(j_smooth_diag)
                if use_pred:
                    r_acc = has_acc * jnp.concatenate(
                        [
                            w_acc_t * _MM * (t_cur - t_pred),
                            w_acc_r * quat_to_aa(rmat_to_quat(r_pred.T @ r_cur)),
                            w_acc_j * (th_cur - th_pred),
                        ]
                    )
                    r_smooth = jnp.concatenate([r_smooth, r_acc])
                    j_smooth_rows = jnp.concatenate([j_smooth_rows, j_acc_rows], axis=0)

                tc = p_all[cap_link]
                cp0 = jnp.einsum("cij,cj->ci", tc[:, :3, :3], cap_p0) + tc[:, :3, 3]
                cp1 = jnp.einsum("cij,cj->ci", tc[:, :3, :3], cap_p1) + tc[:, :3, 3]
                sa, tb, dist_cc = seg_params_and_dist(cp0[self_ci], cp1[self_ci], cp0[self_cj], cp1[self_cj])
                raw_gap_mm = (dist_cc - cap_r[self_ci] - cap_r[self_cj]) * _MM
                eff_gap_mm = raw_gap_mm + (m_self_mm + 9.0) * recess_pair * g_pinch[self_pid]

                if self_rows_all:
                    k_sel = jnp.arange(len(self_pairs_np))
                else:
                    per_pair = len(self_pairs_np) // n_finger_pairs
                    best_in_pair = jnp.argmin(eff_gap_mm.reshape(n_finger_pairs, per_pair), axis=-1)
                    k_sel = best_in_pair + per_pair * jnp.arange(n_finger_pairs)
                gap_pair = eff_gap_mm[k_sel]
                pa = cp0[self_ci[k_sel]] + sa[k_sel, None] * (cp1[self_ci[k_sel]] - cp0[self_ci[k_sel]])
                pb = cp0[self_cj[k_sel]] + tb[k_sel, None] * (cp1[self_cj[k_sel]] - cp0[self_cj[k_sel]])
                n_self = (pa - pb) / dist_cc[k_sel, None]
                act_self = (m_self_mm - gap_pair) > 0.0
                r_self = w_self0 * jnp.maximum(m_self_mm - gap_pair, 0.0)
                j_self_rows = (-w_self0 * _MM * act_self)[:, None] * jnp.einsum(
                    "pi,pik->pk",
                    n_self,
                    jpt(cap_link[self_ci[k_sel]], pa) - jpt(cap_link[self_cj[k_sel]], pb),
                )

                c_own = cp0.shape[0]
                a0_rep = jnp.repeat(cp0, c_own, axis=0)
                a1_rep = jnp.repeat(cp1, c_own, axis=0)
                b0_tile = jnp.tile(oh_p0_c, (c_own, 1))
                b1_tile = jnp.tile(oh_p1_c, (c_own, 1))
                sa_h, tb_h, dist_hh = seg_params_and_dist(a0_rep, a1_rep, b0_tile, b1_tile)
                g_mat = (dist_hh - jnp.repeat(cap_r, c_own) - jnp.tile(inp.oh_r, c_own)).reshape(c_own, c_own) * _MM
                g_hh_2, k_hh_2 = smallest_two_per_row(g_mat)
                g_hh = g_hh_2.reshape(n_hh_rows)
                k_hh = k_hh_2.reshape(n_hh_rows)
                own_rep = jnp.repeat(jnp.arange(c_own), 2)
                flat_hh = own_rep * c_own + k_hh
                qa = cp0[own_rep] + sa_h[flat_hh, None] * (cp1[own_rep] - cp0[own_rep])
                qb = oh_p0_c[k_hh] + tb_h[flat_hh, None] * (oh_p1_c[k_hh] - oh_p0_c[k_hh])
                n_hh = (qa - qb) / dist_hh[flat_hh, None]
                act_hh_soft = (inp.has_oh > 0.5) & ((m_hh_mm - g_hh) > 0.0)
                r_hh = jnp.where(act_hh_soft, w_hh0 * (m_hh_mm - g_hh), 0.0)
                j_qa = jpt(cap_link[own_rep], qa)
                d_ghh = _MM * jnp.einsum("ci,cik->ck", n_hh, j_qa)
                j_hh_rows = jnp.where(act_hh_soft[:, None], -w_hh0 * d_ghh, 0.0)

                act_hh_hard = (inp.has_oh > 0.5) & (g_hh < 80.0)
                g_hh_ineq = jnp.where(act_hh_hard[:, None], -d_ghh, 0.0)
                h_hh_ineq = jnp.where(act_hh_hard, g_hh - 3.0, 100.0)

                g_palm, h_palm = palm_constraints(p_all, jpt)

                ub_v = jnp.concatenate(
                    [
                        jnp.minimum(hi_t - t_cur, tr_step[:3]),
                        tr_step[3:6],
                        jnp.minimum(hi_th - th_cur, tr_step[6:]),
                    ]
                )
                lb_v = jnp.concatenate(
                    [
                        jnp.maximum(lo_t - t_cur, -tr_step[:3]),
                        -tr_step[3:6],
                        jnp.maximum(lo_th - th_cur, -tr_step[6:]),
                    ]
                )
                ub_v = jnp.maximum(ub_v, lb_v)

                r_base = jnp.concatenate([r_tip, r_pinch, r_pad, r_bone, r_prior, r_smooth, r_self, r_hh])
                j_base = jnp.concatenate(
                    [j_tip_rows, j_pinch_rows, j_pad_rows, j_bone_rows, j_prior_rows, j_smooth_rows, j_self_rows, j_hh_rows],
                    axis=0,
                )

                q_mat = cost_scale * (j_base.T @ j_base) + jnp.diag(lm_diag)
                c_vec = cost_scale * (j_base.T @ r_base)
                g_ineq = jnp.concatenate([g_palm, g_hh_ineq, jnp.eye(nv, dtype=kp.dtype), -jnp.eye(nv, dtype=kp.dtype)], axis=0)
                h_ineq = jnp.concatenate([h_palm, h_hh_ineq, ub_v, -lb_v])
                ws_in = (ws_x, jnp.zeros(0, dtype=kp.dtype), ws_z)
                res = eqp.solve(q_mat, c_vec, g_ineq, h_ineq, penalty=pen_ineq, eps_abs=qp_tol, warm_start=ws_in)
                v_step = jnp.clip(res.x, lb_v, ub_v)

                t_next = jnp.clip(t_cur + v_step[:3], lo_t, hi_t)
                q_next = quat_mul(x_cur[3:7], quat_exp(v_step[3:6]))
                q_next = q_next / jnp.maximum(jnp.linalg.norm(q_next), 1e-12)
                th_next = jnp.clip(th_cur + v_step[6:], lo_th, hi_th)
                x_next = jnp.concatenate([t_next, q_next, th_next])
                return x_next, v_step, res.z

            k_eff = jnp.where(is_reset, inp.k_first, inp.k_steady)
            x_sol, ws_x_out, ws_z_out = jax.lax.fori_loop(
                jnp.int32(0),
                k_eff,
                gn_body,
                (x0, ws_x0, ws_z0),
            )

            t_sol = x_sol[:3]
            r_sol = quat_to_rmat(x_sol[3:7])
            th_sol = x_sol[7:]
            p_final = fk_only(t_sol, r_sol, th_sol)

            t_tip_f = p_final[tac_link]
            tac_c = jnp.einsum("fij,fj->fi", t_tip_f[:, :3, :3], tac_loc) + t_tip_f[:, :3, 3]
            tc_f = p_final[cap_link]
            cp0_c = jnp.einsum("cij,cj->ci", tc_f[:, :3, :3], cap_p0) + tc_f[:, :3, 3]
            cp1_c = jnp.einsum("cij,cj->ci", tc_f[:, :3, :3], cap_p1) + tc_f[:, :3, 3]

            d_thumb_opp = d_h_pairs[:4]
            j_best_pair = jnp.argmin(d_thumb_opp)
            j_best_finger = j_best_pair + 1
            v_pinch_tgt_c = v_target_pairs[j_best_pair]

            tip_err_m = jnp.mean(jnp.linalg.norm(tac_c - p_target, axis=-1))
            pinch_err_m = jnp.linalg.norm((tac_c[j_best_finger] - tac_c[0]) - v_pinch_tgt_c)

            t_out = jnp.where(is_left, t_sol @ mirror_x, t_sol)
            r_out = jnp.where(is_left, mirror_x @ r_sol @ robot_mirror, r_sol)
            quat_out = rmat_to_quat(r_out)
            omega_p = quat_to_aa(quat_out)
            omega_out = jnp.where(state.frame_idx > 0, aa_nearest(omega_p, state.omega_out), omega_p)
            th_out = jnp.where(is_left, th_sol * left_sign, th_sol)
            q_out = jnp.concatenate([t_out, omega_out, th_out])

            tips_out = jnp.where(is_left, tac_c @ mirror_x, tac_c)
            cp0_out = jnp.where(is_left, cp0_c @ mirror_x, cp0_c)
            cp1_out = jnp.where(is_left, cp1_c @ mirror_x, cp1_c)
            p_target_out = jnp.where(is_left, p_target @ mirror_x, p_target)
            v_pinch_out = jnp.where(is_left, v_pinch_tgt_c @ mirror_x, v_pinch_tgt_c)

            next_state = TeleopKernelState(
                x=x_sol,
                q_init_prev=q_init_cur,
                ws_x=ws_x_out,
                ws_z=ws_z_out,
                finger_scale=gamma,
                frame_idx=state.frame_idx + jnp.int32(1),
                omega_out=omega_out,
            )
            return (
                next_state,
                q_out,
                quat_out,
                tips_out,
                tip_err_m,
                pinch_err_m,
                cp0_out,
                cp1_out,
                p_target_out,
                v_pinch_out,
                j_best_finger,
                has_prev,
            )

        return step_jit, n_ineq


__all__ = [
    "DexterousTeleopRetargeter",
    "TeleopKernelInput",
    "TeleopKernelState",
    "teleop_unsupported_reason",
]
