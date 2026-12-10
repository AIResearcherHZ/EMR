"""Strictly causal single-frame streaming retargeter for dexterous robot hands."""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import elastiqp.jax as eqp
import jax
import jax.numpy as jnp
import numpy as np
from frax.utils.rotation_utils import quat_wxyz_to_rmat, rmat_to_quat_wxyz

from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.human.hand import PAD_NORMAL_RADIUS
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
from extreme_motion_retargeting.robots.humanoid import farthest_points
from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64
from extreme_motion_retargeting.tasks.dexterous.bimanual import (
    LEFT_NEGATED_JOINTS,
    ROBOT_LOCAL_MIRROR,
    _segment_distance,
)
from extreme_motion_retargeting.tasks.dexterous.init import FUSED_HINGE, LONG_FINGERS, fused_rest_bends
from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap, default_thumb_map, thumb_joint_indices
from extreme_motion_retargeting.tasks.locomotion.constraints import segment_closest_points
from extreme_motion_retargeting.tasks.teleop.config import SHIPPED_DEXTEROUS_ROBOTS, DexterousTeleopConfig
from extreme_motion_retargeting.tasks.teleop.filters import (
    FlatLayout,
    SE3KalmanParams,
    flat_euro_step_xp,
    flat_kf_step_xp,
    flat_so3_euro_step_xp,
    joint_limiter_step_xp,
    make_chunked_scan,
    pos_gate_step_xp,
    quat_conj_xp,
    quat_exp_xp,
    quat_log_xp,
    quat_mul_xp,
    quat_norm_xp,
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
_PALM_FINE_PTS = 16
_MAX_STREAM_DT = 0.1
_JOINT_STOP_RAD = 0.085
# Weights of the acceleration rows (per mm, per rad, per rad): each step is pulled toward the constant-velocity
# prediction of the last two commands (wrist translation, wrist rotation, joints). Without them only the joint
# limiter's acceleration box bounds a step's change of velocity; a solve that wants more than the box lands on
# its far side every frame, and the command oscillates bang-bang between the box's two ends (period 2, amplitude
# a_cap dt^2) even on a smooth input.
_ACC_W_T = 8.0
_ACC_W_R = 60.0
_ACC_W_J = 600.0
# Finger-finger self rows: one hinge row per capsule pair. False: one row per finger pair, on the pair's closest
# capsules; neighbouring fingers sit within the clearance on most frames, the closest capsule pair hops as the
# fingers curl, the row's point and direction jump with it, and the joints twitch (SHARPA Wave on a fast GRAB
# clip: 9.2 -> 2.1 one-frame twitches per 100 frames, 22.6 -> 3.5 zigzags; self-penetration and tip error unchanged).
_SELF_ROWS_ALL = True
_PAIR_INDICES = tuple((i, j) for i in range(5) for j in range(i + 1, 5))
_THUMB_BONE_INDICES = (1, 2, 3)
_DIP_IDS = np.asarray([FINGER_KEYPOINTS[f][2] for f in FINGERS])
_BASE_IDS = np.asarray([FINGER_KEYPOINTS[f][0] for f in FINGERS])
_PROX_IDS = np.asarray([FINGER_KEYPOINTS[f][1] for f in FINGERS])
_TIP_IDS = np.asarray(TIP_KEYPOINTS)


def _uvec_xp(v: Any, xp: Any = np) -> Any:
    return v / xp.maximum(xp.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _kinematic_normals_xp(kp: Any, xp: Any = np) -> Any:
    fp = _uvec_xp(kp[MIDDLE_MCP] - kp[WRIST], xp)
    ar = kp[PINKY_MCP] - kp[INDEX_MCP]
    au = _uvec_xp(ar - xp.sum(ar * fp) * fp, xp)
    pp = xp.cross(fp, au)
    e_dist = _uvec_xp(kp[_TIP_IDS] - kp[_DIP_IDS], xp)
    e_prox = _uvec_xp(kp[_PROX_IDS] - kp[_BASE_IDS], xp)
    u0 = 0.80 * au + 0.60 * pp
    u_opp = _uvec_xp(u0 - xp.sum(u0 * e_dist[0]) * e_dist[0], xp)
    b0 = e_dist[0] - e_prox[0]
    bend = b0 - xp.sum(b0 * e_dist[0]) * e_dist[0]
    bn = xp.linalg.norm(bend)
    bu = bend / xp.maximum(bn, 1e-12)
    bu, wb = xp.where(xp.sum(bu * u_opp) < 0.0, -bu, bu), xp.clip((bn - 0.25) / 0.35, 0.0, 1.0)
    n_th = _uvec_xp((1.0 - 0.5 * wb) * u_opp + 0.5 * wb * bu, xp)
    pr4 = e_prox[1:] - xp.sum(e_prox[1:] * pp[None, :], axis=-1, keepdims=True) * pp[None, :]
    pn4 = xp.linalg.norm(pr4, axis=-1, keepdims=True)
    fi4 = xp.where(pn4 > 0.3, pr4 / xp.maximum(pn4, 1e-12), fp[None, :])
    return xp.concatenate([n_th[None, :], _uvec_xp(xp.cross(-xp.cross(pp[None, :], fi4), e_dist[1:]), xp)], axis=0)


def _pulp_from_kp_xp(kp: Any, normals: Any, xp: Any = np) -> Any:
    tip = kp[_TIP_IDS]
    dip = kp[_DIP_IDS]
    return 0.5 * (tip + dip) + 0.42 * xp.linalg.norm(tip - dip, axis=-1, keepdims=True) * normals


def _check_palm(kp: np.ndarray) -> None:
    """Reject keypoints without a palm frame (e.g. a lost track sent as zeros) before any state changes."""
    f = kp[MIDDLE_MCP] - kp[WRIST]
    a = kp[PINKY_MCP] - kp[INDEX_MCP]
    fl = float(np.linalg.norm(f))
    if fl < 0.005 or float(np.linalg.norm(np.cross(f / max(fl, 1e-12), a))) < 0.005:
        raise ValueError("keypoints have no palm frame (wrist, index/middle/pinky knuckles collapsed); frame skipped")


def _horner_jnp(coef: jax.Array, x: jax.Array) -> jax.Array:
    """Evaluate ascending-power polynomials ``sum_k coef[:, k] * x**k`` via Horner's rule."""
    out = coef[:, -1] + 0.0 * x
    for k in range(coef.shape[1] - 2, -1, -1):
        out = out * x + coef[:, k]
    return out


def _fit_poly_flex_jnp(
    th_flex: jax.Array,
    pf_col: jax.Array,
    pf_coef: jax.Array,
    pf_dcoef: jax.Array,
    pf_tgt: jax.Array,
    q_lo_flex: jax.Array,
    q_hi_flex: jax.Array,
    iters: int = 10,
) -> jax.Array:
    """Refine initial flexion angles for nonlinearly coupled columns via projected 1-D Gauss-Newton.

    Matches :func:`extreme_motion_retargeting.tasks.dexterous.init._fit_column` closely while keeping
    each iterate inside ``[q_lo_flex, q_hi_flex]`` (the verified monotone domain) and guarding against
    near-zero derivatives."""
    th = jnp.clip(th_flex, q_lo_flex, q_hi_flex)
    for _ in range(iters):
        th_h = th[pf_col]
        g_h = _horner_jnp(pf_dcoef, th_h)
        r_h = _horner_jnp(pf_coef, th_h) - pf_tgt
        num = jnp.zeros_like(th).at[pf_col].add(g_h * r_h)
        den = jnp.zeros_like(th).at[pf_col].add(g_h * g_h)
        th = jnp.clip(th - num / jnp.maximum(den, 1e-12), q_lo_flex, q_hi_flex)
    return th


def teleop_unsupported_reason(robot: str) -> str | None:
    """Why ``robot`` is not shipped for dexterous teleoperation (``None`` when it is).

    Raises ``FileNotFoundError`` for an unknown robot name (so callers such as the CLI can report an
    invalid choice); returns a descriptive reason for non-hand robots, hands without a 21-keypoint
    spec, or offline-only hands outside :data:`SHIPPED_DEXTEROUS_ROBOTS` (e.g. ``wuji_hand2``)."""
    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.robots.config import RobotConfig
    from extreme_motion_retargeting.tasks.teleop.config import HAND_KEYPOINT_SPECS

    entry = params.ROBOTS.get(robot)
    if entry is not None and entry.kind != "hand":
        return (
            f"{robot}: not a dexterous hand (kind={entry.kind!r}); "
            "use scripts/teleop/locomotion.py for humanoids, or choose one of "
            f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    rcfg = RobotConfig.load(robot)
    if rcfg.name not in HAND_KEYPOINT_SPECS:
        return (
            f"{rcfg.name}: no 21-keypoint map is registered for teleop. "
            f"Supported hands: {', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    if rcfg.name not in SHIPPED_DEXTEROUS_ROBOTS:
        return (
            f"{rcfg.name}: offline-only (streaming accuracy and latency have not been measured); "
            f"retarget offline with scripts/retarget/dexterous.py, or teleoperate one of "
            f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    return None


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

        enable_x64()
        if isinstance(robot, DexterousTeleopConfig):
            self.config = cfg = robot.replace(**overrides) if overrides else robot
        elif config is not None:
            self.config = cfg = config.replace(**overrides) if overrides else config
        else:
            self.config = cfg = DexterousTeleopConfig.from_robot(
                robot, side=side, bimanual=bimanual, input_mode=input_mode, **overrides
            )
        self._robot_hand = rh = RobotHand.from_config(cfg.robot, dtype=torch.float64, device="cpu")
        self._mano_flat_hand_mean = bool(mano_flat_hand_mean)
        self._nj = int(rh.n_joints)
        self._nv = 6 + int(rh.n_joints)
        self._nq = 7 + int(rh.n_joints)
        self._num_caps = int(len(rh.capsules))

        p_rest = rh.link_poses(torch.zeros((1, rh.dof), dtype=torch.float64))[0].detach().cpu().numpy()
        li = rh.link_index
        klinks = cfg.keypoint_map.links
        self._robot_mid_ray_len = float(
            np.sum(
                np.linalg.norm(
                    np.diff(np.stack([p_rest[li[klinks[k]], :3, 3] for k in (0, 9, 10, 11, 12)]), axis=0), axis=-1
                )
            )
        )

        tactile_local = np.zeros((5, 3), dtype=np.float64)
        for f_i in range(5):
            p_idx = int(rh.tip_pad_index[f_i])
            mask = (rh.pad_valid[p_idx] & rh.pad_palmar_mask[p_idx] & rh.pad_tactile_mask[p_idx]).cpu().numpy()
            if not mask.any():
                mask = (rh.pad_valid[p_idx] & rh.pad_tactile_mask[p_idx]).cpu().numpy()
            pts = rh.pad_points_local[p_idx].detach().cpu().numpy()
            tactile_local[f_i] = pts[mask].mean(axis=0) if mask.any() else rh.apex_local[f_i].detach().cpu().numpy()
        self._tactile_local = tactile_local
        self._tactile_link = rh.tip_link_index.detach().cpu().numpy().astype(np.int64)

        knuckle_rest_r = np.zeros((5, 3), dtype=np.float64)
        finger_len_r = np.zeros(5, dtype=np.float64)
        for f_i, fname in enumerate(FINGERS):
            fspec = rh.config.fingers[fname]
            # Segment origins (proximal, middle, distal; a fused finger has no middle) and the pad point.
            pts = [p_rest[li[fspec.segment_links[seg]], :3, 3] for seg in fspec.segments]
            pts.append(p_rest[li[fspec.segment_links["distal"]], :3, :3] @ tactile_local[f_i] + pts[-1])
            knuckle_rest_r[f_i], finger_len_r[f_i] = (
                pts[0] - p_rest[0, :3, 3],
                sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:], strict=True)),
            )
        self._knuckle_rest_r = knuckle_rest_r
        self._finger_len_r = finger_len_r

        tp = None if cfg.thumb_map_path is None else Path(cfg.thumb_map_path)
        self._thumb_map = (
            default_thumb_map(rh) if tp is None else ThumbAffineMap.load(tp if tp.is_absolute() else REPO_ROOT / tp)
        )
        self._q_lower = rh.q_lower.detach().cpu().numpy().copy()
        self._q_upper = rh.q_upper.detach().cpu().numpy().copy()
        left_sign = np.ones(self._nj, dtype=np.float64)
        for jname in LEFT_NEGATED_JOINTS.get(cfg.robot, ()):
            left_sign[rh.joint_index[jname]] = -1.0
        self._left_joint_sign = left_sign
        self._robot_local_mirror = ROBOT_LOCAL_MIRROR.get(cfg.robot, np.diag([1.0, -1.0, 1.0])).astype(np.float64)
        self._cap_radii = rh.capsule_radius.detach().cpu().numpy().copy()

        self._calibration_explicit = calibration is not None
        self.calibration = calibration or CalibrationData(1.0, 1.0, 0.0, hand_scale=1.0)
        self._locked_finger_scale, self._scale_locked = (
            np.full(5, self.calibration.hand_scale, dtype=np.float64),
            bool(calibration is not None and abs(calibration.hand_scale - 1.0) > 1e-9),
        )

        self._mano_adapters: dict[str, Any] = {}
        self._mesh_apex_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        self._compile_s = 0.0
        self._is_compiled = False
        self._compiled_scan = None
        self._bimanual_jit = None
        self._bimanual_scan = None
        self._step_index = 0
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self._state_vec: dict[HandSide, jax.Array] = {}
        self._recovering_jump: dict[HandSide, int] = {"right": 0, "left": 0}
        self._last_world_caps: dict[HandSide, tuple[np.ndarray, np.ndarray] | None] = {"right": None, "left": None}
        self._last_timestamp: dict[HandSide, float | None] = {"right": None, "left": None}
        self._build_fused_kernel()
        self.reset()
        if warmup:
            self.warmup()

    @property
    def compiled_cache_size(self) -> int:
        return int(self._step_jit._cache_size())

    def _build_fused_kernel(self) -> None:
        rh = self._robot_hand
        kin = self._robot_hand.kinematics
        cfg = self.config
        num_j_all = len(kin.joints)
        num_links = len(kin.link_names)
        nj = self._nj
        nv = self._nv
        nq = self._nq
        n_caps = self._num_caps
        parents = tuple(int(p) for p in kin._parent.tolist())

        anc_np = np.zeros((num_links, num_j_all), dtype=np.float64)
        c_act_np = np.zeros((num_j_all, nj), dtype=np.float64)
        for k in range(num_j_all):
            anc_np[k + 1] = anc_np[parents[k]]
            anc_np[k + 1, k] = 1.0
            if int(kin._kind[k]) != 0:
                c_act_np[k, int(kin._src[k])] = float(kin._mult[k])

        origin_np = kin._origin.detach().cpu().numpy().copy()
        axis_np = kin._axis.detach().cpu().numpy().copy()
        orig_r_np = np.ascontiguousarray(origin_np[:, :3, :3])
        orig_p_np = np.ascontiguousarray(origin_np[:, :3, 3])
        src_np = kin._src.detach().cpu().numpy().copy()
        mult_np = kin._mult.detach().cpu().numpy().copy()
        off_np = kin._offset.detach().cpu().numpy().copy()
        kind_np = kin._kind.detach().cpu().numpy().copy()
        poly_row_np = np.asarray(kin._poly_rows, dtype=np.int64)
        has_poly = len(poly_row_np) > 0
        if has_poly:
            poly_src_np = kin._poly_src_np.copy()
            raw_pcoef = kin._poly_coef_np.copy()
            nz_cols = np.flatnonzero(np.any(raw_pcoef != 0.0, axis=0))
            p_deg = int(nz_cols[-1]) if len(nz_cols) else 0
            poly_coef_np = np.ascontiguousarray(raw_pcoef[:, : p_deg + 1])
            poly_dcoef_np = (
                np.ascontiguousarray(poly_coef_np[:, 1:] * np.arange(1, p_deg + 1, dtype=np.float64))
                if p_deg >= 1
                else np.zeros((len(poly_row_np), 1), dtype=np.float64)
            )
        else:
            poly_src_np = np.zeros(0, dtype=np.int64)
            poly_coef_np = np.zeros((0, 1), dtype=np.float64)
            poly_dcoef_np = np.zeros((0, 1), dtype=np.float64)

        w_r_np = rh.rest_palm_frame().detach().cpu().double().numpy().copy()
        q_lo_np = self._q_lower.copy()
        q_hi_np = self._q_upper.copy()
        flex_sign = float(rh.config.flexion_sign)
        # Eq. 5 hinges (MCP, PIP, DIP; FUSED_HINGE: a fused finger's PIP, the chord PIP -> tip) by
        # the theta column they drive, as GeometricInitializer groups them. With every flexion joint
        # actuated, three hinges per finger and distinct columns (SHARPA Wave, Dex5-1) each column
        # copies its hinge; with mimic/coupled followers (Linker Hand, Revo2, RP Hand) it fits the
        # column by least squares under the linear terms and, when any follower is nonlinear, refines
        # with 10 projected 1-D Gauss-Newton iterations (approximating GeometricInitializer._fit_column
        # within <0.01 deg on RP Hand while staying inside [q_lo, q_hi] and guarding den ~ 0).
        fused_np = np.asarray([rh.config.fingers[f].segments == FUSED_SEGMENTS for f in LONG_FINGERS])
        flex_groups: dict[int, list[tuple[int, tuple[float, ...]]]] = {}
        for i, fname in enumerate(LONG_FINGERS):
            for h, jname in enumerate(rh.config.fingers[fname].flexion_joints):
                col, law = rh.joint_coupling[jname]
                flex_groups.setdefault(int(col), []).append(
                    (4 * i + (FUSED_HINGE if fused_np[i] and h == 1 else h), tuple(float(v) for v in law))
                )
        flex_cols_np = np.asarray(sorted(flex_groups), dtype=np.int64)
        flex_w_np = np.zeros((len(flex_cols_np), 4 * len(LONG_FINGERS)))
        flex_b_np = np.zeros(len(flex_cols_np))
        poly_flex_entries: list[tuple[int, int, tuple[float, ...]]] = []
        for c_i, col in enumerate(flex_cols_np):
            hinges = flex_groups[int(col)]
            den = sum((law[1] if len(law) > 1 else 0.0) ** 2 for _, law in hinges)
            if den > 1e-12:
                for idx_h, law in hinges:
                    c0 = law[0] if len(law) > 0 else 0.0
                    c1 = law[1] if len(law) > 1 else 0.0
                    flex_w_np[c_i, idx_h] += c1 / den
                    flex_b_np[c_i] -= c1 * c0 / den
            else:
                flex_b_np[c_i] = 0.5 * (q_lo_np[int(col)] + q_hi_np[int(col)])
            if any(len(law) > 2 and any(v != 0.0 for v in law[2:]) for _, law in hinges):
                for idx_h, law in hinges:
                    poly_flex_entries.append((c_i, idx_h, law))
        has_poly_flex = len(poly_flex_entries) > 0
        if has_poly_flex:
            pf_deg = max(k for _, _, law in poly_flex_entries for k, v in enumerate(law) if v != 0.0)
            pf_col_np = np.asarray([e[0] for e in poly_flex_entries], dtype=np.int64)
            pf_hinge_np = np.asarray([e[1] for e in poly_flex_entries], dtype=np.int64)
            pf_coef_np = np.zeros((len(poly_flex_entries), pf_deg + 1), dtype=np.float64)
            for r_i, (_, _, law) in enumerate(poly_flex_entries):
                n_c = min(len(law), pf_deg + 1)
                pf_coef_np[r_i, :n_c] = law[:n_c]
            pf_dcoef_np = np.ascontiguousarray(pf_coef_np[:, 1:] * np.arange(1, pf_deg + 1, dtype=np.float64))
        else:
            pf_col_np = np.zeros(0, dtype=np.int64)
            pf_hinge_np = np.zeros(0, dtype=np.int64)
            pf_coef_np = np.zeros((0, 1), dtype=np.float64)
            pf_dcoef_np = np.zeros((0, 1), dtype=np.float64)
        fused_bend_np = fused_rest_bends(rh, "decomposed") if fused_np.any() else np.zeros((len(LONG_FINGERS), 2))
        abd_fingers = [f for f in LONG_FINGERS if rh.abduction_joint_index[f]]  # no Eq. 6 term without one
        abd_idx_np = np.asarray([rh.abduction_joint_index[f][0] for f in abd_fingers], dtype=np.int64)
        abd_sign_np = np.asarray([rh.abduction_sign[f] for f in abd_fingers], dtype=np.float64)
        thumb_idx_np = thumb_joint_indices(rh)
        thumb_a_np = self._thumb_map.A.copy()
        thumb_b_np = self._thumb_map.b.copy()
        pinky_cmc_idx = rh.joint_index.get("right_pinky_CMC", -1)

        tac_link_np = self._tactile_link.copy()
        tac_loc_np = self._tactile_local.copy()
        belly_loc_np = rh.belly_local.detach().cpu().numpy().copy()
        knuckle_rest_np = self._knuckle_rest_r.copy()
        finger_len_r_np = self._finger_len_r.copy()
        pad_link_all = rh.pad_link_index.detach().cpu().numpy()
        long_axis_all = rh.long_axis_local.detach().cpu().numpy()
        style_link_np = np.zeros(len(FINGER_REGIONS), dtype=np.int64)
        style_axis_np = np.zeros((len(FINGER_REGIONS), 3))
        style_valid_np = np.zeros(len(FINGER_REGIONS))
        for r_i, r_name in enumerate(FINGER_REGIONS):
            p_i = rh.region_pad_index.get(r_name)
            if p_i is not None:
                style_link_np[r_i], style_axis_np[r_i], style_valid_np[r_i] = (
                    int(pad_link_all[p_i]),
                    long_axis_all[p_i],
                    1.0,
                )

        cap_link_np = rh.capsule_link_index.detach().cpu().numpy().copy()
        cap_p0_np = rh.capsule_p0.detach().cpu().numpy().copy()
        cap_p1_np = rh.capsule_p1.detach().cpu().numpy().copy()
        cap_r_np = self._cap_radii.copy()
        self_pairs_np = rh.self_pairs.detach().cpu().numpy().copy()
        self_pid_np = rh.self_pair_id.detach().cpu().numpy().copy()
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
        palm_test_link_np = rh.palm_test_link_index.detach().cpu().numpy().copy()
        raw_palm_pts = rh.palm_test_points_local.detach().cpu().numpy()
        n_palm_rows = len(palm_test_link_np)
        n_fine = min(_PALM_FINE_PTS, raw_palm_pts.shape[1])
        sub_palm_pts = np.zeros((n_palm_rows, n_fine, 3), dtype=np.float64)
        for r_i in range(n_palm_rows):
            uniq = np.unique(np.round(raw_palm_pts[r_i], 6), axis=0)
            idx_fp = farthest_points(uniq, n_fine)
            sub_palm_pts[r_i] = uniq[
                np.pad(idx_fp, (0, n_fine - len(idx_fp)), mode="edge") if len(idx_fp) < n_fine else idx_fp
            ]

        bones_a_np = np.asarray([b[0] for b in BONES], dtype=np.int64)
        bones_b_np = np.asarray([b[1] for b in BONES], dtype=np.int64)
        reg_a_np = np.asarray([REGION_BOUNDS[r][0] for r in range(len(FINGER_REGIONS))], dtype=np.int64)
        reg_b_np = np.asarray([REGION_BOUNDS[r][1] for r in range(len(FINGER_REGIONS))], dtype=np.int64)
        pair_i_np = np.asarray([p[0] for p in _PAIR_INDICES], dtype=np.int64)
        pair_j_np = np.asarray([p[1] for p in _PAIR_INDICES], dtype=np.int64)
        pair_prio_np = np.asarray([1.0 if p[0] == 0 else (0.35 if p[1] - p[0] == 1 else 0.15) for p in _PAIR_INDICES])
        mirror_x_np = MIRROR_X.astype(np.float64)
        robot_mirror_np = self._robot_local_mirror.copy()
        left_sign_np = self._left_joint_sign.copy()

        n_hh_rows = 2 * n_caps
        self._n_ineq = n_ineq_2h = n_palm_rows + n_hh_rows + 2 * nv
        kf: SE3KalmanParams | None = cfg.input_kalman
        has_kp_gate = cfg.input_kp_gate_m is not None
        dz = cfg.input_kp_deadzone_m
        dz_cm = None if dz is None else (100.0 * dz[0], 100.0 * dz[1])
        dz_mm = None if dz is None else (_MM * dz[0], _MM * dz[1])

        lay = FlatLayout(
            {
                "x": nq,
                "x_prev": nq,
                "dt_prev": 1,
                "hist_n": 1,
                "q_init_prev": nv,
                "ws_x": nv,
                "ws_z": n_ineq_2h,
                "f_scale": 5,
                "frame_idx": 1,
                "rec_cnt": 1,
                "prev_raw_w": 3,
                "prev_raw_palm": 9,
                "has_prev_raw": 1,
                "prev_tw": 3,
                "lim_t": 3,
                "lim_vt": 3,
                "lim_th": nj,
                "lim_vth": nj,
                "lim_init": 1,
                "prev_wq": 4,
                "omega_out": 3,
                "wq_init": 1,
                "filt_init": 1,
            },
            {"pg_x": 63, "pg_raw": 63, "pg_v": 63, "pg_h": 21, "pg_init": 1} if has_kp_gate else {},
            {**FlatLayout.euro_slots("wf", 1), **FlatLayout.euro_slots("rf", 21), **FlatLayout.so3_euro_slots("qf", 1)}
            if kf is None
            else {
                **FlatLayout.cv_kf_slots("wk", 1),
                **FlatLayout.cv_kf_slots("rk", 21),
                **FlatLayout.so3_kf_slots("qk", 1),
            },
        )
        self._layout = lay
        self._state_idx = lay.idx
        self._state_dim = lay.dim
        self._raw_dim = 93 + 6 * n_caps + 12
        self._raw_buf, self._raw_buf_l = (
            np.zeros(self._raw_dim, dtype=np.float64),
            np.zeros(self._raw_dim, dtype=np.float64),
        )
        sl = lay.sl
        put = lay.put

        w_tip0 = float(cfg.tip_pos_weight)
        w_pinch0 = float(cfg.pinch_weight)
        d_act = float(cfg.pinch_activate_m)
        d_inner = min(0.015, 0.5 * d_act)
        # capped by the task config's finger-finger margin: a clearance wider than the hand's fingers stand apart
        # at rest keeps the self rows active on every frame, and the solve then flips between finger pairs
        m_self_mm = min(float(cfg.self_clearance_mm), float(cfg.task_config.objective.self_margin_mm))
        w_bone0 = float(cfg.bone_dir_weight)
        w_pad0 = float(cfg.pad_normal_weight)
        w_init0 = float(cfg.init_prior_weight)
        w_wpos = float(cfg.wrist_pos_weight)
        w_wrot = float(cfg.wrist_rot_weight)
        w_self0 = float(cfg.self_collision_weight)
        w_hh0 = float(cfg.bimanual_collision_weight)
        m_hh_mm = float(cfg.bimanual_clearance_mm)
        qp_tol = float(cfg.qp_tol)
        k_steady_cfg = int(cfg.sqp_iters)
        k_first_cfg = int(cfg.first_frame_iters)
        diag_nv = np.arange(nv)
        g_box_nv = np.vstack([np.eye(nv), -np.eye(nv)])
        pen_1h_np = np.concatenate([np.full(n_palm_rows, 1e7), np.full(2 * nv, 1e9)])
        pen_2h_np = np.concatenate([np.full(n_palm_rows + n_hh_rows, 1e7), np.full(2 * nv, 1e9)])

        def skew(v: jax.Array) -> jax.Array:
            z = jnp.zeros_like(v[..., 0])
            vx = v[..., 0]
            vy = v[..., 1]
            vz = v[..., 2]
            return jnp.stack(
                [jnp.stack([z, -vz, vy], -1), jnp.stack([vz, z, -vx], -1), jnp.stack([-vy, vx, z], -1)], -2
            )

        def ss01(u: jax.Array) -> jax.Array:
            uc = jnp.clip(u, 0.0, 1.0)
            return uc * uc * (3.0 - 2.0 * uc)

        def rodrigues(w: jax.Array) -> jax.Array:
            th2 = jnp.sum(w * w, axis=-1, keepdims=True)
            sm = th2 < 1e-12
            th = jnp.sqrt(jnp.where(sm, 1.0, th2))
            km = skew(w)
            return (
                jnp.broadcast_to(jnp.eye(3, dtype=w.dtype), km.shape)
                + jnp.where(sm, 1.0 - th2 / 6.0, jnp.sin(th) / th)[..., None] * km
                + jnp.where(sm, 0.5 - th2 / 24.0, (1.0 - jnp.cos(th)) / th2)[..., None] * (km @ km)
            )

        def q_to_rmat(q: jax.Array) -> jax.Array:
            return quat_wxyz_to_rmat(quat_norm_xp(q, jnp))

        def rmat_to_q(rm: jax.Array) -> jax.Array:
            q = quat_norm_xp(rmat_to_quat_wxyz(rm), jnp)
            return jnp.where(q[0] < 0.0, -q, q)

        def q_to_aa(q: jax.Array) -> jax.Array:
            return quat_log_xp(quat_norm_xp(q, jnp), jnp)

        def aa_nearest(w: jax.Array, w_ref: jax.Array) -> jax.Array:
            th2 = jnp.dot(w, w)
            sm = th2 < 1e-12
            th = jnp.sqrt(jnp.where(sm, 1.0, th2))
            r_ref = jnp.linalg.norm(w_ref)
            u = w / th
            ident = jnp.where(
                r_ref > 1e-9, (2.0 * math.pi * jnp.round(r_ref / (2.0 * math.pi)) / jnp.maximum(r_ref, 1e-9)) * w_ref, w
            )
            return jnp.where(
                sm, ident, u * (th + 2.0 * math.pi * jnp.round((jnp.dot(u, w_ref) - th) / (2.0 * math.pi)))
            )

        def palm_frame(kp_c: jax.Array) -> jax.Array:
            fp = _uvec_xp(kp_c[MIDDLE_MCP] - kp_c[WRIST], jnp)
            ar = kp_c[PINKY_MCP] - kp_c[INDEX_MCP]
            au = _uvec_xp(ar - jnp.dot(ar, fp) * fp, jnp)
            return jnp.stack([fp, au, jnp.cross(fp, au)], axis=-1)

        orig_r_j = jnp.asarray(orig_r_np)
        orig_p_j = jnp.asarray(orig_p_np)
        axis_j = jnp.asarray(axis_np)
        src_j = jnp.asarray(src_np)
        mult_j = jnp.asarray(mult_np)
        off_j = jnp.asarray(off_np)
        rev_j = jnp.asarray(kind_np == 1, dtype=jnp.float64)
        pris_j = jnp.asarray(kind_np == 2, dtype=jnp.float64)
        anc_j = jnp.asarray(anc_np)
        c_act_j = jnp.asarray(c_act_np)
        if has_poly:
            poly_row_j = jnp.asarray(poly_row_np)
            poly_src_j = jnp.asarray(poly_src_np)
            poly_coef_j = jnp.asarray(poly_coef_np)
            poly_dcoef_j = jnp.asarray(poly_dcoef_np)

        def fk_rp(tw: jax.Array, rw: jax.Array, th: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            qj = th[src_j] * mult_j + off_j
            if has_poly:
                qj = qj.at[poly_row_j].set(_horner_jnp(poly_coef_j, th[poly_src_j]))
            r_loc = rodrigues(axis_j * (qj * rev_j)[:, None])
            q_pr = qj * pris_j
            rs = [rw]
            ps = [tw]
            jps = []
            jas = []
            for k, p_idx in enumerate(parents):
                jf_r = rs[p_idx] @ orig_r_j[k]
                jf_p = rs[p_idx] @ orig_p_j[k] + ps[p_idx]
                jps.append(jf_p)
                ja_k = jf_r @ axis_j[k]
                jas.append(ja_k)
                rs.append(jf_r @ r_loc[k])
                ps.append(jf_p + q_pr[k] * ja_k)
            return jnp.stack(rs), jnp.stack(ps), jnp.stack(jps), jnp.stack(jas)

        def fk_and_jac(xs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            tw = xs[:3]
            rw = q_to_rmat(xs[3:7])
            th = xs[7:]
            c_act = (
                c_act_j.at[poly_row_j, poly_src_j].set(_horner_jnp(poly_dcoef_j, th[poly_src_j]))
                if has_poly
                else c_act_j
            )
            r_all, olinks, jorig, jaxis = fk_rp(tw, rw, th)
            jv_j = anc_j[:, :, None] * (
                rev_j[None, :, None] * jnp.cross(jaxis[None, :, :], olinks[:, None, :] - jorig[None, :, :])
                + pris_j[None, :, None] * jaxis[None, :, :]
            )
            jv_all = jnp.concatenate(
                [
                    jnp.broadcast_to(jnp.eye(3, dtype=th.dtype), (num_links, 3, 3)),
                    -skew(olinks - tw[None, :]) @ rw[None, :, :],
                    jnp.einsum("lkd,kn->ldn", jv_j, c_act),
                ],
                axis=-1,
            )
            jw_all = jnp.concatenate(
                [
                    jnp.zeros((num_links, 3, 3), dtype=th.dtype),
                    jnp.broadcast_to(rw, (num_links, 3, 3)),
                    jnp.einsum("lkd,kn->ldn", anc_j[:, :, None] * (rev_j[None, :, None] * jaxis[None, :, :]), c_act),
                ],
                axis=-1,
            )
            return r_all, olinks, jv_all, jw_all

        self._fk_and_jac = fk_and_jac

        def step_body(sv: jax.Array, raw_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            q_lo_j = jnp.asarray(q_lo_np)
            q_hi_j = jnp.asarray(q_hi_np)
            mirror_x = jnp.asarray(mirror_x_np)
            robot_mirror = jnp.asarray(robot_mirror_np)
            left_sign = jnp.asarray(left_sign_np)

            oh_end = 93 + 6 * n_caps
            kp_in = raw_in[:63].reshape(21, 3)
            pulp_raw = raw_in[63:78].reshape(5, 3)
            nrm_raw = raw_in[78:93].reshape(5, 3)
            oh_p0_w = raw_in[93 : 93 + 3 * n_caps].reshape(n_caps, 3)
            oh_p1_w = raw_in[93 + 3 * n_caps : oh_end].reshape(n_caps, 3)
            meta = raw_in[oh_end:]
            dt_in = meta[0]
            is_left = meta[1] > 0.5
            exp_reset = meta[2] > 0.5
            has_mesh_pulp = meta[3] > 0.5
            has_mesh_nrm = meta[4] > 0.5
            has_oh = meta[5] > 0.5
            scale_locked_in = meta[6] > 0.5
            locked_sc_in = meta[7:12]

            w_raw_in = palm_frame(jnp.where(is_left, kp_in @ mirror_x, kp_in))
            has_pr = (~exp_reset) & (sl(sv, "has_prev_raw")[0] > 0.5)
            p_jthr = jnp.maximum(0.04, 3.0 * dt_in)
            r_jthr = jnp.minimum(jnp.maximum(0.85, 22.0 * dt_in), math.pi - 1e-3)
            raw_jumped = has_pr & (
                (jnp.linalg.norm(kp_in[0] - sl(sv, "prev_raw_w")) > p_jthr)
                | (
                    jnp.arccos(
                        jnp.clip(0.5 * (jnp.trace(w_raw_in @ sl(sv, "prev_raw_palm", (3, 3)).T) - 1.0), -1.0, 1.0)
                    )
                    > r_jthr
                )
            )
            sv = put(sv, prev_raw_w=kp_in[0], prev_raw_palm=w_raw_in, has_prev_raw=jnp.array([1.0]))

            use_filt_hist = (~exp_reset) & (sl(sv, "filt_init")[0] > 0.5) & (True if kf is not None else (~raw_jumped))
            rel = kp_in - kp_in[0]
            if has_kp_gate:
                ug = (~exp_reset) & (sl(sv, "pg_init")[0] > 0.5) & (True if kf is not None else (~raw_jumped))
                po_g, rx_g, vn_g, hn_g, _ = pos_gate_step_xp(
                    rel,
                    sl(sv, "pg_x", (21, 3)),
                    sl(sv, "pg_raw", (21, 3)),
                    sl(sv, "pg_v", (21, 3)),
                    sl(sv, "pg_h"),
                    dt_in,
                    float(cfg.input_kp_gate_m),
                    cfg.input_kp_gate_hold_s,
                    cfg.input_kp_gate_speed_gain,
                    xp=jnp,
                )
                rel = jnp.where(ug, po_g, rel)
                sv = put(
                    sv,
                    pg_x=rel,
                    pg_raw=jnp.where(ug, rx_g, rel),
                    pg_v=jnp.where(ug, vn_g, 0.0),
                    pg_h=jnp.where(ug, hn_g, 0.0),
                    pg_init=jnp.array([1.0]),
                )

            rel_c_pre = jnp.where(is_left, rel @ mirror_x, rel)
            rel_src = (rel_c_pre @ palm_frame(rel_c_pre)) if cfg.input_kp_palm_local else rel
            if kf is None:
                sv, wo = flat_euro_step_xp(
                    sv,
                    lay,
                    "wf",
                    1,
                    kp_in[0][None, :] * 100.0,
                    dt_in,
                    cfg.input_kp_min_cutoff_hz,
                    cfg.input_kp_beta,
                    1.0,
                    cfg.input_kp_isotropic,
                    dz_cm,
                    use_filt_hist,
                    jnp,
                )
                sv, ro = flat_euro_step_xp(
                    sv,
                    lay,
                    "rf",
                    21,
                    rel_src * _MM,
                    dt_in,
                    cfg.input_kp_min_cutoff_hz,
                    # input_kp_beta is per cm/s (the wrist filter's unit) and One-Euro's beta is not scale
                    # invariant: the keypoints, filtered in mm, take it / 10 so the same speed opens both filters
                    cfg.input_kp_beta * 0.1,
                    1.0,
                    cfg.input_kp_isotropic,
                    dz_mm,
                    use_filt_hist,
                    jnp,
                )
                wrist_m = wo[0] / 100.0
                rel_m = ro / _MM
                w_for_q = palm_frame(
                    rel_c_pre
                    if cfg.input_kp_palm_local
                    else jnp.where(is_left, (wrist_m + rel_m) @ mirror_x, wrist_m + rel_m)
                )
                sv, qon = flat_so3_euro_step_xp(
                    sv,
                    lay,
                    "qf",
                    1,
                    rmat_to_q(w_for_q)[None, :],
                    dt_in,
                    cfg.wrist_rot_min_cutoff_hz,
                    cfg.wrist_rot_beta,
                    1.0,
                    cfg.wrist_rot_deadzone_rad,
                    use_filt_hist,
                    jnp,
                )
                q_wf = qon[0]
                cold_restart = raw_jumped
            else:
                sv, wo, w_res = flat_kf_step_xp(
                    sv,
                    lay,
                    "wk",
                    1,
                    kp_in[0][None, :] * 100.0,
                    dt_in,
                    kf.pos_scaled(100.0),
                    dz_cm,
                    use_filt_hist,
                    False,
                    jnp,
                )
                sv, ro, _ = flat_kf_step_xp(
                    sv, lay, "rk", 21, rel_src * _MM, dt_in, kf.pos_scaled(_MM), dz_mm, use_filt_hist, False, jnp
                )
                wrist_m = wo[0] / 100.0
                rel_m = ro / _MM
                w_for_q = palm_frame(
                    rel_c_pre
                    if cfg.input_kp_palm_local
                    else jnp.where(is_left, (wrist_m + rel_m) @ mirror_x, wrist_m + rel_m)
                )
                sv, qon, r_res = flat_kf_step_xp(
                    sv,
                    lay,
                    "qk",
                    1,
                    rmat_to_q(w_for_q)[None, :],
                    dt_in,
                    kf,
                    cfg.wrist_rot_deadzone_rad,
                    use_filt_hist,
                    True,
                    jnp,
                )
                q_wf = qon[0]
                cold_restart = w_res | r_res

            sv = put(sv, filt_init=jnp.array([1.0]))
            if cfg.input_kp_palm_local:
                rel_fc = rel_m @ q_to_rmat(q_wf).T
                kp_filt = wrist_m + jnp.where(is_left, rel_fc @ mirror_x, rel_fc)
            else:
                r_del = q_to_rmat(q_wf) @ w_for_q.T
                kp_filt = wrist_m + rel_m @ jnp.where(is_left, mirror_x @ r_del @ mirror_x, r_del).T

            f_idx = sl(sv, "frame_idx")[0]
            dw_t = kp_filt[0] - sl(sv, "prev_tw")
            dist_tw = jnp.linalg.norm(dw_t)
            max_sw = 0.95 * float(cfg.vel_cap_wrist_m_s) * dt_in
            kp_filt = (
                kp_filt
                + jnp.where(
                    (~exp_reset) & (f_idx > 0.5) & (dist_tw > jnp.maximum(max_sw, 1e-12)),
                    dw_t * (max_sw / jnp.maximum(dist_tw, 1e-12) - 1.0),
                    0.0,
                )[None, :]
            )
            sv = put(sv, prev_tw=kp_filt[0])

            rec_cnt = jnp.where(exp_reset, 0.0, jnp.where(cold_restart, 45.0, sl(sv, "rec_cnt")[0]))
            recovering = rec_cnt > 0.5
            tip_ids = jnp.asarray(TIP_KEYPOINTS)
            base_ids = jnp.asarray(_BASE_IDS)
            pulp_shifted = pulp_raw + (kp_filt[tip_ids] - kp_in[tip_ids])
            kp = jnp.where(is_left, kp_filt @ mirror_x, kp_filt)
            n_h = jnp.where(
                has_mesh_nrm,
                _uvec_xp(jnp.where(is_left, nrm_raw @ mirror_x, nrm_raw), jnp),
                _kinematic_normals_xp(kp, jnp),
            )
            pulp_h = jnp.where(
                has_mesh_pulp, jnp.where(is_left, pulp_shifted @ mirror_x, pulp_shifted), _pulp_from_kp_xp(kp, n_h, jnp)
            )
            oh_p0_c = jnp.where(is_left, oh_p0_w @ mirror_x, oh_p0_w)
            oh_p1_c = jnp.where(is_left, oh_p1_w @ mirror_x, oh_p1_w)

            w_h = palm_frame(kp)
            f_palm = w_h[:, 0]
            a_ulnar = w_h[:, 1]
            p_palmar = w_h[:, 2]
            inst_gamma = jnp.clip(
                jnp.asarray(finger_len_r_np)
                / jnp.maximum(
                    jnp.sum(
                        jnp.linalg.norm(
                            jnp.diff(kp[jnp.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])], axis=1), axis=-1
                        ),
                        axis=1,
                    ),
                    1e-6,
                ),
                0.75,
                1.65,
            )
            prev_sc = sl(sv, "f_scale")
            gamma = jnp.where(
                scale_locked_in,
                locked_sc_in,
                jnp.where(
                    f_idx < 0.5, inst_gamma, jnp.where(f_idx < 14.5, 0.80 * prev_sc + 0.20 * inst_gamma, prev_sc)
                ),
            )
            r_init = w_h @ jnp.asarray(w_r_np).T
            quat_init = rmat_to_q(r_init)
            omega_init = q_to_aa(rmat_to_q(r_init))

            bones_h = _uvec_xp(kp[jnp.asarray(bones_b_np)] - kp[jnp.asarray(bones_a_np)], jnp)
            theta_init = jnp.zeros(nj, dtype=kp.dtype)
            flex_rows = []
            for f_i, fname in enumerate(LONG_FINGERS):
                bb = 4 * FINGERS.index(fname)
                e0_b = bones_h[bb]
                e1_b = bones_h[bb + 1]
                e2_b = bones_h[bb + 2]
                e3_b = bones_h[bb + 3]
                mcp_fe = (
                    jnp.arctan2(jnp.dot(e1_b, p_palmar), jnp.dot(e1_b, f_palm))
                    - jnp.arctan2(jnp.dot(e0_b, p_palmar), jnp.dot(e0_b, f_palm))
                    # relative to the robot's rest bends (GeometricInitializer)
                    - (fused_bend_np[f_i, 0] if fused_np[f_i] else 0.0)
                )
                chord_fe = (
                    (
                        jnp.arccos(
                            jnp.clip(
                                jnp.dot(
                                    e1_b, _uvec_xp(kp[FINGER_KEYPOINTS[fname][3]] - kp[FINGER_KEYPOINTS[fname][1]], jnp)
                                ),
                                -1.0,
                                1.0,
                            )
                        )
                        - fused_bend_np[f_i, 1]
                    )
                    if fused_np[f_i]
                    else jnp.float64(0.0)
                )
                flex_rows.append(
                    jnp.stack(
                        [
                            mcp_fe,
                            jnp.arccos(jnp.clip(jnp.dot(e1_b, e2_b), -1.0, 1.0)),
                            jnp.arccos(jnp.clip(jnp.dot(e2_b, e3_b), -1.0, 1.0)),
                            chord_fe,
                        ]
                    )
                )
            flex_cols_j = jnp.asarray(flex_cols_np)
            phi_flex = flex_sign * jnp.stack(flex_rows).reshape(-1)
            th_flex = jnp.asarray(flex_w_np) @ phi_flex + jnp.asarray(flex_b_np)
            if has_poly_flex:
                th_flex = _fit_poly_flex_jnp(
                    th_flex,
                    jnp.asarray(pf_col_np),
                    jnp.asarray(pf_coef_np),
                    jnp.asarray(pf_dcoef_np),
                    phi_flex[jnp.asarray(pf_hinge_np)],
                    q_lo_j[flex_cols_j],
                    q_hi_j[flex_cols_j],
                )
            theta_init = theta_init.at[flex_cols_j].set(th_flex)
            if len(abd_fingers):
                mid_lat = jnp.arcsin(jnp.clip(jnp.dot(bones_h[4 * FINGERS.index("middle") + 1], a_ulnar), -1.0, 1.0))
                theta_init = theta_init.at[jnp.asarray(abd_idx_np)].set(
                    jnp.asarray(abd_sign_np)
                    * jnp.stack(
                        [
                            jnp.float64(0.0)
                            if fn == "middle"
                            else (
                                mid_lat
                                - jnp.arcsin(jnp.clip(jnp.dot(bones_h[4 * FINGERS.index(fn) + 1], a_ulnar), -1.0, 1.0))
                            )
                            for fn in abd_fingers
                        ]
                    )
                )
            theta_init = theta_init.at[jnp.asarray(thumb_idx_np)].set(
                jnp.asarray(thumb_a_np)
                @ (jnp.concatenate([bones_h[jnp.asarray(_THUMB_BONE_INDICES)], n_h[0:1]], axis=0) @ r_init).reshape(12)
                + jnp.asarray(thumb_b_np)
            )
            if pinky_cmc_idx >= 0:
                theta_init = theta_init.at[pinky_cmc_idx].set(
                    0.35 * ss01((0.080 - jnp.linalg.norm(pulp_h[4] - pulp_h[0])) / 0.050)
                )
            theta_init = jnp.clip(theta_init, q_lo_j, q_hi_j)

            knuckle_rest = jnp.asarray(knuckle_rest_np)
            tac_link = jnp.asarray(tac_link_np)
            tac_loc = jnp.asarray(tac_loc_np)
            p_open, (r_i0, p_i0) = (
                kp[WRIST][None, :] + gamma[:, None] * (pulp_h - kp[WRIST][None, :]),
                fk_rp(jnp.zeros(3, dtype=kp.dtype), r_init, theta_init)[:2],
            )
            t_init = 0.65 * (
                0.5 * (kp[INDEX_MCP] + kp[MIDDLE_MCP]) - r_init @ (0.5 * (knuckle_rest[1] + knuckle_rest[2]))
            ) + 0.35 * jnp.mean(p_open - (jnp.einsum("fij,fj->fi", r_i0[tac_link], tac_loc) + p_i0[tac_link]), axis=0)
            p_anch = t_init[None, :] + (knuckle_rest @ r_init.T) + gamma[:, None] * (pulp_h - kp[base_ids])

            pair_i = jnp.asarray(pair_i_np)
            pair_j = jnp.asarray(pair_j_np)
            pair_prio = jnp.asarray(pair_prio_np)
            tips_kp = kp[tip_ids]
            v_pad = pulp_h[pair_j] - pulp_h[pair_i]
            v_tip = tips_kp[pair_j] - tips_kp[pair_i]
            d_tip = jnp.linalg.norm(v_tip, axis=-1)
            b_tip = ss01((jnp.linalg.norm(v_pad, axis=-1) - d_tip) / 0.005) * ss01((0.014 - d_tip) / 0.006)
            v_hp = (1.0 - b_tip)[:, None] * v_pad + b_tip[:, None] * v_tip
            d_hp = jnp.linalg.norm(v_hp, axis=-1)
            pinch_en = 1.0 if w_pinch0 > 0.0 else 0.0
            g_pinch = pinch_en * ss01((d_act - d_hp) / max(d_act - d_inner, 1e-6))
            v_tgt_p = ((1.0 - g_pinch) * 0.5 * (gamma[pair_i] + gamma[pair_j]) + g_pinch)[:, None] * v_hp
            w_pair = pair_prio * w_pinch0 * g_pinch

            jb0 = jnp.argmin(d_hp[:4])
            fb_opp = jb0 + 1
            g_app = pinch_en * ss01((0.085 - d_hp[jb0]) / 0.060)
            mid_po = 0.5 * (p_anch[0] + p_anch[fb_opp])
            p_target = (
                p_anch.at[0]
                .set((1.0 - g_app) * p_anch[0] + g_app * (mid_po - 0.5 * v_tgt_p[jb0]))
                .at[fb_opp]
                .set((1.0 - g_app) * p_anch[fb_opp] + g_app * (mid_po + 0.5 * v_tgt_p[jb0]))
            )

            fg = jnp.zeros(5, dtype=kp.dtype).at[pair_i].max(pair_prio * g_pinch).at[pair_j].max(pair_prio * g_pinch)
            fg_max = jnp.max(fg)
            w_tip_v = w_tip0 * (1.0 - 0.50 * fg)
            w_pad_v = w_pad0 * (1.0 - 0.85 * fg)
            w_bone_r = jnp.repeat(w_bone0 * (1.0 - 0.85 * fg), 3) * jnp.asarray(style_valid_np)
            w_init_e = w_init0 * (1.0 - 0.85 * fg_max)
            w_wp_e = w_wpos * (1.0 - 0.65 * fg_max)
            w_wr_e = w_wrot * (1.0 - 0.65 * fg_max)
            e_reg_h = _uvec_xp(kp[jnp.asarray(reg_b_np)] - kp[jnp.asarray(reg_a_np)], jnp)

            c_lim_t = sl(sv, "lim_t")
            c_lim_vt = sl(sv, "lim_vt")
            c_lim_th = sl(sv, "lim_th")
            c_lim_vth = sl(sv, "lim_vth")
            lim_ready = (~exp_reset) & (sl(sv, "lim_init")[0] > 0.5)
            lo_t = jnp.where(lim_ready, c_lim_t - float(cfg.vel_cap_wrist_m_s) * dt_in, jnp.full(3, -1e3))
            hi_t = jnp.where(lim_ready, c_lim_t + float(cfg.vel_cap_wrist_m_s) * dt_in, jnp.full(3, 1e3))
            th_cap = float(cfg.vel_cap_theta_rad_s)
            if cfg.acc_cap_theta_rad_s2 is not None:
                acc_th = float(cfg.acc_cap_theta_rad_s2)
                th_vcap = min(th_cap, math.sqrt(2.0 * acc_th * _JOINT_STOP_RAD))
                dv_th = acc_th * dt_in
                v_hi = jnp.minimum(
                    jnp.minimum(c_lim_vth + dv_th, th_vcap),
                    jnp.sqrt(2.0 * acc_th * jnp.maximum(q_hi_j - c_lim_th, 0.0) + dv_th * dv_th) - dv_th,
                )
                v_lo = jnp.minimum(
                    jnp.maximum(
                        jnp.maximum(c_lim_vth - dv_th, -th_vcap),
                        dv_th - jnp.sqrt(2.0 * acc_th * jnp.maximum(c_lim_th - q_lo_j, 0.0) + dv_th * dv_th),
                    ),
                    v_hi,
                )
            else:
                v_lo = jnp.full(nj, -th_cap)
                v_hi = jnp.full(nj, th_cap)
            lo_th = jnp.where(lim_ready, jnp.clip(c_lim_th + v_lo * dt_in, q_lo_j, q_hi_j), q_lo_j)
            hi_th = jnp.where(lim_ready, jnp.clip(jnp.maximum(c_lim_th + v_hi * dt_in, lo_th), lo_th, q_hi_j), q_hi_j)

            c_qinit_prev = sl(sv, "q_init_prev")
            q_init_cur = jnp.concatenate([t_init, omega_init, theta_init])
            dt_init = t_init - c_qinit_prev[:3]
            dth_init = theta_init - c_qinit_prev[6:]
            r_init_prev = rodrigues(c_qinit_prev[3:6])
            is_reset = (
                (f_idx < 0.5)
                | exp_reset
                | recovering
                | (jnp.linalg.norm(dt_init) > p_jthr)
                | (0.5 * (jnp.trace(r_init @ r_init_prev.T) - 1.0) < jnp.cos(r_jthr))
                | (jnp.max(jnp.abs(dth_init)) > 1.0)
            )
            has_prev = jnp.where(is_reset, 0.0, 1.0)

            c_x = sl(sv, "x")
            c_xprev = sl(sv, "x_prev")
            hist_n = jnp.where(exp_reset, 0.0, sl(sv, "hist_n")[0])
            has_pred = jnp.where(hist_n >= 1.5, 1.0, 0.0)
            ratio_dt = dt_in / jnp.maximum(sl(sv, "dt_prev")[0], 1e-9)
            t_pred = jnp.clip(c_x[:3] + ratio_dt * (c_x[:3] - c_xprev[:3]), lo_t, hi_t)
            th_pred = jnp.clip(c_x[7:] + ratio_dt * (c_x[7:] - c_xprev[7:]), lo_th, hi_th)
            r0_p = q_to_rmat(c_xprev[3:7])
            r1_p = q_to_rmat(c_x[3:7])
            r_pred = r1_p @ rodrigues(ratio_dt * q_to_aa(rmat_to_q(r0_p.T @ r1_p)))
            r_sm_tgt = (r_init @ r_init_prev.T) @ r1_p
            t_sm_tgt = jnp.clip(c_x[:3] + dt_init, lo_t, hi_t)
            th_sm_tgt = jnp.clip(c_x[7:] + dth_init, lo_th, hi_th)
            x0 = jnp.where(
                is_reset,
                jnp.concatenate([jnp.clip(t_init, lo_t, hi_t), quat_init, jnp.clip(theta_init, lo_th, hi_th)]),
                jnp.concatenate([t_sm_tgt, rmat_to_q(r_sm_tgt), th_sm_tgt]),
            )
            ws_x0 = jnp.where(is_reset, jnp.zeros(nv), sl(sv, "ws_x"))
            ws_z0 = jnp.where(is_reset, jnp.zeros(n_ineq_2h), sl(sv, "ws_z"))

            tr_step = jnp.concatenate([jnp.full(3, 0.025), jnp.full(3, 0.15), jnp.full(nj, 0.20)])
            lm_diag = jnp.concatenate([jnp.full(3, 4.0), jnp.full(3, 0.25), jnp.full(nj, 0.15)])
            d_prior = jnp.concatenate([jnp.full(3, w_wp_e * _MM), jnp.full(3, w_wr_e), jnp.full(nj, w_init_e)])
            d_smooth = has_prev * jnp.concatenate([jnp.full(3, 8.0 * _MM), jnp.full(3, 20.0), jnp.full(nj, 10.0)])
            d_acc = (has_prev * has_pred) * jnp.concatenate(
                [jnp.full(3, _ACC_W_T * _MM), jnp.full(3, _ACC_W_R), jnp.full(nj, _ACC_W_J)]
            )
            q_diag_add = 1e-4 * (d_prior * d_prior + d_smooth * d_smooth + d_acc * d_acc) + lm_diag

            belly_loc = jnp.asarray(belly_loc_np)
            style_link = jnp.asarray(style_link_np)
            style_axis = jnp.asarray(style_axis_np)
            cap_link = jnp.asarray(cap_link_np)
            cap_p0 = jnp.asarray(cap_p0_np)
            cap_p1 = jnp.asarray(cap_p1_np)
            cap_r = jnp.asarray(cap_r_np)
            self_ci = jnp.asarray(self_pairs_np[:, 0])
            self_cj = jnp.asarray(self_pairs_np[:, 1])
            self_pid = jnp.asarray(self_pid_np)
            recess_pair = jnp.asarray(recess_pair_np)
            palm_eq = jnp.asarray(palm_eq_np)
            palm_test_link = jnp.asarray(palm_test_link_np)
            palm_pts = jnp.asarray(sub_palm_pts)

            def build_base_terms(x_cur: jax.Array) -> tuple[Any, ...]:
                r_all, olinks, jv_a, jw_a = fk_and_jac(x_cur)

                def jpt(lids: Any, pw: Any) -> jax.Array:
                    return jv_a[lids] - skew(pw - olinks[lids]) @ jw_a[lids]

                t_cur = x_cur[:3]
                r_cur = r_all[0]
                th_cur = x_cur[7:]
                r_tip_l = r_all[tac_link]
                p_tip_l = olinks[tac_link]
                ptac = jnp.einsum("fij,fj->fi", r_tip_l, tac_loc) + p_tip_l
                jtac = jpt(tac_link, ptac)
                bw = jnp.einsum("fij,fj->fi", r_tip_l, belly_loc)
                axw = jnp.einsum("rij,rj->ri", r_all[style_link], style_axis)
                r_tip = (w_tip_v[:, None] * (ptac - p_target) * _MM).reshape(-1)
                j_tip = (w_tip_v[:, None, None] * _MM * jtac).reshape(15, nv)
                r_pin = (w_pair[:, None] * ((ptac[pair_j] - ptac[pair_i]) - v_tgt_p) * _MM).reshape(-1)
                j_pin = (w_pair[:, None, None] * _MM * (jtac[pair_j] - jtac[pair_i])).reshape(30, nv)
                r_pad = (w_pad_v[:, None] * _SQRT_HALF * (bw - n_h)).reshape(-1)
                j_pad = (w_pad_v[:, None, None] * _SQRT_HALF * (-skew(bw) @ jw_a[tac_link])).reshape(15, nv)
                r_bon = (w_bone_r[:, None] * _SQRT_HALF * (axw - e_reg_h)).reshape(-1)
                j_bon = (w_bone_r[:, None, None] * _SQRT_HALF * (-skew(axw) @ jw_a[style_link])).reshape(45, nv)

                rc_l = r_all[cap_link]
                pc_l = olinks[cap_link]
                cp0 = jnp.einsum("cij,cj->ci", rc_l, cap_p0) + pc_l
                cp1 = jnp.einsum("cij,cj->ci", rc_l, cap_p1) + pc_l
                pa_s, pb_s = segment_closest_points(cp0[self_ci], cp1[self_ci], cp0[self_cj], cp1[self_cj])
                dist_cc = jnp.sqrt(jnp.sum((pa_s - pb_s) ** 2, axis=-1) + 1e-30)
                eff_gap = (dist_cc - cap_r[self_ci] - cap_r[self_cj]) * _MM + (m_self_mm + 9.0) * recess_pair * g_pinch[
                    self_pid
                ]
                per_p = len(self_pairs_np) // n_finger_pairs
                if self_rows_all:
                    ksel = jnp.arange(len(self_pairs_np))
                else:
                    ksel = jnp.argmin(eff_gap.reshape(n_finger_pairs, per_p), axis=-1) + per_p * jnp.arange(
                        n_finger_pairs
                    )
                gap_p = eff_gap[ksel]
                pa = pa_s[ksel]
                pb = pb_s[ksel]
                r_self = w_self0 * jnp.maximum(m_self_mm - gap_p, 0.0)
                j_self = (-w_self0 * _MM * ((m_self_mm - gap_p) > 0.0))[:, None] * jnp.einsum(
                    "pi,pik->pk",
                    (pa - pb) / dist_cc[ksel, None],
                    jpt(cap_link[self_ci[ksel]], pa) - jpt(cap_link[self_cj[ksel]], pb),
                )

                rp = r_all[palm_link_idx]
                pp = olinks[palm_link_idx]
                r_tk = r_all[palm_test_link]
                p_tk = olinks[palm_test_link]
                xs_w = jnp.einsum("cij,csj->csi", r_tk, palm_pts) + p_tk[:, None, :]
                vf = (
                    jnp.einsum("csk,hk->csh", jnp.einsum("ji,csj->csi", rp, xs_w - pp[None, None, :]), palm_eq[:, :3])
                    + palm_eq[None, None, :, 3]
                )
                lbf = jnp.max(vf, axis=-1)
                arc = jnp.arange(n_palm_rows)
                pi = jnp.argmin(lbf, axis=-1)
                xw = xs_w[arc, pi]
                n_pl = palm_eq[jnp.argmax(vf[arc, pi], axis=-1), :3]
                g_palm = -_MM * jnp.einsum(
                    "ci,cik->ck",
                    n_pl,
                    jnp.einsum(
                        "ji,cjk->cik",
                        rp,
                        jpt(palm_test_link, xw) - jpt(jnp.full(n_palm_rows, palm_link_idx, dtype=jnp.int64), xw),
                    ),
                )

                e_pr = jnp.concatenate([t_cur - t_init, q_to_aa(rmat_to_q(r_init.T @ r_cur)), th_cur - theta_init])
                e_sm = jnp.concatenate([t_cur - t_sm_tgt, q_to_aa(rmat_to_q(r_sm_tgt.T @ r_cur)), th_cur - th_sm_tgt])
                e_ac = jnp.concatenate([t_cur - t_pred, q_to_aa(rmat_to_q(r_pred.T @ r_cur)), th_cur - th_pred])
                c_diag = 1e-4 * (d_prior * d_prior * e_pr + d_smooth * d_smooth * e_sm + d_acc * d_acc * e_ac)
                lb_r = jnp.concatenate(
                    [jnp.maximum(lo_t - t_cur, -tr_step[:3]), -tr_step[3:6], jnp.maximum(lo_th - th_cur, -tr_step[6:])]
                )
                ub_v = jnp.maximum(
                    jnp.concatenate(
                        [jnp.minimum(hi_t - t_cur, tr_step[:3]), tr_step[3:6], jnp.minimum(hi_th - th_cur, tr_step[6:])]
                    ),
                    lb_r,
                )
                return (
                    jnp.concatenate([j_tip, j_pin, j_pad, j_bon, j_self], axis=0),
                    jnp.concatenate([r_tip, r_pin, r_pad, r_bon, r_self]),
                    c_diag,
                    g_palm,
                    lbf[arc, pi] * _MM - 4.2,
                    jnp.minimum(lb_r, ub_v),
                    ub_v,
                    cp0,
                    cp1,
                    jpt,
                )

            def integrate_step(x_cur: jax.Array, vs: jax.Array) -> tuple[jax.Array, jax.Array]:
                done = (
                    (jnp.linalg.norm(vs[:3]) < jnp.where(is_reset, 0.0008, 0.0060))
                    & (jnp.linalg.norm(vs[3:6]) < jnp.where(is_reset, 0.008, 0.050))
                    & (jnp.max(jnp.abs(vs[6:])) < jnp.where(is_reset, 0.004, 0.065))
                )
                return jnp.concatenate(
                    [
                        jnp.clip(x_cur[:3] + vs[:3], lo_t, hi_t),
                        quat_norm_xp(quat_mul_xp(x_cur[3:7], quat_exp_xp(vs[3:6], jnp), jnp), jnp),
                        jnp.clip(x_cur[7:] + vs[6:], lo_th, hi_th),
                    ]
                ), done

            def check_oh(_: None) -> jax.Array:
                r0_c, p0_c = fk_rp(x0[:3], q_to_rmat(x0[3:7]), x0[7:])[:2]
                cm = 0.5 * jnp.einsum("cij,cj->ci", r0_c[cap_link], cap_p0 + cap_p1) + p0_c[cap_link]
                ch = 0.5 * jnp.linalg.norm(cap_p1 - cap_p0, axis=-1) + cap_r
                oh_h = 0.5 * jnp.linalg.norm(oh_p1_c - oh_p0_c, axis=-1) + cap_r
                return (
                    jnp.min(
                        jnp.linalg.norm(cm[:, None, :] - 0.5 * (oh_p0_c + oh_p1_c)[None, :, :], axis=-1)
                        - ch[:, None]
                        - oh_h[None, :]
                    )
                    < 0.135
                )

            k_max = jnp.where(is_reset, jnp.int32(k_first_cfg), jnp.int32(min(k_steady_cfg, 2)))
            use_2h = jax.lax.cond(has_oh, check_oh, lambda _: jnp.bool_(False), None)

            def one_1h(
                xc: jax.Array, wx: jax.Array, wz: jax.Array
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                jk, rk, cd, gp, hp, lbv, ubv, _, _, _ = build_base_terms(xc)
                res = eqp.solve(
                    (1e-4 * (jk.T @ jk)).at[diag_nv, diag_nv].add(q_diag_add),
                    1e-4 * (jk.T @ rk) + cd,
                    jnp.concatenate([gp, jnp.asarray(g_box_nv)], axis=0),
                    jnp.concatenate([hp, ubv, -lbv]),
                    penalty=jnp.asarray(pen_1h_np),
                    eps_abs=qp_tol,
                    warm_start=(wx, jnp.zeros(0), wz),
                    target_kappa=0.0,
                    ruiz=False,
                )
                vs = jnp.clip(res.x, lbv, ubv)
                xn, dn = integrate_step(xc, vs)
                return xn, vs, res.z, dn

            def solve_1h(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                x1, vx1, vz1, dn1 = one_1h(
                    x0, ws_x0, jnp.concatenate([ws_z0[:n_palm_rows], ws_z0[n_palm_rows + n_hh_rows :]])
                )

                def b1(st: Any) -> Any:
                    xn, vs, zn, dn = one_1h(st[0], st[1], st[2])
                    return xn, vs, zn, st[3] + jnp.int32(1), dn

                xf, vxf, vz_out = jax.lax.cond(
                    (k_max > 1) & (~dn1),
                    lambda s: jax.lax.while_loop(
                        lambda st: (st[3] < k_max) & (~st[4]), b1, (s[0], s[1], s[2], jnp.int32(1), jnp.bool_(False))
                    )[:3],
                    lambda s: s,
                    (x1, vx1, vz1),
                )
                return xf, vxf, jnp.concatenate([vz_out[:n_palm_rows], jnp.zeros(n_hh_rows), vz_out[n_palm_rows:]])

            def solve_2h(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
                def body_2(st: Any) -> Any:
                    xc, wx, wz, it, _ = st
                    jk, rk, cd, gp, hp, lbv, ubv, cp0, cp1, jpt = build_base_terms(xc)
                    qa_all, qb_all = segment_closest_points(
                        jnp.repeat(cp0, n_caps, axis=0),
                        jnp.repeat(cp1, n_caps, axis=0),
                        jnp.tile(oh_p0_c, (n_caps, 1)),
                        jnp.tile(oh_p1_c, (n_caps, 1)),
                    )
                    d_hh = jnp.sqrt(jnp.sum((qa_all - qb_all) ** 2, axis=-1) + 1e-30)
                    g_mat = (d_hh - jnp.repeat(cap_r, n_caps) - jnp.tile(cap_r, n_caps)).reshape(n_caps, n_caps) * _MM
                    i0 = jnp.argmin(g_mat, axis=-1)
                    gm2 = jnp.where(jnp.arange(n_caps)[None, :] == i0[:, None], jnp.inf, g_mat)
                    i1 = jnp.argmin(gm2, axis=-1)
                    g_hh = jnp.stack(
                        [
                            jnp.take_along_axis(g_mat, i0[:, None], axis=-1)[:, 0],
                            jnp.take_along_axis(gm2, i1[:, None], axis=-1)[:, 0],
                        ],
                        axis=-1,
                    ).reshape(n_hh_rows)
                    own_r = jnp.repeat(jnp.arange(n_caps), 2)
                    fl_hh = own_r * n_caps + jnp.stack([i0, i1], axis=-1).reshape(n_hh_rows)
                    qa = qa_all[fl_hh]
                    qb = qb_all[fl_hh]
                    d_ghh = _MM * jnp.einsum("ci,cik->ck", (qa - qb) / d_hh[fl_hh, None], jpt(cap_link[own_r], qa))
                    act_s2 = (m_hh_mm - g_hh) > 0.0
                    act_h2 = g_hh < 80.0
                    jk2 = jnp.concatenate([jk, jnp.where(act_s2[:, None], -w_hh0 * d_ghh, 0.0)], axis=0)
                    rk2 = jnp.concatenate([rk, jnp.where(act_s2, w_hh0 * (m_hh_mm - g_hh), 0.0)])
                    res = eqp.solve(
                        (1e-4 * (jk2.T @ jk2)).at[diag_nv, diag_nv].add(q_diag_add),
                        1e-4 * (jk2.T @ rk2) + cd,
                        jnp.concatenate([gp, jnp.where(act_h2[:, None], -d_ghh, 0.0), jnp.asarray(g_box_nv)], axis=0),
                        jnp.concatenate([hp, jnp.where(act_h2, g_hh - 3.0, 100.0), ubv, -lbv]),
                        penalty=jnp.asarray(pen_2h_np),
                        eps_abs=qp_tol,
                        warm_start=(wx, jnp.zeros(0), wz),
                        target_kappa=0.0,
                        ruiz=False,
                    )
                    vs = jnp.clip(res.x, lbv, ubv)
                    xn, dn = integrate_step(xc, vs)
                    return xn, vs, res.z, it + jnp.int32(1), dn

                return jax.lax.while_loop(
                    lambda st: (st[3] < k_max) & (~st[4]), body_2, (x0, ws_x0, ws_z0, jnp.int32(0), jnp.bool_(False))
                )[:3]

            x_sol, ws_xo, ws_zo = jax.lax.cond(use_2h, solve_2h, solve_1h, None)
            t_sol = x_sol[:3]
            r_sol = q_to_rmat(x_sol[3:7])
            th_sol = x_sol[7:]

            t_lim, vt_lim = joint_limiter_step_xp(
                t_sol, c_lim_t, c_lim_vt, dt_in, float(cfg.vel_cap_wrist_m_s), isotropic=True, xp=jnp
            )
            t_cmd_c = jnp.where(lim_ready, t_lim, t_sol)
            vt_new = jnp.where(lim_ready, vt_lim, jnp.zeros(3))
            th_lim, vth_lim = joint_limiter_step_xp(
                th_sol,
                c_lim_th,
                c_lim_vth,
                dt_in,
                float(cfg.vel_cap_theta_rad_s),
                cfg.acc_cap_theta_rad_s2,
                q_lo_j,
                q_hi_j,
                xp=jnp,
            )
            th_cmd_c = jnp.where(lim_ready, th_lim, jnp.clip(th_sol, q_lo_j, q_hi_j))
            vth_new = jnp.where(lim_ready, vth_lim, jnp.zeros(nj))

            quat_sol = rmat_to_q(jnp.where(is_left, mirror_x @ r_sol @ robot_mirror, r_sol))
            prev_wq = sl(sv, "prev_wq")
            prev_om = sl(sv, "omega_out")
            wq_ready = (~exp_reset) & (sl(sv, "wq_init")[0] > 0.5)
            omega_sol = jnp.where(f_idx > 0.5, aa_nearest(q_to_aa(quat_sol), prev_om), q_to_aa(quat_sol))
            if cfg.vel_cap_wrist_rad_s is None:
                quat_cmd = quat_sol
                omega_cmd = jnp.where(wq_ready, aa_nearest(omega_sol, prev_om), omega_sol)
            else:
                ang_w = 2.0 * jnp.arccos(jnp.clip(jnp.abs(jnp.dot(prev_wq, quat_sol)), 0.0, 1.0))
                max_ang = float(cfg.vel_cap_wrist_rad_s) * dt_in
                need_sl = wq_ready & (ang_w > max_ang) & (ang_w > 1e-12)
                q_sl = quat_norm_xp(
                    quat_mul_xp(
                        prev_wq,
                        quat_exp_xp(
                            (max_ang / jnp.maximum(ang_w, 1e-12))
                            * quat_log_xp(
                                quat_mul_xp(
                                    quat_conj_xp(prev_wq, jnp),
                                    jnp.where(jnp.dot(prev_wq, quat_sol) < 0.0, -quat_sol, quat_sol),
                                    jnp,
                                ),
                                jnp,
                            ),
                            jnp,
                        ),
                        jnp,
                    ),
                    jnp,
                )
                quat_cmd = jnp.where(need_sl, jnp.where(q_sl[0] < 0.0, -q_sl, q_sl), quat_sol)
                omega_cmd = jnp.where(
                    wq_ready, aa_nearest(jnp.where(need_sl, q_to_aa(quat_cmd), omega_sol), prev_om), omega_sol
                )

            th_clip = (jnp.max(jnp.abs(th_cmd_c - th_sol)) > 1e-6) | (
                jnp.any((th_cmd_c <= lo_th + 1e-5) | (th_cmd_c >= hi_th - 1e-5))
                & (jnp.max(jnp.abs(th_cmd_c - theta_init)) > 0.1)
            )
            rec_next = jnp.where(
                recovering,
                jnp.where(
                    (jnp.linalg.norm(t_cmd_c - t_init) < 0.025)
                    & (jnp.max(jnp.abs(omega_cmd - omega_sol)) < 1e-6)
                    & (~th_clip),
                    0.0,
                    jnp.maximum(rec_cnt - 1.0, 0.0),
                ),
                0.0,
            )

            r_cmd_c = jnp.where(is_left, mirror_x @ q_to_rmat(quat_cmd) @ robot_mirror.T, q_to_rmat(quat_cmd))
            q_sync = rmat_to_q(r_cmd_c)
            x_sync = jnp.concatenate(
                [t_cmd_c, jnp.where(jnp.dot(q_sync, x_sol[3:7]) >= 0.0, q_sync, -q_sync), th_cmd_c]
            )

            r_fin, p_fin = fk_rp(t_cmd_c, r_cmd_c, th_cmd_c)[:2]
            tac_c = jnp.einsum("fij,fj->fi", r_fin[tac_link], tac_loc) + p_fin[tac_link]
            cp0_c = jnp.einsum("cij,cj->ci", r_fin[cap_link], cap_p0) + p_fin[cap_link]
            cp1_c = jnp.einsum("cij,cj->ci", r_fin[cap_link], cap_p1) + p_fin[cap_link]
            tip_err = jnp.mean(jnp.linalg.norm(tac_c - p_target, axis=-1))
            pinch_err = jnp.linalg.norm((tac_c[fb_opp] - tac_c[0]) - v_tgt_p[jb0])
            q_out = jnp.concatenate(
                [
                    jnp.where(is_left, t_cmd_c @ mirror_x, t_cmd_c),
                    omega_cmd,
                    jnp.where(is_left, th_cmd_c * left_sign, th_cmd_c),
                ]
            )
            tips_out = jnp.where(is_left, tac_c @ mirror_x, tac_c)
            cp0_out = jnp.where(is_left, cp0_c @ mirror_x, cp0_c)
            cp1_out = jnp.where(is_left, cp1_c @ mirror_x, cp1_c)

            sv = put(
                sv,
                x=x_sync,
                x_prev=c_x,
                dt_prev=jnp.array([dt_in]),
                hist_n=jnp.array([jnp.where(recovering | (has_prev < 0.5), 1.0, jnp.minimum(hist_n + 1.0, 2.0))]),
                q_init_prev=q_init_cur,
                ws_x=ws_xo,
                ws_z=ws_zo,
                f_scale=gamma,
                frame_idx=jnp.array([jnp.where(exp_reset, 1.0, f_idx + 1.0)]),
                rec_cnt=jnp.array([rec_next]),
                lim_t=t_cmd_c,
                lim_vt=vt_new,
                lim_th=th_cmd_c,
                lim_vth=vth_new,
                lim_init=jnp.array([1.0]),
                prev_wq=quat_cmd,
                omega_out=omega_cmd,
                wq_init=jnp.array([1.0]),
            )
            return sv, jnp.concatenate(
                [
                    q_out,
                    quat_cmd,
                    tips_out.reshape(-1),
                    cp0_out.reshape(-1),
                    cp1_out.reshape(-1),
                    gamma,
                    jnp.array([tip_err, pinch_err, rec_next]),
                ]
            )

        self._step_body = step_body
        self._step_jit = step_jit = jax.jit(step_body, donate_argnums=(0,))
        o_c0 = nv + 19
        o_c1 = nv + 19 + 3 * n_caps
        o_end = nv + 19 + 6 * n_caps
        cap_r_j = jnp.asarray(cap_r_np)

        def bimanual_body(
            sv_r: jax.Array, sv_l: jax.Array, raw_r: jax.Array, raw_l: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            sv_rn, out_r = step_jit(sv_r, raw_r)
            sv_ln, out_l = step_jit(
                sv_l, raw_l.at[93 : 93 + 6 * n_caps].set(out_r[o_c0:o_end]).at[93 + 6 * n_caps + 5].set(1.0)
            )
            cr0 = out_r[o_c0:o_c1].reshape(n_caps, 3)
            cr1 = out_r[o_c1:o_end].reshape(n_caps, 3)
            cl0 = out_l[o_c0:o_c1].reshape(n_caps, 3)
            cl1 = out_l[o_c1:o_end].reshape(n_caps, 3)
            pa_b, pb_b = segment_closest_points(
                jnp.repeat(cr0, n_caps, axis=0),
                jnp.repeat(cr1, n_caps, axis=0),
                jnp.tile(cl0, (n_caps, 1)),
                jnp.tile(cl1, (n_caps, 1)),
            )
            gap_mm = (
                jnp.min(
                    jnp.linalg.norm(pa_b - pb_b, axis=-1).reshape(n_caps, n_caps) - cap_r_j[:, None] - cap_r_j[None, :]
                )
                * _MM
            )
            return sv_rn, sv_ln, out_r, out_l, gap_mm

        def bimanual_scan_step(
            carry: tuple[jax.Array, jax.Array, jax.Array], raw_rl: jax.Array
        ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
            (sv_r, sv_l, prev_lc), d = carry, self._raw_dim
            rr = (
                raw_rl[:d]
                .at[93 : 93 + 6 * n_caps]
                .set(prev_lc[: 6 * n_caps])
                .at[93 + 6 * n_caps + 5]
                .set(prev_lc[6 * n_caps])
            )
            sv_rn, sv_ln, out_r, out_l, gap_mm = bimanual_body(sv_r, sv_l, rr, raw_rl[d:])
            return (sv_rn, sv_ln, jnp.concatenate([out_l[o_c0:o_end], jnp.array([1.0])])), jnp.concatenate(
                [out_r, out_l, jnp.array([gap_mm])]
            )

        self._bimanual_body = bimanual_body
        self._bimanual_scan_step = bimanual_scan_step

    def _make_initial_state_vec(self) -> jax.Array:
        sv = np.zeros(self._state_dim, dtype=np.float64)
        x0 = np.zeros(self._nq, dtype=np.float64)
        x0[3], x0[7:] = 1.0, np.clip(0.0, self._q_lower, self._q_upper)
        sv[slice(*self._state_idx["x"])] = sv[slice(*self._state_idx["x_prev"])] = x0
        sv[self._state_idx["q_init_prev"][0] + 6 : self._state_idx["q_init_prev"][1]] = x0[7:]
        (
            sv[slice(*self._state_idx["f_scale"])],
            sv[self._state_idx["dt_prev"][0]],
            sv[slice(*self._state_idx["prev_raw_palm"])],
        ) = self._locked_finger_scale, 1.0 / self.config.fps, np.eye(3).reshape(-1)
        for qk in ("prev_wq", "qf_qf", "qf_qr", "qf_qo", "qk_q", "qk_lr", "qk_qo"):
            if qk in self._state_idx:
                sv[self._state_idx[qk][0]] = 1.0
        return jnp.asarray(sv)

    def reset(self, side: HandSide | None = None) -> None:
        if side is None:
            for s in ("right", "left"):
                self.reset(s)
            self._latencies_ms.clear()
            self._step_index = 0
            return
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right', 'left', or None, got {side!r}")
        self._state_vec[side], self._recovering_jump[side], self._last_world_caps[side], self._last_timestamp[side] = (
            self._make_initial_state_vec(),
            0,
            None,
            None,
        )

    def calibrate(self, frame: HandTeleopFrame | Sequence[HandTeleopFrame]) -> CalibrationData:
        frames = [frame] if isinstance(frame, HandTeleopFrame) else list(frame)
        if not frames:
            raise ValueError("calibrate requires at least one HandTeleopFrame")
        mid_scales = []
        per_f = []
        ids = np.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])
        for fr in frames:
            kp, _, _ = self._extract_raw_hand(fr, fr.side)
            mid_scales.append(
                float(
                    np.clip(
                        self._robot_mid_ray_len
                        / max(float(np.sum(np.linalg.norm(np.diff(kp[[0, 9, 10, 11, 12]], axis=0), axis=-1))), 1e-6),
                        0.65,
                        1.45,
                    )
                )
            )
            per_f.append(
                np.clip(
                    self._finger_len_r
                    / np.maximum(np.linalg.norm(np.diff(kp[ids], axis=1), axis=-1).sum(axis=1), 1e-6),
                    0.75,
                    1.65,
                )
            )
        self.calibration = dataclasses.replace(self.calibration, hand_scale=float(np.mean(mid_scales)))
        self._locked_finger_scale = np.mean(per_f, axis=0).astype(np.float64)
        self._scale_locked = True
        af, bf = self._state_idx["f_scale"]
        for s in ("right", "left"):
            self._state_vec[s] = self._state_vec[s].at[af:bf].set(jnp.asarray(self._locked_finger_scale))
        return self.calibration

    def _pack_raw(
        self,
        raw: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        side: HandSide,
        dt: float,
        reset: bool,
        oh_caps: tuple[np.ndarray, np.ndarray] | None,
        buf: np.ndarray,
    ) -> None:
        kp_r, pulp_r, nrm_r = raw
        buf[:63], buf[63:78], buf[78:93] = (
            kp_r.reshape(63),
            (0.0 if pulp_r is None else pulp_r.reshape(15)),
            (0.0 if nrm_r is None else nrm_r.reshape(15)),
        )
        nc3 = 3 * self._num_caps
        oh_end = 93 + 6 * self._num_caps
        if oh_caps is not None:
            buf[93 : 93 + nc3], buf[93 + nc3 : oh_end] = oh_caps[0].reshape(nc3), oh_caps[1].reshape(nc3)
        else:
            buf[93:oh_end] = 0.0
        buf[oh_end : oh_end + 7], buf[oh_end + 7 : oh_end + 12] = (
            [
                dt,
                float(side == "left"),
                float(reset),
                float(pulp_r is not None),
                float(nrm_r is not None),
                float(oh_caps is not None),
                float(self._scale_locked),
            ],
            self._locked_finger_scale,
        )

    def warmup(self) -> float:
        if self._is_compiled:
            return self._compile_s
        dummy_kp = np.zeros((21, 3))
        dummy = np.zeros(self._raw_dim)
        for f_i in range(5):
            for s_i in range(4):
                dummy_kp[1 + 4 * f_i + s_i] = [0.06 + 0.025 * (s_i + 1), 0.04 - 0.02 * f_i, 0.0]
        self._pack_raw((dummy_kp, None, None), "right", 1.0 / self.config.fps, True, None, dummy)
        t0 = time.perf_counter()
        jax.block_until_ready(self._step_jit(self._make_initial_state_vec(), dummy)[1])
        if self.config.bimanual:
            self._bimanual_jit = jax.jit(self._bimanual_body, donate_argnums=(0, 1))
            dummy_l = np.zeros(self._raw_dim)
            self._pack_raw((dummy_kp @ MIRROR_X, None, None), "left", 1.0 / self.config.fps, True, None, dummy_l)
            jax.block_until_ready(
                self._bimanual_jit(self._make_initial_state_vec(), self._make_initial_state_vec(), dummy, dummy_l)[4]
            )
        if self._compile_s == 0.0:
            self._compile_s = float(time.perf_counter() - t0)
        self._is_compiled = True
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
            self._mano_adapters[side] = (
                "direct",
                ManoAdapter(model_dir=right_path, flat_hand_mean=self._mano_flat_hand_mean),
            )
            return self._mano_adapters[side]
        left_candidates = (right_path.with_name("MANO_LEFT.pkl"), right_path.with_name("MANO_LEFT.npz"))
        left_path = next((c for c in left_candidates if c.is_file()), None)
        if left_path is not None:
            import smplx

            self._mano_adapters[side] = (
                "direct",
                ManoAdapter(
                    model=smplx.MANO(
                        model_path=str(left_path),
                        is_rhand=False,
                        use_pca=False,
                        flat_hand_mean=self._mano_flat_hand_mean,
                        ext=left_path.suffix.lstrip("."),
                    )
                ),
            )
            return self._mano_adapters[side]
        raise FileNotFoundError(
            f"MANO left hand model MANO_LEFT.pkl not found next to {right_path}. See docs/ASSETS.md for MANO setup."
        )

    def _extract_mesh_pulp_and_normals(
        self, kp: np.ndarray, verts: np.ndarray, v_nrm: np.ndarray | None, side: HandSide
    ) -> tuple[np.ndarray, np.ndarray | None]:
        kp_c, verts_c = (kp @ MIRROR_X, verts @ MIRROR_X) if side == "left" else (kp, verts)
        if len(verts_c) == 5:
            return verts.copy(), (None if v_nrm is None else _uvec_xp(v_nrm, np))
        mapping = self._mesh_apex_cache.get((len(verts_c), side))
        if mapping is None:
            kin_nrm = _kinematic_normals_xp(kp_c, np)
            apex_ids = np.zeros(5, dtype=np.int64)
            weights = np.zeros((5, len(verts_c)), dtype=np.float64)
            a_pts = kp_c[_DIP_IDS]
            seg_vecs = kp_c[_TIP_IDS] - kp_c[_DIP_IDS]
            seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=-1), 1e-9)
            seg_axes = seg_vecs / seg_lens[:, None]
            rel = verts_c[None, :, :] - a_pts[:, None, :]
            all_s = np.einsum("fvi,fi->fv", rel, seg_axes)
            all_rad = rel - np.clip(all_s, 0.0, seg_lens[:, None])[:, :, None] * seg_axes[:, None, :]
            all_dist = np.linalg.norm(all_rad, axis=-1)
            nearest = np.argmin(all_dist, axis=0)
            for f_i in range(5):
                li_f = seg_lens[f_i]
                pcos = (all_rad[f_i] @ kin_nrm[f_i]) / np.maximum(all_dist[f_i], 1e-12)
                cand = (
                    (nearest == f_i)
                    & (all_s[f_i] >= 0.30 * li_f)
                    & (all_s[f_i] <= 1.05 * li_f)
                    & (all_dist[f_i] <= 0.85 * li_f)
                    & (pcos > 0.2)
                )
                ids = np.flatnonzero(cand if np.any(cand) else (nearest == f_i))
                heights = verts_c[ids] @ kin_nrm[f_i]
                plat = ids[heights >= heights.max() - 0.001]
                apex_ids[f_i] = apex_v = int(
                    plat[np.argmin(np.linalg.norm(verts_c[plat] - verts_c[plat].mean(axis=0), axis=1))]
                )
                weights[f_i, ids[np.linalg.norm(verts_c[ids] - verts_c[apex_v], axis=-1) <= PAD_NORMAL_RADIUS]] = 1.0
                weights[f_i, apex_v] = 1.0
            mapping = self._mesh_apex_cache[(len(verts_c), side)] = (apex_ids, weights)
        return verts[mapping[0]].copy(), (None if v_nrm is None else _uvec_xp(mapping[1] @ v_nrm, np))

    def _extract_raw_hand(
        self, frame: HandTeleopFrame, side: HandSide
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Keypoints plus mesh pad centres / normals when the frame has a mesh. Changes no state."""
        if frame.keypoints is not None:
            _check_palm(frame.keypoints)
            return (
                (
                    frame.keypoints,
                    *self._extract_mesh_pulp_and_normals(frame.keypoints, frame.vertices, frame.vertex_normals, side),
                )
                if frame.vertices is not None
                else (frame.keypoints, None, None)
            )
        assert frame.mano_pose is not None
        mp = frame.mano_pose
        go, hp = (
            (np.zeros((1, 3)), mp.reshape(1, 45)) if mp.size == 45 else (mp[:3].reshape(1, 3), mp[3:48].reshape(1, 45))
        )
        tr = (
            (mp[48:51].reshape(1, 3) if mp.size == 51 else np.zeros((1, 3)))
            if frame.mano_trans is None
            else frame.mano_trans.reshape(1, 3)
        )
        _, adapter = self._get_mano_adapter(side)
        verts_seq, kp_seq = adapter.forward(go, hp, frame.mano_betas, tr)
        from extreme_motion_retargeting.human.hand import compute_vertex_normals

        _check_palm(kp_seq[0])
        return kp_seq[0], *self._extract_mesh_pulp_and_normals(
            kp_seq[0], verts_seq[0], compute_vertex_normals(verts_seq, adapter.faces)[0], side
        )

    def _unpack_out(
        self, out_np: np.ndarray, side: HandSide
    ) -> tuple[np.ndarray, Pose, np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
        nv = self._nv
        nc = self._num_caps
        o_c0 = nv + 19
        o_c1 = nv + 19 + 3 * nc
        o_end = nv + 19 + 6 * nc
        q_cmd = out_np[:nv].copy()
        quat_cmd = out_np[nv : nv + 4].copy()
        tips_w = out_np[nv + 4 : o_c0].reshape(5, 3).copy()
        cp0_w = out_np[o_c0:o_c1].reshape(nc, 3).copy()
        cp1_w = out_np[o_c1:o_end].reshape(nc, 3).copy()
        f_sc = out_np[o_end : o_end + 5]
        self._recovering_jump[side] = int(round(float(out_np[o_end + 7])))
        if not self._scale_locked and not self._calibration_explicit:
            self.calibration = dataclasses.replace(
                self.calibration, hand_scale=float(np.clip(np.mean(f_sc), 0.65, 1.45))
            )
        self._last_world_caps[side] = (cp0_w, cp1_w)
        return (
            q_cmd,
            Pose._fast(q_cmd[:3], quat_cmd),
            tips_w,
            float(out_np[o_end + 5]),
            float(out_np[o_end + 6]),
            (cp0_w, cp1_w),
        )

    def _solve_one_hand(
        self,
        raw: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        side: HandSide,
        dt: float,
        reset: bool,
        oh_caps: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, Pose, np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
        if reset:
            self.reset(side)
        self._pack_raw(raw, side, dt, reset, oh_caps, self._raw_buf)
        self._state_vec[side], flat_out = self._step_jit(self._state_vec[side], self._raw_buf)
        return self._unpack_out(np.asarray(flat_out), side)

    def _step_dt(self, frame: HandTeleopFrame, dt: float | None) -> float:
        """``dt`` if given, else the gap to this hand's previous frame timestamp, else ``1 / fps``.

        A gap longer than ``_MAX_STREAM_DT`` (a dropout) counts as that long, so the speed caps
        still bound the first command after it.
        """
        prev = self._last_timestamp[frame.side]
        val = float(
            min(frame.timestamp - prev, _MAX_STREAM_DT)
            if (dt is None and frame.timestamp is not None and prev is not None and frame.timestamp > prev)
            else ((1.0 / self.config.fps) if dt is None else dt)
        )
        if val <= 0.0 or not math.isfinite(val):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        return val

    def _record_ts(self, side: HandSide, frame: HandTeleopFrame) -> None:
        if frame.timestamp is not None and (
            self._last_timestamp[side] is None or float(frame.timestamp) > self._last_timestamp[side]
        ):
            self._last_timestamp[side] = float(frame.timestamp)

    def _result(
        self,
        out: tuple[np.ndarray, Pose, np.ndarray, float, float, Any],
        side: HandSide,
        elapsed_ms: float,
        **extra: Any,
    ) -> DexterousStepResult:
        q_cmd, wrist_pose, tips_w, tip_err, pinch_err, _ = out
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
            **extra,
        }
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
        if not self._is_compiled:
            self.warmup()
        side = frame.side
        step_dt = self._step_dt(frame, dt)
        t0 = time.perf_counter()
        out = self._solve_one_hand(self._extract_raw_hand(frame, side), side, step_dt, reset, oh_caps=None)
        self._record_ts(side, frame)
        return self._result(out, side, (time.perf_counter() - t0) * 1000.0)

    def step_bimanual(
        self, right_frame: HandTeleopFrame, left_frame: HandTeleopFrame, dt: float | None = None, *, reset: bool = False
    ) -> DexterousStepResult:
        """Retarget both hands; the right hand avoids the left's previous capsules, the left the right's new ones."""
        if right_frame.side != "right" or left_frame.side != "left":
            raise ValueError("step_bimanual takes a right-hand frame and a left-hand frame")
        if not self._is_compiled:
            self.warmup()
        step_dt = self._step_dt(right_frame, dt)
        t0 = time.perf_counter()
        raw_r = self._extract_raw_hand(right_frame, "right")
        raw_l = self._extract_raw_hand(left_frame, "left")
        if self._bimanual_jit is not None:
            if reset:
                self.reset("right")
                self.reset("left")
            self._pack_raw(
                raw_r, "right", step_dt, reset, None if reset else self._last_world_caps["left"], self._raw_buf
            )
            self._pack_raw(raw_l, "left", step_dt, reset, None, self._raw_buf_l)
            self._state_vec["right"], self._state_vec["left"], or_j, ol_j, gap_j = self._bimanual_jit(
                self._state_vec["right"], self._state_vec["left"], self._raw_buf, self._raw_buf_l
            )
            out_r = self._unpack_out(np.asarray(or_j), "right")
            out_l = self._unpack_out(np.asarray(ol_j), "left")
            gap_mm = float(gap_j)
        else:
            out_r = self._solve_one_hand(
                raw_r, "right", step_dt, reset, oh_caps=None if reset else self._last_world_caps["left"]
            )
            out_l = self._solve_one_hand(raw_l, "left", step_dt, reset, oh_caps=out_r[5])
            gap_mm = float(
                np.min(
                    _segment_distance(out_r[5][0][:, None], out_r[5][1][:, None], out_l[5][0][None], out_l[5][1][None])
                    - self._cap_radii[:, None]
                    - self._cap_radii[None, :]
                )
                * _MM
            )
        self._record_ts("right", right_frame)
        self._record_ts("left", left_frame)
        q_l, wp_l, tips_l, tip_err_l, pinch_err_l, _ = out_l
        return self._result(
            out_r,
            "right",
            (time.perf_counter() - t0) * 1000.0,
            tip_pos_error_m=0.5 * (out_r[3] + tip_err_l),
            pinch_error_m=max(out_r[4], pinch_err_l),
            left_q=q_l,
            left_wrist_pose=wp_l,
            left_joint_pos=q_l[6:].copy(),
            left_fingertip_pos=tips_l,
            hand_gap_mm=gap_mm,
        )

    def retarget_stream(
        self, frames: Iterable[HandTeleopFrame | Mapping[HandSide, HandTeleopFrame]], dt: float | None = None
    ) -> list[DexterousStepResult]:
        fr_list = list(frames)
        if (
            len(fr_list) >= 32
            and self.config.bimanual
            and all(isinstance(f, Mapping) and "right" in f and "left" in f for f in fr_list)
        ):
            if not self._is_compiled:
                self.warmup()
            n_f = len(fr_list)
            blk = 64
            d = self._raw_dim
            nc6 = 6 * self._num_caps
            n_pad = ((n_f + blk - 1) // blk) * blk
            raw_rl = np.zeros((n_pad, 2 * d))
            t_p0 = time.perf_counter()
            for i, fm in enumerate(fr_list):
                assert isinstance(fm, Mapping)
                fr_r = fm["right"]
                fr_l = fm["left"]
                if fr_r.side != "right" or fr_l.side != "left":
                    return [self.step(fr, dt=dt) for fr in fr_list]
                sdt = self._step_dt(fr_r, dt)
                self._record_ts("right", fr_r)
                self._record_ts("left", fr_l)
                self._pack_raw(self._extract_raw_hand(fr_r, "right"), "right", sdt, False, None, raw_rl[i, :d])
                self._pack_raw(self._extract_raw_hand(fr_l, "left"), "left", sdt, False, None, raw_rl[i, d:])
            if n_pad > n_f:
                raw_rl[n_f:] = raw_rl[n_f - 1]
            pack_s = time.perf_counter() - t_p0
            lc0 = np.zeros(nc6 + 1)
            prev_l = self._last_world_caps["left"]
            if prev_l is not None:
                lc0[: nc6 // 2], lc0[nc6 // 2 : nc6], lc0[nc6] = prev_l[0].reshape(-1), prev_l[1].reshape(-1), 1.0
            carry = (self._state_vec["right"], self._state_vec["left"], jnp.asarray(lc0))
            if self._bimanual_scan is None:
                self._bimanual_scan = make_chunked_scan(self._bimanual_scan_step)
                jax.block_until_ready(self._bimanual_scan(carry, raw_rl[:blk], jnp.int32(1))[1])
            t_s0 = time.perf_counter()
            blks = []
            for b0 in range(0, n_pad, blk):
                carry, ob = self._bimanual_scan(carry, raw_rl[b0 : b0 + blk], jnp.int32(min(blk, n_f - b0)))
                blks.append(ob)
            outs_np = np.asarray(jnp.concatenate(blks, axis=0)[:n_f])
            per_ms = (((time.perf_counter() - t_s0) + pack_s) * 1000.0) / n_f
            o_d = self._nv + 27 + nc6
            self._state_vec["right"], self._state_vec["left"] = carry[0], carry[1]
            res_bi = []
            for i in range(n_f):
                or_i = self._unpack_out(outs_np[i, :o_d], "right")
                ol_i = self._unpack_out(outs_np[i, o_d : 2 * o_d], "left")
                res_bi.append(
                    self._result(
                        or_i,
                        "right",
                        per_ms,
                        tip_pos_error_m=0.5 * (or_i[3] + ol_i[3]),
                        pinch_error_m=max(or_i[4], ol_i[4]),
                        left_q=ol_i[0],
                        left_wrist_pose=ol_i[1],
                        left_joint_pos=ol_i[0][6:].copy(),
                        left_fingertip_pos=ol_i[2],
                        hand_gap_mm=float(outs_np[i, 2 * o_d]),
                    )
                )
            return res_bi
        if len(fr_list) < 4 or any(isinstance(f, Mapping) for f in fr_list):
            return [self.step(fr, dt=dt) for fr in fr_list]
        typed = [f for f in fr_list if isinstance(f, HandTeleopFrame)]
        side0 = typed[0].side
        if len(typed) != len(fr_list) or any(f.side != side0 for f in typed):
            return [self.step(fr, dt=dt) for fr in fr_list]
        if not self._is_compiled:
            self.warmup()
        n_f = len(typed)
        blk = 64
        n_pad = ((n_f + blk - 1) // blk) * blk
        raw_mat = np.zeros((n_pad, self._raw_dim))
        t_pack0 = time.perf_counter()
        for i, fr in enumerate(typed):
            sdt = self._step_dt(fr, dt)
            self._record_ts(side0, fr)
            self._pack_raw(self._extract_raw_hand(fr, side0), side0, sdt, False, None, raw_mat[i])
        if n_pad > n_f:
            raw_mat[n_f:] = raw_mat[n_f - 1]
        pack_s = time.perf_counter() - t_pack0
        if self._compiled_scan is None:
            self._compiled_scan = make_chunked_scan(self._step_body)
            jax.block_until_ready(self._compiled_scan(self._state_vec[side0], raw_mat[:blk], jnp.int32(1))[1])
        t_solve0 = time.perf_counter()
        sv_cur = self._state_vec[side0]
        blks = []
        for b0 in range(0, n_pad, blk):
            sv_cur, ob = self._compiled_scan(sv_cur, raw_mat[b0 : b0 + blk], jnp.int32(min(blk, n_f - b0)))
            blks.append(ob)
        outs_np = np.asarray(jnp.concatenate(blks, axis=0)[:n_f])
        per_ms = (((time.perf_counter() - t_solve0) + pack_s) * 1000.0) / n_f
        self._state_vec[side0] = sv_cur
        return [self._result(self._unpack_out(outs_np[i], side0), side0, per_ms) for i in range(n_f)]


__all__ = ["DexterousTeleopRetargeter", "teleop_unsupported_reason"]
