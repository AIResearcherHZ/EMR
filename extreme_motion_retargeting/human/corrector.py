"""Input-level motion corrector for noisy monocular 3D human joint trajectories (e.g. CalTennis).

Monocular pose estimators from distant cameras (13-17 m in CalTennis) suffer from four systematic
artifacts that degrade downstream locomotion retargeting if fed directly to differential IK:

1. **Missing-detection gaps & transient spikes**: frames where the person detector dropped out
   (``person_detected == False``) or produced single-frame velocity/acceleration jumps.
2. **High-frequency pose jitter**: 8-15 Hz monocular depth/keypoint chatter that causes limb shaking
   and high joint jerk, while athletic motions (e.g. tennis forehands/serves) still carry real
   high-speed arm swings that naive heavy smoothing would flatten.
3. **Monocular vertical ground drift**: slow 5-30+ cm vertical floating or sinking of the entire
   player over a clip (up to >1 m in CalTennis) because monocular estimators have no court-plane
   contact constraint.
4. **Stance-foot skating**: horizontal jitter/sliding of planted feet on the ground plane.

This module implements a five-stage zero-phase input-level corrector (:func:`correct_smplx22_joints`)
plus an exact bone-preserving orientation reconstructor (:func:`reconstruct_smplx22_to_soma`) that
converts 22-joint SMPL-X 3D positions (Y-up, metres) into EMR's native 77-joint SOMA ``.npz``
representation (:mod:`extreme_motion_retargeting.human.soma`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.human.soma import NUM_JOINTS as SOMA_NUM_JOINTS
from extreme_motion_retargeting.human.soma import SOMA_JOINT_NAMES, SOMA_PARENTS

# Standard 22 SMPL-X body joints (exact order shipped by CalTennis / GVHMR).
SMPLX22_NAMES: tuple[str, ...] = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
)
SMPLX22_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2,
    3, 4, 5, 6, 7, 8,
    9, 9, 9, 12,
    13, 14, 16, 17,
    18, 19,
)
_IDX = {name: i for i, name in enumerate(SMPLX22_NAMES)}
_ARM_INDICES = tuple(_IDX[n] for n in (
    "left_collar", "right_collar", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
))
_BODY_INDICES = tuple(i for i in range(len(SMPLX22_NAMES)) if i != 0 and i not in _ARM_INDICES)

# Correspondence from SMPLX22 -> SOMA 77-joint indices.
_SMPLX22_TO_SOMA: dict[str, str] = {
    "pelvis": "Hips",
    "spine1": "Spine1",
    "spine2": "Spine2",
    "spine3": "Chest",
    "neck": "Neck1",
    "head": "Head",
    "left_collar": "LeftShoulder",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_wrist": "LeftHand",
    "right_collar": "RightShoulder",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_wrist": "RightHand",
    "left_hip": "LeftLeg",
    "left_knee": "LeftShin",
    "left_ankle": "LeftFoot",
    "left_foot": "LeftToeBase",
    "right_hip": "RightLeg",
    "right_knee": "RightShin",
    "right_ankle": "RightFoot",
    "right_foot": "RightToeBase",
}
_SOMA_IDX = {name: i for i, name in enumerate(SOMA_JOINT_NAMES)}


@dataclass(frozen=True)
class CorrectorConfig:
    """Parameters of the input-level motion corrector."""

    # Stage 1: outlier / missing-detection repair
    repair_outliers: bool = True
    root_max_step_m: float = 0.14  # ~4.2 m/s at 30 Hz
    outlier_mad_k: float = 5.0
    body_acc_floor_mps2: float = 35.0
    arm_acc_floor_mps2: float = 90.0
    # A genuine single-frame glitch snaps out and snaps back (sharp V-reversal), whereas a fast
    # tennis forehand swing has high centripetal acceleration along a smooth forward arc (cos > 0.8).
    spike_max_cos: float = -0.5
    spike_min_step_m: float = 0.04

    # Stage 2: zero-phase per-region Butterworth low-pass filtering (Hz; <=0 disables)
    root_cutoff_hz: float = 4.5
    body_cutoff_hz: float = 6.0
    arm_cutoff_hz: float = 8.5
    filter_order: int = 3

    # Stage 3: rigid bone-length projection
    enforce_bone_lengths: bool = True

    # Stage 4: court ground-plane vertical drift removal + stance-foot stabilization
    ground_correction: bool = True
    sole_below_toe_m: float = 0.035  # SMPL-X toe-base height above the sole
    ground_window_s: float = 0.8  # rolling window for slow vertical drift envelope (clips median ~2.5 s)
    ground_quantile: float = 0.10  # lower quantile of min-foot height per window
    ground_drift_cutoff_hz: float = 1.2  # track 1-3 s monocular drift while keeping brief jumps airborne
    stance_stabilize: bool = True
    stance_height_m: float = 0.055  # toe height above sole plane to count as near-ground
    stance_speed_mps: float = 0.40  # horizontal speed threshold for stance foot
    stance_min_frames: int = 4
    stance_blend_frames: int = 4
    stance_lock_alpha: float = 0.75  # 0 = off, 1 = hard lock to stance centroid

    # Stage 5: continuous orientation smoothing (seconds; <=0 disables)
    rot_smooth_sigma_s: float = 0.035


# --------------------------------------------------------------------------- low-level helpers

def _unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def _zero_phase_lowpass(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 3) -> np.ndarray:
    """Zero-phase Butterworth low-pass filter along axis 0 (safe on short clips)."""
    if cutoff_hz <= 0.0 or len(x) < 12:
        return x.copy()
    nyq = 0.5 * fps
    wn = float(cutoff_hz) / nyq
    if wn >= 0.95:
        return x.copy()
    b, a = butter(order, wn, btype="low")
    padlen = min(3 * max(len(a), len(b)), len(x) - 1)
    if padlen < 1:
        return x.copy()
    return filtfilt(b, a, x, axis=0, padlen=padlen)


def _interp_masked(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Replace masked frames ``bad[T]`` in ``x[T, ...]`` via PCHIP interpolation (clamped ends)."""
    if not bad.any():
        return x.copy()
    good = np.flatnonzero(~bad)
    if len(good) < 2:
        return x.copy()
    out = x.copy()
    t = np.arange(len(x), dtype=np.float64)
    shape = x.shape[1:]
    flat = x[good].reshape(len(good), -1)
    interp = PchipInterpolator(good.astype(np.float64), flat, axis=0, extrapolate=False)
    bad_idx = np.flatnonzero(bad)
    vals = interp(t[bad_idx])
    # Clamp leading/trailing missing frames to the nearest valid frame (avoid polynomial blow-up).
    for k, idx in enumerate(bad_idx):
        if idx < good[0]:
            vals[k] = flat[0]
        elif idx > good[-1]:
            vals[k] = flat[-1]
    out[bad_idx] = vals.reshape(len(bad_idx), *shape)
    return out


# --------------------------------------------------------------------------- Stage 1-4: position corrector

def _repair_outliers(joints: np.ndarray, fps: float, cfg: CorrectorConfig,
                     person_detected: np.ndarray | None) -> tuple[np.ndarray, dict[str, int]]:
    """Repair missing-detection frames and transient per-joint acceleration/jump spikes."""
    T, J, _ = joints.shape
    out = joints.copy()
    stats = {"missing_frames": 0, "root_jumps": 0, "joint_spikes": 0}
    if T < 5:
        return out, stats

    # 1. Missing person detections (interpolated bounding boxes in CalTennis)
    if person_detected is not None:
        missing = ~np.asarray(person_detected, dtype=bool)
        if missing.any() and (~missing).sum() >= 2:
            stats["missing_frames"] = int(missing.sum())
            out = _interp_masked(out, missing)

    # 2. Root translation jumps
    dt = 1.0 / fps
    root_step = np.linalg.norm(np.diff(out[:, 0], axis=0), axis=-1)
    bad_root = np.zeros(T, dtype=bool)
    jump_edges = np.flatnonzero(root_step > cfg.root_max_step_m)
    for e in jump_edges:
        # Mark the frame with larger second-order jump.
        if 0 < e < T - 2:
            a0 = np.linalg.norm(out[e, 0] - 0.5 * (out[e - 1, 0] + out[e + 1, 0]))
            a1 = np.linalg.norm(out[e + 1, 0] - 0.5 * (out[e, 0] + out[e + 2, 0]))
            bad_root[e if a0 >= a1 else e + 1] = True
        else:
            bad_root[min(e + 1, T - 1)] = True
    if bad_root.any():
        stats["root_jumps"] = int(bad_root.sum())
        out[:, 0] = _interp_masked(out[:, 0], bad_root)

    # 3. Per-joint single-frame reversal spikes (relative to pelvis for non-root joints).
    # Require a sharp V-shaped reversal (cos(v_prev, v_next) < spike_max_cos) with both steps
    # exceeding spike_min_step_m so fast smooth tennis swing arcs (high centripetal acceleration,
    # cos > +0.8) are preserved intact while teleport glitches are repaired.
    rel = out - out[:, :1]
    v = np.diff(rel, axis=0)  # [T-1, J, 3]
    v1, v2 = v[:-1], v[1:]
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    acc = np.linalg.norm(v2 - v1, axis=-1) / (dt * dt)  # [T-2, J]
    cos_turn = np.sum(v1 * v2, axis=-1) / np.maximum(n1 * n2, 1e-9)
    min_step = np.minimum(n1, n2)
    for j in range(1, J):
        floor = cfg.arm_acc_floor_mps2 if j in _ARM_INDICES else cfg.body_acc_floor_mps2
        med = float(np.median(acc[:, j]))
        mad = float(np.median(np.abs(acc[:, j] - med))) * 1.4826
        thresh = max(floor, med + cfg.outlier_mad_k * mad)
        spikes = np.zeros(T, dtype=bool)
        spikes[1:-1] = (
            (acc[:, j] > thresh)
            & (cos_turn[:, j] < cfg.spike_max_cos)
            & (min_step[:, j] > cfg.spike_min_step_m)
        )
        if spikes.any() and (~spikes).sum() >= 2:
            stats["joint_spikes"] += int(spikes.sum())
            rel[:, j] = _interp_masked(rel[:, j], spikes)
    out[:, 1:] = out[:, :1] + rel[:, 1:]
    return out, stats


def _smooth_joints_hierarchical(joints: np.ndarray, fps: float, cfg: CorrectorConfig) -> np.ndarray:
    """Zero-phase low-pass smoothing with separate cutoffs for root, body, and fast tennis arms."""
    root = _zero_phase_lowpass(joints[:, 0], fps, cfg.root_cutoff_hz, cfg.filter_order)
    body_rel = _zero_phase_lowpass(joints[:, list(_BODY_INDICES)] - joints[:, :1],
                                   fps, cfg.body_cutoff_hz, cfg.filter_order)
    spine3_raw = joints[:, _IDX["spine3"]:_IDX["spine3"] + 1]
    arm_rel = _zero_phase_lowpass(joints[:, list(_ARM_INDICES)] - spine3_raw,
                                  fps, cfg.arm_cutoff_hz, cfg.filter_order)

    out = joints.copy()
    out[:, 0] = root
    for k, idx in enumerate(_BODY_INDICES):
        out[:, idx] = root + body_rel[:, k]
    spine3_smooth = out[:, _IDX["spine3"]:_IDX["spine3"] + 1]
    for k, idx in enumerate(_ARM_INDICES):
        out[:, idx] = spine3_smooth[:, 0] + arm_rel[:, k]
    return out


def _enforce_bone_lengths(joints: np.ndarray, ref_lengths: np.ndarray) -> np.ndarray:
    """Project each bone along SMPLX22_PARENTS onto ``ref_lengths`` (pelvis fixed)."""
    out = joints.copy()
    for j in range(1, len(SMPLX22_NAMES)):
        p = SMPLX22_PARENTS[j]
        direction = _unit(joints[:, j] - joints[:, p])
        out[:, j] = out[:, p] + direction * ref_lengths[j]
    return out


def _solve_2bone_ik(hip: np.ndarray, knee_hint: np.ndarray, target_ankle: np.ndarray,
                    l_thigh: float, l_shin: float) -> tuple[np.ndarray, np.ndarray]:
    """Analytic 2-bone leg IK in the original (hip, knee_hint, ankle) bend plane.

    Returns ``(new_knee, reached_ankle)`` preserving exact thigh and shin lengths.
    """
    vec = target_ankle - hip
    dist = np.linalg.norm(vec, axis=-1, keepdims=True)
    max_d = (l_thigh + l_shin) * 0.998
    min_d = abs(l_thigh - l_shin) + 1e-4
    clamped = np.clip(dist, min_d, max_d)
    u = vec / np.maximum(dist, 1e-9)
    reached_ankle = hip + u * clamped

    # Plane normal from original knee offset perpendicular to hip->ankle
    hint = knee_hint - hip
    perp = hint - np.sum(hint * u, axis=-1, keepdims=True) * u
    perp_n = np.linalg.norm(perp, axis=-1, keepdims=True)
    # Fallback forward direction if leg is fully straight
    fallback = np.zeros_like(perp)
    fallback[..., 2] = 1.0
    fallback = fallback - np.sum(fallback * u, axis=-1, keepdims=True) * u
    bend_dir = np.where(perp_n > 1e-6, perp / np.maximum(perp_n, 1e-9), _unit(fallback))

    d = clamped[..., 0]
    cos_a = np.clip((l_thigh * l_thigh + d * d - l_shin * l_shin) / np.maximum(2.0 * l_thigh * d, 1e-9), -1.0, 1.0)
    sin_a = np.sqrt(np.maximum(0.0, 1.0 - cos_a * cos_a))
    new_knee = hip + (l_thigh * cos_a)[..., None] * u + (l_thigh * sin_a)[..., None] * bend_dir
    return new_knee, reached_ankle


def _stabilize_ground_and_feet(joints: np.ndarray, ref_lengths: np.ndarray, fps: float,
                               cfg: CorrectorConfig) -> tuple[np.ndarray, dict[str, float]]:
    """Remove slow monocular vertical floor drift and suppress stance-foot skating (Y-up)."""
    T = len(joints)
    out = joints.copy()
    li_hip, li_knee, li_ank, li_toe = _IDX["left_hip"], _IDX["left_knee"], _IDX["left_ankle"], _IDX["left_foot"]
    ri_hip, ri_knee, ri_ank, ri_toe = _IDX["right_hip"], _IDX["right_knee"], _IDX["right_ankle"], _IDX["right_foot"]

    # Lowest foot-toe Y per frame (in Y-up world)
    min_toe_y = np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1])
    raw_drift_m = float(np.percentile(min_toe_y, 90) - np.percentile(min_toe_y, 5))

    if cfg.ground_correction:
        # Jump-aware slow monocular vertical drift estimator:
        # 1) Rolling lower-quantile envelope finds a conservative baseline under brief jumps.
        # 2) Frames where even the lowest foot rises > 6 cm above that baseline are masked as
        #    airborne (e.g. jump serves) and bridged linearly between take-off and landing.
        # 3) Zero-phase low-pass filtering of the ground-contact curve tracks slow monocular
        #    vertical drift accurately without flattening genuine jumps.
        win = max(5, int(round(cfg.ground_window_s * fps)))
        half = win // 2
        base_env = np.empty(T, dtype=np.float64)
        for t in range(T):
            lo, hi = max(0, t - half), min(T, t + half + 1)
            base_env[t] = float(np.quantile(min_toe_y[lo:hi], cfg.ground_quantile))
        airborne = (min_toe_y - base_env) > 0.06
        ground_y = _interp_masked(min_toe_y[:, None], airborne)[:, 0] if (~airborne).sum() >= 2 else base_env
        y_floor_toe = _zero_phase_lowpass(ground_y, fps, cfg.ground_drift_cutoff_hz, order=2)
        y_sole = y_floor_toe - cfg.sole_below_toe_m
        out[:, :, 1] -= y_sole[:, None]

    # Soft stance-foot horizontal stabilization + 2-bone leg IK
    stance_frac = 0.0
    if cfg.stance_stabilize and T >= cfg.stance_min_frames + 2:
        dt = 1.0 / fps
        for hip_i, knee_i, ank_i, toe_i in ((li_hip, li_knee, li_ank, li_toe), (ri_hip, ri_knee, ri_ank, ri_toe)):
            toe_h = out[:, toe_i, 1]  # height above sole plane (y=0)
            ank_xz = out[:, ank_i, [0, 2]]
            vel = np.linalg.norm(np.gradient(ank_xz, dt, axis=0), axis=-1)
            near = (toe_h <= cfg.stance_height_m + cfg.sole_below_toe_m) & (vel <= cfg.stance_speed_mps)
            # Find contiguous stance segments >= stance_min_frames
            ank_target = out[:, ank_i].copy()
            toe_offset = out[:, toe_i] - out[:, ank_i]
            blend = np.zeros(T, dtype=np.float64)
            anchor_xz = ank_xz.copy()
            t = 0
            while t < T:
                if not near[t]:
                    t += 1
                    continue
                s = t
                while t < T and near[t]:
                    t += 1
                e = t
                if e - s < cfg.stance_min_frames:
                    continue
                stance_frac += (e - s) / (2.0 * T)
                w = 1.0 / (0.05 + vel[s:e])
                cxz = np.average(ank_xz[s:e], axis=0, weights=w)
                anchor_xz[s:e] = cxz
                # Cosine fade-in / fade-out inside the stance window for C1 continuity
                k = min(cfg.stance_blend_frames, (e - s) // 2)
                ramp = np.ones(e - s, dtype=np.float64)
                if k > 0:
                    u = np.linspace(0.0, np.pi, k + 2)[1:-1]
                    fade = 0.5 * (1.0 - np.cos(u))
                    ramp[:k] = fade
                    ramp[-k:] = fade[::-1]
                blend[s:e] = cfg.stance_lock_alpha * ramp

            if blend.max() > 0.0:
                ank_target[:, 0] = (1.0 - blend) * ank_target[:, 0] + blend * anchor_xz[:, 0]
                ank_target[:, 2] = (1.0 - blend) * ank_target[:, 2] + blend * anchor_xz[:, 1]
                # Clamp toe vertically above sole_below_toe_m during stance
                toe_y_new = ank_target[:, 1] + toe_offset[:, 1]
                lift = np.maximum(0.0, cfg.sole_below_toe_m - toe_y_new) * (blend > 0.0)
                ank_target[:, 1] += lift
                new_knee, reached_ank = _solve_2bone_ik(
                    out[:, hip_i], out[:, knee_i], ank_target, ref_lengths[knee_i], ref_lengths[ank_i],
                )
                out[:, knee_i] = new_knee
                out[:, ank_i] = reached_ank
                out[:, toe_i] = reached_ank + toe_offset

    # Final safety shift: ensure the 2nd-percentile lowest toe stays at sole_below_toe_m (no subterranean clip)
    low_toe = float(np.percentile(np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1]), 2))
    if low_toe < cfg.sole_below_toe_m - 0.01:
        out[:, :, 1] += (cfg.sole_below_toe_m - low_toe)

    post_min_toe_y = np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1])
    post_drift_m = float(np.percentile(post_min_toe_y, 90) - np.percentile(post_min_toe_y, 5))
    return out, {
        "raw_foot_y_drift_m": raw_drift_m,
        "post_foot_y_drift_m": post_drift_m,
        "stance_fraction": float(stance_frac),
    }


def correct_smplx22_joints(
    joints: np.ndarray,
    fps: float = 30.0,
    person_detected: np.ndarray | None = None,
    config: CorrectorConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the 4-stage position corrector on ``joints[T, 22, 3]`` (Y-up, metres).

    Returns ``(corrected_joints, diagnostics)``.
    """
    cfg = config or CorrectorConfig()
    raw = np.asarray(joints, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (22, 3):
        raise ValueError(f"expected [T, 22, 3] SMPL-X body joints, got {raw.shape}")

    # Median bone lengths of the clip before smoothing (exact subject limb lengths)
    ref_lengths = np.zeros(22, dtype=np.float64)
    for j in range(1, 22):
        p = SMPLX22_PARENTS[j]
        ref_lengths[j] = float(np.median(np.linalg.norm(raw[:, j] - raw[:, p], axis=-1)))

    dt = 1.0 / fps
    raw_wrist_acc = float(np.percentile(np.linalg.norm(np.diff(raw[:, [20, 21]], n=2, axis=0), axis=-1) / (dt * dt), 95)) if len(raw) >= 3 else 0.0

    x = raw.copy()
    outlier_stats: dict[str, int] = {"missing_frames": 0, "root_jumps": 0, "joint_spikes": 0}
    if cfg.repair_outliers:
        x, outlier_stats = _repair_outliers(x, fps, cfg, person_detected)

    x = _smooth_joints_hierarchical(x, fps, cfg)

    if cfg.enforce_bone_lengths:
        x = _enforce_bone_lengths(x, ref_lengths)

    x, ground_stats = _stabilize_ground_and_feet(x, ref_lengths, fps, cfg)

    post_wrist_acc = float(np.percentile(np.linalg.norm(np.diff(x[:, [20, 21]], n=2, axis=0), axis=-1) / (dt * dt), 95)) if len(x) >= 3 else 0.0
    diag: dict[str, Any] = {
        **outlier_stats,
        **ground_stats,
        "raw_wrist_p95_acc_mps2": raw_wrist_acc,
        "post_wrist_p95_acc_mps2": post_wrist_acc,
        "mean_joint_disp_mm": float(np.mean(np.linalg.norm(x - raw, axis=-1)) * 1000.0),
    }
    return x, diag


# --------------------------------------------------------------------------- Stage 5: 3D orientations -> SOMA 77

def _make_frame_xy(x_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    """Right-handed frame ``[T, 3, 3]`` with column 0 = ``unit(x_axis)``, col 1 near ``y_hint``."""
    x = _unit(x_axis)
    y = _unit(y_hint - np.sum(y_hint * x, axis=-1, keepdims=True) * x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def _make_frame_yx(y_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    """Right-handed frame ``[T, 3, 3]`` with column 1 = ``unit(y_axis)``, col 0 near ``x_hint``."""
    y = _unit(y_axis)
    x = _unit(x_hint - np.sum(x_hint * y, axis=-1, keepdims=True) * y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)


def _smooth_rotations(R: np.ndarray, fps: float, sigma_s: float) -> np.ndarray:
    """Smooth ``[T, 3, 3]`` rotation matrices via sign-continuous quaternion Gaussian filtering."""
    if sigma_s <= 0.0 or len(R) < 5:
        return R
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    for t in range(1, len(q)):
        if float(np.dot(q[t], q[t - 1])) < 0.0:
            q[t] = -q[t]
    qs = gaussian_filter1d(q, sigma=sigma_s * fps, axis=0, mode="nearest")
    qs /= np.maximum(np.linalg.norm(qs, axis=-1, keepdims=True), 1e-12)
    return Rotation.from_quat(qs).as_matrix()


def _build_soma_rest_from_smplx22(joints: np.ndarray, sole_below_toe_m: float = 0.035) -> tuple[np.ndarray, float, float]:
    """Build a canonical T-pose ``rest_joints[77, 3]`` (Y-up, Hips at origin) matching clip bone lengths.

    Returns ``(rest_joints, rest_ground_y, foot_pitch_rad)``.
    """
    L = np.zeros(22, dtype=np.float64)
    for j in range(1, 22):
        p = SMPLX22_PARENTS[j]
        L[j] = float(np.median(np.linalg.norm(joints[:, j] - joints[:, p], axis=-1)))

    # Symmetrize left/right limb lengths slightly? Keep exact per-side lengths so FK matches the clip.
    # Measure hip offset in pelvis local frame on the clip (median).
    pelvis_x = _unit(joints[:, _IDX["left_hip"]] - joints[:, _IDX["right_hip"]])
    hip_mid = 0.5 * (joints[:, _IDX["left_hip"]] + joints[:, _IDX["right_hip"]])
    pelvis_y = _unit(joints[:, _IDX["spine1"]] - hip_mid)
    pelvis_y = _unit(pelvis_y - np.sum(pelvis_y * pelvis_x, axis=-1, keepdims=True) * pelvis_x)
    pelvis_z = np.cross(pelvis_x, pelvis_y)
    R_pel = np.stack([pelvis_x, pelvis_y, pelvis_z], axis=-1)

    def med_local(frame: np.ndarray, child: str, parent: str) -> np.ndarray:
        v = joints[:, _IDX[child]] - joints[:, _IDX[parent]]
        loc = np.einsum("tji,tj->ti", frame, v)
        return np.median(loc, axis=0)

    lh_off = med_local(R_pel, "left_hip", "pelvis")
    rh_off = med_local(R_pel, "right_hip", "pelvis")
    s1_off = med_local(R_pel, "spine1", "pelvis")

    # Chest local frame on the clip to measure exact collar offsets (spine3 -> left/right_collar)
    sh_vec = joints[:, _IDX["left_shoulder"]] - joints[:, _IDX["right_shoulder"]]
    R_ch = _make_frame_yx(joints[:, _IDX["neck"]] - joints[:, _IDX["spine3"]], sh_vec)
    lc_off = med_local(R_ch, "left_collar", "spine3")
    rc_off = med_local(R_ch, "right_collar", "spine3")

    # Foot rest pitch angle (toe base below ankle in standing frames)
    foot_dy = float(np.median(np.concatenate([
        joints[:, _IDX["left_ankle"], 1] - joints[:, _IDX["left_foot"], 1],
        joints[:, _IDX["right_ankle"], 1] - joints[:, _IDX["right_foot"], 1],
    ])))
    l_foot = 0.5 * (L[_IDX["left_foot"]] + L[_IDX["right_foot"]])
    foot_dy = float(np.clip(foot_dy, 0.01, 0.85 * l_foot))
    foot_dz = float(np.sqrt(max(l_foot * l_foot - foot_dy * foot_dy, 1e-6)))
    foot_pitch = float(np.arctan2(foot_dy, foot_dz))

    rest = np.zeros((SOMA_NUM_JOINTS, 3), dtype=np.float64)
    # Spine
    rest[_SOMA_IDX["Hips"]] = [0.0, 0.0, 0.0]
    rest[_SOMA_IDX["Spine1"]] = [0.0, s1_off[1], s1_off[2]]
    rest[_SOMA_IDX["Spine2"]] = rest[_SOMA_IDX["Spine1"]] + [0.0, L[_IDX["spine2"]], 0.0]
    rest[_SOMA_IDX["Chest"]] = rest[_SOMA_IDX["Spine2"]] + [0.0, L[_IDX["spine3"]], 0.0]
    rest[_SOMA_IDX["Neck1"]] = rest[_SOMA_IDX["Chest"]] + [0.0, L[_IDX["neck"]], 0.0]
    rest[_SOMA_IDX["Neck2"]] = rest[_SOMA_IDX["Neck1"]] + [0.0, 0.5 * L[_IDX["head"]], 0.0]
    rest[_SOMA_IDX["Head"]] = rest[_SOMA_IDX["Neck1"]] + [0.0, L[_IDX["head"]], 0.0]
    rest[_SOMA_IDX["HeadEnd"]] = rest[_SOMA_IDX["Head"]] + [0.0, 0.12, 0.0]
    rest[_SOMA_IDX["Jaw"]] = rest[_SOMA_IDX["Head"]] + [0.0, -0.02, 0.04]
    rest[_SOMA_IDX["LeftEye"]] = rest[_SOMA_IDX["Head"]] + [0.03, 0.04, 0.07]
    rest[_SOMA_IDX["RightEye"]] = rest[_SOMA_IDX["Head"]] + [-0.03, 0.04, 0.07]

    # Arms (canonical T-pose: left along +x, right along -x; exact local collar offsets from Chest)
    rest[_SOMA_IDX["LeftShoulder"]] = rest[_SOMA_IDX["Chest"]] + lc_off
    rest[_SOMA_IDX["LeftArm"]] = rest[_SOMA_IDX["LeftShoulder"]] + [L[_IDX["left_shoulder"]], 0.0, 0.0]
    rest[_SOMA_IDX["LeftForeArm"]] = rest[_SOMA_IDX["LeftArm"]] + [L[_IDX["left_elbow"]], 0.0, 0.0]
    rest[_SOMA_IDX["LeftHand"]] = rest[_SOMA_IDX["LeftForeArm"]] + [L[_IDX["left_wrist"]], 0.0, 0.0]

    rest[_SOMA_IDX["RightShoulder"]] = rest[_SOMA_IDX["Chest"]] + rc_off
    rest[_SOMA_IDX["RightArm"]] = rest[_SOMA_IDX["RightShoulder"]] + [-L[_IDX["right_shoulder"]], 0.0, 0.0]
    rest[_SOMA_IDX["RightForeArm"]] = rest[_SOMA_IDX["RightArm"]] + [-L[_IDX["right_elbow"]], 0.0, 0.0]
    rest[_SOMA_IDX["RightHand"]] = rest[_SOMA_IDX["RightForeArm"]] + [-L[_IDX["right_wrist"]], 0.0, 0.0]

    # Place finger rest joints at the wrist (unused by locomotion)
    for j in range(SOMA_NUM_JOINTS):
        name = SOMA_JOINT_NAMES[j]
        if name.startswith("LeftHand") and name != "LeftHand":
            rest[j] = rest[_SOMA_IDX["LeftHand"]]
        elif name.startswith("RightHand") and name != "RightHand":
            rest[j] = rest[_SOMA_IDX["RightHand"]]

    # Legs (canonical standing: straight down -y; exact pelvis->hip offset; foot forward +z and down -foot_dy)
    rest[_SOMA_IDX["LeftLeg"]] = lh_off
    rest[_SOMA_IDX["LeftShin"]] = rest[_SOMA_IDX["LeftLeg"]] + [0.0, -L[_IDX["left_knee"]], 0.0]
    rest[_SOMA_IDX["LeftFoot"]] = rest[_SOMA_IDX["LeftShin"]] + [0.0, -L[_IDX["left_ankle"]], 0.0]
    l_f_dz = float(np.sqrt(max(L[_IDX["left_foot"]] ** 2 - foot_dy ** 2, 1e-6)))
    rest[_SOMA_IDX["LeftToeBase"]] = rest[_SOMA_IDX["LeftFoot"]] + [0.0, -foot_dy, l_f_dz]
    rest[_SOMA_IDX["LeftToeEnd"]] = rest[_SOMA_IDX["LeftToeBase"]] + [0.0, 0.0, 0.05]

    rest[_SOMA_IDX["RightLeg"]] = rh_off
    rest[_SOMA_IDX["RightShin"]] = rest[_SOMA_IDX["RightLeg"]] + [0.0, -L[_IDX["right_knee"]], 0.0]
    rest[_SOMA_IDX["RightFoot"]] = rest[_SOMA_IDX["RightShin"]] + [0.0, -L[_IDX["right_ankle"]], 0.0]
    r_f_dz = float(np.sqrt(max(L[_IDX["right_foot"]] ** 2 - foot_dy ** 2, 1e-6)))
    rest[_SOMA_IDX["RightToeBase"]] = rest[_SOMA_IDX["RightFoot"]] + [0.0, -foot_dy, r_f_dz]
    rest[_SOMA_IDX["RightToeEnd"]] = rest[_SOMA_IDX["RightToeBase"]] + [0.0, 0.0, 0.05]

    rest_ground_y = float(min(rest[_SOMA_IDX["LeftToeBase"], 1], rest[_SOMA_IDX["RightToeBase"], 1]) - sole_below_toe_m)
    return rest, rest_ground_y, foot_pitch


def reconstruct_smplx22_to_soma(
    joints: np.ndarray,
    fps: float = 30.0,
    config: CorrectorConfig | None = None,
) -> dict[str, Any]:
    """Reconstruct T-pose-relative SOMA 77-joint poses from corrected ``joints[T, 22, 3]`` (Y-up, m).

    Returns a dictionary ready to save with ``np.savez`` and load via
    :func:`extreme_motion_retargeting.human.soma.load_soma_npz`.
    """
    cfg = config or CorrectorConfig()
    P = np.asarray(joints, dtype=np.float64)
    T = len(P)
    rest, rest_ground_y, foot_pitch = _build_soma_rest_from_smplx22(P, cfg.sole_below_toe_m)

    # Global rotation matrices G[T, 77, 3, 3] initialized to identity
    G = np.broadcast_to(np.eye(3, dtype=np.float64), (T, SOMA_NUM_JOINTS, 3, 3)).copy()

    # 1. Pelvis (Hips)
    hip_mid = 0.5 * (P[:, _IDX["left_hip"]] + P[:, _IDX["right_hip"]])
    G_pel = _make_frame_yx(P[:, _IDX["spine1"]] - hip_mid, P[:, _IDX["left_hip"]] - P[:, _IDX["right_hip"]])
    G[:, _SOMA_IDX["Hips"]] = _smooth_rotations(G_pel, fps, cfg.rot_smooth_sigma_s)

    # 2. Chest (spine3) and Spine1/Spine2
    sh_vec = P[:, _IDX["left_shoulder"]] - P[:, _IDX["right_shoulder"]]
    G_chest = _make_frame_yx(P[:, _IDX["neck"]] - P[:, _IDX["spine3"]], sh_vec)
    G_s1 = _make_frame_yx(P[:, _IDX["spine2"]] - P[:, _IDX["spine1"]], 0.65 * G_pel[:, :, 0] + 0.35 * G_chest[:, :, 0])
    G_s2 = _make_frame_yx(P[:, _IDX["spine3"]] - P[:, _IDX["spine2"]], 0.35 * G_pel[:, :, 0] + 0.65 * G_chest[:, :, 0])
    G_neck = _make_frame_yx(P[:, _IDX["head"]] - P[:, _IDX["neck"]], G_chest[:, :, 0])
    for name, mat in (("Spine1", G_s1), ("Spine2", G_s2), ("Chest", G_chest), ("Neck1", G_neck),
                      ("Neck2", G_neck), ("Head", G_neck)):
        G[:, _SOMA_IDX[name]] = _smooth_rotations(mat, fps, cfg.rot_smooth_sigma_s)

    # 3. Legs & Feet
    R_foot_unpitch = Rotation.from_euler("x", -foot_pitch).as_matrix()  # rotates tilted toe-bone to level foot
    for side, s_prefix in (("left", "Left"), ("right", "Right")):
        hip = P[:, _IDX[f"{side}_hip"]]
        knee = P[:, _IDX[f"{side}_knee"]]
        ank = P[:, _IDX[f"{side}_ankle"]]
        toe = P[:, _IDX[f"{side}_foot"]]

        thigh_down = _unit(knee - hip)
        shin_down = _unit(ank - knee)
        # Knee hinge axis (+x, left): thigh_down x shin_down points along +x when knee bends backward
        cross_k = np.cross(thigh_down, shin_down)
        sin_k = np.linalg.norm(cross_k, axis=-1, keepdims=True)
        # Blend knee-plane +x with pelvis +x when leg is straight (smooth, no sign flip)
        w_k = np.clip((sin_k - 0.08) / 0.25, 0.0, 1.0)
        x_hint = w_k * _unit(cross_k) + (1.0 - w_k) * G[:, _SOMA_IDX["Hips"], :, 0]
        # Ensure sign agreement with pelvis +x
        flip = np.sum(x_hint * G[:, _SOMA_IDX["Hips"], :, 0], axis=-1, keepdims=True) < 0.0
        x_hint = np.where(flip, -x_hint, x_hint)

        G_thigh = _make_frame_yx(-thigh_down, x_hint)
        G_shin = _make_frame_yx(-shin_down, G_thigh[:, :, 0])

        # Foot: toe vector points along local (0, -sin(pitch), +cos(pitch)) in the level foot frame.
        # Build tilted frame with col 2 = unit(toe - ank), col 0 near (-shin_down x foot_fwd), then unpitch!
        foot_fwd = _unit(toe - ank)
        foot_x_hint = np.cross(-shin_down, foot_fwd)
        fx_norm = np.linalg.norm(foot_x_hint, axis=-1, keepdims=True)
        foot_x = np.where(fx_norm > 0.15, foot_x_hint / np.maximum(fx_norm, 1e-9), G_shin[:, :, 0])
        foot_x = _unit(foot_x - np.sum(foot_x * foot_fwd, axis=-1, keepdims=True) * foot_fwd)
        foot_y = np.cross(foot_fwd, foot_x)
        G_foot_tilted = np.stack([foot_x, foot_y, foot_fwd], axis=-1)
        G_foot = np.einsum("tij,jk->tik", G_foot_tilted, R_foot_unpitch)

        G[:, _SOMA_IDX[f"{s_prefix}Leg"]] = _smooth_rotations(G_thigh, fps, cfg.rot_smooth_sigma_s)
        G[:, _SOMA_IDX[f"{s_prefix}Shin"]] = _smooth_rotations(G_shin, fps, cfg.rot_smooth_sigma_s)
        G_foot_s = _smooth_rotations(G_foot, fps, cfg.rot_smooth_sigma_s)
        G[:, _SOMA_IDX[f"{s_prefix}Foot"]] = G_foot_s
        G[:, _SOMA_IDX[f"{s_prefix}ToeBase"]] = G_foot_s
        G[:, _SOMA_IDX[f"{s_prefix}ToeEnd"]] = G_foot_s

    # 4. Arms (left: bone along +x; right: bone along -x)
    for side, s_prefix, sign in (("left", "Left", 1.0), ("right", "Right", -1.0)):
        col = P[:, _IDX[f"{side}_collar"]]
        sh = P[:, _IDX[f"{side}_shoulder"]]
        el = P[:, _IDX[f"{side}_elbow"]]
        wr = P[:, _IDX[f"{side}_wrist"]]

        ua = _unit(el - sh)
        fa = _unit(wr - el)
        # Elbow hinge axis (+y, up in T-pose): for left arm (+x -> +z bend), fa x ua = +y; right arm: ua x fa = +y
        cross_e = np.cross(fa, ua) if sign > 0 else np.cross(ua, fa)
        sin_e = np.linalg.norm(cross_e, axis=-1, keepdims=True)
        w_e = np.clip((sin_e - 0.10) / 0.25, 0.0, 1.0)
        chest_y = G[:, _SOMA_IDX["Chest"], :, 1]
        y_hint = w_e * _unit(cross_e) + (1.0 - w_e) * chest_y
        # Keep consistent side if elbow hinge normal flips near singularity
        G_col = _make_frame_xy(sign * _unit(sh - col), chest_y)
        G_ua = _make_frame_xy(sign * ua, y_hint)
        G_fa = _make_frame_xy(sign * fa, G_ua[:, :, 1])

        G[:, _SOMA_IDX[f"{s_prefix}Shoulder"]] = _smooth_rotations(G_col, fps, cfg.rot_smooth_sigma_s)
        G[:, _SOMA_IDX[f"{s_prefix}Arm"]] = _smooth_rotations(G_ua, fps, cfg.rot_smooth_sigma_s)
        G_fa_s = _smooth_rotations(G_fa, fps, cfg.rot_smooth_sigma_s)
        G[:, _SOMA_IDX[f"{s_prefix}ForeArm"]] = G_fa_s
        G[:, _SOMA_IDX[f"{s_prefix}Hand"]] = G_fa_s

    # Propagate wrist rotation to child finger joints (unused by locomotion, keeps local poses = 0)
    for j in range(SOMA_NUM_JOINTS):
        p = SOMA_PARENTS[j]
        if p >= 0 and SOMA_JOINT_NAMES[j] not in _SMPLX22_TO_SOMA.values() and SOMA_JOINT_NAMES[j] not in (
            "Neck2", "HeadEnd", "Jaw", "LeftEye", "RightEye", "LeftToeEnd", "RightToeEnd",
        ):
            G[:, j] = G[:, p]

    # Convert global rotations -> local T-pose-relative axis-angle poses [T, 77, 3]
    poses = np.zeros((T, SOMA_NUM_JOINTS, 3), dtype=np.float32)
    for j in range(SOMA_NUM_JOINTS):
        p = SOMA_PARENTS[j]
        local = G[:, j] if p < 0 else np.einsum("tji,tjk->tik", G[:, p], G[:, j])
        poses[:, j] = Rotation.from_matrix(local).as_rotvec().astype(np.float32)

    transl = P[:, 0].astype(np.float32)
    return {
        "poses": poses,
        "transl": transl,
        "joint_names": np.asarray(SOMA_JOINT_NAMES),
        "joint_parents": np.asarray(SOMA_PARENTS, dtype=np.int64),
        "rest_joints": rest.astype(np.float32),
        "rest_ground_y": np.float64(rest_ground_y),
        "fps": np.float64(fps),
        "unit": np.str_("meters"),
        "up": np.str_("y"),
        "absolute_pose": np.bool_(False),
        "rotation_repr": np.str_("rotvec"),
        "identity_model_type": np.str_("caltennis_smplx22"),
    }


__all__ = [
    "CorrectorConfig",
    "SMPLX22_NAMES",
    "SMPLX22_PARENTS",
    "correct_smplx22_joints",
    "reconstruct_smplx22_to_soma",
]
