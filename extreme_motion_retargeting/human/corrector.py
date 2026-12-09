"""Input-level motion corrector for noisy monocular 3D human joint trajectories (e.g. CalTennis)."""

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

SMPLX22_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
SMPLX22_PARENTS: tuple[int, ...] = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
_IDX = {name: i for i, name in enumerate(SMPLX22_NAMES)}
_ARM_INDICES = tuple(
    _IDX[n]
    for n in (
        "left_collar",
        "right_collar",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
    )
)
_BODY_INDICES = tuple(i for i in range(len(SMPLX22_NAMES)) if i != 0 and i not in _ARM_INDICES)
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

    repair_outliers: bool = True
    root_max_step_m: float = 0.14
    outlier_mad_k: float = 5.0
    body_acc_floor_mps2: float = 35.0
    arm_acc_floor_mps2: float = 90.0
    spike_max_cos: float = -0.5
    spike_min_step_m: float = 0.04
    root_cutoff_hz: float = 4.5
    body_cutoff_hz: float = 6.0
    arm_cutoff_hz: float = 8.5
    filter_order: int = 3
    enforce_bone_lengths: bool = True
    ground_correction: bool = True
    sole_below_toe_m: float = 0.035
    ground_window_s: float = 0.8
    ground_quantile: float = 0.10
    ground_drift_cutoff_hz: float = 1.2
    stance_stabilize: bool = True
    stance_height_m: float = 0.055
    stance_speed_mps: float = 0.40
    stance_min_frames: int = 4
    stance_blend_frames: int = 4
    stance_lock_alpha: float = 0.75
    rot_smooth_sigma_s: float = 0.035


def _unit(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def _zero_phase_lowpass(x: np.ndarray, fps: float, cutoff_hz: float, order: int = 3) -> np.ndarray:
    wn = float(cutoff_hz) / (0.5 * fps) if cutoff_hz > 0.0 and len(x) >= 12 else 1.0
    if wn >= 0.95:
        return x.copy()
    b, a = butter(order, wn, btype="low")
    return (
        x.copy()
        if (padlen := min(3 * max(len(a), len(b)), len(x) - 1)) < 1
        else filtfilt(b, a, x, axis=0, padlen=padlen)
    )


def _interp_masked(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    if not bad.any() or len(good := np.flatnonzero(~bad)) < 2:
        return x.copy()
    out, flat, bad_idx = x.copy(), x[good].reshape(len(good), -1), np.flatnonzero(bad)
    vals = PchipInterpolator(good.astype(np.float64), flat, axis=0, extrapolate=False)(bad_idx.astype(np.float64))
    vals[bad_idx < good[0]], vals[bad_idx > good[-1]] = flat[0], flat[-1]
    out[bad_idx] = vals.reshape(len(bad_idx), *x.shape[1:])
    return out


def _repair_outliers(
    joints: np.ndarray, fps: float, cfg: CorrectorConfig, person_detected: np.ndarray | None
) -> tuple[np.ndarray, dict[str, int]]:
    T, J, _ = joints.shape
    out, stats = joints.copy(), {"missing_frames": 0, "root_jumps": 0, "joint_spikes": 0}
    if T < 5:
        return out, stats
    if (
        person_detected is not None
        and (missing := ~np.asarray(person_detected, dtype=bool)).any()
        and (~missing).sum() >= 2
    ):
        stats["missing_frames"], out = int(missing.sum()), _interp_masked(out, missing)
    dt, bad_root = 1.0 / fps, np.zeros(T, dtype=bool)
    for e in np.flatnonzero(np.linalg.norm(np.diff(out[:, 0], axis=0), axis=-1) > cfg.root_max_step_m):
        bad_root[
            (
                e
                if np.linalg.norm(out[e, 0] - 0.5 * (out[e - 1, 0] + out[e + 1, 0]))
                >= np.linalg.norm(out[e + 1, 0] - 0.5 * (out[e, 0] + out[e + 2, 0]))
                else e + 1
            )
            if 0 < e < T - 2
            else min(e + 1, T - 1)
        ] = True
    if bad_root.any():
        stats["root_jumps"], out[:, 0] = int(bad_root.sum()), _interp_masked(out[:, 0], bad_root)
    rel = out - out[:, :1]
    v = np.diff(rel, axis=0)
    v1, v2 = v[:-1], v[1:]
    n1, n2 = np.linalg.norm(v1, axis=-1), np.linalg.norm(v2, axis=-1)
    acc, cos_turn, min_step = (
        np.linalg.norm(v2 - v1, axis=-1) / (dt * dt),
        np.sum(v1 * v2, axis=-1) / np.maximum(n1 * n2, 1e-9),
        np.minimum(n1, n2),
    )
    for j in range(1, J):
        med = float(np.median(acc[:, j]))
        thresh = max(
            cfg.arm_acc_floor_mps2 if j in _ARM_INDICES else cfg.body_acc_floor_mps2,
            med + cfg.outlier_mad_k * float(np.median(np.abs(acc[:, j] - med))) * 1.4826,
        )
        spikes = np.zeros(T, dtype=bool)
        spikes[1:-1] = (
            (acc[:, j] > thresh) & (cos_turn[:, j] < cfg.spike_max_cos) & (min_step[:, j] > cfg.spike_min_step_m)
        )
        if spikes.any() and (~spikes).sum() >= 2:
            stats["joint_spikes"] += int(spikes.sum())
            rel[:, j] = _interp_masked(rel[:, j], spikes)
    out[:, 1:] = out[:, :1] + rel[:, 1:]
    return out, stats


def _smooth_joints_hierarchical(joints: np.ndarray, fps: float, cfg: CorrectorConfig) -> np.ndarray:
    root, s3, out = (
        _zero_phase_lowpass(joints[:, 0], fps, cfg.root_cutoff_hz, cfg.filter_order),
        _IDX["spine3"],
        joints.copy(),
    )
    out[:, 0] = root
    out[:, list(_BODY_INDICES)] = root[:, None] + _zero_phase_lowpass(
        joints[:, list(_BODY_INDICES)] - joints[:, :1], fps, cfg.body_cutoff_hz, cfg.filter_order
    )
    out[:, list(_ARM_INDICES)] = out[:, s3 : s3 + 1] + _zero_phase_lowpass(
        joints[:, list(_ARM_INDICES)] - joints[:, s3 : s3 + 1], fps, cfg.arm_cutoff_hz, cfg.filter_order
    )
    return out


def _solve_2bone_ik(
    hip: np.ndarray, knee_hint: np.ndarray, target_ankle: np.ndarray, l_thigh: float, l_shin: float
) -> tuple[np.ndarray, np.ndarray]:
    vec = target_ankle - hip
    dist = np.linalg.norm(vec, axis=-1, keepdims=True)
    clamped, u, hint = (
        np.clip(dist, abs(l_thigh - l_shin) + 1e-4, (l_thigh + l_shin) * 0.998),
        vec / np.maximum(dist, 1e-9),
        knee_hint - hip,
    )
    perp = hint - np.sum(hint * u, axis=-1, keepdims=True) * u
    perp_n, fb = np.linalg.norm(perp, axis=-1, keepdims=True), np.zeros_like(perp)
    fb[..., 2] = 1.0
    bend_dir, d = (
        np.where(
            perp_n > 1e-6, perp / np.maximum(perp_n, 1e-9), _unit(fb - np.sum(fb * u, axis=-1, keepdims=True) * u)
        ),
        clamped[..., 0],
    )
    cos_a = np.clip((l_thigh * l_thigh + d * d - l_shin * l_shin) / np.maximum(2.0 * l_thigh * d, 1e-9), -1.0, 1.0)
    return hip + (l_thigh * cos_a)[..., None] * u + (l_thigh * np.sqrt(np.maximum(0.0, 1.0 - cos_a * cos_a)))[
        ..., None
    ] * bend_dir, hip + u * clamped


def _stabilize_ground_and_feet(
    joints: np.ndarray, ref_lengths: np.ndarray, fps: float, cfg: CorrectorConfig
) -> tuple[np.ndarray, dict[str, float]]:
    T, out = len(joints), joints.copy()
    li_hip, li_knee, li_ank, li_toe, ri_hip, ri_knee, ri_ank, ri_toe = (
        _IDX[k]
        for k in (
            "left_hip",
            "left_knee",
            "left_ankle",
            "left_foot",
            "right_hip",
            "right_knee",
            "right_ankle",
            "right_foot",
        )
    )
    min_toe_y = np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1])
    raw_drift_m = float(np.percentile(min_toe_y, 90) - np.percentile(min_toe_y, 5))
    if cfg.ground_correction:
        half = max(5, int(round(cfg.ground_window_s * fps))) // 2
        base_env = np.array(
            [
                float(np.quantile(min_toe_y[max(0, t - half) : min(T, t + half + 1)], cfg.ground_quantile))
                for t in range(T)
            ]
        )
        airborne = (min_toe_y - base_env) > 0.06
        ground_y = _interp_masked(min_toe_y[:, None], airborne)[:, 0] if (~airborne).sum() >= 2 else base_env
        out[:, :, 1] -= (
            _zero_phase_lowpass(ground_y, fps, cfg.ground_drift_cutoff_hz, order=2) - cfg.sole_below_toe_m
        )[:, None]
    stance_frac = 0.0
    if cfg.stance_stabilize and T >= cfg.stance_min_frames + 2:
        dt = 1.0 / fps
        for hip_i, knee_i, ank_i, toe_i in ((li_hip, li_knee, li_ank, li_toe), (ri_hip, ri_knee, ri_ank, ri_toe)):
            ank_xz = out[:, ank_i, [0, 2]]
            vel = np.linalg.norm(np.gradient(ank_xz, dt, axis=0), axis=-1)
            near, ank_target, toe_offset, blend, anchor_xz, t = (
                (out[:, toe_i, 1] <= cfg.stance_height_m + cfg.sole_below_toe_m) & (vel <= cfg.stance_speed_mps),
                out[:, ank_i].copy(),
                out[:, toe_i] - out[:, ank_i],
                np.zeros(T, dtype=np.float64),
                ank_xz.copy(),
                0,
            )
            while t < T:
                if not near[t]:
                    t += 1
                    continue
                s = t
                while t < T and near[t]:
                    t += 1
                if t - s >= cfg.stance_min_frames:
                    stance_frac += (t - s) / (2.0 * T)
                    anchor_xz[s:t] = np.average(ank_xz[s:t], axis=0, weights=1.0 / (0.05 + vel[s:t]))
                    k, ramp = min(cfg.stance_blend_frames, (t - s) // 2), np.ones(t - s, dtype=np.float64)
                    if k > 0:
                        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, k + 2)[1:-1]))
                        ramp[:k], ramp[-k:] = fade, fade[::-1]
                    blend[s:t] = cfg.stance_lock_alpha * ramp
            if blend.max() > 0.0:
                ank_target[:, 0], ank_target[:, 2] = (
                    (1.0 - blend) * ank_target[:, 0] + blend * anchor_xz[:, 0],
                    (1.0 - blend) * ank_target[:, 2] + blend * anchor_xz[:, 1],
                )
                ank_target[:, 1] += np.maximum(0.0, cfg.sole_below_toe_m - (ank_target[:, 1] + toe_offset[:, 1])) * (
                    blend > 0.0
                )
                new_knee, reached_ank = _solve_2bone_ik(
                    out[:, hip_i], out[:, knee_i], ank_target, ref_lengths[knee_i], ref_lengths[ank_i]
                )
                out[:, knee_i], out[:, ank_i], out[:, toe_i] = new_knee, reached_ank, reached_ank + toe_offset
    if (
        low_toe := float(np.percentile(np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1]), 2))
    ) < cfg.sole_below_toe_m - 0.01:
        out[:, :, 1] += cfg.sole_below_toe_m - low_toe
    post_min = np.minimum(out[:, li_toe, 1], out[:, ri_toe, 1])
    return out, {
        "raw_foot_y_drift_m": raw_drift_m,
        "post_foot_y_drift_m": float(np.percentile(post_min, 90) - np.percentile(post_min, 5)),
        "stance_fraction": float(stance_frac),
    }


def correct_smplx22_joints(
    joints: np.ndarray,
    fps: float = 30.0,
    person_detected: np.ndarray | None = None,
    config: CorrectorConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the 4-stage position corrector on ``joints[T, 22, 3]`` (Y-up, metres)."""
    cfg, raw = config or CorrectorConfig(), np.asarray(joints, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[1:] != (22, 3):
        raise ValueError(f"expected [T, 22, 3] SMPL-X body joints, got {raw.shape}")
    ref_lengths, dt = (
        np.array(
            [
                0.0 if j == 0 else float(np.median(np.linalg.norm(raw[:, j] - raw[:, SMPLX22_PARENTS[j]], axis=-1)))
                for j in range(22)
            ]
        ),
        1.0 / fps,
    )

    def acc_fn(a):  # p95 wrist acceleration (joints 20, 21), m/s^2
        if len(a) < 3:
            return 0.0
        return float(np.percentile(np.linalg.norm(np.diff(a[:, [20, 21]], n=2, axis=0), axis=-1) / (dt * dt), 95))

    x, outlier_stats = (
        _repair_outliers(raw.copy(), fps, cfg, person_detected)
        if cfg.repair_outliers
        else (raw.copy(), {"missing_frames": 0, "root_jumps": 0, "joint_spikes": 0})
    )
    x = _smooth_joints_hierarchical(x, fps, cfg)
    if cfg.enforce_bone_lengths:
        out = x.copy()
        for j in range(1, 22):
            p = SMPLX22_PARENTS[j]
            out[:, j] = out[:, p] + _unit(x[:, j] - x[:, p]) * ref_lengths[j]
        x = out
    x, ground_stats = _stabilize_ground_and_feet(x, ref_lengths, fps, cfg)
    return x, {
        **outlier_stats,
        **ground_stats,
        "raw_wrist_p95_acc_mps2": acc_fn(raw),
        "post_wrist_p95_acc_mps2": acc_fn(x),
        "mean_joint_disp_mm": float(np.mean(np.linalg.norm(x - raw, axis=-1)) * 1000.0),
    }


def _make_frame_xy(x_axis: np.ndarray, y_hint: np.ndarray) -> np.ndarray:
    x = _unit(x_axis)
    y = _unit(y_hint - np.sum(y_hint * x, axis=-1, keepdims=True) * x)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _make_frame_yx(y_axis: np.ndarray, x_hint: np.ndarray) -> np.ndarray:
    y = _unit(y_axis)
    x = _unit(x_hint - np.sum(x_hint * y, axis=-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def _smooth_rotations(R: np.ndarray, fps: float, sigma_s: float) -> np.ndarray:
    if sigma_s <= 0.0 or len(R) < 5:
        return R
    q = Rotation.from_matrix(R).as_quat()
    for t in range(1, len(q)):
        if float(np.dot(q[t], q[t - 1])) < 0.0:
            q[t] = -q[t]
    qs = gaussian_filter1d(q, sigma=sigma_s * fps, axis=0, mode="nearest")
    return Rotation.from_quat(qs / np.maximum(np.linalg.norm(qs, axis=-1, keepdims=True), 1e-12)).as_matrix()


def _build_soma_rest_from_smplx22(
    joints: np.ndarray, sole_below_toe_m: float = 0.035
) -> tuple[np.ndarray, float, float]:
    L = np.array(
        [
            0.0 if j == 0 else float(np.median(np.linalg.norm(joints[:, j] - joints[:, SMPLX22_PARENTS[j]], axis=-1)))
            for j in range(22)
        ]
    )
    R_pel = _make_frame_xy(
        joints[:, _IDX["left_hip"]] - joints[:, _IDX["right_hip"]],
        joints[:, _IDX["spine1"]] - 0.5 * (joints[:, _IDX["left_hip"]] + joints[:, _IDX["right_hip"]]),
    )
    R_ch = _make_frame_yx(
        joints[:, _IDX["neck"]] - joints[:, _IDX["spine3"]],
        joints[:, _IDX["left_shoulder"]] - joints[:, _IDX["right_shoulder"]],
    )

    def med_local(frame, c, p):  # median offset of joint c from its parent p, in the frame's axes
        return np.median(np.einsum("tji,tj->ti", frame, joints[:, _IDX[c]] - joints[:, _IDX[p]]), axis=0)

    lh_off, rh_off, s1_off, lc_off, rc_off = (
        med_local(R_pel, "left_hip", "pelvis"),
        med_local(R_pel, "right_hip", "pelvis"),
        med_local(R_pel, "spine1", "pelvis"),
        med_local(R_ch, "left_collar", "spine3"),
        med_local(R_ch, "right_collar", "spine3"),
    )
    l_foot = 0.5 * (L[_IDX["left_foot"]] + L[_IDX["right_foot"]])
    foot_dy = float(
        np.clip(
            np.median(
                np.concatenate(
                    [
                        joints[:, _IDX["left_ankle"], 1] - joints[:, _IDX["left_foot"], 1],
                        joints[:, _IDX["right_ankle"], 1] - joints[:, _IDX["right_foot"], 1],
                    ]
                )
            ),
            0.01,
            0.85 * l_foot,
        )
    )
    foot_pitch, rest = (
        float(np.arctan2(foot_dy, float(np.sqrt(max(l_foot * l_foot - foot_dy * foot_dy, 1e-6))))),
        np.zeros((SOMA_NUM_JOINTS, 3), dtype=np.float64),
    )
    rest[_SOMA_IDX["Spine1"]] = [0.0, s1_off[1], s1_off[2]]
    rest[_SOMA_IDX["Spine2"]] = rest[_SOMA_IDX["Spine1"]] + [0.0, L[_IDX["spine2"]], 0.0]
    rest[_SOMA_IDX["Chest"]] = rest[_SOMA_IDX["Spine2"]] + [0.0, L[_IDX["spine3"]], 0.0]
    rest[_SOMA_IDX["Neck1"]] = rest[_SOMA_IDX["Chest"]] + [0.0, L[_IDX["neck"]], 0.0]
    rest[_SOMA_IDX["Neck2"]] = rest[_SOMA_IDX["Neck1"]] + [0.0, 0.5 * L[_IDX["head"]], 0.0]
    rest[_SOMA_IDX["Head"]] = rest[_SOMA_IDX["Neck1"]] + [0.0, L[_IDX["head"]], 0.0]
    for name, off in (
        ("HeadEnd", [0.0, 0.12, 0.0]),
        ("Jaw", [0.0, -0.02, 0.04]),
        ("LeftEye", [0.03, 0.04, 0.07]),
        ("RightEye", [-0.03, 0.04, 0.07]),
    ):
        rest[_SOMA_IDX[name]] = rest[_SOMA_IDX["Head"]] + off
    for side, pfx, sgn, off in (("left", "Left", 1.0, lc_off), ("right", "Right", -1.0, rc_off)):
        rest[_SOMA_IDX[f"{pfx}Shoulder"]] = rest[_SOMA_IDX["Chest"]] + off
        rest[_SOMA_IDX[f"{pfx}Arm"]] = rest[_SOMA_IDX[f"{pfx}Shoulder"]] + [sgn * L[_IDX[f"{side}_shoulder"]], 0.0, 0.0]
        rest[_SOMA_IDX[f"{pfx}ForeArm"]] = rest[_SOMA_IDX[f"{pfx}Arm"]] + [sgn * L[_IDX[f"{side}_elbow"]], 0.0, 0.0]
        rest[_SOMA_IDX[f"{pfx}Hand"]] = rest[_SOMA_IDX[f"{pfx}ForeArm"]] + [sgn * L[_IDX[f"{side}_wrist"]], 0.0, 0.0]
    for j, name in enumerate(SOMA_JOINT_NAMES):
        if (name.startswith("LeftHand") and name != "LeftHand") or (
            name.startswith("RightHand") and name != "RightHand"
        ):
            rest[j] = rest[_SOMA_IDX["LeftHand" if name.startswith("Left") else "RightHand"]]
    for side, pfx, off in (("left", "Left", lh_off), ("right", "Right", rh_off)):
        rest[_SOMA_IDX[f"{pfx}Leg"]] = off
        rest[_SOMA_IDX[f"{pfx}Shin"]] = rest[_SOMA_IDX[f"{pfx}Leg"]] + [0.0, -L[_IDX[f"{side}_knee"]], 0.0]
        rest[_SOMA_IDX[f"{pfx}Foot"]] = rest[_SOMA_IDX[f"{pfx}Shin"]] + [0.0, -L[_IDX[f"{side}_ankle"]], 0.0]
        rest[_SOMA_IDX[f"{pfx}ToeBase"]] = rest[_SOMA_IDX[f"{pfx}Foot"]] + [
            0.0,
            -foot_dy,
            float(np.sqrt(max(L[_IDX[f"{side}_foot"]] ** 2 - foot_dy**2, 1e-6))),
        ]
        rest[_SOMA_IDX[f"{pfx}ToeEnd"]] = rest[_SOMA_IDX[f"{pfx}ToeBase"]] + [0.0, 0.0, 0.05]
    return (
        rest,
        float(min(rest[_SOMA_IDX["LeftToeBase"], 1], rest[_SOMA_IDX["RightToeBase"], 1]) - sole_below_toe_m),
        foot_pitch,
    )


def reconstruct_smplx22_to_soma(
    joints: np.ndarray, fps: float = 30.0, config: CorrectorConfig | None = None
) -> dict[str, Any]:
    """Reconstruct T-pose-relative SOMA 77-joint poses from corrected ``joints[T, 22, 3]`` (Y-up, m)."""
    cfg, P = config or CorrectorConfig(), np.asarray(joints, dtype=np.float64)
    rest, rest_ground_y, foot_pitch = _build_soma_rest_from_smplx22(P, cfg.sole_below_toe_m)
    G = np.broadcast_to(np.eye(3, dtype=np.float64), (len(P), SOMA_NUM_JOINTS, 3, 3)).copy()
    G_pel = _make_frame_yx(
        P[:, _IDX["spine1"]] - 0.5 * (P[:, _IDX["left_hip"]] + P[:, _IDX["right_hip"]]),
        P[:, _IDX["left_hip"]] - P[:, _IDX["right_hip"]],
    )
    G[:, _SOMA_IDX["Hips"]] = _smooth_rotations(G_pel, fps, cfg.rot_smooth_sigma_s)
    G_chest = _make_frame_yx(
        P[:, _IDX["neck"]] - P[:, _IDX["spine3"]], P[:, _IDX["left_shoulder"]] - P[:, _IDX["right_shoulder"]]
    )
    G_s1, G_s2, G_neck = (
        _make_frame_yx(P[:, _IDX["spine2"]] - P[:, _IDX["spine1"]], 0.65 * G_pel[:, :, 0] + 0.35 * G_chest[:, :, 0]),
        _make_frame_yx(P[:, _IDX["spine3"]] - P[:, _IDX["spine2"]], 0.35 * G_pel[:, :, 0] + 0.65 * G_chest[:, :, 0]),
        _make_frame_yx(P[:, _IDX["head"]] - P[:, _IDX["neck"]], G_chest[:, :, 0]),
    )
    for name, mat in (
        ("Spine1", G_s1),
        ("Spine2", G_s2),
        ("Chest", G_chest),
        ("Neck1", G_neck),
        ("Neck2", G_neck),
        ("Head", G_neck),
    ):
        G[:, _SOMA_IDX[name]] = _smooth_rotations(mat, fps, cfg.rot_smooth_sigma_s)
    R_foot_unpitch = Rotation.from_euler("x", -foot_pitch).as_matrix()
    for side, pfx in (("left", "Left"), ("right", "Right")):
        hip, knee, ank, toe = (P[:, _IDX[f"{side}_{k}"]] for k in ("hip", "knee", "ankle", "foot"))
        thigh_down, shin_down = _unit(knee - hip), _unit(ank - knee)
        cross_k, hips_x = np.cross(thigh_down, shin_down), G[:, _SOMA_IDX["Hips"], :, 0]
        w_k = np.clip((np.linalg.norm(cross_k, axis=-1, keepdims=True) - 0.08) / 0.25, 0.0, 1.0)
        x_hint = w_k * _unit(cross_k) + (1.0 - w_k) * hips_x
        G_thigh = _make_frame_yx(
            -thigh_down, np.where(np.sum(x_hint * hips_x, axis=-1, keepdims=True) < 0.0, -x_hint, x_hint)
        )
        G_shin, foot_fwd = _make_frame_yx(-shin_down, G_thigh[:, :, 0]), _unit(toe - ank)
        foot_x_hint = np.cross(-shin_down, foot_fwd)
        fx_norm = np.linalg.norm(foot_x_hint, axis=-1, keepdims=True)
        foot_x = np.where(fx_norm > 0.15, foot_x_hint / np.maximum(fx_norm, 1e-9), G_shin[:, :, 0])
        foot_x = _unit(foot_x - np.sum(foot_x * foot_fwd, axis=-1, keepdims=True) * foot_fwd)
        G_foot_s = _smooth_rotations(
            np.einsum("tij,jk->tik", np.stack([foot_x, np.cross(foot_fwd, foot_x), foot_fwd], axis=-1), R_foot_unpitch),
            fps,
            cfg.rot_smooth_sigma_s,
        )
        G[:, _SOMA_IDX[f"{pfx}Leg"]], G[:, _SOMA_IDX[f"{pfx}Shin"]] = (
            _smooth_rotations(G_thigh, fps, cfg.rot_smooth_sigma_s),
            _smooth_rotations(G_shin, fps, cfg.rot_smooth_sigma_s),
        )
        for suffix in ("Foot", "ToeBase", "ToeEnd"):
            G[:, _SOMA_IDX[f"{pfx}{suffix}"]] = G_foot_s
    for side, pfx, sgn in (("left", "Left", 1.0), ("right", "Right", -1.0)):
        col, sh, el, wr = (P[:, _IDX[f"{side}_{k}"]] for k in ("collar", "shoulder", "elbow", "wrist"))
        ua, fa, chest_y = _unit(el - sh), _unit(wr - el), G[:, _SOMA_IDX["Chest"], :, 1]
        cross_e = np.cross(fa, ua) if sgn > 0 else np.cross(ua, fa)
        w_e = np.clip((np.linalg.norm(cross_e, axis=-1, keepdims=True) - 0.10) / 0.25, 0.0, 1.0)
        G_ua = _make_frame_xy(sgn * ua, w_e * _unit(cross_e) + (1.0 - w_e) * chest_y)
        G_fa_s = _smooth_rotations(_make_frame_xy(sgn * fa, G_ua[:, :, 1]), fps, cfg.rot_smooth_sigma_s)
        G[:, _SOMA_IDX[f"{pfx}Shoulder"]], G[:, _SOMA_IDX[f"{pfx}Arm"]] = (
            _smooth_rotations(_make_frame_xy(sgn * _unit(sh - col), chest_y), fps, cfg.rot_smooth_sigma_s),
            _smooth_rotations(G_ua, fps, cfg.rot_smooth_sigma_s),
        )
        G[:, _SOMA_IDX[f"{pfx}ForeArm"]] = G[:, _SOMA_IDX[f"{pfx}Hand"]] = G_fa_s
    skip = set(_SMPLX22_TO_SOMA.values()) | {
        "Neck2",
        "HeadEnd",
        "Jaw",
        "LeftEye",
        "RightEye",
        "LeftToeEnd",
        "RightToeEnd",
    }
    for j in range(SOMA_NUM_JOINTS):
        if (p := SOMA_PARENTS[j]) >= 0 and SOMA_JOINT_NAMES[j] not in skip:
            G[:, j] = G[:, p]
    poses = np.stack(
        [
            Rotation.from_matrix(G[:, j] if (p := SOMA_PARENTS[j]) < 0 else np.einsum("tji,tjk->tik", G[:, p], G[:, j]))
            .as_rotvec()
            .astype(np.float32)
            for j in range(SOMA_NUM_JOINTS)
        ],
        axis=1,
    )
    return {
        "poses": poses,
        "transl": P[:, 0].astype(np.float32),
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
