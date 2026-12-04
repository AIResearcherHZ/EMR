"""Tests for the input-level monocular motion corrector and SMPLX22 -> SOMA reconstruction."""

from __future__ import annotations

import numpy as np

from extreme_motion_retargeting.human.corrector import (
    SMPLX22_NAMES,
    SMPLX22_PARENTS,
    CorrectorConfig,
    correct_smplx22_joints,
    reconstruct_smplx22_to_soma,
)
from extreme_motion_retargeting.human.soma import load_soma_npz


def _synthetic_smplx22(T: int = 90, fps: float = 30.0) -> np.ndarray:
    """Clean standing human with a gentle arm swing (Y-up, metres)."""
    base = np.array([
        [0.0, 0.95, 0.0],       # pelvis
        [0.10, 0.88, 0.0],      # left_hip
        [-0.10, 0.88, 0.0],     # right_hip
        [0.0, 1.06, -0.02],     # spine1
        [0.10, 0.50, 0.02],     # left_knee
        [-0.10, 0.50, 0.02],    # right_knee
        [0.0, 1.19, -0.02],     # spine2
        [0.10, 0.10, 0.0],      # left_ankle
        [-0.10, 0.10, 0.0],     # right_ankle
        [0.0, 1.25, -0.02],     # spine3
        [0.10, 0.04, 0.12],     # left_foot
        [-0.10, 0.04, 0.12],    # right_foot
        [0.0, 1.42, -0.02],     # neck
        [0.08, 1.38, -0.02],    # left_collar
        [-0.08, 1.38, -0.02],   # right_collar
        [0.0, 1.56, -0.01],     # head
        [0.19, 1.38, -0.02],    # left_shoulder
        [-0.19, 1.38, -0.02],   # right_shoulder
        [0.44, 1.38, -0.02],    # left_elbow
        [-0.44, 1.38, -0.02],   # right_elbow
        [0.67, 1.38, 0.05],     # left_wrist
        [-0.67, 1.38, 0.05],    # right_wrist
    ], dtype=np.float64)
    t = np.arange(T) / fps
    joints = np.broadcast_to(base, (T, 22, 3)).copy()
    # Gentle horizontal sway + right-arm swing preserving forearm length
    joints[:, :, 0] += 0.05 * np.sin(2.0 * np.pi * 0.5 * t)[:, None]
    theta = 0.6 * np.sin(2.0 * np.pi * 1.0 * t)
    r_fa = np.linalg.norm(base[21] - base[19])
    joints[:, 21, 0] = joints[:, 19, 0] - r_fa * np.cos(theta)
    joints[:, 21, 2] = joints[:, 19, 2] + r_fa * np.sin(theta)
    return joints


def test_corrector_repairs_spikes_missing_frames_and_ground_drift():
    clean = _synthetic_smplx22(T=90, fps=30.0)
    rng = np.random.default_rng(0)
    noisy = clean + rng.normal(0.0, 0.008, size=clean.shape)
    # Inject slow 20 cm vertical drift, a single-frame spike, and 3 missing-detection frames
    t = np.linspace(0.0, 1.0, 90)
    noisy[:, :, 1] += 0.20 * np.sin(np.pi * t)[:, None]
    noisy[40, 21] += np.array([0.0, 0.25, 0.0])
    detected = np.ones(90, dtype=bool)
    detected[20:23] = False
    noisy[20:23] += 0.15

    corrected, diag = correct_smplx22_joints(noisy, fps=30.0, person_detected=detected, config=CorrectorConfig())
    assert diag["missing_frames"] == 3
    assert diag["joint_spikes"] >= 1
    assert diag["post_foot_y_drift_m"] < 0.04 < diag["raw_foot_y_drift_m"]
    assert diag["post_wrist_p95_acc_mps2"] < 0.5 * diag["raw_wrist_p95_acc_mps2"]
    # Bone lengths stay tight after correction
    for j in range(1, len(SMPLX22_NAMES)):
        p = SMPLX22_PARENTS[j]
        lengths = np.linalg.norm(corrected[:, j] - corrected[:, p], axis=-1)
        assert float(lengths.std()) < 1e-3


def test_corrector_preserves_fast_smooth_tennis_swing_arc():
    """Fast circular arm swings (>120 m/s^2 centripetal accel) must not be clipped as spikes."""
    clean = _synthetic_smplx22(T=75, fps=30.0)
    t = np.arange(75) / 30.0
    # Smooth fast forehand-like circular sweep of right elbow + wrist around shoulder (peak >140 m/s^2)
    sh = clean[:, 17]
    r_ua = np.linalg.norm(clean[0, 19] - clean[0, 17])
    r_fa = np.linalg.norm(clean[0, 21] - clean[0, 19])
    # Smooth sigmoid angle sweep of 2.6 rad in ~0.25 s
    phi = -1.3 + 2.6 / (1.0 + np.exp(-20.0 * (t - 1.25)))
    clean[:, 19] = sh + np.stack([-r_ua * np.cos(phi), np.zeros_like(phi), r_ua * np.sin(phi)], axis=-1)
    clean[:, 21] = clean[:, 19] + np.stack([-r_fa * np.cos(phi), np.zeros_like(phi), r_fa * np.sin(phi)], axis=-1)
    corrected, diag = correct_smplx22_joints(clean, fps=30.0)
    assert diag["joint_spikes"] == 0
    wrist_err = np.linalg.norm((corrected[:, 21] - corrected[:, 0]) - (clean[:, 21] - clean[:, 0]), axis=-1)
    assert float(wrist_err.max()) < 0.05


def test_reconstruct_smplx22_to_soma_roundtrips_through_loader(tmp_path):
    clean = _synthetic_smplx22(T=60, fps=30.0)
    corrected, _ = correct_smplx22_joints(clean, fps=30.0)
    data = reconstruct_smplx22_to_soma(corrected, fps=30.0)
    out = tmp_path / "sample.npz"
    np.savez(out, **data)
    motion = load_soma_npz(out)
    assert motion.human_model == "soma" and motion.num_frames == 60 and motion.fps == 30.0
    assert 0.05 < motion.rest_height("LeftFoot") < 0.15
    assert np.isfinite(motion.positions).all() and np.isfinite(motion.rotations).all()
