"""Streaming humanoid teleop: arm geometry, sparse calibration and smoothness on a real LAFAN1 walk.

Guards the fixes for the shoulder anchor of leg-only / elbow-terminated scaling configs, the sparse-frame calibration
scale, the knee flexion sign, and the joint jerk / sign-flip chatter of the streaming solver."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.tasks.teleop import (
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    LocomotionTeleopConfig,
    LocomotionTeleopRetargeter,
    Pose,
)

_WALK = "lafan1_soma/walk1_subject1.npz"
_CHATTER_ACC = 20.0  # rad/s^2: a velocity sign flip at least this sharp counts as one flip
_RUN_MIN = 3  # consecutive flips of one joint that count as one chatter run


def _has_urdf(robot: str) -> bool:
    cfg = LocomotionTeleopConfig.from_robot(robot, mode="full", human_model="soma")
    return cfg.robot_config.urdf_path.is_file()


def _needs(*robots: str) -> pytest.MarkDecorator:
    missing = [r for r in robots if not _has_urdf(r)]
    return pytest.mark.skipif(bool(missing), reason=f"robot assets not fetched: {missing}")


def _walk_path():
    try:
        return paths.resolve_data_path(_WALK)
    except Exception:  # noqa: BLE001 - any resolution failure means the dataset is not prepared
        return None


needs_walk = pytest.mark.skipif(
    _walk_path() is None or not _walk_path().is_file(), reason=f"LAFAN1 SOMA clip {_WALK} not prepared"
)


@pytest.fixture(scope="module")
def walk() -> HumanMotion:
    from extreme_motion_retargeting.human.soma import load_motion_npz

    return load_motion_npz(_walk_path())


def _frames(motion: HumanMotion, mode: str) -> list:
    if mode == "full":
        return [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "four_point":
        return [FourPointFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    return [FivePointFrame.from_motion(motion, t, include_root_pos=False) for t in range(motion.num_frames)]


def _shift_right_hand(frame, delta: np.ndarray):
    if isinstance(frame, FullBodyFrame):
        joints = dict(frame.joints)
        hand = joints["RightHand"]
        joints["RightHand"] = Pose(hand.pos + delta, hand.quat_wxyz)
        return FullBodyFrame(joints, timestamp=frame.timestamp)
    hand = frame.right_hand
    return dataclasses.replace(frame, right_hand=Pose(hand.pos + delta, hand.quat_wxyz))


def _chatter_runs_per_min(q: np.ndarray, fps: float) -> float:
    """Runs of >= 3 consecutive sharp velocity sign flips of one joint, per minute, summed over the joints."""
    dq = np.diff(q, axis=0) * fps
    ddq = np.diff(dq, axis=0) * fps
    flip = (np.sign(dq[1:]) * np.sign(dq[:-1]) < 0) & (np.abs(ddq) > _CHATTER_ACC)
    runs = 0
    for k in range(q.shape[1]):
        edges = np.diff(np.r_[0, flip[:, k].astype(np.int8), 0])
        runs += int(np.sum(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1) >= _RUN_MIN))
    return runs / (len(q) / fps / 60.0)


# ---------------------------------------------------------------------------------------------------------------------
# geometry and calibration (no streaming, fast)


@pytest.mark.parametrize("robot", ["booster_t1", "engineai_pm01", "engineai_t800", "booster_k1", "fourier_n1"])
def test_shoulder_anchor_is_the_real_shoulder_with_a_realistic_reach(robot: str) -> None:
    if not _has_urdf(robot):
        pytest.skip(f"{robot} assets not fetched")
    rt = LocomotionTeleopRetargeter(robot, config=LocomotionTeleopConfig.from_robot(robot, mode="five_point"))
    hip_to_ankle = rt._hip_center_z_zero - rt._robot_ankle_z
    # the shoulders sit well above the hip center (a knee anchor put them 0.2-0.4 m below it)
    assert rt._shoulder_z_above_hc > 0.25 * hip_to_ankle, f"shoulder {rt._shoulder_z_above_hc:.3f} m above hips"
    for side in (0, 1):
        pts = rt._arm_points_zero(side)
        assert pts[0][2] - rt._hip_center_z_zero > 0.25 * hip_to_ankle
        assert (pts[0][1] > 0.0) == (side == 0), "left shoulder on the left (+y), right on the right"
    # the arm reach is an arm's, not a leg's: between 0.4 and 1.1 of the hip-to-ankle height on every robot
    for reach in (rt._arm_max_reach_l, rt._arm_max_reach_r):
        assert 0.4 * hip_to_ankle < reach < 1.1 * hip_to_ankle, f"arm reach {reach:.3f} m, legs {hip_to_ankle:.3f} m"


@needs_walk
@pytest.mark.parametrize("robot", ["booster_t1", "engineai_pm01", "engineai_t800", "booster_k1", "fourier_n1"])
@pytest.mark.parametrize("mode", ["five_point", "four_point"])
def test_sparse_calibration_matches_full_body_scale(robot: str, mode: str, walk: HumanMotion) -> None:
    if not _has_urdf(robot):
        pytest.skip(f"{robot} assets not fetched")
    cfg = LocomotionTeleopConfig.from_robot(robot, mode=mode, human_model=walk.human_model)
    rt = LocomotionTeleopRetargeter(robot, config=cfg)
    full = rt.calibrate_from_motion(walk)
    sparse = rt.calibrate_from_frame(_frames(walk.slice(0, 1), mode)[0], floor_z=float(walk.floor_z))
    for name in ("leg_scale", "upper_scale"):
        ratio = getattr(sparse, name) / getattr(full, name)
        assert abs(ratio - 1.0) < 0.12, f"{name}: sparse / full = {ratio:.3f}"


@_needs("roboparty_rp1")
@pytest.mark.parametrize("mode", ["five_point", "four_point"])
def test_knees_flexing_negative_get_the_sparse_bend_margin_on_their_own_side(mode: str) -> None:
    cfg = LocomotionTeleopConfig.from_robot("roboparty_rp1", mode=mode)
    rt = LocomotionTeleopRetargeter("roboparty_rp1", config=cfg)
    q_min, q_max = rt.joint_limits
    names = list(rt._model.joint_names)
    left, right = names.index("left_knee_joint"), names.index("right_knee_joint")
    # RP1's left knee flexes negative, its right knee positive: both stay >= 0.05 rad away from straight
    assert q_max[left] <= -0.05 and q_min[left] < -1.0
    assert q_min[right] >= 0.05 and q_max[right] > 1.0


@_needs("unitree_g1", "unitree_h2")
def test_hip_gimbal_margin_keeps_the_hip_roll_off_its_twisted_branch() -> None:
    """``hip_gimbal_margin_deg`` (10): the hip roll stops 10 deg short of the roll where the hip pitch and yaw axes
    line up, past which a side kick lands on the twisted branch (+-90 deg on G1; on H2, whose hip yaw axis is
    tilted, -60 deg on the right leg and +60 on the left); None keeps the full joint range."""
    for robot, (left_hi, right_lo) in (("unitree_g1", (80.0, -80.0)), ("unitree_h2", (50.0, -50.0))):
        cfg = LocomotionTeleopConfig.from_robot(robot, mode="full")
        assert cfg.hip_gimbal_margin_deg == 10.0
        rt = LocomotionTeleopRetargeter(robot, config=cfg)
        names = list(rt._model.joint_names)
        left, right = names.index("left_hip_roll_joint"), names.index("right_hip_roll_joint")
        q_min, q_max = rt.joint_limits
        # H2's URDF tilts the hip by 0.5236 rad (30.00007 deg), so its limits land 7e-5 deg short of +-50
        np.testing.assert_allclose(np.degrees([q_max[left], q_min[right]]), [left_hi, right_lo], atol=1e-3)
        full_min, full_max = LocomotionTeleopRetargeter(
            robot, config=cfg.replace(hip_gimbal_margin_deg=None)
        ).joint_limits
        assert full_max[left] > q_max[left] and full_min[right] < q_min[right]
        assert np.array_equal(np.delete(full_min, right), np.delete(q_min, right))
        assert np.array_equal(np.delete(full_max, left), np.delete(q_max, left))


def test_trunk_root_booster_robots_use_six_substeps() -> None:
    for robot in ("booster_t1", "booster_k1"):
        assert LocomotionTeleopConfig.from_robot(robot, mode="full").substeps == 6


# ---------------------------------------------------------------------------------------------------------------------
# streaming on the LAFAN1 walk: safety, causality, determinism, one compilation, bounded jerk and chatter

_STREAM_CASES = [
    # robot, mode, max joint jerk RMS (rad/s^3), max chatter runs per minute. Measured on the first 240 frames
    # (jerk / runs) before the smoothing fixes: G1 2394 / 315, RP1 3042 / 592, T1 2307 / 210, Oli 751 / 30,
    # N1 1474 / 218; after: 681 / 0, 813 / 30, 1081 / 22, 580 / 8, 714 / 8.
    ("unitree_g1", "four_point", 1000.0, 30.0),
    ("roboparty_rp1", "four_point", 1200.0, 60.0),
    ("booster_t1", "five_point", 1500.0, 60.0),
    ("limx_oli", "full", 700.0, 20.0),
    ("fourier_n1", "five_point", 1000.0, 45.0),
]


@needs_walk
@pytest.mark.parametrize(("robot", "mode", "max_jerk", "max_runs"), _STREAM_CASES)
def test_streaming_walk_is_safe_causal_deterministic_and_smooth(
    robot: str, mode: str, max_jerk: float, max_runs: float, walk: HumanMotion
) -> None:
    if not _has_urdf(robot):
        pytest.skip(f"{robot} assets not fetched")
    motion = walk.slice(0, 240)
    fps = float(motion.fps)
    dt = 1.0 / fps
    frames = _frames(motion, mode)
    cfg = LocomotionTeleopConfig.from_robot(robot, mode=mode, human_model=motion.human_model).replace(fps=fps)
    rt = LocomotionTeleopRetargeter(robot, config=cfg)
    if mode == "full":
        rt.calibrate_from_motion(motion)
    else:
        rt.calibrate_from_frame(frames[0], floor_z=float(motion.floor_z))

    rt.reset()
    steps = [rt.step(f, dt=dt) for f in frames]
    q = np.stack([s.q for s in steps])
    assert np.all(np.isfinite(q))
    q_min, q_max = rt.joint_limits
    assert np.all(q[:, 7:] >= q_min - 1e-6) and np.all(q[:, 7:] <= q_max + 1e-6)

    # strict causality: a right-hand shift from the split frame on leaves the earlier frames bit-identical
    split = 120
    shifted = frames[:split] + [_shift_right_hand(f, np.array([0.25, -0.20, 0.15])) for f in frames[split:]]
    rt.reset()
    q_shift = np.stack([rt.step(f, dt=dt).q for f in shifted])
    np.testing.assert_array_equal(q[:split], q_shift[:split])
    assert not np.array_equal(q[split:], q_shift[split:])
    rt.reset()
    np.testing.assert_array_equal(q, np.stack([rt.step(f, dt=dt).q for f in frames]))
    assert rt.compiled_cache_size == 1

    jerk_rms = float(np.sqrt(np.mean((np.diff(q[:, 7:], n=3, axis=0) * fps**3) ** 2)))
    runs = _chatter_runs_per_min(q[:, 7:], fps)
    assert jerk_rms < max_jerk, f"joint jerk RMS {jerk_rms:.0f} rad/s^3"
    assert runs <= max_runs, f"{runs:.0f} chatter runs per minute"
    hand_err = np.mean([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps[5:]])
    assert hand_err < 0.03, f"mean hand error {1e3 * hand_err:.1f} mm"


# ---------------------------------------------------------------------------------------------------------------------
# foot orientation filter: a human foot turns flat within a frame or two at touch-down and lift-off


def _foot_rot_jerk_deg(steps) -> np.ndarray:
    """Per frame and foot: |second difference of the frame-to-frame rotation vector| (deg / frame^3)."""
    from scipy.spatial.transform import Rotation

    out = []
    for role in ("left_foot", "right_foot"):
        q = np.stack([s.ee_poses[role].quat_wxyz for s in steps])
        r = Rotation.from_quat(q[:, [1, 2, 3, 0]])
        w = (r[:-1].inv() * r[1:]).as_rotvec()
        out.append(np.degrees(np.linalg.norm(np.diff(w, 2, axis=0), axis=-1)))
    return np.stack(out, axis=1)


def test_foot_orientation_filter_config_validation() -> None:
    cfg = LocomotionTeleopConfig.from_robot("unitree_g1", mode="five_point", human_model="soma")
    assert cfg.input_foot_rot_min_cutoff_hz == 4.0 and cfg.input_foot_rot_beta == 0.0  # default on, 4 Hz
    # RoboParty RP1 keeps it off (LOCOMOTION_FOOT_ROT_CUTOFF_HZ); every robot can still switch it off or retune it
    rp1 = LocomotionTeleopConfig.from_robot("roboparty_rp1", mode="five_point", human_model="soma")
    assert rp1.input_foot_rot_min_cutoff_hz is None
    off = LocomotionTeleopConfig.from_robot(
        "unitree_g1", mode="five_point", human_model="soma", input_foot_rot_min_cutoff_hz=None
    )
    assert off.input_foot_rot_min_cutoff_hz is None
    assert cfg.replace(input_foot_rot_min_cutoff_hz=None).input_foot_rot_min_cutoff_hz is None
    assert cfg.replace(input_foot_rot_min_cutoff_hz=2.0).input_foot_rot_min_cutoff_hz == 2.0
    for bad in (
        {"input_foot_rot_min_cutoff_hz": 0.0},
        {"input_foot_rot_beta": -1.0},
        {"root_z_weight_scale": 0.0},
        {"hip_gimbal_margin_deg": -1.0},
        {"hip_gimbal_margin_deg": 90.0},
    ):
        with pytest.raises(ValueError):
            cfg.replace(**bad)


@needs_walk
@_needs("unitree_g1")
@pytest.mark.parametrize("mode", ["full", "five_point"])
def test_foot_orientation_filter_removes_touchdown_jerks(mode: str, walk: HumanMotion) -> None:
    motion = walk.slice(0, 240)
    fps = float(motion.fps)
    frames = _frames(motion, mode)
    peaks = {}
    for cutoff in (None, 2.0):
        cfg = LocomotionTeleopConfig.from_robot("unitree_g1", mode=mode, human_model=motion.human_model).replace(
            fps=fps, input_foot_rot_min_cutoff_hz=cutoff
        )
        rt = LocomotionTeleopRetargeter("unitree_g1", config=cfg)
        assert ("fr_qf" in rt._layout.idx) == (cutoff is not None)  # switched off: the shared input filter only
        if mode == "full":
            rt.calibrate_from_motion(motion)
        else:
            rt.calibrate_from_frame(frames[0], floor_z=float(motion.floor_z))
        steps = [rt.step(f, dt=1.0 / fps) for f in frames]
        jerk = _foot_rot_jerk_deg(steps)[30:]
        peaks[cutoff] = (float(np.percentile(jerk, 99)), int(np.sum(jerk.max(axis=1) >= 10.0)))
        if cutoff is not None:
            foot_err = np.mean([[s.ee_pos_error_m["left_foot"], s.ee_pos_error_m["right_foot"]] for s in steps[5:]])
            assert foot_err < 0.02, f"mean foot error {1e3 * foot_err:.1f} mm"
    # unfiltered: about a dozen touch-downs above 10 deg / frame^3; filtered: a quarter of them at most, p99 halved
    assert peaks[None][1] >= 8, peaks
    assert peaks[2.0][1] <= peaks[None][1] // 4, peaks
    assert peaks[2.0][0] < 0.5 * peaks[None][0], peaks
