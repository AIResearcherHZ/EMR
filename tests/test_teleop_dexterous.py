"""Behavioral tests for streaming dexterous hand teleoperation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.human.regions import TIP_KEYPOINTS
from extreme_motion_retargeting.human.synthetic import SyntheticHand, build_hand, make_episode
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.robots.config import RobotConfig
from extreme_motion_retargeting.tasks.dexterous.bimanual import LEFT_NEGATED_JOINTS
from extreme_motion_retargeting.tasks.teleop import (
    HAND_KEYPOINT_KALMAN,
    HYBRID_DEXTEROUS_INPUT_FILTER,
    ROBUST_DEXTEROUS_INPUT_FILTER,
    SHIPPED_DEXTEROUS_ROBOTS,
    CalibrationData,
    DexterousStepResult,
    DexterousTeleopRetargeter,
    HandSide,
    HandTeleopFrame,
    load_dexterous_teleop_config,
)


# Pinches a robot cannot close: (robot, finger) -> the closest its thumb pad gets to that finger's pad
# over the joint ranges, meters. The Linker Hand O6's thumb (a rotation and one flexion) reaches the
# index pad but passes 9.4 mm from the middle one (400k random poses).
PINCH_REACH_FLOOR_M = {("linker_hand_o6", 2): 0.0094}


def _require_hand_asset(robot: str) -> None:
    urdf = RobotConfig.load(robot).urdf_path
    if not urdf.is_file():
        pytest.skip(f"{robot} URDF not installed: {urdf} (run scripts/setup/fetch_assets.py / derive script)")


@pytest.fixture(scope="module")
def synthetic_hand() -> SyntheticHand:
    return build_hand()


def _solve_human_pinch_angles(hand: SyntheticHand, finger_idx: int, gap_m: float = 0.002) -> np.ndarray:
    tip_idx = 4 + 4 * finger_idx

    def objective(x: np.ndarray) -> float:
        theta = np.zeros((5, 4), dtype=np.float64)
        theta[0] = x[:4]
        theta[finger_idx] = x[4:8]
        _, kp = hand.pose(theta)
        diff = kp[tip_idx] - kp[4]
        target = np.array([0.0, 0.0, gap_m], dtype=np.float64)
        return float(1e5 * np.sum((diff - target) ** 2) + 0.05 * np.sum(x**2))

    x0 = np.radians([24.0, 5.0, 12.0, 8.0, 38.0, 6.0, 45.0, 28.0])
    bounds = [
        (-0.7, 0.9),
        (-0.4, 0.9),
        (-0.2, 1.2),
        (-0.2, 1.2),
        (0.0, 1.4),
        (-0.35, 0.35),
        (0.0, 1.6),
        (0.0, 1.4),
    ]
    res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds)
    theta = np.zeros((5, 4), dtype=np.float64)
    theta[0] = res.x[:4]
    theta[finger_idx] = res.x[4:8]
    return theta


def _pinch_stream_keypoints(
    hand: SyntheticHand,
    *,
    finger_idx: int = 1,
    num_frames: int = 28,
    hold_frames: int = 6,
    side: HandSide = "right",
    wrist_offset: np.ndarray | None = None,
) -> list[HandTeleopFrame]:
    open_theta = np.zeros((5, 4), dtype=np.float64)
    open_theta[0] = np.radians([-20.0, -10.0, 0.0, 0.0])
    closed_theta = _solve_human_pinch_angles(hand, finger_idx=finger_idx, gap_m=0.002)

    _, kp_open = hand.pose(open_theta)
    assert float(np.linalg.norm(kp_open[4 + 4 * finger_idx] - kp_open[4])) > 0.070

    ramp = max(num_frames - hold_frames, 2)
    u = np.concatenate([np.linspace(0.0, 1.0, ramp), np.ones(hold_frames)])
    s = u * u * (3.0 - 2.0 * u)
    offset = (
        np.array([0.18, -0.05, 0.25], dtype=np.float64)
        if wrist_offset is None
        else np.asarray(wrist_offset, dtype=np.float64)
    )

    frames: list[HandTeleopFrame] = []
    for t in range(num_frames):
        th = (1.0 - s[t]) * open_theta + s[t] * closed_theta
        yaw = 0.12 * np.sin(2.0 * np.pi * t / max(num_frames, 1))
        rot = Rotation.from_euler("zyx", [yaw, -0.08, 0.05]).as_matrix()
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = rot
        tf[:3, 3] = offset + np.array([0.01 * np.sin(0.2 * t), 0.0, 0.008 * np.cos(0.15 * t)])
        _, kp = hand.pose(th, tf)
        if side == "left":
            kp = kp @ MIRROR_X
        frames.append(HandTeleopFrame(side=side, keypoints=kp, timestamp=t / 60.0))
    return frames


def _joint_bounds_for_side(robot_hand: RobotHand, robot_name: str, side: HandSide) -> tuple[np.ndarray, np.ndarray]:
    lo = robot_hand.q_lower.detach().cpu().numpy().copy()
    hi = robot_hand.q_upper.detach().cpu().numpy().copy()
    if side == "left":
        signs = np.ones_like(lo)
        for jname in LEFT_NEGATED_JOINTS.get(robot_name, ()):
            signs[robot_hand.joint_index[jname]] = -1.0
        lo, hi = np.minimum(signs * lo, signs * hi), np.maximum(signs * lo, signs * hi)
    return lo, hi


def test_strict_causality_single_and_bimanual(synthetic_hand: SyntheticHand) -> None:
    _require_hand_asset("sharpa_wave")
    n_frames = 25
    split = 10
    rng = np.random.default_rng(123)

    stream_a = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=n_frames, hold_frames=4)
    stream_b = list(stream_a)
    for t in range(split, n_frames):
        kp_mut = stream_a[t].keypoints + rng.normal(loc=0.35, scale=0.12, size=(21, 3))
        stream_b[t] = HandTeleopFrame(side="right", keypoints=kp_mut, timestamp=t / 60.0)

    retargeter = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=3, first_frame_iters=8)
    retargeter.warmup()
    out_a = retargeter.retarget_stream(stream_a, dt=1.0 / 60.0)
    retargeter.reset()
    out_b = retargeter.retarget_stream(stream_b, dt=1.0 / 60.0)

    for t in range(split):
        np.testing.assert_array_equal(out_a[t].q, out_b[t].q)
        np.testing.assert_array_equal(out_a[t].joint_pos, out_b[t].joint_pos)
        np.testing.assert_array_equal(out_a[t].fingertip_pos, out_b[t].fingertip_pos)
        assert out_a[t].tip_pos_error_m == out_b[t].tip_pos_error_m
        assert out_a[t].pinch_error_m == out_b[t].pinch_error_m

    left_a = _pinch_stream_keypoints(
        synthetic_hand,
        finger_idx=2,
        num_frames=n_frames,
        hold_frames=4,
        side="left",
        wrist_offset=np.array([0.14, 0.04, 0.25]),
    )
    left_b = list(left_a)
    for t in range(split, n_frames):
        kp_l_mut = left_a[t].keypoints + rng.normal(loc=-0.4, scale=0.15, size=(21, 3))
        left_b[t] = HandTeleopFrame(side="left", keypoints=kp_l_mut, timestamp=t / 60.0)

    pairs_a = [{"right": stream_a[t], "left": left_a[t]} for t in range(n_frames)]
    pairs_b = [{"right": stream_b[t], "left": left_b[t]} for t in range(n_frames)]

    bi_retargeter = DexterousTeleopRetargeter("sharpa_wave", bimanual=True, sqp_iters=3, first_frame_iters=8)
    bi_retargeter.warmup()
    bi_a = bi_retargeter.retarget_stream(pairs_a, dt=1.0 / 60.0)
    bi_retargeter.reset()
    bi_b = bi_retargeter.retarget_stream(pairs_b, dt=1.0 / 60.0)

    for t in range(split):
        np.testing.assert_array_equal(bi_a[t].q, bi_b[t].q)
        assert bi_a[t].left_q is not None and bi_b[t].left_q is not None
        np.testing.assert_array_equal(bi_a[t].left_q, bi_b[t].left_q)
        assert bi_a[t].left_fingertip_pos is not None and bi_b[t].left_fingertip_pos is not None
        np.testing.assert_array_equal(bi_a[t].left_fingertip_pos, bi_b[t].left_fingertip_pos)
        assert bi_a[t].hand_gap_mm == bi_b[t].hand_gap_mm


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
@pytest.mark.parametrize("finger_idx", [1, 2])
def test_pinch_precision_and_ablation_both_robots(
    synthetic_hand: SyntheticHand,
    robot: str,
    finger_idx: int,
) -> None:
    _require_hand_asset(robot)
    frames = _pinch_stream_keypoints(synthetic_hand, finger_idx=finger_idx, num_frames=30, hold_frames=8)
    robot_hand = RobotHand.from_config(robot, dtype=torch.float64)
    lo, hi = _joint_bounds_for_side(robot_hand, robot, "right")

    full_retargeter = DexterousTeleopRetargeter(robot, sqp_iters=4, first_frame_iters=12)
    cal = full_retargeter.calibrate(frames[0])
    assert isinstance(cal, CalibrationData) and 0.65 <= cal.hand_scale <= 1.45
    full_results = full_retargeter.retarget_stream(frames, dt=1.0 / 60.0)

    open_loop = DexterousTeleopRetargeter(
        robot,
        pinch_weight=0.0,
        tip_pos_weight=0.0,
        sqp_iters=1,
        first_frame_iters=1,
    )
    open_loop.calibrate(frames[0])
    init_results = open_loop.retarget_stream(frames, dt=1.0 / 60.0)

    final_full = full_results[-1]
    final_init = init_results[-1]
    assert np.all(np.isfinite(final_full.q))
    assert np.all(final_full.joint_pos >= lo - 1e-6) and np.all(final_full.joint_pos <= hi + 1e-6)
    assert final_full.pinch_error_m < 0.003 + PINCH_REACH_FLOOR_M.get((robot, finger_idx), 0.0)
    assert final_full.pinch_error_m * 3.0 <= final_init.pinch_error_m

    ep = make_episode("tripod_sphere", seed=0)
    mano_retargeter = DexterousTeleopRetargeter(robot, input_mode="mano", sqp_iters=4, first_frame_iters=12)
    mano_frames = [
        HandTeleopFrame(
            side="right",
            keypoints=ep.hand.keypoints[t],
            vertices=ep.hand.vertices[t],
            vertex_normals=ep.hand.vertex_normals[t],
            timestamp=t / 60.0,
        )
        for t in range(20, 42)
    ]
    mano_out = mano_retargeter.retarget_stream(mano_frames, dt=1.0 / 60.0)
    assert mano_out[-1].pinch_error_m < 0.003


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_left_hand_mirror_symmetry_and_bimanual_clearance(
    synthetic_hand: SyntheticHand,
    robot: str,
) -> None:
    _require_hand_asset(robot)
    right_frames = _pinch_stream_keypoints(
        synthetic_hand,
        finger_idx=1,
        num_frames=20,
        hold_frames=5,
        side="right",
        wrist_offset=np.array([0.22, -0.04, 0.25]),
    )
    left_frames = [
        HandTeleopFrame(side="left", keypoints=f.keypoints @ MIRROR_X, timestamp=f.timestamp) for f in right_frames
    ]

    r_ret = DexterousTeleopRetargeter(robot, side="right", sqp_iters=3, first_frame_iters=10)
    l_ret = DexterousTeleopRetargeter(robot, side="left", sqp_iters=3, first_frame_iters=10)
    r_out = r_ret.retarget_stream(right_frames, dt=1.0 / 60.0)
    l_out = l_ret.retarget_stream(left_frames, dt=1.0 / 60.0)

    robot_hand = RobotHand.from_config(robot, dtype=torch.float64)
    lo_l, hi_l = _joint_bounds_for_side(robot_hand, robot, "left")

    for rr, rl in zip(r_out, l_out, strict=True):
        assert rl.side == "left"
        assert np.all(rl.joint_pos >= lo_l - 1e-6) and np.all(rl.joint_pos <= hi_l + 1e-6)
        np.testing.assert_allclose(rl.fingertip_pos @ MIRROR_X, rr.fingertip_pos, atol=1e-6)
        np.testing.assert_allclose(rl.wrist_pose.pos @ MIRROR_X, rr.wrist_pose.pos, atol=1e-6)
        assert rl.pinch_error_m == pytest.approx(rr.pinch_error_m, abs=1e-6)

    n_collide = 22
    xs = np.linspace(0.16, 0.015, n_collide)
    bi_frames: list[dict[HandSide, HandTeleopFrame]] = []
    _, kp_rest = synthetic_hand.pose(np.zeros((5, 4), dtype=np.float64))
    rot_r = Rotation.from_euler("zyx", [np.pi * 0.5, 0.0, 0.0]).as_matrix()
    for t in range(n_collide):
        kp_r = kp_rest @ rot_r.T + np.array([xs[t], 0.0, 0.25])
        kp_l = kp_r @ MIRROR_X
        bi_frames.append(
            {
                "right": HandTeleopFrame(side="right", keypoints=kp_r, timestamp=t / 60.0),
                "left": HandTeleopFrame(side="left", keypoints=kp_l, timestamp=t / 60.0),
            }
        )

    bi_ret = DexterousTeleopRetargeter(robot, bimanual=True, sqp_iters=4, first_frame_iters=10)
    bi_out = bi_ret.retarget_stream(bi_frames, dt=1.0 / 60.0)
    for step_res in bi_out:
        assert step_res.hand_gap_mm is not None
        assert step_res.left_q is not None and step_res.left_fingertip_pos is not None
        assert step_res.hand_gap_mm > -1.0


def test_zero_recompilation_and_palm_clearance_across_modes(
    synthetic_hand: SyntheticHand,
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Object-mesh-free streaming keeps a single compiled JAX kernel across right/left/MANO/bimanual frames
    and maintains palm-finger clearance throughout a power grasp."""
    _require_hand_asset("sharpa_wave")
    ep = make_episode("power_cylinder", seed=0)
    ret = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=3, first_frame_iters=10)
    ret.warmup()
    assert ret._step_jit._cache_size() == 1

    robot_hand = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    for local_i, frame_i in enumerate(range(18, 42)):
        frame = HandTeleopFrame(side="right", keypoints=ep.hand.keypoints[frame_i], timestamp=local_i / 60.0)
        res = ret.step(frame, dt=1.0 / 60.0)
        q_t = torch.as_tensor(res.q[None], dtype=torch.float64)
        link_p = robot_hand.link_poses(q_t)
        palm_gap_mm = float(robot_hand.palm_finger_gaps(link_p).min().item()) * 1000.0
        assert palm_gap_mm >= 3.5

    _ = ret.step(HandTeleopFrame(side="left", keypoints=ep.hand.keypoints[25] @ MIRROR_X), dt=1.0 / 60.0)
    _ = ret.step(
        HandTeleopFrame(
            side="right",
            keypoints=ep.hand.keypoints[26],
            vertices=ep.hand.vertices[26],
            vertex_normals=ep.hand.vertex_normals[26],
        ),
        dt=1.0 / 60.0,
    )
    _ = ret.step_bimanual(
        HandTeleopFrame(side="right", keypoints=ep.hand.keypoints[27] + np.array([0.15, 0.0, 0.0])),
        HandTeleopFrame(side="left", keypoints=(ep.hand.keypoints[27] + np.array([0.15, 0.0, 0.0])) @ MIRROR_X),
        dt=1.0 / 60.0,
    )
    assert ret._step_jit._cache_size() == 1

    monkeypatch.setenv("EMR_MANO_DIR", str(tmp_path))
    mano_only = DexterousTeleopRetargeter("sharpa_wave", input_mode="mano")
    with pytest.raises(FileNotFoundError, match="ASSETS.md"):
        mano_only.step(HandTeleopFrame(side="right", mano_pose=np.zeros(48)), dt=1.0 / 60.0)


def test_tracking_jump_recovery_and_joint_limiter(synthetic_hand: SyntheticHand) -> None:
    _require_hand_asset("sharpa_wave")
    cfg = load_dexterous_teleop_config("sharpa_wave", sqp_iters=3, first_frame_iters=10)
    ret = DexterousTeleopRetargeter(config=cfg)
    base_frames = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=36, hold_frames=18)
    dt = 1.0 / 60.0

    jumped_frames: list[HandTeleopFrame] = []
    jump_rot = Rotation.from_euler("xyz", [25.0, -30.0, 20.0], degrees=True).as_matrix()
    jump_shift = np.array([0.16, -0.08, 0.12], dtype=np.float64)
    for t, f in enumerate(base_frames):
        kp = f.keypoints.copy()
        if t >= 10:
            kp = (kp - kp[0]) @ jump_rot.T + kp[0] + jump_shift
        jumped_frames.append(HandTeleopFrame(side="right", keypoints=kp, timestamp=t * dt))

    results = ret.retarget_stream(jumped_frames, dt=dt)
    for t in range(1, len(results)):
        vel_theta = np.abs(results[t].joint_pos - results[t - 1].joint_pos) / dt
        vel_wrist = (results[t].q[:3] - results[t - 1].q[:3]) / dt
        r0 = Rotation.from_quat(results[t - 1].wrist_pose.quat_wxyz, scalar_first=True)
        r1 = Rotation.from_quat(results[t].wrist_pose.quat_wxyz, scalar_first=True)
        vel_rot = float((r0.inv() * r1).magnitude() / dt)
        assert np.all(vel_theta <= cfg.vel_cap_theta_rad_s + 1e-6)
        assert float(np.linalg.norm(vel_wrist)) <= cfg.vel_cap_wrist_m_s + 1e-6
        assert cfg.vel_cap_wrist_rad_s is not None and vel_rot <= cfg.vel_cap_wrist_rad_s + 1e-6
    assert results[-1].pinch_error_m < 0.0035


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_realtime_cpu_latency_both_robots(synthetic_hand: SyntheticHand, robot: str) -> None:
    _require_hand_asset(robot)
    frames = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=40, hold_frames=10)
    retargeter = DexterousTeleopRetargeter(robot)
    compile_s = retargeter.warmup()
    assert compile_s >= 0.0
    assert retargeter.latency_stats().count == 0

    for frame in frames:
        res = retargeter.step(frame, dt=1.0 / 60.0)
        assert res.latency_ms > 0.0

    stats = retargeter.latency_stats()
    assert stats.count == 40
    assert stats.compile_s == pytest.approx(compile_s)
    assert stats.p50_ms < 15.0
    assert stats.hz > 65.0


def _pad_gap_mm(res: DexterousStepResult, finger: int = 1) -> float:
    tips = res.fingertip_pos
    return float(np.linalg.norm(tips[finger] - tips[0]) * 1000.0)


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_noisy_pinch_hold_is_not_amplified(synthetic_hand: SyntheticHand, robot: str) -> None:
    """A 2 mm keypoint tip pinch closes the robot pads, and 3 mm tracker noise on the fingertips is not
    amplified: the speed/acceleration caps act inside the solver, not after it."""
    _require_hand_asset(robot)
    approach = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=30, hold_frames=8)
    hold = approach[-1].keypoints
    rng = np.random.default_rng(7)
    noisy, clean = DexterousTeleopRetargeter(robot, sqp_iters=2), DexterousTeleopRetargeter(robot, sqp_iters=2)
    for f in approach:
        noisy.step(f, dt=1.0 / 60.0)
        clean.step(f, dt=1.0 / 60.0)
    gaps, ref = [], []
    for _ in range(120):
        kp = hold.copy()
        kp[list(TIP_KEYPOINTS)] += rng.normal(0.0, 0.003, size=(5, 3))
        gaps.append(_pad_gap_mm(noisy.step(HandTeleopFrame(side="right", keypoints=kp), dt=1.0 / 60.0)))
        ref.append(_pad_gap_mm(clean.step(HandTeleopFrame(side="right", keypoints=hold), dt=1.0 / 60.0)))
    assert float(np.mean(ref)) < 4.0
    excess = np.asarray(gaps) - np.asarray(ref)
    assert float(np.mean(excess)) < 5.0
    assert float(np.percentile(excess, 95)) < 10.0
    assert noisy._step_jit._cache_size() == 1


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_fast_wrist_spin_is_continuous(synthetic_hand: SyntheticHand, robot: str) -> None:
    """A 3 rev/s spin about the forearm through +-180 deg: the wrist command is continuous (no 2 pi jump in
    the rotation vector, no cold restart from a misread wrist jump) and is the rotation it reports."""
    _require_hand_asset(robot)
    _, kp0 = synthetic_hand.pose(np.zeros((5, 4), dtype=np.float64))
    axis = (kp0[9] - kp0[0]) / np.linalg.norm(kp0[9] - kp0[0])
    ret = DexterousTeleopRetargeter(robot, sqp_iters=2)
    out, quats = [], []
    for t in range(60):
        rot = Rotation.from_rotvec(axis * (2.0 * np.pi * 3.0 * t / 60.0))
        kp = (kp0 - kp0[0]) @ rot.as_matrix().T + np.array([0.2, 0.0, 0.25])
        out.append(ret.step(HandTeleopFrame(side="right", keypoints=kp), dt=1.0 / 60.0))
        quats.append(rot.as_quat(scalar_first=True))
    omega = np.stack([r.q[3:6] for r in out])
    assert float(np.max(np.linalg.norm(np.diff(omega, axis=0), axis=-1))) < np.pi
    steps = [
        (
            Rotation.from_quat(a.wrist_pose.quat_wxyz, scalar_first=True).inv()
            * Rotation.from_quat(b.wrist_pose.quat_wxyz, scalar_first=True)
        ).magnitude()
        for a, b in zip(out[:-1], out[1:], strict=True)
    ]
    assert float(np.degrees(np.max(steps[5:]))) < 30.0
    for r in out:
        np.testing.assert_allclose(
            Rotation.from_rotvec(r.q[3:6]).as_matrix(),
            Rotation.from_quat(r.wrist_pose.quat_wxyz, scalar_first=True).as_matrix(),
            atol=1e-9,
        )
    assert ret._step_jit._cache_size() == 1


def test_timestamps_give_dt_and_bad_frames_change_nothing(synthetic_hand: SyntheticHand) -> None:
    _require_hand_asset("sharpa_wave")
    frames30 = [
        HandTeleopFrame(side="right", keypoints=f.keypoints, timestamp=t / 30.0)
        for t, f in enumerate(_pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=24, hold_frames=6))
    ]
    by_ts = DexterousTeleopRetargeter("sharpa_wave", fps=60.0, sqp_iters=2)
    by_dt = DexterousTeleopRetargeter("sharpa_wave", fps=60.0, sqp_iters=2)
    for f in frames30:
        a = by_ts.step(f)
        b = by_dt.step(f, dt=1.0 / 30.0)
        np.testing.assert_allclose(a.q, b.q, atol=1e-9)

    good = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=2)
    skip = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=2)
    stream = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=16, hold_frames=4)
    for t, f in enumerate(stream):
        ra = good.step(f, dt=1.0 / 60.0)
        if t == 8:
            for bad in (np.zeros((21, 3)), np.repeat(f.keypoints[:1], 21, axis=0)):
                with pytest.raises(ValueError, match="palm frame"):
                    skip.step(HandTeleopFrame(side="right", keypoints=bad), dt=1.0 / 60.0)
                with pytest.raises(ValueError, match="palm frame"):
                    skip.step_bimanual(f, HandTeleopFrame(side="left", keypoints=bad), dt=1.0 / 60.0)
        rb = skip.step(f, dt=1.0 / 60.0)
        np.testing.assert_array_equal(ra.q, rb.q)


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_joint_caps_hold_at_limits_with_jittered_dt(synthetic_hand: SyntheticHand, robot: str) -> None:
    """Fingers snapping open/closed at 120 Hz with +-30 % dt jitter: joint speed and acceleration stay
    within the caps, also where joints run into their limits (they brake before them)."""
    _require_hand_asset(robot)
    cfg = load_dexterous_teleop_config(robot, sqp_iters=2)
    ret = DexterousTeleopRetargeter(config=cfg)
    fist = np.zeros((5, 4), dtype=np.float64)
    fist[1:, 1:] = 1.5
    fist[0] = [0.6, 0.6, 0.9, 0.9]
    rng = np.random.default_rng(3)
    q_prev = v_prev = None
    tf = np.eye(4)
    tf[:3, 3] = [0.2, 0.0, 0.25]
    for t in range(240):
        theta = fist if (t // 30) % 2 else np.zeros((5, 4))
        _, kp = synthetic_hand.pose(theta, tf)
        dt = (1.0 / 120.0) * (1.0 + rng.uniform(-0.3, 0.3))
        q = ret.step(HandTeleopFrame(side="right", keypoints=kp), dt=dt).joint_pos
        if q_prev is not None:
            v = (q - q_prev) / dt
            assert np.all(np.abs(v) <= cfg.vel_cap_theta_rad_s + 1e-6)
            if v_prev is not None:
                assert np.all(np.abs(v - v_prev) / dt <= cfg.acc_cap_theta_rad_s2 * (1.0 + 1e-6) + 1e-6)
            v_prev = v
        q_prev = q


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_keypoint_pads_match_mesh_pads(robot: str) -> None:
    """21 keypoints alone put the robot pads near where the MANO mesh puts them (pad centres are synthesized
    from the distal phalanx; the bare keypoint tip is the nail end, 8-16 mm away)."""
    _require_hand_asset(robot)
    ep = make_episode("tripod_sphere", seed=0)
    kp_only = DexterousTeleopRetargeter(robot, sqp_iters=3)
    mesh = DexterousTeleopRetargeter(robot, sqp_iters=3)
    d = []
    for t in range(10, 40):
        h = ep.hand
        a = kp_only.step(HandTeleopFrame(side="right", keypoints=h.keypoints[t]), dt=1.0 / 60.0)
        b = mesh.step(
            HandTeleopFrame(
                side="right", keypoints=h.keypoints[t], vertices=h.vertices[t], vertex_normals=h.vertex_normals[t]
            ),
            dt=1.0 / 60.0,
        )
        d.append(np.linalg.norm(a.fingertip_pos - b.fingertip_pos, axis=-1).mean() * 1000.0)
    assert float(np.mean(d[10:])) < 8.0


@pytest.mark.parametrize("robot", SHIPPED_DEXTEROUS_ROBOTS)
def test_large_teleport_respects_isotropic_wrist_caps_and_recovers(synthetic_hand: SyntheticHand, robot: str) -> None:
    """A 0.33 m + 90 deg teleport obeys isotropic wrist translation and angular velocity caps and recovers
    to the fresh-solve wrist pose and fingertip accuracy (including Dex5-1)."""
    _require_hand_asset(robot)
    frames = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=24, hold_frames=8)
    kp0 = frames[-1].keypoints
    dt = 1.0 / 60.0
    rot = Rotation.from_euler("xyz", [0.0, 0.0, 90.0], degrees=True).as_matrix()
    kp_tel = (kp0 - kp0[0]) @ rot.T + kp0[0] + np.array([0.20, -0.18, 0.19])

    ret = DexterousTeleopRetargeter(robot, sqp_iters=6)
    ret.calibrate(frames[0])
    for _ in range(25):
        res = ret.step(HandTeleopFrame(side="right", keypoints=kp0), dt=dt)
    fresh = DexterousTeleopRetargeter(robot, sqp_iters=6)
    fresh.calibrate(frames[0])
    for _ in range(25):
        ref = fresh.step(HandTeleopFrame(side="right", keypoints=kp_tel), dt=dt)

    prev_p, prev_q = res.wrist_pose.pos, res.wrist_pose.quat_wxyz
    for _ in range(50):
        res = ret.step(HandTeleopFrame(side="right", keypoints=kp_tel), dt=dt)
        vel_pos = float(np.linalg.norm(res.wrist_pose.pos - prev_p) / dt)
        r0 = Rotation.from_quat(prev_q, scalar_first=True)
        r1 = Rotation.from_quat(res.wrist_pose.quat_wxyz, scalar_first=True)
        vel_rot = float((r0.inv() * r1).magnitude() / dt)
        assert vel_pos <= ret.config.vel_cap_wrist_m_s + 1e-6
        assert ret.config.vel_cap_wrist_rad_s is not None and vel_rot <= ret.config.vel_cap_wrist_rad_s + 1e-6
        prev_p, prev_q = res.wrist_pose.pos, res.wrist_pose.quat_wxyz

    r_res = Rotation.from_quat(res.wrist_pose.quat_wxyz, scalar_first=True)
    r_ref = Rotation.from_quat(ref.wrist_pose.quat_wxyz, scalar_first=True)
    assert float(np.linalg.norm(res.wrist_pose.pos - ref.wrist_pose.pos)) < 0.005
    assert float(np.degrees((r_res.inv() * r_ref).magnitude())) < 3.0
    assert abs(res.tip_pos_error_m - ref.tip_pos_error_m) < 0.001


def test_low_rate_fast_reach_does_not_false_trigger_jump_reset(synthetic_hand: SyntheticHand) -> None:
    """At 15 Hz, a 2.2 m/s reach moves 0.147 m per frame; the dt-scaled jump threshold must not falsely reset."""
    _require_hand_asset("sharpa_wave")
    _, kp0 = synthetic_hand.pose(np.zeros((5, 4), dtype=np.float64))
    kp0 = kp0 + np.array([0.1, 0.0, 0.25])
    dt = 1.0 / 15.0
    ret = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=2)
    for t in range(12):
        kp = kp0 + np.array([2.2 * t * dt, 0.0, 0.0])
        ret.step(HandTeleopFrame(side="right", keypoints=kp), dt=dt)
        assert ret._recovering_jump["right"] == 0


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("robust", ROBUST_DEXTEROUS_INPUT_FILTER),
        ("kalman", {"input_kalman": HAND_KEYPOINT_KALMAN}),
        ("hybrid", HYBRID_DEXTEROUS_INPUT_FILTER),
    ],
)
def test_noisy_input_filters_reject_fingertip_spikes(
    synthetic_hand: SyntheticHand, name: str, overrides: dict[str, object]
) -> None:
    """Single-frame 5 cm fingertip spikes barely disturb the robot fingertips under the robust, Kalman or hybrid
    filter."""
    _require_hand_asset("sharpa_wave")
    frames = _pinch_stream_keypoints(synthetic_hand, finger_idx=1, num_frames=48, hold_frames=20)
    spikes = {24: (8, [0.05, 0.0, 0.0]), 32: (4, [0.0, -0.05, 0.0]), 40: (12, [0.0, 0.0, 0.05])}
    spiked = []
    for t, f in enumerate(frames):
        kp = f.keypoints.copy()
        if t in spikes:
            tip, offset = spikes[t]
            kp[tip] += offset
        spiked.append(HandTeleopFrame(side="right", keypoints=kp, timestamp=f.timestamp))
    deviation_mm = {}
    for label, cfg_kw in (("default", {}), (name, overrides)):
        ret = DexterousTeleopRetargeter("sharpa_wave", sqp_iters=3, **cfg_kw)
        tips = []
        for stream in (frames, spiked):
            ret.reset()
            tips.append(np.stack([ret.step(f, dt=1.0 / 60.0).fingertip_pos for f in stream]))
        deviation_mm[label] = 1000.0 * float(np.max(np.linalg.norm(tips[1] - tips[0], axis=-1)))
    assert deviation_mm[name] < 2.5, deviation_mm
    assert deviation_mm[name] < 0.25 * deviation_mm["default"], deviation_mm


def test_polynomial_coupling_fk_jacobian_and_initializer_rp_hand() -> None:
    """RP Hand quadratic follower couplings: streaming FK matches torch kinematics, analytic Jacobians match
    central differences, the inline Gauss-Newton flexion initializer recovers robot-generated finger angles,
    and palm clearance / single-kernel compilation hold across modes."""
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.dexterous.init import LONG_FINGERS, robot_hand_sequence

    _require_hand_asset("rp_hand")
    rh = RobotHand.from_config("rp_hand", dtype=torch.float64)
    ret = DexterousTeleopRetargeter("rp_hand", sqp_iters=3, first_frame_iters=10)
    fk_and_jac_jit = jax.jit(ret._fk_and_jac)

    rng = np.random.default_rng(42)
    eps = 1e-6
    for _ in range(4):
        th = rng.uniform(rh.q_lower.numpy(), rh.q_upper.numpy())
        wxyz = rng.normal(size=4)
        wxyz /= np.linalg.norm(wxyz)
        t = rng.uniform(-0.1, 0.1, 3)
        x = jnp.asarray(np.r_[t, wxyz, th])
        r_all, olinks, jv, jw = (np.asarray(a) for a in fk_and_jac_jit(x))
        root = np.eye(4)
        root[:3, :3] = Rotation.from_quat(wxyz, scalar_first=True).as_matrix()
        root[:3, 3] = t
        ref = root @ rh.link_poses_from_theta(torch.as_tensor(th)[None])[0].numpy()
        np.testing.assert_allclose(r_all, ref[:, :3, :3], atol=1e-12)
        np.testing.assert_allclose(olinks, ref[:, :3, 3], atol=1e-12)

        for col in range(ret._nv):
            dp = np.zeros(3)
            dr = np.zeros(3)
            dth = np.zeros(ret._nj)
            if col < 3:
                dp[col] = eps
            elif col < 6:
                dr[col - 3] = eps
            else:
                dth[col - 6] = eps
            r0 = Rotation.from_quat(wxyz, scalar_first=True).as_matrix()
            qp = Rotation.from_matrix(r0 @ Rotation.from_rotvec(dr).as_matrix()).as_quat(scalar_first=True)
            qm = Rotation.from_matrix(r0 @ Rotation.from_rotvec(-dr).as_matrix()).as_quat(scalar_first=True)
            rp_p, op_p, _, _ = (np.asarray(a) for a in fk_and_jac_jit(jnp.asarray(np.r_[t + dp, qp, th + dth])))
            rp_m, op_m, _, _ = (np.asarray(a) for a in fk_and_jac_jit(jnp.asarray(np.r_[t - dp, qm, th - dth])))
            np.testing.assert_allclose(jv[:, :, col], (op_p - op_m) / (2.0 * eps), atol=1e-7)
            dr_mat = (rp_p - rp_m) / (2.0 * eps) @ np.transpose(r_all, (0, 2, 1))
            w_fd = np.stack([dr_mat[:, 2, 1], dr_mat[:, 0, 2], dr_mat[:, 1, 0]], axis=-1)
            np.testing.assert_allclose(jw[:, :, col], w_fd, atol=1e-7)

    # Inline polynomial Gauss-Newton flexion initializer matches robot-generated fused fingers.
    init_only = DexterousTeleopRetargeter(
        "rp_hand",
        tip_pos_weight=0.0,
        pinch_weight=0.0,
        pad_normal_weight=0.0,
        bone_dir_weight=0.0,
        self_collision_weight=0.0,
        sqp_iters=1,
        first_frame_iters=1,
    )
    th_samples = rng.uniform(rh.q_lower.numpy(), rh.q_upper.numpy(), size=(8, rh.n_joints))
    q_samples = np.c_[np.zeros((len(th_samples), 6)), th_samples]
    seq = robot_hand_sequence(rh, q_samples)
    cols = [rh.flexion_joint_index[f][0] for f in LONG_FINGERS]
    for i in range(len(th_samples)):
        init_only.reset()
        res_i = init_only.step(HandTeleopFrame(side="right", keypoints=seq.keypoints[i]), dt=1.0 / 60.0)
        assert float(np.degrees(np.max(np.abs(res_i.joint_pos[cols] - th_samples[i, cols])))) < 0.6

    # Single compiled kernel and palm-finger clearance across modes.
    ep = make_episode("power_cylinder", seed=0)
    ret.warmup()
    assert ret.compiled_cache_size == 1
    for local_i, frame_i in enumerate(range(18, 36)):
        res = ret.step(HandTeleopFrame(side="right", keypoints=ep.hand.keypoints[frame_i], timestamp=local_i / 60.0))
        lp = rh.link_poses(torch.as_tensor(res.q[None], dtype=torch.float64))
        assert float(rh.palm_finger_gaps(lp).min().item()) * 1000.0 >= 3.5
    _ = ret.step(HandTeleopFrame(side="left", keypoints=ep.hand.keypoints[25] @ MIRROR_X), dt=1.0 / 60.0)
    _ = ret.step(
        HandTeleopFrame(
            side="right",
            keypoints=ep.hand.keypoints[26],
            vertices=ep.hand.vertices[26],
            vertex_normals=ep.hand.vertex_normals[26],
        ),
        dt=1.0 / 60.0,
    )
    _ = ret.step_bimanual(
        HandTeleopFrame(side="right", keypoints=ep.hand.keypoints[27] + np.array([0.15, 0.0, 0.0])),
        HandTeleopFrame(side="left", keypoints=(ep.hand.keypoints[27] + np.array([0.15, 0.0, 0.0])) @ MIRROR_X),
        dt=1.0 / 60.0,
    )
    assert ret.compiled_cache_size == 1
