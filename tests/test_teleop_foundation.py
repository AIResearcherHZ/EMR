"""Tests for the streaming teleoperation foundation: types, causal filters, and config derivation."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr.human.body import HumanMotion
from emr.tasks.locomotion.offsets import SMPLX_TO_WORLD
from emr.tasks.teleop import (
    HAND_KEYPOINT_KALMAN,
    HAND_KEYPOINT_SPECS,
    HYBRID_DEXTEROUS_INPUT_FILTER,
    HYBRID_LOCOMOTION_INPUT_FILTER,
    ROBUST_DEXTEROUS_INPUT_FILTER,
    ROBUST_LOCOMOTION_INPUT_FILTER,
    SHIPPED_DEXTEROUS_ROBOTS,
    SHIPPED_LOCOMOTION_ROBOTS,
    CalibrationData,
    CausalCVKalmanFilter,
    CausalJointLimiter,
    CausalPoseFilter,
    CausalPositionGate,
    CausalSE3KalmanFilter,
    CausalSO3ESKF,
    CausalSO3Filter,
    DexterousStepResult,
    DexterousTeleopConfig,
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    HandInputMode,
    HandSide,
    HandTeleopFrame,
    LatencyStats,
    LocomotionStepResult,
    LocomotionTeleopConfig,
    OneEuroFilter,
    Pose,
    SE3KalmanParams,
    TeleopMode,
    load_dexterous_teleop_config,
    load_locomotion_teleop_config,
    lowpass_alpha,
)


def _geodesic_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    ra = Rotation.from_quat(q_a, scalar_first=True)
    rb = Rotation.from_quat(q_b, scalar_first=True)
    return float(np.degrees(np.linalg.norm((ra.inv() * rb).as_rotvec())))


def _synthetic_smplx_motion(num_frames: int = 8) -> HumanMotion:
    names = (
        "pelvis",
        "spine3",
        "left_hip",
        "left_knee",
        "left_ankle",
        "left_foot",
        "right_hip",
        "right_knee",
        "right_ankle",
        "right_foot",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
    )
    parents = np.array([-1, 0, 0, 2, 3, 4, 0, 6, 7, 8, 1, 10, 11, 1, 13, 14], dtype=np.int64)
    rest = np.zeros((len(names), 3), dtype=np.float64)
    rest[:, 1] = np.linspace(0.9, 1.4, len(names))
    pos = np.broadcast_to(rest @ SMPLX_TO_WORLD.T, (num_frames, len(names), 3)).copy()
    rot = np.broadcast_to(SMPLX_TO_WORLD, (num_frames, len(names), 3, 3)).copy()
    return HumanMotion("smplx", 60.0, names, parents, pos, rot, rest)


def test_teleop_import_does_not_load_torch_or_jax() -> None:
    code = (
        "import sys, emr.tasks.teleop; "
        "print(int('torch' in sys.modules), int('jax' in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]


def test_domain_types_and_boundary_validation() -> None:
    rot = Rotation.from_euler("xyz", [20.0, -15.0, 40.0], degrees=True)
    pose = Pose.from_matrix(rot.as_matrix(), np.array([0.1, -0.2, 0.8]))
    np.testing.assert_allclose(pose.as_rotation_matrix(), rot.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(Pose.from_vec7(pose.as_vec7()).as_matrix(), pose.as_matrix(), atol=1e-12)
    np.testing.assert_allclose(Pose.from_rotvec(pose.pos, pose.as_rotvec()).as_matrix(), pose.as_matrix(), atol=1e-12)

    with pytest.raises(ValueError, match="norm"):
        Pose(np.zeros(3), np.zeros(4))
    with pytest.raises(ValueError, match="shape"):
        Pose(np.zeros(2), np.array([1.0, 0.0, 0.0, 0.0]))

    motion = _synthetic_smplx_motion(4)
    fb = FullBodyFrame.from_motion(motion, 2)
    assert fb.timestamp == pytest.approx(2.0 / 60.0)
    arr = fb.pose_array(["pelvis", "left_wrist"], ["pelvis", "left_wrist"])
    assert arr.shape == (2, 7)

    fp = FivePointFrame.from_motion(motion, 1, include_root_pos=False)
    assert fp.root_pos is None and fp.root_rot.shape == (4,)
    fp_with_root = FivePointFrame.from_motion(motion, 1, include_root_pos=True)
    assert fp_with_root.root_pos is not None and fp_with_root.root_pos.shape == (3,)

    f4 = FourPointFrame.from_motion(motion, 1)
    assert f4.root_pos is None and f4.root_rot is None
    f4_with_root = FourPointFrame.from_motion(motion, 1, include_root_rot=True, include_root_pos=True)
    assert f4_with_root.root_pos is not None and f4_with_root.root_pos.shape == (3,)
    assert f4_with_root.root_rot is not None and f4_with_root.root_rot.shape == (4,)
    assert not hasattr(f4, "chest")

    kp = np.zeros((21, 3))
    hf = HandTeleopFrame(side="left", keypoints=kp, timestamp=0.05)
    assert hf.side == "left" and hf.keypoints is not None and hf.keypoints.shape == (21, 3)
    with pytest.raises(ValueError, match="keypoints"):
        HandTeleopFrame(side="right")

    cal = CalibrationData(
        leg_scale=0.95, upper_scale=0.95, floor_dz=0.04, spine_offset_robot=np.array([0.0, 0.0, 0.25])
    )
    np.testing.assert_allclose(cal.params_vector(), [0.95, 0.95, 0.04])

    stats = LatencyStats.from_samples_ms([1.0, 2.0, 3.0, 4.0], compile_s=1.25)
    assert stats.count == 4 and stats.mean_ms == pytest.approx(2.5) and stats.hz == pytest.approx(400.0)

    loco_res = LocomotionStepResult(
        q=np.r_[1.0, 2.0, 0.8, 1.0, 0.0, 0.0, 0.0, np.zeros(12)],
        joint_vel=np.zeros(12),
        ee_poses={"left_hand": Pose.identity()},
        ee_pos_error_m={"left_hand": 0.004},
        ee_rot_error_deg={"left_hand": 0.8},
        latency_ms=1.1,
    )
    assert loco_res.root_pos.shape == (3,) and loco_res.root_quat_wxyz.shape == (4,) and loco_res.dof_pos.shape == (12,)

    dex_res = DexterousStepResult(
        q=np.zeros(28),
        wrist_pose=Pose.identity(),
        joint_pos=np.zeros(22),
        fingertip_pos=np.zeros((5, 3)),
        tip_pos_error_m=0.003,
        pinch_error_m=0.001,
        latency_ms=1.8,
    )
    assert dex_res.joint_pos.shape == (22,)


@pytest.mark.parametrize("split", [1, 7, 19, 35])
def test_strict_causality_all_filters(split: int) -> None:
    rng = np.random.default_rng(42 + split)
    n_steps = 45
    dt = 1.0 / 60.0

    pos_a = rng.normal(size=(n_steps, 4, 3))
    pos_b = pos_a.copy()
    pos_b[split:] = rng.normal(loc=50.0, scale=10.0, size=pos_b[split:].shape)

    f_euro = OneEuroFilter(min_cutoff_hz=2.0, beta=0.3, d_cutoff_hz=1.0)
    out_a = np.stack([f_euro.step(pos_a[t], dt) for t in range(n_steps)])
    f_euro.reset()
    out_b = np.stack([f_euro.step(pos_b[t], dt) for t in range(n_steps)])
    np.testing.assert_array_equal(out_a[:split], out_b[:split])

    f_euro.reset()
    out_a_repeat = np.stack([f_euro.step(pos_a[t], dt) for t in range(n_steps)])
    np.testing.assert_array_equal(out_a, out_a_repeat)

    quat_a = Rotation.random(n_steps * 3, random_state=rng).as_quat(scalar_first=True).reshape(n_steps, 3, 4)
    quat_b = quat_a.copy()
    quat_b[split:] = (
        Rotation.random((n_steps - split) * 3, random_state=rng)
        .as_quat(scalar_first=True)
        .reshape(n_steps - split, 3, 4)
    )

    f_so3 = CausalSO3Filter(min_cutoff_hz=2.5, beta=0.25, d_cutoff_hz=1.0)
    q_out_a = np.stack([f_so3.step(quat_a[t], dt) for t in range(n_steps)])
    f_so3.reset()
    q_out_b = np.stack([f_so3.step(quat_b[t], dt) for t in range(n_steps)])
    np.testing.assert_array_equal(q_out_a[:split], q_out_b[:split])

    pose_a = np.concatenate([pos_a[:, :3], quat_a], axis=-1)
    pose_b = np.concatenate([pos_b[:, :3], quat_b], axis=-1)
    f_pose = CausalPoseFilter(pos_min_cutoff_hz=3.0, pos_beta=0.2, rot_min_cutoff_hz=3.0, rot_beta=0.2)
    p_out_a = np.stack([f_pose.step_array(pose_a[t], dt) for t in range(n_steps)])
    f_pose.reset()
    p_out_b = np.stack([f_pose.step_array(pose_b[t], dt) for t in range(n_steps)])
    np.testing.assert_array_equal(p_out_a[:split], p_out_b[:split])

    q_tgt_a = rng.uniform(-1.5, 1.5, size=(n_steps, 12))
    q_tgt_b = q_tgt_a.copy()
    q_tgt_b[split:] = rng.uniform(-1.5, 1.5, size=q_tgt_b[split:].shape)
    limiter = CausalJointLimiter(vel_max=6.0, acc_max=50.0, q_min=-np.full(12, 1.6), q_max=np.full(12, 1.6))
    j_out_a = np.stack([limiter.step(q_tgt_a[t], dt) for t in range(n_steps)])
    limiter.reset()
    j_out_b = np.stack([limiter.step(q_tgt_b[t], dt) for t in range(n_steps)])
    np.testing.assert_array_equal(j_out_a[:split], j_out_b[:split])


def test_filter_step_response_and_steady_state() -> None:
    dt = 1.0 / 100.0
    assert 0.0 < lowpass_alpha(5.0, dt) < 1.0

    euro_slow = OneEuroFilter(min_cutoff_hz=1.5, beta=0.0)
    euro_fast = OneEuroFilter(min_cutoff_hz=1.5, beta=1.0)
    euro_slow.step(np.zeros(3), dt)
    euro_fast.step(np.zeros(3), dt)

    target = np.array([1.0, -0.5, 0.25])
    prev_err = np.linalg.norm(target)
    for step_idx in range(400):
        y_slow = euro_slow.step(target, dt)
        y_fast = euro_fast.step(target, dt)
        err = float(np.linalg.norm(target - y_slow))
        assert err <= prev_err + 1e-15
        prev_err = err
        if step_idx == 5:
            assert np.linalg.norm(target - y_fast) < np.linalg.norm(target - y_slow)
    np.testing.assert_allclose(y_slow, target, atol=1e-6)
    np.testing.assert_allclose(y_fast, target, atol=1e-9)

    so3 = CausalSO3Filter(min_cutoff_hz=4.0, beta=0.1)
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    q_goal = Rotation.from_euler("zyx", [110.0, -35.0, 65.0], degrees=True).as_quat(scalar_first=True)
    so3.step(q0, dt)
    prev_deg = _geodesic_deg(q0, q_goal)
    for _ in range(300):
        q_cur = so3.step(q_goal, dt)
        deg = _geodesic_deg(q_cur, q_goal)
        assert deg <= prev_deg + 1e-12
        prev_deg = deg
    assert prev_deg < 1e-4


def test_so3_antipodal_invariance_and_hemisphere_continuity() -> None:
    rng = np.random.default_rng(7)
    dt = 1.0 / 60.0
    n_steps = 80
    angles = np.linspace(0.0, 2.6 * np.pi, n_steps)
    axis = np.array([0.6, -0.5, 0.6244998])
    axis /= np.linalg.norm(axis)
    clean_quats = Rotation.from_rotvec(angles[:, None] * axis[None, :]).as_quat(scalar_first=True)

    signs = rng.choice([-1.0, 1.0], size=(n_steps, 1))
    signs[0] = 1.0
    flipped_quats = clean_quats * signs

    f_clean = CausalSO3Filter(min_cutoff_hz=3.0, beta=0.2)
    f_flip = CausalSO3Filter(min_cutoff_hz=3.0, beta=0.2)
    out_clean = np.stack([f_clean.step(clean_quats[t], dt) for t in range(n_steps)])
    out_flip = np.stack([f_flip.step(flipped_quats[t], dt) for t in range(n_steps)])

    np.testing.assert_allclose(np.linalg.norm(out_flip, axis=-1), 1.0, atol=1e-12)
    dots = np.sum(out_flip[1:] * out_flip[:-1], axis=-1)
    assert np.all(dots > 0.9), f"unexpected quaternion sign flip: min dot = {dots.min()}"
    for t in range(n_steps):
        assert _geodesic_deg(out_clean[t], out_flip[t]) < 1e-9


def test_causal_joint_limiter_bounds() -> None:
    dt = 0.02
    vmax = np.array([2.0, 4.0, 3.0])
    amax = np.array([15.0, 25.0, 20.0])
    q_min = np.array([-1.0, -2.0, -1.5])
    q_max = np.array([1.0, 2.0, 1.5])

    limiter = CausalJointLimiter(vel_max=vmax, acc_max=amax)
    q_prev = limiter.step(np.zeros(3), dt)
    v_prev = np.zeros(3)
    rng = np.random.default_rng(19)
    targets = rng.uniform(-3.0, 3.0, size=(60, 3))
    for tgt in targets:
        q_cur = limiter.step(tgt, dt)
        v_cur = (q_cur - q_prev) / dt
        acc = np.abs(v_cur - v_prev) / dt
        assert np.all(np.abs(v_cur) <= vmax + 1e-12)
        assert np.all(acc <= amax + 1e-10)
        q_prev, v_prev = q_cur, v_cur

    boxed = CausalJointLimiter(vel_max=vmax, acc_max=amax, q_min=q_min, q_max=q_max)
    q_prev = boxed.step(np.zeros(3), dt)
    for _ in range(100):
        q_cur = boxed.step(np.array([5.0, -5.0, 0.8]), dt)
        assert np.all(q_cur >= q_min - 1e-12) and np.all(q_cur <= q_max + 1e-12)
        assert np.all(np.abs(q_cur - q_prev) / dt <= vmax + 1e-12)
        q_prev = q_cur
    np.testing.assert_allclose(q_prev, np.array([1.0, -2.0, 0.8]), atol=1e-6)


# Humanoids whose offline config tracks no hand frame (Booster K1, EngineAI PM01/T800: no wrist link;
# Fourier N1: its one wrist joint sits mid-forearm; Unitree R1 Air: forearm and hand are one link): teleop puts a
# position-only hand target on the end effector's parent link at the end-effector offset.
_NO_WRIST_ROBOTS = ("booster_k1", "fourier_n1", "engineai_pm01", "engineai_t800", "unitree_r1_air")
# Humanoids whose only wrist joint is a roll (Unitree R1): the offline config tracks the human wrist position on the
# wrist link without its rotation, and teleop keeps that frame as a position-only hand target.
_ROLL_WRIST_ROBOTS = ("unitree_r1",)


@pytest.mark.parametrize("robot", SHIPPED_LOCOMOTION_ROBOTS)
@pytest.mark.parametrize("human_model", ["smplx", "soma"])
@pytest.mark.parametrize("mode", ["full", "five_point", "four_point"])
def test_locomotion_teleop_config_derivation_all_humanoids(robot: str, human_model: str, mode: TeleopMode) -> None:
    cfg = load_locomotion_teleop_config(robot, mode=mode, human_model=human_model)
    assert isinstance(cfg, LocomotionTeleopConfig)
    assert cfg.robot == robot and cfg.mode == mode and cfg.human_model == human_model
    known_links = set(cfg.robot_config.link_names)
    assert all(f.robot in known_links for f in cfg.frames)

    roles = {f.role for f in cfg.frames}
    assert {"root", "left_hand", "right_hand", "left_foot", "right_foot"}.issubset(roles)
    if mode == "four_point":
        assert "chest" not in roles
        assert "limb" not in roles
    else:
        # Booster K1 and T1 have no waist pitch / roll and the Unitree R1 Air no waist at all: the trunk is the root
        # frame and follows the human spine (``human_rot``), so they have no separate chest frame.
        root = cfg.frames_by_role("root")[0]
        waistless = {"booster_k1": "trunk", "booster_t1": "trunk", "unitree_r1_air": "pelvis_link"}
        if robot in waistless:
            assert "chest" not in roles and root.robot == waistless[robot] and root.rot_joint != root.human
        else:
            assert "chest" in roles
        if mode == "five_point":
            assert "limb" not in roles
        else:
            assert "limb" in roles

    for hand_role in ("left_hand", "right_hand"):
        hand_frames = cfg.frames_by_role(hand_role)
        assert any(f.pos_weight == pytest.approx(cfg.ee_pos_weight) for f in hand_frames)
        if robot in _NO_WRIST_ROBOTS:  # no wrist / mid-forearm wrist: one position-only hand frame at the hand EE
            ee = cfg.robot_config.end_effectors[hand_role]
            assert len(hand_frames) == 1
            assert hand_frames[0].robot == cfg.robot_config.joint_to_child[ee.parent_joint]
            np.testing.assert_allclose(hand_frames[0].local_offset, ee.offset)
            assert hand_frames[0].rot_weight == 0.0
            if robot == "booster_k1":
                assert np.linalg.norm(hand_frames[0].local_offset) == pytest.approx(0.17)
        elif robot in _ROLL_WRIST_ROBOTS:  # roll-only wrist: the wrist link tracks the human wrist position only
            ee = cfg.robot_config.end_effectors[hand_role]
            assert len(hand_frames) == 1 and hand_frames[0].rot_weight == 0.0
            assert hand_frames[0].robot == cfg.robot_config.joint_to_child[ee.parent_joint]
            np.testing.assert_allclose(hand_frames[0].local_offset, 0.0)
        else:
            assert any(f.rot_weight == pytest.approx(cfg.ee_rot_weight) for f in hand_frames)

    for foot_role in ("left_foot", "right_foot"):
        foot_frames = cfg.frames_by_role(foot_role)
        assert any(f.pos_weight >= cfg.ee_pos_weight for f in foot_frames)
        assert any(f.rot_weight == pytest.approx(cfg.ee_rot_weight) for f in foot_frames)

    updated = cfg.replace(ee_pos_weight=320.0, ee_rot_weight=110.0)
    assert any(f.pos_weight == pytest.approx(320.0) for f in updated.frames_by_role("left_hand"))


@pytest.mark.parametrize("robot", (*SHIPPED_DEXTEROUS_ROBOTS, "wuji_hand2"))
@pytest.mark.parametrize("bimanual", [False, True])
@pytest.mark.parametrize("input_mode", ["keypoints", "mano"])
def test_dexterous_teleop_config_derivation_all_hands(robot: str, bimanual: bool, input_mode: HandInputMode) -> None:
    side: HandSide = "left" if (not bimanual and input_mode == "mano") else "right"
    cfg = load_dexterous_teleop_config(
        robot,
        side=side,
        bimanual=bimanual,
        input_mode=input_mode,
    )
    assert isinstance(cfg, DexterousTeleopConfig)
    assert cfg.robot == robot and cfg.side == side and cfg.bimanual is bimanual
    assert cfg.input_mode == input_mode
    assert len(cfg.keypoint_map.links) == 21
    assert cfg.thumb_map_path is not None

    if cfg.robot_config.urdf_path.is_file():
        from emr.robots.urdf_fk import KinematicTree

        kin = KinematicTree.from_urdf(cfg.robot_config.urdf_path)
        known = set(kin.link_names)
        assert set(cfg.keypoint_map.links).issubset(known)
        assert set(cfg.keypoint_map.palm_links).issubset(known)
        assert set(cfg.keypoint_map.collision_excluded).issubset(known)


def test_hand_keypoint_specs_match_interaction_mesh() -> None:
    from emr.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS

    assert set(HAND_KEYPOINT_SPECS) == set(KEYPOINT_MAPS)
    for name, spec in HAND_KEYPOINT_SPECS.items():
        ref = KEYPOINT_MAPS[name]
        assert spec.links == ref.links
        assert spec.palm_links == ref.palm_links
        assert spec.collision_excluded == ref.collision_excluded


def test_causal_joint_limiter_isotropic_norm_cap() -> None:
    lim = CausalJointLimiter(vel_max=1.5, acc_max=30.0, isotropic=True)
    dt = 1.0 / 60.0
    lim.reset(np.zeros(3))
    target = np.array([1.0, 1.0, 1.0])
    q_prev = np.zeros(3)
    v_prev = np.zeros(3)
    for _ in range(40):
        q = lim.step(target, dt)
        v = (q - q_prev) / dt
        assert float(np.linalg.norm(v)) <= 1.5 + 1e-9
        assert float(np.linalg.norm(v - v_prev) / dt) <= 30.0 + 1e-6
        q_prev, v_prev = q, v
    with pytest.raises(ValueError, match="scalar"):
        CausalJointLimiter(vel_max=np.array([1.0, 2.0, 3.0]), isotropic=True)


def _robust_filter_stages() -> dict[str, object]:
    return {
        "iso_euro": OneEuroFilter(
            min_cutoff_hz=2.0, beta=0.3, d_cutoff_hz=1.0, isotropic=True, deadzone=(0.002, 0.006)
        ),
        "gate": CausalPositionGate(max_innovation=0.15, hold_s=0.075, speed_gain=0.25),
        "so3_dz": CausalSO3Filter(min_cutoff_hz=2.5, beta=0.25, deadzone_rad=(0.004, 0.013)),
    }


@pytest.mark.parametrize("split", [1, 7, 19, 35])
def test_robust_filter_stages_are_strictly_causal_and_repeatable(split: int) -> None:
    rng = np.random.default_rng(42 + split)
    n_steps, dt = 45, 1.0 / 30.0
    pos_a = np.cumsum(rng.normal(scale=0.02, size=(n_steps, 4, 3)), axis=0)
    pos_b = pos_a.copy()
    pos_b[split:] += rng.normal(scale=0.3, size=pos_b[split:].shape)
    quat_a = Rotation.random(n_steps * 3, random_state=rng).as_quat(scalar_first=True).reshape(n_steps, 3, 4)
    quat_b = quat_a.copy()
    quat_b[split:] = (
        Rotation.random((n_steps - split) * 3, random_state=rng)
        .as_quat(scalar_first=True)
        .reshape(n_steps - split, 3, 4)
    )
    for name, stage in _robust_filter_stages().items():
        seq_a, seq_b = (quat_a, quat_b) if name == "so3_dz" else (pos_a, pos_b)
        runs = []
        for seq in (seq_a, seq_b, seq_a):
            stage.reset()
            runs.append(np.stack([stage.step(seq[t], dt) for t in range(n_steps)]))
        np.testing.assert_array_equal(runs[0][:split], runs[1][:split], err_msg=name)
        np.testing.assert_array_equal(runs[0], runs[2], err_msg=name)


def test_isotropic_one_euro_keeps_straight_lines_straight_and_is_frame_invariant() -> None:
    dt = 1.0 / 60.0
    t = np.arange(240) * dt
    s = 0.4 * (1.0 - np.cos(2.0 * np.pi * 0.7 * t)) + 0.05 * np.sin(2.0 * np.pi * 3.1 * t)
    direction = np.array([0.9, 0.25, -0.35])
    direction /= np.linalg.norm(direction)
    path = s[:, None] * direction[None, :]

    def run(f: OneEuroFilter, xs: np.ndarray) -> np.ndarray:
        return np.stack([f.step(x, dt) for x in xs])

    def off_line_mm(out: np.ndarray) -> float:
        return 1000.0 * float(np.max(np.linalg.norm(out - (out @ direction)[:, None] * direction, axis=-1)))

    per_axis = run(OneEuroFilter(1.0, 5.0, 1.0), path)
    iso = run(OneEuroFilter(1.0, 5.0, 1.0, isotropic=True), path)
    assert off_line_mm(iso) < 1e-9
    assert off_line_mm(per_axis) > 1.0

    turn = Rotation.from_euler("zyx", [40.0, -25.0, 70.0], degrees=True).as_matrix()
    iso_turned = run(OneEuroFilter(1.0, 5.0, 1.0, isotropic=True), path @ turn.T)
    np.testing.assert_allclose(iso_turned, iso @ turn.T, atol=1e-12)
    per_axis_turned = run(OneEuroFilter(1.0, 5.0, 1.0), path @ turn.T)
    assert float(np.max(np.abs(per_axis_turned - per_axis @ turn.T))) > 1e-4


def test_position_gate_rejects_spikes_but_follows_stops_and_held_jumps() -> None:
    dt = 1.0 / 30.0
    n = 60
    clean = np.zeros((n, 2, 3))
    clean[:, 0, 0] = 0.6 * np.arange(n) * dt
    clean[:, 1, 1] = 1.5 * np.arange(n) * dt
    spiked = clean.copy()
    spiked[10, 0] += [0.0, 0.2, 0.0]
    spiked[20:22, 1] += [0.0, 0.0, -0.2]
    gate = CausalPositionGate(0.15, hold_s=0.075, speed_gain=0.25)
    out = np.stack([gate.step(x, dt) for x in spiked])
    np.testing.assert_allclose(out, clean, atol=1e-12)

    stop = clean.copy()
    stop[30:, 1] = stop[30, 1]
    gate.reset()
    np.testing.assert_array_equal(np.stack([gate.step(x, dt) for x in stop]), stop)

    jump = clean.copy()
    jump[30:, 0] += [0.0, 0.0, 0.3]
    gate.reset()
    out = np.stack([gate.step(x, dt) for x in jump])
    np.testing.assert_allclose(out[30:32], clean[30:32], atol=1e-12)
    np.testing.assert_array_equal(out[32:], jump[32:])


def test_soft_deadzone_holds_stationary_jitter_and_follows_motion() -> None:
    rng = np.random.default_rng(3)
    dt = 1.0 / 30.0
    still = np.array([0.3, -0.1, 0.9]) + rng.uniform(-0.0006, 0.0006, size=(90, 3))
    f = OneEuroFilter(1.8, 15.0, 10.0, isotropic=True, deadzone=(0.002, 0.006))
    out = np.stack([f.step(x, dt) for x in still])
    assert float(np.max(np.linalg.norm(np.diff(out, axis=0), axis=-1))) == 0.0

    ramp = still[-1] + np.outer(np.arange(1, 61) * dt, [0.5, 0.0, 0.0])
    plain = OneEuroFilter(1.8, 15.0, 10.0, isotropic=True)
    plain.reset(still[-1])
    f.reset(still[-1])
    lag_dz = np.stack([f.step(x, dt) for x in ramp])
    lag_plain = np.stack([plain.step(x, dt) for x in ramp])
    assert float(np.max(np.linalg.norm(lag_dz - lag_plain, axis=-1))) <= 0.006 + 1e-12
    np.testing.assert_allclose(lag_dz[-20:], lag_plain[-20:], atol=1e-12)

    q0 = Rotation.from_euler("xyz", [20.0, -10.0, 35.0], degrees=True)
    jitter = Rotation.from_rotvec(rng.uniform(-1.0, 1.0, size=(90, 3)) * np.radians(0.05))
    q_still = (q0 * jitter).as_quat(scalar_first=True)
    so3 = CausalSO3Filter(1.8, 10.0, 10.0, deadzone_rad=(np.radians(0.25), np.radians(0.75)))
    q_out = np.stack([so3.step(q, dt) for q in q_still])
    np.testing.assert_array_equal(q_out[1:], np.broadcast_to(q_out[0], q_out[1:].shape))
    turning = (q0 * Rotation.from_rotvec(np.outer(np.arange(1, 61) * dt, [0.0, 0.0, 2.0]))).as_quat(scalar_first=True)
    so3_plain = CausalSO3Filter(1.8, 10.0, 10.0)
    so3_plain.reset(q_out[-1])
    so3.reset(q_out[-1])
    gap = [_geodesic_deg(so3.step(q, dt), so3_plain.step(q, dt)) for q in turning]
    assert max(gap) <= 0.75 + 1e-9 and max(gap[-20:]) < 1e-9


def _spin(axis: np.ndarray, rate_rad_s: float, n_steps: int, dt: float) -> np.ndarray:
    q0 = Rotation.from_euler("xyz", [20.0, -35.0, 50.0], degrees=True)
    return np.stack(
        [(q0 * Rotation.from_rotvec(axis * rate_rad_s * t * dt)).as_quat(scalar_first=True) for t in range(n_steps)]
    )


@pytest.mark.parametrize("split", [1, 7, 19, 35])
def test_kalman_filters_are_strictly_causal(split: int) -> None:
    rng = np.random.default_rng(42 + split)
    n_steps, dt = 45, 1.0 / 30.0
    pos_a = rng.normal(scale=0.05, size=(n_steps, 4, 3))
    pos_b = pos_a.copy()
    pos_b[split:] = rng.normal(loc=0.5, scale=0.3, size=pos_b[split:].shape)
    quat_a = Rotation.random(n_steps * 4, random_state=rng).as_quat(scalar_first=True).reshape(n_steps, 4, 4)
    quat_b = quat_a.copy()
    quat_b[split:] = (
        Rotation.random((n_steps - split) * 4, random_state=rng).as_quat(scalar_first=True).reshape(-1, 4, 4)
    )

    for make, seq_a, seq_b in (
        (CausalCVKalmanFilter, pos_a, pos_b),
        (CausalSO3ESKF, quat_a, quat_b),
        (CausalSE3KalmanFilter, np.concatenate([pos_a, quat_a], -1), np.concatenate([pos_b, quat_b], -1)),
        (
            lambda: CausalSE3KalmanFilter(
                pos_deadzone=(0.001, 0.003), rot_deadzone_rad=(np.radians(0.25), np.radians(0.75))
            ),
            np.concatenate([pos_a, quat_a], -1),
            np.concatenate([pos_b, quat_b], -1),
        ),
    ):
        filt = make()
        step = filt.step_array if isinstance(filt, CausalSE3KalmanFilter) else filt.step
        out_a = np.stack([step(seq_a[t], dt) for t in range(n_steps)])
        filt.reset()
        out_b = np.stack([step(seq_b[t], dt) for t in range(n_steps)])
        np.testing.assert_array_equal(out_a[:split], out_b[:split])
        filt.reset()
        np.testing.assert_array_equal(out_a, np.stack([step(seq_a[t], dt) for t in range(n_steps)]))


def test_kalman_tracks_ramps_and_spins_without_steady_state_lag() -> None:
    rng = np.random.default_rng(3)
    dts = rng.uniform(1.0 / 60.0, 1.0 / 20.0, size=120)
    times = np.cumsum(dts)
    vel = np.array([1.2, -0.4, 0.3])
    ramp = np.array([0.1, 0.2, 0.9]) + times[:, None] * vel
    kf, euro = CausalCVKalmanFilter(), OneEuroFilter(1.8, 25.0, 10.0)
    out_kf = np.stack([kf.step(ramp[t], float(dts[t])) for t in range(len(dts))])
    out_euro = np.stack([euro.step(ramp[t], float(dts[t])) for t in range(len(dts))])
    assert np.max(np.abs(out_kf[30:] - ramp[30:])) < 1e-9
    np.testing.assert_allclose(kf.velocity, vel, atol=1e-8)
    assert np.min(np.linalg.norm(out_euro[30:] - ramp[30:], axis=-1)) > 1e-3

    dt = 1.0 / 30.0
    axis = np.array([0.3, -0.8, 0.52]) / np.linalg.norm([0.3, -0.8, 0.52])
    spin = _spin(axis, 9.0, 120, dt)
    eskf = CausalSO3ESKF()
    out = np.stack([eskf.step(spin[t] * (-1.0 if t % 3 == 0 else 1.0), dt) for t in range(len(spin))])
    assert max(_geodesic_deg(out[t], spin[t]) for t in range(30, len(spin))) < 1e-6
    assert eskf.angular_velocity is not None
    np.testing.assert_allclose(np.linalg.norm(eskf.angular_velocity), 9.0, atol=1e-6)
    dots = np.sum(out[1:] * out[:-1], axis=-1)
    assert np.all(dots > 0.0)

    pose = CausalSE3KalmanFilter()
    still = np.r_[0.3, -0.1, 1.1, spin[0]]
    for _ in range(50):
        np.testing.assert_array_equal(pose.step_array(still, dt), np.r_[still[:3], spin[0] / np.linalg.norm(spin[0])])


def test_kalman_rejects_spikes_and_flips_resyncs_and_supports_deadzone() -> None:
    rng = np.random.default_rng(42)
    dt, n = 1.0 / 30.0, 150
    p_true = np.array([0.4, -0.2, 1.0]) + np.sin(np.arange(n) * dt * 2.0)[:, None] * np.array([0.15, 0.05, 0.1])
    q_true = _spin(np.array([0.0, 0.0, 1.0]), 1.5, n, dt)
    p_in = p_true + rng.normal(0.0, 0.003, size=p_true.shape)
    q_in = q_true.copy()
    for t0, length in ((40, 1), (70, 2), (100, 2)):
        flip = Rotation.from_rotvec(np.pi * np.array([0.6, 0.0, 0.8]))
        for t in range(t0, t0 + length):
            p_in[t] += np.array([0.2, 0.0, 0.0])
            q_in[t] = (flip * Rotation.from_quat(q_in[t], scalar_first=True)).as_quat(scalar_first=True)

    se3 = CausalSE3KalmanFilter()
    out = np.stack([se3.step_array(np.r_[p_in[t], q_in[t]], dt) for t in range(n)])
    assert np.linalg.norm(out[10:, :3] - p_true[10:], axis=-1).max() < 0.02
    assert max(_geodesic_deg(out[t, 3:], q_true[t]) for t in range(10, n)) < 3.0

    # Persistent teleport triggers resync and reports resynced=True.
    jump = p_true + rng.normal(0.0, 0.003, size=p_true.shape)
    jump[80:] += np.array([0.5, 0.0, 0.0])
    kf = CausalCVKalmanFilter()
    saw_resync = False
    outs = []
    for t in range(n):
        outs.append(kf.step(jump[t], dt))
        if t >= 80 and bool(np.any(kf.resynced)):
            saw_resync = True
    o = np.stack(outs)
    truth = p_true + np.where(np.arange(n)[:, None] >= 80, np.array([0.5, 0.0, 0.0]), 0.0)
    assert saw_resync
    assert np.linalg.norm(o[90:] - truth[90:], axis=-1).max() < 0.015

    # Hybrid deadzone on Kalman holds stationary micro-tremor without biasing internal velocity.
    still = np.array([0.2, 0.1, 0.9]) + rng.uniform(-0.0005, 0.0005, size=(60, 3))
    kf_dz = CausalCVKalmanFilter(deadzone=(0.001, 0.003))
    out_still = np.stack([kf_dz.step(x, dt) for x in still])
    assert float(np.max(np.linalg.norm(np.diff(out_still, axis=0), axis=-1))) == 0.0


def test_filter_options_are_off_by_default_and_presets_validate() -> None:
    loco = load_locomotion_teleop_config("unitree_g1", mode="five_point", human_model="soma")
    assert not loco.input_pos_isotropic and loco.input_pos_gate_m is None and loco.input_kalman is None
    assert loco.input_pos_deadzone_m is None and loco.input_rot_deadzone_rad is None
    dex = load_dexterous_teleop_config("sharpa_wave")
    assert not dex.input_kp_isotropic and dex.input_kp_gate_m is None and not dex.input_kp_palm_local
    assert dex.input_kp_deadzone_m is None and dex.wrist_rot_deadzone_rad is None and dex.input_kalman is None
    assert dex.vel_cap_wrist_rad_s == 25.0

    assert (
        loco.replace(**ROBUST_LOCOMOTION_INPUT_FILTER).input_pos_gate_m
        == ROBUST_LOCOMOTION_INPUT_FILTER["input_pos_gate_m"]
    )
    assert loco.replace(**HYBRID_LOCOMOTION_INPUT_FILTER).input_kalman is not None
    assert dex.replace(**ROBUST_DEXTEROUS_INPUT_FILTER).input_kp_isotropic
    assert dex.replace(**HYBRID_DEXTEROUS_INPUT_FILTER).input_kalman == HAND_KEYPOINT_KALMAN
    assert dex.replace(**HYBRID_DEXTEROUS_INPUT_FILTER).input_kp_palm_local

    with pytest.raises(ValueError):
        loco.replace(input_pos_deadzone_m=(0.006, 0.002))
    with pytest.raises(ValueError):
        dex.replace(input_kp_gate_m=0.0)
    with pytest.raises(ValueError):
        dex.replace(vel_cap_wrist_rad_s=0.0)
    with pytest.raises(ValueError):
        SE3KalmanParams(pos_meas_std=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(isotropic=True).step(np.float64(1.0), 0.01)
    with pytest.raises(ValueError):
        CausalPositionGate(0.1, hold_s=-1.0)
