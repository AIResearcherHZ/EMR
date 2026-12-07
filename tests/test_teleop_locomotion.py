"""Comprehensive tests for streaming humanoid teleoperation (loco-tele)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.eval.robot_model import MjRobotModel
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, canonical_rotation
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult
from extreme_motion_retargeting.tasks.teleop import (
    HYBRID_LOCOMOTION_INPUT_FILTER,
    ROBUST_LOCOMOTION_INPUT_FILTER,
    SHIPPED_LOCOMOTION_ROBOTS,
    FivePointFrame,
    FourPointFrame,
    FullBodyFrame,
    LocomotionTeleopConfig,
    LocomotionTeleopRetargeter,
    Pose,
    SE3KalmanParams,
    TeleopMode,
    load_locomotion_teleop_config,
)
from extreme_motion_retargeting.tasks.teleop.locomotion import NullspacePostureTask

_REST_SMPLX: dict[str, tuple[float, float, float]] = {
    "pelvis": (0.0, 0.92, 0.0),
    "spine1": (0.0, 1.04, 0.0),
    "spine3": (0.0, 1.24, 0.0),
    "left_hip": (0.09, 0.85, 0.0),
    "left_knee": (0.095, 0.46, 0.0),
    "left_ankle": (0.095, 0.08, -0.01),
    "left_foot": (0.095, 0.02, 0.11),
    "left_shoulder": (0.17, 1.38, 0.0),
    "left_elbow": (0.43, 1.38, 0.0),
    "left_wrist": (0.67, 1.38, 0.0),
}

_PARENT_SMPLX: dict[str, str | None] = {
    "pelvis": None,
    "spine1": "pelvis",
    "spine3": "spine1",
    "left_hip": "pelvis",
    "left_knee": "left_hip",
    "left_ankle": "left_knee",
    "left_foot": "left_ankle",
    "left_shoulder": "spine3",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
}


def _has_robot_urdf(robot: str) -> bool:
    cfg = load_locomotion_teleop_config(robot, mode="five_point", human_model="smplx")
    return cfg.robot_config.urdf_path.is_file()


needs_g1 = pytest.mark.skipif(
    not (paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf").is_file(),
    reason="Unitree G1 assets not fetched",
)


def _build_skeleton() -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    names: list[str] = []
    rest: list[tuple[float, float, float]] = []
    parent_names: list[str | None] = []
    for key, coords in _REST_SMPLX.items():
        sides = (key, key.replace("left_", "right_")) if key.startswith("left_") else (key,)
        for side in sides:
            names.append(side)
            x, y, z = coords
            rest.append((-x if side.startswith("right_") else x, y, z))
            par = _PARENT_SMPLX[key]
            parent_names.append(
                None if par is None else (par.replace("left_", "right_") if side.startswith("right_") else par)
            )
    idx = {n: i for i, n in enumerate(names)}
    parents = np.array([-1 if p is None else idx[p] for p in parent_names], dtype=np.int64)
    return tuple(names), parents, np.asarray(rest, dtype=np.float64)


def _articulated_smplx_motion(
    num_frames: int = 36,
    *,
    fps: float = 60.0,
    squat_depth: float = 0.14,
    reach_amp: float = 0.55,
    wrist_rot_deg: float = 32.0,
    ankle_rot_deg: float = 12.0,
    bow_deg: float = 0.0,
) -> HumanMotion:
    names, parents, rest = _build_skeleton()
    pos = np.zeros((num_frames, len(names), 3), dtype=np.float64)
    rot = np.zeros((num_frames, len(names), 3, 3), dtype=np.float64)
    idx = {n: i for i, n in enumerate(names)}

    l_thigh = float(np.linalg.norm(rest[idx["left_knee"]] - rest[idx["left_hip"]]))
    l_shank = float(np.linalg.norm(rest[idx["left_ankle"]] - rest[idx["left_knee"]]))
    total_leg = l_thigh + l_shank

    for k in range(num_frames):
        phase = k / max(num_frames - 1, 1)
        envelope = float(np.sin(np.pi * min(phase * 1.25, 1.0)) ** 2)
        wave = float(np.sin(2.0 * np.pi * phase))

        drop = squat_depth * envelope
        target_leg = np.clip(total_leg - drop, 0.55 * total_leg, total_leg - 1e-6)
        cos_knee = np.clip(
            (l_thigh**2 + l_shank**2 - target_leg**2) / (2.0 * l_thigh * l_shank),
            -1.0,
            1.0,
        )
        knee_flex = float(np.pi - np.arccos(cos_knee))
        hip_flex = 0.5 * knee_flex
        tilt_rad = np.radians(ankle_rot_deg) * max(0.0, wave)
        ankle_pitch = (hip_flex - knee_flex) - tilt_rad

        bow_rad = np.radians(bow_deg) * envelope
        local = {n: np.eye(3, dtype=np.float64) for n in names}
        local["pelvis"] = Rotation.from_euler("xyz", [0.25 * bow_rad, 0.06 * wave, 0.0]).as_matrix()
        local["spine1"] = Rotation.from_euler("x", 0.35 * bow_rad).as_matrix()
        local["spine3"] = Rotation.from_euler("xyz", [0.40 * bow_rad, 0.12 * wave, 0.0]).as_matrix()

        local["left_hip"] = Rotation.from_euler("x", -hip_flex).as_matrix()
        local["right_hip"] = Rotation.from_euler("x", -hip_flex).as_matrix()
        local["left_knee"] = Rotation.from_euler("x", knee_flex).as_matrix()
        local["right_knee"] = Rotation.from_euler("x", knee_flex).as_matrix()
        local["left_ankle"] = Rotation.from_euler("xyz", [ankle_pitch, 0.0, 0.06 * wave]).as_matrix()
        local["right_ankle"] = Rotation.from_euler("xyz", [ankle_pitch, 0.0, -0.06 * wave]).as_matrix()

        l_pitch = -reach_amp * envelope - 0.18 * wave
        r_pitch = -reach_amp * envelope + 0.18 * wave
        local["left_shoulder"] = (
            canonical_rotation("z-75")
            @ Rotation.from_euler("xyz", [l_pitch, 0.28 * envelope, 0.22 * wave]).as_matrix()
        )
        local["right_shoulder"] = (
            canonical_rotation("z75")
            @ Rotation.from_euler("xyz", [r_pitch, -0.28 * envelope, -0.22 * wave]).as_matrix()
        )
        local["left_elbow"] = canonical_rotation("y-65") @ Rotation.from_euler("y", -0.35 * envelope).as_matrix()
        local["right_elbow"] = canonical_rotation("y65") @ Rotation.from_euler("y", 0.35 * envelope).as_matrix()

        w_rad = np.radians(wrist_rot_deg)
        local["left_wrist"] = Rotation.from_euler(
            "xyz", [w_rad * envelope, 0.6 * w_rad * wave, -0.5 * w_rad * envelope]
        ).as_matrix()
        local["right_wrist"] = Rotation.from_euler(
            "xyz", [w_rad * envelope, -0.6 * w_rad * wave, 0.5 * w_rad * envelope]
        ).as_matrix()

        g_rot: dict[str, np.ndarray] = {}
        g_pos: dict[str, np.ndarray] = {}
        for i, n in enumerate(names):
            if parents[i] < 0:
                g_rot[n] = SMPLX_TO_WORLD @ local[n]
                g_pos[n] = SMPLX_TO_WORLD @ rest[i]
            else:
                par = names[parents[i]]
                g_rot[n] = g_rot[par] @ local[n]
                g_pos[n] = g_pos[par] + g_rot[par] @ (rest[i] - rest[parents[i]])
            pos[k, i] = g_pos[n]
            rot[k, i] = g_rot[n]

        foot_shift_l = pos[k, idx["left_ankle"]] - (SMPLX_TO_WORLD @ rest[idx["left_ankle"]])
        foot_shift_r = pos[k, idx["right_ankle"]] - (SMPLX_TO_WORLD @ rest[idx["right_ankle"]])
        stance_anchor = 0.5 * (foot_shift_l + foot_shift_r)
        pos[k, :, :] -= stance_anchor[None, :]
        pos[k, :, 0] += 0.04 * phase

    return HumanMotion(
        "smplx",
        fps,
        names,
        parents,
        pos,
        rot,
        rest,
        rest_up=(0.0, 1.0, 0.0),
        rest_ground=0.0,
        meta={"source": "synthetic_teleop"},
    )


def _mutate_full_frames(frames: list[FullBodyFrame], split: int) -> list[FullBodyFrame]:
    rng = np.random.default_rng(1234)
    out = list(frames[:split])
    flip = Rotation.from_euler("zyx", [155.0, -70.0, 130.0], degrees=True)
    for k in range(split, len(frames)):
        mutated: dict[str, Pose] = {}
        for name, pose in frames[k].joints.items():
            jump = rng.normal(loc=15.0, scale=4.0, size=3)
            q_rot = (flip * Rotation.from_quat(pose.quat_wxyz, scalar_first=True)).as_quat(scalar_first=True)
            mutated[name] = Pose(pose.pos + jump, q_rot)
        out.append(FullBodyFrame(mutated, timestamp=frames[k].timestamp))
    return out


def _mutate_five_point_frames(frames: list[FivePointFrame], split: int) -> list[FivePointFrame]:
    rng = np.random.default_rng(5678)
    out = list(frames[:split])
    flip = Rotation.from_euler("zyx", [-140.0, 65.0, -110.0], degrees=True)

    def wild_pose(p: Pose) -> Pose:
        q_rot = (flip * Rotation.from_quat(p.quat_wxyz, scalar_first=True)).as_quat(scalar_first=True)
        return Pose(p.pos + rng.normal(loc=-20.0, scale=5.0, size=3), q_rot)

    for k in range(split, len(frames)):
        f = frames[k]
        r_rot = (flip * Rotation.from_quat(f.root_rot, scalar_first=True)).as_quat(scalar_first=True)
        r_pos = None if f.root_pos is None else (f.root_pos + np.array([25.0, -18.0, 12.0]))
        out.append(
            FivePointFrame(
                left_hand=wild_pose(f.left_hand),
                right_hand=wild_pose(f.right_hand),
                left_foot=wild_pose(f.left_foot),
                right_foot=wild_pose(f.right_foot),
                chest=wild_pose(f.chest),
                root_rot=r_rot,
                root_pos=r_pos,
                timestamp=f.timestamp,
            )
        )
    return out


@needs_g1
@pytest.mark.parametrize(
    "mode,include_root_pos",
    [
        ("full", True),
        ("five_point", True),
        ("five_point", False),
    ],
)
def test_strict_causality_full_and_five_point(mode: TeleopMode, include_root_pos: bool) -> None:
    motion = _articulated_smplx_motion(30, fps=60.0)
    split = 12
    retargeter = LocomotionTeleopRetargeter("unitree_g1", mode=mode, human_model="smplx")
    retargeter.calibrate_from_frame(
        FullBodyFrame.from_motion(motion, 0)
        if mode == "full"
        else FivePointFrame.from_motion(motion, 0, include_root_pos=include_root_pos),
        floor_z=0.0,
    )
    retargeter.warmup()

    if mode == "full":
        fb_a = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
        stream_a: list[FullBodyFrame | FivePointFrame] = list(fb_a)
        stream_b: list[FullBodyFrame | FivePointFrame] = list(_mutate_full_frames(fb_a, split))
    else:
        fp_a = [
            FivePointFrame.from_motion(motion, t, include_root_pos=include_root_pos)
            for t in range(motion.num_frames)
        ]
        stream_a = list(fp_a)
        stream_b = list(_mutate_five_point_frames(fp_a, split))

    retargeter.reset()
    res_a = [retargeter.step(f) for f in stream_a]

    retargeter.reset()
    res_b = [retargeter.step(f) for f in stream_b]

    for t in range(split):
        np.testing.assert_allclose(res_a[t].q, res_b[t].q, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(res_a[t].joint_vel, res_b[t].joint_vel, atol=0.0, rtol=0.0)
        for key in ("left_hand", "right_hand", "left_foot", "right_foot"):
            assert res_a[t].ee_pos_error_m[key] == res_b[t].ee_pos_error_m[key]
            assert res_a[t].ee_rot_error_deg[key] == res_b[t].ee_rot_error_deg[key]

    assert not np.allclose(res_a[-1].q, res_b[-1].q)


@needs_g1
@pytest.mark.parametrize("mode", ["full", "five_point"])
def test_ee_pos_and_ee_rot_strengthening_beats_weak_offline_weights(mode: TeleopMode) -> None:
    motion = _articulated_smplx_motion(
        45,
        fps=60.0,
        squat_depth=0.14,
        reach_amp=0.60,
        wrist_rot_deg=35.0,
        ankle_rot_deg=14.0,
    )
    strong_cfg = LocomotionTeleopConfig.from_robot("unitree_g1", mode=mode, human_model="smplx")
    weak_cfg = strong_cfg.replace(
        ee_pos_weight=10.0,
        ee_rot_weight=10.0,
        foot_pos_weight=100.0,
        limb_rot_weight_scale=1.0,
        ee_damping_scale=1.0,
        limb_damping_scale=1.0,
        substeps=1,
        gain=20.0,
        nullspace_posture=False,
        workspace_clamp=False,
        joint_accel_limit=None,
    )

    strong = LocomotionTeleopRetargeter("unitree_g1", config=strong_cfg)
    weak = LocomotionTeleopRetargeter("unitree_g1", config=weak_cfg)
    strong.calibrate_from_motion(motion)
    weak.calibrate_from_motion(motion)

    frames: list[FullBodyFrame | FivePointFrame] = (
        [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
        if mode == "full"
        else [FivePointFrame.from_motion(motion, t, include_root_pos=True) for t in range(motion.num_frames)]
    )

    strong.reset()
    weak.reset()
    strong_steps = [strong.step(f) for f in frames]
    weak_steps = [weak.step(f) for f in frames]

    eval_slice = slice(5, None)
    strong_hand_pos = float(
        np.mean(
            [
                0.5 * (r.ee_pos_error_m["left_hand"] + r.ee_pos_error_m["right_hand"])
                for r in strong_steps[eval_slice]
            ]
        )
    )
    weak_hand_pos = float(
        np.mean(
            [
                0.5 * (r.ee_pos_error_m["left_hand"] + r.ee_pos_error_m["right_hand"])
                for r in weak_steps[eval_slice]
            ]
        )
    )

    ee_keys = ("left_hand", "right_hand", "left_foot", "right_foot")
    strong_ee_rot = float(
        np.mean([[r.ee_rot_error_deg[k] for k in ee_keys] for r in strong_steps[eval_slice]])
    )
    weak_ee_rot = float(
        np.mean([[r.ee_rot_error_deg[k] for k in ee_keys] for r in weak_steps[eval_slice]])
    )

    assert strong_hand_pos < 0.020, f"strong hand pos error {strong_hand_pos:.4f} m >= 0.020 m"
    assert weak_hand_pos / max(strong_hand_pos, 1e-9) >= 3.0, (
        f"expected >= 3.0x hand pos improvement, got {weak_hand_pos:.4f} m -> {strong_hand_pos:.4f} m"
    )
    assert strong_ee_rot < 5.0, f"strong EE rot error {strong_ee_rot:.2f} deg >= 5.0 deg"
    assert weak_ee_rot / max(strong_ee_rot, 1e-9) >= 2.5, (
        f"expected >= 2.5x EE rot improvement, got {weak_ee_rot:.2f} deg -> {strong_ee_rot:.2f} deg"
    )


@needs_g1
def test_nullspace_posture_task_exerts_zero_pull_on_hands_and_feet() -> None:
    cfg_null = LocomotionTeleopConfig.from_robot(
        "unitree_g1",
        mode="five_point",
        human_model="smplx",
        posture_weight=40.0,
        nullspace_posture=True,
    )
    cfg_full_post = cfg_null.replace(nullspace_posture=False)
    ret_null = LocomotionTeleopRetargeter("unitree_g1", config=cfg_null)
    ret_full = LocomotionTeleopRetargeter("unitree_g1", config=cfg_full_post)
    assert isinstance(NullspacePostureTask, type)

    motion = _articulated_smplx_motion(25, squat_depth=0.14, reach_amp=0.50, wrist_rot_deg=30.0)
    ret_null.calibrate_from_motion(motion)
    ret_full.calibrate_from_motion(motion)
    frames = [FivePointFrame.from_motion(motion, t, include_root_pos=True) for t in range(motion.num_frames)]

    steps_null = [ret_null.step(f) for f in frames]
    steps_full = [ret_full.step(f) for f in frames]

    err_null = float(
        np.mean(
            [
                0.5 * (r.ee_pos_error_m["left_hand"] + r.ee_pos_error_m["right_hand"])
                for r in steps_null[6:]
            ]
        )
    )
    err_full = float(
        np.mean(
            [
                0.5 * (r.ee_pos_error_m["left_hand"] + r.ee_pos_error_m["right_hand"])
                for r in steps_full[6:]
            ]
        )
    )
    assert err_null < 0.015
    assert err_null < 0.5 * err_full


@needs_g1
def test_five_point_without_root_pos_standing_squat_and_bow() -> None:
    retargeter = LocomotionTeleopRetargeter("unitree_g1", mode="five_point", human_model="smplx")

    base_lf = Pose(np.array([0.0, 0.11, 0.036]), np.array([1.0, 0.0, 0.0, 0.0]))
    base_rf = Pose(np.array([0.0, -0.11, 0.036]), np.array([1.0, 0.0, 0.0, 0.0]))
    smplx_id = Pose.from_matrix(SMPLX_TO_WORLD, np.zeros(3)).quat_wxyz

    def make_tracker_frame(
        chest_pos: np.ndarray,
        chest_pitch_deg: float,
        root_pitch_deg: float,
        hand_pos_l: np.ndarray,
        hand_pos_r: np.ndarray,
        ts: float,
    ) -> FivePointFrame:
        r_chest = Rotation.from_euler("y", chest_pitch_deg, degrees=True).as_matrix() @ SMPLX_TO_WORLD
        r_root = Rotation.from_euler("y", root_pitch_deg, degrees=True).as_matrix() @ SMPLX_TO_WORLD
        r_lh = SMPLX_TO_WORLD @ canonical_rotation("z-80,y-75")
        r_rh = SMPLX_TO_WORLD @ canonical_rotation("z80,y75")
        return FivePointFrame(
            left_hand=Pose.from_matrix(r_lh, hand_pos_l),
            right_hand=Pose.from_matrix(r_rh, hand_pos_r),
            left_foot= Pose(base_lf.pos, smplx_id),
            right_foot=Pose(base_rf.pos, smplx_id),
            chest=Pose.from_matrix(r_chest, chest_pos),
            root_rot=Pose.from_matrix(r_root, np.zeros(3)).quat_wxyz,
            root_pos=None,
            timestamp=ts,
        )

    stand_chest_z = 0.84
    stand_frame = make_tracker_frame(
        np.array([0.0, 0.0, stand_chest_z]),
        0.0,
        0.0,
        np.array([0.24, 0.22, 0.82]),
        np.array([0.24, -0.22, 0.82]),
        0.0,
    )

    dt = 1.0 / 60.0
    stand_results = [
        retargeter.step(
            make_tracker_frame(
                np.array([0.0, 0.0, stand_chest_z]),
                0.0,
                0.0,
                np.array([0.24, 0.22, 0.82]),
                np.array([0.24, -0.22, 0.82]),
                k * dt,
            )
        )
        for k in range(15)
    ]
    z_stand = float(stand_results[-1].root_pos[2])

    squat_results = []
    for k in range(20):
        s = (k + 1) / 20.0
        drop = 0.25 * s
        squat_results.append(
            retargeter.step(
                make_tracker_frame(
                    np.array([0.02 * s, 0.0, stand_chest_z - drop]),
                    8.0 * s,
                    4.0 * s,
                    np.array([0.26, 0.22, 0.82 - drop]),
                    np.array([0.26, -0.22, 0.82 - drop]),
                    (15 + k) * dt,
                )
            )
        )
    z_squat = float(squat_results[-1].root_pos[2])

    for k in range(15):
        s = 1.0 - (k + 1) / 15.0
        drop = 0.25 * s
        retargeter.step(
            make_tracker_frame(
                np.array([0.02 * s, 0.0, stand_chest_z - drop]),
                8.0 * s,
                4.0 * s,
                np.array([0.24 + 0.02 * s, 0.22, 0.82 - drop]),
                np.array([0.24 + 0.02 * s, -0.22, 0.82 - drop]),
                (35 + k) * dt,
            )
        )

    spine_h = 0.15
    bow_results = []
    for k in range(20):
        s = (k + 1) / 20.0
        pitch_deg = 35.0 * s
        pitch_rad = np.radians(pitch_deg)
        chest_bow = np.array(
            [
                spine_h * np.sin(pitch_rad),
                0.0,
                (stand_chest_z - spine_h) + spine_h * np.cos(pitch_rad),
            ]
        )
        bow_results.append(
            retargeter.step(
                make_tracker_frame(
                    chest_bow,
                    pitch_deg,
                    0.25 * pitch_deg,
                    np.array([0.30, 0.22, 0.74]),
                    np.array([0.30, -0.22, 0.74]),
                    (50 + k) * dt,
                )
            )
        )

    all_steps = [*stand_results, *squat_results, *bow_results]
    assert stand_frame.root_pos is None
    for res in all_steps:
        assert np.all(np.isfinite(res.q))
        np.testing.assert_allclose(np.linalg.norm(res.root_quat_wxyz), 1.0, atol=1e-9)
        assert res.ee_poses["left_foot"].pos[2] >= -0.005
        assert res.ee_poses["right_foot"].pos[2] >= -0.005

    assert z_stand - z_squat > 0.14, f"expected pelvis to drop during 0.25 m squat: {z_stand:.3f} -> {z_squat:.3f}"
    bow_pelvis_x = float(bow_results[-1].root_pos[0])
    assert abs(bow_pelvis_x) < 0.08, f"pelvis drifted off balance during torso bow: x={bow_pelvis_x:.3f} m"
    assert bow_results[-1].ee_pos_error_m["left_hand"] < 0.025
    assert bow_results[-1].ee_pos_error_m["right_hand"] < 0.025


@pytest.mark.parametrize("robot", SHIPPED_LOCOMOTION_ROBOTS)
def test_all_shipped_humanoids_smoke_limits_and_zero_recompilation(robot: str) -> None:
    if not _has_robot_urdf(robot):
        pytest.skip(f"{robot} URDF assets not fetched")

    motion = _articulated_smplx_motion(16, fps=60.0, squat_depth=0.08, reach_amp=0.45, wrist_rot_deg=20.0)
    retargeter = LocomotionTeleopRetargeter(robot, mode="five_point", human_model="smplx")
    cal = retargeter.calibrate_from_motion(motion)
    assert cal.leg_scale > 0.0 and cal.upper_scale > 0.0

    compile_s = retargeter.warmup()
    assert compile_s >= 0.0
    compiled_count_after_warmup = retargeter.compiled_cache_size
    assert compiled_count_after_warmup == 1

    frames_no_root = [FivePointFrame.from_motion(motion, t, include_root_pos=False) for t in range(8)]
    frames_with_root = [FivePointFrame.from_motion(motion, t, include_root_pos=True) for t in range(8, 16)]

    retargeter.reset()
    step_outputs = []
    for idx, frame in enumerate([*frames_no_root, *frames_with_root]):
        dt_var = (1.0 / 60.0) if idx % 2 == 0 else (1.0 / 50.0)
        step_outputs.append(retargeter.step(frame, dt=dt_var))

    assert retargeter.compiled_cache_size == compiled_count_after_warmup

    q_traj = np.stack([s.q for s in step_outputs])
    assert np.all(np.isfinite(q_traj))
    joints = q_traj[:, 7:]
    q_min, q_max = retargeter.joint_limits
    assert float(np.max(q_min - joints)) < 1e-5
    assert float(np.max(joints - q_max)) < 1e-5

    stream_res = retargeter.retarget_stream(frames_with_root)
    assert isinstance(stream_res, LocomotionResult)
    assert stream_res.robot == robot
    assert stream_res.num_frames == len(frames_with_root)

    # Robots without a hand frame offline (K1: no wrist link; N1: its wrist yaw sits mid-forearm) track the hand at
    # the end-effector offset of the end effector's parent link.
    hand_offset = {"booster_k1": 0.17, "fourier_n1": 0.0845}.get(robot)
    if hand_offset is not None:
        hand_specs = [*retargeter.config.frames_by_role("left_hand"), *retargeter.config.frames_by_role("right_hand")]
        assert all(np.linalg.norm(s.local_offset) == pytest.approx(hand_offset) for s in hand_specs)
        final_step = step_outputs[-1]
        assert final_step.ee_pos_error_m["left_hand"] < 0.025
        assert final_step.ee_pos_error_m["right_hand"] < 0.025


@needs_g1
@pytest.mark.parametrize("mode,include_root_pos", [("full", True), ("five_point", True), ("five_point", False)])
def test_realtime_cpu_latency_unitree_g1(mode: TeleopMode, include_root_pos: bool) -> None:
    motion = _articulated_smplx_motion(50, fps=60.0)
    retargeter = LocomotionTeleopRetargeter("unitree_g1", mode=mode, human_model="smplx")
    frames = _stream(motion, mode, include_root_pos)
    _calibrate(retargeter, motion, mode, include_root_pos)
    compile_s = retargeter.warmup()
    assert compile_s > 0.0

    retargeter.reset()
    for frame in frames:
        retargeter.step(frame)

    stats = retargeter.latency_stats()
    assert stats.count == 50
    assert stats.compile_s == pytest.approx(compile_s)
    assert stats.p50_ms < 15.0, f"expected p50_ms < 15.0 ms (>65 Hz), got {stats.p50_ms:.2f} ms ({stats.hz:.1f} Hz)"
    assert stats.hz > 65.0


_G1_RETARGETERS: dict[str, LocomotionTeleopRetargeter] = {}


def _g1_retargeter(mode: TeleopMode) -> LocomotionTeleopRetargeter:
    if mode not in _G1_RETARGETERS:
        _G1_RETARGETERS[mode] = LocomotionTeleopRetargeter("unitree_g1", mode=mode, human_model="smplx")
    return _G1_RETARGETERS[mode]


@pytest.fixture(scope="module")
def g1_checker() -> LocomotionRetargeter:
    return LocomotionRetargeter("unitree_g1", human_model="smplx")


def _stream(
    motion: HumanMotion, mode: TeleopMode, include_root_pos: bool
) -> list[FullBodyFrame | FivePointFrame | FourPointFrame]:
    if mode == "full":
        return [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "four_point":
        return [
            FourPointFrame.from_motion(motion, t, include_root_rot=include_root_pos, include_root_pos=include_root_pos)
            for t in range(motion.num_frames)
        ]
    return [FivePointFrame.from_motion(motion, t, include_root_pos=include_root_pos) for t in range(motion.num_frames)]


def _calibrate(
    retargeter: LocomotionTeleopRetargeter, motion: HumanMotion, mode: TeleopMode, include_root_pos: bool
) -> None:
    if mode == "five_point" and not include_root_pos:
        retargeter.calibrate_from_frame(FivePointFrame.from_motion(motion, 0), floor_z=0.0)
    elif mode == "four_point" and not include_root_pos:
        retargeter.calibrate_from_frame(FourPointFrame.from_motion(motion, 0), floor_z=0.0)
    else:
        retargeter.calibrate_from_motion(motion)


def _assert_safe(retargeter: LocomotionTeleopRetargeter, steps: list, checker: LocomotionRetargeter) -> np.ndarray:
    q = np.stack([s.q for s in steps])
    assert np.all(np.isfinite(q))
    q_min, q_max = retargeter.joint_limits
    assert float(np.max(q_min - q[:, 7:])) < 1e-5
    assert float(np.max(q[:, 7:] - q_max)) < 1e-5
    vel = np.stack([s.joint_vel for s in steps])
    assert float(np.max(np.abs(vel) / retargeter._v_max)) <= 1.001
    sanity = checker.sanity(q)
    assert sanity["sphere_bottom_min"] >= -1e-3, f"floor penetration {1e3 * sanity['sphere_bottom_min']:.2f} mm"
    assert sanity["self_collision_min_dist"] >= -1e-3, (
        f"self-collision penetration {1e3 * sanity['self_collision_min_dist']:.2f} mm"
    )
    return q


def _shift(pose: Pose, delta: np.ndarray) -> Pose:
    return Pose(pose.pos + delta, pose.quat_wxyz)


def _edit_frame(
    frame: FullBodyFrame | FivePointFrame | FourPointFrame,
    *,
    left_foot_dz: float = 0.0,
    right_hand_pos: np.ndarray | None = None,
    right_hand_turn: Rotation | None = None,
) -> FullBodyFrame | FivePointFrame | FourPointFrame:
    if isinstance(frame, FullBodyFrame):
        joints = dict(frame.joints)
        for name in ("left_ankle", "left_foot"):
            joints[name] = _shift(joints[name], np.array([0.0, 0.0, left_foot_dz]))
        wrist = joints["right_wrist"]
        if right_hand_pos is not None:
            wrist = Pose(right_hand_pos, wrist.quat_wxyz)
        if right_hand_turn is not None:
            turned = Rotation.from_quat(wrist.quat_wxyz, scalar_first=True) * right_hand_turn
            wrist = Pose(wrist.pos, turned.as_quat(scalar_first=True))
        joints["right_wrist"] = wrist
        return FullBodyFrame(joints, timestamp=frame.timestamp)
    hand = frame.right_hand
    if right_hand_pos is not None:
        hand = Pose(right_hand_pos, hand.quat_wxyz)
    if right_hand_turn is not None:
        turned = Rotation.from_quat(hand.quat_wxyz, scalar_first=True) * right_hand_turn
        hand = Pose(hand.pos, turned.as_quat(scalar_first=True))
    return dataclasses.replace(
        frame, left_foot=_shift(frame.left_foot, np.array([0.0, 0.0, left_foot_dz])), right_hand=hand
    )


def _chest_pos(frame: FullBodyFrame | FivePointFrame | FourPointFrame) -> np.ndarray:
    if isinstance(frame, FullBodyFrame):
        return frame.joints["spine3"].pos
    if isinstance(frame, FivePointFrame):
        return frame.chest.pos
    if frame.root_pos is not None:
        return frame.root_pos + np.array([0.0, 0.0, 0.30], dtype=np.float64)
    return 0.5 * (frame.left_foot.pos + frame.right_foot.pos) + np.array([0.0, 0.0, 1.15], dtype=np.float64)


def _right_hand_pos(frame: FullBodyFrame | FivePointFrame | FourPointFrame) -> np.ndarray:
    return frame.joints["right_wrist"].pos if isinstance(frame, FullBodyFrame) else frame.right_hand.pos


_STREAM_MODES = pytest.mark.parametrize(
    "mode,include_root_pos",
    [("full", True), ("five_point", True), ("five_point", False), ("four_point", True), ("four_point", False)],
)


@needs_g1
@_STREAM_MODES
def test_jittery_dt_never_pushes_feet_through_floor_or_hands_through_body(
    mode: TeleopMode, include_root_pos: bool, g1_checker: LocomotionRetargeter
) -> None:
    motion = _articulated_smplx_motion(90, fps=60.0, squat_depth=0.10)
    frames = _stream(motion, mode, include_root_pos)
    stamped = list(frames[:10])
    for k in range(10, len(frames)):
        through_body = _chest_pos(frames[k]) + np.array([0.02, 0.22, -0.18])
        stamped.append(_edit_frame(frames[k], left_foot_dz=-0.10 if k % 6 < 3 else 0.12, right_hand_pos=through_body))
    dts = np.random.default_rng(7).uniform(0.008, 0.10, size=len(frames))

    retargeter = _g1_retargeter(mode)
    _calibrate(retargeter, motion, mode, include_root_pos)
    retargeter.reset()
    steps = [retargeter.step(f, dt=float(dt)) for f, dt in zip(stamped, dts, strict=True)]
    _assert_safe(retargeter, steps, g1_checker)


@needs_g1
@_STREAM_MODES
def test_hand_pressed_against_the_hip_never_touches_the_leg_meshes(mode: TeleopMode, include_root_pos: bool) -> None:
    motion = _articulated_smplx_motion(90, fps=60.0, squat_depth=0.10)
    frames = _stream(motion, mode, include_root_pos)
    retargeter = _g1_retargeter(mode)
    _calibrate(retargeter, motion, mode, include_root_pos)
    meshes = MjRobotModel("unitree_g1")
    for offset in (np.array([0.0, -0.10, -0.42]), np.array([0.03, -0.06, -0.38])):
        pressed = [*frames[:10], *(_edit_frame(f, right_hand_pos=_chest_pos(f) + offset) for f in frames[10:])]
        retargeter.reset()
        q = np.stack([retargeter.step(f, dt=1.0 / 60.0).q for f in pressed])
        touching = meshes.run(q[:, :3], q[:, 3:7], q[:, 7:]).self_pairs
        wrist_on_leg = [
            pair
            for pair in touching
            if any("wrist" in body for body in pair) and any("hip" in body or body == "pelvis" for body in pair)
        ]
        assert not wrist_on_leg, f"wrist meshes penetrate the hip/pelvis meshes: {wrist_on_leg}"


@needs_g1
@_STREAM_MODES
def test_tracker_teleport_flip_and_freeze_stay_bounded_and_recover(
    mode: TeleopMode, include_root_pos: bool, g1_checker: LocomotionRetargeter
) -> None:
    motion = _articulated_smplx_motion(110, fps=60.0)
    frames = _stream(motion, mode, include_root_pos)
    retargeter = _g1_retargeter(mode)
    _calibrate(retargeter, motion, mode, include_root_pos)
    a_max = float(retargeter.config.joint_accel_limit)
    dt = 1.0 / 60.0
    start = 40

    retargeter.reset()
    clean = [retargeter.step(f, dt=dt) for f in frames]
    q_clean = np.stack([s.q for s in clean])
    hand_clean = np.stack([s.ee_poses["right_hand"].pos for s in clean])

    glitches = {
        "teleport": (1, lambda f: _edit_frame(f, right_hand_pos=_right_hand_pos(f) + np.array([0.5, 0.0, 0.0]))),
        "teleport_hold": (
            10,
            lambda f: _edit_frame(f, right_hand_pos=_right_hand_pos(f) + np.array([0.0, -0.5, 0.0])),
        ),
        "flip": (10, lambda f: _edit_frame(f, right_hand_turn=Rotation.from_euler("x", 180.0, degrees=True))),
        "freeze": (10, lambda f: dataclasses.replace(frames[start], timestamp=f.timestamp)),
    }
    for kind, (span, glitch) in glitches.items():
        stream = [glitch(f) if start <= k < start + span else f for k, f in enumerate(frames)]
        retargeter.reset()
        steps = [retargeter.step(f, dt=dt) for f in stream]
        q = _assert_safe(retargeter, steps, g1_checker)
        if kind.startswith("teleport"):
            acc = np.abs(np.diff(q[:, 7:], n=2, axis=0)).max() / dt**2
            assert acc <= 1.05 * a_max, f"{kind}: joint acceleration {acc:.0f} rad/s^2"

        end = start + span
        dq = np.abs(q[end:, 7:] - q_clean[end:, 7:]).max(axis=1)
        settled = [i for i in range(len(dq) - 5) if np.all(dq[i : i + 5] < 0.03)]
        assert settled and settled[0] <= 20, f"{kind}: joints back on the clean trajectory after {settled[:1]} frames"
        hand = np.stack([s.ee_poses["right_hand"].pos for s in steps])
        dh = np.linalg.norm(hand[end:] - hand_clean[end:], axis=1)
        assert int(np.argmax(dh < 0.01)) <= 10 and dh.min() < 0.01, f"{kind}: hand did not recover"


def _standing_tracker_frame(
    stand: FivePointFrame,
    *,
    lh: np.ndarray,
    rh: np.ndarray,
    chest_shift: np.ndarray | None = None,
    chest_pitch_deg: float = 0.0,
    root_pitch_deg: float = 0.0,
    ts: float,
) -> FivePointFrame:
    pitch_c = Rotation.from_euler("y", chest_pitch_deg, degrees=True)
    pitch_r = Rotation.from_euler("y", root_pitch_deg, degrees=True)
    chest_rot = pitch_c * Rotation.from_quat(stand.chest.quat_wxyz, scalar_first=True)
    root_rot = pitch_r * Rotation.from_quat(stand.root_rot, scalar_first=True)
    shift = np.zeros(3) if chest_shift is None else chest_shift
    return dataclasses.replace(
        stand,
        left_hand=Pose(lh, stand.left_hand.quat_wxyz),
        right_hand=Pose(rh, stand.right_hand.quat_wxyz),
        chest=Pose(stand.chest.pos + shift, chest_rot.as_quat(scalar_first=True)),
        root_rot=root_rot.as_quat(scalar_first=True),
        timestamp=ts,
    )


@needs_g1
def test_five_point_without_root_pos_overreach_crossed_arms_and_deep_squat(g1_checker: LocomotionRetargeter) -> None:
    motion = _articulated_smplx_motion(36, fps=60.0)
    stand = FivePointFrame.from_motion(motion, 0)
    assert stand.root_pos is None
    retargeter = _g1_retargeter("five_point")
    retargeter.calibrate_from_frame(stand, floor_z=0.0)

    chest = stand.chest.pos
    left = np.array([0.0, 1.0, 0.0])
    fwd = np.array([1.0, 0.0, 0.0])
    shoulder_z = np.array([0.0, 0.0, 0.14])
    lh0, rh0 = stand.left_hand.pos, stand.right_hand.pos
    span_l = chest + shoulder_z + left * (0.17 + 0.50 + 0.25)
    span_r = chest + shoulder_z - left * (0.17 + 0.50 + 0.25)
    cross_l = chest + 0.30 * fwd - 0.12 * left
    cross_r = chest + 0.30 * fwd + 0.12 * left - np.array([0.0, 0.0, 0.05])

    seq: list[tuple[str, FivePointFrame]] = []
    for _ in range(20):
        seq.append(("stand", _standing_tracker_frame(stand, lh=lh0, rh=rh0, ts=0.0)))
    for k in range(30):
        s = min(1.0, (k + 1) / 20)
        frame = _standing_tracker_frame(stand, lh=lh0 + s * (span_l - lh0), rh=rh0 + s * (span_r - rh0), ts=0.0)
        seq.append(("overreach", frame))
    for k in range(30):
        s = min(1.0, (k + 1) / 20)
        frame = _standing_tracker_frame(stand, lh=lh0 + s * (cross_l - lh0), rh=rh0 + s * (cross_r - rh0), ts=0.0)
        seq.append(("cross", frame))
    for k in range(45):
        s = min(1.0, (k + 1) / 30)
        down = np.array([0.0, 0.0, -0.35 * s])
        seq.append(
            (
                "squat",
                _standing_tracker_frame(
                    stand,
                    lh=lh0 + down + 0.30 * s * fwd,
                    rh=rh0 + down + 0.30 * s * fwd,
                    chest_shift=down + 0.18 * s * fwd,
                    chest_pitch_deg=40.0 * s,
                    root_pitch_deg=20.0 * s,
                    ts=0.0,
                ),
            )
        )
    for k in range(30):
        s = 1.0 - min(1.0, (k + 1) / 20)
        down = np.array([0.0, 0.0, -0.35 * s])
        seq.append(
            (
                "recover",
                _standing_tracker_frame(
                    stand,
                    lh=lh0,
                    rh=rh0,
                    chest_shift=down + 0.18 * s * fwd,
                    chest_pitch_deg=40.0 * s,
                    root_pitch_deg=20.0 * s,
                    ts=0.0,
                ),
            )
        )

    retargeter.reset()
    steps = [retargeter.step(f, dt=1.0 / 60.0) for _, f in seq]
    q = _assert_safe(retargeter, steps, g1_checker)
    labels = [lab for lab, _ in seq]
    last = {lab: max(i for i, x in enumerate(labels) if x == lab) for lab in dict.fromkeys(labels)}
    names = list(retargeter._model.joint_names)
    knees = [7 + i for i, n in enumerate(names) if "knee" in n]

    root_stand = q[last["stand"], :3]
    reach = steps[last["overreach"]]
    assert max(reach.ee_pos_error_m["left_hand"], reach.ee_pos_error_m["right_hand"]) < 0.02
    assert np.linalg.norm(q[last["overreach"], :2] - root_stand[:2]) < 0.04
    assert abs(q[last["overreach"], 2] - root_stand[2]) < 0.03

    squat = steps[last["squat"]]
    assert root_stand[2] - q[last["squat"], 2] > 0.15, "pelvis did not follow the 35 cm squat"
    assert float(q[last["squat"], knees].min()) > 0.6, "knees stayed straight in the squat"
    assert max(squat.ee_pos_error_m["left_hand"], squat.ee_pos_error_m["right_hand"]) < 0.03
    assert abs(q[last["recover"], 2] - root_stand[2]) < 0.03


@needs_g1
def test_five_point_calibration_ignores_arm_pose_and_matches_skeleton_scale() -> None:
    motion = _articulated_smplx_motion(36, fps=60.0)
    retargeter = LocomotionTeleopRetargeter("unitree_g1", mode="five_point", human_model="smplx")
    skeleton = retargeter.calibrate_from_motion(motion)
    arms_down = FivePointFrame.from_motion(motion, 0)
    chest = arms_down.chest.pos
    arms_up = dataclasses.replace(
        arms_down,
        left_hand=Pose(chest + np.array([0.05, 0.55, 0.40]), arms_down.left_hand.quat_wxyz),
        right_hand=Pose(chest + np.array([0.35, -0.05, 0.02]), arms_down.right_hand.quat_wxyz),
    )
    a = retargeter.calibrate_from_frame(arms_down, floor_z=0.0)
    b = retargeter.calibrate_from_frame(arms_up, floor_z=0.0)
    assert a.leg_scale == a.upper_scale
    np.testing.assert_allclose([a.leg_scale, a.upper_scale, a.floor_dz], [b.leg_scale, b.upper_scale, b.floor_dz])
    np.testing.assert_allclose(a.spine_offset_robot, b.spine_offset_robot)
    assert abs(a.leg_scale / skeleton.leg_scale - 1.0) < 0.1


@needs_g1
def test_timestamp_gap_is_integrated_as_at_most_max_step_dt() -> None:
    motion = _articulated_smplx_motion(30, fps=60.0)
    retargeter = _g1_retargeter("five_point")
    retargeter.calibrate_from_motion(motion)
    frames = [
        dataclasses.replace(f, timestamp=t / 60.0 + (2.0 if t >= 15 else 0.0))
        for t, f in enumerate(_stream(motion, "five_point", True))
    ]
    retargeter.reset()
    steps = [retargeter.step(f) for f in frames]
    np.testing.assert_allclose(
        steps[15].joint_vel, (steps[15].q[7:] - steps[14].q[7:]) / retargeter.config.max_step_dt, rtol=1e-12
    )


@needs_g1
@_STREAM_MODES
def test_frame_rate_invariance_and_joint_acceleration_bound(
    mode: TeleopMode, include_root_pos: bool, g1_checker: LocomotionRetargeter
) -> None:
    retargeter = _g1_retargeter(mode)
    a_max = float(retargeter.config.joint_accel_limit)
    by_rate: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for fps in (20.0, 30.0, 60.0, 90.0):
        motion = _articulated_smplx_motion(int(round(1.5 * fps)) + 1, fps=fps, reach_amp=0.6)
        frames = _stream(motion, mode, include_root_pos)
        _calibrate(retargeter, motion, mode, include_root_pos)
        retargeter.reset()
        steps = [retargeter.step(f, dt=1.0 / fps) for f in frames]
        q = _assert_safe(retargeter, steps, g1_checker)
        acc = np.diff(q[:, 7:], n=2, axis=0) * fps**2
        assert float(np.abs(acc).max()) <= 1.05 * a_max, f"{fps} Hz: {np.abs(acc).max():.0f} rad/s^2"
        hand_err = np.mean([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps[3:]])
        assert hand_err < 0.01, f"{fps} Hz: mean hand error {1e3 * hand_err:.1f} mm"
        by_rate[fps] = (np.arange(len(q)) / fps, q[:, 7:])
    t_ref, q_ref = by_rate[60.0]
    for fps, (t, q) in by_rate.items():
        probe = np.arange(0.25, 1.5, 0.25)
        q_at = np.stack([np.interp(probe, t, q[:, j]) for j in range(q.shape[1])], axis=1)
        q_ref_at = np.stack([np.interp(probe, t_ref, q_ref[:, j]) for j in range(q.shape[1])], axis=1)
        assert float(np.abs(q_at - q_ref_at).max()) < 0.1, f"{fps} Hz trajectory departs from the 60 Hz one"


@needs_g1
@pytest.mark.parametrize("include_root", [False, True])
def test_four_point_causality_accuracy_and_waist_regularization(
    include_root: bool, g1_checker: LocomotionRetargeter
) -> None:
    motion = _articulated_smplx_motion(40, fps=60.0, squat_depth=0.14, reach_amp=0.55)
    retargeter = _g1_retargeter("four_point")
    assert len(retargeter.config.frames_by_role("chest")) == 0
    assert len(retargeter.config.frames_by_role("limb")) == 0

    frames = [
        FourPointFrame.from_motion(motion, t, include_root_rot=include_root, include_root_pos=include_root)
        for t in range(motion.num_frames)
    ]
    if not include_root:
        assert all(f.root_rot is None and f.root_pos is None for f in frames)
    cal_frame = retargeter.calibrate_from_frame(frames[0], floor_z=0.0)
    cal_motion = retargeter.calibrate_from_motion(motion)
    assert abs(cal_frame.leg_scale / cal_motion.leg_scale - 1.0) < 0.12

    if not include_root:
        retargeter.calibrate_from_frame(frames[0], floor_z=0.0)
    retargeter.reset()
    steps = [retargeter.step(f, dt=1.0 / 60.0) for f in frames]
    q = _assert_safe(retargeter, steps, g1_checker)

    # Strict causality: perturbing frames >= 20 must leave frames < 20 bit-identical.
    split = 20
    frames_b = list(frames[:split]) + [
        _edit_frame(f, right_hand_pos=f.right_hand.pos + np.array([0.25, -0.20, 0.15])) for f in frames[split:]
    ]
    retargeter.reset()
    steps_b = [retargeter.step(f, dt=1.0 / 60.0) for f in frames_b]
    q_b = np.stack([s.q for s in steps_b])
    np.testing.assert_array_equal(q[:split], q_b[:split])

    hand_err = float(np.mean([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps[4:]]))
    foot_err = float(np.mean([[s.ee_pos_error_m["left_foot"], s.ee_pos_error_m["right_foot"]] for s in steps[4:]]))
    assert hand_err < 0.015, f"four_point mean hand error {1e3 * hand_err:.1f} mm"
    assert foot_err < 0.015, f"four_point mean foot error {1e3 * foot_err:.1f} mm"
    assert retargeter.compiled_cache_size == 1

    # Waist joints should remain well-behaved (regularized upright by decoupled posture task).
    waist_cols = [7 + i for i, n in enumerate(retargeter._model.joint_names) if "waist" in n]
    assert waist_cols
    assert float(np.max(np.abs(q[:, waist_cols]))) < 0.55


@needs_g1
def test_four_point_pure_yaw_tracking_without_pelvis_sensor(g1_checker: LocomotionRetargeter) -> None:
    """When all 4 trackers turn 90 deg around +z with root_rot=None and root_pos=None, pelvis yaw follows."""
    motion = _articulated_smplx_motion(4, fps=60.0, squat_depth=0.0, reach_amp=0.0)
    base_frame = FourPointFrame.from_motion(motion, 0, include_root_rot=False, include_root_pos=False)
    retargeter = _g1_retargeter("four_point")
    retargeter.calibrate_from_frame(base_frame, floor_z=0.0)
    retargeter.reset()

    def _rot_pose(pose: Pose, r_z: Rotation) -> Pose:
        p = r_z.apply(pose.pos)
        q = (r_z * Rotation.from_quat(pose.quat_wxyz, scalar_first=True)).as_quat(scalar_first=True)
        return Pose(p, q)

    n_frames = 45
    frames = []
    for k in range(n_frames):
        yaw = np.radians(90.0) * min(k / 30.0, 1.0)
        rz = Rotation.from_euler("z", yaw)
        frames.append(
            FourPointFrame(
                left_hand=_rot_pose(base_frame.left_hand, rz),
                right_hand=_rot_pose(base_frame.right_hand, rz),
                left_foot=_rot_pose(base_frame.left_foot, rz),
                right_foot=_rot_pose(base_frame.right_foot, rz),
                root_rot=None,
                root_pos=None,
                timestamp=k / 60.0,
            )
        )
    steps = [retargeter.step(f, dt=1.0 / 60.0) for f in frames]
    q = _assert_safe(retargeter, steps, g1_checker)
    yaw_start = Rotation.from_quat(q[0, 3:7], scalar_first=True).as_euler("zyx")[0]
    yaw_end = Rotation.from_quat(q[-1, 3:7], scalar_first=True).as_euler("zyx")[0]
    dyaw_deg = float(np.degrees(yaw_end - yaw_start))
    assert abs(dyaw_deg - 90.0) < 6.0, f"expected ~90 deg pelvis turn, got {dyaw_deg:.1f} deg"


@needs_g1
@pytest.mark.parametrize(
    ("mode", "include_root_pos"),
    [("full", True), ("five_point", False), ("four_point", False)],
)
@pytest.mark.parametrize(
    "preset_name",
    ["robust", "hybrid"],
)
def test_robust_and_hybrid_input_filters_reject_spikes_and_flips(
    mode: TeleopMode, include_root_pos: bool, preset_name: str
) -> None:
    """1-2 frame 20 cm hand jumps with a 180 deg flip barely move the robot hand under the robust (One-Euro + gate) or
    hybrid (Kalman + deadzone) input filter, and much less than under the default filter."""
    motion = _articulated_smplx_motion(110, fps=60.0)
    frames = _stream(motion, mode, include_root_pos)
    dt = 1.0 / 60.0
    flip = Rotation.from_euler("x", 180.0, degrees=True)
    spikes = {30: np.array([0.2, 0.0, 0.0]), 31: np.array([0.2, 0.0, 0.0]), 60: np.array([0.0, -0.2, 0.0])}
    spiked = [
        _edit_frame(f, right_hand_pos=_right_hand_pos(f) + spikes[k], right_hand_turn=flip) if k in spikes else f
        for k, f in enumerate(frames)
    ]
    overrides = ROBUST_LOCOMOTION_INPUT_FILTER if preset_name == "robust" else HYBRID_LOCOMOTION_INPUT_FILTER
    deviation_mm = {}
    for name, retargeter in (
        ("default", _g1_retargeter(mode)),
        (preset_name, LocomotionTeleopRetargeter("unitree_g1", mode=mode, human_model="smplx", **overrides)),
    ):
        _calibrate(retargeter, motion, mode, include_root_pos)
        hands = []
        for stream in (frames, spiked):
            retargeter.reset()
            hands.append(np.stack([retargeter.step(f, dt=dt).ee_poses["right_hand"].pos for f in stream]))
        deviation_mm[name] = 1000.0 * float(np.max(np.linalg.norm(hands[1] - hands[0], axis=-1)))
    assert deviation_mm[preset_name] < 10.0, deviation_mm
    assert deviation_mm[preset_name] < 0.2 * deviation_mm["default"], deviation_mm


@needs_g1
def test_kalman_input_filter_causality_and_safety_on_five_point(g1_checker: LocomotionRetargeter) -> None:
    motion = _articulated_smplx_motion(40, fps=60.0)
    frames = _stream(motion, "five_point", False)
    split = 15
    mutated = _mutate_five_point_frames(frames, split)
    ret = LocomotionTeleopRetargeter(
        "unitree_g1", mode="five_point", human_model="smplx", input_kalman=SE3KalmanParams()
    )
    _calibrate(ret, motion, "five_point", False)
    out_a = [ret.step(f, dt=1.0 / 60.0) for f in frames]
    ret.reset()
    out_b = [ret.step(f, dt=1.0 / 60.0) for f in mutated]
    for t in range(split):
        np.testing.assert_array_equal(out_a[t].q, out_b[t].q)
    _assert_safe(ret, out_a, g1_checker)
