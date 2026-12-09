"""Fourier N1 humanoid (``fourier_n1``): robot config, collision sets, evaluation keypoints, locomotion
configs, offline retargeting (SMPL-X and SOMA, with self-collision and the floor), the MuJoCo evaluation and
streaming teleoperation in its three modes.

Runs without datasets or body models (a hand-made SMPL-X-like subject). The kinematic, retargeting,
evaluation and teleop checks need the fetched model (``scripts/setup/fetch_assets.py --groups fourier_n1``)
and are skipped without it.
"""

from __future__ import annotations

import dataclasses
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, canonical_rotation

ROBOT = "fourier_n1"
URDF = paths.ASSETS_DIR / "robots/fourier_n1/urdf/N1_raw.urdf"
needs_assets = pytest.mark.skipif(
    not URDF.is_file(), reason="Fourier N1 assets not fetched (scripts/setup/fetch_assets.py --groups fourier_n1)")
HAND_OFFSET = 0.0845  # the ball hand's start, 8.45 cm past the mid-forearm wrist yaw origin
FEET = ("left_foot_pitch_link", "right_foot_pitch_link")
HANDS = ("left_hand_yaw_link", "right_hand_yaw_link")


def _urdf_limits() -> dict[str, tuple[float, float, float]]:
    root = ET.parse(URDF).getroot()
    return {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for j in root.iter("joint") if j.get("type") == "revolute"}


# ---------------------------------------------------------------- configs (no assets needed)


def test_config_parses_and_is_registered():
    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/fourier_n1.json" and params.ROBOTS[ROBOT].config_path.is_file()
    assert params.ROBOTS[ROBOT].status == "implemented" and ROBOT not in params.TODO_ROBOTS
    assert cfg.urdf == "robots/fourier_n1/urdf/N1_raw.urdf" and cfg.root_link == "base_link"
    # 23 DoF: 12 leg, 1 waist (yaw only), 10 arm (one wrist yaw per arm); no head
    assert len(cfg.joint_names) == 23
    assert [j for j in cfg.joint_names if "waist" in j] == ["waist_yaw_joint"]
    assert not [j for j in cfg.joint_names if "head" in j or "wrist_pitch" in j or "wrist_roll" in j]
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_foot_pitch_link"
    for side in ("left", "right"):
        hand = cfg.end_effectors[f"{side}_hand"]
        assert cfg.joint_to_child[hand.parent_joint] == f"{side}_hand_yaw_link"
        np.testing.assert_allclose(hand.offset, [0.0, 0.0, -HAND_OFFSET])
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/fourier_n1.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, ROBOT).is_file()
    soma = json.loads(params.task_config_path("locomotion", "soma", ROBOT).read_text(encoding="utf-8"))
    assert soma["base"] == "locomotion/smplx_to_fourier_n1.json" and soma["human_model"] == "soma"


def test_config_files_hold_no_absolute_paths():
    files = [params.ROBOTS[ROBOT].config_path,
             params.task_config_path("locomotion", "smplx", ROBOT),
             params.task_config_path("locomotion", "soma", ROBOT)]
    files += [paths.CONFIG_DIR / f"robots/collision/fourier_n1{s}.yml" for s in ("", "_capsules", "_floor_points")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "/home/" not in text and "/tmp/" not in text and "/mnt/" not in text, f


def test_collision_sets_are_relative_and_cover_the_links():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    sources = {
        "spheres": resolve_sphere_source(cfg.collision_spheres["fitted"]),
        "capsules": resolve_sphere_source(loc["self_collision"]["capsules"]),
        "floor_points": resolve_sphere_source(loc["floor"]["constraint"]["body_points"]["source"]),
    }
    for kind, path in sources.items():
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))["meta"]
        assert meta["robot"] == ROBOT, kind
        assert meta["source_model"] == "assets:robots/fourier_n1/urdf/N1_raw.urdf", kind
        assert len(meta["source_model_sha256"]) == 64, kind
    spheres = yaml.safe_load(sources["spheres"].read_text(encoding="utf-8"))
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    assert set(spheres["floor_points"]) == set(FEET)
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    capsules = yaml.safe_load(sources["capsules"].read_text(encoding="utf-8"))["capsules"]
    assert set(capsules) == set(cfg.link_names)
    for link in (*HANDS, *FEET):
        assert len(capsules[link]) == 2, link  # the hands and feet carry two capsules
    floor = yaml.safe_load(sources["floor_points"].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) <= set(cfg.link_names) - set(FEET)


def test_locomotion_config_tracks_no_hand_frame():
    """The wrist yaw sits mid-forearm and the hand is a ball, so the offline config drives the arms
    from the human shoulder and elbow rotations only; teleop adds position-only hand targets."""
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config

    for human in ("smplx", "soma"):
        cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
        robots = {f.robot for f in cfg.frames}
        assert not robots & set(HANDS), human
        assert {"base_link", "waist_yaw_link", *FEET} <= robots, human
        assert cfg.self_collision.capsules == "config:robots/collision/fourier_n1_capsules.yml"


# ---------------------------------------------------------------- kinematics (assets needed)


@needs_assets
def test_joints_and_limits_follow_the_urdf():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    limits = _urdf_limits()
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))["joint_limits"]
    # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps), never above the URDF
    vel = loc["velocity_overrides"]
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert v <= min(limits[joint][2], 14.9) and v > min(limits[joint][2], 14.9) - 1e-3, joint
    # the narrowed arm limits stay inside the URDF ranges and follow the mirrored axes
    ov = loc["overrides"]
    for joint, (lo, hi) in ov.items():
        assert limits[joint][0] <= lo < hi <= limits[joint][1], joint
    assert ov["left_shoulder_pitch_joint"] == ov["right_shoulder_pitch_joint"]
    assert ov["left_shoulder_yaw_joint"] == [-ov["right_shoulder_yaw_joint"][1], -ov["right_shoulder_yaw_joint"][0]]


# The robot's T-pose: shoulders rolled out to horizontal, elbows straightened from the 90 deg zero-pose bend.
T_POSE = {"left_shoulder_roll_joint": np.pi / 2, "right_shoulder_roll_joint": -np.pi / 2,
          "left_elbow_pitch_joint": np.pi / 2, "right_elbow_pitch_joint": np.pi / 2}


@needs_assets
def test_zero_pose_offsets_and_t_pose():
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import matching_offsets_wxyz

    cfg = HumanoidConfig.load(ROBOT)
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 30 and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("base_link"), :3, 3], [0, 0, cfg.default_base_height])
    for foot in FEET:  # the sole (44.5 mm below the ankle pitch origin) is about 1 mm above the floor
        assert tfs[model.link_joint_index(foot), 2, 3] == pytest.approx(cfg.ankle_height + 0.001, abs=3e-4)
    q0 = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q0)).min() > 0.0
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    raw = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # Independent check with the robot's own joint axes: the human T-pose gives the link rotations of
    # N1 with the shoulders rolled out to horizontal and the elbows straightened from their 90 deg
    # zero-pose bend (positive elbow pitch straightens on both sides).
    q = np.array(q0)
    for joint, value in T_POSE.items():
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for human in ("smplx", "soma"):
        loc_cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
        for f in loc_cfg.frames:
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
            ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
            assert ang < 0.05, (human, f.robot)
    # T-pose arm geometry on the evaluation keypoints: the left upper arm and forearm reach out level
    # to +y, the right ones to -y
    kps = cfg.evaluation["keypoints"]

    def keypoint(name: str) -> np.ndarray:
        spec = kps[name] if isinstance(kps[name], dict) else {"body": kps[name], "offset": [0.0, 0.0, 0.0]}
        tf = tfs_t[model.link_joint_index(spec["body"])]
        return tf[:3, 3] + tf[:3, :3] @ np.asarray(spec["offset"])

    for s, sign in (("l", 1.0), ("r", -1.0)):
        shoulder, elbow, wrist = (keypoint(f"{s}_{j}") for j in ("shoulder", "elbow", "wrist"))
        for seg in (elbow - shoulder, wrist - elbow):
            assert sign * seg[1] > 0.15 and abs(seg[2]) < 1e-3 and abs(seg[0]) < 1e-3, s


@needs_assets
def test_evaluation_keypoints_lie_on_the_limb_planes():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load(ROBOT)
    robot = MjRobotModel(cfg)
    kp = robot.zero_pose_keypoints()
    # every leg keypoint on the hip's sagittal plane, every arm keypoint on the shoulder's
    for s in ("l", "r"):
        for joint, plane in (("knee", "hip"), ("ankle", "hip"), ("elbow", "shoulder"), ("wrist", "shoulder")):
            assert kp[f"{s}_{joint}"][1] == pytest.approx(kp[f"{s}_{plane}"][1], abs=2e-4), (s, joint)
        assert abs(kp[f"{s}_hip"][1]) == pytest.approx(0.12, abs=1e-4)
        assert abs(kp[f"{s}_shoulder"][1]) == pytest.approx(0.17565, abs=1e-4)
    # zero pose: arms down, forearms forward; the wrist keypoint is the start of the ball hand
    for s in ("l", "r"):
        forearm = kp[f"{s}_wrist"] - kp[f"{s}_elbow"]
        assert forearm[0] > 0.15 and abs(forearm[2]) < 1e-3, s
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is about 1 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert robot.lowest_point(q0) == pytest.approx(0.001, abs=4e-4)


# ---------------------------------------------------------------- synthetic SMPL-X-like subject

_REST = {  # canonical frame: x left, y up, z forward (m); ground at y = 0
    "pelvis": (0.0, 0.95, 0.0), "spine1": (0.0, 1.05, -0.01), "spine2": (0.0, 1.17, 0.0),
    "spine3": (0.0, 1.25, 0.0), "neck": (0.0, 1.47, -0.01), "head": (0.0, 1.58, 0.02),
    "left_hip": (0.09, 0.87, 0.0), "left_knee": (0.10, 0.47, 0.0), "left_ankle": (0.10, 0.08, -0.02),
    "left_foot": (0.10, 0.02, 0.10), "left_collar": (0.07, 1.36, 0.0), "left_shoulder": (0.18, 1.40, 0.0),
    "left_elbow": (0.45, 1.40, 0.0), "left_wrist": (0.70, 1.40, 0.0),
}
_PARENT = {"pelvis": None, "spine1": "pelvis", "spine2": "spine1", "spine3": "spine2", "neck": "spine3",
           "head": "neck", "left_hip": "pelvis", "left_knee": "left_hip", "left_ankle": "left_knee",
           "left_foot": "left_ankle", "left_collar": "spine3", "left_shoulder": "left_collar",
           "left_elbow": "left_shoulder", "left_wrist": "left_elbow"}


def _mirror(name: str) -> str:
    return name.replace("left_", "right_")


def synthetic_motion(t: int = 40, speed: float = 0.02, swing: float = 0.35, squat: float = 0.5,
                     fps: float = 30.0) -> HumanMotion:
    """A subject in N1's zero posture (arms down, forearms forward) sliding forward along +x while
    bending the knees and swinging the arms about the shoulder pitch axis (the hands pass the thighs)."""
    names, rest, parents_n = [], [], []
    for n in _REST:
        for side in (n, _mirror(n)) if n.startswith("left_") else (n,):
            names.append(side)
            x, y, z = _REST[n]
            rest.append((-x if side.startswith("right_") else x, y, z))
            p = _PARENT[n]
            parents_n.append(None if p is None else (_mirror(p) if side.startswith("right_") else p))
    idx = {n: i for i, n in enumerate(names)}
    parents = np.array([-1 if p is None else idx[p] for p in parents_n])
    rest = np.array(rest)
    pos = np.zeros((t, len(names), 3))
    rot = np.zeros((t, len(names), 3, 3))
    for k in range(t):
        phase = 2 * np.pi * k / t
        ang, bend = swing * np.sin(phase), squat * 0.5 * (1 - np.cos(phase))
        local = {n: np.eye(3) for n in names}
        local["left_shoulder"] = canonical_rotation("z-90") @ Rotation.from_euler("x", -ang).as_matrix()
        local["right_shoulder"] = canonical_rotation("z90") @ Rotation.from_euler("x", ang).as_matrix()
        local["left_elbow"], local["right_elbow"] = canonical_rotation("y-90"), canonical_rotation("y90")
        for side in ("left", "right"):  # a knee bend with the shank kept upright-ish and the foot flat
            local[f"{side}_hip"] = Rotation.from_euler("x", -bend).as_matrix()
            local[f"{side}_knee"] = Rotation.from_euler("x", 2 * bend).as_matrix()
            local[f"{side}_ankle"] = Rotation.from_euler("x", -bend).as_matrix()
        g, p = {}, {}
        for i, n in enumerate(names):  # parents precede children
            if parents[i] < 0:
                g[n], p[n] = SMPLX_TO_WORLD @ local[n], SMPLX_TO_WORLD @ rest[i] + np.array([speed * k, 0, 0])
            else:
                par = names[parents[i]]
                g[n] = g[par] @ local[n]
                p[n] = p[par] + g[par] @ (rest[i] - rest[parents[i]])
            pos[k, i], rot[k, i] = p[n], g[n]
        # keep the feet on the ground through the knee bend
        pos[k, :, 2] -= min(pos[k, idx["left_ankle"], 2], pos[k, idx["right_ankle"], 2]) - rest[idx["left_ankle"], 1]
    return HumanMotion("smplx", fps, names, parents, pos, rot, rest, rest_up=(0, 1, 0), rest_ground=0.0,
                       meta={"source": "synthetic"})


def _as_soma(motion: HumanMotion) -> HumanMotion:
    """The same subject with the SOMA joint names of the SOMA config's ``joint_map``."""
    joint_map = json.loads(params.task_config_path("locomotion", "soma", ROBOT).read_text(encoding="utf-8"))[
        "joint_map"
    ]
    return HumanMotion("soma", motion.fps, [joint_map.get(n, n) for n in motion.joint_names], motion.parents,
                       motion.positions, motion.rotations, motion.rest_positions, motion.rest_up,
                       motion.rest_ground, motion.floor_z, dict(motion.meta))


@pytest.fixture(scope="module")
def n1():
    return load_humanoid(ROBOT)


@pytest.fixture(scope="module")
def offline(n1):
    """The registered SMPL-X config (self-collision capsules and floor on) on the synthetic subject, sliding
    at 0.6 m/s: faster than the contact labels' 0.45 m/s, so the stance lock stays off."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    engine = LocomotionRetargeter(n1, params.task_config_path("locomotion", "smplx", ROBOT))
    motion = synthetic_motion()
    return engine, motion, engine.retarget(motion, bucket=64)


@needs_assets
def test_offline_smplx_with_self_collision_and_floor(offline):
    engine, motion, res = offline
    names = [type(c).__name__ for c in engine.solver.constraints]
    assert any("Floor" in n for n in names) and any("Collision" in n for n in names), names
    q = res.q
    assert q.shape == (motion.num_frames, 30) and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1.0, atol=1e-9)
    checks = engine.sanity(q)
    assert checks["nonfinite"] == 0 and checks["limit_violation_config"] < 1e-6
    assert checks["sphere_bottom_min"] > -2e-3  # nothing sinks into the floor
    assert checks["self_collision_min_dist"] > -2e-3  # the hands pass the thighs without going through
    assert checks["foot_ee_z_median"] < 0.02  # feet on the floor
    params_ = res.meta["clip_params"]
    assert 0.6 < params_["leg_scale"] < 0.8
    # the root follows the scaled translation and drops with the knee bend
    np.testing.assert_allclose(q[-1, 0] - q[0, 0], params_["leg_scale"] * 0.02 * (motion.num_frames - 1), atol=0.02)
    assert q[:, 2].max() - q[:, 2].min() > 0.03
    knees = [7 + res.joint_names.index(j) for j in ("left_knee_pitch_joint", "right_knee_pitch_joint")]
    assert np.abs(q[:, knees]).max() > 0.3
    assert res.meta["config"] == "locomotion/smplx_to_fourier_n1.json"


@needs_assets
def test_soma_config_gives_the_smplx_solve(n1, offline):
    """The SOMA config is the SMPL-X config with the human joints renamed and the rest calibration off:
    on the renamed subject it gives the uncalibrated SMPL-X solve exactly (and the calibrated one up to
    rounding, the synthetic subject's rest arms being canonical)."""
    from extreme_motion_retargeting.tasks.locomotion.config import RestCalibrationSpec, load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    _, motion, cal = offline
    smplx = load_locomotion_config("smplx", ROBOT)
    soma = load_locomotion_config("soma", ROBOT)
    assert smplx.rest_calibration.enabled and not soma.rest_calibration.enabled
    uncal = dataclasses.replace(smplx, rest_calibration=RestCalibrationSpec())
    a = LocomotionRetargeter(n1, uncal).retarget(motion, bucket=64)
    b = LocomotionRetargeter(n1, soma).retarget(_as_soma(motion), bucket=64)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_allclose(cal.q, b.q, atol=1e-8)
    assert b.meta["config"] == "locomotion/soma_to_fourier_n1.json"


@needs_assets
def test_mujoco_evaluation_of_the_offline_solve(offline):
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    _, motion, res = offline
    model = MjRobotModel(ROBOT)
    assert list(res.joint_names) == list(model.joint_names)
    row, extra = evaluate_trajectory(model, human_reference(motion), res.root_pos, res.root_quat, res.dof_pos,
                                     res.fps)
    assert row["foot_pen_frac_2mm"] == 0.0 and row["body_pen_frac_2mm"] == 0.0
    assert row["self_coll_frac"] == 0.0 and row["jl_frac"] == 0.0
    assert row["limb_err_mean_deg"] < 10.0 and row["ee_foot_err_m"] < 0.04 and row["ee_hand_err_m"] < 0.12
    assert row["heading_err_deg"] < 2.0 and row["vel_limit_frac"] == 0.0


# ---------------------------------------------------------------- streaming teleoperation


@needs_assets
@pytest.mark.parametrize("mode", ["full", "five_point", "four_point"])
def test_teleop_streams_in_every_mode(mode):
    from extreme_motion_retargeting.tasks.teleop import (
        SHIPPED_LOCOMOTION_ROBOTS,
        FivePointFrame,
        FourPointFrame,
        FullBodyFrame,
        LocomotionTeleopRetargeter,
    )

    assert ROBOT in SHIPPED_LOCOMOTION_ROBOTS
    motion = synthetic_motion(24, speed=0.005, swing=0.3, squat=0.3, fps=30.0)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="smplx")
    # no hand frame offline: one position-only hand target per side at the end-effector offset
    for side in ("left", "right"):
        (hand,) = retargeter.config.frames_by_role(f"{side}_hand")
        assert hand.robot == f"{side}_hand_yaw_link" and hand.rot_weight == 0.0
        assert np.linalg.norm(hand.local_offset) == pytest.approx(HAND_OFFSET)
    cal = retargeter.calibrate_from_motion(motion)
    assert 0.6 < cal.leg_scale < 0.8
    retargeter.warmup()
    compiled = retargeter.compiled_cache_size
    if mode == "full":
        frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    elif mode == "five_point":
        frames = [FivePointFrame.from_motion(motion, t, include_root_pos=True) for t in range(motion.num_frames)]
    else:
        frames = [FourPointFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    retargeter.reset()
    steps = [retargeter.step(frame, dt=1.0 / motion.fps) for frame in frames]
    assert retargeter.compiled_cache_size == compiled  # no recompilation while streaming
    q = np.stack([s.q for s in steps])
    assert np.isfinite(q).all()
    q_min, q_max = retargeter.joint_limits
    assert float(np.max(q_min - q[:, 7:])) < 1e-5 and float(np.max(q[:, 7:] - q_max)) < 1e-5
    for s in steps:
        assert s.ee_poses["left_foot"].pos[2] >= -0.005 and s.ee_poses["right_foot"].pos[2] >= -0.005
    last = steps[-1]
    assert last.ee_pos_error_m["left_hand"] < 0.03 and last.ee_pos_error_m["right_hand"] < 0.03
    assert last.ee_pos_error_m["left_foot"] < 0.03 and last.ee_pos_error_m["right_foot"] < 0.03
    stats = retargeter.latency_stats()
    assert stats.count == len(frames) and stats.p50_ms > 0.0
