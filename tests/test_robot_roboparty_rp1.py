"""RoboParty RP1 humanoid (``roboparty_rp1``): robot config, collision sets, evaluation keypoints and
locomotion configs.

The kinematic checks need the fetched model (``scripts/setup/fetch_assets.py --groups roboparty_rp1``)
and are skipped without it.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

ROBOT = "roboparty_rp1"
URDF = paths.ASSETS_DIR / "robots/roboparty_rp1/urdf/rp1.urdf"
needs_assets = pytest.mark.skipif(
    not URDF.is_file(), reason="RP1 assets not fetched (scripts/setup/fetch_assets.py --groups roboparty_rp1)")


def _urdf_limits() -> dict[str, tuple[float, float, float]]:
    root = ET.parse(URDF).getroot()
    return {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for j in root.iter("joint") if j.get("type") == "revolute"}


def test_config_parses_and_is_registered():
    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/roboparty_rp1.json" and params.ROBOTS[ROBOT].config_path.is_file()
    assert params.ROBOTS[ROBOT].status == "implemented"
    assert cfg.urdf == "robots/roboparty_rp1/urdf/rp1.urdf" and cfg.root_link == "base_link"
    # 28 DoF: 12 leg, 2 waist (roll, yaw; no waist pitch), 14 arm; no head
    assert len(cfg.joint_names) == 28
    assert {"waist_roll_joint", "waist_yaw_joint"} <= set(cfg.joint_names)
    assert not [j for j in cfg.joint_names if "head" in j or "waist_pitch" in j]
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_link"
    assert cfg.joint_to_child[cfg.end_effectors["right_hand"].parent_joint] == "right_wrist_pitch_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/roboparty_rp1.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, ROBOT).is_file()
    soma = json.loads(params.task_config_path("locomotion", "soma", ROBOT).read_text())
    assert soma["base"] == "locomotion/smplx_to_roboparty_rp1.json" and soma["human_model"] == "soma"
    from extreme_motion_retargeting.tasks.teleop import SHIPPED_LOCOMOTION_ROBOTS

    assert ROBOT in SHIPPED_LOCOMOTION_ROBOTS


def test_config_files_hold_no_absolute_paths():
    files = [params.ROBOTS[ROBOT].config_path,
             params.task_config_path("locomotion", "smplx", ROBOT),
             params.task_config_path("locomotion", "soma", ROBOT)]
    files += [paths.CONFIG_DIR / f"robots/collision/roboparty_rp1{s}.yml" for s in ("", "_capsules", "_floor_points")]
    for f in files:
        text = f.read_text()
        assert "/home/" not in text and "/tmp/" not in text and "/mnt/" not in text, f


def test_collision_sets_are_relative_and_cover_the_links():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text())
    sources = {
        "spheres": resolve_sphere_source(cfg.collision_spheres["fitted"]),
        "capsules": resolve_sphere_source(loc["self_collision"]["capsules"]),
        "floor_points": resolve_sphere_source(loc["floor"]["constraint"]["body_points"]["source"]),
    }
    for kind, path in sources.items():
        meta = yaml.safe_load(path.read_text())["meta"]
        assert meta["robot"] == ROBOT, kind
        assert meta["source_model"] == "assets:robots/roboparty_rp1/urdf/rp1.urdf", kind
        assert len(meta["source_model_sha256"]) == 64, kind
    spheres = yaml.safe_load(sources["spheres"].read_text())
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    assert set(spheres["floor_points"]) == {"left_ankle_roll_link", "right_ankle_roll_link"}
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    capsules = yaml.safe_load(sources["capsules"].read_text())["capsules"]
    assert set(capsules) == set(cfg.link_names)
    for link in ("left_wrist_pitch_link", "right_wrist_pitch_link", "left_ankle_roll_link", "right_ankle_roll_link"):
        assert len(capsules[link]) == 2, link  # the hands and feet carry two capsules
    floor = yaml.safe_load(sources["floor_points"].read_text())["floor_points"]
    assert set(floor) <= set(cfg.link_names) - {"left_ankle_roll_link", "right_ankle_roll_link"}


@needs_assets
def test_joints_and_limits_follow_the_urdf():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    limits = _urdf_limits()
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text())["joint_limits"]
    # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps), never above the URDF
    vel = loc["velocity_overrides"]
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert v <= min(limits[joint][2], 14.9) and v > min(limits[joint][2], 14.9) - 1e-3, joint
    # the narrowed arm limits stay inside the URDF ranges and follow the mirrored axes
    ov = loc["overrides"]
    for joint, (lo, hi) in ov.items():
        assert limits[joint][0] <= lo < hi <= limits[joint][1], joint
    assert ov["left_shoulder_pitch_joint"][1] == -ov["right_shoulder_pitch_joint"][0] == 1.149
    assert ov["left_shoulder_yaw_joint"] == [-2.0, 1.4] and ov["right_shoulder_yaw_joint"] == [-1.4, 2.0]


@needs_assets
def test_zero_pose_offsets_and_t_pose():
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load(ROBOT)
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 35 and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("base_link"), :3, 3], [0, 0, cfg.default_base_height])
    for side in ("left", "right"):  # the sole (45 mm below the ankle roll origin) is 0.95 mm above the floor
        ankle = tfs[model.link_joint_index(f"{side}_ankle_roll_link"), :3, 3]
        assert ankle[2] == pytest.approx(cfg.ankle_height + 0.00095, abs=3e-4)
    q0 = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q0)).min() > 0.0
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    loc_path = params.task_config_path("locomotion", "smplx", ROBOT)
    raw = json.loads(loc_path.read_text())
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # Independent check with the robot's own (mirrored) joint axes: the human T-pose gives the link
    # rotations of RP1 with the shoulders rolled out to horizontal and the elbows straightened from
    # their 90 deg zero-pose bend (left axis -y, right axis +y).
    q = np.array(q0)
    for joint, value in (("left_shoulder_roll_joint", np.pi / 2), ("right_shoulder_roll_joint", -np.pi / 2),
                         ("left_elbow_joint", -np.pi / 2), ("right_elbow_joint", np.pi / 2)):
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for human in ("smplx", "soma"):
        loc_cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
        for f in loc_cfg.frames:
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
            ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
            assert ang < 0.05, (human, f.robot)
    # T-pose arm geometry on the evaluation keypoints (elbow and wrist moved along their pitch axes onto
    # the arm plane): the left upper arm and forearm reach out level to +y, the right ones to -y
    kps = cfg.evaluation["keypoints"]

    def keypoint(name: str) -> np.ndarray:
        spec = kps[name] if isinstance(kps[name], dict) else {"body": kps[name], "offset": [0.0, 0.0, 0.0]}
        tf = tfs_t[model.link_joint_index(spec["body"])]
        return tf[:3, 3] + tf[:3, :3] @ np.asarray(spec["offset"])

    for s, sign in (("l", 1.0), ("r", -1.0)):
        shoulder, elbow, wrist = (keypoint(f"{s}_{j}") for j in ("shoulder", "elbow", "wrist"))
        for seg in (elbow - shoulder, wrist - elbow):
            assert sign * seg[1] > 0.2 and abs(seg[2]) < 1e-3, s


@needs_assets
def test_evaluation_keypoints_lie_on_the_limb_planes():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load(ROBOT)
    robot = MjRobotModel(cfg)
    kp = robot.zero_pose_keypoints()
    # The knee, elbow and wrist pitch link origins sit 3 cm along their own pitch axes; the keypoints
    # are moved onto the leg / arm plane, so the straight zero-pose leg and arm score as straight.
    for s in ("l", "r"):
        for joint, plane in (("knee", "hip"), ("ankle", "hip"), ("elbow", "shoulder"), ("wrist", "shoulder")):
            assert kp[f"{s}_{joint}"][1] == pytest.approx(kp[f"{s}_{plane}"][1], abs=2e-4), (s, joint)
    # the moves are along the joint axes only: each keypoint stays on its link's pitch axis
    m = robot.model
    for name, body in robot.keypoint_bodies.items():
        if name not in robot.kp_offsets:
            continue
        off = robot.kp_offsets[name]
        assert off[0] == 0.0 and off[2] == 0.0 and 0.029 < abs(off[1]) < 0.032, name
        jnt = m.body_jntadr[m.body(body).id]
        np.testing.assert_allclose(np.abs(m.jnt_axis[jnt]), [0.0, 1.0, 0.0], atol=1e-9, err_msg=name)
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is the sole, 0.95 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert robot.lowest_point(q0) == pytest.approx(0.00095, abs=3e-4)


@needs_assets
@pytest.mark.parametrize("mode", ["full", "five_point", "four_point"])
def test_streaming_teleop_is_causal_fast_and_safe(mode):
    src = paths.resolve_data_path("lafan1_soma/walk1_subject1.npz")
    if not src.is_file():
        pytest.skip("LAFAN1 SOMA clips not found (data/datasets/locomotion/lafan1_soma)")
    pytest.importorskip("mujoco")
    import dataclasses

    from extreme_motion_retargeting.eval.locomotion import foot_lowest
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.human.soma import load_soma_npz
    from extreme_motion_retargeting.tasks.teleop import (
        FivePointFrame,
        FourPointFrame,
        FullBodyFrame,
        LocomotionTeleopRetargeter,
        Pose,
    )

    n_frames = 90
    motion = load_soma_npz(src).slice(0, n_frames)
    tele = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="soma")
    cal = tele.calibrate_from_motion(motion)
    assert cal.leg_scale > 0.0 and tele.warmup() >= 0.0
    if mode == "full":
        frames = [FullBodyFrame.from_motion(motion, t) for t in range(n_frames)]
    elif mode == "five_point":
        frames = [FivePointFrame.from_motion(motion, t) for t in range(n_frames)]
    else:
        frames = [FourPointFrame.from_motion(motion, t) for t in range(n_frames)]

    tele.reset()
    steps = [tele.step(f) for f in frames]
    stats = tele.latency_stats()
    assert stats.count == n_frames and stats.p50_ms < 25.0, stats
    q = np.stack([s.q for s in steps])
    assert np.all(np.isfinite(q))
    q_min, q_max = tele.joint_limits
    assert float(np.max(q_min - q[:, 7:])) < 1e-5 and float(np.max(q[:, 7:] - q_max)) < 1e-5
    hand = np.array([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps[10:]])
    assert np.median(hand) < 0.05, np.median(hand)

    mj = MjRobotModel(ROBOT)
    names = list(tele._model.joint_names)
    order = [names.index(n) for n in mj.joint_names]
    tr = mj.run(q[:, :3], q[:, 3:7], q[:, 7:][:, order])
    sole = foot_lowest(tr.foot_points, tr.foot_radius)[0]
    assert float(sole.min()) > -2e-3 and float(np.max(tr.floor_pen_body)) < 2e-3

    # strictly causal: changing trackers from frame 45 leaves frames 0..44 bit-identical
    split = 45
    moved = []
    for t, f in enumerate(frames):
        if t < split:
            moved.append(f)
        elif mode == "full":
            joints = dict(f.joints)
            w = joints["RightHand"]
            joints["RightHand"] = Pose(w.pos + np.array([0.0, 0.05, 0.05]), w.quat_wxyz)
            moved.append(FullBodyFrame(joints, timestamp=f.timestamp))
        else:
            moved.append(
                dataclasses.replace(
                    f, right_hand=Pose(f.right_hand.pos + np.array([0.0, 0.05, 0.05]), f.right_hand.quat_wxyz)
                )
            )
    tele.reset()
    steps_b = [tele.step(f) for f in moved]
    for t in range(split):
        np.testing.assert_array_equal(steps[t].q, steps_b[t].q)
    assert not np.allclose(steps[-1].q, steps_b[-1].q)
