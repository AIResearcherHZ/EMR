"""AgiBot Lingxi X2 Ultra humanoid: robot config, fitted collision sets and locomotion configs.

The URDF checks skip when the assets are not fetched (``scripts/setup/fetch_assets.py --groups agibot_x2``).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

ROBOT = "agibot_x2"
X2_URDF = paths.ASSETS_DIR / "robots/agibot_x2/X2-Ultra.urdf"
needs_x2 = pytest.mark.skipif(not X2_URDF.is_file(),
                              reason="AgiBot X2 assets not fetched (scripts/setup/fetch_assets.py --groups agibot_x2)")


def test_agibot_x2_config_parses():
    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/agibot_x2.json" and cfg.urdf == "robots/agibot_x2/X2-Ultra.urdf"
    assert params.ROBOTS[ROBOT].config_path.is_file() and params.ROBOTS[ROBOT].status == "implemented"
    assert len(cfg.joint_names) == 31 and cfg.root_link == "pelvis"
    assert {"head_yaw_joint", "head_pitch_joint", "waist_pitch_joint", "waist_roll_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_link"
    assert cfg.joint_to_child[cfg.end_effectors["right_hand"].parent_joint] == "right_wrist_roll_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/agibot_x2.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for human in ("smplx", "soma"):
        path = params.task_config_path("locomotion", human, ROBOT)
        assert path.is_file() and "/home" not in path.read_text(encoding="utf-8")


def test_agibot_x2_collision_sets_are_relative():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    raw = json.loads(params.ROBOTS[ROBOT].config_path.read_text(encoding="utf-8"))
    assert raw["collision_spheres"]["fitted"]["source"].startswith("config:")
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    sources = {
        "spheres": resolve_sphere_source(cfg.collision_spheres["fitted"]),
        "capsules": resolve_sphere_source(loc["self_collision"]["capsules"]),
        "floor_points": resolve_sphere_source(loc["floor"]["constraint"]["body_points"]["source"]),
    }
    for kind, path in sources.items():
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        meta = data["meta"]
        assert meta["robot"] == ROBOT, kind
        assert meta["source_model"] == "assets:robots/agibot_x2/X2-Ultra.urdf", kind
        assert len(meta["source_model_sha256"]) == 64, kind
        assert "/home" not in text and "/tmp" not in text, kind
    spheres = yaml.safe_load(sources["spheres"].read_text(encoding="utf-8"))
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    assert set(spheres["floor_points"]) == {"left_ankle_roll_link", "right_ankle_roll_link"}
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    capsules = yaml.safe_load(sources["capsules"].read_text(encoding="utf-8"))["capsules"]
    assert set(capsules) == set(cfg.link_names)
    for link in ("left_wrist_roll_link", "right_wrist_roll_link", "left_ankle_roll_link", "right_ankle_roll_link"):
        assert len(capsules[link]) == 2, link  # the hands and feet carry two capsules
    floor = yaml.safe_load(sources["floor_points"].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) == set(cfg.link_names) - {"left_ankle_roll_link", "right_ankle_roll_link"}


@needs_x2
def test_agibot_x2_joints_follow_the_urdf():
    import xml.etree.ElementTree as ET

    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(X2_URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    assert not [j for j in root.iter("joint") if j.find("mimic") is not None]
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 38 and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("pelvis"), :3, 3], [0, 0, cfg.default_base_height])
    # the sole (73.4 mm below the ankle roll origin) is 0.6 mm above the floor at the zero pose
    for side in ("left", "right"):
        ankle = tfs[model.link_joint_index(f"{side}_ankle_roll_link"), :3, 3]
        assert ankle[2] == pytest.approx(cfg.ankle_height + 0.0006, abs=3e-4)
    # no self-collision at the zero pose with the fitted spheres
    q = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q)).min() > 0.0


@needs_x2
@pytest.mark.parametrize("human", ["smplx", "soma"])
def test_agibot_x2_offsets_and_t_pose(human):
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    model = load_humanoid(ROBOT)
    tfs = np.asarray(model.zero_pose_transforms())
    loc_path = params.task_config_path("locomotion", "smplx", ROBOT)
    raw = json.loads(loc_path.read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # Independent check with the robot's own joint axes: the human T-pose (every joint frame equal to the
    # canonical frame) gives the link rotations of the robot with the arms raised to horizontal: the shoulder
    # mount already rolls the arms out by 12 deg (0.2094 rad), so the shoulder roll joints add 78 deg; the
    # elbows are straight at the zero pose, as in the T-pose.
    loc_cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
    q = np.array(model.robot.default_configuration)
    roll = np.pi / 2 - np.radians(12.0)
    for joint, value in (("left_shoulder_roll_joint", roll), ("right_shoulder_roll_joint", -roll)):
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for f in loc_cfg.frames:
        target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
        actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
        ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
        assert ang < 0.05, f.robot
    # T-pose arm geometry: the left forearm and hand reach out level to +y, the right ones to -y
    for side, sign in (("left", 1.0), ("right", -1.0)):
        elbow = tfs_t[model.link_joint_index(f"{side}_elbow_link"), :3, 3]
        wrist = tfs_t[model.link_joint_index(f"{side}_wrist_roll_link"), :3, 3]
        forearm = wrist - elbow
        assert sign * forearm[1] > 0.19 and abs(forearm[2]) < 0.01, side
