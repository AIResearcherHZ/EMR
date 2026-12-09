"""Booster Robotics K1 (booster_k1): robot config, locomotion configs and fitted collision sets."""

from __future__ import annotations

import json

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.paths import check_relative
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

K1_URDF = paths.ASSETS_DIR / "robots/booster_k1/K1_22dof.urdf"
needs_k1 = pytest.mark.skipif(
    not K1_URDF.is_file(), reason="Booster K1 assets not fetched (scripts/setup/fetch_assets.py)"
)


def test_booster_k1_config_parses():
    cfg = HumanoidConfig.load("booster_k1")
    assert cfg.path == "robots/booster_k1.json" and cfg.urdf == "robots/booster_k1/K1_22dof.urdf"
    assert len(cfg.joint_names) == 22 and cfg.root_link == "trunk"
    assert {"aahead_yaw_joint", "aahead_pitch_joint", "left_elbow_yaw_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_link"
    assert cfg.joint_to_child[cfg.end_effectors["left_hand"].parent_joint] == "left_elbow_yaw_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/booster_k1.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 50
    for human in ("smplx", "soma"):
        assert params.task_config_path("locomotion", human, "booster_k1").is_file()


@needs_k1
def test_booster_k1_joints_follow_the_urdf_and_t_pose():
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load("booster_k1")
    root = ET.parse(K1_URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    model = load_humanoid("booster_k1")
    assert model.spheres == "fitted" and model.robot.nq == 29 and model.robot.has_sc_data
    tfs = model.zero_pose_transforms()
    ankle = tfs[model.link_joint_index("left_ankle_roll_link"), :3, 3]
    assert ankle[2] == pytest.approx(cfg.ankle_height + 0.001, abs=3e-4)
    # Offsets follow the matching pose (K1's zero pose is the T-pose: identity matching pose for every frame) ...
    for human in ("smplx", "soma"):
        loc_path = params.task_config_path("locomotion", human, "booster_k1")
        raw = json.loads(loc_path.read_text(encoding="utf-8"))
        if "base" in raw:
            raw = json.loads((paths.CONFIG_DIR / raw["base"]).read_text(encoding="utf-8"))
        links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
        derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
        for f in raw["frames"]:
            np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
        # ... so the human T-pose (identity canonical rotations) reproduces the robot's zero pose link rotations.
        loc_cfg = load_locomotion_config(loc_path)
        assert {f.robot for f in loc_cfg.frames} <= set(cfg.link_names)
        for f in loc_cfg.frames:
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(
                target.T @ tfs[model.link_joint_index(f.robot), :3, :3]).as_rotvec())))
            assert ang < 0.05, f.robot
    # The T-pose has the arms level along +-y (left / right) and the legs straight below the hips.
    for side, sign in (("left", 1.0), ("right", -1.0)):
        sh = tfs[model.link_joint_index(f"{side}_shoulder_roll_link"), :3, 3]
        el = tfs[model.link_joint_index(f"{side}_elbow_yaw_link"), :3, 3]
        assert sign * (el - sh)[1] > 0.15 and abs((el - sh)[2]) < 1e-6
        hip = tfs[model.link_joint_index(f"{side}_hip_roll_link"), :3, 3]
        foot = tfs[model.link_joint_index(f"{side}_ankle_roll_link"), :3, 3]
        assert np.linalg.norm((hip - foot)[:2]) < 0.01 and hip[2] - foot[2] > 0.4


def test_booster_k1_fitted_sets_are_relative_and_have_no_overlapping_pairs():
    import yaml

    cfg = HumanoidConfig.load("booster_k1")
    raw = json.loads(params.ROBOTS["booster_k1"].config_path.read_text(encoding="utf-8"))
    assert raw["collision_spheres"]["fitted"]["source"].startswith("config:")
    path = resolve_sphere_source(cfg.collision_spheres["fitted"])
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    assert meta["source_model"].startswith("assets:") and len(meta["source_model_sha256"]) == 64
    assert "/home" not in path.read_text(encoding="utf-8")
    check_relative(meta)
    assert set(data["collision_spheres"]) <= set(cfg.link_names)
    assert set(data["floor_points"]) == {"left_ankle_roll_link", "right_ankle_roll_link"}
    for a, b in cfg.pairs_for("fitted"):
        assert a in data["collision_spheres"] and b in data["collision_spheres"]
    for name in ("booster_k1_capsules.yml", "booster_k1_floor_points.yml"):
        other = paths.CONFIG_DIR / "robots/collision" / name
        text = other.read_text(encoding="utf-8")
        assert "/home" not in text and "/tmp" not in text
        omet = yaml.safe_load(text)["meta"]
        assert omet["robot"] == "booster_k1" and omet["source_model"] == meta["source_model"]
    if not K1_URDF.is_file():
        pytest.skip("assets not fetched")
    model = load_humanoid("booster_k1", spheres="fitted")
    q = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q)).min() > 0.0


@needs_k1
def test_booster_k1_wrist_keypoints_on_the_forearm():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load("booster_k1")
    robot = MjRobotModel(cfg)
    kp = robot.zero_pose_keypoints()
    for s, sign in (("l", 1.0), ("r", -1.0)):
        np.testing.assert_allclose(kp[f"{s}_wrist"] - kp[f"{s}_elbow"], [0.0, sign * 0.17, 0.0], atol=1e-9)
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is the sole, 1 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert robot.lowest_point(q0) == pytest.approx(0.001, abs=3e-4)
