"""Humanoid robot configs and the frax robot builder (robots/humanoid.py).

The G1 built from EMR's config (unitree_ros URDF) must be the robot of ``frax.load_g1()``:
same joints, limits, kinematics, collision spheres and self-collision pairs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.paths import check_relative
from extreme_motion_retargeting.robots.humanoid import (
    HumanoidConfig,
    expand_link_pairs,
    load_humanoid,
    resolve_sphere_source,
)

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")


def test_g1_config_parses_and_matches_frax_tables():
    import frax.robots.unitree_g1 as g

    cfg = HumanoidConfig.load("unitree_g1")
    assert cfg.path == "robots/unitree_g1.json" and params.ROBOTS["unitree_g1"].config_path.is_file()
    assert cfg.joint_to_child == g.joint_to_child_mapping and cfg.root_link == g.root_link_name
    assert cfg.self_collision_pairs == g.self_collision_link_pairs
    assert cfg.default_base_height == g.default_base_height
    np.testing.assert_array_equal(cfg.end_effectors["left_foot"].transform(), g.left_foot_offset)
    np.testing.assert_array_equal(cfg.end_effectors["right_hand"].transform(), g.right_hand_offset)
    assert resolve_sphere_source(cfg.sphere_source("frax_builtin")) == g.collision_model_file
    assert cfg.default_spheres == "fitted" and cfg.pairs_for("frax_builtin") == g.self_collision_link_pairs
    assert cfg.sphere_source("none") is None
    with pytest.raises(KeyError):
        cfg.sphere_source("fitted_does_not_exist")
    check_relative(cfg.urdf, "urdf")
    assert cfg.urdf_path == G1_URDF


def test_config_rejects_absolute_paths_and_bad_end_effectors(tmp_path):
    raw = json.loads(params.ROBOTS["unitree_g1"].config_path.read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        HumanoidConfig.from_dict({**raw, "urdf": str(tmp_path / "g1.urdf")})
    bad = json.loads(json.dumps(raw))
    bad["end_effectors"]["left_hand"]["parent_joint"] = "nope"
    with pytest.raises(ValueError):
        HumanoidConfig.from_dict(bad)
    with pytest.raises(ValueError):
        resolve_sphere_source("frax:" + str(tmp_path / "spheres.yml"))
    with pytest.raises(ValueError):
        resolve_sphere_source("http:x.yml")


def test_expand_link_pairs_mirrors_and_dedups():
    pairs = expand_link_pairs([("left_a", "right_b"), ("right_b", "left_a"), ("left_c", "torso")], mirror=True)
    assert pairs == (("left_a", "right_b"), ("left_b", "right_a"), ("left_c", "torso"), ("right_c", "torso"))
    assert expand_link_pairs([("left_a", "x")], mirror=False) == (("left_a", "x"),)


@needs_g1
def test_g1_builder_equals_frax_load_g1():
    from frax import load_g1

    model = load_humanoid("unitree_g1", spheres="frax_builtin")
    ref = load_g1()
    robot = model.robot
    assert model.spheres == "frax_builtin" and robot.nq == ref.nq == 36
    assert robot.joint_names == ref.joint_names and model.joint_names == tuple(ref.joint_names[6:])
    for attr in ("joint_axes", "joint_parent_frame_positions", "joint_parent_frame_rotations", "parent_idxs",
                 "actuated_joint_lower_limits", "actuated_joint_upper_limits", "actuated_joint_max_velocities",
                 "flat_collision_radii", "sc_pairs", "default_configuration"):
        np.testing.assert_array_equal(np.asarray(getattr(robot, attr)), np.asarray(getattr(ref, attr)), err_msg=attr)
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.array(ref.default_configuration)
        q[:3] = rng.normal(size=3)
        quat = rng.normal(size=4)
        q[3:7] = quat / np.linalg.norm(quat)
        q[7:] = rng.uniform(ref.actuated_joint_lower_limits, ref.actuated_joint_upper_limits)
        np.testing.assert_array_equal(np.asarray(robot.joint_to_world_transforms(q)),
                                      np.asarray(ref.joint_to_world_transforms(q)))
        np.testing.assert_array_equal(np.asarray(robot.link_collision_positions(q)),
                                      np.asarray(ref.link_collision_positions(q)))
    # Name lookups.
    assert model.link_joint_index("pelvis") == robot.joint_name_to_index["yaw_joint"]
    assert model.link_joint_index("torso_link") == robot.joint_name_to_index["waist_pitch_joint"]
    tfs = model.zero_pose_transforms()
    np.testing.assert_allclose(tfs[model.link_joint_index("pelvis"), :3, 3], [0, 0, 0.793])
    np.testing.assert_allclose(model.link_position(["left_hip_pitch_link", "right_hip_pitch_link"]),
                               [0, 0, 0.793 - 0.1027], atol=1e-4)
    with pytest.raises(KeyError):
        model.link_joint_index("no_such_link")


@needs_g1
def test_g1_without_spheres():
    model = load_humanoid("unitree_g1", spheres="none")
    assert model.spheres is None and not model.robot.has_collision_data


# ---------------------------------------------------------------- Unitree H2 and fitted sphere sets

H2_URDF = paths.ASSETS_DIR / "robots/unitree_h2/H2.urdf"
needs_h2 = pytest.mark.skipif(not H2_URDF.is_file(), reason="H2 assets not fetched (scripts/setup/fetch_assets.py)")


def test_h2_config_parses():
    cfg = HumanoidConfig.load("unitree_h2")
    assert cfg.path == "robots/unitree_h2.json" and cfg.urdf == "robots/unitree_h2/H2.urdf"
    assert len(cfg.joint_names) == 31 and cfg.joint_names[:6] == (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
        "left_ankle_roll_joint", "left_ankle_pitch_joint")
    assert {"head_pitch_joint", "head_yaw_joint", "waist_pitch_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_pitch_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/unitree_h2.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    assert cfg.self_collision_pairs == ()  # no frax built-in set for H2
    assert cfg.evaluation["model"] == "robots/unitree_h2/H2.urdf" and set(cfg.evaluation["keypoints"]) >= {
        "pelvis", "l_hip", "r_ankle", "l_wrist"}


@needs_h2
def test_h2_joints_follow_the_urdf():
    import xml.etree.ElementTree as ET

    cfg = HumanoidConfig.load("unitree_h2")
    root = ET.parse(H2_URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    model = load_humanoid("unitree_h2")
    robot = model.robot
    assert model.spheres == "fitted" and robot.nq == 38 and robot.has_sc_data
    # Zero pose: the foot mesh reaches 54.3 mm below the ankle roll origin, 1.2 mm above the floor.
    tfs = model.zero_pose_transforms()
    ankle = tfs[model.link_joint_index("left_ankle_roll_link"), :3, 3]
    assert ankle[2] == pytest.approx(cfg.ankle_height + 0.0012, abs=2e-4)
    np.testing.assert_allclose(tfs[model.link_joint_index("pelvis"), :3, 3], [0, 0, 1.04])


@pytest.mark.parametrize("robot", ["unitree_g1", "unitree_h2", "agibot_a3", "roboparty_rp1", "fourier_n1"])
def test_fitted_sphere_sets_are_relative_and_have_no_overlapping_pairs(robot):
    import yaml

    cfg = HumanoidConfig.load(robot)
    raw = json.loads(params.ROBOTS[robot].config_path.read_text(encoding="utf-8"))
    assert raw["collision_spheres"]["fitted"]["source"].startswith("config:")
    path = resolve_sphere_source(cfg.collision_spheres["fitted"])
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    assert meta["source_model"].startswith("assets:") and len(meta["source_model_sha256"]) == 64
    assert "/home" not in path.read_text(encoding="utf-8")
    check_relative(meta)
    assert set(data["collision_spheres"]) <= set(cfg.link_names)
    for a, b in cfg.pairs_for("fitted"):
        assert a in data["collision_spheres"] and b in data["collision_spheres"]
    if not (paths.ASSETS_DIR / cfg.urdf).is_file():
        pytest.skip("assets not fetched")
    model = load_humanoid(robot, spheres="fitted")
    q = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q)).min() > 0.0


def test_format_config_json_roundtrip():
    from extreme_motion_retargeting.robots.humanoid import format_config_json

    raw = json.loads(params.ROBOTS["unitree_g1"].config_path.read_text(encoding="utf-8"))
    text = format_config_json(raw)
    assert json.loads(text) == raw
    assert '["left_elbow_link", "right_shoulder_pitch_link"]' in text  # pairs stay on one line


A3_URDF = paths.ASSETS_DIR / "robots/agibot_a3/urdf/model.urdf"
needs_a3 = pytest.mark.skipif(
    not A3_URDF.is_file(), reason="AgiBot A3 assets not fetched (scripts/setup/fetch_assets.py)"
)


def test_agibot_a3_config_parses():
    cfg = HumanoidConfig.load("agibot_a3")
    assert cfg.path == "robots/agibot_a3.json" and cfg.urdf == "robots/agibot_a3/urdf/model.urdf"
    assert len(cfg.joint_names) == 31 and cfg.root_link == "pelvis_link"
    assert {"head_yaw_joint", "head_pitch_joint", "waist_pitch_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_Link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/agibot_a3.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100


@needs_a3
def test_agibot_a3_joints_follow_the_urdf_and_t_pose():
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load("agibot_a3")
    root = ET.parse(A3_URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    model = load_humanoid("agibot_a3")
    assert model.spheres == "fitted" and model.robot.nq == 38 and model.robot.has_sc_data
    tfs = model.zero_pose_transforms()
    ankle = tfs[model.link_joint_index("left_ankle_roll_Link"), :3, 3]
    assert ankle[2] == pytest.approx(cfg.ankle_height + 0.0009, abs=3e-4)
    # Offsets follow matching pose and T-pose reproduces robot T-pose
    loc_path = params.task_config_path("locomotion", "smplx", "agibot_a3")
    raw = json.loads(loc_path.read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    loc_cfg = load_locomotion_config(loc_path)
    q = np.array(model.robot.default_configuration)
    for joint, value in (("left_shoulder_roll_joint", np.pi / 2), ("right_shoulder_roll_joint", -np.pi / 2),
                         ("left_elbow_joint", np.pi / 2), ("right_elbow_joint", np.pi / 2)):
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for f in loc_cfg.frames:
        target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
        ang = float(
            np.degrees(
                np.linalg.norm(
                    Rotation.from_matrix(target.T @ tfs_t[model.link_joint_index(f.robot), :3, :3]).as_rotvec()
                )
            )
        )
        assert ang < 0.05, f.robot
