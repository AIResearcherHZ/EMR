"""X-Humanoid Tien Kung 3.0 (``tienkung``): robot config, collision sets and locomotion configs.

The kinematic checks need the fetched model (``scripts/setup/fetch_assets.py --groups tienkung``)
and are skipped without it.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.paths import check_relative
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

ROBOT = "tienkung"
URDF = paths.ASSETS_DIR / "robots/tienkung/urdf/tiangong3_emr.urdf"
VENDOR_URDF = paths.ASSETS_DIR / "robots/tienkung/urdf/tiangong3.urdf"
needs_assets = pytest.mark.skipif(not URDF.is_file(),
                                  reason="Tien Kung assets not fetched (scripts/setup/fetch_assets.py --groups tienkung)")


def test_config_parses_and_is_registered():
    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/tienkung.json" and params.ROBOTS[ROBOT].config_path.is_file()
    assert cfg.urdf == "robots/tienkung/urdf/tiangong3_emr.urdf" and cfg.root_link == "pelvis"
    assert len(cfg.joint_names) == 31
    assert {"waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "head_yaw_joint",
            "head_pitch_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "ankle_roll_l_link"
    assert cfg.joint_to_child[cfg.end_effectors["right_hand"].parent_joint] == "wrist_roll_r_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/tienkung.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, ROBOT).is_file()


def test_config_files_hold_no_absolute_paths():
    files = [params.ROBOTS[ROBOT].config_path,
             params.task_config_path("locomotion", "smplx", ROBOT),
             params.task_config_path("locomotion", "soma", ROBOT)]
    files += [paths.CONFIG_DIR / f"robots/collision/tienkung{s}.yml" for s in ("", "_capsules", "_floor_points")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "/home/" not in text and "/tmp/" not in text, f


@needs_assets
def test_joints_follow_the_urdf_and_the_derived_urdf_keeps_the_kinematics():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf

    def joints(path):  # every joint element without the mesh URIs, which the derived URDF rewrites
        return [ET.tostring(j) for j in ET.parse(path).getroot().iter("joint")]

    assert joints(URDF) == joints(VENDOR_URDF)
    for mesh in root.iter("mesh"):
        assert not mesh.get("filename").startswith("package://")
        assert (URDF.parent / mesh.get("filename")).is_file()


@needs_assets
def test_zero_pose_offsets_and_t_pose():
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load(ROBOT)
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 38 and model.robot.has_sc_data
    tfs = model.zero_pose_transforms()
    np.testing.assert_allclose(tfs[model.link_joint_index("pelvis"), :3, 3], [0, 0, cfg.default_base_height])
    ankle = tfs[model.link_joint_index("ankle_roll_l_link"), :3, 3]
    assert ankle[2] == pytest.approx(cfg.ankle_height + 0.0008, abs=3e-4)  # sole 0.8 mm above the floor
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    loc_path = params.task_config_path("locomotion", "smplx", ROBOT)
    raw = json.loads(loc_path.read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # the SMPL-X T-pose gives the link rotations of the robot in a T-pose by its own joint axes: arms
    # raised sideways by the shoulder roll (85 deg past the zero pose's 5 deg), elbows straight
    loc_cfg = load_locomotion_config(loc_path)
    q = np.array(model.robot.default_configuration)
    for joint, value in (("shoulder_roll_l_joint", np.radians(85.0)), ("shoulder_roll_r_joint", -np.radians(85.0))):
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for f in loc_cfg.frames:
        target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
        actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
        ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
        assert ang < 0.2, f.robot  # the waist / hip frames are yawed 0.077 deg in the URDF


def test_fitted_sets_are_relative_and_have_no_overlapping_pairs():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    raw = json.loads(params.ROBOTS[ROBOT].config_path.read_text(encoding="utf-8"))
    assert raw["collision_spheres"]["fitted"]["source"].startswith("config:")
    path = resolve_sphere_source(cfg.collision_spheres["fitted"])
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    assert meta["source_model"] == "assets:robots/tienkung/urdf/tiangong3_emr.urdf"
    assert len(meta["source_model_sha256"]) == 64
    check_relative(meta)
    assert set(data["collision_spheres"]) <= set(cfg.link_names)
    assert set(data["floor_points"]) == {"ankle_roll_l_link", "ankle_roll_r_link"}
    for a, b in cfg.pairs_for("fitted"):
        assert a in data["collision_spheres"] and b in data["collision_spheres"]
    for suffix, key in (("_capsules", "capsules"), ("_floor_points", "floor_points")):
        other_path = paths.CONFIG_DIR / f"robots/collision/tienkung{suffix}.yml"
        other = yaml.safe_load(other_path.read_text(encoding="utf-8"))
        assert other["meta"]["source_model"] == meta["source_model"]
        assert set(other[key]) <= set(cfg.link_names)
    if not URDF.is_file():
        pytest.skip("assets not fetched")
    model = load_humanoid(ROBOT, spheres="fitted")
    q = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q)).min() > 0.0
