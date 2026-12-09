"""EngineAI PM01 Edu and T800 humanoids (``engineai_pm01``, ``engineai_t800``): asset fetching, robot configs,
collision sets, evaluation keypoints, locomotion configs, offline retargeting with evaluation, and streaming
teleoperation.

The kinematic checks need the fetched models (``scripts/setup/fetch_assets.py --groups engineai_pm01
engineai_t800``); the retargeting, evaluation and teleoperation checks also need the LAFAN1 clips
(``<data>/datasets/locomotion/lafan1_{soma,smplx}``) and, for SMPL-X, the SMPL-X body models. Each is skipped when
what it needs is missing, so the file runs data-free.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

COMMIT = "c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e"
ROBOTS = {
    "engineai_pm01": {
        "folder": "robots/engineai_pm01",
        "vendor": "urdf/serial_pm01_edu.urdf",
        "urdf": "urdf/serial_pm01_edu_emr.urdf",
        "dof": 24,
        "head": ("J23_HEAD_YAW",),
        "torso": "LINK_TORSO_YAW",
        "waist": "J12_WAIST_YAW",
        "ankle_drop": 0.0463,
        "upper_arm_out_deg": 3.6,
        "forearm_fwd_deg": 7.8,
        "sole_mm": 1.04,
        "forearm_t_pose_deg": 0.05,
    },
    "engineai_t800": {
        "folder": "robots/engineai_t800",
        "vendor": "urdf/serial_t800.urdf",
        "urdf": "urdf/serial_t800_emr.urdf",
        "dof": 25,
        "head": ("J23_HEAD_PITCH", "J24_HEAD_YAW"),
        "torso": "LINK_WAIST_YAW",
        "waist": "J12_TORSO_YAW",
        "ankle_drop": 0.0665,
        "upper_arm_out_deg": 4.1,
        "forearm_fwd_deg": 5.9,
        "sole_mm": 1.02,
        "forearm_t_pose_deg": 0.65,  # the forearm line splays 0.6 deg more than the upper arm (4.7 vs 4.1 deg)
    },
}
robots = pytest.mark.parametrize("robot", list(ROBOTS))


def _urdf(robot: str, which: str = "urdf") -> Path:
    return paths.ASSETS_DIR / ROBOTS[robot]["folder"] / ROBOTS[robot][which]


def _needs_assets(robot: str) -> None:
    if not _urdf(robot).is_file():
        pytest.skip(f"{robot} assets not fetched (scripts/setup/fetch_assets.py --groups {robot})")


def _urdf_joints(path: Path) -> dict[str, ET.Element]:
    return {j.get("name"): j for j in ET.parse(path).getroot().iter("joint")}


def _urdf_limits(robot: str) -> dict[str, tuple[float, float, float]]:
    return {n: tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for n, j in _urdf_joints(_urdf(robot)).items() if j.get("type") == "revolute"}


def _fetch_assets(monkeypatch):
    spec = importlib.util.spec_from_file_location("emr_fetch_assets_engineai",
                                                  paths.REPO_ROOT / "scripts/setup/fetch_assets.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ fetching (data-free)

def test_fetch_groups_pin_the_vendor_repository(monkeypatch):
    fa = _fetch_assets(monkeypatch)
    for robot, folder in (("engineai_pm01", "pm01_edu"), ("engineai_t800", "t800")):
        g = fa.GROUPS[robot]
        assert g.repo == "https://github.com/engineai-robotics/engineai_robotics_description" and g.commit == COMMIT
        assert g.items == {ROBOTS[robot]["folder"]: folder}
        assert "nspecified" in g.license  # the repository has no licence file
        sp = fa.SPARSE[robot]
        assert sp.licence is None and sp.derive is not None and sp.notices == ("/README_EN.md",)
        vendor, derived, model, dof = fa.ENGINEAI_URDF[robot]
        assert (vendor, derived, model) == (ROBOTS[robot]["vendor"], ROBOTS[robot]["urdf"], folder)
        assert dof.startswith(f"{ROBOTS[robot]['dof']} DoF")


def test_derived_urdf_points_at_obj_meshes_and_collides_with_them(monkeypatch, tmp_path):
    fa = _fetch_assets(monkeypatch)
    (tmp_path / "urdf").mkdir()
    (tmp_path / "meshes").mkdir()
    for name in ("LINK_BASE.obj", "LINK_HEAD.STL"):
        (tmp_path / "meshes" / name).write_text("", encoding="utf-8")
    pkg = "package://resource/robot/pm01_edu/meshes/"
    (tmp_path / "urdf/serial_pm01_edu.urdf").write_bytes((
        '<?xml version="1.0"?>\r\n<robot name="pm01">\r\n'
        f'<link name="LINK_BASE"><visual><origin xyz="0 0 0.1"/><geometry><mesh filename="{pkg}LINK_BASE.dae"/>'
        '</geometry></visual><collision><geometry><sphere radius="0.1"/></geometry></collision></link>\r\n'
        f'<link name="LINK_HEAD"><visual><geometry><mesh filename="{pkg}LINK_HEAD.STL"/></geometry></visual></link>\r\n'
        '<link name="LINK_FOOT_L"><visual><geometry><sphere radius="0.02"/></geometry></visual></link>\r\n'
        '<joint name="J" type="revolute"><parent link="LINK_BASE"/><child link="LINK_HEAD"/><axis xyz="0 0 1"/>'
        '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>\r\n</robot>\r\n').encode("utf-8"))
    counts = fa.derive_engineai_urdf(tmp_path, "engineai_pm01")
    assert counts == {"obj": 1, "collision_primitives": 1, "collision_meshes": 2, "markers": 1}
    raw = (tmp_path / "urdf/serial_pm01_edu_emr.urdf").read_bytes()
    assert b"\r" not in raw and b'filename="package://' not in raw
    root = ET.fromstring(raw.decode("utf-8"))
    links = {link.get("name"): link for link in root.iter("link")}
    for name, mesh in (("LINK_BASE", "../meshes/LINK_BASE.obj"), ("LINK_HEAD", "../meshes/LINK_HEAD.STL")):
        assert links[name].find("visual/geometry/mesh").get("filename") == mesh
        assert links[name].find("collision/geometry/mesh").get("filename") == mesh
        assert len(links[name].findall("collision")) == 1
    assert links["LINK_BASE"].find("collision/origin").get("xyz") == "0 0 0.1"
    assert not list(links["LINK_FOOT_L"])
    assert root.find("joint/limit").get("upper") == "1"
    # a mesh the vendor did not ship as OBJ is an error, not a silent COLLADA reference
    (tmp_path / "meshes/LINK_BASE.obj").unlink()
    with pytest.raises(RuntimeError, match="LINK_BASE"):
        fa.derive_engineai_urdf(tmp_path, "engineai_pm01")


# ------------------------------------------------------------------ configs (data-free)

@robots
def test_config_parses_and_is_registered(robot):
    cfg = HumanoidConfig.load(robot)
    spec = ROBOTS[robot]
    assert cfg.path == f"robots/{robot}.json" and params.ROBOTS[robot].status == "implemented"
    assert params.ROBOTS[robot].config_path.is_file()
    assert cfg.urdf == f"{spec['folder']}/{spec['urdf']}" and cfg.root_link == "LINK_BASE"
    assert len(cfg.joint_names) == spec["dof"]
    assert not [j for j in cfg.joint_names if "WRIST" in j]  # no wrist: the hands ride on the forearms
    assert set(spec["head"]) | {spec["waist"]} <= set(cfg.joint_names)
    ee = cfg.end_effectors
    for side in "LR":
        hand, foot = ("left" if side == "L" else "right") + "_hand", ("left" if side == "L" else "right") + "_foot"
        assert cfg.joint_to_child[ee[hand].parent_joint] == f"LINK_ELBOW_YAW_{side}"
        assert cfg.joint_to_child[ee[foot].parent_joint] == f"LINK_ANKLE_ROLL_{side}"
        assert ee[foot].offset[2] == pytest.approx(-cfg.ankle_height)
    assert cfg.ankle_height == pytest.approx(spec["ankle_drop"])
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == f"config:robots/collision/{robot}.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 200
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, robot).is_file()
    soma = json.loads(params.task_config_path("locomotion", "soma", robot).read_text(encoding="utf-8"))
    assert soma["base"] == f"locomotion/smplx_to_{robot}.json" and soma["human_model"] == "soma"
    from extreme_motion_retargeting.tasks.teleop import SHIPPED_LOCOMOTION_ROBOTS

    assert robot in SHIPPED_LOCOMOTION_ROBOTS


@robots
def test_config_files_hold_no_absolute_paths(robot):
    files = [params.ROBOTS[robot].config_path,
             params.task_config_path("locomotion", "smplx", robot),
             params.task_config_path("locomotion", "soma", robot)]
    files += [paths.CONFIG_DIR / f"robots/collision/{robot}{s}.yml" for s in ("", "_capsules", "_floor_points")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "/home/" not in text and "/tmp/" not in text and "/mnt/" not in text, f


@robots
def test_collision_sets_are_relative_and_cover_the_links(robot):
    import yaml

    cfg = HumanoidConfig.load(robot)
    loc = json.loads(params.task_config_path("locomotion", "smplx", robot).read_text(encoding="utf-8"))
    sources = {
        "spheres": resolve_sphere_source(cfg.collision_spheres["fitted"]),
        "capsules": resolve_sphere_source(loc["self_collision"]["capsules"]),
        "floor_points": resolve_sphere_source(loc["floor"]["constraint"]["body_points"]["source"]),
    }
    for kind, path in sources.items():
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))["meta"]
        assert meta["robot"] == robot, kind
        assert meta["source_model"] == f"assets:{cfg.urdf}", kind
        assert len(meta["source_model_sha256"]) == 64, kind
    spheres = yaml.safe_load(sources["spheres"].read_text(encoding="utf-8"))
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    feet = {"LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"}
    assert set(spheres["floor_points"]) == feet
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    # pairs that overlap at the zero pose (PM01: the claws against the hip housings) are dropped from the
    # sphere set and put back for the solve as extra pairs, which may not overlap more than at the zero pose
    dropped = {tuple(sorted(p)) for p in spheres["meta"]["self_collision"]["dropped_overlap_at_zero_pose"]}
    extra = {tuple(sorted(p)) for p in loc["self_collision"].get("extra_pairs", [])}
    assert extra == dropped and loc["self_collision"]["zero_pose_clearance"] is True
    assert bool(dropped) == (robot == "engineai_pm01")
    capsules = yaml.safe_load(sources["capsules"].read_text(encoding="utf-8"))["capsules"]
    assert set(capsules) == set(cfg.link_names)
    for link in ("LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R", *feet):
        assert len(capsules[link]) == 2, link  # the forearms with the hands, and the feet, carry two capsules
    floor = yaml.safe_load(sources["floor_points"].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) <= set(cfg.link_names) - feet and len(floor) >= len(cfg.link_names) - 3


# ------------------------------------------------------------------ kinematics (assets)

@robots
def test_derived_urdf_keeps_the_vendor_kinematics(robot):
    _needs_assets(robot)
    vendor, derived = _urdf_joints(_urdf(robot, "vendor")), _urdf_joints(_urdf(robot))
    assert set(vendor) == set(derived)
    for name, j in vendor.items():
        d = derived[name]
        assert d.get("type") == j.get("type"), name
        for tag in ("origin", "axis", "limit"):
            a, b = j.find(tag), d.find(tag)
            assert (a is None) == (b is None) and (a is None or a.attrib == b.attrib), (name, tag)
        assert d.find("parent").get("link") == j.find("parent").get("link")
        assert d.find("child").get("link") == j.find("child").get("link")
    root = ET.parse(_urdf(robot)).getroot()
    assert not [
        m for m in root.iter("mesh") if m.get("filename").startswith("package://") or ".dae" in m.get("filename")
    ]
    for link in root.iter("link"):
        vis = [v.find("geometry/mesh").get("filename") for v in link.findall("visual")]
        col = [c.find("geometry/mesh").get("filename") for c in link.findall("collision")]
        assert vis == col, link.get("name")
        for mesh in vis:
            assert (_urdf(robot).parent / mesh).is_file(), mesh


@robots
def test_joints_and_limits_follow_the_urdf(robot):
    _needs_assets(robot)
    cfg = HumanoidConfig.load(robot)
    urdf = {
        n: j.find("child").get("link") for n, j in _urdf_joints(_urdf(robot)).items() if j.get("type") == "revolute"
    }
    assert cfg.joint_to_child == urdf
    limits = _urdf_limits(robot)
    loc = json.loads(params.task_config_path("locomotion", "smplx", robot).read_text(encoding="utf-8"))["joint_limits"]
    vel = loc["velocity_overrides"]  # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps)
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert v <= min(limits[joint][2], 14.9) and v > min(limits[joint][2], 14.9) - 1e-3, joint
    ov = loc["overrides"]
    for joint, (lo, hi) in ov.items():
        assert limits[joint][0] <= lo <= hi <= limits[joint][1], joint
    for joint in ROBOTS[robot]["head"]:
        assert ov[joint] == [0.0, 0.0]
    w = ov[ROBOTS[robot]["waist"]]
    assert w[0] == -w[1] and w[1] > 1.2  # symmetric waist yaw
    # the arm axes are not mirrored: both shoulder pitch caps and both elbow (extension) caps are positive
    j = {k[4:]: k for k in cfg.joint_names}
    assert ov[j["SHOULDER_PITCH_L"]][1] == ov[j["SHOULDER_PITCH_R"]][1] == 1.149
    assert ov[j["SHOULDER_YAW_L"]] == [-1.4, 2.0] and ov[j["SHOULDER_YAW_R"]] == [-2.0, 1.4]
    bend = np.radians(ROBOTS[robot]["forearm_fwd_deg"])
    for side in "LR":
        assert ov[j[f"ELBOW_PITCH_{side}"]][1] == pytest.approx(bend + 0.05, abs=0.01)
        assert ov[j[f"HIP_PITCH_{side}"]][0] == -2.53
        assert ov[j[f"HIP_YAW_{side}"]][0] == -ov[j[f"HIP_YAW_{side}"]][1]
    assert ov[j["HIP_ROLL_L"]][1] == -ov[j["HIP_ROLL_R"]][0] == 1.6


@robots
def test_zero_pose_offsets_and_t_pose(robot):
    _needs_assets(robot)
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load(robot)
    model = load_humanoid(robot)
    assert model.spheres == "fitted" and model.robot.nq == 7 + ROBOTS[robot]["dof"] and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("LINK_BASE"), :3, 3], [0, 0, cfg.default_base_height])
    for side in "LR":  # the sole is about 1 mm above the floor
        ankle = tfs[model.link_joint_index(f"LINK_ANKLE_ROLL_{side}"), :3, 3]
        assert ankle[2] == pytest.approx(cfg.ankle_height + 1e-3 * ROBOTS[robot]["sole_mm"], abs=3e-4)
        # every link frame is aligned with the pelvis at the zero pose
        np.testing.assert_allclose(tfs[model.link_joint_index(f"LINK_ELBOW_YAW_{side}"), :3, :3], np.eye(3), atol=1e-12)
    q0 = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q0)).min() > 0.0
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    raw = json.loads(params.task_config_path("locomotion", "smplx", robot).read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    match = {f["robot"]: f["match_pose"] for f in raw["frames"]}
    out = float(match["LINK_SHOULDER_YAW_L"][2:])
    assert 90.0 - out == pytest.approx(ROBOTS[robot]["upper_arm_out_deg"], abs=0.05)
    assert match["LINK_SHOULDER_YAW_R"] == f"z{out:g}"
    # Independent check with the robot's own joint axes: the human T-pose (identity canonical rotations) gives
    # the upper-arm link rotation of the robot with the shoulders rolled out to horizontal, and the forearm
    # link rotation with the elbows also opened by the zero-pose forearm bend (both elbow axes ~ +y). (The leg
    # frames are left out: the canted hip pitch axes cannot straighten the zero-pose leg lines exactly.)
    j = {k[4:]: k for k in cfg.joint_names}
    q = np.array(q0)
    elbow = np.radians(ROBOTS[robot]["forearm_fwd_deg"])
    for joint, value in (("SHOULDER_ROLL_L", np.radians(out)), ("SHOULDER_ROLL_R", -np.radians(out)),
                         ("ELBOW_PITCH_L", elbow), ("ELBOW_PITCH_R", elbow)):
        q[7 + model.joint_names.index(j[joint])] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for human in ("smplx", "soma"):
        loc_cfg = load_locomotion_config(params.task_config_path("locomotion", human, robot))
        assert {f.robot for f in loc_cfg.frames} <= set(cfg.link_names)
        for f in loc_cfg.frames:
            if not f.robot.startswith(("LINK_SHOULDER_YAW", "LINK_ELBOW_YAW")):
                continue
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
            ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
            assert ang < (0.05 if "SHOULDER" in f.robot else ROBOTS[robot]["forearm_t_pose_deg"]), (human, f.robot)


@robots
def test_evaluation_keypoints_lie_on_the_limb_lines(robot):
    _needs_assets(robot)
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load(robot)
    mj = MjRobotModel(cfg)
    kp = mj.zero_pose_keypoints()
    m, d = mj.model, mj.data

    def axis_distance(point: np.ndarray, body: str) -> float:
        b = m.body(body).id
        axis = d.xmat[b].reshape(3, 3) @ m.jnt_axis[m.body_jntadr[b]]
        r = point - d.xpos[b]
        return float(np.linalg.norm(r - (r @ axis) * axis))

    for s, side in (("l", "L"), ("r", "R")):
        # shoulders where the shoulder pitch axis crosses the upper-arm twist axis, wrists on the forearm twist axis
        assert axis_distance(kp[f"{s}_shoulder"], f"LINK_SHOULDER_YAW_{side}") < 1e-4
        assert axis_distance(kp[f"{s}_shoulder"], f"LINK_SHOULDER_PITCH_{side}") < 1e-4
        assert axis_distance(kp[f"{s}_wrist"], f"LINK_ELBOW_YAW_{side}") < 1e-4
        assert axis_distance(kp[f"{s}_elbow"], f"LINK_ELBOW_PITCH_{side}") < 1e-6
        # the elbow lies in the hinge's plane through the shoulder, so the hanging upper arm scores as its twist axis
        b = m.body(f"LINK_ELBOW_PITCH_{side}").id
        hinge = d.xmat[b].reshape(3, 3) @ m.jnt_axis[m.body_jntadr[b]]
        assert abs((kp[f"{s}_elbow"] - kp[f"{s}_shoulder"]) @ hinge) < 1e-5
        ua = kp[f"{s}_elbow"] - kp[f"{s}_shoulder"]
        assert np.degrees(np.arctan2(abs(ua[1]), -ua[2])) == pytest.approx(ROBOTS[robot]["upper_arm_out_deg"], abs=0.05)
        fa = kp[f"{s}_wrist"] - kp[f"{s}_elbow"]
        assert np.degrees(np.arctan2(fa[0], -fa[2])) == pytest.approx(ROBOTS[robot]["forearm_fwd_deg"], abs=0.05)
        # legs: the hip is fixed in the pelvis under hip pitch and roll; knee and ankle on the leg's side plane
        for joint in ("HIP_PITCH", "HIP_ROLL"):
            if robot == "engineai_pm01":  # the canted hip pitch axis crosses the hip roll axis
                assert axis_distance(kp[f"{s}_hip"], f"LINK_{joint}_{side}") < 1e-4, joint
        assert axis_distance(kp[f"{s}_hip"], f"LINK_HIP_ROLL_{side}") < 1e-4
        for joint in ("knee", "ankle"):
            assert kp[f"{s}_{joint}"][1] == pytest.approx(kp[f"{s}_hip"][1], abs=2e-3), (s, joint)
    assert kp["torso"][2] > kp["pelvis"][2]
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is the sole, about 1 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert mj.lowest_point(q0) == pytest.approx(1e-3 * ROBOTS[robot]["sole_mm"], abs=3e-4)
    # the collision geometry is the visual meshes: nothing extra for the evaluation to add
    assert set(mj.eval_geoms) == set(mj.collision_geoms)


# ------------------------------------------------------------------ retargeting, evaluation, teleop (assets + data)

CLIP = "walk1_subject1"
FRAMES = 90


def _clip(robot: str, human: str):
    _needs_assets(robot)
    src = paths.resolve_data_path(f"lafan1_{human}/{CLIP}.npz")
    if not src.is_file():
        pytest.skip(f"LAFAN1 {human} clips not found (data/datasets/locomotion/lafan1_{human})")
    if human == "soma":
        from extreme_motion_retargeting.human.soma import load_soma_npz

        return load_soma_npz(src).slice(0, FRAMES)
    if not (paths.default_body_models_dir() / "smplx" / "SMPLX_NEUTRAL.npz").is_file():
        pytest.skip("SMPL-X body models not found (set EMR_BODY_MODELS_DIR or EMR_DATA_DIR)")
    pytest.importorskip("torch")
    from extreme_motion_retargeting.human.smplx import load_smplx_npz

    return load_smplx_npz(src).slice(0, FRAMES)


@robots
@pytest.mark.parametrize("human", ["soma", "smplx"])
def test_lafan1_clip_retargets_with_self_collision_and_floor(robot, human):
    motion = _clip(robot, human)
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(robot, human_model=human)
    assert eng.self_collision and eng.floor
    res = eng.retarget(motion)
    assert res.robot == robot and res.num_frames == FRAMES
    sanity = eng.sanity(res.q)
    assert sanity["nonfinite"] == 0 and sanity["sphere_bottom_min"] > -1e-3
    assert sanity["self_collision_min_dist"] > -1e-3
    # MuJoCo evaluation on the robot's evaluation geometry against the source motion
    mj = MjRobotModel(robot)
    order = [res.joint_names.index(n) for n in mj.joint_names]
    row, _ = evaluate_trajectory(mj, human_reference(motion), res.root_pos, res.root_quat, res.dof_pos[:, order],
                                 res.fps)
    assert row["limb_err_mean_deg"] < 6.0 and row["root_rot_err_deg"] < 15.0, row
    assert row["foot_pen_max_m"] < 2e-3 and row["body_pen_frac"] == 0.0
    assert row["self_coll_frac"] == 0.0 and row["jl_frac"] == 0.0 and row["step_events"] == 0


@robots
@pytest.mark.parametrize("mode", ["full", "five_point", "four_point"])
def test_streaming_teleop_is_causal_fast_and_stays_above_the_floor(robot, mode):
    motion = _clip(robot, "soma")
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.locomotion import foot_lowest
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.tasks.teleop import (
        FivePointFrame,
        FourPointFrame,
        FullBodyFrame,
        LocomotionTeleopRetargeter,
        Pose,
    )

    tele = LocomotionTeleopRetargeter(robot, mode=mode, human_model="soma")
    cal = tele.calibrate_from_motion(motion)
    assert cal.leg_scale > 0.0
    assert tele.warmup() >= 0.0
    if mode == "full":
        frames = [FullBodyFrame.from_motion(motion, t) for t in range(FRAMES)]
    elif mode == "five_point":
        frames = [FivePointFrame.from_motion(motion, t) for t in range(FRAMES)]
    else:
        frames = [FourPointFrame.from_motion(motion, t) for t in range(FRAMES)]
    tele.reset()
    steps = [tele.step(f) for f in frames]
    stats = tele.latency_stats()
    assert stats.count == FRAMES and stats.p50_ms < 25.0, stats
    q = np.stack([s.q for s in steps])
    assert np.all(np.isfinite(q))
    q_min, q_max = tele.joint_limits
    assert float(np.max(q_min - q[:, 7:])) < 1e-5 and float(np.max(q[:, 7:] - q_max)) < 1e-5
    # hands follow the trackers (position only: no wrist), feet and soles stay on or above the floor
    hand = np.array([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps[10:]])
    assert np.median(hand) < 0.08, np.median(hand)
    mj = MjRobotModel(robot)
    names = list(tele._model.joint_names)  # q[7:] order
    order = [names.index(n) for n in mj.joint_names]
    tr = mj.run(q[:, :3], q[:, 3:7], q[:, 7:][:, order])
    sole = foot_lowest(tr.foot_points, tr.foot_radius)[0]
    assert float(sole.min()) > -3e-3 and float(np.max(tr.floor_pen_body)) < 3e-3
    # strictly causal: changing the trackers from frame 45 on leaves frames 0..44 bit-identical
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
            import dataclasses

            moved.append(dataclasses.replace(f, right_hand=Pose(f.right_hand.pos + np.array([0.0, 0.05, 0.05]),
                                                                f.right_hand.quat_wxyz)))
    tele.reset()
    steps_b = [tele.step(f) for f in moved]
    for t in range(split):
        np.testing.assert_array_equal(steps[t].q, steps_b[t].q)
    assert not np.allclose(steps[-1].q, steps_b[-1].q)
