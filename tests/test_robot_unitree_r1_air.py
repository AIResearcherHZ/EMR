"""Unitree R1 Air humanoid (``unitree_r1_air``): asset pin, robot config, collision sets, evaluation keypoints,
locomotion configs, offline retargeting (SMPL-X and SOMA, with self-collision and the floor), the MuJoCo evaluation and
streaming teleoperation in its three modes.

Runs without datasets or body models (a hand-made SMPL-X-like subject). The kinematic, retargeting, evaluation and
teleop checks need the fetched model (``scripts/setup/fetch_assets.py --groups unitree_ros``) and are skipped
without it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr import params, paths
from emr.human.body import HumanMotion
from emr.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source
from emr.tasks.locomotion.offsets import SMPLX_TO_WORLD, canonical_rotation

ROBOT = "unitree_r1_air"
URDF_REL = "robots/unitree_r1_air/R1_AIR.urdf"
URDF = paths.ASSETS_DIR / URDF_REL
needs_assets = pytest.mark.skipif(
    not URDF.is_file(), reason="Unitree R1 Air assets not fetched (scripts/setup/fetch_assets.py --groups unitree_ros)")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# no wrist: the forearm and hand are one link with the elbow; the hand end effector is the R1's wrist point on it
ARMS = ("left_elbow_link", "right_elbow_link")
WRIST_POINT = {"left": [0.11218, -0.03002, -0.011702], "right": [0.11218, 0.03002, -0.011702]}
# the ankle linkage and the IMU are fixed links: no joint, MuJoCo and frax fuse them into their moving parents
FIXED_LINKS = ("ankle_A_link", "ankle_B_link", "ankle_A_rod_link", "ankle_B_rod_link", "ankle_constraint_A_link",
               "ankle_constraint_B_link", "imu_in_pelvis_link")


def _fetch_assets():
    path = paths.REPO_ROOT / "scripts" / "setup" / "fetch_assets.py"
    spec = importlib.util.spec_from_file_location("emr_scripts_setup_fetch_assets_r1_air", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _urdf_limits() -> dict[str, tuple[float, float, float]]:
    root = ET.parse(URDF).getroot()
    return {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for j in root.iter("joint") if j.get("type") == "revolute"}


# ---------------------------------------------------------------- configs (no assets needed)


def test_asset_is_pinned_in_the_unitree_ros_group():
    fetch = _fetch_assets()
    group = fetch.GROUPS["unitree_ros"]
    assert group.items["robots/unitree_r1_air"] == "robots/r1_air_description"
    assert group.commit == "38a9b00ecbff0b70e85a7627eb9c65db9a2341f7" and group.license == "BSD-3-Clause"
    assert fetch.CHECKSUMS["unitree_ros"][URDF_REL] == (
        "d559a91a6cceefccc2f042ff6d87153d095aeb2877d0bb783aee6c04a828c374"
    )
    assert params.ROBOTS[ROBOT].asset == "unitree_ros"


def test_config_parses_and_is_registered():
    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/unitree_r1_air.json" and params.ROBOTS[ROBOT].config_path.is_file()
    assert params.ROBOTS[ROBOT].status == "implemented" and ROBOT not in params.TODO_ROBOTS
    assert cfg.urdf == URDF_REL and cfg.root_link == "pelvis_link" and cfg.evaluation["model"] == URDF_REL
    # 20 DoF: 12 leg, 8 arm (shoulder pitch / roll / yaw, elbow); no waist, wrist or head joints
    assert len(cfg.joint_names) == 20
    assert not any(k in j for j in cfg.joint_names for k in ("waist", "wrist", "head"))
    # the R1's legs and arms: the same joints, child links and leg / arm link frames
    r1 = HumanoidConfig.load("unitree_r1")
    assert all(r1.joint_to_child[j] == link for j, link in cfg.joint_to_child.items())
    assert not any(f in link for link in cfg.link_names for f in FIXED_LINKS)
    for side in ("left", "right"):
        foot, hand = cfg.end_effectors[f"{side}_foot"], cfg.end_effectors[f"{side}_hand"]
        assert cfg.joint_to_child[foot.parent_joint] == f"{side}_ankle_roll_link"  # the ankle pitches, then rolls
        np.testing.assert_allclose(foot.offset, [0.04, 0.0, -cfg.ankle_height])
        assert cfg.joint_to_child[hand.parent_joint] == f"{side}_elbow_link"
        np.testing.assert_allclose(hand.offset, WRIST_POINT[side])
        assert cfg.evaluation["keypoints"][f"{side[0]}_wrist"] == {"body": f"{side}_elbow_link",
                                                                   "offset": WRIST_POINT[side]}
    # no waist: the torso keypoint is the point of the rigid torso where the R1's waist joints place its torso frame
    assert cfg.evaluation["keypoints"]["torso"] == {"body": "pelvis_link", "offset": [0.0325, 0.0, 0.049]}
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/unitree_r1_air.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, ROBOT).is_file()
    soma = json.loads(params.task_config_path("locomotion", "soma", ROBOT).read_text(encoding="utf-8"))
    assert soma["base"] == "locomotion/smplx_to_unitree_r1_air.json" and soma["human_model"] == "soma"


def test_config_files_hold_no_absolute_paths():
    files = [params.ROBOTS[ROBOT].config_path,
             params.task_config_path("locomotion", "smplx", ROBOT),
             params.task_config_path("locomotion", "soma", ROBOT)]
    files += [paths.CONFIG_DIR / f"robots/collision/unitree_r1_air{s}.yml" for s in ("", "_capsules", "_floor_points")]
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
    pin = _fetch_assets().CHECKSUMS["unitree_ros"][URDF_REL]
    for kind, path in sources.items():
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))["meta"]
        assert meta["robot"] == ROBOT, kind
        assert meta["source_model"] == f"assets:{URDF_REL}", kind
        assert meta["source_model_sha256"] == pin, kind
    spheres = yaml.safe_load(sources["spheres"].read_text(encoding="utf-8"))
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    assert set(spheres["floor_points"]) == set(FEET)
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    capsules = yaml.safe_load(sources["capsules"].read_text(encoding="utf-8"))
    assert capsules["meta"]["mirror"] is True
    # the knee capsules also cover the lower shank and the ankle rods, which only the visual meshes have
    assert capsules["meta"]["supplement_links"] == ["left_knee_link", "right_knee_link"]
    assert set(capsules["capsules"]) == set(cfg.link_names)
    for link in (*ARMS, *FEET, "pelvis_link"):
        assert len(capsules["capsules"][link]) == 2, link  # the forearm-and-hand links, feet and torso carry two
    floor = yaml.safe_load(sources["floor_points"].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) <= set(cfg.link_names) - set(FEET)


def test_locomotion_config_without_waist_and_wrist():
    """No waist: the pelvis (the rigid pelvis-torso-head shell) takes the human spine1 rotation and no torso frame is
    tracked. No wrist: the forearm-and-hand link tracks the forearm, no frame tracks the human wrist, and the upper-body
    scaling chain ends at the elbow. The rest is the R1's config."""
    from emr.tasks.locomotion.config import load_locomotion_config

    r1 = json.loads(params.task_config_path("locomotion", "smplx", "unitree_r1").read_text(encoding="utf-8"))
    raw = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    for human in ("smplx", "soma"):
        cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
        by_robot = {f.robot: f for f in cfg.frames}
        root = by_robot["pelvis_link"]
        assert root.position == "root" and root.rot_joint == ("spine1" if human == "smplx" else "Spine1"), human
        assert set(by_robot) == {"pelvis_link", *FEET, *ARMS, "left_hip_yaw_link", "right_hip_yaw_link",
                                 "left_knee_link", "right_knee_link", "left_shoulder_yaw_link",
                                 "right_shoulder_yaw_link"}, human
        assert not any("wrist" in f.human.lower() or "hand" in f.human.lower() for f in cfg.frames), human
        assert cfg.self_collision.capsules == "config:robots/collision/unitree_r1_air_capsules.yml"
    for side in raw["scaling"]["upper"]["robot"]:
        assert side[-1] in ARMS
    # every other frame and weight is the R1's (the root differs in its human rotation joint only); the rotation
    # offsets, derived from the Air's own zero pose, match the R1's to 2e-6 (the left arm's URDF frames differ by
    # rounding)
    r1_frames = {f["robot"]: f for f in r1["frames"]}
    for f in raw["frames"]:
        ref = r1_frames[f["robot"]]
        drop = ("human_rot", "rot_offset_wxyz") if f["robot"] == "pelvis_link" else ("rot_offset_wxyz",)
        assert {k: v for k, v in f.items() if k not in drop} == {k: v for k, v in ref.items() if k not in drop}
        np.testing.assert_allclose(f["rot_offset_wxyz"], ref["rot_offset_wxyz"], atol=2e-6, err_msg=f["robot"])
    for key in ("gain", "damping", "contact_lock", "smoothing", "solver", "arm_frames", "rest_calibration"):
        if key == "damping":
            assert raw[key]["groups"] == {k: v for k, v in r1[key]["groups"].items() if k != "wrist"}
        else:
            assert raw[key] == r1[key], key


# ---------------------------------------------------------------- kinematics (assets needed)


@needs_assets
def test_joints_and_limits_follow_the_urdf():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    fixed = {j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "fixed"}
    sided = {f"{s}_{f}" for s in ("left", "right") for f in FIXED_LINKS[:6]}
    assert sided | {"imu_in_pelvis_link"} == fixed
    limits = _urdf_limits()
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))["joint_limits"]
    # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps), never above the URDF
    vel = loc["velocity_overrides"]
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert v <= min(limits[joint][2], 14.9) and v > min(limits[joint][2], 14.9) - 1e-3, joint
    # the narrowed arm limits stay inside the URDF ranges; left and right share their axes
    ov = loc["overrides"]
    for joint, (lo, hi) in ov.items():
        assert limits[joint][0] <= lo <= hi <= limits[joint][1], joint
    assert ov["left_shoulder_pitch_joint"] == ov["right_shoulder_pitch_joint"]
    assert ov["left_elbow_joint"] == ov["right_elbow_joint"]
    assert ov["left_shoulder_yaw_joint"] == [-ov["right_shoulder_yaw_joint"][1], -ov["right_shoulder_yaw_joint"][0]]


# The robot's T-pose: shoulders rolled out to horizontal, elbows straightened from the 90 deg zero-pose bend.
T_POSE = {"left_shoulder_roll_joint": np.pi / 2, "right_shoulder_roll_joint": -np.pi / 2,
          "left_elbow_joint": np.pi / 2, "right_elbow_joint": np.pi / 2}


@needs_assets
def test_zero_pose_offsets_and_t_pose():
    from emr.tasks.locomotion.config import load_locomotion_config
    from emr.tasks.locomotion.offsets import matching_offsets_wxyz

    cfg = HumanoidConfig.load(ROBOT)
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 27 and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("pelvis_link"), :3, 3], [0, 0, cfg.default_base_height])
    for foot in FEET:  # the sole (53.2 mm below the ankle) is about 1 mm above the floor
        assert tfs[model.link_joint_index(foot), 2, 3] == pytest.approx(cfg.ankle_height + 0.001, abs=3e-4)
    q0 = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q0)).min() > 0.0
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    raw = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # Independent check with the robot's own joint axes: the human T-pose gives the link rotations of the Air with the
    # shoulders rolled out to horizontal and the elbows straightened from their 90 deg zero-pose bend (positive
    # elbow straightens on both sides).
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
    # T-pose arm geometry on the evaluation keypoints: the left upper arm and forearm reach out level to +y, the right
    # ones to -y (the upper arm and forearm lean 5-6 deg forward of the shoulder roll axis)
    kps = cfg.evaluation["keypoints"]

    def keypoint(name: str) -> np.ndarray:
        spec = kps[name] if isinstance(kps[name], dict) else {"body": kps[name], "offset": [0.0, 0.0, 0.0]}
        tf = tfs_t[model.link_joint_index(spec["body"])]
        return tf[:3, 3] + tf[:3, :3] @ np.asarray(spec["offset"])

    for s, sign in (("l", 1.0), ("r", -1.0)):
        shoulder, elbow, wrist = (keypoint(f"{s}_{j}") for j in ("shoulder", "elbow", "wrist"))
        for seg in (elbow - shoulder, wrist - elbow):
            assert sign * seg[1] > 0.1, s
            assert np.degrees(np.arccos(sign * seg[1] / np.linalg.norm(seg))) < 7.0, s


@needs_assets
def test_evaluation_keypoints_lie_on_the_limb_planes():
    pytest.importorskip("mujoco")
    from emr.eval.robot_model import MjRobotModel, compile_eval_model

    cfg = HumanoidConfig.load(ROBOT)
    robot = MjRobotModel(cfg)
    kp = robot.zero_pose_keypoints()
    # the knee and elbow keypoints are moved along their pitch axes onto the planes of the ankle and wrist
    for s in ("l", "r"):
        assert kp[f"{s}_knee"][1] == pytest.approx(kp[f"{s}_ankle"][1], abs=1e-4), s
        assert kp[f"{s}_hip"][1] == pytest.approx(kp[f"{s}_ankle"][1], abs=3e-3), s
        assert kp[f"{s}_elbow"][1] == pytest.approx(kp[f"{s}_wrist"][1], abs=1e-4), s
        assert kp[f"{s}_shoulder"][1] == pytest.approx(kp[f"{s}_wrist"][1], abs=1e-3), s
    # zero pose: arms down, forearms forward
    for s in ("l", "r"):
        forearm = kp[f"{s}_wrist"] - kp[f"{s}_elbow"]
        assert forearm[0] > 0.1 and abs(forearm[2]) < 0.02, s
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is about 1 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert robot.lowest_point(q0) == pytest.approx(0.001, abs=4e-4)
    # the fixed ankle linkage moves with its parents: the cranks with the shank, the knobs with the foot
    m, geoms = compile_eval_model(cfg)
    bodies = {m.body(b).name for b in range(m.nbody)}
    assert not any(f in b for b in bodies for f in FIXED_LINKS)
    meshes = {m.mesh(int(m.geom_dataid[g])).name: m.body(int(m.geom_bodyid[g])).name for g in geoms.evaluation
              if m.geom_dataid[g] >= 0}
    for s in ("left", "right"):
        assert meshes[f"{s}_ankle_A_link"] == meshes[f"{s}_ankle_B_link"] == f"{s}_knee_link"
        assert meshes[f"{s}_ankle_constraint_A_link"] == f"{s}_ankle_roll_link"
        assert f"{s}_ankle_A_rod_link" not in meshes  # the rods have no collision mesh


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
    """A subject in the robot's zero posture (arms down, forearms forward) sliding forward along +x while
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
def r1_air():
    return load_humanoid(ROBOT)


@pytest.fixture(scope="module")
def offline(r1_air):
    """The registered SMPL-X config (self-collision capsules and floor on) on the synthetic subject, sliding
    at 0.6 m/s: faster than the contact labels' 0.45 m/s, so the stance lock stays off."""
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    engine = LocomotionRetargeter(r1_air, params.task_config_path("locomotion", "smplx", ROBOT))
    motion = synthetic_motion()
    return engine, motion, engine.retarget(motion, bucket=64)


@needs_assets
def test_offline_smplx_with_self_collision_and_floor(offline):
    engine, motion, res = offline
    names = [type(c).__name__ for c in engine.solver.constraints]
    assert any("Floor" in n for n in names) and any("Collision" in n for n in names), names
    q = res.q
    assert q.shape == (motion.num_frames, 27) and np.isfinite(q).all()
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
    knees = [7 + res.joint_names.index(j) for j in ("left_knee_joint", "right_knee_joint")]
    assert np.abs(q[:, knees]).max() > 0.3
    assert res.meta["config"] == "locomotion/smplx_to_unitree_r1_air.json"


@needs_assets
def test_soma_config_gives_the_smplx_solve(r1_air, offline):
    """The SOMA config is the SMPL-X config with the human joints renamed and the rest calibration off:
    on the renamed subject it gives the uncalibrated SMPL-X solve exactly (and the calibrated one up to
    rounding, the synthetic subject's rest arms being canonical)."""
    from emr.tasks.locomotion.config import RestCalibrationSpec, load_locomotion_config
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    _, motion, cal = offline
    smplx = load_locomotion_config("smplx", ROBOT)
    soma = load_locomotion_config("soma", ROBOT)
    assert smplx.rest_calibration.enabled and not soma.rest_calibration.enabled
    uncal = dataclasses.replace(smplx, rest_calibration=RestCalibrationSpec())
    a = LocomotionRetargeter(r1_air, uncal).retarget(motion, bucket=64)
    b = LocomotionRetargeter(r1_air, soma).retarget(_as_soma(motion), bucket=64)
    np.testing.assert_array_equal(a.q, b.q)
    np.testing.assert_allclose(cal.q, b.q, atol=1e-8)
    assert b.meta["config"] == "locomotion/soma_to_unitree_r1_air.json"


@needs_assets
def test_mujoco_evaluation_of_the_offline_solve(offline):
    pytest.importorskip("mujoco")
    from emr.eval.locomotion import evaluate_trajectory, human_reference
    from emr.eval.robot_model import MjRobotModel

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
    from emr.tasks.teleop import (
        SHIPPED_LOCOMOTION_ROBOTS,
        FivePointFrame,
        FourPointFrame,
        FullBodyFrame,
        LocomotionTeleopRetargeter,
    )

    assert ROBOT in SHIPPED_LOCOMOTION_ROBOTS
    motion = synthetic_motion(24, speed=0.005, swing=0.3, squat=0.3, fps=30.0)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="smplx")
    # no wrist: one position-only hand target per side at the wrist point of the forearm-and-hand link
    for side in ("left", "right"):
        (hand,) = retargeter.config.frames_by_role(f"{side}_hand")
        assert hand.robot == f"{side}_elbow_link" and hand.rot_weight == 0.0 and hand.pos_weight > 0.0
        np.testing.assert_allclose(hand.local_offset, WRIST_POINT[side])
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
