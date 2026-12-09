"""Booster Robotics T1 (``booster_t1``, 29 DoF, BoosterRobotics/booster_assets ``robots/T1/T1_29dof.urdf``): robot
config, collision sets, evaluation keypoints, the SMPL-X and SOMA locomotion configs, offline retargeting with
self-collision and floor constraints, MuJoCo evaluation and streaming teleoperation (full, five-point, four-point).

The config checks need nothing. The kinematic, retargeting and teleoperation checks need the fetched model
(``scripts/setup/fetch_assets.py --groups booster_t1``), the evaluation checks MuJoCo (the ``eval`` extra), and the
LAFAN1 checks the converted clips under the data root (``EMR_DATA_DIR``; SMPL-X clips also the SMPL-X body models);
each skips without them.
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

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source
from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, canonical_rotation

ROBOT = "booster_t1"
T1_URDF = paths.ASSETS_DIR / "robots/booster_t1/T1_29dof.urdf"
needs_t1 = pytest.mark.skipif(
    not T1_URDF.is_file(), reason="Booster T1 assets not fetched (scripts/setup/fetch_assets.py --groups booster_t1)")
needs_mujoco = pytest.mark.skipif(importlib.util.find_spec("mujoco") is None,
                                  reason="mujoco not installed (optional 'eval' extra)")
COLLISION_FILES = [paths.CONFIG_DIR / f"robots/collision/booster_t1{s}.yml" for s in ("", "_capsules", "_floor_points")]
LAFAN1 = paths.DATA_DIR / "datasets" / "locomotion"
TELEOP_MODES = ("full", "five_point", "four_point")


def _urdf_limits() -> dict[str, tuple[float, float, float]]:
    root = ET.parse(T1_URDF).getroot()
    return {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for j in root.iter("joint") if j.get("type") == "revolute"}


def _mirror(name: str) -> str:
    return name.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")


# ------------------------------------------------------------------------------------------- configs (no assets)
def test_booster_t1_config_parses():
    from extreme_motion_retargeting.tasks.teleop import SHIPPED_LOCOMOTION_ROBOTS

    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/booster_t1.json" and cfg.urdf == "robots/booster_t1/T1_29dof.urdf"
    assert params.ROBOTS[ROBOT].config_path.is_file() and ROBOT not in params.TODO_ROBOTS
    assert params.ROBOTS[ROBOT].status == "implemented" and ROBOT in SHIPPED_LOCOMOTION_ROBOTS
    assert len(cfg.joint_names) == 29 and cfg.root_link == "trunk"
    assert {"aahead_yaw_joint", "aahead_pitch_joint", "waist_yaw_joint"} <= set(cfg.joint_names)
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_link"
    assert cfg.joint_to_child[cfg.end_effectors["right_hand"].parent_joint] == "right_wrist_roll_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/booster_t1.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    for human in ("smplx", "soma"):
        assert params.task_config_path("locomotion", human, ROBOT).is_file()


def test_booster_t1_config_files_hold_no_absolute_paths():
    files = [
        params.ROBOTS[ROBOT].config_path,
        *COLLISION_FILES,
        params.task_config_path("locomotion", "smplx", ROBOT),
        params.task_config_path("locomotion", "soma", ROBOT),
    ]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "/home/" not in text and "/tmp/" not in text and "/mnt/" not in text and ":\\" not in text, f


def test_booster_t1_collision_files_are_relative():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    sources = [cfg.collision_spheres["fitted"], loc["self_collision"]["capsules"],
               loc["floor"]["constraint"]["body_points"]["source"]]
    assert [resolve_sphere_source(s) for s in sources] == COLLISION_FILES
    fetch = _fetch_assets_module()
    for source in sources:
        assert source.startswith("config:robots/collision/booster_t1")
        meta = yaml.safe_load(resolve_sphere_source(source).read_text(encoding="utf-8"))["meta"]
        assert meta["robot"] == ROBOT and meta["source_model"] == "assets:robots/booster_t1/T1_29dof.urdf"
        # every set was fitted to the URDF that fetch_assets.py --check pins
        assert meta["source_model_sha256"] == fetch.BOOSTER_T1_URDF_SHA256
    data = yaml.safe_load(resolve_sphere_source(sources[0]).read_text(encoding="utf-8"))
    assert set(data["collision_spheres"]) <= set(cfg.link_names)
    for a, b in cfg.pairs_for("fitted"):
        assert a in data["collision_spheres"] and b in data["collision_spheres"]


def test_booster_t1_capsules_and_floor_points_cover_the_links():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    caps = yaml.safe_load(COLLISION_FILES[1].read_text(encoding="utf-8"))
    assert set(caps["capsules"]) == set(cfg.link_names)
    for link in ("trunk", "left_ankle_roll_link", "right_ankle_roll_link"):
        assert len(caps["capsules"][link]) == 2, link  # the trunk and feet carry two capsules
    for link in ("left_wrist_roll_link", "right_wrist_roll_link"):
        assert len(caps["capsules"][link]) == 1, link  # cylindrical hand shell: one axial capsule
    # T1 is left/right symmetric: a pair is excluded from the capsule rows on both sides or on neither
    excluded = {tuple(sorted(p)) for p in caps["exclude_pairs"]}
    assert excluded == {tuple(sorted(map(_mirror, p))) for p in excluded}
    floor = yaml.safe_load(COLLISION_FILES[2].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) == set(cfg.link_names) - {"left_ankle_roll_link", "right_ankle_roll_link"}
    spheres = yaml.safe_load(COLLISION_FILES[0].read_text(encoding="utf-8"))
    assert set(spheres["floor_points"]) == {"left_ankle_roll_link", "right_ankle_roll_link"}


def test_booster_t1_locomotion_configs():
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config

    raw = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))
    ov = raw["joint_limits"]["overrides"]
    assert ov["aahead_yaw_joint"] == [0.0, 0.0] and ov["aahead_pitch_joint"] == [0.0, 0.0]
    assert ov["left_elbow_yaw_joint"][1] == 0.0 and ov["right_elbow_yaw_joint"][0] == 0.0
    soma = json.loads(params.task_config_path("locomotion", "soma", ROBOT).read_text(encoding="utf-8"))
    assert soma["base"] == "locomotion/smplx_to_booster_t1.json" and soma["human_model"] == "soma"
    # The trunk is the root and follows the lower spine (no waist pitch / roll): spine1 tracks the hip-to-shoulder
    # line of the SMPL-X reference best for both inputs, while the fitted SMPL-X spine2 zigzags 20-35 deg off it.
    for human, pelvis, spine in (("smplx", "pelvis", "spine1"), ("soma", "Hips", "Spine1")):
        cfg = load_locomotion_config(human, ROBOT)
        root = cfg.frames[cfg.root_frame]
        assert (root.robot, root.human, root.rot_joint, root.position) == ("trunk", pelvis, spine, "root")
        assert not [f for f in cfg.frames if f.robot == "waist_yaw_link"]  # the pelvis link follows the legs
    # the SOMA config is the SMPL-X one with the joints renamed: same frames, weights and offsets
    smplx_cfg, soma_cfg = load_locomotion_config("smplx", ROBOT), load_locomotion_config("soma", ROBOT)
    assert [(f.robot, f.pos_weight, f.rot_weight, f.rot_offset_wxyz) for f in smplx_cfg.frames] == \
        [(f.robot, f.pos_weight, f.rot_weight, f.rot_offset_wxyz) for f in soma_cfg.frames]


def test_booster_t1_teleop_configs_have_every_role():
    from extreme_motion_retargeting.tasks.teleop import load_locomotion_teleop_config

    for human in ("smplx", "soma"):
        for mode in TELEOP_MODES:
            cfg = load_locomotion_teleop_config(ROBOT, mode=mode, human_model=human)
            roles = [f.role for f in cfg.frames]
            assert "chest" not in roles  # the trunk is the root
            root = cfg.frames_by_role("root")[0]
            assert root.robot == "trunk" and root.rot_joint in ("spine1", "Spine1")
            for side in ("left", "right"):
                (hand,) = cfg.frames_by_role(f"{side}_hand")
                (foot,) = cfg.frames_by_role(f"{side}_foot")
                assert hand.robot == f"{side}_wrist_roll_link" and foot.robot == f"{side}_ankle_roll_link"
                assert hand.pos_weight == cfg.ee_pos_weight and hand.rot_weight == cfg.ee_rot_weight
            assert ("limb" in roles) == (mode == "full")
            # 6 QP substeps keep the feet above the floor in fast turns (LOCOMOTION_SUBSTEPS); a given value wins
            assert cfg.substeps == 6
    assert load_locomotion_teleop_config(ROBOT, substeps=3).substeps == 3
    assert load_locomotion_teleop_config("unitree_g1").substeps == 3


def _fetch_assets_module():
    name = "emr_scripts_setup_fetch_assets"
    if name not in sys.modules:  # registered first: its dataclasses look their module up
        spec = importlib.util.spec_from_file_location(name, paths.REPO_ROOT / "scripts/setup/fetch_assets.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


# --------------------------------------------------------------------------------------- kinematics (assets)
@needs_t1
def test_booster_t1_fetch_check_verifies_the_pinned_urdf(capsys):
    fetch = _fetch_assets_module()
    assert fetch.check(paths.ASSETS_DIR, ["booster_t1"])
    assert "robots/booster_t1/T1_29dof.urdf: ok" in capsys.readouterr().out


@needs_t1
def test_booster_t1_joints_follow_the_urdf():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(T1_URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 36 and model.robot.has_sc_data
    tfs = model.zero_pose_transforms()
    np.testing.assert_allclose(tfs[model.link_joint_index("trunk"), :3, 3], [0, 0, cfg.default_base_height])
    for side in ("left", "right"):  # the sole (43.5 mm below the ankle roll origin) is 0.9 mm above the floor
        ankle = tfs[model.link_joint_index(f"{side}_ankle_roll_link"), :3, 3]
        assert ankle[2] == pytest.approx(cfg.ankle_height + 0.0009, abs=3e-4)
    # the zero pose is a T-pose: the hands straight out sideways at shoulder height
    for side, sign in (("left", 1.0), ("right", -1.0)):
        shoulder = tfs[model.link_joint_index(f"{side}_shoulder_roll_link"), :3, 3]
        hand = tfs[model.link_joint_index(f"{side}_wrist_roll_link"), :3, 3]
        assert sign * (hand[1] - shoulder[1]) > 0.4 and abs(hand[2] - shoulder[2]) < 0.01
    # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps); the overrides stay inside the URDF
    limits = _urdf_limits()
    loc = json.loads(params.task_config_path("locomotion", "smplx", ROBOT).read_text(encoding="utf-8"))["joint_limits"]
    vel = loc["velocity_overrides"]
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert min(limits[joint][2], 14.9) - 1e-2 < v <= min(limits[joint][2], 14.9), joint
    for joint, (lo, hi) in loc["overrides"].items():
        assert limits[joint][0] <= lo <= hi <= limits[joint][1], joint
    assert loc["overrides"]["left_elbow_yaw_joint"] == [limits["left_elbow_yaw_joint"][0], 0.0]
    assert loc["overrides"]["right_elbow_yaw_joint"] == [0.0, limits["right_elbow_yaw_joint"][1]]


@needs_t1
def test_booster_t1_fitted_spheres_do_not_overlap_at_zero_pose():
    model = load_humanoid(ROBOT, spheres="fitted")
    q = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q)).min() > 0.0


@needs_t1
def test_booster_t1_offsets_follow_matching_pose_and_t_pose():
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import matching_offsets_wxyz

    model = load_humanoid(ROBOT, spheres="none")
    tfs = model.zero_pose_transforms()
    loc_path = params.task_config_path("locomotion", "smplx", ROBOT)
    raw = json.loads(loc_path.read_text(encoding="utf-8"))
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # T1's zero pose is the T-pose: the SMPL-X / SOMA T-pose (identity joint rotations) gives its link rotations
    q = np.array(model.robot.default_configuration)
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for human in ("smplx", "soma"):
        loc_cfg = load_locomotion_config(human, ROBOT)
        for f in loc_cfg.frames:
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            rot = Rotation.from_matrix(target.T @ tfs_t[model.link_joint_index(f.robot), :3, :3])
            assert float(np.degrees(np.linalg.norm(rot.as_rotvec()))) < 0.05, (human, f.robot)
    # and the arms of the T-pose bent down (shoulder roll -+90 deg) point down
    q[7 + model.joint_names.index("left_shoulder_roll_joint")] = -np.pi / 2
    q[7 + model.joint_names.index("right_shoulder_roll_joint")] = np.pi / 2
    tfs_d = np.asarray(model.robot.joint_to_world_transforms(q))
    for side in ("left", "right"):
        shoulder = tfs_d[model.link_joint_index(f"{side}_shoulder_roll_link"), :3, 3]
        hand = tfs_d[model.link_joint_index(f"{side}_wrist_roll_link"), :3, 3]
        assert hand[2] < shoulder[2] - 0.4


@needs_t1
@needs_mujoco
def test_booster_t1_evaluation_keypoints_lie_on_the_limb_planes():
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load(ROBOT)
    robot = MjRobotModel(cfg)
    kp = robot.zero_pose_keypoints()
    m = robot.model
    for s, sign in (("l", 1.0), ("r", -1.0)):
        # The knee and ankle pitch axes are y: the hip, knee and ankle points share the leg plane y = +-0.106 m.
        for joint in ("knee", "ankle"):
            assert kp[f"{s}_{joint}"][1] == pytest.approx(kp[f"{s}_hip"][1], abs=5e-4), (s, joint)
        # The elbow hinge (elbow_yaw) is vertical at the T-pose: shoulder, elbow and wrist share the arm plane.
        for joint in ("elbow", "wrist"):
            assert kp[f"{s}_{joint}"][2] == pytest.approx(kp[f"{s}_shoulder"][2], abs=2e-3), (s, joint)
        assert sign * (kp[f"{s}_wrist"][1] - kp[f"{s}_elbow"][1]) > 0.2
        assert sign * (kp[f"{s}_elbow"][1] - kp[f"{s}_shoulder"][1]) > 0.2
        side = "left" if s == "l" else "right"
        jnt = m.body_jntadr[m.body(f"{side}_elbow_yaw_link").id]
        np.testing.assert_allclose(np.abs(m.jnt_axis[jnt]), [0.0, 0.0, 1.0], atol=1e-9)
    # every keypoint is a link origin (no offsets needed) and the pelvis is the waist (hips) link below the trunk
    assert not robot.kp_offsets and robot.keypoint_bodies["pelvis"] == "waist_yaw_link"
    # the zero pose stands on the floor: the lowest point of the evaluation geometry is the foot box, 1.2 mm up
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    assert robot.lowest_point(q0) == pytest.approx(0.0012, abs=3e-4)


# ------------------------------------------------------------------------- offline retargeting (assets)
_REST = {  # canonical frame: x left, y up, z forward (m); ground at y = 0
    "pelvis": (0.0, 0.95, 0.0), "spine1": (0.0, 1.05, 0.0), "spine2": (0.0, 1.15, 0.0), "spine3": (0.0, 1.25, 0.0),
    "left_hip": (0.09, 0.87, 0.0), "left_knee": (0.10, 0.47, 0.0), "left_ankle": (0.10, 0.08, -0.02),
    "left_foot": (0.10, 0.02, 0.10), "neck": (0.0, 1.45, 0.0), "head": (0.0, 1.58, 0.02),
    "left_collar": (0.07, 1.38, 0.0), "left_shoulder": (0.18, 1.40, 0.0), "left_elbow": (0.45, 1.40, 0.0),
    "left_wrist": (0.70, 1.40, 0.0),
}
_PARENT = {"pelvis": None, "spine1": "pelvis", "spine2": "spine1", "spine3": "spine2", "left_hip": "pelvis",
           "left_knee": "left_hip", "left_ankle": "left_knee", "left_foot": "left_ankle", "neck": "spine3",
           "head": "neck", "left_collar": "spine3", "left_shoulder": "left_collar", "left_elbow": "left_shoulder",
           "left_wrist": "left_elbow"}


def spine_subject(t: int = 40, speed: float = 0.01, swing: float = 0.3, lean_deg: float = 12.0) -> HumanMotion:
    """An SMPL-X-like subject walking along +x with the arms down and the forearms forward, swinging the arms about
    the shoulder pitch axis. Its spine zigzags like fitted SMPL-X data: spine1 leans forward by ``lean_deg`` and
    spine2 turns back by as much, so the spine2 frame stays upright while the torso leans."""
    names, rest, parents_n = [], [], []
    for n in _REST:
        for side in (n, n.replace("left_", "right_")) if n.startswith("left_") else (n,):
            names.append(side)
            x, y, z = _REST[n]
            rest.append((-x if side.startswith("right_") else x, y, z))
            p = _PARENT[n]
            parents_n.append(None if p is None else (p.replace("left_", "right_") if side.startswith("right_") else p))
    idx = {n: i for i, n in enumerate(names)}
    parents = np.array([-1 if p is None else idx[p] for p in parents_n])
    rest = np.array(rest)
    local = {n: np.eye(3) for n in names}
    local["spine1"] = Rotation.from_euler("x", lean_deg, degrees=True).as_matrix()
    local["spine2"] = local["spine1"].T
    pos = np.zeros((t, len(names), 3))
    rot = np.zeros((t, len(names), 3, 3))
    for k in range(t):
        ang = swing * np.sin(2 * np.pi * k / t)
        local["left_shoulder"] = canonical_rotation("z-90") @ Rotation.from_euler("x", -ang).as_matrix()
        local["right_shoulder"] = canonical_rotation("z90") @ Rotation.from_euler("x", ang).as_matrix()
        local["left_elbow"], local["right_elbow"] = canonical_rotation("y-90"), canonical_rotation("y90")
        g, p = {}, {}
        for i, n in enumerate(names):  # parents precede children
            if parents[i] < 0:
                g[n], p[n] = SMPLX_TO_WORLD @ local[n], SMPLX_TO_WORLD @ rest[i] + np.array([speed * k, 0, 0])
            else:
                par = names[parents[i]]
                g[n] = g[par] @ local[n]
                p[n] = p[par] + g[par] @ (rest[i] - rest[parents[i]])
            pos[k, i], rot[k, i] = p[n], g[n]
    return HumanMotion("smplx", 30.0, names, parents, pos, rot, rest, rest_up=(0, 1, 0), rest_ground=0.0,
                       meta={"source": "synthetic"})


@pytest.fixture(scope="module")
def t1_engines():
    from extreme_motion_retargeting.tasks.locomotion.config import RestCalibrationSpec, load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    model = load_humanoid(ROBOT)
    smplx = load_locomotion_config("smplx", ROBOT)
    uncal = dataclasses.replace(smplx, rest_calibration=RestCalibrationSpec())
    return {"smplx": LocomotionRetargeter(model, uncal),
            "soma": LocomotionRetargeter(model, load_locomotion_config("soma", ROBOT))}


@pytest.fixture(scope="module")
def synthetic_results(t1_engines):
    from test_human_soma import _rename

    m = spine_subject(40, speed=0.02)
    return m, t1_engines["smplx"].retarget(m, bucket=64), t1_engines["soma"].retarget(_rename(m), bucket=64)


@needs_t1
def test_booster_t1_retargets_smplx_and_soma_with_self_collision_and_floor(t1_engines, synthetic_results):
    m, a, b = synthetic_results
    # the SOMA config is the SMPL-X config with the joints renamed: the same solve (rest calibration off on both)
    np.testing.assert_array_equal(a.q, b.q)
    assert b.meta["config"] == "locomotion/soma_to_booster_t1.json"
    names = [type(c).__name__ for c in t1_engines["smplx"].solver.constraints]
    assert names == ["JointLimits", "PointFloorConstraint", "LinkPointFloorConstraint", "CapsuleSelfCollision"]
    q = a.q
    assert q.shape == (m.num_frames, 36) and np.isfinite(q).all() and a.root_link == "trunk"
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1.0, atol=1e-9)
    checks = t1_engines["smplx"].sanity(q)
    assert checks["limit_violation_config"] < 1e-6 and checks["nonfinite"] == 0
    assert checks["self_collision_min_dist"] > -1e-3  # the capsule CBF keeps the forearms off the trunk
    assert checks["sphere_bottom_min"] > -2e-3 and checks["foot_ee_z_median"] < 0.02  # feet on, not in, the floor
    # the root follows the scaled translation
    leg = a.meta["clip_params"]["leg_scale"]
    np.testing.assert_allclose(q[-1, 0] - q[0, 0], leg * 0.02 * (m.num_frames - 1), atol=0.02)
    # the trunk leans with spine1, not with the upright spine2 of the zigzag
    trunk_up = Rotation.from_quat(q[:, 3:7], scalar_first=True).as_matrix()[:, :, 2]
    lean = np.degrees(np.arctan2(trunk_up[:, 0], trunk_up[:, 2]))
    assert np.median(lean) == pytest.approx(12.0, abs=3.0)
    # head locked, elbows on their flexion side
    for joint in ("aahead_yaw_joint", "aahead_pitch_joint"):
        assert np.abs(q[:, 7 + a.joint_names.index(joint)]).max() < 1e-6
    assert q[:, 7 + a.joint_names.index("left_elbow_yaw_joint")].max() <= 1e-6
    assert q[:, 7 + a.joint_names.index("right_elbow_yaw_joint")].min() >= -1e-6


@needs_t1
@needs_mujoco
def test_booster_t1_mujoco_evaluation_of_a_retargeted_clip(synthetic_results):
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    m, res, _ = synthetic_results
    model = MjRobotModel(ROBOT)
    order = [res.joint_names.index(n) for n in model.joint_names]
    row, _ = evaluate_trajectory(model, human_reference(m), res.root_pos, res.root_quat, res.dof_pos[:, order], m.fps)
    assert row["foot_pen_frac_2mm"] == 0.0 and row["lit_ground_pen_frac"] == 0.0
    assert row["lit_self_pen_frac"] == 0.0 and row["jl_frac"] == 0.0
    assert row["limb_err_mean_deg"] < 15.0


# ------------------------------------------------------------------------------- streaming teleoperation
@pytest.fixture(scope="module")
def t1_checker():
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    return LocomotionRetargeter(ROBOT, human_model="smplx")


@needs_t1
@pytest.mark.parametrize("mode", TELEOP_MODES)
def test_booster_t1_streaming_teleop(mode, t1_checker):
    from test_teleop_locomotion import _articulated_smplx_motion, _assert_safe, _calibrate, _stream

    from extreme_motion_retargeting.tasks.teleop import LocomotionTeleopRetargeter

    motion = _articulated_smplx_motion(60, fps=60.0, squat_depth=0.08, reach_amp=0.35, wrist_rot_deg=20.0)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="smplx")
    include_root_pos = mode == "full"
    _calibrate(retargeter, motion, mode, include_root_pos)
    assert retargeter.warmup() >= 0.0 and retargeter.compiled_cache_size == 1
    retargeter.reset()
    steps = [retargeter.step(f, dt=1.0 / 60.0) for f in _stream(motion, mode, include_root_pos)]
    assert retargeter.compiled_cache_size == 1  # no recompilation while streaming
    q = _assert_safe(retargeter, steps, t1_checker)  # limits, speed, floor and self-collision
    assert np.abs(q[:, 7 + retargeter._model.joint_names.index("aahead_pitch_joint")]).max() < 1e-6
    tail = steps[-20:]
    for ee in ("left_hand", "right_hand"):
        assert np.mean([s.ee_pos_error_m[ee] for s in tail]) < 0.04, ee
    for ee in ("left_foot", "right_foot"):
        assert np.mean([s.ee_pos_error_m[ee] for s in tail]) < 0.03, ee
        assert min(s.ee_poses[ee].pos[2] for s in steps) > -0.005, ee
    stats = retargeter.latency_stats()
    assert stats.count == motion.num_frames and stats.p50_ms > 0.0


@needs_t1
def test_booster_t1_teleop_rejects_a_wrist_flip():
    """A 2-frame 20 cm hand jump with a 180 deg wrist flip barely moves the T1 hand under the robust input filter."""
    from test_teleop_locomotion import _articulated_smplx_motion, _calibrate, _edit_frame, _right_hand_pos, _stream

    from extreme_motion_retargeting.tasks.teleop import ROBUST_LOCOMOTION_INPUT_FILTER, LocomotionTeleopRetargeter

    motion = _articulated_smplx_motion(80, fps=60.0)
    frames = _stream(motion, "five_point", True)
    flip = Rotation.from_euler("x", 180.0, degrees=True)
    spiked = [_edit_frame(f, right_hand_pos=_right_hand_pos(f) + np.array([0.2, 0.0, 0.0]), right_hand_turn=flip)
              if k in (30, 31) else f for k, f in enumerate(frames)]
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode="five_point", human_model="smplx",
                                            **ROBUST_LOCOMOTION_INPUT_FILTER)
    _calibrate(retargeter, motion, "five_point", True)
    hands = []
    for stream in (frames, spiked):
        retargeter.reset()
        hands.append(np.stack([retargeter.step(f, dt=1.0 / 60.0).ee_poses["right_hand"].pos for f in stream]))
    assert 1000.0 * np.linalg.norm(hands[1] - hands[0], axis=-1).max() < 10.0
    # and it recovers: the last frames are the unspiked stream's
    np.testing.assert_allclose(hands[1][-10:], hands[0][-10:], atol=2e-3)


# ---------------------------------------------------------------------------------- real LAFAN1 clips (data)
def _lafan1(human: str, clip: str, frames: int) -> HumanMotion:
    path = LAFAN1 / f"lafan1_{human}" / f"{clip}.npz"
    if not path.is_file():
        pytest.skip(f"LAFAN1 {human} clip not found under the data root: {paths.show_path(path)}")
    if human == "smplx" and not (paths.default_body_models_dir() / "smplx").is_dir():
        pytest.skip("SMPL-X body models not found (EMR_BODY_MODELS_DIR)")
    from extreme_motion_retargeting.human.soma import load_motion_npz

    return load_motion_npz(path).slice(0, frames)


@needs_t1
@needs_mujoco
@pytest.mark.parametrize("human", ["soma", "smplx"])
def test_booster_t1_lafan1_walk_retargets_cleanly(human):
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    motion = _lafan1(human, "walk1_subject1", 150)
    res = LocomotionRetargeter(ROBOT, human_model=human).retarget(motion, bucket=64)
    model = MjRobotModel(ROBOT)
    order = [res.joint_names.index(n) for n in model.joint_names]
    row, _ = evaluate_trajectory(model, human_reference(motion), res.root_pos, res.root_quat,
                                 res.dof_pos[:, order], motion.fps)
    assert row["foot_pen_frac_2mm"] == 0.0 and row["lit_ground_pen_frac"] == 0.0
    assert row["lit_self_pen_frac"] == 0.0 and row["jl_frac"] == 0.0
    assert row["limb_err_mean_deg"] < 9.0 and row["root_rot_err_deg"] < 15.0
    assert row["lit_jump_frac"] == 0.0


@needs_t1
@pytest.mark.parametrize("mode", TELEOP_MODES)
def test_booster_t1_lafan1_streaming_teleop(mode, t1_checker):
    from test_teleop_locomotion import _assert_safe

    from extreme_motion_retargeting.tasks.teleop import (
        FivePointFrame,
        FourPointFrame,
        FullBodyFrame,
        LocomotionTeleopRetargeter,
    )

    motion = _lafan1("soma", "walk1_subject1", 120)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="soma")
    # like scripts/teleop/locomotion.py: four-point (hands and feet only, the root inferred) calibrates from one frame
    if mode == "full":
        frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    elif mode == "five_point":
        frames = [FivePointFrame.from_motion(motion, t, include_root_pos=True) for t in range(motion.num_frames)]
    else:
        frames = [FourPointFrame.from_motion(motion, t) for t in range(motion.num_frames)]
    if mode == "four_point":
        retargeter.calibrate_from_frame(frames[0], floor_z=float(motion.floor_z))
    else:
        retargeter.calibrate_from_motion(motion)
    retargeter.warmup()
    retargeter.reset()
    steps = [retargeter.step(f) for f in frames]
    _assert_safe(retargeter, steps, t1_checker)
    for ee in ("left_hand", "right_hand", "left_foot", "right_foot"):
        assert np.mean([s.ee_pos_error_m[ee] for s in steps[30:]]) < 0.06, ee
    assert retargeter.latency_stats().count == motion.num_frames


@needs_t1
def test_booster_t1_lafan1_fast_turns_keep_the_feet_above_the_floor(t1_checker):
    """The fight clip turns fast enough to drive T1's hips to their speed limit; with 3 QP substeps a foot corner went
    4.2 mm below the floor at frame 3224, with T1's 6 (LOCOMOTION_SUBSTEPS) it stays within the 1 mm tolerance."""
    from extreme_motion_retargeting.tasks.teleop import FullBodyFrame, LocomotionTeleopRetargeter

    motion = _lafan1("soma", "fight1_subject2", 3300)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode="full", human_model="soma")
    retargeter.calibrate_from_motion(motion)
    retargeter.warmup()
    retargeter.reset()
    q = np.stack([retargeter.step(FullBodyFrame.from_motion(motion, t)).q for t in range(motion.num_frames)])
    assert t1_checker.sanity(q)["sphere_bottom_min"] >= -1e-3
