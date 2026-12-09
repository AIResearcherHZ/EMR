"""LimX Dynamics Oli humanoid (``limx_oli``, HU_D04_01): robot config, collision sets, evaluation model,
locomotion configs, offline retargeting (SMPL-X and SOMA), MuJoCo evaluation and streaming teleoperation.

The kinematic checks need the fetched model (``scripts/setup/fetch_assets.py --groups limx_oli``) and are
skipped without it; the LAFAN1 checks also need the data (``EMR_DATA_DIR``; SMPL-X also the body models)
and are skipped without them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid, resolve_sphere_source

ROBOT = "limx_oli"
COMMIT = "cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30"  # limxdynamics/humanoid-description, pinned in fetch_assets.py
EMR_URDF = "robots/limx_oli/urdf/HU_D04_01_emr.urdf"
URDF = paths.ASSETS_DIR / EMR_URDF
UPSTREAM_URDF = paths.ASSETS_DIR / "robots/limx_oli/urdf/HU_D04_01.urdf"
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
needs_assets = pytest.mark.skipif(
    not URDF.is_file(), reason="LimX Oli assets not fetched (scripts/setup/fetch_assets.py --groups limx_oli)")
LAFAN1_SOMA = paths.resolve_data_path("lafan1_soma/walk1_subject1.npz")
LAFAN1_SMPLX = paths.resolve_data_path("lafan1_smplx/walk1_subject1.npz")
needs_soma_data = pytest.mark.skipif(not LAFAN1_SOMA.is_file(), reason="lafan1_soma not found (EMR_DATA_DIR)")
needs_smplx_data = pytest.mark.skipif(
    not (LAFAN1_SMPLX.is_file()
         and (paths.default_body_models_dir() / "smplx" / "SMPLX_NEUTRAL.npz").is_file()),
    reason="lafan1_smplx or the SMPL-X body models not found (EMR_DATA_DIR, EMR_BODY_MODELS_DIR)")


def _urdf_limits() -> dict[str, tuple[float, float, float]]:
    root = ET.parse(URDF).getroot()
    return {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper", "velocity"))
            for j in root.iter("joint") if j.get("type") == "revolute"}


def _loco(human: str = "smplx") -> dict:
    return json.loads(params.task_config_path("locomotion", human, ROBOT).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------ configs (no assets needed)
def test_config_parses_and_is_registered():
    from extreme_motion_retargeting.tasks.teleop import SHIPPED_LOCOMOTION_ROBOTS

    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.path == "robots/limx_oli.json" and params.ROBOTS[ROBOT].config_path.is_file()
    assert params.ROBOTS[ROBOT].status == "implemented" and params.ROBOTS[ROBOT].kind == "humanoid"
    assert params.ROBOTS[ROBOT].model == cfg.urdf == EMR_URDF and cfg.root_link == "base_link"
    # 31 DoF: 12 leg, 3 waist (yaw, roll, pitch), 2 head, 14 arm (7 per side: 3 shoulder, elbow, 3 wrist)
    names = cfg.joint_names
    assert len(names) == 31
    assert sum("hip" in j or "knee" in j or "ankle" in j for j in names) == 12
    assert [j for j in names if j.startswith("waist")] == ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    assert [j for j in names if j.startswith("head")] == ["head_yaw_joint", "head_pitch_joint"]
    assert sum(j.startswith(("left_shoulder", "left_elbow", "left_wrist")) for j in names) == 7
    assert cfg.joint_to_child[cfg.end_effectors["left_foot"].parent_joint] == "left_ankle_roll_link"
    assert cfg.joint_to_child[cfg.end_effectors["right_hand"].parent_joint] == "right_wrist_roll_link"
    assert cfg.default_spheres == "fitted" and cfg.sphere_source() == "config:robots/collision/limx_oli.yml"
    assert cfg.pairs_for() == cfg.sphere_pairs["fitted"] and len(cfg.pairs_for()) > 100
    # the evaluation scores the true foot: the visual foot mesh next to the 2 cm sole box
    assert cfg.evaluation["geometry"] == "visual_supplement" and cfg.evaluation["foot_geometry"] == "visual"
    assert tuple(cfg.evaluation["supplement_links"]) == FEET
    for body_model in ("smplx", "soma"):
        assert params.task_config_path("locomotion", body_model, ROBOT).is_file()
    soma = _loco("soma")
    assert soma["base"] == "locomotion/smplx_to_limx_oli.json" and soma["human_model"] == "soma"
    assert not soma["rest_calibration"]["enabled"]
    assert ROBOT in SHIPPED_LOCOMOTION_ROBOTS


def test_config_files_hold_no_absolute_paths():
    files = [params.ROBOTS[ROBOT].config_path,
             params.task_config_path("locomotion", "smplx", ROBOT),
             params.task_config_path("locomotion", "soma", ROBOT)]
    files += [paths.CONFIG_DIR / f"robots/collision/limx_oli{s}.yml" for s in ("", "_capsules", "_floor_points")]
    for f in files:
        text = f.read_text(encoding="utf-8")
        assert "/home/" not in text and "/tmp/" not in text and "/mnt/" not in text and ":\\" not in text, f


def test_collision_sets_are_relative_and_cover_the_links():
    import yaml

    cfg = HumanoidConfig.load(ROBOT)
    loc = _loco()
    sources = {
        "spheres": resolve_sphere_source(cfg.collision_spheres["fitted"]),
        "capsules": resolve_sphere_source(loc["self_collision"]["capsules"]),
        "floor_points": resolve_sphere_source(loc["floor"]["constraint"]["body_points"]["source"]),
    }
    for kind, path in sources.items():
        meta = yaml.safe_load(path.read_text(encoding="utf-8"))["meta"]
        assert meta["robot"] == ROBOT, kind
        assert meta["source_model"] == f"assets:{EMR_URDF}", kind
        assert len(meta["source_model_sha256"]) == 64, kind
    spheres = yaml.safe_load(sources["spheres"].read_text(encoding="utf-8"))
    # provenance: the pinned upstream commit (from the asset's SOURCE.txt), not EMR's own HEAD
    assert spheres["meta"]["source_commit"] == COMMIT and spheres["meta"]["foot_geometry"] == "visual"
    assert set(spheres["collision_spheres"]) == set(cfg.link_names)
    assert set(spheres["floor_points"]) == set(FEET)
    assert all(len(spheres["floor_points"][f]) >= 50 for f in FEET)
    for a, b in cfg.pairs_for("fitted"):
        assert a in spheres["collision_spheres"] and b in spheres["collision_spheres"]
    caps = yaml.safe_load(sources["capsules"].read_text(encoding="utf-8"))
    assert set(caps["capsules"]) == set(cfg.link_names)
    for side in ("left", "right"):  # the hands and both ankle links carry two capsules
        for link in ("wrist_roll_link", "ankle_pitch_link", "ankle_roll_link"):
            assert len(caps["capsules"][f"{side}_{link}"]) == 2, (side, link)
    # every capsule is shrunk by 5 mm except the feet's (wide feet would press into each other)
    shrink = caps["meta"]["shrink_links"]
    assert shrink and not any(k in "left_ankle_roll_link" for k in shrink)
    assert all(any(k in link for k in shrink) for link in cfg.link_names if link not in FEET)
    floor = yaml.safe_load(sources["floor_points"].read_text(encoding="utf-8"))["floor_points"]
    assert set(floor) <= set(cfg.link_names) - set(FEET)
    assert {"left_wrist_roll_link", "right_wrist_roll_link", "left_knee_link", "base_link"} <= set(floor)


def test_locomotion_config_limits_and_velocity_caps():
    loc = _loco()["joint_limits"]
    ov = loc["overrides"]
    assert ov["head_yaw_joint"] == ov["head_pitch_joint"] == [0.0, 0.0]
    for side in ("left", "right"):  # the elbow flexes negative; the URDF's +90 deg over-extension is cut off
        assert ov[f"{side}_elbow_joint"][1] == 0.0
        assert ov[f"{side}_shoulder_pitch_joint"][1] == 1.149
    assert ov["left_shoulder_yaw_joint"] == [-1.4, 1.571] and ov["right_shoulder_yaw_joint"] == [-1.571, 1.4]
    assert len(loc["velocity_overrides"]) == 31 and max(loc["velocity_overrides"].values()) <= 14.9


# ------------------------------------------------------------------------ model (needs the assets)
@needs_assets
def test_fetched_model_and_derived_urdf():
    assert hashlib.sha256(UPSTREAM_URDF.read_bytes()).hexdigest() == (
        "22c63e28c172bb0ceefc5ca24686dc34b8ae902b334ec5ffbe8ee69203675cd6")
    uris = [e.get("filename") for e in ET.parse(URDF).getroot().iter("mesh")]
    assert len(uris) > 30 and all(u.startswith("../meshes/") for u in uris)
    for uri in set(uris):
        assert (URDF.parent / uri).is_file(), uri
    source = (paths.ASSETS_DIR / "robots/limx_oli/SOURCE.txt").read_text(encoding="utf-8")
    assert f"Commit: {COMMIT}" in source and "Apache-2.0" in source
    assert (paths.ASSETS_DIR / "robots/limx_oli/LICENSE").is_file()


@needs_assets
def test_joints_and_limits_follow_the_urdf():
    cfg = HumanoidConfig.load(ROBOT)
    root = ET.parse(URDF).getroot()
    urdf = {j.get("name"): j.find("child").get("link") for j in root.iter("joint") if j.get("type") == "revolute"}
    assert cfg.joint_to_child == urdf
    limits = _urdf_limits()
    loc = _loco()["joint_limits"]
    # every joint capped at min(URDF, 14.9) rad/s (0.5 rad per frame at 30 fps), never above the URDF
    vel = loc["velocity_overrides"]
    assert set(vel) == set(limits)
    for joint, v in vel.items():
        assert v <= min(limits[joint][2], 14.9) and v > min(limits[joint][2], 14.9) - 1e-3, joint
    # the narrowed limits stay inside the URDF ranges
    for joint, (lo, hi) in loc["overrides"].items():
        assert limits[joint][0] - 1e-3 <= lo <= hi <= limits[joint][1] + 1e-3, joint
    for side in ("left", "right"):
        assert limits[f"{side}_elbow_joint"][1] > 1.5  # the over-extension the config removes


@needs_assets
def test_zero_pose_offsets_and_t_pose():
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.offsets import SMPLX_TO_WORLD, matching_offsets_wxyz

    cfg = HumanoidConfig.load(ROBOT)
    model = load_humanoid(ROBOT)
    assert model.spheres == "fitted" and model.robot.nq == 38 and model.robot.has_sc_data
    tfs = np.asarray(model.zero_pose_transforms())
    np.testing.assert_allclose(tfs[model.link_joint_index("base_link"), :3, 3], [0, 0, cfg.default_base_height])
    for side in ("left", "right"):  # the sole (63.0 mm below the ankle roll origin) is 0.95 mm above the floor
        ankle = tfs[model.link_joint_index(f"{side}_ankle_roll_link"), :3, 3]
        assert ankle[2] == pytest.approx(cfg.ankle_height + 0.00095, abs=3e-4)
    q0 = np.asarray(model.robot.default_configuration)
    assert np.asarray(model.robot.self_collision_distances(q0)).min() > 0.0
    # the rotation offsets are the matching-pose offsets of the robot's zero pose
    raw = _loco()
    links = {f["robot"]: tfs[model.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-10, err_msg=f["robot"])
    # Independent check with the robot's own joint axes: Oli stands with straight arms hanging down, so
    # the human T-pose gives the link rotations with the shoulders rolled out to horizontal (left +90 deg,
    # right -90 deg) and every other joint at zero.
    q = np.array(q0)
    for joint, value in (("left_shoulder_roll_joint", np.pi / 2), ("right_shoulder_roll_joint", -np.pi / 2)):
        q[7 + model.joint_names.index(joint)] = value
    tfs_t = np.asarray(model.robot.joint_to_world_transforms(q))
    for human in ("smplx", "soma"):
        loc_cfg = load_locomotion_config(params.task_config_path("locomotion", human, ROBOT))
        for f in loc_cfg.frames:
            target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
            actual = tfs_t[model.link_joint_index(f.robot), :3, :3]
            ang = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target.T @ actual).as_rotvec())))
            assert ang < 0.05, (human, f.robot)
    # T-pose arm geometry on the evaluation keypoints (the wrist moved 1 mm onto the arm plane): the left
    # upper arm and forearm reach out level to +y, the right ones to -y
    kps = cfg.evaluation["keypoints"]

    def keypoint(name: str) -> np.ndarray:
        spec = kps[name] if isinstance(kps[name], dict) else {"body": kps[name], "offset": [0.0, 0.0, 0.0]}
        tf = tfs_t[model.link_joint_index(spec["body"])]
        return tf[:3, 3] + tf[:3, :3] @ np.asarray(spec["offset"])

    for s, sign in (("l", 1.0), ("r", -1.0)):
        shoulder, elbow, wrist = (keypoint(f"{s}_{j}") for j in ("shoulder", "elbow", "wrist"))
        for seg in (elbow - shoulder, wrist - elbow):
            assert sign * seg[1] > 0.15 and abs(seg[2]) < 2e-4 and abs(seg[0]) < 2e-4, s


@needs_assets
def test_evaluation_model_scores_the_visual_feet_and_keypoints_lie_on_the_limb_planes():
    mujoco = pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    cfg = HumanoidConfig.load(ROBOT)
    robot = MjRobotModel(cfg)
    m = robot.model
    # The URDF's only collision geoms are the two 2 cm sole boxes: the benchmark (collision geoms) scores
    # them, the evaluation geometry adds every link's visual mesh, the feet's too (supplement_links).
    assert len(robot.collision_geoms) == 2
    for foot in FEET:
        bid = m.body(foot).id
        col = [g for g in robot.collision_geoms if m.geom_bodyid[g] == bid]
        ev = [g for g in robot.eval_geoms if m.geom_bodyid[g] == bid]
        assert [m.geom_type[g] for g in col] == [mujoco.mjtGeom.mjGEOM_BOX]
        assert set(col) < set(ev) and any(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH for g in ev)
        assert robot.foot_geom_ids(foot, "visual") != col and robot.foot_geom_ids(foot, "collision") == col
    q0 = np.r_[0.0, 0.0, cfg.default_base_height, 1.0, 0.0, 0.0, 0.0, np.zeros(len(cfg.joint_names))]
    # the zero pose stands on the floor: the box 0.45 mm up, the sole of the foot mesh 0.95 mm up
    assert robot.lowest_point(q0) == pytest.approx(0.00045, abs=1e-4)
    robot.set_qpos(q0[:3], q0[3:7], q0[7:])
    soles = [
        robot.data.geom_xpos[g][2]
        + (
            m.mesh_vert[
                m.mesh_vertadr[m.geom_dataid[g]] : m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]
            ]
            @ robot.data.geom_xmat[g].reshape(3, 3).T
        )[:, 2].min()
        for foot in FEET
        for g in robot.foot_geom_ids(foot, "visual")
    ]
    np.testing.assert_allclose(soles, 0.00095, atol=1e-4)
    # The wrist pitch link origin sits 1 mm outside the arm plane; the keypoint is moved back onto it,
    # so the straight zero-pose arm scores as straight. Legs: hip, knee and ankle share one plane.
    kp = robot.zero_pose_keypoints()
    for s in ("l", "r"):
        for joint, plane in (("knee", "hip"), ("ankle", "hip"), ("elbow", "shoulder"), ("wrist", "shoulder")):
            assert kp[f"{s}_{joint}"][1] == pytest.approx(kp[f"{s}_{plane}"][1], abs=2e-5), (s, joint)
    assert set(robot.kp_offsets) == {"l_wrist", "r_wrist"}
    for name, off in robot.kp_offsets.items():
        assert off[0] == 0.0 and off[2] == 0.0 and abs(off[1]) == pytest.approx(0.001), name
    # segment lengths of the zero pose (shoulder to wrist 0.40 m: short arms for a 1.6 m robot)
    assert np.linalg.norm(kp["l_hip"] - kp["l_ankle"]) == pytest.approx(0.76, abs=2e-3)
    assert np.linalg.norm(kp["l_shoulder"] - kp["l_wrist"]) == pytest.approx(0.3993, abs=2e-3)


# ------------------------------------------------------------------------ offline retargeting
@pytest.fixture(scope="module")
def oli():
    return load_humanoid(ROBOT)


@pytest.fixture(scope="module")
def engines(oli):
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    return {human: LocomotionRetargeter(oli, params.task_config_path("locomotion", human, ROBOT))
            for human in ("smplx", "soma")}


def _check_solve(engine, motion, res) -> dict:
    q = res.q
    assert res.robot == ROBOT and q.shape == (motion.num_frames, 38) and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1.0, atol=1e-9)
    checks = engine.sanity(q)
    assert checks["limit_violation_config"] < 1e-6 and checks["nonfinite"] == 0
    assert checks["sphere_bottom_min"] > -3e-3  # the floor CBF holds every sphere up (1 mm margin)
    assert checks["foot_ee_z_median"] < 0.02  # feet on the floor
    return checks


@functools.cache
def _mj_robot():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    return MjRobotModel(ROBOT)


def _dof_pos(robot, res) -> np.ndarray:
    return res.dof_pos[:, [res.joint_names.index(n) for n in robot.joint_names]]


def _trajectory(res):
    robot = _mj_robot()
    return robot.run(res.root_pos, res.root_quat, _dof_pos(robot, res))


def _evaluate(motion, res) -> dict:
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference

    robot = _mj_robot()
    row, _ = evaluate_trajectory(robot, human_reference(motion), res.root_pos, res.root_quat, _dof_pos(robot, res),
                                 motion.fps)
    return row


@needs_assets
def test_synthetic_clip_smplx_and_soma_with_self_collision_and_floor(engines):
    """The synthetic SMPL-X subject of test_locomotion (sliding forward, arms swinging) and the same subject
    with SOMA joint names: both solve inside the limits with the feet on the floor, and the MuJoCo
    evaluation model finds no floor or self penetration."""
    from test_locomotion import synthetic_motion
    from test_human_soma import _rename

    from extreme_motion_retargeting.eval.locomotion import foot_lowest

    m = synthetic_motion(40, speed=0.02)
    out = {}
    for human, motion in (("smplx", m), ("soma", _rename(m))):
        eng = engines[human]
        assert eng.model.robot.has_sc_data and len(np.asarray(eng.model.robot.sc_pairs)) > 0
        res = eng.retarget(motion, bucket=64)
        checks = _check_solve(eng, motion, res)
        assert 0.80 < checks["root_z_median"] < 0.95
        assert res.meta["config"] == f"locomotion/{human}_to_limx_oli.json"
        leg = res.meta["clip_params"]["leg_scale"]
        np.testing.assert_allclose(res.q[-1, 0] - res.q[0, 0], leg * 0.02 * (m.num_frames - 1), atol=0.01)
        # the MuJoCo evaluation geometry: soles and every other geom above the floor, no self-penetration
        tr = _trajectory(res)
        assert foot_lowest(tr.foot_points, tr.foot_radius)[0].min() > -1e-3
        assert np.max(tr.floor_pen_body) < 1e-3 and np.max(tr.self_pen) < 1e-3
        out[human] = res.q
    # the SOMA config is the SMPL-X config with the joints renamed (the rest calibration differs by rounding)
    np.testing.assert_allclose(out["smplx"], out["soma"], atol=1e-6)


@needs_assets
@needs_soma_data
def test_lafan1_soma_walk(engines):
    from extreme_motion_retargeting.human.soma import load_soma_npz

    motion = load_soma_npz(LAFAN1_SOMA).slice(0, 150)
    res = engines["soma"].retarget(motion, bucket=64)
    _check_solve(engines["soma"], motion, res)
    row = _evaluate(motion, res)
    assert row["foot_pen_frac"] == 0.0 and row["body_pen_frac"] == 0.0 and row["self_coll_frac"] == 0.0
    assert row["jl_frac"] == 0.0 and row["step_events"] == 0
    assert row["limb_err_mean_deg"] < 6.0 and row["root_rot_err_deg"] < 3.0


@needs_assets
@needs_smplx_data
def test_lafan1_smplx_walk(engines):
    from extreme_motion_retargeting.human.smplx import load_smplx_npz

    motion = load_smplx_npz(LAFAN1_SMPLX).slice(0, 150)
    res = engines["smplx"].retarget(motion, bucket=64)
    _check_solve(engines["smplx"], motion, res)
    row = _evaluate(motion, res)
    assert row["foot_pen_frac"] == 0.0 and row["body_pen_frac"] == 0.0 and row["self_coll_frac"] == 0.0
    assert row["jl_frac"] == 0.0 and row["step_events"] == 0
    assert row["limb_err_mean_deg"] < 6.0 and row["root_rot_err_deg"] < 3.0


# ------------------------------------------------------------------------ streaming teleoperation
@needs_assets
@pytest.mark.parametrize("mode", ["full", "five_point", "four_point"])
def test_streaming_teleop_modes(mode):
    """Causal frame-by-frame retargeting of the articulated synthetic subject of test_teleop_locomotion
    (squat, reach, wrist twist) in every tracker mode: finite, inside the joint limits, no recompilation
    while streaming, hands on their targets, feet above the floor."""
    from test_teleop_locomotion import _articulated_smplx_motion, _calibrate, _stream

    from extreme_motion_retargeting.tasks.teleop import LocomotionTeleopRetargeter

    motion = _articulated_smplx_motion(36, fps=60.0)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode=mode, human_model="smplx")
    hands = [f.robot for role in ("left_hand", "right_hand") for f in retargeter.config.frames_by_role(role)]
    assert set(hands) == {"left_wrist_pitch_link", "left_wrist_roll_link", "right_wrist_pitch_link",
                          "right_wrist_roll_link"}
    include_root = mode == "full"
    _calibrate(retargeter, motion, mode, include_root)
    assert retargeter.warmup() >= 0.0
    compiled = retargeter.compiled_cache_size
    retargeter.reset()
    steps = [retargeter.step(f) for f in _stream(motion, mode, include_root)]
    assert retargeter.compiled_cache_size == compiled
    q = np.stack([s.q for s in steps])
    assert np.isfinite(q).all()
    q_min, q_max = retargeter.joint_limits
    assert float(np.max(q_min - q[:, 7:])) < 1e-5 and float(np.max(q[:, 7:] - q_max)) < 1e-5
    for s in steps:
        assert s.ee_poses["left_foot"].pos[2] >= -0.005 and s.ee_poses["right_foot"].pos[2] >= -0.005
    hand_err = np.array([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps])
    assert np.median(hand_err) < 0.02 and hand_err[-1].max() < 0.03
    stats = retargeter.latency_stats()
    assert stats.count == motion.num_frames and stats.p50_ms > 0.0


@needs_assets
@needs_soma_data
def test_streaming_teleop_lafan1_soma_full_body():
    from extreme_motion_retargeting.human.soma import load_soma_npz
    from extreme_motion_retargeting.tasks.teleop import FullBodyFrame, LocomotionTeleopRetargeter

    motion = load_soma_npz(LAFAN1_SOMA).slice(0, 90)
    retargeter = LocomotionTeleopRetargeter(ROBOT, mode="full", human_model="soma")
    retargeter.calibrate_from_motion(motion)
    retargeter.warmup()
    retargeter.reset()
    steps = [retargeter.step(FullBodyFrame.from_motion(motion, t)) for t in range(motion.num_frames)]
    q = np.stack([s.q for s in steps])
    assert np.isfinite(q).all()
    hand_err = np.array([[s.ee_pos_error_m["left_hand"], s.ee_pos_error_m["right_hand"]] for s in steps])
    foot_err = np.array([[s.ee_pos_error_m["left_foot"], s.ee_pos_error_m["right_foot"]] for s in steps])
    assert np.median(hand_err) < 0.01 and np.median(foot_err) < 0.01


@needs_assets
def test_zero_pose_capsule_overlap_is_kept_only_where_the_links_touch():
    """``zero_pose_clearance``: a capsule pair overlapping at the zero pose keeps that overlap as its allowed minimum
    only when the links' collision spheres overlap there too (the hand really touches the hip); the wrist_pitch
    capsule overlaps the hip capsules at the zero pose with the meshes 20-25 mm apart, so it may touch, not overlap."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(ROBOT, human_model="soma")
    caps, model = eng.sc_caps, eng.model
    allowed = np.asarray(caps.offset - caps.radius[caps.pairs[:, 0]] - caps.radius[caps.pairs[:, 1]])
    owners = np.asarray(caps.joint_idx)[np.asarray(caps.pairs)]

    def pair_min(a: str, b: str) -> float:
        ja, jb = model.link_joint_index(a), model.link_joint_index(b)
        sel = ((owners[:, 0] == ja) & (owners[:, 1] == jb)) | ((owners[:, 0] == jb) & (owners[:, 1] == ja))
        return float(allowed[sel].min())

    for side in ("left", "right"):
        for hip in ("hip_roll", "hip_pitch"):
            assert pair_min(f"{side}_{hip}_link", f"{side}_wrist_pitch_link") == 0.0
        assert pair_min(f"{side}_hip_roll_link", f"{side}_wrist_roll_link") < -0.04  # the hand touches the hip
    assert allowed.max() <= eng.config.self_collision.margin + 1e-12
    np.testing.assert_array_equal(np.asarray(eng.sc_caps_shift), allowed - np.minimum(allowed, 0.0))
