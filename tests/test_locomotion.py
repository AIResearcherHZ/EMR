"""Locomotion task: config parsing, rotation offsets (T-pose / zero-pose checks against the robot's
own joint axes), the frax engine on a short synthetic motion, batching and result files.

Runs on the CPU in float64 without the SMPL-X model or datasets (a hand-made SMPL-X-like
skeleton); the robot needs the G1 assets.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.tasks.locomotion.config import LocomotionConfig, load_locomotion_config
from extreme_motion_retargeting.tasks.locomotion.offsets import (
    SMPLX_TO_WORLD,
    canonical_rotation,
    matching_offsets_wxyz,
)
from extreme_motion_retargeting.tasks.locomotion.result import LocomotionResult

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")
CONFIG = params.task_config_path("locomotion", "smplx", "unitree_g1")


def _without_body_points(path) -> LocomotionConfig:
    """A registered config with the other links' floor points off (their spheres are floor rows again)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["floor"]["constraint"].pop("body_points")
    return LocomotionConfig.from_dict(data)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())))


def test_registered_config_parses():
    cfg = load_locomotion_config("smplx", "unitree_g1")
    assert cfg.path == "locomotion/smplx_to_unitree_g1.json" and cfg.human_model == "smplx"
    assert len(cfg.frames) == 14 and cfg.frames[cfg.root_frame].robot == "pelvis"
    feet = [f for f in cfg.frames if f.position == "leg"]
    assert [(f.human, f.rot_joint) for f in feet] == [("left_ankle", "left_foot"), ("right_ankle", "right_foot")]
    assert cfg.floor.constraint and cfg.floor.link_points and cfg.floor.body_rows_per_link == 4
    assert cfg.floor.body_points == "config:robots/collision/unitree_g1_floor_points.yml"
    assert cfg.gain == 30.0 and cfg.self_collision.max_rows == 32 and cfg.sigma_rot == 0.05
    assert cfg.self_collision.selection == "capsules" and cfg.solver.steps_per_frame == 2
    assert cfg.self_collision.capsules == "config:robots/collision/unitree_g1_capsules.yml"
    assert cfg.floor.margin == 0.001 and cfg.floor.max_rows is None
    assert cfg.damping_groups["shoulder"][1] == 1000.0 and len(cfg.damping_groups["wrist"][0]) == 6
    assert cfg.joint_limit_overrides["left_elbow_joint"] == (-1.047, 1.7)
    assert load_locomotion_config(CONFIG) == cfg


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda d: d["frames"][0].update(position="upper"), "root"),
        (lambda d: d["frames"][1].update(position="sideways"), "position"),
        (lambda d: d["frames"][1].update(rot_offset_wxyz=[1, 1, 0, 0]), "unit"),
        (lambda d: d["frames"].append(dict(d["frames"][2])), "twice"),
        (lambda d: d["scaling"].pop("leg"), "chains"),
        (lambda d: d["scaling"].pop("robot_hip_center"), "robot_hip_center"),
        (lambda d: d["arm_frames"].update(enabled=False), "arm_frames"),
        (lambda d: d["rest_calibration"]["bones"].update(left_elbow=["left_wrist", [1, 0, 0]]), "shoulder"),
    ],
)
def test_invalid_configs_raise(change, match):
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    change(data)
    with pytest.raises(ValueError, match=match):
        LocomotionConfig.from_dict(data)


@pytest.fixture(scope="module")
def g1():
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid("unitree_g1")


@needs_g1
def test_rotation_offsets_follow_the_matching_pose(g1):
    """The stored offsets are ``G^T C^T R_link`` of each frame's ``match_pose``."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    tfs = g1.zero_pose_transforms()
    links = {f["robot"]: tfs[g1.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-11, err_msg=f["robot"])
    # In the matching pose the targets are the robot's zero-pose link rotations.
    cfg = load_locomotion_config(CONFIG)
    for f in cfg.frames:
        target = (
            SMPLX_TO_WORLD
            @ canonical_rotation(dict((r["robot"], r["match_pose"]) for r in raw["frames"])[f.robot])
            @ f.rot_offset_matrix()
        )
        assert _angle(target, links[f.robot]) < 1e-9, f.robot


@needs_g1
def test_t_pose_targets_match_the_robot_t_pose(g1):
    """Independent check with the robot's joint axes: the SMPL-X T-pose (every joint frame equal to
    the canonical frame) must give the link rotations of G1 with the shoulders rolled out by 90 deg
    and the elbows extended by 90 deg; standing straight (legs, torso, feet) is G1's zero pose."""
    cfg = load_locomotion_config(CONFIG)
    q = np.array(g1.robot.default_configuration)
    for joint, value in (
        ("left_shoulder_roll_joint", np.pi / 2),
        ("right_shoulder_roll_joint", -np.pi / 2),
        ("left_elbow_joint", np.pi / 2),
        ("right_elbow_joint", np.pi / 2),
    ):
        q[7 + g1.joint_names.index(joint)] = value
    tfs = np.asarray(g1.robot.joint_to_world_transforms(q))
    for f in cfg.frames:
        target = SMPLX_TO_WORLD @ f.rot_offset_matrix()  # R_human = C in the T-pose
        assert _angle(target, tfs[g1.link_joint_index(f.robot), :3, :3]) < 0.05, f.robot
    # T-pose arm geometry: the left forearm / hand point to +y, the right ones to -y.
    lw = tfs[g1.link_joint_index("left_wrist_yaw_link"), :3, 3] - tfs[g1.link_joint_index("left_elbow_link"), :3, 3]
    rw = tfs[g1.link_joint_index("right_wrist_yaw_link"), :3, 3] - tfs[g1.link_joint_index("right_elbow_link"), :3, 3]
    assert lw[1] > 0.17 and rw[1] < -0.17


# ---------------------------------------------------------------- synthetic human (SMPL-X-like)

_REST = {  # canonical frame: x left, y up, z forward (m); ground at y = 0
    "pelvis": (0.0, 0.95, 0.0),
    "spine3": (0.0, 1.25, 0.0),
    "left_hip": (0.09, 0.87, 0.0),
    "left_knee": (0.10, 0.47, 0.0),
    "left_ankle": (0.10, 0.08, -0.02),
    "left_foot": (0.10, 0.02, 0.10),
    "left_shoulder": (0.18, 1.40, 0.0),
    "left_elbow": (0.45, 1.40, 0.0),
    "left_wrist": (0.70, 1.40, 0.0),
}
_PARENT = {
    "pelvis": None,
    "spine3": "pelvis",
    "left_hip": "pelvis",
    "left_knee": "left_hip",
    "left_ankle": "left_knee",
    "left_foot": "left_ankle",
    "left_shoulder": "spine3",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
}


def _mirror(name: str) -> str:
    return name.replace("left_", "right_")


def synthetic_motion(t: int = 40, speed: float = 0.01, swing: float = 0.3) -> HumanMotion:
    """A subject in G1's zero posture (arms down, forearms forward) sliding forward along +x, the
    arms swinging about the shoulder pitch axis."""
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
    local = {n: np.eye(3) for n in names}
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
    return HumanMotion(
        "smplx", 30.0, names, parents, pos, rot, rest, rest_up=(0, 1, 0), rest_ground=0.0, meta={"source": "synthetic"}
    )


@pytest.fixture(scope="module")
def engine(g1):
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    return LocomotionRetargeter(g1, CONFIG, self_collision=False)


@needs_g1
def test_clip_params_are_computed_from_the_rest_pose(engine):
    m = synthetic_motion()
    p = engine.clip_params(m)
    assert p.human_leg == pytest.approx(
        np.linalg.norm(np.subtract(_REST["left_hip"], _REST["left_knee"]))
        + np.linalg.norm(np.subtract(_REST["left_knee"], _REST["left_ankle"]))
    )
    # one uniform scale: robot (leg + upper) over human (leg + upper)
    robot_leg, robot_upper = 0.3409 + 0.3176, 0.4162 + 0.1845 + 0.1843
    uniform = (robot_leg + robot_upper) / (p.human_leg + p.human_upper)
    assert p.leg_scale == pytest.approx(uniform, rel=2e-3) and p.upper_scale == p.leg_scale
    assert p.human_ankle_height == pytest.approx(0.08)
    assert p.floor_dz == pytest.approx(p.leg_scale * 0.08 - 0.035)
    np.testing.assert_allclose(engine.root_offset, [0, 0, 0.1027], atol=1e-4)


@needs_g1
def test_engine_runs_on_a_synthetic_clip(engine):
    # sliding at 0.6 m/s, faster than the contact labels' 0.45 m/s: the no-slip task stays off
    m = synthetic_motion(speed=0.02)
    res = engine.retarget(m, bucket=64)
    q = res.q
    assert q.shape == (m.num_frames, 36) and np.isfinite(q).all()
    np.testing.assert_allclose(np.linalg.norm(q[:, 3:7], axis=1), 1.0, atol=1e-9)
    checks = engine.sanity(q)
    assert checks["limit_violation_config"] < 1e-6 and checks["nonfinite"] == 0
    assert checks["sphere_bottom_min"] > -3e-3 and 0.65 < checks["root_z_median"] < 0.82
    assert checks["foot_ee_z_median"] < 0.02  # feet on the floor
    # The root follows the scaled translation.
    leg = res.meta["clip_params"]["leg_scale"]
    np.testing.assert_allclose(q[-1, 0] - q[0, 0], leg * 0.02 * (m.num_frames - 1), atol=0.01)
    # The robot stands in its zero posture (the human is in G1's zero posture): legs straight.
    knees = [7 + res.joint_names.index(j) for j in ("left_knee_joint", "right_knee_joint")]
    assert np.abs(q[:, knees]).max() < 0.25
    assert res.timing["batch_devices"] == 1 and res.meta["config"] == "locomotion/smplx_to_unitree_g1.json"


@needs_g1
def test_batch_equals_single_clips(engine):
    a, b = synthetic_motion(30), synthetic_motion(45, speed=-0.005)
    single = [engine.retarget(m, bucket=64).q for m in (a, b)]
    batch = [r.q for r in engine.retarget_many([a, b], devices=1, bucket=64)]
    for s, t in zip(single, batch, strict=True):
        np.testing.assert_allclose(s, t, atol=1e-12)


@needs_g1
def test_self_collision_and_floor_switches(g1):
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(g1, CONFIG, self_collision=True)
    names = [type(c).__name__ for c in eng.solver.constraints]
    # every G1 link with spheres has floor points (the feet's and body_points), so no sphere floor rows
    assert names == ["JointLimits", "PointFloorConstraint", "LinkPointFloorConstraint", "CapsuleSelfCollision"]
    q = eng.retarget(synthetic_motion(20), bucket=32).q
    assert np.isfinite(q).all()
    checks = eng.sanity(q)
    # The CBF keeps the pairs apart up to its one-step linearization error (the evaluation's 1 mm
    # tolerance); with the heavier shoulder damping one fast synthetic frame overshoots by 0.5 mm.
    assert checks["self_collision_min_dist"] > -1e-3
    no_floor = LocomotionRetargeter(
        load_humanoid("unitree_g1", spheres="none"), CONFIG, floor=False, self_collision=False
    )
    assert [type(c).__name__ for c in no_floor.solver.constraints] == ["JointLimits"]
    with pytest.raises(ValueError):
        LocomotionRetargeter(load_humanoid("unitree_g1", spheres="none"), CONFIG, self_collision=False)
    with pytest.raises(ValueError, match="self-collision"):  # on by default, and it needs the sphere set's pairs
        LocomotionRetargeter(load_humanoid("unitree_g1", spheres="none"), CONFIG, floor=False)


def test_self_collision_is_the_default(g1):
    """Self-collision avoidance is on by default: in the engine and in the command line, where
    --no-self-collision turns it off and --self-collision is still accepted."""
    import importlib.util

    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(g1, CONFIG)
    assert eng.self_collision and "CapsuleSelfCollision" in [type(c).__name__ for c in eng.solver.constraints]
    spec = importlib.util.spec_from_file_location(
        "emr_scripts_retarget_locomotion", paths.REPO_ROOT / "scripts" / "retarget" / "locomotion.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.parse_args([]).self_collision is True
    assert script.parse_args(["--self-collision"]).self_collision is True
    assert script.parse_args(["--no-self-collision"]).self_collision is False


@needs_g1
def test_output_smoothing_is_opt_in_and_keeps_limits_and_floor(engine, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "emr_retarget_locomotion_smooth", paths.REPO_ROOT / "scripts" / "retarget" / "locomotion.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.parse_args([]).smooth_output is False and script.parse_args([]).smooth_window == 9
    assert script.parse_args(["--smooth-output", "--smooth-window", "7"]).smooth_window == 7

    res = engine.retarget(synthetic_motion(60, speed=0.02), bucket=64)
    assert "post_filter" not in res.meta and "post_filter_s" not in res.timing  # the solve does not filter
    raw, jerky = res.q, res.q.copy()
    jerky[np.arange(10, 50, 9), 7:] += 0.02  # one-frame jerks on every joint
    res = LocomotionResult(res.robot, res.fps, jerky.copy(), res.joint_names, res.root_link, res.timing, res.meta)
    out = engine.smooth(res)
    np.testing.assert_array_equal(res.q, jerky)  # the input is left alone
    assert out.q.shape == raw.shape and np.isfinite(out.q).all() and out.joint_names == res.joint_names
    pf = out.meta["post_filter"]
    assert pf["type"] == "savgol" and pf["window"] == 9 and pf["order"] == 2 and not pf["skipped"]
    assert pf["floor_lift"] is True and pf["below_solved_max_mm"] < 1e-6 and out.timing["post_filter_s"] > 0
    assert {k: v for k, v in out.meta.items() if k != "post_filter"} == res.meta
    third = lambda q: np.abs(np.diff(q[:, 7:], n=3, axis=0)).max()  # noqa: E731
    assert third(out.q) < 0.3 * third(jerky) and np.abs(out.q[:, 7:] - raw[:, 7:]).max() < 0.02
    before, after = engine.sanity(jerky), engine.sanity(out.q)
    assert after["limit_violation_config"] == 0.0 and after["nonfinite"] == 0
    assert after["sphere_bottom_min"] >= min(before["sphere_bottom_min"], 0.0) - 1e-9
    back = LocomotionResult.load(out.save(tmp_path / "smoothed.npz"))
    assert back.meta["post_filter"] == pf and back.timing == out.timing
    wide = engine.smooth(res, window=15)
    assert wide.meta["post_filter"]["window"] == 15 and third(wide.q) < third(out.q)


def test_result_roundtrip_and_relative_meta(tmp_path):
    q = np.random.default_rng(0).normal(size=(5, 36))
    res = LocomotionResult(
        "unitree_g1",
        30.0,
        q,
        [f"j{i}" for i in range(29)],
        timing={"batch_fps": 1.0},
        meta={"config": "locomotion/x.json", "human_meta": {"source": "a/b.npz"}},
    )
    back = LocomotionResult.load(res.save(tmp_path / "r.npz"))
    np.testing.assert_array_equal(back.q, q)
    assert back.joint_names == res.joint_names and back.meta == res.meta and back.timing == res.timing
    np.testing.assert_array_equal(back.dof_pos, q[:, 7:])
    with np.load(tmp_path / "r.npz") as f:
        np.testing.assert_array_equal(f["root_quat_wxyz"], q[:, 3:7])
    for source in (str(tmp_path / "x.npz"), "\\\\nas\\share\\x.npz"):
        bad = LocomotionResult("unitree_g1", 30.0, q, res.joint_names, meta={"human_meta": {"source": source}})
        with pytest.raises(ValueError, match="absolute"):
            bad.save(tmp_path / "bad.npz")


# ---------------------------------------------------------------- Unitree H2, link-pair selection, steps

H2_URDF = paths.ASSETS_DIR / "robots/unitree_h2/H2.urdf"
needs_h2 = pytest.mark.skipif(not H2_URDF.is_file(), reason="H2 assets not fetched (scripts/setup/fetch_assets.py)")
H2_CONFIG = params.task_config_path("locomotion", "smplx", "unitree_h2")


@pytest.fixture(scope="module")
def h2():
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid("unitree_h2")


def test_h2_config_parses():
    cfg = load_locomotion_config("smplx", "unitree_h2")
    assert cfg.path == "locomotion/smplx_to_unitree_h2.json" and cfg.robot == "unitree_h2"
    assert len(cfg.frames) == 16 and cfg.frames[cfg.root_frame].robot == "pelvis"
    feet = {f.robot: f for f in cfg.frames if "ankle" in f.robot}
    assert feet["left_ankle_roll_link"].position == "leg" and feet["left_ankle_roll_link"].rot_weight == 0
    assert feet["left_ankle_pitch_link"].rot_joint == "left_foot" and feet["left_ankle_pitch_link"].pos_weight == 0
    assert cfg.joint_limit_overrides["left_elbow_joint"] == (-0.986, 1.7)
    # the untracked head joints are held at 0 (SOMA inherits the lock)
    for c in (cfg, load_locomotion_config("soma", "unitree_h2")):
        assert c.joint_limit_overrides["head_pitch_joint"] == c.joint_limit_overrides["head_yaw_joint"] == (0.0, 0.0)


@needs_h2
def test_h2_rotation_offsets_follow_the_matching_pose(h2):
    raw = json.loads(H2_CONFIG.read_text(encoding="utf-8"))
    tfs = h2.zero_pose_transforms()
    links = {f["robot"]: tfs[h2.link_joint_index(f["robot"]), :3, :3] for f in raw["frames"]}
    derived = matching_offsets_wxyz(links, {f["robot"]: f["match_pose"] for f in raw["frames"]})
    for f in raw["frames"]:
        np.testing.assert_allclose(f["rot_offset_wxyz"], derived[f["robot"]], atol=1e-11, err_msg=f["robot"])


@needs_h2
def test_h2_t_pose_targets_match_the_robot_t_pose(h2):
    """As for G1: the SMPL-X T-pose gives H2's link rotations with the shoulders rolled out and the
    elbows extended by 90 deg (H2's joint axes)."""
    cfg = load_locomotion_config(H2_CONFIG)
    q = np.array(h2.robot.default_configuration)
    for joint, value in (
        ("left_shoulder_roll_joint", np.pi / 2),
        ("right_shoulder_roll_joint", -np.pi / 2),
        ("left_elbow_joint", np.pi / 2),
        ("right_elbow_joint", np.pi / 2),
    ):
        q[7 + h2.joint_names.index(joint)] = value
    tfs = np.asarray(h2.robot.joint_to_world_transforms(q))
    for f in cfg.frames:
        target = SMPLX_TO_WORLD @ f.rot_offset_matrix()
        assert _angle(target, tfs[h2.link_joint_index(f.robot), :3, :3]) < 0.05, f.robot
    lw = tfs[h2.link_joint_index("left_wrist_yaw_link"), :3, 3] - tfs[h2.link_joint_index("left_elbow_link"), :3, 3]
    assert lw[1] > 0.17


@needs_h2
def test_h2_engine_runs_on_a_synthetic_clip(h2):
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(h2, H2_CONFIG, self_collision=False)
    m = synthetic_motion()
    res = eng.retarget(m, bucket=64)
    assert res.q.shape == (m.num_frames, 38) and np.isfinite(res.q).all()
    checks = eng.sanity(res.q)
    assert checks["limit_violation_config"] < 1e-6 and checks["sphere_bottom_min"] > -3e-3
    knees = [7 + res.joint_names.index(j) for j in ("left_knee_joint", "right_knee_joint")]
    assert np.abs(res.q[:, knees]).max() < 0.25
    heads = [7 + res.joint_names.index(j) for j in ("head_pitch_joint", "head_yaw_joint")]
    assert np.abs(res.q[:, heads]).max() < 1e-9  # untracked joints stay at zero


def test_new_config_fields_validate():
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg = LocomotionConfig.from_dict(data)
    assert cfg.self_collision.selection in ("spheres", "links", "capsules") and cfg.solver.steps_per_frame >= 1
    for change in (
        lambda d: d["self_collision"].update(selection="pairs"),
        lambda d: d.setdefault("solver", {}).update(steps_per_frame=0),
    ):
        bad = json.loads(CONFIG.read_text(encoding="utf-8"))
        change(bad)
        with pytest.raises(ValueError):
            LocomotionConfig.from_dict(bad)


@needs_g1
@pytest.mark.parametrize("margin", ["scalar", "per_pair"])
def test_link_pair_selection_takes_the_closest_sphere_pair_per_link_pair(margin):
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

    model = load_humanoid("unitree_g1", spheres="fitted")
    robot = model.robot
    rng = np.random.default_rng(7)
    m = 0.002 if margin == "scalar" else rng.uniform(-0.003, 0.004, len(np.asarray(robot.sc_pairs)))
    con = LinkPairSelfCollision(robot, max_rows=32, gain=30.0, margin=m)
    assert con.num_link_pairs == len(model.config.pairs_for("fitted")) and con.num_rows == 32
    parents = np.asarray(robot.flat_collision_parent_idxs)[np.asarray(robot.sc_pairs)]
    link_pair = [tuple(sorted(p)) for p in parents]
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
    for _ in range(8):
        q = np.array(robot.default_configuration)
        q[:3] = rng.uniform(-20.0, 20.0, 3)  # far from the origin: the |x|^2 + |y|^2 - 2 x.y form stays exact
        q[7:] = rng.uniform(lo, hi) * 0.8
        tfs = robot.joint_to_world_transforms(jnp.asarray(q))
        h = np.asarray(robot.self_collision_distances(jnp.asarray(q))) - m
        best: dict = {}  # reference: every sphere pair, the closest one per link pair
        for i, k in enumerate(link_pair):
            if k not in best or h[i] < h[best[k]]:
                best[k] = i
        idx_ref = np.array(list(best.values()))
        h_new, idx_new, pos = (np.asarray(x) for x in jax.jit(con.closest_per_link_pair)(tfs))
        np.testing.assert_allclose(np.sort(h_new), np.sort(h[idx_ref]), atol=1e-12)
        assert set(idx_new.tolist()) == set(idx_ref.tolist())
        np.testing.assert_allclose(pos, np.asarray(robot._link_collision_positions(tfs)))
        jac, rhs = jax.jit(con.rows)(jnp.asarray(q), None)
        assert jac.shape == (32, robot.nv)
        keep = idx_ref[np.argsort(h[idx_ref])[:32]]
        np.testing.assert_allclose(np.sort(np.asarray(rhs)), 30.0 * h[keep], atol=1e-12)
        full = np.asarray(robot.self_collision_jacobian(jnp.asarray(q)))
        np.testing.assert_allclose(np.asarray(-jac)[np.argsort(np.asarray(rhs))], full[keep], atol=1e-12)


@needs_g1
def test_zero_pose_clearance_adds_pairs_with_per_sphere_pair_margins():
    import jax.numpy as jnp

    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    extra = [["torso_link", "left_shoulder_yaw_link"], ["torso_link", "right_shoulder_yaw_link"]]
    # the sphere link-pair selection (the default is capsules, tests/test_locomotion_contact.py)
    data["self_collision"].update(selection="links", extra_pairs=extra, zero_pose_clearance=True)
    data["self_collision"].pop("capsules", None)
    cfg = LocomotionConfig.from_dict(data)
    assert cfg.self_collision.extra_pairs == tuple(tuple(p) for p in extra)
    eng = LocomotionRetargeter("unitree_g1", cfg, self_collision=True)
    robot = eng.model.robot
    base = load_humanoid("unitree_g1").robot  # the sphere set's own pairs
    con = eng.solver.constraints[-1]
    assert con.num_link_pairs == len(eng.model.config.pairs_for(None)) + 2
    # the registered config uses them; a built model without them is rebuilt with them
    rebuilt = LocomotionRetargeter(load_humanoid("unitree_g1"), cfg, self_collision=True)
    assert len(np.asarray(rebuilt.model.robot.sc_pairs)) == len(np.asarray(robot.sc_pairs))
    d0 = np.asarray(robot.self_collision_distances(jnp.asarray(robot.default_configuration)))
    assert len(d0) > len(np.asarray(base.sc_pairs)) and (d0 < 0).any()  # the added pairs overlap at zero pose
    np.testing.assert_allclose(con.margin, np.minimum(cfg.self_collision.margin, d0))
    # at the zero pose no row is violated, and the sanity check counts no self-collision
    _, rhs = con.rows(jnp.asarray(robot.default_configuration), None)
    assert np.asarray(rhs).min() >= -1e-12
    assert eng.sanity(np.asarray(robot.default_configuration)[None])["frames_self_collision"] == 0.0
    # without avoidance the pairs are not added
    assert len(np.asarray(LocomotionRetargeter("unitree_g1", cfg, self_collision=False).model.robot.sc_pairs)) == len(
        np.asarray(base.sc_pairs)
    )
    bad = json.loads(CONFIG.read_text(encoding="utf-8"))
    bad["self_collision"].update(selection="spheres", zero_pose_clearance=True)
    with pytest.raises(ValueError, match="zero_pose_clearance"):
        LocomotionConfig.from_dict(bad)


def test_contact_labels_config_and_weights():
    from extreme_motion_retargeting.tasks.locomotion.engine import contact_intervals, contact_weights, farthest_points

    assert contact_intervals(np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool), min_frames=3) == [(4, 8)]
    assert contact_intervals(np.ones(4, bool)) == [(0, 4)]
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    # the registered G1 config: the stance target lock, no-slip at 200
    cl = LocomotionConfig.from_dict(data).contact_lock
    assert cl.enabled and cl.speed_thresh == 0.45 and cl.no_slip_weight == 200
    assert cl.target_lock_frames == 8 and cl.target_lock_settle == 5
    assert cl.plant_weight == 100 and cl.ramp_in_frames == 4 and cl.blend_frames == 4  # plant rows, ramped
    data["contact_lock"] = {"enabled": True, "blend_frames": 5}
    cl = LocomotionConfig.from_dict(data).contact_lock
    assert cl.enabled and cl.blend_frames == 5 and cl.ankles == ("left_ankle", "right_ankle")
    assert cl.no_slip_weight == 0 and cl.speed_thresh == 0.3  # defaults
    del data["contact_lock"]
    assert not LocomotionConfig.from_dict(data).contact_lock.enabled
    contact = np.zeros((20, 2), bool)
    contact[5:15, 0] = True
    contact[2:4, 1] = True  # shorter than min_frames
    w = contact_weights(contact, min_frames=3, blend_frames=2)
    np.testing.assert_allclose(w[5:15, 0], 1.0)  # full weight to the end of the contact,
    np.testing.assert_allclose(w[15:17, 0], [0.75, 0.25])  # then down once the foot is off
    assert w[:5].max() == 0 and w[17:].max() == 0 and w[:, 1].max() == 0
    edge = np.zeros((6, 1), bool)
    edge[2:] = True  # ramps are clipped at the clip's end
    np.testing.assert_allclose(contact_weights(edge, 3, 2)[:, 0], [0, 0, 1, 1, 1, 1])
    # push-off speed gate: applied from the contact's slowest (largest-gate) frame on; the ramp after the contact
    # starts from the last gated weight
    gate = np.ones((20, 2))
    gate[5:7, 0] = 0.5  # landing: still moving, kept at full weight
    gate[12:15, 0] = [0.8, 0.4, 0.1]  # push-off
    g = contact_weights(contact, min_frames=3, blend_frames=2, gate=gate)
    np.testing.assert_allclose(g[5:12, 0], 1.0)
    np.testing.assert_allclose(g[12:17, 0], [0.8, 0.4, 0.1, 0.075, 0.025])
    np.testing.assert_array_equal(contact_weights(contact, 3, 2, gate=np.ones((20, 2))), w)
    pts = np.array([[0, 0, 0], [1, 0, 0], [0.9, 0, 0], [0, 1, 0], [0.5, 0.5, 0]], float)
    assert list(farthest_points(pts, 3)) == [0, 3, 1] or list(farthest_points(pts, 3)) == [0, 1, 3]
    assert list(farthest_points(pts, 0)) == list(range(5))


def test_contact_gate_falls_with_the_foot_speed():
    """The push-off speed gate (contact_lock.speed_fade, default 0.3): 1 for a foot slower than speed_thresh -
    speed_fade, below 1 when it moves faster; "speed_fade": 0 turns it off (the v0.1.9 behaviour: no gate, the
    contact weights of the labels alone). Only the config is read, so no robot is built."""
    from types import SimpleNamespace

    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg = LocomotionConfig.from_dict(data)
    assert cfg.contact_lock.speed_fade == 0.3  # the default of every registered humanoid
    for robot in ("unitree_g1", "unitree_h2", "booster_t1", "limx_oli"):
        assert load_locomotion_config("soma", robot).contact_lock.speed_fade == 0.3
    data["contact_lock"]["speed_fade"] = 0.0  # switched off: the former behaviour is still reachable
    off = LocomotionConfig.from_dict(data)
    assert off.contact_lock.speed_fade == 0.0
    assert LocomotionRetargeter.contact_gate(SimpleNamespace(config=off), synthetic_motion(10)) is None
    slow = LocomotionRetargeter.contact_gate(SimpleNamespace(config=cfg), synthetic_motion(20, speed=0.001))
    fast = LocomotionRetargeter.contact_gate(SimpleNamespace(config=cfg), synthetic_motion(20, speed=0.012))
    assert slow.shape == (20, 2)
    np.testing.assert_allclose(slow, 1.0)  # 0.03 m/s
    assert 0.0 < fast.min() and fast.max() < 1.0  # 0.36 m/s: inside the fade


def test_no_slip_point_weights_follow_the_lowest_points():
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.constraints import NoSlipTask

    class _Robot:  # point_weights uses no robot data
        pass

    task = NoSlipTask(_Robot(), [0, 0, 1, 1], np.zeros((4, 3)), [0, 0, 1, 1], weight=10.0, sigma=0.01)
    assert task.num_rows == 4 and task.gain == 0.0  # two rows per foot
    w = np.asarray(task.point_weights(jnp.array([0.0, 0.05, 0.02, 0.02]), jnp.array([1.0, 0.25])))
    p0 = 1 / (1 + np.exp(-5))
    np.testing.assert_allclose(w, 10 * np.sqrt([p0, 1 - p0, 0.125, 0.125]))
    np.testing.assert_allclose(np.asarray(task.point_weights(jnp.zeros(4), jnp.zeros(2))), 0.0)


@needs_g1
def test_no_slip_holds_the_feet_in_contact(g1):
    """The synthetic subject slides forward with its feet on the floor: with every frame labelled in
    contact, the no-slip task holds the feet back at first (until the legs, reaching back from the
    pelvis, and the foot targets pull them along)."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["contact_lock"] = {"enabled": True, "no_slip_weight": 300, "no_slip_points": 16}
    eng = LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False)
    assert [type(t).__name__ for t in eng.solver.tasks] == ["FrameTask", "NoSlipTask"]
    assert eng.solver.tasks[1].num_rows == 2 * 2
    m = synthetic_motion(40, speed=0.005)
    params = eng.clip_params(m)
    poses = m.poses(eng.pose_joints, eng.pose_rot_joints)
    on = eng.frames_from_poses(poses, m.fps, params, contact=np.ones((m.num_frames, 2), bool))
    off = eng.frames_from_poses(poses, m.fps, params, contact=np.zeros((m.num_frames, 2), bool))
    np.testing.assert_array_equal(on["poses"], off["poses"])  # the labels leave the targets as they are
    assert on["contact"].shape == (m.num_frames, 2) and off["contact"].max() == 0
    q_on, q_off = (eng.retarget_frames([f], m.fps, bucket=64)[0][0] for f in (on, off))
    robot = eng.model.robot

    def foot_speed(q):
        xy = np.array(
            [
                [np.asarray(robot.left_foot_transform(x))[:2, 3], np.asarray(robot.right_foot_transform(x))[:2, 3]]
                for x in q[:8]
            ]
        )
        return np.linalg.norm(np.diff(xy, axis=0), axis=-1).mean()

    assert foot_speed(q_on) < 0.6 * foot_speed(q_off)
    del data["contact_lock"]
    plain = LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False)
    assert "contact" not in plain.frames_from_poses(poses, m.fps, params)
    assert len(plain.solver.tasks) == 1
    data["contact_lock"] = {"enabled": True, "no_slip_weight": 600}  # the no-slip task alone, no target lock
    with pytest.warns(UserWarning, match="no floor points"):  # the collision-geom sphere set: task left out
        from extreme_motion_retargeting.robots.humanoid import load_humanoid

        old = LocomotionRetargeter(
            load_humanoid("unitree_g1", spheres="fitted_collision_geoms"),
            LocomotionConfig.from_dict(data),
            self_collision=False,
        )
    assert len(old.solver.tasks) == 1 and "contact" not in old.frames_from_poses(poses, m.fps, params)


@needs_g1
def test_foot_plant_draws_contact_feet_to_the_floor(g1):
    """Targets lifted 4 cm (the subject floats): in contact, the plant rows bring the soles back to
    the floor; without them the feet follow the lifted ankle targets."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    def run(plant: float) -> np.ndarray:
        data = json.loads(CONFIG.read_text(encoding="utf-8"))
        data["contact_lock"] = {"enabled": True, "no_slip_weight": 300, "no_slip_points": 16, "plant_weight": plant}
        eng = LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False)
        assert eng.solver.tasks[1].num_rows == 2 * 2 + (2 * 16 if plant else 0)
        m = synthetic_motion(30, speed=0.0)
        params = eng.clip_params(m)
        poses = m.poses(eng.pose_joints, eng.pose_rot_joints)
        poses[:, :, 2] += 0.04
        frames = eng.frames_from_poses(poses, m.fps, params, contact=np.ones((m.num_frames, 2), bool))
        q = eng.retarget_frames([frames], m.fps, bucket=32)[0][0]
        return eng.sanity(q)["foot_ee_z_median"]

    lifted, planted = run(0.0), run(300.0)
    assert lifted > 0.02 and planted < 0.01


@needs_g1
def test_two_steps_per_frame_runs(g1):
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    reg = LocomotionRetargeter(g1, CONFIG, self_collision=False)  # the registered config: two steps per frame, with
    assert type(reg.retargeter).__name__ == "AccelSmoothRetargeter" and reg.retargeter.steps == 2  # root smoothing
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["solver"] = {**data["solver"], "root_smooth_weight": 0, "sca_smooth_weight": 0}  # plain differential IK
    eng = LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False)
    assert type(eng.retargeter).__name__ == "MultiStepRetargeter" and eng.retargeter.steps == 2
    data["solver"]["steps_per_frame"] = 1
    one = LocomotionRetargeter(g1, LocomotionConfig.from_dict(data), self_collision=False)
    assert type(one.retargeter).__name__ == "Retargeter"
    q2 = eng.retarget(synthetic_motion(20), bucket=32).q
    q1 = one.retarget(synthetic_motion(20), bucket=32).q
    assert np.isfinite(q2).all() and not np.array_equal(q1, q2)
    np.testing.assert_allclose(q1[0], q2[0])  # the first frame is converged by both


@needs_h2
def test_h2_mesh_feet_use_floor_points_instead_of_their_spheres(h2):
    """The fitted H2 set lists floor points for the foot meshes: the floor constraint takes them in
    place of the foot spheres (which reach below the sole)."""
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    pts = h2.floor_points()
    feet = ("left_ankle_pitch_link", "right_ankle_pitch_link")
    assert set(pts) == set(feet) and all(len(p) > 8 for p in pts.values())
    tfs = h2.zero_pose_transforms()
    for link in feet:  # zero pose: the sole is 1.2 mm up, the floor points at most 0.9 mm above it
        tf = tfs[h2.link_joint_index(link)]
        z = (pts[link] @ tf[:3, :3].T + tf[:3, 3])[:, 2]
        assert 0.0012 - 1e-5 < z.min() < 0.0012 + 0.0009 + 1e-5
    # the other links' floor rows: their spheres
    eng = LocomotionRetargeter(h2, _without_body_points(H2_CONFIG), self_collision=False)
    assert eng.floor_point_links == feet
    owners = h2.sphere_links()
    foot_joints = [h2.link_joint_index(k) for k in feet]
    assert not np.isin(owners[eng.floor_sphere_idxs], foot_joints).any()
    assert len(eng.floor_sphere_idxs) == np.count_nonzero(~np.isin(owners, foot_joints))
    names = [type(c).__name__ for c in eng.solver.constraints]
    assert "PointFloorConstraint" in names
    data = json.loads(H2_CONFIG.read_text(encoding="utf-8"))
    data["floor"]["constraint"]["link_points"] = False
    data["floor"]["constraint"].pop("body_points")
    off = LocomotionRetargeter(h2, LocomotionConfig.from_dict(data), self_collision=False)
    assert off.floor_point_links == () and off.floor_sphere_idxs is None
    # the collision-geom set: same points
    old = load_humanoid("unitree_h2", spheres="fitted_collision_geoms").floor_points()
    assert set(old) == set(pts) and all(np.array_equal(old[k], pts[k]) for k in pts)


@needs_g1
def test_g1_feet_use_floor_points_of_the_visual_foot_mesh(g1):
    """G1's collision feet are 4 sole spheres of 5 mm; the fitted set lists floor points derived
    from the visual foot mesh, which the floor constraint uses in place of the foot spheres. The
    collision-geom set (``fitted_collision_geoms``) keeps the 4 sole spheres as floor rows."""
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    pts = g1.floor_points()
    assert set(pts) == set(feet) and all(len(p) > 8 for p in pts.values())
    for link in feet:
        # the foot mesh spans 208 mm (heel -66 mm to toe +142 mm) and reaches 35.4 mm below the ankle roll joint
        # (0.4 mm below the sole spheres); the floor points bound it to 1.1 mm
        p = pts[link]
        assert p[:, 0].min() < -0.06 and p[:, 0].max() > 0.14
        assert -0.035409 - 2e-6 < p[:, 2].min() < -0.035409 + 0.0011
    eng = LocomotionRetargeter(g1, _without_body_points(CONFIG), self_collision=False)
    assert eng.floor_point_links == feet
    owners = g1.sphere_links()
    foot_joints = [g1.link_joint_index(k) for k in feet]
    assert not np.isin(owners[eng.floor_sphere_idxs], foot_joints).any()
    old = load_humanoid("unitree_g1", spheres="fitted_collision_geoms")
    assert old.floor_points() == {}
    old_eng = LocomotionRetargeter(old, _without_body_points(CONFIG), self_collision=False)
    assert old_eng.floor_point_links == () and old_eng.floor_sphere_idxs is None
    sole = np.isin(old.sphere_links(), foot_joints)  # every sphere is a floor row, the feet's are the sole spheres
    assert sole.sum() == 8 and np.allclose(np.asarray(old.robot.flat_collision_radii)[sole], 0.005)


@needs_h2
def test_point_floor_constraint_rows_match_finite_differences(h2):
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.constraints import PointFloorConstraint

    robot = h2.robot
    pts = h2.floor_points()["left_ankle_pitch_link"][:5]
    joint = np.full(len(pts), h2.link_joint_index("left_ankle_pitch_link"))
    con = PointFloorConstraint(robot, joint, pts, gain=30.0, margin=0.001)
    rng = np.random.default_rng(6)
    q = np.array(robot.default_configuration)
    q[7:] = rng.uniform(robot.actuated_joint_lower_limits, robot.actuated_joint_upper_limits) * 0.4
    g, rhs = (np.asarray(x) for x in con.rows(jnp.asarray(q), None))
    assert g.shape == (5, robot.nv)

    def heights(qq):
        return np.asarray(con.heights(robot.joint_to_world_transforms(jnp.asarray(qq)))[0])

    z0 = heights(q)
    np.testing.assert_allclose(rhs, 30.0 * (z0 - 0.001))
    tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))[joint[0]]
    np.testing.assert_allclose(z0, (pts @ tfs[:3, :3].T + tfs[:3, 3])[:, 2])
    eps = 1e-6
    for k in (2, 7 + h2.joint_names.index("left_knee_joint"), 7 + h2.joint_names.index("left_ankle_pitch_joint")):
        dq = np.zeros_like(q)
        dq[k] = eps  # base z and revolute joints: velocity index = position index - 1
        fd = (heights(q + dq) - heights(q - dq)) / (2 * eps)
        np.testing.assert_allclose(-g[:, k if k < 3 else k - 1], fd, atol=1e-6)
    top = PointFloorConstraint(robot, joint, pts, max_rows=2, gain=30.0, margin=0.001)
    _, rhs2 = top.rows(jnp.asarray(q), None)
    np.testing.assert_allclose(np.sort(np.asarray(rhs2)), np.sort(rhs)[:2])


def test_no_slip_holds_the_weighted_mean_of_each_foot(g1):
    """Two rows per foot, the bearing-weighted mean of the points' horizontal Jacobians (here four
    equally low points: the plain mean), weight ``weight * sqrt(contact)``."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.constraints import NoSlipTask, point_jacobians
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(g1, CONFIG, self_collision=False)
    robot = eng.model.robot
    joint = np.full(4, eng.model.link_joint_index("left_ankle_roll_link"))
    pts = np.array([[0.05, 0.02, -0.03], [-0.05, 0.02, -0.03], [0.05, -0.02, -0.03], [-0.05, -0.02, -0.03]])
    q = jnp.asarray(robot.default_configuration)
    task = NoSlipTask(robot, joint, pts, np.zeros(4, int), weight=10.0)
    jac, vdes, w = task.linearize(q, {"contact": jnp.full(1, 0.25)})
    assert jac.shape[0] == 2 and np.allclose(np.asarray(vdes), 0.0) and np.allclose(np.asarray(w), 5.0)
    tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs)
    r = jnp.einsum("kab,kb->ka", tfs[joint][:, :3, :3], pts)
    per_point = np.asarray(point_jacobians(jv[joint], jw[joint], r))[:, :2]
    np.testing.assert_allclose(np.asarray(jac), per_point.mean(axis=0), atol=1e-9)


def test_no_slip_qp_terms_of_the_packed_solve_match_the_frax_task(g1):
    """``NoSlipTask.add_to_qp`` (the packed one-device solve and teleop) adds the same ``P``, ``c`` as frax builds
    from ``linearize``, in a turned pose with both feet partly in contact (its one-link-per-foot shortcut once had
    the sign of ``Jw x r`` flipped, which pulled the stance feet the wrong way on one device)."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(g1, CONFIG, self_collision=False)
    task = eng._noslip_task
    assert task is not None and task._single_link_per_foot
    robot = eng.model.robot
    rng = np.random.default_rng(3)
    q = np.array(robot.default_configuration, dtype=np.float64)
    q[3:7] = [np.cos(0.4), 0.1, 0.2, np.sin(0.4)]
    q[3:7] /= np.linalg.norm(q[3:7])
    q[7:] += 0.2 * rng.standard_normal(robot.nv - robot.nv_floating)
    contact = jnp.array([1.0, 0.3])
    tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs)
    p, c = task.add_to_qp(jnp.zeros((robot.nv, robot.nv)), jnp.zeros(robot.nv), contact, tfs, jv, jw)
    jac, vdes, w = task.linearize(jnp.asarray(q), {"contact": contact})
    wj = w[:, None] * jac
    np.testing.assert_allclose(np.asarray(p), np.asarray(wj.T @ wj), atol=1e-8 * float(jnp.abs(p).max()))
    np.testing.assert_allclose(np.asarray(c), np.asarray(-(w * vdes) @ wj), atol=1e-8 * float(jnp.abs(c).max()))


def test_stance_target_lock_holds_the_ankle_target():
    """contact_lock.target_lock_*: over a contact the ankle target holds the contact's mean position; around it only
    the small stance drift is blended in and out, so the target never runs ahead of a fast swing and has no jump."""
    import types

    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter.__new__(LocomotionRetargeter)
    cl = types.SimpleNamespace(target_lock_frames=6, target_lock_settle=3, ankles=("A",), min_frames=3)
    eng.config, eng.pose_joints = types.SimpleNamespace(contact_lock=cl), ("A", "B")
    t = np.arange(60)
    # swing, drift, swing
    x = np.where(t < 20, 0.05 * t, np.where(t < 40, 1.0 + 0.003 * (t - 20), 1.06 + 0.05 * (t - 40)))
    poses = np.zeros((60, 2, 7))
    poses[:, 0, 0] = x
    poses[:, 1, 0] = x  # another joint: left as it is
    contact = np.zeros((60, 1), bool)
    contact[20:40] = True
    out = eng.lock_stance_targets(poses, contact)
    xs = out[:, 0, 0]
    anchor = x[20:40].mean()
    np.testing.assert_allclose(xs[23:37], anchor)  # held between the settle frames
    np.testing.assert_array_equal(out[:, 1], poses[:, 1])
    np.testing.assert_array_equal(xs[:14], x[:14])  # untouched outside the blends
    assert np.abs(xs - x).max() <= np.abs(x[20:40] - anchor).max() + 1e-12  # only the stance drift is added
    assert np.abs(np.diff(xs)).max() <= 1.25 * np.abs(np.diff(x)).max()  # no jump: steps stay near the human's


def test_velocity_override_above_the_urdf_is_clamped():
    """A velocity override may only lower a joint's speed limit: one above the robot's URDF limit warns and the URDF
    limit is used."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["joint_limits"]["velocity_overrides"] = {**data["joint_limits"]["velocity_overrides"], "left_knee_joint": 99.0}
    with pytest.warns(UserWarning, match="velocity override of left_knee_joint"):
        eng = LocomotionRetargeter("unitree_g1", LocomotionConfig.from_dict(data), self_collision=False)
    robot = eng.model.robot
    i = eng.model.joint_index("left_knee_joint") - robot.nv_floating
    urdf = robot.actuated_joint_max_velocities[i]
    assert eng.v_max[i] == pytest.approx(urdf / eng.config.solver.steps_per_frame)


def test_near_cap_smoothing_is_off_by_default_and_spans_the_chain():
    """solver.cap_smooth_*: off (no near-cap term) unless a weight is set; on, a joint's activity spreads to its
    kinematic chain (a knee: its leg) and the root translation takes the largest activity."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter("unitree_g1", CONFIG, self_collision=False)
    assert eng.config.solver.cap_smooth_weight == 0.0 and eng.retargeter.vcap is None
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["solver"] = {**data["solver"], "cap_smooth_weight": 300.0, "cap_smooth_root_weight": 1e5}
    on = LocomotionRetargeter("unitree_g1", LocomotionConfig.from_dict(data), self_collision=False)
    rt, robot = on.retargeter, on.model.robot
    assert rt.vcap is not None and rt.vcap["near"] == 0.9
    nf, names = robot.nv_floating, list(robot.joint_names)
    knee = names.index("left_knee_joint")
    v_prev = np.zeros((rt.steps, robot.nv))
    v_prev[0, knee] = rt.vcap["v_max"][knee]  # the knee at its cap in an IK step of the previous frame
    act = np.asarray(rt.cap_activity(jnp.asarray(v_prev), jnp.zeros(robot.nv)))
    leg = [
        names.index(f"left_{j}_joint")
        for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
    ]
    assert np.allclose(act[leg], 1.0) and act[:nf].max() == 1.0
    assert act[names.index("right_knee_joint")] == 0.0 and act[names.index("left_shoulder_pitch_joint")] == 0.0
    w = np.asarray(rt.cap_weights(jnp.asarray(act)))
    assert np.allclose(w[:3], 1e5) and np.allclose(w[3:nf], 0.0) and w[knee] == 300.0
    held = np.asarray(rt.cap_activity(jnp.zeros_like(jnp.asarray(v_prev)), jnp.asarray(act)))
    assert held[knee] == pytest.approx(rt.vcap["decay"])  # held for a few frames after


def test_registered_config_builds_without_self_collision():
    """SCA-local smoothing (solver.sca_smooth_*) needs the capsule self-collision pairs: with self-collision off it
    is left out instead of failing."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter("unitree_g1", CONFIG, self_collision=False)
    assert eng.config.solver.sca_smooth_weight > 0 and eng.sc_caps is None
    assert type(eng.retargeter).__name__ == "AccelSmoothRetargeter" and eng.retargeter.sca is None
