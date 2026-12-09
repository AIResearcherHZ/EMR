"""The HOI method ``hand_first`` on the robot grid: G1 / H2 x SHARPA Wave / Dex5-1.

The method settings are the same on every robot; the robot configuration (hand, body locomotion
config, torso, feet, head) comes from the robot's configs. With GRAB available, a short clip per new
robot (floating palms from the dexterous initializer, so no hand solve is compiled)."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.paths import DATA_DIR

GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "mug_pass_1.npz"
ROBOTS = {  # robot -> (hand, body config, foot link suffix, head joints held at 0)
    "unitree_g1_sharpa_wave": ("sharpa_wave", "smplx_to_unitree_g1", "ankle_roll_link", ()),
    "unitree_g1_dex5": ("unitree_dex5", "smplx_to_unitree_g1", "ankle_roll_link", ()),
    "unitree_h2_sharpa_wave": (
        "sharpa_wave",
        "smplx_to_unitree_h2",
        "ankle_pitch_link",
        ("head_pitch_joint", "head_yaw_joint"),
    ),
    "unitree_h2_dex5": (
        "unitree_dex5",
        "smplx_to_unitree_h2",
        "ankle_pitch_link",
        ("head_pitch_joint", "head_yaw_joint"),
    ),
}


@pytest.mark.parametrize("robot", list(ROBOTS))
def test_robot_settings(robot):
    """The hand and the body config follow the robot id; the other settings are the DEFAULTS on every robot."""
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS, robot_settings
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    hand, body, _, _ = ROBOTS[robot]
    assert robot_settings(robot) == {"hand": hand, "body_config": body}
    m = HOIPipeline(robot)
    assert m.config["hand"] == hand and m.config["body_config"] == body
    assert {k: v for k, v in m.config.items() if k not in ("hand", "body_config")} == {
        k: v for k, v in DEFAULTS.items() if k not in ("hand", "body_config")
    }
    assert list(m.config) == list(DEFAULTS)  # same order: meta.settings keeps its layout
    other = "unitree_dex5" if hand == "sharpa_wave" else "sharpa_wave"
    with pytest.raises(ValueError, match="hand"):
        HOIPipeline(robot, config={"hand": other})


@pytest.mark.parametrize("body", ["smplx_to_unitree_g1", "smplx_to_unitree_h2"])
def test_body_config_keeps_hoi_floor_and_self_collision(body):
    """HOI uses its own floor and self-collision settings (sphere floor rows off the feet, sphere self-collision
    "links") and the robot's own head-joint limits instead of the locomotion defaults (whole-body floor points,
    capsules, the H2 head lock), and its own stance / smoothing settings (no stance target lock, no-slip 600, no
    root / SCA-local smoothing); the rest is the locomotion config's."""
    import dataclasses

    from extreme_motion_retargeting.tasks.hoi.config import (
        HOI_BODY_CONTACT_LOCK,
        HOI_BODY_SELF_COLLISION,
        HOI_BODY_SOLVER,
        HOI_UNLOCKED_JOINTS,
        load_body_config,
    )
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config

    lcfg, loco = load_body_config(body), load_locomotion_config(*body.split("_to_"))
    assert lcfg.floor.body_points is None and lcfg.self_collision.selection == "links"
    assert dataclasses.asdict(lcfg.self_collision) == {
        **dataclasses.asdict(type(lcfg.self_collision)()),
        **{
            k: (tuple(map(tuple, v)) if k == "extra_pairs" else v)
            for k, v in HOI_BODY_SELF_COLLISION[lcfg.robot].items()
        },
    }
    assert lcfg.joint_limit_overrides == {
        k: v for k, v in loco.joint_limit_overrides.items() if k not in HOI_UNLOCKED_JOINTS
    }
    # HOI's stance task (no target lock, no-slip 600) and no root / SCA-local smoothing, not the locomotion defaults
    assert lcfg.contact_lock == dataclasses.replace(loco.contact_lock, **HOI_BODY_CONTACT_LOCK)
    assert lcfg.contact_lock.target_lock_frames == 0 and lcfg.contact_lock.no_slip_weight == 600
    assert lcfg.solver == dataclasses.replace(loco.solver, **HOI_BODY_SOLVER)
    assert (
        dataclasses.replace(
            lcfg,
            floor=loco.floor,
            self_collision=loco.self_collision,
            joint_limit_overrides=loco.joint_limit_overrides,
            contact_lock=loco.contact_lock,
            solver=loco.solver,
        )
        == loco
    )


@pytest.mark.parametrize("robot", ["unitree_g1_sharpa_wave", "unitree_h2_sharpa_wave"])
def test_body_stage_robot_geometry(robot):
    """Torso, feet, held head joints and the head point: the head geom centre (the evaluator's head
    mesh) in the torso frame equals MuJoCo's head geom position at a random pose (head joints at 0)."""
    import mujoco

    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    _, _, foot, head_joints = ROBOTS[robot]
    m = HOIPipeline(robot)
    m._setup()
    b = m.body
    assert b.torso_link == "torso_link"
    assert b.foot_links == (f"left_{foot}", f"right_{foot}")
    assert b.fixed_joints == head_joints
    nvf = b.robot.nv_floating
    active = {b.joint_names[i - nvf] for i in b.active[nvf:]}
    assert not active & set(head_joints)
    assert len(active) == 29  # 12 leg, 3 waist, 14 arm
    # the head point of the solver (torso pose x head centre) against MuJoCo's head geom
    mj = MjRobotModel(robot)
    mm = mj.model
    g = next(
        g
        for g in mj.eval_geoms + mj.visual_geoms
        if mm.geom_dataid[g] >= 0
        and mm.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and mm.mesh(mm.geom_dataid[g]).name == m._head["mesh"]
    )
    rng = np.random.default_rng(0)
    q = np.asarray(b.robot.default_configuration, dtype=np.float64).copy()
    nqf = b.robot.nq_floating
    lo, hi = b.loco.q_min, b.loco.q_max
    body = [i for i in range(len(b.joint_names)) if b.joint_names[i] in active]
    q[nqf + np.array(body)] = lo[body] + rng.random(len(body)) * (hi[body] - lo[body])
    Tt = np.asarray(b.robot.joint_to_world_transforms(q))[b.torso_joint]
    Hr = (Tt[:3, :3] @ m._head["center"] + Tt[:3, 3])[None]
    d = mujoco.MjData(mm)
    d.qpos[:] = mm.qpos0
    free = int(mm.jnt_qposadr[[j for j in range(mm.njnt) if mm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]])
    d.qpos[free : free + 7] = q[:7]
    for i, n in enumerate(b.joint_names):
        d.qpos[mm.jnt_qposadr[mm.joint(n).id]] = q[nqf + i]
    mujoco.mj_kinematics(mm, d)
    np.testing.assert_allclose(Hr[0], d.geom_xpos[g], atol=1e-6)


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
@pytest.mark.parametrize("robot", ["unitree_g1_dex5", "unitree_h2_sharpa_wave", "unitree_h2_dex5"])
def test_hand_first_short_clip(robot):
    """20 frames of mug_pass_1 on each new robot: finite joints within their limits, the H2 head joints
    at 0, the fingers the floating solution's, the palms near their targets, s = robot leg / human leg."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
    from extreme_motion_retargeting.tasks.hoi.object_stage import human_leg
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    hand, body, _, head_joints = ROBOTS[robot]
    clip = load_hoi_clip("grab:s1/mug_pass_1@132-794", max_frames=20)
    m = HOIPipeline(robot)
    m._setup()
    init = DexterousSetup(m._hand, SolverConfig()).initializer
    floating = {s: np.asarray(init.initialize(clip.dexterous[s].hand), dtype=np.float64) for s in SIDES}
    res = m.retarget(clip, floating=floating)
    T = clip.num_frames
    names = list(res.joint_names)
    fingers = set(hand_joints(robot, "right")) | set(hand_joints(robot, "left"))
    assert res.q.shape == (T, 7 + len(names)) and np.isfinite(res.q).all()
    assert len([n for n in names if n not in fingers]) == 29 + len(head_joints)
    assert res.meta["hand"] == hand and res.meta["body_config"] == f"locomotion/{body}.json"
    lo, hi = m.body.loco.q_min, m.body.loco.q_max
    assert np.all(res.q[:, 7:] >= lo - 1e-9) and np.all(res.q[:, 7:] <= hi + 1e-9)
    for j in head_joints:
        assert np.all(res.q[:, 7 + names.index(j)] == 0.0)
    assert res.meta["scene_map"]["scale"] == pytest.approx(m.robot_leg / human_leg(clip.body))
    for k, n in enumerate(m._hand.joint_names):
        i = names.index(m.hoi_cfg.hand_name(n, "right"))
        np.testing.assert_allclose(res.q[:, 7 + i], np.clip(floating["right"][:, 6 + k], lo[i], hi[i]), atol=1e-9)
    # the palms near their targets: these first frames are approach frames (palm weight 0.1, targets from
    # the initializer's palms), the full-clip contact check is test_hoi_hand_first.py's
    d = res.diagnostics
    for side in SIDES:
        assert d[f"{side}_palm_err_mm_all_p50"] < 50.0
