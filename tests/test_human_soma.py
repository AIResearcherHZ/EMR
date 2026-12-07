"""SOMA input: the SOMA-X npz reader and its forward kinematics, the SOMA locomotion configs (derived
from the SMPL-X ones by ``base`` + ``joint_map``), and the engine on a SOMA-named motion.

Runs without SOMA-X or any dataset (hand-made skeletons); the engine test needs the G1 assets.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.human.soma import (
    SOMA_JOINT_NAMES,
    SOMA_PARENTS,
    Y_UP_TO_Z_UP,
    is_soma_npz,
    load_motion_npz,
    load_soma_npz,
    soma_forward_kinematics,
)
from extreme_motion_retargeting.tasks.locomotion.config import (
    LocomotionConfig,
    apply_joint_map,
    load_locomotion_config,
)

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")
SMPLX_TO_SOMA = {"pelvis": "Hips", "spine1": "Spine1", "spine2": "Spine2", "spine3": "Chest", "neck": "Neck1",
                 "head": "Head"}
for _side, _S in (("left", "Left"), ("right", "Right")):
    SMPLX_TO_SOMA.update({f"{_side}_hip": f"{_S}Leg", f"{_side}_knee": f"{_S}Shin", f"{_side}_ankle": f"{_S}Foot",
                          f"{_side}_foot": f"{_S}ToeBase", f"{_side}_collar": f"{_S}Shoulder",
                          f"{_side}_shoulder": f"{_S}Arm", f"{_side}_elbow": f"{_S}ForeArm",
                          f"{_side}_wrist": f"{_S}Hand"})


def _rest_skeleton() -> np.ndarray:
    """A T-pose (Y-up, Hips at the origin) for the 77 SOMA joints: each joint 10 cm from its parent
    along +y (spine and head), +-x (arms and fingers) or -y (legs)."""
    rest = np.zeros((77, 3))
    for k, name in enumerate(SOMA_JOINT_NAMES):
        p = SOMA_PARENTS[k]
        if p < 0:
            continue
        if name.startswith(("Left", "Right")) and ("Leg" in name or "Shin" in name or "Foot" in name or "Toe" in name):
            step = np.array([0.0, -0.1, 0.0])
        elif name.startswith("Left"):
            step = np.array([0.1, 0.0, 0.0])
        elif name.startswith("Right"):
            step = np.array([-0.1, 0.0, 0.0])
        else:
            step = np.array([0.0, 0.1, 0.0])
        rest[k] = rest[p] + step
    return rest


def _write_soma(path, poses, transl, rest, **extra):
    np.savez(path, poses=poses.astype(np.float32), transl=transl.astype(np.float32),
             joint_names=np.array(SOMA_JOINT_NAMES), identity_model_type=np.array("soma"),
             identity_coeffs=np.zeros((1, 128), np.float32), keep_root=np.bool_(False),
             absolute_pose=np.bool_(False), rotation_repr=np.array("rotvec"), unit=np.array("meters"),
             rest_joints=rest.astype(np.float32), rest_ground_y=np.float64(rest[:, 1].min() - 0.05),
             joint_parents=np.array(SOMA_PARENTS), fps=np.float64(30.0), up=np.array("y"), **extra)


def test_soma_forward_kinematics_and_reader(tmp_path):
    rest = _rest_skeleton()
    t = 3
    poses = np.zeros((t, 77, 3))
    transl = np.zeros((t, 3))
    transl[:, 1] = 1.0
    transl[1, 0] = 0.5
    arm = SOMA_JOINT_NAMES.index("LeftArm")
    poses[2, arm] = [0.0, 0.0, -np.pi / 2]  # left arm down (about canonical z, forward)
    pos, rot = soma_forward_kinematics(poses, transl, rest, np.array(SOMA_PARENTS))
    np.testing.assert_allclose(pos[0], rest + transl[0], atol=1e-12)  # zero pose: the rest pose, translated
    np.testing.assert_allclose(rot[0], np.broadcast_to(np.eye(3), (77, 3, 3)), atol=1e-12)
    np.testing.assert_allclose(pos[1] - pos[0], np.broadcast_to([0.5, 0, 0], (77, 3)), atol=1e-12)
    hand, fore = SOMA_JOINT_NAMES.index("LeftHand"), SOMA_JOINT_NAMES.index("LeftForeArm")
    np.testing.assert_allclose(pos[2, hand] - pos[2, arm], [0.0, -0.2, 0.0], atol=1e-7)  # now hangs down
    np.testing.assert_allclose(rot[2, fore], Rotation.from_rotvec([0, 0, -np.pi / 2]).as_matrix(), atol=1e-7)

    f = tmp_path / "clip.npz"
    _write_soma(f, poses, transl, rest, source_file=np.array("data/x/clip.bvh"))
    assert is_soma_npz(f)
    m = load_soma_npz(f)
    assert m.human_model == "soma" and m.num_frames == t and m.joint_names == SOMA_JOINT_NAMES
    np.testing.assert_allclose(m.positions, pos @ Y_UP_TO_Z_UP.T, atol=1e-6)  # Y-up file -> z-up world
    assert m.positions[0, 0, 2] == pytest.approx(1.0)  # the Hips at y = 1 m stand at z = 1 m
    np.testing.assert_allclose(m.rotations[2, fore], Y_UP_TO_Z_UP @ rot[2, fore], atol=1e-6)
    assert m.rest_height("LeftFoot") == pytest.approx(rest[SOMA_JOINT_NAMES.index("LeftFoot"), 1]
                                                      - (rest[:, 1].min() - 0.05))
    assert m.meta["format"] == "soma_npz" and m.meta["converted_from"] == "data/x/clip.bvh"
    assert load_motion_npz(f).human_model == "soma"

    bad = tmp_path / "abs.npz"
    _write_soma(bad, poses, transl, rest)
    d = dict(np.load(bad))
    d["absolute_pose"] = np.bool_(True)
    np.savez(bad, **d)
    with pytest.raises(ValueError, match="absolute"):
        load_soma_npz(bad)


@pytest.mark.parametrize("robot", ["unitree_g1", "unitree_h2"])
def test_soma_configs_rename_the_smplx_configs(robot):
    soma = load_locomotion_config("soma", robot)
    smplx = load_locomotion_config("smplx", robot)
    assert soma.human_model == "soma" and soma.path == f"locomotion/soma_to_{robot}.json"
    assert len(soma.frames) == len(smplx.frames)
    for a, b in zip(soma.frames, smplx.frames, strict=True):
        assert a.robot == b.robot and a.human == SMPLX_TO_SOMA[b.human]
        assert a.rot_joint == SMPLX_TO_SOMA[b.rot_joint]
        assert (a.pos_weight, a.rot_weight, a.position, a.rot_offset_wxyz) == (
            b.pos_weight, b.rot_weight, b.position, b.rot_offset_wxyz)
    assert soma.scaling.hip_center == ("LeftLeg", "RightLeg") and soma.floor.human_ankles == ("LeftFoot", "RightFoot")
    assert soma.contact_lock.ankles == ("LeftFoot", "RightFoot")
    assert soma.contact_lock.toes == ("LeftToeBase", "RightToeBase")
    assert soma.contact_lock.no_slip_weight == smplx.contact_lock.no_slip_weight
    assert soma.joint_velocity_overrides == smplx.joint_velocity_overrides
    names = set()
    for chain in soma.scaling.leg.human + soma.scaling.upper.human:
        for p in chain:
            names |= set(p) if isinstance(p, tuple) else {p}
    assert names <= set(SOMA_JOINT_NAMES)


def test_joint_map_renames_defaulted_fields():
    data = {"frames": [{"human": "a", "human_rot": "b"}], "scaling": {"leg": {"human": [["a", ["b", "c"]]]}}}
    out = apply_joint_map(data, {"a": "A", "b": "B", "left_ankle": "LA", "left_foot": "LF"})
    assert out["frames"][0] == {"human": "A", "human_rot": "B"}
    assert out["scaling"]["leg"]["human"] == [["A", ["B", "c"]]]
    assert out["floor"]["human_ankles"][0] == "LA" and out["contact_lock"]["toes"][0] == "LF"
    assert data["frames"][0]["human"] == "a"  # the input is not modified


@pytest.fixture(scope="module")
def g1():
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid("unitree_g1")


def _rename(motion: HumanMotion) -> HumanMotion:
    return HumanMotion("soma", motion.fps, [SMPLX_TO_SOMA.get(n, n) for n in motion.joint_names], motion.parents,
                       motion.positions, motion.rotations, motion.rest_positions, motion.rest_up,
                       motion.rest_ground, motion.floor_z, dict(motion.meta))


@needs_g1
def test_engine_gives_the_same_solve_for_soma_named_joints(g1):
    """The SMPL-X synthetic subject with its joints renamed to SOMA's: the SOMA config must give
    exactly the SMPL-X config's solve (same canonical frame, same offsets and settings) once the
    SMPL-X rest calibration, which the SOMA config turns off, is off too. The synthetic subject's
    rest arms are canonical, so with the calibration on the solve differs by rounding only."""
    import dataclasses

    from test_locomotion import synthetic_motion

    from extreme_motion_retargeting.tasks.locomotion.config import RestCalibrationSpec
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    m = synthetic_motion(30)
    smplx = load_locomotion_config("smplx", "unitree_g1")
    soma = load_locomotion_config("soma", "unitree_g1")
    assert smplx.rest_calibration.enabled and not soma.rest_calibration.enabled
    uncal = dataclasses.replace(smplx, rest_calibration=RestCalibrationSpec())
    a = LocomotionRetargeter(g1, uncal, self_collision=False).retarget(m, bucket=32)
    b = LocomotionRetargeter(g1, soma, self_collision=False).retarget(_rename(m), bucket=32)
    np.testing.assert_array_equal(a.q, b.q)
    cal = LocomotionRetargeter(g1, smplx, self_collision=False).retarget(m, bucket=32)
    np.testing.assert_allclose(cal.q, b.q, atol=1e-10)
    assert b.meta["config"] == "locomotion/soma_to_unitree_g1.json"
    assert json.dumps(a.meta["clip_params"]) == json.dumps(b.meta["clip_params"])


def test_registered_config_files_are_plain_json():
    for robot in ("unitree_g1", "unitree_h2"):
        data = json.loads((paths.CONFIG_DIR / f"locomotion/soma_to_{robot}.json").read_text(encoding="utf-8"))
        assert data["base"] == f"locomotion/smplx_to_{robot}.json" and data["human_model"] == "soma"
        LocomotionConfig.from_dict({**json.loads((paths.CONFIG_DIR / data["base"]).read_text(encoding="utf-8"))})
