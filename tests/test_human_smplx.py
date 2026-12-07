"""SMPL-X body motions: forward kinematics against the full smplx forward pass, the AMASS-like npz
and GRAB loaders, z up, rest-pose bone lengths, and HumanMotion helpers.

Tests that need the SMPL-X model files (``<body models>/smplx/SMPLX_*.npz``, licensed) or the
datasets skip when they are missing; point ``EMR_DATA_DIR`` / ``EMR_BODY_MODELS_DIR`` /
``EMR_GRAB_DIR`` at them.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.body import HumanMotion
from extreme_motion_retargeting.human.smplx import (
    SMPLX_JOINT_NAMES,
    SMPLX_TO_WORLD,
    SMPLXParams,
    create_body_model,
    load_smplx_npz,
    read_smplx_npz,
    smplx_forward_kinematics,
    smplx_motion,
)

torch = pytest.importorskip("torch")


def _has_model(gender: str) -> bool:
    return (paths.default_body_models_dir() / "smplx" / f"SMPLX_{gender.upper()}.npz").is_file()


needs_neutral = pytest.mark.skipif(not _has_model("neutral"), reason="SMPL-X neutral model not found "
                                   "(set EMR_BODY_MODELS_DIR or EMR_DATA_DIR)")
LAFAN1_SMPLX = paths.resolve_data_path("lafan1_smplx/walk1_subject1.npz")


def test_joint_names_match_smplx_package():
    from smplx.joint_names import JOINT_NAMES

    assert SMPLX_JOINT_NAMES == tuple(JOINT_NAMES[:55])


def _random_params(rng: np.random.Generator, t: int = 6, flat: bool = False, expression: bool = False,
                   v_template: np.ndarray | None = None) -> SMPLXParams:
    poses = rng.normal(scale=0.3, size=(t, 55, 3))
    poses[:, 0] = Rotation.from_matrix(SMPLX_TO_WORLD).as_rotvec()
    return SMPLXParams(poses=poses, trans=rng.normal(scale=0.5, size=(t, 3)),
                       betas=np.zeros(0) if v_template is not None else rng.normal(size=16), gender="neutral",
                       fps=30.0, flat_hand_mean=flat, v_template=v_template,
                       expression=rng.normal(size=(t, 10)) if expression else None)


def _full_forward(p: SMPLXParams) -> np.ndarray:
    model = create_body_model(p.gender, max(len(p.betas), 1), p.flat_hand_mean, p.v_template)
    t = len(p.poses)
    pose = torch.as_tensor(p.poses, dtype=torch.float64)
    betas = np.zeros((t, max(len(p.betas), 1)))
    betas[:, : len(p.betas)] = p.betas
    expr = p.expression if p.expression is not None else np.zeros((t, 10))
    with torch.no_grad():
        out = model(betas=torch.as_tensor(betas), global_orient=pose[:, 0], body_pose=pose[:, 1:22].reshape(t, -1),
                    jaw_pose=pose[:, 22], leye_pose=pose[:, 23], reye_pose=pose[:, 24],
                    left_hand_pose=pose[:, 25:40].reshape(t, -1), right_hand_pose=pose[:, 40:55].reshape(t, -1),
                    transl=torch.as_tensor(p.trans), expression=torch.as_tensor(expr))
    return out.joints[:, :55].numpy()


@needs_neutral
@pytest.mark.parametrize("flat, expression, template", [(False, False, False), (True, True, False),
                                                        (False, True, True)])
def test_fk_matches_full_smplx_forward(flat, expression, template):
    rng = np.random.default_rng(1)
    vt = None
    if template:
        vt = create_body_model("neutral", 10).v_template.numpy() * 1.05  # a "subject" template
    p = _random_params(rng, flat=flat, expression=expression, v_template=vt)
    fk = smplx_forward_kinematics(p)
    np.testing.assert_allclose(fk["positions"], _full_forward(p), atol=1e-12)
    rot = fk["rotations"]
    np.testing.assert_allclose(rot @ np.swapaxes(rot, -1, -2), np.broadcast_to(np.eye(3), rot.shape), atol=1e-12)
    # Global rotations follow the kinematic chain of the axis-angle pose (hand mean included).
    model = create_body_model("neutral", max(len(p.betas), 1), flat, vt)
    local = Rotation.from_rotvec((p.poses + model.pose_mean.numpy().reshape(55, 3)).reshape(-1, 3)).as_matrix()
    local = local.reshape(len(p.poses), 55, 3, 3)
    parents = fk["parents"]
    for j in (0, 7, 20, 40, 54):
        expect = local[:, j] if parents[j] < 0 else rot[:, parents[j]] @ local[:, j]
        np.testing.assert_allclose(rot[:, j], expect, atol=1e-12)


@needs_neutral
def test_amass_npz_z_up_bone_lengths_and_ground(tmp_path):
    rng = np.random.default_rng(2)
    t = 5
    poses = np.zeros((t, 55, 3))
    poses[:, 0] = Rotation.from_matrix(SMPLX_TO_WORLD).as_rotvec()  # canonical y up -> world z up
    betas = rng.normal(scale=0.5, size=16)
    trans = np.zeros((t, 3))
    trans[:, 0] = np.linspace(0, 0.4, t)
    path = tmp_path / "clip.npz"
    np.savez(path, poses=poses.astype(np.float32), trans=trans, betas=betas, gender="neutral", mocap_frame_rate=30,
             ground_offset_z=0.04)
    m = load_smplx_npz(path, data_root=tmp_path)
    assert isinstance(m, HumanMotion) and m.positions.shape == (t, 55, 3) and m.rotations.shape == (t, 55, 3, 3)
    assert m.fps == 30.0 and m.joint_names == SMPLX_JOINT_NAMES and m.floor_z == 0.0
    assert m.meta["source"] == "clip.npz" and m.meta["ground_offset_z"] == pytest.approx(0.04)
    head, pelvis, la, lw = (m.positions[:, m.index(n)] for n in ("head", "pelvis", "left_ankle", "left_wrist"))
    assert np.all(head[:, 2] - pelvis[:, 2] > 0.4)  # z up
    assert np.all(lw[:, 1] - pelvis[:, 1] > 0.5)  # T-pose: the left arm points to +y (subject faces +x)
    np.testing.assert_allclose(pelvis[:, 0] - pelvis[0, 0], trans[:, 0], atol=1e-12)
    # Rest pose: bone lengths of an adult, ankle above the sole.
    leg, arm = (sum(np.linalg.norm(m.rest_point(b) - m.rest_point(a)) for a, b in zip(c, c[1:], strict=False))
                for c in (("left_hip", "left_knee", "left_ankle"), ("left_shoulder", "left_elbow", "left_wrist")))
    assert 0.7 < leg < 1.0 and 0.4 < arm < 0.65
    assert 0.05 < m.rest_height("left_ankle") < 0.12
    assert m.rest_height("head") > 1.3
    # In the T-pose the rest-pose ground is the world ground (rest pose = posed body).
    np.testing.assert_allclose(la[0, 2] - (pelvis[0, 2] - m.rest_height("pelvis")), m.rest_height("left_ankle"),
                               atol=1e-9)
    stored = read_smplx_npz(path, data_root=tmp_path)  # trans as stored, floor at z = 0
    np.testing.assert_allclose(stored.trans[:, 2], trans[:, 2])
    assert stored.floor_z == 0.0 and stored.meta["ground"] == "data"


def test_human_motion_helpers():
    t, names = 8, ("root", "a", "b")
    rot = np.tile(np.eye(3), (t, 3, 1, 1))
    rot[:, 2] = Rotation.from_rotvec(np.outer(np.linspace(0, 1, t), [0, 0, 1])).as_matrix()
    pos = np.random.default_rng(0).normal(size=(t, 3, 3))
    m = HumanMotion("test", 120.0, names, [-1, 0, 1], pos, rot, np.array([[0, 1.0, 0], [0, 0.5, 0], [0, 0.1, 0]]))
    assert m.index("b") == 2 and m.rest_height("b") == pytest.approx(0.1)
    sub = m.resample(30.0)
    assert sub.num_frames == 2 and sub.fps == 30.0 and sub.meta["frames"] == [0, 8, 4]
    with pytest.raises(ValueError):
        m.resample(50.0)
    poses = m.poses(["a", "b"], [None, "b"])
    assert poses.shape == (t, 2, 7)
    np.testing.assert_allclose(poses[:, 1, :3], pos[:, 2])
    back = Rotation.from_quat(poses[:, 1, 3:], scalar_first=True).as_matrix()
    np.testing.assert_allclose(back, rot[:, 2], atol=1e-12)
    with pytest.raises(KeyError):
        m.index("missing")


@pytest.mark.skipif(not (LAFAN1_SMPLX.is_file() and _has_model("neutral")), reason="data/lafan1_smplx not found")
def test_real_lafan1_smplx_clip():
    m = load_smplx_npz(LAFAN1_SMPLX).slice(0, 300)
    assert m.positions.shape == (300, 55, 3) and m.fps == 30.0
    assert m.meta["source"].endswith("lafan1_smplx/walk1_subject1.npz") and m.meta["converter"] == "lafan_to_smplx"
    assert m.meta["num_betas"] == 16 and m.meta["ground_offset_z"] > 0.03
    ankles = m.positions[:, m.indices(["left_ankle", "right_ankle"]), 2].min(axis=1)
    assert 0.03 < np.median(ankles) < 0.12  # feet near the floor at z = 0
    assert np.all(m.positions[:, m.index("head"), 2] > 1.3)


GRAB_SEQ = paths.default_grab_dir() / "s1" / "apple_lift.npz"


@pytest.mark.skipif(not (GRAB_SEQ.is_file() and _has_model("male")), reason="GRAB s1 / SMPL-X male not found")
def test_grab_body_fullpose_equals_official_pca_path():
    from extreme_motion_retargeting.datasets.grab import load_grab_npz, read_grab_body

    p = read_grab_body("s1/apple_lift", target_fps=30.0)
    assert p.gender == "male" and p.fps == 30.0 and p.v_template.shape == (10475, 3) and p.flat_hand_mean
    m = smplx_motion(p)
    assert m.meta["source"] == "s1/apple_lift.npz" and m.meta["vtemp"].startswith("tools/")
    # Official GRAB body model: 24 PCA hand components, flat_hand_mean False.
    import smplx

    raw = load_grab_npz(GRAB_SEQ, ["body", "n_comps"])
    params = raw["body"]["params"]
    idx = np.arange(0, len(params["transl"]), 4)[:40:8]
    n = len(idx)
    model = smplx.create(str(paths.default_body_models_dir()), model_type="smplx", gender="male",
                         num_pca_comps=int(raw["n_comps"]), flat_hand_mean=False,
                         v_template=torch.as_tensor(p.v_template), batch_size=n, dtype=torch.float64)
    kw = {k: torch.as_tensor(np.asarray(params[k])[idx], dtype=torch.float64)
          for k in ("transl", "global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
                    "left_hand_pose", "right_hand_pose", "expression")}
    with torch.no_grad():
        ref = model(**kw).joints[:, :55].numpy()
    np.testing.assert_allclose(m.positions[idx // 4], ref, atol=2e-6)  # float32 source params
    feet = m.positions[:, m.indices(["left_ankle", "right_ankle"]), 2]
    assert 0.05 < np.median(feet) < 0.11  # z up, floor at z = 0
    assert 0.05 < m.rest_height("left_ankle") < 0.12
