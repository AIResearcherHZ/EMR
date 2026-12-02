"""Leg posture rows of the hand_first smoothing (``tasks/hoi/leg_rows.py``): the rows off when disabled, the hip-centre
target matches the per-frame root target, the sagittal knee flexion, the G1 knee zero, the rows'
algebra and the hip-centre Jacobian."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import DATA_DIR

GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "mug_pass_1.npz"


@pytest.fixture(scope="module")
def stage():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.body_stage import BodyStage

    return BodyStage("unitree_g1_sharpa_wave", dict(DEFAULTS))


def _leg_body(flex_deg: float, valgus_deg: float = 0.0, T: int = 5) -> SimpleNamespace:
    """A synthetic standing body (z up, lateral axis +x, facing -y): hips at 0.9 m, thigh straight down, shank bent back by ``flex_deg`` in the sagittal (y-z) plane and out by
    ``valgus_deg`` in the frontal (x-z) plane; hip joint frames with their x axis lateral."""
    names = ("pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
    P = np.zeros((T, len(names), 3))
    th = 0.4
    for k, sd in enumerate(("left", "right")):
        x = 0.1 if sd == "left" else -0.1
        hip = np.array([x, 0.0, 0.9])
        knee = hip - [0.0, 0.0, th]
        f, v = np.radians(flex_deg), np.radians(valgus_deg)
        shank = np.array([np.sin(v), -np.sin(f) * np.cos(v), -np.cos(f) * np.cos(v)]) * th
        P[:, names.index(f"{sd}_hip")] = hip
        P[:, names.index(f"{sd}_knee")] = knee
        P[:, names.index(f"{sd}_ankle")] = knee + shank
    P[:, 0] = [0.0, 0.02, 0.95]
    R = np.tile(np.eye(3), (T, len(names), 1, 1))
    idx = {n: i for i, n in enumerate(names)}
    return SimpleNamespace(positions=P, rotations=R, num_frames=T, index=lambda n: idx[n], joint_names=names)


OFF = {"smooth_pelvis_point": "pelvis_joint", "smooth_w_knee_deg": 0.0}  # both leg row groups off


def test_off_settings_add_nothing():
    """With both row groups off: no extra smoothing inputs, no rows."""
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.leg_rows import smooth_frames

    body = _leg_body(20.0)
    names = ["left_knee_joint", "right_knee_joint"]
    assert smooth_frames({**DEFAULTS, **OFF}, body, 0.8, names, np.zeros(2), np.ones(2)) == {}
    out = smooth_frames(dict(DEFAULTS), body, 0.8, names, np.full(2, -0.1), np.full(2, 3.0))
    assert set(out) == {"hip_xy", "knee_flex"}  # the defaults
    with pytest.raises(ValueError, match="smooth_pelvis_point"):
        smooth_frames({**DEFAULTS, "smooth_pelvis_point": "nope"}, body, 0.8, [], [], [])


def test_rows_off_with_off_settings(stage):
    from extreme_motion_retargeting.tasks.hoi.leg_rows import SmoothLegRows

    T = 4
    frames = {"hip_xy": np.zeros((T, 2)), "knee_flex": np.zeros((T, 2))}
    cfg = stage.cfg
    try:
        stage.cfg = {**cfg, **OFF}
        assert SmoothLegRows.build(stage, T, frames) is None
        stage.cfg = {**cfg, **OFF, "smooth_w_knee_deg": 2.0}
        rows = SmoothLegRows.build(stage, T, frames)
        assert rows is not None and not rows.hip_centre and rows.w_knee == 2.0
    finally:
        stage.cfg = cfg


def test_flexion_straight_and_30_deg():
    from extreme_motion_retargeting.tasks.hoi.leg_rows import human_knee_flexion

    np.testing.assert_allclose(human_knee_flexion(_leg_body(0.0), sigma_frames=0), 0.0, atol=1e-7)
    np.testing.assert_allclose(np.degrees(human_knee_flexion(_leg_body(30.0), sigma_frames=2)), 30.0, atol=1e-6)
    # a frontal (valgus) bend is not sagittal flexion; the unsigned angle would count it
    np.testing.assert_allclose(np.degrees(human_knee_flexion(_leg_body(30.0, valgus_deg=12.0), sigma_frames=0)),
                               30.0, atol=0.5)
    np.testing.assert_allclose(human_knee_flexion(_leg_body(0.0, valgus_deg=12.0), sigma_frames=0), 0.0, atol=1e-7)
    # clipped to the knee limits (lower bound + 0.02 rad)
    out = human_knee_flexion(_leg_body(0.0), sigma_frames=0, q_min=np.array([-0.087, -0.087]), q_max=np.array([2.88, 2.88]))
    np.testing.assert_allclose(out, 0.0, atol=1e-7)
    out = human_knee_flexion(_leg_body(30.0), sigma_frames=0, q_min=np.zeros(2), q_max=np.full(2, 0.3))
    np.testing.assert_allclose(out, 0.3)


def test_flexion_uses_the_hip_lateral_axis():
    """A hip frame turned about z (the body faces another way) changes the plane, not the flexion of a
    leg bent in that plane; a degenerate hip frame falls back to the pelvis lateral axis."""
    from extreme_motion_retargeting.tasks.hoi.leg_rows import human_knee_flexion

    b = _leg_body(25.0)
    Rz = Rotation.from_rotvec([0.0, 0.0, 0.7]).as_matrix()
    b.positions = b.positions @ Rz.T
    b.rotations = np.einsum("ij,tnjk->tnik", Rz, b.rotations)
    np.testing.assert_allclose(np.degrees(human_knee_flexion(b, sigma_frames=0)), 25.0, atol=1e-6)
    b.rotations = np.zeros_like(b.rotations)
    np.testing.assert_allclose(np.degrees(human_knee_flexion(b, sigma_frames=0)), 25.0, atol=1e-6)


def test_g1_knee_zero_is_sagittally_straight(stage):
    """The G1 hip-pitch -> knee -> ankle-roll chain is collinear in the sagittal plane at knee 0, and the
    sagittal flexion equals the knee angle (so the human's flexion is the knee joint's target)."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.leg_rows import sagittal_flexion

    r, m = stage.robot, stage.model
    names = list(stage.joint_names)
    for kv in (0.0, 0.3, 0.6):
        for sd in ("left", "right"):
            q = np.zeros(r.nq)
            q[3] = 1.0
            q[r.nq_floating + names.index(f"{sd}_knee_joint")] = kv
            tfs = np.asarray(r.joint_to_world_transforms(jnp.asarray(q)))
            P = [tfs[m.link_joint_index(f"{sd}_{k}"), :3, 3][None] for k in ("hip_pitch_link", "knee_link", "ankle_roll_link")]
            lateral = tfs[m.link_joint_index("pelvis"), :3, 1][None]
            assert np.degrees(sagittal_flexion(*P, lateral))[0] == pytest.approx(np.degrees(kv), abs=0.05)


def test_rows_vanish_at_weight_zero_and_add_up():
    from extreme_motion_retargeting.tasks.hoi.leg_rows import add_hip_centre_rows, add_knee_rows

    rng = np.random.default_rng(1)
    T, n = 6, 9
    Hb, g0 = rng.standard_normal((T, n, n)), rng.standard_normal((T, n))
    H1, g1 = Hb.copy(), g0.copy()
    y, theta = rng.standard_normal((T, n)), rng.standard_normal((T, 2))
    p, J, h = rng.standard_normal((T, 2)), rng.standard_normal((T, 2, n)), rng.standard_normal((T, 2))
    add_knee_rows(H1, g1, y, np.array([3, 5]), theta, 0.0)
    add_hip_centre_rows(H1, g1, p, J, h, 0.0)
    np.testing.assert_array_equal(H1, Hb)
    np.testing.assert_array_equal(g1, g0)
    # weight 1 per degree: the knee row's gradient is w^2 (theta - y) on its column only
    add_knee_rows(H1, g1, y, np.array([3, 5]), theta, 1.0)
    w2 = np.degrees(1.0) ** 2
    np.testing.assert_allclose(H1[:, 3, 3] - Hb[:, 3, 3], w2)
    np.testing.assert_allclose(g1[:, 5] - g0[:, 5], w2 * (theta[:, 1] - y[:, 5]))
    np.testing.assert_array_equal(g1[:, [0, 1, 2, 4, 6, 7, 8]], g0[:, [0, 1, 2, 4, 6, 7, 8]])


def test_hip_centre_program_matches_fk(stage):
    """The hip-centre program returns the mean hip-pitch position and a Jacobian that predicts its
    motion under a small active velocity."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.leg_rows import HIP_LINKS, hip_centre_program

    r, m = stage.robot, stage.model
    hips = [m.link_joint_index(h) for h in HIP_LINKS]
    prog = hip_centre_program(r, hips, stage.active, 2)
    rng = np.random.default_rng(0)
    q = np.tile(np.asarray(r.default_configuration, dtype=np.float64), (2, 1))
    q[:, 7:] += 0.2 * rng.standard_normal((2, r.nq - 7))
    q[1, 3:7] = Rotation.from_rotvec([0.1, -0.2, 0.4]).as_quat(scalar_first=True)
    p, J = (np.asarray(x) for x in prog(jnp.asarray(q)))
    for t in range(2):
        tfs = np.asarray(r.joint_to_world_transforms(jnp.asarray(q[t])))
        np.testing.assert_allclose(p[t], tfs[hips, :2, 3].mean(0), atol=1e-12)
        d = 1e-6 * rng.standard_normal(len(stage.active))
        v = np.zeros(r.nv)
        v[stage.active] = d
        q2 = np.asarray(r.integrate(jnp.asarray(q[t]), jnp.asarray(v), 1.0))
        p2 = np.asarray(r.joint_to_world_transforms(jnp.asarray(q2)))[hips, :2, 3].mean(0)
        np.testing.assert_allclose(p2 - p[t], J[t] @ d, atol=1e-11)


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_hip_centre_target_is_the_root_target_minus_offset(stage):
    """``hip_xy`` = the per-frame root target minus ``R root_offset`` (horizontal), i.e. the point the
    per-frame passes put the robot hip centre on."""
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.leg_rows import hip_centre_xy

    clip = load_hoi_clip("grab:s1/mug_pass_1@132-194")
    m = HOIPipeline()
    m.body = stage
    m.robot_leg = 0.0
    from extreme_motion_retargeting.tasks.locomotion.engine import chain_length

    tfs0 = stage.model.zero_pose_transforms()
    m.robot_leg = float(np.mean([chain_length([stage.model.link_position(p, tfs0) for p in
                                               (f"{sd}_hip_pitch_link", f"{sd}_knee_link", f"{sd}_ankle_roll_link")])
                                 for sd in ("left", "right")]))
    scene, params = m.scene_map(clip)
    loco = stage.loco
    fr = loco.frames(clip.body, params)
    ref = jax.vmap(loco.preprocess)({k: jnp.asarray(v) for k, v in fr.items()})
    root = loco.config.root_frame
    pos, R = np.asarray(ref["frame_pos"])[:, root], np.asarray(ref["frame_rmat"])[:, root]
    hc = pos - R @ np.asarray(loco.root_offset)
    np.testing.assert_allclose(hip_centre_xy(clip.body, scene.scale), hc[:, :2], atol=1e-9)
