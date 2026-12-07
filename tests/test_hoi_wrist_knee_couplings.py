"""Robot-geometry details of the HOI methods that differ between robots: wrists whose joints turn in another
order or about negated axes (RP1: roll, yaw -z, pitch -y / +y), knees that flex toward negative angles (RP1's
left knee), hands with coupled joints (RP Hand's quadratic PIP / IP followers) and a left hand of their own,
and the self-collision pairs left out between a hand and its own palm or forearm."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import ASSETS_DIR

G1, H2, RP1 = "unitree_g1_sharpa_wave", "unitree_h2_sharpa_wave", "roboparty_rp1_rp_hand"
HAVE_G1 = (ASSETS_DIR / "robots" / "unitree_g1" / "g1_29dof_rev_1_0.urdf").is_file()
HAVE_H2 = (ASSETS_DIR / "robots" / "unitree_h2" / "H2.urdf").is_file()
HAVE_RP1 = (ASSETS_DIR / "robots" / "roboparty_rp1" / "urdf" / "rp1.urdf").is_file() and (
    ASSETS_DIR / "robots" / "rp_hand_emr").is_dir()
NEEDS_RP1 = pytest.mark.skipif(not HAVE_RP1, reason="fetch the RP1 and RP Hand assets (scripts/setup/fetch_assets.py)")
NEEDS_G1_H2 = pytest.mark.skipif(not (HAVE_G1 and HAVE_H2), reason="fetch the G1 and H2 assets")
GRAB_PARTS = os.environ.get("EMR_GRAB_PARTS_DIR")


def _chain_forearm(cfg, side, q):
    """The forearm (the elbow link's x axis) in the mount parent's frame at wrist angles ``q [3]``, from the URDF."""
    root = ET.parse(cfg.body_config().urdf_path).getroot()
    joints = {j.get("name"): j for j in root.iter("joint")}
    R = np.eye(3)
    for name, qi in zip(cfg.wrist_chain(side).joints, q, strict=True):
        R = R @ Rotation.from_rotvec(np.asarray(joints[name].find("axis").get("xyz").split(), float) * qi).as_matrix()
    return R.T @ np.array([1.0, 0.0, 0.0])


@pytest.mark.parametrize("robot", [pytest.param(G1, marks=NEEDS_G1_H2), pytest.param(H2, marks=NEEDS_G1_H2),
                                   pytest.param(RP1, marks=NEEDS_RP1)])
def test_wrist_chain_frame_reads_the_second_and_third_joint(robot):
    """``frame a = (cos q3 cos q2, -sin q3 cos q2, sin q2)`` for any wrist angles, both sides; G1 / H2 are the
    identity (their limits as before), RP1 turns roll, yaw, pitch."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    cfg = HOIRobotConfig.load(robot)
    rng = np.random.default_rng(0)
    for side in ("right", "left"):
        ch = cfg.wrist_chain(side)
        assert ch.canonical == (robot != RP1)
        if robot == RP1:
            assert ch.joints == tuple(f"{side}_wrist_{j}_joint" for j in ("roll", "yaw", "pitch"))
        else:
            assert ch.joints == tuple(f"{side}_wrist_{j}_joint" for j in ("roll", "pitch", "yaw"))
        np.testing.assert_array_equal(cfg.wrist_limits(side), ch.limits)
        for q in rng.uniform(-1.2, 1.2, (50, 3)):
            want = [np.cos(q[2]) * np.cos(q[1]), -np.sin(q[2]) * np.cos(q[1]), np.sin(q[1])]
            np.testing.assert_allclose(ch.frame @ _chain_forearm(cfg, side, q), want, atol=1e-12)


@NEEDS_RP1
def test_rp1_wrist_angles_and_rows_follow_its_chain():
    """``wrist_angles`` with the chain's frame recovers RP1's yaw / pitch joint angles, and the wrist-range planes
    in that frame hold exactly the joints' box."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
    from extreme_motion_retargeting.tasks.hoi.hand_stage import wrist_angles, wrist_row_planes

    cfg = HOIRobotConfig.load(RP1)
    rng = np.random.default_rng(1)
    for side in ("right", "left"):
        ch = cfg.wrist_chain(side)
        qs = rng.uniform(-1.4, 1.4, (200, 3))
        f = np.stack([_chain_forearm(cfg, side, q) for q in qs])  # the forearm in the mount parent's frame
        Q = cfg.mount_transform(side)[:3, :3]
        pitch, yaw = wrist_angles(np.broadcast_to(Q, (len(qs), 3, 3)), f, Q, ch.frame)  # palm = mount: f as read
        np.testing.assert_allclose(pitch, qs[:, 1], atol=1e-9)
        np.testing.assert_allclose(yaw, qs[:, 2], atol=1e-9)
        n, b, on = wrist_row_planes(ch.limits)
        a = f @ ch.frame.T
        lim = ch.limits
        inside = ((qs[:, 1] >= lim[1, 0]) & (qs[:, 1] <= lim[1, 1]) & (qs[:, 2] >= lim[2, 0]) & (qs[:, 2] <= lim[2, 1]))
        held = np.all(a @ n[on].T <= b[on] + 1e-12, axis=1)
        assert np.array_equal(held, inside)


@NEEDS_RP1
def test_forearm_links_reach_the_elbow():
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    cfg = HOIRobotConfig.load(RP1)
    assert cfg.forearm_links("left") == ("left_wrist_pitch_link", "left_wrist_yaw_link", "left_wrist_roll_link",
                                         "left_elbow_link")


def _knee_body(flex_deg: float, T: int = 4) -> SimpleNamespace:
    names = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
    P = np.zeros((T, len(names), 3))
    f = np.radians(flex_deg)
    for sd, x in (("left", 0.1), ("right", -0.1)):
        hip = np.array([x, 0.0, 0.9])
        knee = hip - [0.0, 0.0, 0.4]
        P[:, names.index(f"{sd}_hip")] = hip
        P[:, names.index(f"{sd}_knee")] = knee
        P[:, names.index(f"{sd}_ankle")] = knee + 0.4 * np.array([0.0, -np.sin(f), -np.cos(f)])
    idx = {n: i for i, n in enumerate(names)}
    return SimpleNamespace(positions=P, rotations=np.tile(np.eye(3), (T, len(names), 1, 1)), num_frames=T,
                           index=lambda n: idx[n])


def test_knee_target_follows_the_joint_sign():
    """A knee whose range lies below zero (RP1's left knee, axis -y: [-2.83, 0.06]) gets the negated flexion; a
    G1 / H2 / RP1-right knee keeps the flexion and its clip."""
    from extreme_motion_retargeting.tasks.hoi.leg_rows import human_knee_flexion

    body = _knee_body(40.0)
    q_min, q_max = np.array([-2.83, -0.06]), np.array([0.06, 2.83])  # RP1: left, right
    out = human_knee_flexion(body, 0.0, q_min, q_max)
    np.testing.assert_allclose(out[:, 0], -np.radians(40.0), atol=1e-9)
    np.testing.assert_allclose(out[:, 1], np.radians(40.0), atol=1e-9)
    np.testing.assert_allclose(human_knee_flexion(_knee_body(0.0), 0.0, q_min, q_max), 0.0, atol=1e-7)
    deep = human_knee_flexion(_knee_body(170.0), 0.0, q_min, q_max)  # beyond the range: clipped at the far limit
    np.testing.assert_allclose(deep, [[-2.83, 2.83]] * 4)
    g1 = human_knee_flexion(body, 0.0, np.array([-0.087, -0.087]), np.array([2.88, 2.88]))
    np.testing.assert_allclose(g1, np.radians(40.0), atol=1e-9)
    tight = human_knee_flexion(_knee_body(0.0), 0.0, np.array([0.05, 0.05]), np.array([2.88, 2.88]))
    np.testing.assert_allclose(tight, 0.07)  # a G1 / H2 knee keeps q_min + margin as before


def test_merge_q_fills_the_coupled_followers():
    from extreme_motion_retargeting.robots.hoi_robot import follower_value
    from extreme_motion_retargeting.tasks.hoi.two_stage import merge_q

    T = 3
    body_names = ["hip"]
    hand_names = ["a", "b"]
    followers = (("c", 1, (0.1, 0.5, 0.25)),)  # c = 0.1 + 0.5 b + 0.25 b^2

    def name(n, side):
        return ("rh_" if side == "right" else "lh_") + n

    joint_names = ["hip", "rh_a", "rh_b", "rh_c", "lh_a", "lh_b", "lh_c"]
    fingers = np.random.default_rng(2).uniform(0.0, 1.0, (T, 2, 2))
    q = merge_q(np.zeros((T, 8)), body_names, fingers, hand_names, joint_names, name, followers)
    for k, side in enumerate(("right", "left")):
        np.testing.assert_allclose(q[:, 7 + joint_names.index(name("c", side))], follower_value((0.1, 0.5, 0.25),
                                                                                               fingers[:, k, 1]))
    with pytest.raises(ValueError):
        merge_q(np.zeros((T, 8)), body_names, fingers, hand_names, joint_names, name)  # followers left out


@NEEDS_RP1
@pytest.mark.skipif(not (GRAB_PARTS and Path(GRAB_PARTS).is_dir()), reason="needs $EMR_GRAB_PARTS_DIR")
def test_rp1_hand_spheres_are_the_robots():
    """Every sphere of the hand stage's RP1 hands (both sides: the vendor's own left hand, the ``rh_`` / ``lh_``
    link names, the coupled joints) is one of the whole robot's at the same joint angles, and every finger-link
    sphere of the robot is among them."""
    import torch

    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, follower_value, hand_followers, hand_links
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.hoi.hand_stage import HandStage

    stage = HandStage(RP1, {"object_parts": GRAB_PARTS})
    cfg = HOIRobotConfig.load(RP1)
    hand = RobotHand.from_config(cfg.hand, dtype=torch.float64)
    fol = hand_followers(hand)
    assert fol
    full = load_humanoid(RP1)
    names, nqf = list(full.joint_names), full.robot.nq_floating
    lo, hi = hand.q_lower.numpy(), hand.q_upper.numpy()
    fingers = lo + (hi - lo) * np.random.default_rng(3).uniform(0.1, 0.9, (2, 2, len(lo)))
    ours = stage.hand_spheres(fingers)
    counts = stage.sphere_counts()
    owner = np.asarray(full.sphere_links())
    K = int(np.asarray(full.robot.padded_collision_positions).shape[1])
    flat = np.asarray(full.robot.collision_slice_indices)
    local = np.asarray(full.robot.padded_collision_positions, dtype=np.float64)[flat // K, flat % K]
    for t in range(len(fingers)):
        q = np.asarray(full.robot.default_configuration, dtype=np.float64).copy()
        for k, s in enumerate(("right", "left")):
            for j, n in enumerate(hand.joint_names):
                q[names.index(cfg.hand_name(n, s)) + nqf] = fingers[t, k, j]
            for n, j, coef in fol:
                q[names.index(cfg.hand_name(n, s)) + nqf] = follower_value(coef, fingers[t, k, j])
        tfs = np.asarray(full.robot.joint_to_world_transforms(q))
        for k, s in enumerate(("right", "left")):
            links = [full.link_joint_index(lk) for lk in hand_links(cfg, s) if lk in full.config.link_names]
            W = tfs[full.link_joint_index(cfg.mount_parent(s))]
            fingers_only = np.flatnonzero(np.isin(owner, links))
            assert len(fingers_only) > 100  # 110 / 116 finger-link spheres
            fr = owner[fingers_only]
            p = np.einsum("nij,nj->ni", tfs[fr, :3, :3], local[fingers_only]) + tfs[fr, :3, 3]
            want = (p - W[:3, 3]) @ W[:3, :3]
            mine = ours[t, k, :counts[s], :3]
            assert np.linalg.norm(want[:, None] - mine[None], axis=-1).min(1).max() < 1e-9


@pytest.mark.parametrize("robot", [pytest.param(G1, marks=NEEDS_G1_H2), pytest.param(RP1, marks=NEEDS_RP1)])
def test_no_pairs_between_a_hand_and_its_own_palm_or_forearm(robot):
    import json

    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_links
    from extreme_motion_retargeting.robots.humanoid import resolve_humanoid_config

    cfg = HOIRobotConfig.load(robot)
    raw = json.loads(resolve_humanoid_config(robot).read_text(encoding="utf-8"))
    pairs = {tuple(sorted(p)) for p in raw["collision_spheres"]["fitted"]["self_collision"]["pairs"]}
    for side in ("right", "left"):
        hand = set(hand_links(cfg, side))
        for arm in cfg.forearm_links(side):
            assert not any((a == arm and b in hand) or (b == arm and a in hand) for a, b in pairs), (side, arm)
