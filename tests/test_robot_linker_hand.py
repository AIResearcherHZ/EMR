"""LinkerBot Linker Hand L20 / O6 (``linker_hand_l20``, ``linker_hand_o6``): kinematics, mirror, registration,
solvers and teleoperation.

The L20 has 16 actuated joints (per finger an MCP roll, an MCP pitch and a PIP; the thumb's CMC yaw, roll,
pitch and MCP) and the O6 6 (thumb rotation and flexion, the four MCP pitches); each hand's DIPs (the O6's
PIPs and thumb IP) follow linear URDF ``<mimic>`` laws, so ``theta`` holds the actuated joints only and the
O6's fingers are two rigid links (``FUSED_SEGMENTS``). The assets are the vendor URDFs (linker-bot/linkerhand-urdf)
derived by ``scripts/setup/derive_linker_hand.py`` (fingertip, DIP / IP and wrist frames, convex collision
shells). These tests check the couplings and limits, the left hands against the vendor's left URDFs, the frax
adapter, the thumb chain and the initializer against the torch kinematics, the keypoint maps, the registry, the
streaming teleoperation (single hand, mirrored left hand, two hands) and, with GRAB, MANO and the GRAB convex
parts (``EMR_GRAB_PARTS_DIR``), one- and two-hand GRAB retargeting with its evaluation. Every test is skipped
when its assets or data are missing.
"""

from __future__ import annotations

import functools
import importlib.util
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS, SEGMENTS

LONG = ("index", "middle", "ring", "pinky")
HANDS = {
    "linker_hand_l20": {
        "model": "l20",
        "n": 16,
        "palm": ("base_link", "hand_base_link"),
        "prefix": ("", ""),
        "followers": {**{f"{f}_dip": (f"{f}_pip", 0.8917) for f in LONG}, "thumb_dip": ("thumb_mcp", 1.1619)},
        "thumb": ["thumb_cmc_yaw", "thumb_cmc_roll", "thumb_cmc_pitch", "thumb_mcp"],
        "negated": tuple(f"{f}_mcp_roll" for f in LONG),
    },
    "linker_hand_o6": {
        "model": "o6",
        "n": 6,
        "palm": ("rh_hand_base_link", "lh_hand_base_link"),
        "prefix": ("rh_", "lh_"),
        "followers": {
            **{f"rh_{f}_dip": (f"rh_{f}_mcp_pitch", 0.89) for f in LONG},
            "rh_thumb_ip": ("rh_thumb_cmc_pitch", 1.86),
        },
        "thumb": ["rh_thumb_cmc_yaw", "rh_thumb_cmc_pitch"],
        "negated": (),
    },
}
REASON = (
    "fetch and derive the Linker Hands (scripts/setup/fetch_assets.py --groups linker_hand_l20 linker_hand_o6; "
    "scripts/setup/derive_linker_hand.py)"
)


def _urdf(name: str, side: str) -> Path:
    m = HANDS[name]["model"]
    return ASSETS_DIR / "robots" / f"{name}_emr" / side / f"linkerhand_{m}_{side}_emr.urdf"


@pytest.fixture(
    params=[pytest.param(n, marks=pytest.mark.skipif(not _urdf(n, "right").is_file(), reason=REASON)) for n in HANDS],
    scope="module",
)
def name(request) -> str:
    return request.param


@functools.lru_cache(maxsize=None)
def _robot(name: str) -> RobotHand:
    return RobotHand.from_config(name, dtype=torch.float64)


def _theta(robot: RobotHand, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(robot.q_lower.numpy(), robot.q_upper.numpy(), size=(n, robot.n_joints))


# ----------------------------------------------------------------------------- config and coupling


def test_config_derives(name):
    """Actuated joints only, every mimic follower on its source by the vendor's linear law, the finger
    segments, the abduction joints and a collision-free rest pose clear of the palm."""
    robot, spec = _robot(name), HANDS[name]
    assert robot.n_joints == spec["n"] and robot.dof == 6 + spec["n"]
    for follower, (source, mult) in spec["followers"].items():
        col, law = robot.joint_coupling[follower]
        assert robot.joint_names[col] == source and law == (0.0, mult)
    fused = name == "linker_hand_o6"
    for f in LONG:
        fs = robot.config.fingers[f]
        assert fs.segments == (FUSED_SEGMENTS if fused else SEGMENTS)
        assert len(robot.abduction_joint_index[f]) == (0 if fused else 1)
    assert robot.config.fingers["thumb"].segments == SEGMENTS
    if fused:  # one rigid link from the PIP to the tip carries both the middle and the distal region
        for f in LONG:
            pad = robot.pad_links.index(robot.config.fingers[f].segment_links["distal"])
            assert sorted(robot.pad_regions[pad]) == [f"{f}_distal", f"{f}_middle"]
        assert all(link != "rh_thumb_metacarpals" for _, link in robot.palm_finger_pairs)
    else:
        assert set(robot.abduction_sign) == set(LONG)
    P0 = robot.link_poses(torch.zeros(1, robot.dof, dtype=torch.float64))
    assert float(robot.self_collision_gaps(P0).min()) > 0.004
    assert float(robot.palm_finger_gaps(P0).min()) > 0.006  # the hard test's m


def test_follower_limits_bound_the_sources(name):
    """Each mimic follower's URDF range holds its source's range under the law (no follower clipping)."""
    robot = _robot(name)
    joints = {j.name: j for j in robot.kinematics.joints}
    for follower, (source, mult) in HANDS[name]["followers"].items():
        f, s = joints[follower], joints[source]
        assert f.lower <= mult * s.lower + 1e-3 and f.upper >= mult * s.upper - 1e-3, follower


def test_left_vendor_hand_is_the_mirrored_right_hand(name):
    """FK of the derived left URDF at ``left_from_mirrored(q)`` equals the right URDF's FK at q reflected by
    MIRROR_X. O6: exactly (the vendor's left O6 is the right one reflected). L20: the vendor's left L20 is its
    own CAD: every finger link, fingertip and the wrist frame within 1 mm (measured 0.1 mm), the thumb's links
    and tip within 15 mm (measured 14 mm over 300 random poses: a 6 deg flatter CMC roll axis, 2-5 mm shorter
    offsets); the two CMC link frames (20-25 mm apart) are left out."""
    if not _urdf(name, "left").is_file():
        pytest.skip(REASON)
    import yourdfpy

    from extreme_motion_retargeting.tasks.dexterous.bimanual import left_from_mirrored

    spec = HANDS[name]
    R = yourdfpy.URDF.load(str(_urdf(name, "right")), load_meshes=False)
    L = yourdfpy.URDF.load(str(_urdf(name, "left")), load_meshes=False)
    names = R.actuated_joint_names
    pr, pl = spec["prefix"]

    def left(n: str) -> str:
        return pl + n[len(pr) :] if pr else n

    assert set(names) == set(_robot(name).joint_names)
    lo = np.array([R.joint_map[j].limit.lower for j in names])
    hi = np.array([R.joint_map[j].limit.upper for j in names])
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.r_[rng.uniform(-0.3, 0.3, 3), Rotation.random(random_state=rng).as_rotvec(), rng.uniform(lo, hi)][None]
        ql = left_from_mirrored(q, name, names)[0]
        Tr, Tl = np.eye(4), np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = Rotation.from_rotvec(q[0, 3:6]).as_matrix(), q[0, :3]
        Tl[:3, :3], Tl[:3, 3] = Rotation.from_rotvec(ql[3:6]).as_matrix(), ql[:3]
        R.update_cfg(dict(zip(names, q[0, 6:], strict=True)))
        L.update_cfg(dict(zip([left(n) for n in names], ql[6:], strict=True)))
        for link in R.link_map:
            if link == spec["palm"][0] or link in ("thumb_metacarpals_base1", "thumb_metacarpals_base2"):
                continue
            p_r = (Tr @ R.get_transform(link, spec["palm"][0]))[:3, 3] @ MIRROR_X
            p_l = (Tl @ L.get_transform(left(link), spec["palm"][1]))[:3, 3]
            tol = 1e-6 if name == "linker_hand_o6" else (1.5e-2 if link.startswith("thumb") else 1e-3)
            np.testing.assert_allclose(p_l, p_r, atol=tol, err_msg=link)


def test_mirror_tables(name):
    from extreme_motion_retargeting.tasks.dexterous.bimanual import LEFT_NEGATED_JOINTS, ROBOT_LOCAL_MIRROR

    np.testing.assert_array_equal(ROBOT_LOCAL_MIRROR[name], np.diag([1.0, -1.0, 1.0]))
    assert LEFT_NEGATED_JOINTS.get(name, ()) == HANDS[name]["negated"]


# ----------------------------------------------------------------------------- solvers


def test_frax_adapter_matches_torch_kinematics(name):
    """The frax adapter: the link poses of the torch kinematics (mimic followers included), and Jacobians equal
    to central differences through ``integrate``."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.dexterous import model as M

    robot = _robot(name)
    hm = M.HandModel.from_robot(robot)
    rb = hm.robot
    n = robot.n_joints
    assert (rb.nq, rb.nv) == (7 + n, 6 + n)
    np.testing.assert_array_equal(hm.q_lower, robot.q_lower.numpy())
    rng = np.random.default_rng(3)
    idx = [robot.link_index[k] for k in hm.link_names]
    for th in _theta(robot, 3, seed=3):
        wxyz = rng.normal(size=4)
        wxyz /= np.linalg.norm(wxyz)
        t = rng.uniform(-0.1, 0.1, 3)
        x = jnp.asarray(np.r_[t, wxyz, th])
        root = np.eye(4)
        root[:3, :3], root[:3, 3] = Rotation.from_quat(np.r_[wxyz[1:], wxyz[0]]).as_matrix(), t
        ref = root @ robot.link_poses_from_theta(torch.as_tensor(th)[None])[0].numpy()
        np.testing.assert_allclose(np.asarray(hm.poses(x)), ref[idx], atol=1e-12)
        tfs = rb.joint_to_world_transforms(x)
        Jv, Jw = (np.asarray(a) for a in M.joint_jacobians(rb, x, tfs))
        T0 = np.asarray(tfs)
        for k in range(rb.nv):
            v = np.zeros(rb.nv)
            v[k] = 1e-6
            Tp = np.asarray(rb.joint_to_world_transforms(rb.integrate(x, jnp.asarray(v), 1.0)))
            Tm = np.asarray(rb.joint_to_world_transforms(rb.integrate(x, jnp.asarray(-v), 1.0)))
            np.testing.assert_allclose(Jv[:, :, k], (Tp[:, :3, 3] - Tm[:, :3, 3]) / 2e-6, atol=1e-8)
            dR = (Tp[:, :3, :3] - Tm[:, :3, :3]) / 2e-6 @ np.transpose(T0[:, :3, :3], (0, 2, 1))
            np.testing.assert_allclose(Jw[:, :, k], np.stack([dR[:, 2, 1], dR[:, 0, 2], dR[:, 1, 0]], -1), atol=1e-7)


def test_thumb_chain_follows_the_kinematics(name):
    """Eq. 8's thumb chain: the actuated thumb joints (the mimic follower through its source), directions of
    the torch kinematics and a Jacobian equal to central differences."""
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbChain

    robot = _robot(name)
    ch = ThumbChain(robot)
    assert ch.joint_names == HANDS[name]["thumb"]
    cols = [robot.joint_index[n] for n in ch.joint_names]
    tip = robot.config.fingers["thumb"].tip_frame
    for th in _theta(robot, 4, seed=4):
        d, J = ch.directions(th[cols], jacobian=True)
        P = robot.link_poses_from_theta(torch.as_tensor(th)[None])[0].numpy()
        pts = [P[robot.link_index[k], :3, 3] for k in [*ch.links, tip]]
        ref = np.stack([(b - a) / np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)])
        np.testing.assert_allclose(d[:3], ref, atol=1e-12)
        for k in range(len(cols)):
            e = np.zeros(len(cols))
            e[k] = 1e-6
            fd = (ch.directions(th[cols] + e)[0] - ch.directions(th[cols] - e)[0]) / 2e-6
            np.testing.assert_allclose(J[:, :, k], fd, atol=1e-8)


def _rest_bends_deg(robot: RobotHand, finger: str) -> np.ndarray:
    """Bends (deg) of the keypoint chain (segment origins, fingertip frame) of ``finger`` at theta = 0."""
    fs = robot.config.fingers[finger]
    P = robot.link_poses_from_theta(torch.zeros(1, robot.n_joints, dtype=torch.float64))[0].numpy()
    pts = [P[robot.link_index[fs.segment_links[seg]], :3, 3] for seg in fs.segments]
    b = np.diff(np.stack([*pts, P[robot.link_index[fs.tip_frame], :3, 3]]), axis=0)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(b[:-1] * b[1:], axis=1), -1.0, 1.0)))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_initializer_recovers_robot_generated_fingers(name):
    """App. C on a 'human' built from the robot's own keypoints: the thumb exactly and each MCP pitch
    within 3.5 deg (the L20's MCP roll tilts the measured flexion plane). O6: the fused fingers' MCP fit
    (rest bends removed) within 0.5 deg. L20: each PIP column is the least-squares fit of its PIP and DIP
    hinges under the 0.8917 law; the initializer reads a non-fused finger's hinges from the keypoint chain
    without rest bends, and the L20's chain (joint origins, fingertip frame) is bent 10 deg at the PIP and
    39 deg at the DIP at theta = 0, so the column is off by at most that fit of the rest bends (25 deg)."""
    from extreme_motion_retargeting.tasks.dexterous.init import LONG_FINGERS, GeometricInitializer, robot_hand_sequence
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import thumb_joint_indices

    robot = _robot(name)
    rng = np.random.default_rng(5)
    th = _theta(robot, 30, seed=5)
    q = np.c_[rng.normal(scale=0.2, size=(30, 3)), rng.normal(size=(30, 3)), th]
    c = GeometricInitializer(robot, thumb_mode="lstsq").components(robot_hand_sequence(robot, q))
    err = np.degrees(np.abs(c["theta_init"] - th))
    for f in LONG_FINGERS:
        cols = robot.flexion_joint_index[f]
        assert err[:, cols[0]].max() < (0.5 if name == "linker_hand_o6" else 3.5), f
        if name == "linker_hand_l20":
            assert cols[1] == cols[2]  # the DIP follows the PIP
            mult = [robot.joint_coupling[j][1][1] for j in robot.config.fingers[f].flexion_joints[1:]]
            bound = float(np.dot(mult, _rest_bends_deg(robot, f)) / np.dot(mult, mult))
            assert 20.0 < bound < 30.0 and err[:, cols[1]].max() < bound + 0.5, f
    assert err[:, thumb_joint_indices(robot)].max() < 0.01


def test_keypoint_maps(name):
    """The 21-keypoint map (keypoints + object mesh, teleoperation): real links, the teleop spec equal to it;
    L20: the wrist on wrist_site, fixed 34 mm up the root's forearm stub, and the root placed that far behind
    the wrist keypoint; O6: each DIP / IP frame on the chord of its fused link."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
    from extreme_motion_retargeting.tasks.teleop.config import HAND_KEYPOINT_SPECS, SHIPPED_DEXTEROUS_ROBOTS

    robot = _robot(name)
    km, spec = KEYPOINT_MAPS[name], HAND_KEYPOINT_SPECS[name]
    assert (km.links, km.palm_links, km.collision_excluded) == (spec.links, spec.palm_links, spec.collision_excluded)
    assert name in SHIPPED_DEXTEROUS_ROBOTS
    assert all(k in robot.link_index for k in (*km.links, *km.palm_links, *km.collision_excluded))
    P = robot.link_poses_from_theta(torch.as_tensor(_theta(robot, 1, seed=6)))[0].numpy()
    if name == "linker_hand_l20":
        assert km.links[0] == robot.config.palm_keypoint_links["hand_centre"] == "wrist_site"
        lift = np.eye(4)
        lift[2, 3] = 0.034
        np.testing.assert_allclose(P[robot.link_index["wrist_site"]], P[0] @ lift, atol=1e-12)
    else:
        assert km.links[0] == robot.link_names[0]
        # (link origin, frame, tip): the thumb's distal link (origin at the MCP) and IP frame, then each
        # finger's distal link (origin at the PIP) and DIP frame
        for k0, frac in [(2, 0.44)] + [(6 + 4 * i, 0.48) for i in range(4)]:
            base, site, tip = (P[robot.link_index[km.links[k0 + j]], :3, 3] for j in range(3))
            u = (site - base) @ (tip - base) / np.sum((tip - base) ** 2)
            assert abs(u - frac) < 1e-5 and np.linalg.norm(base + u * (tip - base) - site) < 1e-6  # 1 um rounding


def test_interaction_mesh_root_sits_behind_the_wrist_frame(name):
    """keypoints + object mesh: the robot root's origin is the wrist keypoint less the wrist frame's offset
    on the root (L20: 34 mm along the root's z; O6: the root itself)."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

    im = InteractionMeshRetargeter(_robot(name))
    np.testing.assert_allclose(im.root_kp0, [0.0, 0.0, 0.034] if name == "linker_hand_l20" else [0.0, 0.0, 0.0])
    L = np.random.default_rng(7).normal(size=(3, 21, 3))
    R = Rotation.random(3, random_state=7).as_matrix()
    np.testing.assert_allclose(im.root_origins(L, R), L[:, 0] - R @ im.root_kp0, atol=1e-15)


# ----------------------------------------------------------------------------- registration


def test_registry_and_task_config(name):
    """Registered for the dexterous task; the task config is the Dex5-1 one with the hand's thumb map, fitted
    on GRAB s1 clips outside the evaluation manifest; the O6, which has no finger abduction, has a finger-finger
    margin it can meet."""
    from extreme_motion_retargeting.datasets.grab import read_manifest
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap

    entry = params.ROBOTS[name]
    assert entry.kind == "hand" and entry.status == "implemented" and entry.config_path.is_file()
    assert entry.asset == name and entry.model_path == _urdf(name, "right")
    cfg = load_task_config(params.task_config_path("dexterous", "mano", name))
    dex5 = load_task_config(params.task_config_path("dexterous", "mano", "unitree_dex5"))
    thumb = paths.CONFIG_DIR / params.THUMB_MAPS[("mano", name)]
    assert cfg.objective == dex5.objective.replace(
        init_thumb_map=thumb.relative_to(paths.REPO_ROOT).as_posix(), m_self_mm={"linker_hand_o6": 3.5}.get(name)
    )
    assert cfg.frax == dex5.frax and cfg.default_variant == dex5.default_variant
    m = ThumbAffineMap.load(thumb)
    assert m.joint_names == HANDS[name]["thumb"] and m.A.shape == (len(HANDS[name]["thumb"]), 12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evaluation = set(read_manifest(DEFAULT_MANIFEST))
    assert not set(m.meta["train_clips"]) & evaluation and m.meta["robot"] == name


# ----------------------------------------------------------------------------- teleoperation


def _pinch_frames(
    finger: int,
    side: str = "right",
    n: int = 24,
    hold: int = 6,
    offset: tuple[float, float, float] = (0.18, -0.05, 0.25),
) -> list:
    """Keypoints of a synthetic hand closing a thumb-finger pinch (2 mm apart) while the wrist wobbles."""
    from scipy.optimize import minimize

    from extreme_motion_retargeting.human.synthetic import build_hand
    from extreme_motion_retargeting.tasks.teleop import HandTeleopFrame

    hand = build_hand()
    tip = 4 + 4 * finger

    def objective(x: np.ndarray) -> float:
        th = np.zeros((5, 4))
        th[0], th[finger] = x[:4], x[4:]
        _, kp = hand.pose(th)
        return float(1e5 * np.sum((kp[tip] - kp[4] - [0.0, 0.0, 0.002]) ** 2) + 0.05 * np.sum(x**2))

    bounds = [(-0.7, 0.9), (-0.4, 0.9), (-0.2, 1.2), (-0.2, 1.2), (0.0, 1.4), (-0.35, 0.35), (0.0, 1.6), (0.0, 1.4)]
    x = minimize(
        objective, np.radians([24.0, 5.0, 12.0, 8.0, 38.0, 6.0, 45.0, 28.0]), method="L-BFGS-B", bounds=bounds
    ).x
    closed = np.zeros((5, 4))
    closed[0], closed[finger] = x[:4], x[4:]
    opened = np.zeros((5, 4))
    opened[0] = np.radians([-20.0, -10.0, 0.0, 0.0])
    u = np.concatenate([np.linspace(0.0, 1.0, n - hold), np.ones(hold)])
    s = u * u * (3.0 - 2.0 * u)
    frames = []
    for t in range(n):
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_euler("zyx", [0.12 * np.sin(2 * np.pi * t / n), -0.08, 0.05]).as_matrix()
        tf[:3, 3] = np.asarray(offset) + [0.01 * np.sin(0.2 * t), 0.0, 0.008 * np.cos(0.15 * t)]
        _, kp = hand.pose((1.0 - s[t]) * opened + s[t] * closed, tf)
        frames.append(HandTeleopFrame(side=side, keypoints=kp @ MIRROR_X if side == "left" else kp, timestamp=t / 60.0))
    return frames


def test_teleop_pinch_mirror_and_two_hands(name):
    """Object-mesh-free streaming teleoperation: a thumb-index pinch closes to < 3 mm (3x better than the
    open-loop initializer), the left hand is the right one mirrored, two approaching hands keep clear of each
    other, and MANO input works."""
    from extreme_motion_retargeting.human.synthetic import make_episode
    from extreme_motion_retargeting.tasks.teleop import DexterousTeleopRetargeter, HandTeleopFrame

    robot = _robot(name)
    frames = _pinch_frames(1)
    full = DexterousTeleopRetargeter(name, sqp_iters=4, first_frame_iters=12)
    assert 0.65 <= full.calibrate(frames[0]).hand_scale <= 1.45
    out = full.retarget_stream(frames, dt=1.0 / 60.0)
    ol = DexterousTeleopRetargeter(name, pinch_weight=0.0, tip_pos_weight=0.0, sqp_iters=1, first_frame_iters=1)
    ol.calibrate(frames[0])
    init = ol.retarget_stream(frames, dt=1.0 / 60.0)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    assert np.all(out[-1].joint_pos >= lo - 1e-6) and np.all(out[-1].joint_pos <= hi + 1e-6)
    assert out[-1].pinch_error_m < 0.003 and 3.0 * out[-1].pinch_error_m <= init[-1].pinch_error_m

    right = _pinch_frames(1, n=14, hold=4, offset=(0.22, -0.04, 0.25))
    left = [HandTeleopFrame(side="left", keypoints=f.keypoints @ MIRROR_X, timestamp=f.timestamp) for f in right]
    r_out = DexterousTeleopRetargeter(name, side="right", sqp_iters=3, first_frame_iters=10).retarget_stream(
        right, dt=1 / 60
    )
    l_out = DexterousTeleopRetargeter(name, side="left", sqp_iters=3, first_frame_iters=10).retarget_stream(
        left, dt=1 / 60
    )
    for rr, rl in zip(r_out, l_out, strict=True):
        np.testing.assert_allclose(rl.fingertip_pos @ MIRROR_X, rr.fingertip_pos, atol=1e-6)

    from extreme_motion_retargeting.human.synthetic import build_hand

    _, kp_rest = build_hand().pose(np.zeros((5, 4)))
    rot = Rotation.from_euler("zyx", [np.pi * 0.5, 0.0, 0.0]).as_matrix()
    two = []
    for t, x in enumerate(np.linspace(0.16, 0.015, 16)):
        kr = kp_rest @ rot.T + [x, 0.0, 0.25]
        two.append(
            {
                "right": HandTeleopFrame(side="right", keypoints=kr, timestamp=t / 60),
                "left": HandTeleopFrame(side="left", keypoints=kr @ MIRROR_X, timestamp=t / 60),
            }
        )
    bi = DexterousTeleopRetargeter(name, bimanual=True, sqp_iters=4, first_frame_iters=10).retarget_stream(
        two, dt=1 / 60
    )
    assert all(r.hand_gap_mm is not None and r.hand_gap_mm > -1.0 for r in bi)

    ep = make_episode("tripod_sphere", seed=0)
    mano = DexterousTeleopRetargeter(name, input_mode="mano", sqp_iters=4, first_frame_iters=12)
    res = mano.retarget_stream(
        [
            HandTeleopFrame(
                side="right",
                keypoints=ep.hand.keypoints[t],
                vertices=ep.hand.vertices[t],
                vertex_normals=ep.hand.vertex_normals[t],
                timestamp=t / 60.0,
            )
            for t in range(20, 36)
        ],
        dt=1 / 60,
    )
    assert np.all(np.isfinite(res[-1].q)) and res[-1].pinch_error_m < 0.005


# ----------------------------------------------------------------------------- GRAB retargeting


def _grab_ok() -> bool:
    try:
        from extreme_motion_retargeting.datasets.grab import resolve_grab_root
        from extreme_motion_retargeting.human.mano import resolve_mano_path

        parts = os.environ.get("EMR_GRAB_PARTS_DIR")
        return (
            bool(parts)
            and (Path(parts) / "mug").is_dir()
            and (Path(parts) / "binoculars").is_dir()
            and (resolve_grab_root(None) / "s1" / "binoculars_see_1.npz").is_file()
            and resolve_mano_path(None).with_name("MANO_LEFT.pkl").is_file()
        )
    except Exception:
        return False


# Deepest hand-object penetration allowed on any frame: a sanity bound (the deepest frame of four full GRAB
# s1 clips per hand, cavity-filled object, Hand mesh + Object mesh, is 10.4 mm on the L20 and 11.2 mm on the O6).
PEN_MAX_MM = 15.0


@pytest.mark.skipif(
    not _grab_ok(), reason="needs GRAB s1, MANO (right and left) and the GRAB convex parts ($EMR_GRAB_PARTS_DIR)"
)
def test_grab_retargeting_one_and_two_hands(name, tmp_path):
    """scripts/retarget/dexterous.py on GRAB (first 24 frames): Hand mesh + Object mesh and Keypoints + Object
    mesh on one hand (s1/mug_pass_1) and on two hands (s1/binoculars_see_1); joints within limits (Keypoints +
    Object mesh: within 0.02 rad), App. G contact established, penetration bounded, both hands stored."""
    from extreme_motion_retargeting.eval.metrics import ClipMetrics

    spec = importlib.util.spec_from_file_location(
        "emr_linker_retarget", paths.REPO_ROOT / "scripts" / "retarget" / "dexterous.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    methods = ["contact_surface", "interaction_mesh"]
    common = [
        "--robot",
        name,
        "--methods",
        *methods,
        "--max-frames",
        "24",
        "--object-parts",
        os.environ["EMR_GRAB_PARTS_DIR"],
        "--out-dir",
        str(tmp_path),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        script.main([*common, "--clips", "s1/mug_pass_1", "--tag", "_one"])
        script.main([*common, "--clips", "s1/binoculars_see_1", "--sides", "right", "left", "--tag", "_two"])
    robot = _robot(name)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    runs = sorted(tmp_path.glob("grab_runs_*/*.json"))
    assert len(runs) == 3, runs  # the one-hand clip and both hands of the two-hand clip
    established = anchor_frames = 0
    for js in runs:
        row = json.loads(js.read_text(encoding="utf-8"))
        with np.load(js.with_suffix(".npz")) as z:
            data = dict(z)
        for m in methods:
            q = data[f"q_{m}"]
            assert q.shape == (24, robot.dof) and np.all(np.isfinite(q))
            # Hand mesh + Object mesh keeps the limits; Keypoints + Object mesh may pass them slightly (by up to
            # 12 mrad on the L20 and 17 mrad on Dex5-1 over the GRAB s1 benchmark clips)
            tol = 1e-6 if m == "contact_surface" else 0.02
            assert np.all(q[:, 6:] >= lo - tol) and np.all(q[:, 6:] <= hi + tol), m
            s = ClipMetrics.from_npz_dict(data, f"metrics_{m}_").summary()
            assert s["pen_mm_max"] is None or not np.isfinite(s["pen_mm_max"]) or s["pen_mm_max"] < PEN_MAX_MM, s
            assert row["methods"][m]["fps"] > 0
        cm = ClipMetrics.from_npz_dict(data, "metrics_contact_surface_")
        established += cm.summary()["n_established"]
        anchor_frames += cm.num_anchor_frames
    assert anchor_frames > 0 and established > 0
