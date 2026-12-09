"""BrainCo Revo2 (``brainco_revo2``): kinematics, mirror, registration, solvers and teleoperation.

The Revo2 has 6 actuated joints (thumb rotation and flexion, the four MCPs); each finger's PIP and the thumb's
IP follow linear URDF ``<mimic>`` laws, so ``theta`` holds the actuated joints only and the fingers are two
rigid links (``FUSED_SEGMENTS``). The assets are the vendor URDFs (BrainCoTech/revo2_description) derived by
``scripts/setup/derive_revo2.py`` (DIP / IP frames, convex collision shells of every mesh a link names). These
tests check the couplings and the MCP limits the followers impose, the tactile pads, the left hand against the
vendor's left URDF, the frax adapter, the thumb chain and the initializer against the torch kinematics, the
keypoint maps, the registry, the streaming teleoperation (single hand, mirrored left hand, two hands) and, with
GRAB, MANO and the GRAB convex parts (``EMR_GRAB_PARTS_DIR``), one- and two-hand GRAB retargeting with its
evaluation. Every test is skipped when its assets or data are missing.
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

NAME = "brainco_revo2"
LONG = ("index", "middle", "ring", "pinky")
MULT = {"index": 1.131, "middle": 1.267, "ring": 1.252, "pinky": 1.271}
FOLLOWERS = {
    **{f"right_{f}_distal_joint": (f"right_{f}_proximal_joint", MULT[f]) for f in LONG},
    "right_thumb_distal_joint": ("right_thumb_proximal_joint", 1.0945),
}
THUMB = ["right_thumb_metacarpal_joint", "right_thumb_proximal_joint"]
REASON = (
    "fetch and derive the Revo2 (scripts/setup/fetch_assets.py --groups brainco_revo2; scripts/setup/derive_revo2.py)"
)


def _urdf(side: str) -> Path:
    return ASSETS_DIR / "robots" / "brainco_revo2_emr" / f"revo2_{side}_hand_emr.urdf"


pytestmark = pytest.mark.skipif(not _urdf("right").is_file(), reason=REASON)


@functools.lru_cache(maxsize=None)
def _robot() -> RobotHand:
    return RobotHand.from_config(NAME, dtype=torch.float64)


def _theta(robot: RobotHand, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(robot.q_lower.numpy(), robot.q_upper.numpy(), size=(n, robot.n_joints))


# ----------------------------------------------------------------------------- config and coupling


def test_config_derives():
    """Actuated joints only, every mimic follower on its source by the vendor's linear law, two-segment fingers
    without abduction (the fused distal link carries the middle and the distal region), the thumb's middle link
    out of the palm test, and a collision-free rest pose clear of the palm."""
    robot = _robot()
    assert robot.n_joints == 6 and robot.dof == 12
    for follower, (source, mult) in FOLLOWERS.items():
        col, law = robot.joint_coupling[follower]
        assert robot.joint_names[col] == source and law == (0.0, mult)
    for f in LONG:
        assert robot.config.fingers[f].segments == FUSED_SEGMENTS and not robot.abduction_joint_index[f]
        pad = robot.pad_links.index(robot.config.fingers[f].segment_links["distal"])
        assert sorted(robot.pad_regions[pad]) == [f"{f}_distal", f"{f}_middle"]
    assert robot.config.fingers["thumb"].segments == SEGMENTS and not robot.abduction_sign
    palm_tested = {link for _, link in robot.palm_finger_pairs}
    assert palm_tested == {f"right_{f}_distal_link" for f in ("thumb", *LONG)}
    P0 = robot.link_poses(torch.zeros(1, robot.dof, dtype=torch.float64))
    assert float(robot.self_collision_gaps(P0).min()) > 0.005  # 5.2 mm
    assert float(robot.palm_finger_gaps(P0).min()) > 0.006  # the hard test's m


def test_followers_bound_the_mcp_ranges():
    """The middle, ring and pinky PIPs reach their 1.69297 rad URDF limit before the MCP reaches its 1.41 rad, so
    their MCP ranges end at 1.69297 / multiplier (MuJoCo limits both joints); the index and thumb followers cover
    their sources' ranges. The declared URDF limits stay, and every follower stays within its own range."""
    robot = _robot()
    kin, joints = robot.kinematics, {j.name: j for j in robot.kinematics.joints}
    hi = dict(zip(robot.joint_names, robot.q_upper.numpy(), strict=True))
    declared = dict(zip(kin.joint_names, kin.declared_upper, strict=True))
    for f in LONG:
        src, fol = f"right_{f}_proximal_joint", joints[f"right_{f}_distal_joint"]
        assert declared[src] == pytest.approx(1.41)
        assert hi[src] == pytest.approx(min(1.41, fol.upper / MULT[f]), abs=1e-12)
    assert [round(hi[f"right_{f}_proximal_joint"], 4) for f in LONG] == [1.41, 1.3362, 1.3522, 1.332]
    assert hi["right_thumb_proximal_joint"] == pytest.approx(1.0472) and hi[
        "right_thumb_metacarpal_joint"
    ] == pytest.approx(1.55334)
    np.testing.assert_array_equal(robot.q_lower.numpy(), np.zeros(6))
    for follower, (source, mult) in FOLLOWERS.items():
        assert joints[follower].lower <= mult * robot.q_lower.numpy()[robot.joint_index[source]] + 1e-12
        assert mult * hi[source] <= joints[follower].upper + 1e-12, follower


def test_finger_self_margin_is_met_over_the_joint_range():
    """No finger abduction: adjacent fingers flexing together come within 1.5 mm of each other, and the task's
    finger-finger margin (m_self_mm 1.0) is met by every pose in the joint range (adjacent long-finger capsules at
    least 1.26 mm apart over 4,000 random poses), so the self term never pushes the fingers apart."""
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

    robot = _robot()
    m_self = load_task_config(params.task_config_path("dexterous", "mano", NAME)).objective.m_self_mm
    assert m_self == 1.0
    q = np.c_[np.zeros((4000, 6)), _theta(robot, 4000, seed=0)]
    with torch.no_grad():
        gaps = robot.self_collision_gaps(robot.link_poses(torch.as_tensor(q))).numpy()
    cols = [k for k, pair in enumerate(robot.finger_pairs) if "thumb" not in pair]
    assert gaps[:, cols].min() * 1e3 > m_self


def test_tactile_pads_extend_the_distal_pads():
    """Each distal pad is its link's convex shell together with the vendor's tactile pad link, which stands
    4.0 to 4.9 mm proud of the distal shell: the pad samples reach beyond the distal shell by more than 3 mm."""
    import trimesh

    robot = _robot()
    assert set(robot.config.pad_geometry) == {f"right_{f}_distal_link" for f in ("thumb", *LONG)}
    for link, parts in robot.config.pad_geometry.items():
        assert parts == (link, link.replace("_distal_link", "_touch_link"))
        i = robot.pad_index[link]
        pts = robot.pad_points_local[i][robot.pad_valid[i]].numpy()
        shell = trimesh.load(ASSETS_DIR / "robots" / "brainco_revo2_emr" / "collision" / f"{link}.stl")
        assert (-trimesh.proximity.signed_distance(shell, pts)).max() > 0.003, link  # signed_distance: + inside


def test_left_vendor_hand_is_the_mirrored_right_hand():
    """FK of the derived left URDF at ``left_from_mirrored(q)`` equals the right URDF's FK at q reflected by
    MIRROR_X: every finger link, DIP frame and fingertip within 0.05 mm (measured 0.021 mm over 300 random
    poses), the thumb's links and tip within 2 mm (measured 1.44 mm: the vendor's left thumb metacarpal joint
    sits about 1 mm off the mirrored one)."""
    if not _urdf("left").is_file():
        pytest.skip(REASON)
    import yourdfpy

    from extreme_motion_retargeting.tasks.dexterous.bimanual import left_from_mirrored

    R = yourdfpy.URDF.load(str(_urdf("right")), load_meshes=False)
    L = yourdfpy.URDF.load(str(_urdf("left")), load_meshes=False)
    names = R.actuated_joint_names
    assert set(names) == set(_robot().joint_names)
    lo = np.array([R.joint_map[j].limit.lower for j in names])
    hi = np.array([R.joint_map[j].limit.upper for j in names])
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.r_[rng.uniform(-0.3, 0.3, 3), Rotation.random(random_state=rng).as_rotvec(), rng.uniform(lo, hi)][None]
        ql = left_from_mirrored(q, NAME, names)[0]
        Tr, Tl = np.eye(4), np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = Rotation.from_rotvec(q[0, 3:6]).as_matrix(), q[0, :3]
        Tl[:3, :3], Tl[:3, 3] = Rotation.from_rotvec(ql[3:6]).as_matrix(), ql[:3]
        R.update_cfg(dict(zip(names, q[0, 6:], strict=True)))
        L.update_cfg(dict(zip([n.replace("right_", "left_", 1) for n in names], ql[6:], strict=True)))
        for link in R.link_map:
            p_r = (Tr @ R.get_transform(link, "right_base_link"))[:3, 3] @ MIRROR_X
            p_l = (Tl @ L.get_transform(link.replace("right_", "left_", 1), "left_base_link"))[:3, 3]
            np.testing.assert_allclose(p_l, p_r, atol=2e-3 if "_thumb_" in link else 5e-5, err_msg=link)


def test_mirror_tables():
    from extreme_motion_retargeting.tasks.dexterous.bimanual import LEFT_NEGATED_JOINTS, ROBOT_LOCAL_MIRROR

    np.testing.assert_array_equal(ROBOT_LOCAL_MIRROR[NAME], np.diag([1.0, -1.0, 1.0]))
    assert LEFT_NEGATED_JOINTS.get(NAME, ()) == ()


# ----------------------------------------------------------------------------- solvers


def test_frax_adapter_matches_torch_kinematics():
    """The frax adapter: the link poses of the torch kinematics (mimic followers included), and Jacobians equal
    to central differences through ``integrate``."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.dexterous import model as M

    robot = _robot()
    hm = M.HandModel.from_robot(robot)
    rb = hm.robot
    assert (rb.nq, rb.nv) == (13, 12)
    np.testing.assert_array_equal(hm.q_lower, robot.q_lower.numpy())
    np.testing.assert_array_equal(hm.q_upper, robot.q_upper.numpy())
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


def test_thumb_chain_follows_the_kinematics():
    """Eq. 8's thumb chain: the actuated thumb joints (the IP follower through its source), directions of the
    torch kinematics and a Jacobian equal to central differences."""
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbChain

    robot = _robot()
    ch = ThumbChain(robot)
    assert ch.joint_names == THUMB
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


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_initializer_recovers_robot_generated_fingers():
    """App. C on a 'human' built from the robot's own keypoints: the thumb exactly and each fused finger's MCP
    within 1 deg (measured 0.86 deg on the pinky, whose distal link is the most tilted against its MCP plane)."""
    from extreme_motion_retargeting.tasks.dexterous.init import LONG_FINGERS, GeometricInitializer, robot_hand_sequence
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import thumb_joint_indices

    robot = _robot()
    rng = np.random.default_rng(5)
    th = _theta(robot, 30, seed=5)
    q = np.c_[rng.normal(scale=0.2, size=(30, 3)), rng.normal(size=(30, 3)), th]
    c = GeometricInitializer(robot, thumb_mode="lstsq").components(robot_hand_sequence(robot, q))
    err = np.degrees(np.abs(c["theta_init"] - th))
    for f in LONG_FINGERS:
        assert err[:, robot.flexion_joint_index[f][0]].max() < 1.0, f
    assert err[:, thumb_joint_indices(robot)].max() < 0.01


def test_keypoint_maps():
    """The 21-keypoint map (keypoints + object mesh, teleoperation): real links, the teleop spec equal to it,
    keypoint 0 on the root, and each DIP / IP frame on the chord of its fused link."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
    from extreme_motion_retargeting.tasks.teleop.config import HAND_KEYPOINT_SPECS, SHIPPED_DEXTEROUS_ROBOTS

    robot = _robot()
    km, spec = KEYPOINT_MAPS[NAME], HAND_KEYPOINT_SPECS[NAME]
    assert (km.links, km.palm_links, km.collision_excluded) == (spec.links, spec.palm_links, spec.collision_excluded)
    assert NAME in SHIPPED_DEXTEROUS_ROBOTS
    assert all(k in robot.link_index for k in (*km.links, *km.palm_links, *km.collision_excluded))
    assert km.links[0] == robot.link_names[0] == "right_base_link"
    P = robot.link_poses_from_theta(torch.as_tensor(_theta(robot, 1, seed=6)))[0].numpy()
    for k0, frac in [(2, 0.44)] + [(6 + 4 * i, 0.48) for i in range(4)]:
        base, site, tip = (P[robot.link_index[km.links[k0 + j]], :3, 3] for j in range(3))
        assert np.linalg.norm(base + frac * (tip - base) - site) < 1e-6  # the site offsets are rounded to 1 um


def test_interaction_mesh_root_is_the_wrist_keypoint():
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

    im = InteractionMeshRetargeter(_robot())
    np.testing.assert_array_equal(im.root_kp0, np.zeros(3))
    L = np.random.default_rng(7).normal(size=(3, 21, 3))
    R = Rotation.random(3, random_state=7).as_matrix()
    np.testing.assert_allclose(im.root_origins(L, R), L[:, 0], atol=1e-15)


# ----------------------------------------------------------------------------- registration


def test_registry_and_task_config():
    """Registered for the dexterous task; the task config is the Linker Hand O6 one with the Revo2's thumb map
    (fitted on GRAB s1 clips outside the evaluation manifest) and a 1 mm finger-finger margin."""
    from extreme_motion_retargeting.datasets.grab import read_manifest
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap

    entry = params.ROBOTS[NAME]
    assert entry.kind == "hand" and entry.status == "implemented" and entry.config_path.is_file()
    assert entry.asset == NAME and entry.model_path == _urdf("right")
    assert ("mano", NAME) in params.TASKS["dexterous"].configs and ("mano", NAME) in params.THUMB_MAPS
    cfg = load_task_config(params.task_config_path("dexterous", "mano", NAME))
    o6 = load_task_config(params.task_config_path("dexterous", "mano", "linker_hand_o6"))
    thumb = paths.CONFIG_DIR / params.THUMB_MAPS[("mano", NAME)]
    assert cfg.objective == o6.objective.replace(
        init_thumb_map=thumb.relative_to(paths.REPO_ROOT).as_posix(), m_self_mm=1.0
    )
    assert cfg.frax == o6.frax and cfg.default_variant == o6.default_variant
    m = ThumbAffineMap.load(thumb)
    assert m.joint_names == THUMB and m.A.shape == (2, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evaluation = set(read_manifest(DEFAULT_MANIFEST))
    assert not set(m.meta["train_clips"]) & evaluation and m.meta["robot"] == NAME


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


def test_teleop_pinch_mirror_and_two_hands():
    """Object-mesh-free streaming teleoperation: a thumb-index pinch closes to < 3 mm (3x better than the
    open-loop initializer) within the joint limits, the left hand is the right one mirrored, two approaching
    hands keep clear of each other, and MANO input works."""
    from extreme_motion_retargeting.human.synthetic import build_hand, make_episode
    from extreme_motion_retargeting.tasks.teleop import DexterousTeleopRetargeter, HandTeleopFrame

    robot = _robot()
    frames = _pinch_frames(1)
    full = DexterousTeleopRetargeter(NAME, sqp_iters=4, first_frame_iters=12)
    assert 0.65 <= full.calibrate(frames[0]).hand_scale <= 1.45
    out = full.retarget_stream(frames, dt=1.0 / 60.0)
    ol = DexterousTeleopRetargeter(NAME, pinch_weight=0.0, tip_pos_weight=0.0, sqp_iters=1, first_frame_iters=1)
    ol.calibrate(frames[0])
    init = ol.retarget_stream(frames, dt=1.0 / 60.0)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    assert all(np.all(o.joint_pos >= lo - 1e-9) and np.all(o.joint_pos <= hi + 1e-9) for o in out)
    assert out[-1].pinch_error_m < 0.003 and 3.0 * out[-1].pinch_error_m <= init[-1].pinch_error_m

    right = _pinch_frames(1, n=14, hold=4, offset=(0.22, -0.04, 0.25))
    left = [HandTeleopFrame(side="left", keypoints=f.keypoints @ MIRROR_X, timestamp=f.timestamp) for f in right]
    r_out = DexterousTeleopRetargeter(NAME, side="right", sqp_iters=3, first_frame_iters=10).retarget_stream(
        right, dt=1 / 60
    )
    l_out = DexterousTeleopRetargeter(NAME, side="left", sqp_iters=3, first_frame_iters=10).retarget_stream(
        left, dt=1 / 60
    )
    for rr, rl in zip(r_out, l_out, strict=True):
        np.testing.assert_allclose(rl.fingertip_pos @ MIRROR_X, rr.fingertip_pos, atol=1e-6)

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
    bi = DexterousTeleopRetargeter(NAME, bimanual=True, sqp_iters=4, first_frame_iters=10).retarget_stream(
        two, dt=1 / 60
    )
    assert all(r.hand_gap_mm is not None and r.hand_gap_mm > -1.0 for r in bi)

    ep = make_episode("tripod_sphere", seed=0)
    mano = DexterousTeleopRetargeter(NAME, input_mode="mano", sqp_iters=4, first_frame_iters=12)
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
            and (Path(parts) / "flute").is_dir()
            and (resolve_grab_root(None) / "s1" / "flute_offhand_1.npz").is_file()
            and resolve_mano_path(None).with_name("MANO_LEFT.pkl").is_file()
        )
    except Exception:
        return False


# Deepest hand-object penetration allowed on any frame: a sanity bound (the deepest frame of the full GRAB
# s1/mug_pass_1 and s1/flute_offhand_1 runs, cavity-filled object, Hand mesh + Object mesh, is 3.9 mm).
PEN_MAX_MM = 10.0


@pytest.mark.skipif(
    not _grab_ok(), reason="needs GRAB s1, MANO (right and left) and the GRAB convex parts ($EMR_GRAB_PARTS_DIR)"
)
def test_grab_retargeting_one_and_two_hands(tmp_path):
    """scripts/retarget/dexterous.py on GRAB (first 24 frames): Hand mesh + Object mesh and Keypoints + Object
    mesh on one hand (s1/mug_pass_1) and on two hands (s1/flute_offhand_1); every URDF joint (mimic followers
    included) within its limits, App. G contact established, penetration bounded, the two hands apart."""
    from extreme_motion_retargeting.eval.metrics import ClipMetrics
    from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm

    spec = importlib.util.spec_from_file_location(
        "emr_revo2_retarget", paths.REPO_ROOT / "scripts" / "retarget" / "dexterous.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    methods = ["contact_surface", "interaction_mesh"]
    common = [
        "--robot",
        NAME,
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
        script.main([*common, "--clips", "s1/flute_offhand_1", "--sides", "right", "left", "--tag", "_two"])
    robot = _robot()
    kin = robot.kinematics
    moving = np.asarray([j.type != "fixed" for j in kin.joints])
    lo = np.asarray([j.lower for j in kin.joints])[moving]
    hi = np.asarray([j.upper for j in kin.joints])[moving]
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
            full = (q[:, 6:][:, kin._src_np] * kin._mult_np + kin._offset_np)[:, moving]
            assert np.all(full >= lo - 1e-9) and np.all(full <= hi + 1e-9), m
            s = ClipMetrics.from_npz_dict(data, f"metrics_{m}_").summary()
            assert s["pen_mm_max"] is None or not np.isfinite(s["pen_mm_max"]) or s["pen_mm_max"] < PEN_MAX_MM, s
            assert row["methods"][m]["fps"] > 0
        cm = ClipMetrics.from_npz_dict(data, "metrics_contact_surface_")
        established += cm.summary()["n_established"]
        anchor_frames += cm.num_anchor_frames
    assert anchor_frames > 0 and established > 0
    with (
        np.load(tmp_path / "grab_runs_two" / "s1_flute_offhand_1.npz") as right,
        np.load(tmp_path / "grab_runs_two" / "s1_flute_offhand_1_left.npz") as left,
    ):
        for m in methods:  # the left hand is stored mirrored
            assert hand_gap_mm(robot, right[f"q_{m}"], left[f"q_{m}"]).min() >= 0.0, m
