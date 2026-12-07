"""RoboParty RP Hand (``rp_hand``): coupled joints, fused fingers, mirror and registration.

The RP Hand has 6 actuated joints; its thumb IP and four PIPs follow them by the vendor MJCF's
quadratic laws (``RobotConfig.joint_coupling``), and each finger's PIP drives one rigid link to the
fingertip (``FUSED_SEGMENTS``). These tests check the coupling against the vendor MJCF (its numbers
and, with MuJoCo installed, its kinematics on both hands), the frax adapter and the thumb chain
against the torch kinematics, the initializer on robot-generated hands, and the registry entries.
"""

from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS, FingerConfig, JointCoupling, RobotConfig

RIGHT_URDF = ASSETS_DIR / "robots" / "rp_hand_emr" / "DH116S-R000-A1" / "rp_hand_right_emr.urdf"
VENDOR = ASSETS_DIR / "robots" / "rp_hand"
FOLLOWERS = {"finger13": "finger12", "finger22": "finger21", "finger32": "finger31", "finger42": "finger41",
             "finger52": "finger51"}

pytestmark = pytest.mark.skipif(
    not RIGHT_URDF.is_file(),
    reason="fetch and derive the RP Hand (scripts/setup/fetch_assets.py --groups rp_hand; scripts/setup/derive_rp_hand.py)")


@pytest.fixture(scope="module")
def robot() -> RobotHand:
    return RobotHand.from_config("rp_hand", dtype=torch.float64)


def _theta(robot: RobotHand, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(robot.q_lower.numpy(), robot.q_upper.numpy(), size=(n, robot.n_joints))


def _vendor_polycoef(side: str) -> dict[str, tuple[str, np.ndarray]]:
    root = ET.parse(VENDOR / f"DH116S-{side}000-A1" / "mjcf" / f"DH116S-{side}000-A1.xml").getroot()
    return {e.get("joint1"): (e.get("joint2"), np.asarray(e.get("polycoef").split(), float))
            for e in root.find("equality").findall("joint")}


# ----------------------------------------------------------------------------- config and coupling


def test_config_derives(robot):
    """6 actuated joints, every follower on its MJCF source, fused fingers merged onto one pad."""
    assert robot.joint_names == ["finger11", "finger12", "finger21", "finger31", "finger41", "finger51"]
    for follower, source in FOLLOWERS.items():
        col, coef = robot.joint_coupling[follower]
        assert robot.joint_names[col] == source and len(coef) == 3 and coef[2] != 0.0
    for f in ("index", "middle", "ring", "pinky"):
        spec = robot.config.fingers[f]
        assert spec.segments == FUSED_SEGMENTS and not spec.abduction_joints
        assert robot.finger_joint_index[f] == [robot.joint_index[spec.flexion_joints[0]]]
        pad = robot.pad_links.index(spec.segment_links["distal"])
        assert sorted(robot.pad_regions[pad]) == [f"{f}_distal", f"{f}_middle"]
    assert robot.abduction_sign == {}
    # the distal pads carry the elastomer: tactile samples, all palmar
    g = robot.geometry
    k = list(g.pad_links).index("finger22_link")
    assert g.pad_tactile[k].any() and (g.pad_palmar[k] >= g.pad_tactile[k]).all()
    # self pairs: one equal-size group per finger pair, each covering every capsule pair once
    per = len(robot.self_pairs) // len(robot.finger_pairs)
    cap_finger = np.asarray(robot.geometry.capsule_finger)
    for k in range(len(robot.finger_pairs)):
        group = robot.self_pairs[robot.self_pair_id == k].numpy()
        assert len(group) == per
        a, b = cap_finger[group[0, 0]], cap_finger[group[0, 1]]
        full = {(i, j) for i in np.flatnonzero(cap_finger == a) for j in np.flatnonzero(cap_finger == b)}
        assert {tuple(p) for p in group} == full


@pytest.mark.skipif(not (VENDOR / "DH116S-L000-A1" / "mjcf").is_dir(), reason="vendor MJCF not fetched")
def test_coupling_is_the_vendor_mjcf():
    """The config's polynomials are the vendor MJCF's equality/joint polycoef, the same on both hands,
    and JointCoupling writes them back as MJCF."""
    cfg = RobotConfig.load("rp_hand")
    right, left = _vendor_polycoef("R"), _vendor_polycoef("L")
    assert set(right) == set(FOLLOWERS) == set(cfg.joint_coupling)
    for joint, c in cfg.joint_coupling.items():
        source, coef = right[joint]
        assert c.source == source == FOLLOWERS[joint] == left[joint][0]
        np.testing.assert_array_equal(np.r_[c.polycoef, np.zeros(5 - len(c.polycoef))], coef)
        np.testing.assert_array_equal(left[joint][1], coef)
        elem = ET.fromstring(c.mujoco_equality(joint))
        assert elem.get("joint1") == joint and elem.get("joint2") == source
        np.testing.assert_array_equal(np.asarray(elem.get("polycoef").split(), float), coef)
        # the vendor's degree formula: y_deg = C0 + C1 x_deg + C2 x_deg^2 (C2 = polycoef[2] * pi / 180)
        x = np.radians(40.0)
        assert c.value(x) == pytest.approx(np.radians(np.degrees(coef[0]) + coef[1] * 40.0
                                                      + coef[2] * np.pi / 180.0 * 40.0**2), abs=1e-12)


def test_follower_limits_bound_the_sources(robot):
    """A source stops where its follower leaves the follower's URDF range (MuJoCo limits both)."""
    kin = robot.kinematics
    np.testing.assert_array_equal(kin.declared_upper, [1.75, 1.4, 1.4, 1.4, 1.4, 1.4])
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    for follower, source in FOLLOWERS.items():
        s = robot.joint_index[source]
        f = next(j for j in kin.joints if j.name == follower)
        coef = robot.joint_coupling[follower][1]
        assert lo[s] >= 0.0 and hi[s] <= kin.declared_upper[s]
        assert np.polynomial.polynomial.polyval(hi[s], coef) <= f.upper + 1e-12
        assert np.polynomial.polynomial.polyval(lo[s], coef) >= f.lower - 1e-12
    # the PIPs reach 1.75 rad before their MCP reaches 1.4 rad; the thumb IP starts below 0 at finger12 = 0
    assert np.all(hi[2:6] < 1.4) and 1.2 < hi[2:6].min() and 0.0 < lo[1] < 0.02


def test_linear_mimic_is_replaced_and_polynomial_moves_followers(robot):
    """FK moves each follower by its polynomial (not the URDF's linear mimic)."""
    th = torch.as_tensor(_theta(robot, 8, seed=0))
    q = robot.kinematics.joint_values(th).numpy()
    names = [j.name for j in robot.kinematics.joints]
    for follower, source in FOLLOWERS.items():
        coef = robot.joint_coupling[follower][1]
        x = th[:, robot.joint_index[source]].numpy()
        np.testing.assert_allclose(q[:, names.index(follower)], np.polynomial.polynomial.polyval(x, coef), atol=1e-14)


@pytest.mark.skipif(not (VENDOR / "DH116S-L000-A1" / "mjcf").is_dir(), reason="vendor MJCF not fetched")
def test_kinematics_match_the_vendor_mujoco_model(robot):
    """MuJoCo on the vendor MJCF at our joint values: no equality residual, the right hand's bodies
    where our FK puts them, the left hand's where the right one mirrored across the base y axis puts
    them (the vendor's left CAD differs from the reflected right by up to 1.5 mm)."""
    mujoco = pytest.importorskip("mujoco")
    M = np.diag([1.0, -1.0, 1.0])
    for side, tol in (("R", 1e-9), ("L", 2e-3)):
        m = mujoco.MjModel.from_xml_path(str(VENDOR / f"DH116S-{side}000-A1" / "mjcf" / f"DH116S-{side}000-A1.xml"))
        d = mujoco.MjData(m)
        for th in _theta(robot, 10, seed=1):
            t = torch.as_tensor(th)[None]
            P = robot.link_poses_from_theta(t)[0].numpy()
            for j, v in zip(robot.kinematics.joints, robot.kinematics.joint_values(t)[0].numpy(), strict=True):
                if j.type != "fixed":
                    d.qpos[m.joint(j.name).qposadr[0]] = v
            mujoco.mj_forward(m, d)
            eq = d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
            assert eq.sum() == len(FOLLOWERS) and np.abs(d.efc_pos[: d.nefc][eq]).max() < 1e-12
            for b in range(1, m.nbody):
                link = m.body(b).name
                p = P[robot.link_index[link], :3, 3]
                np.testing.assert_allclose(d.xpos[b], p if side == "R" else M @ p, atol=tol)
                if side == "R":
                    np.testing.assert_allclose(d.xmat[b].reshape(3, 3), P[robot.link_index[link], :3, :3], atol=1e-9)


def test_left_hand_keeps_the_joint_angles():
    """The left robot is the right one mirrored across its base y axis with the same joint angles."""
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.tasks.dexterous.bimanual import ROBOT_LOCAL_MIRROR, left_from_mirrored

    np.testing.assert_array_equal(ROBOT_LOCAL_MIRROR["rp_hand"], np.diag([1.0, -1.0, 1.0]))
    rng = np.random.default_rng(2)
    q = np.c_[rng.normal(size=(4, 3)), Rotation.random(4, random_state=rng).as_rotvec(), rng.uniform(0, 1, (4, 6))]
    ql = left_from_mirrored(q, "rp_hand")
    np.testing.assert_array_equal(ql[:, 6:], q[:, 6:])
    np.testing.assert_allclose(ql[:, :3], q[:, :3] @ MIRROR_X)
    R = MIRROR_X @ Rotation.from_rotvec(q[:, 3:6]).as_matrix() @ ROBOT_LOCAL_MIRROR["rp_hand"]
    np.testing.assert_allclose(Rotation.from_rotvec(ql[:, 3:6]).as_matrix(), R, atol=1e-12)


def test_fused_finger_config_validation():
    ok = FingerConfig("index", {"proximal": "a", "distal": "b"}, "tip", ("j1", "j2"), ("j1", "j2"), ())
    assert ok.segments == FUSED_SEGMENTS
    with pytest.raises(ValueError):
        FingerConfig("index", {"proximal": "a", "middle": "b"}, "tip", ("j1", "j2"), ("j1", "j2"), ())
    with pytest.raises(ValueError):
        FingerConfig("index", {"proximal": "a", "distal": "b"}, "tip", ("j1", "j2"), ("j1", "j2", "j3"), ())
    with pytest.raises(ValueError):
        JointCoupling("j1", (1.0,))
    with pytest.raises(ValueError):
        JointCoupling("j1", (0.0, 1.0, 0.0, 0.0, 0.0, 1.0))


# ----------------------------------------------------------------------------- solvers


def test_frax_adapter_matches_torch_kinematics(robot):
    """CoupledFrax: the link poses of the torch kinematics, and Jacobians (configuration dependent
    under the quadratic laws) equal to central differences through ``integrate``."""
    import jax.numpy as jnp
    from scipy.spatial.transform import Rotation

    from extreme_motion_retargeting.tasks.dexterous import model as M

    hm = M.HandModel.from_robot(robot)
    rb = hm.robot
    assert isinstance(rb, M.CoupledFrax) and (rb.nq, rb.nv) == (13, 12)
    np.testing.assert_array_equal(hm.q_lower, robot.q_lower.numpy())
    rng = np.random.default_rng(3)
    idx = [robot.link_index[n] for n in hm.link_names]
    for th in _theta(robot, 4, seed=3):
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


def test_thumb_chain_follows_the_coupling(robot):
    """Eq. 8's thumb chain (2 actuated thumb joints, the IP coupled): directions of the torch kinematics
    and a Jacobian equal to central differences."""
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbChain

    ch = ThumbChain(robot)
    assert ch.joint_names == ["finger11", "finger12"]
    cols = [robot.joint_index[n] for n in ch.joint_names]
    tip = robot.config.fingers["thumb"].tip_frame
    for th in _theta(robot, 5, seed=4):
        d, J = ch.directions(th[cols], jacobian=True)
        P = robot.link_poses_from_theta(torch.as_tensor(th)[None])[0].numpy()
        pts = [P[robot.link_index[l], :3, 3] for l in [*ch.links, tip]]
        ref = np.stack([(b - a) / np.linalg.norm(b - a) for a, b in zip(pts[:-1], pts[1:], strict=True)])
        np.testing.assert_allclose(d[:3], ref, atol=1e-12)
        for k in range(len(cols)):
            e = np.zeros(len(cols))
            e[k] = 1e-6
            fd = (ch.directions(th[cols] + e)[0] - ch.directions(th[cols] - e)[0]) / 2e-6
            np.testing.assert_allclose(J[:, :, k], fd, atol=1e-8)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_initializer_recovers_robot_generated_fingers(robot):
    """App. C on a 'human' built from the robot's own keypoints: the fused fingers' MCP + PIP fit
    (Gauss-Newton on the quadratic PIP law, rest bends removed) returns the robot's MCP angles."""
    from extreme_motion_retargeting.tasks.dexterous.init import (
        LONG_FINGERS,
        GeometricInitializer,
        fused_rest_bends,
        robot_hand_sequence,
    )
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import thumb_joint_indices

    beta = np.degrees(fused_rest_bends(robot))
    assert np.all((beta[:, 0] > 8.0) & (beta[:, 0] < 12.0)) and np.all((beta[:, 1] > 4.0) & (beta[:, 1] < 11.0))
    rng = np.random.default_rng(5)
    th = _theta(robot, 30, seed=5)
    omega = rng.normal(size=(30, 3))
    q = np.c_[rng.normal(scale=0.2, size=(30, 3)), omega, th]
    c = GeometricInitializer(robot, thumb_mode="lstsq").components(robot_hand_sequence(robot, q))
    cols = [robot.flexion_joint_index[f][0] for f in LONG_FINGERS]
    assert np.degrees(np.abs(c["theta_init"][:, cols] - th[:, cols])).max() < 0.6
    idx = thumb_joint_indices(robot)
    np.testing.assert_allclose(c["theta_init"][:, idx], th[:, idx], atol=1e-6)


def test_interaction_mesh_keypoint_map(robot):
    """The keypoints + object mesh map: 21 robot links, the root first, each DIP frame on the chord
    from its PIP to its fingertip."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS

    km = KEYPOINT_MAPS["rp_hand"]
    assert km.links[0] == robot.link_names[0] and all(l in robot.link_index for l in km.links)
    P = robot.link_poses_from_theta(torch.as_tensor(_theta(robot, 1, seed=6)))[0].numpy()
    for k in range(4):
        pip, dip, tip = (P[robot.link_index[km.links[5 + 4 * k + j]], :3, 3] for j in (1, 2, 3))
        u = (dip - pip) @ (tip - pip) / np.sum((tip - pip) ** 2)
        # derive_rp_hand.py writes the frame offsets to 1 um
        assert 0.47 < u < 0.49 and np.linalg.norm(pip + u * (tip - pip) - dip) < 1e-6


# ----------------------------------------------------------------------------- registration


def test_registry_and_task_config():
    """Registered for the dexterous task; the task config is the Dex5-1 one with the RP Hand thumb map,
    fitted on GRAB s1 clips outside the evaluation manifest, and a finger-finger margin the hand can meet (it has no
    finger abduction)."""
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap

    entry = params.ROBOTS["rp_hand"]
    assert entry.kind == "hand" and entry.status == "implemented" and entry.config_path.is_file()
    rp = load_task_config(params.task_config_path("dexterous", "mano", "rp_hand"))
    dex5 = load_task_config(params.task_config_path("dexterous", "mano", "unitree_dex5"))
    thumb = paths.CONFIG_DIR / params.THUMB_MAPS[("mano", "rp_hand")]
    assert rp.objective == dex5.objective.replace(init_thumb_map=thumb.relative_to(paths.REPO_ROOT).as_posix(),
                                                  m_self_mm=2.5)
    assert rp.frax == dex5.frax and rp.default_variant == dex5.default_variant
    m = ThumbAffineMap.load(thumb)
    assert m.joint_names == ["finger11", "finger12"] and m.A.shape == (2, 12)
    from extreme_motion_retargeting.datasets.grab import read_manifest
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        evaluation = set(read_manifest(DEFAULT_MANIFEST))
    assert not set(m.meta["train_clips"]) & evaluation and m.meta["robot"] == "rp_hand"
