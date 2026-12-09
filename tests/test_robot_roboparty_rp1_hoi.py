"""RoboParty RP1 with an RP Hand on each wrist (``roboparty_rp1_rp_hand``, robots/hoi_robot.py).

The composed robot is the vendor's ``rp1_hand.urdf``: the RP1 body, the DH116S right hand and the
vendor's own left hand (``left_hand``), each at the vendor's mount, under the vendor's ``rh_`` /
``lh_`` names. Every hand has 6 actuated joints and 5 followers moved by the vendor MJCF's quadratic
laws (``rp_hand.json`` ``joint_coupling``), which replace the URDF's linear ``<mimic>``.

Checked here: the joint layout (7 + 28 body + 2 x 11 hand joints), the mounts, frax and MuJoCo FK
against ``rp1_hand.urdf`` (followers by the quadratic laws) at the zero pose and at random poses, the
fingertip frames, the quadratic equality constraints of the MuJoCo model, the follower helper (a
no-op for SHARPA Wave and Dex5-1), the sphere set, the HOI settings, the evaluator on a still robot
and, with GRAB, ``hand_first`` on a short clip (followers on their laws in ``HOIResult.q``).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import params
from extreme_motion_retargeting.paths import ASSETS_DIR, DATA_DIR

ROBOT = "roboparty_rp1_rp_hand"
VENDOR = ASSETS_DIR / "robots" / "roboparty_rp1" / "urdf" / "rp1_hand.urdf"
HAND_URDF = {
    "right": ASSETS_DIR / "robots" / "rp_hand_emr" / "DH116S-R000-A1" / "rp_hand_right_emr.urdf",
    "left": ASSETS_DIR / "robots" / "rp_hand_emr" / "DH116S-L000-A1" / "rp_hand_left_emr.urdf",
}
PREFIX = {"right": "rh_", "left": "lh_"}
FOLLOWERS = ("finger13", "finger22", "finger32", "finger42", "finger52")
GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "mug_pass_1.npz"
pytestmark = pytest.mark.skipif(
    not VENDOR.is_file() or not all(p.is_file() for p in HAND_URDF.values()),
    reason="fetch the RP1 / RP Hand assets (scripts/setup/fetch_assets.py) and derive the RP Hand "
    "(scripts/setup/derive_rp_hand.py)",
)


@pytest.fixture(scope="module")
def models():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, build_mj_model
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return HOIRobotConfig.load(ROBOT), load_humanoid(ROBOT, spheres="none"), build_mj_model(ROBOT)


@pytest.fixture(scope="module")
def vendor():
    """``rp1_hand.urdf`` as a kinematic tree whose ten followers move by the quadratic laws."""
    import torch

    from extreme_motion_retargeting.robots.config import JointCoupling, RobotConfig
    from extreme_motion_retargeting.robots.urdf_fk import KinematicTree

    laws = RobotConfig.load("rp_hand").joint_coupling
    coupling = {
        f"{p}{j}": JointCoupling(f"{p}{c.source}", c.polycoef) for p in PREFIX.values() for j, c in laws.items()
    }
    return KinematicTree.from_urdf(VENDOR, dtype=torch.float64, coupling=coupling)


def _vendor_pose(tree, theta: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Link poses ``[L, 4, 4]`` (base_link frame) and every moving joint's angle at actuated angles ``theta``."""
    import torch

    th = torch.as_tensor(theta, dtype=torch.float64)[None]
    values = tree.joint_values(th).numpy()[0]
    return tree.forward(th).numpy()[0], {
        j.name: float(values[k]) for k, j in enumerate(tree.joints) if j.type != "fixed"
    }


def _thetas(tree) -> list[np.ndarray]:
    """The zero pose, three random poses within the (follower-limited) ranges and every joint at its upper limit."""
    rng = np.random.default_rng(0)
    lo, hi = tree.lower.numpy(), tree.upper.numpy()
    return [np.zeros(tree.num_joints)] + [rng.uniform(lo, hi) for _ in range(3)] + [hi.copy()]


def _origin(joint: ET.Element) -> np.ndarray:
    o = joint.find("origin")
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in o.get("rpy").split()]).as_matrix()
    T[:3, 3] = [float(x) for x in o.get("xyz").split()]
    return T


def _tips() -> dict[str, tuple[str, np.ndarray]]:
    """Fingertip and DIP frames (the derived hand URDFs' fixed joints) -> (vendor link, offset in that link)."""
    tips = {}
    for side, path in HAND_URDF.items():
        for j in ET.parse(path).getroot().iter("joint"):
            child = j.find("child").get("link")
            if j.get("type") == "fixed" and ("_tip_" in child or "_dip_" in child):
                tips[PREFIX[side] + child] = (PREFIX[side] + j.find("parent").get("link"), _origin(j)[:3, 3])
    return tips


def _set_qpos(m, d, names, q, base=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    import mujoco

    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    a = m.jnt_qposadr[free]
    d.qpos[:] = m.qpos0
    d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = base, quat
    for n, v in zip(names, q, strict=True):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = v


# ----------------------------------------------------------------------------- registry and layout
def test_registry_and_joint_layout(models):
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
    from extreme_motion_retargeting.tasks.hoi import DECOUPLED_ROBOTS, HOI_ROBOTS

    hoi, hm, m = models
    assert params.ROBOTS[ROBOT].status == "implemented" and params.ROBOTS[ROBOT].config_path.is_file()
    assert ROBOT in HOI_ROBOTS and ROBOT in DECOUPLED_ROBOTS
    assert (hoi.body, hoi.hand, hoi.own_left()) == ("roboparty_rp1", "rp_hand", True)
    body = HumanoidConfig.load("roboparty_rp1").joint_names
    right, left = hand_joints(ROBOT, "right"), hand_joints(ROBOT, "left")
    assert len(body) == 28 and len(right) == len(left) == 11
    assert hm.joint_names == body + right + left
    assert right == tuple(
        f"rh_{n}"
        for n in (
            "finger11",
            "finger12",
            "finger13",
            "finger21",
            "finger22",
            "finger31",
            "finger32",
            "finger41",
            "finger42",
            "finger51",
            "finger52",
        )
    )
    assert left == tuple("lh_" + n[3:] for n in right)
    # the vendor's own names: every moving joint of rp1_hand.urdf, nothing else
    root = ET.parse(VENDOR).getroot()
    assert set(hm.joint_names) == {j.get("name") for j in root.iter("joint") if j.get("type") != "fixed"}
    assert m.nq == 7 + 50 and m.njnt == 1 + 50
    text = hm.config.urdf_path.read_text()
    assert "/home/" not in text and "/tmp/" not in text
    assert all(not str(v).startswith("/") for v in (hoi.left_urdf, hoi.hand_config().urdf))


def test_mounts_are_the_vendor_mounts(models):
    """``hand_mount`` and ``left_hand.mount`` are rp1_hand.urdf's rh_hand_mount / lh_hand_mount (its rpy is
    (pi, -pi/2, 0) rounded to 8 decimals: 4e-9 rad), on the wrist pitch links."""
    hoi, _, _ = models
    joints = {j.get("name"): j for j in ET.parse(VENDOR).getroot().iter("joint")}
    for side, p in PREFIX.items():
        j = joints[f"{p}hand_mount"]
        assert j.find("parent").get("link") == hoi.mount_parent(side) == f"{side}_wrist_pitch_link"
        assert j.find("child").get("link") == hoi.hand_name(hoi.hand_config().palm_link, side) == f"{p}base_link"
        np.testing.assert_allclose(hoi.mount_transform(side), _origin(j), atol=1e-8)
    # the mirrored right mount would not be the vendor's left one (0.11 / 0.34 mm off in y / z)
    W, M = np.eye(4), np.eye(4)
    W[:3, :3], M[:3, :3] = hoi.body_mirror, hoi.hand_mirror
    off = (W @ hoi.mount_transform("right") @ M)[:3, 3] - hoi.mount_transform("left")[:3, 3]
    np.testing.assert_allclose(off, [0.0, 0.00011, 0.00034], atol=1e-9)


# ----------------------------------------------------------------------------- kinematics
def test_fk_matches_the_vendor_urdf(models, vendor):
    """Every link of the frax model and every body of the MuJoCo model (fixed links, fingertip and DIP
    frames included) where rp1_hand.urdf puts it, the ten followers moved by the quadratic laws."""
    import mujoco

    hoi, hm, m = models
    d = mujoco.MjData(m)
    names = list(hm.joint_names)
    tips = _tips()
    assert len(tips) == 2 * 9
    for theta in _thetas(vendor):
        P, angle = _vendor_pose(vendor, theta)
        q = np.array([angle[n] for n in names])
        T = np.asarray(hm.robot.joint_to_world_transforms(np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q]))
        for link in hm.config.link_names:
            np.testing.assert_allclose(
                T[hm.link_joint_index(link)], P[vendor.link_index[link]], atol=1e-8, err_msg=link
            )
        _set_qpos(m, d, names, q)
        mujoco.mj_kinematics(m, d)
        for link, i in vendor.link_index.items():
            if link == "base_link":
                continue
            b = m.body(link).id
            np.testing.assert_allclose(d.xpos[b], P[i, :3, 3], atol=1e-8, err_msg=link)
            np.testing.assert_allclose(d.xmat[b].reshape(3, 3), P[i, :3, :3], atol=1e-8, err_msg=link)
        for tip, (parent, off) in tips.items():
            Pp = P[vendor.link_index[parent]]
            np.testing.assert_allclose(d.xpos[m.body(tip).id], Pp[:3, :3] @ off + Pp[:3, 3], atol=1e-8, err_msg=tip)


def test_linear_mimic_would_misplace_the_fingertips(vendor):
    """Why the laws matter: rp1_hand.urdf's own linear <mimic> puts the fingertips up to 2.4 cm away from
    the quadratic laws at random poses (the same c0, c1; the x^2 term dropped)."""
    import torch

    from extreme_motion_retargeting.robots.urdf_fk import KinematicTree

    linear = KinematicTree.from_urdf(VENDOR, dtype=torch.float64)
    tips = {k: v for k, v in _tips().items() if "_tip_" in k}
    assert len(tips) == 2 * 5
    worst = 0.0
    for theta in _thetas(vendor)[1:]:
        P, _ = _vendor_pose(vendor, theta)
        L = linear.forward(torch.as_tensor(theta)[None]).numpy()[0]
        for parent, off in tips.values():
            i = vendor.link_index[parent]
            worst = max(
                worst, float(np.linalg.norm(P[i, :3, :3] @ off + P[i, :3, 3] - L[i, :3, :3] @ off - L[i, :3, 3]))
            )
    assert 0.015 < worst < 0.03


def test_mujoco_carries_the_quadratic_laws(models, vendor):
    """The model's joint equalities are rp_hand.json's polynomials (not the URDF's linear mimic) on both
    hands, and a pose whose followers are set by :func:`follower_value` satisfies them exactly."""
    import mujoco
    import torch

    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers

    hoi, hm, m = models
    laws = hoi.hand_config().joint_coupling
    assert m.neq == 10
    found = set()
    for i in range(m.neq):
        assert m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
        j1, j2 = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, k) for k in (m.eq_obj1id[i], m.eq_obj2id[i]))
        p, follower = j1[:3], j1[3:]
        c = laws[follower]
        assert j2 == p + c.source and p in PREFIX.values()
        np.testing.assert_array_equal(m.eq_data[i, :5], np.r_[c.polycoef, np.zeros(5 - len(c.polycoef))])
        found.add(j1)
    assert found == {p + f for p in PREFIX.values() for f in FOLLOWERS}
    hand = RobotHand.from_config("rp_hand", dtype=torch.float64)
    rng = np.random.default_rng(4)
    names = list(hm.joint_names)
    q = np.zeros(len(names))
    for side in PREFIX:
        th = rng.uniform(hand.q_lower.numpy(), hand.q_upper.numpy())
        for k, n in enumerate(hand.joint_names):
            q[names.index(hoi.hand_name(n, side))] = th[k]
        for n, k, coef in hand_followers(hand):
            q[names.index(hoi.hand_name(n, side))] = follower_value(coef, th[k])
    d = mujoco.MjData(m)
    _set_qpos(m, d, names, q, base=(0.0, 0.0, 1.0))
    mujoco.mj_forward(m, d)
    eq = d.efc_type[: d.nefc] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    assert eq.sum() == 10 and np.abs(d.efc_pos[: d.nefc][eq]).max() < 1e-12


def test_followers_are_a_no_op_for_hands_without_them():
    """:func:`hand_followers`: RP Hand's five followers with the config's laws; none for SHARPA Wave and
    Dex5-1 (their HOI paths are unchanged), whose HOI hand joints are exactly their actuated joints."""
    import torch

    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_followers, hand_joints

    rp = RobotHand.from_config("rp_hand", dtype=torch.float64)
    laws = rp.config.joint_coupling
    got = hand_followers(rp)
    assert sorted(n for n, _, _ in got) == list(FOLLOWERS)
    for n, k, coef in got:
        assert rp.joint_names[k] == laws[n].source and coef == laws[n].polycoef
    for name in ("unitree_g1_sharpa_wave", "unitree_g1_dex5", "unitree_h2_sharpa_wave", "unitree_h2_dex5"):
        hoi = HOIRobotConfig.load(name)
        if not hoi.hand_urdf_path().is_file():
            continue
        hand = RobotHand.from_config(hoi.hand, dtype=torch.float64)
        assert hand_followers(hand) == ()
        assert (hoi.rename_right, hoi.left_urdf, hoi.left_mount) == ((), None, None)
        for side in ("right", "left"):
            assert hand_joints(hoi, side) == tuple(hoi.hand_name(n, side) for n in hand.joint_names)


def test_frax_matches_mujoco(models):
    import mujoco

    _, hm, m = models
    d = mujoco.MjData(m)
    names = hm.joint_names
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names])
    rng = np.random.default_rng(3)
    for _ in range(3):
        qj = rng.uniform(lo, hi)
        quat = Rotation.random(random_state=rng).as_quat(scalar_first=True)
        pos = rng.normal(size=3)
        T = np.asarray(hm.robot.joint_to_world_transforms(np.r_[pos, quat, qj]))
        _set_qpos(m, d, names, qj, base=pos, quat=quat)
        mujoco.mj_kinematics(m, d)
        for link in hm.config.link_names:
            Tf = T[hm.link_joint_index(link)]
            b = m.body(link).id
            np.testing.assert_allclose(Tf[:3, 3], d.xpos[b], atol=1e-9, err_msg=link)
            np.testing.assert_allclose(Tf[:3, :3], d.xmat[b].reshape(3, 3), atol=1e-9, err_msg=link)


def test_palm_collision_is_split_into_slabs(models):
    """The palm's non-convex collision mesh (a union of 5 mm z-slab hulls) is one geom per slab on each
    hand, so MuJoCo's convex hulls do not fill the palm."""
    _, _, m = models
    for p in PREFIX.values():
        b = m.body(f"{p}base_link").id
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]
        assert len(geoms) > 10
        assert all(m.mesh(m.geom_dataid[g]).name.startswith(f"{p}base_link") for g in geoms)


def test_visual_meshes_and_pelvis_geometry():
    """rp1.urdf and the RP Hand URDFs carry no ``discardvisual="false"``: the composed model still keeps their
    visual meshes (the renderer draws them), and the evaluator adds the pelvis's visual meshes (base_link has
    no collision geometry) as RP1's own evaluation config does (``visual_supplement``)."""
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    hoi = MjRobotModel(ROBOT)
    body = MjRobotModel("roboparty_rp1")
    m = hoi.model

    def bodies(model, geoms):
        return {model.body(int(model.geom_bodyid[g])).name for g in geoms}

    assert {
        "base_link",
        "waist_yaw_link",
        "rh_base_link",
        "lh_base_link",
        "rh_finger53_link",
        "lh_finger53_link",
    } <= bodies(m, hoi.visual_geoms)
    assert bodies(m, hoi.geoms.supplement) == bodies(body.model, body.geoms.supplement) == {"base_link"}
    assert len(hoi.geoms.supplement) == len(body.geoms.supplement)


# ----------------------------------------------------------------------------- spheres and HOI settings
def test_sphere_set_loads():
    pytest.importorskip("yaml")
    from extreme_motion_retargeting.robots.hoi_robot import hand_links
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid

    cfg = HumanoidConfig.load(ROBOT)
    assert cfg.sphere_source() == "config:robots/collision/roboparty_rp1_rp_hand.yml"
    body_pairs = HumanoidConfig.load("roboparty_rp1").pairs_for()
    pairs = cfg.pairs_for()
    assert set(body_pairs) <= set(pairs) and len(pairs) > len(body_pairs) + 500
    hm = load_humanoid(ROBOT)
    assert hm.spheres == "fitted" and len(hm.sphere_links()) > 600
    for side in PREFIX:
        links = set(hand_links(ROBOT, side)) | {f"{side}_wrist_pitch_link"}
        assert sum(1 for a, b in pairs if a in links or b in links) > 300


def test_hoi_settings():
    import dataclasses

    from extreme_motion_retargeting.tasks.hoi.config import (
        DEFAULTS,
        HOI_BODY_SELF_COLLISION,
        load_body_config,
        robot_settings,
        torso_link,
    )
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    assert robot_settings(ROBOT) == {"hand": "rp_hand", "body_config": "smplx_to_roboparty_rp1"}
    lcfg = load_body_config("smplx_to_roboparty_rp1")
    assert lcfg.floor.body_points is None and lcfg.self_collision.selection == "links"
    assert dataclasses.asdict(lcfg.self_collision) == {
        **dataclasses.asdict(type(lcfg.self_collision)()),
        **HOI_BODY_SELF_COLLISION["roboparty_rp1"],
    }
    assert torso_link(lcfg) == "waist_yaw_link"
    assert [f.robot for f in lcfg.frames if f.human == "pelvis"] == ["base_link"]  # pelvis_pos_weight's frame
    m = HOIPipeline(ROBOT)
    assert {k: v for k, v in m.config.items() if k not in ("hand", "body_config")} == {
        k: v for k, v in DEFAULTS.items() if k not in ("hand", "body_config")
    }


def test_decoupled_takes_the_robots_body_and_hand():
    """``decoupled`` on RP1 solves RP1's body and the RP Hand; on G1 + SHARPA Wave its settings are its DEFAULTS
    as before; the other robots are still refused."""
    from extreme_motion_retargeting.tasks.hoi import DEFAULT_ROBOT, DECOUPLED_ROBOTS, HOIRetargeter
    from extreme_motion_retargeting.tasks.hoi.decoupled import DEFAULTS, DecoupledMethod

    assert DECOUPLED_ROBOTS == (DEFAULT_ROBOT, ROBOT)
    assert DecoupledMethod(DEFAULT_ROBOT).config == DEFAULTS
    m = DecoupledMethod(ROBOT)
    assert {k: v for k, v in m.config.items() if k not in ("body_robot", "hand")} == {
        k: v for k, v in DEFAULTS.items() if k not in ("body_robot", "hand")
    }
    assert (m.config["body_robot"], m.config["hand"]) == ("roboparty_rp1", "rp_hand")
    assert m.config.get("object_parts") is None
    clip = type("Clip", (), {"human_model": "smplx"})()
    for robot in ("unitree_g1_dex5", "unitree_h2_sharpa_wave", "unitree_h2_dex5"):
        with pytest.raises(NotImplementedError, match="decoupled"):
            HOIRetargeter(robot, method="decoupled").retarget(clip)


@pytest.mark.skipif(
    not (DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz").is_file(),
    reason="GRAB s1 is not available",
)
def test_evaluator_scores_a_still_robot():
    """RP1 standing at its zero pose next to the human's object path: the evaluator runs with the RP Hand's
    finger parts, the followers counted as hand joints (28 body joints), and no head geom (RP1 has none)."""
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.datasets.grab_hoi import load_grab_hoi
    from extreme_motion_retargeting.eval.hoi import build_context, evaluate_result
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
    from extreme_motion_retargeting.tasks.hoi import HOIResult

    clip = load_grab_hoi("s1/cup_drink_1", max_frames=12)
    T = clip.num_frames
    cfg = HumanoidConfig.load(ROBOT)
    q = np.zeros((T, 7 + len(cfg.joint_names)))
    q[:, 2], q[:, 3] = cfg.default_base_height, 1.0
    q[:, :2] = clip.object_poses[:, :2, 3] - np.array([1.5, 0.0])
    res = HOIResult(
        robot=cfg.name,
        method="still",
        clip=clip.name,
        fps=30.0,
        q=q,
        joint_names=list(cfg.joint_names),
        object_poses=clip.object_poses,
        timing={"solve_s": 0.1, "frames": T},
    )
    ctx = build_context(cfg.name)
    assert ctx.head_geom is None and (ctx.sample_kind == 1).any() and (ctx.sample_kind == 2).any()
    row = evaluate_result(res, clip, ctx, f1=False)
    assert row["robot"] == ROBOT and row["hands_obj_frames_gt5"] == 0 and row["acc_rms"] == 0.0
    assert row["floor_max"] < 2.0 and row["jump_frames"] == 0 and row["limit_viol_frames"] == 0
    assert row["self_body_max"] == 0.0 and row["hand_body_max"] < 1.0
    assert row["right_e_dir"] is not None and 0.5 < row["s"] < 1.2
    assert set(np.unique(ctx.sample_parts)) == {0, 1, 2, 3, 4, 5}


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_hand_first_short_clip():
    """20 frames of mug_pass_1 (floating palms from the dexterous initializer, so no hand solve is compiled):
    q is 7 + 50, finite and within the limits, the actuated fingers are the floating solution's (a coupled source
    clipped to the hand's coupled range) and every follower sits on its quadratic law."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    clip = load_hoi_clip("grab:s1/mug_pass_1@132-794", max_frames=20)
    m = HOIPipeline(ROBOT)
    m._setup()
    init = DexterousSetup(m._hand, SolverConfig()).initializer
    floating = {s: np.asarray(init.initialize(clip.dexterous[s].hand), dtype=np.float64) for s in SIDES}
    res = m.retarget(clip, floating=floating)
    names = list(res.joint_names)
    assert res.q.shape == (clip.num_frames, 7 + 50) and np.isfinite(res.q).all()
    lo, hi = m.body.loco.q_min, m.body.loco.q_max
    assert np.all(res.q[:, 7:] >= lo - 1e-9) and np.all(res.q[:, 7:] <= hi + 1e-9)
    for side in SIDES:
        theta = floating[side][:, 6:]
        coupled = {k for _, k, _ in hand_followers(m._hand)}
        lo_h, hi_h = m._hand.q_lower.numpy(), m._hand.q_upper.numpy()
        for k, n in enumerate(m._hand.joint_names):
            i = names.index(m.hoi_cfg.hand_name(n, side))
            want = np.clip(theta[:, k], lo_h[k], hi_h[k]) if k in coupled else theta[:, k]
            np.testing.assert_allclose(res.q[:, 7 + i], np.clip(want, lo[i], hi[i]), atol=1e-12)
        lo_h, hi_h = m._hand.q_lower.numpy(), m._hand.q_upper.numpy()
        for n, k, coef in hand_followers(m._hand):
            i = names.index(m.hoi_cfg.hand_name(n, side))
            src = res.q[:, 7 + names.index(m.hoi_cfg.hand_name(m._hand.joint_names[k], side))]
            # a coupled source stays in the hand's coupled range (where its law keeps the follower in range)
            assert np.all(src >= lo_h[k] - 1e-12) and np.all(src <= hi_h[k] + 1e-12)
            # on its law up to the clip into the joint range (a source at its lower end puts the law ~1e-10 rad
            # below the follower's 0)
            np.testing.assert_allclose(res.q[:, 7 + i], follower_value(coef, src), atol=1e-9)
        assert res.diagnostics[f"{side}_palm_err_mm_all_p50"] < 50.0
