"""The HOI robot grid: body {G1, H2} x hands {SHARPA Wave, Dex5-1} on both wrists (robots/hoi_robot.py).

For every composed robot: the body links are the body URDF's, the hand links are the hand URDF's
composed with the mount (the left hand: the mirrored right hand), frax equals MuJoCo, the stock hands
are gone, the sphere set loads, and the evaluator scores a synthetic result. The Dex5 left hand is
also checked against the vendor's left URDF with LEFT_NEGATED_JOINTS negated.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import ASSETS_DIR, DATA_DIR

ROBOTS = ("unitree_g1_sharpa_wave", "unitree_g1_dex5", "unitree_h2_sharpa_wave", "unitree_h2_dex5")
BODY_DOF = {"unitree_g1": 29, "unitree_h2": 31}
HAND_DOF = {"sharpa_wave": 22, "unitree_dex5": 20}
STOCK = {"unitree_g1": ("left_rubber_hand", "right_rubber_hand"), "unitree_h2": ("left_hand_link", "right_hand_link")}
pytestmark = pytest.mark.skipif(
    not (ASSETS_DIR / "robots" / "unitree_h2" / "H2.urdf").is_file()
    or not (ASSETS_DIR / "robots" / "unitree_dex5_emr" / "Dex5-URDF-R" / "dex5_right_emr.urdf").is_file(),
    reason="fetch the robot assets (scripts/setup/fetch_assets.py) and derive Dex5 (scripts/setup/derive_dex5.py)",
)


@pytest.fixture(scope="module", params=ROBOTS)
def robot(request):
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, build_mj_model
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    name = request.param
    hoi = HOIRobotConfig.load(name)
    return name, hoi, load_humanoid(name, spheres="none"), build_mj_model(name)


def _fk(hm, q_body_hand: np.ndarray, base=(0.0, 0.0, 1.0), quat=(1.0, 0, 0, 0)) -> dict[str, np.ndarray]:
    T = np.asarray(hm.robot.joint_to_world_transforms(np.r_[base, quat, q_body_hand]))
    return {lk: T[hm.link_joint_index(lk)] for lk in hm.config.link_names}


def test_layout_and_stock_hands_removed(robot):
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

    name, hoi, hm, m = robot
    body = HumanoidConfig.load(hoi.body)
    nb, nh = BODY_DOF[hoi.body], HAND_DOF[hoi.hand]
    names = hm.joint_names
    assert len(names) == nb + 2 * nh
    assert names[:nb] == body.joint_names
    right, left = hand_joints(name, "right"), hand_joints(name, "left")
    assert names[nb : nb + nh] == right and names[nb + nh :] == left
    assert list(left) == [hoi.left_name(n) for n in right]
    import torch

    from extreme_motion_retargeting.robots import RobotHand

    assert set(right) == set(RobotHand.from_config(hoi.hand, dtype=torch.float64).joint_names)
    urdf = hm.config.urdf_path.read_text(encoding="utf-8")
    assert "/home/" not in urdf
    for stock in STOCK[hoi.body]:
        assert f'"{stock}"' not in urdf
        assert all(m.mesh(i).name != stock for i in range(m.nmesh))
        assert all(m.body(i).name != stock for i in range(m.nbody))


def test_body_links_equal_the_body_urdf(robot):
    """Every body link of the composed robot sits where the body robot alone puts it."""
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    name, hoi, hm, _ = robot
    body = load_humanoid(hoi.body, spheres="none")
    nb = BODY_DOF[hoi.body]
    rng = np.random.default_rng(0)
    for _ in range(3):
        qb = rng.uniform(-0.4, 0.4, nb)
        qh = rng.uniform(0.0, 0.4, len(hm.joint_names) - nb)
        Tc = _fk(hm, np.r_[qb, qh])
        Tb = _fk(body, qb)
        for lk, T in Tb.items():
            if lk in STOCK[hoi.body]:
                continue
            np.testing.assert_allclose(Tc[lk], T, atol=1e-9, err_msg=f"{name} {lk}")


def test_hand_links_equal_the_hand_urdf_with_the_mount(robot):
    """Each hand link = wrist link x mount x the hand URDF's FK of that link (left: the right hand's FK
    reflected in its frames, M T M, with the same joint angles)."""
    import yourdfpy

    name, hoi, hm, _ = robot
    nb, nh = BODY_DOF[hoi.body], HAND_DOF[hoi.hand]
    urdf = yourdfpy.URDF.load(str(hoi.hand_urdf_path()), load_meshes=False)
    palm = hoi.hand_config().palm_link
    M = np.eye(4)
    M[:3, :3] = hoi.hand_mirror
    right = hm.joint_names[nb : nb + nh]
    rng = np.random.default_rng(1)
    for _ in range(2):
        qb = rng.uniform(-0.4, 0.4, nb)
        th = np.array(
            [rng.uniform(max(urdf.joint_map[j].limit.lower, -1), min(urdf.joint_map[j].limit.upper, 1)) for j in right]
        )
        Tc = _fk(hm, np.r_[qb, th, th])
        urdf.update_cfg(dict(zip(right, th, strict=True)))
        for side in ("right", "left"):
            base = Tc[hoi.mount_parent(side)] @ hoi.mount_transform(side)
            for lk in urdf.link_map:
                fk = urdf.get_transform(lk, palm)
                fk = fk if side == "right" else M @ fk @ M
                cl = hoi.hand_name(lk, side)
                if cl not in Tc:  # fixed links: not frax links
                    continue
                np.testing.assert_allclose(Tc[cl], base @ fk, atol=1e-9, err_msg=f"{name} {cl}")


def test_left_hand_is_the_mirrored_right_hand(robot):
    """At the (sagittally symmetric) zero body pose with equal hand angles, T_left = W T_right M for
    every hand link, in frax and in the MuJoCo meshes."""
    import mujoco
    from scipy.spatial import cKDTree

    name, hoi, hm, m = robot
    nb, nh = BODY_DOF[hoi.body], HAND_DOF[hoi.hand]
    W, M = hoi.body_mirror, hoi.hand_mirror
    th = np.random.default_rng(2).uniform(0.0, 0.6, nh)
    q = np.r_[np.zeros(nb), th, th]
    Tc = _fk(hm, q, base=(0.0, 0.0, 1.0))
    right = [lk for lk in _hand_link_names(hoi) if lk in Tc]
    assert len(right) >= nh
    for lk in right:  # the base height (0, 0, 1) is invariant under W
        r, lft = Tc[lk], Tc[hoi.left_name(lk)]
        np.testing.assert_allclose(lft[:3, 3], W @ r[:3, 3], atol=5e-5, err_msg=lk)
        np.testing.assert_allclose(lft[:3, :3], W @ r[:3, :3] @ M, atol=1e-6, err_msg=lk)
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for k, n in enumerate(hm.joint_names):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = q[k]
    mujoco.mj_kinematics(m, d)

    def verts(b):
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not m.geom_contype[g] or m.geom_dataid[g] < 0:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.unique(np.round(np.concatenate(out), 4), axis=0)

    palm = hoi.hand_config().palm_link
    vr = verts(m.body(palm).id) @ W
    vl = verts(m.body(hoi.left_name(palm)).id)
    assert cKDTree(vl).query(vr)[0].max() < 2e-4 and cKDTree(vr).query(vl)[0].max() < 2e-4


def _hand_link_names(hoi):
    from extreme_motion_retargeting.robots.hoi_robot import hand_links

    return hand_links(hoi, "right")


def test_frax_matches_mujoco(robot):
    import mujoco

    name, hoi, hm, m = robot
    d = mujoco.MjData(m)
    names = hm.joint_names
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names])
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    a = m.jnt_qposadr[free]
    rng = np.random.default_rng(3)
    for _ in range(3):
        qj = rng.uniform(lo, hi)
        quat = Rotation.random(random_state=rng).as_quat(scalar_first=True)
        pos = rng.normal(size=3)
        T = np.asarray(hm.robot.joint_to_world_transforms(np.r_[pos, quat, qj]))
        d.qpos[:] = m.qpos0
        d.qpos[a : a + 3], d.qpos[a + 3 : a + 7] = pos, quat
        for n, v in zip(names, qj, strict=True):
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        mujoco.mj_kinematics(m, d)
        for link in hm.config.link_names:
            Tf = T[hm.link_joint_index(link)]
            b = m.body(link).id
            np.testing.assert_allclose(Tf[:3, 3], d.xpos[b], atol=1e-5, err_msg=f"{name} {link}")
            np.testing.assert_allclose(Tf[:3, :3], d.xmat[b].reshape(3, 3), atol=1e-5, err_msg=f"{name} {link}")


def test_dex5_mount_puts_the_connector_on_the_flange():
    """The Dex5 wrist connector centre (bottom face of base_link00) lands on the wrist flange point
    (G1: 41.5 mm along the forearm; H2: the right_hand_link origin), its axis along the forearm."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    flange = {"unitree_g1_dex5": [0.0415, 0.0, 0.0], "unitree_h2_dex5": [0.05824125, 0.0, -0.00017221]}
    for name, p in flange.items():
        A = HOIRobotConfig.load(name).mount_transform("right")
        np.testing.assert_allclose(A[:3, :3] @ [-0.023, -0.0398, -0.01365] + A[:3, 3], p, atol=1e-9)
        np.testing.assert_allclose(A[:3, :3] @ [0, 1, 0], [1, 0, 0], atol=1e-12)  # finger axis along the forearm
        np.testing.assert_allclose(A[:3, :3] @ [0, 0, 1], [0, 1, 0], atol=1e-12)  # palmar normal medial (+y)


@pytest.mark.parametrize("name", ["unitree_g1_dex5", "unitree_h2_dex5"])
def test_dex5_left_hand_against_the_vendor_left_urdf(name):
    """The composed left Dex5 at angles theta equals the vendor's left URDF at theta with
    LEFT_NEGATED_JOINTS negated (link origins; the vendor's two hands differ by up to 0.3 mm)."""
    import yourdfpy

    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.dexterous.bimanual import LEFT_NEGATED_JOINTS

    left_urdf = ASSETS_DIR / "robots" / "unitree_dex5_emr" / "Dex5-URDF-L" / "dex5_left_emr.urdf"
    if not left_urdf.is_file():
        pytest.skip("derive the Dex5 hands (scripts/setup/derive_dex5.py)")
    hoi = HOIRobotConfig.load(name)
    hm = load_humanoid(name, spheres="none")
    nb, nh = BODY_DOF[hoi.body], HAND_DOF[hoi.hand]
    right = hm.joint_names[nb : nb + nh]
    L = yourdfpy.URDF.load(str(left_urdf), load_meshes=False)
    R = yourdfpy.URDF.load(str(hoi.hand_urdf_path()), load_meshes=False)
    by_child = {j.child: j.name for j in L.actuated_joints}
    vendor_name = {n: by_child[R.joint_map[n].child[:-1] + "L"] for n in right}  # the vendor's left names
    rng = np.random.default_rng(4)
    th = np.array(
        [rng.uniform(max(R.joint_map[j].limit.lower, -1.0), min(R.joint_map[j].limit.upper, 1.0)) for j in right]
    )
    Tc = _fk(hm, np.r_[np.zeros(nb), th, th])
    vendor = {
        vendor_name[n]: (-v if n in LEFT_NEGATED_JOINTS["unitree_dex5"] else v) for n, v in zip(right, th, strict=True)
    }
    L.update_cfg(vendor)
    base = Tc[hoi.mount_parent("left")] @ hoi.mount_transform("left")  # the left palm frame (fixed: no frax link)
    checked = 0
    for lk in [x for x in Tc if x.startswith("left_Link_")]:
        vl = lk[len("left_") : -1] + "L"
        p = (base @ L.get_transform(vl, "base_link00L"))[:3, 3] if "base_link00L" in L.link_map else None
        if p is None:
            pytest.skip("vendor left base link has another name")
        np.testing.assert_allclose(Tc[lk][:3, 3], p, atol=5e-4, err_msg=lk)
        checked += 1
    assert checked == 20


def test_sphere_sets_load():
    pytest.importorskip("yaml")
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid

    for name in ROBOTS:
        cfg = HumanoidConfig.load(name)
        pairs = cfg.pairs_for()
        assert len(pairs) > 1500, name
        hm = load_humanoid(name)
        assert hm.spheres == "fitted" and len(hm.sphere_links()) > 700, name


GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
@pytest.mark.parametrize("name", ROBOTS[1:])
def test_evaluator_scores_every_robot(name):
    """A robot standing still at its zero pose next to the human's object path: the evaluator runs
    (contact, dexterous rows with the robot's hand maps, body, feet, head) and the numbers are sane."""
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.datasets.grab_hoi import load_grab_hoi
    from extreme_motion_retargeting.eval.hoi import build_context, evaluate_result
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
    from extreme_motion_retargeting.tasks.hoi import HOIResult

    clip = load_grab_hoi("s1/cup_drink_1", max_frames=12)
    T = clip.num_frames
    cfg = HumanoidConfig.load(name)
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
    assert ctx.head_geom is not None and (ctx.sample_kind == 1).any() and (ctx.sample_kind == 2).any()
    row = evaluate_result(res, clip, ctx, f1=False)
    assert row["robot"] == name and row["hands_obj_frames_gt5"] == 0 and row["acc_rms"] == 0.0
    assert row["floor_max"] < 2.0 and row["jump_frames"] == 0 and row["limit_viol_frames"] == 0
    assert row["self_body_max"] == 0.0 and row["hand_body_max"] < 1.0
    assert row["right_e_dir"] is not None and row["right_contact5"] in (None, 0.0)
    assert 0.5 < row["s"] < 1.2 and row["foot_float"] is not None and row["foot_float"] < 3.0
    assert set(np.unique(ctx.sample_parts)) == {0, 1, 2, 3, 4, 5}


def test_velocity_limit_zero_means_not_given(tmp_path):
    """A URDF ``velocity="0"`` (or negative) is "not given", like a missing one: no limit (inf)."""
    from extreme_motion_retargeting.eval.robot_model import velocity_limits_from_urdf

    joints = {
        "a": '<limit lower="-1" upper="1" effort="1" velocity="2.5"/>',
        "b": '<limit lower="-1" upper="1" effort="0" velocity="0"/>',
        "c": '<limit lower="-1" upper="1" effort="1" velocity="-3"/>',
        "d": '<limit lower="-1" upper="1" effort="1"/>',
        "e": "",
    }
    body = "".join(
        f'<joint name="{n}" type="revolute"><parent link="p"/><child link="c{n}"/>{lim}</joint>'
        for n, lim in joints.items()
    )
    urdf = tmp_path / "r.urdf"
    links = "".join(f'<link name="c{n}"/>' for n in joints)
    urdf.write_text(f'<robot name="r"><link name="p"/>{links}{body}</robot>', encoding="utf-8")
    v = velocity_limits_from_urdf(urdf, ("a", "b", "c", "d", "e", "absent"))
    assert v[0] == 2.5 and np.isinf(v[1:]).all()


@pytest.mark.parametrize("name", [r for r in ROBOTS if r.endswith("dex5")])
def test_dex5_unset_velocity_limits_are_not_limits(name):
    """The vendor Dex5-1 URDF writes velocity="0" on Roll_41R / Roll_51R: the evaluator reads no limit
    there (inf) instead of flagging every frame that moves them; every other joint keeps its positive limit."""
    from extreme_motion_retargeting.eval.robot_model import velocity_limits_from_urdf
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

    cfg = HumanoidConfig.load(name)
    v = velocity_limits_from_urdf(cfg.urdf_path, cfg.joint_names)
    unset = {n for n, x in zip(cfg.joint_names, v, strict=True) if np.isinf(x)}
    assert unset == {f"{p}Roll_{k}1R" for p in ("", "left_") for k in (4, 5)}
    assert (v[np.isfinite(v)] > 0).all()
