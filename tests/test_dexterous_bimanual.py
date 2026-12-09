"""Two hands: the left hand solved mirrored (tasks.dexterous.bimanual, datasets.grab side="left").

The robot mirror against the vendor's left URDF, the hand-hand gap, and (with GRAB s1 and MANO
available) the mirrored left GRAB hand against the left MANO model.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X, swap_hand_labels
from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm, left_from_mirrored

RIGHT_URDF = ASSETS_DIR / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf"
LEFT_URDF = ASSETS_DIR / "robots" / "sharpa_wave" / "left" / "left_sharpa_wave.urdf"


@pytest.mark.skipif(not LEFT_URDF.is_file(), reason="fetch the SHARPA left hand (scripts/setup/fetch_assets.py)")
def test_left_robot_is_the_mirrored_right_robot():
    """FK of the vendor's left URDF at left_from_mirrored(q) equals the right URDF's FK at q,
    reflected by MIRROR_X, for every link."""
    import yourdfpy

    R = yourdfpy.URDF.load(str(RIGHT_URDF), load_meshes=False)
    L = yourdfpy.URDF.load(str(LEFT_URDF), load_meshes=False)
    names = R.actuated_joint_names
    lo = np.array([R.joint_map[j].limit.lower for j in names])
    hi = np.array([R.joint_map[j].limit.upper for j in names])
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.r_[rng.uniform(-0.3, 0.3, 3), Rotation.random(random_state=rng).as_rotvec(), rng.uniform(lo, hi)][None]
        ql = left_from_mirrored(q)[0]
        Tr = np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = Rotation.from_rotvec(q[0, 3:6]).as_matrix(), q[0, :3]
        Tl = np.eye(4)
        Tl[:3, :3], Tl[:3, 3] = Rotation.from_rotvec(ql[3:6]).as_matrix(), ql[:3]
        R.update_cfg(dict(zip(names, q[0, 6:], strict=True)))
        L.update_cfg(dict(zip([n.replace("right_", "left_", 1) for n in names], ql[6:], strict=True)))
        for link in R.link_map:
            if not link.startswith("right_"):
                continue
            pr = (Tr @ R.get_transform(link))[:3, 3] @ MIRROR_X
            pl = (Tl @ L.get_transform(link.replace("right_", "left_", 1)))[:3, 3]
            np.testing.assert_allclose(pl, pr, atol=1e-6)


DEX5_RIGHT = ASSETS_DIR / "robots" / "unitree_dex5_emr" / "Dex5-URDF-R" / "dex5_right_emr.urdf"
DEX5_LEFT = ASSETS_DIR / "robots" / "unitree_dex5_emr" / "Dex5-URDF-L" / "dex5_left_emr.urdf"


@pytest.mark.skipif(not DEX5_LEFT.is_file(), reason="derive the Dex5 hands (scripts/setup/derive_dex5.py)")
def test_dex5_left_robot_is_the_mirrored_right_robot():
    """Dex5-1: FK of the vendor's left URDF at left_from_mirrored(q) equals the right URDF's FK at q
    reflected by MIRROR_X, for every finger link and fingertip (the vendor's two hands differ by up
    to 0.3 mm)."""
    import yourdfpy

    R = yourdfpy.URDF.load(str(DEX5_RIGHT), load_meshes=False)
    L = yourdfpy.URDF.load(str(DEX5_LEFT), load_meshes=False)
    names = R.actuated_joint_names
    lo = np.array([R.joint_map[j].limit.lower for j in names])
    hi = np.array([R.joint_map[j].limit.upper for j in names])
    by_child = {j.child: j.name for j in L.actuated_joints}
    left_names = [by_child[R.joint_map[n].child[:-1] + "L"] for n in names]
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.r_[rng.uniform(-0.3, 0.3, 3), Rotation.random(random_state=rng).as_rotvec(), rng.uniform(lo, hi)][None]
        ql = left_from_mirrored(q, "unitree_dex5", names)[0]
        Tr = np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = Rotation.from_rotvec(q[0, 3:6]).as_matrix(), q[0, :3]
        Tl = np.eye(4)
        Tl[:3, :3], Tl[:3, 3] = Rotation.from_rotvec(ql[3:6]).as_matrix(), ql[:3]
        R.update_cfg(dict(zip(names, q[0, 6:], strict=True)))
        L.update_cfg(dict(zip(left_names, ql[6:], strict=True)))
        for link in [ln for ln in R.link_map if ln.endswith("R") and (ln.startswith("Link_") or "_tip_" in ln)]:
            pr = (Tr @ R.get_transform(link, "base_link00"))[:3, 3] @ MIRROR_X
            pl = (Tl @ L.get_transform(link[:-1] + "L", "base_link00L"))[:3, 3]
            np.testing.assert_allclose(pl, pr, atol=5e-4)


def test_dex5_config_derives():
    """The Dex5-1 config loads; its fingertip caps count as palmar and the thumb's middle link is out
    of the palm test."""
    if not DEX5_RIGHT.is_file():
        pytest.skip("derive the Dex5 hands (scripts/setup/derive_dex5.py)")
    robot = RobotHand.from_config("unitree_dex5", dtype=torch.float64)
    assert robot.n_joints == 20 and len(robot.pad_links) == 16
    assert all(link != "Link_13R" for _, link in robot.palm_finger_pairs)
    g = robot.geometry
    k = list(g.pad_links).index("Link_24R")
    assert g.pad_tactile[k].any() and (g.pad_palmar[k] >= g.pad_tactile[k]).all()


WUJI_RIGHT = ASSETS_DIR / "robots" / "wuji_hand2" / "urdf" / "right.urdf"
WUJI_LEFT = ASSETS_DIR / "robots" / "wuji_hand2" / "urdf" / "left.urdf"


@pytest.mark.skipif(not WUJI_LEFT.is_file(), reason="fetch the Wuji Hand 2.2 assets (scripts/setup/fetch_assets.py)")
def test_wuji_hand2_left_robot_is_the_mirrored_right_robot():
    """Wuji Hand 2.2: FK of the vendor's left URDF at left_from_mirrored(q) equals the right URDF's
    FK at q reflected by MIRROR_X, for every mount, palm, finger link, fingertip and tactile pad."""
    import yourdfpy

    R = yourdfpy.URDF.load(str(WUJI_RIGHT), load_meshes=False)
    L = yourdfpy.URDF.load(str(WUJI_LEFT), load_meshes=False)
    names = R.actuated_joint_names
    lo = np.array([R.joint_map[j].limit.lower for j in names])
    hi = np.array([R.joint_map[j].limit.upper for j in names])
    rng = np.random.default_rng(0)
    for _ in range(3):
        q = np.r_[rng.uniform(-0.3, 0.3, 3), Rotation.random(random_state=rng).as_rotvec(), rng.uniform(lo, hi)][None]
        ql = left_from_mirrored(q, "wuji_hand2", names)[0]
        Tr = np.eye(4)
        Tr[:3, :3], Tr[:3, 3] = Rotation.from_rotvec(q[0, 3:6]).as_matrix(), q[0, :3]
        Tl = np.eye(4)
        Tl[:3, :3], Tl[:3, 3] = Rotation.from_rotvec(ql[3:6]).as_matrix(), ql[:3]
        R.update_cfg(dict(zip(names, q[0, 6:], strict=True)))
        L.update_cfg(dict(zip(["l_" + n[2:] for n in names], ql[6:], strict=True)))
        for link in R.link_map:
            if not link.startswith("r_") or link == "r_wrist_imu_frame":
                continue
            pr = (Tr @ R.get_transform(link))[:3, 3] @ MIRROR_X
            pl = (Tl @ L.get_transform("l_" + link[2:]))[:3, 3]
            np.testing.assert_allclose(pl, pr, atol=1e-5)


def test_wuji_hand2_config_derives():
    """The Wuji Hand 2.2 config loads; its fingertip sensor pads count as palmar and all rest-pose
    finger-finger and palm-finger gaps are positive."""
    if not WUJI_RIGHT.is_file():
        pytest.skip("fetch the Wuji Hand 2.2 assets (scripts/setup/fetch_assets.py)")
    robot = RobotHand.from_config("wuji_hand2", dtype=torch.float64)
    assert robot.n_joints == 20 and len(robot.pad_links) == 16
    g = robot.geometry
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        distal = robot.config.fingers[finger].segment_links["distal"]
        k = list(g.pad_links).index(distal)
        assert g.pad_tactile[k].any() and (g.pad_palmar[k] >= g.pad_tactile[k]).all()
    p0 = robot.link_poses(torch.zeros(1, robot.dof, dtype=torch.float64))
    assert (robot.self_collision_gaps(p0) > 0.0).all()
    assert (robot.palm_finger_gaps(p0) > 0.0).all()


def test_hand_gap_far_and_overlapping():
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    q = np.zeros((2, robot.dof))
    q[0, 0] = 0.4  # right hand at x = +0.4; the left one mirrored at x = -0.4
    gap = hand_gap_mm(robot, q, q)
    assert gap[0] > 400.0
    assert gap[1] < 0.0  # both at the origin: the hands overlap


def test_swap_hand_labels():
    labels = np.array([[0, 21, 22, 26, 41, 55, 40, 16]])
    np.testing.assert_array_equal(swap_hand_labels(labels), [[0, 22, 21, 41, 26, 40, 55, 16]])


def _grab_ok() -> bool:
    try:
        from extreme_motion_retargeting.datasets.grab import resolve_grab_root
        from extreme_motion_retargeting.human.mano import resolve_mano_path

        return (resolve_grab_root(None) / "s1" / "teapot_pass_1.npz").is_file() and resolve_mano_path(None).with_name(
            "MANO_LEFT.pkl"
        ).is_file()
    except Exception:
        return False


@pytest.mark.skipif(not _grab_ok(), reason="needs GRAB s1 and MANO (right and left)")
def test_left_grab_hand_mirrors_the_left_mano_hand():
    import smplx
    import trimesh

    from extreme_motion_retargeting.datasets.grab import load_grab_npz, load_grab_sequence, resolve_grab_root
    from extreme_motion_retargeting.human.mano import resolve_mano_path

    root = resolve_grab_root(None)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        ep = load_grab_sequence(
            "s1/teapot_pass_1.npz", root, hand_template="subject", side="left", contact_hands="both"
        )
        ep_r = load_grab_sequence("s1/teapot_pass_1.npz", root, hand_template="subject", contact_hands="both")
    assert ep.meta["mirrored"] == "x" and ep.meta["source_frames"] == ep_r.meta["source_frames"]
    raw = load_grab_npz(root / "s1" / "teapot_pass_1.npz")
    p = raw["lhand"]["params"]
    idx = np.asarray(ep.meta["source_frames"])[::25]
    vt = np.asarray(trimesh.load(root / raw["lhand"]["vtemp"], process=False).vertices, np.float32)
    left = smplx.MANO(
        model_path=str(resolve_mano_path(None).with_name("MANO_LEFT.pkl")),
        is_rhand=False,
        use_pca=False,
        flat_hand_mean=True,
        v_template=vt,
    )
    n = len(idx)
    v = (
        left(
            betas=torch.zeros(n, 10),
            global_orient=torch.tensor(p["global_orient"][idx]),
            hand_pose=torch.tensor(p["fullpose"][idx]),
            transl=torch.tensor(p["transl"][idx]),
        )
        .vertices.detach()
        .numpy()
    )
    np.testing.assert_allclose(np.asarray(ep.hand.vertices)[::25] @ MIRROR_X, v, atol=1e-5)
    # The mirrored object, reflected back, is the right-hand episode's object.
    P, Pr = ep.object_poses[0], ep_r.object_poses[0]
    a = (np.asarray(ep.object_mesh.vertices) @ P[:3, :3].T + P[:3, 3]) @ MIRROR_X
    b = np.asarray(ep_r.object_mesh.vertices) @ Pr[:3, :3].T + Pr[:3, 3]
    np.testing.assert_allclose(a, b, atol=1e-9)
