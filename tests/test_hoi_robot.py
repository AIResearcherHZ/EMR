"""The HOI robot (robots/hoi_robot.py): G1 + SHARPA Wave on both wrists.

frax and MuJoCo agree on every link; the left hand is the mirror image of the right one; the
mount is the configured ``hand_mount`` transform; the sphere set and its pairs load.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import ASSETS_DIR

ROBOT = "unitree_g1_sharpa_wave"
pytestmark = pytest.mark.skipif(
    not (ASSETS_DIR / "robots" / "unitree_g1" / "g1_29dof_rev_1_0.xml").is_file()
    or not (ASSETS_DIR / "robots" / "sharpa_wave" / "right_sharpa_wave.urdf").is_file(),
    reason="fetch the G1 and SHARPA Wave assets (scripts/setup/fetch_assets.py)",
)


@pytest.fixture(scope="module")
def models():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.robots.hoi_robot import build_mj_model
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid(ROBOT, spheres="none"), build_mj_model(ROBOT)


def test_config_and_joint_layout(models):
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_joints
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

    hm, _ = models
    cfg = HumanoidConfig.load(ROBOT)
    g1 = HumanoidConfig.load("unitree_g1")
    assert cfg.urdf.startswith("cache:") and cfg.urdf_path.is_file()
    names = hm.joint_names
    assert len(names) == 29 + 22 + 22
    assert names[:29] == g1.joint_names
    assert names[29:51] == hand_joints(ROBOT, "right") and names[51:] == hand_joints(ROBOT, "left")
    assert all(n.startswith("left_") for n in names[51:])
    hoi = HOIRobotConfig.load(ROBOT)
    np.testing.assert_allclose(hoi.mount_transform("right")[:3, 3], [0.0415, 0, 0])
    assert not cfg.urdf_path.read_text(encoding="utf-8").count("/home/")


def test_frax_matches_mujoco(models):
    import mujoco

    hm, m = models
    d = mujoco.MjData(m)
    names = hm.joint_names
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in names])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in names])
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
    a = m.jnt_qposadr[free]
    rng = np.random.default_rng(0)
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
            np.testing.assert_allclose(Tf[:3, 3], d.xpos[b], atol=1e-5, err_msg=link)
            np.testing.assert_allclose(Tf[:3, :3], d.xmat[b].reshape(3, 3), atol=1e-5, err_msg=link)


def test_left_hand_is_the_mirrored_right_hand(models):
    """At a sagittally mirrored body pose with equal hand joint angles, every left hand link is the
    right one reflected: T_left = W T_right M."""
    import mujoco

    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    hm, m = models
    hoi = HOIRobotConfig.load(ROBOT)
    W, M = hoi.body_mirror, hoi.hand_mirror
    rng = np.random.default_rng(1)
    names = hm.joint_names
    theta = rng.uniform(0.0, 0.6, 22)
    q = np.zeros(len(names))
    q[29:51] = theta
    q[51:] = theta
    T = np.asarray(hm.robot.joint_to_world_transforms(np.r_[0, 0, 0.8, 1, 0, 0, 0, q]))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for k, n in enumerate(names):
        d.qpos[m.jnt_qposadr[m.joint(n).id]] = q[k]
    mujoco.mj_kinematics(m, d)
    for link in hm.config.link_names:
        if not link.startswith("right_") or link.startswith("right_wrist") or "_" not in link[6:]:
            continue
        if link.replace("right_", "", 1).split("_")[0] in ("hip", "knee", "ankle", "shoulder", "elbow"):
            continue
        r, lft = T[hm.link_joint_index(link)], T[hm.link_joint_index("left_" + link[6:])]
        np.testing.assert_allclose(lft[:3, 3], W @ r[:3, 3], atol=5e-5, err_msg=link)  # G1 is symmetric to 1e-5 m
        np.testing.assert_allclose(lft[:3, :3], W @ r[:3, :3] @ M, atol=1e-6, err_msg=link)

    # the mirrored meshes: the left palm's collision vertices are the right ones reflected
    def verts(b):
        out = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or not m.geom_contype[g] or m.geom_dataid[g] < 0:
                continue
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append(d.geom_xpos[g] + v @ d.geom_xmat[g].reshape(3, 3).T)
        return np.unique(np.round(np.concatenate(out), 4), axis=0)

    vr = verts(m.body("right_hand_C_MC").id) @ W
    vl = verts(m.body("left_hand_C_MC").id)
    from scipy.spatial import cKDTree

    assert cKDTree(vl).query(vr)[0].max() < 2e-4 and cKDTree(vr).query(vl)[0].max() < 2e-4


def test_sphere_set_loads():
    pytest.importorskip("yaml")
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, load_humanoid

    cfg = HumanoidConfig.load(ROBOT)
    pairs = cfg.pairs_for()
    hand_body = [p for p in pairs if any("index" in x or "thumb" in x for x in p)]
    hand_hand = [
        p for p in pairs if any(x.startswith("left_index") for x in p) and any(x.startswith("right_") for x in p)
    ]
    assert len(pairs) > 374 and hand_body and hand_hand
    hm = load_humanoid(ROBOT)
    assert hm.spheres == "fitted" and len(hm.sphere_links()) > 700
