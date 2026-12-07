"""Whole-body floor contact (``floor.constraint.body_points``: floor points of the links other than the feet, a fixed
number of rows per link) and capsule self-collision (``self_collision.selection: "capsules"``)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.tasks.locomotion.config import LocomotionConfig

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")
CONFIG = params.task_config_path("locomotion", "smplx", "unitree_g1")
FLOOR_POINTS = "config:robots/collision/unitree_g1_floor_points.yml"
CAPSULES = "config:robots/collision/unitree_g1_capsules.yml"


@pytest.fixture(scope="module")
def g1():
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid("unitree_g1")


def _random_q(robot, rng):
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
    q = np.array(robot.default_configuration, dtype=np.float64)
    q[:3] = rng.uniform(-1.0, 1.0, 3)
    quat = rng.normal(size=4)
    q[3:7] = quat / np.linalg.norm(quat)
    q[7:] = rng.uniform(lo, hi) * 0.8
    return q


def _numeric_rows(con, q, eps=1e-6):
    """Finite-difference ``dh/dv`` of a constraint's rows (held to the selection at ``q``) along frax's velocity
    coordinates (``robot.integrate``)."""
    import jax.numpy as jnp

    robot = con.robot
    _, h0 = con.rows(jnp.asarray(q), None)
    cols = []
    for k in range(robot.nv):
        v = np.zeros(robot.nv)
        v[k] = eps
        _, h1 = con.rows(robot.integrate(jnp.asarray(q), jnp.asarray(v), 1.0), None)
        cols.append((np.asarray(h1) - np.asarray(h0)) / (eps * con.gain))
    return np.stack(cols, axis=1)


@needs_g1
def test_link_point_floor_rows_are_each_links_lowest_points(g1):
    """Each link's ``rows_per_link`` lowest points, ``h = z - margin``, with the point Jacobians' z rows."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPointFloorConstraint

    robot = g1.robot
    rng = np.random.default_rng(1)
    links = ["left_wrist_yaw_link", "right_knee_link", "torso_link"]
    pts = [rng.normal(scale=0.05, size=(n, 3)) for n in (7, 12, 5)]
    con = LinkPointFloorConstraint(robot, [g1.link_joint_index(k) for k in links], pts, rows_per_link=4, gain=30.0,
                                   margin=0.001)
    assert con.num_rows == 12
    for _ in range(3):
        q = _random_q(robot, rng)
        jac, rhs = con.rows(jnp.asarray(q), None)
        tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))
        ref = []
        for k, p in zip(links, pts, strict=True):
            tf = tfs[g1.link_joint_index(k)]
            z = (p @ tf[:3, :3].T + tf[:3, 3])[:, 2]
            ref.append(np.sort(z)[:4] - 0.001)
        np.testing.assert_allclose(np.sort(np.asarray(rhs) / 30.0), np.sort(np.concatenate(ref)), atol=1e-12)
        np.testing.assert_allclose(-np.asarray(jac), _numeric_rows(con, q), atol=1e-5)


@needs_g1
def test_capsule_rows_are_the_closest_capsule_pairs_with_their_distance_jacobians(g1):
    """``h`` is the capsule-capsule distance (brute force over the segments) minus the radii and margin, the
    ``max_rows`` smallest of them, and the rows are its gradient."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.locomotion.constraints import CapsuleSelfCollision

    robot = g1.robot
    rng = np.random.default_rng(2)
    links = ["left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link", "left_knee_link", "right_elbow_link"]
    owner = [g1.link_joint_index(k) for k in links]
    p0, p1 = rng.normal(scale=0.05, size=(5, 3)), rng.normal(scale=0.05, size=(5, 3))
    radius = rng.uniform(0.02, 0.05, 5)
    pairs = [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (0, 4), (1, 3)]
    con = CapsuleSelfCollision(robot, owner, p0, p1, radius, pairs, max_rows=5, gain=30.0, margin=0.002)
    s = np.linspace(0.0, 1.0, 2001)
    for _ in range(3):
        q = _random_q(robot, rng)
        jac, rhs = con.rows(jnp.asarray(q), None)
        tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))
        seg = [(tfs[o, :3, :3] @ a + tfs[o, :3, 3], tfs[o, :3, :3] @ b + tfs[o, :3, 3])
               for o, a, b in zip(owner, p0, p1, strict=True)]
        ref = []
        for i, j in pairs:
            pa = seg[i][0] + s[:, None] * (seg[i][1] - seg[i][0])
            d2 = seg[j][1] - seg[j][0]
            t = np.clip((pa - seg[j][0]) @ d2 / (d2 @ d2), 0.0, 1.0)
            d = np.linalg.norm(pa - (seg[j][0] + t[:, None] * d2), axis=1).min()
            ref.append(d - radius[i] - radius[j] - 0.002)
        np.testing.assert_allclose(np.sort(np.asarray(rhs) / 30.0), np.sort(ref)[:5], atol=1e-6)
        np.testing.assert_allclose(-np.asarray(jac), _numeric_rows(con, q), atol=1e-5)


def test_body_points_and_capsules_parse_and_are_the_default():
    base = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg = LocomotionConfig.from_dict(base)
    assert cfg.floor.body_points == FLOOR_POINTS and cfg.floor.body_rows_per_link == 4
    assert cfg.self_collision.selection == "capsules" and cfg.self_collision.capsules == CAPSULES
    floor = json.loads(json.dumps(base["floor"]))
    floor["constraint"]["body_points"] = {"enabled": False, "source": FLOOR_POINTS}
    assert LocomotionConfig.from_dict({**base, "floor": floor}).floor.body_points is None
    floor["constraint"]["body_points"] = {"source": FLOOR_POINTS, "rows_per_link": 3}
    fl = LocomotionConfig.from_dict({**base, "floor": floor}).floor
    assert (fl.body_points, fl.body_rows_per_link) == (FLOOR_POINTS, 3)
    floor["constraint"]["body_points"] = {"rows_per_link": 4}
    with pytest.raises(ValueError, match="source"):
        LocomotionConfig.from_dict({**base, "floor": floor})
    sc = {**{k: v for k, v in base["self_collision"].items() if k != "capsules"}, "selection": "capsules"}
    with pytest.raises(ValueError, match="capsules"):
        LocomotionConfig.from_dict({**base, "self_collision": sc})
    sc["capsules"] = CAPSULES
    assert LocomotionConfig.from_dict({**base, "self_collision": sc}).self_collision.capsules == CAPSULES


@needs_g1
def test_engine_with_body_points_and_capsules(g1):
    """``body_points``: the spheres of the file's links leave the sphere floor rows for their points (rows per link);
    ``capsules``: the capsule CBF replaces the sphere-pair one, with every capsule pair of the link pairs."""
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    base = json.loads(CONFIG.read_text(encoding="utf-8"))
    spheres = json.loads(json.dumps(base))  # the sphere alternatives: sphere floor rows and the sphere link-pair SCA
    spheres["floor"]["constraint"].pop("body_points")
    spheres["self_collision"].update(selection="links")
    spheres["self_collision"].pop("capsules")
    on_spheres = LocomotionRetargeter(g1, LocomotionConfig.from_dict(spheres), self_collision=True)
    floor = json.loads(json.dumps(base["floor"]))
    floor["constraint"]["body_points"] = {"source": FLOOR_POINTS, "rows_per_link": 4}
    sc = {**base["self_collision"], "selection": "capsules", "capsules": CAPSULES}
    eng = LocomotionRetargeter(g1, LocomotionConfig.from_dict({**base, "floor": floor, "self_collision": sc}),
                               self_collision=True)
    names = [type(c).__name__ for c in eng.solver.constraints]
    # every G1 link with spheres has floor points (feet: the sphere set's, others: body_points): no sphere rows
    assert names == ["JointLimits", "PointFloorConstraint", "LinkPointFloorConstraint", "CapsuleSelfCollision"]
    assert len(eng.floor_sphere_idxs) == 0
    body = eng.solver.constraints[2]
    assert set(eng.body_point_links) == set(eng.body_floor_points()) - set(eng.floor_point_links)
    assert "left_wrist_yaw_link" in eng.body_point_links and "right_knee_link" in eng.body_point_links
    assert body.num_rows == 4 * len(eng.body_point_links)
    owners = g1.sphere_links()
    assert set(np.unique(owners).tolist()) == {g1.link_joint_index(k)
                                               for k in (*eng.floor_point_links, *eng.body_point_links)}
    assert len(on_spheres.floor_sphere_idxs) > 0
    caps = eng.solver.constraints[3]
    assert caps.num_rows == base["self_collision"]["max_rows"]
    assert np.all(np.asarray(caps.margin) <= base["self_collision"]["margin"])
    from test_locomotion import synthetic_motion

    out = eng.retarget(synthetic_motion(20), bucket=32)
    assert np.isfinite(out.q).all() and out.meta["floor_body_point_links"] == list(eng.body_point_links)
