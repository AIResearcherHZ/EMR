"""The free-finger rows of hand_first (finger_mode "joint" / "track"): the pad-point task and the
hand-object barrier against finite differences, the finger smoothing, and the setting's check."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def stage():
    from extreme_motion_retargeting.tasks.hoi.hand_first import HandFirstMethod

    m = HandFirstMethod("unitree_g1_sharpa_wave", {"finger_mode": "track"})
    m._setup()
    assert m.body.finger_mode == "track"
    return m.body


def _pose(body, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A perturbed default pose and a random velocity on the finger columns only."""
    rng = np.random.default_rng(seed)
    robot = body.robot
    q = np.asarray(robot.default_configuration, dtype=np.float64).copy()
    q[robot.nq_floating:] += 0.05 * rng.normal(size=robot.nq - robot.nq_floating)
    v = np.zeros(robot.nv)
    v[body.finger_v] = rng.normal(size=len(body.finger_v))
    return q, v


def test_unknown_finger_mode() -> None:
    from extreme_motion_retargeting.tasks.hoi.hand_first import HandFirstMethod

    m = HandFirstMethod("unitree_g1_sharpa_wave", {"finger_mode": "free"})
    with pytest.raises(ValueError, match="finger_mode"):
        m._setup()


def test_pad_task_jacobian(stage) -> None:
    import jax.numpy as jnp

    body = stage
    robot = body.robot
    q, v = _pose(body, 1)
    v[: robot.nv_floating] = 0.3 * np.random.default_rng(2).normal(size=robot.nv_floating)  # the base moves too
    n = body.pad_task.n
    spheres = np.concatenate([body.hand_spheres[s] for s in ("right", "left")])[:n]
    frame, local = body.sphere_layout(spheres)
    ref = {"pad_frame": jnp.asarray(frame), "pad_local": jnp.asarray(local),
           "pad_target": jnp.zeros((n, 3)), "pad_w": jnp.ones(n)}
    J, r0, w = (np.asarray(x) for x in body.pad_task.linearize(jnp.asarray(q), ref))
    assert J.shape == (3 * n, robot.nv) and np.allclose(w, body.pad_task.weight)
    eps = 1e-6
    q1 = robot.integrate(jnp.asarray(q), jnp.asarray(v), eps)
    r1 = np.asarray(body.pad_task.linearize(q1, ref)[1])
    # r = -gain * (point - target): its change is -gain * J v
    assert np.allclose((r1 - r0) / eps, -body.pad_task.gain * (J @ v), atol=1e-4, rtol=1e-3)
    # the pads are the hand spheres themselves: the task's points are the collision centres
    tfs = robot.joint_to_world_transforms(jnp.asarray(q))
    pos = np.asarray(robot._link_collision_positions(tfs))[spheres]
    assert np.allclose(-r0.reshape(n, 3) / body.pad_task.gain, pos, atol=1e-9)


def test_hand_object_barrier(stage) -> None:
    import jax
    import jax.numpy as jnp

    body = stage
    robot = body.robot
    bar = body.obj_barrier
    q, v = _pose(body, 3)
    tfs = robot.joint_to_world_transforms(jnp.asarray(q))
    pos = np.asarray(robot._link_collision_positions(tfs))[bar.spheres]
    # a 4 cm cube around the first barrier sphere and a padding piece that puts every point outside
    c, s = pos[0], 0.02
    nrm = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    planes = np.zeros((2, 8, 4))
    planes[..., 3] = -1e3
    planes[0, :6] = np.concatenate([nrm, (-(nrm @ c) - s)[:, None]], 1)
    planes[1, :, 3] = 1e3
    ref = {"obj_planes": jnp.asarray(planes)}
    G, gh = (np.asarray(x) for x in bar.rows(jnp.asarray(q), ref))
    assert G.shape == (bar.num_rows, robot.nv)
    # rows act on the finger columns only (joint_obj_columns "fingers")
    others = np.setdiff1d(np.arange(robot.nv), body.finger_v)
    assert np.all(G[:, others] == 0)

    def h_all(qq):
        p = robot._link_collision_positions(robot.joint_to_world_transforms(qq))[bar.spheres]
        sd, pi, hi = bar.clearance(p, jnp.asarray(planes))
        return np.asarray(sd - jnp.asarray(bar.radii) + bar.allow), np.asarray(pi), np.asarray(hi)

    h0, pi0, hi0 = h_all(jnp.asarray(q))
    keep = np.asarray(jax.lax.top_k(-jnp.asarray(h0), bar.num_rows)[1])
    assert np.allclose(gh, bar.gain * h0[keep])
    assert h0.min() < 0  # the sphere at the cube's centre is inside
    eps = 1e-6
    h1, pi1, hi1 = h_all(robot.integrate(jnp.asarray(q), jnp.asarray(v), eps))
    same = (pi0[keep] == pi1[keep]) & (hi0[keep] == hi1[keep])  # rows not at a switch of the binding plane
    assert same.sum() >= bar.num_rows // 2
    assert np.allclose(((h1 - h0) / eps)[keep][same], (-G @ v)[same], atol=1e-4, rtol=1e-3)


def test_smooth_fingers(stage) -> None:
    body = stage
    T = 40
    q0 = np.asarray(body.robot.default_configuration, dtype=np.float64)
    q = np.tile(q0, (T, 1))
    cols = body.finger_q
    nqf = body.robot.nq_floating
    lo, hi = body.loco.q_min[cols - nqf], body.loco.q_max[cols - nqf]
    mid = 0.5 * (lo + hi)
    q[:, cols] = mid
    out = body.smooth_fingers(q, 30.0)
    assert np.allclose(out, q)  # a constant trajectory is kept
    rng = np.random.default_rng(4)
    q[:, cols] = mid + 0.2 * (hi - lo) * rng.normal(size=(T, len(cols)))
    out = body.smooth_fingers(q, 30.0)
    others = np.setdiff1d(np.arange(q.shape[1]), cols)
    assert np.array_equal(out[:, others], q[:, others])  # only the finger columns change
    assert np.all(out[:, cols] >= lo - 1e-12) and np.all(out[:, cols] <= hi + 1e-12)
    acc = lambda x: np.abs(np.diff(x[:, cols], 2, axis=0)).mean()  # noqa: E731
    assert acc(out) < 0.5 * acc(q)  # smoother
