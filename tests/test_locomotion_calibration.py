"""Rest-pose calibration of the arm frames (``rest_calibration``) and the extra sphere-pair rows of the
link-pair self-collision constraint (``pairs_per_link`` / ``multi_links``)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.tasks.locomotion.arms import bone_arm_rotations
from extreme_motion_retargeting.tasks.locomotion.config import LocomotionConfig, apply_joint_map

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")

# SMPL-X template's rest bones in the canonical frame (x left, y up, z forward), measured on the
# neutral model: the left upper arm hangs 18 deg below level, the forearm bends 5 deg back up.
UPPER = np.array([0.95, -0.265, -0.166])
FORE = np.array([0.996, 0.093, 0.004])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _rot(v) -> np.ndarray:
    return Rotation.from_rotvec(v).as_matrix()


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(a.T @ b).as_rotvec())))


def _arm(rs: np.ndarray, re: np.ndarray, upper: np.ndarray, fore: np.ndarray, reference=None):
    """One frame of a left arm whose rest bones are ``upper`` / ``fore`` (shoulder / elbow frames)."""
    rot = np.stack([rs, re, re])[None]
    elbow = rs @ _unit(upper) * 0.3
    pos = np.stack([np.zeros(3), elbow, elbow + re @ _unit(fore) * 0.25])[None]
    u, f = bone_arm_rotations(rot, pos, (0, 1, 2), blend_deg=35.0, reference=reference)
    return u[0], f[0]


def test_reference_arm_frames_equal_the_uncalibrated_frames_for_a_level_straight_rest_arm():
    """SOMA's rest arm lies along the canonical +x: the calibrated arm frames are the uncalibrated ones."""
    rng = np.random.default_rng(2)
    x = np.array([1.0, 0.0, 0.0])
    for _ in range(20):
        rs, re = _rot(rng.normal(size=3)), _rot(rng.normal(size=3))
        u0, f0 = _arm(rs, re, x, x)
        u1, f1 = _arm(rs, re, x, x, reference=x)
        assert _angle(u0, u1) < 1e-9 and _angle(f0, f1) < 1e-9


def test_reference_arm_frames_carry_the_canonical_arm_onto_the_true_bones():
    """For an SMPL-X-like rest arm (hanging below level, bent at the elbow), the calibrated frames take the
    canonical arm direction onto the human's actual upper-arm and forearm bones, in any pose; the
    uncalibrated frames count the rest arm as level and straight."""
    rng = np.random.default_rng(3)
    x = np.array([1.0, 0.0, 0.0])
    hinge = _unit(np.cross(UPPER, [0.0, 0.0, 1.0]))
    for k in range(20):
        world = np.eye(3) if k == 0 else _rot(rng.normal(size=3))
        rs, re = world, world @ _rot(hinge * rng.uniform(0.0, 2.0))
        u, f = _arm(rs, re, UPPER, FORE, reference=x)
        np.testing.assert_allclose(u @ x, rs @ _unit(UPPER), atol=1e-9)
        np.testing.assert_allclose(f @ x, re @ _unit(FORE), atol=1e-9)
    u0, f0 = _arm(np.eye(3), np.eye(3), UPPER, FORE)  # uncalibrated: the rest pose gives the identity
    assert _angle(u0, np.eye(3)) < 1e-9 and _angle(f0, np.eye(3)) < 1e-9


def test_rest_calibration_config_parses_validates_and_follows_the_joint_map():
    base = json.loads((paths.CONFIG_DIR / "locomotion" / "smplx_to_unitree_g1.json").read_text(encoding="utf-8"))
    cfg = LocomotionConfig.from_dict(base)
    assert cfg.rest_calibration.enabled and cfg.arm_frames.enabled
    assert cfg.rest_calibration.bones == {"left_shoulder": ("left_elbow", (1.0, 0.0, 0.0)),
                                          "right_shoulder": ("right_elbow", (-1.0, 0.0, 0.0))}
    for bones in ({"left_hip": ["left_knee", [0, -1, 0]]},  # only the shoulders of arm_frames chains
                  {"left_shoulder": ["left_wrist", [1, 0, 0]]}):
        with pytest.raises(ValueError, match="rest_calibration"):
            LocomotionConfig.from_dict({**base, "rest_calibration": {"enabled": True, "bones": bones}})
    with pytest.raises(ValueError, match="rest_calibration"):
        LocomotionConfig.from_dict(
            {**base, "rest_calibration": {"bones": {"left_shoulder": ["left_elbow", [0, 0, 0]]}}}
        )
    with pytest.raises(ValueError, match="arm_frames"):
        LocomotionConfig.from_dict({**base, "arm_frames": {"enabled": False}})
    out = apply_joint_map(base, {"left_shoulder": "LeftArm", "left_elbow": "LeftForeArm"})
    assert out["rest_calibration"]["bones"]["LeftArm"] == ["LeftForeArm", [1, 0, 0]]


@needs_g1
def test_extra_sphere_pair_rows_of_the_closest_link_pairs():
    """``pairs_per_link`` / ``multi_links``: the one-row-per-link-pair rows come first, unchanged; then, for
    each of the ``multi_links`` closest link pairs, its next closest sphere pairs (brute force)."""
    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

    model = load_humanoid("unitree_g1", spheres="fitted")
    robot = model.robot
    one = LinkPairSelfCollision(robot, max_rows=32, gain=30.0, margin=0.002)
    many = LinkPairSelfCollision(robot, max_rows=32, gain=30.0, margin=0.002, pairs_per_link=3, multi_links=4)
    assert many.num_rows == 32 + 4 * 2
    parents = np.asarray(robot.flat_collision_parent_idxs)[np.asarray(robot.sc_pairs)]
    link_pair = [tuple(sorted(p)) for p in parents]
    rng = np.random.default_rng(5)
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
    for _ in range(6):
        q = np.array(robot.default_configuration)
        q[:3] = rng.uniform(-20.0, 20.0, 3)
        q[7:] = rng.uniform(lo, hi) * 0.8
        _, rhs1 = jax.jit(one.rows)(jnp.asarray(q), None)
        jac, rhs = jax.jit(many.rows)(jnp.asarray(q), None)
        np.testing.assert_allclose(np.sort(np.asarray(rhs[:32])), np.sort(np.asarray(rhs1)), atol=1e-12)
        h = np.asarray(robot.self_collision_distances(jnp.asarray(q))) - 0.002
        per_link: dict = {}
        for i, k in enumerate(link_pair):
            per_link.setdefault(k, []).append(h[i])
        closest = sorted(per_link.values(), key=min)[:4]
        ref = np.sort(np.concatenate([np.sort(v)[1:3] for v in closest]))
        np.testing.assert_allclose(np.sort(np.asarray(rhs[32:])) / 30.0, ref, atol=1e-12)
        full = np.asarray(robot.self_collision_jacobian(jnp.asarray(q)))
        # each row is a sphere pair's own Jacobian
        for row, r in zip(np.asarray(-jac), np.asarray(rhs) / 30.0, strict=True):
            assert np.min(np.abs(h - r)) < 1e-12
            np.testing.assert_allclose(row, full[np.argmin(np.abs(h - r))], atol=1e-10)
