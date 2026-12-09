"""Tests of the App. C geometric initializer (Eqs. 5-9), extreme_motion_retargeting.tasks.dexterous.init."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from extreme_motion_retargeting.geometry.rotations import axis_angle_to_matrix
from extreme_motion_retargeting.human.regions import FINGERS
from extreme_motion_retargeting.human.synthetic import build_hand, make_episode
from extreme_motion_retargeting.tasks.dexterous.init import (
    LONG_FINGERS,
    GeometricInitializer,
    abduction_angles,
    continuous_axis_angle,
    flexion_angles,
    robot_hand_sequence,
    robot_keypoints,
)
from extreme_motion_retargeting.tasks.dexterous.thumb_map import (
    default_thumb_map,
    solve_thumb_lstsq,
    thumb_joint_indices,
)
from extreme_motion_retargeting.human.hand import bone_directions_from_keypoints, palm_frames_from_keypoints
from extreme_motion_retargeting.robots import RobotHand


@pytest.fixture(scope="module")
def robot() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float64)


@pytest.fixture(scope="module")
def thumb_map(robot):
    return default_thumb_map(robot)


def _random_q(robot: RobotHand, T: int, seed: int, *, abduction: bool = True, scale: float = 0.8) -> np.ndarray:
    """Random robot configurations (within ``scale`` of the limits); pinky_CMC = 0."""
    rng = np.random.default_rng(seed)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    theta = rng.uniform(mid - scale * half, mid + scale * half, size=(T, robot.n_joints))
    theta[:, robot.joint_index["right_pinky_CMC"]] = 0.0
    if not abduction:
        for f in LONG_FINGERS:
            theta[:, robot.abduction_joint_index[f]] = 0.0
    omega = rng.normal(size=(T, 3))
    omega *= rng.uniform(0.2, 2.5, size=(T, 1)) / np.linalg.norm(omega, axis=1, keepdims=True)
    t = rng.normal(scale=0.2, size=(T, 3))
    return np.concatenate([t, omega, theta], axis=1)


def _hinge_columns(robot: RobotHand) -> np.ndarray:
    return np.asarray([robot.flexion_joint_index[f] for f in LONG_FINGERS])  # [4, 3]


# ----------------------------------------------------------------------------- Eq. 5


def test_flexion_copy_exact_at_pure_hinges(robot):
    """Eq. 5 on a 'human' built from the robot's own keypoints copies PIP / DIP exactly."""
    q = _random_q(robot, 16, seed=0)
    hand = robot_hand_sequence(robot, q)
    init = GeometricInitializer(robot, thumb_mode="lstsq")
    c = init.components(hand)
    cols = _hinge_columns(robot)
    theta = q[:, 6:]
    # PIP: an exact hinge orthogonal to both links.
    np.testing.assert_allclose(c["theta_init"][:, cols[:, 1]], theta[:, cols[:, 1]], atol=1e-9)
    # DIP: exact up to the URDF fingertip frame, which sits ~1e-7 m off the DP x axis
    # (26 mm away), i.e. a ~4e-6 rad tilt of the DP long axis.
    np.testing.assert_allclose(c["theta_init"][:, cols[:, 2]], theta[:, cols[:, 2]], atol=1e-5)


def test_mcp_literal_angle_includes_palm_segment(robot):
    """Literal Eq. 5 at the MCP: the full 3-D angle (palm segment, proximal bone).

    At the robot rest pose the palm segment g0 -> knuckle is not collinear with the straight
    finger (in-plane angle beta), so the literal copy returns beta instead of 0 (documented
    in extreme_motion_retargeting.tasks.dexterous.init); for any pose it equals the robot's own palm-segment angle.
    """
    q = np.zeros((1, robot.dof))
    hand = robot_hand_sequence(robot, q)
    flex = flexion_angles(hand.bone_directions())[0]  # [4, 3]
    kp = robot_keypoints(robot, q)[0]
    for i, f in enumerate(LONG_FINGERS):
        base = 1 + 4 * FINGERS.index(f)
        palm_seg = kp[base] - kp[0]
        prox = kp[base + 1] - kp[base]
        beta = np.arccos(palm_seg @ prox / np.linalg.norm(palm_seg) / np.linalg.norm(prox))
        assert flex[i, 0] == pytest.approx(beta, abs=1e-9)
        assert np.degrees(beta) > 3.0  # SHARPA: 17.5 / 5.8 / 6.4 / 19.8 deg
        np.testing.assert_allclose(flex[i, 1:], 0.0, atol=1e-5)


def _mcp_errors(robot: RobotHand, theta: np.ndarray, mcp_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """|init - robot| in deg of MCP_FE and MCP_AA [T, 4] on a robot-generated hand."""
    q = np.concatenate([np.zeros((len(theta), 6)), theta], axis=1)
    c = GeometricInitializer(robot, thumb_mode="lstsq", mcp_mode=mcp_mode).components(robot_hand_sequence(robot, q))
    fe = _hinge_columns(robot)[:, 0]
    aa = np.asarray([robot.abduction_joint_index[f][0] for f in LONG_FINGERS])
    return (
        np.degrees(np.abs(c["theta_init"][:, fe] - theta[:, fe])),
        np.degrees(np.abs(c["theta_init"][:, aa] - theta[:, aa])),
    )


def _random_theta(robot: RobotHand, T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(robot.q_lower.numpy(), robot.q_upper.numpy(), size=(T, robot.n_joints))
    theta[:, robot.joint_index["right_pinky_CMC"]] = 0.0
    for f in LONG_FINGERS:
        theta[:, robot.abduction_joint_index[f]] = 0.0
    return theta


def test_mcp_decomposed_inverts_robot_mcp(robot):
    """Default (decomposed) Eq. 5 at the MCP: in-plane spread discarded, signed.

    Regression for the literal reading's beta offset (17.5 / 5.8 / 6.4 / 19.8 deg at rest),
    its spread double count and its missing hyperextension. The residual is the tilt of the
    knuckle-defined palm frame against SHARPA's MCP axes (~1.2 / 0.2 / 0.7 / 1.4 deg).
    """
    rest = np.zeros((1, robot.n_joints))
    fe, _ = _mcp_errors(robot, rest, "decomposed")
    assert fe.max() < 1.5
    fe_lit, _ = _mcp_errors(robot, rest, "literal")
    assert fe_lit.max() > 15.0
    theta = _random_theta(robot, 60, seed=11)
    fe, _ = _mcp_errors(robot, theta, "decomposed")
    assert fe.max() < 2.0
    # Hyperextension (MCP_FE lower limit -10 deg) is represented with its sign.
    hyper = theta.copy()
    hyper[:, _hinge_columns(robot)[:, 0]] = np.radians(-8.0)
    fe, _ = _mcp_errors(robot, hyper, "decomposed")
    assert fe.max() < 1.5
    # Synthetic flat human hand: MCP flexion ~0 (literal: 11.8 / 0.7 / 10.0 / 18.5 deg).
    _, kp = build_hand().pose(np.zeros((1, 5, 4)))
    b, W = bone_directions_from_keypoints(kp), palm_frames_from_keypoints(kp)
    assert np.degrees(np.abs(flexion_angles(b, W, "right", "decomposed")[0, :, 0])).max() < 1.5
    # PIP / DIP are the same in both modes.
    np.testing.assert_array_equal(flexion_angles(b, W, "right", "decomposed")[..., 1:], flexion_angles(b)[..., 1:])
    with pytest.raises(ValueError):
        flexion_angles(b, None, "right", "decomposed")


def test_abduction_well_conditioned_in_fist(robot):
    """Eq. 6 at MCP flexion 80-90 deg: no spurious abduction (regression: the literal
    palm-plane projection saturated the +/-20 deg MCP_AA limits)."""
    theta = _random_theta(robot, 60, seed=12)
    rng = np.random.default_rng(13)
    theta[:, _hinge_columns(robot)[:, 0]] = np.radians(rng.uniform(80.0, 90.0, size=(60, 4)))
    _, aa = _mcp_errors(robot, theta, "decomposed")
    assert aa.max() < 1.5
    _, aa_lit = _mcp_errors(robot, theta, "literal")
    assert aa_lit.max() > 20.0
    # With a robot MCP_AA (middle at 0, Eq. 6 being relative to the middle finger).
    for f in ("index", "ring", "pinky"):
        theta[:, robot.abduction_joint_index[f][0]] = rng.uniform(-0.3, 0.3, size=60)
    _, aa = _mcp_errors(robot, theta, "decomposed")
    assert aa.max() < 1.5
    # Unequal flexions (middle 30 deg, others 80 deg; middle 89.5, others 30 deg), zero AA.
    for mid, other in ((30.0, 80.0), (0.0, 89.0), (89.5, 30.0)):
        t = np.zeros((1, robot.n_joints))
        for f in LONG_FINGERS:
            t[0, _hinge_columns(robot)[LONG_FINGERS.index(f), 0]] = np.radians(mid if f == "middle" else other)
        _, aa = _mcp_errors(robot, t, "decomposed")
        assert aa.max() < 4.0, (mid, other, aa)


def test_flexion_sign_closes_hand(robot):
    """SHARPA flexion_sign = +1: positive flexion moves the fingertip to the palmar side."""
    palm_n = torch.as_tensor(robot.geometry.palm_normal, dtype=torch.float64)
    base = robot.link_poses_from_theta(torch.zeros(1, robot.n_joints, dtype=torch.float64))
    for f in LONG_FINGERS:
        tip = robot.link_index[robot.config.fingers[f].tip_frame]
        for j in robot.flexion_joint_index[f]:
            theta = torch.zeros(1, robot.n_joints, dtype=torch.float64)
            theta[0, j] = 0.2
            moved = robot.link_poses_from_theta(theta)[0, tip, :3, 3] - base[0, tip, :3, 3]
            assert float(moved @ palm_n) * robot.config.flexion_sign > 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # robot-generated thumbs
def test_flexion_gain(robot, thumb_map):
    q = _random_q(robot, 4, seed=3)
    hand = robot_hand_sequence(robot, q)
    full = GeometricInitializer(robot, thumb_map).components(hand)["theta_init"]
    weak = GeometricInitializer(robot, thumb_map, flexion_gain=0.7).components(hand)["theta_init"]
    cols = _hinge_columns(robot).ravel()
    np.testing.assert_allclose(weak[:, cols], 0.7 * full[:, cols], atol=1e-12)
    other = np.setdiff1d(np.arange(robot.n_joints), cols)
    np.testing.assert_allclose(weak[:, other], full[:, other], atol=1e-12)


# ----------------------------------------------------------------------------- Eq. 6


def test_abduction_sign_robot_generated(robot):
    """Flat fingers with a robot MCP_AA: Eq. 6 times abduction_sign recovers it."""
    q = np.zeros((3, robot.dof))
    aa = {"index": 0.2, "ring": -0.15, "pinky": 0.25}
    for f, v in aa.items():
        q[:, 6 + robot.abduction_joint_index[f][0]] = v
    q[1, 3:6] = [0.3, -1.0, 0.5]
    q[2, 3:6] = [2.0, 0.4, -0.7]
    hand = robot_hand_sequence(robot, q)
    c = GeometricInitializer(robot, thumb_mode="lstsq").components(hand)
    for f, v in aa.items():
        got = c["theta_init"][:, robot.abduction_joint_index[f][0]]
        # The palm plane of W (from the knuckles) is tilted ~6 deg from the robot's AA axes,
        # so the in-plane angle differs from the joint angle at second order only.
        np.testing.assert_allclose(got, v, atol=5e-3)
    np.testing.assert_allclose(c["theta_init"][:, robot.abduction_joint_index["middle"][0]], 0.0, atol=1e-12)
    # SHARPA: +MCP_AA moves the fingers toward the pinky (abduction_sign = -1), so the
    # index spread by +0.2 rad (toward the pinky) reads as -0.2 rad toward the thumb.
    assert c["abduction"][0, LONG_FINGERS.index("index")] == pytest.approx(-0.2, abs=5e-3)


def test_abduction_positive_toward_thumb_on_human(robot, thumb_map):
    """A synthetic human index spread toward the thumb gives a positive Eq. 6 angle, and the
    robot index tip moves toward the thumb side of W^R."""
    hand_model = build_hand()
    theta = np.zeros((2, 5, 4))
    theta[1, FINGERS.index("index"), 1] = np.radians(12.0)  # mcp_abd: toward the thumb
    _, kp = hand_model.pose(theta)
    abd = abduction_angles(bone_directions_from_keypoints(kp), palm_frames_from_keypoints(kp))
    i = LONG_FINGERS.index("index")
    assert abd[1, i] - abd[0, i] == pytest.approx(np.radians(12.0), abs=np.radians(1.5))
    assert abd[1, i] > 0.0
    np.testing.assert_allclose(abd[:, LONG_FINGERS.index("middle")], 0.0, atol=1e-12)
    # The decomposed (default) reading equals the literal one for fingers in the palm plane.
    dec = abduction_angles(bone_directions_from_keypoints(kp), palm_frames_from_keypoints(kp), "decomposed")
    np.testing.assert_allclose(dec, abd, atol=np.radians(0.5))

    seq = hand_model.sequence(theta, np.repeat(np.eye(4)[None], 2, axis=0), 30.0, {})
    q = GeometricInitializer(robot, thumb_map).initialize(seq)
    q[:, :6] = 0.0  # compare in the robot wrist frame
    tip = robot.link_index[robot.config.fingers["index"].tip_frame]
    poses = robot.link_poses(torch.as_tensor(q))
    moved = (poses[1, tip, :3, 3] - poses[0, tip, :3, 3]).numpy()
    thumbward = -robot.rest_palm_frame().numpy()[:, 1]
    assert moved @ thumbward > 0.0


# ----------------------------------------------------------------------------- Eq. 7


def test_wrist_rotation_recovered(robot):
    q = _random_q(robot, 12, seed=1)
    hand = robot_hand_sequence(robot, q)
    init = GeometricInitializer(robot, thumb_mode="lstsq")
    R = init.wrist_rotation(hand)
    R_true = axis_angle_to_matrix(torch.as_tensor(q[:, 3:6])).numpy()
    np.testing.assert_allclose(R, R_true, atol=1e-9)
    q_init = init.initialize(hand)
    np.testing.assert_allclose(axis_angle_to_matrix(torch.as_tensor(q_init[:, 3:6])).numpy(), R_true, atol=1e-9)


def test_omega_continuous_through_pi():
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    angles = np.linspace(2.6, 3.8, 41)  # crosses pi, where log R flips its axis
    R = axis_angle_to_matrix(torch.as_tensor(angles[:, None] * axis)).numpy()
    w = continuous_axis_angle(R)
    np.testing.assert_allclose(w, angles[:, None] * axis, atol=1e-8)
    assert np.linalg.norm(np.diff(w, axis=0), axis=1).max() < 0.05


def test_omega_continuous_through_full_turns():
    """Regression: a frame at the identity after full turns keeps its 2 pi k chart."""
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    angles = np.linspace(0.0, 4.0 * np.pi, 400)  # ends exactly at the identity
    R = axis_angle_to_matrix(torch.as_tensor(angles[:, None] * axis)).numpy()
    w = continuous_axis_angle(R)
    np.testing.assert_allclose(w, angles[:, None] * axis, atol=1e-8)
    assert np.linalg.norm(np.diff(w, axis=0), axis=1).max() < 0.05
    # omega_prev with a wrap: an identity frame takes the wrapped representative.
    w0 = continuous_axis_angle(np.eye(3)[None], omega_prev=2.0 * np.pi * axis + 1e-3)
    np.testing.assert_allclose(w0[0], 2.0 * np.pi * axis, atol=2e-3)


# ----------------------------------------------------------------------------- Eqs. 8, 9


def test_thumb_lstsq_mode_recovers_robot_thumb(robot):
    q = _random_q(robot, 6, seed=2)
    hand = robot_hand_sequence(robot, q)
    c = GeometricInitializer(robot, thumb_mode="lstsq").components(hand)
    idx = thumb_joint_indices(robot)
    np.testing.assert_allclose(c["theta_init"][:, idx], q[:, 6 + idx], atol=1e-6)
    np.testing.assert_allclose(c["theta_thumb"], solve_thumb_lstsq(robot, c["x_thumb"]), atol=1e-12)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # robot-generated thumbs
def test_translation_seats_fingertip_centroid(robot, thumb_map):
    """Eq. 9: the robot pad-apex centroid lands on the human fingertip centroid."""
    for hand in (robot_hand_sequence(robot, _random_q(robot, 5, seed=4)), make_episode("tripod_sphere", seed=0).hand):
        q_init = GeometricInitializer(robot, thumb_map).initialize(hand)
        apex = robot.apex_world(robot.link_poses(torch.as_tensor(q_init))).numpy()
        np.testing.assert_allclose(apex.mean(axis=1), hand.fingertips().mean(axis=1), atol=1e-9)


# ----------------------------------------------------------------------------- contract


def test_output_contract(robot, thumb_map):
    ep = make_episode("power_cylinder", seed=1)
    init = GeometricInitializer(robot, thumb_map)
    q = init.initialize(ep.hand)
    assert q.shape == (ep.hand.num_frames, robot.dof) and q.dtype == np.float64
    assert np.isfinite(q).all()
    theta = q[:, 6:]
    assert (theta >= robot.q_lower.numpy() - 1e-12).all() and (theta <= robot.q_upper.numpy() + 1e-12).all()
    assert init.unassigned_joints == ["right_pinky_CMC"]
    np.testing.assert_array_equal(theta[:, robot.joint_index["right_pinky_CMC"]], 0.0)
    np.testing.assert_array_equal(q, init.initialize(ep.hand))  # deterministic
    c = init.components(ep.hand)
    T = ep.hand.num_frames
    assert c["R_init"].shape == (T, 3, 3) and c["t_init"].shape == (T, 3)
    assert c["theta_init"].shape == (T, robot.n_joints) and c["x_thumb"].shape == (T, 12)
    np.testing.assert_array_equal(np.clip(c["theta_init"], robot.q_lower.numpy(), robot.q_upper.numpy()), theta)
    np.testing.assert_allclose(c["theta_init"][:, thumb_joint_indices(robot)], thumb_map(c["x_thumb"]))
    # omega is continuous over the clip.
    assert np.linalg.norm(np.diff(q[:, 3:6], axis=0), axis=1).max() < 0.5


def test_thumb_domain_flag_and_warning(robot, thumb_map):
    """Default map: synthetic episodes are in the training feature box (no warning);
    robot-generated thumbs partly are not, which is flagged and warned about once."""
    hand = make_episode("tripod_sphere", seed=9).hand
    init = GeometricInitializer(robot, thumb_map)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = init.components(hand)
    assert c["thumb_in_domain"].all()
    odd = robot_hand_sequence(robot, _random_q(robot, 30, seed=21))
    with pytest.warns(RuntimeWarning, match="outside"):
        c = init.components(odd)
    assert not c["thumb_in_domain"].all()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        init.components(odd)  # warned once per initializer
    lstsq = GeometricInitializer(robot, thumb_mode="lstsq").components(odd)
    assert lstsq["thumb_in_domain"].all()


def test_previous_initializer_mode(robot):
    """Tab. 6 'previous initializer': flexion gain 0.7 with a per-frame least-squares thumb."""
    hand = make_episode("lateral_pinch_box", seed=0).hand
    prev = GeometricInitializer(robot, flexion_gain=0.7, thumb_mode="lstsq")
    c = prev.components(hand)
    np.testing.assert_allclose(c["theta_thumb"], solve_thumb_lstsq(robot, c["x_thumb"]), atol=1e-12)
    assert prev._thumb_map is None  # no default map needed in lstsq mode


def test_errors(robot, thumb_map):
    with pytest.raises(ValueError):
        GeometricInitializer(robot, thumb_map, thumb_mode="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        GeometricInitializer(robot, thumb_map, mcp_mode="nope")  # type: ignore[arg-type]
    assert GeometricInitializer(robot, thumb_map).mcp_mode == "decomposed"
    hand = robot_hand_sequence(robot, np.zeros((1, robot.dof)))
    hand.side = "left"
    with pytest.raises(ValueError):
        GeometricInitializer(robot, thumb_map).initialize(hand)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_float32_matches_cpu(robot, thumb_map):
    gpu = RobotHand.from_config("sharpa_wave", dtype=torch.float32, device="cuda")
    hand = make_episode("tripod_sphere", seed=2).hand
    q_cpu = GeometricInitializer(robot, thumb_map).initialize(hand)
    q_gpu = GeometricInitializer(gpu, thumb_map).initialize(hand)
    assert q_gpu.dtype == np.float64
    np.testing.assert_allclose(q_gpu, q_cpu, atol=1e-5)
