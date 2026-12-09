"""Tests of the per-clip setup of the dexterous task (DexterousSetup), the post-filter
and the solver config (extreme_motion_retargeting.tasks.dexterous)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.filter import savgol_trajectory
from extreme_motion_retargeting.tasks.dexterous.init import robot_hand_sequence
from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup, robot_contact_anchors

# The default thumb map is fitted on synthetic human hands; robot-generated thumbs fall
# outside its range and the initializer says so. Irrelevant here.
pytestmark = pytest.mark.filterwarnings("ignore:.*thumb map's training range.*:RuntimeWarning")
REGIONS = ("thumb_distal", "index_distal", "middle_distal", "index_middle")
FORCES = {"thumb_distal": 4.0, "index_distal": 2.0, "middle_distal": 2.0, "index_middle": 1.0}


@pytest.fixture(scope="module")
def robot() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float32)


def grasp_trajectory(robot: RobotHand, T: int) -> np.ndarray:
    """Robot 'demonstration' ``[T, dof]``: a pinch held while the wrist moves and the free
    ring / pinky fingers curl."""
    J = robot.joint_index
    th = np.zeros((T, robot.n_joints))
    for f in ("index", "middle", "ring", "pinky"):
        th[:, J[f"right_{f}_MCP_FE"]] = 0.5
        th[:, J[f"right_{f}_PIP"]] = 0.6
        th[:, J[f"right_{f}_DIP"]] = 0.3
    th[:, J["right_thumb_CMC_FE"]] = 0.8
    th[:, J["right_thumb_CMC_AA"]] = 0.2
    th[:, J["right_thumb_MCP_FE"]] = 0.3
    th[:, J["right_thumb_IP"]] = 0.3
    s = np.linspace(0.0, 1.0, T)[:, None]
    th[:, J["right_pinky_MCP_FE"]] = 0.3 + 0.4 * s[:, 0]
    th[:, J["right_ring_PIP"]] = 0.4 + 0.4 * s[:, 0]
    t = np.array([0.1, 0.0, 0.2]) + s * np.array([0.0, 0.02, 0.0])
    w = np.array([0.1, -0.2, 0.3]) + s * np.array([0.0, 0.1, 0.0])
    return np.concatenate([t, w, th], axis=1)


def test_setup_keeps_a_cpu_robot(robot):
    setup = DexterousSetup(robot)
    assert setup.robot is robot and setup.device.type == "cpu"
    assert len(setup.style_regions) == 15


def test_pad_anchors_and_initializer_on_self_retargeting(robot):
    """Anchors on the robot's own pads merge onto those pads, and q^init has the robot's shape."""
    q = grasp_trajectory(robot, 4)
    hand = robot_hand_sequence(robot, q)
    anchors = robot_contact_anchors(robot, q, {r: None for r in REGIONS}, force=FORCES)
    setup = DexterousSetup(robot)
    pads = setup.pad_anchors(hand, anchors)
    for region in REGIONS:
        f = robot.region_pad_index[region]
        assert pads["active"][:, f].all()
    assert pads["c"].shape == (4, len(robot.pad_links), 3) and np.isfinite(pads["u"]).all()
    q_init = setup.initializer.initialize(hand)
    assert q_init.shape == q.shape and np.isfinite(q_init).all()


def test_warm_start_and_feasible_box(robot):
    solver = DexterousSetup(robot)
    q_prev = grasp_trajectory(robot, 2)[0]
    q_init = q_prev.copy()
    q_init[6:] += 0.2
    q_init[:3] += 0.01
    np.testing.assert_allclose(solver.warm_start(None, q_init), q_init)
    np.testing.assert_allclose(solver.warm_start(q_prev, q_init), 0.5 * (q_prev + q_init))
    # omega^init is re-charted next to omega^- before averaging.
    w = np.array([0.0, 0.0, np.pi - 0.01])
    qp, qi = q_prev.copy(), q_prev.copy()
    qp[3:6] = w
    qi[3:6] = -w * (2 * np.pi - (np.pi - 0.01)) / (np.pi - 0.01)  # same rotation, other chart
    ws = solver.warm_start(qp, qi)
    np.testing.assert_allclose(ws[3:6], w, atol=1e-6)
    lo, hi = solver.feasible_box(q_prev)
    lo, hi = lo.double().numpy(), hi.double().numpy()
    np.testing.assert_allclose(hi[:3] - lo[:3], 0.04, atol=1e-7)
    assert np.isinf(lo[3:6]).all() and np.isinf(hi[3:6]).all()
    assert np.all(hi[6:] - lo[6:] <= 0.5 + 1e-6)
    assert np.all(lo[6:] >= robot.q_lower.numpy() - 1e-7)
    lo0, hi0 = solver.feasible_box(None)
    np.testing.assert_allclose(lo0[6:].numpy(), robot.q_lower.numpy())


def test_savgol_is_zero_phase_and_chart_continuous():
    T = 40
    s = np.linspace(-1, 1, T)
    q = np.zeros((T, 8))
    q[:, 0] = 0.3 * s**3 - s + 0.2  # a cubic is reproduced exactly (order 3)
    q[:, 6] = np.sin(3 * s)
    angle = np.pi - 0.05 + 0.1 * (s + 1) / 2  # crosses pi
    axis = np.array([0.0, 0.0, 1.0])
    w = angle[:, None] * axis
    w[angle > np.pi] = ((angle[angle > np.pi] - 2 * np.pi)[:, None]) * axis  # principal log jumps
    q[:, 3:6] = w
    out = savgol_trajectory(q, 15, 3)
    np.testing.assert_allclose(out[:, 0], q[:, 0], atol=1e-10)
    np.testing.assert_allclose(out[:, 5], angle, atol=1e-10)  # filtered in the continuous chart
    # Symmetric (zero-phase): filtering the time-reversed signal gives the reversed output.
    back = savgol_trajectory(q[::-1, 6:7].repeat(8, axis=1), 15, 3)[::-1, 0]
    np.testing.assert_allclose(out[:, 6], back, atol=1e-10)
    short = savgol_trajectory(q[:4], 15, 3)
    np.testing.assert_allclose(short, q[:4])


def test_object_weight():
    cfg = SolverConfig()
    assert cfg.object_weight("pseudo") == 3.5 and cfg.object_weight("mesh") == 14.0
    assert cfg.replace(w_obj=1.0).object_weight("mesh") == 1.0


def test_self_margin_defaults_to_m():
    cfg = SolverConfig()
    assert cfg.m_self_mm is None and cfg.self_margin_mm == cfg.m_mm == 6.0
    assert cfg.replace(m_self_mm=2.5).self_margin_mm == 2.5 and cfg.replace(m_self_mm=2.5).m_mm == 6.0
    with pytest.raises(ValueError, match="m_self_mm"):
        SolverConfig(m_self_mm=-1.0)


NO_ABDUCTION_HANDS = ("rp_hand", "linker_hand_o6")


@pytest.mark.parametrize("name", NO_ABDUCTION_HANDS)
def test_finger_margin_is_feasible_at_rest(name):
    """A hand without finger abduction cannot spread its fingers: its task config's finger-finger margin is below
    the gap of every pair of adjacent long fingers at rest (a margin the fingers cannot meet keeps the self term
    pushing them apart on every frame); the palm-finger hard-test margin stays m_mm."""
    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

    obj = load_task_config(params.task_config_path("dexterous", "mano", name)).objective
    assert obj.m_self_mm is not None and obj.m_mm == 6.0
    rh = RobotHand.from_config(name, dtype=torch.float64)
    with torch.no_grad():
        gaps = rh.self_collision_gaps(rh.link_poses(torch.zeros(1, rh.dof, dtype=torch.float64)))[0].numpy() * 1e3
    adjacent = [
        k
        for k, fp in enumerate(rh.finger_pairs)  # gaps: one per finger pair
        if set(fp) in ({"index", "middle"}, {"middle", "ring"}, {"ring", "pinky"})
    ]
    rest = min(float(gaps[k]) for k in adjacent)
    assert obj.self_margin_mm < rest - 0.4, (name, obj.self_margin_mm, rest)


def test_removed_frax_setting_is_accepted_and_ignored(tmp_path):
    import json
    from pathlib import Path

    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

    src = Path(params.task_config_path("dexterous", "mano", "sharpa_wave"))
    data = json.loads(src.read_text(encoding="utf-8"))
    data["frax"]["variants"]["surface"]["parts_project_sg_window"] = 7
    path = tmp_path / src.name
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.warns(DeprecationWarning, match="parts_project_sg_window"):
        old = load_task_config(path)
    assert old.frax == load_task_config(src).frax
