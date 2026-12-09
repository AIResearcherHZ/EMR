"""Tests of the batched cost groups (Eqs. 2, 3, 10, 11, 12 and the App. D hard tests)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.costs import (
    FrameTargets,
    evaluate_costs,
    force_priority,
    pad_alphas,
    pad_fractions,
    region_fractions,
)
from extreme_motion_retargeting.tasks.dexterous.init import robot_hand_sequence
from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup, robot_contact_anchors
from extreme_motion_retargeting.robots import RobotHand

REGIONS = ("thumb_distal", "index_distal", "middle_distal", "index_middle")
FORCES = {"thumb_distal": 4.0, "index_distal": 2.0, "middle_distal": 2.0, "index_middle": 1.0}


@pytest.fixture(scope="module")
def robot() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float64)


def grasp_pose(robot: RobotHand, T: int = 4) -> np.ndarray:
    """A pinch-like robot trajectory ``[T, dof]``: fixed anchored fingers, moving wrist."""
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
    th[:, J["right_ring_PIP"]] = 0.4 + 0.4 * s[:, 0]
    t = np.array([0.1, 0.0, 0.2]) + s * np.array([0.0, 0.02, 0.0])
    w = np.array([0.1, -0.2, 0.3]) + s * np.array([0.0, 0.1, 0.0])
    return np.concatenate([t, w, th], axis=1)


@pytest.fixture(scope="module")
def scene(robot):
    q = grasp_pose(robot)
    hand = robot_hand_sequence(robot, q)
    anchors = robot_contact_anchors(robot, q, {r: None for r in REGIONS}, force=FORCES)
    pads = DexterousSetup(robot).pad_anchors(hand, anchors)
    return q, hand, anchors, pads


def make_targets(
    robot, cfg, scene, t=1, *, q_prev=None, prev_s=None, prev_active=None, object_fn=None, w_obj=3.5, style=True
):
    q, hand, _, pads = scene
    return FrameTargets.build(
        robot,
        cfg,
        c=pads["c"][t],
        d=pads["d"][t],
        force=pads["force"][t],
        active=pads["active"][t],
        u=pads["u"][t],
        prev_s_local=prev_s,
        prev_active=prev_active,
        apex_h=hand.palmar_apex(t) if style else None,
        normal_h=hand.pad_normals(t),
        axis_h=hand.region_axes(t)[:15],
        q_prev=q_prev,
        object_fn=object_fn,
        w_obj=w_obj,
    )


def qt(robot, q):
    return torch.as_tensor(np.atleast_2d(q), dtype=robot.dtype)


# ------------------------------------------------------------------ constructed optimum


def test_contact_and_style_vanish_at_constructed_optimum(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    terms = evaluate_costs(robot, qt(robot, q[1]), make_targets(robot, cfg, scene, q_prev=q[1]), cfg)
    assert terms.gap_mm.max() < 1e-6  # anchors lie on pad samples
    assert terms.reach.item() < 1e-6
    assert abs(terms.cone.item()) < 1e-6
    assert terms.cos_cone.min() > 1 - 1e-9
    # Style targets come from the robot itself: apex, belly and link axes coincide.
    assert terms.style_tip.item() < 1e-6
    assert abs(terms.style_normal.item()) < 1e-6 and abs(terms.style_bone.item()) < 1e-6
    assert terms.smooth.item() == pytest.approx(0.0, abs=1e-9)
    assert not terms.rejected.any()


def test_true_pose_beats_perturbations(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    targets = make_targets(robot, cfg, scene, q_prev=q[1])
    gen = torch.Generator().manual_seed(0)
    sigma = torch.tensor([0.002] * 3 + [0.016] * 3 + [0.05] * robot.n_joints, dtype=robot.dtype)
    qb = qt(robot, q[1]) + torch.randn(64, robot.dof, generator=gen, dtype=robot.dtype) * sigma
    qb[:, 6:] = robot.clamp_theta(qb[:, 6:])
    best = evaluate_costs(robot, qt(robot, q[1]), targets, cfg).total.item()
    pert = evaluate_costs(robot, qb, targets, cfg).total
    assert (pert > best).all()


def test_per_candidate_shapes_and_total(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    targets = make_targets(robot, cfg, scene, q_prev=q[0])
    qb = qt(robot, q[1]).repeat(5, 1)
    qb[:, 0] += torch.linspace(0, 0.01, 5, dtype=robot.dtype)
    terms = evaluate_costs(robot, qb, targets, cfg)
    A = targets.num_active
    assert A == len(REGIONS)
    assert terms.s_star_world.shape == (5, A, 3) and terms.s_star_local.shape == (5, A, 3)
    assert terms.s_star_index.shape == (5, A)
    total = terms.contact + terms.style + terms.smooth + terms.collision
    torch.testing.assert_close(terms.total, total)
    torch.testing.assert_close(terms.contact, terms.reach + terms.cone + terms.anti_slip)
    # s* world = T_f s*_local.
    poses = robot.link_poses(qb)
    T = poses[:, robot.pad_link_index[targets.pads]]
    sw = (T[..., :3, :3] @ terms.s_star_local[..., None]).squeeze(-1) + T[..., :3, 3]
    torch.testing.assert_close(sw, terms.s_star_world)


# ------------------------------------------------------------------ Eq. 2


def _bruteforce_selection(robot, q, targets, alpha):
    poses = robot.link_poses(q)
    pts = robot.pad_points_world(poses, targets.pads)  # [B, A, S, 3]
    links = robot.pad_link_index[targets.pads]
    psi = robot._to_world(poses, links, targets.psi_local)  # [B, A, 3]
    score = ((pts - targets.c[None, :, None]) ** 2).sum(-1) + alpha[None, :, None] * ((pts - psi[:, :, None]) ** 2).sum(
        -1
    )
    score = score.masked_fill(~robot.pad_valid[targets.pads][None], float("inf"))
    return score.argmin(-1)


def _with_alpha(cfg: SolverConfig, value: float) -> SolverConfig:
    """The same ``alpha_f`` on every finger segment."""
    return cfg.replace(alpha_distal=value, alpha_middle=value, alpha_proximal=value)


def test_eq2_alpha_zero_picks_nearest_sample(robot, scene):
    q = scene[0]
    cfg = _with_alpha(SolverConfig(), 0.0)
    targets = make_targets(robot, cfg, scene)
    assert torch.all(targets.alpha == 0)
    gen = torch.Generator().manual_seed(1)
    targets.c = targets.c + 0.004 * torch.randn(targets.c.shape, generator=gen, dtype=robot.dtype)
    qb = qt(robot, q[1]) + 0.02 * torch.randn(8, robot.dof, generator=gen, dtype=robot.dtype)
    terms = evaluate_costs(robot, qb, targets, cfg)
    expect = _bruteforce_selection(robot, qb, targets, targets.alpha)
    assert torch.equal(terms.s_star_index, expect)


def test_eq2_blend_matches_bruteforce(robot, scene):
    q = scene[0]
    cfg = _with_alpha(SolverConfig(), 0.5)
    targets = make_targets(robot, cfg, scene)
    gen = torch.Generator().manual_seed(2)
    targets.c = targets.c + 0.006 * torch.randn(targets.c.shape, generator=gen, dtype=robot.dtype)
    qb = qt(robot, q[1]) + 0.02 * torch.randn(8, robot.dof, generator=gen, dtype=robot.dtype)
    terms = evaluate_costs(robot, qb, targets, cfg)
    assert torch.equal(terms.s_star_index, _bruteforce_selection(robot, qb, targets, targets.alpha))


def test_alpha_per_segment(robot):
    cfg = SolverConfig()
    alpha = pad_alphas(robot, cfg)
    for f, link in enumerate(robot.pad_links):
        if link.endswith("_DP") or link.endswith("_MP") or link == "right_thumb_PP":
            assert alpha[f] == pytest.approx(0.15), link
        else:  # proximal links and the palm-type pads
            assert alpha[f] == 0.0, link
    assert np.all(pad_alphas(robot, _with_alpha(cfg, 1.0))[:15] == 1.0)


def test_region_and_pad_fractions():
    kp = np.zeros((1, 21, 3))
    kp[0, 7] = [0.0, 0.0, 0.0]  # index DIP
    kp[0, 8] = [0.02, 0.0, 0.0]  # index TIP
    c = np.array([[[0.005, 0.003, 0.0], [0.03, 0.0, 0.0]]])
    u = region_fractions(c, kp, ["index_distal", "index_distal"])
    np.testing.assert_allclose(u, [[0.25, 1.0]])


def test_merged_pad_fraction_is_force_weighted(robot):
    names = ["palm", "upper_palm"]
    u = np.array([[0.2, 0.8]])
    f = robot.region_pad_index["palm"]
    out = pad_fractions(robot, names, u, np.array([[1.0, 3.0]]), np.array([[True, True]]))
    assert out[0, f] == pytest.approx(0.65)
    out = pad_fractions(robot, names, u, np.array([[0.0, 0.0]]), np.array([[True, True]]))
    assert out[0, f] == pytest.approx(0.5)


# ------------------------------------------------------------------ Eq. 3


def test_rho_range():
    rng = np.random.default_rng(0)
    F = rng.uniform(0, 10, size=(50, 6))
    rho = force_priority(F)
    assert rho.min() >= 1.0 and rho.max() <= 1.5
    np.testing.assert_allclose(rho.max(-1), 1.5)
    np.testing.assert_allclose(force_priority(np.zeros(4)), 1.0)
    rt = force_priority(torch.as_tensor(F))
    np.testing.assert_allclose(rt.numpy(), rho)
    # Inactive anchors do not set the maximum.
    r = force_priority(np.array([1.0, 4.0]), active=np.array([True, False]))
    assert r[0] == pytest.approx(1.5)


def test_anti_slip_zero_when_pose_unchanged(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    first = evaluate_costs(robot, qt(robot, q[1]), make_targets(robot, cfg, scene), cfg)
    F = len(robot.pad_links)
    prev_s = np.full((F, 3), np.nan)
    pads = make_targets(robot, cfg, scene).pads.numpy()
    prev_s[pads] = first.s_star_local[0].numpy()
    prev_active = np.zeros(F, bool)
    prev_active[pads] = True
    targets = make_targets(robot, cfg, scene, q_prev=q[1], prev_s=prev_s, prev_active=prev_active)
    same = evaluate_costs(robot, qt(robot, q[1]), targets, cfg)
    assert same.anti_slip.item() == pytest.approx(0.0, abs=1e-12)
    # The residual is measured in the link frame: s*(q) vs Delta T_f s*(q^-).
    moved = qt(robot, q[1]).clone()
    moved[0, :3] += torch.tensor([0.003, -0.002, 0.001], dtype=robot.dtype)
    mv = evaluate_costs(robot, moved, targets, cfg)
    poses = robot.link_poses(moved)
    T = poses[0, robot.pad_link_index[targets.pads]]
    carried = (T[:, :3, :3] @ targets.prev_s_local[..., None]).squeeze(-1) + T[:, :3, 3]  # Delta T_f s*(q^-)
    resid = ((mv.s_star_world[0] - carried) * 1000).pow(2).sum(-1)
    expect = (targets.rho**2 * cfg.w_fix**2 * resid).sum()
    assert mv.anti_slip.item() == pytest.approx(expect.item(), rel=1e-9)
    # A finger move that shifts the selected sample does slip.
    bent = qt(robot, q[1]).clone()
    bent[0, 6 + robot.joint_index["right_index_DIP"]] += 0.3
    assert evaluate_costs(robot, bent, targets, cfg).anti_slip.item() > 0.0
    # Pads that were not active before carry no anti-slip.
    targets_new = make_targets(robot, cfg, scene, q_prev=q[1], prev_s=prev_s, prev_active=np.zeros(F, bool))
    assert evaluate_costs(robot, bent, targets_new, cfg).anti_slip.item() == 0.0


def test_cone_penalizes_misalignment(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    targets = make_targets(robot, cfg, scene)
    targets.d = -targets.d
    terms = evaluate_costs(robot, qt(robot, q[1]), targets, cfg)
    # 1 - n.d = 2 for each anchor: cone = sum rho^2 w_c^2 lambda r^2 2.
    expect = (targets.rho**2).sum().item() * cfg.w_c**2 * cfg.lam * cfg.r_mm**2 * 2.0
    assert terms.cone.item() == pytest.approx(expect, rel=1e-6)
    assert evaluate_costs(robot, qt(robot, q[1]), targets, cfg.replace(lam=0.0)).cone.item() == 0.0


# ------------------------------------------------------------------ Eq. 10 / 11


def test_style_terms_and_first_frame(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    targets = make_targets(robot, cfg, scene)
    np.testing.assert_array_equal(targets.finger_weight.numpy(), [1, 1, 1, 1, 1])  # Eq. 10 over every finger
    bent = qt(robot, q[1]).clone()
    bent[0, 6 + robot.joint_index["right_index_DIP"]] += 0.3
    terms = evaluate_costs(robot, bent, targets, cfg)
    assert terms.style.item() > 1.0 and terms.smooth.item() == 0.0  # first frame: no Eq. 11


def test_smoothness_values(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    targets = make_targets(robot, cfg, scene, q_prev=q[1])
    moved = qt(robot, q[1]).clone()
    moved[0, 0] += 0.001  # 1 mm
    moved[0, 6] += 0.1
    terms = evaluate_costs(robot, moved, targets, cfg)
    expect = cfg.w_t**2 * 1.0 + cfg.w_theta**2 * 0.01
    assert terms.smooth.item() == pytest.approx(expect, rel=1e-6)
    assert cfg.w_t**2 == pytest.approx(125.0)
    rot = qt(robot, q[1]).clone()
    rot[0, 3] += 0.01
    chart = evaluate_costs(robot, rot, targets, cfg).smooth.item()
    assert chart == pytest.approx(cfg.w_omega**2 * 1e-4, rel=1e-6)


# ------------------------------------------------------------------ Eq. 12 and hard tests


def _sphere_fn(center: torch.Tensor, radius: float):
    def fn(points: torch.Tensor) -> torch.Tensor:
        return (radius - (points - center).norm(dim=-1)).clamp(min=0.0)

    return fn


def test_penetration_barrier_and_hard_rejection(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    poses = robot.link_poses(qt(robot, q[1]))
    apex = robot.apex_world(poses)[0, 1]  # index pad apex
    center = apex - 0.008 * robot.belly_world(poses)[0, 1]  # sphere sunk into the fingertip
    # A small sphere around the apex, sized so the deepest hand-surface sample is 2.5 mm in:
    # 2 mm < max depth <= 3 mm is penalized softly but not rejected.
    d_min = (robot.hand_surface_world(poses)[0] - apex).norm(dim=-1).min().item()
    targets = make_targets(robot, cfg, scene, object_fn=_sphere_fn(apex, d_min + 0.0025))
    soft = evaluate_costs(robot, qt(robot, q[1]), targets, cfg)
    assert soft.max_penetration_mm.item() == pytest.approx(2.5)
    assert soft.collision_obj.item() > 0 and not soft.rejected.item()
    # A deeply penetrating object: rejected by the max_s delta_s > delta_max test.
    deep = make_targets(robot, cfg, scene, object_fn=_sphere_fn(center, 0.015))
    terms = evaluate_costs(robot, qt(robot, q[1]), deep, cfg)
    assert terms.max_penetration_mm.item() > 3.0
    assert terms.rejected.item() and terms.violation.item() > 0
    w_ratio = evaluate_costs(
        robot, qt(robot, q[1]), make_targets(robot, cfg, scene, object_fn=_sphere_fn(center, 0.015), w_obj=14.0), cfg
    )
    assert w_ratio.collision_obj.item() == pytest.approx(terms.collision_obj.item() * (14.0 / 3.5) ** 2, rel=1e-9)


def test_palm_finger_hard_test(robot, scene):
    cfg = SolverConfig()
    fist = qt(robot, scene[0][1]).clone()
    for f in ("index", "middle", "ring", "pinky"):
        for j in ("MCP_FE", "PIP", "DIP"):
            k = robot.joint_index[f"right_{f}_{j}"]
            fist[0, 6 + k] = robot.q_upper[k]
    terms = evaluate_costs(robot, fist, make_targets(robot, cfg, scene), cfg)
    assert terms.min_palm_gap_mm.item() < cfg.m_mm
    assert terms.rejected.item()
    ok = evaluate_costs(robot, qt(robot, scene[0][1]), make_targets(robot, cfg, scene), cfg)
    assert ok.min_palm_gap_mm.item() > cfg.m_mm and not ok.rejected.item()


def test_self_collision_margin(robot, scene):
    cfg = SolverConfig()
    q = qt(robot, scene[0][1])
    terms = evaluate_costs(robot, q, make_targets(robot, cfg, scene), cfg)
    h = robot.self_collision_gaps(robot.link_poses(q)) * 1000
    expect = cfg.w_self**2 * torch.relu(cfg.m_mm - h).pow(2).sum()
    assert terms.collision_self.item() == pytest.approx(expect.item())


def test_no_active_anchors(robot, scene):
    cfg = SolverConfig()
    q, hand, _, pads = scene
    targets = FrameTargets.build(
        robot, cfg, c=pads["c"][0], d=pads["d"][0], force=pads["force"][0], active=np.zeros(len(robot.pad_links), bool)
    )
    terms = evaluate_costs(robot, qt(robot, q[0]), targets, cfg)
    assert terms.contact.item() == 0.0 and terms.s_star_world.shape == (1, 0, 3)


# ------------------------------------------------------------------ devices


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_cpu_agreement(robot, scene):
    q = scene[0]
    cfg = SolverConfig()
    gpu = RobotHand.from_config("sharpa_wave", dtype=torch.float32, device="cuda")
    F = len(robot.pad_links)
    prev_s = np.zeros((F, 3))
    prev_active = np.zeros(F, bool)
    prev_active[[2, 5]] = True
    prev_s[[2, 5]] = robot.pad_points_local[[2, 5], 100].numpy()
    poses = robot.link_poses(qt(robot, q[1]))
    center = (robot.apex_world(poses)[0, 1] - 0.008 * robot.belly_world(poses)[0, 1]).numpy()
    gen = torch.Generator().manual_seed(3)
    qb = qt(robot, q[1]) + 0.01 * torch.randn(32, robot.dof, generator=gen, dtype=robot.dtype)
    out = {}
    for name, r in (("cpu", robot), ("gpu", gpu)):
        c = torch.as_tensor(center, dtype=r.dtype, device=r.device)
        tg = make_targets(
            r, cfg, scene, q_prev=q[0], prev_s=prev_s, prev_active=prev_active, object_fn=_sphere_fn(c, 0.009)
        )
        out[name] = evaluate_costs(r, qb.to(r.device, r.dtype), tg, cfg)
    for k in ("reach", "cone", "anti_slip", "style", "smooth", "collision_self", "collision_obj", "total"):
        a, b = getattr(out["cpu"], k), getattr(out["gpu"], k).double().cpu()
        torch.testing.assert_close(b, a, rtol=2e-3, atol=0.5, msg=k)
    agree = (out["cpu"].s_star_index == out["gpu"].s_star_index.cpu()).double().mean()
    assert agree > 0.95
    assert torch.equal(out["cpu"].rejected, out["gpu"].rejected.cpu())
