"""Tests of the per-frame pseudo-object (LocalPseudoObject: a hull per frame, widened to the
nearest anchor frames where it is degenerate) and the solver instrumentation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.init import robot_hand_sequence
from extreme_motion_retargeting.tasks.dexterous.pseudo_object import (
    DEFAULT_MIN_INRADIUS,
    LocalPseudoObject,
    PseudoObject,
    build_pseudo_object,
    hull_inradius,
)
from extreme_motion_retargeting.tasks.dexterous.result import solver_diagnostics
from extreme_motion_retargeting.tasks.dexterous.setup import robot_contact_anchors
from extreme_motion_retargeting.robots import RobotHand

pytestmark = pytest.mark.filterwarnings("ignore:.*thumb map's training range.*:RuntimeWarning")
REGIONS = ("thumb_distal", "index_distal", "middle_distal", "index_middle")
FORCES = {"thumb_distal": 4.0, "index_distal": 2.0, "middle_distal": 2.0, "index_middle": 1.0}


# --------------------------------------------------------------------------- helpers


def random_frames(T: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return Rotation.random(T, random_state=seed).as_matrix(), rng.uniform(-0.1, 0.1, size=(T, 3))


def brute_depth(points_local: np.ndarray, query_local: np.ndarray) -> np.ndarray:
    """Depth inside conv(points) by an independent route: exact distance to the hull mesh."""
    mesh = trimesh.convex.convex_hull(points_local)
    sd = trimesh.proximity.signed_distance(mesh, query_local)  # positive inside
    return np.clip(sd, 0.0, None)


def cloud_clip(T: int, per_frame: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``local[T, R, 3]`` random anchor centres in the wrist frame, all active."""
    rng = np.random.default_rng(seed)
    local = rng.normal(size=(T, per_frame, 3)) * [0.02, 0.015, 0.01] + rng.normal(size=(T, 1, 3)) * 0.01
    return local, np.ones((T, per_frame), bool)


# --------------------------------------------------------------------------- window hulls


@pytest.mark.parametrize("k", [0, 1, 3])
def test_window_hull_matches_brute_force(k):
    T, R = 7, 6
    rot, org = random_frames(T)
    local, act = cloud_clip(T, R, seed=k)
    # min_inradius = 0: this test checks the hull geometry, not the thickness rule.
    obj = LocalPseudoObject(rot, org, local, act, k=k, min_inradius=0.0)
    rng = np.random.default_rng(10 + k)
    for t in range(T):
        a, b = max(0, t - k), min(T, t + k + 1)
        pts = local[a:b].reshape(-1, 3)
        assert tuple(obj.frame_range[t]) == (a, b) and not obj.widened[t]
        q_local = pts.mean(0) + rng.normal(size=(300, 3)) * 0.02
        q_world = q_local @ rot[t].T + org[t]
        depth = obj.penetration(torch.as_tensor(q_world[None]), t)[0].numpy()
        np.testing.assert_allclose(depth, brute_depth(pts, q_local), atol=1e-9)
        assert (depth > 0).any() and (depth == 0).any()


def test_window_whole_clip_equals_clip_hull():
    T, R = 5, 5
    rot, org = random_frames(T, seed=4)
    local, act = cloud_clip(T, R, seed=4)
    win = LocalPseudoObject(rot, org, local, act, k=T)
    clip = PseudoObject(rot, org, local.reshape(-1, 3))
    assert len(win.hulls) == 1  # every frame shares the one whole-clip hull
    pts = torch.as_tensor(np.random.default_rng(0).normal(size=(3, 200, 3)) * 0.05)
    for t in range(T):
        torch.testing.assert_close(win.penetration(pts, t), clip.penetration(pts, t))


def test_sparse_frames_fall_back_to_a_wider_window():
    T = 9
    rot, org = random_frames(T, seed=1)
    rng = np.random.default_rng(1)
    local = rng.normal(size=(T, 2, 3)) * 0.02
    act = np.ones((T, 2), bool)
    act[4] = False  # an anchor-free frame in the middle
    # 2 points per frame never make a hull alone: every frame is widened.
    obj = LocalPseudoObject(rot, org, local, act, k=0, min_inradius=0.0)
    assert (obj.frame_hull >= 0).all() and obj.widened.all()
    for t in range(T):
        a, b = obj.frame_range[t]
        # One borrowed anchor frame (2 + 2 points) suffices; frame 4 borrows its two neighbours.
        n_pts = int(act[a:b].sum())
        assert n_pts == 4
        hull = obj.hull_at(t)
        np.testing.assert_allclose(hull.equations, ConvexHullSDF(local[a:b][act[a:b]]).equations)
    assert tuple(obj.frame_range[0]) == (0, 2)  # frame 0 + its nearest anchor frame 1
    assert tuple(obj.frame_range[3]) == (2, 4)  # frame 4 is empty: frame 2 (1 away) is nearer than 5 (2 away)
    assert tuple(obj.frame_range[4]) == (3, 6)  # frames 3 and 5 (frame 4 has no anchor)
    # Raising the minimum point count widens further.
    big = LocalPseudoObject(rot, org, local, act, k=0, min_points=8, min_inradius=0.0)
    assert all(int(act[a:b].sum()) >= 8 for a, b in big.frame_range)


def test_coplanar_frame_is_degenerate_and_widened():
    T = 3
    rot, org = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    square = np.array([[0, 0, 0], [0.02, 0, 0], [0, 0.02, 0], [0.02, 0.02, 0], [0.01, 0.01, 0]], float)
    local = np.stack([square, square + [0, 0, 0.01], square + [0, 0, 0.02]])
    act = np.ones((T, 5), bool)
    obj = LocalPseudoObject(rot, org, local, act, k=0)
    assert obj.widened.all()  # each frame alone is planar
    # Frame 1 borrows its nearest anchor frame; 0 and 2 tie, the later one wins: a 20 x 20 x 10 mm box.
    assert tuple(obj.frame_range[1]) == (1, 3) and tuple(obj.frame_range[0]) == (0, 2)
    depth = obj.penetration(torch.as_tensor([[0.01, 0.01, 0.015]], dtype=torch.float64), 1)
    assert depth.item() == pytest.approx(0.005)
    assert obj.inradii[obj.frame_hull[1]] == pytest.approx(0.005)


def test_clip_without_anchors_gives_no_object():
    T = 4
    rot, org = random_frames(T)
    obj = LocalPseudoObject(rot, org, np.zeros((T, 3, 3)), np.zeros((T, 3), bool), k=0)
    assert obj.is_empty and (obj.frame_hull < 0).all()
    assert torch.equal(obj.penetration(torch.zeros(4, 3, dtype=torch.float64), 3), torch.zeros(4, dtype=torch.float64))


def test_hull_is_rigid_with_the_wrist():
    T = 4
    rot, org = random_frames(T, seed=7)
    local, act = cloud_clip(T, 8, seed=7)
    obj = LocalPseudoObject(rot, org, local, act, k=0)
    for t in range(T):
        c = local[t].mean(0)
        p = torch.as_tensor((rot[t] @ c + org[t])[None])
        assert obj.penetration(p, t).item() == pytest.approx(brute_depth(local[t], c[None])[0], abs=1e-9)


# --------------------------------------------------------------------------- thickness and nearest-anchor fallback


def test_hull_inradius_of_known_shapes():
    cube = np.array([[x, y, z] for x in (0, 0.02) for y in (0, 0.02) for z in (0, 0.02)], float)
    assert hull_inradius(ConvexHullSDF(cube)) == pytest.approx(0.01, abs=1e-9)
    slab = cube * [1.0, 1.0, 0.025]  # 20 x 20 x 0.5 mm
    assert hull_inradius(ConvexHullSDF(slab)) == pytest.approx(0.00025, abs=1e-9)
    a = 0.03  # regular tetrahedron of edge a: inradius a / (2 sqrt(6))
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) * a / (2 * np.sqrt(2))
    assert hull_inradius(ConvexHullSDF(tet)) == pytest.approx(a / (2 * np.sqrt(6)), abs=1e-9)
    assert hull_inradius(ConvexHullSDF(np.zeros((3, 3)))) == 0.0
    # No query point is ever deeper than the inradius (random hull, independent depth).
    pts = np.random.default_rng(0).normal(size=(12, 3)) * [0.02, 0.01, 0.004]
    hull = ConvexHullSDF(pts)
    q = torch.as_tensor(np.random.default_rng(1).normal(size=(20000, 3)) * 0.01)
    deepest = float((-hull.lower_bound(q)).max())
    assert 0.0 < deepest <= hull_inradius(hull) + 1e-12


def _sliver(rng: np.random.Generator, thickness: float, n: int = 6) -> np.ndarray:
    """``n`` points spread over 30 x 20 mm with the given thickness (a pinch-like near-flat set)."""
    return rng.uniform(-1, 1, size=(n, 3)) * [0.015, 0.01, thickness / 2]


def test_thin_hull_is_degenerate_and_widened():
    T = 5
    rot, org = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3))
    rng = np.random.default_rng(3)
    # Each frame alone is a 0.5 mm sliver (non-coplanar, so Qhull accepts it); the slivers
    # are stacked along z, so a few frames together make a thick hull.
    local = np.stack([_sliver(rng, 0.0005) + [0, 0, 0.003 * t] for t in range(T)])
    act = np.ones((T, 6), bool)
    old = LocalPseudoObject(rot, org, local, act, k=0, min_inradius=0.0)
    assert not old.widened.any() and all(r < 0.0003 for r in old.inradii)  # point count alone accepts it
    obj = LocalPseudoObject(rot, org, local, act, k=0)
    assert obj.min_inradius == DEFAULT_MIN_INRADIUS == 0.003
    assert obj.widened.all() and (obj.frame_hull >= 0).all()
    for t in range(T):
        a, b = obj.frame_range[t]
        assert a <= t < b
        assert obj.inradii[obj.frame_hull[t]] >= 0.003
        # Minimal: the hull without the borrowed frame farthest from t (the earlier one on a
        # tie) is still too thin.
        far = a if t - a > b - 1 - t else (b - 1 if b - 1 - t > t - a else a)
        sub = (a + 1, b) if far == a else (a, b - 1)
        sub_hull = ConvexHullSDF(local[sub[0] : sub[1]].reshape(-1, 3))
        assert sub[0] >= sub[1] or sub_hull.is_empty or hull_inradius(sub_hull) < 0.003
    # A clip that is thin as a whole has no object even when widened.
    flat = LocalPseudoObject(rot, org, np.stack([_sliver(rng, 0.0005) for _ in range(T)]), act, k=0)
    assert flat.is_empty and flat.widened.all()
    info = obj.info()
    assert info["min_inradius_mm"] == pytest.approx(3.0) and info["inradius_mm_min"] >= 3.0
    assert info["frames_widened"] == info["frames_widened_with_anchors"] == T and info["frames_without_hull"] == 0


def _two_grasps(T: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rot, org = random_frames(T, seed=11)
    rng = np.random.default_rng(11)
    local = np.zeros((T, 3, 3))
    act = np.zeros((T, 3), bool)
    for lo, hi, shift in ((20, 30, 0.0), (250, 260, 0.05)):
        for t in range(lo, hi):
            local[t] = rng.normal(size=(3, 3)) * 0.01 + shift  # 3 points: no frame alone makes a hull
            act[t] = True
    return rot, org, local, act


def test_anchor_free_frames_borrow_the_nearest_anchor_frames():
    rot, org, local, act = _two_grasps()
    anchor_frames = np.flatnonzero(act.any(1))
    obj = LocalPseudoObject(rot, org, local, act, k=0)
    for t in (0, 100, 140, 200, 240, 25, 255, 299):
        a, b = (int(x) for x in obj.frame_range[t])
        used = anchor_frames[(anchor_frames >= a) & (anchor_frames < b)]
        # Brute force: anchor frames ordered by distance to t (the later one first on a tie);
        # the hull holds the shortest valid prefix of that order.
        order = sorted(anchor_frames, key=lambda f: (abs(f - t), -f))
        m = next(
            m
            for m in range(1, len(order) + 1)
            if (h := ConvexHullSDF(local[sorted(order[:m])][act[sorted(order[:m])]])).equations.size
            and hull_inradius(h) >= obj.min_inradius
        )
        assert sorted(used) == sorted(order[:m]), t
        assert b - a == used.max() + 1 - used.min()  # the range spans the borrowed anchor frames only
        # One grasp only: the range never mixes the two grasps (they are 220 frames apart).
        assert used.max() < 30 or used.min() >= 250, t
    # Frame 140 is 110 frames from frame 250 and 111 from frame 29: it borrows the later grasp.
    assert obj.frame_range[140][0] >= 250
    assert obj.frame_range[100][1] <= 30 and obj.frame_range[240][0] >= 250


# --------------------------------------------------------------------------- builder / config


def test_build_pseudo_object_is_the_per_frame_hull():
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    q = _grasp(robot, 5)
    hand = robot_hand_sequence(robot, q)
    anchors = robot_contact_anchors(robot, q, {r: None for r in REGIONS}, force=FORCES)
    cfg = SolverConfig()
    ref = PseudoObject.from_anchors(hand, anchors)
    default = build_pseudo_object(hand, anchors, cfg)
    assert isinstance(default, LocalPseudoObject) and default.k == 0
    assert default.min_points == 4 and default.min_inradius == pytest.approx(0.003)
    thin = build_pseudo_object(hand, anchors, cfg.replace(pseudo_min_inradius_mm=0.5))
    assert thin.min_inradius == pytest.approx(0.0005)
    np.testing.assert_array_equal(default.points_local, ref.points_local)  # same palm exclusion
    for t in range(hand.num_frames):  # 4 regions -> 4 non-coplanar points of frame t alone
        a, b = default.frame_range[t]
        assert (a, b) == (t, t + 1) and not default.widened[t]
        own = default._local[t][default._active[t]]  # frame t's own non-palm anchor centres
        np.testing.assert_allclose(default.hull_at(t).equations, ConvexHullSDF(own).equations)


def test_config_validation():
    with pytest.raises(ValueError):
        SolverConfig(pseudo_min_points=3)
    with pytest.raises(ValueError):
        SolverConfig(pseudo_min_inradius_mm=-1.0)
    assert SolverConfig().pseudo_min_inradius_mm == 3.0 == SolverConfig().delta_max_mm


# --------------------------------------------------------------------------- helpers and diagnostics


def _grasp(robot: RobotHand, T: int) -> np.ndarray:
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
    t = np.array([0.1, 0.0, 0.2]) + s * np.array([0.0, 0.02, 0.0])
    w = np.array([0.1, -0.2, 0.3]) + s * np.array([0.0, 0.1, 0.0])
    return np.concatenate([t, w, th], axis=1)


def test_solver_diagnostics_with_human_depth():
    log = [
        {
            "all_rejected_iterations": n,
            "feasible": True,
            "max_penetration_mm": 1.0,
            "init_rejected": n > 0,
            "init_max_penetration_mm": 4.0 if n else 1.0,
            "hard_allow_mm": 3.0,
        }
        for n in (0, 2, 4, 0)
    ]
    info = {"human_penetration_mm": np.array([1.0, 5.0, 10.0, 20.0])}
    active = np.array([[False], [True], [True], [True]])
    d = solver_diagnostics(log, info, active, SolverConfig())
    assert d["all_rejected_frac"] == pytest.approx(6 / 4) and d["all_rejected_iterations_per_frame"] == 1.5
    assert d["human_depth_mm_median"] == 7.5 and d["human_depth_mm_median_anchor_frames"] == 10.0
    assert d["human_depth_mm_p90"] == pytest.approx(np.percentile([1, 5, 10, 20], 90))
    assert d["human_depth_frac_gt_delta_max"] == 0.75
    assert d["q_init_reject_frac"] == 0.5 and d["q_init_pen_reject_frac"] == 0.5


def test_metrics_store_shell_and_cavity_separately():
    from extreme_motion_retargeting.eval.metrics import ClipMetrics, aggregate, evaluate_trajectory
    from extreme_motion_retargeting.geometry.cavity import cavity_fill

    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    T = 3
    q = _grasp(robot, T)
    anchors = robot_contact_anchors(robot, q, {r: None for r in REGIONS}, force=FORCES)
    with torch.no_grad():
        surf = robot.hand_surface_world(robot.link_poses(torch.as_tensor(q, dtype=robot.dtype)))[0].double().numpy()
    # An open cup (bottom + side walls) around the hand's centre: the shell is thin, the
    # filled solid holds the cavity.
    centre = surf.mean(0)
    cup = trimesh.creation.annulus(r_min=0.035, r_max=0.04, height=0.06)
    base = trimesh.creation.cylinder(radius=0.04, height=0.005)
    base.apply_translation([0, 0, -0.03])
    mesh = trimesh.util.concatenate([cup, base])
    pose = np.eye(4)
    pose[:3, 3] = centre
    solid = cavity_fill(mesh, 0.002)
    m = evaluate_trajectory(
        robot, q, anchors, object_mesh=mesh, object_poses=np.tile(pose, (T, 1, 1)), penetration_solid=solid
    )
    assert m.penetration_shell_mm is not None and m.penetration_cavity_mm is not None
    np.testing.assert_allclose(m.penetration_mm, np.maximum(m.penetration_shell_mm, m.penetration_cavity_mm))
    s = m.summary()
    assert s["pen_mm_median_shell"] == pytest.approx(float(np.median(m.penetration_shell_mm[m.frame_has_anchor])))
    back = ClipMetrics.from_npz_dict(m.to_npz_dict("x_"), "x_")
    np.testing.assert_array_equal(back.penetration_cavity_mm, m.penetration_cavity_mm)
    agg = aggregate([m])
    assert agg["pen_mm_tab1_shell"] == pytest.approx(s["pen_mm_median_shell"])
    assert agg["pen_mm_tab1_cavity"] == pytest.approx(s["pen_mm_median_cavity"])
    shell_only = evaluate_trajectory(robot, q, anchors, object_mesh=mesh, object_poses=np.tile(pose, (T, 1, 1)))
    assert shell_only.penetration_cavity_mm is None
    np.testing.assert_array_equal(shell_only.penetration_shell_mm, shell_only.penetration_mm)
    assert shell_only.summary()["pen_mm_median_cavity"] is None


def test_human_eq18_on_a_synthetic_clip():
    from extreme_motion_retargeting.eval.bench import human_eq18, make_clip

    clip = make_clip("tripod_sphere", 0, "pressure", frames=slice(40, 46))
    out = human_eq18(clip)
    assert out["human_pen_mm_median_shell"] is not None and out["human_pen_mm_median_cavity"] is None
    assert out["human_pen_mm_median"] == out["human_pen_mm_median_shell"] >= 0.0
