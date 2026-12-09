"""Tests for extreme_motion_retargeting.robots.hand_model.RobotHand and the derived SHARPA Wave pad geometry."""

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
import trimesh
from extreme_motion_retargeting.geometry.mesh import point_mesh_distance
from extreme_motion_retargeting.geometry.rotations import (
    axis_angle_to_matrix,
    invert_transform,
    make_transform,
    transform_points,
)
from extreme_motion_retargeting.robots import FINGERS, SEGMENTS, RobotConfig, RobotHand
from extreme_motion_retargeting.robots.pad_geometry import HandGeometry, cache_key

DT = torch.float64
REGIONS = [f"{f}_{s}" for f in FINGERS for s in SEGMENTS] + ["palm", "upper_palm", "pinky_base"]


@pytest.fixture(scope="module")
def hand() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=DT)


def _q(
    hand: RobotHand, theta: torch.Tensor, t: torch.Tensor | None = None, omega: torch.Tensor | None = None
) -> torch.Tensor:
    B = theta.shape[0]
    t = torch.zeros(B, 3, dtype=DT) if t is None else t
    omega = torch.zeros(B, 3, dtype=DT) if omega is None else omega
    return hand.join_q(t, omega, theta)


def _flexed(hand: RobotHand, fraction: float) -> torch.Tensor:
    theta = torch.zeros(hand.n_joints, dtype=DT)
    for idx in hand.flexion_joint_index.values():
        theta[idx] = fraction * hand.q_upper[idx]
    return theta


def _random_q(hand: RobotHand, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    theta = hand.q_lower + torch.rand(n, hand.n_joints, generator=g, dtype=DT) * (hand.q_upper - hand.q_lower)
    return _q(hand, theta, torch.randn(n, 3, generator=g, dtype=DT) * 0.1, torch.randn(n, 3, generator=g, dtype=DT))


def test_layout_and_limits(hand: RobotHand) -> None:
    assert hand.n_joints == 22 and hand.dof == 28
    assert hand.q_lower.shape == (22,) and (hand.q_lower < hand.q_upper).all()
    q = _random_q(hand, 4)
    t, omega, theta = hand.split_q(q)
    assert t.shape == (4, 3) and omega.shape == (4, 3) and theta.shape == (4, 22)
    assert torch.equal(hand.join_q(t, omega, theta), q)
    assert (hand.clamp_theta(theta * 10) <= hand.q_upper).all()


def test_link_poses_batched_and_consistent(hand: RobotHand) -> None:
    q = _random_q(hand, 6)
    poses = hand.link_poses(q)
    assert poses.shape == (6, len(hand.link_names), 4, 4)
    t, omega, theta = hand.split_q(q)
    wrist = make_transform(axis_angle_to_matrix(omega), t)
    local = hand.link_poses_from_theta(theta)
    assert torch.allclose(poses, wrist[:, None] @ local, atol=1e-12)
    assert torch.allclose(poses[:, hand.link_index["right_hand_C_MC"]], wrist, atol=1e-12)
    single = torch.stack([hand.link_poses(q[i : i + 1])[0] for i in range(6)])
    assert torch.allclose(poses, single, atol=1e-12)
    assert hand.link_poses(q.reshape(2, 3, -1)).shape == (2, 3, len(hand.link_names), 4, 4)


def test_world_features_are_rigid(hand: RobotHand) -> None:
    q = _random_q(hand, 3)
    poses = hand.link_poses(q)
    rest = hand.link_poses(_q(hand, hand.split_q(q)[2]))
    wrist = hand.wrist_transform(q)
    R, t = wrist[:, :3, :3], wrist[:, :3, 3]
    apex, apex_rest = hand.apex_world(poses), hand.apex_world(rest)
    assert torch.allclose(apex, apex_rest @ R.transpose(-1, -2) + t[:, None], atol=1e-12)
    assert torch.allclose(hand.belly_world(poses), hand.belly_world(rest) @ R.transpose(-1, -2), atol=1e-12)
    pads = hand.pad_points_world(poses)
    assert pads.shape == (3, len(hand.pad_links), hand.pad_points_local.shape[1], 3)
    sub = torch.tensor([2, 5])
    assert torch.allclose(hand.pad_points_world(poses, sub), pads[:, sub])
    surf = hand.hand_surface_world(poses)
    assert surf.shape == (3, hand.hand_surface_local.shape[0], 3)
    # Per-sample reference transform.
    T = poses[:, hand.hand_surface_link_index]
    ref = (T[..., :3, :3] @ hand.hand_surface_local[None, :, :, None]).squeeze(-1) + T[..., :3, 3]
    assert torch.allclose(surf, ref, atol=1e-12)
    assert torch.allclose(hand.long_axis_world(poses).norm(dim=-1), torch.ones(3, len(hand.pad_links), dtype=DT))


def test_semantic_map_and_pad_samples(hand: RobotHand) -> None:
    assert set(hand.semantic_map) == set(REGIONS)
    assert hand.semantic_map["palm"] == hand.semantic_map["upper_palm"] == "right_hand_C_MC"
    assert hand.semantic_map["pinky_base"] == "right_pinky_MC"
    assert hand.semantic_map["thumb_proximal"] == "right_thumb_MC"
    assert hand.semantic_map["index_distal"] == "right_index_DP"
    for region in REGIONS:
        f = hand.region_pad_index[region]
        assert f is not None and hand.pad_links[f] == hand.semantic_map[region]
        assert hand.pad_valid[f].sum() > 100, region
        assert hand.pad_palmar_mask[f].sum() > 20, region
    assert not (hand.pad_palmar_mask & ~hand.pad_valid).any()
    n = hand.pad_normals_local[hand.pad_valid]
    assert torch.allclose(n.norm(dim=-1), torch.ones(n.shape[0], dtype=DT))
    # Palmar mask = normal within 60 deg of the palmar direction, or on a tactile component.
    cos = (hand.pad_normals_local * hand.palmar_dir_local[:, None]).sum(-1)
    assert torch.equal(hand.pad_palmar_mask, hand.pad_valid & ((cos > 0.5) | hand.pad_tactile_mask))
    distal = set(hand.tip_pad_index.tolist())
    for f in range(len(hand.pad_links)):
        assert bool(hand.pad_tactile_mask[f].any()) == (f in distal), hand.pad_links[f]
    # Distal pads include the elastomer: samples beyond the DP collision mesh's palmar extent.
    dp_mesh = hand.kinematics.collision["right_index_DP"][0].load()
    f = hand.pad_index["right_index_DP"]
    palmar_height = (hand.pad_points_local[f][hand.pad_valid[f]] @ hand.palmar_dir_local[f]).max()
    assert palmar_height > (dp_mesh.vertices @ hand.palmar_dir_local[f].numpy()).max() + 5e-4


def _pad_mesh(hand: RobotHand, link: str) -> trimesh.Trimesh:
    """Union of the pad's collision meshes (e.g. DP + elastomer) in the ``link`` frame."""
    rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))[0]
    parts = []
    for comp in hand.config.pad_links_of(link):
        mesh = hand.kinematics.collision[comp][0].load()
        mesh.apply_transform((torch.linalg.inv(rest[hand.link_index[link]]) @ rest[hand.link_index[comp]]).numpy())
        parts.append(mesh)
    return trimesh.util.concatenate(parts)


def test_elastomer_tip_and_sides_are_palmar(hand: RobotHand) -> None:
    """Regression: the whole exposed elastomer (tip and sides too) is on the palmar face."""
    for i, finger in enumerate(FINGERS):
        f = int(hand.tip_pad_index[i])
        tactile = hand.pad_tactile_mask[f]
        assert tactile.sum() > 100 and hand.pad_palmar_mask[f][tactile].all(), finger
        tip_facing = tactile & ((hand.pad_normals_local[f] @ hand.long_axis_local[f]) > 0.5)
        assert tip_facing.sum() > 10 and hand.pad_palmar_mask[f][tip_facing].all(), finger
        # Tactile samples lie on the elastomer collision mesh (a subset, for speed).
        el = f"right_{finger}_elastomer"
        rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))[0]
        rel = (torch.linalg.inv(rest[hand.link_index[el]]) @ rest[hand.link_index[f"right_{finger}_DP"]]).numpy()
        el_mesh = hand.kinematics.collision[el][0].load()
        pts = hand.pad_points_local[f][tactile].numpy()[::8] @ rel[:3, :3].T + rel[:3, 3]
        d, _, _ = point_mesh_distance(pts, el_mesh.vertices, el_mesh.faces)
        assert d.max() < 1e-9, finger


def test_pad_samples_lie_on_collision_surface(hand: RobotHand) -> None:
    for link in ("right_index_MP", "right_thumb_PP", "right_hand_C_MC"):
        f = hand.pad_index[link]
        mesh = hand.kinematics.collision[link][0].load()
        d, _, _ = point_mesh_distance(hand.pad_points_local[f][hand.pad_valid[f]].numpy(), mesh.vertices, mesh.faces)
        assert d.max() < 1e-9, link


def _palm_target(hand: RobotHand, poses: torch.Tensor) -> torch.Tensor:
    """A point 2 cm in front of the palm-hull centroid (just off the palmar face), world frame."""
    palm = poses[:, hand.palm_link_index]
    centre = torch.as_tensor(hand.geometry.palm_hull_points.mean(axis=0), dtype=DT)
    normal = torch.as_tensor(hand.geometry.palm_normal, dtype=DT)
    return (palm[:, :3, :3] @ (centre + 0.02 * normal)) + palm[:, :3, 3]


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.7])
def test_palmar_directions_face_the_palm(hand: RobotHand, fraction: float) -> None:
    theta = _flexed(hand, fraction)[None]
    poses = hand.link_poses(_q(hand, theta))
    target = _palm_target(hand, poses)
    palmar = hand.palmar_dir_world(poses)[0]
    for finger, spec in hand.config.fingers.items():
        for seg in SEGMENTS:
            link = spec.segment_links[seg]
            f = hand.pad_index[link]
            centre = (
                poses[0, hand.link_index[link], :3, :3] @ hand.pad_points_local[f][hand.pad_valid[f]].mean(0)
            ) + poses[0, hand.link_index[link], :3, 3]
            to_palm = target[0] - centre
            assert (palmar[f] @ to_palm) > 0, (finger, seg, fraction)


def test_flexion_moves_distal_end_along_palmar_direction(hand: RobotHand) -> None:
    theta = _flexed(hand, 0.4)[None]
    eps = 1e-4
    for finger, spec in hand.config.fingers.items():
        for k, seg in enumerate(SEGMENTS):
            link = spec.segment_links[seg]
            end = spec.segment_links[SEGMENTS[k + 1]] if k + 1 < len(SEGMENTS) else spec.tip_frame
            j = hand.joint_index[spec.flexion_joints[k]]
            moved = theta.clone()
            moved[0, j] += eps
            p0 = hand.link_poses(_q(hand, theta))
            p1 = hand.link_poses(_q(hand, moved))
            v = p1[0, hand.link_index[end], :3, 3] - p0[0, hand.link_index[end], :3, 3]
            palmar = hand.palmar_dir_world(p0)[0, hand.pad_index[link]]
            assert (v / v.norm()) @ palmar > 0.95, (finger, seg)


def test_flexion_sign_matches_pad_side(hand: RobotHand) -> None:
    """Independent check of flexion_sign: the elastomer (tactile pad) is on the palmar side."""
    for finger in FINGERS:
        dp, el = f"right_{finger}_DP", f"right_{finger}_elastomer"
        mesh = hand.kinematics.collision[el][0].load()
        rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))[0]
        rel = (torch.linalg.inv(rest[hand.link_index[dp]]) @ rest[hand.link_index[el]]).numpy()
        centroid = rel[:3, :3] @ mesh.centroid + rel[:3, 3]
        assert centroid @ hand.palmar_dir_local[hand.pad_index[dp]].numpy() > 0, finger
        # Flexion joints mostly range over positive angles.
        for j in hand.flexion_joint_index[finger]:
            assert hand.q_upper[j] > abs(hand.q_lower[j])


def test_abduction_sign_points_toward_thumb(hand: RobotHand) -> None:
    """Eq. 6 is positive toward the thumb: theta_AA = abduction_sign * angle moves the tip there."""
    assert set(hand.abduction_sign) == set(FINGERS[1:])
    assert all(s == -1.0 for s in hand.abduction_sign.values())  # SHARPA: +MCP_AA spreads toward the pinky
    rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))
    W = hand.rest_palm_frame()
    thumbward = -W[:, 1]  # -a of Eq. 7
    for finger, sign in hand.abduction_sign.items():
        theta = torch.zeros(1, hand.n_joints, dtype=DT)
        theta[0, hand.abduction_joint_index[finger][0]] = sign * 0.1
        moved = hand.link_poses(_q(hand, theta))
        tip = hand.link_index[hand.config.fingers[finger].tip_frame]
        step = moved[0, tip, :3, 3] - rest[0, tip, :3, 3]
        assert step @ thumbward > 0.8 * step.norm(), finger


def test_flexion_closes_fingertips_toward_palm(hand: RobotHand) -> None:
    dists = []
    for fraction in (0.0, 0.5):
        poses = hand.link_poses(_q(hand, _flexed(hand, fraction)[None]))
        target = _palm_target(hand, poses)
        dists.append((hand.apex_world(poses)[0] - target).norm(dim=-1))
    assert (dists[1] < dists[0]).all()


def test_apex_and_belly(hand: RobotHand) -> None:
    cos = (hand.pad_normals_local * hand.palmar_dir_local[:, None]).sum(-1)
    cone = hand.pad_valid & (cos > 0.5)  # the apex is searched on the geometric palmar face
    for i, finger in enumerate(FINGERS):
        f = int(hand.tip_pad_index[i])
        pts = hand.pad_points_local[f][cone[f]]
        assert (pts - hand.apex_local[i]).norm(dim=-1).min() < 1e-12  # apex is a palmar sample
        assert torch.isclose(hand.belly_local[i].norm(), torch.tensor(1.0, dtype=DT))
        assert hand.belly_local[i] @ hand.palmar_dir_local[f] > 0.9
        # Apex in the distal 2/3 of the pad and at (within 1 mm of) maximal protrusion.
        t = hand.pad_points_local[f][hand.pad_valid[f]] @ hand.long_axis_local[f]
        a = hand.apex_local[i] @ hand.long_axis_local[f]
        assert a >= t.max() - 2.0 / 3.0 * (t.max() - t.min()) - 1e-12
        height = pts @ hand.palmar_dir_local[f]
        assert hand.apex_local[i] @ hand.palmar_dir_local[f] >= height.max() - 1e-3 - 1e-12
        assert hand.tip_link_index[i] == hand.link_index[f"right_{finger}_DP"]


def test_centerline_follows_palmar_surface(hand: RobotHand) -> None:
    nodes = hand.centerline_nodes_local
    K = nodes.shape[1]
    assert torch.equal(hand.centerline_local, nodes[:, [0, -1]])
    for spec in hand.config.fingers.values():
        for seg in SEGMENTS:
            link = spec.segment_links[seg]
            f = hand.pad_index[link]
            # Nodes advance along the long axis; the profile peaks on the palmar side (near the
            # joints it may dip below the joint axis where the pad is cut away for clearance).
            t = nodes[f] @ hand.long_axis_local[f]
            assert (t.diff() > 0).all() and (nodes[f] @ hand.palmar_dir_local[f]).max() > 2e-3, link
            if seg == "proximal":
                continue  # the pad does not reach the MCP / CMC joint (alpha_f = 0 there, Tab. 5)
            # Regression: the polyline lies on the pad surface, not on a chord cutting through it.
            # trimesh is inexact by up to ~0.02 mm on sliver triangles; ample for 0.5 mm here.
            _, d, _ = trimesh.proximity.closest_point(_pad_mesh(hand, link), nodes[f].numpy())
            # Away from the joint gap at u ~ 0 (no pad material there) it is within 0.5 mm.
            inner = slice(K // 4, K - 1)
            assert d[inner].max() < 5e-4 and d.max() < 1e-2, (link, d)


def test_centerline_point_interpolates_nodes(hand: RobotHand) -> None:
    nodes = hand.centerline_nodes_local
    K = nodes.shape[1]
    pads = torch.tensor([0, 2, 5, 5, 16])
    u = torch.tensor([0.0, 1.0, 1.0 / (K - 1), 0.5 / (K - 1), 1.7])  # last one is clipped to 1
    psi = hand.centerline_point_local(u, pads)
    expected = torch.stack((nodes[0, 0], nodes[2, -1], nodes[5, 1], 0.5 * (nodes[5, 0] + nodes[5, 1]), nodes[16, -1]))
    assert torch.allclose(psi, expected, atol=1e-12)
    poses = hand.link_poses(_random_q(hand, 3))
    world = hand.centerline_point_world(poses, u, pads)
    T = poses[:, hand.pad_link_index[pads]]
    ref = (T[..., :3, :3] @ psi[None, :, :, None]).squeeze(-1) + T[..., :3, 3]
    assert world.shape == (3, 5, 3) and torch.allclose(world, ref, atol=1e-12)


def test_collision_gaps(hand: RobotHand) -> None:
    assert len(hand.finger_pairs) == 10 and len(hand.capsules) == 15
    rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))
    gaps = hand.self_collision_gaps(rest)[0]
    assert gaps.shape == (10,) and torch.isfinite(gaps).all() and (gaps > 0).all()
    # Brute-force minimum over the capsule pairs of the (index, middle) pair.
    p0, p1 = hand.capsules_world(rest)
    caps = {f: [c for c, g in enumerate(hand.capsule_fingers) if g == f] for f in FINGERS}
    s = torch.linspace(0, 1, 201, dtype=DT)
    best = min(
        (torch.cdist(p0[0, a] + s[:, None] * (p1[0, a] - p0[0, a]), p0[0, b] + s[:, None] * (p1[0, b] - p0[0, b])).min()
         - hand.capsule_radius[a] - hand.capsule_radius[b])
        for a in caps["index"] for b in caps["middle"]
    )
    k = hand.finger_pairs.index(("index", "middle"))
    assert abs(float(gaps[k] - best)) < 1e-4
    # The hard palm-finger test passes at rest and fails when a fingertip is pushed into the palm.
    palm_gaps = hand.palm_finger_gaps(rest)[0]
    assert palm_gaps.shape == (len(hand.palm_test_capsules),) and (palm_gaps > 0.006).all()
    tested = {hand.capsule_segments[c] for c in hand.palm_test_capsules.tolist()}
    assert tested == {"middle", "distal"}
    assert len(hand.palm_finger_pairs) == len(hand.palm_test_capsules)
    link, p0_local, p1_local, radius = hand.capsules[0]  # plain (link, p0, p1, radius) tuples
    assert link == "right_thumb_MC" and radius > 0 and p0_local.shape == p1_local.shape == (3,)
    fist = hand.link_poses(_q(hand, hand.q_upper[None].clone()))
    assert (hand.palm_finger_gaps(fist)[0] < 0.006).any()


def test_palm_finger_gaps_match_brute_force(hand: RobotHand) -> None:
    """Regression: the gap is the exact hull distance of the link surface, not of a thin capsule."""
    theta = torch.stack([_flexed(hand, fr) for fr in (0.0, 0.85, 1.0)])
    g = torch.Generator().manual_seed(1)
    theta = hand.clamp_theta(
        torch.cat((theta, theta[1:2] + 0.1 * torch.randn(1, hand.n_joints, generator=g, dtype=DT)))
    )
    poses = hand.link_poses(_q(hand, theta))
    rel = invert_transform(poses[:, hand.palm_link_index])[:, None] @ poses[:, hand.palm_test_link_index]
    pts = transform_points(rel, hand.palm_test_points_local)
    # Exact hull distance of every sample closer than 2 cm (all that matters below 1 cm).
    brute = hand.palm_hull.signed_distance(pts, exact_within=0.02).amin(dim=-1)
    gaps = hand.palm_finger_gaps(poses, exact_within=0.01)
    near = brute < 0.01
    assert near.any() and (~near).any()
    assert torch.allclose(gaps[near], brute[near], atol=1e-12)
    assert (gaps[~near] >= 0.01).all() and (gaps[~near] <= brute[~near] + 1e-12).all()
    # The surface reaches beyond the lateral-radius capsules toward the palm (the old test
    # over-estimated the clearance there).
    for k, c in enumerate(hand.palm_test_capsules.tolist()):
        p0, p1 = hand.capsule_p0[c], hand.capsule_p1[c]
        local = hand.palm_test_points_local[k]
        axis = p1 - p0
        u = (((local - p0) @ axis) / (axis @ axis)).clamp(0, 1)
        radial = (local - p0 - u[:, None] * axis).norm(dim=-1)
        assert radial.max() > hand.capsule_radius[c] and radial.max() <= hand.palm_test_cover_radius[k] + 1e-12


def test_hand_surface_covers_visual_only_links(hand: RobotHand) -> None:
    """Regression: links without collision geometry are sampled from their visual mesh."""
    for link in ("right_thumb_CMC_VL", "right_thumb_MCP_VL"):
        assert not hand.kinematics.collision[link] and hand.kinematics.visual[link]
        assert link in hand.geometry.surface_links
        mesh = hand.kinematics.visual[link][0].load()
        pts = hand.hand_surface_local[hand.hand_surface_link_index == hand.link_index[link]].numpy()
        assert len(pts) > 20
        d, _, _ = point_mesh_distance(pts, mesh.vertices, mesh.faces)
        assert d.max() < 1e-9, link


def test_merge_region_anchors(hand: RobotHand) -> None:
    palm = hand.region_pad_index["palm"]
    assert hand.pad_regions[palm] == ["palm", "upper_palm"]
    assert all(len(r) == 1 for f, r in hand.pad_regions.items() if f != palm)
    regions = ["index_distal", "palm", "upper_palm", "thumb_distal"]
    c = np.zeros((3, 4, 3))
    d = np.zeros((3, 4, 3))
    c[:, 1], c[:, 2] = [0.0, 0.0, 0.0], [0.03, 0.0, 0.0]
    d[:, 1], d[:, 2] = [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]
    c[:, 0], d[:, 0] = [0.1, 0.0, 0.0], [1.0, 0.0, 0.0]
    force = np.array([[2.0, 1.0, 3.0, 0.0], [2.0, 0.0, 0.0, 0.0], [0.0, 4.0, 4.0, 1.0]])
    active = np.array([[True, True, True, False], [True, True, True, False], [False, True, False, False]])
    cp, dp, fp, ap = hand.merge_region_anchors(regions, c, d, force, active)
    F = len(hand.pad_links)
    assert cp.shape == dp.shape == (3, F, 3) and fp.shape == ap.shape == (3, F)
    idx = hand.region_pad_index["index_distal"]
    # Frame 0: force-weighted centroid (weights 1 and 3) of the two palm regions.
    assert ap[0, palm] and np.isclose(fp[0, palm], 4.0)
    np.testing.assert_allclose(cp[0, palm], [0.0225, 0.0, 0.0])
    np.testing.assert_allclose(dp[0, palm], np.array([0.0, 3.0, 1.0]) / np.sqrt(10.0))
    np.testing.assert_allclose(cp[0, idx], c[0, 0])
    np.testing.assert_allclose(dp[0, idx], d[0, 0])
    # Frame 1: zero total force on the palm -> equal weights of the active regions.
    np.testing.assert_allclose(cp[1, palm], [0.015, 0.0, 0.0])
    # Frame 2: only one palm region active; inactive pads are zero.
    np.testing.assert_allclose(cp[2, palm], c[2, 1])
    np.testing.assert_allclose(fp[2, palm], 4.0)
    assert not ap[2, idx] and not ap[:, hand.region_pad_index["thumb_distal"]].any()
    assert (cp[2, idx] == 0).all() and fp[2, idx] == 0
    assert ap.sum() == 5  # (index, palm), (index, palm), (palm)


def test_rest_palm_frame(hand: RobotHand) -> None:
    W = hand.rest_palm_frame()
    assert torch.allclose(W.T @ W, torch.eye(3, dtype=DT), atol=1e-12)
    assert torch.isclose(torch.linalg.det(W), torch.tensor(1.0, dtype=DT))
    rest = hand.link_poses(torch.zeros(1, hand.dof, dtype=DT))[0]
    expected = rest[hand.link_index["right_middle_MCP_VL"], :3, 3] - rest[hand.link_index["right_hand_C_MC"], :3, 3]
    assert torch.allclose(W[:, 0], expected / expected.norm())
    assert hand.palm_keypoints_rest.shape == (4, 3)


def test_geometry_cache_round_trip(hand: RobotHand, tmp_path) -> None:
    path = tmp_path / "geom.npz"
    hand.geometry.save(path)
    loaded = HandGeometry.load(path)
    for name, value in vars(hand.geometry).items():
        other = getattr(loaded, name)
        if isinstance(value, list):
            assert value == other
            assert not any("/" in v or "\\" in v for v in value)  # names only, no paths
        else:
            np.testing.assert_array_equal(value, other)


def test_concurrent_saves_do_not_collide(hand: RobotHand, tmp_path) -> None:
    """Regression: concurrent writers of one cache file used to share a temporary name."""
    path = tmp_path / "geom.npz"
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda _: hand.geometry.save(path), range(12)))
    np.testing.assert_array_equal(HandGeometry.load(path).pad_points, hand.geometry.pad_points)
    assert [p.name for p in tmp_path.iterdir()] == ["geom.npz"]


def test_cache_key_tracks_effective_parameters(hand: RobotHand) -> None:
    """Regression: the key must change with GeometryParams defaults or programmatic edits."""
    cfg = RobotConfig.load("sharpa_wave")
    key = cache_key(cfg, hand.kinematics)
    assert key == cache_key(RobotConfig.load("sharpa_wave"), hand.kinematics)
    for change in ({"palmar_cos": 0.9}, {"pad_spacing": 0.003}, {"centerline_nodes": 9}):
        other = dataclasses.replace(cfg, geometry=dataclasses.replace(cfg.geometry, **change))
        assert cache_key(other, hand.kinematics) != key, change
    assert cache_key(dataclasses.replace(cfg, flexion_sign=-1.0), hand.kinematics) != key


def test_rebuild_is_deterministic(hand: RobotHand, tmp_path) -> None:
    fresh = RobotHand.from_config("sharpa_wave", dtype=DT, cache_dir=tmp_path, rebuild=True)
    assert list(tmp_path.glob("sharpa_wave_geometry_*.npz"))
    assert torch.equal(fresh.pad_points_local, hand.pad_points_local)
    assert torch.equal(fresh.apex_local, hand.apex_local)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_matches_cpu(hand: RobotHand) -> None:
    gpu = RobotHand.from_config("sharpa_wave", dtype=torch.float32, device="cuda")
    q = _random_q(hand, 64)
    poses_cpu = hand.link_poses(q)
    poses_gpu = gpu.link_poses(q.float().cuda())
    assert poses_gpu.device.type == "cuda" and poses_gpu.shape == poses_cpu.shape
    assert torch.allclose(poses_gpu.double().cpu(), poses_cpu, atol=1e-5)
    assert torch.allclose(gpu.apex_world(poses_gpu).double().cpu(), hand.apex_world(poses_cpu), atol=1e-5)
    assert torch.allclose(
        gpu.self_collision_gaps(poses_gpu).double().cpu(), hand.self_collision_gaps(poses_cpu), atol=1e-5
    )
    assert torch.allclose(gpu.palm_finger_gaps(poses_gpu).double().cpu(), hand.palm_finger_gaps(poses_cpu), atol=1e-4)
    assert gpu.hand_surface_world(poses_gpu).shape == (64, hand.hand_surface_local.shape[0], 3)


def _derive_dex5():
    import importlib.util

    from extreme_motion_retargeting.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location("emr_derive_dex5", REPO_ROOT / "scripts" / "setup" / "derive_dex5.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_derive_dex5_fixes_vendor_joints_and_caps_both_hands(tmp_path) -> None:
    """scripts/setup/derive_dex5.py on the vendor Dex5-1 URDFs: the left ring abduction joint is named Roll_41L,
    no joint keeps a zero effort or velocity (Roll_41R / Roll_51R had velocity 0), and both hands get the five
    fingertip caps on the palmar side (+y of the distal links, from the distal joints' axes and limits)."""
    from extreme_motion_retargeting.paths import ASSETS_DIR

    src = ASSETS_DIR / "robots" / "unitree_dex5"
    if not (src / "Dex5-URDF-L" / "Dex5-URDF-L.urdf").is_file():
        pytest.skip("vendor Dex5-1 URDFs not installed")
    mod = _derive_dex5()
    mod.ASSETS_DIR = tmp_path  # write under tmp_path (paths in the report are relative to it)
    info = {side: mod.derive(side, src, tmp_path / "unitree_dex5_emr") for side in ("right", "left")}
    for side, s in (("right", "R"), ("left", "L")):
        text = (tmp_path / "unitree_dex5_emr" / f"Dex5-URDF-{s}" / f"dex5_{side}_emr.urdf").read_text(encoding="utf-8")
        lim = mod.joint_limits(text)
        assert all(v["velocity"] > 0 and v["effort"] > 0 for v in lim.values()), side
        assert set(info[side]["fingertip_caps"]) == set(mod.FINGERS)
        for finger, k in mod.FINGERS.items():
            assert f'<link name="{finger}_cap_{s}">' in text
            np.testing.assert_allclose(mod.palmar_axis(lim[f"Pitch_{k}4{s}"]), [0.0, 1.0, 0.0], atol=1e-12)
    left = (tmp_path / "unitree_dex5_emr" / "Dex5-URDF-L" / "dex5_left_emr.urdf").read_text(encoding="utf-8")
    assert '<joint name="Roll_41L"' in left and '<joint name="Link_41L"' not in left
    assert '<link name="Link_41L">' in left  # the link keeps its name
    assert info["right"]["joint_fixes"]["Roll_41R"]["velocity"] == pytest.approx(0.76794)
    assert info["left"]["joint_fixes"]["Roll_41L"]["renamed_from"] == "Link_41L"
    # the two hands' caps are mirror images: the same faces and areas
    for finger in mod.FINGERS:
        r, l = info["right"]["fingertip_caps"][finger], info["left"]["fingertip_caps"][finger]
        assert abs(r["area_mm2"] - l["area_mm2"]) <= 0.05 * r["area_mm2"], finger
