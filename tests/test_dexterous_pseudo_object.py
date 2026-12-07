"""Tests of the object fields of Eq. 12: the App. D pseudo-object and the tracked-mesh SDF."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.contact.anchors import ContactAnchors
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import REGIONS, distal_region, region_index
from extreme_motion_retargeting.tasks.dexterous.pseudo_object import MeshObjectSDF, PseudoObject

# A flat right-hand keypoint layout in its own frame: wrist at 0, fingers along +x, the
# index knuckle at +y (W = identity for these keypoints).
_REST = np.zeros((21, 3))
for k, y in zip(range(5), (0.04, 0.025, 0.0, -0.02, -0.04), strict=True):
    for j in range(4):
        _REST[1 + 4 * k + j] = [0.08 + 0.025 * j, y, 0.0]
_REST[1:5] = [[0.03, 0.04, 0], [0.05, 0.06, 0], [0.07, 0.07, 0], [0.09, 0.075, 0]]


def make_hand(poses: np.ndarray) -> HumanHandSequence:
    """Keypoint-only hand moved rigidly by ``poses[T, 4, 4]``."""
    kp = np.einsum("tij,kj->tki", poses[:, :3, :3], _REST) + poses[:, None, :3, 3]
    T = len(poses)
    return HumanHandSequence(
        keypoints=kp, vertices=kp[:, [4, 8, 12, 16, 20]], faces=np.zeros((0, 3), dtype=np.int64),
        vertex_normals=np.tile([0.0, 0.0, -1.0], (T, 5, 1)),
        vertex_region=np.asarray([region_index(distal_region(f)) for f in range(5)]), fps=30.0,
        tip_apex_vertex=np.arange(5),
    )


def random_poses(T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    P = np.tile(np.eye(4), (T, 1, 1))
    P[:, :3, :3] = Rotation.random(T, random_state=seed).as_matrix()
    P[:, :3, 3] = rng.uniform(-0.2, 0.2, size=(T, 3))
    return P


def hand_frame(hand: HumanHandSequence, t: int) -> tuple[np.ndarray, np.ndarray]:
    return hand.palm_frame(t)


def cube_points(center, half) -> np.ndarray:
    return np.asarray(center) + half * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])


def anchors_on_cube(hand: HumanHandSequence, center_local, half, regions) -> ContactAnchors:
    """Anchors whose centres are the cube corners in the wrist frame, cycling over frames."""
    T = hand.num_frames
    corners = cube_points(center_local, half)
    names = list(regions)
    c = np.zeros((T, len(names), 3))
    d = np.zeros_like(c)
    d[..., 2] = 1.0
    active = np.zeros((T, len(names)), bool)
    for t in range(T):
        R, o = hand.palm_frame(t)
        for k in range(len(names)):
            c[t, k] = o + R @ corners[(t * len(names) + k) % 8]
            active[t, k] = True
    return ContactAnchors(names, c, d, np.ones((T, len(names))), active)


def test_pseudo_object_is_rigid_with_the_wrist():
    poses = random_poses(6)
    hand = make_hand(poses)
    regions = ["thumb_distal", "index_distal", "middle_distal", "ring_distal"]
    anchors = anchors_on_cube(hand, [0.12, 0.0, -0.02], 0.01, regions)
    obj = PseudoObject.from_anchors(hand, anchors)
    np.testing.assert_allclose(np.sort(obj.hull.vertices, axis=0), np.sort(cube_points([0.12, 0, -0.02], 0.01), axis=0),
                               atol=1e-12)
    # A point at the cube centre, 1 cm deep, is 1 cm deep at every frame; outside points are 0.
    for t in range(6):
        R, o = hand.palm_frame(t)
        inside = o + R @ np.array([0.12, 0.0, -0.02])
        near_face = o + R @ np.array([0.12, 0.0, -0.012])
        outside = o + R @ np.array([0.12, 0.0, 0.01])
        pts = torch.as_tensor(np.stack([inside, near_face, outside])[None])
        depth = obj.penetration(pts, t)[0].numpy()
        np.testing.assert_allclose(depth, [0.01, 0.002, 0.0], atol=1e-12)
    assert obj.kind == "pseudo"


def test_pseudo_object_excludes_palm_regions():
    poses = random_poses(4, seed=1)
    hand = make_hand(poses)
    regions = ["index_distal", "palm", "upper_palm", "pinky_base"]
    anchors = anchors_on_cube(hand, [0.1, 0.0, 0.0], 0.01, regions)
    # Only index_distal counts: 4 frames x 1 point, one per cube corner -> degenerate is fine,
    # the point count is what matters.
    obj = PseudoObject.from_anchors(hand, anchors)
    assert len(obj.points_local) == 4
    with_pb = PseudoObject.from_anchors(hand, anchors, exclude=("palm", "upper_palm"))
    assert len(with_pb.points_local) == 8


def test_empty_pseudo_object_gives_zero_depth():
    poses = random_poses(3)
    hand = make_hand(poses)
    names = list(REGIONS)
    T = 3
    anchors = ContactAnchors(names, np.zeros((T, 18, 3)), np.zeros((T, 18, 3)), np.zeros((T, 18)),
                             np.zeros((T, 18), bool))
    obj = PseudoObject.from_anchors(hand, anchors)
    assert obj.is_empty
    pts = torch.randn(2, 10, 3, dtype=torch.float64)
    assert torch.equal(obj.penetration(pts, 1), torch.zeros(2, 10, dtype=torch.float64))


def test_bounding_sphere_prefilter_matches_full_evaluation():
    rng = np.random.default_rng(3)
    cloud = rng.normal(size=(60, 3)) * [0.02, 0.015, 0.01]
    T = 2
    obj = PseudoObject(np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3)), cloud)
    pts = torch.as_tensor(rng.normal(size=(4, 500, 3)) * 0.03)
    full = (-obj.hull.lower_bound(pts)).clamp(min=0)
    torch.testing.assert_close(obj.penetration(pts, 0), full)
    assert (full > 0).any() and (full == 0).any()


def test_mesh_sdf_box_depth():
    box = trimesh.creation.box(extents=(0.06, 0.04, 0.03))
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.2, 0.5]).as_matrix()
    pose[:3, 3] = [0.1, -0.05, 0.2]
    sdf = MeshObjectSDF(box, np.stack([np.eye(4), pose]), voxel=0.002, device="cpu")
    rng = np.random.default_rng(0)
    local = rng.uniform(-1, 1, size=(400, 3)) * [0.035, 0.025, 0.02]
    half = np.array([0.03, 0.02, 0.015])
    q = np.abs(local) - half
    exact = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)  # box SDF
    world = local @ pose[:3, :3].T + pose[:3, 3]
    depth = sdf.penetration(torch.as_tensor(world), 1).numpy()
    # Exact inside wherever one face is closest (linear SDF). Cells crossing the medial
    # surfaces (planes from the box edges inward) interpolate between faces; the error grows
    # with depth and stays below half a voxel; it is small in the Eq. 12 regime (< 4 mm).
    true_depth = np.maximum(-exact, 0)
    shallow = true_depth < 0.004
    np.testing.assert_allclose(depth[shallow], true_depth[shallow], atol=3e-4)
    np.testing.assert_allclose(depth, true_depth, atol=1e-3)
    assert (true_depth[shallow] > 0.002).any()
    exact_grid = MeshObjectSDF(box, np.stack([np.eye(4), pose]), voxel=0.002, method="exact", device="cpu")
    torch.testing.assert_close(exact_grid.grid, sdf.grid, atol=1e-6, rtol=0)
    # Frame 0 uses the identity pose, so the same world points read differently there.
    d0 = sdf.penetration(torch.as_tensor(local), 0).numpy()
    np.testing.assert_allclose(d0, depth, atol=1e-6)
    # Far points are outside the grid: zero depth.
    far = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64)
    assert sdf.penetration(far, 0).item() == 0.0
    assert sdf.kind == "mesh"


def test_mesh_sdf_overlapping_watertight_shells():
    """Overlapping shells: inside sign per body, depth below the union (no buried faces)."""
    b1 = trimesh.creation.box((0.04, 0.04, 0.04))
    b2 = trimesh.creation.box((0.04, 0.04, 0.04)).apply_translation((0.02, 0.0, 0.0))
    mesh = trimesh.util.concatenate([b1, b2])
    assert mesh.is_watertight and mesh.body_count == 2
    sdf = MeshObjectSDF(mesh, voxel=0.0015, device="cpu")
    assert sdf.mesh is mesh and sdf.surface_mesh.body_count == 1
    pts = torch.tensor([[0.01, 0.0, 0.0], [0.005, 0.0, 0.003], [-0.015, 0.0, 0.0], [0.05, 0.0, 0.0]],
                       dtype=torch.float64)
    depth = sdf.penetration(pts, 0).numpy()
    # Union depths 20, 17 and 5 mm. Deep nodes on the medial ridge interpolate between
    # faces (below one voxel); the shallow point is exact.
    assert depth[0] > 0.018 and depth[1] > 0.0155
    assert depth[2] == pytest.approx(0.005, abs=3e-4)
    assert depth[3] == 0.0


def test_mesh_sdf_sphere_float32():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.03)
    sdf = MeshObjectSDF(sphere, voxel=0.0015, device="cpu")
    rng = np.random.default_rng(1)
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    r = rng.uniform(0.02, 0.035, size=(200, 1))
    pts = torch.as_tensor(dirs * r, dtype=torch.float32)
    depth = sdf.penetration(pts, 0).numpy()
    expect = np.maximum(0.03 - r[:, 0], 0)
    # Icosphere facets sit up to ~0.1 mm inside the true sphere; trilinear error < 0.2 mm.
    np.testing.assert_allclose(depth, expect, atol=4e-4)


def test_pseudo_excluded_constant_is_the_default_rule():
    from extreme_motion_retargeting.human.regions import PALM_REGIONS
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import PSEUDO_EXCLUDED

    assert set(PSEUDO_EXCLUDED) == set(PALM_REGIONS) and "pinky_base" in PSEUDO_EXCLUDED


def test_mesh_sdf_candidates_exact_near_surface_on_fans():
    """Cylinder caps are fans of skinny triangles, where the nearest-sample candidates miss
    the closest face (0.3-0.5 mm before the band refinement); near the surface the default
    grid must equal the brute-force grid."""
    cyl = trimesh.creation.cylinder(radius=0.02, height=0.05, sections=48)
    a = MeshObjectSDF(cyl, voxel=0.002, device="cpu")
    b = MeshObjectSDF(cyl, voxel=0.002, method="exact", device="cpu")
    near = b.grid.abs() < a.exact_band
    assert near.sum() > 1000
    torch.testing.assert_close(a.grid[near], b.grid[near], atol=1e-6, rtol=0)
    assert float((a.grid - b.grid).abs().max()) < 1e-4
    # A node on the cap surface has distance 0.
    on_cap = (b.grid.abs() < 1e-9) & near
    assert on_cap.any() and float(a.grid[on_cap].abs().max()) < 1e-9


def test_mesh_sdf_frame_index_checked():
    box = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    two = MeshObjectSDF(box, np.stack([np.eye(4), np.eye(4)]), voxel=0.004, device="cpu")
    p = torch.zeros(1, 3, dtype=torch.float64)
    assert two.penetration(p, 1).item() > 0.015
    with pytest.raises(IndexError):
        two.penetration(p, 2)
    static = MeshObjectSDF(box, voxel=0.004, device="cpu")  # one pose: valid for every frame
    assert static.num_frames == 1 and static.penetration(p, 50).item() > 0.015
