"""Objects made of rigid bodies: contact, Eq. 18, convex parts and the ARCTIC hinge."""

from __future__ import annotations

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.contact.sources import BodiesProximityContact, ProximityContact, proximity_contact
from extreme_motion_retargeting.datasets.arctic import object_body_poses
from extreme_motion_retargeting.datasets.bodies import RigidBody, object_bodies
from extreme_motion_retargeting.eval.metrics import bodies_penetration_per_frame, penetration_per_frame
from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject


def _poses(T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    P = np.tile(np.eye(4), (T, 1, 1))
    P[:, :3, :3] = Rotation.from_rotvec(rng.normal(size=(T, 3)) * 0.5).as_matrix()
    P[:, :3, 3] = rng.normal(size=(T, 3)) * 0.05
    return P


class _Hand:
    def __init__(self, v):
        self.vertices = v
        self.num_frames, self.num_vertices = v.shape[:2]


def _two_boxes(T=4):
    a = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    b = trimesh.creation.box(extents=(0.02, 0.06, 0.02))
    return [RigidBody("bottom", a, _poses(T, 1)), RigidBody("top", b, _poses(T, 2))]


def test_union_contact_and_penetration_are_per_body_extremes():
    bodies = _two_boxes()
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(4, 300, 3)) * 0.04
    hand = _Hand(pts)
    src = BodiesProximityContact(bodies, threshold=0.005)
    single = [ProximityContact(b.mesh, b.poses, threshold=0.005) for b in bodies]
    np.testing.assert_allclose(src.signed_distance(hand), np.minimum(*[s.signed_distance(hand) for s in single]))
    np.testing.assert_array_equal(src.contact_mask(hand), single[0].contact_mask(hand) | single[1].contact_mask(hand))
    pen, shell, cav = bodies_penetration_per_frame(pts, bodies)
    expect = np.maximum(*[penetration_per_frame(pts, b.mesh, b.poses) for b in bodies])
    np.testing.assert_allclose(pen, expect)
    assert cav is None and (shell == pen).all()
    assert isinstance(proximity_contact(bodies[:1], 0.005), ProximityContact)


def test_object_bodies_of_a_rigid_episode():
    class Ep:
        object_mesh = trimesh.creation.box()
        object_poses = _poses(3, 0)

    (b,) = object_bodies(Ep())
    assert b.name == "object" and b.poses.shape == (3, 4, 4)


def test_per_part_poses_match_one_object_pose_and_move_each_part():
    T = 5
    parts = [trimesh.creation.box(extents=(0.03, 0.02, 0.01)).vertices + o for o in ((0, 0, 0), (0.05, 0, 0))]
    P = _poses(T, 3)
    one = ConvexPartsObject(parts, P)
    per = ConvexPartsObject.from_bodies([([parts[0]], P), ([parts[1]], P)])
    assert per.per_part and not one.per_part
    for t in range(T):
        np.testing.assert_allclose(per.world_planes(t), one.world_planes(t), atol=1e-12)
    pts = torch.as_tensor(np.random.default_rng(1).normal(size=(200, 3)) * 0.04)
    np.testing.assert_allclose(per.penetration(pts, 2).numpy(), one.penetration(pts, 2).numpy(), atol=1e-12)
    w = np.einsum("tij,nj->tni", P[:, :3, :3], per.points_local) + P[:, None, :3, 3]
    for c, r in (one.spheres(), per.spheres()):  # both spheres hold every hull point
        assert (np.linalg.norm(w - c[:, None], axis=-1) <= r[:, None] + 1e-12).all()
    # a second pose for the second part moves only that part
    Q = _poses(T, 4)
    moved = ConvexPartsObject.from_bodies([([parts[0]], P), ([parts[1]], Q)])
    np.testing.assert_allclose(moved.world_planes(0)[0], one.world_planes(0)[0], atol=1e-12)
    ref = ConvexPartsObject([parts[1]], Q)
    np.testing.assert_allclose(moved.world_planes(0)[1], ref.world_planes(0)[0], atol=1e-12)


def test_arctic_hinge_rotates_the_top_about_minus_z():
    a = 0.7
    params = np.array([[a, 0.1, -0.2, 0.3, 10.0, -20.0, 30.0]])
    poses = object_body_poses(params)
    base, top = poses["bottom"][0], poses["top"][0]
    np.testing.assert_allclose(base[:3, 3], [0.01, -0.02, 0.03])
    hinge = np.linalg.inv(base) @ top
    np.testing.assert_allclose(hinge[:3, :3], Rotation.from_euler("z", -a).as_matrix(), atol=1e-12)
    np.testing.assert_allclose(hinge[:3, 3], 0.0, atol=1e-12)


def test_plane_widths_are_the_part_extent_along_each_normal():
    box = trimesh.creation.box(extents=(0.04, 0.02, 0.006))  # a 6 mm plate
    obj = ConvexPartsObject([box.vertices], np.tile(np.eye(4), (1, 1, 1)))
    n = obj.equations[0, : obj.planes_per_part[0], :3]
    expect = np.abs(n) @ np.array([0.04, 0.02, 0.006])
    np.testing.assert_allclose(obj.plane_widths[0, : obj.planes_per_part[0]], expect, atol=1e-9)
    assert np.isinf(obj.plane_widths[0, obj.planes_per_part[0]:]).all()
