"""Anchors on a keypoint prior: the pieces added for the hand mesh + object mesh mode.

The object-frame output filter (and its smoothed frame), the anchor depth clamp, the per-finger joint prior weights, the
reference-step smoothness rows, the surface polish (signed-distance grid sampling, and a frame
pressed into a sphere coming out) and the plug of an open object's cavity. All on the CPU in
float64.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.contact.anchor_depth import anchor_signed_distance, clamp_anchor_depth
from extreme_motion_retargeting.contact.anchors import ContactAnchors
from extreme_motion_retargeting.human.penetration_fix import ObjectSDFGrid
from extreme_motion_retargeting.human.regions import REGIONS
from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig, frax_settings
from extreme_motion_retargeting.tasks.dexterous.filter import savgol_trajectory, smooth_pose

from extreme_motion_retargeting.tasks.dexterous import model as M  # configures JAX before it is imported
from extreme_motion_retargeting.tasks.dexterous import solver as FS
from extreme_motion_retargeting.tasks.dexterous import surface_polish as SP

import jax.numpy as jnp

RADIUS = 0.04


@pytest.fixture(scope="module")
def sphere_grid() -> ObjectSDFGrid:
    return ObjectSDFGrid.build(trimesh.creation.icosphere(subdivisions=4, radius=RADIUS), surface_samples=100000)


def test_object_frame_filter_keeps_a_rigid_grasp():
    rng = np.random.default_rng(0)
    T = 60
    R = Rotation.from_rotvec(np.cumsum(rng.normal(0, 0.05, (T, 3)), 0)).as_matrix()
    p = np.cumsum(rng.normal(0, 0.01, (T, 3)), 0)
    Rw = R @ Rotation.from_rotvec([0.2, 0.1, 0.3]).as_matrix()
    tw = np.einsum("tij,j->ti", R, [0.05, 0.02, 0.01]) + p
    q = np.concatenate([tw, Rotation.from_matrix(Rw).as_rotvec(), np.zeros((T, 4))], 1)
    in_object = savgol_trajectory(q, 15, 3, frame=(R, p))
    in_world = savgol_trajectory(q, 15, 3)
    assert np.abs(in_object[:, :3] - tw).max() < 1e-9  # the hand stays on the object
    assert np.abs(Rotation.from_rotvec(in_object[:, 3:6]).as_matrix() - Rw).max() < 1e-9
    assert np.abs(in_world[:, :3] - tw).max() > 1e-3  # the world-frame filter moves it against the object
    # without smoothing the two frames agree
    a, b = savgol_trajectory(q, 1, 0), savgol_trajectory(q, 1, 0, frame=(R, p))
    assert np.abs(a[:, :3] - b[:, :3]).max() < 1e-12


def test_smoothed_object_frame_drops_tracking_noise_but_keeps_the_motion():
    rng = np.random.default_rng(1)
    T = 120
    t = np.arange(T) / 30.0
    true_r = Rotation.from_rotvec(np.c_[0.8 * np.sin(2 * t), 0.3 * t, np.zeros(T)])  # a smooth swing
    true_p = np.c_[0.2 * np.sin(1.5 * t), 0.05 * t, np.zeros(T)]
    noise = Rotation.from_rotvec(rng.normal(0, np.radians(3), (T, 3)))
    R = (true_r * noise).as_matrix()
    R[[30, 31, 70]] = (
        true_r[[30, 31, 70]] * Rotation.from_rotvec([[1.3, 0, 0], [1.2, 0.1, 0], [0, 2.5, 0]])
    ).as_matrix()
    p = true_p + rng.normal(0, 0.0005, (T, 3))
    Rs, ps, frac = smooth_pose(R, p, 9)
    err = np.degrees((Rotation.from_matrix(Rs) * true_r.inv()).magnitude())
    raw_err = np.degrees((Rotation.from_matrix(R) * true_r.inv()).magnitude())
    assert err[[30, 31, 70]].max() < 6.0 and raw_err[[30, 31, 70]].min() > 60.0  # the jumps are gone
    assert np.median(err) < 0.7 * np.median(raw_err) and err.max() < 6.0  # the swing is kept

    def rot_jitter(Rm):  # frame-to-frame change of the rotation step (deg)
        r = Rotation.from_matrix(Rm)
        return np.degrees(np.linalg.norm(np.diff((r[:-1].inv() * r[1:]).as_rotvec(), axis=0), axis=1)).mean()

    assert rot_jitter(Rs) < 0.15 * rot_jitter(R)  # the frame-to-frame jitter is gone
    assert np.abs(ps - true_p).max() < 1.5e-3
    assert 3 / T <= frac < 0.2
    # a wrist holding the (true, smoothly moving) object while its tracked pose jitters: the raw-pose
    # frame passes the jitter on to the hand, the smoothed frame does not
    q = np.zeros((T, 10))
    q[:, :3] = true_p + np.einsum("tij,j->ti", true_r.as_matrix(), [0.05, 0.02, 0.0])
    q[:, 3:6] = (true_r * Rotation.from_rotvec([0.1, 0.2, 0.3])).as_rotvec()
    raw = savgol_trajectory(q, 15, 3, frame=(R, p))
    smooth = savgol_trajectory(q, 15, 3, frame=(Rs, ps))

    def jump(a):
        return np.abs(np.diff(a[:, :3], 2, axis=0)).max()

    assert jump(smooth) < 0.2 * jump(raw)
    assert np.abs(smooth[:, :3] - q[:, :3]).max() < 4e-3  # and it stays on the (true) object
    # a fast real swing of a held object (a hammer strike): the hand moves with it. The world test alone takes
    # the strike for jumps; with the hand as reference only the object's own jumps go
    swing = Rotation.from_rotvec(
        np.c_[np.zeros(T), 1.2 * np.sign(np.sin(3 * t)) * np.abs(np.sin(3 * t)) ** 0.2, np.zeros(T)]
    )
    Rk = (swing * Rotation.from_rotvec(rng.normal(0, np.radians(0.3), (T, 3)))).as_matrix()
    Rk[50] = (swing[50] * Rotation.from_rotvec([1.4, 0, 0])).as_matrix()  # one jump of the tracked pose
    pk = np.zeros((T, 3))
    hand = (swing.as_matrix(), np.zeros((T, 3)))
    Rw, _, fw = smooth_pose(Rk, pk, 9)
    Rr, _, fr_ = smooth_pose(Rk, pk, 9, ref=hand, held=np.ones(T, bool))
    keep = np.r_[0:48, 53:T]
    err_w = np.degrees((Rotation.from_matrix(Rw[keep]) * swing[keep].inv()).magnitude())
    err_r = np.degrees((Rotation.from_matrix(Rr[keep]) * swing[keep].inv()).magnitude())
    assert fr_ < fw and np.percentile(err_r, 95) < np.percentile(err_w, 95)
    assert np.degrees((Rotation.from_matrix(Rr[50]) * swing[50].inv()).magnitude()) < 10.0  # the jump is gone
    # too short to smooth: unchanged
    R2, p2, f2 = smooth_pose(R[:4], p[:4], 9)
    assert np.array_equal(R2, R[:4]) and np.array_equal(p2, p[:4]) and f2 == 0.0


def test_contact_blend_uses_the_object_frame_only_near_contact():
    from extreme_motion_retargeting.tasks.dexterous.filter import contact_blend

    T = 80
    rng = np.random.default_rng(2)
    qa = np.c_[
        rng.normal(0, 0.01, (T, 3)), Rotation.from_rotvec(rng.normal(0, 0.2, (T, 3))).as_rotvec(), np.ones((T, 4))
    ]
    qb = np.c_[
        rng.normal(0, 0.01, (T, 3)), Rotation.from_rotvec(rng.normal(0, 0.2, (T, 3))).as_rotvec(), np.zeros((T, 4))
    ]
    held = np.zeros(T, bool)
    held[30:40] = True
    out = contact_blend(qa, qb, held, 9)

    def same(a, b):
        return np.allclose(a[:, :3], b[:, :3]) and np.allclose(
            (Rotation.from_rotvec(a[:, 3:6]).inv() * Rotation.from_rotvec(b[:, 3:6])).magnitude(), 0, atol=1e-9
        )

    assert same(out[30:40], qa[30:40]) and same(out[:15], qb[:15]) and same(out[60:], qb[60:])
    assert np.array_equal(out[:, 6:], qa[:, 6:])  # the joints are the object-frame filter's
    assert same(contact_blend(qa, qb, np.zeros(T, bool), 9), qb)


def test_follow_weight_takes_the_raw_pose_where_the_hand_moves_with_the_object():
    """A shaken bottle: the hand moves with the object, the denoised pose drops the shake, the weight takes the
    raw pose back. Tracking noise on an object under a steady hand: the weight keeps the denoised pose."""
    from extreme_motion_retargeting.human.regions import INDEX_MCP, PINKY_MCP, WRIST
    from extreme_motion_retargeting.tasks.dexterous.filter import blend_pose, follow_weight

    T = 90
    t = np.arange(T) / 30.0
    rng = np.random.default_rng(3)
    local = rng.normal(0, 0.03, (21, 3))  # a hand's keypoints in its own frame
    local[WRIST], local[INDEX_MCP], local[PINKY_MCP] = [0, 0, 0], [0.09, 0.03, 0], [0.08, -0.03, 0]
    off_R, off_p = Rotation.from_rotvec([0.3, -0.2, 0.1]), np.array([0.06, 0.0, 0.04])  # the object in the hand

    def keypoints(hr, hp):
        return np.einsum("tij,kj->tki", hr.as_matrix(), local) + hp[:, None]

    # shake: 3 Hz, about 20 deg and 30 mm per frame; the object rides in the hand
    hr = Rotation.from_rotvec(np.c_[0.6 * np.sin(2 * np.pi * 3 * t), np.zeros(T), 0.2 * np.sin(2 * np.pi * 3 * t)])
    hp = np.c_[0.05 * np.sin(2 * np.pi * 3 * t), np.zeros(T), np.zeros(T)]
    R = (hr * off_R).as_matrix()
    p = hp + hr.apply(off_p)
    held = np.ones(T, bool)
    Rs, ps, _ = smooth_pose(R, p, 9, ref=(hr.as_matrix(), hp), held=held)
    K = keypoints(hr, hp)
    w = follow_weight(R, p, Rs, ps, K, held)
    assert w[10:-10].min() > 0.8  # mostly the raw pose (the gate keeps a little of the denoised one)
    Rb, pb = blend_pose(R, p, Rs, ps, w)
    loc = np.einsum("tji,tkj->tki", R, K - p[:, None])  # the hand points in the raw object frame

    def off_mm(Rx, px):  # how far a frame moves the hand points off the raw object frame
        return 1e3 * np.linalg.norm(np.einsum("tij,tkj->tki", Rx, loc) + px[:, None] - K, axis=2).mean(1)[10:-10]

    assert off_mm(Rs, ps).max() > 5.0 and off_mm(Rb, pb).max() < 0.15 * off_mm(Rs, ps).max()
    # tracking noise (5 deg, 1 mm) on an object held by a steady hand: the denoised pose stays
    hr0 = Rotation.from_rotvec(np.tile([0.1, 0.2, 0.3], (T, 1)))
    hp0 = np.zeros((T, 3))
    Rn = (hr0 * off_R * Rotation.from_rotvec(rng.normal(0, np.radians(5), (T, 3)))).as_matrix()
    pn = hr0.apply(off_p) + rng.normal(0, 0.001, (T, 3))
    Rns, pns, _ = smooth_pose(Rn, pn, 9, ref=(hr0.as_matrix(), hp0), held=held)
    wn = follow_weight(Rn, pn, Rns, pns, keypoints(hr0, hp0), held)
    assert wn.max() < 0.1
    # no contact: never the raw pose; blend endpoints are the two poses
    assert not np.any(follow_weight(R, p, Rs, ps, keypoints(hr, hp), np.zeros(T, bool)))
    for v, (Rx, px) in ((1.0, (R, p)), (0.0, (Rs, ps))):
        Rb, pb = blend_pose(R, p, Rs, ps, np.full(T, v))
        assert np.allclose(Rb, Rx, atol=1e-9) and np.allclose(pb, px)


def test_clamp_anchor_depth_moves_only_the_deep_anchors(sphere_grid, tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    T = 3
    poses = np.repeat(np.eye(4)[None], T, 0)
    poses[:, :3, 3] = [[0.1, 0, 0], [0, 0.2, 0], [0, 0, -0.1]]
    depth = np.array([0.006, 0.0005, -0.003])  # inside by 6 mm, 0.5 mm; 3 mm outside
    c = np.zeros((T, len(depth), 3))
    c[..., 0] = RADIUS - depth
    c += poses[:, None, :3, 3]
    anchors = ContactAnchors(
        region_names=list(REGIONS[: len(depth)]),
        c=c,
        d=np.tile([-1.0, 0, 0], (T, len(depth), 1)),
        F=np.ones((T, len(depth))),
        active=np.ones((T, len(depth)), bool),
    )
    out, report = clamp_anchor_depth(anchors, mesh, poses, 0.002, cache_dir=tmp_path)
    sd = anchor_signed_distance(out, mesh, poses, cache_dir=tmp_path)
    assert np.abs(sd[:, 0] + 0.002).max() < 3e-4  # the deep anchor now lies 2 mm inside
    assert np.abs(out.c[:, 1:] - c[:, 1:]).max() < 1e-12  # the others did not move
    assert np.abs((out.c - c)[:, 0, 1:]).max() < 3e-4  # it moved along the radius
    assert 0.0038 < report["moved_mm_max"] * 1e-3 < 0.0042 and abs(report["moved_frac"] - 1 / 3) < 1e-9


def test_clamp_anchor_depth_band(tmp_path):
    """Deep anchors move out to the bound; shallow and hovering anchors are pulled in by a bounded amount."""
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    poses = np.eye(4)[None]
    depth = np.array([0.006, 0.0032, 0.002, 0.0002, -0.001, -0.004])  # inside: > 0
    c = np.zeros((1, len(depth), 3))
    c[..., 0] = RADIUS - depth
    anchors = ContactAnchors(
        region_names=list(REGIONS[: len(depth)]),
        c=c,
        d=np.tile([-1.0, 0, 0], (1, len(depth), 1)),
        F=np.ones((1, len(depth))),
        active=np.ones((1, len(depth)), bool),
    )
    out, report = clamp_anchor_depth(anchors, mesh, poses, 0.001, cache_dir=tmp_path, min_depth_m=0.0005, pull_m=0.0015)
    got = -anchor_signed_distance(out, mesh, poses, cache_dir=tmp_path)[0]
    # 6, 3.2 and 2 mm -> the bound 1 mm; 0.2 mm -> 0.5 mm; 1 mm above the surface -> 0.5 mm deep
    # (1.5 mm of pull); 4 mm above -> 2.5 mm above (the pull's limit)
    np.testing.assert_allclose(got, [0.001, 0.001, 0.001, 0.0005, 0.0005, -0.0025], atol=3e-4)
    assert abs(report["pulled_in_frac"] - 0.5) < 1e-9 and abs(report["moved_frac"] - 1.0) < 1e-9


def test_contact_joint_weight_is_one_weight_per_joint():
    active = np.zeros((2, 5), bool)
    active[1, 3] = True
    w = FS.contact_joint_weight(active, 22, 80.0)
    assert w.shape == (2, 22) and w.dtype == np.float64 and (w == 80.0).all()


def test_smooth_parts_subtract_the_reference_step():
    q_prev = jnp.asarray(np.r_[0.1, 0.2, 0.3, 0.2, -0.1, 0.4, np.linspace(0, 0.5, 5)])
    step = jnp.asarray(np.r_[0.01, -0.02, 0.0, 0.03, 0.01, -0.02, np.linspace(0.05, -0.05, 5)])
    q = q_prev + step
    plain = M.smooth_parts(q, {"q_prev": q_prev})
    followed = M.smooth_parts(q, {"q_prev": q_prev, "dq_ref": step})
    assert max(float(jnp.abs(p).max()) for p in followed) < 1e-12
    np.testing.assert_allclose(np.concatenate(plain), np.asarray(step), atol=1e-12)


def test_grid_sampling_matches_the_torch_sampler(sphere_grid):
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.06, 0.06, (200, 3))
    ref = sphere_grid.torch_sampler(torch.float64)(torch.as_tensor(pts)).numpy()
    values = jnp.asarray(SP.pad_grid(np.asarray(sphere_grid.values)))
    assert values.shape == (96, 96, 96)  # a 71^3 grid in the smallest cube
    got = SP.sample_grid(
        values,
        jnp.asarray(np.asarray(sphere_grid.values.shape, np.float64)),
        jnp.asarray(sphere_grid.origin),
        sphere_grid.spacing,
        jnp.asarray(pts),
    )
    np.testing.assert_allclose(np.asarray(got), ref, atol=1e-7)
    exact = np.linalg.norm(pts, axis=1) - RADIUS
    near = np.abs(exact) < 0.025  # the grid signs only the band around the surface (its build margin)
    assert near.sum() > 50 and np.abs(ref - exact)[near].max() < 1e-3  # and both are the sphere's distance


@pytest.mark.parametrize("monotone", [False, True])
def test_surface_polish_brings_a_pressed_hand_out(sphere_grid, monotone):
    """A hand pushed 4 mm into a sphere ends near the allowed depth and moves only a little (also with
    the strict preset's backtracking, which only refuses steps that deepen the hand)."""
    import dataclasses

    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    st = dataclasses.replace(frax_settings("fast"), surface_iters=6, surface_monotone=monotone)
    fx = FS.FraxRetargeter(robot, SolverConfig(), settings=st)
    q = np.zeros((2, robot.dof))
    q[:, 6:] = 0.5 * (robot.q_lower + robot.q_upper).double().numpy()
    with torch.no_grad():
        S = robot.hand_surface_world(robot.link_poses(torch.as_tensor(q[:1])))[0].numpy()
    link = robot.hand_surface_link_index.numpy()
    tip = S[link == robot.link_index["right_index_DP"]]
    lowest = tip[np.argmax(np.linalg.norm(tip - S.mean(0), axis=1))]  # the fingertip's outermost point
    # put the sphere beyond that point of the index fingertip, 4 mm of the tip inside
    poses = np.repeat(np.eye(4)[None], 2, 0)
    direction = (lowest - S.mean(0)) / np.linalg.norm(lowest - S.mean(0))
    poses[:, :3, 3] = lowest + direction * (RADIUS - 0.004)
    F = len(robot.pad_links)
    fr = {
        "active": np.zeros((2, F)),
        "c": np.zeros((2, F, 3)),
        "alpha": np.zeros((2, F)),
        "psi": np.zeros((2, F, 3)),
        "rho": np.ones((2, F)),
    }
    fn = SP.make_polish(fx.fm, st)
    out, info = SP.surface_polish(fn, q, fr, sphere_grid, poses)
    assert info["depth_mm_max_before"] > 3.0
    assert info["depth_mm_max_after"] < st.surface_tol_mm + 0.5
    assert np.abs(out[:, :3] - q[:, :3]).max() < 0.006 and np.abs(out[:, 6:] - q[:, 6:]).max() < 0.4
    assert (out[:, 6:] >= robot.q_lower.numpy() - 1e-9).all() and (out[:, 6:] <= robot.q_upper.numpy() + 1e-9).all()


def test_far_test_is_a_lower_bound_of_the_hand_object_distance(sphere_grid):
    """surface_skip_far_mm's test: a lower bound of the hand-object distance, near 0 for a pressed hand
    and large for a hand 15 cm away (inside and outside the grid's box)."""
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    fx = FS.FraxRetargeter(robot, SolverConfig(), variant="fast")
    q = np.zeros((1, robot.dof))
    q[:, 6:] = 0.5 * (robot.q_lower + robot.q_upper).double().numpy()
    with torch.no_grad():
        S = robot.hand_surface_world(robot.link_poses(torch.as_tensor(q)))[0].numpy()
    fn = SP.make_far_test(fx.fm)
    ga = SP.grid_args(sphere_grid)
    for shift in (0.035, 0.06, 0.15):
        centre = S.mean(0) + np.array([shift, 0.0, 0.0])
        true_mm = 1e3 * (np.linalg.norm(S - centre, axis=1).min() - RADIUS)
        lb = float(fn(q, np.eye(3)[None], centre[None], *ga)[0])
        assert lb <= true_mm + 1e-6
    assert lb > 10.0  # 15 cm away: well beyond any skip threshold of interest


def pressed_sharpa(depth_m: float = 0.004):
    """SHARPA Wave at mid-range joints, two frames, and sphere poses that put the outermost point of
    the index fingertip ``depth_m`` inside a sphere of ``RADIUS``; with empty contact frame arrays."""
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
    q = np.zeros((2, robot.dof))
    q[:, 6:] = 0.5 * (robot.q_lower + robot.q_upper).double().numpy()
    with torch.no_grad():
        S = robot.hand_surface_world(robot.link_poses(torch.as_tensor(q[:1])))[0].numpy()
    link = robot.hand_surface_link_index.numpy()
    tip = S[link == robot.link_index["right_index_DP"]]
    lowest = tip[np.argmax(np.linalg.norm(tip - S.mean(0), axis=1))]
    poses = np.repeat(np.eye(4)[None], 2, 0)
    direction = (lowest - S.mean(0)) / np.linalg.norm(lowest - S.mean(0))
    poses[:, :3, 3] = lowest + direction * (RADIUS - depth_m)
    F = len(robot.pad_links)
    fr = {
        "active": np.zeros((2, F)),
        "c": np.zeros((2, F, 3)),
        "alpha": np.zeros((2, F)),
        "psi": np.zeros((2, F, 3)),
        "rho": np.ones((2, F)),
    }
    return robot, q, poses, fr


def test_one_body_articulated_polish_is_the_rigid_polish(sphere_grid):
    """An articulated object of one body (lists of one grid and one pose track) gives the rigid
    object's polish and far test bit for bit."""
    import dataclasses

    robot, q, poses, fr = pressed_sharpa()
    st = dataclasses.replace(frax_settings("fast"), surface_iters=4)
    fx = FS.FraxRetargeter(robot, SolverConfig(), settings=st)
    fn = SP.make_polish(fx.fm, st)
    out_r, info_r = SP.surface_polish(fn, q, fr, sphere_grid, poses)
    out_b, info_b = SP.surface_polish(fn, q, fr, [sphere_grid], [poses])
    assert np.array_equal(out_r, out_b) and info_r == info_b
    far = SP.make_far_test(fx.fm)
    Ro, po = SP.pose_args(poses)
    Rb, pb = SP.pose_args([poses])
    lb_r = np.asarray(far(q, Ro, po, *SP.grid_args(sphere_grid)))
    lb_b = np.asarray(far(q, Rb, pb, *SP.grid_args([sphere_grid])))
    assert np.array_equal(lb_r, lb_b)


def test_two_body_polish_measures_the_deeper_body(sphere_grid):
    """Two bodies (two spheres, one pressed by the fingertip and one 1 m away, in either order): the
    polish works on the pressed body as if it were the only one, and the far test is the nearer
    body's bound."""
    import dataclasses

    robot, q, poses, fr = pressed_sharpa()
    away = poses.copy()
    away[:, :3, 3] += np.array([1.0, 0.0, 0.0])
    big = ObjectSDFGrid.build(trimesh.creation.icosphere(subdivisions=3, radius=0.06), surface_samples=50000)
    st = dataclasses.replace(frax_settings("fast"), surface_iters=4)
    fx = FS.FraxRetargeter(robot, SolverConfig(), settings=st)
    fn = SP.make_polish(fx.fm, st)
    out_r, info_r = SP.surface_polish(fn, q, fr, sphere_grid, poses)
    assert info_r["depth_mm_max_before"] > 3.0 and info_r["depth_mm_max_after"] < st.surface_tol_mm + 0.5
    for grids, tracks in (([sphere_grid, big], [poses, away]), ([big, sphere_grid], [away, poses])):
        out_b, info_b = SP.surface_polish(fn, q, fr, grids, tracks)
        assert np.allclose(out_b, out_r, atol=1e-9, rtol=0.0)
        assert all(abs(info_b[k] - info_r[k]) < 1e-6 for k in info_r)
        Rb, pb = SP.pose_args(tracks)
        assert Rb.shape == (2, 2, 3, 3) and pb.shape == (2, 2, 3)
        lb = np.asarray(SP.make_far_test(fx.fm)(q, Rb, pb, *SP.grid_args(grids)))
        Ro, po = SP.pose_args(poses)
        assert np.allclose(lb, np.asarray(SP.make_far_test(fx.fm)(q, Ro, po, *SP.grid_args(sphere_grid))), atol=1e-6)
    # both bodies pressed (the far one brought onto the fingertip too): the hand still comes out of both
    out_2, info_2 = SP.surface_polish(fn, q, fr, [sphere_grid, sphere_grid], [poses, poses])
    assert info_2["depth_mm_max_after"] < st.surface_tol_mm + 0.5


DEX5_URDF = ASSETS_DIR / "robots" / "unitree_dex5_emr" / "Dex5-URDF-R" / "dex5_right_emr.urdf"


@pytest.mark.skipif(
    not DEX5_URDF.is_file(), reason="needs the generated Dex5-1 hand (untracked): run scripts/setup/derive_dex5.py"
)
def test_surface_polish_with_joints_at_their_limits(sphere_grid):
    """Fully extended fingers pressed into a sphere from the palmar side: the way out through the
    joints is closed by their limits, so the wrist has to move (a step solved without the limits
    and clipped afterwards moved the wrist the other way)."""
    import dataclasses

    robot = RobotHand.from_config("unitree_dex5", dtype=torch.float64)
    st = dataclasses.replace(frax_settings("fast"), surface_iters=6)
    fx = FS.FraxRetargeter(robot, SolverConfig(), settings=st)
    lower = robot.q_lower.double().numpy()
    q = np.zeros((2, robot.dof))
    q[:, 6:] = lower
    tip_link = robot.link_index[robot.pad_links[5]]  # the index finger's distal pad link
    link = robot.hand_surface_link_index.numpy()

    def surface(qq):
        with torch.no_grad():
            return robot.hand_surface_world(robot.link_poses(torch.as_tensor(qq)))[0].numpy()

    S = surface(q[:1])
    flexed = q[:1].copy()
    flexed[:, 6:] = np.minimum(lower + 0.2, robot.q_upper.double().numpy())
    palmar = (surface(flexed) - S)[link == tip_link].mean(0)  # where flexion takes the fingertip
    palmar /= np.linalg.norm(palmar)
    tip = S[link == tip_link]
    touch = tip[np.argmax(tip @ palmar)]
    poses = np.repeat(np.eye(4)[None], 2, 0)
    poses[:, :3, 3] = touch + palmar * (RADIUS - 0.004)  # 4 mm of the pad inside the sphere
    F = len(robot.pad_links)
    fr = {
        "active": np.zeros((2, F)),
        "c": np.zeros((2, F, 3)),
        "alpha": np.zeros((2, F)),
        "psi": np.zeros((2, F, 3)),
        "rho": np.ones((2, F)),
    }
    out, info = SP.surface_polish(SP.make_polish(fx.fm, st), q, fr, sphere_grid, poses)
    assert info["depth_mm_max_before"] > 3.0
    assert info["depth_mm_max_after"] < st.surface_tol_mm + 0.5
    assert (out[:, 6:] >= lower - 1e-9).all()


def open_cup(radius: float = 0.04, height: float = 0.1) -> trimesh.Trimesh:
    """A thin open shell: a cylinder's side and bottom, no top (not watertight)."""
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=48)
    top = (mesh.vertices[mesh.faces][:, :, 2] > 0.5 * height - 1e-9).all(1)
    return trimesh.Trimesh(mesh.vertices, mesh.faces[~top], process=False)


def test_cavity_plug_fills_an_open_cup_and_leaves_the_hand_free():
    from extreme_motion_retargeting.geometry.cavity import cavity_fill, hand_free_solid
    from extreme_motion_retargeting.tasks.dexterous.object_parts import (
        PLUG_TOL_M,
        ConvexPartsObject,
        cavity_plug_parts,
        plug_signed_distance,
        points_in_object_frame,
    )

    mesh = open_cup()
    filled = cavity_fill(mesh)
    assert filled.cavity_ratio > 1.0  # the shell is thin, the cavity is most of the solid
    poses = np.eye(4)[None]
    middle = torch.as_tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    # a hand that holds the cup from outside; one point has sunk through the wall (3 mm behind it)
    outside = np.array([[[0.045, 0.0, 0.0], [0.0, -0.046, 0.02], [0.036, 0.0, 0.01]]])
    solid, report = hand_free_solid(filled, mesh, points_in_object_frame(outside, poses))
    assert solid is filled and report["hand_points_in_air"] == 1 and report["pocket_cm3"] == 0.0
    parts, info = cavity_plug_parts(solid)
    assert len(parts) == 1 and info["covered"] == 1.0
    assert solid.depth(parts[0]).min() > PLUG_TOL_M - 1e-6  # the plug's corners lie in the core
    plug = ConvexPartsObject(parts, poses)
    assert float(plug.penetration(middle, 0)) > 0.02  # the middle of the cup is now solid
    assert float(plug.penetration(torch.as_tensor(outside[0, :2]), 0).max()) == 0.0
    # the same region as a signed distance: the solid's own depth inside, a distance away outside
    sd = plug_signed_distance(
        solid, 0.0, np.array([[0.0, 0.0, 0.0], [0.036, 0.0, 0.01], [0.0, 0.0, 0.07], [0.3, 0.0, 0.0]])
    )
    assert sd[0] < -0.03 and abs(sd[1] + 0.003) < 0.0015 and abs(sd[2] - 0.02) < 0.003 and abs(sd[3] - 0.26) < 0.004
    np.testing.assert_allclose(-sd[:2], solid.depth(np.array([[0.0, 0.0, 0.0], [0.036, 0.0, 0.01]])), atol=1e-4)
    # a finger hooked over the rim, its back 12 mm from the wall: the air around it is a pocket
    hooked = np.array([[[0.045, 0.0, 0.0], [0.037, 0.0, 0.04], [0.027, 0.0, 0.04]]])
    solid2, report2 = hand_free_solid(filled, mesh, points_in_object_frame(hooked, poses))
    assert report2["pocket_cm3"] > 1.0 and abs(report2["wall_distance_mm_max"] - 12.0) < 1.5
    pts = np.array([[0.037, 0.0, 0.04], [0.027, 0.0, 0.04], [0.0, 0.0, 0.0], [-0.03, 0.0, 0.04]])
    assert solid2.depth(pts[:2]).max() == 0.0 and filled.depth(pts[:2]).min() > 0.002  # the finger's place is free
    assert solid2.depth(pts[2:]).min() > 0.009  # the rest of the cup is not
    parts2, _ = cavity_plug_parts(solid2)
    plug2 = ConvexPartsObject(parts2, poses)
    assert float(plug2.penetration(torch.as_tensor(pts[:2]), 0).max()) == 0.0
    # still solid away from the pocket, and no crack between the plug's parts
    probe = torch.as_tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02], [-0.02, 0.0, 0.02], [0.0, -0.02, 0.01]], dtype=torch.float64
    )
    assert float(plug2.penetration(probe, 0).min()) > 0.004
    assert cavity_plug_parts(solid, 1.0)[0] == []  # nothing is that deep


def test_sdf_grid_union_takes_the_nearer_solid(sphere_grid):
    def other(pts):
        return np.linalg.norm(pts - np.array([0.05, 0.0, 0.0]), axis=1) - 0.02

    both = sphere_grid.union(other)
    pts = np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.03], [0.0, 0.06, 0.0]])
    a = sphere_grid.torch_sampler(torch.float64)(torch.as_tensor(pts)).numpy()
    b = both.torch_sampler(torch.float64)(torch.as_tensor(pts)).numpy()
    assert b[0] < -0.015 < a[0]  # inside the second sphere only
    np.testing.assert_allclose(b[1:], a[1:], atol=1e-6)  # elsewhere the first is nearer
    assert both.values.shape == sphere_grid.values.shape


def test_surface_preset_needs_the_clip_pipeline():
    """The surface preset is the solver's settings plus per-clip steps (keypoint prior, depth band,
    distance grid, open-object solid): the retargeter alone refuses it, and the pipeline refuses to
    run it without the object's convex parts."""
    from extreme_motion_retargeting.tasks.dexterous.pipeline import KEYPOINTS, DexterousPipeline

    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    fx = FS.FraxRetargeter(robot, SolverConfig(), variant="surface")
    assert fx.pipeline_steps() == ["keypoint prior", "anchor depth band", "surface polish grid", "open-object solid"]
    with pytest.raises(RuntimeError, match="clip pipeline"):
        fx.retarget(None, None)
    assert FS.FraxRetargeter(robot, SolverConfig(), variant="fast").pipeline_steps() == []
    pipe = DexterousPipeline(robot)
    assert (
        pipe.needs_keypoints(["surface"]) and pipe.needs_keypoints([KEYPOINTS]) and not pipe.needs_keypoints(["fast"])
    )
    for names in (["surface"], ["fast", KEYPOINTS]):
        with pytest.raises(ValueError, match="convex parts"):
            pipe.run_clip(None, names, None)
    with pytest.raises(KeyError):
        pipe.run_clip(None, ["no_such_variant"], None)


def test_strict_surface_preset_lowers_the_hard_test_floor():
    """The strict surface preset is the surface preset without its penetration band: its own hard
    test floor (1 mm) replaces the objective's delta_max_mm, which the other variants keep."""
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    strict = FS.FraxRetargeter(robot, SolverConfig(), variant="surface_strict")
    assert strict.config.delta_max_mm == 1.0 and strict.settings.surface_tol_mm == 0.0
    assert strict.pipeline_steps() == FS.FraxRetargeter(robot, SolverConfig(), variant="surface").pipeline_steps()
    assert (
        FS.FraxRetargeter(robot, SolverConfig(), variant="surface").config.delta_max_mm == SolverConfig().delta_max_mm
    )
    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

    dex5 = load_task_config(params.task_config_path("dexterous", "mano", "unitree_dex5"))
    assert dex5.settings("surface_strict").hard_delta_max_mm == 2.0  # 1 mm makes the Dex5 wrist drift


def test_keypoints_method_sees_the_plugged_object_when_asked(monkeypatch):
    """InteractionMeshSettings.cavity_plug_mm: off, the keypoints method collides with the object as
    given (and the surface preset's prior with the plugged one, a second solve); on at the surface
    preset's depth, one solve on the plugged object serves both."""
    from dataclasses import replace

    from extreme_motion_retargeting.eval.bench import MethodRun
    from extreme_motion_retargeting.tasks.dexterous import pipeline as P
    from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings

    obj, plugged = object(), object()
    monkeypatch.setattr(P, "cavity_plug", lambda clip, o, mm: (plugged, (None, 1e-3 * mm, {"mm": mm})))
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)

    def run(kp_mm):
        pipe = P.DexterousPipeline(robot, keypoint_settings=replace(InteractionMeshSettings(), cavity_plug_mm=kp_mm))
        seen = []

        def run_keypoints(clip, o, *, score=True):
            seen.append((o, score))
            return MethodRun(P.KEYPOINTS, None, None, 0.0, 1.0, {"diagnostics": {}})

        monkeypatch.setattr(pipe, "run_keypoints", run_keypoints)
        monkeypatch.setattr(pipe, "run_frax", lambda clip, n, o, **kw: MethodRun(n, None, None, 0.0, 1.0, {"o": o}))
        runs = pipe.run_clip(None, ["surface", P.KEYPOINTS], obj)
        return seen, runs

    plug_mm = P.DexterousPipeline(robot).settings("surface").cavity_plug_mm
    assert plug_mm >= 0 and InteractionMeshSettings().cavity_plug_mm == plug_mm  # on by default, one shared solve
    seen, runs = run(-1.0)
    assert seen == [(plugged, False), (obj, True)]
    assert "cavity_plug" not in runs[P.KEYPOINTS].info["diagnostics"] and runs["surface"].info["o"] is plugged
    seen, runs = run(plug_mm)
    assert seen == [(plugged, True)]
    assert runs[P.KEYPOINTS].info["diagnostics"]["cavity_plug"] == {"mm": plug_mm}


def test_info_smooth_keeps_the_stiff_directions_and_smooths_the_rest():
    from extreme_motion_retargeting.tasks.dexterous.surface_polish import info_smooth

    rng = np.random.default_rng(0)
    T, n = 120, 4
    w = np.array([10.0, 10.0, 10.0, 10.0])
    base = np.sin(np.linspace(0, 3, T))[:, None] * np.ones(n)
    delta = base + 0.2 * rng.standard_normal((T, n))
    H = np.repeat(np.diag(w**2)[None], T, 0)
    H[:, 0, 0] *= 1e6  # coordinate 0 is pinned down by stiff rows on every frame
    pol = np.ones(T, bool)
    assert np.array_equal(info_smooth(delta, H, pol, w, 0.0), delta)
    x = info_smooth(delta, H, pol, w, 1e3)
    assert np.abs(x[:, 0] - delta[:, 0]).max() < 1e-2  # the stiff coordinate keeps each frame's value

    def acc(y):
        return np.sqrt((np.diff(y, 2, 0) ** 2).mean())

    assert acc(x[:, 1]) < 0.05 * acc(delta[:, 1])  # the others come out smooth
    assert np.abs(x[:, 1:] - base[:, 1:]).mean() < 0.1
    # a frame left out of the polish holds its zero change against its neighbours
    pol[60] = False
    delta[60] = 0.0
    y = info_smooth(delta, H, pol, w, 1e-6)
    assert np.abs(y[60]).max() < 1e-3


def test_surface_preset_is_one_rule_for_every_object():
    """The surface preset smooths every object's polish by the information rule and bounds the anchors of
    every object (articulated ones in their bodies' union) by push-out only; the strict preset smooths
    rigid objects with window 9 and has no band on articulated ones. The task configs of both robots agree
    with the Python presets."""
    from extreme_motion_retargeting.tasks.dexterous.config import frax_settings, load_task_config
    from extreme_motion_retargeting.paths import CONFIG_DIR

    surface, strict = frax_settings("surface"), frax_settings("surface_strict")
    assert surface.surface_smooth == "info" and surface.surface_smooth_bodies == "info"
    assert surface.anchor_band_bodies and surface.anchor_max_depth_mm == 1.0 and surface.anchor_min_depth_mm < 0
    assert strict.surface_smooth == "sg" and strict.surface_smooth_bodies == "info" and not strict.anchor_band_bodies
    # the object-pose denoising, the raw pose where the hand moves with the object and the lower polish
    # weights are on in the surface preset only; strict filters in the raw object pose with weight 40
    assert surface.filter_frame_window == 9 and surface.surface_wt == 10.0 and surface.surface_wt_bodies == 40.0
    assert surface.filter_frame_follow
    assert strict.filter_frame_window == 0 and strict.surface_wt == 40.0 and strict.surface_wt_bodies < 0
    assert not strict.filter_frame_follow
    for robot in ("sharpa_wave", "unitree_dex5", "wuji_hand2"):
        task = load_task_config(CONFIG_DIR / "dexterous" / f"mano_to_{robot}.json")
        for name, ref in (("surface", surface), ("surface_strict", strict)):
            st = task.frax[name]
            for f in (
                "surface_smooth",
                "surface_smooth_bodies",
                "anchor_band_bodies",
                "anchor_max_depth_mm",
                "anchor_min_depth_mm",
                "anchor_pull_mm",
                "filter_frame",
                "filter_frame_window",
                "filter_frame_follow",
                "surface_wt",
                "surface_wt_bodies",
            ):
                assert getattr(st, f) == getattr(ref, f), (robot, name, f)


@pytest.mark.parametrize("hand", ["sharpa_wave", "unitree_dex5"])
def test_hoi_floating_hands_filter_the_wrist_in_the_raw_object_pose(hand):
    """The HOI floating hands' "surface" preset filters the wrist in the raw object pose on every frame, with
    the polish's wrist prior 40 (no object-pose denoising, no raw-pose follow, no lower polish weights); every
    other setting and preset is the task config's."""
    import dataclasses

    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver

    if hand == "unitree_dex5" and not DEX5_URDF.is_file():
        pytest.skip("needs the generated Dex5-1 hand (untracked): run scripts/setup/derive_dex5.py")
    fs = FloatingHandSolver(hand)
    fs._setup()
    task = load_task_config(params.task_config_path("dexterous", "mano", hand))
    assert task.frax["surface"].filter_frame_window == 9 and task.frax["surface"].filter_frame_follow
    for name, st in task.frax.items():
        want = (
            dataclasses.replace(
                st, filter_frame_window=0, filter_frame_follow=False, surface_wt=40.0, surface_wt_bodies=-1.0
            )
            if name == "surface"
            else st
        )
        assert fs.task.frax[name] == want, (hand, name)
