"""Tests of the floating-hand, open-cavity and interaction-mesh speedups used by the HOI methods."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import array_cache, paths
from extreme_motion_retargeting.geometry import cavity as cavity_mod
from extreme_motion_retargeting.geometry.cavity import FilledSolid, cavity_fill, hand_free_solid, shell_solid
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous import interaction_mesh as im_mod
from extreme_motion_retargeting.tasks.dexterous import object_parts as op_mod
from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings
from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import (
    InteractionMeshRetargeter,
    palm_frame,
    sample_object_points,
)
from extreme_motion_retargeting.tasks.dexterous.object_parts import (
    ConvexPartsObject,
    cavity_plug_parts,
    load_object_parts,
    mirror_convex_parts_object,
    points_in_object_frame,
)
from extreme_motion_retargeting.tasks.hoi import floating as floating_mod
from extreme_motion_retargeting.tasks.hoi.floating import PRESETS, FloatingHandSolver


def _open_cup_mesh() -> trimesh.Trimesh:
    outer = trimesh.creation.cylinder(radius=0.040, height=0.100, sections=32)
    inner = trimesh.creation.cylinder(radius=0.036, height=0.100, sections=32)
    inner.apply_translation([0.0, 0.0, 0.004])
    return trimesh.boolean.difference([outer, inner], engine="manifold")


def _svd_palm_frame_ref(keypoints: np.ndarray) -> np.ndarray:
    points = np.asarray(keypoints, np.float64)[[0, 5, 9]]
    x_vector = points[0] - points[2]
    points = points - points.mean(0, keepdims=True)
    _, _, v = np.linalg.svd(points)
    normal = v[2].copy()
    x = x_vector - np.dot(x_vector, normal) * normal
    x = x / np.linalg.norm(x)
    z = np.cross(x, normal)
    if np.dot(z, points[1] - points[2]) < 0:
        normal, z = -normal, -z
    return np.stack([x, normal, z], 1)


@pytest.fixture(scope="module")
def cup_and_solid() -> tuple[trimesh.Trimesh, FilledSolid]:
    cup = _open_cup_mesh()
    return cup, cavity_fill(cup, pitch=2e-3)


@pytest.fixture(scope="module")
def robot_hand() -> RobotHand:
    return RobotHand.from_config("sharpa_wave", dtype=torch.float64)


def _robot_keypoints(im: InteractionMeshRetargeter, q_joints: np.ndarray, T: int) -> np.ndarray:
    import jax.numpy as jnp

    x = jnp.asarray(np.r_[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q_joints])
    P = np.asarray(im.model.poses(x))
    return np.repeat(P[im.kp_link][None, :, :3, 3], T, 0)


def test_palm_frame_vectorized_matches_svd_without_svd(monkeypatch):
    rng = np.random.default_rng(42)
    kps = rng.normal(size=(200, 21, 3)) * 0.05
    refs = np.stack([_svd_palm_frame_ref(kps[t]) for t in range(len(kps))])

    monkeypatch.setattr(np.linalg, "svd", lambda *a, **k: (_ for _ in ()).throw(AssertionError("svd called")))
    single = palm_frame(kps[0])
    batched = palm_frame(kps)
    assert single.shape == (3, 3) and batched.shape == (200, 3, 3)
    np.testing.assert_allclose(single, refs[0], atol=1e-13)
    np.testing.assert_allclose(batched, refs, atol=1e-13)


def test_closed_form_so3_and_unwrap_match_scipy():
    rng = np.random.default_rng(7)
    T = 250
    eulers = np.cumsum(rng.normal(scale=0.12, size=(T, 3)), axis=0)
    R_in = Rotation.from_rotvec(np.cumsum(rng.normal(scale=0.08, size=(T, 3)), axis=0)).as_matrix()

    Re_ref = Rotation.from_euler("XYZ", eulers).as_matrix()
    Rw_ref = np.einsum("tij,tjk->tik", R_in, Re_ref)
    rv_ref = Rotation.from_matrix(Rw_ref).as_rotvec()
    for t in range(1, T):
        w, wp = rv_ref[t], rv_ref[t - 1]
        th = np.linalg.norm(w)
        if th > 1e-9:
            u = w / th
            k = np.round((np.dot(u, wp) - th) / (2 * np.pi))
            rv_ref[t] = u * (th + 2 * np.pi * k)

    Re_fast = im_mod._euler_xyz_to_matrix(eulers)
    np.testing.assert_allclose(Re_fast, Re_ref, atol=1e-14)
    rv_fast = im_mod._unwrap_rotvec(im_mod._matrix_to_rotvec(R_in @ Re_fast))
    np.testing.assert_allclose(rv_fast, rv_ref, atol=1e-12)


def test_cavity_always_on_array_cache_and_env_disable(tmp_path, monkeypatch, cup_and_solid):
    cup, solid = cup_and_solid
    monkeypatch.setenv("EMR_FAST_PREP", "0")
    monkeypatch.setattr(paths, "CACHE_DIR", tmp_path)
    monkeypatch.delenv(array_cache.ARRAY_CACHE_ENV, raising=False)

    builds = []
    orig_shell = cavity_mod._shell_solid

    def counted_shell(m, pitch=cavity_mod.DEFAULT_PITCH):
        builds.append(1)
        return orig_shell(m, pitch)

    monkeypatch.setattr(cavity_mod, "_shell_solid", counted_shell)
    lo1, occ1 = shell_solid(cup, pitch=2e-3)
    lo2, occ2 = shell_solid(cup, pitch=2e-3)
    assert len(builds) == 1
    assert np.array_equal(lo1, lo2) and np.array_equal(occ1, occ2)
    derived = tmp_path / array_cache.ARRAY_CACHE_SUBDIR
    assert len(list(derived.glob("shell_solid_*.npz"))) == 1

    plug1, rep1 = cavity_plug_parts(solid, 0.0, max_planes=16)
    plug2, rep2 = cavity_plug_parts(solid, 0.0, max_planes=16)
    assert len(list(derived.glob("cavity_plug_*.npz"))) == 1
    assert rep1 == rep2 and len(plug1) == len(plug2)
    for a, b in zip(plug1, plug2, strict=True):
        assert np.array_equal(a, b)

    monkeypatch.setenv(array_cache.ARRAY_CACHE_ENV, "0")
    shell_solid(cup, pitch=2e-3)
    assert len(builds) == 2


def test_hand_free_solid_bbox_fast_skip_and_equivalence(monkeypatch, cup_and_solid):
    cup, solid = cup_and_solid
    rng = np.random.default_rng(11)
    T, V = 180, 778
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(rng.normal(scale=0.3, size=(T, 3))).as_matrix()
    poses[:, :3, 3] = [0.2, -0.1, 0.8]

    far_hand = rng.normal(scale=0.03, size=(T, V, 3)) + np.array([-0.5, 0.4, 0.8])
    monkeypatch.setattr(
        cavity_mod,
        "shell_solid",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("shell_solid should be skipped for far hand")),
    )
    out_far, rep_far = hand_free_solid(solid, cup, far_hand, object_poses=poses)
    assert out_far is solid and rep_far["pocket_cm3"] == 0.0
    monkeypatch.undo()

    near_hand = far_hand.copy()
    finger_local = np.zeros((20, V, 3))
    finger_local[:, :25, 2] = np.linspace(0.045, 0.010, 25)[None, :]
    near_hand[40:60] = np.einsum("tij,tvj->tvi", poses[40:60, :3, :3], finger_local) + poses[40:60, None, :3, 3]

    ref_solid, ref_rep = hand_free_solid(solid, cup, points_in_object_frame(near_hand, poses))
    opt_solid, opt_rep = hand_free_solid(solid, cup, near_hand, object_poses=poses)
    assert opt_rep == ref_rep
    assert np.array_equal(opt_solid.filled, ref_solid.filled)


def test_load_object_parts_memo_and_sample_object_points_memo(tmp_path, monkeypatch):
    obj_dir = tmp_path / "mug"
    obj_dir.mkdir()
    box = trimesh.creation.box(extents=(0.04, 0.05, 0.06))
    mesh_path = obj_dir / "mesh.stl"
    box.export(mesh_path)

    loads = []
    orig_load = trimesh.load

    def counted_load(*a, **k):
        loads.append(1)
        return orig_load(*a, **k)

    monkeypatch.setattr(trimesh, "load", counted_load)
    p1 = load_object_parts(tmp_path, "mug")
    p2 = load_object_parts(tmp_path, "mug")
    assert len(loads) == 1
    np.testing.assert_array_equal(p1[0], p2[0])

    tips = np.array([[0.02, 0.0, 0.0]] * 5)
    s1 = sample_object_points(box, tips, 36, seed=0, sigma=0.01, alpha=30.0)
    s2 = sample_object_points(box, tips, 36, seed=0, sigma=0.01, alpha=30.0)
    np.testing.assert_array_equal(s1, s2)
    assert op_mod is not None


def test_p_pad_buckets_reuse_compiled_engine(robot_hand):
    im = InteractionMeshRetargeter(robot_hand)
    q = 0.5 * (np.asarray(im.model.q_lower) + np.asarray(im.model.q_upper))
    T = 8
    kp = _robot_keypoints(im, q, T)
    poses = np.repeat(np.eye(4)[None], T, 0)
    poses[:, :3, 3] = [0.5, 0.0, 0.0]

    for n_parts in (1, 3, 7):
        boxes = [
            trimesh.creation.box(extents=(0.02, 0.02, 0.02)).apply_translation([0.03 * i, 0.0, 0.0]).vertices
            for i in range(n_parts)
        ]
        parts = ConvexPartsObject(boxes, poses, near_hand_m=None)
        mesh = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
        im.retarget(kp, mesh, poses, parts, fps=30.0)
    assert len(im._compiled) == 1

    boxes_12 = [
        trimesh.creation.box(extents=(0.015, 0.015, 0.015)).apply_translation([0.02 * i, 0.0, 0.0]).vertices
        for i in range(12)
    ]
    im.retarget(
        kp, trimesh.creation.box(extents=(0.04, 0.04, 0.04)), poses, ConvexPartsObject(boxes_12, poses), fps=30.0
    )
    assert len(im._compiled) == 2


def test_floating_presets_and_skip_dead_overlap_mm(monkeypatch):
    assert "keypoints" in PRESETS and "keypoints_fast" in PRESETS
    solver = FloatingHandSolver()

    def fake_solve(clip, side, preset="surface", obj=None):
        return floating_mod.FloatingHand(
            side=side,
            preset=preset,
            q=np.zeros((4, 28)),
            joint_names=[f"j{i}" for i in range(22)],
            fingers=np.zeros((4, 22)),
            palm_world=np.repeat(np.eye(4)[None], 4, 0),
            part_index=np.zeros(4, dtype=np.int64),
            palm_in_part=np.repeat(np.eye(4)[None], 4, 0),
            solve_s=0.01,
            fps=400.0,
        )

    monkeypatch.setattr(solver, "solve", fake_solve)
    monkeypatch.setattr(
        solver,
        "overlap_mm",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("overlap_mm should not run on keypoints presets")),
    )
    for preset in ("keypoints", "keypoints_fast"):
        out = solver.solve_pair(SimpleNamespace(), preset, couple="auto")
        for h in out.values():
            assert "hand_hand_max_mm" in h.diagnostics
            assert h.diagnostics["coupled"].startswith("not available for")


def test_keypoints_fast_idle_bypass_and_strided_delaunay(robot_hand):
    fast_st = InteractionMeshSettings.fast(noncontact_stride=2)
    assert fast_st.object_samples == 50
    assert fast_st.topo_stride >= 4 and fast_st.iters <= 8 and fast_st.idle_bypass is True
    assert fast_st.noncontact_stride == 2 and fast_st.iters_smooth >= 2
    im = InteractionMeshRetargeter(robot_hand, fast_st)
    q = 0.5 * (np.asarray(im.model.q_lower) + np.asarray(im.model.q_upper))

    T_idle = 32
    kp_idle = _robot_keypoints(im, q, T_idle)
    box = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    poses_far = np.repeat(np.eye(4)[None], T_idle, 0)
    poses_far[:, :3, 3] = [0.6, 0.0, 0.0]
    parts_far = ConvexPartsObject([box.vertices], poses_far, near_hand_m=None)
    res_idle = im.retarget(kp_idle, box, poses_far, parts_far, fps=30.0)
    assert res_idle.diagnostics["idle_bypass"] is True
    assert res_idle.diagnostics["delaunay_frames"] == 0
    assert res_idle.timing["compile_s"] == 0.0
    assert res_idle.q.shape == (T_idle, 6 + im.model.n_joints) and np.isfinite(res_idle.q).all()

    T_near = 20
    kp_near = _robot_keypoints(im, q, T_near)
    for t in range(T_near):
        kp_near[t, :, 0] += 0.001 * t
    poses_near = np.repeat(np.eye(4)[None], T_near, 0)
    poses_near[:, :3, 3] = kp_near[0, 8] + np.array([0.03, 0.0, 0.0])
    parts_near = ConvexPartsObject([box.vertices], poses_near, near_hand_m=None)
    res_near = im.retarget(kp_near, box, poses_near, parts_near, fps=30.0)
    assert res_near.diagnostics["idle_bypass"] is False
    assert 1 <= res_near.diagnostics["delaunay_frames"] <= 6

    kp_jump = kp_near.copy()
    kp_jump[2:, 8, 2] += 0.020
    res_jump = im.retarget(kp_jump, box, poses_near, parts_near, fps=30.0)
    assert res_jump.diagnostics["delaunay_frames"] > res_near.diagnostics["delaunay_frames"]


def test_mirror_convex_parts_object_matches_mirrored_parts():
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    rng = np.random.default_rng(19)
    T = 10
    p1 = trimesh.creation.box(extents=(0.04, 0.06, 0.05)).apply_translation([0.02, -0.01, 0.03]).vertices
    p2 = trimesh.creation.icosphere(subdivisions=1, radius=0.025).apply_translation([-0.03, 0.02, 0.0]).vertices
    poses_r = np.tile(np.eye(4), (T, 1, 1))
    poses_r[:, :3, :3] = Rotation.from_rotvec(rng.normal(scale=0.3, size=(T, 3))).as_matrix()
    poses_r[:, :3, 3] = rng.normal(scale=0.1, size=(T, 3))
    m4 = np.diag([-1.0, 1.0, 1.0, 1.0])
    poses_l = m4 @ poses_r @ m4

    obj_r = ConvexPartsObject([p1, p2], poses_r, max_planes=32)
    obj_l_ref = ConvexPartsObject([p1 @ MIRROR_X, p2 @ MIRROR_X], poses_l, max_planes=32)
    obj_l_fast = mirror_convex_parts_object(obj_r, poses_l)

    query = torch.as_tensor(rng.normal(scale=0.06, size=(200, 3)), dtype=torch.float64)
    for t in range(T):
        q_t = query + torch.as_tensor(poses_l[t, :3, 3], dtype=torch.float64)
        np.testing.assert_allclose(
            obj_l_fast.penetration(q_t, t).numpy(),
            obj_l_ref.penetration(q_t, t).numpy(),
            atol=1e-12,
        )


def test_overlap_mm_palm_sphere_precheck(monkeypatch):
    import extreme_motion_retargeting.eval.hoi as eval_hoi

    solver = FloatingHandSolver()
    pr = np.repeat(np.eye(4)[None], 6, 0)
    pl_far = pr.copy()
    pl_far[:, 0, 3] = 0.50

    def mk_fh(side, palm):
        return floating_mod.FloatingHand(
            side=side,
            preset="surface",
            q=np.zeros((len(palm), 28)),
            joint_names=[f"j{i}" for i in range(22)],
            fingers=np.zeros((len(palm), 22)),
            palm_world=palm,
            part_index=np.zeros(len(palm), dtype=np.int64),
            palm_in_part=palm.copy(),
            solve_s=0.01,
            fps=300.0,
        )

    monkeypatch.setattr(
        eval_hoi,
        "floating_hand_overlap",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("MuJoCo overlap called when palms >= 0.44m")),
    )
    assert solver.overlap_mm({"right": mk_fh("right", pr), "left": mk_fh("left", pl_far)}) == 0.0

    seen_len = []
    solver._ctx = object()
    monkeypatch.setattr(
        eval_hoi,
        "floating_hand_overlap",
        lambda ctx, pw, fg: seen_len.append(len(pw["right"])) or np.full(len(pw["right"]), 0.003),
    )
    pl_mix = pl_far.copy()
    pl_mix[[1, 4], 0, 3] = 0.10
    assert np.isclose(solver.overlap_mm({"right": mk_fh("right", pr), "left": mk_fh("left", pl_mix)}), 3.0)
    assert seen_len == [2]


def test_tail_padding_cond_and_noncontact_stride_pchip(robot_hand):
    st_exact = InteractionMeshSettings(output_sg_window=0)
    im = InteractionMeshRetargeter(robot_hand, st_exact)
    q = 0.5 * (np.asarray(im.model.q_lower) + np.asarray(im.model.q_upper))
    T_long = 64
    kp = _robot_keypoints(im, q, T_long)
    for t in range(T_long):
        kp[t, :, 1] += 0.0005 * t
    box = trimesh.creation.box(extents=(0.04, 0.04, 0.04))
    poses = np.repeat(np.eye(4)[None], T_long, 0)
    poses[:, :3, 3] = kp[:, 8] + np.array([0.025, 0.0, 0.0])

    r64 = im.retarget(kp, box, poses, ConvexPartsObject([box.vertices], poses, near_hand_m=None), fps=30.0)
    r19 = im.retarget(
        kp[:19], box, poses[:19], ConvexPartsObject([box.vertices], poses[:19], near_hand_m=None), fps=30.0
    )
    np.testing.assert_allclose(r19.q, r64.q[:19], atol=1e-13)

    cmask = np.zeros(40, dtype=bool)
    cmask[15:25] = True
    poses40 = poses[:40].copy()
    poses40[:12, :3, 3] += 0.20
    poses40[28:, :3, 3] += 0.20
    fast_st = InteractionMeshSettings.fast(noncontact_stride=2)
    r_nc = im.retarget(
        kp[:40],
        box,
        poses40,
        ConvexPartsObject([box.vertices], poses40, near_hand_m=None),
        fps=30.0,
        settings=fast_st,
        contact_mask=cmask,
    )
    assert r_nc.q.shape == (40, 6 + im.model.n_joints) and np.isfinite(r_nc.q).all()
    assert r_nc.diagnostics["solved_frames"] < 40
