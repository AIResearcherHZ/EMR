"""Tests for simulator-aligned convex-hull collision, convex-parts SDF grids and clearance projection
(:mod:`emr.tasks.dexterous.parts_collision`)."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest
import torch
import trimesh

from emr import array_cache
from emr.eval.bench import cut_clip, make_clip
from emr.robots import RobotHand
from emr.tasks.dexterous import (
    model,  # configures JAX first
    solver,
)
from emr.tasks.dexterous.config import SolverConfig, frax_settings
from emr.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
from emr.tasks.dexterous.object_parts import ConvexPartsObject
from emr.tasks.dexterous.parts_collision import (
    DENSE_GROUPS,
    _prepare_part_frames,
    _prepare_part_statics,
    bidirectional_rows,
    exit_planes,
    group_spheres,
    pair_candidates,
    part_outer_geometry,
    parts_sdf_grid,
    robot_hull_collision,
    spatial_groups,
)

# isort: split
import jax
import jax.numpy as jnp


def _box(lo, hi) -> np.ndarray:
    return np.asarray(trimesh.creation.box(bounds=np.asarray([lo, hi], float)).vertices, np.float64)


def test_default_presets_keep_convex_parts_options_off():
    """Existing presets keep every new convex-parts field at its legacy default so SHARPA Wave and
    Unitree Dex5 outputs do not change unless opted in."""
    for variant in ("fast", "surface", "surface_strict"):
        st = frax_settings(variant)
        assert st.collision_geometry == "surface"
        assert st.keypoint_collision_geometry == ""
        assert st.keypoint_parts_per_link == 0
        assert st.keypoint_row_penalty == 0.0
        assert st.hard_eps_mm == -1.0
        assert st.surface_geometry == "mesh"
        assert st.anchor_geometry == ""
        assert st.parts_project_iters == 0


def test_robot_hull_collision_covers_wuji_links(tmp_path, monkeypatch):
    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    robot = RobotHand.from_config("wuji_hand2")
    excl = KEYPOINT_MAPS["wuji_hand2"].collision_excluded
    hc = robot_hull_collision(robot, excl)
    assert hc["geom_link"].shape == (22,)
    assert np.all(np.diff(hc["surf_link"]) >= 0)  # sorted contiguous link blocks
    excl_idx = {robot.link_index[n] for n in excl}
    assert not (set(hc["geom_link"].tolist()) & excl_idx)
    assert not (set(hc["surf_link"].tolist()) & excl_idx)
    # Cached read is bit-identical
    hc2 = robot_hull_collision(robot, excl)
    for k in hc:
        assert hc[k].tobytes() == hc2[k].tobytes()


def test_part_outer_geometry_marks_internal_seams(tmp_path, monkeypatch):
    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    b1 = _box([0.0, -0.02, -0.02], [0.052, 0.02, 0.02])
    b2 = _box([0.048, -0.02, -0.02], [0.10, 0.02, 0.02])
    obj = ConvexPartsObject([b1, b2], np.eye(4)[None])
    pts, mask, outer = part_outer_geometry(obj, n_samples=128)
    assert pts.shape == (2, 128, 3) and mask.shape == (2, 128)
    # Each box has 6 faces: 5 exterior faces True and the 1 shared interior seam face False
    for p_idx, expected_n in ((0, np.array([1.0, 0.0, 0.0])), (1, np.array([-1.0, 0.0, 0.0]))):
        eq = obj.equations[p_idx, :6]
        assert int(outer[p_idx, :6].sum()) == 5
        seam_h = int(np.flatnonzero(~outer[p_idx, :6])[0])
        np.testing.assert_allclose(eq[seam_h, :3], expected_n, atol=1e-6)
    # No kept sample of part 0 lies deep inside part 1
    p0 = pts[0][mask[0]]
    eq1 = obj.equations[1, :6]
    assert float((p0 @ eq1[:, :3].T + eq1[:, 3]).max(1).min()) >= -3e-4


def test_parts_sdf_grid_seals_internal_seam(tmp_path):
    b1 = _box([-0.04, -0.02, -0.02], [0.005, 0.02, 0.02])
    b2 = _box([-0.005, -0.02, -0.02], [0.04, 0.02, 0.02])
    grid = parts_sdf_grid([b1, b2], tmp_path / "sdf", spacing=0.002, surface_samples=60_000)
    grid_cached = parts_sdf_grid([b1, b2], tmp_path / "sdf", spacing=0.002, surface_samples=60_000)
    assert grid.values.tobytes() == grid_cached.values.tobytes()
    # A point right on the internal overlap [0, 0, 0] is 20 mm inside the union (sd ~ -0.02 m, not 0)
    q = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.025]], dtype=torch.float64)
    sd = grid.torch_sampler(torch.float64)(q)
    assert float(sd[0]) < -0.018
    assert abs(float(sd[1]) - 0.005) < 0.002


def test_bidirectional_rows_jacobian_matches_jvp():
    robot = RobotHand.from_config("wuji_hand2")
    hc = robot_hull_collision(robot, KEYPOINT_MAPS["wuji_hand2"].collision_excluded)
    hm = model.HandModel.from_robot(robot).with_surface(hc["surf_local"], hc["surf_link"])
    fm = solver.FastModel(hm)

    rng = np.random.default_rng(7)
    b1 = _box([-0.018, -0.018, -0.018], [0.018, 0.018, 0.018])
    spike = np.array([[0.0, 0.0, 0.028], [-0.01, -0.01, -0.01], [0.01, -0.01, -0.01], [0.0, 0.012, -0.01]])
    cobj = ConvexPartsObject([b1, spike], np.eye(4)[None])
    P_pad, statics = _prepare_part_statics(cobj, n_samples=128)
    Rp, tp, part_ok = _prepare_part_frames(cobj, 1, P_pad)

    q0 = np.zeros(6 + hm.n_joints)
    q0[6:] = 0.3 * (hm.q_lower + hm.q_upper)
    x0 = model.card_to_x(jnp.asarray(q0))
    P0 = np.asarray(hm.poses(x0))
    g_idx = 3
    gl = int(hc["geom_link"][g_idx])
    gc_w = P0[gl, :3, :3] @ hc["geom_center"][g_idx] + P0[gl, :3, 3]
    tp_j = jnp.asarray(tp[0]).at[0].set(gc_w).at[1].set(gc_w + np.array([0.004, -0.003, 0.002]))
    Rp_j, pok_j = jnp.asarray(Rp[0]), jnp.asarray(part_ok[0])

    phi_q, G_q, valid_q, _, min_phi = bidirectional_rows(
        fm, hc, x0, Rp_j, tp_j, pok_j, *statics, n_pairs=8, rows_per_dir=4, max_rows=64
    )
    assert int(jnp.sum(valid_q)) >= 8 and float(min_phi) < 0.0
    mask = np.asarray(valid_q)
    for _ in range(3):
        v = jnp.asarray(rng.standard_normal(hm.nv) * 1e-3)
        _, dphi = jax.jvp(
            lambda eps, v=v: bidirectional_rows(
                fm,
                hc,
                hm.robot.integrate(x0, eps * v, 1.0),
                Rp_j,
                tp_j,
                pok_j,
                *statics,
                n_pairs=8,
                rows_per_dir=4,
                max_rows=64,
            )[0],
            (0.0,),
            (1.0,),
        )
        err = np.max(np.abs(np.asarray(G_q @ v)[mask] + np.asarray(dphi)[mask]))
        rel = err / max(np.linalg.norm(np.asarray(dphi)[mask]), 1e-12)
        assert rel < 1e-6


def test_spatial_groups_are_compact_equal_blocks():
    rng = np.random.default_rng(0)
    pts, mask = rng.uniform(-0.02, 0.02, (2, 96, 3)), np.ones((2, 96), bool)
    mask[1, 70:] = False
    order = spatial_groups(pts, mask, 8)
    for r in range(2):
        assert sorted(order[r]) == list(range(96))
        blocks = order[r].reshape(8, 12)
        sizes = [int(mask[r][b].sum()) for b in blocks]
        assert max(sizes) - min(sizes) <= 1 and sum(sizes) == int(mask[r].sum())
        spread = np.mean([np.ptp(pts[r][b[mask[r][b]]], axis=0).max() for b in blocks])
        assert spread < 0.6 * np.ptp(pts[r][mask[r]], axis=0).max()  # blocks are local, not random subsets
    with pytest.raises(ValueError):
        spatial_groups(pts, mask, 7)
    ordered = np.take_along_axis(pts, order[..., None], 1), np.take_along_axis(mask, order, 1)
    cen, rad, near = (np.asarray(a) for a in group_spheres(*ordered, 8))
    p, m = ordered[0].reshape(2, 8, 12, 3), ordered[1].reshape(2, 8, 12)
    d = np.linalg.norm(p - cen[:, :, None], axis=-1)
    assert np.all(np.where(m, d, 0.0) <= rad[..., None] + 1e-12) and np.all(np.take_along_axis(m, near[..., None], 2))
    n = rng.standard_normal((5, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)  # unit normals: a plane value changes at most 1:1 with distance
    low = np.max(cen @ n.T + 0.01, -1) - rad
    assert np.all(np.where(m, np.max(p @ n.T + 0.01, -1), np.inf) >= low[..., None] - 1e-12)


def test_pair_candidates_keep_the_deepest_sample():
    """The rows on a frame's candidates (every sample of the groups whose bounding spheres reach deepest, one sample of
    each other group) find the same deepest point as testing every sample, and their Jacobian matches the JVP."""
    robot = RobotHand.from_config("wuji_hand2")
    hc = robot_hull_collision(robot, KEYPOINT_MAPS["wuji_hand2"].collision_excluded)
    hm = model.HandModel.from_robot(robot).with_surface(hc["surf_local"], hc["surf_link"])
    fm = solver.FastModel(hm)
    order = spatial_groups(np.asarray(hc["geom_pts"]), np.asarray(hc["geom_mask"]), 32)
    hg = {
        **hc,
        "geom_pts": np.take_along_axis(np.asarray(hc["geom_pts"]), order[..., None], 1),
        "geom_mask": np.take_along_axis(np.asarray(hc["geom_mask"]), order, 1),
    }
    b1 = _box([-0.018, -0.018, -0.018], [0.018, 0.018, 0.018])
    spike = np.array([[0.0, 0.0, 0.028], [-0.01, -0.01, -0.01], [0.01, -0.01, -0.01], [0.0, 0.012, -0.01]])
    cobj = ConvexPartsObject([b1, spike], np.eye(4)[None])
    P_pad, statics = _prepare_part_statics(cobj, n_samples=128, groups=32)
    Rp, tp, part_ok = _prepare_part_frames(cobj, 1, P_pad)
    q0 = np.zeros(6 + hm.n_joints)
    q0[6:] = 0.3 * (hm.q_lower + hm.q_upper)
    x0 = model.card_to_x(jnp.asarray(q0))
    P0 = np.asarray(hm.poses(x0))
    gl = int(hc["geom_link"][3])
    gc_w = P0[gl, :3, :3] @ hc["geom_center"][3] + P0[gl, :3, 3]
    Rp_j, pok_j = jnp.asarray(Rp[0]), jnp.asarray(part_ok[0])
    for off in ([0.0, 0.0, 0.012], [0.0, 0.0, 0.026], [0.02, -0.004, 0.0]):  # deep, shallow, side
        tp_j = jnp.asarray(tp[0]).at[0].set(gc_w + np.array(off)).at[1].set(gc_w + np.array([0.004, -0.003, 0.002]))
        sel = pair_candidates(fm, hg, x0, Rp_j, tp_j, pok_j, *statics[:5], 16, 32)
        dense = DENSE_GROUPS
        assert sel[3].shape == sel[5].shape == (16, 32 + dense * 12)  # 384 hull samples: 32 groups of 12
        assert sel[4].shape == sel[6].shape == (16, 32 + dense * 4)  # 128 part samples: 32 groups of 4
        assert all(
            len(set(np.asarray(c)[np.asarray(m)].tolist())) == int(np.sum(m))
            for c, m in zip(sel[3], sel[5], strict=True)
        )

        def rows(x, s=sel, t=tp_j):
            return bidirectional_rows(
                fm, hg, x, Rp_j, t, pok_j, *statics, n_pairs=16, rows_per_dir=3, max_rows=64, select=s
            )

        full, cand = (
            bidirectional_rows(fm, hg, x0, Rp_j, tp_j, pok_j, *statics, n_pairs=16, rows_per_dir=3, max_rows=64),
            rows(x0),
        )
        assert float(cand[4]) == float(full[4])
    assert float(full[4]) < 0.0
    mask, v = np.asarray(cand[2]), jnp.asarray(np.random.default_rng(3).standard_normal(hm.nv) * 1e-3)
    _, dphi = jax.jvp(lambda eps: rows(hm.robot.integrate(x0, eps * v, 1.0))[0], (0.0,), (1.0,))
    err = np.max(np.abs(np.asarray(cand[1] @ v)[mask] + np.asarray(dphi)[mask]))
    assert err / max(np.linalg.norm(np.asarray(dphi)[mask]), 1e-12) < 1e-6


def test_wuji_parts_projection_caps_penetration():
    full = make_clip("tripod_sphere", 0, "pressure")
    ep, anchors = cut_clip(full.episode, full.anchors, slice(24, 34))
    clip = type(full)(full.preset, full.seed, full.mode, ep, anchors)
    robot = RobotHand.from_config("wuji_hand2", dtype=torch.float64)
    v = np.asarray(ep.object_mesh.vertices)
    halves = [v[v[:, 0] <= 1e-3], v[v[:, 0] >= -1e-3]]
    obj = ConvexPartsObject(halves, ep.object_poses)
    st = replace(
        solver.frax_settings("fast"),
        polish=False,
        collision_geometry="convex_hull",
        object_parts_per_frame=4,
        parts_project_iters=6,
        parts_project_tol_mm=0.60,
        parts_project_passes=2,
        parts_project_info_lambda=1000.0,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*thumb map.*")
        ret = solver.FraxRetargeter(robot, SolverConfig(), settings=st)
        res = ret.retarget(clip.hand, clip.anchors, obj)
    lo, hi = robot.q_lower.numpy(), robot.q_upper.numpy()
    assert np.isfinite(res.q).all()
    assert (res.q[:, 6:] >= lo - 1e-9).all() and (res.q[:, 6:] <= hi + 1e-9).all()
    pp = res.diagnostics["parts_project"]
    assert pp["depth_mm_max_after"] <= 0.75
    # the warm-up compiled the one program the passes run: no second compile inside the timed projection
    assert ret._project and all(progs["chunk"]._cache_size() == 1 for progs in ret._project.values())


def test_exit_planes_skip_internal_seams(tmp_path, monkeypatch):
    """A sample inside a part next to the seam it shares with a sibling part leaves through the nearest outer
    facet, not the seam; a part without outer facets keeps every plane."""
    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    b1 = _box([0.0, -0.02, -0.02], [0.052, 0.02, 0.02])
    b2 = _box([0.048, -0.02, -0.02], [0.10, 0.02, 0.02])
    obj = ConvexPartsObject([b1, b2], np.eye(4)[None])
    _, _, outer = part_outer_geometry(obj, n_samples=128)
    eq = np.asarray(obj.equations[0, :6])
    x = np.array([[0.050, 0.0, 0.0], [0.010, 0.0, 0.019]])  # 2 mm from the seam; 1 mm under the +z face
    V = jnp.asarray((x @ eq[:, :3].T + eq[:, 3])[None])  # [1, 2, 6]
    seam = int(np.flatnonzero(~outer[0, :6])[0])
    h_all = np.asarray(exit_planes(V))
    h_out = np.asarray(exit_planes(V, jnp.asarray(outer[:1, :6])))
    assert h_all[0, 0] == seam and h_out[0, 0] != seam and outer[0, h_out[0, 0]]
    assert h_out[0, 1] == h_all[0, 1]  # the nearest facet is an outer one anyway
    np.testing.assert_array_equal(np.asarray(exit_planes(V, jnp.zeros((1, 6), bool))), h_all)


def test_fast_path_primitives_match_references():
    import elastiqp.jax as eqp
    import torch

    from emr.contact.anchor_depth import _eval_grid_np
    from emr.human.penetration_fix import ObjectSDFGrid
    from emr.tasks.dexterous import surface_polish

    rng = np.random.default_rng(7)
    A = rng.standard_normal((12, 8))
    H = jnp.asarray(A.T @ A + 0.5 * np.eye(8))
    c = jnp.asarray(rng.standard_normal(8))
    lo, hi = jnp.full(8, -0.2), jnp.full(8, 0.2)
    xb, ok = model.solve_box_kkt(H, c, lo, hi, 1e-9)
    if bool(ok):
        ref = eqp.solve(H, c, jnp.vstack([jnp.eye(8), -jnp.eye(8)]), jnp.concatenate([hi, -lo]), eps_abs=1e-10).x
        np.testing.assert_allclose(np.asarray(xb), np.asarray(ref), atol=1e-7)

    vals = rng.standard_normal((7, 9, 11)).astype(np.float32)
    grid = ObjectSDFGrid(origin=np.array([-0.1, -0.2, 0.05]), spacing=0.01, values=vals)
    pts = rng.uniform([-0.08, -0.18, 0.07], [-0.05, -0.14, 0.12], size=(16, 3))
    flat_args = surface_polish.grid_args(grid)
    s_1d = np.asarray(surface_polish.sample_grid(*flat_args, jnp.asarray(pts)))
    s_3d = np.asarray(
        surface_polish.sample_grid(jnp.asarray(vals), flat_args[1], flat_args[2], flat_args[3], jnp.asarray(pts))
    )
    np.testing.assert_allclose(s_1d, s_3d, atol=1e-7)
    s_np, g_np = _eval_grid_np(grid, pts, with_grad=True)
    np.testing.assert_allclose(s_np, s_3d, atol=1e-6)
    eps = 1e-6
    fd = np.stack(
        [
            (_eval_grid_np(grid, pts + eps * np.eye(3)[k])[0] - _eval_grid_np(grid, pts - eps * np.eye(3)[k])[0])
            / (2 * eps)
            for k in range(3)
        ],
        -1,
    )
    np.testing.assert_allclose(g_np, fd, atol=1e-4)

    robot = RobotHand.from_config("wuji_hand2", dtype=torch.float64)
    q = rng.uniform(-0.1, 0.1, size=(5, robot.dof))
    q[:, 6:] = np.clip(q[:, 6:], robot.q_lower.numpy(), robot.q_upper.numpy())
    np.testing.assert_allclose(robot.link_poses_np(q), robot.link_poses(torch.as_tensor(q)).numpy(), atol=1e-12)
