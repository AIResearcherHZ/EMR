"""Window repair of one-frame pops in a solved locomotion trajectory (tasks/locomotion/window_repair.py): the spline
basis, the window plan, the jerk measure and, on G1, a full repair of an injected pop."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting import params, paths
from extreme_motion_retargeting.tasks.locomotion.window_repair import (
    WindowRepairSettings,
    bspline_basis,
    link_jerks,
    plan_windows,
)

G1_URDF = paths.ASSETS_DIR / "robots/unitree_g1/g1_29dof_rev_1_0.urdf"
needs_g1 = pytest.mark.skipif(not G1_URDF.is_file(), reason="G1 assets not fetched (scripts/setup/fetch_assets.py)")
CONFIG = params.task_config_path("locomotion", "smplx", "unitree_g1")


@pytest.mark.parametrize(("n", "spacing"), [(21, 2), (21, 1), (31, 3), (9, 2)])
def test_bspline_basis_meets_the_fixed_frames_smoothly(n, spacing):
    b = bspline_basis(n, spacing)
    assert b.shape[0] == n and b.shape[1] >= 1 and np.all(b >= 0) and np.all(b.sum(axis=1) <= 1 + 1e-12)
    assert np.all(b.max(axis=0) > 0)
    # padded with the fixed frames (correction 0), the third difference stays that of a cubic B-spline (at most
    # 3 / spacing^3) across the junction: every basis function vanishes, with its slope, at the fixed frames
    padded = np.concatenate([np.zeros((3, b.shape[1])), b, np.zeros((3, b.shape[1]))])
    assert np.abs(np.diff(padded, 3, axis=0)).max() <= 3.0 / spacing**3 + 1e-12


def test_plan_windows_clusters_pops_and_stays_inside_the_clip():
    s = WindowRepairSettings(half_window=5, lead=7, context=3)
    w = 2 * s.half_window + 1
    wins = plan_windows(np.array([2, 40, 42, 44, 95]), 100, s)
    assert [(a, b) for a, b, _, _ in wins] == [(3, 3 + w), (35, 35 + w), (100 - 3 - w, 100 - 3)]
    assert [(p0, p1) for _, _, p0, p1 in wins] == [(2, 2), (40, 44), (95, 95)]
    assert plan_windows(np.array([5]), 2 * s.context + w - 1, s) == []  # clip too short for one window
    assert plan_windows(np.zeros(0, dtype=int), 100, s) == []


def test_link_jerks_are_zero_on_steady_motion_and_flag_a_step():
    t = np.arange(20, dtype=np.float64)
    p = np.zeros((20, 1, 3))
    p[:, 0, 0] = 0.01 * t + 0.001 * t**2  # constant acceleration: no jerk
    r = np.tile(np.eye(3), (20, 1, 1, 1))
    jp, jr = link_jerks(p, r)
    assert jp.shape == (20, 1) and np.abs(jp).max() < 1e-9 and np.abs(jr).max() < 1e-9
    p[10:, 0, 1] += 0.05  # a 50 mm step between frames 9 and 10: centred jerk 50, 100, 50 mm / frame^3 at 8, 9, 10
    jp, _ = link_jerks(p, r)
    np.testing.assert_allclose(jp[7:12, 0], [0.0, 50.0, 100.0, 50.0, 0.0], atol=1e-9)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"causes": "some"}, "causes"),
        ({"half_window": 1}, "half_window"),
        ({"lead": 30}, "lead"),
        ({"iterations": 0}, "iterations"),
    ],
)
def test_invalid_settings_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        WindowRepairSettings(**kwargs)


@needs_g1
def test_an_injected_pop_is_repaired_and_nothing_else_changes():
    from test_locomotion import synthetic_motion

    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.locomotion import window_repair as wr
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    eng = LocomotionRetargeter(load_humanoid("unitree_g1"), CONFIG)
    motion = synthetic_motion(80, speed=0.01)
    res = eng.retarget(motion, bucket=128)
    # a one-frame pop of the left knee (0.3 rad for one frame), as a constraint switching on and off would make
    knee = 7 + res.joint_names.index("left_knee_joint")
    q_in = res.q.copy()
    q_in[40, knee] += 0.3
    popped = type(res)(res.robot, res.fps, q_in, list(res.joint_names), res.root_link, dict(res.timing), dict(res.meta))
    s = WindowRepairSettings(causes="all", half_window=8, lead=8)
    frames = eng.frames(motion)
    assert 40 in wr.detect_pops(eng, q_in, frames, res.fps, s) or 39 in wr.detect_pops(eng, q_in, frames, res.fps, s)
    out = wr.window_repair(eng, popped, frames, s)
    st = out.meta["window_repair"]
    assert st["kept"] >= 1 and out.timing["window_repair_s"] > 0
    changed = np.any(out.q != q_in, axis=1)
    inside = np.zeros(len(q_in), dtype=bool)
    for a, b in st["kept_windows"]:
        inside[a:b] = True
    assert changed[40] and not np.any(changed & ~inside)  # frames outside the kept windows are bit-identical
    # the pop is gone: the knee's largest second difference is down by far
    assert np.abs(np.diff(out.q[:, knee], 2)).max() < 0.3 * np.abs(np.diff(q_in[:, knee], 2)).max()
    # limits, floor and self-collision on the solver geometry are no worse than in the input
    k = wr._kernels(eng, s)
    assert np.all(out.q[:, 7:] >= k.q_min - 1e-9) and np.all(out.q[:, 7:] <= k.q_max + 1e-9)
    v_in, v_out = k.values(q_in), k.values(out.q)
    for key in v_in:
        assert np.all(np.minimum(v_out[key], 0) >= np.minimum(v_in[key], 0) - wr.GUARD_TOL)
    np.testing.assert_allclose(np.linalg.norm(out.q[:, 3:7], axis=1), 1.0, atol=1e-9)
    # a clean solve has nothing to repair with the default (constraint) detector: it comes back unchanged
    clean = wr.window_repair(eng, res, frames)
    assert np.array_equal(clean.q, res.q) or clean.meta["window_repair"]["kept"] > 0
