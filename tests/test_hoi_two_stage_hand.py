"""Two-stage HOI hand stage (tasks/hoi/hand_stage.py) and its additions to the interaction-mesh solve: the batched
palm frames and axis-angle unwrap, the strided topology, keyframes and their interpolation, the wrist-range
rows, the HandPlan, the fingers-only refit and the hand's collision spheres.

The tests marked NEEDS_DATA run the stage on GRAB's cup_drink_1 and need $EMR_GRAB_PARTS_DIR (its convex
parts) and the GRAB data."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emr.paths import DATA_DIR

GRAB_PARTS = os.environ.get("EMR_GRAB_PARTS_DIR")
GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"
NEEDS_DATA = pytest.mark.skipif(
    not (GRAB_PARTS and Path(GRAB_PARTS).is_dir() and GRAB.exists()),
    reason="needs the GRAB data and $EMR_GRAB_PARTS_DIR",
)
ARCTIC_PARTS = os.environ.get("EMR_ARCTIC_PARTS_DIR")
ARCTIC_ROOT = Path(os.environ.get("EMR_ARCTIC_DIR") or (DATA_DIR / "raw_datasets" / "dexterous" / "arctic"))
ARCTIC_SCISSORS = ARCTIC_ROOT / "raw_seqs" / "s01" / "scissors_use_02.smplx.npy"
NEEDS_ARCTIC = pytest.mark.skipif(
    not (ARCTIC_PARTS and Path(ARCTIC_PARTS).is_dir() and ARCTIC_SCISSORS.exists()),
    reason="needs the ARCTIC data and $EMR_ARCTIC_PARTS_DIR",
)
G1, H2 = "unitree_g1_sharpa_wave", "unitree_h2_sharpa_wave"
CUP = "grab:s1/cup_drink_1@132-1018"
SCISSORS = "arctic:s01/scissors_use_02@30-654"
FULL = {"topology_stride": 1, "hold_keyframe_stride": 1, "free_keyframe_stride": 1}


def _rot(*xyz):
    return Rotation.from_euler("XYZ", xyz).as_matrix()


# ---------------------------------------------------------------------- no data
def test_palm_frames_are_the_per_frame_palm_frame():
    from emr.tasks.dexterous.interaction_mesh import palm_frame, palm_frames

    L = np.random.default_rng(0).normal(size=(16, 21, 3))
    np.testing.assert_allclose(palm_frames(L), np.stack([palm_frame(x) for x in L]), atol=1e-12)


def test_unwrap_rotvec_is_the_frame_by_frame_unwrap():
    from emr.tasks.dexterous.interaction_mesh import unwrap_rotvec

    angles = np.linspace(0.0, 5 * np.pi, 90)
    rv = Rotation.from_rotvec(angles[:, None] * np.array([0.6, 0.0, 0.8])).as_rotvec()
    ref = rv.copy()
    for t in range(1, len(ref)):
        th = np.linalg.norm(ref[t])
        if th > 1e-9:
            u = ref[t] / th
            ref[t] = u * (th + 2 * np.pi * np.round((u @ ref[t - 1] - th) / (2 * np.pi)))
    out = unwrap_rotvec(rv)
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-12)  # same branches; norms round alike
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), angles, atol=1e-9)


def test_strided_topology_reuses_the_edges_with_each_frames_weights():
    from emr.tasks.dexterous.interaction_mesh import laplacian_topology, strided_topology

    pts = np.random.default_rng(1).normal(size=(6, 71, 3)) * 0.05
    L1, n1 = strided_topology(pts, 30.0, 1)
    assert n1 == 6 and max(np.abs(L1[t] - laplacian_topology(pts[t], 30.0)).max() for t in range(6)) < 1e-15
    L3, n3 = strided_topology(pts, 30.0, 3)
    assert n3 == 2
    for t in (1, 2):  # frame 0's edges, the weights at frame t's points
        assert np.array_equal(L3[t] != 0, L3[0] != 0)
        np.testing.assert_allclose(L3[t].sum(1), 0.0, atol=1e-12)
    A, _ = strided_topology(pts, 30.0, 3, cols=21)
    assert np.array_equal(A, L3[:, :, :21])
    _, n = strided_topology(pts, 30.0, 3, frames=np.array([0, 1, 5, 6, 7, 20]))  # runs end at gaps
    assert n == 3
    moved = np.repeat(pts[:1], 5, axis=0)
    moved[2:, 25, 0] += 0.04
    Ld, nd, edges = strided_topology(moved, 30.0, 8, disp_tol=0.02, return_edges=True)
    assert nd == 2 and len(edges) == 2 and [e[0] for e in edges] == [0, 2]
    np.testing.assert_allclose(Ld[2], laplacian_topology(moved[2], 30.0), atol=1e-15)


def test_keyframes_follow_spans_strides_and_curvature():
    from emr.tasks.hoi.hand_stage import FAR, HELD, NEAR, keyframes

    T = 30
    cls = np.r_[np.full(10, FAR), np.full(20, HELD)]
    cls[8:10] = NEAR
    line = np.linspace(0, 1, T)[:, None, None] * np.ones((1, 4, 3))
    keys = keyframes(cls, np.zeros(T, int), line, line, 6, 3, 1e-3)
    assert keys[0] == 0 and keys[-1] == T - 1
    assert {7, 8, 9, 10} <= set(keys)  # both sides of each change of class
    assert np.diff(keys).max() <= 6 and np.all(np.diff(keys[keys >= 10]) <= 6)
    bent = line.copy()
    bent[12:28, :, 0] += 0.02 * np.sin(np.linspace(0, np.pi, 16))[:, None]
    assert len(keyframes(cls, np.zeros(T, int), bent, bent, 6, 3, 1e-3)) > len(keys)
    assert np.array_equal(keyframes(cls, np.zeros(T, int), bent, bent, 1, 1, 1e-3), np.arange(T))


def test_interpolate_keeps_a_rigid_hold_in_the_part_frame():
    from emr.tasks.hoi.hand_stage import interpolate, world_q

    T, rng = 13, np.random.default_rng(2)
    X = np.tile(np.eye(4), (T, 1, 1))
    X[:, :3, :3] = Rotation.from_rotvec(np.linspace(0, 1.2, T)[:, None] * np.array([0.0, 0.6, 0.8])).as_matrix()
    X[:, :3, 3] = np.linspace(0, 0.3, T)[:, None] * np.array([1.0, 0.2, -0.1])
    Y = np.eye(4)
    Y[:3, :3], Y[:3, 3] = _rot(0.3, -0.2, 0.5), (0.05, 0.02, -0.01)
    root = X @ Y  # the hand rigid in the part frame
    R_in = Rotation.from_rotvec(rng.normal(size=(T, 3)) * 0.2).as_matrix() @ root[:, :3, :3]
    o_in = root[:, :3, 3] + rng.normal(size=(T, 3)) * 0.01
    q = np.zeros((T, 8))
    q[:, :3] = np.einsum("tji,tj->ti", R_in, root[:, :3, 3] - o_in)
    q[:, 3:6] = Rotation.from_matrix(np.einsum("tji,tjk->tik", R_in, root[:, :3, :3])).as_euler("XYZ")
    q[:, 6:] = np.linspace(0, 1, T)[:, None] * [1.0, -2.0]
    keys = np.array([0, 6, 12])
    held = np.ones(T, bool)
    out = interpolate(np.where(np.isin(np.arange(T), keys)[:, None], q, 0.0), keys, held, R_in, o_in, X)
    np.testing.assert_allclose(world_q(out, R_in, o_in), world_q(q, R_in, o_in), atol=1e-9)
    free = interpolate(np.where(np.isin(np.arange(T), keys)[:, None], q, 0.0), keys, ~held, R_in, o_in, X)
    np.testing.assert_allclose(free[3], 0.5 * (q[0] + q[6]), atol=1e-12)  # off contact: linear in q


def test_wrist_rows_describe_the_urdf_box():
    from emr.robots.hoi_robot import HOIRobotConfig
    from emr.tasks.hoi.hand_stage import wrist_row_planes

    assert not wrist_row_planes(HOIRobotConfig.load(G1).wrist_limits("right"))[2].any()  # G1: no row can bind
    lim = HOIRobotConfig.load(H2).wrist_limits("left")
    n, b, on = wrist_row_planes(lim)
    assert on.all()
    rng = np.random.default_rng(3)
    p, y = rng.uniform(-1.5, 1.5, 4000), rng.uniform(-1.9, 1.9, 4000)
    a = np.stack([np.cos(y) * np.cos(p), -np.sin(y) * np.cos(p), np.sin(p)], 1)
    inside = (p >= lim[1, 0]) & (p <= lim[1, 1]) & (y >= lim[2, 0]) & (y <= lim[2, 1])
    assert np.array_equal(np.all(a @ n.T <= b + 1e-12, axis=1), inside)


def test_wrist_angles_read_the_wrist_chain():
    from emr.robots.hoi_robot import HOIRobotConfig
    from emr.tasks.hoi.hand_stage import wrist_angles

    Q = HOIRobotConfig.load(H2).mount_transform("right")[:3, :3]
    rng = np.random.default_rng(4)
    R_elbow = Rotation.random(50, random_state=5).as_matrix()
    r = rng.uniform(-2, 2, 50)
    p = rng.uniform(-1.4, 1.4, 50)
    y = rng.uniform(-2.5, 2.5, 50)
    R_wrist = R_elbow @ np.stack([_rot(*v) for v in zip(r, p, y, strict=True)])  # x, y, z joints = XYZ Euler
    pitch, yaw = wrist_angles(R_wrist @ Q, R_elbow[:, :, 0], Q)
    np.testing.assert_allclose(pitch, p, atol=1e-9)
    np.testing.assert_allclose(yaw, y, atol=1e-9)


# ---------------------------------------------------------------------- the stage on a clip
def _stage(robot: str, **kw):
    from emr.tasks.hoi.hand_stage import HandStage

    return HandStage(robot, {"object_parts": GRAB_PARTS, **kw})


@pytest.fixture(scope="module")
def clip():
    from emr.datasets.hoi_clips import load_hoi_clip

    return load_hoi_clip(CUP, max_frames=40)


@pytest.fixture(scope="module")
def h2():
    return _stage(H2)


@pytest.fixture(scope="module")
def h2_plan(h2, clip):
    from emr.tasks.hoi.scene import SceneMap

    return h2.solve(clip, SceneMap())


@NEEDS_DATA
@pytest.mark.parametrize("robot", [G1, H2])
def test_hand_plan_shapes(robot, clip, h2, h2_plan):
    from emr.tasks.hoi.scene import SceneMap

    stage = h2 if robot == H2 else _stage(G1)
    plan = h2_plan if robot == H2 else stage.solve(clip, SceneMap())
    T, F = clip.num_frames, len(stage.joint_names)
    S = max(stage.sphere_counts().values())
    assert plan.side_names == ("right", "left")
    assert plan.fingers.shape == (T, 2, F) and np.isfinite(plan.fingers).all()
    assert plan.palm_in_part.shape == plan.palm_free.shape == (T, 2, 4, 4)
    assert plan.part.shape == (T, 2) and plan.part.dtype.kind == "i"
    assert plan.blend.shape == plan.contact.shape == (T, 2)
    assert np.all((plan.contact >= 0) & (plan.contact <= plan.blend) & (plan.blend <= 1))
    assert plan.hand_spheres.shape == (T, 2, S, 4) and np.all(plan.hand_spheres[..., 3] > 0)
    R = plan.palm_in_part[..., :3, :3]
    np.testing.assert_allclose(np.einsum("tkji,tkjl->tkil", R, R), np.broadcast_to(np.eye(3), R.shape), atol=1e-9)
    assert plan.solve_s > 0 and plan.diagnostics["left_idle"]  # cup_drink_1: the left hand never comes near


@NEEDS_DATA
def test_idle_hand_keeps_the_prior_palm(clip, h2):
    """cup_drink_1's left hand never comes near the cup: the keypoints preset keeps the free-hand prior's palm and
    solves the fingers on it, kept as their thumb-to-fingertip distances are nearer the human's (SHARPA Wave);
    ``idle_bypass`` True keeps the prior whole (hand_first_fast's default)."""
    from emr.tasks.hoi.scene import SceneMap

    prior, _ = h2._free_hand(clip, "left")
    d = h2.solve(clip, SceneMap()).diagnostics
    assert d["left_idle"] and not d["left_idle_bypass"] and d["left_solved_frames"] > 0
    assert d["left_idle_fingers"] == "solved" and d["left_idle_pinch_mm_solved"] < d["left_idle_pinch_mm_prior"]
    np.testing.assert_array_equal(h2.last_q["left"][:, :6], prior[:, :6])
    assert np.abs(h2.last_q["left"][:, 6:] - prior[:, 6:]).max() > 1e-3
    h2.cfg = {**h2.cfg, "idle_bypass": True}
    try:
        d = h2.solve(clip, SceneMap()).diagnostics
    finally:
        h2.cfg = {k: v for k, v in h2.cfg.items() if k != "idle_bypass"}
    assert d["left_idle_bypass"] and d["left_solved_frames"] == 0
    np.testing.assert_array_equal(h2.last_q["left"], prior)


@NEEDS_DATA
def test_hand_spheres_follow_the_robot_links():
    """The spheres' link frames are the HOI robot's own (frax FK of the whole robot), both sides."""
    from emr.robots.humanoid import load_humanoid

    stage = _stage(H2)
    m = load_humanoid(H2, spheres="none")
    names = list(m.robot.joint_names)
    q = np.array(m.robot.default_configuration, dtype=np.float64)
    nb = len(q) - len(names)
    lo, hi = stage.retargeter.model.q_lower, stage.retargeter.model.q_upper
    fingers = lo + np.random.default_rng(6).uniform(0.2, 0.8, (2, len(lo))) * (hi - lo)
    for k, side in enumerate(("right", "left")):
        for j, n in enumerate(stage.joint_names):
            q[nb + names.index(stage.hoi_cfg.hand_name(n, side))] = fingers[k, j]
    tfs = np.asarray(m.robot.joint_to_world_transforms(q))
    data = stage._sphere_data()
    spheres = stage.hand_spheres(fingers[None])[0]
    for k, side in enumerate(("right", "left")):
        W = tfs[m.link_joint_index(stage.hoi_cfg.mount_parent(side))]
        d = data[side]
        n_palm = len(d["palm"])
        for i, name in enumerate(data["hand"].link_names):
            link = name if side == "right" else stage.hoi_cfg.left_name(name)
            rows = np.flatnonzero(d["link"] == i)
            if not len(rows):
                continue
            Tw = np.linalg.inv(W) @ tfs[m.link_joint_index(link)]  # the link in the wrist-yaw link
            want = d["local"][rows] @ Tw[:3, :3].T + Tw[:3, 3]
            np.testing.assert_allclose(spheres[k, n_palm + rows, :3], want, atol=1e-9)


@NEEDS_DATA
def test_wrist_rows_are_off_on_g1_and_change_nothing(clip):
    from emr.tasks.hoi.scene import SceneMap

    on, off = _stage(G1, wrist_rows=True), _stage(G1, wrist_rows=False)
    assert on.wrist == {"right": None, "left": None}  # no row of G1's wrist box can bind
    assert np.array_equal(on.solve(clip, SceneMap()).fingers, off.solve(clip, SceneMap()).fingers)
    kp = on.retargeter  # and rows that are off leave the solve bit for bit
    inp = on._inputs_of(clip, "right")
    frames = np.arange(12)
    data = kp.frame_data(
        inp["L"], inp["mesh"], inp["poses"], inp["parts"], inp["fps"], frames=frames, samples=inp["samples"]
    )
    rows = {
        "n": np.tile(np.eye(3)[[2, 2, 0, 1]], (12, 1, 1)),
        "b": np.zeros((12, 4)),
        "g": np.tile([1.0, 0, 0], (12, 1)),
        "on": np.zeros((12, 4)),
    }
    assert np.array_equal(kp.solve_frames(data)["q"], kp.solve_frames(data, wrist=rows)["q"])


@NEEDS_DATA
def test_wrist_rows_hold_the_box_on_h2(clip, h2, h2_plan):
    """A forearm set so that the free palm's wrist pitch is 1 rad (H2's box: +-0.576): the rows bring every
    frame back into the box."""
    from emr.tasks.hoi.hand_stage import wrist_angles
    from emr.tasks.hoi.scene import SceneMap, palm_from_floating

    off = _stage(H2, wrist_rows=False)
    off.solve(clip, SceneMap())
    Q = h2.hoi_cfg.mount_transform("right")[:3, :3]
    R_free = palm_from_floating(off.last_q["right"])[:, :3, :3]
    a = np.array([np.cos(0.3) * np.cos(1.0), -np.sin(0.3) * np.cos(1.0), np.sin(1.0)])
    forearm = np.einsum("tij,jk,k->ti", R_free, Q.T, a)
    for stage in (off, h2):
        stage.forearm = lambda clip, side, f=forearm: f
    off.solve(clip, SceneMap())
    h2.solve(clip, SceneMap())
    lim = h2.hoi_cfg.wrist_limits("right")
    p_off = wrist_angles(palm_from_floating(off.last_q["right"])[:, :3, :3], forearm, Q)[0]
    p_on, y_on = wrist_angles(palm_from_floating(h2.last_q["right"])[:, :3, :3], forearm, Q)
    assert p_off.min() > lim[1, 1] + 0.2
    assert p_on.max() <= lim[1, 1] + 0.02 and p_on.min() >= lim[1, 0] - 0.02
    assert np.all((y_on >= lim[2, 0] - 0.02) & (y_on <= lim[2, 1] + 0.02))
    del h2.forearm  # the module's other tests use the human forearm again
    assert h2_plan.diagnostics["wrist_rows"] == {"right": True, "left": True}


@NEEDS_DATA
def test_refit_holds_the_palm_and_reduces_penetration_on_h2(clip, h2, h2_plan):
    """The body misses the plan's palm by 5 mm toward the object on contact frames: the refit keeps the
    achieved palm exactly and moves the fingers out of the object."""
    plan = h2_plan
    parts = clip.part_poses()
    T = clip.num_frames
    idx = np.arange(T)
    target = parts[idx, plan.part[:, 0]] @ plan.palm_in_part[:, 0]
    centre = np.asarray(clip.parts[0].vertices).mean(0) @ parts[:, 0, :3, :3].transpose(0, 2, 1) + parts[:, 0, :3, 3]
    toward = centre - target[:, :3, 3]
    achieved = np.repeat(target[:, None], 2, 1)
    achieved[:, 0, :3, 3] += 5e-3 * toward / np.linalg.norm(toward, axis=1, keepdims=True)
    mask = np.zeros((T, 2), bool)
    mask[:, 0] = np.asarray(clip.contact_frames["right"], bool)
    assert mask.sum() >= 10
    fingers = h2.refit(clip, plan, achieved, mask)
    frames = np.flatnonzero(mask[:, 0])
    out = h2.last_refit["right"]
    assert np.abs(out["root_offset"]).max() <= 1e-6  # the root sits at the given palm: no offset
    np.testing.assert_allclose(out["palm"], achieved[frames, 0], atol=1e-12)  # rigid object: X_h X_r^-1 = I
    assert np.array_equal(fingers[~mask], plan.fingers[~mask])
    before = h2.hand_depths(clip, "right", frames, out["palm"], plan.fingers[frames, 0])
    after = h2.hand_depths(clip, "right", frames, out["palm"], fingers[frames, 0])
    assert before.max() > 2e-3
    assert after.max() < before.max() and np.maximum(after, 0).mean() < 0.5 * np.maximum(before, 0).mean()


@NEEDS_DATA
def test_keyframes_stay_within_half_a_millimetre_of_the_full_solve():
    """cup_drink_1, the strided topology and keyframes on (the defaults) against every frame solved with a
    Delaunay each: the deepest hand-object penetration of the output differs by at most 0.5 mm."""
    from emr.datasets.hoi_clips import load_hoi_clip
    from emr.tasks.hoi.scene import SceneMap

    cup = load_hoi_clip(CUP)
    deepest = {}
    for name, kw in (("fast", {}), ("full", FULL)):
        stage = _stage(G1, **kw)
        plan = stage.solve(cup, SceneMap())
        q = stage.last_q["right"]
        Rw = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
        palms = np.tile(np.eye(4), (len(q), 1, 1))
        palms[:, :3, :3], palms[:, :3, 3] = Rw, q[:, :3]
        d = stage.hand_depths(cup, "right", np.arange(len(q)), palms, q[:, 6:])
        deepest[name] = float(np.max(d))
        if name == "fast":
            assert plan.diagnostics["right_solved_frames"] < 0.6 * len(q)
    assert abs(deepest["fast"] - deepest["full"]) <= 0.5e-3, deepest


@NEEDS_DATA
def test_offline_dexterous_retarget_is_bit_identical(clip):
    from dataclasses import replace

    from emr.tasks.dexterous.config import InteractionMeshSettings
    from emr.tasks.dexterous.interaction_mesh import InteractionMeshRetargeter

    stage = _stage(G1)
    inp = stage._inputs_of(clip, "right")
    base = InteractionMeshRetargeter(stage.solver.hand, InteractionMeshSettings())
    tuned_st = replace(
        InteractionMeshSettings(),
        topology_stride=8,
        topology_span=12,
        topology_disp_tol=0.02,
        wrist_band=0.1,
        wrist_margin=0.01,
    )
    tuned = InteractionMeshRetargeter(stage.solver.hand, tuned_st)
    res_base = base.retarget(inp["L"], inp["mesh"], inp["poses"], inp["parts"], inp["fps"])
    res_tuned = tuned.retarget(inp["L"], inp["mesh"], inp["poses"], inp["parts"], inp["fps"])
    assert np.array_equal(res_base.q, res_tuned.q)


@NEEDS_ARCTIC
def test_scissors_fast_path_stays_under_five_millimetres():
    from emr.datasets.hoi_clips import load_hoi_clip
    from emr.tasks.hoi.hand_stage import HandStage
    from emr.tasks.hoi.scene import SceneMap, palm_from_floating

    scissors = load_hoi_clip(SCISSORS)
    stage = HandStage(G1, {"object_parts_arctic": ARCTIC_PARTS})
    stage.solve(scissors, SceneMap())
    for side in ("right", "left"):
        q = stage.last_q[side]
        d = stage.hand_depths(scissors, side, np.arange(len(q)), palm_from_floating(q), q[:, 6:])
        assert float(np.max(d)) <= 5.0e-3, (side, float(np.max(d)))
