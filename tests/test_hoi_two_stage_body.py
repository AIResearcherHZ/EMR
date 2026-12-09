"""Two-stage HOI body solve (``tasks/hoi/body_solver.py``) and held object (``tasks/hoi/object_model.py``): the
sphere cover, the sweep's causality, the refine's descent, gated object rows, the object outside the head, the held
object on the palm and the H2 forearm term. The hand plan is built from the dexterous initializer's floating hands
(no hand solve is compiled; ``hand_stage.py`` is not imported)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from extreme_motion_retargeting.paths import DATA_DIR

GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1"
grab = pytest.mark.skipif(not (GRAB / "mug_pass_1.npz").is_file(), reason="GRAB s1 is not available")

G1 = "unitree_g1_sharpa_wave"
H2 = "unitree_h2_sharpa_wave"
MUG = "grab:s1/mug_pass_1@132-794"
CUP = "grab:s1/cup_drink_1@132-1018"


def test_reduce_spheres_cover_the_spheres():
    from extreme_motion_retargeting.tasks.hoi.body_solver import reduce_spheres

    rng = np.random.default_rng(0)
    T = 5
    S = 60
    k = 12
    c = rng.normal(size=(S, 3)) * 0.05 + 0.01 * rng.normal(size=(T, S, 3))
    sph = np.concatenate([c, rng.uniform(0.004, 0.012, (T, S, 1))], -1)
    out = reduce_spheres(sph, k)
    assert out.shape == (T, k, 4)
    gap = np.linalg.norm(sph[:, :, None, :3] - out[:, None, :, :3], axis=-1) + sph[:, :, None, 3] - out[:, None, :, 3]
    assert (gap.min(axis=2) <= 1e-12).all()  # every sphere inside one of the k
    assert np.array_equal(reduce_spheres(sph[:, :k], k), sph[:, :k])


def _plan(robot: str, clip, scene):
    """A ``HandPlan``-shaped plan from the dexterous initializer's floating hands, assembled as the ``two_stage``
    stand-in hand stage does (``hand_spheres`` left empty: the body solver takes the HOI model's)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
    from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver
    from extreme_motion_retargeting.tasks.hoi.object_stage import (
        contact_blend,
        distance_blend,
        hand_object_distance,
        smooth_off_contact,
        smooth_poses,
    )
    from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose, palm_from_floating
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    hoi = HOIRobotConfig.load(robot)
    init = DexterousSetup(FloatingHandSolver(hoi.hand, release=False, robot=robot).hand, SolverConfig()).initializer
    T = clip.num_frames
    idx = np.arange(T)
    parts = clip.part_poses()
    fingers = []
    pip = []
    free = []
    blend = []
    contact = []
    for side in SIDES:
        q = np.asarray(init.initialize(clip.dexterous[side].hand), dtype=np.float64)
        P = palm_from_floating(q)
        P = mirror_pose(P, hoi.hand_mirror) if side == "left" else P
        P = smooth_off_contact(P, clip.contact_frames[side], 10, 3.0, 6.0)
        a = contact_blend(clip.contact_frames[side], 10)
        fingers.append(q[:, 6:])
        contact.append(a)
        blend.append(np.maximum(a, distance_blend(hand_object_distance(clip, side, a < 1.0, 0.25), 0.05, 0.25)))
        pip.append(np.linalg.inv(parts[idx, 0]) @ P)
        free.append(scene.poses(smooth_poses(P, 6.0)))
    return SimpleNamespace(
        side_names=SIDES,
        fingers=np.stack(fingers, 1),
        palm_in_part=np.stack(pip, 1),
        part=np.zeros((T, 2), dtype=np.int64),
        palm_free=np.stack(free, 1),
        blend=np.stack(blend, 1),
        contact=np.stack(contact, 1),
        hand_spheres=np.zeros((T, 2, 0, 4)),
        solve_s=0.0,
        diagnostics={},
    )


def _case(robot: str, clip_id: str):
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip

    clip = load_hoi_clip(clip_id)
    scene, params = _scene(robot, clip)
    return clip, scene, params, _plan(robot, clip, scene)


def _scene(robot: str, clip):
    """``hand_first``'s scene map and clip parameters (robot leg / human leg, floor drop from the rest ankle height)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
    from extreme_motion_retargeting.robots.humanoid import load_humanoid
    from extreme_motion_retargeting.tasks.hoi.config import load_body_config, robot_settings
    from extreme_motion_retargeting.tasks.hoi.object_stage import human_leg
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
    from extreme_motion_retargeting.tasks.locomotion.engine import ClipParams, chain_length

    lcfg = load_body_config(robot_settings(robot)["body_config"])
    body = load_humanoid(HOIRobotConfig.load(robot).body, spheres="none")
    tfs0 = body.zero_pose_transforms()
    leg = float(
        np.mean([chain_length([body.link_position(p, tfs0) for p in chain]) for chain in lcfg.scaling.leg.robot])
    )
    b = clip.body
    s = leg / human_leg(b)
    ankle = float(np.mean([b.rest_height(a) for a in lcfg.floor.human_ankles]))
    dz = s * (ankle + b.floor_z) - float(body.config.ankle_height)
    return SceneMap(s, (0.0, 0.0, -dz)), ClipParams(s, s, dz, None, None, ankle)


@pytest.fixture(scope="module")
def g1():
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver

    return BodySolver(G1, {})


@pytest.fixture(scope="module")
def mug(g1):
    clip, scene, params, plan = _case(G1, MUG)
    return clip, scene, params, plan, g1.solve(clip, scene, params, plan)


@grab
def test_sweep_is_causal(g1, mug):
    """Frame t of the sweep depends on frames <= t only: moving the palm targets from frame k on leaves every
    earlier frame bit-identical and changes the later ones."""
    from extreme_motion_retargeting.tasks.hoi.body_solver import palm_targets

    clip, scene, params, plan, _ = mug
    obj = g1.object_model(clip, plan, scene, params)
    fr = g1.frames(clip, scene, params, plan, obj, palm_targets(plan, obj.placed))
    q0, _ = g1.sweep(fr, clip.fps)
    k = clip.num_frames // 2
    moved = dict(fr)
    moved["palm_pos"] = fr["palm_pos"].copy()
    moved["palm_pos"][k:] += 0.05
    q1, _ = g1.sweep(moved, clip.fps)
    assert np.array_equal(q0[:k], q1[:k])
    assert np.abs(q0[k:] - q1[k:]).max() > 1e-3


@grab
def test_refine_cost_decreases(mug):
    costs = mug[4].diagnostics["refine_costs"]
    assert len(costs) == 3 and all(b < a for a, b in zip(costs, costs[1:], strict=False))


@grab
def test_held_object_follows_the_palm(g1, mug):
    """On one-hand held spans the object rides on the achieved palm: the palm in the object frame is the plan's
    ``palm_in_part`` (the evaluator's palm-vs-floating error is 0 there by construction)."""
    clip, scene, params, plan, res = mug
    obj = g1.object_model(clip, plan, scene, params)
    held = obj.hold >= 1.0
    one = held & (obj.share.min(axis=1) == 0.0)
    assert one.sum() > 10
    idx = np.flatnonzero(one)
    c = obj.carrier[idx]
    rel = np.linalg.inv(res.object_poses[idx, 0]) @ res.achieved_palm[idx, c]
    np.testing.assert_allclose(rel, plan.palm_in_part[idx, c], atol=1e-9)


@grab
def test_object_gate_is_exact_without_head_phases(mug):
    """Gated (``lax.cond``) and always-evaluated object rows give the same trajectory, bit for bit, on a clip
    without head or table phases."""
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver

    clip, scene, params, plan, res = mug
    ungated = BodySolver(G1, {"object_gate": False})
    obj = ungated.object_model(clip, plan, scene, params)
    assert not (obj.head > 0).any()
    from extreme_motion_retargeting.tasks.hoi.body_solver import palm_targets

    fr = ungated.frames(clip, scene, params, plan, obj, palm_targets(plan, obj.placed))
    if fr["obj_gate"].any():  # table phases: the rows act there, so only frames before the first gate compare
        k = int(np.argmax(fr["obj_gate"] > 0))
    else:
        k = clip.num_frames
    gated_q, _ = _gated(clip, scene, params, plan)
    q, _ = ungated.sweep(fr, clip.fps)
    assert k > 10 and np.array_equal(q[:k], gated_q[:k])


def _gated(clip, scene, params, plan):
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver, palm_targets

    s = BodySolver(G1, {"object_gate": True})
    obj = s.object_model(clip, plan, scene, params)
    return s.sweep(s.frames(clip, scene, params, plan, obj, palm_targets(plan, obj.placed)), clip.fps)


@grab
def test_object_stays_out_of_the_head(g1):
    """cup_drink_1 (the cup at the mouth): the held cup's spheres stay outside the head slabs to 1 mm."""
    clip, scene, params, plan = _case(G1, CUP)
    res = g1.solve(clip, scene, params, plan)
    obj = g1.object_model(clip, plan, scene, params)
    on = (obj.head > 0) & (obj.hold >= 0.5)
    assert on.sum() > 10
    q = g1.full_q(res.q_body)
    torso = _torso(g1, q)
    sp = obj.spheres
    P = res.object_poses[:, obj.held_part]
    c = np.einsum("tij,nj->tni", P[:, :3, :3], sp[:, :3]) + P[:, None, :3, 3]
    loc = np.einsum("tji,tnj->tni", torso[:, :3, :3], c - torso[:, None, :3, 3])
    planes = g1.head["planes"]
    sd = (np.einsum("smk,tnk->tnsm", planes[:, :, :3], loc) + planes[None, None, :, :, 3]).max(-1).min(-1) - sp[
        None, :, 3
    ]
    assert sd[on].min() > -1e-3


def _torso(solver, q):
    from extreme_motion_retargeting.solvers.block_programs import RowProgram

    robot, j = solver.robot, solver.torso_joint
    return np.asarray(RowProgram(lambda x: robot.joint_to_world_transforms(x)[j], (np.zeros(robot.nq),))(q))


@grab
def test_resting_object_stays_still_and_body_is_feasible(g1, mug):
    clip, _, _, _, res = mug
    v = np.linalg.norm(np.diff(clip.object_poses[:, :3, 3], axis=0), axis=1) * float(clip.fps)
    rest = v < float(g1.cfg["rest_speed_mps"])
    assert rest.sum() > 5
    moved = np.linalg.norm(np.diff(res.object_poses[:, 0, :3, 3], axis=0)[rest], axis=1)
    assert moved.max() < 1e-9
    assert (res.q_body[:, 7:] >= g1.loco.q_min - 1e-12).all()
    assert (res.q_body[:, 7:] <= g1.loco.q_max + 1e-12).all()


def test_head_spheres_excluded_from_object_body_pairs(g1):
    from extreme_motion_retargeting.tasks.hoi.body_solver import SC_FAR

    tb = g1.table
    P = g1.head["planes"]
    on_t = np.flatnonzero(tb.body_frame == g1.torso_joint)
    sd = (np.einsum("smk,nk->nsm", P[:, :, :3], tb.body_local[on_t]) + P[None, :, :, 3]).max(-1).min(-1)
    head_body = set(on_t[sd < 0.02].tolist())
    assert head_body
    obj0 = len(tb.body_groups) + 2 * tb.hand_groups
    for k, (ga, gb) in enumerate(zip(tb.ca, tb.cb, strict=True)):
        if ga >= obj0 and gb < len(tb.body_groups):
            for col, b_idx in enumerate(tb.groups[gb]):
                if int(b_idx) in head_body:
                    assert (tb.extra[k, :, col] <= -SC_FAR).all()


@grab
def test_min_gap_matches_hard_rows(g1):
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.body_solver import palm_targets

    clip, scene, params, plan = _case(G1, CUP)
    obj = g1.object_model(clip, plan, scene, params)
    fr = g1.frames(clip, scene, params, plan, obj, palm_targets(plan, obj.placed))
    q, _ = g1.sweep(fr, clip.fps)
    hr = g1.hard_rows(q, fr)
    progs, _ = g1._lin_program(len(q))
    gaps = [np.asarray(x) for x in progs["gaps"](jnp.asarray(q), g1._row_data(fr))]
    np.testing.assert_allclose(gaps[1], hr["sc"][0].min(axis=1), atol=1e-12)
    np.testing.assert_allclose(gaps[2], hr["obj"][0].min(axis=1), atol=1e-12)


@grab
def test_h2_forearm_term_reduces_outside_box():
    """H2 (wrist pitch +-33 deg): the forearm rows toward the human forearm, turned into the palm target's wrist box,
    lower the share of hand-frames whose palm target the wrist cannot reach."""
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver, settings

    assert float(settings("unitree_h2_dex5")["forearm_weight"]) > 0
    clip, scene, params, plan = _case(H2, MUG)
    on = BodySolver(H2, {})
    assert float(on.cfg["forearm_weight"]) > 0
    off = BodySolver(H2, {"forearm_weight": 0.0, "refine_w_forearm_deg": 0.0})
    share = {}
    for name, s in (("on", on), ("off", off)):
        r = s.solve(clip, scene, params, plan)
        share[name] = s.wrist_box(s.full_q(r.q_body), r.palm_target, plan.blend)["outside_box_pct"]
    assert share["on"] < share["off"] and share["on"] <= 5.0
