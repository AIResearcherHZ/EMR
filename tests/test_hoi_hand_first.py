"""The HOI method hand_first, the hand-first cascade (``tasks/hoi/pipeline.py``): registry, object placement,
target blending; with GRAB available, the whole method on one clip (floating palms from the
dexterous initializer, so no hand solve is compiled)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import DATA_DIR

GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "mug_pass_1.npz"


def test_registered_and_settings_checked():
    import importlib.util

    from extreme_motion_retargeting.paths import REPO_ROOT
    from extreme_motion_retargeting.tasks import hoi
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS, HOIConfig
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    assert hoi.get_method("hand_first") is HOIPipeline
    assert HOIConfig().to_dict() == DEFAULTS
    assert HOIPipeline(config=HOIConfig(smooth=False)).config["smooth"] is False
    with pytest.raises(KeyError, match="unknown settings"):
        HOIPipeline(config={"no_such_setting": 1})

    spec = importlib.util.spec_from_file_location("hoi_cli", REPO_ROOT / "scripts" / "retarget" / "hoi.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    parsed = cli.method_config(cli.parse_args(["--set", "smooth=False", "head_relation=True", "sigma_rot=None"]))
    assert parsed["smooth"] is False and parsed["head_relation"] is True and parsed["sigma_rot"] is None


def _box_clip(T=40):
    """A 10 x 6 x 4 cm box resting on a table top at z = 0.9 for 20 frames, then lifted and turned."""
    from extreme_motion_retargeting.tasks.hoi.scene import pose_matrix

    v = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.03, 0.03) for z in (-0.02, 0.02)])
    t = np.zeros((T, 3))
    t[:, :2] = [0.4, 0.1]
    t[:, 2] = 0.92
    lift = np.clip(np.arange(T) - 20, 0, None)
    t[:, 2] += 0.01 * lift
    R = Rotation.from_rotvec(np.outer(0.02 * lift, [1.0, 0.0, 0.0])).as_matrix()
    P = pose_matrix(t, R)
    part = SimpleNamespace(name="object", vertices=v, poses=P)
    table = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.3, 0.3) for z in (-0.005, 0.0)])
    return SimpleNamespace(num_frames=T, object_poses=P, parts=[part], part_poses=lambda: P[:, None],
                           table_vertices=table, table_poses=pose_matrix(np.tile([0.4, 0.1, 0.90], (T, 1)),
                                                                         np.tile(np.eye(3), (T, 1, 1))))


def test_place_object_maps_the_lowest_point():
    from extreme_motion_retargeting.tasks.hoi.object_stage import lowest_points, moved, place_object
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap

    clip = _box_clip()
    scene = SceneMap(0.8, (0.0, 0.0, -0.05))
    delta = place_object(clip, scene)
    O = moved(clip.object_poses, delta)
    robot = SimpleNamespace(num_frames=clip.num_frames, object_poses=O,
                            parts=[SimpleNamespace(name="object", vertices=clip.parts[0].vertices, poses=O)])
    # a box sunk 4 mm into the table is lifted onto it (0.5 mm above), the others are not moved by it
    sunk = _box_clip()
    sunk.object_poses[:20, 2, 3] -= 0.004
    d2 = place_object(sunk, scene)
    low2 = lowest_points(SimpleNamespace(num_frames=sunk.num_frames, parts=[SimpleNamespace(
        vertices=sunk.parts[0].vertices, poses=moved(sunk.object_poses, d2))]))
    np.testing.assert_allclose(low2[:20], 0.8 * 0.90 - 0.05 + 5e-4, atol=1e-9)
    np.testing.assert_allclose(d2[20:], delta[20:], atol=1e-12)
    # the lowest point and the horizontal centre follow the scene map, the orientation is kept
    np.testing.assert_allclose(lowest_points(robot), 0.8 * lowest_points(clip) - 0.05, atol=1e-12)
    np.testing.assert_allclose(O[:, :2, 3], 0.8 * clip.object_poses[:, :2, 3], atol=1e-12)
    np.testing.assert_allclose(O[:, :3, :3], clip.object_poses[:, :3, :3], atol=1e-12)
    # resting on the (scaled) table: on the table top, and still
    top = 0.8 * 0.90 - 0.05
    np.testing.assert_allclose(lowest_points(robot)[:20], top, atol=1e-12)
    assert np.abs(np.diff(O[:20, :3, 3], axis=0)).max() < 1e-12


def test_target_blends():
    from extreme_motion_retargeting.tasks.hoi.object_stage import contact_blend, distance_blend

    m = np.zeros(30, bool)
    m[10:15] = True
    a = contact_blend(m, 4)
    assert np.all(a[10:15] == 1.0) and a[0] == 0.0 and a[29] == 0.0
    assert np.all(np.diff(a[5:11]) >= 0) and np.all(np.diff(a[14:20]) <= 0)
    assert np.all(contact_blend(np.zeros(5, bool), 3) == 0.0)
    b = distance_blend(np.array([0.0, 0.05, 0.15, 0.25, 1.0]), 0.05, 0.25)
    np.testing.assert_allclose(b, [1.0, 1.0, 0.5, 0.0, 0.0], atol=1e-12)


def test_smooth_off_contact_keeps_contact_frames():
    from extreme_motion_retargeting.tasks.hoi.object_stage import smooth_off_contact

    rng = np.random.default_rng(0)
    T = 60
    P = np.tile(np.eye(4), (T, 1, 1))
    P[:, :3, 3] = np.linspace(0, 0.3, T)[:, None] + 0.004 * rng.standard_normal((T, 3))  # a jittery path
    P[:, :3, :3] = Rotation.from_rotvec(0.05 * rng.standard_normal((T, 3))).as_matrix()
    c = np.zeros(T, bool)
    c[20:35] = True
    out = smooth_off_contact(P, c, 4, 6.0, 6.0)
    np.testing.assert_allclose(out[20:35], P[20:35], atol=1e-12)  # contact frames keep the floating palm
    def acc(X):
        return np.linalg.norm(np.diff(X[:, :3, 3], 2, axis=0), axis=1)

    far = np.r_[1:14, 41:58]  # frames beyond the ramp
    assert acc(out)[far].mean() < 0.5 * acc(P)[far].mean()
    rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", out[:-1, :3, :3], out[1:, :3, :3])).magnitude()
    rel0 = Rotation.from_matrix(np.einsum("tji,tjk->tik", P[:-1, :3, :3], P[1:, :3, :3])).magnitude()
    assert rel[far].mean() < 0.5 * rel0[far].mean()
    assert smooth_off_contact(P, c, 4, 0.0, 0.0) is P


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_hand_first_on_grab_clip():
    """Whole method on mug_pass_1 with the dexterous initializer's palms as stage 2: the robot palm
    reaches its object-relative target on contact frames, joints stay in their limits, the smoothed
    body passes the smoothness gates, the object rests on the scaled table."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints
    from extreme_motion_retargeting.tasks.hoi.object_stage import human_leg
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    clip = load_hoi_clip("grab:s1/mug_pass_1@132-794")
    m = HOIPipeline()
    m._setup()
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup

    init = DexterousSetup(m._hand, SolverConfig()).initializer
    floating = {s: np.asarray(init.initialize(clip.dexterous[s].hand), dtype=np.float64) for s in SIDES}
    res = m.retarget(clip, floating=floating)
    T = clip.num_frames
    assert res.q.shape == (T, 80) and res.method == "hand_first" and res.timing["solve_s"] > 0
    d = res.diagnostics
    # 1.5 mm: an arm holding a lifted object follows the human's bones more (arm_dir_held_scale 3), its palm
    # gives way by a little and the object follows the achieved palm (feedback "shift"); 0.74 mm without it
    assert d["right_palm_err_mm_contact_p50"] < 1.5 and d["right_palm_err_deg_contact_p50"] < 1.0
    lo, hi = m.body.loco.q_min, m.body.loco.q_max
    assert np.all(res.q[:, 7:] >= lo - 1e-9) and np.all(res.q[:, 7:] <= hi + 1e-9)
    names = list(res.joint_names)
    fingers = set(hand_joints("unitree_g1_sharpa_wave", "right")) | set(hand_joints("unitree_g1_sharpa_wave", "left"))
    body = [i for i, n in enumerate(names) if n not in fingers]
    assert len(body) == 29
    acc = np.diff(res.q[:, 7:][:, body], 2, axis=0) * clip.fps ** 2
    assert np.sqrt(np.mean(acc ** 2)) < 2.5
    assert res.meta["scene_map"]["scale"] == pytest.approx(m.robot_leg / human_leg(clip.body))
    # the feet start at the human's stance (s x human ankles): the first frame's convergence runs without
    # the contact lock (init_contact_lock False), which held them at the default stance (6-16 cm off)
    import jax

    s = res.meta["scene_map"]["scale"]
    feet = [m.body.model.link_joint_index(f"{sd}_ankle_roll_link") for sd in ("left", "right")]
    ankle = np.asarray(jax.vmap(lambda x: m.body.robot.joint_to_world_transforms(x)[np.asarray(feet), :3, 3])(res.q[:5]))
    human = s * np.stack([clip.body.positions[:5, clip.body.index(f"{sd}_ankle")] for sd in ("left", "right")], 1)
    assert np.linalg.norm(ankle[..., :2] - human[..., :2], axis=-1).max() < 0.03
    # the fingers are the floating solution's (inside the joint limits)
    for k, n in enumerate(m._hand.joint_names):
        i = names.index(m.hoi_cfg.hand_name(n, "right"))
        np.testing.assert_allclose(res.q[:, 7 + i], np.clip(floating["right"][:, 6 + k], lo[i], hi[i]), atol=1e-9)


def test_slotted_self_collision_matches_dense():
    """The selected link pairs as run-time data (slots, size-grouped dense blocks) give the same closest
    sphere pair and distance per link pair, in the same order, as the padded dense blocks of those pairs
    (the narrow phase relies on the order), followed by neutral rows for the unused slots; selections with
    the same slot counts share one constraint (and so its programs)."""
    import copy

    import jax
    import jax.numpy as jnp

    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.body_stage import SC_BIG_SLOTS, SC_FAR, SC_SLOT_SIZES, SC_SMALL_SLOTS, BodyStage

    b = BodyStage("unitree_g1_sharpa_wave", dict(DEFAULTS))
    robot = b.robot
    rng = np.random.default_rng(3)
    pairs = len(b.sc.blocks["a"])
    for count in (9, 11, 13):  # 9, 11 and 13 pairs: slot counts with unused slots
        mask = np.zeros(pairs, bool)
        mask[rng.choice(pairs, count, replace=False)] = True
        slotted, key, tables = b._sc_slots(mask)
        slots = sum(n for _, _, n in key)
        # at most the smallest slot count of each group (pairs of small and of big links)
        assert all(n in SC_SLOT_SIZES for _, _, n in key) and count <= slots <= SC_SMALL_SLOTS[0] + SC_BIG_SLOTS[0]
        assert int(tables["valid"].sum()) == count and sorted(tables["inverse"]) == list(range(slots))
        rows = slots if b.sc_max_rows is None else min(slots, int(b.sc_max_rows))  # the nearest pairs' rows
        assert b._sc_slots(mask)[0] is slotted and slotted.num_rows == rows
        dense = copy.copy(b.sc)
        dense.blocks = {k: np.asarray(v)[mask] for k, v in b.sc.blocks.items()}
        tb = jax.tree.map(jnp.asarray, tables)
        q = np.asarray(robot.default_configuration, dtype=np.float64).copy()
        q[7:] += 0.3 * rng.standard_normal(robot.nq - 7)
        tfs = robot.joint_to_world_transforms(jnp.asarray(q))
        h1, i1, _ = dense.closest_per_link_pair(tfs)
        h2, i2, _ = slotted.closest_per_link_pair(tfs, tb)
        np.testing.assert_allclose(np.asarray(h2)[:count], np.asarray(h1), atol=1e-12)
        np.testing.assert_array_equal(np.asarray(i2)[:count], np.asarray(i1))
        assert np.all(np.isinf(np.asarray(h2)[count:]))
        G2, hr = (np.asarray(x) for x in slotted.rows(jnp.asarray(q), {"sc": tb}))
        assert G2.shape == (rows, robot.nv)
        assert not G2[count:].any() and np.all(hr[count:] == slotted.gain * SC_FAR)


def test_head_push_separates_convex_hulls():
    """The head barrier's push (separating axes of both hulls, closed form): a 10 cm cube head at the
    torso origin and a 4 cm box whose face crosses the head's +x face; the push along +x is the
    overlap plus the clearance, a box already clear is not moved, a box whose face (not a vertex)
    covers the head's edge is caught too."""
    from scipy.spatial import ConvexHull

    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import pose_matrix

    m = HOIPipeline.__new__(HOIPipeline)
    m.config = dict(DEFAULTS, head_clearance_m=0.005)
    cube = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)])
    m._head = {"planes": ConvexHull(cube).equations, "points": cube, "center": np.zeros(3)}
    v = 0.02 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    big = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.2, 0.2) for z in (-0.2, 0.2)])  # a plate
    T = 3
    x = np.array([0.06, 0.10, 0.06])  # box centre x: 1 cm into the head, 3 cm clear, plate 1 cm in
    clip = SimpleNamespace(parts=[SimpleNamespace(vertices=v)])
    Tt = np.tile(np.eye(4), (T, 1, 1))
    Hr = np.zeros((T, 3))
    P = pose_matrix(np.c_[x, np.zeros(T), np.zeros(T)], np.tile(np.eye(3), (T, 1, 1)))[:, None]
    push = m.head_push(clip, Tt, Hr, P, P[:, 0, :3, 3], np.ones(T, bool))
    np.testing.assert_allclose(push[:2], [0.015, 0.0], atol=1e-9)
    clip2 = SimpleNamespace(parts=[SimpleNamespace(vertices=big)])  # no plate vertex is inside the head
    push2 = m.head_push(clip2, Tt, Hr, P, P[:, 0, :3, 3], np.ones(T, bool))
    np.testing.assert_allclose(push2[2], 0.015, atol=1e-9)
