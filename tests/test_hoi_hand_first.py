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
    return SimpleNamespace(
        num_frames=T,
        object_poses=P,
        parts=[part],
        part_poses=lambda: P[:, None],
        table_vertices=table,
        table_poses=pose_matrix(np.tile([0.4, 0.1, 0.90], (T, 1)), np.tile(np.eye(3), (T, 1, 1))),
    )


def test_place_object_maps_the_lowest_point():
    from extreme_motion_retargeting.tasks.hoi.object_stage import lowest_points, moved, place_object
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap

    clip = _box_clip()
    scene = SceneMap(0.8, (0.0, 0.0, -0.05))
    delta = place_object(clip, scene)
    O = moved(clip.object_poses, delta)
    robot = SimpleNamespace(
        num_frames=clip.num_frames,
        object_poses=O,
        parts=[SimpleNamespace(name="object", vertices=clip.parts[0].vertices, poses=O)],
    )
    # a box sunk 4 mm into the table is lifted onto it (0.5 mm above), the others are not moved by it
    sunk = _box_clip()
    sunk.object_poses[:20, 2, 3] -= 0.004
    d2 = place_object(sunk, scene)
    low2 = lowest_points(
        SimpleNamespace(
            num_frames=sunk.num_frames,
            parts=[SimpleNamespace(vertices=sunk.parts[0].vertices, poses=moved(sunk.object_poses, d2))],
        )
    )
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
    acc = np.diff(res.q[:, 7:][:, body], 2, axis=0) * clip.fps**2
    assert np.sqrt(np.mean(acc**2)) < 2.5
    assert res.meta["scene_map"]["scale"] == pytest.approx(m.robot_leg / human_leg(clip.body))
    # the feet start at the human's stance (s x human ankles): the first frame's convergence runs without
    # the contact lock (init_contact_lock False), which held them at the default stance (6-16 cm off)
    import jax

    s = res.meta["scene_map"]["scale"]
    feet = [m.body.model.link_joint_index(f"{sd}_ankle_roll_link") for sd in ("left", "right")]
    nq = m.body.robot.nq
    ankle = np.asarray(
        jax.vmap(lambda x: m.body.robot.joint_to_world_transforms(x)[np.asarray(feet), :3, 3])(res.q[:5, :nq])
    )
    human = s * np.stack([clip.body.positions[:5, clip.body.index(f"{sd}_ankle")] for sd in ("left", "right")], 1)
    assert np.linalg.norm(ankle[..., :2] - human[..., :2], axis=-1).max() < 0.03
    # the fingers are the floating solution's (inside the joint limits)
    for k, n in enumerate(m._hand.joint_names):
        i = names.index(m.hoi_cfg.hand_name(n, "right"))
        np.testing.assert_allclose(res.q[:, 7 + i], np.clip(floating["right"][:, 6 + k], lo[i], hi[i]), atol=1e-9)


def test_cached_sphere_table_matches_direct_build(tmp_path, monkeypatch):
    from extreme_motion_retargeting import array_cache
    from extreme_motion_retargeting.tasks.hoi import body_solver
    from extreme_motion_retargeting.tasks.hoi.config import load_body_config
    from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

    s = body_solver.BodySolver("unitree_g1_sharpa_wave", {})
    hoi_loco = LocomotionRetargeter(
        "unitree_g1_sharpa_wave", config=load_body_config(s.cfg["body_config"]), self_collision=True
    )
    direct = body_solver.build_sphere_table(
        s.model,
        hoi_loco,
        s.hoi_cfg,
        s.loco.config,
        s._hand_size(),
        32,
        float(s.cfg["sc_hand_hand_margin_m"]),
        float(s.cfg["object_margin_m"]),
        head=s.head,
        torso_joint=s.torso_joint,
        hand_body_buffer=float(s.cfg["hand_body_buffer_m"]),
    )
    monkeypatch.setattr(array_cache, "array_cache_dir", lambda: tmp_path / "derived")
    body_solver._SPHERE_TABLE_MEMO.clear()
    for _ in range(2):
        body_solver._SPHERE_TABLE_MEMO.clear()
        cached = body_solver.cached_sphere_table(
            "unitree_g1_sharpa_wave",
            s.cfg["body_config"],
            s.model,
            s.hoi_cfg,
            s.loco.config,
            s._hand_size(),
            32,
            float(s.cfg["sc_hand_hand_margin_m"]),
            float(s.cfg["object_margin_m"]),
            head=s.head,
            torso_joint=s.torso_joint,
            hand_body_buffer=float(s.cfg["hand_body_buffer_m"]),
        )
        np.testing.assert_array_equal(cached.body_frame, direct.body_frame)
        np.testing.assert_allclose(cached.body_local, direct.body_local, rtol=0, atol=0)
        np.testing.assert_allclose(cached.extra, direct.extra, rtol=0, atol=0)
        np.testing.assert_array_equal(cached.ca, direct.ca)
        np.testing.assert_array_equal(cached.cb, direct.cb)
