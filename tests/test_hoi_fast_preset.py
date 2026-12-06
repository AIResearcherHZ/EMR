"""Tests of the ``hand_first_fast`` HOI preset and of the pipeline and geometry speedups shared with ``hand_first``."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import DATA_DIR, REPO_ROOT

GRAB_CUP = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"


def test_hoi_config_defaults_and_fast_preset():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS, HOIConfig

    cfg = HOIConfig()
    assert cfg.to_dict() == DEFAULTS
    assert cfg.preset == "keypoints"
    assert cfg.topo_mode == "full"
    assert cfg.topo_stride == 4
    assert cfg.head_preplace is False
    assert cfg.pass2_warm is False
    assert cfg.track_gated is False
    assert cfg.smooth_active_rounds == 3
    assert cfg.steps_per_frame == 3
    assert cfg.smooth_iters == 4
    assert cfg.head_rounds == 2
    assert cfg.track_steps == 2

    fast = HOIConfig.fast(robot="unitree_g1_sharpa_wave")
    assert fast.preset == "keypoints_fast"
    assert fast.topo_mode == "decimated"
    assert fast.topo_stride == 4
    assert fast.head_preplace is True
    assert fast.head_rounds == 1
    assert fast.steps_per_frame == 2
    assert fast.sc_max_rows == 40
    assert fast.sc_hand_hand_margin_m == 0.0
    assert fast.sc_substep_reuse is True
    assert fast.floor_point_rows == 16
    assert fast.pass2_warm is True
    assert fast.qp_ruiz is False
    assert fast.head_hull_points == 64
    assert fast.head_robot_hull_points == 64
    assert fast.smooth_iters == 2
    assert fast.smooth_elbow_extra_iters == 1
    assert fast.smooth_elbow_hold_iters == 1
    assert fast.smooth_w_knee_deg == 2.5
    assert fast.smooth_active_rounds == 2
    assert fast.track_steps == 1
    assert fast.track_gated is True
    assert fast.hand == "sharpa_wave"
    assert fast.body_config == "smplx_to_unitree_g1"

    over = HOIConfig.fast({"smooth_iters": 3, "topo_stride": 2, "preset": "fast"})
    assert over.smooth_iters == 3 and over.topo_stride == 2 and over.preset == "fast"
    assert over.head_preplace is True and over.topo_mode == "decimated"

    with pytest.raises(KeyError, match="unknown settings"):
        HOIConfig.fast({"not_a_field": 1})
    with pytest.raises(ValueError, match="topo_mode"):
        HOIConfig.from_dict({"topo_mode": "bogus"})
    with pytest.raises(ValueError, match="topo_stride"):
        HOIConfig.from_dict({"topo_stride": 0})


def test_hand_first_fast_registry_and_cli():
    from extreme_motion_retargeting.tasks import hoi
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIFastPipeline, HOIPipeline

    assert "hand_first_fast" in hoi.METHODS
    cls = hoi.get_method("hand_first_fast")
    assert cls is HOIFastPipeline and issubclass(HOIFastPipeline, HOIPipeline)
    assert HOIFastPipeline.name == "hand_first_fast"

    rt = hoi.HOIRetargeter(method="hand_first_fast", config={"steps_per_frame": 3})
    pipe = rt.method
    assert isinstance(pipe, HOIFastPipeline)
    assert pipe.config["steps_per_frame"] == 3
    assert pipe.config["topo_mode"] == "decimated"
    assert pipe.config["head_preplace"] is True
    assert pipe.config["pass2_warm"] is True
    assert pipe.config["track_gated"] is True

    spec = importlib.util.spec_from_file_location("hoi_cli", REPO_ROOT / "scripts" / "retarget" / "hoi.py")
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    args = cli.parse_args(["--method", "hand_first_fast", "--set", "topo_stride=2"])
    assert args.method == "hand_first_fast"
    assert cli.run_dir(args).name == "hand_first_fast"
    rt_cli = hoi.HOIRetargeter(args.robot, config=cli.method_config(args), method=args.method)
    assert isinstance(rt_cli.method, HOIFastPipeline)
    assert rt_cli.method.config["topo_stride"] == 2


def test_vertex_tree_memo_across_clips_and_distinct_meshes(monkeypatch):
    from extreme_motion_retargeting.tasks.hoi import object_stage
    from extreme_motion_retargeting.tasks.hoi.types import ObjectPart

    rng = np.random.default_rng(12)
    T = 16
    v_mesh_a = rng.normal(size=(250, 3)) * 0.05
    v_mesh_b = rng.normal(size=(250, 3)) * 0.05 + np.array([0.4, 0.0, 0.0])  # same shape, different vertices!
    faces = np.zeros((0, 3), dtype=np.int64)
    poses = np.tile(np.eye(4), (T, 1, 1))
    poses[:, :3, 3] = np.linspace(0.0, 0.1, T)[:, None]
    hand_v = rng.normal(size=(T, 80, 3)) * 0.03 + np.array([0.05, 0.0, 0.0])

    def make_clip(verts: np.ndarray):
        part = ObjectPart(name="object", vertices=verts.copy(), faces=faces, poses=poses.copy())
        return SimpleNamespace(hands={"right": SimpleNamespace(vertices=hand_v)}, parts=[part])

    clip1 = make_clip(v_mesh_a)
    clip2 = make_clip(v_mesh_a)  # distinct array & ObjectPart instance, identical mesh coordinates
    clip3 = make_clip(v_mesh_b)  # same shape & part.name == "object", different coordinates

    # Reference distance using direct cKDTree
    def ref_dist(clip):
        V = clip.hands["right"].vertices[:, ::4]
        P = clip.parts[0].poses
        L = np.einsum("tvj,tji->tvi", V - P[:, None, :3, 3], P[:, :3, :3])
        tr = cKDTree(clip.parts[0].vertices)
        return np.array([tr.query(L[t])[0].min() for t in range(T)])

    if hasattr(object_stage, "_VERTEX_TREES"):
        object_stage._VERTEX_TREES.clear()

    builds = {"n": 0}
    orig_tree = cKDTree

    def counting_tree(data, *a, **kw):
        builds["n"] += 1
        return orig_tree(data, *a, **kw)

    monkeypatch.setattr("scipy.spatial.cKDTree", counting_tree)

    d1 = object_stage.hand_object_distance(clip1, "right", upper=0.25)
    assert builds["n"] == 1
    # Clear per-part __dict__ (as profile_hoi.reset_clip_runtime_caches does) and query second clip
    clip1.parts[0].__dict__.pop("_vertex_tree", None)
    d2 = object_stage.hand_object_distance(clip2, "right", upper=0.25)
    assert builds["n"] == 1  # hit cross-clip memoized tree without rebuilding!
    np.testing.assert_allclose(d1, d2, rtol=0, atol=0)

    ref1 = ref_dist(clip1)
    mask = ref1 < 0.25
    np.testing.assert_allclose(d1[mask], ref1[mask], rtol=1e-12, atol=1e-12)

    # Different mesh with identical (250, 3) shape and part.name="object" MUST build its own tree
    d3 = object_stage.hand_object_distance(clip3, "right", upper=1.0)
    assert builds["n"] == 2
    ref3 = ref_dist(clip3)
    np.testing.assert_allclose(d3, ref3, rtol=1e-12, atol=1e-12)
    assert not np.allclose(d1, d3)


def test_vectorized_head_tables_match_reference():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import pose_matrix

    rng = np.random.default_rng(99)
    # Sphere-like dense cloud so ConvexHull has > 200 vertices and exercises the 199-step FPS reduction
    pts = rng.normal(size=(900, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    pts *= np.array([0.04, 0.05, 0.06])

    n_keep = 80
    hv_ref = pts[ConvexHull(pts).vertices]
    assert len(hv_ref) > n_keep
    keep_ref = [int(np.argmax(np.linalg.norm(hv_ref - hv_ref.mean(0), axis=1)))]
    dmin = np.linalg.norm(hv_ref - hv_ref[keep_ref[0]], axis=1)
    for _ in range(n_keep - 1):
        keep_ref.append(int(np.argmax(dmin)))
        dmin = np.minimum(dmin, np.linalg.norm(hv_ref - hv_ref[keep_ref[-1]], axis=1))
    hull_ref = ConvexHull(hv_ref[keep_ref])
    ref_piece = (hv_ref[keep_ref][hull_ref.vertices], hull_ref.equations)

    m = HOIPipeline.__new__(HOIPipeline)
    m.config = dict(DEFAULTS, head_hull_points=n_keep, head_clearance_m=0.004)
    cube = np.array([[x, y, z] for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (-0.05, 0.05)])
    slab1 = cube * np.array([1.0, 1.0, 0.5]) + np.array([0.0, 0.0, -0.025])
    slab2 = cube * np.array([1.0, 1.0, 0.5]) + np.array([0.0, 0.0, 0.025])
    m._head = {
        "planes": ConvexHull(cube).equations,
        "points": cube,
        "center": np.zeros(3),
        "pieces": [(slab1, ConvexHull(slab1).equations), (slab2, ConvexHull(slab2).equations)],
    }

    T = 10
    part = SimpleNamespace(name="object", vertices=pts)
    clip = SimpleNamespace(parts=[part], meta={"object_open_cavity": True})
    Tt = pose_matrix(np.zeros((T, 3)), Rotation.random(T, random_state=4).as_matrix())
    Hr = np.zeros((T, 3))
    obj_pos = np.linspace([0.06, 0.0, 0.0], [0.18, 0.02, -0.01], T)
    Pp = pose_matrix(obj_pos, Rotation.random(T, random_state=5).as_matrix())[:, None]

    push_got = m.head_push(clip, Tt, Hr, Pp, obj_pos, np.ones(T, bool))
    cached = part.__dict__["_head_hull"]
    np.testing.assert_allclose(cached[1][0][0], ref_piece[0], rtol=0, atol=0)
    np.testing.assert_allclose(cached[1][0][1], ref_piece[1], rtol=0, atol=0)
    assert push_got[0] > 0.0 and push_got[-1] == 0.0


def test_retarget_program_release_and_single_palm_poses(monkeypatch):
    from extreme_motion_retargeting.tasks.hoi import pipeline as pipe_mod
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import pose_matrix

    T = 8
    v = np.array([[x, y, z] for x in (-0.02, 0.02) for y in (-0.02, 0.02) for z in (-0.02, 0.02)])
    f = np.array([[0, 1, 2]])
    P = pose_matrix(np.tile([0.35, 0.0, 0.85], (T, 1)), np.tile(np.eye(3), (T, 1, 1)))
    part = SimpleNamespace(name="object", vertices=v, faces=f, poses=P)

    joint_names = ["j0", "j1", "r_f0", "l_f0"]
    body_joints = ("pelvis", "spine3", "head", "left_shoulder", "left_elbow", "left_wrist",
                   "right_shoulder", "right_elbow", "right_wrist", "left_hip", "left_knee", "left_ankle",
                   "right_hip", "right_knee", "right_ankle")
    j_idx = {n: i for i, n in enumerate(body_joints)}
    b_pos = np.zeros((T, len(body_joints), 3))
    b_pos[:, j_idx["left_elbow"]] = [0.0, 0.2, -0.2]
    b_pos[:, j_idx["left_wrist"]] = [0.0, 0.2, -0.4]
    b_pos[:, j_idx["right_elbow"]] = [0.0, -0.2, -0.2]
    b_pos[:, j_idx["right_wrist"]] = [0.0, -0.2, -0.4]
    b_rot = np.tile(np.eye(3), (T, len(body_joints), 1, 1))
    rest_pts = {
        "left_hip": np.array([0.0, 0.1, 0.8]), "left_knee": np.array([0.0, 0.1, 0.45]),
        "left_ankle": np.array([0.0, 0.1, 0.08]), "right_hip": np.array([0.0, -0.1, 0.8]),
        "right_knee": np.array([0.0, -0.1, 0.45]), "right_ankle": np.array([0.0, -0.1, 0.08]),
    }
    body_motion = SimpleNamespace(
        positions=b_pos, rotations=b_rot, floor_z=0.0,
        index=lambda k: j_idx[k], indices=lambda ks: [j_idx[k] for k in ks],
        rest_point=lambda k: rest_pts[k], rest_height=lambda k: 0.08,
    )
    hand_v = np.zeros((T, 16, 3)) + 1.0
    clip = SimpleNamespace(
        name="synthetic_clip", human_model="smplx", fps=30.0, num_frames=T,
        body=body_motion, hands={"right": SimpleNamespace(vertices=hand_v), "left": SimpleNamespace(vertices=hand_v)},
        contact_frames={"right": np.zeros(T, bool), "left": np.zeros(T, bool)},
        object_poses=P, parts=[part], part_poses=lambda: P[:, None], part_names=["object"],
        articulated=False, table_poses=None, table_vertices=None, meta={"dataset": "grab", "object": "cube"},
    )

    calls = {"palm_poses": 0, "release": 0, "jax_clear": 0}
    q_dummy = np.zeros((T, 7 + len(joint_names)))
    q_dummy[:, 3] = 1.0

    class DummyBody:
        def __init__(self):
            self.joint_names = joint_names
            self.finger_joints = {"right": [2], "left": [3]}
            self.finger_q = np.array([9, 10])
            self.torso_link = "torso_link"
            self.full_rows = False
            self._floor_cap = 1
            self._compiled = SimpleNamespace(map_budget=45_530)
            self.robot = SimpleNamespace(nq_floating=7)
            self.model = SimpleNamespace(config=SimpleNamespace(ankle_height=0.08))
            self.loco = SimpleNamespace(
                q_min=-np.ones(len(joint_names)), q_max=np.ones(len(joint_names)),
                config=SimpleNamespace(
                    path="configs/locomotion/smplx_to_unitree_g1.json",
                    floor=SimpleNamespace(human_ankles=("left_ankle", "right_ankle")),
                    contact_lock=SimpleNamespace(min_frames=3, blend_frames=2),
                    frames=[SimpleNamespace(robot="torso_link", rot_offset_matrix=lambda: np.eye(3))],
                ),
                foot_contacts=lambda _b: np.ones((T, 2), bool),
            )

        def frames(self, _clip, _params, palm, palm_w, fingers):
            return {"palm_pos": palm[:, :, :3, 3].copy(), "palm_rmat": palm[:, :, :3, :3].copy(),
                    "palm_w": palm_w.copy(), "fingers": fingers.copy()}

        def trunk_targets(self, _frames):
            return np.tile(np.eye(3), (T, 2, 1, 1))

        def solve(self, _frames, _fps, second=True, select=True):
            return q_dummy.copy(), {"solve_s": 0.01, "compile_s": 0.0}

        def smooth(self, q, _frames, _fw, _fps):
            return q.copy(), {"smooth_s": 0.01, "smooth_compile_s": 0.0}

        def track(self, q, _frames, _fps):
            return q.copy(), {"track_s": 0.01, "track_compile_s": 0.0}

        def palm_poses(self, _q):
            calls["palm_poses"] += 1
            return np.tile(np.eye(4), (T, 2, 1, 1))

    m = HOIPipeline.__new__(HOIPipeline)
    m.robot = "unitree_g1_sharpa_wave"
    m.config = dict(DEFAULTS, head_relation=False, object_topology=False, smooth_w_knee_deg=0.0, smooth_w_elbow_cm=0.0,
                    smooth_w_head_vel=0.0)
    m.settings = None
    m._ready = True
    m._head = None
    m.body = DummyBody()
    m.hoi_cfg = SimpleNamespace(
        hand_mirror=np.diag([1.0, -1.0, 1.0]),
        hand_name=lambda n, s: f"{s[0]}_{n}",
    )
    m._hand = SimpleNamespace(joint_names=["f0"], joint_coupling={})
    m.robot_leg = 0.72
    m._last_floating = {}

    fh = SimpleNamespace(q=np.zeros((T, 7)), solve_s=0.01, timing={"compile_s": 0.0},
                         diagnostics={"feasible_frames": T}, part_index=np.zeros(T, int),
                         palm_in_part=np.tile(np.eye(4), (T, 1, 1)))
    m._floating = SimpleNamespace(
        solve_pair=lambda *_a, **_kw: {"right": fh, "left": fh},
        release_programs=lambda: calls.__setitem__("release", calls["release"] + 1),
    )

    import jax

    monkeypatch.setattr(jax, "clear_caches", lambda: calls.__setitem__("jax_clear", calls["jax_clear"] + 1))

    # Case 1: maps = 50_000 (above old map_budget=45_530, below 65_530 - 8_000 = 57_530) -> NO release, NO jax.clear_caches
    monkeypatch.setattr(pipe_mod, "map_count", lambda: 50_000)
    if hasattr(pipe_mod, "map_limit"):
        monkeypatch.setattr(pipe_mod, "map_limit", lambda: 65_530)
    res = m.retarget(clip)
    assert res.q.shape == (T, 11)
    assert calls["release"] == 0
    assert calls["jax_clear"] == 0
    assert calls["palm_poses"] == 1  # one palm_poses call per clip

    # Case 2: maps = None (macOS / Windows) -> NO release, NO jax.clear_caches
    monkeypatch.setattr(pipe_mod, "map_count", lambda: None)
    m.retarget(clip)
    assert calls["release"] == 0
    assert calls["jax_clear"] == 0
    assert calls["palm_poses"] == 2

    # Case 3: maps = 59_000 (> 65_530 - 8_000) -> releases _floating, STILL NO jax.clear_caches!
    monkeypatch.setattr(pipe_mod, "map_count", lambda: 59_000)
    m.retarget(clip)
    assert calls["release"] == 1
    assert calls["jax_clear"] == 0


def test_decimated_topology_and_select_false(monkeypatch):
    from extreme_motion_retargeting.tasks.dexterous import interaction_mesh as im_mod
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap, pose_matrix

    rng = np.random.default_rng(77)
    T = 40
    body_names = [h for h, _ in HOIPipeline.TOPO_LINKS]
    j_idx = {n: i for i, n in enumerate(body_names)}
    t_lin = np.linspace(0.0, 1.0, T)
    H_pos = np.zeros((T, len(body_names), 3))
    for i in range(len(body_names)):
        ang = 2.0 * np.pi * i / len(body_names)
        H_pos[:, i] = [0.25 * np.cos(ang), 0.25 * np.sin(ang), 0.2 + 0.1 * i]
    H_pos[:, :, 0] += 0.05 * t_lin[:, None]

    v = rng.normal(size=(60, 3)) * 0.04
    P_obj = pose_matrix(np.c_[0.35 + 0.05 * t_lin, np.zeros(T), 0.95 + 0.08 * np.sin(np.pi * t_lin)],
                        np.tile(np.eye(3), (T, 1, 1)))
    part = SimpleNamespace(name="object", vertices=v, poses=P_obj)
    table = np.array([[x, y, z] for x in (-0.3, 0.3) for y in (-0.3, 0.3) for z in (-0.01, 0.0)])
    clip = SimpleNamespace(
        num_frames=T, fps=30.0, articulated=False, object_poses=P_obj, parts=[part],
        part_poses=lambda: P_obj[:, None], table_vertices=table,
        table_poses=pose_matrix(np.tile([0.35, 0.0, 0.90], (T, 1)), np.tile(np.eye(3), (T, 1, 1))),
        body=SimpleNamespace(positions=H_pos, index=lambda k: j_idx[k], indices=lambda ks: [j_idx[k] for k in ks]),
    )
    scene = SceneMap(0.85, (0.0, 0.0, -0.04))
    delta = scene.points(P_obj[:, :3, 3]) - P_obj[:, :3, 3] + np.array([0.02, -0.01, 0.03])

    def fk_prog(q_in):
        n_q = len(q_in)
        X = np.tile(np.eye(4), (n_q, len(body_names), 1, 1))
        # Map q_in[:, 0] to x-progress so decimated vs full evaluates exact trajectory positions
        for i in range(len(body_names)):
            ang = 2.0 * np.pi * i / len(body_names)
            base = np.array([0.25 * np.cos(ang), 0.25 * np.sin(ang), 0.2 + 0.1 * i])
            X[:, i, :3, 3] = 0.85 * (base[None] + np.c_[q_in[:, 0], np.zeros(n_q), np.zeros(n_q)]) + np.array([0.0, 0.0, -0.04])
        return X

    solve_records: list[tuple[int, Any]] = []

    def fake_solve(fb, fps, second=True, select=True):
        n_f = len(fb["palm_w"])
        solve_records.append((n_f, select))
        q = np.zeros((n_f, 10))
        q[:, 3] = 1.0
        q[:, 0] = fb["x_prog"]
        return q, {"solve_s": 0.02, "compile_s": 0.0}

    def make_pipe(mode: str, stride: int = 4):
        p = HOIPipeline.__new__(HOIPipeline)
        p.config = dict(DEFAULTS, head_relation=False, object_topology=True, topo_head=False,
                        topo_mode=mode, topo_stride=stride)
        p._head = {"center": np.zeros(3)}
        p.body = SimpleNamespace(
            _compiled={("topo_fk",): fk_prog, ("trunk_fk",): lambda q: np.tile(np.eye(3), (len(q), 2, 1, 1))},
            solve=fake_solve,
        )
        return p

    delaunay_calls = {"n": 0}
    orig_dn = im_mod.delaunay_neighbors

    def counting_dn(pts):
        delaunay_calls["n"] += 1
        return orig_dn(pts)

    monkeypatch.setattr(im_mod, "delaunay_neighbors", counting_dn)

    def make_st():
        return {
            "frames": {"palm_pos": np.zeros((T, 2, 3)), "palm_rmat": np.tile(np.eye(3), (T, 2, 1, 1)),
                       "palm_w": np.ones((T, 2)), "x_prog": 0.05 * t_lin},
            "smooth_frames": {"trunk_rmat": np.tile(np.eye(3), (T, 2, 1, 1))},
            "palm": np.tile(np.eye(4), (T, 2, 1, 1)),
            "near_all": np.tile(np.eye(4), (T, 2, 1, 1)),
            "blend": np.ones((T, 2)),
            "P_all": [np.tile(np.eye(4), (T, 1, 1)), np.tile(np.eye(4), (T, 1, 1))],
            "palm_free": [np.tile(np.eye(4), (T, 1, 1)), np.tile(np.eye(4), (T, 1, 1))],
            "prep_s": 0.0,
        }

    p_full = make_pipe("full")
    _, delta_full, _ = p_full._apply_topology_and_head_turn(clip, scene, delta.copy(), make_st(), {}, {})
    full_dn = delaunay_calls["n"]
    assert solve_records[-1] == (T, False)  # select=False in full mode too

    delaunay_calls["n"] = 0
    p_dec = make_pipe("decimated", stride=4)
    _, delta_dec, _ = p_dec._apply_topology_and_head_turn(clip, scene, delta.copy(), make_st(), {}, {})
    dec_dn = delaunay_calls["n"]
    assert solve_records[-1][1] is False
    assert solve_records[-1][0] <= T // 4 + 2  # decimated solve on ~T/4 frames!
    assert 0 < dec_dn <= full_dn // 3 + 1  # strided Delaunay calls cut by ~4x!
    assert np.linalg.norm(delta_dec - delta_full, axis=1).max() < 1e-3  # < 1 mm difference!


def test_head_preplace_and_windowed_repush():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap, pose_matrix

    T = 40
    calls: list[tuple] = []
    q_init = np.zeros((T, 12))
    q_init[:, 3] = 1.0

    def make_env(head_preplace: bool):
        calls.clear()
        p = HOIPipeline.__new__(HOIPipeline)
        p.config = dict(DEFAULTS, head_preplace=head_preplace, head_rounds=1, head_repush_resolve_mm=10.0,
                        steps_per_frame=2, pass1_steps=1)
        p._head = {"center": np.zeros(3)}

        def second_pass(_fr, _fps, q_cur):
            calls.append(("second_pass", None))
            return q_cur + 0.01, {"solve_s": 0.05, "compile_s": 0.0, "pass2_s": 0.05}

        def resolve(_fr, _fps, q_cur, window=None):
            calls.append(("resolve", None if window is None else window.copy()))
            return q_cur + 0.02, {"solve_s": 0.02, "compile_s": 0.0}

        p.body = SimpleNamespace(
            _last_mask=np.array([True, False]),
            _pass1_steps=lambda: 1,
            second_pass=second_pass,
            resolve=resolve,
        )
        p.head_offset = lambda *_a, **_kw: (np.full((T, 3), 0.02), {"head_phase_frames": 10})
        p.head_frames = lambda _q: (np.tile(np.eye(4), (T, 1, 1)), np.zeros((T, 3)))

        repush_vec = np.zeros((T, 3))
        repush_vec[20:25, 0] = 0.015  # 15 mm >= 10 mm on frames [20:25]
        p.head_repush = lambda *_a, **_kw: repush_vec.copy()

        P0 = pose_matrix(np.zeros((T, 3)), np.tile(np.eye(3), (T, 1, 1)))
        clip = SimpleNamespace(num_frames=T, fps=30.0, part_poses=lambda: P0[:, None])
        st = {
            "frames": {"palm_pos": np.zeros((T, 2, 3)), "palm_rmat": np.tile(np.eye(3), (T, 2, 1, 1))},
            "palm": np.tile(np.eye(4), (T, 2, 1, 1)),
            "near_all": np.tile(np.eye(4), (T, 2, 1, 1)),
            "blend": np.ones((T, 2)),
            "P_all": [P0.copy(), P0.copy()],
            "palm_free": [P0.copy(), P0.copy()],
            "pads": None,
            "prep_s": 0.0,
        }
        tb = {"solve_s": 0.0, "compile_s": 0.0}
        diag: dict = {}

        def again(q_cur, moved_targets, cur_delta, window=None):
            if moved_targets:
                qn, tb2 = p.body.resolve(st["frames"], clip.fps, q_cur, window=window)
            else:
                qn, tb2 = p.body.second_pass(st["frames"], clip.fps, q_cur)
            tb["solve_s"] += tb2["solve_s"]
            return qn

        return p, clip, st, tb, diag, again

    # 1. Legacy head_preplace=False: both initial dh AND repush call full resolve
    p0, clip0, st0, tb0, diag0, again0 = make_env(head_preplace=False)
    p0._apply_head_relation(clip0, SceneMap(), np.zeros((T, 3)), q_init.copy(), np.ones(T), st0, tb0, diag0, again0)
    assert [c[0] for c in calls] == ["resolve", "resolve"]
    assert calls[0][1] is None and calls[1][1] is None

    # 2. Fast head_preplace=True with window-capable BodyStage.resolve:
    #    initial dh calls second_pass (0 full resolve!), repush calls resolve with exact [20-8 : 25+8] = [12:33] window!
    p1, clip1, st1, tb1, diag1, again1 = make_env(head_preplace=True)
    p1._apply_head_relation(clip1, SceneMap(), np.zeros((T, 3)), q_init.copy(), np.ones(T), st1, tb1, diag1, again1)
    assert [c[0] for c in calls] == ["second_pass", "resolve"]
    expected_win = np.zeros(T, dtype=bool)
    expected_win[12:33] = True
    np.testing.assert_array_equal(calls[1][1], expected_win)


@pytest.mark.skipif(not GRAB_CUP.is_file(), reason="GRAB s1 is not available")
def test_hand_first_fast_end_to_end_on_grab_head_clip(tmp_path):
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
    from extreme_motion_retargeting.tasks.hoi import HOIResult, get_method
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    clip = load_hoi_clip("grab:s1/cup_drink_1@132-1018")
    fast_cls = get_method("hand_first_fast")
    m = fast_cls()
    m._setup()
    init = DexterousSetup(m._hand, SolverConfig()).initializer
    floating = {s: np.asarray(init.initialize(clip.dexterous[s].hand), dtype=np.float64) for s in SIDES}
    res = m.retarget(clip, floating=floating)

    assert res.method == "hand_first_fast"
    assert res.meta["method"] == "hand_first_fast"
    assert res.object_scale == 1.0
    assert res.q.shape == (clip.num_frames, 80)
    assert np.all(np.isfinite(res.q)) and np.all(np.isfinite(res.object_poses))
    lo, hi = m.body.loco.q_min, m.body.loco.q_max
    assert np.all(res.q[:, 7:] >= lo - 1e-9) and np.all(res.q[:, 7:] <= hi + 1e-9)

    saved = res.save(tmp_path)
    loaded = HOIResult.load(saved)
    assert loaded.method == "hand_first_fast"
    np.testing.assert_allclose(loaded.q, res.q)
