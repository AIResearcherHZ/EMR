"""Tests of the ``hand_first_fast`` HOI preset and of the pipeline and geometry speedups shared with ``hand_first``."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from extreme_motion_retargeting.paths import DATA_DIR, REPO_ROOT

GRAB_CUP = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"


def test_hoi_config_defaults_and_fast_preset():
    from extreme_motion_retargeting.tasks.hoi.config import DEFAULTS, HOIConfig

    cfg = HOIConfig()
    assert cfg.to_dict() == DEFAULTS
    assert cfg.preset == "keypoints"
    assert cfg.smooth_active_rounds == 3
    assert cfg.steps_per_frame == 3
    assert cfg.smooth_iters == 4
    assert cfg.track_steps == 2

    fast = HOIConfig.fast(robot="unitree_g1_sharpa_wave")
    assert fast.preset == "keypoints_fast"
    assert fast.steps_per_frame == 2
    assert fast.sc_hand_hand_margin_m == 0.0
    assert fast.qp_ruiz is False
    assert fast.head_robot_hull_points == 64
    assert fast.smooth_iters == 2
    assert fast.smooth_elbow_hold_iters == 1
    assert fast.smooth_w_knee_deg == 2.5
    assert fast.smooth_active_rounds == 2
    assert fast.track_steps == 1
    assert fast.hand == "sharpa_wave"
    assert fast.body_config == "smplx_to_unitree_g1"

    over = HOIConfig.fast({"smooth_iters": 3, "preset": "fast"})
    assert over.smooth_iters == 3 and over.preset == "fast" and over.qp_ruiz is False

    with pytest.raises(KeyError, match="unknown settings"):
        HOIConfig.fast({"not_a_field": 1})
    with pytest.raises(KeyError, match="removed in 0.2.0"):
        HOIConfig.from_dict({"smooth_elbow_extra_iters": 1})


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

    spec = importlib.util.spec_from_file_location("hoi_cli", REPO_ROOT / "scripts" / "retarget" / "hoi.py")
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    args = cli.parse_args(["--method", "hand_first_fast", "--set", "smooth_iters=3"])
    assert args.method == "hand_first_fast"
    assert cli.run_dir(args).name == "hand_first_fast"
    rt_cli = hoi.HOIRetargeter(args.robot, config=cli.method_config(args), method=args.method)
    assert isinstance(rt_cli.method, HOIFastPipeline)
    assert rt_cli.method.config["smooth_iters"] == 3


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


def test_retarget_program_release_and_fast_solver_config(monkeypatch):
    import jax

    from extreme_motion_retargeting.tasks.hoi import pipeline as pipe_mod
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIFastPipeline, HOIPipeline

    calls = {"release": 0, "jax_clear": 0}
    m = HOIPipeline.__new__(HOIPipeline)
    m._floating = SimpleNamespace(release_programs=lambda: calls.__setitem__("release", calls["release"] + 1))
    monkeypatch.setattr(jax, "clear_caches", lambda: calls.__setitem__("jax_clear", calls["jax_clear"] + 1))
    monkeypatch.setattr(pipe_mod, "map_limit", lambda: 65_530)

    monkeypatch.setattr(pipe_mod, "map_count", lambda: 50_000)
    m._release_hand_programs()
    assert calls["release"] == 0 and calls["jax_clear"] == 0

    monkeypatch.setattr(pipe_mod, "map_count", lambda: None)
    m._release_hand_programs()
    assert calls["release"] == 0 and calls["jax_clear"] == 0

    monkeypatch.setattr(pipe_mod, "map_count", lambda: 59_000)
    m._release_hand_programs()
    assert calls["release"] == 1 and calls["jax_clear"] == 0

    fast = HOIFastPipeline("unitree_g1_sharpa_wave")
    bcfg, hcfg = fast._body_and_hand_cfg()
    assert bcfg["sweep_steps"] == 1 and bcfg["refine_iters"] == 2 and bcfg["track_steps"] == 1
    assert hcfg["hold_keyframe_stride"] == 6 and hcfg["free_keyframe_stride"] == 4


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


def test_smooth_elbow_hold_iters_reaches_the_body_solver():
    """hand_first's smooth_elbow_hold_iters is the body solver's refine_elbow_hold_iters (it was a silent no-op)."""
    from extreme_motion_retargeting.tasks.hoi.body_solver import BODY_DEFAULTS, settings
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline

    robot = "unitree_g1_sharpa_wave"
    assert (
        settings(robot, HOIPipeline(robot)._body_and_hand_cfg()[0])["refine_elbow_hold_iters"]
        == (BODY_DEFAULTS["refine_elbow_hold_iters"])
    )
    cfg = HOIPipeline(robot, {"smooth_elbow_hold_iters": 3})._body_and_hand_cfg()[0]
    assert settings(robot, cfg)["refine_elbow_hold_iters"] == 3
