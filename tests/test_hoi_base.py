"""The HOI shared base: result format, method registry, scene helpers, clip lists, object SDF,
table pooling and acceptance flags; with GRAB available, the GRAB HOI loader and one evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import DATA_DIR, check_relative


def _result(T=5, n=3, **kw):
    from extreme_motion_retargeting.tasks.hoi import HOIResult

    q = np.zeros((T, 7 + n))
    q[:, 3] = 1.0
    return HOIResult(
        robot="r",
        method="m",
        clip="s1_x_1",
        fps=30.0,
        q=q,
        joint_names=[f"j{i}" for i in range(n)],
        object_poses=np.tile(np.eye(4), (T, 1, 1)),
        **kw,
    )


def test_result_roundtrip(tmp_path):
    from extreme_motion_retargeting.tasks.hoi import RESULT_FORMAT, HOIResult

    r = _result(
        table_poses=np.tile(np.eye(4), (5, 1, 1)),
        table_scale=0.8,
        timing={"solve_s": 0.5, "frames": 5},
        meta={"object_parts": "assets"},
        extra={"theta": np.ones((5, 2))},
    )
    r.save(tmp_path)
    info = json.loads((tmp_path / "s1_x_1.json").read_text(encoding="utf-8"))
    assert info["format"] == RESULT_FORMAT and info["joint_names"] == ["j0", "j1", "j2"]
    back = HOIResult.load(tmp_path / "s1_x_1.npz")
    np.testing.assert_array_equal(back.q, r.q)
    assert back.table_scale == 0.8 and back.timing["solve_s"] == 0.5 and back.extra["theta"].shape == (5, 2)
    np.testing.assert_array_equal(back.frames, np.arange(5))
    for absolute in ("/home/someone/data", "\\\\nas\\share\\data"):
        with pytest.raises(ValueError, match="absolute"):
            _result(meta={"x": absolute}).save(tmp_path / "bad")
    with pytest.raises(ValueError):
        _result().__class__(
            robot="r",
            method="m",
            clip="c",
            fps=30,
            q=np.zeros((5, 9)),
            joint_names=["a"],
            object_poses=np.tile(np.eye(4), (5, 1, 1)),
        )


def test_method_registry():
    from extreme_motion_retargeting.tasks import hoi

    assert hoi.get_method("decoupled").__name__ == "DecoupledMethod"
    with pytest.raises(KeyError):
        hoi.get_method("nope")
    hoi.register_method("dummy_test", "extreme_motion_retargeting.tasks.hoi.decoupled:DecoupledMethod")
    try:
        assert hoi.HOIRetargeter(method="dummy_test").method_name == "dummy_test"
    finally:
        hoi.METHODS.pop("dummy_test")
    with pytest.raises(ValueError):
        hoi.register_method("bad", "no_colon")


def test_scene_helpers():
    from extreme_motion_retargeting.tasks.hoi.scene import (
        SceneMap,
        floating_q,
        invert,
        mirror_pose,
        palm_from_floating,
    )

    rng = np.random.default_rng(0)
    T = np.tile(np.eye(4), (3, 1, 1))
    T[:, :3, :3] = Rotation.random(3, random_state=rng).as_matrix()
    T[:, :3, 3] = rng.normal(size=(3, 3))
    sm = SceneMap.from_clip_params({"leg_scale": 0.8, "upper_scale": 0.8, "floor_dz": 0.1})
    np.testing.assert_allclose(sm.points(np.array([1.0, 2.0, 3.0])), [0.8, 1.6, 2.3])
    np.testing.assert_allclose(sm.poses(T)[:, :3, :3], T[:, :3, :3])
    with pytest.raises(ValueError):
        SceneMap.from_clip_params({"leg_scale": 0.8, "upper_scale": 0.7, "floor_dz": 0.0})
    np.testing.assert_allclose(invert(T) @ T, np.tile(np.eye(4), (3, 1, 1)), atol=1e-12)
    M = np.diag([1.0, -1.0, 1.0])
    np.testing.assert_allclose(mirror_pose(mirror_pose(T, M), M), T, atol=1e-12)
    assert np.allclose(np.linalg.det(mirror_pose(T, M)[:, :3, :3]), 1.0)
    q = floating_q(T, np.zeros((3, 4)))
    np.testing.assert_allclose(palm_from_floating(q), T, atol=1e-12)


def test_clip_lists():
    from extreme_motion_retargeting.datasets.grab_hoi import clip_name, read_clip_list, sequence_of
    from extreme_motion_retargeting.datasets.hoi_clips import expand, parse_clip_id, read_clip_entries, read_groups

    g22, t4, b4 = (read_clip_list(n) for n in ("hoi_grab22", "hoi_tune4", "hoi_bimanual4"))
    assert len(g22) == len(set(g22)) == 22 and len(t4) == 4 and len(b4) == 4
    assert set(t4) <= set(g22) and set(b4) <= set(g22)
    groups = read_groups("hoi_grab22")
    assert len(groups["development"]) == 15 and len(groups["fresh"]) == 7
    assert sorted(groups["development"] + groups["fresh"]) == sorted(clip_name(x) for x in g22)
    check_relative(g22, "hoi_grab22")
    assert sequence_of(clip_name("s1/cup_drink_1")) == "s1/cup_drink_1"
    tune = read_clip_entries("hoi_tune4")
    assert all("rigid" in e.tags for e in tune) and any("bimanual" in e.tags for e in tune)
    arc = read_clip_entries("hoi_arctic4")
    assert all(e.dataset == "arctic" and "articulated" in e.tags for e in arc)
    mixed = expand(["hoi_tune4", "hoi_arctic4", "grab:s1/cup_drink_1"])  # duplicates dropped
    assert len(mixed) == 8 and mixed[4].name == "arctic_s01_box_use_01"
    for text in ("arctic:s01/box_use_01", "arctic_s01_box_use_01"):
        e = parse_clip_id(text)
        assert (e.dataset, e.sequence, e.name) == ("arctic", "s01/box_use_01", "arctic_s01_box_use_01")
    assert parse_clip_id("s1_cup_drink_1").id == "grab:s1/cup_drink_1"
    old = read_clip_entries("arctic_s01_use")  # the older {"dataset", "sequences"} form
    assert len(old) == 24 and old[0].dataset == "arctic"
    small, smoke = read_clip_entries("hoi_small17"), read_clip_entries("hoi_smoke6")
    assert len(small) == 17 and len(smoke) == 6 and {e.id for e in smoke} <= {e.id for e in small}
    assert sum(e.dataset == "grab" for e in small) == 11 and sum("articulated" in e.tags for e in small) == 6
    for cat, n in (("rigid", (3, 4, 4)), ("articulated", (2, 2, 2))):
        assert tuple(sum(f"{cat}_{t}" in e.tags for e in small) for t in ("easy", "medium", "hard")) == n
    assert all(e.window is not None and e.window[0] < e.window[1] for e in small)
    e = smoke[0]
    back = parse_clip_id(e.id)  # the id carries the window
    assert back.window == e.window and back.name == e.name and "@" in e.id


def test_parts_in_results(tmp_path):
    from extreme_motion_retargeting.tasks.hoi import HOIInput, HOIResult, ObjectPart

    T = 4
    rng = np.random.default_rng(0)
    base = np.tile(np.eye(4), (T, 1, 1))
    base[:, :3, 3] = rng.normal(size=(T, 3))
    hinge = np.tile(np.eye(4), (T, 1, 1))
    hinge[:, :3, :3] = Rotation.from_rotvec(np.outer(np.linspace(0, 1, T), [0, 0, -1])).as_matrix()
    v, f = np.eye(3), np.array([[0, 1, 2]])
    clip = HOIInput(
        "smplx",
        30.0,
        None,
        {},
        v,
        f,
        base,
        parts=[ObjectPart("bottom", v, f, base), ObjectPart("top", v, f, base @ hinge)],
    )
    assert clip.articulated and clip.part_names == ["bottom", "top"] and clip.part_poses().shape == (T, 2, 4, 4)
    moved = base.copy()
    moved[:, :3, 3] += 1.0
    parts = HOIResult.parts_like(moved, clip)
    np.testing.assert_allclose(parts[:, 0], moved, atol=1e-12)
    np.testing.assert_allclose(np.linalg.inv(parts[:, 0]) @ parts[:, 1], hinge, atol=1e-12)  # articulation kept
    r = _result(T=T, part_poses=parts, part_names=["bottom", "top"])
    r.save(tmp_path)
    back = HOIResult.load(tmp_path / "s1_x_1.json")
    assert back.part_names == ["bottom", "top"] and back.part_poses.shape == (T, 2, 4, 4)
    assert _result(T=T).part_names == ["object"]  # a rigid object: one part
    rigid = HOIInput("smplx", 30.0, None, {}, v, f, base)
    assert rigid.part_names == ["object"] and not rigid.articulated


def test_object_sdf_box():
    trimesh = pytest.importorskip("trimesh")
    from extreme_motion_retargeting.eval.hoi import ObjectSDF, box_sdf

    box = trimesh.creation.box(extents=(0.1, 0.06, 0.04))
    sdf = ObjectSDF.build(np.asarray(box.vertices), np.asarray(box.faces), cavity=False, cache=False)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.08, 0.08, (400, 3))
    exact = box_sdf(np.array([0.05, 0.03, 0.02]), pts)
    near = np.abs(exact) < 0.025
    assert np.abs(sdf(pts[near]) - exact[near]).max() < 0.0025
    assert sdf(np.array([[0.0, 0.0, 0.0]]))[0] < -0.015
    assert sdf(np.array([[0.5, 0.0, 0.0]]))[0] > 0.4  # outside the grid: plus the way to it


def _open_cup_mesh():
    """An open box cup: outer 60 x 60 x 80 mm, walls and bottom 4 mm, open at the top (z = 80 mm)."""
    import trimesh

    slabs = [
        ((60, 60, 4), (0, 0, 2)),
        ((4, 60, 80), (28, 0, 40)),
        ((4, 60, 80), (-28, 0, 40)),
        ((60, 4, 80), (0, 28, 40)),
        ((60, 4, 80), (0, -28, 40)),
    ]
    boxes = [
        trimesh.creation.box(
            extents=np.asarray(e) / 1e3, transform=trimesh.transformations.translation_matrix(np.asarray(c) / 1e3)
        )
        for e, c in slabs
    ]
    return trimesh.util.concatenate(boxes)


def test_object_sdf_hand_free_cavity():
    """The open-cavity rule on an open object: the human hand's pocket in the cavity is free space, the rest of
    the cavity stays solid, so a link pushed through the wall where the human is not still scores
    deep; a human hand that only sank through the wall leaves no pocket."""
    pytest.importorskip("trimesh")
    from extreme_motion_retargeting.eval.hoi import ObjectSDF, load_metrics_config, pocket_params

    kw = pocket_params(load_metrics_config()["thresholds"])  # the evaluator's seed / radius
    assert kw["pocket_seed_m"] == pytest.approx(3e-3) and kw["pocket_radius_m"] == pytest.approx(10e-3)
    cup = _open_cup_mesh()
    V, F = np.asarray(cup.vertices), np.asarray(cup.faces)
    finger = np.stack([np.zeros(21), np.zeros(21), np.linspace(0.080, 0.040, 21)], 1)  # reaches 40 mm into the cup
    plain = ObjectSDF.build(V, F, cavity=False, cache=False)
    filled = ObjectSDF.build(V, F, cavity=True, cache=False)
    free = ObjectSDF.build(V, F, cavity=True, cache=False, pocket_points=finger, **kw)
    assert free.info["pocket_cm3"] > 5.0
    in_pocket = np.array([[0.0, 0.0, 0.060]])
    assert filled(in_pocket)[0] < -0.015 and free(in_pocket)[0] > 0.0 and plain(in_pocket)[0] > 0.0
    # wall crossing: 8 mm in from the outer wall (4 mm past the inner wall), 30 mm from the finger
    crossed = np.array([[0.022, 0.0, 0.020]])
    assert plain(crossed)[0] > 0.0  # the plain mesh misses it (beyond a 4 mm wall)
    assert free(crossed)[0] < -0.006 and filled(crossed)[0] < -0.006
    # a hand that sank 2 mm through the wall (< the 3 mm seed distance) is not a pocket: the solid is the filled one
    sunk = np.stack([np.full(11, 0.024), np.zeros(11), np.linspace(0.030, 0.050, 11)], 1)
    free2 = ObjectSDF.build(V, F, cavity=True, cache=False, pocket_points=sunk, **kw)
    assert free2.info["pocket_cm3"] == 0.0
    assert np.allclose(free2.grid, filled.grid)


def test_metric_config_summary_and_gates():
    from extreme_motion_retargeting.eval.hoi import (
        check_gates,
        load_metrics_config,
        markdown_table,
        pass_keys,
        per_clip_table,
        summarize,
    )
    from extreme_motion_retargeting.eval.hoi import _runs

    cfg = load_metrics_config()
    keys = [r["key"] for g in cfg["groups"] for r in g["rows"]]
    assert len(cfg["groups"]) >= 8 and len(keys) == len(set(keys))
    assert {g["key"] for g in cfg["gates"]} >= {
        "gate_within10_min",
        "hands_obj_frames_gt5",
        "acc_rms",
        "acc_p99",
        "pelvis_acc_rms",
        "floor_frames_gt10",
        "articulation_err_max",
    }
    good = {
        "gate_within10_min": 100.0,
        "hands_obj_frames_gt5": 0,
        "body_obj_max": 1.0,
        "self_max": 0.0,
        "hand_hand_max": 0.0,
        "floor_frames_gt10": 0,
        "acc_rms": 2.0,
        "acc_p99": 8.0,
        "pelvis_acc_rms": 0.5,
        "limit_viol_frames": 0,
        "jump_frames": 0,
        "obj_rest_moved_frames": 0,
        "articulation_err_max": 0.0,
        "obj_support_violation": 0.0,
        "gate_near_within10_min": 97.0,
        "hands_near_hover_run_max": 5,
        "gate_far_false_contact_max": 8.0,
    }
    assert all(check_gates(good, cfg).values())
    # round two: pass counts the round-one gates, pass_r2 adds the three round-two gates
    assert {g["name"] for g in cfg["gates"] if g.get("round") == 2} == {"near_contact", "hover", "far_false_contact"}
    hover = check_gates({**good, "hands_near_hover_run_max": 6}, cfg)
    assert hover["hover"] is False and pass_keys(hover, cfg) == {"pass": 100.0, "pass_r2": 0.0}
    assert pass_keys(check_gates({**good, "gate_near_within10_min": None}, cfg), cfg)["pass_r2"] == 100.0
    assert _runs(np.array([0, 1, 1, 0, 1, 1, 1, 1, 1, 1], bool)) == [(1, 3), (4, 10)] and _runs(np.zeros(3, bool)) == []
    bad = {**good, "acc_p99": 14.0, "gate_within10_min": None}  # no contact frames: not applicable
    g = check_gates(bad, cfg)
    assert g["acc_p99"] is False and g["contact"] is None
    rows = [
        {
            "clip": "a",
            "frames": 100,
            "solve_s": 1.0,
            "hands_within10": 100.0,
            "hands_contact_frames": 30,
            "acc_rms": 2.0,
            "gates": check_gates(good, cfg),
            "pass": 100.0,
            "pass_r2": 100.0,
        },
        {
            "clip": "b",
            "frames": 300,
            "solve_s": 3.0,
            "hands_within10": 90.0,
            "hands_contact_frames": 10,
            "acc_rms": 4.0,
            "gates": g,
            "pass": 0.0,
            "pass_r2": 0.0,
        },
        {"clip": "c", "frames": 100, "solve_s": 1.0, "acc_rms": 2.0, "gates": hover, "pass": 100.0, "pass_r2": 0.0},
    ]
    s = summarize(rows, cfg)
    assert s["hands_within10"] == pytest.approx(97.5) and s["solve_fps"] == pytest.approx(100.0)
    assert s["acc_rms"] == pytest.approx(8 / 3) and s["pass"] == pytest.approx(200 / 3)
    assert s["pass_count"] == 2 and s["pass_r2_count"] == 1 and s["pass_r2"] == pytest.approx(100 / 3)
    assert s["gate_pass"]["acc_p99"] == pytest.approx(200 / 3) and s["gate_pass"]["contact"] == pytest.approx(100.0)
    text = markdown_table({"m": s}, config=cfg)
    assert (
        "**1. Contact preservation**" in text
        and "Clips passing every round-one gate" in text
        and "| 2 / 1 of 3 |" in text
    )
    assert "| c | m | pass | fail (hover) |" in per_clip_table({"m": rows}, ["c"], cfg)


def test_eval_object_scale_guard():
    """Object size is real (1.0): at scale 1 (within 1e-6) a row is untouched; otherwise a warning
    naming the clip and the scale, ``object_scale_not_1`` and NaN in the human-scene rows only, unless
    the opt-out keeps them."""
    import warnings

    from extreme_motion_retargeting.eval.hoi import (
        guard_object_scale,
        human_scene_rows,
        load_metrics_config,
        to_jsonable,
    )

    th = load_metrics_config()["thresholds"]
    rows = human_scene_rows(th)
    for key in (
        "hands_contact2_p3",
        "hands_contact5_p2",
        "right_contact5_p2_filled",
        "left_n_est_2_3",
        "hands_contact2",
        "hands_f1_5",
        "hands_eq18_median",
        "hands_wrist_pos_obj",
        "right_wrist_pos_obj_worst_frame",
        "hands_palm_height_median",
        "hands_palm_pos_vs_floating_near",
    ):
        assert key in rows, key
    kept = {
        "hands_within10": 97.0,
        "hands_obj_max": 3.0,
        "hand_hand_max": 1.0,
        "acc_rms": 2.0,
        "solve_fps": 50.0,
        "hands_wrist_rot_obj": 12.0,
        "hands_e_dir": 8.0,
        "hands_anchor_frames": 40,
        "right_finger_self_max": 0.5,
        "hands_palm_rot_vs_floating_contact": 4.0,
        "hands_palm_height_floating_median": 9.0,
        "gates": {"contact": True},
    }

    def row():
        r = dict(
            kept,
            hands_contact5_p2=60.0,
            left_n_est_2_3=7,
            hands_f1_5=None,
            hands_eq18_median=0.4,
            right_wrist_pos_obj_worst_frame=3,
        )
        r.update({k: 1.0 for k in rows if k.startswith("right_palm")})
        return r

    for scale in (1.0, 1.0 + 5e-7):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert guard_object_scale(row(), th, "s1_cup_drink_1", scale) == row()
    with pytest.warns(UserWarning, match=r"s1_cup_drink_1: object_scale 0\.83 != 1"):
        r = guard_object_scale(row(), th, "s1_cup_drink_1", 0.83)
    assert r["object_scale_not_1"] is True and set(r) == set(row()) | {"object_scale_not_1"}
    assert all(r[k] == v for k, v in kept.items())
    nan = {k for k, v in r.items() if isinstance(v, float) and np.isnan(v)}
    assert nan == {k for k in row() if k in rows and not k.endswith("_worst_frame")}
    assert r["right_wrist_pos_obj_worst_frame"] is None and to_jsonable(r)["hands_contact5_p2"] is None
    with pytest.warns(UserWarning, match="kept as asked"):
        r = guard_object_scale(row(), th, "s1_cup_drink_1", 0.83, allow=True)
    assert r == dict(row(), object_scale_not_1=True)


GRAB = DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz"


@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_grab_hoi_loader_and_evaluator():
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.datasets.grab_hoi import load_grab_hoi
    from extreme_motion_retargeting.eval.hoi import build_context, evaluate_result
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
    from extreme_motion_retargeting.tasks.hoi import HOIResult

    clip = load_grab_hoi("s1/eyeglasses_wear_1", max_frames=12)
    T = clip.num_frames
    assert T == 12 and clip.body.num_frames == T and clip.object_poses.shape == (T, 4, 4)
    assert clip.table_poses is not None and set(clip.hands) == {"right", "left"}
    for side in ("right", "left"):  # MANO wrists follow the SMPL-X wrists (two fits of one subject)
        d = np.linalg.norm(
            clip.hands[side].keypoints[:, 0] - clip.body.positions[:, clip.body.index(f"{side}_wrist")], axis=-1
        )
        assert d.max() < 0.04, (side, d.max())
    left = clip.dexterous["left"]
    np.testing.assert_allclose(clip.contacts["left"].c, left.anchors.c @ MIRROR_X)
    np.testing.assert_allclose(clip.hands["left"].vertices, left.hand.vertices @ MIRROR_X)
    assert clip.meta["source_frames"][1] - clip.meta["source_frames"][0] == 4
    # a robot standing still at the origin, far from the object: no contact, no penetration
    cfg = HumanoidConfig.load("unitree_g1_sharpa_wave")
    q = np.zeros((T, 7 + len(cfg.joint_names)))
    q[:, 2], q[:, 3] = cfg.default_base_height, 1.0
    q[:, :2] = clip.object_poses[:, :2, 3] - np.array([1.5, 0.0])
    res = HOIResult(
        robot=cfg.name,
        method="still",
        clip=clip.name,
        fps=30.0,
        q=q,
        joint_names=list(cfg.joint_names),
        object_poses=clip.object_poses,
        timing={"solve_s": 0.1, "frames": T},
    )
    ctx = build_context(cfg.name)
    row = evaluate_result(res, clip, ctx, f1=False)
    assert row["right_within10"] in (None, 0.0) and row["hands_obj_frames_gt5"] == 0 and row["acc_rms"] == 0.0
    assert row["floor_max"] < 1.0 and row["solve_fps"] == pytest.approx(T / 0.1)
    assert row["dir_shank"] < 30.0 and row["right_contact2"] in (None, 0.0)
    assert row["jump_frames"] == 0 and row["limit_viol_frames"] == 0 and row["articulation_err_max"] == 0.0
    assert row["gates"]["jumps"] and row["gates"]["floor"] and row["feet_pos_err"] < 25.0
    assert "object_scale_not_1" not in row
    # object scale != 1: the human-scene rows NaN (warned), the robot-scene rows and gates as with the opt-out
    from dataclasses import replace

    from extreme_motion_retargeting.eval.hoi import human_scene_rows, load_metrics_config, to_jsonable

    with pytest.warns(UserWarning, match=f"{clip.name}: object_scale 0.83 != 1"):
        guarded = evaluate_result(replace(res, object_scale=0.83), clip, ctx, f1=False)
    with pytest.warns(UserWarning, match="kept as asked"):
        kept = evaluate_result(replace(res, object_scale=0.83), clip, ctx, f1=False, allow_scaled_object=True)
    assert guarded["object_scale_not_1"] is True and kept["object_scale_not_1"] is True
    rows = set(human_scene_rows(load_metrics_config()["thresholds"]))
    assert np.isnan(guarded["hands_contact2_p3"]) and np.isnan(guarded["right_contact2"])
    assert kept["right_contact2"] in (None, 0.0)
    assert {k: v for k, v in to_jsonable(guarded).items() if k not in rows} == {
        k: v for k, v in to_jsonable(kept).items() if k not in rows
    }


ARCTIC = DATA_DIR / "raw_datasets" / "dexterous" / "arctic" / "raw_seqs" / "s01" / "box_use_01.smplx.npy"


@pytest.mark.skipif(not ARCTIC.is_file(), reason="ARCTIC is not available")
def test_arctic_hoi_loader():
    """ARCTIC whole body: two parts with the articulation, no table, SMPL-X wrists on the MANO wrists
    (the first load extracts the anchors, minutes; cached under the cache root afterwards)."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip

    clip = load_hoi_clip("arctic:s01/box_use_01", max_frames=12)
    assert clip.name == "arctic_s01_box_use_01" and clip.articulated and clip.part_names == ["bottom", "top"]
    assert clip.table_poses is None and clip.num_frames == 12 and clip.body.num_frames == 12
    assert clip.articulation.shape == (12,) and "articulated" in clip.tags
    P = clip.part_poses()
    rel = np.linalg.inv(P[:, 0]) @ P[:, 1]
    angle = np.arccos(np.clip((np.trace(rel[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1))
    np.testing.assert_allclose(angle, np.abs(clip.articulation), atol=1e-6)
    for side in ("right", "left"):
        d = np.linalg.norm(
            clip.hands[side].keypoints[:, 0] - clip.body.positions[:, clip.body.index(f"{side}_wrist")], axis=-1
        )
        assert d.max() < 0.04, (side, d.max())
    assert abs(clip.meta["floor_estimate_m"]) < 0.03


def _parts_dir(var: str) -> Path | None:
    """The convex-parts folder named by the environment variable ``var`` (None when unset or not a folder)."""
    value = os.environ.get(var)
    return Path(value) if value and Path(value).is_dir() else None


# Optional, for the tests that need object parts: the GRAB / ARCTIC convex-parts folders.
PARTS_DIRS = {"grab": _parts_dir("EMR_GRAB_PARTS_DIR"), "arctic": _parts_dir("EMR_ARCTIC_PARTS_DIR")}
NEEDS_GRAB_PARTS = pytest.mark.skipif(
    PARTS_DIRS["grab"] is None, reason="EMR_GRAB_PARTS_DIR (a GRAB convex-parts folder) is not set"
)


@pytest.mark.skipif(not GRAB.is_file() or not ARCTIC.is_file(), reason="GRAB s1 / ARCTIC are not available")
@pytest.mark.parametrize(
    "clip_id,side",
    [
        ("grab:s1/eyeglasses_wear_1@156-1286", "right"),
        ("arctic:s01/microwave_use_01@35-603", "left"),
        ("grab:s1/mug_pass_1@132-794", "right"),
    ],
)
def test_oracle_contact_matches_dexterous(clip_id, side):
    """Positive control: the object glued to the robot hand as to the floating-hand solution; the HOI
    evaluator's contact rates for that hand equal the dexterous evaluation's, the hand stays on the
    object on every contact frame (a few minutes: one floating-hand solve with its JIT compile).
    On an open object (the mug, the open-cavity rule) the plain rates still equal the dexterous ones; the P-rows
    measure depth in the filled solid minus the human hand's pocket, so they are at least the
    ``_filled`` rows (the dexterous Contact@M/PN definition, ``eval/hoi.py::_contact_pen``)."""
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.eval.hoi import build_context, evaluate_result, glue_object_to_hand
    from extreme_motion_retargeting.eval.metrics import evaluate_trajectory, pad_finger_labels
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
    from extreme_motion_retargeting.tasks.hoi import HOIResult
    from extreme_motion_retargeting.tasks.hoi.decoupled import DecoupledMethod

    clip = load_hoi_clip(clip_id, max_frames=45)
    dex = clip.dexterous[side]
    assert dex.anchors.active.any()
    parts = {
        k: str(v)
        for k, v in (("object_parts", PARTS_DIRS["grab"]), ("object_parts_arctic", PARTS_DIRS["arctic"]))
        if v is not None
    }
    m = DecoupledMethod(config=parts)
    qf = m.floating.solve(clip, side, "fast").q  # the evaluator's equivalence, whatever the preset
    cfg = HumanoidConfig.load("unitree_g1_sharpa_wave")
    T = clip.num_frames
    q = np.zeros((T, 7 + len(cfg.joint_names)))
    q[:, 2], q[:, 3] = cfg.default_base_height, 1.0
    base = HOIResult(
        robot=cfg.name,
        method="standing",
        clip=clip.name,
        fps=30.0,
        q=q,
        joint_names=list(cfg.joint_names),
        object_poses=clip.object_poses,
        part_poses=clip.part_poses(),
        part_names=clip.part_names,
        timing={"solve_s": 1.0, "frames": T},
    )
    ctx = build_context(cfg.name)
    row = evaluate_result(glue_object_to_hand(base, clip, ctx, side, qf), clip, ctx, f1=False)
    ref = evaluate_trajectory(ctx.hand_robot, qf, dex.anchors)
    pad_finger = pad_finger_labels(ctx.hand_robot)
    assert row[f"{side}_anchor_frames"] == ref.num_anchor_frames > 0
    for dc in (2, 5):
        expect = 100.0 * ref.with_delta_c(dc / 1000.0, pad_finger).summary()["contact_rate"]
        assert row[f"{side}_contact{dc}"] == pytest.approx(expect, abs=1e-9)
    open_cavity = bool(clip.meta.get("object_open_cavity"))
    assert row["open_cavity_depth"] == ("hand_free" if open_cavity else "mesh")
    if not open_cavity:
        assert row[f"{side}_contact5"] > 10.0 and row[f"{side}_within10"] > 95.0
    # Contact@M/PN: the plain rate restricted to links that do not sink deeper than N mm
    for m_mm, n_mm in ((2, 3), (5, 2)):
        p, p_filled = row[f"{side}_contact{m_mm}_p{n_mm}"], row[f"{side}_contact{m_mm}_p{n_mm}_filled"]
        assert 0.0 < p_filled <= p <= row[f"{side}_contact{m_mm}"]
        if not open_cavity:
            assert p == p_filled
    assert row[f"{side}_hand_obj_max"] <= row[f"{side}_hand_obj_max_filled"] + 1e-9


@NEEDS_GRAB_PARTS
@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_floating_hand_helper():
    """tasks/hoi/floating.py: the dexterous solve of one hand as every HOI method takes it (palm in the
    contacted part's frame, fingers), the left palm mirrored back into the real scene, and a preset
    that needs the object refused without its parts."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver
    from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose, palm_from_floating

    clip = load_hoi_clip("grab:s1/mug_pass_1@132-794", max_frames=30)
    solver = FloatingHandSolver(object_parts=str(PARTS_DIRS["grab"]))
    for side in ("right", "left"):
        fh = solver.solve(clip, side, "fast")
        T = clip.num_frames
        assert fh.q.shape == (T, 6 + len(fh.joint_names)) and fh.fingers.shape == (T, len(fh.joint_names))
        assert np.all(fh.part_index == 0)  # a rigid object
        palm = palm_from_floating(fh.q)
        if side == "left":
            palm = mirror_pose(palm, solver._mirror)
        assert np.allclose(fh.palm_world, palm)
        assert np.allclose(clip.part_poses()[:, 0] @ fh.palm_in_part, fh.palm_world, atol=1e-9)
        assert np.isfinite(fh.solve_s) and fh.solve_s > 0
    with pytest.raises(ValueError, match="convex parts"):
        FloatingHandSolver().solve(clip, "right", "surface")


@NEEDS_GRAB_PARTS
@pytest.mark.skipif(not GRAB.is_file(), reason="GRAB s1 is not available")
def test_floating_hand_keypoints_preset():
    """tasks/hoi/floating.py preset "keypoints" (the dexterous task's Keypoints + Object mesh method):
    the same FloatingHand fields as "surface", a shorter solve, no coupled pass (reported instead)."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver

    clip = load_hoi_clip("grab:s1/mug_pass_1@132-794", max_frames=30)
    solver = FloatingHandSolver(object_parts=str(PARTS_DIRS["grab"]))
    surf, kp = solver.solve(clip, "right", "surface"), solver.solve(clip, "right", "keypoints")
    assert kp.preset == "keypoints" and kp.joint_names == surf.joint_names
    for f in ("q", "fingers", "palm_world", "part_index", "palm_in_part"):
        a, b = getattr(surf, f), getattr(kp, f)
        assert a.shape == b.shape and np.all(np.isfinite(b)), f
    assert np.allclose(clip.part_poses()[:, 0] @ kp.palm_in_part, kp.palm_world, atol=1e-9)
    assert np.isfinite(kp.fps) and kp.fps > 0 and set(kp.timing) and isinstance(kp.diagnostics, dict)
    assert 0 < kp.solve_s < surf.solve_s
    pair = solver.solve_pair(clip, "keypoints", couple="auto")
    for h in pair.values():
        assert h.diagnostics["coupled"] == "not available for keypoints" and "hand_hand_max_mm" in h.diagnostics
    with pytest.raises(ValueError, match="not available for 'keypoints'"):
        solver.couple(clip, {s: h.q for s, h in pair.items()}, "keypoints")
    with pytest.raises(ValueError, match="convex parts"):
        FloatingHandSolver().solve(clip, "right", "keypoints")


@NEEDS_GRAB_PARTS
@pytest.mark.skipif(
    not (DATA_DIR / "raw_datasets" / "dexterous" / "grab" / "s1" / "cup_drink_1.npz").is_file(),
    reason="GRAB s1 is not available",
)
def test_floating_hand_surface_idle_hand():
    """tasks/hoi/floating.py preset "surface" (the "surface hands" HOI ablation) on a hand that never comes
    near the object (cup_drink_1's left hand): the surface polish skips every frame as far
    (surface_skip_far_mm) and the solve keeps the trajectory instead of failing when the
    information-weighted polish selects no frame."""
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver

    clip = load_hoi_clip("grab:s1/cup_drink_1@132-1018", max_frames=20)
    fh = FloatingHandSolver(object_parts=str(PARTS_DIRS["grab"])).solve(clip, "left", "surface")
    assert fh.q.shape == (clip.num_frames, 6 + len(fh.joint_names)) and np.all(np.isfinite(fh.q))
    polish = fh.diagnostics["surface_polish"]
    assert polish["skipped_far_frac"] == 1.0
    assert polish["depth_mm_max_before"] == polish["depth_mm_max_after"] == 0.0


def test_floating_hand_overlap():
    """eval/hoi.py floating_hand_overlap: two floating hands at the same palm pose overlap deeply,
    one metre apart they do not (the evaluator's hand-hand pairs, mj_geomDistance)."""
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.hoi import build_context, floating_hand_overlap

    ctx = build_context()
    n = len(ctx.hand_robot.joint_names)
    T = 3
    fingers = {s: np.zeros((T, n)) for s in ("right", "left")}
    palm = np.repeat(np.eye(4)[None], T, 0)
    far = palm.copy()
    far[:, 0, 3] = 1.0
    assert floating_hand_overlap(ctx, {"right": palm, "left": palm}, fingers).min() > 0.01
    assert floating_hand_overlap(ctx, {"right": palm, "left": far}, fingers).max() == 0.0


def test_f1_human_contact_cache_retains_both_sides():
    trimesh = pytest.importorskip("trimesh")
    from types import SimpleNamespace
    from extreme_motion_retargeting.eval.hoi import _contact_f1, _human_contact_sets

    obj_mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.02)
    hand_mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.015)
    T = 4
    poses = np.repeat(np.eye(4)[None], T, 0)
    hv = np.repeat(np.asarray(hand_mesh.vertices, dtype=np.float64)[None], T, 0)
    hv[:, :, 0] += 0.036
    hf = np.asarray(hand_mesh.faces, dtype=np.int64)
    parts = np.ones(len(hand_mesh.vertices), dtype=int)
    ctx = SimpleNamespace(mano_parts=parts, sample_parts=parts, extra={})

    def make_clip(mirrored: bool):
        ep = SimpleNamespace(
            object_mesh=obj_mesh,
            object_poses=poses,
            object_bodies=None,
            num_frames=T,
            meta={"sequence": "synthetic/sphere_hold", "mirrored": mirrored},
        )
        hand = SimpleNamespace(vertices=hv, faces=hf, num_frames=T)
        return SimpleNamespace(episode=ep, hand=hand)

    right_clip, left_clip = make_clip(False), make_clip(True)
    sets_r, area_r = _human_contact_sets(ctx, right_clip, 0.005)
    sets_l, _ = _human_contact_sets(ctx, left_clip, 0.005)
    f1_entries = [k for k in ctx.extra if isinstance(k, tuple) and k[0] == "f1_human"]
    assert len(f1_entries) == 2
    assert len(sets_r) == T and any(sets_r) and area_r.sum() == pytest.approx(obj_mesh.area, rel=1e-5)
    assert sets_r == sets_l
    f1_perfect = _contact_f1(ctx, right_clip, hv, 0.005)
    assert f1_perfect is not None and f1_perfect > 0.3
    assert _contact_f1(ctx, right_clip, hv + 1.0, 0.005) == 0.0


def test_mj_frames_culling_matches_brute_force_on_a_rotated_object():
    """_eval_mj_frames' bounding-sphere culling gives every sample's exact SDF minimum when the object is rotated
    (a transposed object rotation once reported 15 mm hand penetration where the samples had 3 mm)."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("mujoco")
    from extreme_motion_retargeting.eval.hoi import ObjectSDF, _eval_mj_frames, build_context

    ctx = build_context()
    mj, d = ctx.mj, ctx.mj.data
    box = trimesh.creation.box(extents=(0.25, 0.04, 0.04))
    sdf = ObjectSDF.build(np.asarray(box.vertices), np.asarray(box.faces), cavity=False, cache=False)
    T = 12
    q = np.zeros((T, 7 + len(mj.joint_names)))
    q[:, 2], q[:, 3] = 0.8, 1.0
    mj.set_qpos(q[0, :3], q[0, 3:7], q[0, 7:])
    palm = d.xpos[ctx.palm_body["right"]].copy()
    P = np.tile(np.eye(4), (T, 1, 1))
    P[:, :3, :3] = Rotation.random(T, random_state=4).as_matrix()
    P[:, :3, 3] = palm + np.random.default_rng(3).uniform(-0.08, 0.08, (T, 3))
    res = _eval_mj_frames(q, P[:, None], 1.0, [sdf], {"right": [sdf], "left": [sdf]}, None, None, None, ctx)
    kind = ctx.sample_kind
    gid = ctx.samples_geom
    loc = ctx.samples_local
    for t in range(T):
        mj.set_qpos(q[t, :3], q[t, 3:7], q[t, 7:])
        X = np.einsum("nij,nj->ni", d.geom_xmat[gid].reshape(-1, 3, 3), loc) + d.geom_xpos[gid]
        sd = sdf((X - P[t, :3, 3]) @ P[t, :3, :3])
        for k in range(2):
            assert res["hand_min_filled"][t, k, 0] == pytest.approx(sd[kind == 1 + k].min(), abs=1e-9)
        assert res["body_obj"][t] == pytest.approx(max(0.0, -sd[(kind == 0) | (kind == 3)].min()), abs=1e-9)


def test_eval_mesh_memo_key_includes_the_faces():
    """The evaluator's in-process mesh memos are keyed on the full vertices and faces: a re-triangulated or
    winding-flipped mesh with the same vertices gets its own entry."""
    from types import SimpleNamespace

    from extreme_motion_retargeting.eval.hoi import _mesh_digest

    v = np.random.default_rng(0).standard_normal((200, 3))
    f = np.random.default_rng(1).integers(0, 200, size=(300, 3))
    key = _mesh_digest([SimpleNamespace(vertices=v, faces=f)])
    assert key == _mesh_digest([SimpleNamespace(vertices=v.copy(), faces=f.copy())])
    assert key != _mesh_digest([SimpleNamespace(vertices=v, faces=f[:, ::-1])])  # winding flipped
    g = f.copy()
    g[7] = g[8]  # one face changed, off any stride
    assert key != _mesh_digest([SimpleNamespace(vertices=v, faces=g)])
