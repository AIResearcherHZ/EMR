"""Tests for scripts/tools/profile_hoi.py: CLI parsing, relative-path checks, cache reset and budget logic."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

from extreme_motion_retargeting import paths


def _load_harness():
    script = paths.REPO_ROOT / "scripts" / "tools" / "profile_hoi.py"
    spec = importlib.util.spec_from_file_location("profile_hoi", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_args_and_method_config(monkeypatch):
    for var in ("EMR_GRAB_PARTS_DIR", "EMR_ARCTIC_PARTS_DIR", "EMR_HUMOTO_PARTS_DIR"):
        monkeypatch.delenv(var, raising=False)
    mod = _load_harness()
    args = mod.parse_args(
        [
            "--clips",
            "hoi_smoke6",
            "--method",
            "hand_first",
            "--set",
            "smooth_iters=2",
            "head_relation=False",
            "sigma_rot=None",
            "--warmup",
            "1",
            "--repeats",
            "3",
            "--budget-pct",
            "5.0",
        ]
    )
    assert args.clips == ["hoi_smoke6"]
    assert args.warmup == 1 and args.repeats == 3 and args.deep_profile is True
    cfg = mod.parse_method_config(args)
    assert cfg == {"smooth_iters": 2, "head_relation": False, "sigma_rot": None}


def test_reset_clip_runtime_caches():
    mod = _load_harness()
    part = SimpleNamespace(_hull_points=[1, 2], _vertex_tree="tree", _head_hull="hull", keep_me=42)
    clip = SimpleNamespace(parts=[part])
    mod.reset_clip_runtime_caches(clip)
    assert "_hull_points" not in part.__dict__
    assert "_vertex_tree" not in part.__dict__
    assert "_head_hull" not in part.__dict__
    assert part.keep_me == 42


def test_substage_recorder_accumulates_wall_and_calls():
    mod = _load_harness()
    rec = mod.SubstageRecorder()
    with rec.section("stage.a"):
        pass
    rec.add_span("stage.b", wall=0.125, cpu=0.120, calls=2)
    snap = rec.snapshot()
    assert snap["calls"]["stage.a"] == 1
    assert snap["calls"]["stage.b"] == 2
    assert snap["wall_s"]["stage.b"] == pytest.approx(0.125)
    assert snap["cpu_s"]["stage.b"] == pytest.approx(0.120)


def test_compare_against_baseline_enforces_5pct_budget_and_gates():
    mod = _load_harness()
    baseline = {
        "timing": {"median_solve_s": 20.0, "median_wall_s": 25.0, "median_cpu_s": 24.5},
        "eval": {
            "summary": {
                "hands_contact5_p2": 80.0,
                "hands_within10": 98.0,
                "acc_rms": 1.50,
                "dir_limb_mean": 10.0,
                "limit_viol_frames": 0,
                "jump_frames": 0,
                "obj_rest_moved_frames": 0,
                "floor_frames_gt10": 0,
            },
            "per_clip": [
                {"clip": "c1", "gates": {"contact": True, "hand_object_pen": True}},
            ],
        },
    }
    # Passing candidate: 7.5x faster, <= 5% metric change, all gates held.
    cand_ok_summary = {
        "hands_contact5_p2": 77.0,  # -3.75% (within 5% drop: bound 76.0)
        "hands_within10": 96.5,  # -1.53% (within 5% drop: bound 93.1)
        "acc_rms": 1.56,  # +4.0% (within 5% rise: bound 1.575)
        "dir_limb_mean": 10.4,  # +4.0% (within 5% rise: bound 10.5)
        "limit_viol_frames": 0,
        "jump_frames": 0,
        "obj_rest_moved_frames": 0,
        "floor_frames_gt10": 0,
    }
    cand_ok_rows = [{"clip": "c1", "gates": {"contact": True, "hand_object_pen": True}}]
    cand_timing = {"median_solve_s": 2.5, "median_wall_s": 3.1, "median_cpu_s": 3.05}

    ok = mod.compare_against_baseline(cand_ok_summary, cand_ok_rows, cand_timing, baseline, 5.0)
    assert ok["passed"] is True
    assert ok["solve_speedup_x"] == pytest.approx(8.0)
    assert not ok["failed_metrics"] and not ok["gate_regressions"]

    # Failing candidate: > 5% drop in Contact@5/P2 and a gate regression.
    cand_bad_summary = {**cand_ok_summary, "hands_contact5_p2": 74.0}
    cand_bad_rows = [{"clip": "c1", "gates": {"contact": True, "hand_object_pen": False}}]
    bad = mod.compare_against_baseline(cand_bad_summary, cand_bad_rows, cand_timing, baseline, 5.0)
    assert bad["passed"] is False
    assert "hands_contact5_p2" in bad["failed_metrics"]
    assert len(bad["gate_regressions"]) == 1


def test_parse_args_arch_b_and_wrist_bound_flag(monkeypatch):
    for var in ("EMR_GRAB_PARTS_DIR", "EMR_ARCTIC_PARTS_DIR", "EMR_HUMOTO_PARTS_DIR"):
        monkeypatch.delenv(var, raising=False)
    mod = _load_harness()
    args = mod.parse_args(
        [
            "--method",
            "arch_b",
            "--clips",
            "hoi_h2_batch8",
            "--robot",
            "unitree_h2_sharpa_wave",
            "--no-wrist-bound",
            "--set",
            "refit=false",
            "refit_mm=4.5",
        ]
    )
    assert args.method == "arch_b" and args.clips == ["hoi_h2_batch8"] and args.wrist_bound is False
    assert mod.parse_method_config(args) == {"refit": False, "refit_mm": 4.5}
    assert mod.parse_args([]).wrist_bound is True


def test_instrumenter_skips_other_methods():
    mod = _load_harness()
    rec = mod.SubstageRecorder()
    with mod.instrumenter(SimpleNamespace(body=object()), rec):
        pass
    assert rec.snapshot()["calls"] == {}


def _report(stage_s: dict, wrist: dict | None) -> dict:
    timing = {
        "median_cpu_residency_pct": 99.0,
        "total_frames": 100,
        "median_solve_s": 1.0,
        "min_solve_s": 0.9,
        "max_solve_s": 1.1,
        "median_solve_fps": 100.0,
        "median_wall_s": 2.0,
        "min_wall_s": 1.9,
        "max_wall_s": 2.1,
        "median_wall_fps": 50.0,
        "median_cpu_s": 2.0,
        "min_cpu_s": 1.9,
        "max_cpu_s": 2.1,
        "median_cpu_fps": 50.0,
        "median_steady_compile_s": 0.0,
    }
    env = {
        "cpu_model": "cpu",
        "pinned_core": 7,
        "core_tier": "P-core",
        "cpu_count": 20,
        "loadavg_start": [0.0],
        "loadavg_end": [0.0],
        "peak_rss_gb": 1.0,
        "peak_maps": 1,
        "map_limit": 2,
    }
    clip = {
        "clip": "s1_x_1",
        "frames": 100,
        "tags": ["rigid"],
        "solve_s": 1.0,
        "solve_fps": 100.0,
        "wall_s": 2.0,
        "cpu_s": 2.0,
        "stage_s": stage_s,
    }
    return {
        "method": "arch_b",
        "robot": "unitree_h2_sharpa_wave",
        "environment": env,
        "timing": timing,
        "clips": ["x"],
        "warmup_passes": 1,
        "repeats": 1,
        "error_count": 0,
        "work_checksum": 1.0,
        "per_clip_timing": [clip],
        "substages": None,
        "eval": None,
        "comparison": None,
        "warmup": None,
        "wrist_bound": wrist,
        "baseline_wrist_bound": None
        if wrist is None
        else {"hand_frames": 10, "outside_box_pct": 14.0, "at_limit_pct": 11.5, "forearm_dev_deg": 20.75},
    }


def test_markdown_stage_columns_and_wrist_bound():
    mod = _load_harness()
    stage_s = {"scene_solve_s": 0.01, "hand_solve_s": 0.3, "body_solve_s": 0.6, "refit_solve_s": 0.09, "solve_s": 1.0}
    row = {"hand_frames": 10, "outside_box_pct": 5.0, "at_limit_pct": 4.0, "forearm_dev_deg": 18.5}
    md = mod.format_markdown_report(_report(stage_s, {**row, "per_clip": {"s1_x_1": row}}))
    head = next(line for line in md.splitlines() if line.startswith("| Clip | Frames"))
    assert head.endswith("| scene | hands | body_solve | refit |") and "R-hand" not in head
    assert "| `s1_x_1` | 100 | rigid | 1.000 | 100.0 | 2.000 | 2.000 | 0.010 | 0.300 | 0.600 | 0.090 |" in md
    assert "## Wrist-Bound Diagnostic" in md and "| **all** | 10 | 5.00 | 4.00 | 18.50 |" in md
    assert "| baseline, all | 10 | 14.00 | 11.50 | 20.75 |" in md
    assert "Wrist-Bound" not in mod.format_markdown_report(_report(stage_s, None))
