"""Tests for atomic output persistence and checkpoint/resume protection across offline retargeting CLIs."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from emr import paths
from emr.eval.formats import RetargetResult
from emr.eval.grab_bench import load_clip
from emr.io import atomic_savez, atomic_write_bytes, atomic_write_json, atomic_write_text, is_valid_npz
from emr.tasks.hoi.types import HOIResult
from emr.tasks.locomotion.result import LocomotionResult
from emr.tasks.parkour.config import load_parkour_config
from emr.tasks.parkour.result import ParkourResult


def _load_script(rel: str, name: str):
    path = paths.REPO_ROOT / rel
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dummy_loco_result(
    *,
    robot: str = "unitree_g1",
    frames: int = 12,
    self_collision: bool = True,
    floor_constraint: bool = True,
    config: str = "locomotion/soma_to_unitree_g1.json",
    spheres: str = "default",
    extra_meta: dict[str, Any] | None = None,
) -> LocomotionResult:
    q = np.zeros((frames, 10), dtype=np.float64)
    q[:, 3] = 1.0
    meta: dict[str, Any] = {
        "human_model": "soma",
        "config": config,
        "robot_config": "robots/unitree_g1.json",
        "spheres": spheres,
        "self_collision": self_collision,
        "floor_constraint": floor_constraint,
        "clip_params": {"leg_scale": 0.85, "upper_scale": 0.9},
    }
    if extra_meta:
        meta.update(extra_meta)
    return LocomotionResult(
        robot=robot,
        fps=30.0,
        q=q,
        joint_names=["j0", "j1", "j2"],
        root_link="pelvis",
        timing={"batch_index": 0.0, "batch_solve_s": 0.05, "batch_compile_s": 0.01},
        meta=meta,
    )


def _dummy_parkour_result(
    *,
    robot: str = "unitree_g1",
    frames: int = 16,
    config: str | None = None,
    self_collision: bool = True,
    terrain_scale_mode: str = "leg",
    refine: dict[str, Any] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> ParkourResult:
    cfg = load_parkour_config("parc", robot)
    q = np.zeros((frames, 10), dtype=np.float64)
    q[:, 3] = 1.0
    meta: dict[str, Any] = {
        "task": "parkour",
        "config": config or cfg.path,
        "self_collision": self_collision,
        "terrain_scale": 0.8,
        "terrain_scale_mode": terrain_scale_mode,
        "human_meta": {"task": "PKO001"},
        "human_contact_frames": {"left_foot": 8, "right_foot": 8},
        "convergence": {"violation_max_mm": 0.0},
        "anchor_stats": {"total": 2},
        "refine": refine if refine is not None else {"enabled": True, "method": "direct_traj_opt"},
    }
    if extra_meta:
        meta.update(extra_meta)
    return ParkourResult(
        robot=robot,
        fps=30.0,
        q=q,
        joint_names=["j0", "j1", "j2"],
        root_link="pelvis",
        timing={"solve_s": 0.05, "refine_s": 0.0, "compile_s": 0.01, "prepare_s": 0.01},
        meta=meta,
    )


# --------------------------------------------------------------------------- emr.io


def test_emr_io_has_no_heavy_imports():
    code = "import sys, emr.io; print(int('torch' in sys.modules), int('jax' in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "0"]


def test_atomic_writes_and_failure_preservation(tmp_path, monkeypatch):
    target = tmp_path / "sub" / "data.json"
    atomic_write_json(target, {"v": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert list(target.parent.iterdir()) == [target]

    # Simulate failure mid-write: original target stays untouched and temp file is cleaned up.
    def boom(*_a, **_kw):
        raise OSError("simulated disk full")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError, match="simulated disk full"):
        atomic_write_text(target, '{"v": 2}\n')
    assert json.loads(target.read_text(encoding="utf-8")) == {"v": 1}
    assert list(target.parent.iterdir()) == [target]

    npz_path = tmp_path / "sub" / "clip.npz"
    monkeypatch.undo()
    atomic_savez(npz_path, compressed=True, q=np.arange(6, dtype=np.float64))
    assert is_valid_npz(npz_path, required_keys=("q",))
    assert not is_valid_npz(npz_path, required_keys=("q", "missing"))

    # Overwriting failure keeps prior archive intact.
    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError, match="simulated disk full"):
        atomic_savez(npz_path, q=np.ones(3))
    monkeypatch.undo()
    with np.load(npz_path) as d:
        np.testing.assert_array_equal(d["q"], np.arange(6, dtype=np.float64))
    assert sorted(p.name for p in npz_path.parent.iterdir()) == ["clip.npz", "data.json"]


def test_atomic_savez_appends_npz_suffix_and_is_valid_npz_rejects_corrupt(tmp_path):
    written = atomic_savez(tmp_path / "no_suffix", x=np.array([1, 2, 3]))
    assert written == tmp_path / "no_suffix.npz"
    assert is_valid_npz(written, required_keys=("x",))

    empty = tmp_path / "empty.npz"
    empty.write_bytes(b"")
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"PK\x03\x04truncated")
    assert not is_valid_npz(tmp_path / "nonexistent.npz")
    assert not is_valid_npz(empty)
    assert not is_valid_npz(corrupt, required_keys=("q",))


def test_result_save_methods_are_atomic_and_clean(tmp_path):
    loco = _dummy_loco_result()
    loco_p = loco.save(tmp_path / "loco.npz")
    assert LocomotionResult.load(loco_p).num_frames == loco.num_frames

    pk = _dummy_parkour_result()
    pk_p = pk.save(tmp_path / "pk.npz")
    assert ParkourResult.load(pk_p).num_frames == pk.num_frames

    hoi = HOIResult(
        robot="unitree_g1_sharpa_wave",
        method="hand_first",
        clip="c1",
        fps=30.0,
        q=np.zeros((4, 10)),
        joint_names=["j0", "j1", "j2"],
        object_poses=np.repeat(np.eye(4)[None], 4, axis=0),
        frames=np.arange(4, dtype=np.int64),
        part_poses=np.zeros((4, 0, 4, 4)),
        part_names=[],
        timing={"solve_s": 0.1, "frames": 4},
        meta={},
    )
    hoi_p = hoi.save(tmp_path / "hoi")
    assert HOIResult.load(hoi_p).clip == "c1"

    qpos = np.zeros((3, 9), dtype=np.float64)
    qpos[:, 3] = 1.0
    shared = RetargetResult("emr", "unitree_g1", 30.0, qpos, ["j0", "j1"], "pelvis", "clips/a.npz")
    shared_p = shared.save(tmp_path / "shared.npz")
    assert RetargetResult.load(shared_p).num_frames == 3

    # No leftover temporary files anywhere under tmp_path.
    assert not list(tmp_path.rglob("*.tmp*"))


# --------------------------------------------------------------------------- locomotion.py


def test_locomotion_try_resume_checks_integrity_and_settings(tmp_path):
    mod = _load_script("scripts/retarget/locomotion.py", "retarget_locomotion_mod")
    args = mod.parse_args(["--robot", "unitree_g1", "--motion", "dummy.npz"])
    p = tmp_path / "walk.npz"

    assert mod._try_resume_locomotion(p, args, None) == (None, None)

    p.write_bytes(b"")
    res, reason = mod._try_resume_locomotion(p, args, None)
    assert res is None and reason is not None and "corrupt" in reason

    p.write_bytes(b"corrupted bytes")
    res, reason = mod._try_resume_locomotion(p, args, None)
    assert res is None and reason is not None and "corrupt" in reason

    good = _dummy_loco_result()
    good.save(p)
    res, reason = mod._try_resume_locomotion(p, args, None)
    assert res is not None and reason is None

    # Non-finite q must be rejected.
    bad_q = _dummy_loco_result()
    bad_q.q[0, 0] = np.nan
    bad_q.save(p)
    res, reason = mod._try_resume_locomotion(p, args, None)
    assert res is None and reason is not None and "non-finite" in reason

    good.save(p)
    # Robot mismatch
    res, reason = mod._try_resume_locomotion(p, mod.parse_args(["--robot", "unitree_h2", "--motion", "d"]), None)
    assert res is None and reason is not None and "robot" in reason
    # self-collision mismatch
    res, reason = mod._try_resume_locomotion(
        p, mod.parse_args(["--robot", "unitree_g1", "--no-self-collision", "--motion", "d"]), None
    )
    assert res is None and reason is not None and "self_collision" in reason
    # floor mismatch (--no-floor on a floor-constrained output)
    res, reason = mod._try_resume_locomotion(
        p, mod.parse_args(["--robot", "unitree_g1", "--no-floor", "--motion", "d"]), None
    )
    assert res is None and reason is not None and "floor" in reason
    # floor mismatch (default floor on a --no-floor output)
    _dummy_loco_result(floor_constraint=False).save(p)
    res, reason = mod._try_resume_locomotion(p, args, None)
    assert res is None and reason is not None and "floor" in reason

    good.save(p)
    # smooth-output & window-repair & max-frames mismatches
    res, reason = mod._try_resume_locomotion(
        p, mod.parse_args(["--robot", "unitree_g1", "--smooth-output", "--motion", "d"]), None
    )
    assert res is None and reason is not None and "smooth" in reason
    res, reason = mod._try_resume_locomotion(
        p, mod.parse_args(["--robot", "unitree_g1", "--window-repair", "--motion", "d"]), None
    )
    assert res is None and reason is not None and "window-repair" in reason
    res, reason = mod._try_resume_locomotion(
        p, mod.parse_args(["--robot", "unitree_g1", "--max-frames", "5", "--motion", "d"]), None
    )
    assert res is None and reason is not None and "max-frames" in reason


def test_locomotion_chunked_resume_crash_recovery_and_overwrite(tmp_path, monkeypatch):
    mod = _load_script("scripts/retarget/locomotion.py", "retarget_locomotion_e2e")
    motion_dir = tmp_path / "motions"
    motion_dir.mkdir()
    out_dir = tmp_path / "out"
    clip_names = [f"clip_{i}" for i in range(5)]
    for name in clip_names:
        (motion_dir / f"{name}.npz").write_bytes(b"placeholder")

    loaded: list[str] = []
    solved: list[str] = []
    eng_builds = 0
    fail_on_chunk = {"trigger": True}

    class _FakeMotion:
        def __init__(self, name: str, num_frames: int = 10):
            self.name = name
            self.human_model = "soma"
            self.num_frames = num_frames
            self.fps = 30.0

        def slice(self, start: int, stop: int | None):
            return _FakeMotion(self.name, min(self.num_frames, (stop or self.num_frames) - start))

    def fake_load_motion_npz(path: Path, model_dir=None):
        loaded.append(path.stem)
        return _FakeMotion(path.stem)

    class _FakeRetargeter:
        def __init__(self, robot, config=None, *, human_model="soma", self_collision=True, spheres=None, floor=None):
            nonlocal eng_builds
            eng_builds += 1
            self.robot = robot
            self.self_collision = self_collision
            self.floor = True if floor is None else bool(floor)
            self.config = types.SimpleNamespace(path="locomotion/soma_to_unitree_g1.json", human_model=human_model)
            self.model = types.SimpleNamespace(spheres=spheres or "default")

        def retarget_many(self, motions, devices=1, bucket=None):
            if fail_on_chunk["trigger"] and any(m.name == "clip_2" for m in motions):
                fail_on_chunk["trigger"] = False
                raise RuntimeError("simulated interruption on chunk 2")
            out = []
            for m in motions:
                solved.append(m.name)
                out.append(
                    _dummy_loco_result(
                        robot=self.robot,
                        frames=m.num_frames,
                        self_collision=self.self_collision,
                        floor_constraint=self.floor,
                        config=self.config.path,
                        spheres=self.model.spheres,
                    )
                )
            return out

        def sanity(self, q):
            return {
                "root_z_median": 0.78,
                "sphere_bottom_min": 0.0,
                "limit_violation_config": 0.0,
                "nonfinite": 0,
            }

    import emr.human.soma as soma_mod
    import emr.solvers as solvers_mod
    import emr.tasks.locomotion.engine as loco_engine_mod

    monkeypatch.setattr(solvers_mod, "configure_jax_env", lambda *a, **kw: None)
    monkeypatch.setattr(solvers_mod, "set_cpu_device_count", lambda n: n)
    monkeypatch.setattr(soma_mod, "load_motion_npz", fake_load_motion_npz)
    monkeypatch.setattr(loco_engine_mod, "LocomotionRetargeter", _FakeRetargeter)

    base_argv = ["--robot", "unitree_g1", "--motion", str(motion_dir), "--out-dir", str(out_dir), "--chunk-size", "2"]

    # 1. First run crashes on chunk 2: chunk 1 (clip_0, clip_1) must already be saved atomically!
    with pytest.raises(RuntimeError, match="simulated interruption"):
        mod.main(base_argv)
    assert sorted(p.name for p in out_dir.glob("*.npz")) == ["clip_0.npz", "clip_1.npz"]
    partial_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(partial_summary["clips"]) == ["clip_0", "clip_1"]

    # 2. Resume run: clip_0 & clip_1 skipped WITHOUT loading or solving; clip_2..4 solved!
    loaded.clear()
    solved.clear()
    assert mod.main(base_argv) == 0
    assert loaded == ["clip_2", "clip_3", "clip_4"]
    assert solved == ["clip_2", "clip_3", "clip_4"]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(summary["clips"]) == clip_names
    assert summary["resumed_clips"] == 2 and summary["solved_clips"] == 3

    # 3. Third run: all 5 clips exist -> exits cleanly without constructing retargeter or loading clips!
    loaded.clear()
    solved.clear()
    builds_before = eng_builds
    assert mod.main(base_argv) == 0
    assert loaded == [] and solved == [] and eng_builds == builds_before

    # 4. Corrupt one file on disk -> only that clip is re-solved!
    (out_dir / "clip_2.npz").write_bytes(b"truncated")
    assert mod.main(base_argv) == 0
    assert loaded == ["clip_2"] and solved == ["clip_2"]

    # 5. --overwrite forces all 5 clips to re-solve!
    loaded.clear()
    solved.clear()
    assert mod.main([*base_argv, "--overwrite"]) == 0
    assert loaded == clip_names and solved == clip_names


# --------------------------------------------------------------------------- parkour.py


def test_parkour_resume_corrupt_recovery_and_overwrite(tmp_path, monkeypatch):
    mod = _load_script("scripts/retarget/parkour.py", "retarget_parkour_e2e")
    out_dir = tmp_path / "pk_out"
    out_dir.mkdir()
    names = ["c0", "c1", "c2"]

    # Pre-populate c0 (valid) and c1 (corrupt); c2 missing.
    r0 = _dummy_parkour_result()
    r0.save(out_dir / "c0.npz")
    (out_dir / "c1.npz").write_bytes(b"corrupt")

    # Verify _try_resume_parkour catches solver/slice option mismatches too.
    cfg = load_parkour_config("parc", "unitree_g1")
    assert mod._try_resume_parkour(out_dir / "c0.npz", mod.parse_args(["--robot", "unitree_g1"]), cfg)[0] is not None
    assert (
        mod._try_resume_parkour(out_dir / "c0.npz", mod.parse_args(["--robot", "unitree_g1", "--no-direct"]), cfg)[0]
        is None
    )
    assert (
        mod._try_resume_parkour(out_dir / "c0.npz", mod.parse_args(["--robot", "unitree_g1", "--no-refine"]), cfg)[0]
        is None
    )
    assert (
        mod._try_resume_parkour(
            out_dir / "c0.npz", mod.parse_args(["--robot", "unitree_g1", "--terrain-scale", "1.0"]), cfg
        )[0]
        is None
    )

    worker_calls: list[tuple[list[str], list[str]]] = []

    def fake_worker(args, pending, out_dir_str, eval_only=None):
        worker_calls.append((list(pending), list(eval_only or [])))
        rows = []
        for n in pending:
            r = _dummy_parkour_result(robot=args.robot)
            r.save(Path(out_dir_str) / f"{n}.npz")
            rows.append(mod._row_from_result(n, r, task_name="PKO001"))
        return rows

    monkeypatch.setattr(mod, "_select", lambda _args: list(names))
    monkeypatch.setattr(mod, "_worker", fake_worker)

    argv = ["--robot", "unitree_g1", "--clips", *names, "--out-dir", str(out_dir)]
    assert mod.main(argv) == 0
    # c0 skipped, c1 (corrupt) + c2 (missing) dispatched to worker.
    assert worker_calls == [(["c1", "c2"], [])]
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert list(summary["clips"]) == names
    assert summary["resumed_clips"] == 1 and summary["solved_clips"] == 2

    # Second run: all 3 clips exist -> worker not called at all!
    worker_calls.clear()
    assert mod.main(argv) == 0
    assert worker_calls == []

    # --overwrite dispatches all 3 clips!
    assert mod.main([*argv, "--overwrite"]) == 0
    assert worker_calls == [(names, [])]


# --------------------------------------------------------------------------- hoi.py & dexterous.py


def test_hoi_resume_validates_npz_and_json_integrity(tmp_path):
    mod = _load_script("scripts/retarget/hoi.py", "retarget_hoi_mod")
    hoi = HOIResult(
        robot="unitree_g1_sharpa_wave",
        method="hand_first",
        clip="grab_s1_mug",
        fps=30.0,
        q=np.zeros((5, 10)),
        joint_names=["j0", "j1", "j2"],
        object_poses=np.repeat(np.eye(4)[None], 5, axis=0),
        frames=np.arange(5, dtype=np.int64),
        part_poses=np.zeros((5, 0, 4, 4)),
        part_names=[],
        timing={"solve_s": 0.2, "frames": 5},
        meta={},
    )
    hoi.save(tmp_path)
    info, reason = mod._load_resumable_hoi(tmp_path, "grab_s1_mug")
    assert info is not None and reason is None

    # Corrupt .npz while .json stays valid -> must NOT be skipped!
    (tmp_path / "grab_s1_mug.npz").write_bytes(b"corrupted")
    info, reason = mod._load_resumable_hoi(tmp_path, "grab_s1_mug")
    assert info is None and reason is not None and ".npz" in reason

    # Restore valid .npz, corrupt .json -> must NOT be skipped!
    hoi.save(tmp_path)
    (tmp_path / "grab_s1_mug.json").write_text("{broken", encoding="utf-8")
    info, reason = mod._load_resumable_hoi(tmp_path, "grab_s1_mug")
    assert info is None and reason is not None and ".json" in reason


def test_dexterous_overwrite_alias_and_corrupt_npz_recovery(tmp_path):
    mod = _load_script("scripts/retarget/dexterous.py", "retarget_dexterous_mod")
    assert mod.parse_args(["--overwrite"]).no_resume is True
    assert mod.parse_args(["--no-resume"]).no_resume is True
    assert mod.parse_args([]).no_resume is False

    # load_clip must return None (not crash with BadZipFile) when .npz is truncated.
    atomic_write_json(
        tmp_path / "s1_mug.json",
        {"settings_key": "k1", "methods": {"contact_frax": {}}, "hand_template": "subject"},
    )
    (tmp_path / "s1_mug.npz").write_bytes(b"PK\x03\x04broken")
    assert load_clip(tmp_path, "s1_mug", "k1", ["contact_frax"], "subject") is None
    atomic_write_bytes(tmp_path / "s1_mug.npz", b"")
    assert load_clip(tmp_path, "s1_mug", "k1", ["contact_frax"], "subject") is None
