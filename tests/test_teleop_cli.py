"""Tests for streaming teleoperation CLIs, synthetic stream generators, and teleop docs."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from emr import paths
from emr.datasets.grab import MIRROR_X
from emr.human.hand import palm_frames_from_keypoints
from emr.tasks.locomotion.result import LocomotionResult
from emr.tasks.teleop import (
    SHIPPED_DEXTEROUS_ROBOTS,
    SHIPPED_LOCOMOTION_ROBOTS,
    CalibrationData,
    DexterousStepResult,
    FivePointFrame,
    FullBodyFrame,
    HandTeleopFrame,
    LatencyStats,
    LocomotionStepResult,
    Pose,
)

LOCO_SCRIPT = paths.REPO_ROOT / "scripts" / "teleop" / "locomotion.py"
DEX_SCRIPT = paths.REPO_ROOT / "scripts" / "teleop" / "dexterous.py"
LOCO_SOLVER_FILE = paths.PACKAGE_DIR / "tasks" / "teleop" / "locomotion.py"
DEX_SOLVER_FILE = paths.PACKAGE_DIR / "tasks" / "teleop" / "dexterous.py"


def _load_script_module(name: str, script_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


loco_cli = _load_script_module("teleop_locomotion_cli", LOCO_SCRIPT)
dex_cli = _load_script_module("teleop_dexterous_cli", DEX_SCRIPT)


def test_locomotion_cli_parse_args_and_config_builders() -> None:
    args = loco_cli.parse_args(
        [
            "--synthetic",
            "--robot",
            "booster_k1",
            "--mode",
            "five_point",
            "--omit-root-pos",
            "--ee-pos-weight",
            "240.0",
            "--ee-rot-weight",
            "90.0",
            "--substeps",
            "4",
            "--gain",
            "50.0",
            "--fps",
            "50.0",
            "--max-frames",
            "12",
            "--compare-offline",
        ]
    )
    assert args.robot == "booster_k1"
    assert args.mode == "five_point"
    assert args.omit_root_pos is True
    assert args.compare_offline is True
    assert args.substeps == 4
    assert args.max_frames == 12

    for robot in SHIPPED_LOCOMOTION_ROBOTS:
        for mode in ("five_point", "four_point"):
            r_args = loco_cli.parse_args(["--synthetic", "--robot", robot, "--mode", mode])
            cfg = loco_cli.build_teleop_config(r_args, "smplx")
            off = loco_cli.build_offline_weights_config(cfg)
            assert cfg.robot == robot and off.robot == robot
            assert cfg.nullspace_posture is True and off.nullspace_posture is False
            assert len(cfg.frames_by_role("left_hand")) >= 1
            assert len(cfg.frames_by_role("right_hand")) >= 1
            if mode == "four_point":
                assert len(cfg.frames_by_role("chest")) == 0
                assert len(off.frames_by_role("chest")) == 0

    with pytest.raises(SystemExit):
        loco_cli.parse_args([])
    with pytest.raises(SystemExit):
        loco_cli.parse_args(["--synthetic", "--mode", "full", "--omit-root-pos"])
    with pytest.raises(SystemExit):
        loco_cli.parse_args(["--synthetic", "--motion", "foo.npz"])
    with pytest.raises(SystemExit):
        loco_cli.parse_args(["--synthetic", "--max-frames", "0"])


def test_dexterous_cli_parse_args_and_config_builders() -> None:
    args = dex_cli.parse_args(
        [
            "--synthetic",
            "--robot",
            "unitree_dex5",
            "--side",
            "left",
            "--bimanual",
            "--max-frames",
            "20",
            "--fps",
            "50.0",
            "--sqp-iters",
            "8",
            "--pinch-weight",
            "95.0",
        ]
    )
    assert args.robot == "unitree_dex5"
    assert args.side == "left"
    assert args.bimanual is True
    assert args.sqp_iters == 8
    assert args.pinch_weight == pytest.approx(95.0)

    for robot in SHIPPED_DEXTEROUS_ROBOTS:
        d_args = dex_cli.parse_args(["--synthetic", "--robot", robot, "--bimanual"])
        cfg = dex_cli.build_dexterous_config(d_args, 60.0)
        assert cfg.robot == robot and cfg.bimanual is True

    with pytest.raises(SystemExit):
        dex_cli.parse_args([])
    with pytest.raises(SystemExit):
        dex_cli.parse_args(["--dataset", "grab"])
    with pytest.raises(SystemExit):
        dex_cli.parse_args(["--clip", "s1/mug_pass_1"])
    with pytest.raises(SystemExit):
        dex_cli.parse_args(["--synthetic", "--input-mode", "mano"])
    with pytest.raises(SystemExit):
        dex_cli.parse_args(["--synthetic", "--npz", "hand.npz"])


def test_synthetic_locomotion_generator_and_motion_archive(tmp_path: Path) -> None:
    m1 = loco_cli.generate_synthetic_locomotion_motion(num_frames=24, fps=60.0)
    m2 = loco_cli.generate_synthetic_locomotion_motion(num_frames=24, fps=60.0)
    np.testing.assert_array_equal(m1.positions, m2.positions)
    np.testing.assert_array_equal(m1.rotations, m2.rotations)

    dets = np.linalg.det(m1.rotations)
    np.testing.assert_allclose(dets, 1.0, atol=1e-12)
    la = m1.positions[:, m1.index("left_ankle"), 2]
    ra = m1.positions[:, m1.index("right_ankle"), 2]
    assert np.all(la >= 0.079) and np.all(ra >= 0.079)
    pelvis_z = m1.positions[:, m1.index("pelvis"), 2]
    assert float(pelvis_z.max() - pelvis_z.min()) > 0.05

    full_frames = loco_cli.build_stream_frames(m1, mode="full", omit_root_pos=False)
    assert len(full_frames) == 24 and isinstance(full_frames[0], FullBodyFrame)
    fp_omit = loco_cli.build_stream_frames(m1, mode="five_point", omit_root_pos=True)
    assert len(fp_omit) == 24 and isinstance(fp_omit[0], FivePointFrame) and fp_omit[0].root_pos is None
    fp_with = loco_cli.build_stream_frames(m1, mode="five_point", omit_root_pos=False)
    assert isinstance(fp_with[0], FivePointFrame) and fp_with[0].root_pos is not None

    archive_path = tmp_path / "custom_motion.npz"
    np.savez(
        archive_path,
        human_model=np.str_(m1.human_model),
        fps=np.float64(m1.fps),
        joint_names=np.array(m1.joint_names),
        parents=m1.parents,
        positions=m1.positions,
        rotations=m1.rotations,
        rest_positions=m1.rest_positions,
        meta_json=np.str_(json.dumps({"dataset": "synthetic", "clip": "custom_motion"})),
    )
    args = loco_cli.parse_args(["--motion", str(archive_path), "--max-frames", "10"])
    loaded, name = loco_cli.load_input_motion(args)
    assert name == "custom_motion" and loaded.num_frames == 10
    np.testing.assert_allclose(loaded.positions, m1.positions[:10])


def test_synthetic_dexterous_generator_and_npz_loader(tmp_path: Path) -> None:
    right_items, fps = dex_cli.generate_synthetic_dexterous_stream(
        num_frames=25,
        fps=60.0,
        side="right",
        bimanual=False,
    )
    left_items, _ = dex_cli.generate_synthetic_dexterous_stream(
        num_frames=25,
        fps=60.0,
        side="left",
        bimanual=False,
    )
    assert fps == 60.0
    assert len(right_items) == 25 and isinstance(right_items[0], HandTeleopFrame)
    assert isinstance(left_items[0], HandTeleopFrame)

    r_kp = np.stack([f.keypoints for f in right_items if isinstance(f, HandTeleopFrame) and f.keypoints is not None])
    l_kp = np.stack([f.keypoints for f in left_items if isinstance(f, HandTeleopFrame) and f.keypoints is not None])
    np.testing.assert_allclose(l_kp, r_kp @ MIRROR_X, atol=1e-12)

    palm_w = palm_frames_from_keypoints(r_kp)
    np.testing.assert_allclose(np.linalg.det(palm_w), 1.0, atol=1e-12)

    pinch_dists = np.linalg.norm(r_kp[:, 8] - r_kp[:, 4], axis=-1)
    assert float(pinch_dists[0]) > 0.050
    assert float(pinch_dists.min()) < 0.005

    bi_items, _ = dex_cli.generate_synthetic_dexterous_stream(
        num_frames=12,
        fps=50.0,
        bimanual=True,
    )
    first_bi = bi_items[0]
    assert isinstance(first_bi, dict) and set(first_bi) == {"right", "left"}

    npz_path = tmp_path / "hand_stream.npz"
    np.savez(
        npz_path,
        right_keypoints=r_kp[:10],
        left_keypoints=l_kp[:10],
        fps=np.float64(60.0),
    )
    args = dex_cli.parse_args(["--npz", str(npz_path), "--bimanual", "--max-frames", "8"])
    loaded_items, loaded_fps, clip_label = dex_cli.load_dexterous_stream(args)
    assert len(loaded_items) == 8 and loaded_fps == 60.0 and clip_label == "hand_stream"


def test_cli_pipeline_output_contract_with_stub_retargeters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import emr.tasks.teleop as teleop_pkg

    class StubLocomotionRetargeter:
        def __init__(self, robot: str = "unitree_g1", config: Any = None, **_: Any) -> None:
            self.config = config
            self.calibration = CalibrationData(1.0, 1.0, 0.0)
            self._samples: list[float] = []
            self._idx = 0

        def calibrate_from_motion(self, motion: Any) -> CalibrationData:
            self.calibration = CalibrationData(0.96, 0.96, 0.02, human_floor_z=float(motion.floor_z))
            return self.calibration

        def calibrate_from_frame(self, frame: Any, *, floor_z: float | None = None) -> CalibrationData:
            del frame
            self.calibration = CalibrationData(0.95, 0.95, 0.02, human_floor_z=0.0 if floor_z is None else floor_z)
            return self.calibration

        def warmup(self) -> float:
            return 0.12

        def reset(self, q0: np.ndarray | None = None) -> None:
            del q0
            self._samples.clear()
            self._idx = 0

        def step(self, frame: Any, dt: float | None = None) -> LocomotionStepResult:
            del frame, dt
            n_dof = len(self.config.robot_config.joint_names)
            q = np.zeros(7 + n_dof, dtype=np.float64)
            q[2] = 0.78
            q[3] = 1.0
            lat = 1.5 + 0.05 * self._idx
            self._samples.append(lat)
            res = LocomotionStepResult(
                q=q,
                joint_vel=np.zeros(n_dof, dtype=np.float64),
                ee_poses={"left_hand": Pose.identity(), "right_hand": Pose.identity()},
                ee_pos_error_m={"left_hand": 0.006, "right_hand": 0.007, "left_foot": 0.003, "right_foot": 0.003},
                ee_rot_error_deg={"left_hand": 1.4, "right_hand": 1.6, "left_foot": 0.8, "right_foot": 0.9},
                latency_ms=lat,
                converged=True,
                step_index=self._idx,
            )
            self._idx += 1
            return res

        def latency_stats(self) -> LatencyStats:
            return LatencyStats.from_samples_ms(self._samples, compile_s=0.12)

    class StubDexterousRetargeter:
        def __init__(self, robot: str = "sharpa_wave", config: Any = None, **_: Any) -> None:
            self.config = config
            self.calibration = CalibrationData(1.0, 1.0, 0.0, hand_scale=0.98)
            self._samples: list[float] = []
            self._idx = 0

        def calibrate(self, frame: Any) -> CalibrationData:
            del frame
            return self.calibration

        def warmup(self) -> float:
            return 0.18

        def reset(self) -> None:
            self._samples.clear()
            self._idx = 0

        def step(self, frame: Any, dt: float | None = None) -> DexterousStepResult:
            del frame, dt
            n_j = 22 if self.config.robot == "sharpa_wave" else 20
            q = np.zeros(6 + n_j, dtype=np.float64)
            lat = 2.1 + 0.04 * self._idx
            self._samples.append(lat)
            res = DexterousStepResult(
                q=q,
                wrist_pose=Pose.identity(),
                joint_pos=np.zeros(n_j, dtype=np.float64),
                fingertip_pos=np.zeros((5, 3), dtype=np.float64),
                tip_pos_error_m=0.0035,
                pinch_error_m=0.0018,
                latency_ms=lat,
                side=self.config.side,
                left_q=q.copy() if self.config.bimanual else None,
                left_wrist_pose=Pose.identity() if self.config.bimanual else None,
                left_joint_pos=np.zeros(n_j, dtype=np.float64) if self.config.bimanual else None,
                left_fingertip_pos=np.zeros((5, 3), dtype=np.float64) if self.config.bimanual else None,
                hand_gap_mm=8.5 if self.config.bimanual else None,
                step_index=self._idx,
            )
            self._idx += 1
            return res

        def latency_stats(self) -> LatencyStats:
            return LatencyStats.from_samples_ms(self._samples, compile_s=0.18)

    monkeypatch.setitem(teleop_pkg.__dict__, "LocomotionTeleopRetargeter", StubLocomotionRetargeter)
    monkeypatch.setitem(teleop_pkg.__dict__, "DexterousTeleopRetargeter", StubDexterousRetargeter)

    loco_dir = tmp_path / "stub_loco"
    rc = loco_cli.main(
        [
            "--synthetic",
            "--robot",
            "unitree_g1",
            "--mode",
            "five_point",
            "--omit-root-pos",
            "--max-frames",
            "8",
            "--out-dir",
            str(loco_dir),
        ]
    )
    assert rc == 0
    loco_loaded = LocomotionResult.load(loco_dir / "synthetic.npz")
    assert loco_loaded.num_frames == 8 and loco_loaded.robot == "unitree_g1"
    loco_summary = json.loads((loco_dir / "summary.json").read_text(encoding="utf-8"))
    assert loco_summary["latency"]["count"] == 8 and math.isfinite(loco_summary["latency_ms"]["p50_ms"])
    assert loco_summary["ee_error"]["hand_pos_mean_mm"] == pytest.approx(6.5)

    dex_dir = tmp_path / "stub_dex"
    rc_dex = dex_cli.main(
        ["--synthetic", "--bimanual", "--robot", "unitree_dex5", "--max-frames", "8", "--out-dir", str(dex_dir)]
    )
    assert rc_dex == 0
    with np.load(dex_dir / "synthetic_bimanual.npz", allow_pickle=False) as z:
        assert z["q"].shape == (8, 26) and z["left_q"].shape == (8, 26) and z["hand_gap_mm"].shape == (8,)
    dex_summary = json.loads((dex_dir / "summary.json").read_text(encoding="utf-8"))
    assert dex_summary["bimanual"] is True and math.isfinite(dex_summary["pinch_error_mean_mm"])
    assert dex_summary["clearance"]["hand_gap_min_mm"] == pytest.approx(8.5)


def test_untracked_hand_rot_reports_none_and_prints_na(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import emr.tasks.teleop as teleop_pkg

    r1_args = loco_cli.parse_args(["--synthetic", "--robot", "unitree_r1", "--mode", "full"])
    r1_cfg = loco_cli.build_teleop_config(r1_args, "smplx")
    n_dof = len(r1_cfg.robot_config.joint_names)
    q = np.zeros(7 + n_dof, dtype=np.float64)
    q[3] = 1.0
    # Include fake 0.0 hand rot in one step and omit it in another: both must be ignored for untracked hand rot.
    steps = [
        LocomotionStepResult(
            q=q,
            joint_vel=np.zeros(n_dof, dtype=np.float64),
            ee_poses={},
            ee_pos_error_m={"left_hand": 0.004, "right_hand": 0.006, "left_foot": 0.002, "right_foot": 0.002},
            ee_rot_error_deg={"left_hand": 0.0, "right_hand": 0.0, "left_foot": 1.2, "right_foot": 1.6},
            latency_ms=0.3,
        ),
        LocomotionStepResult(
            q=q,
            joint_vel=np.zeros(n_dof, dtype=np.float64),
            ee_poses={},
            ee_pos_error_m={"left_hand": 0.004, "right_hand": 0.006, "left_foot": 0.002, "right_foot": 0.002},
            ee_rot_error_deg={"left_foot": 1.2, "right_foot": 1.6},
            latency_ms=0.3,
        ),
    ]
    ee = loco_cli.summarize_ee_errors(steps, r1_cfg)
    assert ee["hand_rot_mean_deg"] is None and ee["hand_rot_max_deg"] is None
    assert ee["foot_rot_mean_deg"] == pytest.approx(1.4)
    assert ee["ee_rot_mean_deg"] == pytest.approx(1.4)
    assert "rot_mean_deg" not in ee["per_target"]["left_hand"]
    assert "rot_mean_deg" not in ee["per_target"]["right_hand"]

    class StubR1Retargeter:
        def __init__(self, robot: str = "unitree_r1", config: Any = None, **_: Any) -> None:
            self.config = config
            self.calibration = CalibrationData(0.9, 0.9, 0.0)

        def calibrate_from_motion(self, motion: Any) -> CalibrationData:
            return self.calibration

        def warmup(self) -> float:
            return 0.05

        def reset(self, q0: np.ndarray | None = None) -> None:
            del q0

        def step(self, frame: Any, dt: float | None = None) -> LocomotionStepResult:
            del frame, dt
            return steps[1]

        def latency_stats(self) -> LatencyStats:
            return LatencyStats.from_samples_ms([0.3, 0.3], compile_s=0.05)

    monkeypatch.setitem(teleop_pkg.__dict__, "LocomotionTeleopRetargeter", StubR1Retargeter)
    out_dir = tmp_path / "stub_r1"
    rc = loco_cli.main(["--synthetic", "--robot", "unitree_r1", "--max-frames", "4", "--out-dir", str(out_dir)])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "hand_rot=n/a" in captured
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["ee_error"]["hand_rot_mean_deg"] is None
    assert summary["ee_error"]["hand_rot_max_deg"] is None
    assert summary["ee_error"]["foot_rot_mean_deg"] == pytest.approx(1.4)


def test_load_human_reconstructs_synthetic_teleop_motion() -> None:
    from emr.vis.robot import human_skeleton

    evaluator = _load_script_module("eval_locomotion_cli_test", paths.REPO_ROOT / "scripts" / "eval" / "locomotion.py")
    expected = loco_cli.generate_synthetic_locomotion_motion(num_frames=24, fps=50.0)
    assert expected.meta["format"] == "synthetic_teleop"
    assert expected.meta["num_frames"] == 24
    assert expected.meta["fps"] == pytest.approx(50.0)

    loaded = evaluator.load_human({"human_meta": dict(expected.meta)}, {}, None)
    assert loaded.num_frames == 24 and loaded.fps == pytest.approx(50.0)
    np.testing.assert_allclose(loaded.positions, expected.positions)
    np.testing.assert_allclose(loaded.rotations, expected.rotations)

    # Slicing preserves the full synthetic length via num_frames.
    sliced_expected = expected.slice(4, 20, 2)
    sliced_loaded = evaluator.load_human({"human_meta": dict(sliced_expected.meta)}, {}, None)
    assert sliced_loaded.num_frames == sliced_expected.num_frames
    np.testing.assert_allclose(sliced_loaded.positions, sliced_expected.positions)

    # Legacy results saved before format="synthetic_teleop" was recorded still load.
    legacy_meta = {"human_meta": {"dataset": "synthetic", "clip": "standing_squat_reach_twist", "frames": [0, 24, 1]}}
    legacy_loaded = evaluator.load_human(legacy_meta, {}, None)
    assert legacy_loaded.num_frames == 24
    np.testing.assert_allclose(legacy_loaded.positions, expected.positions)

    sk = human_skeleton(legacy_loaded, 0.9, 0.01)
    assert sk["points"].shape == (24, len(expected.joint_names), 3)
    assert np.all(np.isfinite(sk["points"]))


def test_teleop_docs_gitignore_and_skill_parity() -> None:
    teleop_doc = paths.REPO_ROOT / "docs" / "TELEOP.md"
    assert teleop_doc.is_file()
    doc_text = teleop_doc.read_text(encoding="utf-8")
    assert "LocomotionTeleopRetargeter" in doc_text
    assert "DexterousTeleopRetargeter" in doc_text
    assert "scripts/teleop/locomotion.py" in doc_text
    assert "scripts/teleop/dexterous.py" in doc_text

    check_ignore = subprocess.run(
        ["git", "check-ignore", "-q", "docs/TELEOP.md"],
        cwd=paths.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check_ignore.returncode == 1, "docs/TELEOP.md should not be ignored by .gitignore"

    readme = (paths.REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/TELEOP.md" in readme
    assert "scripts/teleop/locomotion.py" in readme
    assert "scripts/teleop/dexterous.py" in readme

    codex = paths.REPO_ROOT / ".agents" / "skills" / "emr"
    claude = paths.REPO_ROOT / ".claude" / "skills" / "emr"
    codex_files = sorted(p.relative_to(codex) for p in codex.rglob("*") if p.is_file())
    claude_files = sorted(p.relative_to(claude) for p in claude.rglob("*") if p.is_file())
    assert codex_files == claude_files
    for rel in codex_files:
        assert (codex / rel).read_bytes() == (claude / rel).read_bytes(), rel
    skill_text = (codex / "SKILL.md").read_text(encoding="utf-8")
    assert "docs/TELEOP.md" in skill_text
    assert "scripts/teleop/locomotion.py" in skill_text
    assert "scripts/teleop/dexterous.py" in skill_text


@pytest.mark.skipif(not LOCO_SOLVER_FILE.is_file(), reason="awaiting LocomotionTeleopRetargeter implementation")
@pytest.mark.parametrize(
    ("mode", "extra_flags"),
    [
        ("full", ()),
        ("five_point", ("--omit-root-pos",)),
        ("four_point", ()),
        ("four_point", ("--omit-root-pos",)),
    ],
)
def test_locomotion_cli_end_to_end(tmp_path: Path, mode: str, extra_flags: tuple[str, ...]) -> None:
    from emr.robots.humanoid import HumanoidConfig

    urdf = HumanoidConfig.load("unitree_g1").urdf_path
    if not urdf.is_file():
        pytest.skip(f"unitree_g1 URDF not installed: {urdf}")
    out_dir = tmp_path / f"loco_{mode}"
    cmd = [
        sys.executable,
        str(LOCO_SCRIPT),
        "--synthetic",
        "--robot",
        "unitree_g1",
        "--mode",
        mode,
        "--max-frames",
        "15",
        "--out-dir",
        str(out_dir),
        *extra_flags,
    ]
    proc = subprocess.run(cmd, cwd=paths.REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    npz_path = out_dir / "synthetic.npz"
    summary_path = out_dir / "summary.json"
    assert npz_path.is_file() and summary_path.is_file()

    res = LocomotionResult.load(npz_path)
    assert res.robot == "unitree_g1"
    assert res.num_frames == 15
    assert np.all(np.isfinite(res.q))

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frames"] == 15
    assert summary["mode"] == mode
    assert math.isfinite(summary["latency"]["mean_ms"]) and summary["latency"]["mean_ms"] > 0.0
    assert math.isfinite(summary["latency_ms"]["p50_ms"]) and summary["latency_ms"]["p50_ms"] > 0.0
    assert math.isfinite(summary["ee_error"]["ee_pos_mean_mm"])
    assert math.isfinite(summary["ee_error"]["ee_rot_mean_deg"])


@pytest.mark.skipif(not DEX_SOLVER_FILE.is_file(), reason="awaiting DexterousTeleopRetargeter implementation")
@pytest.mark.parametrize(
    ("robot", "extra_flags", "expected_stem"),
    [
        ("sharpa_wave", (), "synthetic_right"),
        ("unitree_dex5", ("--bimanual",), "synthetic_bimanual"),
        ("rp_hand", (), "synthetic_right"),
    ],
)
def test_dexterous_cli_end_to_end(
    tmp_path: Path,
    robot: str,
    extra_flags: tuple[str, ...],
    expected_stem: str,
) -> None:
    from emr.robots.config import RobotConfig

    urdf = RobotConfig.load(robot).urdf_path
    if not urdf.is_file():
        pytest.skip(f"{robot} URDF not installed: {urdf}")
    out_dir = tmp_path / f"dex_{robot}"
    cmd = [
        sys.executable,
        str(DEX_SCRIPT),
        "--synthetic",
        "--robot",
        robot,
        "--max-frames",
        "15",
        "--out-dir",
        str(out_dir),
        *extra_flags,
    ]
    proc = subprocess.run(cmd, cwd=paths.REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout

    npz_path = out_dir / f"{expected_stem}.npz"
    summary_path = out_dir / "summary.json"
    assert npz_path.is_file() and summary_path.is_file()

    with np.load(npz_path, allow_pickle=False) as archive:
        assert archive["q"].shape[0] == 15
        assert np.all(np.isfinite(archive["q"]))
        if "--bimanual" in extra_flags:
            assert "left_q" in archive.files and archive["left_q"].shape[0] == 15

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frames"] == 15
    assert summary["robot"] == robot
    assert math.isfinite(summary["latency"]["mean_ms"]) and summary["latency"]["mean_ms"] > 0.0
    assert math.isfinite(summary["latency_ms"]["p50_ms"]) and summary["latency_ms"]["p50_ms"] > 0.0
    assert math.isfinite(summary["tip_pos_error_mean_mm"])
    assert math.isfinite(summary["pinch_error_mean_mm"])
