"""Anchor 1 (Archon Robotics) 50 Hz sparse H'_5 teleoperation, hprime.npz export, and Revo2 bridge CLI.

Calibrates a human motion (SOMA or SMPL-X) to Unitree G1 scale via Anchor 1's v6 structure-preserving
scaler (zero online IK), streams causal 5-frame VR-5 windows (``Hips, LeftHand, RightHand, LeftFoot,
RightFoot``) in Protocol-v5 wire format, optionally fuses EMR's bimanual ``brainco_revo2`` hand
retargeter into the ``left_hand_revo2`` / ``right_hand_revo2`` side channels, and writes:

- ``<out-dir>/<clip>_hprime.npz``: Anchor 1 release ``hprime.npz`` archive (50 Hz by default)
- ``<out-dir>/<clip>_scaler.json``: Anchor 1 interoperable operator scaler config (version recorded inside JSON)
- ``<out-dir>/summary.json``: latency stats, unit-PDV wrist fidelity (Eq. 9-12), and optional G1/Revo2 metrics

Examples::

    uv run python scripts/teleop/anchor1.py --synthetic --out-dir teleop_anchor1/synth
    uv run python scripts/teleop/anchor1.py --synthetic --pose-independent --denoise kalman
    uv run python scripts/teleop/anchor1.py --synthetic --with-revo2 --retarget-g1
    uv run python scripts/teleop/anchor1.py --lafan1 walk1_subject1 --out-dir teleop_anchor1/walk1
    uv run python scripts/teleop/anchor1.py --hprime outputs/teleop_anchor1/synth/synthetic_hprime.npz --retarget-g1
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from emr import paths


def _load_sibling_script(name: str, filename: str) -> Any:
    path = Path(__file__).resolve().with_name(filename)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="use built-in synthetic squat+reach+twist motion")
    src.add_argument("--motion", default=None, help="SOMA or SMPL-X motion .npz or HumanMotion archive")
    src.add_argument("--lafan1", default=None, help="LAFAN1 clip under data/datasets/locomotion/")
    src.add_argument("--grab", default=None, help="GRAB sequence id, e.g. s1/apple_lift")
    src.add_argument("--hprime", type=Path, default=None, help="existing Anchor 1 hprime.npz archive")
    ap.add_argument("--grab-root", default=None, help="GRAB dataset root (default $EMR_GRAB_DIR)")
    ap.add_argument("--body-models", default=None, help="SMPL-X model root (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument("--scaler", type=Path, default=None, help="existing Anchor 1 operator scaler JSON")
    ap.add_argument(
        "--pose-independent",
        action="store_true",
        help="calibrate from live frames via rig-constant offsets instead of rest T-pose",
    )
    ap.add_argument("--fps", type=float, default=50.0, help="target Anchor 1 stream rate in Hz (default: 50)")
    ap.add_argument("--max-frames", type=int, default=None, help="limit input motion to first N frames")
    ap.add_argument(
        "--denoise",
        choices=("none", "kalman", "one_euro"),
        default="none",
        help="optional causal SE(3) filter on VR-5 poses",
    )
    ap.add_argument(
        "--with-revo2",
        action="store_true",
        help="fuse EMR bimanual brainco_revo2 hand retargeting into Protocol-v5 left/right_hand_revo2",
    )
    ap.add_argument(
        "--async-hands",
        action="store_true",
        help="run bimanual Revo2 retargeting on a dedicated background thread (requires --with-revo2)",
    )
    ap.add_argument(
        "--retarget-g1",
        action="store_true",
        help="also retarget H'_5 to Unitree G1 29-DoF joint trajectory via mode='anchor5'",
    )
    ap.add_argument("--zmq-port", type=int, default=None, help="publish live Protocol-v5 ZMQ packets on this TCP port")
    ap.add_argument("--topic", default="pose", help="ZMQ wire topic prefix (default: pose)")
    ap.add_argument("--realtime", action="store_true", help="pace ZMQ publishing at 1 / fps")
    ap.add_argument("--out-dir", type=Path, default=None, help="output directory (default outputs/teleop_anchor1)")
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.max_frames is not None and args.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    if args.fps <= 0.0 or not math.isfinite(args.fps):
        ap.error("--fps must be finite and > 0")
    if args.zmq_port is not None and not (1 <= args.zmq_port <= 65535):
        ap.error("--zmq-port must be in [1, 65535]")
    if args.async_hands and not args.with_revo2:
        ap.error("--async-hands requires --with-revo2")
    return args


def _evaluate_unit_pdv(motion: Any, h_prime_pos: Any) -> dict[str, float]:
    from emr.tasks.teleop.anchor1 import ANCHOR1_H_PRIME_LINKS, ANCHOR1_SMPLX_TO_SOMA, compute_unit_pdv

    if motion.human_model == "soma":
        j_chest, j_lsh, j_lwr, j_rsh, j_rwr = "Chest", "LeftArm", "LeftHand", "RightArm", "RightHand"
    else:
        rev = {v: k for k, v in ANCHOR1_SMPLX_TO_SOMA.items()}
        j_chest, j_lsh, j_lwr, j_rsh, j_rwr = (
            rev["Chest"],
            rev["LeftArm"],
            rev["LeftHand"],
            rev["RightArm"],
            rev["RightHand"],
        )
    chest_rot = motion.rotations[:, motion.index(j_chest)]
    i_lsh = ANCHOR1_H_PRIME_LINKS.index("LeftArm")
    i_lwr = ANCHOR1_H_PRIME_LINKS.index("LeftHand")
    i_rsh = ANCHOR1_H_PRIME_LINKS.index("RightArm")
    i_rwr = ANCHOR1_H_PRIME_LINKS.index("RightHand")

    left_pdv = compute_unit_pdv(
        motion.positions[:, motion.index(j_lwr)],
        motion.positions[:, motion.index(j_lsh)],
        chest_rot,
        h_prime_pos[:, i_lwr],
        h_prime_pos[:, i_lsh],
    )
    right_pdv = compute_unit_pdv(
        motion.positions[:, motion.index(j_rwr)],
        motion.positions[:, motion.index(j_rsh)],
        chest_rot,
        h_prime_pos[:, i_rwr],
        h_prime_pos[:, i_rsh],
    )
    return {
        "left_wrist_unit_pdv": float(left_pdv["mean"]),
        "right_wrist_unit_pdv": float(right_pdv["mean"]),
        "mean_wrist_unit_pdv": float(0.5 * (left_pdv["mean"] + right_pdv["mean"])),
        "p95_wrist_unit_pdv": float(max(left_pdv["p95"], right_pdv["p95"])),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    import numpy as np

    from emr.tasks.teleop import (
        ANCHOR1_FPS,
        Anchor1HPrimeTrajectory,
        Anchor1SparseMapper,
        Anchor1SparseTeleop,
        Anchor1WholeBodyTeleop,
        Anchor1ZMQPublisher,
        FullBodyFrame,
        calibrate_anchor1_from_frames,
        calibrate_anchor1_from_motion,
        load_anchor1_hprime_npz,
        load_anchor1_scaler_json,
        save_anchor1_hprime_npz,
        save_anchor1_scaler_json,
    )

    paths.use_relative_warning_paths()
    out_dir = args.out_dir if args.out_dir is not None else Path("teleop_anchor1")
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    publisher = (
        Anchor1ZMQPublisher(port=args.zmq_port, topic=args.topic, settle_seconds=0.2)
        if args.zmq_port is not None
        else None
    )

    scaler_cfg: dict[str, Any] | None = None
    motion: Any = None
    unit_pdv_metrics: dict[str, float] | None = None
    whole_body: Anchor1WholeBodyTeleop | None = None

    try:
        if args.hprime is not None:
            traj = load_anchor1_hprime_npz(args.hprime)
            if args.max_frames is not None:
                n = min(args.max_frames, traj.num_frames)
                traj = Anchor1HPrimeTrajectory(
                    vr5_position=traj.vr5_position[:n],
                    vr5_quaternion_wxyz=traj.vr5_quaternion_wxyz[:n],
                    h_prime_position=traj.h_prime_position[:n],
                    h_prime_quaternion_wxyz=traj.h_prime_quaternion_wxyz[:n],
                    fps=traj.fps,
                    source=traj.source,
                    source_fps=traj.source_fps,
                )
            clip_name = args.hprime.stem
            body_frames: list[Any] = traj.to_anchor5_frames()
            sparse = Anchor1SparseTeleop(
                mapper=None,
                fps=float(traj.fps),
                topic=args.topic,
                denoise=args.denoise,
                publisher=publisher,
            )
            stream_fps = float(traj.fps)
        else:
            loco_cli = _load_sibling_script("emr_anchor1_loco_cli", "locomotion.py")
            loco_args = argparse.Namespace(
                synthetic=args.synthetic,
                motion=args.motion,
                lafan1=args.lafan1,
                grab=args.grab,
                grab_root=args.grab_root,
                body_models=args.body_models,
                max_frames=args.max_frames,
                fps=float(args.fps),
            )
            motion, clip_name = loco_cli.load_input_motion(loco_args)
            body_frames = [FullBodyFrame.from_motion(motion, t) for t in range(motion.num_frames)]
            if args.scaler is not None:
                scaler_cfg = load_anchor1_scaler_json(args.scaler)
            elif args.pose_independent:
                scaler_cfg = calibrate_anchor1_from_frames(body_frames, human_model=motion.human_model)
            else:
                scaler_cfg = calibrate_anchor1_from_motion(motion)
            mapper = Anchor1SparseMapper(scaler_cfg)
            traj = mapper.map_motion(motion, target_fps=float(args.fps))
            if motion.num_frames >= 2:
                # Compute unit-PDV at native motion frame count before any fps change.
                native_traj = mapper.map_motion(motion, target_fps=None)
                unit_pdv_metrics = _evaluate_unit_pdv(motion, native_traj.h_prime_position)
            sparse = Anchor1SparseTeleop(
                mapper,
                fps=float(motion.fps),
                topic=args.topic,
                denoise=args.denoise,
                human_model=motion.human_model,
                publisher=publisher,
            )
            stream_fps = float(motion.fps)

        hand_pairs: list[tuple[Any, Any]] | None = None
        if args.with_revo2:
            dex_cli = _load_sibling_script("emr_anchor1_dex_cli", "dexterous.py")
            hand_items, _ = dex_cli.generate_synthetic_dexterous_stream(
                num_frames=len(body_frames), fps=stream_fps, side="right", bimanual=True
            )
            hand_pairs = [(item["right"], item["left"]) for item in hand_items]
            whole_body = Anchor1WholeBodyTeleop(sparse, enable_hands=True, async_hands=bool(args.async_hands))
            whole_body.warmup()
            whole_body.reset()

        dt = 1.0 / stream_fps
        next_tick = time.monotonic()
        packets_emitted = 0
        vr5_pos_list: list[np.ndarray] = []
        vr5_quat_list: list[np.ndarray] = []
        for idx, b_frame in enumerate(body_frames):
            if whole_body is not None and hand_pairs is not None:
                r_hand, l_hand = hand_pairs[idx]
                step_res = whole_body.step(
                    b_frame, right_hand=r_hand, left_hand=l_hand, dt=dt, sample_time=float(idx) * dt
                )
            else:
                step_res = sparse.step(b_frame, dt=dt, sample_time=float(idx) * dt)
            vr5_pos_list.append(step_res.vr5_pos)
            vr5_quat_list.append(step_res.vr5_quat_wxyz)
            if step_res.packet is not None:
                packets_emitted += 1
            if args.realtime and publisher is not None:
                next_tick += dt
                sleep_s = next_tick - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

        if whole_body is not None and args.async_hands:
            whole_body.flush_hands()
        stats = whole_body.latency_stats() if whole_body is not None else sparse.latency_stats()
        hand_stats = whole_body.hand_latency_stats() if whole_body is not None else None
        hand_diag = whole_body.hand_diagnostics() if whole_body is not None else None
        hprime_path = save_anchor1_hprime_npz(traj, out_dir / f"{clip_name}_hprime.npz")
        scaler_path: Path | None = None
        if scaler_cfg is not None:
            scaler_path = save_anchor1_scaler_json(scaler_cfg, out_dir / f"{clip_name}_scaler.json")

        g1_summary: dict[str, Any] | None = None
        if args.retarget_g1:
            from emr.tasks.teleop import (
                CalibrationData,
                LocomotionTeleopRetargeter,
                anchor1_hprime_teleop_config,
            )

            g1_cfg = anchor1_hprime_teleop_config("unitree_g1", fps=float(traj.fps))
            g1_cal = CalibrationData(
                1.0, 1.0, 0.0, human_floor_z=0.0, human_ankle_height=g1_cfg.robot_config.ankle_height
            )
            g1_rt = LocomotionTeleopRetargeter("unitree_g1", config=g1_cfg, calibration=g1_cal)
            g1_compile_s = float(g1_rt.warmup())
            g1_rt.reset()
            anchor5_frames = traj.to_anchor5_frames()
            g1_res = g1_rt.retarget_stream(anchor5_frames, dt=1.0 / float(traj.fps))
            g1_npz = g1_res.save(out_dir / f"{clip_name}_g1.npz")
            g1_stats = g1_rt.latency_stats()
            g1_summary = {
                "out_npz": g1_npz.name,
                "frames": int(g1_res.num_frames),
                "compile_s": g1_compile_s,
                "p50_ms": float(g1_stats.p50_ms),
                "hz": float(g1_stats.hz),
            }

        summary: dict[str, Any] = {
            "clip": clip_name,
            "frames": int(len(body_frames)),
            "fps": float(traj.fps),
            "anchor1_target_fps": ANCHOR1_FPS,
            "denoise": args.denoise,
            "with_revo2": bool(args.with_revo2),
            "async_hands": bool(args.async_hands),
            "packets_emitted": int(packets_emitted),
            "out_hprime_npz": hprime_path.name,
            "out_scaler_json": None if scaler_path is None else scaler_path.name,
            "latency": dataclasses.asdict(stats),
            **({"hand_latency": dataclasses.asdict(hand_stats)} if hand_stats is not None else {}),
            **({"hand_diagnostics": hand_diag} if hand_diag is not None else {}),
            **({"unit_pdv": unit_pdv_metrics} if unit_pdv_metrics is not None else {}),
            **({"retarget_g1": g1_summary} if g1_summary is not None else {}),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
        print(
            f"anchor1 {clip_name}: {len(body_frames)} frames, p50={stats.p50_ms:.3f} ms ({stats.hz:.1f} Hz), "
            f"packets={packets_emitted}"
            + (
                f", wrist_unit_pdv={unit_pdv_metrics['mean_wrist_unit_pdv']:.2e}"
                if unit_pdv_metrics is not None
                else ""
            )
            + f" -> {paths.show_path(out_dir)}",
            flush=True,
        )
    finally:
        if whole_body is not None:
            whole_body.close()
        if publisher is not None:
            publisher.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
