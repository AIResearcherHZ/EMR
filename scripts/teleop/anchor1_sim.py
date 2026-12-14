"""Pure-Python CPU MuJoCo Sim-Deploy CLI for Archon Robotics Anchor 1 (Unitree G1 + optional BrainCo Revo2).

Supports two primary workflows:
1. **Live ZMQ Device Sim-Deploy** (``--zmq-sub tcp://127.0.0.1:5556``):
   Subscribes to any external device / VR / mocap publisher emitting Anchor 1 Protocol-v5 windows
   (such as ``scripts/teleop/anchor1.py --zmq-port 5556`` or a custom headset bridge), runs the
   50 Hz ONNX Anchor 1 policy + 200 Hz MuJoCo PD physics loop with automatic ``STAND_HOLD`` ->
   ``BLEND_IN`` -> ``TELEOP`` -> source-timeout watchdog, and renders optional ``H'`` ghost overlays
   and live articulated BrainCo Revo2 hands.
2. **Standalone Replay / End-to-End EMR Demo** (``--lafan1`` / ``--grab`` / ``--motion`` / ``--hprime`` /
   ``--synthetic``):
   Runs EMR's causal ``Anchor1SparseTeleop`` (or dual-thread ``Anchor1WholeBodyTeleop --with-revo2 --async-hands``)
   directly into the closed-loop MuJoCo simulation, opening an interactive viewer (``--viewer``) or
   rendering an MP4 video (``--video out.mp4``) with translucent ``H'`` reference ghost & trails.

Prerequisites::

    uv sync --extra sim-deploy
    uv run python scripts/setup/fetch_anchor1.py

Usage::

    # Live ZMQ device teleop in MuJoCo viewer
    uv run python scripts/teleop/anchor1_sim.py --zmq-sub tcp://127.0.0.1:5556 --frame relocate --viewer --show-ghost

    # Standalone LAFAN1 closed-loop demo -> MP4 with reference ghost
    uv run python scripts/teleop/anchor1_sim.py --lafan1 walk1_subject1 --duration 8 \
        --show-ghost --video outputs/teleop/g1_walk.mp4

    # Standalone GRAB whole-body + dual-thread Revo2 hands -> MP4 with hand close-up PiP
    uv run python scripts/teleop/anchor1_sim.py --grab s1/mug_drink_1.npz \
        --with-revo2 --async-hands --show-ghost --hand-pip --video outputs/teleop/g1_mug.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np

from emr import paths
from emr.human.soma import HumanMotion, load_motion_npz
from emr.tasks.teleop.anchor1 import (
    ANCHOR1_FPS,
    Anchor1MuJoCoSim,
    Anchor1SparseMapper,
    Anchor1SparseTeleop,
    Anchor1WholeBodyTeleop,
    Anchor1ZMQSubscriber,
    calibrate_anchor1_from_motion,
    default_anchor1_assets_dir,
    load_anchor1_hprime_npz,
    load_anchor1_scaler_json,
)
from emr.tasks.teleop.types import FullBodyFrame, HandTeleopFrame


def _slice_resample_motion(
    motion: HumanMotion, *, start_s: float, duration_s: float | None, target_fps: float
) -> HumanMotion:
    import dataclasses
    import math

    from scipy.spatial.transform import Rotation, Slerp

    src_fps = float(motion.fps)
    total_s = (motion.num_frames - 1) / src_fps
    t0 = max(0.0, min(float(start_s), max(0.0, total_s - 0.5)))
    t1 = total_s if duration_s is None else min(total_s, t0 + float(duration_s))
    n_out = max(6, int(round((t1 - t0) * target_fps)) + 1)
    times_out = np.linspace(t0, t1, n_out, dtype=np.float64)
    times_src = np.arange(motion.num_frames, dtype=np.float64) / src_fps

    n_joints = motion.positions.shape[1]
    pos_out = np.empty((n_out, n_joints, 3), dtype=np.float64)
    for j in range(n_joints):
        for ax in range(3):
            pos_out[:, j, ax] = np.interp(times_out, times_src, motion.positions[:, j, ax])

    rot_out = np.empty((n_out, n_joints, 3, 3), dtype=np.float64)
    i0 = int(max(0, math.floor(t0 * src_fps) - 1))
    i1 = int(min(motion.num_frames, math.ceil(t1 * src_fps) + 2))
    t_sub = times_src[i0:i1]
    for j in range(n_joints):
        slerp = Slerp(t_sub, Rotation.from_matrix(motion.rotations[i0:i1, j]))
        rot_out[:, j] = slerp(np.clip(times_out, t_sub[0], t_sub[-1])).as_matrix()

    return dataclasses.replace(motion, positions=pos_out, rotations=rot_out, fps=float(target_fps))


def _resample_keypoints(kp: np.ndarray, src_fps: float, n_out: int, start_s: float, target_fps: float) -> np.ndarray:
    times_src = np.arange(len(kp), dtype=np.float64) / float(src_fps)
    times_out = start_s + np.arange(n_out, dtype=np.float64) / float(target_fps)
    out = np.empty((n_out, kp.shape[1], 3), dtype=np.float64)
    for j in range(kp.shape[1]):
        for ax in range(3):
            out[:, j, ax] = np.interp(times_out, times_src, kp[:, j, ax])
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pure-Python CPU MuJoCo Sim-Deploy for Archon Robotics Anchor 1.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zmq-sub", type=str, default=None, help="Live ZMQ PUB endpoint (e.g. tcp://127.0.0.1:5556).")
    src.add_argument("--hprime", type=Path, default=None, help="Pre-calibrated Anchor 1 hprime.npz trajectory.")
    src.add_argument("--lafan1", type=str, default=None, help="LAFAN1 SOMA clip name (e.g. walk1_subject1).")
    src.add_argument("--grab", type=str, default=None, help="GRAB SMPL-X clip path (e.g. s1/mug_drink_1.npz).")
    src.add_argument("--motion", type=Path, default=None, help="Path to an EMR HumanMotion .npz clip.")
    src.add_argument("--synthetic", action="store_true", help="Run a quick closed-loop synthetic motion rollout.")

    ap.add_argument("--assets-dir", type=Path, default=default_anchor1_assets_dir(), help="Anchor 1 assets root.")
    ap.add_argument("--scaler", type=Path, default=None, help="Optional pre-calibrated operator_scaler.json.")
    ap.add_argument(
        "--frame",
        choices=("relocate", "global"),
        default="relocate",
        help="Anchor 1 reference frame (default: relocate).",
    )
    ap.add_argument("--topic", type=str, default="pose", help="ZMQ topic for --zmq-sub (default: pose).")
    ap.add_argument("--source-timeout", type=float, default=0.25, help="Live ZMQ timeout -> STAND_HOLD fallback (s).")
    ap.add_argument("--max-seconds", type=float, default=None, help="Optional max runtime in seconds for --zmq-sub.")
    ap.add_argument("--start", type=float, default=0.0, help="Clip start time in seconds (default: 0.0).")
    ap.add_argument("--duration", type=float, default=8.0, help="Clip duration in seconds (default: 8.0).")
    ap.add_argument(
        "--warmup-ticks",
        type=int,
        default=35,
        help="Standing hold warmup ticks before motion (default: 35).",
    )
    ap.add_argument("--denoise", choices=("none", "kalman", "one_euro"), default="none", help="Causal input filter.")
    ap.add_argument("--with-revo2", action="store_true", help="Enable EMR bimanual BrainCo Revo2 hand retargeting.")
    ap.add_argument("--async-hands", action="store_true", help="Run BrainCo Revo2 on a dedicated worker thread.")
    ap.add_argument("--viewer", action="store_true", help="Launch interactive MuJoCo viewer.")
    ap.add_argument("--video", type=Path, default=None, help="Render headless offscreen MP4 video to this path.")
    ap.add_argument("--show-ghost", action="store_true", help="Overlay translucent H' reference ghost & fading trails.")
    ap.add_argument(
        "--hand-pip",
        action="store_true",
        help="Include occlusion-free Left/Right Revo2 close-up PiP in video.",
    )
    ap.add_argument("--width", type=int, default=960, help="Video width (default: 960).")
    ap.add_argument("--height", type=int, default=540, help="Video height (default: 540).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sim = Anchor1MuJoCoSim(
        assets_dir=args.assets_dir,
        reference_frame=args.frame,
        source_timeout_s=float(args.source_timeout),
        articulated_hands=True,
    )

    if args.zmq_sub is not None:
        print(f"Starting Anchor 1 MuJoCo Sim-Deploy (frame={args.frame}, zmq={args.zmq_sub}, ghost={args.show_ghost})")
        print("Robot holds canonical STAND_HOLD until live v5 packets arrive, and auto-recovers on timeout.")
        with Anchor1ZMQSubscriber(args.zmq_sub, topic=args.topic) as sub:
            metrics = sim.run_zmq(
                sub,
                viewer=bool(args.viewer),
                show_ghost=bool(args.show_ghost),
                max_seconds=args.max_seconds,
                realtime=True,
            )
    else:
        vr5_pos: np.ndarray
        vr5_quat: np.ndarray
        hp14_pos: np.ndarray | None = None
        lh_seq: np.ndarray | None = None
        rh_seq: np.ndarray | None = None
        title = "EMR -> Anchor 1 Sim-Deploy"

        if args.hprime is not None:
            traj = load_anchor1_hprime_npz(args.hprime)
            vr5_pos = traj.vr5_position
            vr5_quat = traj.vr5_quaternion_wxyz
            hp14_pos = traj.h_prime_position
            title = f"Anchor 1 Replay | {args.hprime.name}"
        else:
            grab_hands: tuple[np.ndarray, np.ndarray, float] | None = None
            if args.synthetic:
                loco_path = Path(__file__).resolve().with_name("locomotion.py")
                spec = importlib.util.spec_from_file_location("_emr_teleop_loco_synth", loco_path)
                assert spec is not None and spec.loader is not None
                loco_mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(loco_mod)
                raw_motion = loco_mod.generate_synthetic_locomotion_motion(num_frames=200, fps=50.0)
                title = "EMR -> Anchor 1 | synthetic"
            elif args.lafan1 is not None:
                stem = args.lafan1 if args.lafan1.endswith(".npz") else f"{args.lafan1}.npz"
                raw_motion = load_motion_npz(paths.resolve_data_path(f"lafan1_soma/{stem}"))
                title = f"EMR -> Anchor 1 | {args.lafan1}"
            elif args.grab is not None:
                from emr.datasets.grab import load_grab_hoi

                clip = args.grab if args.grab.endswith(".npz") else f"{args.grab}.npz"
                hoi = load_grab_hoi(paths.default_grab_dir() / clip, fps=60.0)
                raw_motion = hoi.body
                if args.with_revo2 and "left" in hoi.hands and "right" in hoi.hands:
                    grab_hands = (
                        np.asarray(hoi.hands["left"].keypoints_21, dtype=np.float64),
                        np.asarray(hoi.hands["right"].keypoints_21, dtype=np.float64),
                        float(hoi.fps),
                    )
                title = f"EMR -> Anchor 1 + Revo2 | {Path(clip).stem}"
            else:
                assert args.motion is not None
                raw_motion = load_motion_npz(args.motion)
                title = f"EMR -> Anchor 1 | {args.motion.stem}"

            motion = _slice_resample_motion(
                raw_motion, start_s=float(args.start), duration_s=args.duration, target_fps=ANCHOR1_FPS
            )
            scaler_cfg = (
                load_anchor1_scaler_json(args.scaler)
                if args.scaler is not None
                else calibrate_anchor1_from_motion(raw_motion)
            )
            mapper = Anchor1SparseMapper(scaler_cfg)
            body_teleop = Anchor1SparseTeleop(
                mapper, fps=ANCHOR1_FPS, denoise=args.denoise, human_model=motion.human_model
            )

            vr5_p_list: list[np.ndarray] = []
            vr5_q_list: list[np.ndarray] = []
            hp14_list: list[np.ndarray] = []
            lh_list: list[np.ndarray] = []
            rh_list: list[np.ndarray] = []

            if grab_hands is not None:
                kp_l = _resample_keypoints(
                    grab_hands[0], grab_hands[2], motion.num_frames, float(args.start), ANCHOR1_FPS
                )
                kp_r = _resample_keypoints(
                    grab_hands[1], grab_hands[2], motion.num_frames, float(args.start), ANCHOR1_FPS
                )
                wb = Anchor1WholeBodyTeleop(body_teleop, enable_hands=True, async_hands=bool(args.async_hands))
                with wb:
                    compile_s = wb.warmup()
                    print(f"Revo2 hand retargeter ready (async={args.async_hands}, compile={compile_s:.2f}s)")
                    for t in range(motion.num_frames):
                        fb = FullBodyFrame.from_motion(motion, t)
                        lf = HandTeleopFrame(
                            side="left", input_mode="keypoints", keypoints_21=kp_l[t], timestamp=t / ANCHOR1_FPS
                        )
                        rf = HandTeleopFrame(
                            side="right", input_mode="keypoints", keypoints_21=kp_r[t], timestamp=t / ANCHOR1_FPS
                        )
                        res = wb.step(fb, right_hand=rf, left_hand=lf, pack_packet=False)
                        if args.async_hands and t == 0:
                            wb.flush_hands()
                        vr5_p_list.append(res.vr5_pos)
                        vr5_q_list.append(res.vr5_quat_wxyz)
                        if res.h_prime_pos is not None:
                            hp14_list.append(res.h_prime_pos)
                        lh_list.append(
                            np.zeros(6, dtype=np.float32) if res.left_hand_revo2 is None else res.left_hand_revo2
                        )
                        rh_list.append(
                            np.zeros(6, dtype=np.float32) if res.right_hand_revo2 is None else res.right_hand_revo2
                        )
                lh_seq = np.stack(lh_list, axis=0)
                rh_seq = np.stack(rh_list, axis=0)
            else:
                for t in range(motion.num_frames):
                    res = body_teleop.step(FullBodyFrame.from_motion(motion, t), pack_packet=False)
                    vr5_p_list.append(res.vr5_pos)
                    vr5_q_list.append(res.vr5_quat_wxyz)
                    if res.h_prime_pos is not None:
                        hp14_list.append(res.h_prime_pos)

            vr5_pos = np.stack(vr5_p_list, axis=0)
            vr5_quat = np.stack(vr5_q_list, axis=0)
            hp14_pos = np.stack(hp14_list, axis=0) if hp14_list else None

        metrics = sim.run_replay(
            vr5_pos,
            vr5_quat,
            h_prime_pos=hp14_pos,
            left_hand_revo2=lh_seq,
            right_hand_revo2=rh_seq,
            warmup_ticks=int(args.warmup_ticks),
            viewer=bool(args.viewer),
            video_path=args.video,
            show_ghost=bool(args.show_ghost),
            hand_pip=bool(args.hand_pip),
            width=int(args.width),
            height=int(args.height),
            title=title,
        )

    print(
        f"[DONE] ticks={metrics.ticks} fell={metrics.fell} min_pelvis_z={metrics.min_pelvis_z_m:.3f}m "
        f"wrist={metrics.mean_wrist_err_mm:.1f}mm ({metrics.mean_wrist_rot_err_deg:.1f}deg) "
        f"ankle={metrics.mean_ankle_err_mm:.1f}mm ONNX={metrics.mean_policy_ms:.2f}ms "
        f"(p95={metrics.p95_policy_ms:.2f}ms) torque_sat={metrics.torque_sat_ticks}"
    )
    if args.video is not None:
        print(f"Saved video: {args.video}")
    return 1 if metrics.fell else 0


if __name__ == "__main__":
    raise SystemExit(main())
