"""Guided unknown-skeleton operator calibration CLI for Archon Robotics Anchor 1.

Supports three calibration regimes automatically (all saving a clean unversioned
``operator_scaler.json`` whose version metadata lives inside the JSON content):

- **L1 (14-joint rigid skeleton with rotations)**: pose-independent bone-offset recovery from
  arbitrary moving frames (``0.0%`` bone error, no T-pose required), supporting SOMA, SMPL-X,
  OpenXR, Xsens, OptiTrack, Mixamo presets, or custom ``--joint-map`` JSON.
- **L2 (14-joint 3D positions only, no rotations)**: median pairwise bone lengths + standing height.
- **L3 (5-point sparse VR-only: Hips + 2 Wrists + 2 Feet)**: upright-filtered outer-envelope arm
  reach + wingspan observability gate (``half_span / pelvis_h >= 0.55``).

Usage::

    # 1) Synthetic smoke test (L1 / L2 / L3)
    uv run python scripts/teleop/calibrate_operator.py --synthetic --mode l3 --out outputs/teleop/operator_scaler.json

    # 2) Offline calibration from a LAFAN1 / GRAB / custom recording (no T-pose required)
    uv run python scripts/teleop/calibrate_operator.py --lafan1 walk1_subject1 --blind \
        --out outputs/teleop/operator_scaler.json

    # 3) Live 3-step guided calibration from a ZMQ Protocol-v5 device stream
    uv run python scripts/teleop/calibrate_operator.py --zmq-sub tcp://127.0.0.1:5556 --duration 12 \
        --out outputs/teleop/operator_scaler.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.human.soma import HumanMotion, load_motion_npz
from emr.tasks.teleop.anchor1 import (
    ANCHOR1_H_PRIME_LINKS,
    ANCHOR1_JOINT_PRESETS,
    ANCHOR1_VR5_INDICES,
    Anchor1ZMQSubscriber,
    calibrate_anchor1_operator,
    save_anchor1_scaler_json,
)
from emr.tasks.teleop.types import Anchor5Frame, FullBodyFrame, Pose


def _load_recording(path: Path) -> list[FullBodyFrame] | list[Anchor5Frame] | np.ndarray:
    """Load recorded frames from ``.npz`` or ``.jsonl``."""
    if path.suffix.lower() == ".jsonl":
        fb_frames: list[FullBodyFrame] = []
        vr5_frames: list[Anchor5Frame] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            ts = float(row.get("timestamp", 0.0))
            if "joints" in row and isinstance(row["joints"], dict):
                joints = {
                    name: Pose(
                        np.asarray(val["pos"], dtype=np.float64),
                        np.asarray(val["quat_wxyz"], dtype=np.float64),
                    )
                    for name, val in row["joints"].items()
                }
                fb_frames.append(FullBodyFrame(joints=joints, timestamp=ts))
            elif "vr5_pos" in row and "vr5_quat_wxyz" in row:
                vr5_frames.append(
                    Anchor5Frame.from_vr5_arrays(
                        np.asarray(row["vr5_pos"], dtype=np.float64),
                        np.asarray(row["vr5_quat_wxyz"], dtype=np.float64),
                        timestamp=ts,
                    )
                )
        if fb_frames:
            return fb_frames
        if vr5_frames:
            return vr5_frames
        raise ValueError(f"No valid FullBodyFrame or Anchor5Frame records found in {path}")

    with np.load(path, allow_pickle=False) as arc:
        if "vr5_pos" in arc and "vr5_quat_wxyz" in arc:
            vp = np.asarray(arc["vr5_pos"], dtype=np.float64)
            vq = np.asarray(arc["vr5_quat_wxyz"], dtype=np.float64)
            return [Anchor5Frame.from_vr5_arrays(vp[t], vq[t], timestamp=t / 50.0) for t in range(len(vp))]
        if "position" in arc and "quaternion" in arc and arc["position"].ndim == 3 and arc["position"].shape[1] == 5:
            vp = np.asarray(arc["position"], dtype=np.float64)
            vq = np.asarray(arc["quaternion"], dtype=np.float64)
            return [Anchor5Frame.from_vr5_arrays(vp[t], vq[t], timestamp=t / 50.0) for t in range(len(vp))]
        if "positions_14" in arc:
            return np.asarray(arc["positions_14"], dtype=np.float64)
    raise ValueError(f"Unsupported recording format in {path} (expected .jsonl or .npz with vr5_pos/positions_14)")


def _extract_samples_from_motion(
    motion: HumanMotion,
    *,
    mode: str,
    blind: bool,
    scale_height: float,
    y_up: bool,
) -> tuple[list[FullBodyFrame] | list[Anchor5Frame] | np.ndarray, str | None]:
    start = min(15, motion.num_frames // 5) if blind else 0
    step = max(1, (motion.num_frames - start) // 250)
    indices = list(range(start, motion.num_frames, step))

    # Optional uniform scale + Y-up transform for synthetic multi-stature validation
    rot_y_up = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    from emr.geometry.so3 import matrix_to_quat, quat_mul

    q_y_up = np.asarray(matrix_to_quat(rot_y_up), dtype=np.float64)

    def xform_pos(p: np.ndarray) -> np.ndarray:
        out = p * scale_height
        return (out @ rot_y_up.T) if y_up else out

    def xform_quat(q: np.ndarray) -> np.ndarray:
        return np.asarray(quat_mul(q_y_up, q), dtype=np.float64) if y_up else q

    if mode in ("auto", "l1"):
        frames = []
        for t in indices:
            fb = FullBodyFrame.from_motion(motion, t)
            if abs(scale_height - 1.0) > 1e-6 or y_up:
                joints = {k: Pose(xform_pos(v.pos), xform_quat(v.quat_wxyz)) for k, v in fb.joints.items()}
                fb = FullBodyFrame(joints=joints, timestamp=fb.timestamp)
            frames.append(fb)
        return frames, motion.human_model

    table = {
        nm: nm if motion.human_model == "soma" else ANCHOR1_JOINT_PRESETS["smplx"][nm]
        for nm in ANCHOR1_H_PRIME_LINKS
    }
    pos_14 = np.stack([motion.positions[indices, motion.index(table[nm])] for nm in ANCHOR1_H_PRIME_LINKS], axis=1)
    pos_14 = xform_pos(pos_14)
    if mode == "l2":
        return pos_14, None

    # L3 5-point sparse VR-only
    rot_14 = np.stack([motion.rotations[indices, motion.index(table[nm])] for nm in ANCHOR1_H_PRIME_LINKS], axis=1)
    quat_14 = np.asarray(matrix_to_quat(rot_14), dtype=np.float64)
    if y_up:
        quat_14 = np.asarray(quat_mul(q_y_up[None, None, :], quat_14), dtype=np.float64)
    vr5_frames = [
        Anchor5Frame.from_vr5_arrays(
            pos_14[i, list(ANCHOR1_VR5_INDICES)],
            quat_14[i, list(ANCHOR1_VR5_INDICES)],
            timestamp=i / float(motion.fps),
        )
        for i in range(len(indices))
    ]
    return vr5_frames, None


def _capture_live_zmq(endpoint: str, *, topic: str, duration_s: float) -> list[Anchor5Frame]:
    print(f"Connecting to live Anchor 1 ZMQ stream at {endpoint} (topic={topic!r})...")
    print("Guided 3-step operator calibration (no precise T-pose needed):")
    print("  Step 1 (0-4s) : Stand naturally and take 2 relaxed steps in place.")
    print("  Step 2 (4-9s) : Open both arms wide to the sides and sweep a smooth circle.")
    print("  Step 3 (9-12s): Reach both arms forward naturally (~1 s) and do one light knee bend.")
    sub = Anchor1ZMQSubscriber(endpoint, topic=topic, conflate=False)
    frames: list[Anchor5Frame] = []
    t0 = time.monotonic()
    last_stage = -1
    try:
        while True:
            elapsed = time.monotonic() - t0
            if elapsed >= duration_s:
                break
            stage = 1 if elapsed < 0.35 * duration_s else (2 if elapsed < 0.75 * duration_s else 3)
            if stage != last_stage:
                print(f"  [t={elapsed:4.1f}s] --> Stage {stage}/3 active...")
                last_stage = stage
            pkt = sub.recv_latest()
            if pkt is not None:
                p_last = np.asarray(pkt["sparse_position"][-1], dtype=np.float64)
                q_last = np.asarray(pkt["sparse_orientation"][-1], dtype=np.float64)
                frames.append(Anchor5Frame.from_vr5_arrays(p_last, q_last, timestamp=elapsed))
            time.sleep(0.01)
    finally:
        sub.close()
    if len(frames) < 10:
        raise RuntimeError(f"Captured only {len(frames)} frames from {endpoint}; check your publisher stream.")
    return frames


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Guided unknown-skeleton operator calibration for Anchor 1.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true", help="Calibrate on a synthetic moving human sequence.")
    src.add_argument("--lafan1", type=str, default=None, help="LAFAN1 SOMA clip name (e.g. walk1_subject1).")
    src.add_argument("--grab", type=str, default=None, help="GRAB SMPL-X clip path (e.g. s1/mug_drink_1.npz).")
    src.add_argument("--motion", type=Path, default=None, help="Path to an EMR HumanMotion .npz clip.")
    src.add_argument("--recording", type=Path, default=None, help="Path to a recorded .npz or .jsonl pose capture.")
    src.add_argument("--zmq-sub", type=str, default=None, help="Live ZMQ PUB endpoint (e.g. tcp://127.0.0.1:5556).")

    ap.add_argument(
        "--mode",
        choices=("auto", "l1", "l2", "l3"),
        default="auto",
        help="Calibration mode: auto, l1 (14-joint rigid), l2 (14-joint pos-only), or l3 (5-point VR-only).",
    )
    ap.add_argument(
        "--human-model",
        type=str,
        default=None,
        help="Skeleton preset (soma, smplx, openxr, xsens, optitrack, mixamo).",
    )
    ap.add_argument(
        "--joint-map",
        type=Path,
        default=None,
        help="Optional JSON mapping custom joint names to Anchor 1 SOMA names.",
    )
    ap.add_argument(
        "--blind",
        action="store_true",
        help="Skip initial rest frames to force pose-independent calibration.",
    )
    ap.add_argument(
        "--scale-height",
        type=float,
        default=1.0,
        help="Optional scale factor for synthetic stature tests.",
    )
    ap.add_argument(
        "--y-up",
        action="store_true",
        help="Rotate synthetic/motion samples into Y-up to test auto axis normalization.",
    )
    ap.add_argument("--topic", type=str, default="pose", help="ZMQ topic for --zmq-sub (default: pose).")
    ap.add_argument("--duration", type=float, default=12.0, help="Live ZMQ capture duration in seconds (default: 12).")
    ap.add_argument("--min-span-ratio", type=float, default=0.55, help="L3 arm-extension observability gate threshold.")
    ap.add_argument(
        "--strict-observability",
        action="store_true",
        help="Fail with nonzero exit if L3 arms were not extended enough.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=paths.OUTPUTS_DIR / "teleop" / "operator_scaler.json",
        help="Output scaler JSON path (default: outputs/teleop/operator_scaler.json).",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    joint_map: dict[str, str] | None = None
    if args.joint_map is not None:
        joint_map = json.loads(args.joint_map.read_text(encoding="utf-8"))

    human_model = args.human_model
    samples: Any
    if args.zmq_sub is not None:
        samples = _capture_live_zmq(args.zmq_sub, topic=args.topic, duration_s=float(args.duration))
    elif args.recording is not None:
        samples = _load_recording(args.recording)
    else:
        motion: HumanMotion
        if args.synthetic:
            loco_path = Path(__file__).resolve().with_name("locomotion.py")
            spec = importlib.util.spec_from_file_location("_emr_teleop_loco_synth", loco_path)
            assert spec is not None and spec.loader is not None
            loco_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loco_mod)
            motion = loco_mod.generate_synthetic_locomotion_motion(num_frames=180, fps=50.0)
        elif args.lafan1 is not None:
            stem = args.lafan1 if args.lafan1.endswith(".npz") else f"{args.lafan1}.npz"
            motion = load_motion_npz(paths.resolve_data_path(f"lafan1_soma/{stem}"))
        elif args.grab is not None:
            from emr.datasets.grab import load_grab_body

            clip = args.grab if args.grab.endswith(".npz") else f"{args.grab}.npz"
            motion = load_grab_body(paths.default_grab_dir() / clip, fps=60.0)
        else:
            assert args.motion is not None
            motion = load_motion_npz(args.motion)
        samples, inferred_model = _extract_samples_from_motion(
            motion,
            mode=args.mode,
            blind=bool(args.blind),
            scale_height=float(args.scale_height),
            y_up=bool(args.y_up),
        )
        if human_model is None:
            human_model = inferred_model

    try:
        config, report = calibrate_anchor1_operator(
            samples,
            human_model=human_model,
            joint_map=joint_map,
            min_span_ratio=float(args.min_span_ratio),
            strict_observability=bool(args.strict_observability),
        )
    except ValueError as exc:
        print(f"[CALIBRATION REJECTED] {exc}", file=sys.stderr)
        return 2

    out_path = save_anchor1_scaler_json(config, args.out)
    print("=== Anchor 1 Operator Calibration QA ===")
    print(report.summary_text())
    print(f"Saved scaler JSON : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
