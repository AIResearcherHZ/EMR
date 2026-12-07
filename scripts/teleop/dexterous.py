"""Streaming object-mesh-free dexterous hand teleoperation CLI and replay benchmark.

Streams single-hand or bimanual human hand frames through
:class:`extreme_motion_retargeting.tasks.teleop.DexterousTeleopRetargeter` using 21-keypoint or
MANO hand inputs, proximity-gated thumb-to-finger pinch objectives, pad-normal alignment, and
self / bimanual collision avoidance (no object mesh or object pose required).

Writes ``<out-dir>/<clip>.npz`` and ``<out-dir>/summary.json`` containing
:class:`~extreme_motion_retargeting.tasks.teleop.LatencyStats`, fingertip and pinch errors in
millimetres, and clearance metrics.

Examples::

    uv run python scripts/teleop/dexterous.py --synthetic --robot sharpa_wave
    uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5
    uv run python scripts/teleop/dexterous.py --dataset grab --clip s1/mug_pass_1 --robot sharpa_wave
    uv run python scripts/teleop/dexterous.py --dataset grab --clip s1/mug_pass_1 --input-mode mano

``--input-mode`` picks what a dataset stream sends: ``keypoints`` the 21 keypoints only, ``mano`` the MANO
parameters only (global orient + hand pose, translation, shape when the dataset has one), from which the
retargeter builds the hand with its own MANO model; the datasets' hand poses are relative to the flat hand
(``flat_hand_mean=True``), and the retargeter is built in that convention for them. A left hand that the
dataset loads mirrored has MANO parameters of the mirrored scene only, so it streams its keypoints in both
modes. ``--npz`` streams send what the file holds; ``--mano-flat-hand-mean`` states the file's MANO convention.
The RP Hand is offline-only (its polynomial joint couplings): ``--robot rp_hand`` stops with that reason.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.datasets.grab import MIRROR_X
from extreme_motion_retargeting.tasks.teleop import (
    SHIPPED_DEXTEROUS_ROBOTS,
    DexterousStepResult,
    DexterousTeleopConfig,
    HandSide,
    HandTeleopFrame,
)

StreamItem = HandTeleopFrame | dict[HandSide, HandTeleopFrame]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="sharpa_wave", metavar="{" + ",".join(SHIPPED_DEXTEROUS_ROBOTS) + "}",
                    help="target robot hand")
    ap.add_argument("--input-mode", choices=("keypoints", "mano"), default="keypoints", help="hand input representation")
    ap.add_argument("--side", choices=("right", "left"), default="right", help="active hand side in single-hand mode")
    ap.add_argument("--bimanual", action="store_true", help="stream both right and left hands together")

    ap.add_argument("--npz", type=Path, default=None, help="input hand .npz archive (keypoints, mano_pose, or GRAB file)")
    ap.add_argument("--dataset", choices=("grab", "arctic", "oakink2"), default=None, help="dataset loader name")
    ap.add_argument("--clip", default=None, help="clip or sequence identifier inside --dataset")
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="use deterministic 21-keypoint free-space pinch and bimanual stream generator",
    )
    ap.add_argument("--dataset-root", type=Path, default=None, help="optional dataset root override")
    ap.add_argument("--mano-dir", type=Path, default=None, help="directory containing MANO pickle files")
    ap.add_argument("--mano-flat-hand-mean", action="store_true",
                    help="the --npz file's MANO hand poses are relative to the flat hand (dataset streams always are)")

    ap.add_argument("--max-frames", type=int, default=None, help="limit stream to first N frames")
    ap.add_argument("--fps", type=float, default=None, help="override streaming frame rate (Hz)")
    ap.add_argument("--sqp-iters", type=int, default=None, help="override per-frame SQP iterations")
    ap.add_argument("--pinch-weight", type=float, default=None, help="override thumb-to-finger pinch task weight")
    ap.add_argument("--out-dir", type=Path, default=None, help="output directory for .npz and summary.json")

    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.robot not in SHIPPED_DEXTEROUS_ROBOTS:
        ap.error(_unsupported_robot(args.robot))
    has_dataset = args.dataset is not None or args.clip is not None
    if (args.dataset is None) != (args.clip is None):
        ap.error("--dataset and --clip must be provided together")
    sources = int(bool(args.synthetic)) + int(args.npz is not None) + int(has_dataset)
    if sources != 1:
        ap.error("pass exactly one input source: --synthetic, --npz <path>, or --dataset <name> --clip <id>")
    if args.synthetic and args.input_mode == "mano":
        ap.error("--synthetic generates 21-keypoint frames; use --input-mode keypoints")
    if args.max_frames is not None and args.max_frames < 1:
        ap.error("--max-frames must be >= 1")
    if args.fps is not None and (args.fps <= 0.0 or not math.isfinite(args.fps)):
        ap.error("--fps must be finite and > 0")
    if args.sqp_iters is not None and args.sqp_iters < 1:
        ap.error("--sqp-iters must be >= 1")
    return args


def _unsupported_robot(robot: str) -> str:
    """The message for a ``--robot`` outside :data:`SHIPPED_DEXTEROUS_ROBOTS`: why a known hand cannot be
    teleoperated, else the list of choices."""
    from extreme_motion_retargeting.tasks.teleop.dexterous import teleop_unsupported_reason

    try:
        reason = teleop_unsupported_reason(robot)
    except (FileNotFoundError, KeyError, ValueError):
        reason = None
    return reason or (f"argument --robot: invalid choice: {robot!r} (choose from "
                      f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)})")


def _right_hand_keypoints_at_phase(
    phase: float,
    *,
    wrist_origin: np.ndarray,
    wrist_rot: np.ndarray,
) -> np.ndarray:
    kp_local = np.zeros((21, 3), dtype=np.float64)
    pinch = math.sin(math.pi * min(max(phase, 0.0), 1.0)) ** 2

    finger_z = (0.028, 0.009, -0.010, -0.028)
    mcp_y = (0.084, 0.088, 0.083, 0.075)
    seg_lengths = (
        (0.038, 0.024, 0.018),
        (0.042, 0.026, 0.019),
        (0.039, 0.024, 0.018),
        (0.032, 0.020, 0.016),
    )
    curl_scales = (1.0, 0.55, 0.35, 0.25)

    for f_idx in range(4):
        base = 5 + 4 * f_idx
        mcp = np.array([0.0, mcp_y[f_idx], finger_z[f_idx]], dtype=np.float64)
        kp_local[base] = mcp
        c = pinch * curl_scales[f_idx]
        joint_angles = (0.62 * c, 0.72 * c, 0.48 * c)
        cur = mcp.copy()
        cum_angle = 0.0
        for s_idx, length in enumerate(seg_lengths[f_idx]):
            cum_angle += joint_angles[s_idx]
            direction = np.array([-math.sin(cum_angle), math.cos(cum_angle), 0.0], dtype=np.float64)
            cur = cur + length * direction
            kp_local[base + 1 + s_idx] = cur

    index_tip = kp_local[8].copy()
    cmc = np.array([-0.008, 0.028, 0.030], dtype=np.float64)
    mcp_t = np.array([-0.022, 0.052, 0.040 - 0.008 * pinch], dtype=np.float64)
    open_ip = np.array([-0.034, 0.076, 0.048], dtype=np.float64)
    open_tip = np.array([-0.042, 0.098, 0.052], dtype=np.float64)

    closed_tip = index_tip + np.array([0.0, 0.0, 0.0025], dtype=np.float64)
    tip_t = (1.0 - pinch) * open_tip + pinch * closed_tip
    mid_vec = tip_t - mcp_t
    mid_len = max(float(np.linalg.norm(mid_vec)), 1e-9)
    ip_dir = mid_vec / mid_len
    ip_t = mcp_t + 0.54 * mid_len * ip_dir + (1.0 - pinch) * (open_ip - (mcp_t + 0.54 * (open_tip - mcp_t)))

    kp_local[1] = cmc
    kp_local[2] = mcp_t
    kp_local[3] = ip_t
    kp_local[4] = tip_t

    return wrist_origin[None, :] + kp_local @ wrist_rot.T


def generate_synthetic_dexterous_stream(
    *,
    num_frames: int = 40,
    fps: float = 60.0,
    side: HandSide = "right",
    bimanual: bool = False,
) -> tuple[list[StreamItem], float]:
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")

    phases = np.linspace(0.0, 1.0, num_frames, dtype=np.float64)
    items: list[StreamItem] = []

    for t, ph in enumerate(phases):
        ts = float(t) / float(fps)
        sway = math.sin(2.0 * math.pi * float(ph))
        lift = 0.015 * math.sin(math.pi * float(ph))

        right_origin = np.array([0.085 if bimanual else 0.095, 0.015 + 0.008 * sway, 0.25 + lift], dtype=np.float64)
        right_rot = Rotation.from_euler("zyx", [0.12 * sway, -0.08 * math.sin(math.pi * float(ph)), 0.05 * sway]).as_matrix()
        kp_right = _right_hand_keypoints_at_phase(
            float(ph),
            wrist_origin=right_origin,
            wrist_rot=right_rot,
        )

        if bimanual:
            left_phase = min(1.0, max(0.0, 0.92 * float(ph) + 0.04))
            left_origin_mirrored = np.array([0.085, 0.015 + 0.008 * sway, 0.25 + lift], dtype=np.float64)
            left_rot_mirrored = Rotation.from_euler(
                "zyx", [-0.10 * sway, -0.08 * math.sin(math.pi * left_phase), -0.05 * sway]
            ).as_matrix()
            kp_left_mirrored = _right_hand_keypoints_at_phase(
                left_phase,
                wrist_origin=left_origin_mirrored,
                wrist_rot=left_rot_mirrored,
            )
            kp_left = np.ascontiguousarray(kp_left_mirrored @ MIRROR_X, dtype=np.float64)
            items.append(
                {
                    "right": HandTeleopFrame(
                        side="right",
                        keypoints=kp_right,
                        timestamp=ts,
                    ),
                    "left": HandTeleopFrame(
                        side="left",
                        keypoints=kp_left,
                        timestamp=ts,
                    ),
                }
            )
        elif side == "right":
            items.append(
                HandTeleopFrame(
                    side="right",
                    keypoints=kp_right,
                    timestamp=ts,
                )
            )
        else:
            kp_left = np.ascontiguousarray(kp_right @ MIRROR_X, dtype=np.float64)
            items.append(
                HandTeleopFrame(
                    side="left",
                    keypoints=kp_left,
                    timestamp=ts,
                )
            )

    return items, float(fps)


def _episode_to_frames(
    ep: Any,
    *,
    side: HandSide,
    input_mode: str,
) -> list[HandTeleopFrame]:
    """The frames of one hand of a dataset episode: its 21 keypoints (``input_mode="keypoints"``), or its MANO
    parameters (``"mano"``: global orient + hand pose relative to the flat hand, translation, shape when the
    dataset has one). A left hand loaded mirrored has MANO parameters of the mirrored scene only and sends its
    keypoints (in the world) in both modes."""
    unmirror = side == "left" and ep.meta.get("mirrored") == "x"
    kp_all = np.asarray(ep.hand.keypoints, dtype=np.float64)
    if unmirror:
        kp_all = kp_all @ MIRROR_X
    fps = float(ep.hand.fps)
    mano_in = ep.mano_inputs if input_mode == "mano" and not unmirror else None
    if mano_in is not None and not {"global_orient", "hand_pose"} <= set(mano_in):
        raise SystemExit(f"{ep.meta.get('dataset', 'dataset')} episode has no MANO global_orient / hand_pose: "
                         "use --input-mode keypoints")
    if input_mode == "mano" and unmirror:
        print("note: the left hand is loaded mirrored; it streams its keypoints (MANO only for the right hand)",
              file=sys.stderr)
    frames: list[HandTeleopFrame] = []
    for t in range(len(kp_all)):
        ts = float(t) / fps
        if mano_in is None:
            frames.append(HandTeleopFrame(side=side, keypoints=kp_all[t], timestamp=ts))
            continue
        mp = np.concatenate([np.asarray(mano_in["global_orient"][t]).reshape(-1),
                             np.asarray(mano_in["hand_pose"][t]).reshape(-1)])
        mt = np.asarray(mano_in["transl"][t], dtype=np.float64) if mano_in.get("transl") is not None else None
        betas = mano_in.get("betas")
        mb = None
        if betas is not None:
            b = np.asarray(betas, dtype=np.float64)
            mb = (b[t] if b.ndim == 2 else b).reshape(-1)
        frames.append(HandTeleopFrame(side=side, mano_pose=mp, mano_betas=mb, mano_trans=mt, timestamp=ts))
    return frames


def _load_dataset_stream(
    args: argparse.Namespace,
) -> tuple[list[StreamItem], float, str]:
    target_fps = args.fps if args.fps is not None else 30.0
    sides: tuple[HandSide, ...] = ("right", "left") if args.bimanual else (args.side,)
    episodes: dict[HandSide, Any] = {}

    if args.dataset == "grab":
        from extreme_motion_retargeting.datasets.grab import load_grab_sequence

        contact_hands = "both" if args.bimanual else args.side
        for s in sides:
            episodes[s] = load_grab_sequence(
                args.clip,
                args.dataset_root,
                mano_dir=args.mano_dir,
                fps=target_fps,
                side=s,
                contact_hands=contact_hands,
                load_table=False,
            )
    elif args.dataset == "arctic":
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence

        contact_hands = "both" if args.bimanual else args.side
        for s in sides:
            episodes[s] = load_arctic_sequence(
                args.clip,
                args.dataset_root,
                mano_dir=args.mano_dir,
                fps=target_fps,
                side=s,
                contact_hands=contact_hands,
            )
    else:
        from extreme_motion_retargeting.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest
        from extreme_motion_retargeting.paths import CONFIG_DIR

        manifest_path = CONFIG_DIR / "datasets" / "oakink2_sub48.json"
        entries = read_oakink2_manifest(manifest_path)
        match = next(
            (e for e in entries if e.get("id") == args.clip or e.get("clip") == args.clip or e.get("sequence") == args.clip),
            None,
        )
        if match is None:
            raise SystemExit(f"OakInk2 clip {args.clip!r} not found in {manifest_path.name}")
        for s in sides:
            episodes[s] = load_oakink2_clip(match, args.dataset_root, mano_dir=args.mano_dir, fps=target_fps, side=s)

    primary_ep = episodes["right"] if "right" in episodes else episodes[args.side]
    per_side = {
        s: _episode_to_frames(
            ep,
            side=s,
            input_mode=args.input_mode,
        )
        for s, ep in episodes.items()
    }
    n_frames = min(len(v) for v in per_side.values())
    if args.max_frames is not None:
        n_frames = min(n_frames, args.max_frames)

    if args.bimanual:
        items: list[StreamItem] = [
            {"right": per_side["right"][t], "left": per_side["left"][t]}
            for t in range(n_frames)
        ]
    else:
        items = list(per_side[args.side][:n_frames])

    clip_label = f"{args.dataset}_" + str(args.clip).replace("/", "_").replace(":", "_").removesuffix(".npz")
    return items, float(primary_ep.hand.fps), clip_label


def _load_npz_stream(
    args: argparse.Namespace,
) -> tuple[list[StreamItem], float, str]:
    candidates = [args.npz, paths.resolve_repo_path(args.npz), paths.resolve_data_path(args.npz)]
    resolved = next((c for c in candidates if c.is_file()), None)
    if resolved is None:
        raise SystemExit(f"hand npz file not found: {args.npz}")

    with np.load(resolved, allow_pickle=False) as f:
        files = set(f.files)
        fps = float(args.fps) if args.fps is not None else (float(f["fps"]) if "fps" in files else 60.0)

        def _side_frames(side: HandSide, prefix: str = "") -> list[HandTeleopFrame]:
            kp_key = f"{prefix}keypoints" if f"{prefix}keypoints" in files else ("keypoints" if not prefix else None)
            mp_key = f"{prefix}mano_pose" if f"{prefix}mano_pose" in files else ("mano_pose" if not prefix else None)
            if kp_key is None and mp_key is None:
                raise SystemExit(f"{resolved.name}: missing {prefix}keypoints or {prefix}mano_pose")
            kp_arr = np.asarray(f[kp_key], dtype=np.float64) if kp_key is not None else None
            mp_arr = np.asarray(f[mp_key], dtype=np.float64) if mp_key is not None else None
            mt_key = f"{prefix}mano_trans" if f"{prefix}mano_trans" in files else ("mano_trans" if "mano_trans" in files and not prefix else None)
            mb_key = f"{prefix}mano_betas" if f"{prefix}mano_betas" in files else ("mano_betas" if "mano_betas" in files else None)
            verts_key = f"{prefix}vertices" if f"{prefix}vertices" in files else ("vertices" if "vertices" in files and not prefix else None)
            norms_key = f"{prefix}vertex_normals" if f"{prefix}vertex_normals" in files else ("vertex_normals" if "vertex_normals" in files and not prefix else None)

            mt_arr = np.asarray(f[mt_key], dtype=np.float64) if mt_key is not None else None
            mb_arr = np.asarray(f[mb_key], dtype=np.float64) if mb_key is not None else None
            verts_arr = np.asarray(f[verts_key], dtype=np.float64) if verts_key is not None else None
            norms_arr = np.asarray(f[norms_key], dtype=np.float64) if norms_key is not None else None

            if kp_arr is not None:
                total = len(kp_arr)
            else:
                assert mp_arr is not None
                total = len(mp_arr)
            if args.max_frames is not None:
                total = min(total, args.max_frames)
            out: list[HandTeleopFrame] = []
            for t in range(total):
                use_kp = kp_arr[t] if (kp_arr is not None and (args.input_mode == "keypoints" or mp_arr is None)) else None
                use_mp = mp_arr[t] if mp_arr is not None else None
                out.append(
                    HandTeleopFrame(
                        side=side,
                        keypoints=use_kp,
                        vertices=verts_arr[t] if verts_arr is not None else None,
                        vertex_normals=norms_arr[t] if norms_arr is not None else None,
                        mano_pose=use_mp,
                        mano_betas=mb_arr[t] if (mb_arr is not None and mb_arr.ndim == 2) else mb_arr,
                        mano_trans=mt_arr[t] if mt_arr is not None else None,
                        timestamp=float(t) / fps,
                    )
                )
            return out

        if args.bimanual:
            r_prefix = "right_" if ("right_keypoints" in files or "right_mano_pose" in files) else ""
            l_prefix = "left_" if ("left_keypoints" in files or "left_mano_pose" in files) else ""
            if not l_prefix:
                raise SystemExit(f"{resolved.name}: --bimanual requires left_keypoints or left_mano_pose")
            r_frames = _side_frames("right", r_prefix)
            l_frames = _side_frames("left", l_prefix)
            n = min(len(r_frames), len(l_frames))
            items: list[StreamItem] = [{"right": r_frames[t], "left": l_frames[t]} for t in range(n)]
        else:
            pref = f"{args.side}_" if (f"{args.side}_keypoints" in files or f"{args.side}_mano_pose" in files) else ""
            items = list(_side_frames(args.side, pref))

    return items, fps, resolved.stem


def load_dexterous_stream(
    args: argparse.Namespace,
) -> tuple[list[StreamItem], float, str]:
    if args.synthetic:
        n_frames = args.max_frames if args.max_frames is not None else 40
        fps = args.fps if args.fps is not None else 60.0
        items, stream_fps = generate_synthetic_dexterous_stream(
            num_frames=n_frames,
            fps=fps,
            side=args.side,
            bimanual=bool(args.bimanual),
        )
        label = "synthetic_bimanual" if args.bimanual else f"synthetic_{args.side}"
        return items, stream_fps, label
    if args.npz is not None:
        return _load_npz_stream(args)
    return _load_dataset_stream(args)


def build_dexterous_config(args: argparse.Namespace, fps: float) -> DexterousTeleopConfig:
    overrides: dict[str, Any] = {"fps": float(fps)}
    if args.sqp_iters is not None:
        overrides["sqp_iters"] = int(args.sqp_iters)
    if args.pinch_weight is not None:
        overrides["pinch_weight"] = float(args.pinch_weight)
    return DexterousTeleopConfig.from_robot(
        args.robot,
        side=args.side,
        bimanual=bool(args.bimanual),
        input_mode=args.input_mode,
        **overrides,
    )


def summarize_dexterous_steps(steps: Sequence[DexterousStepResult]) -> dict[str, Any]:
    tip_mm = np.asarray([float(s.tip_pos_error_m) * 1000.0 for s in steps], dtype=np.float64)
    pinch_mm = np.asarray([float(s.pinch_error_m) * 1000.0 for s in steps], dtype=np.float64)
    q_arr = np.stack([s.q for s in steps], axis=0)
    nonfinite = int(np.count_nonzero(~np.isfinite(q_arr)))
    if steps and steps[0].left_q is not None:
        lq_arr = np.stack([s.left_q for s in steps if s.left_q is not None], axis=0)
        nonfinite += int(np.count_nonzero(~np.isfinite(lq_arr)))

    gaps = [float(s.hand_gap_mm) for s in steps if s.hand_gap_mm is not None and math.isfinite(float(s.hand_gap_mm))]

    clearance: dict[str, Any] = {"nonfinite_frames": nonfinite}
    if gaps:
        g_arr = np.asarray(gaps, dtype=np.float64)
        clearance["hand_gap_min_mm"] = float(g_arr.min())
        clearance["hand_gap_mean_mm"] = float(g_arr.mean())

    return {
        "tip_pos_error_mean_mm": float(tip_mm.mean()) if tip_mm.size else 0.0,
        "tip_pos_error_max_mm": float(tip_mm.max()) if tip_mm.size else 0.0,
        "pinch_error_mean_mm": float(pinch_mm.mean()) if pinch_mm.size else 0.0,
        "pinch_error_min_mm": float(pinch_mm.min()) if pinch_mm.size else 0.0,
        "pinch_error_max_mm": float(pinch_mm.max()) if pinch_mm.size else 0.0,
        "clearance": clearance,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from extreme_motion_retargeting.solvers import configure_jax_env

    configure_jax_env()
    paths.use_relative_warning_paths()

    items, fps, clip_name = load_dexterous_stream(args)
    cfg = build_dexterous_config(args, fps)

    from extreme_motion_retargeting.tasks.teleop import DexterousTeleopRetargeter

    # the datasets' MANO hand poses are relative to the flat hand
    flat = args.dataset is not None or bool(args.mano_flat_hand_mean)
    retargeter = DexterousTeleopRetargeter(cfg.robot, config=cfg, mano_flat_hand_mean=flat)

    first_item = items[0]
    cal_frame = first_item["right"] if isinstance(first_item, Mapping) else first_item
    cal = retargeter.calibrate(cal_frame)
    retargeter.warmup()
    retargeter.reset()

    dt = 1.0 / float(fps)
    steps = [retargeter.step(item, dt=dt) for item in items]
    stats = retargeter.latency_stats()

    metrics = summarize_dexterous_steps(steps)

    out_dir = args.out_dir if args.out_dir is not None else Path("teleop_dexterous") / cfg.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "robot": cfg.robot,
        "side": cfg.side,
        "bimanual": bool(cfg.bimanual),
        "input_mode": cfg.input_mode,
        "clip": clip_name,
        "fps": float(fps),
        "hand_scale": float(cal.hand_scale),
    }
    paths.check_relative(meta)

    arrays: dict[str, Any] = {
        "q": np.stack([s.q for s in steps], axis=0),
        "wrist_pos": np.stack([s.wrist_pose.pos for s in steps], axis=0),
        "wrist_quat_wxyz": np.stack([s.wrist_pose.quat_wxyz for s in steps], axis=0),
        "joint_pos": np.stack([s.joint_pos for s in steps], axis=0),
        "fingertip_pos": np.stack([s.fingertip_pos for s in steps], axis=0),
        "tip_pos_error_m": np.asarray([s.tip_pos_error_m for s in steps], dtype=np.float64),
        "pinch_error_m": np.asarray([s.pinch_error_m for s in steps], dtype=np.float64),
        "latency_ms": np.asarray([s.latency_ms for s in steps], dtype=np.float64),
        "fps": np.float64(fps),
        "robot": np.str_(cfg.robot),
        "side": np.str_(cfg.side),
        "bimanual": np.bool_(cfg.bimanual),
        "meta_json": np.str_(json.dumps(meta, sort_keys=True)),
    }
    if cfg.bimanual and all(s.left_q is not None for s in steps):
        arrays["left_q"] = np.stack([s.left_q for s in steps if s.left_q is not None], axis=0)
        if all(s.left_joint_pos is not None for s in steps):
            arrays["left_joint_pos"] = np.stack(
                [s.left_joint_pos for s in steps if s.left_joint_pos is not None], axis=0
            )
        if all(s.left_fingertip_pos is not None for s in steps):
            arrays["left_fingertip_pos"] = np.stack(
                [s.left_fingertip_pos for s in steps if s.left_fingertip_pos is not None], axis=0
            )
        gap_vals = [float(s.hand_gap_mm) for s in steps if s.hand_gap_mm is not None]
        if len(gap_vals) == len(steps):
            arrays["hand_gap_mm"] = np.asarray(gap_vals, dtype=np.float64)

    npz_path = out_dir / f"{clip_name}.npz"
    np.savez(npz_path, **arrays)

    latency_dict = dataclasses.asdict(stats)
    summary: dict[str, Any] = {
        "robot": cfg.robot,
        "side": cfg.side,
        "bimanual": bool(cfg.bimanual),
        "input_mode": cfg.input_mode,
        "clip": clip_name,
        "frames": len(steps),
        "fps": float(fps),
        "out_npz": npz_path.name,
        "calibration": {"hand_scale": float(cal.hand_scale)},
        "latency": latency_dict,
        "latency_ms": {
            "mean_ms": float(stats.mean_ms),
            "p50_ms": float(stats.p50_ms),
            "p95_ms": float(stats.p95_ms),
            "p99_ms": float(stats.p99_ms),
            "max_ms": float(stats.max_ms),
        },
        "tip_pos_error_mean_mm": metrics["tip_pos_error_mean_mm"],
        "tip_pos_error_max_mm": metrics["tip_pos_error_max_mm"],
        "pinch_error_mean_mm": metrics["pinch_error_mean_mm"],
        "pinch_error_min_mm": metrics["pinch_error_min_mm"],
        "pinch_error_max_mm": metrics["pinch_error_max_mm"],
        "clearance": metrics["clearance"],
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print(
        f"{clip_name} ({cfg.robot}, bimanual={int(cfg.bimanual)}): {len(steps)} frames, "
        f"p50={stats.p50_ms:.2f} ms ({stats.hz:.1f} Hz), "
        f"tip={metrics['tip_pos_error_mean_mm']:.2f} mm, "
        f"pinch_min={metrics['pinch_error_min_mm']:.2f} mm -> {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
