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

from extreme_motion_retargeting import paths

SHIPPED_DEXTEROUS_ROBOTS: tuple[str, ...] = (
    "sharpa_wave",
    "unitree_dex5",
    "linker_hand_l20",
    "linker_hand_o6",
    "brainco_revo2",
)


def _unsupported_robot(robot: str) -> str:
    """The message for a ``--robot`` outside :data:`SHIPPED_DEXTEROUS_ROBOTS`: why a known hand cannot be
    teleoperated, else the list of choices."""
    from extreme_motion_retargeting.tasks.teleop.dexterous import teleop_unsupported_reason

    try:
        reason = teleop_unsupported_reason(robot)
    except (FileNotFoundError, KeyError, ValueError):
        reason = None
    return reason or f"argument --robot: invalid choice: {robot!r} (choose from {', '.join(SHIPPED_DEXTEROUS_ROBOTS)})"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--robot",
        default="sharpa_wave",
        metavar="{" + ",".join(SHIPPED_DEXTEROUS_ROBOTS) + "}",
        help="target robot hand",
    )
    ap.add_argument(
        "--input-mode", choices=("keypoints", "mano"), default="keypoints", help="hand input representation"
    )
    ap.add_argument("--side", choices=("right", "left"), default="right", help="active hand side in single-hand mode")
    ap.add_argument("--bimanual", action="store_true", help="stream both right and left hands together")
    ap.add_argument(
        "--npz", type=Path, default=None, help="input hand .npz archive (keypoints, mano_pose, or GRAB file)"
    )
    ap.add_argument("--dataset", choices=("grab", "arctic", "oakink2"), default=None, help="dataset loader name")
    ap.add_argument("--clip", default=None, help="clip or sequence identifier inside --dataset")
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="use deterministic 21-keypoint free-space pinch and bimanual stream generator",
    )
    ap.add_argument("--dataset-root", type=Path, default=None, help="optional dataset root override")
    ap.add_argument("--mano-dir", type=Path, default=None, help="directory containing MANO pickle files")
    ap.add_argument(
        "--mano-flat-hand-mean",
        action="store_true",
        help="the --npz file's MANO hand poses are relative to the flat hand (dataset streams always are)",
    )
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
    if int(bool(args.synthetic)) + int(args.npz is not None) + int(has_dataset) != 1:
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


def _right_hand_keypoints_at_phase(phase: float, *, wrist_origin, wrist_rot):
    import numpy as np

    kp = np.zeros((21, 3), dtype=np.float64)
    pinch = math.sin(math.pi * min(max(phase, 0.0), 1.0)) ** 2
    segs = ((0.038, 0.024, 0.018), (0.042, 0.026, 0.019), (0.039, 0.024, 0.018), (0.032, 0.020, 0.016))
    for f_idx, (my, fz, curl) in enumerate(
        zip((0.084, 0.088, 0.083, 0.075), (0.028, 0.009, -0.010, -0.028), (1.0, 0.55, 0.35, 0.25), strict=True)
    ):
        base = 5 + 4 * f_idx
        mcp = np.array([0.0, my, fz], dtype=np.float64)
        kp[base], c, cur, cum = mcp, pinch * curl, mcp.copy(), 0.0
        for s_idx, length in enumerate(segs[f_idx]):
            cum += (0.62 * c, 0.72 * c, 0.48 * c)[s_idx]
            cur = cur + length * np.array([-math.sin(cum), math.cos(cum), 0.0], dtype=np.float64)
            kp[base + 1 + s_idx] = cur
    mcp_t = np.array([-0.022, 0.052, 0.040 - 0.008 * pinch], dtype=np.float64)
    open_ip = np.array([-0.034, 0.076, 0.048], dtype=np.float64)
    open_tip = np.array([-0.042, 0.098, 0.052], dtype=np.float64)
    tip_t = (1.0 - pinch) * open_tip + pinch * (kp[8] + np.array([0.0, 0.0, 0.0025], dtype=np.float64))
    mid_vec = tip_t - mcp_t
    kp[1], kp[2], kp[4] = [-0.008, 0.028, 0.030], mcp_t, tip_t
    kp[3] = mcp_t + 0.54 * mid_vec + (1.0 - pinch) * (open_ip - (mcp_t + 0.54 * (open_tip - mcp_t)))
    return wrist_origin[None, :] + kp @ wrist_rot.T


def generate_synthetic_dexterous_stream(
    *, num_frames: int = 40, fps: float = 60.0, side: str = "right", bimanual: bool = False
):
    """A synthetic pinch (close and open) hand keypoint stream (no MANO model or dataset)."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from extreme_motion_retargeting.tasks.teleop.types import HandTeleopFrame

    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and > 0")
    mirror_x = np.diag([-1.0, 1.0, 1.0])
    items = []
    for t, ph in enumerate(np.linspace(0.0, 1.0, num_frames, dtype=np.float64)):
        ts = float(t) / float(fps)
        sway = math.sin(2.0 * math.pi * float(ph))
        lift = 0.015 * math.sin(math.pi * float(ph))
        r_orig = np.array([0.085 if bimanual else 0.095, 0.015 + 0.008 * sway, 0.25 + lift], dtype=np.float64)
        r_rot = Rotation.from_euler(
            "zyx", [0.12 * sway, -0.08 * math.sin(math.pi * float(ph)), 0.05 * sway]
        ).as_matrix()
        kp_r = _right_hand_keypoints_at_phase(float(ph), wrist_origin=r_orig, wrist_rot=r_rot)
        if bimanual:
            l_ph = min(1.0, max(0.0, 0.92 * float(ph) + 0.04))
            l_rot = Rotation.from_euler(
                "zyx", [-0.10 * sway, -0.08 * math.sin(math.pi * l_ph), -0.05 * sway]
            ).as_matrix()
            kp_l = np.ascontiguousarray(
                _right_hand_keypoints_at_phase(
                    l_ph, wrist_origin=np.array([0.085, 0.015 + 0.008 * sway, 0.25 + lift]), wrist_rot=l_rot
                )
                @ mirror_x,
                dtype=np.float64,
            )
            items.append(
                {
                    "right": HandTeleopFrame(side="right", keypoints=kp_r, timestamp=ts),
                    "left": HandTeleopFrame(side="left", keypoints=kp_l, timestamp=ts),
                }
            )
        else:
            items.append(
                HandTeleopFrame(
                    side=side,
                    keypoints=kp_r if side == "right" else np.ascontiguousarray(kp_r @ mirror_x, dtype=np.float64),
                    timestamp=ts,
                )
            )
    return items, float(fps)


def _episode_to_frames(ep: Any, *, side: str, input_mode: str):
    """The frames of one hand of a dataset episode: its 21 keypoints (``input_mode="keypoints"``), or its MANO
    parameters (``"mano"``: global orient + hand pose relative to the flat hand, translation, shape when the
    dataset has one). A left hand loaded mirrored has MANO parameters of the mirrored scene only and sends its
    keypoints (in the world) in both modes."""
    import numpy as np
    from extreme_motion_retargeting.tasks.teleop.types import HandTeleopFrame

    unmirror = side == "left" and ep.meta.get("mirrored") == "x"
    kp_all = np.asarray(ep.hand.keypoints, dtype=np.float64) @ (np.diag([-1.0, 1.0, 1.0]) if unmirror else np.eye(3))
    fps = float(ep.hand.fps)
    mano_in = ep.mano_inputs if input_mode == "mano" and not unmirror else None
    if mano_in is not None and not {"global_orient", "hand_pose"} <= set(mano_in):
        raise SystemExit(
            f"{ep.meta.get('dataset', 'dataset')} episode has no MANO global_orient / hand_pose: "
            "use --input-mode keypoints"
        )
    if input_mode == "mano" and unmirror:
        print(
            "note: the left hand is loaded mirrored; it streams its keypoints (MANO only for the right hand)",
            file=sys.stderr,
        )
    if mano_in is None:
        return [HandTeleopFrame(side=side, keypoints=kp_all[t], timestamp=float(t) / fps) for t in range(len(kp_all))]
    b = None if mano_in.get("betas") is None else np.asarray(mano_in["betas"], dtype=np.float64)
    return [
        HandTeleopFrame(
            side=side,
            mano_pose=np.concatenate(
                [np.asarray(mano_in["global_orient"][t]).reshape(-1), np.asarray(mano_in["hand_pose"][t]).reshape(-1)]
            ),
            mano_betas=None if b is None else (b[t] if b.ndim == 2 else b).reshape(-1),
            mano_trans=np.asarray(mano_in["transl"][t], dtype=np.float64)
            if mano_in.get("transl") is not None
            else None,
            timestamp=float(t) / fps,
        )
        for t in range(len(kp_all))
    ]


def _load_dataset_stream(args: argparse.Namespace):
    target_fps = args.fps if args.fps is not None else 30.0
    sides = ("right", "left") if args.bimanual else (args.side,)
    contact_hands = "both" if args.bimanual else args.side
    episodes = {}
    if args.dataset == "grab":
        from extreme_motion_retargeting.datasets.grab import load_grab_sequence

        episodes = {
            s: load_grab_sequence(
                args.clip,
                args.dataset_root,
                mano_dir=args.mano_dir,
                fps=target_fps,
                side=s,
                contact_hands=contact_hands,
                load_table=False,
            )
            for s in sides
        }
    elif args.dataset == "arctic":
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence

        episodes = {
            s: load_arctic_sequence(
                args.clip,
                args.dataset_root,
                mano_dir=args.mano_dir,
                fps=target_fps,
                side=s,
                contact_hands=contact_hands,
            )
            for s in sides
        }
    else:
        from extreme_motion_retargeting.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest

        manifest_path = paths.CONFIG_DIR / "datasets" / "oakink2_sub48.json"
        entries = read_oakink2_manifest(manifest_path)
        match = next((e for e in entries if args.clip in (e.get("id"), e.get("clip"), e.get("sequence"))), None)
        if match is None:
            raise SystemExit(f"OakInk2 clip {args.clip!r} not found in {manifest_path.name}")
        episodes = {
            s: load_oakink2_clip(match, args.dataset_root, mano_dir=args.mano_dir, fps=target_fps, side=s)
            for s in sides
        }
    primary_ep = episodes.get("right") or episodes[args.side]
    per_side = {s: _episode_to_frames(ep, side=s, input_mode=args.input_mode) for s, ep in episodes.items()}
    n_frames = min([*(len(v) for v in per_side.values()), *([args.max_frames] if args.max_frames is not None else [])])
    items = (
        [{"right": per_side["right"][t], "left": per_side["left"][t]} for t in range(n_frames)]
        if args.bimanual
        else list(per_side[args.side][:n_frames])
    )
    return (
        items,
        float(primary_ep.hand.fps),
        f"{args.dataset}_" + str(args.clip).replace("/", "_").replace(":", "_").removesuffix(".npz"),
    )


def _load_npz_stream(args: argparse.Namespace):
    import numpy as np
    from extreme_motion_retargeting.tasks.teleop.types import HandTeleopFrame

    candidates = (args.npz, paths.resolve_repo_path(args.npz), paths.resolve_data_path(args.npz))
    resolved = next((c for c in candidates if c.is_file()), None)
    if resolved is None:
        raise SystemExit(f"hand npz file not found: {args.npz}")
    with np.load(resolved, allow_pickle=False) as f:
        files = set(f.files)
        fps = float(args.fps) if args.fps is not None else (float(f["fps"]) if "fps" in files else 60.0)

        def _side_frames(side: str, prefix: str = ""):
            def _get(name: str, allow_bare: bool = False):
                k = (
                    f"{prefix}{name}"
                    if f"{prefix}{name}" in files
                    else (name if (allow_bare or not prefix) and name in files else None)
                )
                return None if k is None else np.asarray(f[k], dtype=np.float64)

            kp_arr = _get("keypoints")
            mp_arr = _get("mano_pose")
            if kp_arr is None and mp_arr is None:
                raise SystemExit(f"{resolved.name}: missing {prefix}keypoints or {prefix}mano_pose")
            mt_arr = _get("mano_trans")
            mb_arr = _get("mano_betas", allow_bare=True)
            verts_arr = _get("vertices")
            norms_arr = _get("vertex_normals")
            total = min(
                [
                    len(kp_arr) if kp_arr is not None else len(mp_arr),
                    *([args.max_frames] if args.max_frames is not None else []),
                ]
            )
            return [
                HandTeleopFrame(
                    side=side,
                    keypoints=kp_arr[t]
                    if (kp_arr is not None and (args.input_mode == "keypoints" or mp_arr is None))
                    else None,
                    vertices=verts_arr[t] if verts_arr is not None else None,
                    vertex_normals=norms_arr[t] if norms_arr is not None else None,
                    mano_pose=mp_arr[t] if mp_arr is not None else None,
                    mano_betas=mb_arr[t] if (mb_arr is not None and mb_arr.ndim == 2) else mb_arr,
                    mano_trans=mt_arr[t] if mt_arr is not None else None,
                    timestamp=float(t) / fps,
                )
                for t in range(total)
            ]

        if args.bimanual:
            r_pref = "right_" if ("right_keypoints" in files or "right_mano_pose" in files) else ""
            l_pref = "left_" if ("left_keypoints" in files or "left_mano_pose" in files) else ""
            if not l_pref:
                raise SystemExit(f"{resolved.name}: --bimanual requires left_keypoints or left_mano_pose")
            r_frames = _side_frames("right", r_pref)
            l_frames = _side_frames("left", l_pref)
            items = [{"right": r_frames[t], "left": l_frames[t]} for t in range(min(len(r_frames), len(l_frames)))]
        else:
            items = list(
                _side_frames(
                    args.side,
                    f"{args.side}_" if (f"{args.side}_keypoints" in files or f"{args.side}_mano_pose" in files) else "",
                )
            )
    return items, fps, resolved.stem


def load_dexterous_stream(args: argparse.Namespace):
    """Frames, fps and clip name of the CLI arguments (synthetic, ``--npz`` or a dataset clip)."""
    if args.synthetic:
        items, stream_fps = generate_synthetic_dexterous_stream(
            num_frames=args.max_frames if args.max_frames is not None else 40,
            fps=args.fps if args.fps is not None else 60.0,
            side=args.side,
            bimanual=bool(args.bimanual),
        )
        return items, stream_fps, ("synthetic_bimanual" if args.bimanual else f"synthetic_{args.side}")
    return _load_npz_stream(args) if args.npz is not None else _load_dataset_stream(args)


def build_dexterous_config(args: argparse.Namespace, fps: float):
    """The dexterous teleop config of the CLI arguments."""
    from extreme_motion_retargeting.tasks.teleop import DexterousTeleopConfig

    overrides: dict[str, Any] = {
        "fps": float(fps),
        **({"sqp_iters": int(args.sqp_iters)} if args.sqp_iters is not None else {}),
        **({"pinch_weight": float(args.pinch_weight)} if args.pinch_weight is not None else {}),
    }
    return DexterousTeleopConfig.from_robot(
        args.robot, side=args.side, bimanual=bool(args.bimanual), input_mode=args.input_mode, **overrides
    )


def summarize_dexterous_steps(steps: Sequence[Any]) -> dict[str, Any]:
    """Tip and pinch error statistics (mm) and non-finite counts of the steps."""
    import numpy as np

    tip_mm = np.asarray([float(s.tip_pos_error_m) * 1000.0 for s in steps], dtype=np.float64)
    pinch_mm = np.asarray([float(s.pinch_error_m) * 1000.0 for s in steps], dtype=np.float64)
    nonfinite = (
        (
            int(np.count_nonzero(~np.isfinite(np.stack([s.q for s in steps], axis=0))))
            + (
                int(np.count_nonzero(~np.isfinite(np.stack([s.left_q for s in steps if s.left_q is not None], axis=0))))
                if steps[0].left_q is not None
                else 0
            )
        )
        if steps
        else 0
    )
    gaps = [float(s.hand_gap_mm) for s in steps if s.hand_gap_mm is not None and math.isfinite(float(s.hand_gap_mm))]
    clearance: dict[str, Any] = {
        "nonfinite_frames": nonfinite,
        **({"hand_gap_min_mm": float(min(gaps)), "hand_gap_mean_mm": float(np.mean(gaps))} if gaps else {}),
    }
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
    import numpy as np
    from extreme_motion_retargeting.solvers import configure_jax_env
    from extreme_motion_retargeting.tasks.teleop import DexterousTeleopRetargeter

    configure_jax_env()
    paths.use_relative_warning_paths()
    items, fps, clip_name = load_dexterous_stream(args)
    cfg = build_dexterous_config(args, fps)
    # the datasets' MANO hand poses are relative to the flat hand
    rt = DexterousTeleopRetargeter(
        cfg.robot, config=cfg, mano_flat_hand_mean=args.dataset is not None or bool(args.mano_flat_hand_mean)
    )
    cal = rt.calibrate(items[0]["right"] if isinstance(items[0], Mapping) else items[0])
    rt.warmup()
    rt.reset()
    steps = [rt.step(item, dt=1.0 / float(fps)) for item in items]
    stats = rt.latency_stats()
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
        for attr, key in (("left_joint_pos", "left_joint_pos"), ("left_fingertip_pos", "left_fingertip_pos")):
            if all(getattr(s, attr) is not None for s in steps):
                arrays[key] = np.stack([getattr(s, attr) for s in steps], axis=0)
        gap_vals = [float(s.hand_gap_mm) for s in steps if s.hand_gap_mm is not None]
        if len(gap_vals) == len(steps):
            arrays["hand_gap_mm"] = np.asarray(gap_vals, dtype=np.float64)
    npz_path = out_dir / f"{clip_name}.npz"
    np.savez(npz_path, **arrays)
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
        "latency": dataclasses.asdict(stats),
        "latency_ms": {k: float(getattr(stats, k)) for k in ("mean_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")},
        **metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"{clip_name} ({cfg.robot}, bimanual={int(cfg.bimanual)}): {len(steps)} frames, "
        f"p50={stats.p50_ms:.2f} ms ({stats.hz:.1f} Hz), tip={metrics['tip_pos_error_mean_mm']:.2f} mm, "
        f"pinch_min={metrics['pinch_error_min_mm']:.2f} mm -> {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
