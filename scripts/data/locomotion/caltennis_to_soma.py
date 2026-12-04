"""Convert HuggingFace CalTennis 3D stroke joints (nosuke113/caltennis-human-stroke-joints) to EMR SOMA .npz.

CalTennis 3D stroke clips come from monocular GVHMR estimates on distant court cameras (13-17 m) and
carry strong high-frequency jitter, vertical ground drift and foot skating. By default this script
runs the input-level motion corrector (:mod:`extreme_motion_retargeting.human.corrector`) before
reconstructing continuous 3D joint orientations into EMR's native SOMA 77-joint format.

Pass ``--no-correct`` to write an uncorrected baseline copy for before/after ablation comparisons.

Examples::

    uv run python scripts/data/locomotion/caltennis_to_soma.py
    uv run python scripts/data/locomotion/caltennis_to_soma.py --clips clip_0000 clip_0001
    uv run python scripts/data/locomotion/caltennis_to_soma.py --no-correct \\
        --dst datasets/locomotion/caltennis_soma_raw
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.corrector import (
    SMPLX22_NAMES,
    CorrectorConfig,
    correct_smplx22_joints,
    reconstruct_smplx22_to_soma,
)


def convert_clip(src_npz: Path, dst_npz: Path, meta_row: dict, cfg: CorrectorConfig,
                 apply_corrector: bool = True) -> dict:
    with np.load(src_npz, allow_pickle=False) as z:
        names = tuple(str(n) for n in z["joint_names"])
        if names != SMPLX22_NAMES:
            raise ValueError(f"{src_npz.name}: unexpected joint_names")
        raw = np.asarray(z["joints_global"], dtype=np.float64)
        fps = float(z["fps"]) if "fps" in z else 30.0
        detected = np.asarray(z["person_detected"], dtype=bool) if "person_detected" in z else None

    if apply_corrector:
        joints, diag = correct_smplx22_joints(raw, fps=fps, person_detected=detected, config=cfg)
        rot_cfg = cfg
    else:
        # Minimal vertical shift only so raw clips sit near z=0 for fair comparison; no denoising/locking
        joints = raw.copy()
        low_toe = float(np.percentile(np.minimum(joints[:, 10, 1], joints[:, 11, 1]), 5))
        joints[:, :, 1] -= (low_toe - cfg.sole_below_toe_m)
        dt = 1.0 / fps
        acc = float(np.percentile(np.linalg.norm(np.diff(joints[:, [20, 21]], n=2, axis=0), axis=-1) / (dt * dt), 95))
        foot_y = np.minimum(joints[:, 10, 1], joints[:, 11, 1])
        drift = float(np.percentile(foot_y, 90) - np.percentile(foot_y, 5))
        diag = {
            "missing_frames": int((~detected).sum()) if detected is not None else 0,
            "root_jumps": 0,
            "joint_spikes": 0,
            "raw_foot_y_drift_m": drift,
            "post_foot_y_drift_m": drift,
            "stance_fraction": 0.0,
            "raw_wrist_p95_acc_mps2": acc,
            "post_wrist_p95_acc_mps2": acc,
            "mean_joint_disp_mm": 0.0,
        }
        rot_cfg = dataclasses.replace(cfg, rot_smooth_sigma_s=0.0)

    out = reconstruct_smplx22_to_soma(joints, fps=fps, config=rot_cfg)
    out["source_file"] = np.str_(meta_row["file"])
    out["stroke_type"] = np.str_(meta_row.get("stroke_type", ""))
    out["converter"] = np.str_(json.dumps({
        "tool": "caltennis_to_soma",
        "corrected": apply_corrector,
        "corrector": dataclasses.asdict(cfg) if apply_corrector else None,
        "clip_id": meta_row["clip_id"],
        "stroke_type": meta_row.get("stroke_type", ""),
    }))
    dst_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst_npz, **out)
    return {"clip_id": meta_row["clip_id"], "stroke_type": meta_row.get("stroke_type", ""),
            "frames": int(len(joints)), **diag}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="raw_datasets/locomotion/caltennis_stroke_joints",
                    help="CalTennis stroke joints folder (relative to EMR data root or absolute)")
    ap.add_argument("--dst", default="datasets/locomotion/caltennis_soma",
                    help="output folder (relative to EMR data root or absolute)")
    ap.add_argument("--clips", nargs="*", default=None, help="optional subset of clip_ids (e.g. clip_0000)")
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N clips")
    ap.add_argument("--no-correct", action="store_true", help="disable the input-level motion corrector (ablation)")
    ap.add_argument("--root-cutoff-hz", type=float, default=CorrectorConfig.root_cutoff_hz)
    ap.add_argument("--body-cutoff-hz", type=float, default=CorrectorConfig.body_cutoff_hz)
    ap.add_argument("--arm-cutoff-hz", type=float, default=CorrectorConfig.arm_cutoff_hz)
    ap.add_argument("--rot-smooth-sigma", type=float, default=CorrectorConfig.rot_smooth_sigma_s)
    args = ap.parse_args(argv)

    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else paths.DATA_DIR / args.raw_dir
    dst_dir = Path(args.dst) if Path(args.dst).is_absolute() else paths.DATA_DIR / args.dst
    rows = [json.loads(line) for line in (raw_dir / "metadata.jsonl").read_text().splitlines() if line.strip()]
    if args.clips:
        wanted = set(args.clips)
        rows = [r for r in rows if r["clip_id"] in wanted]
    if args.limit is not None:
        rows = rows[: args.limit]
    if not rows:
        raise SystemExit("no CalTennis clips matched")

    cfg = CorrectorConfig(
        root_cutoff_hz=args.root_cutoff_hz,
        body_cutoff_hz=args.body_cutoff_hz,
        arm_cutoff_hz=args.arm_cutoff_hz,
        rot_smooth_sigma_s=args.rot_smooth_sigma,
    )
    dst_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for r in rows:
        stem = f"{r['clip_id']}_{r['stroke_type']}"
        info = convert_clip(raw_dir / r["file"], dst_dir / f"{stem}.npz", r, cfg,
                            apply_corrector=not args.no_correct)
        summary.append(info)

    raw_drift = np.median([s["raw_foot_y_drift_m"] for s in summary])
    post_drift = np.median([s["post_foot_y_drift_m"] for s in summary])
    raw_acc = np.median([s["raw_wrist_p95_acc_mps2"] for s in summary])
    post_acc = np.median([s["post_wrist_p95_acc_mps2"] for s in summary])
    total_spikes = sum(s["joint_spikes"] for s in summary)
    total_missing = sum(s["missing_frames"] for s in summary)
    (dst_dir / "conversion_summary.json").write_text(json.dumps({
        "corrected": not args.no_correct,
        "num_clips": len(summary),
        "median_raw_foot_y_drift_m": float(raw_drift),
        "median_post_foot_y_drift_m": float(post_drift),
        "median_raw_wrist_p95_acc_mps2": float(raw_acc),
        "median_post_wrist_p95_acc_mps2": float(post_acc),
        "total_joint_spikes_repaired": int(total_spikes),
        "total_missing_frames_repaired": int(total_missing),
        "clips": summary,
    }, indent=1))
    print(f"Converted {len(summary)} CalTennis clips -> {dst_dir} (corrected={not args.no_correct})")
    print(f"  median foot-Y drift: {raw_drift*100:.1f} cm -> {post_drift*100:.1f} cm")
    print(f"  median wrist p95 accel: {raw_acc:.1f} -> {post_acc:.1f} m/s^2")
    print(f"  repaired: {total_missing} missing-detection frames, {total_spikes} joint spikes")


if __name__ == "__main__":
    main()
