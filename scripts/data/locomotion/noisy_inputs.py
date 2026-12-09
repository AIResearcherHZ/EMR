"""Noise-augmented copies of AMASS-like SMPL-X clips, for tuning retargeting robustness without touching test data."""

from __future__ import annotations

import argparse
import json
import zlib

import numpy as np


def trunk_pitch(motion) -> np.ndarray:
    """Forward tilt (rad) of the trunk per frame: angle of spine3's up axis (SMPL-X canonical +y) from the world
    vertical, positive when it leans along the pelvis' forward axis (+z).
    """
    up, fwd_h = (
        motion.rotations[:, motion.index("spine3"), :, 1],
        motion.rotations[:, motion.index("pelvis"), :, 2].copy(),
    )
    fwd_h[:, 2] = 0.0
    fwd_h /= np.maximum(np.linalg.norm(fwd_h, axis=1, keepdims=True), 1e-9)
    return np.sign(np.einsum("ti,ti->t", up, fwd_h)) * np.arccos(np.clip(up[:, 2], -1.0, 1.0))


def noise(clip: str, t: int, fps: float, pitch: np.ndarray) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(zlib.crc32(clip.encode()))
    a, c, av, pv, phv = (
        rng.uniform(0.04, 0.08),
        rng.uniform(-0.01, 0.03),
        rng.uniform(0, 0.015),
        rng.uniform(4, 12),
        rng.uniform(0, 2 * np.pi),
    )
    ah, ph, phh, tm = rng.uniform(0, 0.02, 2), rng.uniform(2, 6, 2), rng.uniform(0, 2 * np.pi, 2), np.arange(t) / fps
    d = np.column_stack(
        [
            ah[0] * np.sin(2 * np.pi * tm / ph[0] + phh[0]),
            ah[1] * np.sin(2 * np.pi * tm / ph[1] + phh[1]),
            a * np.sin(pitch) + c + av * np.sin(2 * np.pi * tm / pv + phv),
        ]
    )
    return d, {
        "pitch_gain_m": a,
        "offset_m": c,
        "vertical_drift_m": av,
        "vertical_period_s": pv,
        "horizontal_drift_m": ah.tolist(),
        "horizontal_period_s": ph.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="folder of SMPL-X npz (relative to the EMR data root)")
    ap.add_argument("--dst", required=True, help="output folder (relative to the EMR data root)")
    args = ap.parse_args()
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.human.smplx import load_smplx_npz

    src, dst, summary = paths.DATA_DIR / args.src, paths.DATA_DIR / args.dst, {}
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.npz")):
        m = load_smplx_npz(f)
        d, params = noise(f.stem, m.num_frames, m.fps, trunk_pitch(m))
        with np.load(f, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["trans"] = (np.asarray(data["trans"], dtype=np.float64) + d).astype(data["trans"].dtype)
        data["noise"] = np.str_(json.dumps({"tool": "make_noisy_inputs", "clean": f"{args.src}/{f.name}", **params}))
        np.savez(dst / f.name, **data)
        summary[f.stem] = {**params, "height_bias_p5_p50_p95_m": np.percentile(d[:, 2], [5, 50, 95]).round(4).tolist()}
    (dst / "noise_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
