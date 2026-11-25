"""Noise-augmented copies of AMASS-like SMPL-X clips, for tuning retargeting robustness without
touching test data.

Real conversions and captures carry root-placement errors that leave the feet floating, sinking or
sliding. Only the root translation is corrupted here (joint rotations untouched), per clip with a
seed from the clip name:

* pose-dependent height bias ``a * sin(pitch)``: ``pitch`` the forward tilt of the trunk (spine3's up
  axis from the vertical, signed along the pelvis' forward axis), ``a ~ U(0.04, 0.08)`` m, so stooped
  frames float and lean-back frames sink (as a root fitted to joints whose centres sit off the
  skeleton's);
* a constant height offset ``~ U(-0.01, 0.03)`` m;
* a slow vertical drift: amplitude ``~ U(0, 0.015)`` m, period ``~ U(4, 12)`` s;
* a slow horizontal drift: amplitude ``~ U(0, 0.02)`` m per axis, period ``~ U(2, 6)`` s (feet slide in
  the input).

Run a retargeter on the noisy copies and score it against the clean clips
(``scripts/eval/locomotion.py --reference-dir <clean folder>``).

Usage (EMR venv, from the repository root; folders relative to the data root)::

    uv run python scripts/data/locomotion/noisy_inputs.py \\
        --src datasets/locomotion/lafan1_smplx --dst datasets/locomotion/lafan1_smplx_noisy
"""

from __future__ import annotations

import argparse
import json
import zlib

import numpy as np


def trunk_pitch(motion) -> np.ndarray:
    """Forward tilt (rad) of the trunk per frame: angle of spine3's up axis (SMPL-X canonical +y)
    from the world vertical, positive when it leans along the pelvis' forward axis (+z)."""
    up = motion.rotations[:, motion.index("spine3"), :, 1]
    fwd = motion.rotations[:, motion.index("pelvis"), :, 2]
    fwd_h = fwd.copy()
    fwd_h[:, 2] = 0.0
    fwd_h /= np.maximum(np.linalg.norm(fwd_h, axis=1, keepdims=True), 1e-9)
    tilt = np.arccos(np.clip(up[:, 2], -1.0, 1.0))
    sign = np.sign(np.einsum("ti,ti->t", up, fwd_h))
    return sign * tilt


def noise(clip: str, t: int, fps: float, pitch: np.ndarray) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(zlib.crc32(clip.encode()))
    a = rng.uniform(0.04, 0.08)
    c = rng.uniform(-0.01, 0.03)
    av, pv, phv = rng.uniform(0, 0.015), rng.uniform(4, 12), rng.uniform(0, 2 * np.pi)
    ah, ph, phh = rng.uniform(0, 0.02, 2), rng.uniform(2, 6, 2), rng.uniform(0, 2 * np.pi, 2)
    time = np.arange(t) / fps
    d = np.zeros((t, 3))
    d[:, 2] = a * np.sin(pitch) + c + av * np.sin(2 * np.pi * time / pv + phv)
    for k in range(2):
        d[:, k] = ah[k] * np.sin(2 * np.pi * time / ph[k] + phh[k])
    params = {"pitch_gain_m": a, "offset_m": c, "vertical_drift_m": av, "vertical_period_s": pv,
              "horizontal_drift_m": ah.tolist(), "horizontal_period_s": ph.tolist()}
    return d, params


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder of SMPL-X npz (relative to the EMR data root)")
    ap.add_argument("--dst", required=True, help="output folder (relative to the EMR data root)")
    args = ap.parse_args()
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.human.smplx import load_smplx_npz

    src, dst = paths.DATA_DIR / args.src, paths.DATA_DIR / args.dst
    dst.mkdir(parents=True, exist_ok=True)
    summary = {}
    for f in sorted(src.glob("*.npz")):
        m = load_smplx_npz(f)
        d, params = noise(f.stem, m.num_frames, m.fps, trunk_pitch(m))
        with np.load(f, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        data["trans"] = (np.asarray(data["trans"], dtype=np.float64) + d).astype(data["trans"].dtype)
        data["noise"] = np.str_(json.dumps({"tool": "make_noisy_inputs", "clean": f"{args.src}/{f.name}", **params}))
        np.savez(dst / f.name, **data)
        summary[f.stem] = {**params, "height_bias_p5_p50_p95_m": np.percentile(d[:, 2], [5, 50, 95]).round(4).tolist()}
        print(f.stem, json.dumps(summary[f.stem]), flush=True)
    (dst / "noise_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
