# Human-object interaction benchmark

Kinematic whole-body + bimanual hand retargeting with real-size objects (`scale=1.0`), scored on MuJoCo (`src/emr/eval/hoi.py`). Baselines: [baselines.md](baselines.md#human-object-interaction). For exact paper tables (`arXiv 2612.03948`), use `v0.1.9.2`.

See [MetalBrew](any4hdmi_metalbrew.md) for fixed-base arm tracking without object or contact scoring.

## Setup, Robots & Clips

Install with `--extra vis --extra eval` (MuJoCo required), run `fetch_assets.py` + `derive_dex5.py`. Data: GRAB & ARCTIC (`EMR_GRAB_DIR`, `EMR_ARCTIC_DIR`, plus CoACD `--object-parts` / `--arctic-parts`), optional HUMOTO (`scripts/data/hoi/humoto_to_smplx.py` + `humoto_object_parts.py`).

- **Robots**: `unitree_g1_sharpa_wave` (default), `unitree_g1_dex5`, `unitree_h2_sharpa_wave`, `unitree_h2_dex5`, `roboparty_rp1_rp_hand`. *(Note: H2 wrist pitch is ±33° vs G1 ±92.5°.)*
- **Clip lists (`src/emr/configs/datasets/hoi_*.json`)**:
  - `hoi_small17` (main: 11 GRAB + 6 ARCTIC, 6,432 frames @ 30 fps)
  - `hoi_smoke6` (6-clip fast smoke/profile subset), `hoi_h2_batch8` (8 wrist-bound H2 GRAB clips), `hoi_humoto5` (5 unseen HUMOTO clips), `hoi_{tune4,bimanual4,arctic4,grab22}` (dev).

## Running EMR & Scoring

- `hand_first` (default, paper method): floating hands -> whole-body QP -> trajectory Gauss-Newton smooth.
- `hand_first_fast`: cheaper cascade settings (`HOIConfig.fast()`, ~2x faster solve / <= 5% metric budget).
- `two_stage` (alias `arch_b`): keyframe wrist-feasible hand plan -> finger-free body solve with held object as hand link -> finger refit.
- `decoupled`: independent body + hand baseline (`unitree_g1_sharpa_wave`, `roboparty_rp1_rp_hand`).

```bash
# Retarget 17-clip benchmark on cores 0-3 (~5 GB/process), score, and render
uv run python scripts/retarget/hoi.py --clips hoi_small17 --method hand_first --robot unitree_g1_sharpa_wave \
    --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS --cores 0-3
uv run --extra eval python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17 --cores 0-3
uv run python scripts/visualize/hoi_compare.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/vis --cores 0-3
```

## Metrics & Gates (`src/emr/configs/benchmarks/hoi_metrics.json`)

- **7 metric groups**: Contact (`Contact@2/P3`, `Contact@5/P2`, `F1@5`, bimanual sync, head-object), Object & wrist placement, Fingers (direction/tip/pinch), Body fidelity, Physical plausibility (penetrations, foot slide/float, limits), Smoothness (accel/jerk), Solve-only FPS.
- **Per-clip pass gates**: >= 95% contact & near frames within 10 mm (no > 5-frame run > 30 mm; <= 10% false contact on far frames); hand-object / body-object / self / hand-hand pen <= 5 mm; floor pen <= 1 cm; joint accel RMS <= 2.5 rad/s² (p99 <= 10.3), pelvis accel <= 0.64 m/s²; zero limit violations / jumps > 0.5 rad; resting object static, support err <= 2 mm.

## Speed

Solve-only FPS (1 pinned P-core, Intel Core Ultra 7 265K, excludes compile/I/O). Profile & check the 5% metric budget with `scripts/tools/profile_hoi.py --enforce-budget`:

| Benchmark (robot) | Method | Solve (s) | Solve FPS | Gates passed | Notes |
|---|---|---:|---:|---:|---|
| `hoi_smoke6` (1,996 f, G1+SHARPA) | `hand_first` (baseline `2a4df09`) | 26.45 | 75.5 | 5 / 6 | Warm wall 104.7 s |
| `hoi_smoke6` (1,996 f, G1+SHARPA) | `hand_first` | 14.13 | **141.2** | 5 / 6 | Warm wall 14.9 s, 0 compile |
| `hoi_smoke6` (1,996 f, G1+SHARPA) | `hand_first_fast` | 7.12 | **280.5** | 5 / 6 | Warm wall 7.8 s, passes 5% budget |
| `hoi_smoke6` (1,996 f, G1+SHARPA) | `two_stage` | 7.94 | **252.0** | 5 / 6 | 47 / 49 metrics within 5% |
| `hoi_h2_batch8` (1,362 f, H2+SHARPA) | `hand_first` / `two_stage` | 15.85 / 3.81 | 86 / **358** | 1 / 8 -> **5 / 8** | Wrist-out-of-range 14.0% -> 1.0% |
