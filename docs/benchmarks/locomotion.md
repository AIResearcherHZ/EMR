# Locomotion benchmark

Whole-body retargeting to Unitree G1 (29 DoF) and H2 (31 DoF). Baselines: [baselines.md](baselines.md#locomotion). For exact paper tables (`arXiv 2612.03948`), use `v0.1.9.2`.

See [MetalBrew](any4hdmi_metalbrew.md) for shoulder-relative tracking on fixed-base robots.

## Data & Splits

Download raw datasets into `data/raw_datasets/locomotion/<dataset>/` and convert to `data/datasets/locomotion/<set>/` via `scripts/data/locomotion/` (converter envs in [scripts/data/README.md](../../scripts/data/README.md#converter-environments)):

| Dataset | Source & Licence | Converted sets (30 fps) | Test splits (`configs/benchmarks/*.json`) |
|---|---|---|---|
| **LAFAN1** | [ubisoft-laforge-animation-dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0) | `lafan1_soma`, `lafan1_smplx` | `lafan1_unitree40` (40 clips, 265k frames), `lafan1_unitree33` (excludes 7 tuning clips) |
| **100STYLE** | Zenodo `8127870` (CC BY 4.0) | `100style_{soma,smplx}_bench800` | `100style_bench800` (800 x 10 s), `100style_bench200` (200 clips for slow baselines) |
| **BONES-SEED** | HF `bones-studio/seed` (Bones Studio gated licence) | `bones_seed_soma`, `bones_seed_smplx` | `bones_seed_bench1200` (1,200 moves, 268k frames), `bones_seed_flat` (136k moves, 278 h throughput) |

SOMA is EMR's default input; every method is evaluated against the SMPL-X conversion (`--reference-dir`) on MuJoCo (`src/emr/eval/robot_model.py`). Tuning splits: `lafan1_tune21/28`, `100style_tune`.

## Running EMR

Paper main tables use `--no-self-collision`; default runs (`--self-collision`) are the self-collision ablation:

```bash
SPLIT=src/emr/configs/benchmarks/lafan1_unitree40.json
clips() { uv run python -c "import json, sys; print(' '.join(sys.argv[1] + '/' + c + '.npz' for c in json.load(open('$SPLIT'))['clips']))" "$1"; }
for ROBOT in unitree_g1 unitree_h2; do
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_soma) --devices 4 --no-self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr_soma
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_soma) --devices 4 --self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr_soma_sca
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_smplx) --devices 4 --no-self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr
done
```

## Scoring & Metrics

```bash
uv run --extra eval python scripts/eval/locomotion.py \
    --run emr=runs/lafan1_unitree40/unitree_g1/emr --out eval/lafan1_unitree40/unitree_g1
# Score SOMA runs against SMPL-X reference
uv run --extra eval python scripts/eval/locomotion.py --run emr_soma=runs/lafan1_unitree40/unitree_g1/emr_soma \
    --reference-dir datasets/locomotion/lafan1_smplx --out eval/lafan1_unitree40/unitree_g1_soma
```

Key metrics (`src/emr/eval/locomotion.py`, human scaled by leg ratio):
- **Tracking**: root-relative & global **MPJPE** (mm, 12 limb joints), **PHUMA fidelity** (% frames < 10 cm & < 10°), **pelvis rot err** (deg).
- **Contacts & collisions**: **foot pen > 2 mm** (%), **foot floating** (> 3 cm during contact, %), **foot sliding** (cm/s), **self-pen > 1 cm** (%).
- **Smoothness**: **joint jumps > 0.5 rad** (%), **joint jerk RMS** (rad/s³).

## Speed

Solve-only FPS measured single-threaded (`--devices 1 --bucket 64`, 1 P-core each, 6 jobs in parallel on cores 2–7 of an Intel Core Ultra 7 265K) on subsampled splits (1/4 LAFAN1, 1/8 100STYLE, 1/10 BONES-SEED).
