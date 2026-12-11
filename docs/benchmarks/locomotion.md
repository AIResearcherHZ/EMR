# Locomotion benchmark

For shoulder-relative upper-body tracking on the fixed-base MetalBrew robots, see the [Any4HDMI comparison](any4hdmi_metalbrew.md). Its ground-depth metric uses the installation height of each target scene.

Whole-body human motion retargeted to the Unitree G1 (29 DoF) and Unitree H2 (31 DoF): the
datasets, conversions and splits, how EMR is run and scored, the metrics and the speed protocol
(the results are in the paper). The baselines are described in
[baselines.md](baselines.md#locomotion); roots, data layout and the result format in
[README.md](README.md).

> **Reproducing the paper.** `0.2.0` uses the rewritten single-shape locomotion solver and default
> jitter/self-collision fixes, so its numbers differ slightly from the paper tables; use `v0.1.9.2`
> (`release/0.1`) to reproduce the paper exactly.

In the repository: the dataset converters (`scripts/data/locomotion/`), the splits
(`src/emr/configs/benchmarks/`), the retargeting entry point
(`scripts/retarget/locomotion.py`), the metrics (`src/emr/eval/locomotion.py`)
and the scorer (`scripts/eval/locomotion.py`).

## Getting the data

The datasets are licensed and not bundled. Download each from its publisher into
`<data>/raw_datasets/locomotion/<dataset>/` (or point a converter at it with `--raw-dir` /
`--bvh-dir`):

| dataset | official source | licence | raw input |
|---|---|---|---|
| LAFAN1 (Ubisoft La Forge) | github.com/ubisoft/ubisoft-laforge-animation-dataset | CC BY-NC-ND 4.0: conversions are never published | `lafan1/`: 77 BVH clips, 30 fps, Y-up, cm |
| 100STYLE (Mason et al. 2022) | Zenodo record 8127870 | CC BY 4.0 | `100style/100STYLE/`: 810 BVH clips at 60 fps and `Frame_Cuts.csv` |
| BONES-SEED (Bones Studio, metadata v004) | Hugging Face `bones-studio/seed` (gated: accept the licence there) | Bones Studio licence: academic non-commercial use or small start-ups; confidential, no redistribution or public mirrors; credit "Motion Data by Bones Studio" | `bones_seed/`: `soma_uniform/bvh/` (142,220 SOMA77 BVH moves, 120 fps, Y-up, cm, one uniform skeleton; half are mirrored `_M` copies), `metadata/`, `soma_shapes/` |

Body models: SMPL-X from smpl-x.is.tue.mpg.de (MPI licence; SMPL-X conversions are never
published) under `<data>/body_models/smplx/`. SOMA (NVIDIA SOMA-X, Apache-2.0) is EMR's default
human model for locomotion; the SMPL-X conversions exist because several baselines read only SMPL-X,
and every method is scored against the SMPL-X conversion of the same clips.

Conversions go to `<data>/datasets/locomotion/<set>/`, one `.npz` per clip. Each converter states
its environment in its docstring (the SOMA converters need SOMA-X and Kimodo, the SMPL-X ones
`lafan_to_smplx`, smplx and torch; repositories, pinned commits and set-up:
[scripts/data/README.md](../../scripts/data/README.md#converter-environments)); the values below are
the ones used for the benchmark sets.

| set | converter | what it does |
|---|---|---|
| `lafan1_soma` | `lafan1_to_soma.py` | LAFAN1 BVH to SOMA-X directly (no SMPL-X): joint frames from the clips' opening T-poses, legs used for the root fit, SOMA's trunk, neck and shoulders fitted to each subject's motion, flat BVH feet kept flat, unanimated toes bent up where they would go through the floor; whole clips, 30 fps |
| `lafan1_smplx` | `lafan1_to_smplx.py` | the upstream `lafan_to_smplx` conversion, run on the CPU; whole clips, 30 fps |
| `100style_soma_bench800` | `100style_to_soma.py --windows 100style_bench800 --ground-offset -0.0421` | the split's windows, 60 to 30 fps |
| `100style_smplx_bench800` | `100style_to_smplx.py --windows 100style_bench800 --ground-offset 0.0069` | the same windows in SMPL-X (not published) |
| `bones_seed_soma` | `bones_seed_to_soma.py` | a lossless rewrite of the SOMA BVH into SOMA-X `.npz`, every 4th frame (120 to 30 fps) |
| `bones_seed_smplx` | `bones_seed_to_smplx.py --split bones_seed_bench1200 --ground-offset 0.0048` | bench1200 only: rotation transfer as for 100STYLE, then a per-move pose fit to markers attached to the SOMA joints (motion error 6.5 mm median; the SMPL-X and SOMA joints keep a constant joint-definition offset of about 40 mm); never published |

`bones_seed_splits.py` rebuilds the two BONES-SEED splits from the metadata. `noisy_inputs.py`
writes the root-corrupted copy of a tuning set (robustness tuning only).

## Splits

Each split is `src/emr/configs/benchmarks/<name>.json`: `role` (test, tuning or
full), `clips`, and `windows_60fps` {clip: [start, stop)} in 60 fps source frames where a split uses
part of a clip. Tuning splits are only used to choose EMR's settings; the results are scored once
on the test splits.

- **`lafan1_unitree40`** (test): the 40 LAFAN1 clips for which Unitree published retargeted G1
  references (Hugging Face `lvhaidong/LAFAN1_Retargeting_Dataset`, folder `g1/`; also UMR's
  evaluation set). Whole clips, 264,705 frames. 7 of them are also in EMR's tuning set
  (`emr_tuning_clips`).
- **`lafan1_unitree33`** (test): Unitree-40 without those 7 clips (`dance1_subject2`,
  `fallAndGetUp1_subject1`, `fight1_subject2`, `jumps1_subject1`, `run1_subject2`,
  `sprint1_subject2`, `walk1_subject1`).
- **`lafan1_tune21`, `lafan1_tune28`** (tuning): tune28 is tune21 plus those 7 clips; a copy with
  corrupted root translation (pose-dependent height bias, offsets and slow drift) tunes robustness.
  The 16 `obstacles` clips where the performer stands on steps or boxes (every joint at least 10 cm
  above the floor while a foot is still, for at least 10 frames) are left out, since a flat-floor
  retargeter cannot follow them; each split lists them under `removed_clips`. No test split contains
  such clips.
- **`100style_bench800`** (test): 100 styles x 8 motion types (BR BW FR FW ID SR SW TR1), the
  middle 10 s of each official `Frame_Cuts` span (600 source frames at 60 fps, 300 at 30 fps;
  shorter spans whole); TR2 / TR3 left out.
- **`100style_bench200`** (test): every 4th style of bench800 (25 styles x 8 types), for methods too
  slow for 800 clips.
- **`100style_tune`** (tuning): 358 windows of 10 s outside bench800's frames (every second style,
  first or last 10 s of each span) plus the 10 TR2 / TR3 clips.
- **`bones_seed_flat`** (full): every BONES-SEED move except the 6,058 where the performer stands,
  sits or lands on something above the floor (boxes, ladders, stairs, chairs, benches, pads, bars or
  railings in the metadata props; climbing, vaulting or "flying down"; or the same raised-support
  test as LAFAN1's step clips), listed under `removed_clips` with the reasons. 136,162 moves
  (mirrored copies kept), 29,994,559 frames at 30 fps (277.7 h). Only EMR runs on it (throughput).
- **`bones_seed_bench1200`** (test): 1,200 moves of `bones_seed_flat` without the mirrored copies,
  stratified by the metadata `category` in proportion to its frames, seed 20261113, 267,521 frames
  (about the size of LAFAN1 Unitree-40). The baselines are compared on it; methods too slow for it
  run every 4th move (bench300).

## Running EMR

Setup: `uv sync --python 3.11 --extra eval` and `uv run python scripts/setup/fetch_assets.py`
(robot models, [docs/ASSETS.md](../ASSETS.md)).

`scripts/retarget/locomotion.py` reads SMPL-X or SOMA-X `.npz` files or folders (`--motion`;
relative paths resolve against the repository, then the data root and its `datasets/<task>/`
folders), picks the registered config of `<body model> -> <robot>`
(`src/emr/configs/locomotion/`), and writes `<out-dir>/<clip>.npz` and
`summary.json` under the outputs root. EMR is run in four settings: the two inputs (SOMA, SMPL-X),
each without and with self-collision avoidance (on by default; `--no-self-collision` turns it off).
The paper's main tables report the runs without it; the runs with it are the self-collision
ablation:

```bash
SPLIT=src/emr/configs/benchmarks/lafan1_unitree40.json
clips() { uv run python -c "import json, sys; print(' '.join(sys.argv[1] + '/' + c + '.npz' for c in json.load(open('$SPLIT'))['clips']))" "$1"; }
for ROBOT in unitree_g1 unitree_h2; do
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_soma) --devices 4 --no-self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr_soma
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_soma) --devices 4 --self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr_soma_sca
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_smplx) --devices 4 --no-self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr
  uv run python scripts/retarget/locomotion.py --robot $ROBOT --motion $(clips lafan1_smplx) --devices 4 --self-collision --out-dir runs/lafan1_unitree40/$ROBOT/emr_sca
done
```

100STYLE uses the converted windows directly (`--motion 100style_soma_bench800`, `--motion
100style_smplx_bench800`); BONES-SEED uses the split's moves of `bones_seed_soma` and
`bones_seed_smplx` (`SPLIT=.../bones_seed_bench1200.json`). `--devices N` batches clips over N CPU
devices (more devices, more frames per second); `--max-frames` keeps the first frames for a quick look.

## Scoring

```bash
uv run --extra eval python scripts/eval/locomotion.py \
    --run emr=runs/lafan1_unitree40/unitree_g1/emr --run emr_sca=runs/lafan1_unitree40/unitree_g1/emr_sca \
    --out eval/lafan1_unitree40/unitree_g1
# SOMA-input runs (and any method that read another conversion of the same frames) are scored
# against the SMPL-X conversion
uv run --extra eval python scripts/eval/locomotion.py --run emr_soma=runs/lafan1_unitree40/unitree_g1/emr_soma \
    --reference-dir datasets/locomotion/lafan1_smplx --out eval/lafan1_unitree40/unitree_g1_soma
```

`--run NAME=DIR` takes a folder of `<clip>.npz` (relative to the outputs root): EMR's output or any
method's output in the shared result format; `--clips` limits the clips; `--reference-dir`
replaces each clip's human motion with the file of the same stem in that folder (relative to the
data root; same frames). It writes `<out>/eval.json` (per-clip rows and per-run means over clips)
and `<out>/eval.md`. The robot is scored on EMR's MuJoCo model of it
(`src/emr/eval/robot_model.py`).

## Metrics

All in `src/emr/eval/locomotion.py` (its docstrings hold the full definitions);
the human motion is scaled to the robot by the leg ratio. The main metrics:

- **MPJPE / global MPJPE** (mm): mean position error over 12 limb joints, root-relative and in the
  world (H2O).
- **PHUMA fidelity** (%): frames whose mean joint position error is below 10 cm and whose mean
  orientation error (9 limb directions and the pelvis) is below 10 deg (PHUMA).
- **Pelvis rotation error** (deg).
- **Foot penetration > 2 mm** (% of frames): the true foot geometry below the floor (EMR's
  threshold; ReActor's 1 cm and EMR's 1 / 3 / 5 mm are in `eval.json`).
- **Foot floating** (% of frames where the human foot is in contact and the robot sole is more
  than 3 cm above the floor) and **foot sliding** (cm/s, horizontal foot speed during human foot
  contact).
- **Self-penetration > 1 cm** (% of frames; pairs in one kinematic chain ignored, ReActor).
- **Joint jumps** (% of frames whose largest single-step joint change exceeds 0.5 rad, NMR).
- **Joint jerk RMS** (rad/s³).

Also in `eval.json`: limb-direction and end-effector errors, joint-limit margin (0.05 rad, NMR) and
violations (1 mrad tolerance), velocity limits (PHUMA feasibility), ground penetration of the other
links. Floor and self-collision metrics are scored on the robot's evaluation geometry (true foot
meshes and the visual meshes of links without collision geometry); the `bench_*` keys repeat them
on the collision geoms only (a foot's sole points from its collision spheres where it has any).

## Speed

Solve-only frames per second (no start-up, compilation, preprocessing or writing). EMR's speed is
measured on a subset of each test split (LAFAN1: every 4th clip; 100STYLE: every 8th clip;
BONES-SEED: every 10th move) with `--devices 1 --bucket 64` (clip lengths padded to multiples of 64
frames, so compiled programs are reused). Each job is single-threaded (OpenMP, MKL and OpenBLAS
limited to one thread) and pinned to one performance core; six jobs run at a time, on performance
cores 2-7 of an otherwise idle Intel Core Ultra 7 265K. Throughput grows with `--devices` and with
the number of processes. Each baseline is timed on its own solve only ([baselines.md](baselines.md)).

## Results

EMR's results on the three test splits, next to the baselines, are reported in the paper; the
commands above reproduce EMR's runs and scores.
