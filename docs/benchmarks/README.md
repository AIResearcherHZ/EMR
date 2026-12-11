# Benchmarks

The fork also reports [fixed-base MetalBrew conversion, smoothness and tracking benchmarks](any4hdmi_metalbrew.md). These runs use Any4HDMI and are separate from the paper tables.

How EMR is compared with other retargeting methods. Each benchmark document gives the data (official
sources, licences, conversion), the clip lists, the exact commands to run EMR and score it, the
metrics and the speed protocol. The results are reported in the paper.

> **Reproducing the paper.** The tables in [arXiv 2612.03948](https://arxiv.org/abs/2612.03948)
> were produced on the `0.1.x` solver line. `0.2.0` rewrites the solvers for speed (faster dexterous
> approximations and the unified 36-DoF HOI body solver), so its numbers differ slightly from the
> paper; check out `v0.1.9.2` (the `release/0.1` branch) to reproduce the paper's tables.

- **[Locomotion](locomotion.md)**: whole-body human motion (SOMA or SMPL-X) to the Unitree G1 and H2,
  on LAFAN1 (Unitree-40), 100STYLE (bench800) and BONES-SEED (bench1200); scored on tracking, floor
  contact (penetration, floating, sliding), self-penetration, joint jumps, smoothness and speed.
- **[Dexterous](dexterous.md)**: a MANO hand with an object (GRAB, ARCTIC, OakInk2; one hand and two
  hands) to the SHARPA Wave and the Unitree Dex5-1; scored on contact with the human's contact points,
  penetration, hand shape, wrist pose, smoothness and speed.
- **[Human-object interaction](hoi.md)**: whole body with both hands on an object (GRAB and ARCTIC
  clips) to the G1 or H2 with SHARPA Wave or Dex5-1 hands; scored on contact, object placement, body
  fidelity, penetration, smoothness, speed and per-clip gates.
- **[Baselines](baselines.md)**: every compared method per task (code, commit, licence, inputs, what
  was configured, caveats).

In the repository: the metric code, the split and clip-list definitions, the dataset converters and
loaders, and these documents. The code that runs each baseline (wrappers, input and output
converters) is not part of this repository.

## Roots and layout

All paths are relative to named roots, each configurable:

| root | default | environment variable |
|---|---|---|
| data | `data/` | `EMR_DATA_DIR` |
| outputs | `outputs/` | `EMR_OUTPUTS_DIR` |
| cache (rebuildable) | `cache/` | `EMR_CACHE_DIR` |

Under the data root:

- `raw_datasets/{locomotion,dexterous,hoi}/<dataset>/`: the datasets as published (licensed, not
  bundled);
- `datasets/{locomotion,dexterous,hoi}/<set>/`: converted motions (e.g. SOMA or SMPL-X `.npz`);
- `body_models/`: SMPL-X, MANO.

Each baseline runs from its own repository in its own environment, outside EMR's.

## Splits

`src/emr/configs/benchmarks/*.json` (locomotion) and
`src/emr/configs/datasets/*.json` (dexterous and HOI) define the clip lists and
windows (clip names, and frame windows where a list uses part of a clip), no paths. Splits marked as
tuning sets are only used to choose EMR's settings; results are scored once on the test splits.

## Result format

For locomotion, every method's output, EMR's included, is written one `.npz` per clip in the
method-agnostic format of `src/emr/eval/formats.py` (`RetargetResult`):

| key | content |
|---|---|
| `format` | `emr_result_v1` |
| `method`, `robot` | method name, robot registry key |
| `fps` | frame rate |
| `qpos` | `[T, 7 + n]`: floating-base position, wxyz orientation, then the joint positions |
| `joint_names` | the `n` joints of `qpos`, in order (joints a method does not drive: 0, listed in `meta["fixed_joints"]`) |
| `base_link` | the floating-base link: a humanoid's pelvis, a hand's wrist link |
| `reference`, `reference_root` | the reference human motion, relative to the named root (`data`) |
| `reference_start` | first reference frame the trajectory covers |
| `meta_json` | free-form JSON: solve-only time (`solve_s`), settings, notes |

```python
from emr.eval.formats import RetargetResult

RetargetResult(method="gmr", robot="unitree_g1", fps=30.0, qpos=qpos, joint_names=names,
               reference="datasets/locomotion/lafan1_soma/walk1_subject1.npz",
               meta={"solve_s": 12.3}).save("outputs/runs/gmr/walk1_subject1.npz")
```

Converting a method's native output: take its floating-base pose in a z-up world (wxyz quaternion),
map its joints by name onto the robot's, resample to the reference frame rate if the method changes
it, and set `reference_start` when it drops leading frames.

The other tasks store their own formats, one file per clip: dexterous runs are the run folders of
`scripts/retarget/dexterous.py`, and HOI results are `HOIResult` files
(`src/emr/tasks/hoi/types.py`, format `emr_hoi_result_v1`).

## Scoring

- Locomotion: `scripts/eval/locomotion.py --run NAME=DIR ... --out DIR`; metrics in
  `src/emr/eval/locomotion.py`.
- Dexterous: every run of `scripts/retarget/dexterous.py` stores the contact-fidelity metrics of
  `src/emr/eval/metrics.py` per clip (via `eval/grab_bench.py`);
  `scripts/eval/compare_dexterous_runs.py` compares run folders.
- Human-object interaction: `scripts/eval/hoi.py --run NAME=DIR ... --clips LIST --out NAME`;
  metrics in `src/emr/eval/hoi.py`, metric groups and gates in
  `src/emr/configs/benchmarks/hoi_metrics.json`.

Speed is always reported solve-only: no start-up, compilation, preprocessing or writing. Each
document states the number of processes, threads or devices; all speeds were measured on one machine
with an Intel Core Ultra 7 265K (20 cores).
