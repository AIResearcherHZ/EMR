# Benchmarks

> **Reproducing [arXiv 2612.03948](https://arxiv.org/abs/2612.03948)**: paper tables used the `0.1.x` solver line. Check out tag `v0.1.9.2` (`release/0.1`) for exact paper reproduction; `0.2.x` prioritizes speed and jitter fixes.

| Benchmark | Robots | Datasets | Scorer |
|---|---|---|---|
| [Locomotion](locomotion.md) | Unitree G1 / H2 | LAFAN1 (Unitree-40), 100STYLE (`bench800`), BONES-SEED (`bench1200`) | `scripts/eval/locomotion.py` |
| [Dexterous](dexterous.md) | SHARPA Wave, Dex5-1 | GRAB 100 & bimanual, ARCTIC, OakInk2 | `scripts/eval/compare_dexterous_runs.py` |
| [HOI](hoi.md) | G1/H2 + SHARPA/Dex5-1 | GRAB + ARCTIC (`hoi_small17`), HUMOTO (`hoi_humoto5`) | `scripts/eval/hoi.py` |
| [MetalBrew](any4hdmi_metalbrew.md) | Dual Arm, Semi | Any4HDMI (12 datasets, 17,908 clips per robot, fork only) | `scripts/eval/metalbrew.py` |
| [Baselines](baselines.md) | All tasks | Pinned commits, configs & caveats for every compared method | External repos (not bundled) |

The [MetalBrew report](any4hdmi_metalbrew.md) covers EMR 0.2.9 on fixed-base arms without a floating root. It reports full-corpus joint limits and jerk, plus LAFAN tracking, wrist acceleration and direction reversals. Its wall time includes compilation and I/O.

## Shared conventions

- **Roots**: `EMR_DATA_DIR` (`data/`), `EMR_OUTPUTS_DIR` (`outputs/`), `EMR_CACHE_DIR` (`cache/`). Raw releases live in `data/raw_datasets/<task>/<dataset>/`, converted `.npz` clips in `data/datasets/<task>/<set>/`, body models in `data/body_models/`.
- **Splits**: defined in `src/emr/configs/benchmarks/*.json` (locomotion) and `src/emr/configs/datasets/*.json` (dexterous / HOI). Tuning splits never overlap test scores.
- **Speed for the paper benchmarks**: **solve-only FPS** (excludes startup, compile, preprocessing, I/O), measured on an Intel Core Ultra 7 265K (20 cores).
- **Shared locomotion format** (`RetargetResult`, `src/emr/eval/formats.py`): one `.npz` per clip with `qpos [T, 7+n]` (base xyz + wxyz + joints), `joint_names`, `fps`, `reference`, `reference_start`, and `meta_json` (`solve_s`). HOI uses `HOIResult` (`emr_hoi_result_v1`).

```python
from emr.eval.formats import RetargetResult

RetargetResult(method="gmr", robot="unitree_g1", fps=30.0, qpos=qpos, joint_names=names,
               reference="datasets/locomotion/lafan1_soma/walk1_subject1.npz",
               meta={"solve_s": 12.3}).save("outputs/runs/gmr/walk1_subject1.npz")
```
