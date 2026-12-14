---
name: emr
description: Help a user install, run, understand and extend EMR (Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands), a CPU-only toolkit that retargets human motion to robots - SOMA / SMPL-X body motion to Unitree G1 / H2 / R1 / R1 Air, Tien Kung 3.0, AgiBot X2 / A3, Booster K1 / T1, RoboParty RP1, LimX Oli, Fourier N1 and EngineAI PM01 / T800 humanoids (locomotion), MANO hands holding objects to SHARPA Wave / Unitree Dex5-1 / Wuji Hand 2.2 / RoboParty RP Hand / Linker Hand L20 / O6 / BrainCo Revo2 hands (dexterous), whole-body human-object interaction to humanoids with hands (HOI), and causal streaming teleoperation of all fourteen humanoids and six of the hands. Use for any task in this repository - setting it up, preparing GRAB / ARCTIC / OakInk2 / LAFAN1 / 100STYLE / HUMOTO data, retargeting their own motions, evaluating or visualising results, reading the code, or adding a robot, dataset or setting.
---

# EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands

EMR is a Python package (`src/emr/`) with command-line scripts (`scripts/`). Every
optimization runs on frax (JAX kinematics, QPs solved by ElastiQP) on the CPU in float64; no GPU.

| Task | Human input | Robots (`--robot`) | Script |
|---|---|---|---|
| Locomotion | SOMA or SMPL-X body motion, one `.npz` per clip | `unitree_g1`, `unitree_h2`, `tienkung`, `agibot_x2`, `agibot_a3`, `booster_k1`, `booster_t1`, `roboparty_rp1`, `limx_oli`, `fourier_n1`, `engineai_pm01`, `engineai_t800`, `unitree_r1`, `unitree_r1_air` | `scripts/retarget/locomotion.py` |
| Dexterous | MANO hand + object mesh and poses: GRAB, ARCTIC, OakInk2; one or two hands | `sharpa_wave`, `unitree_dex5`, `wuji_hand2`, `rp_hand`, `linker_hand_l20`, `linker_hand_o6`, `brainco_revo2` | `scripts/retarget/dexterous.py` |
| HOI | SMPL-X body + both MANO hands + object: GRAB, ARCTIC, HUMOTO | `unitree_g1_sharpa_wave`, `unitree_g1_dex5`, `unitree_h2_sharpa_wave`, `unitree_h2_dex5`, `roboparty_rp1_rp_hand` | `scripts/retarget/hoi.py` |
| Teleop (locomotion) | Causal frame-by-frame `FullBodyFrame`, `FivePointFrame`, `FourPointFrame`, or `Anchor5Frame` | `unitree_g1`, `unitree_h2`, `tienkung`, `agibot_x2`, `agibot_a3`, `booster_k1`, `booster_t1`, `roboparty_rp1`, `limx_oli`, `fourier_n1`, `engineai_pm01`, `engineai_t800`, `unitree_r1`, `unitree_r1_air` (`SHIPPED_LOCOMOTION_ROBOTS`) | `scripts/teleop/locomotion.py` |
| Teleop (Anchor 1) | Zero-IK 50 Hz sparse `H'_5` (Protocol v5, `hprime.npz`), L1/L2/L3 unknown-skeleton calibration, dual-thread `brainco_revo2` hands, and CPU MuJoCo Sim-Deploy | `unitree_g1` (+ `brainco_revo2`) | `scripts/teleop/anchor1.py`, `scripts/teleop/calibrate_operator.py`, `scripts/teleop/anchor1_sim.py` |
| Teleop (dexterous) | Causal frame-by-frame object-mesh-free 21 keypoints or MANO hand, single-hand or bimanual | `sharpa_wave`, `unitree_dex5`, `linker_hand_l20`, `linker_hand_o6`, `brainco_revo2`, `rp_hand` (`SHIPPED_DEXTEROUS_ROBOTS`) | `scripts/teleop/dexterous.py` |

## How to help

1. **Work from the repository root** (the folder with `pyproject.toml`). Read `README.md`, then the
   document for the user's question:
   `docs/INSTALL.md` (environment, robot models, data), `docs/GETTING_STARTED.md` (commands and
   Python API per task), `docs/TELEOP.md` (causal streaming teleoperation), `docs/benchmarks/` (datasets, splits, metrics, baselines),
   `docs/ASSETS.md` (robot models and their licences).
2. **Check the set-up before running anything** ([references/recipes.md](references/recipes.md),
   "Check the set-up"): the `uv` environment, `assets/robots/`, the data the task needs, and the
   convex object parts for dexterous and HOI runs. Say exactly what is missing and how to get it;
   datasets and body models are licensed, so the user downloads them from the publishers.
3. **Start small.** Run one clip with `--max-frames` first, then the full set. Show the command
   before a long run and say roughly how long it takes; split large runs over cores.
4. **Look at the results**: read the `summary.json` / results table the script writes, render a video
   (`scripts/visualize/`), and score with `scripts/eval/` when the user compares methods.
5. **Explain code** from the source: module docstrings describe each stage in detail, and
   [references/code-map.md](references/code-map.md) says where each part lives.

Every script documents itself: read its module docstring and run it with `--help` before guessing a
flag.

## Things to know

- **Platforms.** Linux (x86_64, arm64), macOS on Apple Silicon and Windows x86_64.
  `uv run python scripts/setup/check_env.py` checks the set-up (`--json` for a JSON report) and prints
  the set-up command for the OS. torch is the CUDA 12.8 build on Linux x86_64, the CPU build on Linux
  arm64 (edge boards such as Jetson Orin, Orange Pi and Raspberry Pi 64-bit), CPU only on macOS (EMR never
  uses MPS: float64) and the CPU build by default on Windows; the CUDA opt-in on Windows is in
  `docs/INSTALL.md` ("Windows with an NVIDIA GPU"). Linux only: core pinning (`--cores` and `taskset`;
  elsewhere processes run unpinned), `hoi_compare.py --memory-max` and the converters in `scripts/data/`. On Windows without the symlink privilege, `fetch_assets.py --link-from` makes
  junctions or copies.
- **CPU only, one thread per process.** The solver modules set `JAX_PLATFORMS=cpu`,
  `JAX_ENABLE_X64=1` and single-threaded XLA unless the environment sets them. Throughput comes from
  processes: `--devices N` (locomotion batches clips over N CPU devices), `--cores 0-3` (HOI, one
  process per core, pinned on Linux), several `dexterous.py --clips ...` processes. Each process needs a few
  GB of memory (HOI the most). The first run of a task compiles JAX programs (tens of seconds to a
  few minutes); the compilation cache under `cache/jax` makes later runs start faster.
- **Paths.** Roots come from environment variables with repository-relative defaults:
  `EMR_ASSETS_DIR` (`assets/`), `EMR_DATA_DIR` (`data/`), `EMR_CACHE_DIR` (`cache/`),
  `EMR_OUTPUTS_DIR` (`outputs/`), and per dataset `EMR_GRAB_DIR`, `EMR_ARCTIC_DIR`,
  `EMR_OAKINK2_DIR`, `EMR_MANO_DIR`, `EMR_BODY_MODELS_DIR` (see `src/emr/paths.py`).
  Point them at the user's data instead of copying data around. Stored results keep paths relative to
  these roots.
- **Settings.** Defaults are in code and configs; change them from the command line:
  `hoi.py --set key=value` (keys: the fields of `HOIConfig` in `tasks/hoi/config.py`), `dexterous.py --frax-set
  KEY=VALUE` (fields of `FraxSettings` in `tasks/dexterous/config.py`) and `--methods`,
  `locomotion.py --config <json>` (a copy of `configs/locomotion/<human>_to_<robot>.json`) and
  `--no-self-collision` (self-collision avoidance is on by default).
- **Dexterous methods**: `contact_surface` (Hand mesh + Object mesh, the main mode),
  `contact_surface_strict` (no penetration band), `interaction_mesh` (Keypoints + Object mesh),
  `contact_frax` (Hand mesh only, no object geometry). **HOI methods**: `hand_first` (the default),
  `hand_first_fast` (the same cascade with cheaper settings, `HOIConfig.fast()`; no core metric more
  than 5 % worse), `two_stage` (alias `arch_b`: a wrist-feasible hand plan, one finger-free body solve with
  the held object as a link of its hand, fingers refit; the four G1 / H2 robots) and `decoupled` (body and
  hands solved independently, a lower bound; `unitree_g1_sharpa_wave` and `roboparty_rp1_rp_hand` only).
- **Speed** is reported for solving only (no start-up, compilation, preprocessing or writing).
  `scripts/tools/profile_hoi.py` profiles an HOI method on one pinned core and checks it against a
  baseline report (`docs/benchmarks/hoi.md`, Speed). On `hoi_smoke6` (1,996 frames, G1 + SHARPA Wave,
  one loaded P-core of a Core Ultra 7 265K): `hand_first` 14.13 s solve (141.2 FPS), `hand_first_fast`
  7.12 s (280.5 FPS), against 26.45 s (75.5 FPS) before the speed-up (commit 2a4df09).
- **Licences.** EMR's code is Apache-2.0. SMPL-X, MANO, GRAB, ARCTIC and the `smplx` package are for
  non-commercial research; check the user's use against `docs/INSTALL.md` and `docs/ASSETS.md`. The
  RoboParty RP1 / RP Hand and EngineAI PM01 / T800 models have no upstream licence ("unspecified (upstream
  repo has no LICENSE file; user responsible for compliance)", `docs/ASSETS.md`, Licences).
  `fetch_assets.py --check` verifies the SHA-256 of every pinned vendor model file and exits 1 on a
  missing or changed one.

## Changing the code

- Run the tests of the module you touch (`tests/test_<module>*.py`) before the full suite
  (`uv run pytest -q`, about an hour on one core). Tests that need data or optional extras skip
  themselves.
- A refactor must leave results unchanged: retarget a few clips before and after on the same machine
  and compare the arrays ([references/recipes.md](references/recipes.md), "Check that results are
  unchanged"). Floating-point results can differ between CPU core types, so compare on one.
- Add a new option as a setting that is off by default; never store absolute paths.
- Never put version suffixes (e.g. `_v2`, `_v6`) in file names; keep version metadata inside file contents or comments.
- Adding a robot, a hand or a dataset: [references/recipes.md](references/recipes.md).
