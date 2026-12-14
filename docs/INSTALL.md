# Installation

## Requirements

- Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/). The published numbers were produced
  with Python 3.11 on Linux.
- A CPU. Every optimization runs on [frax](https://github.com/StanfordASL/frax) (JAX kinematics, QPs
  solved by ElastiQP) on the CPU in float64; no GPU is needed. Throughput grows with the number of
  cores: run one process per core (each solver process is single-threaded).
- Linux, macOS or Windows:

| OS | CPU | torch installed by `uv sync` |
|---|---|---|
| Linux | x86_64 | 2.11.0+cu128, the CUDA 12.8 build; it runs on the CPU when there is no NVIDIA GPU |
| Linux | arm64 (`aarch64`, e.g. Jetson Orin, Orange Pi, Raspberry Pi 64-bit) | 2.11.0+cpu, CPU-only build (avoids ~3-4 GB CUDA wheels and Tegra driver mismatches) |
| macOS | Apple Silicon (arm64) | 2.11.0, CPU only. EMR does not use Apple's MPS: it computes in float64, which MPS does not support |
| Windows | x86_64 | 2.11.0, the CPU build; the CUDA build is an opt-in ([Windows with an NVIDIA GPU](#windows-with-an-nvidia-gpu)) |

Intel Macs, 32-bit ARM Linux (`armv7l`), and Windows on ARM are not supported: JAX and torch publish no wheels for them.
`uv lock` checks that the lock installs on Linux x86_64, Linux arm64, macOS arm64, and Windows x86_64.

## Environment

```bash
git clone https://github.com/Beat-in-our-hearts/EMR emr && cd emr
uv sync --python 3.11 --extra vis --extra eval
uv run python scripts/setup/check_env.py
```

`scripts/setup/check_env.py` reports the platform, Python, torch (its CUDA build and the device EMR
uses), NVIDIA GPUs (`nvidia-smi`), the solver packages (JAX on the CPU in float64, ElastiQP, frax) and
the extras, then prints the set-up command for the OS. It exits with 1 when a required check fails;
`--json` prints the report as JSON.

The extras are optional:

| Extra | Adds | Needed for |
|---|---|---|
| `vis` | `imageio-ffmpeg` | MP4 output of the `scripts/visualize/` scripts |
| `eval` | `mujoco` | the locomotion and HOI evaluation, robot collision fitting (`scripts/setup/fit_collision_spheres.py`, `fit_collision_capsules.py`, `fit_floor_points.py`), and the HOI methods `hand_first`, `hand_first_fast` and `two_stage` (they build the robot head from the MuJoCo model) |
| `sim-deploy` | `mujoco`, `onnxruntime`, `pyzmq` | pure-Python CPU MuJoCo Sim-Deploy and live ZMQ Protocol-v5 streaming for Archon Robotics Anchor 1 (`scripts/teleop/anchor1_sim.py`, `scripts/setup/fetch_anchor1.py`, `Anchor1MuJoCoSim`, `Anchor1ZMQPublisher` / `Anchor1ZMQSubscriber`) |

`uv.lock` pins every dependency: frax at a fixed commit, and torch 2.11.0 on every OS (on Linux from
the CUDA 12.8 index). The solver is CPU-only. Some preprocessing (mesh inside tests and object
distance fields of the dexterous and HOI tasks) and the video renderer use CUDA when torch can use a
GPU; the results are the same up to rounding. `EMR_GEOMETRY_DEVICE` sets the device of the mesh inside
tests (e.g. `cpu`).

### Windows with an NVIDIA GPU

`uv sync` installs the CPU build of torch on Windows. To run the preprocessing and the video renderer
on an NVIDIA GPU, replace it with the CUDA 12.8 build after the sync (PowerShell):

```powershell
uv pip install --reinstall --torch-backend cu128 "torch==2.11.0"
$env:UV_NO_SYNC = "1"
uv run python scripts/setup/check_env.py
```

With `UV_NO_SYNC=1` (or `uv run --no-sync ...`), `uv run` keeps the CUDA build; a plain `uv run` or
`uv sync` installs the locked CPU build again. `check_env.py` shows which build is installed, and
prints these commands when it finds an NVIDIA GPU next to the CPU build. The solver runs on the CPU
either way.

### Platform differences

- **Core pinning and memory caps are Linux only.** `--cores` of `scripts/retarget/hoi.py`,
  `scripts/eval/hoi.py` and `scripts/visualize/hoi_compare.py` pins each process to its core on Linux
  (`sched_setaffinity`, `taskset`); on macOS and Windows the processes run unpinned. `--memory-max` of
  `scripts/visualize/hoi_compare.py` runs each process in a `systemd-run` scope and is refused on macOS
  and Windows.
- **Symlinks on Windows.** `fetch_assets.py --link-from`, `derive_dex5.py`, `derive_rp_hand.py`,
  `derive_linker_hand.py` and `derive_revo2.py` link instead of copy.
  Windows creates symlinks only with Developer Mode on or as administrator; without that privilege a
  folder becomes a directory junction (a copy when the junction fails) and a file becomes a copy.
- **Unicode output on Windows.** `scripts/retarget/dexterous.py` and `scripts/eval/compare_dexterous_runs.py`
  print their result tables with `↑` and `↓`. When that output goes to a file or a pipe, Windows encodes
  it in the ANSI code page, which has no arrows, and the script stops with a `UnicodeEncodeError`. Set
  `PYTHONUTF8=1` first (PowerShell: `$env:PYTHONUTF8 = "1"`). The `.md` and `.json` files the scripts
  write are UTF-8 on every OS.
- **Linux only:** the dataset converters in `scripts/data/`.
- Commands in these documents are written for bash. In PowerShell, set a variable with
  `$env:EMR_DATA_DIR = "../emr-data"` and write a multi-line command on one line.

## Robot models

Robot models are not stored in the repository. Fetch them into the assets root (`EMR_ASSETS_DIR`,
default `assets/`):

```bash
uv run python scripts/setup/fetch_assets.py --check   # every robot model (pinned commits)
uv run python scripts/setup/derive_dex5.py            # Dex5-1 model with fingertip frames and convex collision meshes
uv run python scripts/setup/derive_rp_hand.py         # RP Hand model with fingertip frames and convex collision meshes
uv run python scripts/setup/derive_linker_hand.py     # Linker Hand L20 / O6 models with fingertip frames and convex collision meshes
uv run python scripts/setup/derive_revo2.py           # BrainCo Revo2 models with keypoint sites and convex collision meshes
```

`--check` verifies the SHA-256 of every pinned vendor model file and exits 1 when one is missing or
differs. `--link-from DIR` links an existing local copy instead of downloading (on Windows without the
symlink privilege: junctions or copies, see [Platform differences](#platform-differences)); with
`--no-download --check` it sets up fully offline from a copy at the pinned commits, e.g. the `release/0.1`
asset archive ([ASSETS.md](ASSETS.md#offline-reuse-and-the-release01-archive)).
[ASSETS.md](ASSETS.md) lists every asset with its source, pinned commit and licence (four groups have no
upstream licence: [Licences](ASSETS.md#licences)), and the configs shipped with the package.

Run the tests with `uv run pytest -q` once the commands above have run: the tests need the fetched
robot models and the derived hands, and the environment with the `eval` extra. Tests that need a
licensed dataset or body model skip themselves when it is missing. The CI workflow
(`.github/workflows/ci.yml`) runs `check_env.py` and the tests that need no robot models or data on
Linux, macOS and Windows.

## Data

Datasets and body models are licensed and not bundled. Download them from their publishers and point
EMR at them; every root can be set by an environment variable (relative values resolve against the
repository root):

| What | Source | Environment variable (default) |
|---|---|---|
| Data root | | `EMR_DATA_DIR` (`data/`) |
| SMPL-X models | https://smpl-x.is.tue.mpg.de | `EMR_BODY_MODELS_DIR` (`<data root>/body_models`) |
| MANO model | https://mano.is.tue.mpg.de | `EMR_MANO_DIR` (`<data root>/body_models`) |
| GRAB | https://grab.is.tue.mpg.de | `EMR_GRAB_DIR` (`<data root>/raw_datasets/dexterous/grab`) |
| ARCTIC | https://arctic.is.tue.mpg.de | `EMR_ARCTIC_DIR` (`<data root>/raw_datasets/dexterous/arctic`) |
| OakInk2 | https://oakink.net/v2 | `EMR_OAKINK2_DIR` (`<data root>/raw_datasets/dexterous/oakink2`) |
| HUMOTO | https://github.com/adobe-research/humoto | `EMR_HUMOTO_DIR` (`<data root>/raw_datasets/hoi/humoto`) |
| SOMA motions | converted with `scripts/data/locomotion/*_to_soma.py` | passed with `--motion` |

Under the data root, published releases go in `raw_datasets/<task>/<dataset>/` and converted motions
in `datasets/<task>/<set>/` (`<task>`: `locomotion`, `dexterous`, `hoi`); `--motion` also accepts a
set's name, e.g. `--motion lafan1_soma`. The converters for LAFAN1, 100STYLE, BONES-SEED and HUMOTO
are in `scripts/data/` ([README](../scripts/data/README.md)).

The dexterous and HOI tasks collide the hands with the object's convex parts (e.g. a CoACD
decomposition, one folder per object); [benchmarks/dexterous.md](benchmarks/dexterous.md) describes
how they are made.

Outputs go to `outputs/` (`EMR_OUTPUTS_DIR`) and rebuildable caches (robot geometry, contact anchors,
compiled JAX programs) to `cache/` (`EMR_CACHE_DIR`). Nothing absolute is written to disk.

## Other environment variables

None of these changes a result (the device choice only up to rounding); they control caching, devices
and where helper code and test inputs are found.

| Variable | Default | Effect |
|---|---|---|
| `EMR_ARRAY_CACHE` | on | disk cache of derived tables (e.g. robot rest-pose frames, pad shape operators) under `<cache>/derived/`, keyed by their inputs and builder code; `0` rebuilds every table and reads or writes nothing |
| `EMR_JAX_CACHE` | on | persistent JAX compilation cache under `<cache>/jax/` (at most 4 GB), so later processes skip most of the compile time; `0` turns it off |
| `EMR_CERTIFIED_GEOMETRY` | on | certified shortcuts for the exact mesh distance and inside tests, with the same answers as the exact code; `0` runs the plain exact code (for timing and checks, `scripts/tools/check_certified_geometry.py`) |
| `EMR_GEOMETRY_CACHE` | `<cache>/geometry` | folder of the certified-geometry structures per mesh; `off` keeps them in memory only |
| `EMR_GEOMETRY_DEVICE` | `cuda` if available, else `cpu` | torch device of the large exact winding-number sums (mesh inside tests); changes the speed, not the answer (up to rounding) |
| `EMR_FAST_PREP` | off | `1` reuses per-object preparation across the clips of one dexterous process, with identical results (the same as `scripts/retarget/dexterous.py --fast-prep`) |
| `EMR_THIRD_PARTY_DIR` | `third_party/` | where the locomotion dataset converters find SOMA-X, Kimodo, GMR and lafan_to_smplx ([scripts/data/README.md](../scripts/data/README.md#converter-environments)) |
| `EMR_GRAB_PARTS_DIR`, `EMR_ARCTIC_PARTS_DIR` | unset | tests only: the GRAB / ARCTIC convex-parts folders for the HOI tests that need object parts; when unset (or not a folder), those tests skip |
