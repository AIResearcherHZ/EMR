# Installation

## Requirements

- Linux, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/). The published numbers were produced
  with Python 3.11.
- A CPU. Every optimization runs on [frax](https://github.com/StanfordASL/frax) (JAX kinematics, QPs
  solved by ElastiQP) on the CPU in float64; no GPU is needed. Throughput grows with the number of
  cores: run one process per core (each solver process is single-threaded).

## Environment

```bash
git clone https://github.com/Beat-in-our-hearts/EMR emr && cd emr
uv sync --python 3.11 --extra vis --extra eval
```

The extras are optional:

| Extra | Adds | Needed for |
|---|---|---|
| `vis` | `imageio-ffmpeg` | MP4 output of the `scripts/visualize/` scripts |
| `eval` | `mujoco` | the locomotion and HOI evaluation, robot collision fitting (`scripts/setup/fit_collision_spheres.py`, `fit_collision_capsules.py`, `fit_floor_points.py`), and the HOI method `hand_first` (it builds the robot head from the MuJoCo model) |

`uv.lock` pins every dependency (frax at a fixed commit; torch from the CUDA 12.8 index, so the
CUDA 12.8 wheels are installed). The solver is CPU-only. Some preprocessing (mesh inside tests and
object distance fields of the dexterous and HOI tasks) and the video renderer use CUDA when a GPU is
present; the results are the same up to rounding. `EMR_GEOMETRY_DEVICE` sets the device of the mesh
inside tests (e.g. `cpu`).

## Robot models

Robot models are not stored in the repository. Fetch them into the assets root (`EMR_ASSETS_DIR`,
default `assets/`):

```bash
uv run python scripts/setup/fetch_assets.py --check   # SHARPA Wave, Unitree G1 / H2 / Dex5-1 (pinned commits)
uv run python scripts/setup/derive_dex5.py            # Dex5-1 model with fingertip frames and convex collision meshes
```

`--link-from DIR` links an existing local copy instead of downloading. [ASSETS.md](ASSETS.md) lists
every asset with its source, pinned commit and licence, and the configs shipped with the package.

Run the tests with `uv run pytest -q` once both commands above have run: the tests need the fetched
robot models and the derived Dex5-1 hand, and the environment with the `eval` extra. Tests that need a
licensed dataset or body model skip themselves when it is missing.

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
