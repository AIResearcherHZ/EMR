# Installation

## Requirements

- Linux, Python 3.11 or 3.12, and [uv](https://docs.astral.sh/uv/). The published numbers were produced
  with Python 3.11.
- A CPU. Every optimization runs on [frax](https://github.com/StanfordASL/frax) (JAX kinematics, QPs
  solved by ElastiQP) on the CPU in float64; no GPU is needed. Throughput grows with the number of
  cores: run one process per core (each solver process is single-threaded).

## Environment

```bash
git clone <this repository> emr && cd emr
uv sync --python 3.11 --extra vis --extra eval
```

The extras are optional:

| Extra | Adds | Needed for |
|---|---|---|
| `vis` | `imageio-ffmpeg` | MP4 output of the `scripts/visualize/` scripts |
| `eval` | `mujoco` | the locomotion and HOI evaluation, collision-sphere fitting, and the HOI method `hand_first` (it builds the robot head from the MuJoCo model) |

`uv.lock` pins every dependency (frax at a fixed commit; torch from the CUDA 12.8 index, although EMR
does not use the GPU). Run the tests with `uv run pytest -q`.

## Robot models

Robot models are not stored in the repository. Fetch them into the assets root (`EMR_ASSETS_DIR`,
default `assets/`):

```bash
uv run python scripts/setup/fetch_assets.py --check   # SHARPA Wave, Unitree G1 / H2 / Dex5-1 (pinned commits)
uv run python scripts/setup/derive_dex5.py            # Dex5-1 model with fingertip frames and convex collision meshes
```

`--link-from DIR` links an existing local copy instead of downloading. [ASSETS.md](ASSETS.md) lists
every asset with its source, pinned commit and licence, and the configs shipped with the package.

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
