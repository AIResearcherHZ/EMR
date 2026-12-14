# Installation

EMR runs on **CPU** (float64 JAX via `frax` + `ElastiQP`) on Linux (`x86_64` / `arm64`), macOS (Apple Silicon), and Windows (`x86_64`). Python **3.11** or **3.12** + [uv](https://docs.astral.sh/uv/).

## 1. Install environment

```bash
git clone https://github.com/Beat-in-our-hearts/EMR emr && cd emr
uv sync --python 3.11 --extra vis --extra eval       # add --extra sim-deploy for Anchor 1 MuJoCo Sim-Deploy
uv run python scripts/setup/check_env.py             # verifies platform, JAX, torch, extras (--json supported)
```

| Extra | Packages | Needed for |
|---|---|---|
| `vis` | `imageio-ffmpeg` | MP4 video export (`scripts/visualize/`) |
| `eval` | `mujoco` | Locomotion/HOI evaluation, collision fitting, HOI `hand_first` / `two_stage` |
| `sim-deploy` | `mujoco`, `onnxruntime`, `pyzmq` | Archon Anchor 1 CPU MuJoCo Sim-Deploy & live ZMQ streaming (`scripts/teleop/anchor1_sim.py`) |

## 2. Robot models

Robot URDFs/MJCFs are fetched on demand into `EMR_ASSETS_DIR` (default `assets/`, gitignored):

```bash
uv run python scripts/setup/fetch_assets.py --check   # fetch all 17 pinned robot groups + verify SHA-256
uv run python scripts/setup/derive_dex5.py            # optional: derive Unitree Dex5-1
uv run python scripts/setup/derive_rp_hand.py         # optional: derive RoboParty RP Hand
uv run python scripts/setup/derive_linker_hand.py     # optional: derive Linker Hand L20 / O6
uv run python scripts/setup/derive_revo2.py           # optional: derive BrainCo Revo2
uv run python scripts/setup/fetch_anchor1.py          # optional: Archon Anchor 1 ONNX + MuJoCo assets
```

Full asset sources, pinned commits, offline `--link-from` reuse, and licences: [ASSETS.md](ASSETS.md).
Run `uv run pytest -q` to verify the installation (tests needing missing datasets skip automatically).

## 3. Datasets & body models

Datasets and body models are licensed and downloaded separately. Point EMR at them via environment variables (relative paths resolve against the repo root):

| Data | Source | Environment variable (default) |
|---|---|---|
| Data root | — | `EMR_DATA_DIR` (`data/`) |
| SMPL-X / MANO | [smpl-x](https://smpl-x.is.tue.mpg.de) / [mano](https://mano.is.tue.mpg.de) | `EMR_BODY_MODELS_DIR` / `EMR_MANO_DIR` (`<data>/body_models`) |
| GRAB | [grab.is.tue.mpg.de](https://grab.is.tue.mpg.de) | `EMR_GRAB_DIR` (`<data>/raw_datasets/dexterous/grab`) |
| ARCTIC | [arctic.is.tue.mpg.de](https://arctic.is.tue.mpg.de) | `EMR_ARCTIC_DIR` (`<data>/raw_datasets/dexterous/arctic`) |
| OakInk2 | [oakink.net/v2](https://oakink.net/v2) | `EMR_OAKINK2_DIR` (`<data>/raw_datasets/dexterous/oakink2`) |
| HUMOTO | [adobe-research/humoto](https://github.com/adobe-research/humoto) | `EMR_HUMOTO_DIR` (`<data>/raw_datasets/hoi/humoto`) |

Converters for LAFAN1 / 100STYLE / BONES-SEED / HUMOTO live in [scripts/data/README.md](../scripts/data/README.md). Dexterous and HOI collision checks use CoACD convex object parts (`--object-parts`, see [benchmarks/dexterous.md](benchmarks/dexterous.md)).

## Platform differences

| Platform | `torch` wheel | Notes |
|---|---|---|
| Linux `x86_64` | `2.11.0+cu128` | Runs on CPU when no GPU; `--cores` / `--memory-max` pinning supported |
| Linux `arm64` | `2.11.0+cpu` | Edge boards (Jetson Orin, Orange Pi, Raspberry Pi 64-bit) |
| macOS `arm64` | `2.11.0` (CPU) | Never uses MPS (float64 required); `--cores` runs unpinned |
| Windows `x86_64` | `2.11.0` (CPU) | Set `$env:PYTHONUTF8 = "1"` when piping table output; no symlinks -> junctions/copies |

Intel Macs, 32-bit ARM Linux, and Windows on ARM are unsupported (no JAX/torch wheels). Dataset converters in `scripts/data/` are Linux-only.

### Windows with an NVIDIA GPU

CUDA accelerates optional mesh preprocessing and video rendering (solvers always run on CPU):

```powershell
uv pip install --reinstall --torch-backend cu128 "torch==2.11.0"
$env:UV_NO_SYNC = "1"
uv run python scripts/setup/check_env.py
```

<details>
<summary>Advanced environment variables (caches, devices, test paths)</summary>

| Variable | Default | Effect |
|---|---|---|
| `EMR_ASSETS_DIR` / `EMR_OUTPUTS_DIR` / `EMR_CACHE_DIR` | `assets/` / `outputs/` / `cache/` | Storage roots |
| `EMR_JAX_CACHE` / `EMR_ARRAY_CACHE` | on (`0` disables) | Persistent JAX compile cache (<= 4 GB) & derived tables |
| `EMR_CERTIFIED_GEOMETRY` / `EMR_GEOMETRY_CACHE` | on / `<cache>/geometry` | Exact mesh-distance shortcuts (`off` = memory only) |
| `EMR_GEOMETRY_DEVICE` | `cuda` if available else `cpu` | Torch device for mesh inside tests |
| `EMR_FAST_PREP` | off (`1` enables) | Reuse per-object preparation across clips in one dexterous process |
| `EMR_THIRD_PARTY_DIR` | `third_party/` | Converter deps (SOMA-X, Kimodo, GMR, `lafan_to_smplx`) |
| `EMR_GRAB_PARTS_DIR` / `EMR_ARCTIC_PARTS_DIR` | unset | Convex-parts folders for HOI tests |

</details>
