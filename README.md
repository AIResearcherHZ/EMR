# EMR: Extreme Motion Retargeting

EMR retargets human motion to robots, kinematically, for three tasks:

- **Locomotion**: whole-body human motion (SOMA or SMPL-X) to humanoids (Unitree G1, Unitree H2),
  with the feet on the floor, no foot sliding during contact, and optional self-collision avoidance.
- **Dexterous manipulation**: a human hand holding an object (MANO hand, object mesh and poses; GRAB,
  ARCTIC, OakInk2; one or two hands) to a robot hand (SHARPA Wave, Unitree Dex5-1), keeping the
  contacts with the object and the hand out of it.
- **Human-object interaction (HOI)**: whole-body motion with both hands on an object (SMPL-X body,
  MANO hands, object; GRAB, ARCTIC, HUMOTO) to a humanoid with a dexterous hand on each wrist.

Every optimization runs on [frax](https://github.com/StanfordASL/frax) (JAX kinematics, QPs solved by
ElastiQP) on the CPU in float64. No GPU is needed; throughput grows with the number of CPU cores.

## Supported models

| | Supported |
|---|---|
| Human models | SOMA (default for locomotion), SMPL-X with hands, MANO |
| Humanoids | Unitree G1 (29 DoF), Unitree H2 (31 DoF) |
| Robot hands | SHARPA Wave (22 DoF), Unitree Dex5-1 (20 DoF) |
| Humanoids with hands (HOI) | G1 or H2 with SHARPA Wave or Dex5-1 hands |

`extreme_motion_retargeting/params.py` is the registry of robots, human models and task configs.

## Install

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). The published numbers were produced
with Python 3.11.

```bash
uv sync --python 3.11 --extra vis --extra eval        # vis: video export; eval: MuJoCo (evaluation, HOI)
uv run python scripts/setup/fetch_assets.py --check   # robot models into assets/
uv run python scripts/setup/derive_dex5.py            # Dex5-1 hand model with fingertip frames
```

Robot models are not stored in the repository; [docs/ASSETS.md](docs/ASSETS.md) lists each one with
its source, pinned version and licence.

## Data

Datasets and body models are licensed and not bundled. Download them from their publishers and point
EMR at them; every root can be set by an environment variable:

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
set's name, e.g. `--motion lafan1_soma`. Scripts that convert datasets (LAFAN1, 100STYLE, BONES-SEED,
HUMOTO) to SOMA or SMPL-X are in `scripts/data/`. Outputs go to `outputs/` (`EMR_OUTPUTS_DIR`) and
rebuildable caches to `cache/` (`EMR_CACHE_DIR`).

The dexterous and HOI tasks collide the hands with the object's convex parts (e.g. a CoACD
decomposition, one folder per object); [docs/benchmarks/dexterous.md](docs/benchmarks/dexterous.md)
describes how they are made.

## Quick start

### Locomotion: SOMA / SMPL-X to a humanoid

```bash
# retarget a folder of clips (or one .npz) to the G1, batched over 4 CPU devices
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder or .npz> --devices 4
# add self-collision avoidance
uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion <clip.npz> --self-collision
# render a result next to the human skeleton
uv run python scripts/visualize/locomotion.py --result <run folder>/<clip>.npz --human --out <video.mp4>
# evaluate runs against their human motions
uv run python scripts/eval/locomotion.py --run g1=<run folder> --out <eval folder>
```

SOMA files are recognised by content; SMPL-X files are AMASS-style `.npz`. Each result stores the
robot's base pose and joint positions per frame.

In Python:

```python
from extreme_motion_retargeting.human.soma import load_soma_npz
from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

motion = load_soma_npz("path/to/clip.npz")
result = LocomotionRetargeter("unitree_g1").retarget(motion)   # result.q: [T, 7 + 29]
```

### Dexterous manipulation: a MANO hand and an object to a robot hand

```bash
# GRAB benchmark clips, Hand mesh + Object mesh (the main mode); <parts folder>/<object>/ holds the
# object's convex parts. One process, one core; split --clips over processes to run in parallel.
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder>
# Keypoints + Object mesh
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder> --methods interaction_mesh
# Unitree Dex5-1; both hands of ARCTIC clips
uv run python scripts/retarget/dexterous.py --robot unitree_dex5 --hand-template subject --object-parts <parts folder>
uv run python scripts/retarget/dexterous.py --dataset arctic --sides right left --object-parts <ARCTIC parts folder>
# compare runs; render human hand vs robot hand
uv run python scripts/eval/compare_dexterous_runs.py --run "emr=<run folder>:contact_surface" --out <folder>
uv run python scripts/visualize/dexterous.py --run-dir <run folder> --methods contact_surface
```

Methods (`--methods`): `contact_surface` (Hand mesh + Object mesh: the robot's finger pads go to the
contact points of the human hand mesh, starting from the Keypoints + Object mesh solution, with the
hand at most about 1 mm inside the object), `contact_surface_strict` (the same with no penetration
band), `interaction_mesh` (Keypoints + Object mesh: only the 21 hand keypoints and the object) and
`contact_frax` (Hand mesh only, without object geometry).

In Python:

```python
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous import DexterousPipeline, clip_object

robot = RobotHand.from_config("sharpa_wave")
# clip: hand, contact anchors, object mesh and poses (e.g. eval.grab_bench.make_grab_clip)
run = DexterousPipeline(robot).retarget_clip(clip, "surface", clip_object(clip, parts_folder))
q = run.q                                                                # [T, 6 + joints]
```

### Human-object interaction: whole body with hands

```bash
# one GRAB clip (id with its frame window) to the G1 with SHARPA Wave hands
uv run python scripts/retarget/hoi.py --method hand_first --robot unitree_g1_sharpa_wave \
    --clips grab:s1/cup_drink_1@132-1018 --object-parts <GRAB parts folder>
# the 17-clip benchmark list, one pinned process per core on cores 8-11
uv run python scripts/retarget/hoi.py --method hand_first --clips hoi_small17 --cores 8-11 \
    --object-parts <GRAB parts folder> --arctic-parts <ARCTIC parts folder>
# score and render
uv run python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17
uv run python scripts/visualize/hoi.py --result hoi/hand_first/s1_cup_drink_1.npz --out hoi/videos/cup_drink_1.mp4
```

`--robot` is one of `unitree_g1_sharpa_wave`, `unitree_g1_dex5`, `unitree_h2_sharpa_wave`,
`unitree_h2_dex5`. Method settings can be changed with `--set key=value`.

## Benchmarks

[docs/benchmarks/](docs/benchmarks/README.md) describes the datasets and splits, the result format
every method's output is converted to, how results are scored, and how each baseline was run.
Speed is reported for solving only (no start-up, compilation, preprocessing or writing).

## Repository layout

```text
extreme_motion_retargeting/   the package
  configs/                    robot configs, human-to-robot task configs, clip lists and splits
  human/  robots/             human models (SOMA, SMPL-X, MANO) and robot models
  tasks/                      locomotion, dexterous, hoi
  eval/                       metrics and the shared result format
  geometry/  contact/  solvers/  vis/  datasets/
scripts/
  setup/                      fetch robot assets, derive robot models, fit collision spheres and thumb maps
  data/                       dataset conversion, one folder per task
  retarget/                   locomotion.py, dexterous.py, hoi.py
  eval/                       evaluation and run comparison
  visualize/                  videos
  tools/                      diagnostics (exact vs certified geometry)
docs/                         assets list, benchmark documents
tests/
```

```bash
uv run pytest -q
```

## Acknowledgements

EMR's layout follows [GMR](https://github.com/YanjieZe/GMR). The dexterous objective is that of CARD
(Contact-Anchored Retargeting for Dexterous Manipulation); CARD's own solver is not part of EMR. The
Keypoints + Object mesh mode follows TopoRetarget's interaction mesh. SOMA is NVIDIA's
[SOMA-X](https://github.com/NVlabs/SOMA-X) body model.

## Licence

EMR's code is released under the [Apache License 2.0](LICENSE). Datasets, body models and robot models
keep their own licences (see [Data](#data) and [docs/ASSETS.md](docs/ASSETS.md)).
