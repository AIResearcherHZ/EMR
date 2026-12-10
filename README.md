<div align="center">

# EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands

[![arXiv](https://img.shields.io/badge/arXiv-2612.03948-b31b1b.svg)](https://arxiv.org/abs/2612.03948)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg)](https://rcl-robotics.github.io/emr-project/)
[![GitHub stars](https://img.shields.io/github/stars/Beat-in-our-hearts/EMR?style=social)](https://github.com/Beat-in-our-hearts/EMR)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

<b>Zuxing Lu</b><sup>1,2</sup>, <b>Jinyi Sun</b><sup>2</sup>, <b>Han Zhou</b><sup>2</sup>, <b>Changyin Sun</b><sup>1,&#42;</sup>, <b>Xingxing Zuo</b><sup>2,&#42;</sup>

<sup>1</sup>Southeast University &nbsp; <sup>2</sup>Mohamed bin Zayed University of Artificial Intelligence (MBZUAI)<br>
<sup>&#42;</sup>Corresponding authors

<img src="docs/media/cover.jpg" width="100%" alt="Unitree G1 and H2 results standing in formation to spell EMR, with SHARPA Wave and Unitree Dex5-1 hands holding objects in front">

<br><br>
<a href="https://youtu.be/x8dq0EiZ_So"><img src="docs/media/video_thumbnail.jpg" width="80%" alt="EMR video on YouTube (click to watch)"></a>

<sub>Video: <a href="https://youtu.be/x8dq0EiZ_So">watch on YouTube</a></sub>

</div>

EMR retargets human motion to robots, kinematically, for three tasks:

- **Locomotion**: human body motion to humanoids (Unitree G1, H2, X-Humanoid Tien Kung 3.0, AgiBot Lingxi X2,
  AgiBot Expedition A3, Booster K1, Booster T1, RoboParty RP1, LimX Dynamics Oli, Fourier N1, EngineAI PM01,
  EngineAI T800).
- **Dexterous manipulation**: a human hand holding an object to a robot hand (SHARPA Wave, Unitree Dex5-1,
  Wuji Hand 2.2, RoboParty RP Hand, LinkerBot Linker Hand L20, Linker Hand O6, BrainCo Revo2).
- **Whole-body human-object interaction (HOI)**: whole-body motion with an object to a humanoid with a
  robot hand on each wrist.

## News

- **2026-12-10**: v0.2.1: `src/emr` layout, RP Hand teleop (#5), and loco/dex/HOI quality fixes.
- **2026-12-09**: v0.2.0: faster solvers & evaluators (3-40x), BrainCo Revo2 & `--window-repair`.
- **2026-12-08**: v0.1.9.2: jitter fixes on by default for locomotion, teleoperation, dexterous hands and HOI.
- **2026-12-08**: v0.1.9.1: opt-in smoothed locomotion output (`--smooth-output`) for playback & demo videos.
- **2026-12-07**: v0.1.9: 0.1.x stable release — smoother motion/teleop, symmetric capsules & RP1 HOI.
- **2026-12-07**: v0.1.8: EngineAI PM01/T800, LimX Oli, Fourier N1, Booster T1 & Linker Hand L20/O6.
- **2026-12-06**: v0.1.7: faster HOI retargeting (up to 280 FPS, 1 core) & two-stage HOI solver for G1/H2.
- **2026-12-05**: v0.1.6: real-time humanoid & dexterous hand teleoperation ([docs/TELEOP.md](docs/TELEOP.md)).
- **2026-12-05**: v0.1.5: RoboParty RP1 (locomotion), RP Hand (dexterous), and RP1 + RP Hand HOI.
- **2026-12-05**: v0.1.4: Wuji Hand 2.2 dexterous manipulation & convex-parts collision projection.
- **2026-12-05**: v0.1.3: cross-platform support for Linux, macOS (Apple Silicon), and Windows.
- **2026-12-04**: v0.1.2: AgiBot Expedition A3 locomotion & [CalTennis](https://huggingface.co/datasets/nosuke113/caltennis-human-stroke-joints) input corrector.
- **2026-12-04**: v0.1.1: X-Humanoid Tien Kung 3.0, AgiBot Lingxi X2 Ultra, and Booster K1 locomotion.
- **2026-12-03**: [Video](https://youtu.be/x8dq0EiZ_So) and [Paper](https://arxiv.org/abs/2612.03948).
- **2026-12-02**: Initial code release (locomotion, dexterous, and HOI retargeting + benchmarks).

## Supported models

| | Supported |
|---|---|
| Human models | SOMA (default for locomotion), SMPL-X with hands, MANO |
| Humanoids | Unitree G1 (29 DoF), Unitree H2 (31 DoF), X-Humanoid Tien Kung 3.0 (31 DoF), AgiBot Lingxi X2 Ultra (31 DoF), AgiBot Expedition A3 (31 DoF), Booster K1 (22 DoF), Booster T1 (29 DoF), RoboParty RP1 (28 DoF), LimX Dynamics Oli (31 DoF), Fourier N1 (23 DoF), EngineAI PM01 Edu (24 DoF), EngineAI T800 (25 DoF) |
| Robot hands | SHARPA Wave (22 DoF), Unitree Dex5-1 (20 DoF), Wuji Hand 2.2 (20 DoF), RoboParty RP Hand (DH116S, 6 actuated + 5 coupled), LinkerBot Linker Hand L20 (16 actuated + 5 coupled), Linker Hand O6 (6 actuated + 5 coupled), BrainCo Revo2 (6 actuated + 5 coupled) |
| Humanoids with hands (HOI) | G1 or H2 with SHARPA Wave or Dex5-1 hands, RoboParty RP1 with RP Hand |

The RoboParty RP1, RP Hand and EngineAI PM01 Edu / T800 models have no licence from their upstream
repositories: unspecified (upstream repo has no LICENSE file; user responsible for compliance). EMR fetches
them for local use and does not redistribute them ([docs/ASSETS.md](docs/ASSETS.md#licences)).

We plan to support more robots. Pull requests that add a robot are welcome.

## Quick install

```bash
uv sync --python 3.11 --extra vis --extra eval        # Python 3.11 or 3.12, CPU only
uv run python scripts/setup/check_env.py              # checks the set-up, prints the command for your OS
uv run python scripts/setup/fetch_assets.py --check   # robot models into assets/, SHA-256 verified
uv run python scripts/setup/derive_dex5.py            # Dex5-1 hand model with fingertip frames
uv run python scripts/setup/derive_rp_hand.py         # RP Hand model with fingertip frames & hulls
uv run python scripts/setup/derive_linker_hand.py     # Linker Hand L20 / O6 models with fingertip frames & hulls
uv run python scripts/setup/derive_revo2.py           # BrainCo Revo2 models with keypoint sites & hulls
```

EMR runs on Linux (x86_64, arm64), macOS on Apple Silicon and Windows x86_64. torch is the CUDA 12.8
build on Linux, the CPU build on macOS, and the CPU build by default on Windows, where `check_env.py`
prints the CUDA opt-in when it finds an NVIDIA GPU. The solver always runs on the CPU.

Datasets and body models (SMPL-X, MANO, GRAB, ARCTIC, OakInk2, ...) are licensed and not bundled.
Requirements, the optional extras, the robot assets and where to put the data:
[docs/INSTALL.md](docs/INSTALL.md).

## Quick start

```bash
# locomotion: SOMA / SMPL-X clips to the Unitree G1, batched over 4 CPU devices
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder or .npz> --devices 4
# dexterous: GRAB clips to the SHARPA Wave (Hand mesh + Object mesh)
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder>
# HOI: a GRAB clip to the G1 with SHARPA Wave hands
uv run python scripts/retarget/hoi.py --robot unitree_g1_sharpa_wave \
    --clips grab:s1/cup_drink_1@132-1018 --object-parts <GRAB parts folder>
```

Self-collision avoidance is on by default for locomotion. The paper's main locomotion tables run EMR
with `--no-self-collision`; the runs with self-collision avoidance are its ablation.

**Reproducing the paper.** `0.2.0` rewrites the solvers for speed (including faster dexterous
approximations and the unified HOI body solver), so its outputs differ slightly from the tables in
[arXiv 2612.03948](https://arxiv.org/abs/2612.03948). To reproduce the paper's tables, use
`v0.1.9.2` (the `release/0.1` branch).

Every task's commands (retargeting, evaluation, videos), its methods and the Python API:
[docs/GETTING_STARTED.md](docs/GETTING_STARTED.md).

## Streaming teleoperation

Causal, frame-by-frame retargeters for all twelve humanoids (`full` body poses, `five_point` with or without a
pelvis position, or pure `four_point` hands + feet only) and for the SHARPA Wave, Unitree Dex5-1, Linker Hand L20,
Linker Hand O6, BrainCo Revo2 and RoboParty RP Hand (object-mesh-free 21 keypoints or MANO hand input, one or two hands with self and
hand-to-hand collision avoidance). Wuji Hand 2.2 is offline only. On one CPU core a Unitree G1 step on LAFAN1 takes 1.6-2.1 ms (p50); a SHARPA Wave / Dex5-1 hand
step takes 1.7-1.8 ms single-hand and 3.5-3.7 ms bimanual (6-DoF hands such as `rp_hand` run faster on the same host).

```bash
# humanoid: five trackers without a pelvis position, Unitree G1
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos
# robot hands: two-hand 21-keypoint stream, Unitree Dex5-1
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5
```

Settings, measured accuracy, limitations and the Python API (`LocomotionTeleopRetargeter`,
`DexterousTeleopRetargeter`): [docs/TELEOP.md](docs/TELEOP.md).

## Documentation

| Document | Content |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | release notes and demos per version |
| [docs/INSTALL.md](docs/INSTALL.md) | installation per OS, robot models, data roots and layout |
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | usage per task: command line and Python |
| [docs/TELEOP.md](docs/TELEOP.md) | causal streaming teleoperation for humanoids and dexterous hands |
| [docs/benchmarks/](docs/benchmarks/README.md) | datasets and splits, result format, metrics, speed protocol, baselines |
| [docs/ASSETS.md](docs/ASSETS.md) | robot assets with sources, pinned commits and licences; shipped configs |

**Coding agents.** The repository ships an agent skill, `emr` ([.agents/skills/emr](.agents/skills/emr/SKILL.md),
copied to `.claude/skills/emr`). Open [Claude Code](https://claude.com/claude-code) or
[Codex](https://github.com/openai/codex) in the cloned repository and it loads the skill on its own:
the agent can then set up the environment and data, run, evaluate and render each task, explain the
code, and add robots or datasets.

## Repository layout

```text
.
├── src/
│   └── emr/                      # the package
│       ├── configs/              # robot and task configs, clip lists, splits
│       ├── human/                # human models: SOMA, SMPL-X, MANO
│       ├── robots/               # robot hands, humanoids, humanoids with hands
│       ├── tasks/                # locomotion, dexterous, hoi, teleop
│       ├── eval/                 # metrics and the shared result format
│       ├── datasets/             # GRAB, ARCTIC, OakInk2, HUMOTO loaders
│       ├── geometry/             # meshes, convex parts, signed distances
│       ├── contact/              # contact extraction and anchors
│       ├── solvers/              # JAX set-up and block programs
│       └── vis/                  # CPU rasterizer, video writers
├── scripts/
│   ├── setup/                    # robot assets, collision spheres / capsules, floor points, thumb maps, HOI robots
│   ├── data/                     # dataset conversion, one folder per task
│   ├── retarget/                 # locomotion.py, dexterous.py, hoi.py
│   ├── teleop/                   # streaming teleop: locomotion.py, dexterous.py
│   ├── eval/                     # evaluation and run comparison
│   ├── visualize/                # videos
│   └── tools/                    # diagnostics
├── docs/                         # install, usage, assets, benchmarks
└── tests/
```

```bash
uv run pytest -q   # after the robot-assets step; see docs/INSTALL.md
```

## Community

Questions and discussion: open a GitHub issue, or join the EMR WeChat group (EMR 技术交流群).

<img src="https://rcl-robotics.github.io/emr-project/assets/img/wechat_group.png" width="220" alt="WeChat QR code for the EMR discussion group">

<sub>WeChat group codes expire after seven days; the image above is kept current on the project page.</sub>

## Citation

```bibtex
@article{lu2026emr,
  title   = {EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands},
  author  = {Lu, Zuxing and Sun, Jinyi and Zhou, Han and Sun, Changyin and Zuo, Xingxing},
  journal = {arXiv preprint arXiv:2612.03948},
  year    = {2026}
}
```

## Acknowledgements

Every optimization runs on [frax](https://github.com/StanfordASL/frax) (JAX kinematics, QPs solved by
ElastiQP) on the CPU in float64. No GPU is needed; throughput grows with the number of CPU cores.

EMR builds on these open-source projects:

- [frax](https://github.com/StanfordASL/frax): the kinematics and QP solver framework every optimization in EMR runs on.
- [JAX](https://github.com/jax-ml/jax): the array library under frax, used for CPU compilation and batching.
- [SOMA-X](https://github.com/NVlabs/SOMA-X): the SOMA human body model, EMR's default input for locomotion.

## Licence

EMR's code is released under the [Apache License 2.0](LICENSE). Datasets, body models and robot models
keep their own licences (see [docs/INSTALL.md](docs/INSTALL.md#data) and [docs/ASSETS.md](docs/ASSETS.md)).

## Star History

<a href="https://www.star-history.com/#Beat-in-our-hearts/EMR&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date" />
 </picture>
</a>
