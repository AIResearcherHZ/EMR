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

**EMR** is a CPU-only kinematic motion retargeting toolkit for Linux, macOS (Apple Silicon), and Windows:

- **Locomotion**: human body motion to 14 humanoids (SOMA / SMPL-X).
- **Dexterous manipulation**: human hand-object interaction to 7 robot hands (MANO).
- **Whole-body HOI**: whole-body + hands + object retargeting to 5 humanoid-hand pairs.
- **Real-time streaming teleoperation**: causal frame-by-frame retargeting for 14 humanoids and 6 robot hands.
- **Parkour (experimental / init)**: terrain-aware humanoid parkour retargeting for Unitree G1 and RoboParty RP1 ([docs/PARKOUR.md](docs/PARKOUR.md)).

## News

- **2026-12-14**: v0.2.6: Archon Anchor 1 teleop, L1/L2/L3 unknown-skeleton calibration, dual-thread Revo2 & CPU MuJoCo Sim-Deploy ([docs/TELEOP.md](docs/TELEOP.md)).
- **2026-12-14**: v0.2.5.1: HOI decoupled fix, unified cache/map governance, full SO(3) dedupe & CI stability.
- **2026-12-13**: v0.2.5: Unitree R1 & R1 Air (14 humanoids), 53–63% faster parkour cold compile & shared SO(3) math.
- **2026-12-13**: v0.2.4: single-stage parkour solver, 175–246 FPS on one core (210–287x faster).
- **2026-12-12**: v0.2.3: 30–73% lower memory footprint & Linux ARM64 support.
- **2026-12-11**: v0.2.2: experimental parkour for Unitree G1 & RoboParty RP1 ([docs/PARKOUR.md](docs/PARKOUR.md)).
- **2026-12-11**: EMR reached 100+ GitHub stars! Thank you all for the support and contributions.
- **2026-12-10**: v0.2.1: `src/emr` layout, RP Hand teleop (#5), and loco/dex/HOI quality fixes.
- **2026-12-09**: v0.2.0: faster solvers & evaluators (3-40x), BrainCo Revo2 & `--window-repair`.
- **2026-12-08**: v0.1.9.2: jitter fixes on by default for locomotion, teleop, dexterous hands & HOI.
- **2026-12-03**: [Video](https://youtu.be/x8dq0EiZ_So) and [Paper](https://arxiv.org/abs/2612.03948).

<details>
<summary>Earlier news</summary>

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
- **2026-12-02**: Initial code release (locomotion, dexterous, and HOI retargeting + benchmarks).

</details>

## Supported models

| Category | Models |
|---|---|
| Human models | SOMA (default for locomotion), SMPL-X with hands, MANO, PARC (parkour, experimental) |
| Humanoids (offline + teleop) | Unitree G1 / H2 / R1 / R1 Air, Tien Kung 3.0, AgiBot X2 Ultra / A3, Booster K1 / T1, RoboParty RP1, LimX Oli, Fourier N1, EngineAI PM01 Edu / T800 |
| Robot hands | SHARPA Wave, Unitree Dex5-1, Wuji Hand 2.2 (offline only), RoboParty RP Hand, Linker Hand L20 / O6, BrainCo Revo2 |
| Whole-body HOI | G1 or H2 with SHARPA Wave / Dex5-1, RoboParty RP1 with RP Hand |
| Parkour (experimental) | Unitree G1, RoboParty RP1 |

<sub>Model sources, DoF details and upstream licences (including unspecified-licence vendor assets): [docs/ASSETS.md](docs/ASSETS.md). Pull requests adding new robots are welcome.</sub>

## Quick install

```bash
uv sync --python 3.11 --extra vis --extra eval       # Python 3.11 or 3.12; solver always runs on CPU
uv run python scripts/setup/check_env.py             # verify environment and OS setup
uv run python scripts/setup/fetch_assets.py --check  # download & SHA-256 verify robot models into assets/
```

For Dex5-1, RP Hand, Linker Hand L20/O6, or BrainCo Revo2, run the matching `scripts/setup/derive_*.py` script once. Full OS, optional extra, and dataset instructions: [docs/INSTALL.md](docs/INSTALL.md).

## Quick start

```bash
# Locomotion (offline, batched over 4 CPU devices)
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder or .npz> --devices 4

# Dexterous manipulation (Hand mesh + Object mesh on GRAB)
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder>

# Whole-body HOI (G1 + SHARPA Wave)
uv run python scripts/retarget/hoi.py --robot unitree_g1_sharpa_wave \
    --clips grab:s1/cup_drink_1@132-1018 --object-parts <GRAB parts folder>

# Real-time streaming teleoperation (synthetic smoke tests)
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5

# Archon Anchor 1 operator calibration & pure-Python CPU MuJoCo Sim-Deploy (G1 + BrainCo Revo2)
uv sync --python 3.11 --extra vis --extra sim-deploy && uv run python scripts/setup/fetch_anchor1.py
uv run python scripts/teleop/calibrate_operator.py --synthetic --mode l3 --out outputs/teleop/operator_scaler.json
uv run python scripts/teleop/anchor1_sim.py --zmq-sub tcp://127.0.0.1:5556 --frame relocate --viewer --show-ghost
```

<table>
  <tr>
    <td><img src="docs/media/anchor1_sim_locomotion.gif" width="100%" alt="EMR Anchor 1 MuJoCo Sim-Deploy locomotion with translucent H' reference ghost"></td>
    <td><img src="docs/media/anchor1_sim_grab_hands.gif" width="100%" alt="EMR Anchor 1 dual-thread whole-body and BrainCo Revo2 hand teleop in MuJoCo"></td>
  </tr>
</table>

<sub>Full CLI options, Python API (`import emr`), evaluation and rendering: [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) & [docs/TELEOP.md](docs/TELEOP.md). To reproduce the tables in [arXiv:2612.03948](https://arxiv.org/abs/2612.03948), use `v0.1.9.2` (`release/0.1`).</sub>

## Documentation

| Document | Content |
|---|---|
| [CHANGELOG.md](CHANGELOG.md) | Release notes and benchmarks per version |
| [docs/INSTALL.md](docs/INSTALL.md) | Installation per OS, derived hand models, datasets |
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | Offline retargeting, evaluation, rendering, Python API |
| [docs/TELEOP.md](docs/TELEOP.md) | Causal streaming teleoperation (14 humanoids, 6 hands) |
| [docs/PARKOUR.md](docs/PARKOUR.md) | Terrain-aware parkour retargeting (experimental / init) |
| [docs/benchmarks/](docs/benchmarks/README.md) | Datasets, splits, metrics, speed protocol, baselines |
| [docs/ASSETS.md](docs/ASSETS.md) | Robot assets, pinned commits, licences, shipped configs |

The repo also includes a built-in coding-agent skill ([.agents/skills/emr](.agents/skills/emr/SKILL.md), mirrored to `.claude/skills/emr`) auto-loaded by Claude Code and Codex.

## Community

Open a GitHub issue for questions or bug reports, or join the EMR WeChat group (**EMR 技术交流群**):

<img src="https://rcl-robotics.github.io/emr-project/assets/img/wechat_group.png" width="220" alt="WeChat QR code for the EMR discussion group">

<sub>WeChat QR codes expire every 7 days; this image is kept current on the project page.</sub>

## Citation

```bibtex
@article{lu2026emr,
  title   = {EMR: Efficient and High-Fidelity Motion Retargeting for Humanoids and Dexterous Hands},
  author  = {Lu, Zuxing and Sun, Jinyi and Zhou, Han and Sun, Changyin and Zuo, Xingxing},
  journal = {arXiv preprint arXiv:2612.03948},
  year    = {2026}
}
```

## Acknowledgements & Licence

Built on [frax](https://github.com/StanfordASL/frax) (JAX kinematics & ElastiQP on CPU float64), [JAX](https://github.com/jax-ml/jax), and [SOMA-X](https://github.com/NVlabs/SOMA-X). Code is released under [Apache-2.0](LICENSE); datasets, body models, and robot assets keep their own licences ([docs/ASSETS.md](docs/ASSETS.md)).

## Star History

<a href="https://www.star-history.com/#Beat-in-our-hearts/EMR&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=Beat-in-our-hearts/EMR&type=Date" />
 </picture>
</a>
