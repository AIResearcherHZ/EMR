# Getting started

Install dependencies and robot models first ([INSTALL.md](INSTALL.md)), then verify with `uv run python scripts/setup/check_env.py`. Every script supports `--help`.

- **Streaming teleoperation & Anchor 1 Sim-Deploy**: [TELEOP.md](TELEOP.md)
- **Terrain-aware parkour**: [PARKOUR.md](PARKOUR.md)
- **Paper benchmarks & baselines**: [benchmarks/README.md](benchmarks/README.md)

---

## 1. Locomotion (SOMA / SMPL-X -> 14 humanoids)

```bash
# Retarget a clip or folder over 4 CPU devices (self-collision on by default)
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder or .npz> --devices 4

# Faster (+25–40% FPS, matches paper main tables) / smoother for demo videos
uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion <clip.npz> --no-self-collision
uv run python scripts/retarget/locomotion.py --robot booster_t1 --motion <clip.npz> --window-repair --smooth-output

# Render & evaluate
uv run python scripts/visualize/locomotion.py --result <run>/<clip>.npz --human --out <video.mp4>
uv run python scripts/eval/locomotion.py --run g1=<run> --out <eval_dir>
```

- **Robots (`--robot`)**: `unitree_g1`, `unitree_h2`, `unitree_r1`, `unitree_r1_air`, `tienkung`, `agibot_x2`, `agibot_a3`, `booster_k1`, `booster_t1`, `roboparty_rp1`, `limx_oli`, `fourier_n1`, `engineai_pm01`, `engineai_t800`.
- **Optional cleanup flags** (both off by default): `--window-repair` re-solves 21-frame windows around 1-frame contact/limit pops; `--smooth-output` applies a limit- and collision-safe Savitzky-Golay filter (`--smooth-window 9`).
- **Crash-safe resume (all 4 offline scripts)**: completed clips are saved atomically and skipped automatically on restart (`locomotion.py` flushes every `--chunk-size 64` clips); pass `--overwrite` to force re-solving.

```python
from emr.human.soma import load_soma_npz
from emr.tasks.locomotion import LocomotionRetargeter

motion = load_soma_npz("path/to/clip.npz")
engine = LocomotionRetargeter("unitree_g1")
result = engine.retarget(motion)   # result.q: [T, 7 + 29] (base xyz + wxyz + joints)
smoothed = engine.smooth(result)   # optional
```

---

## 2. Dexterous manipulation (MANO + Object -> 7 robot hands)

```bash
# GRAB (Hand mesh + Object mesh, default contact_surface)
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts_dir>

# Keypoints + Object mesh / other hands / bimanual ARCTIC
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts_dir> --methods interaction_mesh --tag _im
uv run python scripts/retarget/dexterous.py --robot unitree_dex5 --hand-template subject --object-parts <parts_dir> --tag _dex5
uv run python scripts/retarget/dexterous.py --dataset arctic --sides right left --object-parts <arctic_parts>

# Compare & render
uv run python scripts/eval/compare_dexterous_runs.py --run "emr=grab_to_robot_hand/grab_runs:contact_surface" --out grab_to_robot_hand/compare
uv run python scripts/visualize/dexterous.py --run-dir grab_to_robot_hand/grab_runs --methods contact_surface
```

- **Robots (`--robot`)**: `sharpa_wave` (default), `unitree_dex5`, `wuji_hand2`, `rp_hand`, `linker_hand_l20`, `linker_hand_o6`, `brainco_revo2`.
- **Methods (`--methods`)**: `contact_surface` (Hand + Object mesh, <= 1 mm band), `contact_surface_strict` (0 mm band), `interaction_mesh` (21 keypoints + Object mesh), `contact_frax` (Hand mesh only).
- **Tips**: give each setting its own `--tag`; add `--fast-prep --order object` to reuse per-object SDF prep across clips in one process.

```python
from emr.robots import RobotHand
from emr.tasks.dexterous import DexterousPipeline, clip_object

robot = RobotHand.from_config("sharpa_wave")
run = DexterousPipeline(robot).retarget_clip(clip, "surface", clip_object(clip, parts_folder))  # run.q: [T, 6 + joints]
```

### Clean MANO motion without a robot (experimental)

> **Experimental**: APIs and default weights may evolve as we gather broader dataset feedback.

`scripts/optimize/mano.py` removes hand-object penetration from the MANO hands themselves and keeps palmar contacts, pose and smoothness:

```bash
uv run python scripts/optimize/mano.py --dataset grab --limit 20 --processes 4 --eval
uv run python scripts/optimize/mano.py --dataset arctic --clips s01/box_use_01 --bimanual --eval --render
uv run python scripts/optimize/mano.py --mano-npz hand.npz --object-mesh cup.obj --object-poses poses.npy --side right --out outputs/mano_opt/cup.npz
```

```python
from emr.tasks.mano_opt import ManoOptimizer, evaluate_mano_opt, load_clip, optimize_episode

[episode] = load_clip("grab", "s1/mug_pass_1.npz")
[(fixed, result)] = optimize_episode(episode, optimizer=ManoOptimizer())  # reuse the optimizer for more clips
print(evaluate_mano_opt(episode, fixed))
```

---

## 3. Whole-body HOI (SMPL-X + Hands + Object -> 5 humanoid-hand pairs)

```bash
# Single clip / 17-clip benchmark on cores 0-3 (Linux pinning)
uv run python scripts/retarget/hoi.py --robot unitree_g1_sharpa_wave --clips grab:s1/cup_drink_1@132-1018 --object-parts <grab_parts>
uv run python scripts/retarget/hoi.py --clips hoi_small17 --cores 0-3 --object-parts <grab_parts> --arctic-parts <arctic_parts>

# Evaluate & render
uv run python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17
uv run python scripts/visualize/hoi.py --result hoi/hand_first/s1_cup_drink_1.npz --out hoi/videos/cup_drink_1.mp4
```

- **Robots (`--robot`)**: `unitree_g1_sharpa_wave`, `unitree_g1_dex5`, `unitree_h2_sharpa_wave`, `unitree_h2_dex5`, `roboparty_rp1_rp_hand`.
- **Methods (`--method`)**: `hand_first` (default), `hand_first_fast` (~2x faster solve / ~10x faster wall), `two_stage` (wrist-feasible hands + held-object-as-link body), `decoupled` (independent baseline; G1+SHARPA / RP1+RP Hand). Override any field with `--set key=value`.
