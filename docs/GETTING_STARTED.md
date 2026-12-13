# Getting started

Install EMR, the robot models and the data first ([INSTALL.md](INSTALL.md)), and check the set-up with
`uv run python scripts/setup/check_env.py`. Every script prints its options with `--help`. The
commands below are written for bash and run the same on Linux, macOS and Windows; in PowerShell write
a command that continues with `\` on one line. Core pinning (`--cores`) and `--memory-max` act on Linux
only ([INSTALL.md](INSTALL.md#platform-differences)).

## Locomotion: SOMA / SMPL-X to a humanoid

```bash
# retarget a folder of clips (or one .npz) to the G1, batched over 4 CPU devices
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder or .npz> --devices 4
# self-collision avoidance is on by default; turn it off (about 25-40 % more frames per second, most on one thread)
uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion <clip.npz> --no-self-collision
# repair one-frame pops, then smooth the output, for playback and demo videos (both off by default; see below)
uv run python scripts/retarget/locomotion.py --robot booster_t1 --motion <folder or .npz> --window-repair --smooth-output
# render a result next to the human skeleton
uv run python scripts/visualize/locomotion.py --result <run folder>/<clip>.npz --human --out <video.mp4>
# evaluate runs against their human motions
uv run python scripts/eval/locomotion.py --run g1=<run folder> --out <eval folder>
```

`--robot` is one of the fourteen shipped humanoids: `unitree_g1`, `unitree_h2`, `tienkung` (X-Humanoid Tien Kung 3.0),
`agibot_x2` (AgiBot Lingxi X2 Ultra), `agibot_a3` (AgiBot Expedition A3), `booster_k1`, `booster_t1`,
`roboparty_rp1`, `limx_oli` (LimX Dynamics Oli), `fourier_n1`, `engineai_pm01` (EngineAI PM01 Edu),
`engineai_t800`, `unitree_r1` (Unitree R1) and `unitree_r1_air` (Unitree R1 Air). Each has SOMA and SMPL-X configs,
and each runs in streaming teleoperation as well
([TELEOP.md](TELEOP.md)).

The paper's main locomotion tables (accuracy and frames per second) run EMR with
`--no-self-collision`; the runs with self-collision avoidance (the default) are its ablation
([benchmarks/locomotion.md](benchmarks/locomotion.md#running-emr) lists the commands).

SOMA files are recognised by content; SMPL-X files are AMASS-style `.npz`. Each result stores the
robot's base pose and joint positions per frame (`q`: base position, base wxyz quaternion, the joints
in `joint_names` order).

Every registered locomotion config enables tracking-error inertia (`solver.lag_keep: 0.5`, code default `0`; HOI's
body pass keeps `0`): each frame's tracking targets retain half of the error left at the end of the previous frame
(faded to `0` on planted stance legs and the root), with task weights scaled so a steady error pulls as before. Links
held back by self-collision, a speed cap or a stance ramp catch up smoothly instead of popping in one frame (`lag_keep:
0` restores the exact pre-0.2.1 solve).

`--window-repair` (off by default) removes most of the one-frame pops that the per-frame solve cannot avoid: when
a constraint switches on between two frames (crossed feet meeting, a joint reaching its speed cap or its limit), a
link can jump 100-350 mm in one frame. The repair re-solves a 21-frame window around each pop as one problem, with
joint limits, joint speed, floor and self-collision held at every frame, and keeps the window only if nothing gets
worse and it is smoother; all other frames are unchanged. On the 10 % validation splits it removes 57-80 % of the
large pops (most help on Booster T1, AgiBot X2 and LimX Oli, which cross their feet most) and costs 18-61 % of the
solve time, reported apart from the solve (`summary.json`: `window_repair`).

`--smooth-output` (off by default) filters each solved trajectory before it is written, for playback and
demo videos, where one-frame jerks at foot contact changes show at close range. It is a Savitzky-Golay
filter of `--smooth-window` frames (default 9: 0.3 s at 30 fps; choose the window for your frame rate) on
the joints and the root, after the solve (and after `--window-repair`). The joints stay within their limits, the
robot's lowest floor point is no lower than in the solved motion, and frames where the filter would bring two links
closer than allowed or move a joint faster than its speed limit keep the solved pose. Without the flag the output
is the solved trajectory, unchanged. The filter trades a little accuracy for smoothness
(on LAFAN1 across the twelve humanoids: joint jerk 12-43 % lower, limb direction error at most 0.07° higher,
foot slide 0.3-1.3 cm/s higher), takes about as long as the solve, and is not counted in the solve time; the result
records it in `meta["post_filter"]`.

In Python:

```python
from emr.human.soma import load_soma_npz
from emr.tasks.locomotion import LocomotionRetargeter

motion = load_soma_npz("path/to/clip.npz")
engine = LocomotionRetargeter("unitree_g1")
result = engine.retarget(motion)      # result.q: [T, 7 + 29]
smoothed = engine.smooth(result)      # optional: the output filter of --smooth-output
```

## Dexterous manipulation: a MANO hand and an object to a robot hand

```bash
# GRAB benchmark clips, Hand mesh + Object mesh (the main mode); <parts folder>/<object>/ holds the
# object's convex parts. One process, one core; split --clips over processes to run in parallel.
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder>
# Keypoints + Object mesh
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts <parts folder> --methods interaction_mesh --tag _im
# Unitree Dex5-1, Wuji Hand 2.2 or Linker Hand L20 / O6; both hands of ARCTIC clips
uv run python scripts/retarget/dexterous.py --robot unitree_dex5 --hand-template subject --object-parts <parts folder> --tag _dex5
uv run python scripts/retarget/dexterous.py --robot wuji_hand2 --hand-template subject --object-parts <parts folder> --tag _wuji
uv run python scripts/retarget/dexterous.py --robot linker_hand_l20 --hand-template subject --object-parts <parts folder> --tag _l20
uv run python scripts/retarget/dexterous.py --dataset arctic --sides right left --object-parts <ARCTIC parts folder>
# compare runs; render human hand vs robot hand (run folders relative to the outputs root)
uv run python scripts/eval/compare_dexterous_runs.py --run "emr=grab_to_robot_hand/grab_runs:contact_surface" \
    --out grab_to_robot_hand/compare
uv run python scripts/visualize/dexterous.py --run-dir grab_to_robot_hand/grab_runs --methods contact_surface
```

A run writes its per-clip results to `<out-dir>/<dataset>_runs<tag>/` (`--out-dir` default:
`grab_to_robot_hand` under the outputs root, `EMR_OUTPUTS_DIR`; the script prints the folder) and its
table to `<out-dir>/<dataset>_results<tag>.md`. Give runs of different robots or settings their own
`--tag` (e.g. `--tag _dex5`): a clip solved again with other settings replaces the stored one. The
compare and render scripts take that run folder relative to the outputs root as above, absolute, or
relative to the repository (`outputs/grab_to_robot_hand/grab_runs` when the outputs root is the default
`outputs/`). The renderer draws a run made with `--max-frames` on the frames it solved and writes the
videos to `videos/grab_to_robot_hand` under the outputs root; both scripts exit non-zero when a run folder
is missing or a clip fails.

`--robot` is one of `sharpa_wave` (default), `unitree_dex5`, `wuji_hand2`, `rp_hand` (RoboParty RP Hand),
`linker_hand_l20`, `linker_hand_o6` (LinkerBot Linker Hand L20 / O6) and `brainco_revo2` (BrainCo Revo2). The RP Hand,
Linker Hand and Revo2 models are derived once after fetching the assets (`scripts/setup/derive_rp_hand.py`,
`scripts/setup/derive_linker_hand.py`, `scripts/setup/derive_revo2.py`, see [INSTALL.md](INSTALL.md#robot-models)).

`--fast-prep` (off by default) reuses the per-object preparation across the clips of one process:
the object's rasterized shell and distance transform, its distance grid and the device copy of it,
and the warm-up compiles of the surface polish. The results are identical; it saves time when a
process solves several clips of the same objects (e.g. with `--order object`).

Methods (`--methods`):

| Method | Mode |
|---|---|
| `contact_surface` | Hand mesh + Object mesh: the robot's finger pads go to the contact points of the human hand mesh, starting from the Keypoints + Object mesh solution, with the hand at most about 1 mm inside the object |
| `contact_surface_strict` | the same with no penetration band |
| `interaction_mesh` | Keypoints + Object mesh: only the 21 hand keypoints and the object |
| `contact_frax` | Hand mesh only, without object geometry |

In Python:

```python
from emr.robots import RobotHand
from emr.tasks.dexterous import DexterousPipeline, clip_object

robot = RobotHand.from_config("sharpa_wave")
# clip: hand, contact anchors, object mesh and poses (e.g. eval.grab_bench.make_grab_clip)
run = DexterousPipeline(robot).retarget_clip(clip, "surface", clip_object(clip, parts_folder))
q = run.q                                                                # [T, 6 + joints]
```

## Human-object interaction: whole body with hands

```bash
# one GRAB clip (id with its frame window) to the G1 with SHARPA Wave hands
uv run python scripts/retarget/hoi.py --robot unitree_g1_sharpa_wave \
    --clips grab:s1/cup_drink_1@132-1018 --object-parts <GRAB parts folder>
# the 17-clip benchmark list, one process per core on cores 0-3 (pinned on Linux)
uv run python scripts/retarget/hoi.py --clips hoi_small17 --cores 0-3 \
    --object-parts <GRAB parts folder> --arctic-parts <ARCTIC parts folder>
# score and render
uv run python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17
uv run python scripts/visualize/hoi.py --result hoi/hand_first/s1_cup_drink_1.npz --out hoi/videos/cup_drink_1.mp4
```

`--robot` is one of `unitree_g1_sharpa_wave`, `unitree_g1_dex5`, `unitree_h2_sharpa_wave`,
`unitree_h2_dex5` and `roboparty_rp1_rp_hand` (RoboParty RP1 with an RP Hand on each wrist). The method
is `hand_first` (`--method hand_first_fast` runs it with cheaper settings, about 2x faster solve / 10x
faster wall time on one core; `--method two_stage` is the lean two-stage HOI solver with wrist-feasible
hands and held-object-as-link body solve, see
[benchmarks/hoi.md](benchmarks/hoi.md#running-emr); `--method decoupled` solves body and hands
independently and is built for `unitree_g1_sharpa_wave` and `roboparty_rp1_rp_hand` only). Method
settings can be changed with `--set key=value`.

## Benchmarks

[benchmarks/](benchmarks/README.md) describes the datasets and splits, the result format every
method's output is converted to, how results are scored, and how each baseline was run. Speed is
reported for solving only (no start-up, compilation, preprocessing or writing).
