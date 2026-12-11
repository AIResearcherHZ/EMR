# Human-object interaction benchmark

The [fixed-base MetalBrew benchmark](any4hdmi_metalbrew.md) covers upper-body tracking on manipulation clips. Object placement and hand contact require the HOI protocol below.

Whole-body human motion with both hands on an object (SMPL-X body, MANO hands, object mesh and
poses) retargeted to a humanoid with dexterous hands: the data and clip lists, how EMR is run and
scored, the metrics and gates and the speed protocol (the results are in the paper). The baselines
are described in [baselines.md](baselines.md#human-object-interaction); roots and data layout in
[README.md](README.md).

Scope: kinematic retargeting only (no physics simulation, no policy tracking, no RL success rate).
One evaluator scores every method on EMR's MuJoCo evaluation model and the true object meshes.
Objects are always used at their real size (scale 1.0) by every method.

> **Reproducing the paper.** `0.2.0` replaces the 80-DoF HOI body stage with the unified 36-DoF
> body solver, so its numbers differ slightly from the paper tables; use `v0.1.9.2` (`release/0.1`)
> to reproduce the paper exactly.

In the repository: the clip loader (`src/emr/datasets/hoi_clips.py`), the clip
lists (`src/emr/configs/datasets/hoi_*.json`), the methods
(`src/emr/tasks/hoi/`), the robots (`src/emr/robots/hoi_robot.py`
and `configs/robots/unitree_{g1,h2}_{sharpa_wave,dex5}.json`), the entry point
(`scripts/retarget/hoi.py`), the evaluator (`src/emr/eval/hoi.py`,
`scripts/eval/hoi.py`) and its metric configuration
(`src/emr/configs/benchmarks/hoi_metrics.json`).

## Robots

| registry key | body | hands |
|---|---|---|
| `unitree_g1_sharpa_wave` (default) | Unitree G1, 29 DoF | SHARPA Wave, 22 DoF each |
| `unitree_g1_dex5` | Unitree G1, 29 DoF | Unitree Dex5-1, 20 DoF each |
| `unitree_h2_sharpa_wave` | Unitree H2, 31 DoF | SHARPA Wave, 22 DoF each |
| `unitree_h2_dex5` | Unitree H2, 31 DoF | Unitree Dex5-1, 20 DoF each |

Each hand's root is fixed in the body's wrist link at a configured mount (`hand_mount`; the left
mount mirrors the right). Their collision spheres and self-collision pairs come from
`scripts/setup/build_hoi_robot.py` (stored in `configs/robots/collision/<robot>.yml`). The H2's
wrist pitch range is +-33 deg (G1: +-92.5 deg): where the human palm orientation needs more, the
body holds the wrist at its limit and the palm misses its target.

Setup: install with the evaluation extra, which `hand_first`, `hand_first_fast` and `two_stage` need for MuJoCo
(`uv sync --python 3.11 --extra vis --extra eval`, as in the top-level README), then
`uv run python scripts/setup/fetch_assets.py`, and `uv run python scripts/setup/derive_dex5.py` for
the Dex5-1 robots.

## Getting the data

The clips come from the whole-body releases of GRAB (grab.is.tue.mpg.de) and ARCTIC
(arctic.is.tue.mpg.de), both under the MPI non-commercial research licence, read as published from
`EMR_GRAB_DIR` / `EMR_ARCTIC_DIR` (defaults `<data>/raw_datasets/dexterous/{grab,arctic}`), with
the SMPL-X and MANO models under `<data>/body_models` (`EMR_BODY_MODELS_DIR`, `EMR_MANO_DIR`). The
loader (`load_hoi_clip`) builds the SMPL-X body, both MANO hands, the contact anchors (the
dexterous benchmark's App. I rule, cached under `cache/grab_anchors/`), the object's rigid parts
(ARCTIC: base and hinged top with the articulation angle) and the table if the clip has one (a
45 x 54 cm plate). GRAB is subsampled from 120 to 30 fps (every 4th frame); ARCTIC is used at 30 fps.

The hands collide with the object's convex parts (the dexterous benchmark's CoACD parts, see
[dexterous.md](dexterous.md#getting-the-data)): `--object-parts <GRAB parts folder>` and
`--arctic-parts <ARCTIC parts folder>`.

The loader also reads HUMOTO (github.com/adobe-research/humoto, Adobe Research License v1.1,
research only; root `EMR_HUMOTO_DIR`, default `<data>/raw_datasets/hoi/humoto`). Its `.glb`
sequences are converted to SMPL-X bodies, MANO hands and objects by
`scripts/data/hoi/humoto_to_smplx.py`, and the objects' convex parts (V-HACD) are built by
`scripts/data/hoi/humoto_object_parts.py` (`--humoto-parts`); the converted data are never
published. HUMOTO is not in the main benchmark set; the paper uses five HUMOTO clips only in its
unseen-clip check.

## Clip lists

Format `hoi_clip_list_v1`: each clip names its dataset, sequence, tags and window
`[start, stop)` in source frames, the span from the first to the last contact of either hand
+- 0.5 s. A clip id carries its window, e.g. `grab:s1/cup_drink_1@132-1018`.

- **`hoi_small17`**: the 17-clip main set. 11 GRAB clips with rigid objects and
  6 ARCTIC clips with articulated objects, in three tiers (easy, medium, hard), one-hand and
  bimanual, with head phases (drinking, a phone call, putting on glasses) and hand-to-hand
  transfers. 6,432 frames at 30 fps; its 11 GRAB clips have 2,556 frames.
- **`hoi_smoke6`**: 6 clips of `hoi_small17` for debugging.
- **`hoi_h2_batch8`**: 8 GRAB clips where H2 + SHARPA Wave is hard for `hand_first` (it passes 1 of 8:
  palm misses with the wrist at its limit, or the acceleration gates); the wrist-bound check of `two_stage`.
- **`hoi_tune4`**, **`hoi_bimanual4`**, **`hoi_arctic4`**: small debugging sets.
- **`hoi_grab22`**: 22 GRAB clips used during development; not used for the reported results.
- **`hoi_humoto5`**: a five-clip HUMOTO set, each clip with one rigid hand-held object.

## Running EMR

The method is `hand_first`, with Keypoints + Object mesh hands: each hand is first solved alone
against the real-size object (the dexterous benchmark's Keypoints + Object mesh mode, the two hands
coupled where they overlap), then a whole-body QP follows the solved palms, and a trajectory
Gauss-Newton pass smooths body, feet, knees, elbows and head. The object follows the human's path
scaled by s = robot leg / human leg about the floor, with its lowest point on its support; a held
object follows the achieved palm by a few millimetres. Its registered defaults are the reported
setting.

```bash
GRAB_PARTS=<GRAB parts folder>; ARCTIC_PARTS=<ARCTIC parts folder>
# the 17 clips, one pinned single-threaded process per core (each takes up to about 5 GB of memory)
uv run python scripts/retarget/hoi.py --clips hoi_small17 --method hand_first --robot unitree_g1_sharpa_wave \
    --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS --cores 0-3
# a quick look at one clip
uv run python scripts/retarget/hoi.py --clips grab:s1/cup_drink_1@132-1018 --method hand_first \
    --object-parts $GRAB_PARTS --max-frames 40 --tag _quick
# render the human and the result (video and contact sheet)
uv run python scripts/visualize/hoi_compare.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/vis --cores 0-3
```

`--cores` runs one pinned process per core. `--clips-per-process N` (default 1) lets each of these
processes run N clips before a fresh one takes over: for `hand_first`, whose compiled programs do
not depend on the clip, the later clips skip the start-up and most of the compilation (solve time is
counted the same way). A process that fails on a clip stops there, so the rest of its N clips are
not run either; run the command again to finish them (clips with a stored result are skipped unless
`--overwrite`).

Results go to `<outputs>/hoi/<method><tag>/<clip>.npz/.json` (`HOIResult`, format
`emr_hoi_result_v1`: robot `q [T, 7 + joints]`, object, part and table poses, `object_scale`,
solve-only timing). `--robot` takes the four registry keys above; `--set key=value` overrides a
method setting.

The other registered method (`src/emr/tasks/hoi/__init__.py`) is the ablation
`decoupled` (`--method decoupled`): the locomotion solve for the body and the floating-hand solve for
the fingers, without coupling; it is built for `unitree_g1_sharpa_wave` only.

`hand_first_fast` (`--method hand_first_fast`; its settings are `HOIConfig.fast()` in
`src/emr/tasks/hoi/config.py`) runs the same cascade with cheaper settings: the
Keypoints + Object mesh hands with fewer iterations, their topology rebuilt every 4th frame and no
solve for a hand that never comes near the object; two IK steps per frame; two smoothing iterations;
the tracking pass only where the smoothed trajectory breaks a hard row; one head re-push round; and
no overlap between the two hands' collision spheres. On one core it is about 2x faster than
`hand_first` (3.7x faster solve / 13.4x faster warm wall time than before the speed-up), with no core
metric more than 5 % worse on `hoi_smoke6` ([Speed](#speed)). The paper's numbers are `hand_first`.

`two_stage` (`--method two_stage`, alias `arch_b`; `src/emr/tasks/hoi/two_stage.py`) is the lean
two-stage HOI redesign, on all four robots, with its own settings (`TwoStageConfig` in
`tasks/hoi/config.py`, 57 against `hand_first`'s 100). Its hand stage (`HandStage`,
`tasks/hoi/hand_stage.py`) solves both floating hands with the Keypoints + Object mesh method on
keyframes (the frames in between interpolated, and solved again where they sink into the object) and
gives a hand plan: fingers, each palm in its contacted part's frame, the free-hand palm, blend and
contact ramps, and the hands' collision spheres; on H2 it keeps the palm inside the wrist pitch / yaw
range relative to the human forearm. One body solve (`BodySolver`, `tasks/hoi/body_solver.py`) on
the body without fingers then follows the planned palms: a causal frame-by-frame sweep with hard
floor, self-collision and object rows, a banded Gauss-Newton refine over the clip, and a projection
on the windows where a hard row is still violated. A held object is a link of the hand that holds it
(`ObjectModel`, `tasks/hoi/held_object.py`). Last, the fingers are refit at the achieved palm
wherever it misses the planned palm by more than `refit_mm` (3 mm) or `refit_deg` (2 deg) on frames
whose palm target is fully object-relative, and body joints and fingers are merged into the robot's
joint order (`emr_hoi_result_v1`). `hand_first` stays the reported method until `two_stage` holds its
metric budget on `hoi_small17`.

## Scoring

```bash
uv run --extra eval python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17 --cores 0-3
```

`--run NAME=DIR` (repeatable, relative to the outputs root) names result folders; the clips are
reloaded from GRAB / ARCTIC with the stored windows and scored by `evaluate_result`. Per-clip
metrics go to `DIR/eval/<clip>.json`, the table to `<outputs>/<out>.md` and the pooled numbers to
`<out>.json`; `--by-tag` adds one table per clip tag (rigid / articulated, tiers). A result whose
`object_scale` is not 1 gets no human-scene rows (Contact@, F1, wrist offsets).

## Metrics

Definitions and thresholds are in `hoi_metrics.json` and the docstrings of `eval/hoi.py`. Hand
metrics are computed per hand and pooled over anchor-frames; an articulated object is scored per
part. Body positions are compared with the human scaled by s = robot leg / human leg.

1. **Contact**: Contact@2/P3 and Contact@5/P2 (the dexterous benchmark's definitions; the main
   contact rows), contact F1@5, hand within 10 / 5 mm of the object on contact frames, bimanual
   sync (both hands within 5 mm when both human hands touch), false contact on free frames, the
   object-to-head relation on head phases.
2. **Object and wrist**: palm orientation (deg) and MCP-centroid position (mm) in the contacted
   part's frame against the human's; object placement against the s-scaled human object path;
   object acceleration against the human's; a resting object must not move; articulation error;
   support violation.
3. **Fingers**: finger direction, normalised fingertip and pinch distance errors.
4. **Body**: limb direction errors (torso, upper arm, forearm, thigh, shank), feet position,
   pelvis height, knee angle and head orientation against the scaled human.
5. **Physical plausibility**: hand-object penetration (deepest, p99, frames > 2 mm, frames > 5 mm),
   body-object (head included), floor, table, self, hand-body and hand-hand penetration, finger
   self-penetration, foot sliding and floating, joint limits, velocity limits and jumps.
6. **Smoothness**: body joint acceleration RMS and p99, pelvis acceleration RMS, jerk, wrist and
   finger acceleration.
7. **Speed**: solve-only FPS.

Open thin-walled objects (cups, mugs, bowls, the wine glass): hand-object depth is measured in the
cavity-filled solid minus the pocket the human's own hand occupies in the cavity, the same for
every method; the fully filled values are supplementary rows.

**Gates** (per clip; "clips passing all gates" counts the clips that pass every one): hand within
10 mm on at least 95 % of contact frames; no hand-object frame deeper than 5 mm; body-object,
self and hand-hand penetration at most 5 mm; no floor penetration > 1 cm; joint acceleration RMS
<= 2.5 rad/s² and p99 <= 10.3, pelvis acceleration RMS <= 0.64 m/s²; no joint-limit violation or
jump > 0.5 rad; a resting object does not move, articulation error 0, support violation <= 2 mm;
and three proximity gates (`"round": 2` in `hoi_metrics.json`): hand within 10 mm on at least
95 % of near frames (human hand within 10 mm), no run of more than 5 near frames with the hand
farther than 30 mm, and hand within 5 mm on at most 10 % of far frames (human hand beyond 30 mm).

## Speed

Solve-only frames per second over the clip's real frames, one thread per process, CPU only: the
floating-hand solves, the body solve and the smoothing pass are included; compilation, clip
loading, anchors and signed-distance grids, start-up and writing are not. Measured on an Intel Core
Ultra 7 265K, one single-threaded process per core. With `--clips-per-process N` the later clips of
a process skip most of the compilation, which shortens the wall time but not the solve time.

`scripts/tools/profile_hoi.py` profiles one method on one pinned core (`--core auto`: the least busy
P-core) with single-threaded BLAS and XLA: `--warmup` untimed passes over the clips, then
`--repeats` timed passes (solve, wall and process CPU time, CPU residency, a per-stage table), the
evaluation, and with `--baseline <report>.json --enforce-budget` a check against a stored report: no
gate that passed fails, and no core metric is more than 5 % worse (with small absolute floors). When
the machine is shared (residency below 95 %), compare CPU time, not wall time. For results with palm
targets (`hand_first`, `hand_first_fast`, `two_stage`) it also reports the wrist-bound diagnostic on
frames whose palm target is fully object-relative: the share whose target needs a wrist pitch or yaw
outside the joint limits given the achieved forearm, the share with the wrist within 1 deg of a
limit, and the mean angle between the robot and the human forearm.

```bash
uv run python scripts/tools/profile_hoi.py --core 2 --method hand_first_fast --clips hoi_smoke6 \
    --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS \
    --baseline outputs/hoi/profile/baseline_smoke6.json --enforce-budget --out hoi/profile/hand_first_fast
uv run python scripts/tools/profile_hoi.py --method two_stage --clips hoi_smoke6 \
    --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS --warmup 1 --repeats 2 --out hoi/profile/two_stage_smoke6 \
    --baseline outputs/hoi/profile/hand_first_smoke6.json --enforce-budget
uv run python scripts/tools/profile_hoi.py --method two_stage --robot unitree_h2_sharpa_wave --clips hoi_h2_batch8 \
    --object-parts $GRAB_PARTS --warmup 1 --repeats 1 --out hoi/profile/two_stage_h2_batch8
```

### `hand_first` and `hand_first_fast` speed-up

`hoi_smoke6` (6 clips, 1,996 frames) on `unitree_g1_sharpa_wave`, one P-core of the Core Ultra 7
265K while other jobs ran on the machine (the process had the core 76-94 % of the time); medians of
three passes:

| Method | Solve (s) | Solve FPS | Warm wall (s) | CPU (s) | Compilation in timed passes (s) | Contact@5/P2 | Hand-hand max (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hand_first` before the speed-up (commit 2a4df09) | 26.45 | 75.5 | 104.70 | 77.03 | 55.45 | 35.04 | 2.52 |
| `hand_first` | 14.13 | 141.2 | 14.87 | 13.43 | 0 | 34.80 | 2.59 |
| `hand_first_fast` | 7.12 | 280.5 | 7.82 | 7.33 | 0 | 34.46 | 1.29 |

Both pass the budget against the earlier report: no gate regresses, no core metric is more than 5 %
worse, and 5 of the 6 clips pass every gate, as before. The earlier version recompiled programs in
every pass; now the compiled programs are reused. `hand_first` does not reproduce the earlier
trajectories bit for bit (some solves add their terms in a different order).

### `two_stage` against `hand_first`

`two_stage` against `hand_first` (measurements of 2026-12-06, one pinned P-core of an Ultra 7 265K;
`hand_first` on `hoi_h2_batch8` was measured on its first pass, so only its solve time is given). The
core metrics are the 49 of the budget check, each within 5 % of `hand_first` or its small absolute
floor.

| Clips | Robot | Method | Solve time (s) | Solve FPS | Clips passing every gate | Core metrics within 5 % |
|---|---|---|---:|---:|---:|---:|
| `hoi_smoke6` (1,996 frames) | G1 + SHARPA Wave | `hand_first` | 17.95 | 111 | 5 of 6 | - |
| `hoi_smoke6` | G1 + SHARPA Wave | `two_stage` | 7.94 | 252 | 5 of 6 | 47 of 49 |
| `hoi_h2_batch8` (1,362 frames) | H2 + SHARPA Wave | `hand_first` | 15.85 | 86 | 1 of 8 | - |
| `hoi_h2_batch8` | H2 + SHARPA Wave | `two_stage` | 3.81 | 358 | 5 of 8 | 40 of 49 |

On `hoi_smoke6` the two metrics outside the budget are the upper-arm direction error (6.85 -> 7.25 deg)
and the body jerk (22.6 -> 24.7 rad/s^3, from `s1_cup_drink_1`, where the body solve's refine leaves
a self-collision overlap of up to 18 mm that its last pass removes over 23 frames); the hand-object
penetration of the worst frame drops from 3.0 to 2.3 mm. On `hoi_h2_batch8` `two_stage` fails only the acceleration gates of `s1_bowl_pass_1`,
`s1_cylindersmall_pass_1` and `s1_spheremedium_pass_1`, as `hand_first` does, and the worst
hand-object penetration drops from 15.1 to 3.8 mm; outside the budget are the object placement (mean
66 -> 77 mm, 3.2 -> 4.3 deg), the torso direction (0.68 -> 1.09 deg), the feet (position 6.9 -> 7.4 cm,
sliding 2.2 -> 2.7 cm/s, floating 0.50 -> 0.57 cm), the pelvis acceleration (+10 %), the object in the
body frame (+6 %) and the median hand-object penetration on contact frames (Eq. 18, 1.34 -> 1.51 mm).

The wrist-bound diagnostic on the same runs (frames whose palm target is fully object-relative):

| Clips | Robot | Method | Palm target outside the wrist range (%) | Wrist at a limit (%) | Forearm vs the human's (deg) |
|---|---|---|---:|---:|---:|
| `hoi_smoke6` | G1 + SHARPA Wave | `hand_first` | 0.0 | 0.0 | 23.8 |
| `hoi_smoke6` | G1 + SHARPA Wave | `two_stage` | 0.0 | 0.0 | 23.2 |
| `hoi_h2_batch8` | H2 + SHARPA Wave | `hand_first` | 14.0 | 11.5 | 20.7 |
| `hoi_h2_batch8` | H2 + SHARPA Wave | `two_stage` | 1.0 | 0.0 | 20.3 |

## Results

The paper reports EMR (`hand_first`) for the four robots on `hoi_small17`, the 17-clip main set. It
compares the baselines on 32 GRAB clips (7,294 frames) and also reports a 41-clip scale set and an
unseen-clip table; the clip lists of these sets are not included in this repository.
