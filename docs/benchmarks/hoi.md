# Human-object interaction benchmark

Whole-body human motion with both hands on an object (SMPL-X body, MANO hands, object mesh and
poses) retargeted to a humanoid with dexterous hands: the data and clip lists, how EMR is run and
scored, the metrics and gates and the speed protocol (the results are in the paper). The baselines
are described in [baselines.md](baselines.md#human-object-interaction); roots and data layout in
[README.md](README.md).

Scope: kinematic retargeting only (no physics simulation, no policy tracking, no RL success rate).
One evaluator scores every method on EMR's MuJoCo evaluation model and the true object meshes.
Objects are always used at their real size (scale 1.0) by every method.

In the repository: the clip loader (`extreme_motion_retargeting/datasets/hoi_clips.py`), the clip
lists (`extreme_motion_retargeting/configs/datasets/hoi_*.json`), the methods
(`extreme_motion_retargeting/tasks/hoi/`), the robots (`extreme_motion_retargeting/robots/hoi_robot.py`
and `configs/robots/unitree_{g1,h2}_{sharpa_wave,dex5}.json`), the entry point
(`scripts/retarget/hoi.py`), the evaluator (`extreme_motion_retargeting/eval/hoi.py`,
`scripts/eval/hoi.py`) and its metric configuration
(`extreme_motion_retargeting/configs/benchmarks/hoi_metrics.json`).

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

Setup: install with the evaluation extra, which `hand_first` needs for MuJoCo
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

The other registered method (`extreme_motion_retargeting/tasks/hoi/__init__.py`) is the ablation
`decoupled` (`--method decoupled`): the locomotion solve for the body and the floating-hand solve for
the fingers, without coupling; it is built for `unitree_g1_sharpa_wave` only.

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

## Results

The paper reports EMR (`hand_first`) for the four robots on `hoi_small17`, the 17-clip main set. It
compares the baselines on 32 GRAB clips (7,294 frames) and also reports a 41-clip scale set and an
unseen-clip table; the clip lists of these sets are not included in this repository.
