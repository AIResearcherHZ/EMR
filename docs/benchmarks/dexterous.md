# Dexterous benchmark

The [MetalBrew Any4HDMI benchmark](any4hdmi_metalbrew.md) also uses OakInk2. There it supplies wrist positions and palm orientations for arm tracking. Finger articulation and hand-object contact are evaluated in the dexterous protocol below.

A human hand manipulating an object (MANO hand + object mesh and poses) retargeted to a robot hand,
the SHARPA Wave (22 DoF) and the Unitree Dex5-1 (20 DoF): the datasets and clip lists, how EMR is
run and scored, the metrics and the speed protocol (the results are in the paper). The baselines
are described in [baselines.md](baselines.md#dexterous); roots and data layout in
[README.md](README.md).

Scope: kinematic retargeting only. There is no physics simulation and no reinforcement learning, so
grasp stability and task success are out of scope; "contact" is interaction geometry. Objects are
always used at their real size.

> **Reproducing the paper.** `0.2.0` uses faster approximations in the dexterous solver, so its
> numbers differ slightly from the paper tables; use `v0.1.9.2` (`release/0.1`) to reproduce the
> paper exactly.

In the repository: the dataset loaders (`src/emr/datasets/`), the clip lists
(`src/emr/configs/datasets/`), the retargeting entry point
(`scripts/retarget/dexterous.py`), the contact anchors (`src/emr/contact/`), the
metrics of CARD's App. G (CARD: arXiv 2610.36539; `src/emr/eval/`) and the run
comparison (`scripts/eval/compare_dexterous_runs.py`).

## Getting the data

| dataset | official source | licence | root (environment variable, default) |
|---|---|---|---|
| GRAB | grab.is.tue.mpg.de | MPI non-commercial research licence | `EMR_GRAB_DIR`, `<data>/raw_datasets/dexterous/grab` |
| ARCTIC | arctic.is.tue.mpg.de | MPI non-commercial research licence | `EMR_ARCTIC_DIR`, `<data>/raw_datasets/dexterous/arctic` (`meta/`, `raw_seqs/`, `splits_json/`) |
| OakInk2 | oakink.net/v2 (toolkit github.com/oakink/OakInk2) | CC BY-SA 4.0 | `EMR_OAKINK2_DIR`, `<data>/raw_datasets/dexterous/oakink2` (`data/`, `object_raw/`, `object_repair/`, `program/`, ...) |
| MANO hand model | mano.is.tue.mpg.de | MPI licence | `EMR_MANO_DIR`, `<data>/body_models` |

The loaders read the releases as published; no conversion step is needed. GRAB and ARCTIC forbid
passing modified data to third parties, so no converted data is distributed.

Two derived inputs are needed besides the releases:

- **Contact anchors** (CARD's App. I): the human hand's contact points, found by a 4.5 mm proximity
  rule on the true object mesh. They are computed on the first run of a clip and cached under the
  cache root (`EMR_CACHE_DIR`, `cache/grab_anchors/`); every method is scored against the same
  anchors.
- **Object convex parts**, needed by both main modes: a CoACD decomposition of each object
  (concavity 0.05, at most 16 parts, seed 0), one folder per object, `<parts>/<object>/collision.json`
  listing the part meshes (`collision/part_XX.stl`, metres, object frame); ARCTIC's articulated
  objects have one decomposition per rigid body, `<parts>/<object>/{bottom,top}/`. The benchmark
  runs used, for GRAB, the decomposition written by TopoRetarget's importer with these settings,
  and for ARCTIC and OakInk2 the same CoACD call on each body's mesh. The repository does not
  include a script that builds them for these datasets.

Robot models: `uv run python scripts/setup/fetch_assets.py`, then
`uv run python scripts/setup/derive_dex5.py` for the Dex5-1 (fingertip frames and clean collision
shells derived from the vendor URDFs; [docs/ASSETS.md](../ASSETS.md)).

## Clip lists

All in `src/emr/configs/datasets/`. Clips are cropped to the hand's contact
window +- 0.5 s and run at 30 fps. Left hands are mirrored into right-hand episodes (clip
`<clip>_left`, object `<object>_mirrored`), solved and scored as such.

| set | clip list | hand clips | frames |
|---|---|---:|---:|
| GRAB 100 (CARD's test set): subject s1, right hand, at least 1 s of contact, one clip per object round-robin | `grab_manifest.json` | 100 | 28,129 |
| GRAB two-hand: every s1 clip where both hands touch the object on the same frames for at least 0.5 s (left hand mirrored) | `grab_bimanual_s1.json` | 178 (89 clips) | 55,608 |
| ARCTIC two-hand: the 24 "use" sequences of subject s01, 11 articulated objects (a base and a hinged top) | `arctic_s01_use.json` | 48 | 31,012 |
| ARCTIC right hand: the right hands of the same runs | `arctic_s01_use.json` | 24 | 15,506 |
| OakInk2 single-hand: the 32 one-hand primitives of the manifest (`mode` `rh_main` 16, `lh_main` 16) | `oakink2_sub48.json` | 32 | 6,353 |
| OakInk2 two-hand: the 8 primitives with both hands on one object (`mode` `bh_main`) | `oakink2_sub48.json` | 16 | 3,164 |

Every set is run on both robots (12 sets). The sets are not independent: ARCTIC right hand is a
subset of ARCTIC two-hand, and the two OakInk2 sets partition one 40-primitive selection
(`scripts/data/dexterous/oakink2_manifest.py` rebuilds it). The OakInk2 two-hand set is small.

Tuning: EMR's solver settings were chosen on 16 GRAB s1 clips outside the GRAB 100 manifest (that
list is not in the repository); the thumb maps (`configs/dexterous/thumb_maps/`) were fitted on
20 other GRAB s1 clips outside the manifest. `grab_dev22.json` is a 22-clip subset of the GRAB 100
manifest for quick comparisons (`compare_dexterous_runs.py --subset`); the settings were not tuned
on it.

## Running EMR

EMR has two main modes, named by how the human hand enters the optimisation:

- **Hand mesh + Object mesh** (`--methods contact_surface`, the `surface` preset; the default when
  `--object-parts` is given): contact anchors on the MANO hand mesh, collision with the object's
  convex parts, CARD's objective on frax (trust-region SQP, CPU, float64). The Keypoints + Object
  mesh solution is its start and prior; open thin-walled objects count as solid inside, anchors
  deeper than 1 mm inside the object are moved out to that depth, and a surface polish against the
  object's signed-distance grid ends the solve (skipped on frames where the hand is more than 10 mm
  from the object). Near contact the wrist is smoothed in the object's frame. There the object's
  tracked pose is denoised, except on the frames where the hand moves with the object, such as
  shaking a bottle: those keep the tracked pose, so the hand does not slide off the object. On
  ARCTIC's articulated objects the same steps run on the object's rigid bodies: anchors are moved
  out to 1 mm in the union of the bodies, and the polish works against each body's distance grid
  (its corrections smoothed by the same information-weighted rule, with a stronger wrist prior);
  only the object-frame wrist filter is skipped there (the wrist is filtered in the world frame).
- **Keypoints + Object mesh** (`--methods interaction_mesh`): TopoRetarget's interaction-mesh
  method on EMR's solver: the 21 hand keypoints, the object mesh, its convex parts and poses; no
  anchors and no hand mesh.

An ablation, **Hand mesh only** (`--methods contact_frax`, the fast preset; the default without
`--object-parts`), sees only the anchors and a pseudo-object built from them; it was not tuned.
`--methods contact_surface_strict` is a stricter variant of the surface preset: anchors are moved
onto the surface (anchors inside the object out to it, anchors above it in by at most 1.5 mm)
instead of only out of depths over 1 mm, and the polish goes to 0 mm. The wrist is filtered in the
object's raw tracked pose on every frame (no denoising), and on ARCTIC's articulated objects the
anchors are left as they are.

Two hands: when both hands are retargeted (`--sides right left`, as in the GRAB two-hand and ARCTIC
commands below, and on OakInk2's two-hand primitives), `contact_surface` runs the alternating
two-hand solve by default. Each hand is first solved alone; then 2 rounds solve each hand again
against the other hand's previous result, with a 2 mm hand-hand margin split between the two hands
(`--pair-rounds`, `--pair-margin-mm`). The extra rounds re-solve only the frames where the hands are
close and stop early once the hands are at least the margin apart on every frame. `--pair-rounds 0`
turns it off. It does not run with `--fix-penetration` or `--anchor-source keypoints`, and it is not
applied to `interaction_mesh` (or to other methods in the same run), which solve each hand on its
own.

```bash
GRAB_PARTS=<GRAB parts folder>; ARCTIC_PARTS=<ARCTIC parts folder>; OAK_PARTS=<OakInk2 parts folder>
M="--methods contact_surface interaction_mesh"
# GRAB 100 (the default manifest); one process, one thread: split --clips over processes to run in parallel
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts $GRAB_PARTS $M --out-dir outputs/dexterous/grab100
# GRAB two-hand
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts $GRAB_PARTS $M \
    --manifest src/emr/configs/datasets/grab_bimanual_s1.json --sides right left --out-dir outputs/dexterous/grab_bimanual
# ARCTIC (default: the s01 "use" list), both hands
uv run python scripts/retarget/dexterous.py --dataset arctic --hand-template auto --object-parts $ARCTIC_PARTS $M \
    --sides right left --out-dir outputs/dexterous/arctic
# OakInk2 (default: oakink2_sub48), the hands each primitive lists
uv run python scripts/retarget/dexterous.py --dataset oakink2 --hand-template auto --object-parts $OAK_PARTS $M --out-dir outputs/dexterous/oakink2
# the same with --robot unitree_dex5 for the Unitree Dex5-1
```

`--clips` selects clips (e.g. `s1/mug_pass_1`), `--max-frames 30` gives a quick look. Each run
writes `<out-dir>/<dataset>_runs<tag>/<clip>.json/.npz` per clip (`grab_runs`, `arctic_runs`,
`oakink2_runs`) (the trajectories `q_<method>`, their raw and initial versions, the anchors, timing
and the App. G metrics) and a summary
`<out-dir>/<dataset>_results<tag>.md/.json`; a clip is skipped when its stored settings match.
`scripts/visualize/dexterous.py` (one hand) and `scripts/visualize/dexterous_bimanual.py` (both
hands) render human against robot.

`--fast-prep` (opt-in) reuses the per-object preparation (the object's shell and distance grids, the
surface polish's warm-up) across the clips of one process. The results are identical; a clip whose
object was already prepared starts sooner, at the cost of a little more memory per process. It pays
off when a process solves many clips of the same objects, e.g. several worker processes that share
one clip list (`--queue <folder>`) with the clips grouped by object (`--order object`).

## Scoring

Every run already holds its App. G metrics per clip. To tabulate and compare runs on the same
clips (the anchors and initial poses of all runs are checked to be identical):

```bash
uv run python scripts/eval/compare_dexterous_runs.py \
    --run "surface=outputs/dexterous/grab100/grab_runs:contact_surface" \
    --run "keypoints=outputs/dexterous/grab100/grab_runs:interaction_mesh" \
    --subset dev22=src/emr/configs/datasets/grab_dev22.json --out outputs/dexterous/grab100/compare
```

The metrics beyond App. G (Contact@M/PN, contact F1, hand shape, wrist pose, self-penetration,
smoothness) are computed by a benchmark scorer that is not part of this repository. The HOI
evaluator (`src/emr/eval/hoi.py`) implements Contact@M/PN, F1@5 and the
hand-shape errors with the same definitions.

## Metrics

Notation: anchor-frames are (anchor, frame) pairs of the human; each anchor is assigned a robot
link (pad). "Clip median" is the per-clip value, then the median over clips. Hand shape is compared
in each hand's own palm frame (keypoints 0 / 5 / 9), with the palm length as unit.

- **Contact@2** (%; CARD App. G Eq. 15): anchor-frames where the assigned link is inside the object
  or within 2 mm of it and its nearest sample faces the palm side, pooled over anchor-frames.
- **Contact@2/P3** and **Contact@5/P2** (%; EMR): Contact@2 with the link sunk at most 3 mm into the
  object, and the same at 5 mm with at most 2 mm (pressing through the object does not count). The
  two main contact metrics.
- **Contact F1@5** (%; Morphometric Imitation): robot hand-part contact against the human's on the
  object's surface, 5 mm, per clip, averaged over clips with human contact.
- **Hand shape**: finger direction error (deg), normalised fingertip error (% palm length), pinch
  distance error (mm) (Teleopit), and motion preservation (cosine of fingertip displacements,
  adapted from GeoRT).
- **Wrist pose**: palm orientation error (deg) and MCP-centroid position error (mm).
- **Penetration**: maximum depth of the hand in the object (CARD Eq. 18, open shells filled; clip
  median) and the share of frames deeper than 2 mm (TopoRetarget); finger self-penetration > 2 mm
  (% of frames); on two-hand sets, hands overlap (% of frames whose two robot hands intersect).
- **Smoothness**: joint acceleration RMS and wrist angular acceleration RMS (rad/s², clip median).

The App. G metrics stored by every run (contact rate, correct region, correct pad, in-cone, gap
Eq. 17, penetration Eq. 18) are in `src/emr/eval/metrics.py` and
`eval/grab_bench.py`.

## Speed

Solve-only frames per second on one CPU thread (no start-up, compilation, loading, scene building,
training or writing). Every method, EMR included, is timed under the same condition (exceptions are
stated in [baselines.md](baselines.md#dexterous)): a 1/10 subset of each set's clips; each job runs
single-threaded (OpenMP, MKL and OpenBLAS limited to one thread) and pinned to one performance core,
with six jobs at a time on performance cores 2-7 of an otherwise idle Intel Core Ultra 7 265K. A
two-hand time step counts as one frame. The 1/10 clip lists are not in the repository.

## Results

EMR's two modes on the 12 sets, next to the baselines, are reported in the paper.

Two ARCTIC sequences (`s01_phone_use_01` / `_02`) were used to diagnose a solver setting of the
Keypoints + Object mesh mode (mild test leakage).
