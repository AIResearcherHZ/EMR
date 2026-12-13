# Parkour retargeting

> **Status (`v0.2.5` — single-stage parkour, 188–247 FPS solve & 53–63% faster cold compile):** Parkour retargeting in
> EMR (`unitree_g1` and `roboparty_rp1`) defaults to a modular single-stage direct global trajectory optimizer
> (`fast_opt.py` + `_direct_{statics,frame,init,kernels}.py`, `--direct` on by default; pass `--no-direct` for the
> 20–35x accelerated two-stage fallback). Remaining kinematic limitations are tracked in
> [Known issues & limitations](#known-issues--limitations).

![Initial parkour retargeting (v0.2.2) on Unitree G1 (left) and RoboParty RP1 (right): high box vault, cross-slope run, quarter-pipe and back flip](media/v022_parkour_init.gif)

`emr.tasks.parkour` retargets human parkour clips to humanoids on terrain. Each clip is a
human motion plus the obstacles it runs over: boxes, trapezoids, slopes, a balance beam and combined courses, plus
flips on flat ground. The robot runs the same course, scaled to its size, and must:

- keep every link out of the terrain (feet, shins, knees, hands, forearms, torso);
- put its feet, and its hands where the human vaults, on the terrain surfaces the human touches, without floating
  above them, sinking into them or sliding along them;
- follow the full 3D root orientation, including flips and the pitch of a vault.

It is a task of its own next to locomotion, dexterous, HOI and teleop, with its own solver, configs, CLIs and
metrics; it shares the robot models and the capsule self-collision model with them. The locomotion task's behaviour
and results do not change.

Robots: `unitree_g1` (Unitree G1, 29 DoF) and `roboparty_rp1` (RoboParty RP1, 28 DoF). The configs are
data-driven, so another humanoid needs a config file and no code (see [Adding a robot](#adding-a-robot)).

## Data

The clips come from the Hugging Face dataset
[`YaojieShen/hhtools_parkour_mocap`](https://huggingface.co/datasets/YaojieShen/hhtools_parkour_mocap)
(Apache-2.0): 143 clips at 120 Hz in the PARC MS format of human-humanoid-tools.

| Task code | Clips | Course |
|---|---:|---|
| PKO001 / PKO002 / PKO003 | 12 / 12 / 17 | box vault, low / middle / high |
| PKO004 / PKO005 / PKO006 / PKO007 | 6 / 3 / 4 / 12 | trapezoid vault, lowest / low / middle / high |
| PKO008 / PKO009 | 10 / 20 | trapezoid ramp, ramp / high ramp |
| PKO010 | 6 | slope parkour |
| PKO011 | 1 | flip on a slope |
| PKO012 | 4 | high trapezoid vault |
| PKO013 | 9 | balance beam |
| PKO014 | 12 | high wide box |
| PKO015 | 10 | combined run |
| `flat` | 5 | flat ground: back, front and side flips, a round-off back flip, a twisting kick |

Download (standard library only, files checked against their SHA-256, resumable):

```bash
uv run python scripts/data/parkour/download_parkour_mocap.py                         # all 143 clips (~250 MB)
uv run python scripts/data/parkour/download_parkour_mocap.py --tasks PKO001 PKO013 --limit 2   # a subset
uv run python scripts/data/parkour/download_parkour_mocap.py --link-from <existing copy>       # link a copy
```

The clips go to `data/raw_datasets/parkour/hhtools_parkour_mocap/<clip>/<clip>.pkl` (data root `$EMR_DATA_DIR`).
Set `$EMR_PARKOUR_DIR` to read them from somewhere else. The `.pkl` files are pickles, so they are read with a
restricted unpickler that only accepts containers, numbers, strings and numeric NumPy arrays and rejects anything
else (`datasets/parc_ms.py`).

The loader (`load_parkour_clip`, `datasets/parc_ms.py`) does the following:

- It runs PARC humanoid forward kinematics (`human/parc.py`): 15 bodies, z up, the rest pose facing +x with the
  left side at +y, quaternions in xyzw order.
- It drops the leading bind frames, where the root is parked at the origin before the take starts elsewhere.
- It reads the terrain as a heightfield (`geometry/terrain.py`). Clips without terrain get a flat floor.
- It takes a clip id or a unique part of one, e.g. `PKO013_过独木桥_01_`.

Three properties of the data matter here:

1. **The limb frames are twisted about the bones**, and head, hand and foot rotations are not animated. The solver
   therefore reads joint positions only: the trunk frames come from the positions of the hips, shoulders and spine,
   the limbs are tracked by bone directions and an interaction mesh, and the feet and hands get their orientation
   from the terrain patch they stand on.
2. **`body_contacts` are all zero.** Contacts are detected from the geometry instead.
3. **The flips have no terrain.** They get a flat floor at z = 0.
4. **The human is not exactly on the terrain.** Wrists are 3-10 cm inside box tops and feet up to 14 cm inside
   slopes. The contacts are therefore cleaned onto the terrain patches before the robot sees them, and the misfit
   of every clip is stored with its result (`meta["human_terrain_misfit"]`).

## Usage

```bash
# retarget (and evaluate) clips; results to outputs/parkour/<robot>/<clip>.npz plus summary.json
uv run python scripts/retarget/parkour.py --robot unitree_g1 --clips PKO007_梯形越障_高_01_ --eval
uv run python scripts/retarget/parkour.py --robot roboparty_rp1 --tasks PKO001 PKO013 --processes 4 --eval
uv run python scripts/retarget/parkour.py --robot unitree_g1 --all --processes 5 --eval --out-dir parkour/all/unitree_g1
uv run python scripts/retarget/parkour.py --robot unitree_g1 --clips PKO015_组合跑_01_ --terrain-scale 1.0

# metrics of one or more runs (metrics.json, metrics.md)
uv run python scripts/eval/parkour.py --run g1=parkour/v2/unitree_g1 --run rp1=parkour/v2/roboparty_rp1 --out parkour/eval_v2

# video and stills, with the scaled human skeleton and the contact anchors drawn
uv run python scripts/visualize/parkour.py --result parkour/v2/unitree_g1/<clip>.npz --out parkour/vis/<clip>.mp4 --human --stills 6
```

Output paths are relative to the outputs root (`outputs/`). `--terrain-scale` overrides the config's terrain
scale (`leg`, `chain` or a number; see [Method](#method)), `--no-direct` selects the two-stage solver instead of the
default single-stage direct global optimizer, `--no-refine` skips Stage 3 altogether,
`--max-frames` and `--start` cut a window in input frames at 120 Hz, and `--processes N` runs N single-threaded
worker processes. `summary.json` holds every clip's frames, solve and compile seconds, solve FPS, convergence,
anchor statistics and metrics, plus the pooled metrics. It stores no absolute paths.

From Python:

```python
from emr.datasets.parc_ms import load_parkour_clip
from emr.tasks.parkour import ParkourRetargeter

clip = load_parkour_clip("PKO001_长方形越障_低_01_")
engine = ParkourRetargeter("unitree_g1")          # parc -> unitree_g1
result = engine.retarget(clip)                    # or: prepare(clip) -> solve(prepared) -> result(...)
result.save("outputs/parkour/unitree_g1/PKO001_low_01.npz")
```

A `ParkourResult` holds the root position, the root quaternion in wxyz order and the joint angles at 30 fps, the
robot-frame terrain (`result.terrain`, a `Heightfield`) and the contact labels per effector (`result.contacts`).
Its `meta` stores what the solver decided and how it went:

| Key | Content |
|---|---|
| `anchors` | one entry per contact: `effector`, `start`, `stop`, `patch_id`, `point`, `normal`, `heading`, `mode`, how far it was moved and turned to fit, and the flags `fits` / `relaxed` with `reach_gap_mm` |
| `anchor_stats` | the largest root shift and the lists of relaxed and not fitting anchors |
| `convergence` | mean and most SQP iterations, the largest hard-row violation left (mm) and the frames above 1 mm (`infeasible_frames`) |
| `refine` | acceleration before and after the smoothing, penetration between frames before and after, the frames the guard put back |
| `human_terrain_misfit` | how far the human's own contacts are from the terrain in this clip |
| `terrain_scale`, `terrain_scale_mode`, `clip_params` | the scale of the terrain, the config's setting, the leg-length ratio |
| `human_meta`, `config`, `solver` | the clip id and frame window (`clip_from_meta` reloads it), the config path (relative), `parkour_sqp` |

## Method

Four stages, all under `tasks/parkour/`. Only joint positions of the data are read.

**Stage 0, the scene** (`scene.py`, numpy). The clip is resampled to 30 fps and the terrain is cut into planar
patches (`geometry/terrain.py`: supports, slopes, beams, walls, each with its outline).

- *Curved ramps* (V5). A heightfield cell tilted 50 deg or more is normally a wall cell (a heightfield makes every
  vertical face a one-cell ramp). On a curved ramp, a cell whose two triangles agree, tilt at most 72.5 deg
  (`WALL_NZ`: normal `n_z >= 0.30`) and agree within 8 deg with the cells above and below it on the fall line is
  a support cell. The curved surface is therefore cut into planar *slope bands* up to the wall limit, and only the
  part steeper than 72.5 deg is a wall. A step's riser is a single tilted cell between level ones and stays a wall.
  V4 classed the upper part of such ramps (60-72 deg) as walls.

- *Scale.* The motion is scaled by the robot/human leg-length ratio (about 0.75 for G1). `terrain_scale` sets
  the terrain's scale: `leg` scales it with the motion (the default: the course keeps its proportions to the
  body), `chain` uses the mean of the leg and arm ratios, and a number sets it directly (1.0 keeps the true size).
- *Contacts.* An effector is in contact while its contact point is close to the terrain and slow, with hysteresis;
  a foot in free fall (three frames in a row) bears none. Each contact episode votes for one patch and gets a
  point on it (the median of its projections), the patch normal and a heading in the patch plane (the knee hinge
  axis crossed with the normal for a foot, away from the elbow for a hand). This is the *semantic contact*: which
  patch, where on it, facing how. The data's own foot and hand rotations are never read.
- *Where a sole bears* (`foot_soles`). A standing foot (its surface tilted less than 50 deg, its sole within
  reach) bears on the surface on the vertical line through the ankle, where the stance height is measured. A foot
  that does not stand presses on the nearest surface along that surface's normal: a rim it overhangs, a wall, or
  the steep part of a curved ramp. A foot is on the patch under most of its soles, unless that patch is a wall;
  otherwise the soles and the shin's load direction vote.
- *Wall and dangling rejection* (V5). A foot contact on a wall, or on a slope band whose surface under the soles is
  steeper than the wall limit, is kept only if three things hold: the shin pushes into the face (cosine at least
  `wall_push`, 0.45, along its outward normal), the sole travels at most `foot_slide` (15 cm), and the foot does
  not hang below a body sitting on the top (pelvis within a thigh's length of the surface under it, sole below
  that surface). A leg that dangles beside a wall, or is dragged up it, gets no anchor.

**Stage 1, anchors and root path** (`anchors.py`, numpy).

- Every episode becomes a robot anchor on the same patch. A foot's anchor is moved, and if needed turned, as
  little as possible so that the robot's whole sole lies inside the patch (a foot on the beam ends along it), so
  that the ankle's roll range covers the lean of the leg across the foot, and so that two feet standing at the
  same time keep their clearance. Where the patch is too narrow for two soles side by side (the beam), the feet
  are moved apart across it with their outer edges over its sides, as long as the middle of each sole stays on
  the patch, so each foot stays where the human's is along the beam; only when not even that fits does one go
  in front of the other. A hand's anchor is the centre of its bearing face on the patch, kept half a face from
  the rim. A hand with a palm (G1) bears on it; a hand without one (RP1: `surface: "stub"`) bears on its far
  end where the human's forearm stands within 45 deg of the surface normal, and else on its side towards the
  body's mid-plane.
- *Slope footholds* (V5). On a slope a footprint also bears when its centre is on the band and the terrain under
  each corner stays within `PLANAR_OFFSET` (15 mm) of the tangent plane at the centre. A sole is longer than a
  band of a curved ramp is wide up the fall line, so it may span two bands; it may not reach over a crest or a
  step. The anchor's plane is the least-squares plane of the true surface under the sole, and the anchor point
  lies on it. The patch normal is kept instead when the fit turns more than 20 deg from it, or more than 3 deg
  while the surface is more than 4 mm off the fit (the sole reaches over an edge). A foot on a slope is turned at
  most `max_turn_slope` (25 deg) from the human's heading: the leg leans with the slope and the rest of the lean
  stays with it. Elsewhere the limit is `max_turn` (90 deg). V4 turned slope feet up to 65 deg towards the fall
  line so that the ankle's pitch took the lean, which twisted the ankle (PKO010, PKO008).
- The reference root path is shifted smoothly over the whole clip (one banded solve per pass) so that each hip is
  within reach of its foot's anchor and each shoulder of its hand's, and the pelvis clears the terrain. Anchors
  still more than 10 cm out of reach are flagged `relaxed` and their rows weakened.
- A foot bears on its sole only from above. In the frames where the hip is at or below its foot's plane (a foot
  hooked on a wall top while the body climbs up to it or hangs down from it), that foot's rows are weakened to
  2 % and its facing and heading rows dropped, so the body follows the root path.
- Contacts are eased where the root path leaves them (`taper_contacts`): a contact's weight falls as its anchor
  gets farther than the limb's length from the hip or shoulder (down to 2 % at 8 % beyond it, smoothed over five
  frames), and every contact is released over its last two frames instead of in one.

- *Ankle/shin clearance, ankle-roll-feasible slopes, and $C^2$ contact envelopes* (V6). Foothold search checks the
  ankle housing (`ankle_clear` 3.5 cm) and lower shin (`shin_clear` 4.5 cm) against the terrain SDF so footholds
  stay clear of risers and creases. On steep cross-slopes exceeding the robot's ankle-roll limit plus leg-lean
  budget (`roll_leg_slack` 7°), the planner keeps a natural foot heading relative to the runner's pelvis
  (`twist_max_slope` 20°) and tilts the target `sole_normal` / per-corner `corner_height` so the bearing edge sits
  flush instead of twisting hip yaw 50–85°. Contact weights rise and fall along $C^2$ quintic envelopes (10-frame
  foot / 12-frame hand approach, 5-frame post-contact release) with an orientation gate for flips, removing
  mid-air magnetic snapping. Hand anchors fit the full palm/stub footprint onto the patch.

**Single-stage direct global trajectory optimization** (`fast_opt.py`, `_direct_{statics,frame,init,kernels}.py`; default
since `v0.2.4`, `TrajOptSpec.direct = True`). Replaces sequential per-frame SQP + chunked Stage 3 with a single fused
whole-window JAX ALM-BGN solver whose per-frame 64-frame chunk kernels compile once per process behind an LRU
`CompiledCache` (`direct_max_compiled = 6`):

- *Fast warm-start + hybrid terrain SDF*: a compact 2-step serial warm-start paired with O(1) planar-cell analytical
  SDF and `jax.lax.cond`-gated exact triangle queries near obstacle edges (`pack_fast_terrain`, `hybrid_terrain_sdf`).
- *Global temporal smoothness, zero-slip & hard constraints*: fused analytical-Jacobian Gauss-Newton and exact 3-frame
  block Cholesky over 3 penalty continuation stages (`rho = 2e4 → 3.5e5 → 1.8e6`), jointly enforcing 2nd-order
  acceleration + 3rd-order jerk smoothness, stance zero-slip coupling, free-radius foothold co-optimization, swept
  terrain clearance, mutual terrain-edge-in-hull clearance, capsule self-collision, and joint/velocity limits.
- *Targeted local vault-spike repair & local swept polish*: detects rare local joint-acceleration spikes
  (`max|ddq| > 95 rad/s²`) after continuation and lazily re-solves only the local vault span with monotone
  `lag_release` recovery (retrying with the root path kept if the root guard rejects the first pass;
  `max|ddq| <= 63.4 rad/s²` across all 30 benchmark clips), followed by up to 3 local 128-frame swept-clearance polish
  rounds (`direct_polish_span`, `direct_polish_rounds`).

**Two-stage fallback** (`--no-direct` / `direct=False`: `solver.py`, `costs.py`, `traj_opt.py`, `_sparse_hard.py`).
Runs causal SQP Stage 2 (`warm_iters = 16`) followed by sparse Stage 3 ALM-BGN (`37–39 FPS` single-core with exact
metric parity to `v0.2.2`). The earlier multi-pass smooth-and-project `refine.py` remains available with
`traj_opt.enabled = false`, and `--no-refine` / `refine=False` disables Stage 3 altogether.

## Configs

`src/emr/configs/parkour/parc_to_<robot>.json` (registered in `params.TASKS["parkour"]`). A
config stands on its own: it has no locomotion base.

| Field | Meaning |
|---|---|
| `robot`, `links.pelvis`, `links.torso` | the robot and its pelvis and torso links |
| `effectors[]` | `name`, `kind` (`foot` / `hand`), `human` body, `robot` link; the four of them in the order left foot, right foot, left hand, right hand. A hand's `surface`: `palm` (default: the flat palm facet of the hand link) or `stub` (no palm, as on RP1: the side that faces the body's mid-plane and the far end of the link) |
| `fps`, `terrain_scale` | solve rate (30) and the terrain scale (`leg`, `chain` or a number) |
| `posture_joints` | joints held near rest while their effector is in the air (ankles, wrists) |
| `joint_limits.overrides`, `self_collision` | limit overrides; the capsule file, margin and extra pairs |
| `scene`, `anchors`, `solver`, `weights`, `refine`, `traj_opt` | overrides of the stage settings; the defaults and their meaning are in `tasks/parkour/config.py` (`SceneSpec`, `AnchorSpec`, `SolverSpec`, `WeightSpec`, `RefineSpec`, `TrajOptSpec`) |

Unknown keys raise an error. Keys ending in `_note` are comments.

### Adding a robot

1. The robot needs its model, a capsule self-collision file (`configs/robots/collision/<robot>_capsules.yml`) and
   visual meshes (the envelopes, hulls, soles and palms are measured from them).
2. Copy `parc_to_unitree_g1.json`, set `robot`, the two `links`, the effectors' `robot` links (ankle and wrist
   links), `posture_joints` and `self_collision`, and add the robot to `_PARKOUR_HUMANOIDS` in `params.py`.
3. Run a few clips with `--eval` and look at them with `--human`. If the hand link has no flat palm, set
   the hands' `surface` to `stub`.

## Metrics

`src/emr/eval/parkour.py` (`honest_metrics`, `tracking_metrics`, `robot_checks`). The robot is
posed with MuJoCo and measured on its dense visual meshes, not on the solver's point sets.

| Metric | Definition |
|---|---|
| `pen_mesh_max_mm` | deepest visual-mesh point inside the terrain |
| `pen_mutual_max_mm` | the larger of that and the deepest terrain edge point inside a link's hull |
| `pen_swept_max_mm` | the same at poses between the frames |
| `pen_frames_pct_10mm` | share of frames deeper than 10 mm |
| `semantic_<foot/hand>_contact_acc_pct` | frames of a contact where the robot effector touches (2 cm) the same patch as the human, within 5 cm of its anchor, with its sole or palm within 10° of the patch (a `stub` hand: either of its two bearing faces) |
| `wrong_face_<foot/hand>_pct` | those frames: share where the effector bears on another face |
| `sole_tilt_*`, `sole_coverage_*` | tilt of the sole against the patch, and the share of the sole within 5 mm of it, on flat ground and on slopes |
| `stance_drift_p95_mm`, `stance_yaw_drift_p95_deg` | how far a standing foot moves and turns during its stance |
| `root_pos_err_p95_mm`, `root_pos_err_max_mm` | distance of the robot's pelvis from the human pelvis scaled by the terrain scale (it includes the planner's root shift, at most 15 cm) |
| `stuck_frames_pct` | share of frames with that distance above 250 mm: the robot is held up behind an obstacle |
| `root_step_max_mm`, `root_step_over_200mm_frames` | the largest move of the robot's pelvis in one frame; the frames in which it moves more than 200 mm |
| `root_step_ratio_max` | the largest ratio of the robot's pelvis step to the scaled human's (floored at 20 mm): a catch-up jump |
| `root_offset_step_max_mm` | the largest change of the robot-minus-human pelvis offset in one frame |
| `frozen_frames` | frames in which the robot does not move (pelvis under 0.5 mm, joints under 0.01 deg) while the scaled human's pelvis moves more than 10 mm |
| `root_rot_err_p95_deg`, `body_mpjpe_mm` | pelvis orientation error; mean distance over the 21 body keypoints |
| `self_frames_pct`, `limit_frames_pct` | frames with a capsule pair overlapping; frames past a joint limit |
| `foot_pelvis_yaw_slope_p90_deg`, `_max_deg` | turn of the foot's long axis about the patch normal from the pelvis heading, settled stance on slopes (`_flat_` on level ground, for reference): a foot twisted across the body |
| `accel_rms_rads2` | RMS joint acceleration over all joints and inner frames (rad/s²) |
| `ddq_p95_dps2`, `ddq_max_dps2` | 95th percentile and maximum, over the frames, of the frame's largest joint acceleration (deg/s²) |
| `vel_flip_frames_pct` | share of frames in which some joint reverses with more than 0.3 rad/s (`FLIP_SPEED`) on both sides: a buzzing joint |
| `root_accel_p95_ms2` | 95th percentile of the root's translational acceleration; `jitter_worst` gives the frame and joint of the largest acceleration |
| `foot_anchors`, `slope_foot_anchors` | the result's own foot anchors, and those on a slope patch |
| `slope_foot_turn_max_deg`, `slope_foot_turn_over_45deg_anchors` | the largest heading turn the planner gave a slope foot anchor, and the number turned more than 45 deg (a twisted ankle) |
| `wall_foot_anchors` | foot anchors on a patch whose normal has `n_z < 0.30` (`WALL_FOOT_NZ`): a face no sole bears on; `foothold_worst` names them and the most turned slope anchor |
| `td_<foot/hand>_accel_p95_ms2`, `_jerk_p95_ms3`, `_vs_human_p50`, `_peak_lead_p50` | touch-down snapping diagnostics (`snapping_metrics`): linear acceleration/jerk in the touch-down window, robot-to-human acceleration ratio, and frames before contact at which acceleration peaks |

`scripts/eval/parkour.py` writes them per clip and pooled over the clips: contact metrics weighted by contact
frames, sole and foot-turn metrics by stance frames, the RMS acceleration as the RMS of all frames together,
counts summed, maxima as maxima, and the rest weighted by frames. Stored anchors whose `patch_id` was produced
by an older terrain segmentation are automatically re-located by 3D position and normal in `seg`, and slope turns
are compared by `|turned_deg|`.

## Results (`v0.2.5` — single-stage direct default)

Pooled over the **10 showcase clips** (3,702 frames at 30 fps per robot: `PKO001`, `PKO003`, `PKO007`, `PKO008_05`,
`PKO010_04`, `PKO013`, `PKO014`, `PKO015_01`, `后空翻_01`, `侧空翻_01`) and **5 unseen held-out clips**
(`PKO008_01`, `PKO009_13`, `PKO010_02`, `PKO012_01`, `PKO015_04`), solved single-core (`OPENBLAS_NUM_THREADS=1`,
1 process, cold compile `EMR_JAX_CACHE=0`) and evaluated with the dense MuJoCo visual-mesh evaluator:

| Metric | Unitree G1 (10 showcase) | RoboParty RP1 (10 showcase) | Unitree G1 (5 held-out) | RoboParty RP1 (5 held-out) |
|---|---:|---:|---:|---:|
| cold compile / wall time (s, vs `v0.2.4`) | **88.1 / 114.9** (-62.5%) | **91.9 / 120.2** (-62.4%) | **94.4 / 116.4** (-53.2%) | **92.2 / 111.8** (-53.5%) |
| single-core solve speed (FPS) | **247.2** | **220.4** | **188.0** | **229.9** |
| velocity reversal frames (%) | 2.74 | 2.77 | 4.30 | 3.62 |
| max joint accel across all clips (rad/s²) | 56.1 | 53.1 | 63.4 | 58.3 |
| slope foot-vs-pelvis yaw p90 (deg) | 20.3 | 25.0 | 20.6 | 25.6 |
| wall foot anchors / slope turn max (deg) | 0 / 25 | 0 / 25 | 0 / 20 | 0 / 20 |
| mesh / mutual / swept pen max (mm) | 1.34 / 1.34 / 1.67 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.80 | 1.78 / 1.78 / 2.16 |
| foot / hand semantic contact (%) | 99.0 / 91.4 | 99.0 / 97.3 | 98.4 / 84.1 | 98.2 / 84.6 |
| root pos error p95 (mm) / body MPJPE (mm) | 112.1 / 68.0 | 110.3 / 76.3 | 120.6 / 71.7 | 117.9 / 80.1 |
| stuck / self-collision / joint limits / frozen | 0.00% / 0 / 0 / 0 | 0.38% / 0 / 0 / 0 | 0.00% / 0 / 0 / 0 | 0.41% / 0 / 0 / 0 |

## Tests

```bash
uv run pytest tests/test_parkour_data.py tests/test_parkour_terrain.py tests/test_parkour_im.py \
    tests/test_parkour_eval.py tests/test_parkour_solver.py
# the regression set run before a parkour change lands (parkour, package, locomotion)
uv run pytest tests/test_parkour*.py tests/test_package.py tests/test_locomotion*.py -q
```

- **Data**: PARC FK against the body offsets, the restricted unpickler, bind frames, slicing and reloading from
  meta, and on real clips the terrain and the limb twist.
- **Terrain**: the signed distance against a brute-force distance to the mesh, its gradient, NumPy against JAX,
  packing, the ranking key, scaling, the patch segmentation and the patch vote.
- **Interaction mesh** and **evaluation**: the mesh's rows, the honest metrics on synthetic cases, and the body
  tracking metrics on a robot that follows the human and on one held back for a tenth of the clip, and the
  continuity metrics on one that stands still for four frames and then covers the gap in one. The smoothness
  metrics on a smooth swing (against its analytic acceleration), a sawtooth and a one-frame spike. The foothold
  metrics on turned slope anchors and feet on walls, and their pooling. The known signed-turn issue is a strict
  `xfail`. On the stored V4 results, when on disk: the 65 deg slope turn on PKO010 and the two upright soles on
  PKO015, one on a wall and one on a ramp band.
- **Solver** (`test_parkour_solver.py`):
  - configs and their validation, including the terrain scale;
  - the scene on a synthetic box: scale, labels, episodes cleaned onto the box top;
  - anchors: a footprint moved into its patch and turned along a beam, two feet side by side on a narrow beam
    (over its sides, in line only when it is narrower still), a foot on a steep sideways slope turned towards
    the leg's lean by exactly `max_turn_slope` (and by 75 deg once the cap is lifted, the V4 behaviour), the
    approach ramp, the root shift for reach and the relaxed flag, a foot the body hangs from, and the two
    bearing faces of RP1's stub hand (the same two in the solver and in the evaluation);
  - curved ramps: feet pressed on the 60 deg and 40 deg parts of a quarter pipe are anchored on its slope bands,
    with every sole corner within 15 mm of the true surface. The 40 deg sole lies on the surface's own plane,
    not the band's. The foothold metrics count two slope feet and no wall foot. The whole combined run (data):
    no foot anchor on a wall, and the foot V4 put on a wall is on the 64 deg band;
  - rotation helpers, the acceleration operator and the banded smoothing;
  - Stage 2's acceleration rows: the objective's change for a step change of 1 cm or 0.01 rad, joint by joint
    class (knee and shoulder, ankle and wrist, hip and waist yaw, root), and no rows in the first two frames;
  - Stage 3: the raised-cosine ramp and the blend. Three rounds on a stage-2 trajectory with a 0.03 rad
    sawtooth on the arms cut the acceleration to under 30 % and the reversal frames to under a quarter. The
    planted soles move less than 2 mm in a round's smoothing. No frame's dense-mesh or swept penetration exceeds
    Stage 2's plus `guard_tol`. The guard on its own takes a flagged frame back along the cosine and leaves the
    rest refined; it takes back frames sunk 3 cm into the box until none is deeper than Stage 2, with no seam
    and no frame out of pace;
  - G1 and RP1 standing on a box with the human soles inside it, end to end: every frame's hard rows met, the
    quality bar of the honest metrics and of the body tracking (no stuck frame), the planned foot anchors (none
    on a wall, slope turns within `max_turn_slope`), the refine never adding penetration, and a result round trip
    with its anchors, convergence and flags and without absolute paths;
  - the terrain scale override;
  - the root's pace on a step of half a metre and a radian, and the merit's slack on a solved pose lowered by
    0.2 mm and by 2 mm;
  - the passage of the slope course that used to freeze and jump (G1, frames 120-180): no frozen frame, root
    step at most 160 mm and 2.5 times the human's, no foot on a wall and no slope foot turned more than 25 deg;
  - a real G1 vault with hand contacts against the quality bar.

Tests that need robot assets or the dataset are skipped when those are missing.

## Known issues & limitations (`v0.2.5`)

The following known limitations remain tracked:

- **Flip take-off lag**: global acceleration/jerk smoothing delays back-flip take-off slightly (smooth and
  penetration-free).
- **Steep cross-slope edge loading**: on 36° cross-slopes exceeding G1/RP1's ±15° ankle-roll limit, keeping natural
  forward foot heading leaves the sole edge-loaded at ~28–35° tilt (zero penetration).
- **Kinematic only & heightfield terrain**: no dynamics/balance checking, no overhangs, and hanging from an edge
  cannot be reproduced.
- **Robot coverage**: `unitree_g1` and `roboparty_rp1` only in `v0.2.5`; other humanoids will be added later.
