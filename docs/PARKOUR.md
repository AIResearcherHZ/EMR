# Parkour Retargeting

> **Default since `v0.2.4` / `v0.2.5`**: single-stage direct global trajectory optimizer (`--direct`, **188–247 FPS** single-core, `88–94 s` cold compile) for `unitree_g1` (29 DoF) and `roboparty_rp1` (28 DoF). Pass `--no-direct` for the two-stage fallback (`37–39 FPS`).

![Parkour retargeting on Unitree G1 (left) and RoboParty RP1 (right): high box vault, cross-slope run, quarter-pipe and back flip](media/parkour_init.gif)

---

## Quickstart

```bash
# 1. Download PARC parkour clips (Hugging Face YaojieShen/hhtools_parkour_mocap, Apache-2.0, 143 clips ~250 MB)
uv run python scripts/data/parkour/download_parkour_mocap.py --tasks PKO001 PKO013 --limit 2   # or omit flags for all 143

# 2. Retarget + evaluate (results -> outputs/parkour/<robot>/<clip>.npz + summary.json)
uv run python scripts/retarget/parkour.py --robot unitree_g1 --clips PKO007_梯形越障_高_01_ --eval
uv run python scripts/retarget/parkour.py --robot roboparty_rp1 --tasks PKO001 PKO013 --processes 4 --eval

# 3. Compare runs & render video
uv run python scripts/eval/parkour.py --run g1=parkour/run/unitree_g1 --run rp1=parkour/run/roboparty_rp1 --out parkour/eval
uv run python scripts/visualize/parkour.py --result parkour/run/unitree_g1/<clip>.npz --out parkour/vis/<clip>.mp4 --human --stills 6
```

```python
from emr.datasets.parc_ms import load_parkour_clip
from emr.tasks.parkour import ParkourRetargeter

clip = load_parkour_clip("PKO001_长方形越障_低_01_")
result = ParkourRetargeter("unitree_g1").retarget(clip)   # root + joints @ 30 fps, terrain, contacts, meta
result.save("outputs/parkour/unitree_g1/PKO001_low_01.npz")
```

Useful flags: `--terrain-scale <leg|chain|float>` (default `leg`), `--no-direct` (two-stage fallback), `--no-refine`, `--processes N`, `--start` / `--max-frames` (at 120 Hz), `--overwrite` (force re-solving; existing valid clips are skipped automatically on resume). Data root overrides via `$EMR_PARKOUR_DIR`.

---

## Export to SuperVisualMimic

```bash
# results (parkour on terrain or locomotion on flat ground) -> <out>/train, <out>/test, <out>/manifest.json
uv run python scripts/tools/export_supervisualmimic.py --input parkour/roboparty_rp1 --out-dir svm/rp1 --prefix rp1
# several runs, preferred first; held-out clips; drop clips whose boxes miss the path's terrain by > 10 cm
uv run python scripts/tools/export_supervisualmimic.py --input parkour/rp1_final parkour/all/roboparty_rp1 \
    --out-dir svm/rp1_parkour --prefix rp1 --test-clips PKO008_梯形越障_斜坡_01 --max-height-err 0.10 \
    --trim-idle-s 0.5   # cut the standing ends, keeping 0.5 s around the motion
```

Each clip is one [SuperVisualMimic](https://github.com/SuperVisualMimic/SuperVisualMimic) `<prefix>__<name>.npz` (ASCII names; `--no-ascii-names` keeps the originals):

- **Root and joints at 50 Hz** (`--fps`). The root is resampled with cubic splines and slerp, and velocities are finite differences (angular velocity in the world frame).
- **Joint order of the robot's MJCF**, which `mjlab`'s `MotionLoader` asserts. For `roboparty_rp1` this differs from the URDF order of EMR results.
- **Floor at `z = 0`.**
- **Terrain as at most 16 ground-resting yawed boxes** (`--max-boxes`). Flat tops are fitted exactly; ramps get stepped tiers.
- **10 terrain variants** (`--num-variants`). Variant 0 is the fit. The others widen each obstacle across the reference's path by up to 0.3 m (`--max-widen`), never shrinking the support under the reference and never moving into its links.
- **PHP's 15-way direction command per frame**: stand, walk or run (forward, 45 or 90 deg/s to either side), or backward. It is read off the root's smoothed speed and yaw rate.

`manifest.json` lists every clip's original name, source folder, frames, box count and fit errors (`height_rmse_m`, `height_max_err_m`, `path_height_err_m`, `body_sink_m`). The terrains of cross-slope runs (`PKO010`) and combined courses (`PKO015`) do not fit in 16 boxes within a few centimetres; screen them with `--max-height-err`. Python: `emr.tasks.parkour.export_supervisualmimic_clip` / `export_supervisualmimic_dir` / `heightfield_to_boxes`.

---

## Dataset & Pipeline Overview

- **143 PARC clips** (120 Hz -> solved at 30 Hz): box vaults (`PKO001–003`, `PKO014`), trapezoid vaults & ramps (`PKO004–009`, `PKO012`), slopes & slope flips (`PKO010–011`), balance beam (`PKO013`), combined courses (`PKO015`), and flat-ground flips (`flat`).
- **Position-only input**: PARC limb rotations are twisted and `body_contacts` are zero, so EMR detects contacts from geometry, cleans human terrain misfit onto planar terrain patches, and reads joint positions only.
- **How the solver works (`src/emr/tasks/parkour/`)**:
  1. **Scene & anchors (`scene.py`, `anchors.py`)**: segments the heightfield into support patches, slope bands (<= 72.5°), beams, and walls; places sole/palm/stub anchors with ankle-roll and shin clearance; solves a smooth reachable root path with $C^2$ contact envelopes.
  2. **Single-stage direct global optimizer (`fast_opt.py`, `_direct_*.py`, default)**: 2-step warm-start + fused whole-window JAX ALM-BGN (64-frame reusable chunk kernels behind an LRU `CompiledCache`) over 3 continuation stages with hybrid O(1)-planar/exact-edge terrain SDF, zero-slip stance coupling, local vault-spike repair (`max|ddq| <= 63.4 rad/s²`), and local swept-clearance polish.

---

## Benchmarks (`v0.2.5`, single-core, dense MuJoCo visual-mesh eval)

Pooled over **10 showcase clips** (3,702 frames/robot) and **5 unseen held-out clips** (`EMR_JAX_CACHE=0`, 1 CPU thread):

| Metric | G1 (10 showcase) | RP1 (10 showcase) | G1 (5 held-out) | RP1 (5 held-out) |
|---|---:|---:|---:|---:|
| Cold compile / wall (s) | **88.1 / 114.9** | **91.9 / 120.2** | **94.4 / 116.4** | **92.2 / 111.8** |
| Solve speed (FPS, 1 core) | **247.2** | **220.4** | **188.0** | **229.9** |
| Mesh / mutual / swept pen max (mm) | 1.34 / 1.34 / 1.67 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 1.80 | 1.78 / 1.78 / 2.16 |
| Foot / hand semantic contact (%) | 99.0 / 91.4 | 99.0 / 97.3 | 98.4 / 84.1 | 98.2 / 84.6 |
| Root p95 (mm) / body MPJPE (mm) | 112.1 / 68.0 | 110.3 / 76.3 | 120.6 / 71.7 | 117.9 / 80.1 |
| Max joint accel (rad/s²) / vel-flip (%) | 56.1 / 2.74 | 53.1 / 2.77 | 63.4 / 4.30 | 58.3 / 3.62 |
| Stuck / self-collision / limits / frozen | 0.00% / 0 / 0 / 0 | 0.38% / 0 / 0 / 0 | 0.00% / 0 / 0 / 0 | 0.41% / 0 / 0 / 0 |

---

## Adding a robot

1. Ensure the robot has a URDF with visual meshes and a fitted capsule file (`src/emr/configs/robots/collision/<robot>_capsules.yml`).
2. Copy `src/emr/configs/parkour/parc_to_unitree_g1.json` -> `parc_to_<robot>.json`, update `robot`, `links`, `effectors` (set hand `surface: "stub"` if no flat palm), `posture_joints`, and `self_collision`, then register in `_PARKOUR_HUMANOIDS` (`src/emr/params.py`).
3. Verify with `--eval` and `scripts/visualize/parkour.py --human`.

## Known issues & limitations

- **Flip take-off lag**: global acceleration/jerk smoothing slightly delays back-flip take-off (remains smooth and penetration-free).
- **Steep cross-slopes (> ±15° ankle roll)**: keeping natural forward foot heading leaves the sole edge-loaded (~28–35° tilt, zero penetration).
- **Kinematic & heightfield only**: no dynamics/balance checking, overhangs, or ledge-hanging.
- **Robot coverage**: `unitree_g1` and `roboparty_rp1` only; run regression tests via `uv run pytest tests/test_parkour*.py -q`.

<details>
<summary>Metric & config reference (`src/emr/eval/parkour.py`, `src/emr/tasks/parkour/config.py`)</summary>

- **Penetration**: `pen_mesh_max_mm` (mesh in terrain), `pen_mutual_max_mm` (includes terrain edge in link hull), `pen_swept_max_mm` (sub-frame swept), `pen_frames_pct_10mm`.
- **Contacts & footholds**: `semantic_{foot,hand}_contact_acc_pct`, `wrong_face_*`, `sole_tilt_*`, `sole_coverage_*`, `stance_drift_p95_mm`, `wall_foot_anchors`, `slope_foot_turn_max_deg`, `foot_pelvis_yaw_slope_p90_deg`.
- **Tracking & smoothness**: `root_pos_err_p95_mm`, `body_mpjpe_mm`, `stuck_frames_pct` (> 250 mm), `frozen_frames`, `accel_rms_rads2`, `ddq_max_dps2`, `vel_flip_frames_pct`, `td_*` touch-down snapping diagnostics.
- **Configs**: all stage dataclasses (`SceneSpec`, `AnchorSpec`, `SolverSpec`, `WeightSpec`, `RefineSpec`, `TrajOptSpec`) are documented in `src/emr/tasks/parkour/config.py`.

</details>
