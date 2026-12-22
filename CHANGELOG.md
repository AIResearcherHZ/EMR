# Changelog

All notable changes to EMR are documented in this file.

## [0.2.9] - 2026-12-22

**Experimental standalone MANO hand-object penetration removal (`emr.tasks.mano_opt`, 266–679 FPS on 1 core) and exact boolean penetration-volume metric.**

### Added

- **MANO hand-object optimization (experimental) (`src/emr/tasks/mano_opt/`, `scripts/optimize/mano.py`, `scripts/visualize/mano_optimize.py`)**:
  - Moves a MANO hand out of the object it holds while keeping palmar contacts, pose and smoothness: a Gauss-Newton solve over the whole clip in the 51 MANO parameters, for GRAB, ARCTIC and OakInk2 clips (one hand, or both solved together with `--bimanual`) and for your own MANO `.npz` + object mesh. Open containers are filled, so a finger through a thin wall leaves the way it came, while fingers that reach in through the opening stay inside.
  - Python API `ManoOptimizer`, `optimize_mano`, `optimize_episode`, `evaluate_mano_opt`; resumable CLI with `--processes`, `--eval` and `--render`; side-by-side before / after videos.
  - `emr.human.penetration_fix` is unchanged.
- **Exact penetration volume (`emr.eval.penetration_volume_per_frame`, `emr.geometry.mesh.closed_mesh`)**: the volume shared by a hand and an object per frame, from a boolean intersection of the two meshes.

### Fixed & Changed

- Declared `manifold3d>=3.0,<4` explicitly in `pyproject.toml` dependencies (used by exact penetration volume calculation) and updated `uv.lock`.
- Hardened non-manifold rim handling in `closed_mesh`, Python-saved `.npz` resume checks in `scripts/optimize/mano.py`, visualizer caching, and atomic cleanup of partial `.mp4` files on interrupted renders.

## [0.2.8] - 2026-12-21

**HumanML3D Y-up SMPL-X loader & converter, 1.2–1.5x faster localized parkour polish, open-cavity mesh crash fix, and repository-wide refactoring & contract cleanup.**

### Added

- **HumanML3D Y-up SMPL-X loader & converter (`src/emr/datasets/humanml3d.py`, `scripts/data/locomotion/humanml3d_to_smplx.py`)**:
  - Rotates Y-up `motion272` SMPL-X `.npz` trajectories to EMR's Z-up world frame, recovers `transl = pelvis_z - J0`, supports optional grounding/filtering and crash-safe `--skip-existing` manifest preservation via `saved_clip_record`, and registers automatic dispatch in `load_motion_npz`.
  - Registered `tests/test_humanml3d.py` in CI.
- **Automated documentation & skill drift gates (`tests/test_package.py`, `tests/test_release_contracts.py`)**:
  - Verifies every file path, directory, and class referenced in `.agents/skills/emr/references/code-map.md` resolves in the repository, and enforces bidirectional parity between `docs/ASSETS.md` and shipped config files.

### Fixed & Improved

- **Localized parkour polish (`src/emr/tasks/parkour/fast_opt.py`, `src/emr/tasks/parkour/config.py`)**:
  - Seeds `_polish_spans` strictly from frames violating clearance tolerance (`bad` instead of `bad | q_bad`) with `direct_polish_span = 12`, preventing non-violating stance frames from forcing whole-window polish fallbacks (**1.23–1.47x faster** single-core parkour solving on hard vault clips with unchanged quality).
- **Open-cavity dexterous mesh crash fix (`src/emr/tasks/dexterous/parts_collision.py`)**:
  - Fixes a `float64` depth-grid indexing `IndexError` introduced in 0.2.7 on open-cavity objects.
- **Hot-path cache & hidden-state cleanup (`src/emr/tasks/dexterous/`, `src/emr/tasks/hoi/`)**:
  - Eliminated 3 `dict.setdefault` cache calls that eagerly rebuilt retargeters / cavity plugs on every hit, converted 11 dynamic `getattr/hasattr` guards into explicit dataclass fields and `cached_property`, and dropped unreachable release branches.
- **Repository-wide refactoring & docs/skills hygiene** (-824 net lines across 90 files, verified bit-identical across real teleop, locomotion, dexterous, and HOI runs):
  - Consolidated duplicated step-dt, chunked-scan, Revo2 slot mapping, sharded locomotion setup, converter resume, URDF derive, and collision-fit helpers across `teleop`, `locomotion`, `datasets`, `dexterous`, `hoi`, `human`, `geometry`, and `scripts/setup`.
  - Removed dead wrappers/aliases, stale docstrings/narration comments, outdated `CalTennis` entry in `docs/ASSETS.md`, and 8 deleted HOI module references in `.agents/skills/emr/references/code-map.md` (mirrored to `.claude/skills/emr/`).

## [0.2.7] - 2026-12-19

**Crash-safe atomic saves & automatic checkpoint resume across all offline retargeting tasks, 7-dataset flat-floor locomotion data pipeline & sharded driver, OMOMO Unitree G1 preset, and Parkour -> SuperVisualMimic `.npz` export.**

### Added

- **Crash-safe atomic persistence & integrity checks (`src/emr/io.py`)**:
  - Added zero-heavy-import `atomic_savez`, `atomic_write_bytes`, `atomic_write_text`, `atomic_write_json`, and `is_valid_npz` (write sibling temp file -> close -> `os.replace`, POSIX-atomic and Windows-safe).
  - Wired into `LocomotionResult.save`, `ParkourResult.save`, `HOIResult.save`, `RetargetResult.save`, `save_smplx_npz`, `scripts/retarget/dexterous.py`, and `scripts/retarget/locomotion_sharded.py`.
- **Automatic checkpoint / resume across all offline retargeting CLIs**:
  - `scripts/retarget/locomotion.py`: validates existing `<out-dir>/<clip>.npz` integrity and solver settings before running human FK or JAX compilation, skips finished clips automatically, flushes progress incrementally every `--chunk-size` (default `64`, `0` = single batch) clips with atomic `summary.json`, and supports `--overwrite`.
  - `scripts/retarget/parkour.py`: validates existing `<out-dir>/<clip>.npz` integrity and solver/slice settings before dispatching only pending clips evenly across `--processes N`, supports evaluating resumed clips cleanly with `--eval`, and adds `--overwrite`.
  - `scripts/retarget/hoi.py`: validates both `.json` and `.npz` integrity (re-solving automatically on missing/corrupt outputs) and filters completed clips before spawning `--cores` workers.
  - `scripts/retarget/dexterous.py` & `emr.eval.grab_bench.load_clip`: added `--overwrite` alias for `--no-resume`, atomic per-clip/summary writes, and `zipfile.BadZipFile` / `EOFError` recovery on truncated `.npz` files.
- **Whole-body locomotion dataset preparation, flat-floor filtering & sharded retargeting**:
  - `src/emr/datasets/hoi_body.py` & `scripts/data/locomotion/hoi_to_smplx.py`: canonical `+Z`-up `hoi_dataset` v2 whole-body loader (`omomo`, `parahome`, `grab`, `arctic`), strict/calibrated quality screening, optional quaternion median + SavGol smoothing, `sole_p01 -> z=0` grounding, automatic dispatch in `load_motion_npz` / `scripts/eval/locomotion.py`, and crash-safe `--skip-existing` manifest preservation.
  - `scripts/data/locomotion/humoto_to_smplx.py`: converts standing-active, support-free HUMOTO `.glb` sequences (directory or path-traversal-safe selective `--humoto-zip` extraction) to grounded AMASS-style SMPL-X `.npz`.
  - `scripts/data/locomotion/filter_flat_locomotion.py`: flat-floor, support-free filtering (`bones_seed_flat` word-boundary metadata filter + streaming `part_*.npz` repacking, `omomo` low-pelvis bounds, `humoto` support keyword & height bounds) and reproducible `manifests/{included,excluded}_clips.json` generation (destructive flags off by default).
  - `scripts/retarget/locomotion_sharded.py`: cross-platform resumable, memory-bounded sharded driver (`--mode clips` and `--mode packed` with background prefetch, atomic chunking, `--overwrite`, and `--pack-only` verification).
  - `src/emr/configs/locomotion/smplx_to_unitree_g1_omomo.json`: OMOMO Unitree G1 preset (`pelvis.rot_weight: 200 -> 40` for deep forward bends; default `smplx_to_unitree_g1.json` unchanged; registered in `docs/ASSETS.md`).
- **Parkour -> SuperVisualMimic `.npz` export (`src/emr/tasks/parkour/export_svm.py`, `scripts/tools/export_supervisualmimic.py`)**:
  - Exports EMR parkour / flat locomotion trajectories to 50 Hz MJCF-joint-order SuperVisualMimic `.npz` clips with yawed box terrain fitting, 10 safe obstacle-widening variants, 15-way PHP direction commands, `--max-height-err` screening, and `--trim-idle-s` active-window trimming (documented in `docs/PARKOUR.md`).
- **Regression tests**: added `tests/test_resume_checkpoint.py`, `tests/test_hoi_body.py`, `tests/test_locomotion_p1_pipeline.py`, and `tests/test_export_supervisualmimic.py` (all registered in CI).

### Fixed & Improved

- Streamlined all `docs/` guides for readability and linked `ArchonRobotics/anchor` in `README.md`.
- `scripts/setup/fetch_assets.py`: force `-c core.autocrlf=false` during sparse checkout so SHA-256 verification stays clean on Windows.
- `scripts/teleop/locomotion.py` & `scripts/eval/locomotion.py`: display `n/a` (`null` in JSON) for untracked wrist rotation errors and support `--human` visualization on `--synthetic` teleop outputs.

## [0.2.6] - 2026-12-14

**Archon Robotics Anchor 1 end-to-end teleoperation, unknown-skeleton L1/L2/L3 operator calibration, dual-thread
G1 + BrainCo Revo2 streaming, and pure-Python CPU MuJoCo Sim-Deploy.**

<table>
  <tr>
    <td><img src="docs/media/anchor1_sim_locomotion.gif" width="100%" alt="Anchor 1 MuJoCo Sim-Deploy locomotion with translucent H' reference ghost and trails"></td>
    <td><img src="docs/media/anchor1_sim_grab_hands.gif" width="100%" alt="Anchor 1 dual-thread G1 + BrainCo Revo2 hand teleop in MuJoCo with hand close-up PiP"></td>
  </tr>
</table>

### Added

- **Modular Anchor 1 package (`src/emr/tasks/teleop/anchor1/`)**:
  - `common.py`: G1 T-pose constants, multi-ecosystem joint presets (`ANCHOR1_JOINT_PRESETS`: SOMA, SMPL-X, OpenXR,
    Xsens, OptiTrack, Mixamo), quaternion/resampling helpers, `relocate_sparse_window` (Eq. 5), `compute_unit_pdv`
    (Eq. 9–12), and BrainCo Revo2 motor-slot adapters (`revo2_joints_to_anchor1_slots` / `anchor1_slots_to_revo2_joints`).
  - `calibration.py`:
    - Exact Anchor 1 v6 calibration (`calibrate_anchor1_from_{rest_pose,motion,frames}`) + `Anchor1SparseMapper`.
    - **General unknown-skeleton calibration (L1 / L2 / L3)** via `calibrate_anchor1_operator`:
      - **L1 (14+ joint rigid skeleton)**: pose-independent bone offset recovery `median_t(R_parent^T Δp)` with custom
        `joint_map` / presets, automatic world up-axis normalization (`detect_world_up_transform`, Y-up → Z-up),
        left-handed frame rejection (`validate_right_handed_rotations`), and tracker strap offset recovery
        (`calibrate_anchor1_mount_offsets` for N-pose / T-pose / forward-reach). `0.00%` arm/leg error across 145–199 cm
        BONES-SEED & GRAB actors.
      - **L2 (14+ joint 3D positions only, zero rotations)**: `calibrate_anchor1_from_positions` (`0.03–0.54%` arm/leg
        error).
      - **L3 (5-point sparse VR-only: Hips + 2 Wrists + 2 Feet)**: `Anchor1VR5Calibrator` & `Anchor1VR5Mapper` with
        upright-pelvis filtering, elbow-bend-aware outer-envelope arm reach fit (`2.57–3.42%` arm error, `12–16 mm` on
        G1), automatic arm-extension observability gate (`half_span / pelvis_h >= 0.55`), and soft G1 reach clamping.
  - `protocol.py`: byte-compatible ZMQ Protocol-v5 wire framing (`pack_anchor1_v5_window` / `unpack_anchor1_v5_window`),
    5-frame causal window (`Anchor1CausalWindow`), v5 monotonic timing (`Anchor1SampleClock`), `Anchor1ZMQPublisher`,
    and non-blocking `Anchor1ZMQSubscriber` (latest-packet drain with zero backlog lag).
  - `archive.py`: `Anchor1HPrimeTrajectory`, `hprime.npz` I/O, and `soma_sparse_ik_targets_v1` training sidecars.
  - `runtime.py`: pure-NumPy 50 Hz `Anchor1SparseTeleop` (auto-dispatches L1/L2 `Anchor1SparseMapper` or L3
    `Anchor1VR5Mapper`), dedicated-thread `Anchor1AsyncHandWorker` (1-slot latest-frame mailbox + hold-last-pose fault
    isolation), and unified `Anchor1WholeBodyTeleop` supporting both single-thread (`async_hands=False`) and dual-thread
    (`async_hands=True`) execution.
  - `sim.py`: pure-Python CPU MuJoCo Sim-Deploy (`Anchor1RobotFK` matching MuJoCo FK to `3.7e-16 m`,
    `Anchor1PolicyRuntime` matching `encoder.onnx` bit-exact and `decoder.onnx` to `2.15e-6` with managed `STAND_HOLD` →
    200 ms `BLEND_IN` → `TELEOP` → timeout watchdog, `build_anchor1_articulated_revo2_scene` for 22-joint Revo2 display
    with static-hand fallback, `draw_anchor1_reference_ghost`, occlusion-free hand close-up PiP, and `Anchor1MuJoCoSim`).
- **New CLIs & `sim-deploy` optional extra**:
  - `pyproject.toml`: added `sim-deploy = ["mujoco>=3.11,<4", "onnxruntime>=1.18,<2", "pyzmq>=26.0,<28"]` (strictly
    lazy-imported; `import emr` remains zero-torch/jax/onnxruntime/mujoco/zmq).
  - `scripts/setup/fetch_anchor1.py`: downloads & SHA-256 verifies Archon's public Anchor 1 release into gitignored
    `assets/policies/anchor1/` (`--check`, `--local-tarballs`).
  - `scripts/teleop/calibrate_operator.py`: guided unknown-skeleton L1/L2/L3 calibration CLI with QA report output.
  - `scripts/teleop/anchor1_sim.py`: live `--zmq-sub` and standalone replay MuJoCo Sim-Deploy CLI (`--viewer`,
    `--video`, `--show-ghost`, `--hand-pip`, `--with-revo2 --async-hands`).
  - `scripts/teleop/anchor1.py` & `mode="anchor5"` on `LocomotionTeleopRetargeter`.
- **Measured closed-loop CPU benchmarks (50 Hz policy / 200 Hz MuJoCo PD, 0 falls, 0 torque saturations)**:
  - LAFAN1 SOMA (walk, aiming, dance/crouch): EMR `0.30 ms` + ONNX `5.04 ms` ≈ `5.3 ms/tick`; wrist `11.8–29.0 mm` /
    `2.39°–6.04°`.
  - GRAB SMPL-X + Dual-Thread Revo2 (5 clips): body thread `0.47–0.57 ms` mean, async Revo2 thread `4.84–5.06 ms` mean
    (`0` drops), ONNX `5.78–5.98 ms`; wrist `2.27°–3.81°`.
  - Extreme-stature blind calibration (145 cm & 199 cm in MuJoCo): `12.2–12.4 mm` wrist / `23.9–24.2 mm` ankle, matching
    known-T-pose Oracle within `0.1 mm`.
- **Documentation & Tutorials**: complete Anchor 1 calibration, Sim-Deploy, and ~25-line custom device adapter tutorial
  in `docs/TELEOP.md`, plus ghost-overlay showcase GIFs under `docs/media/`.

### Changed & Improved

- **Unversioned filename hygiene & CI gate**: removed historical version suffixes (`_v2`, `_v6`, `v018_`) across repo
  media, test files, and generated HOI cache files (`.pack.npz` with internal `PACK_VERSION = 2`), and added a permanent
  CI gate `tests/test_package.py::test_no_versioned_filenames_in_repo`.

## [0.2.5.1] - 2026-12-14

**HOI `DecoupledMethod` regression fix, cross-platform CI stability, process-wide cache/map-budget governance, full
`SO(3)` consolidation, and stricter `ty` gates.**

### Fixed

- **HOI `decoupled` compatibility re-export (`emr/tasks/hoi/decoupled.py`)**: restored `DecoupledMethod` with explicit
  `__all__` (accidentally dropped during v0.2.5 lint cleanup) and locked every registered HOI method entry point in
  `tests/test_package.py::test_hoi_methods_resolve`.
- **Cross-platform CI timing stability**: fixed `tests/test_parkour_terrain.py` macOS shared-runner wall-clock flake
  (`0.2 s` threshold) by taking the minimum of 3 runs under a `0.5 s` ceiling, and fixed `tests/test_hoi_body_speed.py`
  Windows `time.process_time()` 15.6 ms coarse-tick quantization flake by switching to batched `time.perf_counter()`.

### Changed & Improved

- **Process-wide `CompiledCache`, `BoundedLRU` & memory-map governance**:
  - Added weakref-tracked `BoundedLRU` + `clear_all_lrus()` in `emr/prep.py`, replacing hand-rolled `OrderedDict` LRU
    caches across 10 dataset, evaluation, human-model, and HOI modules.
  - Added `ProgramBudget.reclaim_if_needed()` in `emr/solvers/jax_setup.py`, wired previously unbounded JAX compile
    caches in `locomotion/{engine,window_repair}.py` and `parkour/{solver,_sparse_hard,traj_opt}.py` into
    `CompiledCache`, added `trim_heap()` to `ProgramCache`, and added a module-level map-budget guard in
    `tests/conftest.py` (eliminating Linux `vm.max_map_count` LLVM SIGSEGV on full-asset multi-task test runs).
- **Remaining `SO(3)` deduplication & direct-solver modularity**:
  - Added `quat_norm`, `quat_log`, and `matrix_to_quat` to `emr/geometry/so3.py` and migrated the remaining 7 local
    copies (`teleop/{filters,_dexterous_kernel}`, `dexterous/model`, `hoi/body_solver`, `eval/parkour`, `human/mano`,
    `datasets/oakink2`).
  - Decomposed the 631-line `emr/tasks/parkour/_direct_frame.py::make_frame_terms` into 10 focused helpers plus a
    shared `_wrench_gn_f32` builder with bit-exact (`0.000e+00`) trajectory parity.
- **Stricter static type & naming gates**: replaced 16 legacy `scipy.spatial.cKDTree` imports with typed `KDTree`,
  resolved all 31 diagnostics, enabled `import-not-found`, `missing-module-member`, and `no-matching-overload` in
  `[tool.ty.rules]`, and extended strict `N803`/`N806` enforcement to `prep.py` and `solvers/jax_setup.py`.

## [0.2.5] - 2026-12-13

**Unitree R1 & R1 Air humanoids, 53–63% faster parkour cold compile with bounded memory, shared zero-dependency SO(3)
math, and stricter naming/architecture gates.**

### Added

- **Unitree R1** (`unitree_r1`, 26 DoF): offline SOMA / SMPL-X locomotion and streaming locomotion teleop (full body,
  five-point, four-point), appended to `SHIPPED_LOCOMOTION_ROBOTS`. Model `robots/r1_description/R1.urdf` from
  unitree_ros at `38a9b00`, pinned in the `unitree_ros` asset group; fitted collision spheres, foot floor points,
  mirror-symmetric capsules and body floor points; the fixed ankle linkage moves rigidly with the knee and foot links.
  RP1's frame table; the roll-only wrist tracks the human wrist position only; head held at 0.
- **Unitree R1 Air** (`unitree_r1_air`, 20 DoF): offline SOMA / SMPL-X locomotion and streaming locomotion teleop,
  appended after `unitree_r1`. Model `robots/r1_air_description/R1_AIR.urdf` from the same unitree_ros pin; the R1's
  legs, shoulders and elbows with no waist, wrist or head joints. The R1's configs without those joints: the
  pelvis-torso-head shell takes the human spine1 rotation, the forearm-and-hand link follows the forearm and the hand
  target (teleop) sits at the R1's wrist point on it; own fitted spheres, capsules and floor points.
- **Shared NumPy/JAX `SO(3)` & unit-quaternion module (`emr/geometry/so3.py`)**: backend-agnostic (`xp = np` / `jnp`),
  zero-`torch` / zero-`jax` import-time module providing `skew`, `rodrigues`, `quat_{conj,mul,exp,log_rel,to_matrix,slerp}`,
  `matrix_to_rotvec`, `right_jacobian_inv`, and `axis_angle_nearest` with double-where JAX gradient safety and unit
  tests (`tests/test_geometry_so3.py`).

### Changed & Improved

- **Direct parkour solver compile-time, memory, and polish overhaul (`emr/tasks/parkour/{fast_opt,_direct_*}.py`)**:
  - **Per-frame chunk kernels compiled once per process**: split `fast_opt.py` into `_direct_statics.py`,
    `_direct_frame.py`, `_direct_init.py`, and `_direct_kernels.py` with reusable 64-frame chunk kernels and an LRU
    `CompiledCache` (`TrajOptSpec.direct_max_compiled = 6`), cutting single-core cold compile from `198–245 s` to
    `88–94 s` (`-53%` to `-63%`), total benchmark wall time from `216–270 s` to `112–120 s` (`-47%` to `-56%`), and
    fixing LLVM `vm.max_map_count` memory-map exhaustion on long multi-clip runs (`~21.8k` maps / `2.5 GB` peak).
  - **Local swept-clearance polish & spike-repair retry**: polishes violating frames in short 128-frame local windows
    (`direct_polish_span`, `direct_polish_rounds = 3`) with refreshed contact margins, retries rejected spike repairs
    with the root path kept, exposes `direct_window`, `direct_spike`, and `direct_polish_tol` on `TrajOptSpec`, and
    deduplicates `pack_fast_terrain` via `window_max_table`.
  - **Dense MuJoCo quality**: eliminates G1 `PKO015_01` swept penetration (`2.83 -> 0.14 mm`, all 30 clips `<= 2.16 mm`)
    and RP1 `PKO009` vault spike (`171.2 -> 49.2 rad/s²`, all 30 clips `<= 63.4 rad/s²`).
- **SO(3) deduplication across robots, parkour & teleop**: migrated `robots/urdf_xml.py`,
  `tasks/parkour/{costs,_direct_kernels,fast_opt}.py`, and `tasks/teleop/filters.py` onto `emr.geometry.so3`
  (`-140 / +19` lines) with bit-exact (`0.000e+00`) trajectory parity.
- **Lint, naming & architecture guardrails**: enabled `ruff` `I`, `N`, `PIE`, `TID252`, `ERA001`, `RUF100/012/013`
  repo-wide (with strict `N803`/`N806` on `geometry/so3.py` and the direct parkour modules), added `tests/test_package.py`
  enforcement for lowercase `snake_case` filenames and core/task dependency DAGs, and expanded CI to 71 test files.

## [0.2.4] - 2026-12-13

**200+ FPS single-stage parkour solver (default), accelerated two-stage fallback, and CI/type hardening.** Redesigns
parkour retargeting around a fused single-stage direct global trajectory optimizer (`TrajOptSpec.direct = True` by
default, `--no-direct` to use the two-stage solver), achieving **175–246 FPS single-core** (210–287x over v0.2.2) on
Unitree G1 and RoboParty RP1 while preserving dense MuJoCo contact/penetration quality and improving unseen held-out
root tracking.

### Added & Changed

- **Single-stage direct global parkour solver (`emr/tasks/parkour/fast_opt.py`, default in `0.2.4`)**:
  - **Fused whole-window JAX ALM-BGN**: replaces sequential per-frame SQP + chunked `jacfwd` linearizations with a
    lightweight 2-step warm-start and whole-window fused analytical-Jacobian Gauss-Newton + block-banded Cholesky solve
    over 3 penalty continuation stages and adaptive swept-quarter polish.
  - **Hybrid planar-fast / exact-edge terrain SDF (`emr/geometry/terrain.py`)**: adds `pack_fast_terrain`,
    `terrain_sdf_2x2`, and `hybrid_terrain_sdf` for O(1) analytical SDF on planar terrain cells with `jax.lax.cond`-gated
    exact 3D triangle queries near edges and obstacles.
  - **Targeted local vault-spike repair**: detects rare local joint-acceleration spikes (`max|ddq| > 95 rad/s²`) on
    high-obstacle vaults and lazily repairs only the affected local span with a monotone `lag_release` recovery pass
    (`max|ddq| <= 63.4 rad/s²` across all 30 showcase + held-out clips; zero overhead on clean clips).
  - **Single-core benchmarks (10 showcase / 5 unseen held-out clips, dense MuJoCo evaluator)**:
    - **Unitree G1**: `246.4 FPS` showcase (`287x` vs v0.2.2, `1.34 / 1.34 / 2.37 mm` mesh/mutual/swept pen, `0%`
      self-collision, `0%` stuck, `111.3 mm` root p95, `68.0 mm` MPJPE, `99.0% / 91.4%` foot/hand semantic contact);
      `175.2 FPS` held-out (`210x`, `0.00 / 0.00 / 1.80 mm` pen, `0%` stuck, `118.2 mm` root p95 vs `130.6 mm` in v0.2.2).
    - **RoboParty RP1**: `202.4 FPS` showcase (`218x`, `0.02 / 0.02 / 0.88 mm` pen, `0%` self-collision, `0.22%` stuck,
      `107.4 mm` root p95, `75.5 mm` MPJPE, `99.0% / 92.9%` foot/hand semantic contact); `192.8 FPS` held-out (`224x`,
      `1.81 / 1.81 / 2.17 mm` pen, `0.41%` stuck, `117.9 mm` root p95 vs `130.8 mm` in v0.2.2).
  - **CLI & config**: `TrajOptSpec.direct` defaults to `True`; `scripts/retarget/parkour.py` supports `--direct` /
    `--no-direct` (and `ParkourRetargeter(..., direct=False)` selects the two-stage solver).
- **20–35x two-stage parkour speedup (`--no-direct` fallback)**:
  - Sparse NumPy + bucketed-JAX hard-row evaluator (`emr/tasks/parkour/_sparse_hard.py`), grid-local terrain SDF,
    analytical Stage 2/3 Jacobians, exact O(1) flat-cell SDFs, cross-rho stage caching, and active-subset QP fast path
    yielding `37–39 FPS` single-core with exact metric parity to v0.2.2.
- **Teleoperation, MANO & HOI improvements**:
  - Extracted modular fused JAX kernel stages for dexterous and locomotion teleoperation
    (`emr/tasks/teleop/{_dexterous_kernel,_locomotion_kernel}.py`).
  - Replaced remaining non-autograd `smplx` MANO loads with pure NumPy (`emr/eval/hoi.py`,
    `emr/tasks/teleop/dexterous.py`), added differentiable PyTorch LBS directly on `_NumpyManoModel` arrays
    (`emr/human/penetration_fix.py`), and restored lazy `_JAX`/`_FRAX` init checks (`emr/tasks/hoi/body_solver.py`).
- **CI, dependencies & static type safety**:
  - Moved `yourdfpy` to dev dependencies, resolved 93 `ty` static type diagnostics, and enforced `ruff`, strict `ty`
    rules, skills-directory sync, and 68 test files in `.github/workflows/ci.yml`.

## [0.2.3] - 2026-12-12

**Lower memory footprint & Linux ARM64 (edge CPU) support.** Substantially reduces resident (`VmRSS`) and peak
(`VmHWM`) memory across teleoperation, locomotion, dexterous manipulation and whole-body HOI with identical numerical
behavior and zero new dependencies, and switches Linux `aarch64` installs (Jetson Orin, Raspberry Pi, Orange Pi) to
lightweight CPU-only PyTorch wheels.

### Changed & Improved

- **Memory footprint reduction (48–73% lower `VmRSS` on teleop & locomotion; 29–39% lower on offline dexterous & HOI)**:
  - **Lazy package exports**: `emr.{robots,datasets,geometry,eval,contact,vis}.__init__` now expose heavy classes via
    `__getattr__`, preventing `torch` (+509 MB), `trimesh`, and `yourdfpy` from loading during locomotion and teleop
    runs.
  - **Pure-NumPy URDF, SMPL-X and MANO kinematics**: added stdlib-XML + NumPy URDF kinematics (`emr/robots/urdf_xml.py`)
    and pure-NumPy forward kinematics for `smplx_forward_kinematics` (`emr/human/smplx.py`) and `ManoAdapter`
    (`emr/human/mano.py`, `emr/datasets/grab.py`), eliminating 300+ MB `smplx.create` / `smplx.MANO` overhead while
    preserving numerical parity (`atol=1e-12` on SMPL-X FK, `<6e-8 m` on MANO).
  - **Zero-`torch` / zero-`frax` dexterous streaming teleop**: `DexterousTeleopRetargeter` now builds its fused kernel
    from a lightweight NumPy hand representation and local pure-JAX helpers, and reuses the single compiled `_step_jit`
    for bimanual streaming (cutting bimanual `VmRSS` from 1,718 MB to 466 MB, -72.9%, and startup time 2.2x).
  - **Memory-optimized XLA scheduling, stage release & heap trimming**: enabled
    `--xla_cpu_scheduler_type=CPU_SCHEDULER_TYPE_MEMORY_OPTIMIZED` and fixed `configure_jax_env()` ordering before JAX
    imports; added Linux glibc `trim_heap()` (`malloc_trim(0)`); reduced `MAX_COMPILED` from 8 to 2; released XLA
    program stages between keypoints / frax / surface polish / convex-parts projection and between HOI hand / body /
    refit stages when `EMR_FAST_PREP=0` (cutting Wuji `contact_surface_strict` peak from 2,378 MB to 1,548 MB and HOI
    `VmRSS` from 1,593 MB to 1,022 MB).
  - **Bounded LRU caches & slab-chunked SDF unions**: bounded all module-level mesh, adapter, SDF, sphere and solid
    caches with tight `OrderedDict` LRU caps, and slab-chunked `ObjectSDFGrid.union()` along X slices.
- **Linux ARM64 (`aarch64`) CPU-only PyTorch & CI**: pinned Linux `aarch64` `torch` to the PyTorch CPU index
  (`2.11.0+cpu`, zero `nvidia-*` CUDA wheels), added `ubuntu-24.04-arm` to `.github/workflows/ci.yml`, and updated
  `scripts/setup/check_env.py` and `docs/INSTALL.md`.

## [0.2.2] - 2026-12-11

**Init parkour (experimental).** Initial release of terrain-aware humanoid parkour retargeting as a standalone task
(`emr.tasks.parkour`) for Unitree G1 and RoboParty RP1. Some known issues remain and will be fixed in upcoming
releases (see *Known issues* below). Existing locomotion, dexterous, HOI and teleop tasks are unchanged.

![Initial parkour retargeting (v0.2.2) on Unitree G1 (left) and RoboParty RP1 (right): high box vault, cross-slope run, quarter-pipe and back flip](docs/media/parkour_init.gif)

### Added

- **Parkour task (`emr.tasks.parkour`, experimental / init)**:
  - **Data & terrain**: PARC 15-body human model (`emr/human/parc.py`), safe restricted-unpickler loader for
    `YaojieShen/hhtools_parkour_mocap` (`emr/datasets/parc_ms.py`, `scripts/data/parkour/download_parkour_mocap.py`),
    exact heightfield signed distance, planar patch + curved-ramp slope-band segmentation, convex edges and
    human-terrain misfit auditing (`emr/geometry/terrain.py`).
  - **Foothold & contact planning (`scene.py`, `anchors.py`)**: position-only twist-free body frames (`frames.py`),
    full visual-mesh envelope geometry (`robot_geom.py`), OmniRetarget-style 21-body + 48-terrain Laplacian
    interaction mesh (`interaction_mesh.py`), ankle-housing / lower-shin SDF clearance in foothold search,
    ankle-roll-feasible sole normal and per-corner heights on steep cross-slopes, $C^2$ quintic approach/release
    contact envelopes, and whole-clip reach-aware root planning.
  - **Global / long-window trajectory optimization (`traj_opt.py`, `solver.py`, `costs.py`, `engine.py`)**:
    fast causal SQP warm-start followed by a block-banded Augmented-Lagrangian Gauss-Newton trajectory optimizer
    (whole-clip up to 600 frames, overlapping sliding windows beyond) jointly solving 2nd-order acceleration +
    3rd-order jerk smoothness, stance zero-slip coupling, free-radius foothold co-optimization, swept-midpoint
    terrain clearance, mutual terrain-edge-in-hull clearance, capsule self-collision, joint limits and dense
    visual-mesh polish.
  - **Robot configs, CLIs & visualization**: `configs/parkour/parc_to_{unitree_g1,roboparty_rp1}.json`,
    `scripts/{retarget,eval,visualize}/parkour.py`, and `emr/vis/parkour.py`.
  - **Evaluation (`emr/eval/parkour.py`)**: independent dense MuJoCo visual-mesh penetration, mutual edge-in-hull
    and swept penetration, semantic patch/anchor/normal contact accuracy, sole alignment & stance drift, body
    tracking & continuity, foothold diagnostics, smoothness/jitter, and touch-down snapping diagnostics
    (`snapping_metrics`).
  - **Initial results (10 showcase clips / 5 unseen held-out clips, pooled G1 & RP1)**:
    - Velocity-reversal frames: `2.3% / 2.4%` showcase (`3.7% / 2.6%` held-out); joint accel RMS `5.6 / 5.7` rad/s²
      (`6.0 / 6.3` held-out).
    - Touch-down foot accel vs human p50: `0.90x / 0.95x` showcase (`0.81x / 0.85x` held-out), jerk p95
      `1,247 / 1,388` m/s³ (human ~1,680).
    - Slope foot-vs-pelvis yaw p90: `21.4° / 25.6°` showcase (`23.0° / 28.0°` held-out), `0` wall foot anchors.
    - Max dense-mesh / mutual / swept penetration: `≤ 0.69 mm` (G1) / `≤ 0.99 mm` (RP1); `0%` self-collision,
      `0%` joint-limit violations, `0` frozen frames.
    - Foot / hand semantic contact: `98.7% / 88.1%` (G1) and `99.1% / 99.4%` (RP1) on showcase (`98.0% / 80.8%`
      and `98.5% / 82.2%` on held-out); stance drift p95 `0.4–0.5 mm`; body MPJPE `69.4 / 74.6 mm`.

### Known issues (init parkour — planned for next release)

- **Flip take-off lag**: global acceleration/jerk smoothing delays the back-flip take-off by ~3–4 frames
  (root error peaks at ~258–262 mm at take-off, without penetration or pops).
- **Edge-loaded soles on steep cross-slopes**: on 36° cross-slopes exceeding the robots' ±15° ankle-roll limit,
  keeping a natural forward foot heading trades full sole flatness for ~28–34° edge-loaded sole tilt (zero
  penetration, ~48–51% sole coverage).
- **Held-out steep obstacle hand/root lag**: isolated held-out passages (e.g., G1 left hand hover / dismount lag
  on `PKO009_13`, RP1 upright quarter-pipe mantle on `PKO015_04`) can reach ~131 mm pooled held-out root p95 error.
- **Solve speed**: the global `traj_opt` per-frame `jacfwd` linearizations are currently slow on CPU (~1–2 FPS
  under multi-process load); analytical / lighter Jacobians are planned next.
- **Robot coverage**: only `unitree_g1` and `roboparty_rp1` ship in `0.2.2`; additional humanoids will follow.

## [0.2.1] - 2026-12-10

### Breaking

- **Package layout & import name (`src/emr/`)**: renamed the Python distribution and importable package from
  `extreme_motion_retargeting` to `emr` under a standard `src/emr/` layout (`import emr`; `pyproject.toml`
  `name = "emr"`). Update existing imports from `extreme_motion_retargeting.*` to `emr.*` and re-run `uv sync`.

### Added

- **Streaming teleop (dexterous): polynomial joint couplings & RoboParty RP Hand (`rp_hand`)** (#5). The streaming hand
  kernel (`DexterousTeleopRetargeter`) now evaluates arbitrary-degree polynomial follower laws via Horner's rule,
  updates the Jacobian chain-rule matrix with configuration-dependent follower derivatives `p'(theta)`, and refines
  nonlinearly coupled flexion columns in the inline initializer with projected 1-D Gauss-Newton. `rp_hand` (6 actuated
  + 5 quadratic coupled joints) is now in `SHIPPED_DEXTEROUS_ROBOTS` for single-hand and bimanual streaming
  (`scripts/teleop/dexterous.py --robot rp_hand`); `DexterousTeleopRetargeter("rp_hand")` no longer raises
  `ValueError`. Linear-mimic and uncoupled hands remain bit-identical.
- **Locomotion: tracking-error inertia (`solver.lag_keep`)**. Set to `0.5` in all twelve registered humanoid configs
  (code default `0`; HOI's body pass keeps `0`). Each frame's tracking targets keep half of the error left at the end
  of the previous frame (with task weights scaled by `1 / sqrt(1 - c)` and stance chains faded by `1 - contact_weight`),
  so links held back by self-collision, speed caps or stance ramps catch up smoothly instead of popping in one frame.
  On the 206-clip held-out split across six humanoids: large pops **-45 %**, visible jitter **-26 %**, joint jerk
  **-8 %**, tracking error (MPJPE / limb direction) unchanged, foot skate +3 %, solve time +3 %. Setting `lag_keep: 0`
  restores the former solve bit-identically.
- **Locomotion: second on-demand self-collision correction step** (`self_collision.correction_steps` default `2`). Runs
  only when the first linear correction step leaves a capsule overlap past `correction_tol` (0.5 mm), closing residual
  deep crossings (e.g. Booster T1 `CrossOver_SW` overlapping frames `3 → 0`).
- **Dexterous: opt-in keypoint contact weighting** (`InteractionMeshSettings.contact_weight`, default `0` = off).

### Changed

- **HOI: banded active-set acceleration caps in body refine** (`refine_acc_cap=7` rad/s², `refine_pelvis_acc_cap=1.5`
  m/s², `refine_acc_cap_scale=6`; off in `hand_first_fast`). Brings worst-clip body joint acceleration p99 below the
  `10.3` rad/s² gate across every robot and method (H2 `13.5 → 8.5` rad/s², H2 `hand_first` / `two_stage` pass rates
  `5/8 → 6/8`, H2 Dex5 `two_stage` `4/8 → 6/8`, RP1 `4/6 → 5/6`), keeping contact within 0.5 points.
- **HOI: idle-hand finger solve on the prior palm** (`idle_bypass="auto"`, `idle_keyframe_stride=4`). A hand that never
  approaches the object keeps the free-hand prior's palm and solves only its fingers on strided keyframes (keeping them
  where pinch accuracy beats the prior; `hand_first_fast` keeps the prior directly). Idle-hand pinch error falls from
  `16–17 mm` to `3.9–4.5 mm` on SHARPA Wave and Dex5-1 (RP Hand keeps its nearer `5.9 mm` prior), avoiding full-solve
  finger jitter at ~0.06 s/clip.

### Fixed

- **Dexterous (Wuji Hand 2.2): convex-parts projection penetration drift & duplicate JIT compile**. Replaced fixed
  160-sample truncation with 32 spatially compact sample groups and bounding-sphere depth bounds, restored 4 rows per
  pair and 128 penetration rows, and typed the projector warm-up to eliminate a hidden second compile inside the first
  clip. Pooled GRAB 10-clip penetration: `0.311 → 0.270 mm`, max `1.73 → 1.13 mm` (`0.1.9.2`: `0.262 / 1.22`);
  ARCTIC 3-clip bimanual: `0.141 → 0.037 mm`, max `4.75 → 1.19 mm`, at `0.2.0` projection speed (`0.97–1.07x`) and
  `0.000 s` cross-object recompile. All other six hands are unchanged.
- **Setup (`scripts/setup/fit_thumb_map.py`)**: default `--exclude-manifest` now points to the shipped
  `configs/datasets/grab_manifest.json` instead of a non-existent path.
- **Cross-platform angle helpers**: replaced `arccos` near `±1` with cancellation-free `arctan2` / Frobenius `arcsin`
  forms in `emr/eval/locomotion.py:direction_angle_deg` and `emr/tasks/hoi/pipeline.py:pose_errors` to avoid ARM64
  float64 precision loss.

## [0.2.0] - 2026-12-09

The speed release. The solvers, evaluators and loaders were rewritten for speed and the code was cut back, with the
same robots, datasets, CLIs, Python API and `.npz` output schema as `0.1.9.2` (the `0.1.x` contract tests pass).
Every `0.1.9.1` / `0.1.9.2` fix is included. The `0.1.x` line stays on `release/0.1` (tag `v0.1.9.2`).

### Faster

Measured on one CPU core against `0.1.9` (warm cache; solve time only unless stated):

| what | 0.1.9 | 0.2.0 | speed-up |
|---|---:|---:|---:|
| Locomotion, Unitree G1, LAFAN1 walk1 (7,840 frames) | 1,196 FPS | 4,352 FPS | 3.6x |
| Locomotion, Unitree G1, 12 short BONES-SEED clips (663 frames, start-up included) | 68 FPS | 2,768 FPS | 41x |
| Locomotion evaluation (`scripts/eval/locomotion.py`, walk1) | 2,153 FPS | 20,851 FPS | 9.7x |
| Teleop, Unitree G1 `five_point`, one `step()` (p50) | 1.32 ms | 0.44 ms | 3.0x |
| Dexterous, SHARPA Wave, Keypoints + Object mesh / Hand mesh + Object mesh (GRAB mug) | 735 / 118 FPS | 941 / 200 FPS | 1.3x / 1.7x |
| Dexterous, Wuji Hand 2.2, Hand mesh + Object mesh (GRAB mug) | 41 FPS | 94 FPS | 2.3x |
| Object distance grid (`ObjectSDFGrid`, GRAB mug, 61k faces) | 9.2 s | 0.55 s | 17x |
| HOI `hand_first`, G1 + SHARPA Wave: retarget / retarget + evaluation | 159 / 12.5 FPS | 590 / 107 FPS | 3.7x / 8.5x |
| `scripts/retarget/dexterous.py --help` (CLI start-up) | 1.09 s | 0.03 s | 37x |

Dexterous solve speed against `0.1.9.2` on the GRAB / OakInk2 / ARCTIC small batch: Hand mesh + Object mesh
1.1-3.2x (3.7-6x on ARCTIC), Keypoints + Object mesh 1.2-4x.

### Added

- **BrainCo Revo2 hand** (`brainco_revo2`, 6 actuated joints): every offline dexterous mode, one or both hands, and
  streaming teleop. Assets: `scripts/setup/fetch_assets.py --groups brainco_revo2`, then
  `scripts/setup/derive_revo2.py`. On the GRAB / OakInk2 / ARCTIC small batch its Hand mesh + Object mesh contact is
  in the band of the other hands, with no finger self-penetration and the lowest jitter. In Keypoints + Object mesh
  its Contact@2/P3 is low (4-9 %): six joints cannot put the fingers on the human keypoints, so use Hand mesh +
  Object mesh for contact. No HOI combination yet.
- **Locomotion: window repair of one-frame pops (opt-in, `--window-repair`)**. The per-frame solver cannot see ahead,
  so when a constraint switches on between two frames (crossed feet meeting, a joint reaching its speed cap or its
  limit) a link can jump 100-350 mm in one frame. The repair finds these pops and re-solves a 21-frame window around
  each one as one small problem with the solver's own costs plus acceleration and jerk, and with joint limits, joint
  speed, floor and self-collision held at every frame. A window is kept only if nothing gets worse and it is
  smoother; all other frames are unchanged. On the 10 % validation splits (206 clips per robot): large pops **-57 to
  -80 %** on Booster T1 / K1, AgiBot X2, Unitree H2 / G1 and LimX Oli, visible events -3 to -13 %, no evaluation
  metric worse. It costs 18-61 % of the solve time (most on T1, X2, Oli), reported apart from the solve
  (`summary["window_repair"]`). In Python: `extreme_motion_retargeting.tasks.locomotion.window_repair`.
- **Locomotion: self-collision correction step** (`self_collision.correction_steps`, default 1; `correction_tol`
  0.5 mm). After a frame's IK steps, a capsule pair still overlapping past the tolerance gets one hold-in-place IK
  step that closes it (the linear collision rows can end a fast crossing inside the other capsule). Booster T1
  crossed feet: real self-collision **1.76 % → 0.14 %** of frames on the small batch (100STYLE CrossOver_SW
  33.7 % → 0), worst 12.4 → 1.6 mm on the 10 % splits; about +3-5 % solve time. `correction_steps: 0` turns it off.
- **Teleop (locomotion): hip gimbal margin** (`hip_gimbal_margin_deg`, default 10). The hip roll keeps 10° away from
  the roll where the hip pitch and yaw axes line up (±90° on G1, ±60° on H2, ±65° on LimX Oli), so a fast side
  kick no longer leaves a leg on its twisted solution (fight clips: 360 twisted frames → 0; walking bit-identical;
  latency unchanged). `None` gives the full joint range.

### Changed

- **Robots: tighter self-collision capsules.** AgiBot X2 feet 10 mm shorter at toe and heel (they bulged 20-35 mm
  past the feet and held crossing feet apart): large jitter events **-34 %** on the 10 % splits, real
  self-collision unchanged. LimX Oli capsules refitted so wrists, hands, hips and head cover their meshes to within
  2 mm, feet 10 mm shorter: the wrist / hip penetration in `four_point` teleop goes from 8.3 % of walking frames to
  0 and offline self-penetration falls 81 %. A capsule pair that overlaps at the zero pose keeps that overlap as its
  allowed minimum only where the links' collision spheres also overlap (Oli wrist / hip: 7.1 mm → 0).
- **Dexterous: three speed approximations, so solves differ slightly from `0.1.9.2`.** The Delaunay topology of
  Keypoints + Object mesh is rebuilt every 4th frame unless a point moves 15 mm (`topo_stride` 4, `topo_disp_tol`
  0.015; `InteractionMeshSettings(topo_stride=1, topo_disp_tol=0.0)` restores the former topology); collision
  candidates are reused within a frame's iterations; the object distance grid is built approximately. With the first
  two undone, Keypoints + Object mesh is bit-identical to `0.1.9.2`. Contact and tracking metrics are unchanged
  within run-to-run spread; Hand mesh + Object mesh mean penetration is **0.03-0.11 mm higher** (maximum
  penetration and frames deeper than 5 mm are not worse).
- **Rendering**: `RobotRenderer` renders without 2x supersampling by default (`ssaa=1`, faster; robot edges are
  less smooth). `RobotRenderer(..., ssaa=2)` gives the `0.1.9` look.
- **HOI**: one 36-DoF body solver serves every method; the 80-DoF body stage (`tasks/hoi/body_stage.py`) and its
  helper modules (`elbow_rows`, `leg_rows`, `head_still`, `head_fit`, `head_avoidance`, `held_object`) are gone. The
  `0.1.9.2` HOI jitter defaults are carried over to it (`stance_lock_frames` 8, `smooth_w_limit_deg` 30, `rest_ramp`
  `"smooth"` / 8 frames, `projection_median` 3, also for `two_stage`); `hand_first_fast` keeps the former settings.
- **Code**: docstrings, comments and `--help` text for every module, class, function and CLI flag; lines of at most
  120 characters (ruff `E501` is now checked). Package and scripts: 60k lines (65k in `0.1.9`).

### Fixed

- Locomotion: the one-device offline solve (new in this release) built its no-slip rows with the wrong sign of the
  rotational term, which pulled stance feet slightly the wrong way (+4-9 % visible jitter at contact changes). It now
  matches the multi-device path and `0.1.9.2`. Teleop's opt-in `causal_stance_lock` shared the bug.
- Assets: `scripts/setup/fetch_assets.py` checks out the Unitree `LICENSE` with the meshes (the sparse checkout
  crashed).
- Geometry: the cavity fill builds exactly the `0.1.9` solids again (mug and frying-pan cavity depths equal
  `0.1.9.2`); the cache version is 3, so development caches are rebuilt.
- HOI evaluation: cache keys hash the whole mesh (vertices and faces), so two meshes with equal vertices but different
  faces no longer share cached geometry.

### Removed (migration from 0.1.x)

- **HOI `finger_mode` `track` / `joint`** (the `hand_first` ablation rows). Only `frozen` remains; asking for the
  others raises an error that points to `v0.1.9.2`. Use the `0.1.x` line for those ablations.
- **HOI settings the 0.2 body solver does not read.** 61 `hand_first` settings of the 80-DoF body stage (the
  `head_*`, `joint_*`, `topo_*`, `sc_*` and `smooth_head_*` groups, `smooth_elbow_extra_iters`,
  `smooth_elbow_start_iter`, `smooth_elbow_bind_scale`, `floor_point_rows`, `pass1_steps`, `pass2_warm`,
  `track_gated`, `track_w_finger` and others) and 2 `two_stage` settings (`floor_rows_safe_m`, `sc_select_m`).
  Passing one raises `KeyError` naming it; drop it from your overrides. `smooth_elbow_hold_iters` (default 1) now
  reaches the body solver.
- Development benchmarks `scripts/tools/body_solver_bench.py` and `scripts/tools/hand_stage_bench.py`.

### Notes

- Tests that need object convex parts read `EMR_GRAB_PARTS_DIR` / `EMR_ARCTIC_PARTS_DIR` and skip when they are unset
  (see `docs/INSTALL.md`).

## [0.1.9.2] - 2026-12-08

Patch release on the `0.1.x` line: jitter fixes from a check of every robot configuration. Each one is on by default
and has a switch that restores the `0.1.9.1` output exactly.

### Changed

- **Locomotion: push-off speed gate on by default** (`contact_lock.speed_fade` 0.3 m/s, all 12 humanoids). The stance
  rows let a foot go as the human foot speeds up at push-off, instead of holding it to the end of the contact label and
  snapping it 1-3 frames after lift-off (53-79 % of the visible jitter events on every robot). Visible jitter events
  **-16 %** and large events **-13 %** on the 10 % splits (G1 / H2 / T1 / LimX Oli, 206 clips); errors, penetration and
  joint jerk equal or better; foot skate **+0.4 to +0.7 cm/s**. `"speed_fade": 0` restores the former solve; HOI keeps
  its former stance rows.
- **Streaming teleop (locomotion): foot orientation filter on by default** (`input_foot_rot_min_cutoff_hz` 4 Hz, every
  humanoid except RoboParty RP1, see `LOCOMOTION_FOOT_ROT_CUTOFF_HZ`). The two foot trackers' orientation gets its own
  causal One-Euro SO(3) filter, so a human toe that flattens or lifts within one or two frames no longer flicks the
  robot foot: large spikes in walking **5.6 → 3.2** per 100 frames (12 humanoids × 3 modes), fight **34.6 → 22.4**;
  hand, foot and limb error unchanged. `input_foot_rot_min_cutoff_hz=None` restores the former filter. New opt-in
  `root_z_weight_scale` (pelvis height weight; 5 halves the knee dips of overhead reaches in sparse modes but adds jerk
  in fast moves).
- **Streaming teleop (dexterous): one finger self-collision row per capsule pair** instead of one per finger pair on
  its closest capsules, which hopped between capsules as the fingers curled: zigzags **5.73 → 3.26** and one-frame
  twitches **2.87 → 2.46** per 100 frames (4 hands × 5 GRAB clips; SHARPA Wave zigzags 10.7 → 2.8); tip and pinch
  error within noise; Linker Hand O6 unchanged.
- **Dexterous, Hand mesh + Object mesh: priors on the first frame** (`FraxSettings.prior_first`, on in the `surface`
  preset and the six hand configs). The first frame was solved without the wrist and joint priors and the output
  filter turned its jump into a wrist swing over the first ~8 frames: start wrist jerk **~4.6× lower** on all six
  hands. Cost: E_key +0.4-0.6 % palm length on the first frames, C@2/P3 -0.46 on the validation subset.
  `--frax-set prior_first=0` restores the former first frame; HOI `decoupled` follows it (its floating hands use the
  surface preset).
- **HOI: jitter fixes on by default.** `hand_first`: stance target lock of the feet (`stance_lock_frames` 8; removes
  H2 swing-foot snaps of 100-150 mm), a half-cosine rest-hold ramp that also merges rests split by speed flicker
  (`rest_ramp` `"smooth"`, 8 frames), and joint-limit rows in the trajectory smoothing (`smooth_w_limit_deg` 30;
  joints ease into and out of a limit instead of being clipped, which also keeps the palm on its target: G1 + Dex5
  HUMOTO mug palm error 41 → 15 mm). `two_stage`: 3-frame running median of the projection correction
  (`projection_median` 3; G1 + Dex5 large spikes 5 → 0). Own body spikes fall on all four robots (hoi_small17), H2 / RP1
  Contact@5/P2 **+3.7 / +4.1** points; foot slide +0.04-0.10 cm/s, G1 + SHARPA Wave body-object max penetration
  2.98 → 4.26 mm. `hand_first_fast` keeps the former settings; set
  the switches to 0 / `"linear"` for the former output.

## [0.1.9.1] - 2026-12-08

Patch release on the `0.1.x` line. One opt-in addition; without the new flag every output is bit-identical to
`0.1.9` (checked on RoboParty RP1, 40 LAFAN1 clips, 264,705 frames: trajectories, metadata and sanity numbers).

### Added

- **Opt-in output smoothing for offline locomotion (`--smooth-output`, off by default)**: `scripts/retarget/locomotion.py
  --smooth-output [--smooth-window 9]` filters each solved trajectory before it is written, for playback and demo
  videos, where one-frame jerks at foot contact changes show at close range. In Python: `LocomotionRetargeter.smooth(result)`
  and `tasks.locomotion.smooth_trajectory`.
  - **What it does**: a Savitzky-Golay filter (9 frames = 0.3 s at 30 fps, order 2) on the joints, the root position and
    the root orientation, after the solve. The joints are clipped to their limits; a smooth root lift keeps the robot's
    lowest floor point no lower than in the solved motion; frames where the filter would bring two links closer than
    allowed, or move a joint faster than its speed limit, keep the solved pose (blended in smoothly around them).
  - **Effect on all 12 humanoids** (SOMA LAFAN1, 53 clips, 339,452 frames; without → with the flag): joint jerk RMS
    **12-43 % lower** (median 35 %; Unitree G1 **367 → 218**, RoboParty RP1 **417 → 246**, Fourier N1 **417 → 236**,
    Booster T1 **459 → 402**), end-effector jerk relative to the human lower on every robot (G1 **0.90 → 0.56**).
  - **Cost**: limb direction error **+0.02° to +0.07°**, MPJPE within **0.1 mm**, foot slide **+0.3 to +1.3 cm/s**,
    foot float **+0.02 to +0.09 cm**. Joint-limit, speed-limit and foot-penetration frames stay at **0 %** on all 12
    robots; self-collision on the evaluation geometry changes by **-0.003 to +0.027** percentage points (the guard uses
    the solver's own collision geometry). The filter moves the joints by **0.26-0.48° RMS** and keeps the solved pose
    on **0.3-10 %** of the frames (most on LimX Oli and Booster T1, whose motions run closest to their speed limits,
    so they gain the least).
  - **Time**: the filter takes about as long as the solve and is reported separately (`post_filter.wall_s` in
    `summary.json`); the solve time and frames per second do not include it. Each filtered result records the filter
    and its statistics in `meta["post_filter"]`.
  - **Limits**: tuned and checked at 30 fps only (choose `--smooth-window` for other frame rates); offline locomotion
    only (HOI, dexterous and streaming teleoperation are unchanged).
- Tests: `tests/test_locomotion_postfilter.py` (no robot model or data; in the 3-OS CI) and an engine / CLI test in
  `tests/test_locomotion.py`.

## [0.1.9] - 2026-12-07

Final stabilization release of the `0.1.x` series (branched as `release/0.1` for long-term maintenance before `0.2.0` work). Every public CLI, Python API, robot/hand registry key, and `.npz` output schema remains 100% backward-compatible.

### Fixed & Improved

- **Offline locomotion smoothness, speed-limit safety & mirror-symmetric capsules (all 12 humanoids)**:
  - **LimX Dynamics Oli (`limx_oli`)**: added opt-in near-velocity-cap acceleration smoothing (`solver.cap_smooth_*`) while preserving the URDF `5.0 rad/s` hip/knee hardware limits — cutting near-cap pelvis jump p99 from **15.2 → 9.6 mm** (worst **35.0 → 20.7 mm**) on LAFAN1 — and restored the 6 hand-vs-hip self-collision pairs (100STYLE self-collision **1.00% → 0.017%**, `Chicken_BR` **76% → 0%**).
  - **Unitree H2 (`unitree_h2`)**: balanced foot `no_slip_weight` (`200 → 150`) to eliminate lift-off ankle snap (end-effector jerk ratio **1.55 → 1.18** on 100STYLE, **1.27 → 1.06** on LAFAN1).
  - **Mirror-symmetric collision capsules & uniform `penalty = 1e8`**: added opt-in `--mirror` / `--supplement-links` / `--shrink-mm-links` to `scripts/setup/fit_collision_capsules.py` and regenerated symmetric capsule sets across all 12 humanoids, slashing 100STYLE / LAFAN1 self-collision on Unitree G1 (**6.71% → 1.53%** / **0.63% → 0.10%**), AgiBot X2 (**2.82% → 0%** / **1.34% → 0.02%**), RoboParty RP1 (**1.72% → 0%** / **0.39% → 0%**), and AgiBot A3 (halved).
  - **Speed & joint-limit guards**: enforced `velocity_overrides <= URDF velocity` in the locomotion engine (lowering AgiBot A3 leg overrides to URDF bounds, speed-limit frames **0.036% → 0%**), added wrist speed caps on AgiBot X2, fixed Tien Kung shoulder lower-limit rounding, added hip/waist/elbow-yaw/wrist-yaw damping where missing, added `1e-6` rounding tolerance to `vel_limit_frac` in locomotion eval, and removed the unregistered `soma_to_agibot_a3_caltennis.json` preset.
- **Humanoid streaming teleoperation (`LocomotionTeleopRetargeter`)**:
  - **Systemic jerk & chatter reduction**: replaced the ineffective substep smoothing with frame-level velocity-change smoothing (`joint_accel_weight = 60.0`, `root_accel_weight = 2.0`) and null-space damping (`5e-4`). Across all 36 (12 robots × 3 modes) cells on LAFAN1, joint jerk RMS dropped in every cell (median **×0.70**, RoboParty RP1 `four_point` **4,040 → 762**) and total chatter runs/min fell **>15×** (**3,228 → 207**), keeping strict causality, determinism, cache size 1, and worst p99 latency **6.0 ms**.
  - **Geometry, sparse calibration & knee fixes**: fixed shoulder anchors on leg-only-scaled robots (`booster_t1`, `engineai_pm01`, `engineai_t800`) so `workspace_clamp` never anchors at the knees; fixed sparse-mode calibration under-scaling (`T1`/`PM01`/`T800`/`K1`/`N1` now within 2% of `full`); fixed RoboParty RP1 left-knee bend sign; added `booster_k1` to 6-substep `LOCOMOTION_SUBSTEPS`; and resolved `booster_k1`/`booster_t1` straight-knee lock in `full` mode.
- **Dexterous manipulation & hand streaming teleoperation (all 6 hands)**:
  - **Teleop bang-bang jitter eliminated**: added acceleration rows, fixed One-Euro `beta` unit scaling, and synced wrist orientation after rate-limiting — dropping GRAB `eyeglasses_wear_1` finger joint jerk from **4.64 / 5.25 / 2.90 / 1.31×** human to **1.13 / 0.91 / 1.15 / 0.98×** (bang-bang frames ≤ 0.8%, single-hand p99 **2.6–4.7 ms**).
  - **Teleop input & CLI fixes**: aligned MANO `flat_hand_mean` convention (fingertip offset **66–69 mm → 2.5–6.4 mm**), honored `--input-mode` on dataset clips, fixed `--dataset oakink2` crash, and raised a clear `ValueError` for offline-only `rp_hand`.
  - **Offline quality & limits**: re-clipped `interaction_mesh` output Savitzky-Golay filter to URDF joint limits (**0.00 mrad** overshoot on all 6 hands); fixed `linker_hand_l20` bimanual overlap (**0%**) and self-penetration (**7.23 → 2.12 mm**); calibrated physically feasible finger-finger self margins for abduction-free `rp_hand` (`2.5 mm`) and `linker_hand_o6` (`3.5 mm`); fixed `o_outer` seam-plane masking in convex-parts collision; capped palm hulls to 512 planes on L20/O6/RP Hand; and fixed `scripts/setup/derive_dex5.py` left-hand caps, `Roll_41L`, and zero-velocity metadata.
- **Whole-body HOI (all 5 robot-hand combinations)**:
  - **RoboParty RP1 + RP Hand (`roboparty_rp1_rp_hand`)**: now runs end-to-end across all three methods (`hand_first`, `hand_first_fast`, and `two_stage`) with zero crashes and zero non-finite frames — fixing arbitrary wrist joint order/sign in `hoi_robot.py`, coupled RP Hand followers in `two_stage`, inverted `left_knee_joint` sign in `leg_rows.py` and `eval/hoi.py`, right/left hand sphere mapping, root `base_link` weight, and table rows.
  - **`hand_first_fast` & `two_stage` improvements**: fixed narrow-phase self-collision witnesses, per-pass `v_max` scaling, forearm-hand masking, and re-derived clean collision pair lists; added `penalty = 1e8` for H2/RP1 HOI; and raised `two_stage` hand covering spheres from `48 → 96` (Unitree G1 `two_stage` jerk **24.8 → 23.0**, Contact@5/P2 **34.3 → 34.6**, G1 smoke6 `5/6` and H2 batch8 `5/8` preserved).
- **Assets, packaging, docs & `0.1.x` contract freeze**:
  - Pinned SHA-256 digests for all **31 vendor model files across all 16 asset groups** and made `scripts/setup/fetch_assets.py --check` fail non-zero on missing/changed files; resolved RoboParty license entries and documented upstream-unlicensed groups and `release/0.1` offline `--link-from` reuse in `docs/ASSETS.md`.
  - Fixed documented dexterous compare/render CLI paths, `--max-frames` rendering and exit codes, and `profile_hoi.py` core-tier detection.
  - Declared direct `pyyaml` / `pillow` dependencies, `frax == 0.2.0`, and upper bounds in `pyproject.toml`; added asset-free `0.1.x` contract tests (`tests/test_release_contracts.py`) and capsule tests (`tests/test_locomotion_capsules.py`) to 3-OS GitHub CI.

### Changed (names & hygiene; every old name still works, no output changes)

- **Two-stage HOI**: the module is `tasks/hoi/two_stage.py`, the class `TwoStagePipeline`, its settings
  `TwoStageConfig` / `TWO_STAGE_DEFAULTS` / `TWO_STAGE_TO_HAND_FIRST`. The development names
  (`tasks/hoi/pipeline_b.py`, `ArchBPipeline`, `ArchBConfig`, `ARCH_B_DEFAULTS`, `ARCH_B_TO_HAND_FIRST`) are
  aliases, and `--method arch_b` still runs it. The per-robot body overrides in the HOI robot configs are
  `two_stage_body`; configs that still say `arch_b_body` are read as before.
- **Robot configs**: every humanoid config names its free-text end-effector note `end_effectors_note`.
- **Teleop input filters**: the presets are described as robust, Kalman and hybrid (no setting changed).
- **Code hygiene**: `ruff check extreme_motion_retargeting/ scripts/ tests/` reports no finding (was 112;
  every `zip()` states `strict=`), every public function and class has a docstring, the tests follow
  `test_<package>_<module>` names (`test_human_soma.py`, `test_geometry_sphere_fit.py`,
  `test_hoi_two_stage_*.py`, `test_hoi_robot_grid.py`, `test_dexterous_surface_preset.py`) and the 0.1.7 HOI
  GIFs are `docs/media/hoi_two_stage_*.gif`.

## [0.1.8] - 2026-12-07

### Added & Improved

- **5 new humanoids (SOMA + SMPL-X offline locomotion & streaming teleop)**:
  - **EngineAI PM01 Edu** (`engineai_pm01`, 24 DoF) & **EngineAI T800** (`engineai_t800`, 25 DoF): SOMA LAFAN1 limb error **4.94° / 5.10°** (53 clips, 339,452 frames), **0% foot penetration**, **8,908 / 7,879 FPS** (4 cores); teleop **1.3–1.7 ms p50**.
  - **LimX Dynamics Oli** (`limx_oli`, 31 DoF): LAFAN1 **0% floor penetration**, **4.4° SOMA / 5.8° SMPL-X** limb error, **4,733 / 4,128 FPS** (4 cores); teleop **1.48–1.88 ms p50** (515–659 Hz); opt-in `evaluation.supplement_links` scores the foot's visual mesh.
  - **Fourier N1** (`fourier_n1`, 23 DoF): LAFAN1 **4.37° SOMA / 6.07° SMPL-X** limb error, **0% floor penetration**, **5,052–7,124 FPS** (4 cores); teleop **1.33–1.73 ms p50** with offset ball-hand targets.
  - **Booster T1** (`booster_t1`, 29 DoF): the trunk follows the human `spine1` instead of `spine2` (per-frame fidelity on SOMA LAFAN1 **33.9% → 70.0%**; on SMPL-X LAFAN1 / 100STYLE / BONES-SEED batches **78.5% / 15.8% / 0.4% → 83.5% / 79.6% / 81.5%**), symmetric self-collision capsule pairs, a pinned URDF SHA-256 check, and streaming teleop with 6 QP substeps (worst foot-corner floor penetration **4.2 mm → 0.2 mm**).
- **Streaming teleop on all 12 humanoids**: **RoboParty RP1** (`roboparty_rp1`, 28 DoF) joins `SHIPPED_LOCOMOTION_ROBOTS` (**1.53–1.91 ms p50**, **0% floor penetration**, **0% self-collision** in `full`, `five_point` and `four_point`). Every shipped humanoid now runs both offline locomotion and real-time streaming teleop.
- **LinkerBot Linker Hand L20 & O6** (`linker_hand_l20`, `linker_hand_o6`):
  - All 4 dexterous modes (`contact_surface`, `contact_surface_strict`, `interaction_mesh`, `contact_frax`), single-hand and bimanual (**0% hand-hand overlap**), plus object-mesh-free streaming teleop.
  - **L20** (16 actuated + 5 mimic joints; 22 DoF with the floating wrist): GRAB **156 FPS** single-hand / **195 FPS** bimanual; teleop pinch error **0.71 mm** at **281–344 Hz**.
  - **O6** (6 actuated + 5 mimic joints, fused two-segment fingers; 12 DoF with the floating wrist): GRAB **354 FPS** single-hand / **374 FPS** bimanual; teleop pinch error **1.80 mm** at **429–453 Hz**.
  - The dexterous teleop kernel now handles mimic-coupled, fused-segment and non-abducting fingers (SHARPA Wave and Dex5-1 output bit-identical), the Keypoints + Object mesh mode accepts a wrist keypoint on a frame fixed to the hand root, and `scripts/setup/derive_linker_hand.py` builds both hands' models with fingertip frames and convex collision hulls.

### Quick Usage

```bash
# robot models: fetch (pinned commits), then derive the Linker Hand L20 / O6 models
uv run python scripts/setup/fetch_assets.py --check
uv run python scripts/setup/derive_linker_hand.py

# offline locomotion on the new humanoids (SOMA / SMPL-X clips, 4 CPU devices)
uv run python scripts/retarget/locomotion.py --robot engineai_pm01 --motion <folder or .npz> --devices 4
uv run python scripts/retarget/locomotion.py --robot limx_oli --motion <folder or .npz> --devices 4

# streaming humanoid teleop: five trackers without a pelvis position, or hands + feet only
uv run python scripts/teleop/locomotion.py --synthetic --robot fourier_n1 --mode five_point --omit-root-pos
uv run python scripts/teleop/locomotion.py --synthetic --robot booster_t1 --mode four_point

# dexterous GRAB retargeting on the Linker Hands (Hand mesh + Object mesh), one or both hands
uv run python scripts/retarget/dexterous.py --robot linker_hand_l20 --hand-template subject --object-parts $GRAB_PARTS
uv run python scripts/retarget/dexterous.py --robot linker_hand_o6 --sides right left --hand-template subject --object-parts $GRAB_PARTS

# object-mesh-free 21-keypoint hand teleop, one or two hands
uv run python scripts/teleop/dexterous.py --synthetic --robot linker_hand_l20
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot linker_hand_o6
```

### Demos

#### Offline locomotion — Human (SOMA) → EngineAI PM01 / T800, LimX Oli, Fourier N1, Booster T1 (LAFAN1 dance & fight)

![Offline locomotion retargeting of LAFAN1 dance and fight clips from the SOMA human to EngineAI PM01, EngineAI T800, LimX Dynamics Oli, Fourier N1 and Booster T1](docs/media/humanoids_offline.gif)

#### Streaming teleop — five trackers, no pelvis position, on EngineAI PM01 / T800, LimX Oli, Fourier N1, Booster T1, RoboParty RP1

![Causal five-point streaming teleoperation (hands, feet and chest, no pelvis position) on six humanoids](docs/media/humanoids_teleop.gif)

#### Dexterous manipulation — Linker Hand L20 & O6 on GRAB (mug pass, bimanual binoculars)

![Human MANO hand vs Linker Hand L20 and O6 on GRAB mug pass and bimanual binoculars, palm and dorsal views](docs/media/linker_hand_grab.gif)

#### Hand teleop — object-mesh-free 21 keypoints on Linker Hand L20 & O6

![Object-mesh-free 21-keypoint streaming teleoperation on Linker Hand L20 and O6 (eyeglasses pinch)](docs/media/linker_hand_teleop.gif)

---

## [0.1.7] - 2026-12-06

### Added & Improved

- **Faster single-core whole-body HOI retargeting**:
  - Eliminated steady-state XLA recompilation (`compile_s: 55.5 s → 0.0 s`) and accelerated both the floating-hand and whole-body optimization stages (cached open-cavity/convex-part geometry, fused whole-trajectory smoothing, warm-started active sets, and gated tracking).
  - **Default HOI pipeline (`--method hand_first`)**: **141 FPS** solve-only (**1.9× faster solve**, **7.0× faster warm wall time** on a single CPU core) with **0 metric or gate regressions** on Unitree G1 `hoi_smoke6`.
  - **New Fast HOI preset (`--method hand_first_fast`)**: **280 FPS** solve-only (**3.7× faster solve**, **13.4× faster warm wall time** on a single CPU core) while passing **all 49 core metrics** within 5% and **0 gate regressions** (`Contact@5/P2 34.5%`, `hand-hand max 1.29 mm`).
- **New two-stage whole-body HOI solver (`--method two_stage`)**:
  - A lean two-stage pipeline: a wrist-feasible floating-hand planner (`HandStage`) → a finger-free whole-body solver (`BodySolver`) that treats held objects as rigid links attached to the grasping hand → a Gaussian-smoothed fingers-only refit at the achieved palms.
  - **Major quality & speed gains on Unitree H2**: raises all-gate clip pass rate on `hoi_h2_batch8` from **1/8 → 5/8** at **358 FPS** (**4.2× faster solve**), cutting wrist out-of-range frames from **14.0% → 1.0%** and worst hand-object penetration from **15.1 mm → 3.8 mm**. On Unitree G1 `hoi_smoke6`, runs at **252 FPS** (**2.3× faster solve**, **8.6× faster wall time**, 0 gate regressions).
- **Single-core HOI profiling harness (`scripts/tools/profile_hoi.py`)**: pinned single-core timing, automatic `--enforce-budget` regression checks, and wrist-reachability diagnostics.

### Quick Usage

```bash
# Faster default HOI retargeting (141 FPS on 1 CPU core)
uv run python scripts/retarget/hoi.py --robot unitree_g1_sharpa_wave --clips hoi_smoke6 --object-parts $GRAB_PARTS

# Fast preset (280 FPS on 1 CPU core, 49/49 core metrics passing)
uv run python scripts/retarget/hoi.py --method hand_first_fast --robot unitree_g1_sharpa_wave --clips hoi_smoke6 --object-parts $GRAB_PARTS

# New two-stage HOI solver (recommended for Unitree H2 wrist reachability, 358 FPS)
uv run python scripts/retarget/hoi.py --method two_stage --robot unitree_h2_sharpa_wave --clips hoi_h2_batch8 --object-parts $GRAB_PARTS
```

### Demos (v0.1.6 vs v0.1.7 Two-Stage HOI)

#### Unitree H2 + SHARPA Wave — Mug Pass (worst hand-object penetration: 15.1 mm → 2.3 mm)

![Unitree H2 HOI comparison on mug pass: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_two_stage_h2_mug.gif)

#### Unitree H2 + SHARPA Wave — Bimanual Toothpaste Squeeze (worst penetration: 12.1 mm → 3.0 mm)

![Unitree H2 HOI comparison on bimanual toothpaste squeeze: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_two_stage_h2_toothpaste.gif)

#### Unitree G1 + SHARPA Wave — Articulated Bimanual Scissors (252 FPS on 1 CPU core)

![Unitree G1 HOI comparison on articulated bimanual scissors: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_two_stage_g1_scissors.gif)

---

## [0.1.6] - 2026-12-05

### Added

- **Streaming online teleoperation (`extreme_motion_retargeting.tasks.teleop`)** — strictly causal, frame-by-frame CPU float64 retargeting with zero JIT recompilation after `warmup()` (~1.6–2.4 ms p50 per step, >370 Hz):
  - **Humanoid locomotion teleop (`LocomotionTeleopRetargeter`, `scripts/teleop/locomotion.py`)** across 6 shipped humanoids (`unitree_g1`, `unitree_h2`, `tienkung`, `agibot_x2`, `agibot_a3`, `booster_k1`) in three streaming modes:
    - `full` (`FullBodyFrame`): full SOMA / SMPL-X skeleton stream.
    - `five_point` (`FivePointFrame`): hands, feet, chest, and pelvis rotation (optional `root_pos`).
    - `four_point` (`FourPointFrame`): hands and feet only (no chest or pelvis tracker; causal pelvis yaw & height inference).
  - **Object-mesh-free dexterous hand teleop (`DexterousTeleopRetargeter`, `scripts/teleop/dexterous.py`)** for `sharpa_wave` (22 DoF) and `unitree_dex5` (20 DoF): 21 keypoints or MANO hand input only (no object mesh or object pose), single-hand or bimanual with hand-to-hand collision avoidance, DexPilot-style proximity-gated pinch preservation, pad-normal alignment, and bone-direction curling.
  - **Opt-in frontend sensor-noise filters** (off by default; bit-identical default output):
    - **Hybrid presets (`HYBRID_LOCOMOTION_INPUT_FILTER`, `HYBRID_DEXTEROUS_INPUT_FILTER`)**: innovation-adaptive constant-velocity SE(3) Kalman filter (`CausalCVKalmanFilter`, `CausalSO3ESKF`, `CausalSE3KalmanFilter`) paired with soft stationary deadzones and palm-local keypoint filtering.
    - **Robust One-Euro presets (`ROBUST_LOCOMOTION_INPUT_FILTER`, `ROBUST_DEXTEROUS_INPUT_FILTER`)**: isotropic 3D-speed One-Euro filter, causal position spike gate (`CausalPositionGate`), soft deadzones, and palm-local keypoint filtering.
  - **Online API & safety hardening**: isotropic Euclidean wrist translation speed cap (`vel_cap_wrist_m_s`), geodesic SLERP wrist angular velocity cap (`vel_cap_wrist_rad_s`), `dt`-scaled jump detection & teleport recovery (fixing Dex5-1 90° wrist teleport recovery), bounded latency ring buffer, monotonic timestamp handling, single-frame online calibration, and `docs/TELEOP.md`.

### Demos

#### Humanoid streaming teleoperation (Unitree G1 — Full-Body vs Five-Point vs Pure Four-Point)

![Humanoid streaming teleoperation on Unitree G1 comparing full-body, five-point, and pure four-point modes](docs/media/teleop_locomotion.gif)

#### Dexterous hand streaming teleoperation (SHARPA Wave & Unitree Dex5-1 — Free-Space 21 Keypoints)

![Free-space streaming dexterous hand teleoperation on SHARPA Wave and Unitree Dex5-1](docs/media/teleop_dexterous_freespace.gif)

#### Bimanual dexterous hand streaming teleoperation (SHARPA Wave — Free-Space 21 Keypoints, No Object Mesh)

![Bimanual free-space streaming dexterous hand teleoperation on SHARPA Wave with hand-to-hand clearance](docs/media/teleop_dexterous_bimanual.gif)

---

## [0.1.5] - 2026-12-05

- Full-stack support for **RoboParty RP1** (locomotion 28 DoF), **RP Hand** (DH116S, 6 actuated + 5 vendor quadratic coupled joints), and **RP1 + RP Hand** whole-body HOI.

## [0.1.4] - 2026-12-05

- Dexterous manipulation for **Wuji Hand 2.2** (20 DoF) and simulator-aligned convex-parts collision projection.

## [0.1.3] - 2026-12-05

- Cross-platform support for Linux, macOS (Apple Silicon), and Windows (x86_64), with `scripts/setup/check_env.py` and 3-OS CI.

## [0.1.2] - 2026-12-04

- Locomotion for **AgiBot Expedition A3** (31 DoF) and opt-in monocular input corrector for CalTennis.

## [0.1.1] - 2026-12-04

- Locomotion for **X-Humanoid Tien Kung 3.0**, **AgiBot Lingxi X2 Ultra**, and **Booster K1**.

## [0.1.0] - 2026-12-02

- Initial code release: locomotion, dexterous, and HOI retargeting, evaluation, and benchmark splits.
