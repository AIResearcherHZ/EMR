# Changelog

All notable changes to EMR are documented in this file.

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

![Offline locomotion retargeting of LAFAN1 dance and fight clips from the SOMA human to EngineAI PM01, EngineAI T800, LimX Dynamics Oli, Fourier N1 and Booster T1](docs/media/v018_humanoids_offline.gif)

#### Streaming teleop — five trackers, no pelvis position, on EngineAI PM01 / T800, LimX Oli, Fourier N1, Booster T1, RoboParty RP1

![Causal five-point streaming teleoperation (hands, feet and chest, no pelvis position) on six humanoids](docs/media/v018_humanoids_teleop.gif)

#### Dexterous manipulation — Linker Hand L20 & O6 on GRAB (mug pass, bimanual binoculars)

![Human MANO hand vs Linker Hand L20 and O6 on GRAB mug pass and bimanual binoculars, palm and dorsal views](docs/media/v018_linker_hand_grab.gif)

#### Hand teleop — object-mesh-free 21 keypoints on Linker Hand L20 & O6

![Object-mesh-free 21-keypoint streaming teleoperation on Linker Hand L20 and O6 (eyeglasses pinch)](docs/media/v018_linker_hand_teleop.gif)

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

![Unitree H2 HOI comparison on mug pass: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_arch_b_h2_mug.gif)

#### Unitree H2 + SHARPA Wave — Bimanual Toothpaste Squeeze (worst penetration: 12.1 mm → 3.0 mm)

![Unitree H2 HOI comparison on bimanual toothpaste squeeze: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_arch_b_h2_toothpaste.gif)

#### Unitree G1 + SHARPA Wave — Articulated Bimanual Scissors (252 FPS on 1 CPU core)

![Unitree G1 HOI comparison on articulated bimanual scissors: human vs v0.1.6 vs v0.1.7 two-stage solver](docs/media/hoi_arch_b_g1_scissors.gif)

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
