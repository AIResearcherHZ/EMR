# Changelog

All notable changes to EMR are documented in this file.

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
