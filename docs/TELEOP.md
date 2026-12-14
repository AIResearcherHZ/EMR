# Streaming Teleoperation & Anchor 1 Sim-Deploy

EMR ships two causal, CPU-only streaming pipelines (zero look-ahead):

1. **Archon Robotics Anchor 1 (`emr.tasks.teleop.anchor1`)**: zero-IK 50 Hz sparse `H'_5` streaming (ZMQ Protocol v5) + dual-thread BrainCo Revo2 hands + L1/L2/L3 unknown-skeleton calibration + pure-Python CPU MuJoCo Sim-Deploy.
2. **Kinematic Teleop (`LocomotionTeleopRetargeter`, `DexterousTeleopRetargeter`)**: online joint-space SQP for **14 humanoids** and **6 dexterous hands** (object-mesh-free).

---

## Quickstart (run in 30 seconds)

```bash
# Kinematic teleop smoke tests (no external dataset needed)
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5

# Anchor 1 Sim-Deploy setup + calibration + live MuJoCo viewer
uv sync --python 3.11 --extra vis --extra sim-deploy
uv run python scripts/setup/fetch_anchor1.py
uv run python scripts/teleop/calibrate_operator.py --synthetic --mode l3 --out outputs/teleop/operator_scaler.json
uv run python scripts/teleop/anchor1_sim.py --synthetic --duration 4 --show-ghost --viewer
```

---

## Archon Anchor 1: Calibration -> Sim-Deploy -> Custom Device

<table>
  <tr>
    <td><img src="media/anchor1_sim_locomotion.gif" width="100%" alt="Anchor 1 MuJoCo Sim-Deploy locomotion with H' reference ghost"></td>
    <td><img src="media/anchor1_sim_grab_hands.gif" width="100%" alt="Anchor 1 dual-thread G1 + BrainCo Revo2 hand teleop with PiP and ghost"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>LAFAN1 SOMA (50 Hz / 200 Hz PD)</b>: EMR 0.3 ms + ONNX 5.0 ms + translucent <code>H'</code> ghost.</sub></td>
    <td align="center"><sub><b>GRAB SMPL-X + Dual-Thread Revo2</b>: Body 0.5 ms + Async Hand 4.9 ms + occlusion-free PiP.</sub></td>
  </tr>
</table>

> **Hardware boundary**: EMR covers calibration, retargeting, ZMQ Protocol-v5, and CPU MuJoCo Sim-Deploy only — **no** Unitree SDK2 / CycloneDDS, Revo2 serial/CAN, TensorRT, or vendor XR SDKs. For physical Unitree G1 deployment, feed the exact same ZMQ stream into [ArchonRobotics/anchor](https://github.com/ArchonRobotics/anchor).

### Step 1 — Calibrate any unknown human skeleton (`scripts/teleop/calibrate_operator.py`)

No manual bone lengths or strict T-pose needed. Perform 3 natural motions (~12 s: **walk 2 steps -> open arms wide & circle -> reach forward 1 s**). Auto-detects sensor level, normalizes Y-up -> Z-up, rejects left-handed frames, and saves an unversioned `operator_scaler.json`:

| Level | Input | Method | Error (145–199 cm) |
|---|---|---|---:|
| **L1** | 14+ joints w/ rotations (`FullBodyFrame`, presets: SOMA, SMPL-X, OpenXR, Xsens, OptiTrack, Mixamo, or `--joint-map`) | `median_t(R_parent^T Δp)` + optional strap `R_offset` | **0.00%** arm/leg, `0.0 mm` $H'_5$ |
| **L2** | 14+ joint 3D positions only | Pairwise median bone lengths + standing height | **0.03–0.54%** arm/leg |
| **L3** | 5-point VR-only (`Anchor5Frame`: Hips + 2 Wrists + 2 Feet) | Upright outer-envelope reach + observability gate (`half_span / pelvis_h >= 0.55`) + soft reach clamp | **2.6–3.4%** arm (`12–16 mm` on G1) |

```bash
uv run python scripts/teleop/calibrate_operator.py --lafan1 walk1_subject1 --blind --out outputs/teleop/operator_scaler.json
uv run python scripts/teleop/calibrate_operator.py --zmq-sub tcp://127.0.0.1:5556 --duration 12 --strict-observability --out outputs/teleop/operator_scaler.json
```

### Step 2 — Run CPU MuJoCo Sim-Deploy (`scripts/teleop/anchor1_sim.py`)

```bash
# Live ZMQ device stream (auto STAND_HOLD -> 200 ms BLEND_IN -> TELEOP -> timeout fallback)
uv run python scripts/teleop/anchor1_sim.py --zmq-sub tcp://127.0.0.1:5556 --frame relocate --viewer --show-ghost

# Standalone replay to MP4 (add --with-revo2 --async-hands --hand-pip for dual-thread Revo2 fingers)
uv run python scripts/teleop/anchor1_sim.py --lafan1 walk1_subject1 --duration 8 --show-ghost --video outputs/teleop/g1_walk.mp4
uv run python scripts/teleop/anchor1_sim.py --grab s1/mug_drink_1.npz --with-revo2 --async-hands --show-ghost --hand-pip --video outputs/teleop/g1_mug.mp4
```

<sub>Articulated 22-joint Revo2 fingers load automatically if you ran `fetch_assets.py --groups brainco_revo2 && derive_revo2.py`; otherwise static hands are used. Offline `hprime.npz` export: `scripts/teleop/anchor1.py --help`.</sub>

### Step 3 — Connect your own VR / mocap SDK (~20 lines)

Convert your SDK poses to `Anchor5Frame` (or `FullBodyFrame`) + optional `HandTeleopFrame`, feed `Anchor1WholeBodyTeleop(async_hands=True)`, and publish over ZMQ:

```python
from emr.tasks.teleop import (
    Anchor1SparseTeleop, Anchor1WholeBodyTeleop, Anchor1ZMQPublisher,
    Anchor5Frame, HandTeleopFrame, Pose,
)

pub = Anchor1ZMQPublisher(port=5556, topic="pose")
body = Anchor1SparseTeleop.from_scaler_json("outputs/teleop/operator_scaler.json", denoise="kalman", publisher=pub)
with Anchor1WholeBodyTeleop(body, enable_hands=True, async_hands=True) as teleop:
    teleop.warmup()  # ~1.2 s one-time JAX hand compile on background thread
    while running:
        hips, lh, rh, lf, rf, left_kp21, right_kp21, ts = read_my_device()
        frame = Anchor5Frame(
            root=Pose(hips.pos, hips.quat_wxyz),
            left_hand=Pose(lh.pos, lh.quat_wxyz), right_hand=Pose(rh.pos, rh.quat_wxyz),
            left_foot=Pose(lf.pos, lf.quat_wxyz), right_foot=Pose(rf.pos, rf.quat_wxyz),
            timestamp=ts,
        )
        l_hand = HandTeleopFrame(side="left", input_mode="keypoints", keypoints_21=left_kp21, timestamp=ts)
        r_hand = HandTeleopFrame(side="right", input_mode="keypoints", keypoints_21=right_kp21, timestamp=ts)
        teleop.step(frame, right_hand=r_hand, left_hand=l_hand)  # emits Protocol-v5 window
```

---

## Kinematic Teleop (14 humanoids & 6 hands)

| Task | Supported `--robot` | Modes / Inputs | CLI |
|---|---|---|---|
| **Humanoid** | `unitree_g1`, `unitree_h2`, `unitree_r1`, `unitree_r1_air`, `tienkung`, `agibot_x2`, `agibot_a3`, `booster_k1`, `booster_t1`, `roboparty_rp1`, `limx_oli`, `fourier_n1`, `engineai_pm01`, `engineai_t800` | `full` (`FullBodyFrame`), `five_point` (`FivePointFrame`, optional `root_pos=None`), `four_point` (`FourPointFrame`, hands+feet only), `anchor5` (`Anchor5Frame`) | `scripts/teleop/locomotion.py` |
| **Hand** | `sharpa_wave`, `unitree_dex5`, `linker_hand_l20`, `linker_hand_o6`, `brainco_revo2`, `rp_hand` (`wuji_hand2` is offline-only) | 21 keypoints (`input_mode="keypoints"`) or MANO (`input_mode="mano"`), `--bimanual` | `scripts/teleop/dexterous.py` |

### Noisy-tracker filter presets (opt-in)

Pass `**HYBRID_*` (adaptive SE(3) Kalman + deadzone, recommended for noisy VR/vision streams) or `**ROBUST_*` (isotropic One-Euro + spike gate):

```python
from emr.tasks.teleop import (
    HYBRID_DEXTEROUS_INPUT_FILTER, HYBRID_LOCOMOTION_INPUT_FILTER,
    DexterousTeleopRetargeter, LocomotionTeleopRetargeter,
)

body = LocomotionTeleopRetargeter("unitree_g1", mode="five_point", **HYBRID_LOCOMOTION_INPUT_FILTER)
body.calibrate_from_frame(standing_frame, floor_z=0.0)
body.warmup()
step = body.step(frame, dt=1 / 60)

hand = DexterousTeleopRetargeter("sharpa_wave", bimanual=True, **HYBRID_DEXTEROUS_INPUT_FILTER)
hand.calibrate(standing_hand)
hand.warmup()
hstep = hand.step_bimanual(right_frame, left_frame, dt=1 / 60)
```

---

## Benchmarks & Known Limits

| Pipeline | CPU latency (1 thread) | Tracking accuracy | Stability |
|---|---:|---|---|
| **Anchor 1 Sim-Deploy** (LAFAN1 SOMA, 50 Hz) | EMR `0.3 ms` + ONNX `5.0 ms` (`~5.3 ms/tick`) | Wrist `11.8–29.0 mm` / `2.4°–6.0°`; frontend rot `0.000°` | 0 falls, 0 torque sat (8/8 clips) |
| **Anchor 1 + Async Revo2** (GRAB, 50 Hz) | Body `0.5 ms` + Hand thread `4.9 ms` (`1.2 s` compile) | Wrist `2.3°–3.8°`; 145–199 cm blind cal matches Oracle `< 0.1 mm` | 0 drops, 0 falls |
| **Kinematic G1** (`full` / `five_point`, 30 Hz) | `1.6–2.1 ms` p50 (`2.0–3.6 ms` p99) | Hands `31–101 mm`, feet `18–38 mm` (LAFAN1) | 0 floor pen |
| **Kinematic Hands** (`sharpa_wave` / `unitree_dex5`, 60 Hz) | `1.7–1.8 ms` 1-hand / `3.5–3.7 ms` 2-hand p50 | GRAB contact `8.5–11.6 mm`, pinch `2.9–4.2 mm` | Object-mesh-free |

<details>
<summary>Known limitations & implementation notes</summary>

- **High-rate teleop (90–120 Hz)**: raise `joint_accel_limit` (default `400 rad/s²`, e.g. to `800`) to avoid lag on fast wrist swings.
- **Four-point mode**: assumes an upright pelvis prior; deep crouches/prone poses are outside its kinematic scope.
- **Crossed arms (G1)**: self-collision capsules stop hands ~165 mm short; torso/shoulder capsules slightly under-fit meshes.
- **Bimanual left-hand mirror (`rp_hand`, `brainco_revo2`)**: left hand solves via mirrored right-hand kernel (vendor CAD asymmetry up to 2.8 mm / 1.4 mm); leave extra `bimanual_clearance_mm` near tight contacts.
- **Module layout**: `src/emr/tasks/teleop/anchor1/{common,calibration,protocol,archive,runtime,sim}.py`; all config fields and defaults live in `src/emr/tasks/teleop/config.py` and `--help`.

</details>
