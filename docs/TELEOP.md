# Streaming teleoperation

`emr.tasks.teleop` holds two causal, frame-by-frame retargeters: `LocomotionTeleopRetargeter`
for whole-body humanoid teleoperation and `DexterousTeleopRetargeter` for robot hands. Both run in float64 on the CPU.
Each compiles its fixed-shape `jax.jit` kernels in `warmup()` and does not recompile while streaming.

## Supported robots

| Task | `--robot` | DoF | Notes |
|---|---|---:|---|
| Locomotion | `unitree_g1` | 29 | 6-DoF wrists and ankles |
| Locomotion | `unitree_h2` | 31 | 7-DoF arms |
| Locomotion | `tienkung` | 31 | X-Humanoid Tien Kung 3.0 |
| Locomotion | `agibot_x2` | 31 | AgiBot Lingxi X2 Ultra |
| Locomotion | `agibot_a3` | 31 | AgiBot Expedition A3 |
| Locomotion | `booster_k1` | 22 | 4-DoF arms, hand targets on offset forearm frames; 6 QP substeps |
| Locomotion | `booster_t1` | 29 | 7-DoF arms; trunk root turned with the human lower spine (single waist yaw); 6 QP substeps |
| Locomotion | `roboparty_rp1` | 28 | RoboParty RP1, 7-DoF arms, 2-DoF waist (roll, yaw) |
| Locomotion | `limx_oli` | 31 | LimX Dynamics Oli (HU_D04_01), 7-DoF arms |
| Locomotion | `fourier_n1` | 23 | 5-DoF arms (one wrist yaw mid-forearm, ball hands), hand targets at the ball hands |
| Locomotion | `engineai_pm01` | 24 | EngineAI PM01 Edu, 5-DoF arms without wrists, hand targets on offset forearm frames |
| Locomotion | `engineai_t800` | 25 | EngineAI T800, 5-DoF arms without wrists, hand targets on offset forearm frames |
| Locomotion | `unitree_r1` | 26 | Unitree R1, 5-DoF arms (roll-only wrist), position-only hand targets on the wrist links; 2-DoF waist (roll, yaw), head held at 0 |
| Locomotion | `unitree_r1_air` | 20 | Unitree R1 Air, 4-DoF arms (no wrist), hand targets at the wrist point of the forearm-and-hand links; no waist (the pelvis follows the human spine), no head joints |
| Dexterous | `sharpa_wave` | 22 | One hand or two hands |
| Dexterous | `unitree_dex5` | 20 | One hand or two hands, `LEFT_NEGATED_JOINTS` handled automatically |
| Dexterous | `linker_hand_l20` | 16 (+5 mimic) | LinkerBot Linker Hand L20, one hand or two hands |
| Dexterous | `linker_hand_o6` | 6 (+5 mimic) | LinkerBot Linker Hand O6, one hand or two hands |
| Dexterous | `brainco_revo2` | 6 (+5 mimic) | BrainCo Revo2, one hand or two hands |
| Dexterous | `rp_hand` | 6 (+5 coupled) | RoboParty RP Hand (DH116S), quadratic follower couplings, one hand or two hands |

Wuji Hand 2.2 (`wuji_hand2`) is offline only: the offline
dexterous retargeter (`scripts/retarget/dexterous.py`) supports it, and it has a 21-keypoint spec
(`HAND_KEYPOINT_SPECS`), but its streaming accuracy and latency have not been measured, so it is not
in `SHIPPED_DEXTEROUS_ROBOTS` and `scripts/teleop/dexterous.py --robot` does not accept it.

## Causality

The output at frame `t` depends only on the one-time calibration and the inputs of frames `0..t`. The offline
whole-clip steps (`smooth_poses`, Savitzky-Golay windows, trajectory polish, contact look-ahead, median bone lengths
over the clip) are replaced by causal filters in `filters.py`:

- `OneEuroFilter` filters 3D positions with a speed-adaptive cutoff frequency (with opt-in `isotropic=True` and soft `deadzone`).
- `CausalSO3Filter` filters orientations on $SO(3)$ with hemisphere-aligned geodesic steps (and opt-in `deadzone_rad`).
- `CausalPoseFilter` combines the two for `Pose` streams.
- `CausalPositionGate` rejects impulsive tracker position spikes before the One-Euro derivative.
- `CausalCVKalmanFilter`, `CausalSO3ESKF` and `CausalSE3KalmanFilter` are the opt-in adaptive Kalman alternative (`input_kalman`): constant-velocity tracking on $\mathbb{R}^3$ and $SO(3)$ with innovation-adaptive process noise, Mahalanobis/flip joint gating, coasting, re-sync, and optional output deadzones.
- `CausalJointLimiter` bounds joint position, speed and acceleration per step (with `isotropic=True` for Euclidean 3D speed caps).

## Humanoid teleoperation (`LocomotionTeleopRetargeter`)

The retargeter takes a `FullBodyFrame` (`mode="full"`, SOMA or SMPL-X joint poses), a `FivePointFrame`
(`mode="five_point"`: both hands, both feet, chest pose and pelvis rotation; the pelvis position `root_pos` may be
`None`), a `FourPointFrame` (`mode="four_point"`: both hands and both feet only, with no chest or pelvis tracker;
`root_rot` and `root_pos` both default to `None` and are inferred causally), or an `Anchor5Frame`
(`mode="anchor5"`: Anchor 1's 5 sparse poses — pelvis, both wrists, and both ankles, with no chest tracker).
`LocomotionTeleopConfig.from_robot(robot, mode=..., human_model=...)` derives the
configuration from the robot's offline `LocomotionConfig`.

Each frame passes a rotation gate and One-Euro filters, is scaled by the calibration and then solved by
`substeps=3` QP substeps (`booster_t1`, `booster_k1`: 6, `LOCOMOTION_SUBSTEPS`). Each substep integrates the whole frame interval
with that share of the joint speed bound.

### Differences from the offline `LocomotionRetargeter`

1. **Stronger end-effector tasks.** Offline configs weight the wrists at 10 against shoulder rotation weights of 50
   and shoulder damping of 1000. Teleop sets `ee_pos_weight=200.0` (`foot_pos_weight` defaults to `2 * ee_pos_weight`
   in `full` mode and `ee_pos_weight` in sparse modes) and `ee_rot_weight=80.0` for hands and feet,
   `chest_rot_weight=60.0`, scales arm/chest limb weights by `limb_rot_weight_scale=0.25` and leg limb weights by
   `leg_limb_rot_weight_scale=1.5`, and scales wrist and ankle damping by `ee_damping_scale=0.2`. The root position
   weight is `max(offline weight, ee_pos_weight)` unless `root_pos_weight` is set.
2. **Task gain.** `gain=None` (the default) closes 95 % of the task error per frame, `0.95 / dt`, at any frame rate.
   A number caps the gain.
3. **Offset hand frames.** A humanoid whose offline config tracks no hand frame (`booster_k1`, `engineai_pm01`,
   `engineai_t800` and `unitree_r1_air`, which have no wrist links, and `fourier_n1`, whose one wrist joint sits
   mid-forearm) gets
   position-only `TeleopFrameSpec` hand targets on the end effector's parent link at the robot config's end-effector
   `local_offset`. A humanoid whose only wrist joint is a roll (`unitree_r1`) tracks the human wrist position on its
   wrist link without the hand rotation offline, and teleop keeps that frame as a position-only hand target.
4. **Null-space posture.** `NullspacePostureTask` pulls the actuated joints toward a posture
   (`posture_weight=8.0`, `posture_gain=20.0`) through each arm's null-space projector
   $P_{\text{null}}(q) = I - J_{\text{ee}}^T (J_{\text{ee}} J_{\text{ee}}^T + \mu I)^{-1} J_{\text{ee}}$, so the
   posture term does not pull against hand and foot tracking.
5. **Workspace clamp.** `workspace_clamp=True` projects each hand target onto a ball of 0.985 times the arm length
   around the shoulder, so the pelvis does not lean to chase a target out of reach.
6. **Pelvis without `root_pos` (and without `root_rot` in `four_point`).** When `FivePointFrame.root_pos` is `None`,
   the feet are placed from the calibrated floor and the hands are placed from the chest tracker. The pelvis target is
   the scaled chest position minus the calibrated spine offset, bent along the arc between the pelvis and chest
   rotations. It is kept at least a quarter leg length above the lower foot, and each hip is kept within 0.995 leg
   lengths of its foot while that foot is on the ground. The root position weight is scaled by 0.85 in this case. In
   `four_point` mode (no chest or pelvis tracker), `root_rot=None` infers an upright pelvis yaw causally from the
   horizontal foot forward axes (weighting the lower stance foot higher) blended smoothly with uncrossed hand
   separation, while `NullspacePostureTask` regularizes waist joints toward upright neutral. When `root_pos` is also
   `None`, the pelvis prior is centered horizontally over the feet at standing hip height above the lower foot
   (yielding downward if both hands drop below standing arm reach and clamped to the same 0.995 leg-length reach),
   with its position weight scaled by 0.75.

### Online robustness settings

| Field | Default | What it does |
|---|---|---|
| `max_step_dt` | `0.1` s | A timestamp gap is integrated over at most this interval, not as one long step. |
| `joint_accel_limit` | `400.0` rad/s² | Soft band on the frame-to-frame joint acceleration. It yields to joint-limit and collision rows. `None` turns it off. |
| `joint_accel_penalty` | `1e5` | Relaxation penalty of that band at 30 Hz. It is scaled by `1 / (30 dt)`, so the bound holds at any frame rate. |
| `joint_accel_weight` | `60.0` | Cost on the frame-level change of joint velocity between frames (scaled by `30 dt` below 30 Hz). |
| `root_accel_weight` | `2.0` | Cost on the frame-level change of root velocity between frames. |
| `self_collision_margin` | `0.01` m | Capsule self-collision clearance for teleop. `None` uses the locomotion config's 2 mm. |
| `input_rot_gate_rad`, `input_gate_hold_s` | `1.5` rad, `0.5` s | A tracked rotation that jumps more than 1.5 rad from its last accepted value (a tracker flip) is held for up to 0.5 s, then accepted. `None` turns the gate off. |
| `input_pos_min_cutoff_hz`, `input_pos_beta` | `1.8` Hz, `25.0` | One-Euro filter on tracked positions. |
| `input_rot_min_cutoff_hz`, `input_rot_beta` | `1.8` Hz, `10.0` | One-Euro filter on tracked rotations. |
| `input_d_cutoff_hz` | `10.0` Hz | Cutoff of the One-Euro speed estimate. |
| `input_foot_rot_min_cutoff_hz`, `input_foot_rot_beta` | `4.0` Hz, `0.0` | Own One-Euro SO(3) filter on the two foot trackers' orientation, so a toe that flattens or lifts within a frame or two does not flick the robot foot. RoboParty RP1 keeps the general filter (`LOCOMOTION_FOOT_ROT_CUTOFF_HZ`); `None` turns it off. |
| `root_z_weight_scale` | `1.0` | Multiplies the pelvis position weight along the vertical only. 5 halves the knee dips of overhead reaches in the sparse modes but adds jerk in fast moves. |
| `hip_gimbal_margin_deg` | `10.0` ° | The hip roll keeps this far from the roll where the hip pitch and yaw axes line up (±90° on G1, ±60° on H2, ±65° on LimX Oli), so a fast side kick cannot leave the leg on its twisted solution. `None` gives the full joint range. |
| `input_pos_isotropic`, `input_pos_gate_m`, `input_pos_deadzone_m`, `input_rot_deadzone_rad` | off / `None` | Opt-in robust-filter upgrades for noisy trackers (see `ROBUST_LOCOMOTION_INPUT_FILTER`). |
| `input_kalman` | `None` | Opt-in adaptive SE(3) Kalman filter (`SE3KalmanParams()`), replacing One-Euro and the rotation gate; combines with soft deadzones in `HYBRID_LOCOMOTION_INPUT_FILTER`. |

The floor and self-collision barrier rows are scaled by `min(1, 1 / (gain dt))`, and the joint-limit gain is capped at
`1 / dt`. A long frame interval (a 20 Hz stream or a dropout) therefore cannot step the body through the floor or
through a limb.

### Calibration

- `calibrate_from_motion(motion)` uses the rest pose of a `HumanMotion` clip: chain lengths, the floor and the hip
  center.
- `calibrate_from_frame(frame, floor_z=...)` uses one standing frame. A `FullBodyFrame` gives the chain lengths and
  the hip center directly. A `FivePointFrame` gives only the chest height above the lower ankle. A `FourPointFrame`
  uses `root_pos` height above the lower ankle when provided, or estimates standing root height from hand height and
  hand span (`left_hand` to `right_hand`). The leg and arm chain lengths then follow from per-body-model ratios:

  | Body model | Hip-center height / chest height | Leg plus arm chain length / chest height |
  |---|---:|---:|
  | SOMA | 0.754 | 1.724 |
  | SMPL-X | 0.670 | 1.588 |

  The ratios are means over LAFAN1, 100STYLE and BONES-SEED rest poses; the datasets differ by at most 2 %. Other
  body models use the SMPL-X values.

`CalibrationData.root_to_hip_center` is the human hip center relative to the root joint, in the root joint's frame.
Calibration fills it when the calibration input has a root position. `None` uses the robot's own pelvis-to-hip-center
offset.

## Dexterous hand teleoperation (`DexterousTeleopRetargeter`)

The retargeter is strictly **object-mesh-free** (real teleoperation has no 3D object mesh or object pose): it takes
`HandTeleopFrame` inputs with 21 keypoints (`input_mode="keypoints"`) or MANO hand parameters
(`input_mode="mano"`: `mano_pose` with optional `mano_betas`, `mano_trans` or mesh `vertices`).
`DexterousTeleopConfig.from_robot(robot, side=..., bimanual=...)` derives the configuration from the robot's offline
dexterous task config.

1. **Pads.** With a MANO mesh the finger pads come from the mesh. With keypoints each pad centre is synthesized as
   `0.5 (tip + dip) + 0.42 L n`, where `L` is the distal phalanx length and `n` the palmar normal, because a keypoint
   fingertip is the nail end, 7-16 mm from the palmar pad.
2. **Scale.** `calibrate(frames)` sets one hand scale from the middle-finger ray and one scale per finger, from the
   knuckle to the keypoint tip. Without `calibrate`, the kernel keeps a running estimate.
3. **Initialization and warm start.** The kernel computes a closed-form prior each frame: wrist pose from the palm
   frame, finger flexion and abduction angles, and the thumb from `ThumbAffineMap`. Frame 0 and cold restarts start
   from the prior and run `first_frame_iters=20` SQP steps. Other frames start from the previous solution moved by
   the change of the prior and run `sqp_iters=6` steps. A cold restart happens on raw or prior wrist jumps scaled by
   `dt` (`max(0.04, 3.0 * dt)` m or `max(0.85, 22.0 * dt)` rad) or a joint change > 1 rad within one frame; in free
   space a large wrist teleport slews smoothly at `vel_cap_wrist_m_s` so the fingers do not stretch across space.
4. **Pinch.** For each thumb-finger pair, a smooth gate turns on below `pinch_activate_m=0.060` m and reaches full
   weight at `min(15 mm, pinch_activate_m / 2)`. The gated rows (`pinch_weight=80.0`) drive the robot's
   thumb-to-finger pad vector to the human one, whatever the finger length ratios. When the keypoint tips are closer
   than the pads, the pinch follows the tips: fully below 8 mm, fading out by 14 mm. A keypoint tip-to-tip pinch then
   closes the robot pads.
5. **Joint and wrist speed/acceleration caps.** The acceleration cap `acc_cap_theta_rad_s2=120.0` and the speed cap are
   bounds inside the QP, with braking before the joint limits that holds under jittered `dt`. The solver caps joint
   speed at `sqrt(2 acc 0.085 rad)`, 4.5 rad/s at the default acceleration, below `vel_cap_theta_rad_s=12.0`. At that
   speed a finger can stop within about the palm margin. `vel_cap_wrist_m_s=1.5` caps wrist translation by isotropic
   Euclidean norm, and `vel_cap_wrist_rad_s=25.0` caps commanded wrist angular speed via geodesic SLERP.
6. **Timestamps and bad frames.** With `dt=None`, `step` uses the frame timestamps, with a gap capped at 0.1 s, and
   falls back to `1 / fps`. A frame without a palm frame (a lost track sent as zeros, collapsed knuckles) raises
   `ValueError` before any state changes. `step_bimanual` checks both hands before solving either.
7. **Left hand and two hands.** `step(frame)` solves the hand that `frame.side` names. A left hand is mirrored across
   $x = 0$ (`MIRROR_X`), solved by the same compiled right-hand kernel and mapped back. With `bimanual=True`,
   `step_bimanual` solves the right hand first. The left hand then sees the right hand's capsules through soft rows
   below `bimanual_clearance_mm=6.0` and hard rows at 3 mm. The result reports `hand_gap_mm`.
8. **Wrist rotation output.** The output rotation vector is chained from frame to frame, as in the offline solver,
   so the command has no 2π jumps through ±180°.

## Noisy trackers: opt-in input filter presets

All noisy-tracker filter upgrades are off by default, so default output is unchanged on clean inputs. Four tuned
presets can be passed as keyword overrides:

- `ROBUST_LOCOMOTION_INPUT_FILTER` / `ROBUST_DEXTEROUS_INPUT_FILTER` (robust): isotropic One-Euro +
  `CausalPositionGate` before the derivative + locomotion soft deadzone / palm-local hand keypoint filtering.
- `HYBRID_LOCOMOTION_INPUT_FILTER` / `HYBRID_DEXTEROUS_INPUT_FILTER` (hybrid: Kalman + robust, recommended for noisy
  streams): adaptive SE(3) Kalman filter (`SE3KalmanParams()` / `HAND_KEYPOINT_KALMAN`) with near-zero tracking lag
  and Mahalanobis/flip joint gating, paired with locomotion soft deadzones (micro-tremor hold) and palm-local hand
  keypoint filtering.

```python
from emr.tasks.teleop import (
    HYBRID_DEXTEROUS_INPUT_FILTER,
    HYBRID_LOCOMOTION_INPUT_FILTER,
    DexterousTeleopRetargeter,
    LocomotionTeleopRetargeter,
)

body = LocomotionTeleopRetargeter("unitree_g1", mode="five_point", **HYBRID_LOCOMOTION_INPUT_FILTER)
hand = DexterousTeleopRetargeter("sharpa_wave", **HYBRID_DEXTEROUS_INPUT_FILTER)
```

## Archon Robotics Anchor 1 support (`emr.tasks.teleop.anchor1`)

[Anchor 1](https://www.archon.tech/research/anchor1) (`arXiv:2611.00193`, `ArchonRobotics/anchor`) is a 50 Hz RL
whole-body controller for Unitree G1 that replaces online joint-space IK at deployment with five calibrated sparse
global poses $H'_5$ (`Hips`, `LeftHand`, `RightHand`, `LeftFoot`, `RightFoot`) packed in a 5-frame causal window over
ZMQ Protocol v5, plus optional bimanual BrainCo Revo2 6-DoF motor commands
(`["thumb_flex", "thumb_rot", "index", "middle", "ring", "pinky"]` in `[0, 1]`).

<table>
  <tr>
    <td align="center"><img src="media/anchor1_sim_locomotion.gif" width="100%" alt="EMR Anchor 1 MuJoCo Sim-Deploy locomotion with translucent H' reference ghost and trails"></td>
    <td align="center"><img src="media/anchor1_sim_grab_hands.gif" width="100%" alt="EMR Anchor 1 dual-thread whole-body + BrainCo Revo2 hand teleop with occlusion-free hand close-up PiP and H' ghost"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Closed-loop CPU MuJoCo Sim-Deploy (LAFAN1 SOMA)</b>: 50 Hz EMR <code>H'_5</code> + Anchor 1 ONNX / 200 Hz PD with translucent <code>H'</code> reference ghost & fading trails.</sub></td>
    <td align="center"><sub><b>Dual-thread Whole-Body + BrainCo Revo2 (GRAB SMPL-X)</b>: Body thread (0.5 ms) + Async Revo2 hand thread (4.9 ms) + occlusion-free Revo2 close-up PiP & ghost.</sub></td>
  </tr>
</table>

> **Hardware boundary**: EMR provides operator proportion calibration, causal body + hand retargeting, Protocol-v5 ZMQ
> transport, and pure-Python CPU MuJoCo Sim-Deploy. EMR intentionally **does not** ship real-robot hardware drivers or
> headset SDKs (no Unitree SDK2 / CycloneDDS, Revo2 CAN/serial, TensorRT, or vendor XR SDKs). To deploy the exact same
> ZMQ Protocol-v5 stream onto a physical Unitree G1, use [ArchonRobotics/anchor](https://github.com/ArchonRobotics/anchor).

### Package layout (`src/emr/tasks/teleop/anchor1/`)

All Anchor 1 modules live cleanly under `emr.tasks.teleop.anchor1` (re-exported by `emr.tasks.teleop`) and keep `torch`,
`jax`, `zmq`, `onnxruntime`, and `mujoco` strictly lazy-imported:

- `common.py`: G1 T-pose constants, built-in skeleton presets (`ANCHOR1_JOINT_PRESETS`: SOMA, SMPL-X, OpenXR, Xsens,
  OptiTrack, Mixamo), quaternion/resampling helpers, `relocate_sparse_window` (Eq. 5), `compute_unit_pdv` (Eq. 9–12),
  and BrainCo Revo2 slot mapping (`revo2_joints_to_anchor1_slots` / `anchor1_slots_to_revo2_joints`).
- `calibration.py`: L1/L2/L3 unknown-skeleton calibration (`calibrate_anchor1_from_{rest_pose,motion,frames,positions,vr5}`,
  `calibrate_anchor1_operator`), world up-axis normalization (`detect_world_up_transform`), left-handed frame rejection
  (`validate_right_handed_rotations`), strap orientation offset recovery (`calibrate_anchor1_mount_offsets`),
  `Anchor1SparseMapper`, and `Anchor1VR5Calibrator` / `Anchor1VR5Mapper`.
- `protocol.py`: byte-compatible ZMQ Protocol-v5 framing (`pack_anchor1_v5_window`, `unpack_anchor1_v5_window`),
  `Anchor1CausalWindow`, `Anchor1SampleClock`, `Anchor1ZMQPublisher`, and non-blocking `Anchor1ZMQSubscriber`.
- `archive.py`: `Anchor1HPrimeTrajectory`, `hprime.npz` I/O, and `soma_sparse_ik_targets_v1` training records.
- `runtime.py`: `Anchor1SparseTeleop` (pure-NumPy 50 Hz body), `Anchor1AsyncHandWorker` (dedicated JAX Revo2 worker
  thread with 1-slot latest-frame mailbox & hold-last-pose fault isolation), and `Anchor1WholeBodyTeleop`.
- `sim.py`: `Anchor1RobotFK`, `Anchor1PolicyRuntime` (`STAND_HOLD` → 200 ms `BLEND_IN` → `TELEOP` → timeout watchdog),
  `build_anchor1_articulated_revo2_scene`, `draw_anchor1_reference_ghost`, and `Anchor1MuJoCoSim`.

### End-to-end tutorial

#### Step 0 — Install optional Sim-Deploy dependencies & fetch Anchor 1 assets

```bash
uv sync --python 3.11 --extra vis --extra sim-deploy        # adds mujoco, onnxruntime, pyzmq
uv run python scripts/setup/fetch_anchor1.py                # downloads & SHA-256 verifies into assets/policies/anchor1/
uv run python scripts/setup/fetch_anchor1.py --check        # verify installation at any time
```

For articulated 22-joint BrainCo Revo2 fingers in MuJoCo (optional; falls back cleanly to static hands if absent), also
fetch and derive BrainCo Revo2 once:

```bash
uv run python scripts/setup/fetch_assets.py --groups brainco_revo2
uv run python scripts/setup/derive_revo2.py
```

#### Step 1 — Unknown-skeleton operator calibration (`scripts/teleop/calibrate_operator.py`)

No manual body measurements or strict T-pose are required. `calibrate_anchor1_operator` auto-detects the sensor level,
normalizes Y-up or inverted worlds to Z-up, rejects left-handed coordinate systems, and saves a clean unversioned
`operator_scaler.json` (format version stored inside JSON):

| Level | Input available | How bone scales are recovered | Arm / Leg / Root error (145–199 cm) |
|---|---|---|---:|
| **L1** | 14+ joints with positions & rotations (`FullBodyFrame`, any preset or `--joint-map`) | Pose-independent median `R_parent^T (p_child - p_parent)` + optional strap `R_offset` | **0.00% / 0.00% / 0.02–1.06%** (`0.0 mm` $H'_5$ err) |
| **L2** | 14+ joint 3D positions only (no rotations) | Pairwise median `||p_child - p_parent||` + upright standing envelope | **0.03–0.54% / 0.03–0.54% / 0.46–0.94%** |
| **L3** | 5-point sparse VR-only (`Anchor5Frame`: Hips + 2 Wrists + 2 Feet) | Upright-filtered outer-envelope arm reach + wingspan observability gate (`half_span / pelvis_h >= 0.55`) + soft G1 reach clamp | **2.57–3.42%** arm (`12–16 mm` on G1) / **0.46–0.94%** root |

During a live ~12-second capture, perform three natural motions (no exact template matching required):
1. **Stand & walk 2 steps** (0–4 s) — recovers floor plane and standing pelvis/leg height.
2. **Open both arms wide & sweep a circle** (4–9 s) — excites outer arm-reach envelope so the observability gate passes.
3. **Reach forward naturally (~1 s) + light squat** (9–12 s) — optional wrist/tracker mounting orientation alignment.

```bash
# Synthetic smoke test (L1 / L2 / L3, optional --scale-height 1.15 --y-up)
uv run python scripts/teleop/calibrate_operator.py --synthetic --mode l3 --out outputs/teleop/operator_scaler.json

# Pose-independent blind calibration from a LAFAN1 / GRAB / recorded .npz or .jsonl capture
uv run python scripts/teleop/calibrate_operator.py --lafan1 walk1_subject1 --blind --out outputs/teleop/operator_scaler.json

# Live guided calibration from a ZMQ Protocol-v5 stream (checks arm-extension observability gate)
uv run python scripts/teleop/calibrate_operator.py --zmq-sub tcp://127.0.0.1:5556 --duration 12 --strict-observability \
    --out outputs/teleop/operator_scaler.json
```

#### Step 2 — Run Pure-Python CPU MuJoCo Sim-Deploy (`scripts/teleop/anchor1_sim.py`)

```bash
# Standalone closed-loop LAFAN1 demo -> MP4 with translucent H' reference ghost & trails
uv run python scripts/teleop/anchor1_sim.py --lafan1 walk1_subject1 --duration 8 --show-ghost \
    --video outputs/teleop/g1_walk.mp4

# Standalone GRAB whole-body + dual-thread Revo2 hands -> MP4 with occlusion-free hand close-up PiP
uv run python scripts/teleop/anchor1_sim.py --grab s1/mug_drink_1.npz --with-revo2 --async-hands \
    --show-ghost --hand-pip --video outputs/teleop/g1_mug.mp4

# Live ZMQ Sim-Deploy (connect any VR / mocap publisher on port 5556; interactive viewer + ghost)
uv run python scripts/teleop/anchor1_sim.py --zmq-sub tcp://127.0.0.1:5556 --frame relocate --viewer --show-ghost
```

In live `--zmq-sub` mode, `Anchor1PolicyRuntime.step_managed()` starts in safe `STAND_HOLD`, smoothly blends into live
tracking over 200 ms (`BLEND_IN` → `TELEOP`) when packets arrive, and automatically returns G1 to upright `STAND_HOLD`
if the source pauses or disconnects for more than `--source-timeout` (default `0.25 s`).

#### Step 3 — Plug in your own VR headset or mocap SDK (~25 lines)

Your device bridge only converts SDK poses into `FullBodyFrame` (or `Anchor5Frame`) + optional `HandTeleopFrame`, feeds
`Anchor1WholeBodyTeleop(async_hands=True)`, and publishes over `Anchor1ZMQPublisher`. Point `anchor1_sim.py --zmq-sub`
at the same port during development, then switch the subscriber to `ArchonRobotics/anchor` on real hardware:

```python
from emr.tasks.teleop import (
    Anchor1SparseTeleop,
    Anchor1WholeBodyTeleop,
    Anchor1ZMQPublisher,
    Anchor5Frame,      # or FullBodyFrame for 14+ joint mocap
    HandTeleopFrame,
    Pose,
)

pub = Anchor1ZMQPublisher(port=5556, topic="pose")
body = Anchor1SparseTeleop.from_scaler_json("outputs/teleop/operator_scaler.json", denoise="kalman", publisher=pub)
teleop = Anchor1WholeBodyTeleop(body, enable_hands=True, async_hands=True)  # 2-thread isolation

with teleop:
    teleop.warmup()  # one-time ~1.2 s JAX hand compile on background worker thread
    while running:
        # Replace read_my_device() with your headset/mocap SDK call (positions in m, quats in wxyz):
        hips, lh, rh, lf, rf, left_kp21, right_kp21, ts = read_my_device()
        body_frame = Anchor5Frame(
            root=Pose(hips.pos, hips.quat_wxyz),
            left_hand=Pose(lh.pos, lh.quat_wxyz), right_hand=Pose(rh.pos, rh.quat_wxyz),
            left_foot=Pose(lf.pos, lf.quat_wxyz), right_foot=Pose(rf.pos, rf.quat_wxyz),
            timestamp=ts,
        )
        left_hand = HandTeleopFrame(side="left", input_mode="keypoints", keypoints_21=left_kp21, timestamp=ts)
        right_hand = HandTeleopFrame(side="right", input_mode="keypoints", keypoints_21=right_kp21, timestamp=ts)
        teleop.step(body_frame, right_hand=right_hand, left_hand=left_hand)  # publishes Protocol-v5 packet
```

#### Offline export & kinematic 5-pose retargeting (`scripts/teleop/anchor1.py` & `mode="anchor5"`)

```bash
# Export 50 Hz hprime.npz + scaler JSON + unit-PDV report (single-thread or --async-hands 2-thread)
uv run python scripts/teleop/anchor1.py --synthetic --pose-independent --denoise kalman --out-dir teleop_anchor1/synth
uv run python scripts/teleop/anchor1.py --synthetic --with-revo2 --async-hands --retarget-g1 --out-dir teleop_anchor1/wb

# Kinematic 5-pose (pelvis + wrists + ankles, no chest) retargeting directly to Unitree G1 joints
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode anchor5 --fps 50
```

#### Measured Anchor 1 closed-loop accuracy & CPU latency

- **Parity vs official Archon fixtures**: `encoder.onnx` matches `numeric_fixture.npz` bit-exact (`0.0`), `decoder.onnx`
  matches to `2.15e-6`, `Anchor1RobotFK` matches MuJoCo FK to `3.7e-16 m`, and frontend `H -> H'` relative end-effector
  orientation error is `0.000°` (`<= 7.9e-6°`).
- **Closed-loop CPU MuJoCo (50 Hz policy / 200 Hz physics, 0 falls & 0 torque saturations across all 8 clips)**:
  - **LAFAN1 SOMA (3 clips: walk, aiming, dance/crouch)**: EMR body `0.30 ms` + Anchor 1 ONNX `5.04 ms` ≈ **`5.3 ms/tick`**
    (< 27% of the 20 ms budget); wrist pos error `11.8–29.0 mm`, wrist orientation error `2.39°–6.04°`.
  - **GRAB SMPL-X + Dual-Thread Revo2 (5 clips: mug, banana, binoculars, bottle, camera)**: body thread **`0.47–0.57 ms`**
    mean (`2.0–3.6 ms` p99), async Revo2 hand thread **`4.84–5.06 ms`** mean (`10.7–12.2 ms` p99, `1.2 s` compile, 0 drops),
    Anchor 1 ONNX `5.78–5.98 ms`; wrist orientation error `2.27°–3.81°`.
  - **Extreme-stature blind calibration ablation (145 cm & 199 cm actors in MuJoCo)**: uncalibrated 170 cm default causes
    `126.7 mm` ankle error on 199 cm and forced crouch (`0.691 m`) on 145 cm; blind functional calibration achieves
    `12.2–12.4 mm` wrist / `23.9–24.2 mm` ankle error, matching the known-T-pose Oracle within `0.1 mm`.

## Measured accuracy and latency

Latency is the wall time of one `step()` after `warmup()`, solve only, on one CPU thread pinned to one P-core of a
shared machine. Differences below about 0.3 ms are noise. All numbers are float64.

### Humanoid (Unitree G1, SOMA LAFAN1)

Three LAFAN1 SOMA clips at 30 Hz, 600 frames each: `walk1_subject1` frames 0-600, `fight1_subject2` and
`dance2_subject1` frames 300-900. Errors are the evaluation keypoint errors of `eval.locomotion.evaluate_trajectory`
against the scaled human, per clip as walk / fight / dance. Five-point without root position is calibrated from the
standing first frame. Offline is `LocomotionRetargeter.retarget` on the whole clip.

| Method | Step latency p50 (ms) | Step latency p99 (ms) | Hand error (mm) | Foot error (mm) |
|---|---:|---:|---|---|
| Offline, whole clip | - | - | 111.9 / 99.7 / 101.7 | 16.9 / 22.9 / 22.4 |
| `full` | 1.95-2.10 | 2.40-3.64 | 99.7 / 30.9 / 71.4 | 26.4 / 36.6 / 19.6 |
| `five_point` | 1.63-1.78 | 2.13-2.28 | 99.6 / 32.0 / 68.6 | 26.5 / 37.5 / 17.9 |
| `five_point`, no root position | 1.56-1.70 | 2.03-2.41 | 100.9 / 36.0 / 76.6 | 20.8 / 29.8 / 33.8 |

- The teleop hands are closer to the human than offline because the end-effector tasks are stronger.
- Floor penetration is zero in every run. Self-collision on the evaluation meshes is zero in 7 of the 9 teleop runs.
  The other two, `fight1_subject2` five-point with and without root position, touch on 0.17 % and 0.33 % of the
  frames, at most 1.2 mm deep.
- Peak joint acceleration is 358-400 rad/s² online, against 72-296 rad/s² offline, which smooths over the whole
  clip. Online jerk is 4-5 times offline because a causal solver has no look-ahead.

### Robot hands (GRAB, 30 fps, right hand)

Contact error is the mean distance from each GRAB human contact point to the matching robot tactile point. Pinch
error is the absolute difference between the robot and human thumb-to-finger pad gaps; `mug_drink_1` has no pinch.
Both are means over the clip. "Keypoints" uses the 21 keypoints, "MANO mesh" the mesh pads; neither is given the object.

| Robot | Input | Contact error (mm), eyeglasses / watch / mug | Pinch error (mm), eyeglasses / watch |
|---|---|---|---|
| `sharpa_wave` | Keypoints | 9.3 / 8.6 / 11.6 | 2.9 / 4.2 |
| `sharpa_wave` | MANO mesh | 12.3 / 11.7 / 13.7 | 1.6 / 4.4 |
| `unitree_dex5` | Keypoints | 8.5 / 10.2 / 11.0 | 3.1 / 4.2 |
| `unitree_dex5` | MANO mesh | 9.7 / 10.2 / 11.6 | 1.7 / 4.1 |

Clips: `s1/eyeglasses_lift`, `s1/watch_set_1`, `s1/mug_drink_1` (evaluated against ground-truth GRAB contacts while
giving the retargeter only the hand stream, with no object mesh or object pose).

| Robot | Single-hand 60 Hz stream, p50 / p99 (ms) | Two-hand bimanual 60 Hz stream, p50 (ms) |
|---|---|---|
| `sharpa_wave` | 1.76 / 2.22 | 3.5 |
| `unitree_dex5` | 1.67 / 2.01 | 3.7 |

`rp_hand` (6 actuated + 5 quadratic coupled joints, 12-DoF QP) runs faster than the 22-DoF `sharpa_wave` on the same
machine (`scripts/teleop/dexterous.py --synthetic --max-frames 300 --fps 60` on Apple Silicon: `rp_hand` single-hand
`0.22 ms` p50 and bimanual `0.54 ms` p50, vs `sharpa_wave` `0.32 ms` / `0.71 ms` on the same host; GRAB contact
accuracy on the benchmark host above has not yet been tabulated alongside the two-row table).

## Known limitations

- **G1 torso and shoulder capsules.** The torso and shoulder-yaw capsules under-fit the meshes, which is the
  remaining self-contact above. The capsule file is shared with offline locomotion.
- **Crossed arms on G1.** Self-collision stops the hands about 165 mm short. Without a root position the pelvis also
  drifts about 80 mm.
- **High-rate hand lag.** At 90-120 Hz the 400 rad/s² band delays fast five-point hand moves (p95 6-11 mm). Raise
  `joint_accel_limit`, for example to 800, for high-rate trackers.
- **Rotation gate.** On the default One-Euro path, a real rotation of more than 1.5 rad within one frame is held for
  up to 0.5 s (`input_kalman` uses a 2.1 rad prediction-relative gate).
- **Four-point posture prior.** `mode="four_point"` infers an upright pelvis (`pitch=0, roll=0`) centered over the
  feet, so crawling, prone, or deep-crouch poses are outside its kinematic scope.
- **Pinch under tracker noise (default filter).** With the default filter off-preset, a held 2 mm pinch reads
  5.5-5.6 mm mean under 3 mm fingertip noise; `HYBRID_DEXTEROUS_INPUT_FILTER` / `ROBUST_DEXTEROUS_INPUT_FILTER`
  reduce fingertip error and reject spikes.
- **MANO pads.** The mesh pad heuristic is 4-15 mm from the GRAB contact pads, so MANO mode trails keypoint mode.
- **Two-hand order.** The right hand is solved first, so a pair of hands in contact is not mirror-symmetric.
- **Left-hand CAD asymmetry (`rp_hand`, `brainco_revo2`).** As in offline bimanual retargeting, `--side left` and
  `--bimanual` solve the left hand via the mirrored right-hand URDF so one compiled kernel serves both sides. Where a
  vendor's native left CAD is not an exact reflection of its right CAD (`rp_hand` differs by up to 2.8 mm at the
  fingertips, `brainco_revo2` by up to 1.4 mm), leave extra `bimanual_clearance_mm` margin if commanding the physical
  left hand close to contact.

## Python quickstart

### Humanoid

```python
import numpy as np
from emr.tasks.teleop import (
    FivePointFrame,
    LocomotionTeleopRetargeter,
    Pose,
)

def make_standing_five_point(z_chest: float = 1.26) -> FivePointFrame:
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    return FivePointFrame(
        left_hand=Pose(np.array([0.25, 0.28, 1.05]), ident),
        right_hand=Pose(np.array([0.25, -0.28, 1.05]), ident),
        left_foot=Pose(np.array([0.0, 0.10, 0.08]), ident),
        right_foot=Pose(np.array([0.0, -0.10, 0.08]), ident),
        chest=Pose(np.array([0.0, 0.0, z_chest]), ident),
        root_rot=ident,
        root_pos=None,
    )

frames = [make_standing_five_point(1.26 - 0.15 * np.sin(np.pi * t / 59) ** 2) for t in range(60)]

retargeter = LocomotionTeleopRetargeter("unitree_g1", mode="five_point", human_model="smplx")
retargeter.calibrate_from_frame(frames[0], floor_z=0.0)
compile_s = retargeter.warmup()
retargeter.reset()

dt = 1.0 / 60.0
steps = [retargeter.step(frame, dt=dt) for frame in frames]
stats = retargeter.latency_stats()
print(f"compile={compile_s:.2f}s, p50={stats.p50_ms:.2f}ms ({stats.hz:.1f}Hz)")
```

`retargeter.retarget_stream(frames, dt=dt)` returns a `LocomotionResult` trajectory instead.

### Robot hand

```python
import numpy as np
from emr.tasks.teleop import (
    DexterousTeleopRetargeter,
    HandTeleopFrame,
)

kp = np.zeros((21, 3), dtype=np.float64)
for idx, z in enumerate((0.028, 0.009, -0.010, -0.028)):
    base = 5 + 4 * idx
    kp[base : base + 4] = [[0.0, 0.085, z], [0.0, 0.120, z], [0.0, 0.145, z], [0.0, 0.163, z]]
kp[1:5] = [[-0.008, 0.028, 0.030], [-0.022, 0.052, 0.040], [-0.030, 0.080, 0.042], [-0.015, 0.110, 0.035]]
frames = [HandTeleopFrame(side="right", keypoints=kp + np.array([0.10, 0.0, 0.25]), timestamp=t / 60.0) for t in range(40)]

retargeter = DexterousTeleopRetargeter("sharpa_wave", side="right", input_mode="keypoints")
retargeter.calibrate(frames[0])
compile_s = retargeter.warmup()
retargeter.reset()

dt = 1.0 / 60.0
steps = [retargeter.step(frame, dt=dt) for frame in frames]
stats = retargeter.latency_stats()
print(f"compile={compile_s:.2f}s, p50={stats.p50_ms:.2f}ms, min_pinch={min(s.pinch_error_m for s in steps)*1e3:.2f}mm")
```

## Command line

Relative `--out-dir` paths are resolved under the outputs root. Without `--out-dir`, runs go to
`teleop_locomotion/<robot>` or `teleop_dexterous/<robot>` there.

### Humanoid (`scripts/teleop/locomotion.py`)

```bash
# built-in synthetic motion on Unitree G1, no dataset needed
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode full --out-dir teleop/g1_full

# five-point trackers without a pelvis position
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos \
    --out-dir teleop/g1_five_point

# four-point trackers (hands + feet only, no chest or pelvis tracker)
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode four_point \
    --out-dir teleop/g1_four_point

# the same stream with the offline LocomotionConfig weights, side by side
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --compare-offline

# a LAFAN1 clip from data/datasets/locomotion/lafan1_soma (or lafan1_smplx)
uv run python scripts/teleop/locomotion.py --lafan1 walk1_subject1 --robot unitree_g1 --mode five_point --omit-root-pos

# a motion file on Booster K1 (offset forearm hand frames)
uv run python scripts/teleop/locomotion.py --robot booster_k1 --motion lafan1_smplx/walk1_subject1.npz
```

`--fps` resamples a `--grab` clip. For `--lafan1` and `--motion` clips it only relabels the frame rate, so the
motion plays faster or slower. Each run writes `<out-dir>/<clip>.npz` (a `LocomotionResult`, readable by
`scripts/visualize/locomotion.py` and `scripts/eval/locomotion.py`) and `<out-dir>/summary.json` (`LatencyStats` and
hand and foot position and rotation errors).

### Robot hand (`scripts/teleop/dexterous.py`)

```bash
# synthetic one-hand pinch stream on SHARPA Wave
uv run python scripts/teleop/dexterous.py --synthetic --robot sharpa_wave --out-dir teleop/sharpa_right

# synthetic two-hand stream on Unitree Dex5-1 with hand-to-hand clearance
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5 --out-dir teleop/dex5_bimanual

# a GRAB hand stream (hand keypoints only, no object mesh)
uv run python scripts/teleop/dexterous.py --dataset grab --clip s1/mug_pass_1 --robot sharpa_wave
```

Dataset clips (`grab`, `arctic`, `oakink2`) are resampled to `--fps`, 30 by default. Each run writes
`<out-dir>/<clip>.npz` (`q`, `wrist_pos`, `wrist_quat_wxyz`, `joint_pos`, `fingertip_pos`, `tip_pos_error_m`,
`pinch_error_m`, `latency_ms`, and `left_*` and `hand_gap_mm` with `--bimanual`) and `<out-dir>/summary.json`.
