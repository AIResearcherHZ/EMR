# EMR code map

Paths are relative to the repository root; the package is `src/emr/` (written `emr/`
below). Every module starts with a docstring that explains it in detail.

## Shared

| Path | What |
|---|---|
| `emr/paths.py` | path roots (`ASSETS_DIR`, `DATA_DIR`, `CACHE_DIR`, `OUTPUTS_DIR`, `CONFIG_DIR`), `resolve_data_path` |
| `emr/io.py` | crash-safe atomic persistence (`atomic_savez`, `atomic_write_text`, `atomic_write_json`, `atomic_write_bytes`) and `.npz` integrity check (`is_valid_npz`) |
| `emr/_platform.py` | every OS-specific step: core pinning, the pinned subprocess command (`taskset` / `systemd-run` on Linux), peak memory, file locks, symlink with the Windows junction / copy fallback and its removal, ffmpeg concat entries, the torch device (CUDA or CPU, never MPS) |
| `emr/params.py` | registry: robots (`ROBOTS`), human models, tasks and their config files |
| `emr/array_cache.py` | disk cache of derived tables under `cache/derived/`, keyed by their inputs and builder source (`EMR_ARRAY_CACHE=0` turns it off) |
| `emr/prep.py` | in-process memos of the dexterous clip preparation, used with `scripts/retarget/dexterous.py --fast-prep` (`EMR_FAST_PREP=1`): per-object work done once per process, identical results |
| `emr/solvers/` | JAX set-up (CPU, float64, threads, CPU devices); block programs that serve every clip length |
| `emr/geometry/` | `so3.py` (zero-dependency NumPy/JAX `SO(3)` & unit quaternions), `rotations.py` (torch), meshes, terrain heightfields, convex-hull signed distances, certified distance shortcuts, cavity filling, collision-sphere fitting |
| `emr/human/` | `body.py` (`HumanMotion`), `smplx.py`, `soma.py` (body motion loaders and forward kinematics), `hand.py`, `mano.py`, `regions.py` (MANO hand sequences and semantic hand regions) |
| `emr/robots/` | `config.py` + `hand_model.py` + `pad_geometry.py` (robot hands, `RobotHand`), `urdf_fk.py`, `humanoid.py` (frax humanoids from robot configs), `hoi_robot.py` (humanoid + hand on each wrist) |
| `emr/configs/robots/` | one JSON per robot (links, joints, end effectors, evaluation model, sphere sets); `collision/<robot>.yml` fitted spheres and foot floor points, `collision/<robot>_capsules.yml` self-collision capsules and `exclude_pairs`, `collision/<robot>_floor_points.yml` floor points of the other links |
| `emr/eval/` | `formats.py` (`RetargetResult`, the method-agnostic result format), `metrics.py` (hand-object contact and penetration metrics), `robot_model.py` (MuJoCo evaluation model), `locomotion.py`, `hoi.py`, `bench.py` / `grab_bench.py` (dexterous benchmark clips and scoring) |
| `emr/vis/` | CPU rasterizer, MP4 / GIF writers, humanoid renderer |
| `emr/datasets/` | dataset loaders: `grab.py`, `arctic.py`, `oakink2.py` (hands and objects), `*_hoi.py` + `hoi_clips.py` (whole-body HOI clips), `hoi_body.py` (whole-body OMOMO/ParaHome/GRAB/ARCTIC screening & grounding), `humoto.py` |

## Locomotion (`emr/tasks/locomotion/`)

| File | What |
|---|---|
| `config.py` | the JSON IK config (`configs/locomotion/<human>_to_<robot>.json`): frame table, weights, offsets, scaling, floor, limits, self-collision, contact lock |
| `engine.py` | `LocomotionRetargeter`: targets from the human motion, frax differential-IK program (frame tasks, floor CBF on the foot floor points and the whole-body floor points, joint limits, self-collision on capsule pairs (the default) or link-pair spheres, no-slip and foot-plant tasks), batching over devices |
| `offsets.py`, `arms.py` | rotation offsets from a matching pose; arm frames and rest calibration |
| `constraints.py` | self-collision rows (`CapsuleSelfCollision`, `LinkPairSelfCollision`), floor constraints on foot points and on the body floor points of every link (`PointFloorConstraint`, `LinkPointFloorConstraint`), no-slip task, multi-step frames |
| `result.py` | `LocomotionResult` (`q [T, 7 + n]`, `root_pos`, `root_quat_wxyz`, `dof_pos`, `fps`, `meta`) |

Scripts: `retarget/locomotion.py`, `retarget/locomotion_sharded.py`, `eval/locomotion.py`, `visualize/locomotion.py`,
`setup/fit_collision_spheres.py` (spheres and foot floor points), `setup/fit_collision_capsules.py`
(self-collision capsules), `setup/fit_floor_points.py` (floor points of the other links),
`data/locomotion/*` (LAFAN1, 100STYLE, BONES-SEED, HOI/HUMOTO -> SOMA / SMPL-X; flat-floor filter).

## Dexterous (`emr/tasks/dexterous/`, `emr/contact/`)

| File | What |
|---|---|
| `contact/` | contact sources (proximity on the true object mesh), anchors, post-processing, force balance; `keypoint_anchors.py` |
| `config.py` | `SolverConfig` (objective weights), `FraxSettings` and the presets `fast` / `surface` / `surface_strict` (`frax_settings()`), task config loading (`configs/dexterous/mano_to_<hand>.json`) |
| `pipeline.py` | `DexterousPipeline.retarget_clip(clip, preset, obj)`, `clip_object` (convex parts of the object) |
| `solver.py`, `model.py`, `costs.py` | `FraxRetargeter`: the trust-region SQP per frame with ElastiQP, the robot hand model, the objective terms |
| `init.py`, `thumb_map.py` | initializer (wrist pose, finger flexion, thumb map) |
| `interaction_mesh.py` | Keypoints + Object mesh mode (interaction mesh on the 21 keypoints) |
| `surface_polish.py` | SDF surface polish of the Hand mesh + Object mesh mode |
| `pseudo_object.py`, `object_parts.py` | object field without geometry (Hand mesh only); convex parts of the real object |
| `filter.py`, `bimanual.py`, `result.py` | output smoothing; mirroring the left hand; per-clip metrics |

Scripts: `retarget/dexterous.py`, `eval/compare_dexterous_runs.py`, `visualize/dexterous*.py`,
`setup/fit_thumb_map.py`, `setup/derive_dex5.py`, `setup/derive_rp_hand.py`, `setup/derive_linker_hand.py`, `setup/derive_revo2.py`,
`tools/check_certified_geometry.py`.

## HOI (`emr/tasks/hoi/`)

| File | What |
|---|---|
| `__init__.py`, `types.py` | method registry (`METHODS`), `HOIRetargeter`, `HOIInput`, `HOIResult` |
| `pipeline.py`, `config.py`, `object_stage.py`, `body_stage.py`, `head_avoidance.py` | the HOI cascade (`HOIPipeline`, registered as `hand_first`; `HOIFastPipeline` with `HOIConfig.fast()`, as `hand_first_fast`): typed `HOIConfig` / `DEFAULTS`, scene and object placement, floating dexterous hands (`floating.py`), whole-body QP and smoothing (`BodyStage`), head clearance and object feedback |
| `two_stage.py`, `hand_stage.py`, `body_solver.py`, `held_object.py` | Two-stage HOI (`TwoStagePipeline`, registered as `two_stage`, alias `arch_b`, settings `TwoStageConfig` in `config.py`, per-robot body overrides `two_stage_body` in the HOI robot JSON; the names up to 0.1.8, `pipeline_b.py`, `ArchBPipeline`, `ArchBConfig`, `arch_b_body`, still work): the hand plan (`HandStage`), one finger-free body solve with a held object as a link of its hand (`BodySolver`, `ObjectModel`), fingers refit at the achieved palms |
| `elbow_rows.py`, `leg_rows.py`, `head_still.py`, `head_fit.py` | posture rows of the smoothing; the robot head model |
| `scene.py` | `SceneMap` (human world -> robot world), palm frames, mirroring |
| `decoupled.py` | body and hands solved independently |

Scripts: `retarget/hoi.py`, `eval/hoi.py` (metric groups and gates in
`configs/benchmarks/hoi_metrics.json`), `visualize/hoi.py`, `visualize/hoi_compare.py`,
`tools/profile_hoi.py` (pinned single-core profile, metric budget against a stored report, wrist-bound
diagnostic), `tools/hand_stage_bench.py` / `tools/body_solver_bench.py` (the `two_stage` stages alone), `setup/build_hoi_robot.py`, `data/hoi/*` (HUMOTO conversion and object parts). Clip lists:
`configs/datasets/hoi_*.json`; clip ids look like `grab:s1/cup_drink_1@132-1018`.

## Streaming teleoperation (`emr/tasks/teleop/`)

| File | What |
|---|---|
| `types.py` | `Pose`, `FullBodyFrame`, `FivePointFrame`, `FourPointFrame`, `Anchor5Frame`, `HandTeleopFrame`, `CalibrationData`, `LatencyStats`, `LocomotionStepResult`, `DexterousStepResult` |
| `filters.py` | causal filters: `OneEuroFilter` (isotropic + deadzone), `CausalSO3Filter`, `CausalPoseFilter`, `CausalPositionGate`, `CausalCVKalmanFilter`, `CausalSO3ESKF`, `CausalSE3KalmanFilter`, `CausalJointLimiter` (per-axis or isotropic) |
| `config.py` | `LocomotionTeleopConfig`, `DexterousTeleopConfig`, `ROBUST_*` / `HYBRID_*` / `ANCHOR1_*` presets, `anchor1_hprime_teleop_config`, `TeleopFrameSpec`, `HAND_KEYPOINT_SPECS` |
| `anchor1/` | Archon Robotics Anchor 1 package (`common.py`, `calibration.py`, `protocol.py`, `archive.py`, `runtime.py`, `sim.py`): L1/L2/L3 unknown-skeleton calibration (`calibrate_anchor1_operator`, `Anchor1VR5Calibrator`/`Anchor1VR5Mapper`, `ANCHOR1_JOINT_PRESETS`, `detect_world_up_transform`, `calibrate_anchor1_mount_offsets`), v6 `Anchor1SparseMapper`, Protocol-v5 ZMQ PUB/SUB (`Anchor1ZMQPublisher`/`Anchor1ZMQSubscriber`), `Anchor1SparseTeleop`, dual-thread `Anchor1AsyncHandWorker` + `Anchor1WholeBodyTeleop`, and pure-Python CPU MuJoCo Sim-Deploy (`Anchor1RobotFK`, `Anchor1PolicyRuntime`, `Anchor1MuJoCoSim`, `draw_anchor1_reference_ghost`) |
| `locomotion.py` | `LocomotionTeleopRetargeter`, `NullspacePostureTask` (`full`, `five_point`, `four_point`, and `anchor5` modes, pelvis inference without `root_pos`/`root_rot`, single-frame calibration, offset hand frames, soft joint-acceleration band, floor and self-collision barriers scaled by `dt`) |
| `dexterous.py` | `DexterousTeleopRetargeter` (object-mesh-free 21-keypoint and MANO single-frame SQP, pads synthesized from keypoints, proximity-gated pinch rows, isotropic wrist translation + SLERP angular velocity caps, joint speed/acceleration bounds inside the QP, left and two-hand mirroring) |

Scripts: `scripts/teleop/locomotion.py`, `scripts/teleop/dexterous.py`, `scripts/teleop/anchor1.py`, `scripts/teleop/calibrate_operator.py`, `scripts/teleop/anchor1_sim.py`, `scripts/setup/fetch_anchor1.py`. Guide: `docs/TELEOP.md`.

## Tests

`tests/test_<module>*.py`, one file per module or feature; `tests/test_package.py` checks the
registry, the shipped configs and what importing the package pulls in. `.github/workflows/ci.yml` runs
`scripts/setup/check_env.py` and the tests that need no robot models or data on Linux, macOS and Windows.
