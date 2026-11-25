# EMR code map

Paths are relative to the repository root; the package is `extreme_motion_retargeting/` (written `emr/`
below). Every module starts with a docstring that explains it in detail.

## Shared

| Path | What |
|---|---|
| `emr/paths.py` | path roots (`ASSETS_DIR`, `DATA_DIR`, `CACHE_DIR`, `OUTPUTS_DIR`, `CONFIG_DIR`), `resolve_data_path` |
| `emr/params.py` | registry: robots (`ROBOTS`), human models, tasks and their config files |
| `emr/solvers/` | JAX set-up (CPU, float64, threads, CPU devices); block programs that serve every clip length |
| `emr/geometry/` | rotations, meshes, convex-hull signed distances, certified distance shortcuts, cavity filling, collision-sphere fitting |
| `emr/human/` | `body.py` (`HumanMotion`), `smplx.py`, `soma.py` (body motion loaders and forward kinematics), `hand.py`, `mano.py`, `regions.py` (MANO hand sequences and semantic hand regions) |
| `emr/robots/` | `config.py` + `hand_model.py` + `pad_geometry.py` (robot hands, `RobotHand`), `urdf_fk.py`, `humanoid.py` (frax humanoids from robot configs), `hoi_robot.py` (humanoid + hand on each wrist) |
| `emr/configs/robots/` | one JSON per robot (links, joints, end effectors, evaluation model, sphere sets); `collision/<robot>.yml` fitted spheres and foot floor points |
| `emr/eval/` | `formats.py` (`RetargetResult`, the method-agnostic result format), `metrics.py` (hand-object contact and penetration metrics), `robot_model.py` (MuJoCo evaluation model), `locomotion.py`, `hoi.py`, `bench.py` / `grab_bench.py` (dexterous benchmark clips and scoring) |
| `emr/vis/` | CPU rasterizer, MP4 / GIF writers, humanoid renderer |
| `emr/datasets/` | dataset loaders: `grab.py`, `arctic.py`, `oakink2.py` (hands and objects), `*_hoi.py` + `hoi_clips.py` (whole-body HOI clips), `humoto.py` |

## Locomotion (`emr/tasks/locomotion/`)

| File | What |
|---|---|
| `config.py` | the JSON IK config (`configs/locomotion/<human>_to_<robot>.json`): frame table, weights, offsets, scaling, floor, limits, self-collision, contact lock |
| `engine.py` | `LocomotionRetargeter`: targets from the human motion, frax differential-IK program (frame tasks, floor CBF on foot support points, joint limits, link-pair self-collision, no-slip and foot-plant tasks), batching over devices |
| `offsets.py`, `arms.py` | rotation offsets from a matching pose; arm frames and rest calibration |
| `constraints.py` | link-pair self-collision rows, point floor constraint, multi-step frames |
| `result.py` | `LocomotionResult` (`q [T, 7 + n]`, `root_pos`, `root_quat_wxyz`, `dof_pos`, `fps`, `meta`) |

Scripts: `retarget/locomotion.py`, `eval/locomotion.py`, `visualize/locomotion.py`,
`setup/fit_collision_spheres.py`, `data/locomotion/*` (LAFAN1, 100STYLE, BONES-SEED -> SOMA / SMPL-X).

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
`setup/fit_thumb_map.py`, `setup/derive_dex5.py`, `tools/check_certified_geometry.py`.

## HOI (`emr/tasks/hoi/`)

| File | What |
|---|---|
| `__init__.py`, `types.py` | method registry (`METHODS`), `HOIRetargeter`, `HOIInput`, `HOIResult` |
| `hand_first.py` | the method: scene map and object placement, floating dexterous hands (`floating.py`), whole-body passes, whole-trajectory smoothing, object feedback; settings in `DEFAULTS` |
| `elbow_rows.py`, `leg_rows.py`, `head_still.py`, `head_fit.py` | posture rows of the smoothing; the robot head model |
| `scene.py` | `SceneMap` (human world -> robot world), palm frames, mirroring |
| `decoupled.py` | body and hands solved independently |

Scripts: `retarget/hoi.py`, `eval/hoi.py` (metric groups and gates in
`configs/benchmarks/hoi_metrics.json`), `visualize/hoi.py`, `visualize/hoi_compare.py`,
`setup/build_hoi_robot.py`, `data/hoi/*` (HUMOTO conversion and object parts). Clip lists:
`configs/datasets/hoi_*.json`; clip ids look like `grab:s1/cup_drink_1@132-1018`.

## Tests

`tests/test_<module>*.py`, one file per module or feature; `tests/test_package.py` checks the
registry, the shipped configs and what importing the package pulls in.
