# Assets

Robot models are not tracked by git. They live under the assets root (`EMR_ASSETS_DIR`, default
`assets/`, gitignored) and are fetched, or linked from a local copy, by `scripts/setup/fetch_assets.py`.
Every asset is pinned to an upstream commit. Paths below are relative to the assets root.

| Path | What | Source | Commit | License | Used by |
|---|---|---|---|---|---|
| `robots/sharpa_wave/` | SHARPA Wave right hand (URDF, the 22 meshes it references) and left hand in `left/` (same), LICENSE / NOTICE | [sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), `wave_01/right_sharpa_wave`, `wave_01/left_sharpa_wave` | `0d19cac602f46456b819e4b6a2c09a74982c9a3e` | Apache-2.0 | dexterous task, HOI task, tests |
| `robots/unitree_g1/` | Unitree G1 (URDF / MJCF, meshes) | [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros), `robots/g1_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (implemented, `g1_29dof_rev_1_0.urdf`; evaluation and sphere fitting: `g1_29dof_rev_1_0.xml`), tests |
| `robots/unitree_h2/` | Unitree H2 (URDF / MJCF, meshes) | same, `robots/h2_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (implemented, `H2.urdf` for the solver, the evaluation and the sphere fitting), tests |
| `robots/unitree_dex5/` | Unitree Dex5-1 hands (left and right URDF, meshes) | same, `robots/dexterous_hand_description/dex5_1` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | source of `robots/unitree_dex5_emr/` |
| `robots/unitree_dex5_emr/` | Dex5-1 hands derived for EMR: the vendor URDFs plus fixed fingertip links `<finger>_tip_{R,L}`, convex-hull collision meshes (`collision/`; the vendor meshes carry internal CAD parts; the palm as a union of 5 mm slab hulls) and, on the right hand, fingertip caps `<finger>_cap_R` (the distal pads' extra component); `meshes/` links to the vendor meshes | `scripts/setup/derive_dex5.py` from `robots/unitree_dex5/` | (derived) | BSD-3-Clause | dexterous task, HOI task, tests |
| `robots/wuji_hand2/` | Wuji Hand 2.2 right and left hands (URDFs, the 27 meshes each references, tactile fingertip sensor pads), LICENSE | [wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description), `hand2/hand2_2/body` | `829c9aa27cb12c3a49d5b8d63c9869dd8f656702` | MIT | dexterous task, tests |
| `robots/agibot_a3/` | AgiBot Expedition A3 (P1.0, `a3_p1d0`: URDF / MJCF, meshes, LICENSE.txt) | [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model), `a3_p1d0` | `4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77` | MulanPSL-2.0 | locomotion task (`urdf/model.urdf` for solver, evaluation and sphere/capsule/floor-point fitting), tests |
| `robots/agibot_x2/` | AgiBot Lingxi X2 Ultra, new version (`X2_URDF-v1.4.0`: URDF / MJCF, meshes, LICENSE) | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf), `X2_URDF-v1.4.0` | `575cc6b988f976c23550e0db85aa1e5475d3652d` | MulanPSL-2.0 | locomotion task (`X2-Ultra.urdf` for solver, evaluation and fitting), tests |
| `robots/booster_k1/` | Booster Robotics K1 (URDF / MJCF variants, meshes), LICENSE | [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets), `robots/K1` | `12a97516f57469078707afb587a5f84c1cb110d1` | BSD-3-Clause | locomotion task (`K1_22dof.urdf` for solver, evaluation and fitting), tests |
| `robots/tienkung/` | X-Humanoid Tien Kung 3.0 (`tiangong3` URDF V3, meshes), LICENSE (the upstream `licence`), plus `urdf/tiangong3_emr.urdf`: mesh URIs made relative, meshes over 40k triangles vertex-clustered into `meshes_emr/` (MuJoCo reads at most 200k); kinematics unchanged | [Open-X-Humanoid/TienKung_URDF](https://github.com/Open-X-Humanoid/TienKung_URDF), `tiangong3_urdf`; derived URDF by `fetch_assets.py` | `d9f04ec2b950ba1c4858923f2f5621e4727a5ac2` | OpenAtom Open Hardware License 1.0 | locomotion task (`urdf/tiangong3_emr.urdf` for solver, evaluation and fitting), tests |
| `robots/roboparty_rp1/` | RoboParty RP1 humanoid (`urdf/rp1.urdf` 28 DoF body, `urdf/rp1_hand.urdf` 50-joint body+hands, `urdf/rp1_hand_fixed.urdf`, `mjcf/`, meshes, LICENSE) | [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) | `7b7d807e52cbec23f22f36444ed3129f082d76ca` | Apache-2.0 | locomotion task (`urdf/rp1.urdf` for solver, evaluation and fitting), HOI task (`roboparty_rp1_rp_hand`), tests |
| `robots/rp_hand/` | RoboParty RP Hand (`DH116S-{R,L}000-A1`: right and left URDF / MJCF, STL meshes; 6 active revolute joints + 5 linear `<mimic>` joints + 5 fixed elastomer pad links per hand), LICENSE | [Roboparty/rp_dexhand](https://github.com/Roboparty/rp_dexhand), `resources/DH116S_URDF_MJCF_Files_2026_4_9.7z` (`sha256: 81437158...`) | `338b53f0aeecff21e72ac2a6a76d45c74dfab9bb` | MIT | source of `robots/rp_hand_emr/` |
| `robots/rp_hand_emr/` | RP Hand (`DH116S-{R,L}000-A1`) URDFs derived for EMR: relative mesh paths, fixed fingertip links `<finger>_tip_{R,L}`, watertight convex-hull collision meshes (`collision/`; 5 mm `+z` slab union on `base_link`); `meshes/` links to the vendor meshes | `scripts/setup/derive_rp_hand.py` from `robots/rp_hand/` | (derived) | MIT | dexterous task (`rp_hand`), HOI task (`roboparty_rp1_rp_hand`), tests |

The SHARPA Wave URDF is used unmodified; only the meshes it references are kept. Every fetched
folder gets a `SOURCE.txt` with the source and commit.

The G1 model of EMR (`g1_29dof_rev_1_0.urdf` of unitree_ros) is kinematically identical to the one
frax ships (`frax/assets/unitree_g1`): the two URDFs differ only in the mesh paths and in the fixed
`mid360_joint` sensor frame, and the frax humanoid built from EMR's config equals `frax.load_g1()`
bit for bit (joints, limits, forward kinematics, collision spheres; `tests/test_robots_humanoid.py`).
EMR uses the unitree_ros copy because it comes with the meshes (frax's package does not ship them),
which the sphere fitting needs. Its MJCF (`g1_29dof_rev_1_0.xml`) is the evaluation model; it is
identical to frax's MJCF apart from the mesh directory, and it is the model EMR's locomotion evaluation
scores on ([benchmarks/locomotion.md](benchmarks/locomotion.md#metrics)).
frax's built-in G1 collision spheres (`bubblify/g1_29dof_rev_1_0_spherized.yml`) are read from the
installed frax package at run time (`"frax:..."` sphere source, set `frax_builtin` in
`configs/robots/unitree_g1.json`), kept as a comparison option.

Unitree H2: `H2.urdf` has 31 revolute joints (12 leg, 3 waist, 2 head, 14 arm); its floating base
joint is commented out and frax adds the floating base. The ankle rolls before it pitches, so the
foot is `ankle_pitch_link`. EMR evaluates on `H2.urdf` compiled by MuJoCo (with a free joint and a
floor), not on `H2_loop.xml`: the loop MJCF closes ankle, knee and waist linkages with equality
constraints that forward kinematics alone cannot satisfy. The two have the same collision geoms
(pose, size and mesh per body, checked after compiling both) except the loop model's ankle crank
(`ankle_A_link`), which is not part of the URDF tree.

```bash
uv run python scripts/setup/fetch_assets.py --check                 # download (git, pinned commits)
uv run python scripts/setup/fetch_assets.py --groups sharpa_wave    # one group
uv run python scripts/setup/fetch_assets.py --link-from ../other_project/assets --link-from ../unitree_ros --no-download
```

`--link-from DIR` accepts an assets root laid out like ours (e.g. another checkout's `assets/`) or a
unitree_ros checkout, and creates relative symlinks. On Windows, symlinks need Developer Mode or an
administrator shell; without them a folder is linked as a directory junction (copied when the junction
fails) and a file is copied. `--check` verifies the SHARPA Wave and Wuji Hand 2.2 URDF checksums.

## Shipped with the package (tracked configs)

| Path (under `extreme_motion_retargeting/configs/`) | What | How to rebuild |
|---|---|---|
| `robots/sharpa_wave.json` | SHARPA Wave config: finger chains, semantic map, pad links (no metric values) | hand-written |
| `dexterous/mano_to_sharpa_wave.json` | CARD Tab. 5 objective weights, except w_self 45 and w_theta 1000, and the frax `fast`, `surface` and `surface_strict` presets | `tasks.dexterous.config.task_config_dict` (the dataclass defaults plus those two weights, tested) |
| `robots/unitree_dex5.json` | Unitree Dex5-1 config: finger chains on the derived URDF, semantic map, distal pads with their fingertip caps, the thumb's Link_13R out of the palm test | hand-written |
| `dexterous/mano_to_unitree_dex5.json` | the SHARPA Wave objective and frax settings with the Dex5 thumb map, except a 2 mm hard-test floor in `surface_strict` | copied from `mano_to_sharpa_wave.json`, then `hard_delta_max_mm` 2.0 in `surface_strict` and the Dex5 thumb map |
| `robots/wuji_hand2.json` | Wuji Hand 2.2 config: finger chains on `hand2/hand2_2/body/urdf/right.urdf`, semantic map, distal pads with their tactile sensor pads (`r_*_tip_sensor_frame`) | hand-written |
| `dexterous/mano_to_wuji_hand2.json` | the SHARPA Wave objective and frax settings with the Wuji Hand 2.2 thumb map and simulator-aligned bidirectional convex-parts clearance projection (`parts_project_*`) on `surface` / `surface_strict` | copied from `mano_to_sharpa_wave.json` with the Wuji Hand 2.2 thumb map and convex-parts projection settings |
| `robots/unitree_g1.json` | G1 humanoid config: URDF, joint -> child link map, end effectors, base and ankle heights, evaluation model and keypoints, sphere sets (`fitted`, the default, and `frax_builtin`), self-collision link pairs (frax's for `frax_builtin`, derived ones for `fitted`) | hand-written from `frax.robots.unitree_g1` (tested equal); the `fitted` entry by `scripts/setup/fit_collision_spheres.py --write-config` |
| `robots/unitree_h2.json` | H2 humanoid config: URDF, joints, end effectors, base (1.04 m) and ankle (54.3 mm) heights, evaluation model and keypoints, the fitted sphere set and its self-collision pairs | hand-written from `H2.urdf`; the `fitted` entry by `scripts/setup/fit_collision_spheres.py --write-config` |
| `robots/collision/unitree_g1.yml`, `robots/collision/unitree_h2.yml` | collision spheres fitted to the evaluation models' evaluation geometry (collision geoms plus the visual meshes of links without collision geometry or with only spheres; bubblify format; `meta`: source model relative to the assets root, its SHA-256 and git commit, evaluation geometry, fitter settings, per-link coverage and inflation, dropped pairs). G1: 248 spheres, H2: 339, plus `floor_points` for every foot (hull vertices of the true foot that bound it from below to within about 1 mm in every orientation; G1: 85 / 85 of the visual foot mesh, H2: 96 / 95 of the foot mesh; the floor CBF uses them instead of the foot spheres) | `scripts/setup/fit_collision_spheres.py --robot <robot> --write-config` (needs the `eval` extra; deterministic, seed 0) |
| `robots/collision/unitree_g1_floor_points.yml`, `robots/collision/unitree_h2_floor_points.yml` | floor points of every link other than the feet: support points of each link's render geometry (evaluation geometry plus its visual meshes, e.g. G1's rubber hands and H2's knee shells), in link frames, within 0.9 mm on the fitting directions (the check on other directions, `max_error_mm` in `meta`, reaches 1.20 mm on G1's wrist_yaw links and 1.09 mm on H2's torso); the locomotion floor CBF keeps the 4 lowest per link above the floor (`floor.constraint.body_points`). G1: 2,272 points on 28 links, H2: 2,559 on 30 | `scripts/setup/fit_floor_points.py --robot <robot>` (needs the `eval` extra) |
| `robots/collision/unitree_g1_capsules.yml`, `robots/collision/unitree_h2_capsules.yml` | self-collision capsules (`self_collision.selection: "capsules"`, the locomotion default): one per link, two on the hand links and both ankle links of each leg (the foot and the small link above it: G1's `ankle_roll` foot and `ankle_pitch` link, H2's `ankle_pitch` foot and `ankle_roll` link), every radius 5 mm smaller (at most 30 % of the radius) than a least-volume capsule around the link's evaluation geometry (local search; the geometry may poke out by up to 5 mm, like the sphere sets, less on small links); `exclude_pairs`: link pairs whose capsules overlap in sampled joint poses while their geometry never does. G1: 36 capsules, H2: 38 | `scripts/setup/fit_collision_capsules.py --robot <robot>` (needs the `eval` extra; overwrites the default capsule file, `--out` writes a set elsewhere) |
| `robots/collision/unitree_g1_collision_geoms.yml`, `robots/collision/unitree_h2_collision_geoms.yml` | the sole-sphere comparison sets (floor-proxy ablation), fitted to the collision geoms only (G1: 212 spheres, the 8 MJCF sole spheres copied exactly, no floor points; H2: 310 with the same floor points); sphere set `fitted_collision_geoms` | `scripts/setup/fit_collision_spheres.py --robot unitree_g1 --geometry collision --no-floor-points`, `... --robot unitree_h2 --geometry collision --dense-feet` |
| `locomotion/smplx_to_unitree_h2.json` | SMPL-X -> H2 IK config: G1's table with H2's links (ankle position and foot rotation on separate links), offsets from H2's zero pose, narrowed arm limits, hip damping | generated from the G1 config; offsets from `matching_offsets_wxyz` (tested); `floor.constraint.link_points` uses the fitted foot floor points |
| `locomotion/smplx_to_unitree_g1.json` | SMPL-X -> G1 IK config: frame table, weights, rotation offsets, scaling chains, floor, limits, damping, self-collision, smoothing | frame table and gains adapted from frax's `examples/ik/lafan1/lafan1_g1.py`; offsets from `tasks.locomotion.offsets.matching_offsets_wxyz` (tested) |
| `locomotion/soma_to_unitree_g1.json`, `locomotion/soma_to_unitree_h2.json` | SOMA -> G1 / H2 IK configs (SOMA is the default human model for locomotion): the SMPL-X config (`base`) with the human joints renamed and the SMPL-X rest calibration off | hand-written |
| `robots/agibot_a3.json`, `robots/collision/agibot_a3*.yml` | AgiBot Expedition A3 (P1.0, 31 DoF) humanoid config, 382 fitted collision spheres, 39 self-collision capsules and 2,844 body floor points | hand-written from `a3_p1d0/urdf/model.urdf`; collision/floor sets by `fit_collision_spheres.py`, `fit_collision_capsules.py`, `fit_floor_points.py` |
| `locomotion/{smplx,soma}_to_agibot_a3.json`, `locomotion/soma_to_agibot_a3_caltennis.json` | SMPL-X / SOMA -> AgiBot A3 locomotion IK configs, plus an opt-in CalTennis-tuned preset (`base`: `soma_to_agibot_a3.json`) for noisy monocular sports strokes | hand-written; offsets verified against `matching_offsets_wxyz` |
| `robots/{agibot_x2,booster_k1,tienkung}.json`, `robots/collision/<robot>{,_capsules,_floor_points}.yml` | humanoid configs of AgiBot X2 Ultra (31 DoF), Booster K1 (22) and Tien Kung 3.0 (31): joints, end effectors, base and ankle heights, evaluation keypoints (K1: wrist points on the forearm, it has no wrist link), fitted collision spheres with their self-collision pairs, self-collision capsules and body floor points | hand-written from each robot's URDF; collision and floor sets by `fit_collision_spheres.py --write-config --set-default`, `fit_collision_capsules.py` (settings in each YAML's `meta`), `fit_floor_points.py` |
| `locomotion/{smplx,soma}_to_<robot>.json` for the three robots above | SMPL-X / SOMA -> robot locomotion IK configs: the G1 frame table with each robot's links, offsets from the zero pose (X2: arms at 78 deg for its 12 deg shoulder mount), head locked at 0; K1 (no waist) turns its trunk with the human spine (`spine1`) | hand-written; offsets verified against `matching_offsets_wxyz` (tests/test_robot_<robot>.py) |
| `dexterous/thumb_maps/sharpa_wave_grab_s1.json` | Eq. 8 thumb map fitted on 720 frames of 20 GRAB s1 clips outside the evaluation manifest | `scripts/setup/fit_thumb_map.py --hand-template subject` (needs GRAB, MANO and the GRAB subject hand templates) |
| `dexterous/thumb_maps/unitree_dex5_grab_s1.json` | the same fit for the Dex5-1 (held-out error 1.9 deg mean) | `scripts/setup/fit_thumb_map.py --robot unitree_dex5 --hand-template subject --out ...` |
| `dexterous/thumb_maps/wuji_hand2_grab_s1.json` | the same fit for Wuji Hand 2.2 (held-out error 4.7 deg mean) | `scripts/setup/fit_thumb_map.py --robot wuji_hand2 --hand-template subject --out ...` |
| `datasets/grab_manifest.json` | the 100 GRAB evaluation clips | `datasets.grab.build_manifest` (rule `select_clips`: right-hand contact >= 1 s, round-robin over objects in SHA-1 order) |
| `datasets/grab_dev22.json` | a 22-clip subset of the GRAB 100 evaluation manifest for quick comparisons (`scripts/eval/compare_dexterous_runs.py --subset`) | fixed list |

The thumb maps are tracked because the published numbers need them bit for bit: a refit selects
the same clips and reproduces the fit errors, but `A` and `b` can differ by a few 1e-6 (the per-frame
least squares are not bit-reproducible across thread counts).

The other clip lists and splits (`configs/benchmarks/*.json`, the rest of `configs/datasets/`) are
described in [docs/benchmarks/](benchmarks/README.md) (one page per task). The humanoids with hands
(`robots/unitree_{g1,h2}_{sharpa_wave,dex5}.json`: body, hand and mount, hand-written) get their
collision spheres (`robots/collision/<robot>.yml` and the config's `fitted` sphere set) from
`scripts/setup/build_hoi_robot.py --robot <robot> --write-config` (its docstring has the exact commands).

## Derived (cache root, rebuilt on demand)

Under `EMR_CACHE_DIR` (default `cache/`, gitignored); delete any of them to rebuild.

| Path | What | Key |
|---|---|---|
| `robots/<robot>_geometry_<hash>.npz` | pad samples, apexes, capsules, palm hull, surface samples | URDF, meshes, robot config, derivation source |
| `thumb_maps/thumb_map_<robot>.npz` | Eq. 8 map fitted on synthetic thumbs (used when no map is configured) | robot geometry, generator source, fit settings |
| `grab_anchors/<clip>_<hash>.npz` | GRAB contact anchors (App. I rule) | hand vertices, object mesh and poses, threshold, pipeline settings |
| `grab_anchors/solids/<object>_<hash>.npz` | cavity-filled solids of open GRAB meshes (Eq. 18) | mesh, voxel pitch |
| `geometry/` | certified-geometry structures per object mesh (`EMR_GEOMETRY_CACHE` overrides, `off` disables) | mesh |

## Data (not bundled, licensed)

| Root | What | Source |
|---|---|---|
| `EMR_GRAB_DIR` (default `<data>/raw_datasets/dexterous/grab`) | GRAB subject folders (`s1/...npz`), `tools/object_meshes`, `tools/subject_meshes` | https://grab.is.tue.mpg.de |
| `EMR_MANO_DIR` (default `<data>/body_models`) | `MANO_RIGHT.pkl` (also found in a `mano/` subfolder) | https://mano.is.tue.mpg.de |
