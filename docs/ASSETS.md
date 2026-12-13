# Assets

Robot models are not tracked by git. They live under the assets root (`EMR_ASSETS_DIR`, default
`assets/`, gitignored) and are fetched, or linked from a local copy, by `scripts/setup/fetch_assets.py`.
Every asset is pinned to an upstream commit. Paths below are relative to the assets root.

| Path | What | Source | Commit | License | Used by |
|---|---|---|---|---|---|
| `robots/sharpa_wave/` | SHARPA Wave right hand (URDF, the 22 meshes it references) and left hand in `left/` (same), LICENSE / NOTICE | [sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml), `wave_01/right_sharpa_wave`, `wave_01/left_sharpa_wave` | `0d19cac602f46456b819e4b6a2c09a74982c9a3e` | Apache-2.0 | dexterous task, HOI task, tests |
| `robots/unitree_g1/` | Unitree G1 (URDF / MJCF, meshes) | [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros), `robots/g1_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (implemented, `g1_29dof_rev_1_0.urdf`; evaluation and sphere fitting: `g1_29dof_rev_1_0.xml`), tests |
| `robots/unitree_h2/` | Unitree H2 (URDF / MJCF, meshes) | same, `robots/h2_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (implemented, `H2.urdf` for the solver, the evaluation and the sphere fitting), tests |
| `robots/unitree_r1/` | Unitree R1 (`R1.urdf` 26 DoF: 12 leg, 2 waist, 10 arm, 2 head; STL meshes; no MJCF), LICENSE | same, `robots/r1_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (`R1.urdf` for solver, evaluation and sphere/capsule/floor-point fitting), streaming teleoperation, tests |
| `robots/unitree_r1_air/` | Unitree R1 Air (`R1_AIR.urdf` 20 DoF: 12 leg, 8 arm; STL meshes; no MJCF), LICENSE | same, `robots/r1_air_description` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion task (`R1_AIR.urdf` for solver, evaluation and sphere/capsule/floor-point fitting), streaming teleoperation, tests |
| `robots/unitree_dex5/` | Unitree Dex5-1 hands (left and right URDF, meshes) | same, `robots/dexterous_hand_description/dex5_1` | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | source of `robots/unitree_dex5_emr/` |
| `robots/unitree_dex5_emr/` | Dex5-1 hands derived for EMR: the vendor URDFs plus fixed fingertip links `<finger>_tip_{R,L}`, convex-hull collision meshes (`collision/`; the vendor meshes carry internal CAD parts; the palm as a union of 5 mm slab hulls) and, on the right hand, fingertip caps `<finger>_cap_R` (the distal pads' extra component); `meshes/` links to the vendor meshes | `scripts/setup/derive_dex5.py` from `robots/unitree_dex5/` | (derived) | BSD-3-Clause | dexterous task, HOI task, tests |
| `robots/wuji_hand2/` | Wuji Hand 2.2 right and left hands (URDFs, the 27 meshes each references, tactile fingertip sensor pads), LICENSE | [wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description), `hand2/hand2_2/body` | `829c9aa27cb12c3a49d5b8d63c9869dd8f656702` | MIT | dexterous task, tests |
| `robots/agibot_a3/` | AgiBot Expedition A3 (P1.0, `a3_p1d0`: URDF / MJCF, meshes, LICENSE.txt) | [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model), `a3_p1d0` | `4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77` | MulanPSL-2.0 | locomotion task (`urdf/model.urdf` for solver, evaluation and sphere/capsule/floor-point fitting), tests |
| `robots/agibot_x2/` | AgiBot Lingxi X2 Ultra, new version (`X2_URDF-v1.4.0`: URDF / MJCF, meshes, LICENSE) | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf), `X2_URDF-v1.4.0` | `575cc6b988f976c23550e0db85aa1e5475d3652d` | MulanPSL-2.0 | locomotion task (`X2-Ultra.urdf` for solver, evaluation and fitting), tests |
| `robots/booster_k1/` | Booster Robotics K1 (URDF / MJCF variants, meshes), LICENSE | [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets), `robots/K1` | `12a97516f57469078707afb587a5f84c1cb110d1` | BSD-3-Clause | locomotion task (`K1_22dof.urdf` for solver, evaluation and fitting), tests |
| `robots/booster_t1/` | Booster Robotics T1 (URDF / MJCF variants, meshes), LICENSE | same, `robots/T1` | `12a97516f57469078707afb587a5f84c1cb110d1` | BSD-3-Clause | locomotion task (`T1_29dof.urdf`, the 7-DoF-arm variant, for solver, evaluation and fitting), tests |
| `robots/tienkung/` | X-Humanoid Tien Kung 3.0 (`tiangong3` URDF V3, meshes), LICENSE (the upstream `licence`), plus `urdf/tiangong3_emr.urdf`: mesh URIs made relative, meshes over 40k triangles vertex-clustered into `meshes_emr/` (MuJoCo reads at most 200k); kinematics unchanged | [Open-X-Humanoid/TienKung_URDF](https://github.com/Open-X-Humanoid/TienKung_URDF), `tiangong3_urdf`; derived URDF by `fetch_assets.py` | `d9f04ec2b950ba1c4858923f2f5621e4727a5ac2` | OpenAtom Open Hardware License 1.0 | locomotion task (`urdf/tiangong3_emr.urdf` for solver, evaluation and fitting), tests |
| `robots/limx_oli/` | LimX Dynamics Oli (`HU_D04_01`: URDF, meshes, MJCF `xml/`, LICENSE; the USD files are not fetched), plus `urdf/HU_D04_01_emr.urdf`: the `package://HU_D04_description/` mesh URIs made relative; kinematics unchanged | [limxdynamics/humanoid-description](https://github.com/limxdynamics/humanoid-description), `HU_D04_description`; derived URDF by `fetch_assets.py` | `cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30` | Apache-2.0 | locomotion task (`urdf/HU_D04_01_emr.urdf` for solver, evaluation and fitting), teleop, tests |
| `robots/roboparty_rp1/` | RoboParty RP1 humanoid (`urdf/rp1.urdf` 28 DoF body, `urdf/rp1_hand.urdf` 50-joint body+hands, `urdf/rp1_hand_fixed.urdf`, `mjcf/`, meshes; the repository has no licence file) | [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) | `7b7d807e52cbec23f22f36444ed3129f082d76ca` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion task (`urdf/rp1.urdf` for solver, evaluation and fitting), HOI task (`roboparty_rp1_rp_hand`), tests |
| `robots/fourier_n1/` | Fourier N1 (`models/N1`: `urdf/N1_raw.urdf` 23 DoF, `urdf/N1_rotor.urdf`, `scene/N1_raw_refine.xml` MJCF, STL meshes), LICENSE | [FFTAI/Wiki-GRx-MJCF](https://github.com/FFTAI/Wiki-GRx-MJCF) (branch `FourierN1`), `models/N1` | `3079af890e8db4d243e5729abfa9860ecf7487f6` | Apache-2.0 | locomotion task (`urdf/N1_raw.urdf` for solver, evaluation and sphere/capsule/floor-point fitting), tests |
| `robots/rp_hand/` | RoboParty RP Hand (`DH116S-{R,L}000-A1`: right and left URDF / MJCF, STL meshes; 6 active revolute joints + 5 linear `<mimic>` joints + 5 fixed elastomer pad links per hand), the repository's `LICENSES.md` (no repository licence selected; `DH116S-*/package.xml` declares BSD) and `NOTICE.md` | [Roboparty/rp_dexhand](https://github.com/Roboparty/rp_dexhand) (repository metadata) and its release asset [`DH116S_URDF_MJCF_Files_2026_4_9.7z`](https://github.com/Roboparty/rp_dexhand/releases/download/resources-2026.10.05/DH116S_URDF_MJCF_Files_2026_4_9.7z) (SHA-256 `8143715828fe7196ff2906aee25f929c1b5b15127d6b6c45c66fd93e60560617`, checked at download) | `338b53f0aeecff21e72ac2a6a76d45c74dfab9bb` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | source of `robots/rp_hand_emr/` |
| `robots/rp_hand_emr/` | RP Hand (`DH116S-{R,L}000-A1`) URDFs derived for EMR: relative mesh paths, fixed fingertip links `<finger>_tip_{R,L}`, watertight convex-hull collision meshes (`collision/`; 5 mm `+z` slab union on `base_link`); `meshes/` links to the vendor meshes | `scripts/setup/derive_rp_hand.py` from `robots/rp_hand/` | (derived) | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | dexterous task (`rp_hand`), HOI task (`roboparty_rp1_rp_hand`), tests |
| `robots/engineai_pm01/` | EngineAI PM01 Edu (`pm01_edu` folder, v2: `urdf/serial_pm01_edu.urdf` 24 DoF, 12 leg, 1 waist, 10 arm, 1 head, serial ankles; the closed-chain ankle variants, MJCF, COLLADA meshes with the vendor's same-named OBJ copies, STL), the repository's `README_EN.md`, plus `urdf/serial_pm01_edu_emr.urdf`: COLLADA mesh URIs pointed at the OBJ copies, the other mesh URIs made relative, every link's visual mesh as its collision geometry (the vendor's 36 spheres, cylinders and boxes leave gaps along the limbs), the 2 cm foot-frame marker spheres dropped; kinematics, inertias and limits unchanged | [engineai-robotics/engineai_robotics_description](https://github.com/engineai-robotics/engineai_robotics_description), `pm01_edu`; derived URDF by `fetch_assets.py` | `c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion task (`urdf/serial_pm01_edu_emr.urdf` for solver, evaluation and fitting), streaming teleoperation, tests |
| `robots/engineai_t800/` | EngineAI T800 (`t800` folder, v1.1: `urdf/serial_t800.urdf` 25 DoF, 12 leg, 1 waist, 10 arm, 2 head, serial ankles; MJCF, meshes, head sensor STLs), the repository's `README_EN.md`, plus `urdf/serial_t800_emr.urdf` derived as for PM01 (and written with LF line endings: the vendor URDF has CRLF) | same, `t800` | `c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion task (`urdf/serial_t800_emr.urdf` for solver, evaluation and fitting), streaming teleoperation, tests |
| `robots/linker_hand_l20/` | LinkerBot Linker Hand L20 right and left hands (`right/linkerhand_l20_right.urdf`, `left/linkerhand_l20_left.urdf`, STL meshes; 16 active revolute joints + 5 linear `<mimic>` joints per hand), LICENSE | [linker-bot/linkerhand-urdf](https://github.com/linker-bot/linkerhand-urdf), `L20` | `49f26021b0a91ff5c33150df22970c07bb548672` | Apache-2.0 | source of `robots/linker_hand_l20_emr/` |
| `robots/linker_hand_l20_emr/` | Linker Hand L20 URDFs derived for EMR (`{right,left}/linkerhand_l20_{right,left}_emr.urdf`): fixed fingertip links `<finger>_tip`, a wrist link `wrist_site` fixed 34 mm up the palm link's forearm stub (the human wrist keypoint; the vendor root sits at the stub's base), watertight convex-hull collision meshes (`collision/`; the palm as a union of 5 mm `z` slab hulls); kinematics, limits and mimic laws unchanged; `meshes/` links to the vendor meshes | `scripts/setup/derive_linker_hand.py --models l20` from `robots/linker_hand_l20/` | (derived) | Apache-2.0 | dexterous task (`linker_hand_l20`), teleoperation, tests |
| `robots/linker_hand_o6/` | LinkerBot Linker Hand O6 right and left hands (`right/linkerhand_o6_right.urdf`, `left/linkerhand_o6_left.urdf`, GLB visual and OBJ collision meshes; 6 active revolute joints + 5 linear `<mimic>` joints per hand), LICENSE | same, `O6` | `49f26021b0a91ff5c33150df22970c07bb548672` | Apache-2.0 | source of `robots/linker_hand_o6_emr/` |
| `robots/linker_hand_o6_emr/` | Linker Hand O6 URDFs derived for EMR (`{right,left}/linkerhand_o6_{right,left}_emr.urdf`): fixed fingertip links `{rh,lh}_<finger>_tip`, DIP links `{rh,lh}_<finger>_dip_site` and thumb IP link `{rh,lh}_thumb_ip_site` (21-keypoint consumers), watertight convex-hull collision meshes of the visual meshes (`collision/`; palm slab union); kinematics, limits and mimic laws unchanged; `meshes/` links to the vendor meshes | `scripts/setup/derive_linker_hand.py --models o6` from `robots/linker_hand_o6/` | (derived) | Apache-2.0 | dexterous task (`linker_hand_o6`), teleoperation, tests |
| `robots/brainco_revo2/` | BrainCo Revo2 right and left hands (`urdf/revo2_{right,left}_hand.urdf`, the STL meshes they reference; 6 active revolute joints + 5 linear `<mimic>` joints + 5 fixed tactile pad links `<side>_<finger>_touch_link` per hand), LICENSE | [BrainCoTech/revo2_description](https://github.com/BrainCoTech/revo2_description) | `92cc697c7fa691db59404ce52344f3969a5ef7a6` | Apache-2.0 | source of `robots/brainco_revo2_emr/` |
| `robots/brainco_revo2_emr/` | Revo2 URDFs derived for EMR (`revo2_{right,left}_hand_emr.urdf`): relative mesh paths, DIP links `<side>_<finger>_dip_site` and thumb IP link `<side>_thumb_ip_site` (21-keypoint consumers), watertight convex collision shells of every mesh a link names (`collision/`; the vendor's thenar cover and thumb shell are visual meshes only; the palm as a union of 5 mm `z` slab hulls); kinematics, limits, mimic laws and the vendor fingertip frames `<side>_<finger>_tip_link` unchanged; `meshes/` links to the vendor meshes | `scripts/setup/derive_revo2.py` from `robots/brainco_revo2/` | (derived) | Apache-2.0 | dexterous task (`brainco_revo2`), teleoperation, tests |

The SHARPA Wave URDF is used unmodified; only the meshes it references are kept. Every downloaded
folder gets a `SOURCE.txt` with the source, commit and licence. A folder linked with `--link-from` gets
none: its pinned checksums ([below](#checksums)) are its provenance check.

### Licences

Four asset groups have no licence from their upstream repository: `roboparty_rp1`, `rp_hand` (its
`LICENSES.md` says that no repository licence has been selected; `DH116S-*/package.xml` carries a `BSD`
tag), `engineai_pm01` and `engineai_t800`. Their licence is **unspecified (upstream repo has no LICENSE file; user responsible for compliance)**.
`fetch_assets.py` fetches them from the pinned commit for local use, EMR does not redistribute them, and
whether a use is allowed is for the user to settle with the vendor. The registry entries built on them
are `roboparty_rp1`, `rp_hand`, `roboparty_rp1_rp_hand`, `engineai_pm01` and `engineai_t800`. For them EMR
ships only its own configs (joint maps, fitted collision spheres, capsules and floor points, a thumb map),
no vendor file.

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

Unitree R1: `R1.urdf` has 26 revolute joints (12 leg, 2 waist: roll then yaw, 10 arm with one wrist roll each,
2 head) and 14 fixed joints; its floating base joint is commented out and frax adds the floating base. unitree_ros
ships no MJCF for it, so EMR evaluates on `R1.urdf` compiled by MuJoCo (with a free joint and a floor), like the H2.
The ankle pitches before it rolls at the same origin, so the foot is `ankle_roll_link`. Unlike the H2's crank, the
R1's parallel ankle linkage is in the URDF tree, as fixed links: the cranks `ankle_{A,B}_link` and rods
`ankle_{A,B}_rod_link` on the shank and the knobs `ankle_constraint_{A,B}_link` on the foot. Fixed links have no
joint, so frax and MuJoCo fuse them into their moving parents and the linkage moves rigidly with the shank or the
foot; the cranks and knobs keep their collision meshes, the rods have none (they count for the capsules and floor
points, see the config row below).

Unitree R1 Air: `R1_AIR.urdf` has 20 revolute joints (12 leg, 8 arm: shoulder pitch, roll, yaw and elbow) and 13 fixed
joints. Its legs, ankle linkage, shoulders and elbows are the R1's (same joint frames and limits, the same leg meshes),
evaluated the same way (MuJoCo-compiled URDF, the ankle linkage fused into the shank and the foot). It has no waist,
wrist or head joints: `pelvis_link` is one rigid pelvis-torso-head shell, and `left/right_elbow_link` the forearm with
the hand.

EngineAI PM01 Edu and T800: the serial-ankle URDFs (`serial_pm01_edu.urdf`, `serial_t800.urdf`) are used, through
the derived `*_emr.urdf` copies written by `fetch_assets.py` (see the table). The upstream repository carries no
licence file ([Licences](#licences)); `SOURCE.txt` records this and `README_EN.md` is copied as it is. Neither robot has a wrist:
the hands are rigid on the forearm-twist links (`LINK_ELBOW_YAW_L/R`), like Booster K1's.

```bash
uv run python scripts/setup/fetch_assets.py --check                 # download (git, pinned commits), then verify
uv run python scripts/setup/fetch_assets.py --groups sharpa_wave    # one group
uv run python scripts/setup/fetch_assets.py --link-from ../other_project/assets --link-from ../unitree_ros --no-download --check
```

`--link-from DIR` accepts an assets root laid out like ours (e.g. another checkout's `assets/`) or a
unitree_ros checkout, and creates relative symlinks. On Windows, symlinks need Developer Mode or an
administrator shell; without them a folder is linked as a directory junction (copied when the junction
fails) and a file is copied. Groups already present are kept (`--force` replaces them).

### Checksums

`--check` verifies the SHA-256 of every vendor model file EMR reads, in every requested group (all 17 by
default): the URDF and MJCF files the robot configs name (solver, evaluation and collision-fitting models)
and the vendor files the derive scripts read, 35 files in all (`CHECKSUMS` in `fetch_assets.py`; each
digest equals the upstream file at the pinned commit). It prints one line per file (`ok`,
`CHECKSUM MISMATCH` or `missing`) and exits 1 unless every file matches; a requested group without pinned
checksums fails as well. Derived files (the `*_emr.urdf` copies written by `fetch_assets.py`, the `*_emr/`
folders of the derive scripts) are not pinned. Nor is the SHARPA Wave left hand yet
(`left/left_sharpa_wave.urdf`, SHA-256 `4cf9fcf07a4545b538995c6c17aaf1a5768e61541b11b1cc385026da3626bad8` at
the pinned commit): copies linked from before the left hand was fetched lack it.

### Offline reuse and the `release/0.1` archive

Every group is pinned to a commit and its model files to SHA-256, so a copy of the assets at those
commits can stand in for the download: another checkout's `assets/`, a unitree_ros checkout, or the
asset archive of the `release/0.1` line. The maintainers archive the assets at the line's tag: one
`<group>.tar.zst` per group (`robots/<folder>/` with its `SOURCE.txt`, derived folders included), a
`manifest.json` (repository, commit, licence and the SHA-256 of every file per group) and `SHA256SUMS`.
The licence-unspecified groups ([Licences](#licences)) are archived privately and never published. To
set up offline from such an archive, e.g. after an upstream repository moved or disappeared:

```bash
sha256sum -c SHA256SUMS                                   # the archives are intact
mkdir -p ../emr-assets-0.1
for f in *.tar.zst; do zstd -dc "$f" | tar -xf - -C ../emr-assets-0.1; done   # robots/<folder>/ per group
uv run python scripts/setup/fetch_assets.py --link-from ../emr-assets-0.1 --no-download --check
uv run python scripts/setup/derive_dex5.py && uv run python scripts/setup/derive_rp_hand.py \
    && uv run python scripts/setup/derive_linker_hand.py && uv run python scripts/setup/derive_revo2.py
```

`--check` must print `ok` for every file and exit 0. The links point into the unpacked folder, so keep
it. A copy at another commit fails `--check`; on `release/0.1` a pin is never changed silently, only in a
declared patch release (with the same file hashes when upstream merely moved).

## Shipped with the package (tracked configs)

| Path (under `src/emr/configs/`) | What | How to rebuild |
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
| `robots/{agibot_x2,booster_k1,booster_t1,tienkung}.json`, `robots/collision/<robot>{,_capsules,_floor_points}.yml` | humanoid configs of AgiBot X2 Ultra (31 DoF), Booster K1 (22), T1 (29) and Tien Kung 3.0 (31): joints, end effectors, base and ankle heights, evaluation keypoints (K1: wrist points on the forearm, it has no wrist link), fitted collision spheres with their self-collision pairs, self-collision capsules and body floor points | hand-written from each robot's URDF; collision and floor sets by `fit_collision_spheres.py --write-config --set-default`, `fit_collision_capsules.py` (settings in each YAML's `meta`), `fit_floor_points.py` |
| `locomotion/{smplx,soma}_to_{agibot_x2,booster_k1,booster_t1,tienkung}.json` | SMPL-X / SOMA -> robot locomotion IK configs: the G1 frame table with each robot's links, offsets from the zero pose (X2: arms at 78 deg for its 12 deg shoulder mount), head locked at 0; T1 and K1 (no waist pitch / roll) turn the trunk with the human lower spine (`spine1`); T1 scales from the legs alone (short legs) | hand-written; offsets verified against `matching_offsets_wxyz` (tests/test_robot_<robot>.py) |
| `robots/limx_oli.json`, `robots/collision/limx_oli{,_capsules,_floor_points}.yml`, `locomotion/{smplx,soma}_to_limx_oli.json` | LimX Dynamics Oli (31 DoF) humanoid config: joints, end effectors, base and ankle heights, evaluation keypoints; the evaluation scores the foot's visual mesh (`evaluation.supplement_links`, `foot_geometry: "visual"`), as the URDF's only foot collision geom is a 2 cm sole box whose corners stick out of the rounded sole; 349 fitted collision spheres with 110 floor points per foot, 38 self-collision capsules (the feet unshrunk) and 2,194 body floor points; SMPL-X / SOMA locomotion IK configs (the G1 frame table with Oli's links, offsets from the zero pose, no elbow hyperextension, head locked at 0) | hand-written from `HU_D04_01.urdf`; collision and floor sets by `fit_collision_spheres.py --write-config --set-default`, `fit_collision_capsules.py` (settings in the YAML's `meta`), `fit_floor_points.py`; offsets verified against `matching_offsets_wxyz` (`tests/test_robot_limx_oli.py`) |
| `robots/fourier_n1.json`, `robots/collision/fourier_n1{,_capsules,_floor_points}.yml`, `locomotion/{smplx,soma}_to_fourier_n1.json` | Fourier N1 (23 DoF: 12 leg, 1 waist yaw, 10 arm with one wrist yaw each, ball hands) humanoid config (evaluation wrist keypoints at the start of the ball hand, 8.45 cm past the mid-forearm wrist yaw), 239 fitted collision spheres with 229 self-collision link pairs, 31 self-collision capsules (two on the hand and both foot links, 2 mm shrink), 2,201 body floor points, and the SMPL-X / SOMA locomotion IK configs (no hand frame: the arms follow the human shoulder and elbow rotations) | hand-written from `urdf/N1_raw.urdf`; collision and floor sets by `fit_collision_spheres.py --write-config --set-default`, `fit_collision_capsules.py --two-links hand_yaw,foot --shrink-mm 2`, `fit_floor_points.py`; offsets verified against `matching_offsets_wxyz` (`tests/test_robot_fourier_n1.py`) |
| `robots/{engineai_pm01,engineai_t800}.json`, `robots/collision/<robot>{,_capsules,_floor_points}.yml` | humanoid configs of EngineAI PM01 Edu (24 DoF) and T800 (25 DoF): joints, end effectors (hands on the forearm-twist axis where the claw / fist begins, feet under the sole middle), base and ankle heights, evaluation keypoints on the limb lines (shoulders where the shoulder pitch axis crosses the upper-arm twist axis, wrists on the forearm-twist axis; PM01's hips where the canted hip pitch axis crosses the hip roll axis, T800's elbows in the hinge plane through the shoulder), fitted collision spheres (PM01: 250, T800: 315) with their self-collision pairs, self-collision capsules (31 / 32; two on the forearm-and-hand and ankle links; PM01's pelvis capsule not shrunk, its claws and hip yaw housings pass close to the pelvis) and body floor points (2,505 / 2,771) | hand-written from each derived URDF; collision and floor sets by `fit_collision_spheres.py --write-config --set-default`, `fit_collision_capsules.py --two-links ELBOW_YAW,ANKLE` (PM01: `--shrink-links HIP,KNEE,ANKLE,TORSO,HEAD,SHOULDER,ELBOW`), `fit_floor_points.py` |
| `locomotion/{smplx,soma}_to_{engineai_pm01,engineai_t800}.json` | SMPL-X / SOMA -> EngineAI locomotion IK configs: the G1 frame table with the EngineAI links, no hand frame (no wrist), the pelvis turned with the human `spine1` (one waist yaw joint), offsets from the zero pose (arms hanging 3.6 / 4.1 deg out, forearm and leg lines as measured), scale from the legs alone, hips narrowed against a flipped leg branch, self-collision margin 6 mm, head locked at 0 | hand-written; offsets verified against `matching_offsets_wxyz` (tests/test_robot_engineai.py) |
| `robots/roboparty_rp1.json`, `robots/collision/roboparty_rp1{,_capsules,_floor_points}.yml`, `locomotion/{smplx,soma}_to_roboparty_rp1.json` | RoboParty RP1 (28 DoF: 12 leg, 2 waist, 14 arm; no head joints) humanoid config, 284 fitted collision spheres with 152 foot floor points, 35 self-collision capsules (two on the wrist-pitch and ankle links) and 2,423 body floor points on 27 links, and the SMPL-X / SOMA locomotion IK configs | hand-written from `urdf/rp1.urdf`; collision and floor sets by `fit_collision_spheres.py`, `fit_collision_capsules.py --two-links wrist_pitch,ankle`, `fit_floor_points.py` (settings in each YAML's `meta`); offsets verified against `matching_offsets_wxyz` (`tests/test_robot_roboparty_rp1.py`) |
| `robots/unitree_r1.json`, `robots/collision/unitree_r1{,_capsules,_floor_points}.yml`, `locomotion/{smplx,soma}_to_unitree_r1.json` | Unitree R1 (26 DoF: 12 leg, 2 waist, 10 arm with one wrist roll each, 2 head) humanoid config (evaluation keypoints moved along the knee / elbow axes onto the limb planes, hips and shoulders where the roll axis passes the yaw axis), 245 fitted collision spheres with 296 self-collision link pairs and 88 / 93 foot floor points, 34 self-collision capsules (two on the hand-stub, foot, ankle-pitch and torso links; the knee capsules also fitted around the lower shank and the ankle rods, `--supplement-links`; radii 1 mm under the geometry on the hand-stub, hip and foot links, 5 mm elsewhere), 1,992 body floor points on 25 links, and the SMPL-X / SOMA locomotion IK configs (RP1's frame table; the wrist link tracks the human wrist position only, the roll-only wrist cannot follow the hand rotation; head locked at 0) | hand-written from `R1.urdf`; collision and floor sets by `fit_collision_spheres.py --write-config`, `fit_collision_capsules.py --mirror --two-links wrist_roll,ankle_roll,waist_yaw --supplement-links left_knee_link,right_knee_link --shrink-mm-links wrist_roll=1,hip_pitch=1,hip_roll=1,hip_yaw=1,ankle_roll=1`, `fit_floor_points.py` (settings in each YAML's `meta`); offsets verified against `matching_offsets_wxyz` (`tests/test_robot_unitree_r1.py`) |
| `robots/unitree_r1_air.json`, `robots/collision/unitree_r1_air{,_capsules,_floor_points}.yml`, `locomotion/{smplx,soma}_to_unitree_r1_air.json` | Unitree R1 Air (20 DoF: 12 leg, 8 arm; no waist, wrist or head joints) humanoid config (the R1's keypoints; the wrist keypoints and hand end effectors at the R1's wrist point on the forearm-and-hand link, the torso keypoint where the R1's waist places its torso), 198 fitted collision spheres with 166 self-collision link pairs and 88 / 93 foot floor points, 28 self-collision capsules (two on the pelvis-torso-head shell, the forearm-and-hand links, the feet and the ankle-pitch links; the knee capsules also fitted around the lower shank and the ankle rods, `--supplement-links`; radii 1 mm under the geometry on the forearm-and-hand, hip and foot links, 5 mm elsewhere), 1,573 body floor points on 19 links, and the SMPL-X / SOMA locomotion IK configs (the R1's without the joints the Air lacks: the pelvis takes the human spine1 rotation, no torso or wrist frame, the upper-body scaling chain ends at the elbow; the torso / shoulder-yaw pairs, which the sphere set drops, put back as `extra_pairs`) | hand-written from `R1_AIR.urdf` and the R1 config; collision and floor sets by `fit_collision_spheres.py --write-config`, `fit_collision_capsules.py --mirror --two-links elbow,ankle_roll,pelvis --supplement-links left_knee_link,right_knee_link --shrink-mm-links elbow=1,hip_pitch=1,hip_roll=1,hip_yaw=1,ankle_roll=1`, `fit_floor_points.py` (settings in each YAML's `meta`); offsets verified against `matching_offsets_wxyz` (`tests/test_robot_unitree_r1_air.py`) |
| `robots/rp_hand.json`, `dexterous/mano_to_rp_hand.json`, `dexterous/thumb_maps/rp_hand_grab_s1.json` | RoboParty RP Hand config (finger chains on the derived `rp_hand_emr` URDFs, semantic map, pad links), its task config (the Dex5-1 objective and frax settings, 2 mm hard-test floor in `surface_strict`) and its thumb map (held-out error 3.1 deg mean) | config hand-written; task config copied from `mano_to_unitree_dex5.json` with the robot's thumb map; the map by `scripts/setup/fit_thumb_map.py --robot rp_hand --hand-template subject --out ...` |
| `dexterous/thumb_maps/sharpa_wave_grab_s1.json` | Eq. 8 thumb map fitted on 720 frames of 20 GRAB s1 clips outside the evaluation manifest | `scripts/setup/fit_thumb_map.py --hand-template subject` (needs GRAB, MANO and the GRAB subject hand templates) |
| `dexterous/thumb_maps/unitree_dex5_grab_s1.json` | the same fit for the Dex5-1 (held-out error 1.9 deg mean) | `scripts/setup/fit_thumb_map.py --robot unitree_dex5 --hand-template subject --out ...` |
| `dexterous/thumb_maps/wuji_hand2_grab_s1.json` | the same fit for Wuji Hand 2.2 (held-out error 4.7 deg mean) | `scripts/setup/fit_thumb_map.py --robot wuji_hand2 --hand-template subject --out ...` |
| `robots/linker_hand_l20.json`, `robots/linker_hand_o6.json` | Linker Hand L20 / O6 configs: finger chains on the derived URDFs (O6: two-segment fingers, `FUSED_SEGMENTS`), semantic map, URDF mimic laws as the couplings (O6: equal to the vendor MJCF's), the L20 hand centre on `wrist_site`, the O6 thumb metacarpal out of the palm test | hand-written |
| `dexterous/mano_to_linker_hand_l20.json`, `dexterous/mano_to_linker_hand_o6.json` | the Dex5-1 objective and frax settings (2 mm hard-test floor in `surface_strict`) with each hand's thumb map | copied from `mano_to_unitree_dex5.json` with the robot's thumb map |
| `dexterous/thumb_maps/linker_hand_l20_grab_s1.json`, `dexterous/thumb_maps/linker_hand_o6_grab_s1.json` | the same fit for the Linker Hand L20 (held-out error 3.9 deg mean) and O6 (2.1 deg) | `scripts/setup/fit_thumb_map.py --robot linker_hand_<l20,o6> --hand-template subject --out ...` |
| `robots/brainco_revo2.json` | BrainCo Revo2 config: two-segment fingers (`FUSED_SEGMENTS`) on the derived URDF, semantic map, URDF mimic laws as the couplings (the middle / ring / pinky MCP ranges end where their PIP followers reach their limits), distal pads with their tactile pad links, the thumb's middle link out of the palm test | hand-written |
| `dexterous/mano_to_brainco_revo2.json` | the Linker Hand O6 objective and frax settings with the Revo2 thumb map and a 1 mm finger-finger self margin (`m_self_mm`: adjacent fingers flexing together come within 1.5 mm of each other and their shells never touch) | copied from `mano_to_linker_hand_o6.json` with the robot's thumb map and `m_self_mm` |
| `dexterous/thumb_maps/brainco_revo2_grab_s1.json` | the same fit for the BrainCo Revo2 (held-out error 3.6 deg mean) | `scripts/setup/fit_thumb_map.py --robot brainco_revo2 --exclude-manifest src/emr/configs/datasets/grab_manifest.json --hand-template subject --out ...` |
| `datasets/grab_manifest.json` | the 100 GRAB evaluation clips | `datasets.grab.build_manifest` (rule `select_clips`: right-hand contact >= 1 s, round-robin over objects in SHA-1 order) |
| `datasets/grab_dev22.json` | a 22-clip subset of the GRAB 100 evaluation manifest for quick comparisons (`scripts/eval/compare_dexterous_runs.py --subset`) | fixed list |

The thumb maps are tracked because the published numbers need them bit for bit: a refit selects
the same clips and reproduces the fit errors, but `A` and `b` can differ by a few 1e-6 (the per-frame
least squares are not bit-reproducible across thread counts).

The other clip lists and splits (`configs/benchmarks/*.json`, the rest of `configs/datasets/`) are
described in [docs/benchmarks/](benchmarks/README.md) (one page per task). The humanoids with hands
(`robots/unitree_{g1,h2}_{sharpa_wave,dex5}.json` and `robots/roboparty_rp1_rp_hand.json`, RP1 with an RP
Hand on each wrist: body, hand and mount, hand-written) get their collision spheres
(`robots/collision/<robot>.yml` and the config's `fitted` sphere set; RP1 + RP Hand: 652 spheres) from
`scripts/setup/build_hoi_robot.py --robot <robot> --write-config` (its docstring has the exact commands
of the G1 / H2 robots; the settings of every set are in its YAML `meta`).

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
