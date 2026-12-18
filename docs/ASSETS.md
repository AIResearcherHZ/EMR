# Assets & Shipped Configs

Robot URDFs/MJCFs are not tracked in git. Fetch and SHA-256 verify them into `EMR_ASSETS_DIR` (default `assets/`, gitignored):

```bash
uv run python scripts/setup/fetch_assets.py --check                   # fetch all 17 pinned groups + verify SHA-256
uv run python scripts/setup/fetch_assets.py --groups sharpa_wave      # single group
uv run python scripts/setup/fetch_assets.py --link-from <dir> --no-download --check   # offline symlink/junction reuse
uv run python scripts/setup/fetch_anchor1.py --check                  # optional: Anchor 1 ONNX + MuJoCo assets
```

Derived hands (run once after fetching): `derive_dex5.py`, `derive_rp_hand.py`, `derive_linker_hand.py`, `derive_revo2.py` under `scripts/setup/`.

---

## Pinned robot assets (`assets/robots/`)

| Path | What | Source | Commit | License | Used by |
|---|---|---|---|---|---|
| `robots/sharpa_wave/` | SHARPA Wave R/L hands (URDF, 22 meshes) | [sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) | `0d19cac602f46456b819e4b6a2c09a74982c9a3e` | Apache-2.0 | dexterous, HOI, teleop |
| `robots/unitree_g1/` | Unitree G1 29 DoF (`g1_29dof_rev_1_0.{urdf,xml}`) | [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion, HOI, parkour, teleop |
| `robots/unitree_h2/` | Unitree H2 31 DoF (`H2.urdf`) | same | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion, HOI, teleop |
| `robots/unitree_r1/` | Unitree R1 26 DoF (`R1.urdf`, fixed ankle linkage) | same | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion, teleop |
| `robots/unitree_r1_air/` | Unitree R1 Air 20 DoF (`R1_AIR.urdf`, no waist/wrist) | same | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | locomotion, teleop |
| `robots/unitree_dex5/` | Unitree Dex5-1 R/L vendor URDFs | same | `38a9b00ecbff0b70e85a7627eb9c65db9a2341f7` | BSD-3-Clause | source of `unitree_dex5_emr/` |
| `robots/unitree_dex5_emr/` | Derived Dex5-1 (tip frames, caps, convex hulls) | `scripts/setup/derive_dex5.py` | (derived) | BSD-3-Clause | dexterous, HOI, teleop |
| `robots/wuji_hand2/` | Wuji Hand 2.2 R/L hands (URDF, tactile pads) | [wuji-technology/wuji-description](https://github.com/wuji-technology/wuji-description) | `829c9aa27cb12c3a49d5b8d63c9869dd8f656702` | MIT | dexterous |
| `robots/agibot_a3/` | AgiBot Expedition A3 P1.0 31 DoF (`model.urdf`) | [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model) | `4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77` | MulanPSL-2.0 | locomotion, teleop |
| `robots/agibot_x2/` | AgiBot Lingxi X2 Ultra 31 DoF (`X2-Ultra.urdf`) | [AgibotTech/agibot_x2_urdf](https://github.com/AgibotTech/agibot_x2_urdf) | `575cc6b988f976c23550e0db85aa1e5475d3652d` | MulanPSL-2.0 | locomotion, teleop |
| `robots/booster_k1/` | Booster K1 22 DoF (`K1_22dof.urdf`) | [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) | `12a97516f57469078707afb587a5f84c1cb110d1` | BSD-3-Clause | locomotion, teleop |
| `robots/booster_t1/` | Booster T1 29 DoF (`T1_29dof.urdf`) | same | `12a97516f57469078707afb587a5f84c1cb110d1` | BSD-3-Clause | locomotion, teleop |
| `robots/tienkung/` | X-Humanoid Tien Kung 3.0 31 DoF (`tiangong3_emr.urdf`) | [Open-X-Humanoid/TienKung_URDF](https://github.com/Open-X-Humanoid/TienKung_URDF) | `d9f04ec2b950ba1c4858923f2f5621e4727a5ac2` | OpenAtom Open Hardware License 1.0 | locomotion, teleop |
| `robots/limx_oli/` | LimX Oli 31 DoF (`HU_D04_01_emr.urdf`) | [limxdynamics/humanoid-description](https://github.com/limxdynamics/humanoid-description) | `cfbacf6a8bf0e52f7fac98dcd34eedac0b9e9d30` | Apache-2.0 | locomotion, teleop |
| `robots/roboparty_rp1/` | RoboParty RP1 28 DoF (`rp1.urdf`) | [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) | `7b7d807e52cbec23f22f36444ed3129f082d76ca` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion, HOI, parkour, teleop |
| `robots/fourier_n1/` | Fourier N1 23 DoF (`N1_raw.urdf`) | [FFTAI/Wiki-GRx-MJCF](https://github.com/FFTAI/Wiki-GRx-MJCF) (`FourierN1`) | `3079af890e8db4d243e5729abfa9860ecf7487f6` | Apache-2.0 | locomotion, teleop |
| `robots/rp_hand/` | RoboParty RP Hand DH116S vendor URDFs | [Roboparty/rp_dexhand](https://github.com/Roboparty/rp_dexhand) | `338b53f0aeecff21e72ac2a6a76d45c74dfab9bb` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | source of `rp_hand_emr/` |
| `robots/rp_hand_emr/` | Derived RP Hand (tip frames, convex hulls) | `scripts/setup/derive_rp_hand.py` | (derived) | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | dexterous, HOI, teleop |
| `robots/engineai_pm01/` | EngineAI PM01 Edu 24 DoF (`serial_pm01_edu_emr.urdf`) | [engineai-robotics/engineai_robotics_description](https://github.com/engineai-robotics/engineai_robotics_description) | `c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion, teleop |
| `robots/engineai_t800/` | EngineAI T800 25 DoF (`serial_t800_emr.urdf`) | same | `c392a4dc95e3666db7fc746f3c4c3cd0e2dedb5e` | unspecified (upstream repo has no LICENSE file; user responsible for compliance) | locomotion, teleop |
| `robots/linker_hand_l20/` | Linker Hand L20 16+5 DoF vendor URDFs | [linker-bot/linkerhand-urdf](https://github.com/linker-bot/linkerhand-urdf) | `49f26021b0a91ff5c33150df22970c07bb548672` | Apache-2.0 | source of `linker_hand_l20_emr/` |
| `robots/linker_hand_l20_emr/` | Derived L20 (tip frames, `wrist_site`, convex hulls) | `scripts/setup/derive_linker_hand.py --models l20` | (derived) | Apache-2.0 | dexterous, teleop |
| `robots/linker_hand_o6/` | Linker Hand O6 6+5 DoF vendor URDFs | same | `49f26021b0a91ff5c33150df22970c07bb548672` | Apache-2.0 | source of `linker_hand_o6_emr/` |
| `robots/linker_hand_o6_emr/` | Derived O6 (tip/DIP/IP sites, convex hulls) | `scripts/setup/derive_linker_hand.py --models o6` | (derived) | Apache-2.0 | dexterous, teleop |
| `robots/brainco_revo2/` | BrainCo Revo2 6+5 DoF vendor URDFs | [BrainCoTech/revo2_description](https://github.com/BrainCoTech/revo2_description) | `92cc697c7fa691db59404ce52344f3969a5ef7a6` | Apache-2.0 | source of `brainco_revo2_emr/` |
| `robots/brainco_revo2_emr/` | Derived Revo2 (DIP/IP sites, convex hulls) | `scripts/setup/derive_revo2.py` | (derived) | Apache-2.0 | dexterous, teleop, Anchor 1 |

### Licences

Four groups (`roboparty_rp1`, `rp_hand`, `engineai_pm01`, `engineai_t800`) have **no upstream LICENSE file** ("unspecified (upstream repo has no LICENSE file; user responsible for compliance)"). EMR fetches them locally from pinned commits and ships only its own configs — never vendor files. Archon Robotics Anchor 1 weights (`assets/policies/anchor1/`) are licensed CC-BY-NC-4.0 by Archon Robotics.

### Checksums

`fetch_assets.py --check` verifies SHA-256 digests (`CHECKSUMS` in `scripts/setup/fetch_assets.py`) for every pinned vendor URDF/MJCF across all 17 groups and exits 1 on mismatch or missing files.

### Offline reuse and the `release/0.1` archive

Unpack any archived `<group>.tar.zst` bundle verified against `SHA256SUMS`, then link offline:

```bash
sha256sum -c SHA256SUMS
mkdir -p ../emr-assets-0.1 && for f in *.tar.zst; do zstd -dc "$f" | tar -xf - -C ../emr-assets-0.1; done
uv run python scripts/setup/fetch_assets.py --link-from ../emr-assets-0.1 --no-download --check
```

---

## Shipped with the package (`src/emr/configs/`)

| Configs (under `src/emr/configs/`) | Description | Rebuild script |
|---|---|---|
| `robots/{unitree_g1,unitree_h2,unitree_r1,unitree_r1_air,agibot_a3,agibot_x2,booster_k1,booster_t1,tienkung,limx_oli,fourier_n1,roboparty_rp1,engineai_pm01,engineai_t800}.json` | 14 humanoid definitions (links, joints, EEs, heights, eval keypoints) | hand-written |
| `robots/collision/<robot>{,_capsules,_floor_points}.yml` for `unitree_g1`, `unitree_h2`, `unitree_r1`, `unitree_r1_air`, `agibot_a3`, `agibot_x2`, `booster_k1`, `booster_t1`, `tienkung`, `limx_oli`, `fourier_n1`, `roboparty_rp1`, `engineai_pm01`, `engineai_t800`, plus `robots/collision/unitree_{g1,h2}_collision_geoms.yml` | Fitted collision spheres, foot/body floor points, and self-collision capsules (settings in each YAML `meta`) | `fit_collision_spheres.py`, `fit_collision_capsules.py`, `fit_floor_points.py` (`--extra eval`) |
| `locomotion/{smplx,soma}_to_{unitree_g1,unitree_h2,unitree_r1,unitree_r1_air,agibot_a3,agibot_x2,booster_k1,booster_t1,tienkung,limx_oli,fourier_n1,roboparty_rp1,engineai_pm01,engineai_t800}.json`, `locomotion/soma_to_agibot_a3_caltennis.json`, `locomotion/smplx_to_unitree_g1_omomo.json` | SOMA & SMPL-X locomotion IK configs (plus CalTennis A3 and OMOMO G1 presets) | hand-written; offsets verified by `matching_offsets_wxyz` |
| `robots/{sharpa_wave,unitree_dex5,wuji_hand2,rp_hand,linker_hand_l20,linker_hand_o6,brainco_revo2}.json` | 7 robot hand definitions (chains, semantic maps, pads, couplings) | hand-written |
| `dexterous/mano_to_{sharpa_wave,unitree_dex5,wuji_hand2,rp_hand,linker_hand_l20,linker_hand_o6,brainco_revo2}.json` | Dexterous task objectives & `fast` / `surface` / `surface_strict` presets | `tasks.dexterous.config.task_config_dict` |
| `dexterous/thumb_maps/{sharpa_wave,unitree_dex5,wuji_hand2,rp_hand,linker_hand_l20,linker_hand_o6,brainco_revo2}_grab_s1.json` | Eq. 8 affine thumb maps fitted on 20 non-manifest GRAB s1 clips | `scripts/setup/fit_thumb_map.py --robot <hand> --hand-template subject` |
| `robots/unitree_{g1,h2}_{sharpa_wave,dex5}.json`, `robots/roboparty_rp1_rp_hand.json`, `robots/collision/{unitree_g1_sharpa_wave,unitree_g1_dex5,unitree_h2_sharpa_wave,unitree_h2_dex5,roboparty_rp1_rp_hand}.yml` | 5 HOI humanoid+hand definitions & fitted collision sphere sets | `scripts/setup/build_hoi_robot.py --robot <robot> --write-config` |
| `parkour/parc_to_{unitree_g1,roboparty_rp1}.json`, `datasets/grab_{manifest,dev22}.json`, `benchmarks/*.json` | Parkour configs, GRAB evaluation lists, benchmark splits | See [PARKOUR.md](PARKOUR.md) & [benchmarks/](benchmarks/README.md) |

## Rebuildable caches (`cache/`, gitignored)

Delete any entry under `EMR_CACHE_DIR` (`cache/`) to rebuild automatically: `robots/*_geometry_*.npz` (hand geometry), `thumb_maps/*.npz`, `grab_anchors/` (contact anchors & cavity-filled solids), `geometry/` (certified mesh SDFs), and `jax/` (compiled XLA cache).
