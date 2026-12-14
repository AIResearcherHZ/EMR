# Baselines

Every external method compared in the paper runs unmodified at a pinned commit in its own environment, scored by EMR's evaluators on identical clips and real-size objects (`scale=1.0`). Wrapper/converter glue is not bundled in this repo.

The [MetalBrew benchmark](any4hdmi_metalbrew.md) reports GMR and UMR smoothness separately because the target model hashes differ.

## Locomotion

Robots: G1 (29 DoF) & H2 (31 DoF), scored against SMPL-X references on MuJoCo.

| Method | Repo & Commit (Licence) | Input | Key setup & caveats |
|---|---|---|---|
| **GMR** | `YanjieZe/GMR` `@ 25f56db79a` (MIT) | LAFAN1 BVH / SMPL-X | Ships G1 & H2 (BVH only for H2; fixed 1.75 m height; skips frame 0 on SMPL-X; H2 head fixed 0) |
| **UMR** | `hanyang9/UMR` `@ d1cdaedaf6` (MIT) | SMPL-X | Unmodified defaults; scales world by height ratio (lowers global MPJPE) |
| **ProtoMotions (mink)** | `NVlabs/ProtoMotions` `v2.3` (`4a905b9981`, NVIDIA NC) | SMPL-X (`[N,165]`) | Added H2 robot config (no H2 shipped); `betas=0`; shifts root per frame to lowest body origin |
| **holosoma (OmniRetarget)** | `amazon-far/holosoma` `@ 79ba714239` (Apache-2.0, `mujoco==3.10.0`) | LAFAN1 BVH / SMPL-X | Added H2 config; un-mirrored LAFAN1 output; 2–3 fps so evaluated on `bench200` / 1/4 `bench1200` |
| **PHC (ASAP G1)** | `LeCAR-Lab/ASAP` `@ df5320cc47` (MIT) + `SMPLSim` `@ b5c0872050` | SMPL-H (66 dims) | G1 only, 23 DoF (wrists fixed 0); unscaled root height -> floats on crouch/lying clips |
| **SOMA-Retargeter** | `NVIDIA/soma-retargeter` `v0.2.1` (`cbdb2b494a`, Apache-2.0) | SOMA77 BVH | CPU Newton batch mode; scales by 0.785; strips 15 blend-in frames; no floor constraint |

*Excluded*: **PyRoki** (`chungmin99/pyroki` `@ 388e43e1fc`) OOMs GPU on 3k-frame clips and runs ~1.4 fps on CPU.

## Dexterous

Robots: SHARPA Wave & Dex5-1 (derived URDFs). Methods without wrist solve use shared CARD Eq. 7 wrist placement. Left hands mirrored to right.

| Method | Repo & Commit (Licence) | Input | Key setup & caveats |
|---|---|---|---|
| **CARD** | Paper reproduction (`arXiv 2610.36539`, annealed CEM) | Hand + anchors | SHARPA Wave on GRAB 100 only; timed on GPU |
| **DexPilot / AnyTeleop-K / P** | `dexsuite/dex-retargeting` `v0.5.0` (`3f56141bc8`, MIT) | Hand keypoints | Shadow Hand configs mapped to SHARPA (1.25x) / Dex5-1 (1.05x); only AnyTeleop-P solves wrist |
| **GeoRT** | `facebookresearch/GeoRT` `@ fb2075e2a3` (CC BY-NC 4.0) | Hand keypoints | Trained 2 h on 98 non-test GRAB s1 clips (41/89 GRAB bimanual clips overlap train -> optimistic); CPU mapped |
| **TopoRetarget** | `wuji-technology/toporetarget` `@ 039c540220` (MIT) | Keypoints + obj + CoACD | Solves 6-DoF wrist @ 50 Hz, resampled to 30 fps; per-body objects on ARCTIC |
| **OmniRetarget (hand port)** | `amazon-far/holosoma` `@ 79ba714239` (Apache-2.0) | Keypoints + obj + CoACD | Unmodified `InteractionMeshRetargeter` on hand+obj; 2.4% infeasible QPs skipped; no articulated ARCTIC |

*Excluded*: **PyRoki** (`@ 388e43e1fc`) ~0.2–0.4 fps on 1 core and > 20 GB RAM on > 700-frame clips.

## Human-object interaction

Evaluated on 32 GRAB clips (incl. 11 GRAB clips of `hoi_small17`) across the 4 G1/H2 + SHARPA/Dex5-1 robots, real-size objects (`scale=1.0`):

| Method | Repo & Commit (Licence) | Input & Object rule | Key caveats |
|---|---|---|---|
| **HOI-Retarget** | `leggedrobotics/hoi-retarget` `@ b341dad` (BSD-3) | GRAB SMPL-X + contact labels + obj (`--object_scale 1.0`, path scaled 0.83) | GMR init + CasADi/IPOPT; no hand-object collision; thick Dex5 palm shifts pads 26–29 mm deep |
| **OmniRetarget** | `amazon-far/holosoma` `@ 79ba714239` (Apache-2.0) | SMPL-H + obj (height-scaled XY, fixed Z0; no table) | Extended with SMPL-H fingers; on G1 table object sits ~0.2 m too high; H2 QP goes infeasible mid-clip |
| **RoboKit HOI** | `openrobokit/robokit` `@ 736f112` (MIT) | GRAB SMPL-X + labels + obj (height-scaled) | Ships G1+SHARPA (H2/Dex5 are unofficial ports); Warp CPU; shipped SHARPA hand axes disagree with model |
| **OTRetarget (Eden)** | `embodied-ai-nexus/Eden` `@ 787410a` (Apache-2.0, unofficial) | SMPL-X + obj + table (jointly optimized with robot) | Genesis backend (slower than Pinocchio); G1 SQP oscillates and moves object far from human path |

*Supplementary rows* also score stock rubber hands, tuned HOI-Retarget finger weights, fixed RoboKit SHARPA axes, and Eden with fixed object path.
