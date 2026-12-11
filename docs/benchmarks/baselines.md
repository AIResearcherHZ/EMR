# Baselines

For the fixed-base MetalBrew comparison, GMR and EMR outputs are paired by clip, target MJCF digest and frame rate. See the [Any4HDMI comparison](any4hdmi_metalbrew.md) for the evaluated split.

Every method EMR is compared with, per task: where its code comes from (repository, exact commit
or release, licence), what it reads, what we configured, how the object is handled, the known
caveats. The datasets, splits, metrics and EMR's own runs are in [locomotion.md](locomotion.md),
[dexterous.md](dexterous.md) and [hoi.md](hoi.md); the results of every method are reported in the
paper.

Rules, for every task:

- Each baseline runs from its own repository at a pinned commit, in its own environment, with its
  own solver and its own defaults. Its code is not modified.
- What we add is limited to (a) robot and scene configuration where a method has no entry for a
  robot or hand (listed per method), (b) hand extensions written with the method's own
  configuration types where it has no fingers (HOI), and (c) glue: input conversion into the
  method's format and conversion of its output into the task's result format (quaternion order,
  joints by name, unused joints listed as fixed, dropped leading frames recorded).
- No baseline uses any part of EMR (solver, contact anchors as targets, smoothing, initial poses)
  unless the method itself takes that input; the contact anchors and object convex parts are shared
  inputs where a method reads such data.
- Every output is scored by EMR's evaluator of the task, on the same clips, against the same human
  reference.
- Speed is each method's own solve time only (no start-up, compilation, loading, training or
  writing), on the CPU of the same machine unless stated.

The code that runs the baselines (runner wrappers, input and output converters, robot and scene
configurations) is not part of this repository.

## Locomotion

Inputs: the clips of each split in the method's own input format (LAFAN1 BVH, our SMPL-X
conversions, or SOMA BVH); every result is scored against the SMPL-X conversion of the same frames
on EMR's MuJoCo model of the robot. Robots: Unitree G1 (29 DoF) and Unitree H2 (31 DoF).

### GMR

- Code: `YanjieZe/GMR` at `25f56db79a`, MIT.
- Input: LAFAN1 BVH (row "GMR (BVH)") or our SMPL-X conversion (row "GMR (SMPL-X)").
- Configured: nothing; GMR ships both robots.
- Caveats: a fixed human height of 1.75 m for BVH input; the SMPL-X path skips frame 0 (recorded as
  the result's first reference frame); GMR's H2 has no head joints (written as 0, listed as fixed).
  GMR has no SMPL-X to H2 configuration, so on the H2 only its own LAFAN1 BVH configuration runs
  (LAFAN1 only).

### UMR

- Code: `hanyang9/UMR` at `d1cdaedaf6`, MIT.
- Input: SMPL-X.
- Configured: nothing; its defaults file with only the input sequence, output path and viewer
  changed. Its learned correspondence is trained once per robot (its train stage).
- Caveats: scales the whole source world by robot / human height, so its global MPJPE is lower
  than for methods that scale the root path by the leg ratio. Speed is its per-frame QP loop.

### ProtoMotions (mink)

- Code: `NVlabs/ProtoMotions` tag `v2.3` (`4a905b9981`), NVIDIA licence (non-commercial); the last
  version with the mink retargeting pipeline (the "ProtoMotions" baseline of GMR's comparison).
- Input: AMASS-style SMPL-X with the pose flattened to `[N, 165]`.
- Configured (H2): v2.3 has no H2; its per-robot entries (keypoint map, rescale, offset, root
  link, velocity limits, an MJCF built from EMR's H2 URDF) were supplied; IK and post-processing
  unchanged.
- Caveats: betas set to 0 (neutral body); per-axis rescale `[0.75, 1.0, 0.8]` on the G1; the root
  height is shifted per frame to the lowest body origin.

### holosoma (OmniRetarget)

- Code: `amazon-far/holosoma` at `79ba714239`, Apache-2.0, with `mujoco==3.10.0` as its
  `versions.sh` pins (4.0 freezes all joints).
- Input: LAFAN1 BVH through its own position extractor; SMPL-X joints for 100STYLE and BONES-SEED
  (its SMPL-X mapping).
- Configured (H2): holosoma ships only the G1 (and T1); we supplied the H2 parameters (joint
  mapping, foot-sticking spheres, bounds moved from the G1, the LAFAN scale by holosoma's own G1
  rule), tuned on tuning-set windows, not test clips; the H2 SMPL-X mapping uses the same H2 links
  (not tuned). The pipeline and objective are unchanged.
- Settings: its README's LAFAN command (robot only, ground range -10 to 10, foot-sticking tolerance
  0.02), without viewer.
- Caveats: its LAFAN1 loader reflects the motion (y / z swap with the left / right joint names), so
  the raw output is the mirror image of the clip; it is mirrored back before scoring (exact for
  these symmetric robots). Its output holds the G1's waist pitch at the upper limit on most LAFAN1
  frames (native output). It scales the world by height (global MPJPE as UMR). At 2-3 fps it runs
  on subsets: 100STYLE `100style_bench200`, BONES-SEED every 4th move of `bones_seed_bench1200`.

### PHC (ASAP's G1 port)

- Code: `LeCAR-Lab/ASAP` at `df5320cc47` (MIT) with `ZhengyiLuo/SMPLSim` at `b5c0872050`
  (BSD-3). PHC's own G1 is an old 37-DoF model, so ASAP's G1 port of the same shape and motion
  fitting is used (robot config `g1_29dof_anneal_23dof`).
- Input: SMPL-X used as AMASS SMPL-H (first 66 pose values) with the frame rate.
- Configured: nothing.
- Caveats: 23 DoF (the six wrist joints written as 0, listed as fixed); the root height is the
  human's, not scaled, and the clip is grounded at its lowest frame, so the pelvis floats in
  crouching and lying clips (feet off the floor on most contact frames); method behaviour, scored
  as is. G1 only.

### SOMA-Retargeter

- Code: `NVIDIA/soma-retargeter` tag `v0.2.1` (`cbdb2b494a`), Apache-2.0.
- Input: SOMA-skeleton BVH (SOMA77). 100STYLE: the BVH files of our SOMA release. BONES-SEED: the
  source SOMA BVH at every 4th frame (the frames of `bones_seed_soma`). LAFAN1: SOMA fitted to our
  SMPL-X conversion with SOMA-X's `PoseInversion` (`01ab5b5c08`) and written as BVH with Kimodo
  (`e1c219c99b`).
- Settings: its README batch mode (Newton retargeter, SOMA source, facing MuJoCo), CPU, one call
  per clip (a batch takes the first file's skeleton for all files).
- Caveats: scales the human by 0.785 about the origin; adds 15 blend-in frames before frame 0
  (stripped); its contact windows are tuned for 120 fps data; no floor constraint.

### Not included: PyRoki

`chungmin99/pyroki` (`388e43e1fc`, MIT) was evaluated and excluded: its whole-clip solve does not fit
in the memory of the GPU available to us (even the shortest LAFAN1 clip, 3,066 frames, runs out of
memory), a single-thread CPU solve runs at about 1.4 fps, and solving in windows would change the
method.

## Dexterous

Shared protocol:

- Inputs come from one exporter, the same for every method: the MANO hand (keypoints and mesh),
  the contact anchors, the object mesh, its CoACD convex parts and its poses. Objects at real size.
- Methods that do not solve the wrist get a shared wrist placement: CARD's Eq. 7 rotation, with the
  robot hand's centre on the human wrist keypoint.
- Left hands are mirrored into right-hand episodes (the object mirrored with them); two-hand sets
  are scored per hand plus the overlap of the two robot hands.
- Robot hands: SHARPA Wave and Unitree Dex5-1 (EMR's derived URDF with fingertip frames). For
  methods that ship configurations for other hands, we wrote the SHARPA and Dex5-1 configurations
  in each method's own format, starting from its closest shipped hand.

### CARD

- Code: CARD (arXiv 2610.36539) has no released code; the baseline is our reproduction of the
  paper (annealed CEM), run on a GPU on the same contact anchors. The reproduction is not part of
  this repository.
- Input: hand pose and contact anchors.
- Caveats: SHARPA Wave, GRAB 100 only (the reproduction is set up for that hand and set); timed on
  the GPU, not on one CPU thread.

### DexPilot, AnyTeleop-K, AnyTeleop-P

- Code: `dexsuite/dex-retargeting` `v0.5.0` (`3f56141bc8`), MIT.
- Input: hand keypoints.
- Configured: the Shadow Hand configurations with SHARPA Wave or Dex5-1 links; scaling 1.25
  (SHARPA) or 1.05 (Dex5-1).
- Settings: DexPilot, the teleoperation config, no output filter. AnyTeleop-K, the vector config
  (tips plus proximal and middle links). AnyTeleop-P, the offline position config as shipped, with
  the wrist solved through a free joint warm-started at the shared placement; it is the only
  keypoint method that solves its wrist. DexPilot and AnyTeleop-K use the shared wrist placement.
- Caveats: the AnyTeleop-P reading with a fixed wrist and tips only (the one CARD's Tab. 1 used) is
  a supplementary row.

### GeoRT

- Code: `facebookresearch/GeoRT` at `fb2075e2a3`, CC BY-NC 4.0.
- Input: hand keypoints; shared wrist placement.
- Configured: a virtual base link in GeoRT's palm convention; trained for 2 h on the 98 GRAB s1
  sequences outside the GRAB 100 test set (retrained for the Dex5-1 on the same sequences); the
  training is not in the speed. The same GRAB-trained models are used on ARCTIC and OakInk2.
- Caveats: `.cuda()` calls mapped to the CPU; its environment needs SAPIEN 2.2.2 and NumPy < 2.
  41 of the 89 GRAB two-hand clips are among its training sequences (right hands), so those rows
  are optimistic.

### TopoRetarget

- Code: `wuji-technology/toporetarget` at `039c540220` (tag `v2026.10.23` plus 2 commits), MIT.
- Input: hand keypoints, object mesh, CoACD parts and poses; the wrist is solved (virtual 6-DoF
  base).
- Configured: the robot MJCF, scene and robot configuration for each hand; on ARCTIC one object
  per rigid body (base and top, each with its own parts and pose track); mirrored objects for left
  hands.
- Settings: its CLI with package defaults; it solves at 50 Hz (its importer resamples), and the
  result is resampled back to 30 fps.

### OmniRetarget (hand port)

- Code: `amazon-far/holosoma` at `79ba714239`, Apache-2.0. OmniRetarget ships humanoids only, so the
  hand version is a port: holosoma's `InteractionMeshRetargeter` class unmodified, on a robot-hand
  and object scene whose constants we built.
- Input: hand keypoints, object mesh, CoACD parts (the same as TopoRetarget) and poses; the wrist is
  the floating base.
- Settings: SMPL scale 1, foot terms off.
- Caveats: 2.4 % of SQP steps skipped after an infeasible QP (GRAB 100, SHARPA Wave). Not run on
  ARCTIC: it models one free-joint object, and ARCTIC's objects are two bodies on a hinge.

### Not included: PyRoki

`chungmin99/pyroki` (`388e43e1fc`, MIT; hand retargeting examples 09 and 11) was dropped: about
0.2-0.4 fps on one core and more than 20 GB of memory on clips over 700 frames.

## Human-object interaction

Shared protocol:

- Clips: the paper compares the baselines on 32 GRAB clips (7,294 frames at 30 fps), the 11 GRAB
  clips of `hoi_small17` (2,556 frames, exactly its windows) among them; ARCTIC is not used for the
  baselines. The paper also reports a 41-clip scale set and an unseen-clip table; the clip lists of
  the 32-clip, 41-clip and unseen sets are not included in this repository. `hoi_small17` is the
  17-clip main set.
- Robots: the four HOI robots (G1 or H2 body, SHARPA Wave or Dex5-1 hands), as the common platform.
  Where a method's robot files lack a body or hand, we wrote its robot description in the method's
  own format; where a method has no fingers, it was extended only through its own configuration
  types (listed per method).
- Objects at real size (scale 1.0) in every row. A method that moves or rescales the object path
  as part of its method may do so; the evaluator reports the object's placement.
- Each row uses only its own method: no EMR solver, contact pipeline, floating hands, smoothing or
  targets.

### HOI-Retarget

- Code: `leggedrobotics/hoi-retarget` at `b341dad`, BSD-3.
- Input: GRAB SMPL-X body, GRAB's own per-vertex contact labels (its dataset-label path), object
  mesh.
- Configured: fingers through its own configuration types: palm-pad and fingertip contact links,
  SMPL-X fingertip landmarks, and GMR finger targets with GMR's own rules (every finger point
  scaled like the wrist, position weight 10 like the arm points); no weight chosen on any clip.
- Settings: its CLI unmodified, with `--object_scale 1.0` (a documented option; its G1 default
  shrinks the object to 0.83). GMR initialisation, then a CasADi / IPOPT trajectory NLP with
  object-frame contact targets.
- Object: never optimised; the human path scaled by its own fit ratio (its default
  `--scale_object_trajectory`, 0.83 on the G1).
- Caveats: it has no hand-object collision term. Speed is the IPOPT window solves (its own timer
  also counts about 1 s of problem building per window). On the Dex5-1 its contact rule puts the
  pads 26-29 mm deeper than on the SHARPA Wave (the thick palm), hence its lower Contact@ there.

### OmniRetarget

- Code: `amazon-far/holosoma` at `79ba714239`, Apache-2.0, the authors' release, unmodified.
- Input: SMPL-H joints in world coordinates, object mesh.
- Configured: fingers through holosoma's own configuration types: the 30 SMPL-H finger joints of
  its own joint list join the interaction mesh, and the hand collision meshes join its
  non-penetration rows.
- Settings: `object_interaction` defaults: Laplacian interaction mesh in the object frame,
  linearised object and ground non-penetration as hard constraints, per-frame SQP with Clarabel and
  a 0.2 trust region; self-collision off (its default).
- Object: never optimised; holosoma's own rule (horizontal path x robot height / human height:
  G1 0.742, H2 1.03; the first-frame height kept); no table model.
- Caveats: on the G1 the hands do not reach the object: its height rule keeps the table-top object
  about 0.2 m above the scaled hand. On the H2 several clips do not solve: the QP turns infeasible
  mid-clip and holosoma stops (the wrapping fingers end up inside the object, and pushing them out
  needs a step beyond its trust region); its metrics are over the solved clips, and the failed
  clips count as not passing.

### RoboKit full-body HOI

- Code: `openrobokit/robokit` at `736f112`, MIT; GRAB loader from `openrobokit/retargetingkit` at
  `8e2dce1`.
- Robots: RoboKit ships the G1 and the SHARPA Wave, so G1 + SHARPA Wave is RoboKit's own support.
  It ships neither the H2 nor the Dex5-1: the other three robots are our unofficial port (marked
  `unofficial_port` in every stored result).
- Input: GRAB SMPL-X body, dataset contact labels, object mesh.
- Configured: robot description and name mapping only (no weight changed): RoboKit's own SHARPA
  preset; a Dex5-1 hand profile on its G1 preset; H2 alignment poses by RoboKit's own procedure;
  collision spheres for the Dex5-1 from the platform set (RoboKit's own sphere fitting needs
  Docker).
- Settings: the default full-body HOI recipe (`FullBodyRetargeter.solve`): hand pass, whole-body
  Levenberg-Marquardt with wrist targets (weight 500), per-frame arm snap, contact refinement with
  sphere-mesh collision, moving averages; the hand target scale is RoboKit's own per-clip
  hand-span ratio. Warp on the CPU; the second solve call is timed.
- Object: never optimised; the human path with its translation scaled by robot height / human
  height (G1 0.745, H2 1.03).
- Caveats: the SHARPA preset's shipped hand axes disagree with the SHARPA model; the right arm
  switches IK branch within one frame (on `cup_drink_1`), which drives its acceleration numbers.
  With the SHARPA asset's own axes (a change by us, a supplementary row) its G1 + SHARPA Wave body
  acceleration is much lower. On the H2 its knees bend more than the human's: the weight-500 wrist
  targets sit at the edge of the H2's reach.

### OTRetarget (unofficial implementation)

- Code: not the authors' code. The paper (Besset et al., arXiv 2609.36602) lists its code as coming
  soon, so the row is the third-party implementation in `embodied-ai-nexus/Eden` at `787410a`,
  Apache-2.0, run unmodified at `OTRetargeter` defaults.
- Input: SMPL-X body surface, object and table meshes, from Eden's own GRAB reader.
- Configured: Eden has no rig for these robots: the rig welds the hands to Eden's G1 or to the
  platform H2 at the platform mount, and the hand preset copies Eden's Wuji-hand preset line by
  line.
- Settings: per-frame trust-region SQP on robot and object together, OT surface-probe interaction
  terms, hard non-penetration, Eden's floor-stance and hand-grasp add-ons.
- Object: solved together with the robot (the paper's setting), real-size mesh. The variant with
  the object held on the human path (Eden's `fixed` flag) is a supplementary row.
- Caveats: Eden runs on Genesis instead of the paper's Pinocchio, and is much slower than the
  paper's reported 63.8 ms per frame. On the G1 its SQP does not converge and alternates between two
  solutions (high body acceleration), and its clean contact comes with the object moved to the hand,
  far from the human path. Its solve is sensitive to float noise: a rerun of a clip can diverge
  after some frames, so each clip is one sample of the method.

### Supplementary variants

Also scored, as supplementary readings rather than the methods as described above: each method with
its stock rubber hands (no fingers, so no Contact@ and no gate count), HOI-Retarget with finger
weights tuned by us on one of the test clips (not the method as published), RoboKit with the SHARPA
asset's own hand axes, and OTRetarget with the object held on the human path.
