# EMR recipes

Commands run from the repository root. `<...>` are the user's paths. Add `--help` to any script for
its full options.

## Check the set-up

```bash
uv run python scripts/setup/check_env.py                                           # platform, Python, torch, solver packages, extras
uv run python -c "import emr, jax; print(jax.devices())"   # env works, CPU devices
uv run python scripts/setup/fetch_assets.py --no-download --check                  # robot models present and unchanged (SHA-256; exit 1 if not)
ls assets/robots/                                                                  # one folder per robot; unitree_dex5_emr, rp_hand_emr, linker_hand_{l20,o6}_emr, brainco_revo2_emr are derived
uv run python -c "from emr import paths as p; print(p.DATA_DIR, p.default_grab_dir(), p.default_body_models_dir())"
```

Missing pieces and their fix:

| Missing | Fix |
|---|---|
| `.venv` / imports fail | `uv sync --python 3.11 --extra vis --extra eval`, then `scripts/setup/check_env.py` says what is still wrong |
| unsupported platform (Intel Mac, Windows on ARM) | no JAX / torch wheels: use Linux, an Apple Silicon Mac or Windows x86_64 |
| Windows, NVIDIA GPU unused | optional: `uv pip install --reinstall --torch-backend cu128 "torch==2.11.0"`, then `uv run --no-sync ...` or `UV_NO_SYNC=1` (a plain `uv run` puts the CPU build back) |
| `assets/robots/...` | `uv run python scripts/setup/fetch_assets.py` (then `scripts/setup/derive_dex5.py` for the Dex5-1, `scripts/setup/derive_rp_hand.py` for the RP Hand, `scripts/setup/derive_linker_hand.py` for the Linker Hand L20 / O6, `scripts/setup/derive_revo2.py` for the BrainCo Revo2) |
| `assets/policies/anchor1/` | `uv sync --extra sim-deploy && uv run python scripts/setup/fetch_anchor1.py` (downloads & SHA-256 verifies Archon Anchor 1 ONNX + MuJoCo assets) |
| `No module named 'mujoco'` | the `eval` or `sim-deploy` extra (evaluation, HOI `hand_first`, collision fitting, Anchor 1 Sim-Deploy) |
| MP4 writing fails | the `vis` extra (`imageio-ffmpeg`) |
| SMPL-X / MANO models | download from the publishers into `<data>/body_models/` (`smplx/SMPLX_*.npz`, `MANO_RIGHT.pkl`) or set `EMR_BODY_MODELS_DIR` / `EMR_MANO_DIR` |
| GRAB / ARCTIC / OakInk2 | download the releases, set `EMR_GRAB_DIR` / `EMR_ARCTIC_DIR` / `EMR_OAKINK2_DIR` |
| object convex parts | a folder `<parts>/<object>/` of convex pieces per object (ARCTIC: `<parts>/<object>/<body>/`), see `docs/benchmarks/dexterous.md`; passed with `--object-parts` / `--arctic-parts` |

Run processes single-threaded when several share a machine, and on Linux pinned to a core:
`taskset -c 4 env OMP_NUM_THREADS=1 uv run python ...`. `taskset` is Linux only; on macOS and Windows set
`OMP_NUM_THREADS=1` and run unpinned.

## Locomotion

```bash
# one clip, quick look (first 300 frames)
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <clip.npz> --max-frames 300 --out-dir quick/g1
# a folder, 4 CPU devices (self-collision avoidance is on by default)
uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion <folder> --devices 4
# without self-collision avoidance (about 25-40 % more frames per second, most on one thread)
uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion <folder> --devices 4 --no-self-collision
# a custom IK config: copy configs/locomotion/soma_to_unitree_g1.json, edit, pass it
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <folder> --config <my_config.json>
uv run python scripts/visualize/locomotion.py --result <out-dir>/<clip>.npz --human --out <video.mp4>
uv run python scripts/eval/locomotion.py --run mine=<out-dir> --out <eval folder>
```

Own data: convert BVH / other formats to SOMA or SMPL-X first (`scripts/data/locomotion/`, e.g.
`lafan1_to_soma.py`; the SOMA converters run in an environment with NVIDIA's SOMA-X installed, as their
docstrings say). An AMASS-style SMPL-X `.npz` (`poses`, `trans`, `betas`, `gender`, frame rate) and a HumanML3D
`motion272` SMPL-X `.npz` (Y-up) are read directly.

## Dexterous

```bash
# one GRAB clip, 60 frames, main mode, SHARPA Wave
uv run python scripts/retarget/dexterous.py --clips s1/mug_pass_1 --max-frames 60 \
    --hand-template subject --object-parts <GRAB parts> --tag _quick
# the benchmark manifest (100 clips) split over 4 processes
for k in 0 1 2 3; do  # pick the clips of process k from configs/datasets/grab_manifest.json
  uv run python scripts/retarget/dexterous.py --clips <clips of process k> --hand-template subject \
      --object-parts <GRAB parts> --tag _run &
done; wait
# ARCTIC / OakInk2, both hands, the Dex5-1, another method
uv run python scripts/retarget/dexterous.py --dataset arctic --sides right left --robot unitree_dex5 \
    --object-parts <ARCTIC parts> --methods contact_surface_strict
# another hand: wuji_hand2, rp_hand, linker_hand_l20, linker_hand_o6, brainco_revo2 (derive the RP / Linker / Revo2 models first)
uv run python scripts/retarget/dexterous.py --robot linker_hand_o6 --clips s1/mug_pass_1 --max-frames 60 \
    --hand-template subject --object-parts <GRAB parts> --tag _quick
# an ablation: change solver fields of the chosen method
uv run python scripts/retarget/dexterous.py ... --methods contact_surface --frax-set surface_iters=0
# many clips of the same objects in one process: reuse the per-object preparation (identical results)
uv run python scripts/retarget/dexterous.py ... --fast-prep --order object
```

Each run folder holds `<clip>.npz` / `<clip>.json` (trajectory `q_<method>`, anchors, metrics) and a
results table `<dataset>_results<tag>.md`. Compare folders with `scripts/eval/compare_dexterous_runs.py`;
render with `scripts/visualize/dexterous.py --run-dir <folder> --methods <method>`.

## Clean MANO motion (experimental, no robot)

Removes hand-object penetration from the MANO hands themselves, keeping palmar contacts, pose and smoothness:

```bash
# the first 20 GRAB clips, 4 processes, before / after metrics (finished clips are skipped on the next run)
uv run python scripts/optimize/mano.py --dataset grab --limit 20 --processes 4 --eval
# both hands of an articulated ARCTIC clip, solved together, with a before / after video
uv run python scripts/optimize/mano.py --dataset arctic --clips s01/box_use_01 --bimanual --eval --render
# own files: global_orient, hand_pose, transl [, betas or template, flat_hand_mean, fps]; metres; poses [T, 4, 4]
uv run python scripts/optimize/mano.py --mano-npz hand.npz --object-mesh cup.obj --object-poses poses.npy \
    --side left --out outputs/mano_opt/cup.npz
```

From Python: `optimize_episode(episode, optimizer=ManoOptimizer())` (`emr.tasks.mano_opt`). `pen_max_mm` counts open
containers as filled (a thumb through a mug's wall), `pen_wall_mm` does not. Fingers wider than the gap that holds them
(scissors rings) keep some penetration.

## HOI

```bash
# one clip (id = dataset:sequence@window), quick
uv run python scripts/retarget/hoi.py --clips grab:s1/cup_drink_1@132-1018 --max-frames 120 \
    --object-parts <GRAB parts> --tag _quick
# a clip list on 4 cores, another robot, a setting changed
uv run python scripts/retarget/hoi.py --clips hoi_small17 --cores 0-3 --robot unitree_h2_dex5 \
    --object-parts <GRAB parts> --arctic-parts <ARCTIC parts> --set smooth_w_acc=2.0 --tag _acc2
uv run python scripts/eval/hoi.py --run base=hoi/hand_first --run acc2=hoi/hand_first_acc2 --clips hoi_small17 --out hoi/tables/acc
uv run python scripts/visualize/hoi_compare.py --clips grab:s1/cup_drink_1@132-1018 --run Ours=hoi/hand_first
```

Clip lists are `configs/datasets/hoi_*.json`; the settings and what they do are the commented
fields of the `HOIConfig` dataclass in `tasks/hoi/config.py` (`DEFAULTS` is its dict form).

## Streaming teleoperation

```bash
# humanoid teleop, synthetic clip (no external dataset needed), full or 5-point without pelvis position
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode full --max-frames 60
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode five_point --omit-root-pos
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --compare-offline
# a LAFAN1 clip from data/datasets/locomotion/lafan1_soma
uv run python scripts/teleop/locomotion.py --lafan1 walk1_subject1 --robot unitree_g1 --mode five_point --omit-root-pos
# any of the fourteen humanoids, e.g. four trackers (hands + feet) on the EngineAI T800
uv run python scripts/teleop/locomotion.py --synthetic --robot engineai_t800 --mode four_point --max-frames 60

# dexterous teleop, object-mesh-free synthetic 21-keypoint pinch stream (single-hand or bimanual)
uv run python scripts/teleop/dexterous.py --synthetic --robot sharpa_wave --max-frames 40
uv run python scripts/teleop/dexterous.py --synthetic --bimanual --robot unitree_dex5 --max-frames 40
uv run python scripts/teleop/dexterous.py --synthetic --robot linker_hand_l20 --max-frames 40
# a GRAB hand stream (keypoints only, no object mesh)
uv run python scripts/teleop/dexterous.py --dataset grab --clip s1/mug_pass_1 --robot sharpa_wave

# Anchor 1 50 Hz sparse H'_5 (zero online IK) + unknown-skeleton calibration + CPU MuJoCo Sim-Deploy
uv run python scripts/setup/fetch_anchor1.py --check
uv run python scripts/teleop/calibrate_operator.py --synthetic --mode l3 --out outputs/teleop/operator_scaler.json
uv run python scripts/teleop/anchor1.py --synthetic --pose-independent --denoise kalman --out-dir teleop_anchor1/synth
uv run python scripts/teleop/anchor1.py --synthetic --with-revo2 --async-hands --retarget-g1 --out-dir teleop_anchor1/wb
uv run python scripts/teleop/anchor1_sim.py --zmq-sub tcp://127.0.0.1:5556 --frame relocate --viewer --show-ghost
uv run python scripts/teleop/locomotion.py --synthetic --robot unitree_g1 --mode anchor5 --fps 50
```

Settings, measured accuracy and latency, known limitations and the Python API (`LocomotionTeleopRetargeter`,
`DexterousTeleopRetargeter`): `docs/TELEOP.md`.

## Check that results are unchanged

Before a refactor, run a small set; after it, run the same set into a second folder and compare:

```bash
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <2 clips> --max-frames 600 --out-dir check/before
# ... change the code ...
uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion <2 clips> --max-frames 600 --out-dir check/after
uv run python - <<'EOF'
import numpy as np, pathlib
a, b = pathlib.Path("outputs/check/before"), pathlib.Path("outputs/check/after")
for f in sorted(a.glob("*.npz")):
    x, y = np.load(f), np.load(b / f.name)
    bad = [k for k in x.files if k != "meta_json" and not np.array_equal(x[k], y[k])]
    print(f.name, "identical" if not bad else f"DIFFERENT: {bad}")
EOF
```

Run both on the same CPU core type (`taskset -c <core>` on Linux; macOS and Windows cannot pin a process,
so a difference there can come from the core type), and do the same for the dexterous and HOI scripts
when the change touches shared code (`geometry/`, `robots/`, `human/`, `solvers/`).

## Add a robot

- **Humanoid**: put the URDF / MJCF under `assets/robots/<name>/`; write `configs/robots/<name>.json`
  (copy `unitree_g1.json`: joints, links, end effectors, base and ankle heights, evaluation model);
  fit collision spheres and foot floor points with `scripts/setup/fit_collision_spheres.py --robot <name>
  --write-config`, self-collision capsules with `scripts/setup/fit_collision_capsules.py --robot <name>`
  and the floor points of the other links with `scripts/setup/fit_floor_points.py --robot <name>` (both
  need the `eval` extra); write `configs/locomotion/{soma,smplx}_to_<name>.json` (copy the G1 configs;
  the rotation offsets come from `tasks/locomotion/offsets.py`). In the copied SMPL-X config (the SOMA
  config takes them from it through `base`) point `self_collision.capsules` at
  `config:robots/collision/<name>_capsules.yml` and `floor.constraint.body_points.source` at
  `config:robots/collision/<name>_floor_points.yml`: the G1 files do not fit another robot (without
  capsules run with `--no-self-collision`; without body floor points drop the `body_points` entry, and
  the other links are kept above the floor by their spheres). Register both in `params.py`
  (`ROBOTS`, `TASKS["locomotion"]`). Tests: `tests/test_robots_humanoid.py`, `tests/test_locomotion.py`.
- **Robot hand**: URDF under `assets/robots/`; `configs/robots/<hand>.json` (finger chains, semantic
  map, pad links; copy `sharpa_wave.json`); `configs/dexterous/mano_to_<hand>.json`; a thumb map
  (`scripts/setup/fit_thumb_map.py --robot <hand> --hand-template subject --out ...`); register in
  `params.py` (`ROBOTS`, `TASKS["dexterous"]`, `THUMB_MAPS`). A vendor URDF without fingertip frames or with
  non-convex collision meshes gets a derive script first (follow `scripts/setup/derive_linker_hand.py`, which
  keeps the URDF's linear `<mimic>` laws as the couplings).
- **Streaming teleoperation**: add a shipped humanoid to `SHIPPED_LOCOMOTION_ROBOTS` in `tasks/teleop/config.py`
  (its modes derive from the offline locomotion config), a hand to `SHIPPED_DEXTEROUS_ROBOTS` with its
  21-keypoint map in `HAND_KEYPOINT_SPECS`. Tests: `tests/test_teleop_locomotion.py`, `tests/test_teleop_dexterous.py`.
- **Humanoid with hands (HOI)**: `configs/robots/<body>_<hand>.json` (copy `unitree_g1_sharpa_wave.json`:
  body, hand, mount), then `scripts/setup/build_hoi_robot.py --robot <body>_<hand> --write-config`;
  register in `params.py` and `tasks/hoi/__init__.py` (`HOI_ROBOTS`).

## Add a dataset

- **Body motion (locomotion)**: convert to SOMA or SMPL-X `.npz` with a script in
  `scripts/data/locomotion/` (follow `lafan1_to_soma.py`), writing to `<data>/datasets/locomotion/<set>/`;
  clip lists and splits go in `configs/benchmarks/`.
- **Hand-object (dexterous)**: a loader in `datasets/` that returns the hand sequence and the object
  mesh and poses (follow `datasets/oakink2.py`), a branch for `--dataset` in
  `scripts/retarget/dexterous.py`, a clip list in `configs/datasets/`.
- **Whole-body HOI**: a `datasets/<name>_hoi.py` loader returning `HOIInput` (follow
  `datasets/humoto_hoi.py`) and its branch in `datasets/hoi_clips.py`.
