# Dexterous benchmark

Kinematic retargeting of a MANO hand + real-size object to SHARPA Wave (22 DoF) and Unitree Dex5-1 (20 DoF). Baselines: [baselines.md](baselines.md#dexterous). For exact paper tables (`arXiv 2612.03948`), use `v0.1.9.2`.

[MetalBrew](any4hdmi_metalbrew.md) uses OakInk2 for wrist tracking only.

## Getting the data

| Data | Source & Licence | Env var (default) |
|---|---|---|
| **GRAB** | [grab.is.tue.mpg.de](https://grab.is.tue.mpg.de) (MPI non-commercial) | `EMR_GRAB_DIR` (`<data>/raw_datasets/dexterous/grab`) |
| **ARCTIC** | [arctic.is.tue.mpg.de](https://arctic.is.tue.mpg.de) (MPI non-commercial) | `EMR_ARCTIC_DIR` (`<data>/raw_datasets/dexterous/arctic`) |
| **OakInk2** | [oakink.net/v2](https://oakink.net/v2) (CC BY-SA 4.0) | `EMR_OAKINK2_DIR` (`<data>/raw_datasets/dexterous/oakink2`) |
| **MANO** | [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) (MPI licence) | `EMR_MANO_DIR` (`<data>/body_models`) |

Required derived inputs:
- **Contact anchors** (CARD App. I, 4.5 mm proximity): auto-computed and cached in `cache/grab_anchors/`.
- **Object convex parts** (`--object-parts`): CoACD decomposition per object (`concavity=0.05`, `<= 16` parts, `seed=0`, `<parts>/<object>/collision.json`; ARCTIC uses `<parts>/<object>/{bottom,top}/`).
- **Robots**: `fetch_assets.py` + `derive_dex5.py` ([ASSETS.md](../ASSETS.md)).

## Clip lists (`src/emr/configs/datasets/`)

Clips are cropped to contact +- 0.5 s @ 30 fps; left hands mirror into right-hand episodes.

| Set | Manifest | Hand clips | Frames |
|---|---|---:|---:|
| GRAB 100 (CARD test set, s1 right) | `grab_manifest.json` (`grab_dev22.json` quick subset) | 100 | 28,129 |
| GRAB two-hand (s1 bimanual) | `grab_bimanual_s1.json` | 178 (89 clips) | 55,608 |
| ARCTIC two-hand / right-hand (s01 use, 11 articulated objs) | `arctic_s01_use.json` | 48 / 24 | 31,012 / 15,506 |
| OakInk2 single-hand / two-hand | `oakink2_sub48.json` | 32 / 16 | 6,353 / 3,164 |

## Running EMR & Scoring

Main modes: `contact_surface` (Hand + Object mesh, <= 1 mm band + SDF polish; alternating 2-round bimanual clearance with `--sides right left`), `interaction_mesh` (21 keypoints + Object mesh), plus `contact_surface_strict` (0 mm) and `contact_frax` (Hand mesh only).

```bash
M="--methods contact_surface interaction_mesh"
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts $GRAB_PARTS $M --out-dir outputs/dexterous/grab100
uv run python scripts/retarget/dexterous.py --hand-template subject --object-parts $GRAB_PARTS $M --manifest src/emr/configs/datasets/grab_bimanual_s1.json --sides right left --out-dir outputs/dexterous/grab_bimanual
uv run python scripts/retarget/dexterous.py --dataset arctic --hand-template auto --object-parts $ARCTIC_PARTS $M --sides right left --out-dir outputs/dexterous/arctic
uv run python scripts/retarget/dexterous.py --dataset oakink2 --hand-template auto --object-parts $OAK_PARTS $M --out-dir outputs/dexterous/oakink2

# Compare runs (add --robot unitree_dex5 above for Dex5-1; add --fast-prep --order object for batch reuse)
uv run python scripts/eval/compare_dexterous_runs.py \
    --run "surface=outputs/dexterous/grab100/grab_runs:contact_surface" \
    --run "keypoints=outputs/dexterous/grab100/grab_runs:interaction_mesh" \
    --subset dev22=src/emr/configs/datasets/grab_dev22.json --out outputs/dexterous/grab100/compare
```

## Metrics & Speed

- **Contact**: **Contact@2/P3** & **Contact@5/P2** (main metrics: pad within 2/5 mm and sunk <= 3/2 mm), **Contact@2**, **Contact F1@5**.
- **Shape & pose**: finger direction err (deg), normalized fingertip err (% palm), pinch err (mm), motion preservation cosine, palm orientation (deg) & MCP position (mm).
- **Penetration & smoothness**: max object penetration (mm, CARD Eq. 18), frames > 2 mm (%), finger self-pen > 2 mm (%), bimanual hands overlap (%), joint & wrist accel RMS (rad/s²).
- **Speed**: solve-only FPS on 1/10 clip subsets, single-threaded pinned P-core (6 jobs parallel on cores 2–7 of Core Ultra 7 265K; bimanual step = 1 frame). Two ARCTIC clips (`s01_phone_use_01/02`) were used to diagnose `interaction_mesh` (mild test leakage).
