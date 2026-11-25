# Dataset preprocessing

Scripts that turn published datasets into the motions EMR and the baselines read, one folder per
task:

- `locomotion/`: human locomotion datasets (e.g. LAFAN1, 100STYLE) -> SOMA / SMPL-X motions.
- `dexterous/`: hand-object datasets. GRAB, ARCTIC and OakInk2 need no conversion: their loaders in
  `extreme_motion_retargeting/datasets/` read the original release. `oakink2_manifest.py` selects the
  OakInk2 benchmark subset (`configs/datasets/oakink2_sub48.json`).
- `hoi/`: human-object interaction datasets.

Inputs are read from `<data root>/raw_datasets/<task>/<dataset>/` and outputs are written to
`<data root>/datasets/<task>/<set>/` (data root: `$EMR_DATA_DIR`, default `data/`). Each script states
the environment it runs in and stores paths relative to a named root only.
