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

## Converter environments

The locomotion converters (`locomotion/*_to_soma.py`, `locomotion/*_to_smplx.py`) run in their own
Python environments, built from third-party repositories that are not part of EMR. Clone each one
into `third_party/<name>` (the folder can be moved with `EMR_THIRD_PARTY_DIR`, relative to the
repository root) at the commit the benchmark sets were made with:

| Folder | Repository | Commit | Used by |
|---|---|---|---|
| `SOMA-X` | https://github.com/NVlabs/SOMA-X | `01ab5b5c0876058bd27d34b1607d74b2e55e0cf4` | the SOMA converters (the SOMA-X body model and its `assets/`) |
| `kimodo` | https://github.com/nv-tlabs/kimodo | `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` | the SOMA converters (SOMA77 skeleton, BVH reading and writing) |
| `GMR` | https://github.com/YanjieZe/GMR | `25f56db79ac411258b377b6d4ccba0c8ff3372ac` | `lafan1_to_smplx.py` (GMR's BVH loader, put on `sys.path`) |
| `lafan_to_smplx` | https://github.com/jaraujo98/lafan_to_smplx | `d465aa7202ddc94f2cd557b682854437573e0dca` | `lafan1_to_smplx.py` (runs the upstream script unchanged) |

- **SOMA converters** (`lafan1_to_soma.py`, `100style_to_soma.py`, `bones_seed_to_soma.py`): a
  Python 3.12 environment at `third_party/SOMA-X/.venv_convert` with SOMA-X and Kimodo installed
  from those folders (e.g. `uv venv --python 3.12 third_party/SOMA-X/.venv_convert`, then
  `uv pip install --python third_party/SOMA-X/.venv_convert -e third_party/SOMA-X -e third_party/kimodo`).
- **SMPL-X converters** (`lafan1_to_smplx.py`, `100style_to_smplx.py`, `bones_seed_to_smplx.py`): a
  Python 3.11 environment at `third_party/lafan_to_smplx/.venv` with `smplx`, `torch`, `scipy` and
  `numpy`; `lafan1_to_smplx.py` also imports GMR, so that environment needs GMR's dependencies
  (GMR's own `pyproject.toml`).

Each converter's docstring gives the command it is run with and the settings of the benchmark sets
([docs/benchmarks/locomotion.md](../../docs/benchmarks/locomotion.md)).
