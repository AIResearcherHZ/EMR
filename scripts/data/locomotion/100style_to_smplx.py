"""Convert 100STYLE BVH clips to SMPL-X (AMASS-style npz), the input every baseline reads."""

import importlib.util
import sys
from pathlib import Path

_s = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _s.name not in sys.modules:
    sys.modules[_s.name] = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(sys.modules[_s.name])
_c = sys.modules[_s.name].load_sibling("_convert")
STYLE_DIR, BODY_MODEL_ROOT, TYPES, SMPLX_JOINTS, SMPLX_PARENT = (
    _c.STYLE_DIR,
    _c.BODY_MODEL_ROOT,
    _c.TYPES,
    _c.SMPLX_JOINTS,
    _c.SMPLX_PARENT,
)
frame_cuts, rest_positions, read_windows, body_model, min_rotation, main = (
    _c.frame_cuts,
    _c.rest_positions,
    _c.read_windows,
    _c.body_model,
    _c.min_rotation,
    _c.main_100style_smplx,
)
if __name__ == "__main__":
    main()
