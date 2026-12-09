"""Convert 100STYLE BVH clips directly to SOMA (no SMPL / SMPL-X anywhere in the chain)."""

import importlib.util
import sys
from pathlib import Path

_s = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _s.name not in sys.modules:
    sys.modules[_s.name] = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(sys.modules[_s.name])
_c = sys.modules[_s.name].load_sibling("_convert")
Body, bvh_text, transfer, main = _c.Body, _c.bvh_text, _c.transfer, _c.main_100style_soma
if __name__ == "__main__":
    main()
