"""Convert BONES-SEED SOMA Uniform BVH moves to SOMA-X ``.npz`` animations that EMR reads (30 fps)."""

import importlib.util
import sys
from pathlib import Path

_s = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _s.name not in sys.modules:
    sys.modules[_s.name] = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(sys.modules[_s.name])
main = sys.modules[_s.name].load_sibling("_convert").main_bones_seed_soma
if __name__ == "__main__":
    main()
