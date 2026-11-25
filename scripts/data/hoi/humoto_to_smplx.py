"""Convert HUMOTO ``.glb`` sequences to SMPL-X bodies + MANO hands + objects (the HOI loader's input).

The method and the facts about the files are in :mod:`extreme_motion_retargeting.datasets.humoto`.
The character is the same in every sequence: its betas and rest offsets are fitted once, from the
first sequence converted (the bind poses of the others are checked to be the same).

Run with the EMR environment, from the repository root::

    .venv/bin/python scripts/data/hoi/humoto_to_smplx.py drinking_from_mug_with_right_hand-815 \\
        carrying_whisk_with_right_hand-037

Input: ``<data>/raw_datasets/hoi/humoto/humoto/<name>/<name>.glb`` (``--root`` / ``$EMR_HUMOTO_DIR``).
Output: ``<data>/datasets/hoi/humoto_smplx/<name>.npz`` and ``conversion_summary.json`` (fit errors;
paths relative to the data root). HUMOTO is research-only (Adobe Research License v1.1): the
converted files are derived data and are never published.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

from extreme_motion_retargeting.datasets import humoto
from extreme_motion_retargeting.paths import DATA_DIR


def _rel(path: Path) -> str:
    p = Path(os.path.abspath(path))
    for r in (Path(os.path.abspath(DATA_DIR)), DATA_DIR.resolve()):
        if p.is_relative_to(r):
            return p.relative_to(r).as_posix()
    return p.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="*", help="sequence names (default: all)")
    ap.add_argument("--root", type=Path, default=None, help="HUMOTO root (default $EMR_HUMOTO_DIR or <data>/raw_datasets/hoi/humoto)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <data>/datasets/hoi/humoto_smplx")
    ap.add_argument("--fps", type=float, default=humoto.HUMOTO_FPS)
    ap.add_argument("--no-arm-ik", action="store_true", help="keep the transferred arms (SMPL-X wrists off the MANO wrists)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    import torch

    torch.set_num_threads(1)
    names = args.sequences or humoto.list_sequences(args.root)
    out_dir = humoto.converted_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    character = None
    bind0 = None
    recs = []
    summary_path = out_dir / "conversion_summary.json"
    old = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for name in names:
        out = out_dir / f"{name}.npz"
        if args.skip_existing and out.is_file():
            continue
        t0 = time.perf_counter()
        if character is None:
            clip = humoto.read_humoto(name, args.root, args.fps)
            character = humoto.character_fit(clip)
            bind0 = clip.joint_bind
        data, rec = humoto.convert_humoto(name, args.root, args.fps, character=character,
                                          arm_ik_to_mano=not args.no_arm_ik)
        bind = humoto.read_humoto(name, args.root, args.fps).joint_bind
        if bind.shape != bind0.shape or np.abs(bind - bind0).max() > 1e-5:
            raise SystemExit(f"{name}: the character's bind pose differs from the first sequence's")
        meta = humoto.converter_meta(args.fps, args.root, character)
        meta.update(source=f"raw_datasets/hoi/humoto/humoto/{name}/{name}.glb", arm_ik_to_mano=not args.no_arm_ik)
        humoto.save_converted(out, data, meta)
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        rec["output"] = _rel(out)
        recs.append(rec)
        print(json.dumps({k: rec[k] for k in ("clip", "frames", "objects", "body_joint_err_mean_mm",
                                              "smplx_fingertip_err_mean_mm", "wall_s")}), flush=True)
        print("   mano", json.dumps(rec["mano"]), flush=True)
    if character is None:
        return
    clips = {c["clip"]: c for c in old.get("clips", [])}
    clips.update({c["clip"]: c for c in recs})
    summary = {"converter": humoto.converter_meta(args.fps, args.root, character),
               "betas": [float(b) for b in character["betas"]],
               "mano_betas": [float(b) for b in character["mano_betas"]],
               "clips": [clips[k] for k in sorted(clips)]}
    summary_path.write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
