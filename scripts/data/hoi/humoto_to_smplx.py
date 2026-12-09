"""Convert HUMOTO ``.glb`` sequences to SMPL-X bodies + MANO hands + objects (the HOI loader's input)."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _rel(path: Path) -> str:
    from extreme_motion_retargeting.paths import DATA_DIR

    p = Path(os.path.abspath(path))
    return next(
        (
            p.relative_to(r).as_posix()
            for r in (Path(os.path.abspath(DATA_DIR)), DATA_DIR.resolve())
            if p.is_relative_to(r)
        ),
        p.name,
    )


def main() -> None:
    from extreme_motion_retargeting.datasets import humoto

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequences", nargs="*", help="sequence names (default: all)")
    for flag, kw in (
        (
            "--root",
            dict(
                type=Path, default=None, help="HUMOTO root (default $EMR_HUMOTO_DIR or <data>/raw_datasets/hoi/humoto)"
            ),
        ),
        ("--out-dir", dict(type=Path, default=None, help="default <data>/datasets/hoi/humoto_smplx")),
        ("--fps", dict(type=float, default=humoto.HUMOTO_FPS)),
        (
            "--no-arm-ik",
            dict(action="store_true", help="keep the transferred arms (SMPL-X wrists off the MANO wrists)"),
        ),
        ("--skip-existing", dict(action="store_true")),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    import numpy as np
    import torch

    torch.set_num_threads(1)
    names, out_dir = args.sequences or humoto.list_sequences(args.root), humoto.converted_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    character, bind0, recs, summary_path = None, None, [], out_dir / "conversion_summary.json"
    old = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    for name in names:
        out = out_dir / f"{name}.npz"
        if args.skip_existing and out.is_file():
            continue
        t0 = time.perf_counter()
        if character is None:
            clip = humoto.read_humoto(name, args.root, args.fps)
            character, bind0 = humoto.character_fit(clip), clip.joint_bind
        data, rec = humoto.convert_humoto(
            name, args.root, args.fps, character=character, arm_ik_to_mano=not args.no_arm_ik
        )
        bind = humoto.read_humoto(name, args.root, args.fps).joint_bind
        if bind.shape != bind0.shape or np.abs(bind - bind0).max() > 1e-5:
            raise SystemExit(f"{name}: character bind pose differs from first sequence")
        humoto.save_converted(
            out,
            data,
            {
                **humoto.converter_meta(args.fps, args.root, character),
                "source": f"raw_datasets/hoi/humoto/humoto/{name}/{name}.glb",
                "arm_ik_to_mano": not args.no_arm_ik,
            },
        )
        rec["wall_s"], rec["output"] = round(time.perf_counter() - t0, 2), _rel(out)
        recs.append(rec)
        print(
            json.dumps({k: rec[k] for k in ("clip", "frames", "objects", "body_joint_err_mean_mm", "wall_s")}),
            flush=True,
        )
    if character is not None:
        clips = {**{c["clip"]: c for c in old.get("clips", [])}, **{c["clip"]: c for c in recs}}
        summary_path.write_text(
            json.dumps(
                {
                    "converter": humoto.converter_meta(args.fps, args.root, character),
                    "betas": [float(b) for b in character["betas"]],
                    "mano_betas": [float(b) for b in character["mano_betas"]],
                    "clips": [clips[k] for k in sorted(clips)],
                },
                indent=1,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
