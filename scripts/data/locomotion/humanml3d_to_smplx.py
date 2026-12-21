"""Convert HumanML3D ``motion272`` SMPL-X ``.npz`` (Y-up, pelvis ``trans``) to grounded Z-up SMPL-X ``.npz``.

Rotates each clip from Y-up to EMR's Z-up frame via :data:`emr.human.smplx.SMPLX_TO_WORLD`, converts the
recovered pelvis-joint trajectory to SMPL-X ``transl = pelvis_z - J0``, optionally applies hemisphere-continuous
smoothing (off by default), grounds ``sole_p01`` to ``z = 0``, and writes clean ``allow_pickle=False``
AMASS-style SMPL-X ``.npz`` files plus ``_prep_manifest.json`` (relative paths only).

Examples::

    # Audit only (no .npz written)
    EMR_HUMANML3D_DIR=/path/to/humanml3d/smplx uv run python scripts/data/locomotion/humanml3d_to_smplx.py --audit-only

    # Convert original + mirrored clips to a staging folder
    uv run python scripts/data/locomotion/humanml3d_to_smplx.py \\
        --humanml3d-dir /path/to/humanml3d/smplx --out-dir /path/to/inputs_smplx/humanml3d --workers 8
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--humanml3d-dir",
        type=Path,
        default=None,
        help=(
            "HumanML3D smplx/ directory "
            "(default $EMR_HUMANML3D_DIR or <data>/raw_datasets/locomotion/humanml3d/smplx)"
        ),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output folder (default <data>/datasets/locomotion/humanml3d_smplx)",
    )
    ap.add_argument("--body-models", type=Path, default=None, help="folder with smplx/ (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument(
        "--include-mirrors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="include mirrored M*.npz clips (default on)",
    )
    ap.add_argument(
        "--filter-preset",
        choices=("none", "strict", "calibrated"),
        default="none",
        help="optional kinematic quality filter preset (default none: keep all valid clips)",
    )
    ap.add_argument(
        "--simple-filter",
        action="store_true",
        help="apply hemisphere-continuous 3-frame quat median + 7-frame SavGol smoothing (off by default)",
    )
    ap.add_argument(
        "--ground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="shift sole_p01 to z = 0 (default on)",
    )
    ap.add_argument(
        "--strict-floor",
        action="store_true",
        help="reject clips exceeding filter_preset's floor shift / outlier gap limits (off by default)",
    )
    ap.add_argument("--audit-only", action="store_true", help="screen without writing output .npz files")
    ap.add_argument("--skip-existing", action="store_true", help="skip clips whose output .npz already exists")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N clips")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (default 8)")
    return ap.parse_args(argv)


def _process_one(job: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from emr.datasets.hoi_body import (
        CALIBRATED_QUALITY_FILTER,
        DEFAULT_QUALITY_FILTER,
        audit_body_params,
        ground_smplx_params,
        save_smplx_npz,
        saved_clip_record,
    )
    from emr.datasets.humanml3d import read_humanml3d_smplx

    src = Path(job["src"])
    out_path = Path(job["out_path"])
    clip_name = f"humanml3d__{src.stem}" if job["prefix"] else src.stem
    if job["skip_existing"] and not job["audit_only"]:
        rec = saved_clip_record(out_path, clip_name, is_mirror=src.stem.startswith("M"))
        if rec is not None:
            return rec
    try:
        params = read_humanml3d_smplx(
            src,
            data_root=job["data_root"],
            model_dir=job["body_models"],
            simple_filter=job["simple_filter"],
            ground=False,
        )
        preset = job["filter_preset"]
        fcfg = CALIBRATED_QUALITY_FILTER if preset == "calibrated" else DEFAULT_QUALITY_FILTER
        if preset != "none":
            audit = audit_body_params(params, fcfg)
            if not audit["passed"]:
                return {"status": "drop_quality", "name": src.stem, "reasons": audit["reasons"]}
        if job["ground"] and not job["audit_only"]:
            try:
                params, floor_info = ground_smplx_params(
                    params,
                    model_dir=job["body_models"],
                    filter_cfg=fcfg,
                    strict=job["strict_floor"],
                )
            except ValueError as e:
                return {"status": "drop_floor", "name": src.stem, "err": str(e)}
        else:
            floor_info = {}
        if not job["audit_only"]:
            params.meta = {**(params.meta or {}), "source": f"humanml3d/smplx/{src.name}", "source_root": "data"}
            save_smplx_npz(
                params,
                out_path,
                converter_meta={
                    "tool": "scripts/data/locomotion/humanml3d_to_smplx.py",
                    "filter_preset": preset,
                    "simple_filter": job["simple_filter"],
                    "grounded": job["ground"],
                    "strict_floor": job["strict_floor"],
                    "is_mirror": src.stem.startswith("M"),
                },
            )
        return {
            "status": "ok",
            "name": clip_name,
            "frames": int(len(params.poses)),
            "fps": float(params.fps),
            "gender": params.gender,
            "is_mirror": src.stem.startswith("M"),
            **floor_info,
        }
    except Exception as e:
        return {"status": "err", "name": src.stem, "err": str(e)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    t0 = time.perf_counter()

    from emr import paths
    from emr.datasets.humanml3d import list_humanml3d_clips

    files = list_humanml3d_clips(args.humanml3d_dir, include_mirrors=args.include_mirrors)
    if args.limit is not None:
        files = files[: args.limit]
    out_dir = args.out_dir or (paths.DATA_DIR / paths.DATASETS / "locomotion" / "humanml3d_smplx")
    if not args.audit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        {
            "src": str(p),
            "out_path": str(out_dir / f"{p.stem}.npz"),
            "data_root": str(paths.DATA_DIR),
            "body_models": None if args.body_models is None else str(args.body_models),
            "filter_preset": args.filter_preset,
            "simple_filter": args.simple_filter,
            "ground": args.ground,
            "strict_floor": args.strict_floor,
            "audit_only": args.audit_only,
            "skip_existing": args.skip_existing,
            "prefix": False,
        }
        for p in files
    ]
    if args.workers == 1 or len(jobs) <= 4:
        res = [_process_one(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(_process_one, jobs, chunksize=32))

    ok = [r for r in res if r["status"] == "ok"]
    drops: dict[str, int] = {}
    for r in res:
        if r["status"] != "ok":
            drops[r["status"]] = drops.get(r["status"], 0) + 1
    frames = sum(r["frames"] for r in ok)
    wall_s = round(time.perf_counter() - t0, 1)
    print(
        f"[humanml3d] listed={len(files)} kept={len(ok)} frames={frames:,} "
        f"({frames / 30.0 / 3600.0:.2f} h) drops={drops} wall={wall_s:.1f}s",
        flush=True,
    )
    if not args.audit_only:
        manifest = {
            "dataset": "humanml3d",
            "listed_clips": len(files),
            "kept_clips": len(ok),
            "kept_frames": frames,
            "kept_hours": round(frames / 30.0 / 3600.0, 3),
            "include_mirrors": args.include_mirrors,
            "filter_preset": args.filter_preset,
            "simple_filter": args.simple_filter,
            "ground": args.ground,
            "strict_floor": args.strict_floor,
            "drops": drops,
            "wall_s": wall_s,
            "clips": sorted(ok, key=lambda x: x["name"]),
        }
        from emr.io import atomic_write_json

        atomic_write_json(out_dir / "_prep_manifest.json", manifest, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
