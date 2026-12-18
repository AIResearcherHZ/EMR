"""Convert screened ``hoi_dataset`` v2 whole-body clips (OMOMO, ParaHome, GRAB, ARCTIC) to AMASS-style SMPL-X ``.npz``.

Reads canonical ``+Z``-up motions from ``--hoi-root`` (default ``$EMR_HOI_DATASET_DIR`` or
``<data>/datasets/hoi/hoi_dataset``), applies strict kinematic screening (``emr.datasets.hoi_body``),
optionally applies hemisphere-continuous 3-frame quaternion median + 7-frame Savitzky-Golay smoothing
(off by default), grounds ``sole_p01`` to ``z = 0``, and writes clean ``allow_pickle=False`` SMPL-X
``.npz`` files plus ``_prep_manifest.json`` (relative paths only).

Examples::

    # Audit only (no output .npz written)
    EMR_HOI_DATASET_DIR=/path/to/hoi_dataset uv run python scripts/data/locomotion/hoi_to_smplx.py --audit-only

    # Convert all three kept datasets into data/datasets/locomotion/<dataset>_smplx/
    EMR_HOI_DATASET_DIR=/path/to/hoi_dataset uv run python scripts/data/locomotion/hoi_to_smplx.py

    # Convert ParaHome with optional simple jitter filtering enabled
    EMR_HOI_DATASET_DIR=/path/to/hoi_dataset uv run python scripts/data/locomotion/hoi_to_smplx.py \\
        --datasets parahome --simple-filter --out-dir /path/to/out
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
    from emr.datasets.hoi_body import SUPPORTED_DATASETS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=SUPPORTED_DATASETS, default=list(SUPPORTED_DATASETS))
    ap.add_argument(
        "--hoi-root",
        type=Path,
        default=None,
        help="hoi_dataset root (default $EMR_HOI_DATASET_DIR or <data>/datasets/hoi/hoi_dataset)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="parent output folder (default: <data>/datasets/locomotion/<dataset>_smplx per dataset)",
    )
    ap.add_argument("--body-models", type=Path, default=None, help="folder with smplx/ (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument(
        "--require-t0-grab",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="restrict grab to metadata/tiers/T0{A,B}_*.jsonl (default on)",
    )
    ap.add_argument(
        "--strict-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply whole-body kinematic quality filter (default on)",
    )
    ap.add_argument(
        "--filter-preset",
        choices=("strict", "calibrated"),
        default="strict",
        help="quality threshold preset: strict (default) or calibrated (100STYLE/BONES-SEED p95-p99)",
    )
    ap.add_argument(
        "--ground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="shift sole_p01 to z = 0 and reject large floor shifts / outliers (default on)",
    )
    ap.add_argument(
        "--simple-filter",
        action="store_true",
        help=(
            "apply hemisphere-continuous 3-frame quat median + 7-frame SavGol smoothing "
            "before screening (off by default)"
        ),
    )
    ap.add_argument(
        "--audit-only",
        action="store_true",
        help="run screening and report counts without writing converted .npz files",
    )
    ap.add_argument("--skip-existing", action="store_true", help="skip clips whose output .npz already exists")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N clips per dataset")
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
        read_hoi_body,
        save_smplx_npz,
    )

    fcfg = CALIBRATED_QUALITY_FILTER if job["filter_preset"] == "calibrated" else DEFAULT_QUALITY_FILTER

    src = Path(job["src"])
    out_path = Path(job["out_path"])
    if job["skip_existing"] and not job["audit_only"] and out_path.is_file():
        import zipfile

        import numpy as np

        from emr.io import is_valid_npz

        if is_valid_npz(out_path, required_keys=("poses", "fps", "gender")):
            try:
                with np.load(out_path, allow_pickle=False) as z:
                    return {
                        "status": "ok",
                        "name": src.stem,
                        "frames": int(z["poses"].shape[0]),
                        "fps": float(z["fps"]),
                        "gender": str(z["gender"]),
                        "resumed": True,
                    }
            except (OSError, EOFError, zipfile.BadZipFile, KeyError, ValueError):
                pass
    try:
        params = read_hoi_body(
            src,
            data_root=job["data_root"],
            simple_filter=job["simple_filter"],
            ground=False,
        )
        audit = audit_body_params(params, fcfg)
        if job["strict_filter"] and not audit["passed"]:
            return {"status": "drop_quality", "name": src.stem, "reasons": audit["reasons"]}
        if job["ground"] and not job["audit_only"]:
            try:
                params, floor_info = ground_smplx_params(
                    params,
                    model_dir=job["body_models"],
                    filter_cfg=fcfg,
                    strict=job["strict_filter"],
                )
            except ValueError as e:
                return {"status": "drop_floor", "name": src.stem, "err": str(e)}
        else:
            floor_info = {}
        if not job["audit_only"]:
            # Store source relative to hoi_dataset root (never absolute).
            src_rel = f"hoi_dataset/original/motions/{job['dataset']}/{src.name}"
            params.meta = {**(params.meta or {}), "source": src_rel, "source_root": "data"}
            save_smplx_npz(
                params,
                out_path,
                converter_meta={
                    "tool": "scripts/data/locomotion/hoi_to_smplx.py",
                    "strict_filter": job["strict_filter"],
                    "filter_preset": job["filter_preset"],
                    "simple_filter": job["simple_filter"],
                    "grounded": job["ground"],
                },
            )
        return {
            "status": "ok",
            "name": src.stem,
            "frames": int(len(params.poses)),
            "fps": float(params.fps),
            "gender": params.gender,
            **floor_info,
        }
    except Exception as e:
        return {"status": "err", "name": src.stem, "err": str(e)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    from emr import paths
    from emr.datasets.hoi_body import list_hoi_body_clips, resolve_hoi_dataset_root

    hoi_root = resolve_hoi_dataset_root(args.hoi_root)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    for ds in args.datasets:
        t0 = time.perf_counter()
        require_t0 = args.require_t0_grab if ds == "grab" else False
        files = list_hoi_body_clips(ds, root=hoi_root, require_t0=require_t0)
        if args.limit is not None:
            files = files[: args.limit]
        out_dir = (
            (args.out_dir / ds)
            if args.out_dir is not None
            else (paths.DATA_DIR / paths.DATASETS / "locomotion" / f"{ds}_smplx")
        )
        if not args.audit_only:
            out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [
            {
                "dataset": ds,
                "src": str(p),
                "out_path": str(out_dir / f"{p.stem}.npz"),
                "data_root": str(paths.DATA_DIR),
                "body_models": None if args.body_models is None else str(args.body_models),
                "strict_filter": args.strict_filter,
                "filter_preset": args.filter_preset,
                "simple_filter": args.simple_filter,
                "ground": args.ground,
                "audit_only": args.audit_only,
                "skip_existing": args.skip_existing,
            }
            for p in files
        ]
        if args.workers == 1 or len(jobs) <= 4:
            res = [_process_one(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                res = list(ex.map(_process_one, jobs, chunksize=16))

        ok = [r for r in res if r["status"] == "ok"]
        drops: dict[str, int] = {}
        for r in res:
            if r["status"] != "ok":
                drops[r["status"]] = drops.get(r["status"], 0) + 1
        frames = sum(r["frames"] for r in ok)
        wall_s = round(time.perf_counter() - t0, 1)
        print(
            f"[{ds}] listed={len(files)} kept={len(ok)} frames={frames:,} "
            f"({frames / 30.0 / 3600.0:.2f} h) drops={drops} wall={wall_s:.1f}s",
            flush=True,
        )
        if not args.audit_only:
            manifest = {
                "dataset": ds,
                "listed_clips": len(files),
                "kept_clips": len(ok),
                "kept_frames": frames,
                "kept_hours": round(frames / 30.0 / 3600.0, 3),
                "drops": drops,
                "require_t0": require_t0,
                "strict_filter": args.strict_filter,
                "filter_preset": args.filter_preset,
                "simple_filter": args.simple_filter,
                "ground": args.ground,
                "wall_s": wall_s,
                "clips": sorted(ok, key=lambda x: x["name"]),
            }
            from emr.io import atomic_write_json

            atomic_write_json(out_dir / "_prep_manifest.json", manifest, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
