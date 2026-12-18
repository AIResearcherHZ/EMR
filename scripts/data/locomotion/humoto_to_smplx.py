"""Convert standing-active, support-free HUMOTO ``.glb`` clips to AMASS-style SMPL-X ``.npz``.

Reads HUMOTO sequences from ``--humoto-root`` (default ``$EMR_HUMOTO_DIR`` or
``<data>/raw_datasets/hoi/humoto``) or extracts selected ``.glb`` files from ``--humoto-zip``,
fits the shared Mixamo -> SMPL-X character once via :mod:`emr.datasets.humoto`, checks Mixamo
bind-pose consistency, applies hemisphere-continuous 3-frame quaternion median + 7-frame
Savitzky-Golay smoothing, screens with :data:`emr.datasets.hoi_body.CALIBRATED_QUALITY_FILTER`
and distortion bounds, grounds ``sole_p01`` to ``z = 0``, and writes clean
``allow_pickle=False`` SMPL-X ``.npz`` files plus ``_prep_manifest.json`` (relative paths only).

Examples::

    # From an extracted HUMOTO folder
    uv run python scripts/data/locomotion/humoto_to_smplx.py \\
        --humoto-root /path/to/humoto --out-dir data/datasets/locomotion/humoto_smplx

    # From HUMOTO.zip using hoi_dataset/original/motions/humoto for standing pre-selection
    EMR_HOI_DATASET_DIR=/path/to/hoi_dataset uv run python scripts/data/locomotion/humoto_to_smplx.py \\
        --humoto-zip /path/to/HUMOTO.zip --extract-dir data/cache/humoto_extract \\
        --use-hoi-preselect --out-dir data/datasets/locomotion/humoto_smplx
"""

from __future__ import annotations

import argparse
import os
import pickle
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

# Support-dependent / terrain / non-standing HUMOTO keyword patterns.
HUMOTO_SUPPORT_PAT = re.compile(
    r"(sit|seat|sitting|sofa|couch|bench|bed|lie|lying|recline|squat|kneel|crouch|lean|"
    r"stair|climb|ladder|ramp|slope|under_the_table|on_the_floor|stand_on|step_stool)",
    re.I,
)

MAX_POS_P99_MM = 30.0
MAX_ANG_P99_DEG = 8.0
DEFAULT_PELVIS_Z_RANGE = (0.55, 1.3)

_WORKER_CHARACTER: Any = None
_WORKER_BIND0: np.ndarray | None = None
_WORKER_EXTRACT_DIR: Path | None = None
_WORKER_OUT_DIR: Path | None = None
_WORKER_AUDIT_ONLY: bool = False
_WORKER_SKIP_EXISTING: bool = False
_WORKER_SIMPLE_FILTER: bool = True


def select_standing_from_hoi(hoi_humoto_dir: Path, *, min_frames: int = 60, min_path_len: float = 0.5) -> list[str]:
    """Select standing-active, non-sitting sequence names from ``hoi_dataset/original/motions/humoto``."""
    selected: list[str] = []
    for p in sorted(hoi_humoto_dir.glob("*.npz")):
        with np.load(p, allow_pickle=False) as z:
            bt = np.asarray(z["body_transl"], dtype=np.float64)
            t_mat = np.asarray(z["T_world_from_src"], dtype=np.float64)
            bt_w = bt @ t_mat[:3, :3].T + t_mat[:3, 3][None]
            path = float(np.sum(np.linalg.norm(np.diff(bt_w, axis=0), axis=1))) if len(bt_w) > 1 else 0.0
            z_min = float(bt_w[:, 2].min()) if len(bt_w) else 0.0
            n = len(bt)
        has_kw = bool(HUMOTO_SUPPORT_PAT.search(p.stem))
        if n >= min_frames and path >= min_path_len and z_min >= 0.65 and (not has_kw or z_min >= 0.72):
            selected.append(p.stem.removeprefix("humoto__"))
    return selected


def extract_selected_glbs(zip_path: Path, extract_dir: Path, seq_names: list[str]) -> list[str]:
    """Extract only requested ``<seq>/<seq>.glb`` files from ``HUMOTO.zip`` (path-traversal safe, atomic)."""
    from emr.io import atomic_write_bytes

    want = set(seq_names)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root_resolved = extract_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            nm = info.filename
            if "__MACOSX" in nm or "/._" in nm or not nm.endswith(".glb"):
                continue
            parts = [seg for seg in nm.replace("\\", "/").split("/") if seg]
            if len(parts) >= 3 and parts[-2] in want:
                seq_seg, file_seg = parts[-2], parts[-1]
                if seq_seg in (".", "..") or file_seg in (".", ".."):
                    continue
                dst = extract_dir / "humoto" / seq_seg / file_seg
                if not dst.resolve().is_relative_to(root_resolved):
                    raise ValueError(f"Unsafe zip member path escapes extract_dir: {nm!r}")
                if not dst.is_file():
                    with zf.open(info) as src:
                        atomic_write_bytes(dst, src.read())
    return sorted(s for s in seq_names if (extract_dir / "humoto" / s / f"{s}.glb").is_file())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--humoto-root",
        type=Path,
        default=None,
        help=(
            "HUMOTO root containing humoto/<seq>/<seq>.glb "
            "(default $EMR_HUMOTO_DIR or <data>/raw_datasets/hoi/humoto)"
        ),
    )
    ap.add_argument(
        "--humoto-zip",
        type=Path,
        default=None,
        help="optional path to HUMOTO.zip for selective extraction",
    )
    ap.add_argument("--extract-dir", type=Path, default=None, help="target folder when extracting from --humoto-zip")
    ap.add_argument(
        "--use-hoi-preselect",
        action="store_true",
        help="pre-select standing-active non-sitting sequences from <hoi-root>/original/motions/humoto",
    )
    ap.add_argument(
        "--hoi-root",
        type=Path,
        default=None,
        help="hoi_dataset root for --use-hoi-preselect (default $EMR_HOI_DATASET_DIR)",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="output folder (default <data>/datasets/locomotion/humoto_smplx)",
    )
    ap.add_argument(
        "--simple-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply hemisphere-continuous 3-frame quat median + 7-frame SavGol smoothing (default on)",
    )
    ap.add_argument("--audit-only", action="store_true", help="screen without writing output .npz files")
    ap.add_argument("--skip-existing", action="store_true", help="skip sequences whose output .npz already exists")
    ap.add_argument("--limit", type=int, default=None, help="process only the first N candidate sequences")
    ap.add_argument("--workers", type=int, default=8, help="worker processes (default 8)")
    return ap.parse_args(argv)


def _init_worker(
    character_bytes: bytes,
    bind0: np.ndarray,
    extract_dir: str,
    out_dir: str,
    audit_only: bool,
    skip_existing: bool,
    simple_filter: bool,
) -> None:
    global _WORKER_CHARACTER, _WORKER_BIND0, _WORKER_EXTRACT_DIR, _WORKER_OUT_DIR
    global _WORKER_AUDIT_ONLY, _WORKER_SKIP_EXISTING, _WORKER_SIMPLE_FILTER
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    _WORKER_CHARACTER = pickle.loads(character_bytes)
    _WORKER_BIND0 = bind0
    _WORKER_EXTRACT_DIR = Path(extract_dir)
    _WORKER_OUT_DIR = Path(out_dir)
    _WORKER_AUDIT_ONLY = audit_only
    _WORKER_SKIP_EXISTING = skip_existing
    _WORKER_SIMPLE_FILTER = simple_filter


def _convert_one(seq_name: str) -> dict[str, Any]:
    from emr.datasets import humoto
    from emr.datasets.hoi_body import (
        CALIBRATED_QUALITY_FILTER,
        audit_body_params,
        ground_smplx_params,
        save_smplx_npz,
        simple_filter_body_params,
    )
    from emr.human.smplx import SMPLXParams

    assert _WORKER_OUT_DIR is not None and _WORKER_EXTRACT_DIR is not None and _WORKER_BIND0 is not None
    out_path = _WORKER_OUT_DIR / f"humoto__{seq_name}.npz"
    if _WORKER_SKIP_EXISTING and not _WORKER_AUDIT_ONLY and out_path.is_file():
        from emr.io import is_valid_npz

        if is_valid_npz(out_path, required_keys=("poses", "fps", "gender")):
            try:
                with np.load(out_path, allow_pickle=False) as z:
                    return {
                        "status": "ok",
                        "name": f"humoto__{seq_name}",
                        "seq_name": seq_name,
                        "frames": int(z["poses"].shape[0]),
                        "fps": float(z["fps"]),
                        "gender": str(z["gender"]),
                        "resumed": True,
                    }
            except (OSError, EOFError, zipfile.BadZipFile, KeyError, ValueError):
                pass
    try:
        clip = humoto.read_humoto(seq_name, root=_WORKER_EXTRACT_DIR, fps=humoto.HUMOTO_FPS)
        if clip.joint_bind.shape != _WORKER_BIND0.shape or float(np.abs(clip.joint_bind - _WORKER_BIND0).max()) > 1e-5:
            return {"status": "drop_bind", "name": seq_name}
        data, rec = humoto.convert_humoto(
            seq_name,
            root=_WORKER_EXTRACT_DIR,
            fps=humoto.HUMOTO_FPS,
            character=_WORKER_CHARACTER,
            arm_ik_to_mano=False,
        )
        params = SMPLXParams(
            poses=np.asarray(data["poses"], dtype=np.float64),
            trans=np.asarray(data["trans"], dtype=np.float64),
            betas=np.asarray(data["betas"], dtype=np.float64),
            gender=str(data["gender"]),
            fps=float(data["fps"]),
            flat_hand_mean=bool(data.get("flat_hand_mean", True)),
            meta={
                "dataset": "humoto",
                "clip_id": f"humoto__{seq_name}",
                "source": f"humoto/humoto/{seq_name}/{seq_name}.glb",
                "body_model_source": "mixamo_smplx",
            },
        )
        fcfg = replace(CALIBRATED_QUALITY_FILTER, pelvis_z_range=DEFAULT_PELVIS_Z_RANGE)
        raw_audit = audit_body_params(params, fcfg)
        if _WORKER_SIMPLE_FILTER:
            work_params, dist = simple_filter_body_params(params, window=7, polyorder=2)
        else:
            work_params, dist = params, {"pos_p99_mm": 0.0, "ang_p99_deg": 0.0}
        flt_audit = audit_body_params(work_params, fcfg)
        if not flt_audit["passed"]:
            return {"status": "drop_quality", "name": seq_name, "reasons": flt_audit["reasons"]}
        if dist["pos_p99_mm"] > MAX_POS_P99_MM or dist["ang_p99_deg"] > MAX_ANG_P99_DEG:
            return {"status": "drop_distort", "name": seq_name, "dist": dist}
        try:
            g_params, finfo = ground_smplx_params(work_params, filter_cfg=fcfg, strict=True)
        except ValueError as e:
            return {"status": "drop_floor", "name": seq_name, "err": str(e)}
        if not _WORKER_AUDIT_ONLY:
            save_smplx_npz(
                g_params,
                out_path,
                converter_meta={
                    "tool": "scripts/data/locomotion/humoto_to_smplx.py",
                    "arm_ik_to_mano": False,
                    "raw_passed_calibrated": bool(raw_audit["passed"]),
                    "simple_filter_applied": _WORKER_SIMPLE_FILTER,
                    "body_joint_err_mean_mm": rec.get("body_joint_err_mean_mm"),
                },
            )
        return {
            "status": "ok",
            "name": f"humoto__{seq_name}",
            "seq_name": seq_name,
            "frames": int(len(g_params.poses)),
            "fps": float(g_params.fps),
            "gender": g_params.gender,
            "raw_passed": bool(raw_audit["passed"]),
            "dist": dist,
            "ground_offset_z": finfo["ground_offset_z"],
        }
    except Exception as e:
        return {"status": "err", "name": seq_name, "err": str(e)}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    t0 = time.perf_counter()

    from emr import paths
    from emr.datasets import humoto
    from emr.datasets.hoi_body import resolve_hoi_dataset_root

    out_dir = args.out_dir or (paths.DATA_DIR / paths.DATASETS / "locomotion" / "humoto_smplx")
    if args.humoto_zip is not None:
        if args.extract_dir is None:
            raise SystemExit("--extract-dir is required when using --humoto-zip")
        source_root = args.extract_dir
        if args.use_hoi_preselect:
            hoi_root = resolve_hoi_dataset_root(args.hoi_root)
            candidates = select_standing_from_hoi(hoi_root / "original" / "motions" / "humoto")
        else:
            with zipfile.ZipFile(args.humoto_zip) as zf:
                candidates = sorted(
                    {
                        nm.split("/")[-2]
                        for nm in zf.namelist()
                        if nm.endswith(".glb") and "__MACOSX" not in nm and "/._" not in nm and len(nm.split("/")) >= 3
                    }
                )
        if args.limit is not None:
            candidates = candidates[: args.limit]
        present = extract_selected_glbs(args.humoto_zip, source_root, candidates)
    else:
        source_root = humoto.resolve_humoto_root(args.humoto_root)
        if args.use_hoi_preselect:
            hoi_root = resolve_hoi_dataset_root(args.hoi_root)
            want = set(select_standing_from_hoi(hoi_root / "original" / "motions" / "humoto"))
            present = sorted(s for s in humoto.list_sequences(source_root) if s in want)
        else:
            present = humoto.list_sequences(source_root)
        if args.limit is not None:
            present = present[: args.limit]

    if not present:
        raise SystemExit("No HUMOTO sequences selected.")

    if not args.audit_only:
        out_dir.mkdir(parents=True, exist_ok=True)
    clip0 = humoto.read_humoto(present[0], root=source_root, fps=humoto.HUMOTO_FPS)
    character = humoto.character_fit(clip0)
    char_bytes = pickle.dumps(character)
    bind0 = np.asarray(clip0.joint_bind)

    init_args = (
        char_bytes,
        bind0,
        str(source_root),
        str(out_dir),
        args.audit_only,
        args.skip_existing,
        args.simple_filter,
    )
    if args.workers == 1 or len(present) <= 2:
        _init_worker(*init_args)
        res = [_convert_one(s) for s in present]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=init_args,
        ) as ex:
            res = list(ex.map(_convert_one, present, chunksize=4))

    ok = [r for r in res if r["status"] == "ok"]
    drops: dict[str, int] = {}
    for r in res:
        if r["status"] != "ok":
            drops[r["status"]] = drops.get(r["status"], 0) + 1
    frames = sum(r["frames"] for r in ok)
    wall_s = round(time.perf_counter() - t0, 1)
    print(
        f"[humoto] present={len(present)} kept={len(ok)} frames={frames:,} "
        f"({frames / 30.0 / 3600.0:.2f} h) drops={drops} wall={wall_s:.1f}s",
        flush=True,
    )
    if not args.audit_only:
        manifest = {
            "dataset": "humoto",
            "selected_standing_active": len(present),
            "kept_clips": len(ok),
            "kept_frames": frames,
            "kept_hours": round(frames / 30.0 / 3600.0, 3),
            "raw_passed_among_kept": sum(1 for r in ok if r.get("raw_passed")),
            "simple_filter": args.simple_filter,
            "drops": drops,
            "dropped_details": [r for r in res if r["status"] != "ok"],
            "wall_s": wall_s,
            "clips": sorted(ok, key=lambda x: x["name"]),
        }
        from emr.io import atomic_write_json

        atomic_write_json(out_dir / "_prep_manifest.json", manifest, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
