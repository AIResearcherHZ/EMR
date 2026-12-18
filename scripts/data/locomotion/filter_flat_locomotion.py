"""Flat-floor, support-free filtering and reproducible JSON manifest builder for Unitree G1 locomotion sets.

Applies the strict terrain-free / support-free rules across the 7 P1 locomotion datasets
(``lafan1``, ``100style``, ``bones_seed_flat``, ``omomo``, ``grab``, ``arctic``, ``humoto``):

* ``bones_seed_flat``: word-boundary metadata filter (on top of ``configs/benchmarks/bones_seed_flat.json``)
  removing sitting, wall-leaning, lying, crawling, kneeling, planking, chairs/sofas/benches/stools/beds/
  boxes/stairs/ladders/tables/walls/rails/ramps/crutches/canes/safety pads.
* ``omomo``: removes deep-crouch / low-pelvis clips with ``min(root_z) < 0.35 m`` or ``median(root_z) < 0.50 m``.
* ``humoto``: removes support/terrain keywords (incl. ``step_stool``) and clips outside
  ``0.50 m <= root_z <= 1.00 m``.

Emits ``manifests/included_clips.json`` and ``manifests/excluded_clips.json`` (relative clip names only).
Destructive filtering flags (``--apply-bones-filter``, ``--apply-omomo-low-pelvis``, ``--apply-humoto-filter``)
are off by default.

Examples::

    # Build manifests without modifying .npz folders
    uv run python scripts/data/locomotion/filter_flat_locomotion.py \\
        --root /path/to/locomotion_dataset_g1 --bones-csv /path/to/seed_metadata_v004.csv --write-manifests

    # Apply the extra BONES-SEED metadata filter and repack part_*.npz atomically
    uv run python scripts/data/locomotion/filter_flat_locomotion.py \\
        --root /path/to/locomotion_dataset_g1 --bones-csv /path/to/seed_metadata_v004.csv \\
        --apply-bones-filter --write-manifests
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.io import atomic_savez, atomic_write_json

P1_DATASETS: tuple[str, ...] = ("lafan1", "100style", "bones_seed_flat", "omomo", "grab", "arctic", "humoto")

BONES_BAD_BODY_POS_PAT = re.compile(
    r"\b(sit|sitting|leaning on wall|leaning|lying|crawling|kneeling|planking)\b",
    re.I,
)
BONES_BAD_PROPS_PAT = re.compile(
    r"\b(chair|sofa|couch|bench|stool|bed|box|stair|stairs|step|steps|ladder|table|"
    r"scaffolding|wall|rail|railing|ledge|ramp|crutch|crutches|cane|safety pad)\b",
    re.I,
)
BONES_BAD_TOM_PAT = re.compile(
    r"\b(climb|climbing|stair|stairs|vault|ladder|crawling|sit|sitting|lying)\b",
    re.I,
)
HUMOTO_SUPPORT_PAT = re.compile(
    r"(sit|seat|sitting|sofa|couch|bench|bed|lie|lying|recline|squat|kneel|crouch|lean|"
    r"stair|climb|ladder|ramp|slope|under_the_table|on_the_floor|stand_on|step_stool)",
    re.I,
)

OMOMO_MIN_ROOT_Z_M = 0.35
OMOMO_MED_ROOT_Z_M = 0.50
HUMOTO_MIN_ROOT_Z_M = 0.50
HUMOTO_MAX_ROOT_Z_M = 1.00
HUMOTO_KW_MIN_ROOT_Z_M = 0.65


def classify_bones_seed_extra(metadata_csv: Path, base_removed: set[str] | None = None) -> dict[str, list[str]]:
    """Return ``{move_name: [reasons]}`` for support/terrain/non-upright moves not already in ``base_removed``."""
    already = base_removed or set()
    extra: dict[str, list[str]] = {}
    with metadata_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mv = r["move_name"]
            if mv in already:
                continue
            bp = (r.get("content_body_position") or "").lower()
            pr = (r.get("content_props") or "").lower()
            tom = (r.get("content_type_of_movement") or "").lower()
            reasons: list[str] = []
            if BONES_BAD_BODY_POS_PAT.search(bp):
                reasons.append(f"body_position:{bp}")
            if BONES_BAD_PROPS_PAT.search(pr):
                reasons.append(f"props:{pr}")
            if BONES_BAD_TOM_PAT.search(tom):
                reasons.append(f"type_of_movement:{tom}")
            if reasons:
                extra[mv] = sorted(set(reasons))
    return extra


def omomo_low_pelvis_reason(root_z: np.ndarray) -> str | None:
    """Return exclusion reason if an OMOMO trajectory has low-pelvis crouch/support height, else ``None``."""
    rz = np.asarray(root_z, dtype=np.float64)
    z_min, z_med = float(rz.min()), float(np.median(rz))
    if z_min < OMOMO_MIN_ROOT_Z_M or z_med < OMOMO_MED_ROOT_Z_M:
        return f"low_pelvis_support_or_deep_crouch:min={z_min:.2f}m,med={z_med:.2f}m"
    return None


def humoto_exclusion_reason(name: str, root_z: np.ndarray) -> str | None:
    """Return exclusion reason for a retargeted HUMOTO clip violating flat standing bounds, else ``None``."""
    rz = np.asarray(root_z, dtype=np.float64)
    z_min, z_max = float(rz.min()), float(rz.max())
    if HUMOTO_SUPPORT_PAT.search(name) and ("step_stool" in name.lower() or z_min < HUMOTO_KW_MIN_ROOT_Z_M):
        return "terrain_or_support_keyword"
    if z_min < HUMOTO_MIN_ROOT_Z_M or z_max > HUMOTO_MAX_ROOT_Z_M:
        return f"height_support_or_elevated:min={z_min:.2f}m,max={z_max:.2f}m"
    return None


def filter_packed_npz(
    src_dir: Path,
    dst_dir: Path,
    exclude_names: set[str],
    *,
    per_pack: int = 5000,
) -> dict[str, Any]:
    """Stream ``part_*.npz`` files from ``src_dir``, drop ``exclude_names``, and repack into ``dst_dir``."""
    part_files = sorted(src_dir.glob("part_*.npz"))
    if not part_files:
        raise FileNotFoundError(f"No part_*.npz files found in {src_dir}")
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    buf_names: list[str] = []
    buf_q: list[np.ndarray] = []
    kept_names: list[str] = []
    removed_found: list[str] = []
    index_parts: dict[str, dict[str, Any]] = {}
    joint_names: np.ndarray | None = None
    fps: float | None = None
    part_idx = 0
    total_frames = 0

    def _flush() -> None:
        nonlocal part_idx, buf_names, buf_q
        if not buf_names:
            return
        lengths = np.array([len(q) for q in buf_q], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        nm = f"part_{part_idx:03d}.npz"
        atomic_savez(
            dst_dir / nm,
            names=np.array(buf_names),
            start=starts,
            length=lengths,
            q=np.concatenate(buf_q, axis=0),
            joint_names=joint_names,
            fps=np.float64(fps if fps is not None else 30.0),
        )
        index_parts[nm] = {
            "moves": len(buf_names),
            "frames": int(lengths.sum()),
            "first": buf_names[0],
            "last": buf_names[-1],
        }
        part_idx += 1
        buf_names = []
        buf_q = []

    for pf in part_files:
        with np.load(pf, allow_pickle=False) as z:
            names = z["names"]
            starts = z["start"]
            lengths = z["length"]
            q_all = z["q"]
            joint_names = z["joint_names"] if joint_names is None else joint_names
            fps = float(z["fps"]) if fps is None else fps
            for i, raw_nm in enumerate(names):
                mv = str(raw_nm)
                if mv in exclude_names:
                    removed_found.append(mv)
                    continue
                s0, length = int(starts[i]), int(lengths[i])
                buf_names.append(mv)
                buf_q.append(q_all[s0 : s0 + length].copy())
                kept_names.append(mv)
                total_frames += length
                if len(buf_names) >= per_pack:
                    _flush()
    _flush()

    assert joint_names is not None
    orig_index_path = src_dir / "index.json"
    meta = json.loads(orig_index_path.read_text(encoding="utf-8")) if orig_index_path.is_file() else {}
    meta.update(
        {
            "fps": fps,
            "joint_names": [str(j) for j in joint_names],
            "parts": index_parts,
        }
    )
    atomic_write_json(dst_dir / "index.json", meta, indent=1)
    return {
        "kept_names": sorted(kept_names),
        "removed_found": sorted(removed_found),
        "frames": total_frames,
        "parts": len(index_parts),
    }


def _scan_packed_names(src_dir: Path) -> tuple[list[str], int]:
    names: list[str] = []
    frames = 0
    for pf in sorted(src_dir.glob("part_*.npz")):
        with np.load(pf, allow_pickle=False) as z:
            names.extend(str(x) for x in z["names"])
            frames += int(np.asarray(z["length"], dtype=np.int64).sum())
    return sorted(names), frames


def _read_root_z(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=False) as z:
        if "root_pos" in z:
            return np.asarray(z["root_pos"][:, 2], dtype=np.float64)
        return np.asarray(z["q"][:, 2], dtype=np.float64)


def _summarize_reasons(excluded_map: dict[str, list[str]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for reasons in excluded_map.values():
        for r in reasons:
            counts[r.split(":", 1)[0]] += 1
    return dict(sorted(counts.items()))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="retargeted G1 dataset root directory")
    ap.add_argument("--bones-csv", type=Path, default=None, help="BONES-SEED seed_metadata_v004.csv path")
    ap.add_argument(
        "--bones-split-json",
        type=Path,
        default=None,
        help="base BONES-SEED flat split JSON (default <CONFIG_DIR>/benchmarks/bones_seed_flat.json)",
    )
    ap.add_argument(
        "--apply-bones-filter",
        action="store_true",
        help="filter and atomically repack <root>/bones_seed_flat/part_*.npz (off by default)",
    )
    ap.add_argument(
        "--apply-omomo-low-pelvis",
        action="store_true",
        help="delete low-pelvis OMOMO clips from <root>/omomo/ (off by default)",
    )
    ap.add_argument(
        "--apply-humoto-filter",
        action="store_true",
        help="delete support/height-violating HUMOTO clips from <root>/humoto/ (off by default)",
    )
    ap.add_argument("--write-manifests", action="store_true", help="write manifests/{included,excluded}_clips.json")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root
    included: dict[str, Any] = {}
    excluded: dict[str, Any] = {}

    for ds in P1_DATASETS:
        ds_dir = root / ds
        if not ds_dir.is_dir():
            continue
        if ds == "bones_seed_flat":
            split_path = (
                args.bones_split_json
                if args.bones_split_json is not None
                else paths.CONFIG_DIR / "benchmarks" / "bones_seed_flat.json"
            )
            base_split = (
                json.loads(split_path.read_text(encoding="utf-8"))
                if split_path.is_file()
                else {"removed_clips": {}}
            )
            base_removed: dict[str, list[str]] = dict(base_split.get("removed_clips", {}))
            extra = (
                classify_bones_seed_extra(args.bones_csv, set(base_removed.keys()))
                if args.bones_csv is not None
                else {}
            )
            if args.apply_bones_filter and extra:
                tmp_dir = root / "_tmp_bones_seed_flat"
                rep = filter_packed_npz(ds_dir, tmp_dir, set(extra.keys()))
                for fn in ("split_bones_seed_flat.json",):
                    if (ds_dir / fn).is_file():
                        shutil.copy2(ds_dir / fn, tmp_dir / fn)
                atomic_write_json(
                    tmp_dir / "_support_filter_applied.json",
                    {"extra_removed_found": len(rep["removed_found"])},
                    indent=1,
                )
                backup = root / "_deferred" / "bones_seed_flat_pre_filter_backup"
                if backup.exists():
                    shutil.rmtree(backup)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(ds_dir), str(backup))
                shutil.move(str(tmp_dir), str(ds_dir))
                kept_names, frames = rep["kept_names"], rep["frames"]
            else:
                kept_names, frames = _scan_packed_names(ds_dir)
            merged_excl = {**base_removed, **extra}
            included[ds] = {"num_clips": len(kept_names), "frames": frames, "clips": kept_names}
            excluded[ds] = {
                "total_excluded": len(merged_excl),
                "excluded_by_reason_summary": _summarize_reasons(merged_excl),
                "clips": dict(sorted(merged_excl.items())),
            }
            print(f"[{ds}] kept={len(kept_names):,} excl={len(merged_excl):,}", flush=True)
            continue

        excl_map: dict[str, list[str]] = {}
        kept_names = []
        frames = 0
        for p in sorted(ds_dir.glob("*.npz")):
            reason: str | None = None
            if ds == "omomo":
                reason = omomo_low_pelvis_reason(_read_root_z(p))
            elif ds == "humoto":
                reason = humoto_exclusion_reason(p.stem, _read_root_z(p))
            if reason is not None:
                excl_map[p.stem] = [reason]
                if (ds == "omomo" and args.apply_omomo_low_pelvis) or (ds == "humoto" and args.apply_humoto_filter):
                    p.unlink()
                    continue
                if ds in ("omomo", "humoto"):
                    continue
            with np.load(p, allow_pickle=False) as z:
                frames += int(z["q"].shape[0])
            kept_names.append(p.stem)
        included[ds] = {"num_clips": len(kept_names), "frames": frames, "clips": kept_names}
        excluded[ds] = {
            "total_excluded": len(excl_map),
            "excluded_by_reason_summary": _summarize_reasons(excl_map),
            "clips": dict(sorted(excl_map.items())),
        }
        print(f"[{ds}] kept={len(kept_names):,} excl={len(excl_map):,}", flush=True)

    if args.write_manifests:
        mdir = root / "manifests"
        mdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        atomic_write_json(mdir / "included_clips.json", {"generated_at": stamp, "datasets": included}, indent=1)
        atomic_write_json(
            mdir / "excluded_clips.json",
            {
                "generated_at": stamp,
                "total_excluded": sum(v["total_excluded"] for v in excluded.values()),
                "datasets": excluded,
            },
            indent=1,
        )
        print(f"Wrote manifests under {mdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
