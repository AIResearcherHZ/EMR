"""BONES-SEED splits for the locomotion benchmark: the flat-floor full set and a stratified benchmark subset."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SUPPORT_RULES = {
    "content_props": re.compile(
        r"\b\d+cm box\b|ladder|stairs|chair|bench|sunbed|safety pad|foam pad|horizontal bar|railing", re.I
    ),
    "content_type_of_movement": re.compile(r"climb|vault|flying down", re.I),
    "content_body_position": re.compile(r"on ladder|on a box|sitting on chair|sitting on box", re.I),
}
CONFIGS = Path("extreme_motion_retargeting/configs/benchmarks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        (
            "--metadata",
            dict(
                type=Path,
                default=Path("data/raw_datasets/locomotion/bones_seed/metadata/seed_metadata_v004.csv"),
                help="default <raw-dir>/metadata/seed_metadata_v004.csv",
            ),
        ),
        (
            "--converted",
            dict(
                type=Path,
                default=Path("data/datasets/locomotion/bones_seed_soma"),
                help="folder with the conversion_summary*.json of bones_seed_to_soma.py",
            ),
        ),
        ("--target-frames", dict(type=int, default=264705)),
        ("--seed", dict(type=int, default=20261113)),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    with open(args.metadata, newline="", encoding="utf-8") as f:
        rows = {r["move_name"]: r for r in csv.DictReader(f)}
    conv: dict[str, dict] = {}
    for p in sorted(args.converted.glob("conversion_summary*.json")):
        conv.update(json.loads(p.read_text(encoding="utf-8"))["moves"])
    missing, failed = sorted(set(rows) - set(conv)), sorted(m for m, r in conv.items() if "error" in r)
    if missing or failed:
        raise SystemExit(f"{len(missing)} moves not converted, {len(failed)} failed: {(missing + failed)[:5]}")
    removed, by_rule = {}, defaultdict(int)
    for name, r in rows.items():
        why = [f"{col.removeprefix('content_')}: {r[col]}" for col, rx in SUPPORT_RULES.items() if rx.search(r[col])]
        if conv[name]["elevated_frames"]:
            why.append(f"elevated: {conv[name]['elevated_frames']} frames")
        if why:
            removed[name] = why
            for w in {w.split(":")[0] for w in why}:
                by_rule[w] += 1
    kept = [m for m in sorted(rows) if m not in removed]
    (CONFIGS / "bones_seed_flat.json").write_text(
        json.dumps(
            {
                "dataset": "bones_seed",
                "role": "full",
                "fps": 30,
                "source": "soma_uniform BVH, metadata v004",
                "num_clips": len(kept),
                "num_frames": sum(conv[m]["frames"] for m in kept),
                "num_removed": len(removed),
                "removed_by_rule": dict(sorted(by_rule.items())),
                "removed_clips": dict(sorted(removed.items())),
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    cats: dict[str, list[str]] = defaultdict(list)
    for m in kept:
        if rows[m]["is_mirror"] != "True":
            cats[rows[m]["category"]].append(m)
    total, rng, bench = sum(conv[m]["frames"] for ms in cats.values() for m in ms), random.Random(args.seed), []
    for cat in sorted(cats):
        ms = sorted(cats[cat])
        rng.shuffle(ms)
        quota, got = args.target_frames * sum(conv[m]["frames"] for m in ms) / total, 0
        for m in ms:
            if got < quota:
                bench.append(m)
                got += conv[m]["frames"]
    bench.sort()
    bf, per_cat = sum(conv[m]["frames"] for m in bench), defaultdict(lambda: [0, 0])
    for m in bench:
        per_cat[rows[m]["category"]][0] += 1
        per_cat[rows[m]["category"]][1] += conv[m]["frames"]
    path = CONFIGS / f"bones_seed_bench{len(bench)}.json"
    path.write_text(
        json.dumps(
            {
                "dataset": "bones_seed",
                "role": "test",
                "fps": 30,
                "source": "soma_uniform BVH, metadata v004",
                "num_clips": len(bench),
                "num_frames": bf,
                "categories": {c: {"clips": n, "frames": f} for c, (n, f) in sorted(per_cat.items())},
                "clips": bench,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"bench: {len(bench)} moves, {bf} frames -> {path}")


if __name__ == "__main__":
    main()
