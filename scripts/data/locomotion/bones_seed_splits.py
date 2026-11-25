"""BONES-SEED splits for the locomotion benchmark: the flat-floor full set and a stratified benchmark subset.

A flat-floor retargeter cannot follow a performer who stands, sits or lands on something above the
floor, so those moves are removed (as LAFAN1's step clips). A move is removed when either holds:

* its metadata names such support (``SUPPORT_RULES``: boxes, ladders, stairs, chairs, benches, sun beds,
  safety or foam pads, horizontal bars, railings in the props; climbing, vaulting or "flying down" in the
  type of movement; standing on a ladder or box, or sitting on a chair or box, in the body position);
* the converted SOMA motion has every joint more than 10 cm above the floor while a foot is still, for at
  least 10 frames (``elevated_frames`` of ``bones_seed_to_soma.py``).

Moves on the floor itself (sitting or lying on the floor, crawling, kneeling) and moves next to furniture
(standing at a table, leaning on a wall, carrying crates or objects onto shelves) stay.

Outputs (``extreme_motion_retargeting/configs/benchmarks/``):

* ``bones_seed_flat.json``: role "full"; the clips are every move of the metadata except ``removed_clips``
  (move name -> reasons), with the clip and frame counts at 30 fps to check against.
* ``bones_seed_bench<N>.json``: role "test", ``N`` moves from the flat set without the mirrored
  copies, stratified by the metadata ``category`` in proportion to its frames, about ``--target-frames``
  frames at 30 fps in total (default: LAFAN1 Unitree-40's 264,705), seed ``--seed``.

Run from the repository root after the conversion::

    .venv/bin/python scripts/data/locomotion/bones_seed_splits.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SUPPORT_RULES = {
    "content_props": re.compile(r"\b\d+cm box\b|ladder|stairs|chair|bench|sunbed|safety pad|foam pad|horizontal bar|"
                                r"railing", re.I),
    "content_type_of_movement": re.compile(r"climb|vault|flying down", re.I),
    "content_body_position": re.compile(r"on ladder|on a box|sitting on chair|sitting on box", re.I),
}
CONFIGS = Path("extreme_motion_retargeting/configs/benchmarks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--metadata", type=Path,
                    default=Path("data/raw_datasets/locomotion/bones_seed/metadata/seed_metadata_v004.csv"))
    ap.add_argument("--converted", type=Path, default=Path("data/datasets/locomotion/bones_seed_soma"),
                    help="folder with the conversion_summary*.json of bones_seed_to_soma.py")
    ap.add_argument("--target-frames", type=int, default=264705)
    ap.add_argument("--seed", type=int, default=20261113)
    args = ap.parse_args()
    with open(args.metadata, newline="") as f:
        rows = {r["move_name"]: r for r in csv.DictReader(f)}
    conv: dict[str, dict] = {}
    for p in sorted(args.converted.glob("conversion_summary*.json")):
        conv.update(json.loads(p.read_text())["moves"])
    missing = sorted(set(rows) - set(conv))
    failed = sorted(m for m, r in conv.items() if "error" in r)
    if missing or failed:
        raise SystemExit(f"{len(missing)} moves not converted, {len(failed)} failed: {(missing + failed)[:5]}")

    removed: dict[str, list[str]] = {}
    for name, r in rows.items():
        why = [f"{col.removeprefix('content_')}: {r[col]}" for col, rx in SUPPORT_RULES.items() if rx.search(r[col])]
        if conv[name]["elevated_frames"]:
            why.append(f"elevated: {conv[name]['elevated_frames']} frames")
        if why:
            removed[name] = why
    kept = [m for m in sorted(rows) if m not in removed]
    frames = sum(conv[m]["frames"] for m in kept)
    by_rule = defaultdict(int)
    for why in removed.values():
        for w in {w.split(":")[0] for w in why}:
            by_rule[w] += 1
    flat = {"dataset": "bones_seed", "role": "full", "fps": 30, "source": "soma_uniform BVH, metadata v004",
            "description": "BONES-SEED moves a flat-floor retargeter can follow: every move of the metadata except "
                           "removed_clips, where the performer stands, sits or lands on something above the floor "
                           "(scripts/data/locomotion/bones_seed_splits.py states the rules). Mirrored copies (_M) "
                           "are kept.",
            "num_clips": len(kept), "num_frames": frames, "num_removed": len(removed),
            "removed_by_rule": dict(sorted(by_rule.items())),
            "removed_clips": dict(sorted(removed.items()))}
    (CONFIGS / "bones_seed_flat.json").write_text(json.dumps(flat, indent=1) + "\n")
    print(f"flat: {len(kept)} moves, {frames} frames ({frames / 30 / 3600:.1f} h); removed {len(removed)}: "
          f"{dict(by_rule)}")

    cats: dict[str, list[str]] = defaultdict(list)
    for m in kept:
        if rows[m]["is_mirror"] != "True":
            cats[rows[m]["category"]].append(m)
    total = sum(conv[m]["frames"] for ms in cats.values() for m in ms)
    rng = random.Random(args.seed)
    bench: list[str] = []
    for cat in sorted(cats):
        ms = sorted(cats[cat])
        rng.shuffle(ms)
        quota = args.target_frames * sum(conv[m]["frames"] for m in ms) / total
        got = 0
        for m in ms:
            if got >= quota:
                break
            bench.append(m)
            got += conv[m]["frames"]
    bench.sort()
    bf = sum(conv[m]["frames"] for m in bench)
    per_cat = defaultdict(lambda: [0, 0])
    for m in bench:
        per_cat[rows[m]["category"]][0] += 1
        per_cat[rows[m]["category"]][1] += conv[m]["frames"]
    out = {"dataset": "bones_seed", "role": "test", "fps": 30, "source": "soma_uniform BVH, metadata v004",
           "description": f"{len(bench)} BONES-SEED moves for comparing EMR with the baselines: from bones_seed_flat "
                          f"without the mirrored copies, stratified by metadata category in proportion to its "
                          f"frames, about {args.target_frames} frames at 30 fps (the size of LAFAN1 Unitree-40), "
                          f"seed {args.seed}.",
           "num_clips": len(bench), "num_frames": bf,
           "categories": {c: {"clips": n, "frames": f} for c, (n, f) in sorted(per_cat.items())}, "clips": bench}
    path = CONFIGS / f"bones_seed_bench{len(bench)}.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"bench: {len(bench)} moves, {bf} frames ({bf / 30 / 3600:.2f} h) -> {path}")


if __name__ == "__main__":
    main()
