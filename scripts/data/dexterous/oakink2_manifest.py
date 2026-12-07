"""Select an OakInk2 benchmark subset of single-object primitives and write its manifest.

Candidates are the primitives of ``program/program_info`` with one object whose mesh exists
(``object_repair``, else ``object_raw``), lasting ``--min-s`` to ``--max-s`` seconds:
``rh_main`` primitives give a right-hand clip, ``lh_main`` a left-hand clip and ``bh_main`` (both
hands on the same object) a two-hand clip whose window covers both hands' ranges. Per group the
clips are drawn round-robin over the primitive names, in sha1 order of ``sequence:start``, with at
most one clip per sequence overall and distinct objects within a group; each pick is checked to
have hand and object annotation on every frame of its padded window. The manifest interleaves the
groups (right, left, two-hand, ...), so its first clips are a small mixed set.

Run in the EMR environment (it reads the annotation pickles)::

    uv run --no-sync python scripts/data/dexterous/oakink2_manifest.py \\
        --out extreme_motion_retargeting/configs/datasets/oakink2_sub48.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from extreme_motion_retargeting.datasets.oakink2 import (
    OAKINK2_SOURCE_FPS,
    load_annotation,
    object_mesh_path,
    read_primitives,
    resolve_oakink2_root,
)
from extreme_motion_retargeting.paths import resolve_repo_path, show_path

GROUPS = (("rh_main", ("right",)), ("lh_main", ("left",)), ("bh_main", ("right", "left")))


def candidates(root: Path, min_s: float, max_s: float, max_anno_mb: float) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    sides = dict(GROUPS)
    for f in sorted((root / "program" / "program_info").glob("*.json")):
        seq = f.stem
        anno = root / "anno_preview" / f"{seq}.pkl"
        if not anno.is_file() or anno.stat().st_size > max_anno_mb * 1e6:
            continue
        for p in read_primitives(seq, root):
            mode = p["interaction_mode"]
            if mode not in sides:
                continue
            lh, rh = p["obj_list_lh"] or [], p["obj_list_rh"] or []
            objs = {"rh_main": rh, "lh_main": lh, "bh_main": rh if rh == lh else []}[mode]
            ranges = {"rh_main": [p["rh_range"]], "lh_main": [p["lh_range"]],
                      "bh_main": [p["lh_range"], p["rh_range"]]}[mode]
            if len(objs) != 1 or any(r is None for r in ranges):
                continue
            start, stop = min(r[0] for r in ranges), max(r[1] for r in ranges)
            sec = (stop - start) / OAKINK2_SOURCE_FPS
            if not min_s <= sec <= max_s:
                continue
            try:
                object_mesh_path(objs[0], root)
            except FileNotFoundError:
                continue
            out[mode].append({"sequence": seq, "start": start, "stop": stop, "seconds": round(sec, 3),
                              "primitive": p["primitive"], "mode": mode, "object": objs[0], "sides": list(sides[mode]),
                              "order": hashlib.sha1(f"{seq}:{start}".encode()).hexdigest()})
    return out


def annotated(root: Path, c: dict, pad_s: float) -> bool:
    anno = load_annotation(str(root / "anno_preview" / f"{c['sequence']}.pkl"))
    mocap = anno["mocap_frame_id_list"]
    pad = int(round(pad_s * OAKINK2_SOURCE_FPS))
    lo, hi = max(int(mocap[0]), c["start"] - pad), min(int(mocap[-1]) + 1, c["stop"] + pad)
    tr = anno["obj_transf"].get(c["object"]) or {}
    return all(f in anno["raw_mano"] and f in tr for f in range(lo, hi))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None, help="OakInk2 data directory (default $EMR_OAKINK2_DIR)")
    p.add_argument("--out", required=True, help="manifest JSON to write (repository-relative)")
    p.add_argument("--counts", nargs=3, type=int, default=[16, 16, 8], metavar=("RH", "LH", "BH"),
                   help="right-hand, left-hand and two-hand primitives")
    p.add_argument("--min-s", type=float, default=2.0)
    p.add_argument("--max-s", type=float, default=12.0)
    p.add_argument("--max-anno-mb", type=float, default=100.0, help="skip sequences with larger annotation pickles")
    p.add_argument("--pad-s", type=float, default=0.5)
    args = p.parse_args()
    root = resolve_oakink2_root(args.root)
    obj_desc = {}
    for d in ("object_raw", "object_repair"):
        f = root / d / "obj_desc.json"
        if f.is_file():
            obj_desc.update(json.loads(f.read_text()))
    cand = candidates(root, args.min_s, args.max_s, args.max_anno_mb)
    used_seq: set[str] = set()
    picked: dict[str, list[dict]] = {}
    for (mode, _), n in zip(GROUPS, args.counts, strict=False):
        by_prim: dict[str, list[dict]] = defaultdict(list)
        for c in sorted(cand[mode], key=lambda c: c["order"]):
            by_prim[c["primitive"]].append(c)
        prims = sorted(by_prim)
        used_obj: set[str] = set()
        got: list[dict] = []
        while len(got) < n and any(by_prim.values()):
            for prim in prims:
                if len(got) >= n:
                    break
                while by_prim[prim]:
                    c = by_prim[prim].pop(0)
                    if c["sequence"] in used_seq or c["object"] in used_obj or not annotated(root, c, args.pad_s):
                        continue
                    used_seq.add(c["sequence"])
                    used_obj.add(c["object"])
                    got.append(c)
                    break
        picked[mode] = got
        print(f"{mode}: {len(got)} of {n} ({len(cand[mode])} candidates)", flush=True)
    clips = []
    for k in range(max(len(v) for v in picked.values())):
        for mode, _ in GROUPS:
            if k < len(picked[mode]):
                c = dict(picked[mode][k])
                c.pop("order")
                scene = c["sequence"].split("++")[0].replace("scene_", "s").replace("__", "_")
                h = c["sequence"].split("__")[-2][:8]
                c = {"id": f"{scene}_{h}_{c['start']}_{c['primitive']}", **c,
                     "object_name": obj_desc.get(c["object"], {}).get("obj_name")}
                clips.append(c)
    hand_clips = sum(len(c["sides"]) for c in clips)
    manifest = {
        "dataset": "oakink2",
        "root_env": "EMR_OAKINK2_DIR",
        "selection": (f"single-object primitives of {args.min_s:g}-{args.max_s:g} s with a mesh (object_repair, else "
                      f"object_raw), annotation pickle <= {args.max_anno_mb:g} MB, every frame of the window +- "
                      f"{args.pad_s:g} s annotated; {args.counts[0]} rh_main (right hand), {args.counts[1]} lh_main "
                      f"(left hand), {args.counts[2]} bh_main (both hands, same object); per group round-robin over "
                      "primitive names in sha1(sequence:start) order, one clip per sequence, distinct objects per "
                      "group; groups interleaved"),
        "source_fps": OAKINK2_SOURCE_FPS,
        "num_clips": len(clips),
        "num_hand_clips": hand_clips,
        "clips": clips,
    }
    out = resolve_repo_path(args.out)
    out.write_text(json.dumps(manifest, indent=1) + "\n")
    sec = sum(c["seconds"] + 2 * args.pad_s for c in clips for _ in c["sides"])
    print(f"wrote {show_path(out)}: {len(clips)} clips, {hand_clips} hand clips, {sec:.0f} s of hand motion")


if __name__ == "__main__":
    main()
