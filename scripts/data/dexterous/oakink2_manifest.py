"""Select an OakInk2 benchmark subset of single-object primitives and write its manifest."""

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
    out, sides = defaultdict(list), dict(GROUPS)
    for f in sorted((root / "program" / "program_info").glob("*.json")):
        seq, anno = f.stem, root / "anno_preview" / f"{f.stem}.pkl"
        if not anno.is_file() or anno.stat().st_size > max_anno_mb * 1e6:
            continue
        for p in read_primitives(seq, root):
            if (mode := p["interaction_mode"]) not in sides:
                continue
            lh, rh = p["obj_list_lh"] or [], p["obj_list_rh"] or []
            objs, ranges = (
                {"rh_main": rh, "lh_main": lh, "bh_main": rh if rh == lh else []}[mode],
                {"rh_main": [p["rh_range"]], "lh_main": [p["lh_range"]], "bh_main": [p["lh_range"], p["rh_range"]]}[
                    mode
                ],
            )
            if len(objs) != 1 or any(r is None for r in ranges):
                continue
            start, stop = min(r[0] for r in ranges), max(r[1] for r in ranges)
            if min_s <= (sec := (stop - start) / OAKINK2_SOURCE_FPS) <= max_s:
                try:
                    object_mesh_path(objs[0], root)
                except FileNotFoundError:
                    continue
                out[mode].append(
                    {
                        "sequence": seq,
                        "start": start,
                        "stop": stop,
                        "seconds": round(sec, 3),
                        "primitive": p["primitive"],
                        "mode": mode,
                        "object": objs[0],
                        "sides": list(sides[mode]),
                        "order": hashlib.sha1(f"{seq}:{start}".encode()).hexdigest(),
                    }
                )
    return out


def annotated(root: Path, c: dict, pad_s: float) -> bool:
    anno = load_annotation(str(root / "anno_preview" / f"{c['sequence']}.pkl"))
    mocap, pad, tr = (
        anno["mocap_frame_id_list"],
        int(round(pad_s * OAKINK2_SOURCE_FPS)),
        (anno["obj_transf"].get(c["object"]) or {}),
    )
    return all(
        f in anno["raw_mano"] and f in tr
        for f in range(max(int(mocap[0]), c["start"] - pad), min(int(mocap[-1]) + 1, c["stop"] + pad))
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--root", dict(default=None, help="OakInk2 data directory (default $EMR_OAKINK2_DIR)")),
        ("--out", dict(required=True, help="manifest JSON to write (repository-relative)")),
        (
            "--counts",
            dict(
                nargs=3,
                type=int,
                default=[16, 16, 8],
                metavar=("RH", "LH", "BH"),
                help="right-hand, left-hand and two-hand primitives",
            ),
        ),
        ("--min-s", dict(type=float, default=2.0)),
        ("--max-s", dict(type=float, default=12.0)),
        ("--max-anno-mb", dict(type=float, default=100.0, help="skip sequences with larger annotation pickles")),
        ("--pad-s", dict(type=float, default=0.5)),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args()
    root, obj_desc = resolve_oakink2_root(args.root), {}
    for d in ("object_raw", "object_repair"):
        if (f := root / d / "obj_desc.json").is_file():
            obj_desc.update(json.loads(f.read_text(encoding="utf-8")))
    cand, used_seq, picked = candidates(root, args.min_s, args.max_s, args.max_anno_mb), set(), {}
    for (mode, _), n in zip(GROUPS, args.counts, strict=False):
        by_prim = defaultdict(list)
        for c in sorted(cand[mode], key=lambda c: c["order"]):
            by_prim[c["primitive"]].append(c)
        used_obj, got = set(), []
        while len(got) < n and any(by_prim.values()):
            for prim in sorted(by_prim):
                if len(got) >= n:
                    break
                while by_prim[prim]:
                    c = by_prim[prim].pop(0)
                    if c["sequence"] not in used_seq and c["object"] not in used_obj and annotated(root, c, args.pad_s):
                        used_seq.add(c["sequence"])
                        used_obj.add(c["object"])
                        got.append(c)
                        break
        picked[mode] = got
    clips = []
    for k in range(max((len(v) for v in picked.values()), default=0)):
        for mode, _ in GROUPS:
            if k < len(picked[mode]):
                c = {kk: vv for kk, vv in picked[mode][k].items() if kk != "order"}
                scene, h = (
                    c["sequence"].split("++")[0].replace("scene_", "s").replace("__", "_"),
                    c["sequence"].split("__")[-2][:8],
                )
                clips.append(
                    {
                        "id": f"{scene}_{h}_{c['start']}_{c['primitive']}",
                        **c,
                        "object_name": obj_desc.get(c["object"], {}).get("obj_name"),
                    }
                )
    hand_clips, out = sum(len(c["sides"]) for c in clips), resolve_repo_path(args.out)
    out.write_text(
        json.dumps(
            {
                "dataset": "oakink2",
                "root_env": "EMR_OAKINK2_DIR",
                "source_fps": OAKINK2_SOURCE_FPS,
                "num_clips": len(clips),
                "num_hand_clips": hand_clips,
                "clips": clips,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {show_path(out)}: {len(clips)} clips, {hand_clips} hand clips")


if __name__ == "__main__":
    main()
