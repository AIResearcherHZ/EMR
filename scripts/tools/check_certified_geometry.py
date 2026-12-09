"""Time and check GRAB contact extraction and Eq. 18 scoring, exact vs certified geometry."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_SOLIDS: dict = {}


def _rel(p: str | Path) -> Path:
    from extreme_motion_retargeting.paths import resolve_repo_path

    return resolve_repo_path(p)


def _solid_for(ep, args):
    if args.pen_fill != "cavity":
        return None
    from extreme_motion_retargeting.eval.grab_bench import scoring_solid

    key = id(ep.object_mesh)
    if key not in _SOLIDS:
        solid = scoring_solid(ep.object_mesh, None, label=str(ep.meta.get("object")))
        _SOLIDS[key] = solid if solid is not None and solid.cavity_ratio >= 1.0 else None
    return _SOLIDS[key]


def run(args) -> None:
    import numpy as np
    import torch
    from extreme_motion_retargeting.contact import ContactAnchors, anchors_from_source
    from extreme_motion_retargeting.datasets.grab import load_grab_sequence, read_manifest, resolve_grab_root
    from extreme_motion_retargeting.eval.bench import BenchClip, evaluate_clip
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST, clip_label, grab_contact_source
    from extreme_motion_retargeting.robots import RobotHand

    os.environ["EMR_CERTIFIED_GEOMETRY"] = "1" if args.mode == "certified" else "0"
    torch.set_num_threads(1)
    root, seqs, out = (
        resolve_grab_root(None),
        args.clips or read_manifest(DEFAULT_MANIFEST)[: args.num_clips],
        _rel(args.out),
    )
    out.mkdir(parents=True, exist_ok=True)
    robot, run_dir, tj = (
        RobotHand.from_config("sharpa_wave", dtype=torch.float32),
        (_rel(args.run_dir) if args.run_dir else None),
        out / "timings.json",
    )
    timings = json.loads(tj.read_text(encoding="utf-8")) if tj.is_file() else {}
    for i, seq in enumerate(seqs):
        label = clip_label(seq)
        if label in timings and (out / f"{label}.npz").is_file():
            continue
        t0 = time.perf_counter()
        ep = load_grab_sequence(seq, root, fps=30, crop="contact", contact_pad_s=0.5, hand_template=args.hand_template)
        t1 = time.perf_counter()
        anc = anchors_from_source(ep.hand, grab_contact_source(ep))
        t2 = time.perf_counter()
        anchors = ContactAnchors(anc.region_names, anc.c, anc.d, anc.F, anc.active, anc.fps, dict(anc.meta))
        arrays, rec = (
            dict(anchors.to_npz_dict("anchors_")),
            {"frames": int(ep.num_frames), "load_s": t1 - t0, "extract_s": t2 - t1, "score_s": {}},
        )
        if run_dir is not None and (run_dir / f"{label}.npz").is_file():
            with np.load(run_dir / f"{label}.npz") as z:
                stored, qs = (
                    ContactAnchors.from_npz_dict(z, "anchors_"),
                    {m: z[f"q_{m}"] for m in args.methods if f"q_{m}" in z.files},
                )
            for m, q in qs.items():
                bench = BenchClip("grab", 0, "grab", ep, stored, label=label, penetration_solid=_solid_for(ep, args))
                ts = time.perf_counter()
                arrays.update(evaluate_clip(robot, q, bench).to_npz_dict(f"metrics_{m}_"))
                rec["score_s"][m] = time.perf_counter() - ts
        np.savez_compressed(out / f"{label}.npz", **arrays)
        timings[label] = rec
        tj.write_text(json.dumps(timings, indent=1), encoding="utf-8")
        print(
            f"[{i + 1}/{len(seqs)}] {label}: {rec['frames']} f, extract {rec['extract_s']:.1f}s, score "
            + ", ".join(f"{m} {s:.1f}s" for m, s in rec["score_s"].items()),
            flush=True,
        )


def compare(args) -> None:
    import numpy as np

    a, b = _rel(args.compare[0]), _rel(args.compare[1])
    ta, tb = (json.loads((d / "timings.json").read_text(encoding="utf-8")) for d in (a, b))
    labels, bad = sorted(set(ta) & set(tb)), []
    for lab in labels:
        with np.load(a / f"{lab}.npz") as za, np.load(b / f"{lab}.npz") as zb:
            keys = sorted((set(za.files) | set(zb.files)) - {"anchors_meta"})
            if diff := [
                k
                for k in keys
                if k not in za.files
                or k not in zb.files
                or not np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f")
            ]:
                bad.append((lab, diff[:4]))
    ea, eb = sum(ta[x]["extract_s"] for x in labels), sum(tb[x]["extract_s"] for x in labels)
    print(
        f"{len(labels)} clips | extract {ea:.1f}s vs {eb:.1f}s ({ea / max(eb, 1e-9):.1f}x) | identical "
        f"{len(labels) - len(bad)}/{len(labels)}",
        bad[:5],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--mode", dict(choices=("exact", "certified"))),
        ("--out", {}),
        ("--clips", dict(nargs="+", help="clip lists (hoi_smoke6, hoi_small17, ...) and / or clip ids")),
        ("--num-clips", dict(type=int, default=100)),
        ("--hand-template", dict(default="subject")),
        ("--run-dir", {}),
        (
            "--methods",
            dict(
                nargs="+",
                default=["contact_frax", "contact_surface"],
                help="stored methods to score (missing ones are skipped)",
            ),
        ),
        ("--pen-fill", dict(choices=("cavity", "none"), default="cavity")),
        ("--compare", dict(nargs=2, metavar=("A", "B"))),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args()
    if args.compare:
        return compare(args)
    if not (args.mode and args.out):
        p.error("--mode and --out are required unless --compare is given")
    run(args)


if __name__ == "__main__":
    sys.exit(main())
