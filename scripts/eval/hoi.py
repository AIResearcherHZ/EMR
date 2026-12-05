"""Score stored HOI results with the one HOI evaluator and write the comparison table.

``--run NAME=DIR`` (repeatable; DIR relative to the outputs root, e.g. ``hoi/hand_first``) names the
result folders of ``scripts/retarget/hoi.py``. For every clip of ``--clips`` that a run holds, the
input clip is reloaded from its dataset (same crop; ``max_frames`` as stored) and scored by
:func:`extreme_motion_retargeting.eval.hoi.evaluate_result`; the per-clip metrics go to
``DIR/eval/<clip>.json`` (cached: ``--overwrite`` re-scores). The table (one column per run, the
metric groups of ``--metrics`` (default ``configs/benchmarks/hoi_metrics.json``) and the per-gate
pass rates) goes to ``<outputs>/<out>.md`` with the pooled numbers in ``<out>.json``; ``--groups``
adds one table per group of the clip list (``hoi_grab22``: development, fresh, bimanual), ``--by-tag``
one per clip tag (rigid / articulated, tiers).

``--cores 0-3`` scores clips in parallel, one single-threaded worker per core (pinned to it on Linux).

Object size is real (1.0): a result with ``object_scale`` != 1 is warned about and its human-scene
rows (Contact@, F1, Eq. 18, wrist / palm offsets) are left empty;
``--allow-scaled-object`` keeps them (biased values).

Example::

    uv run python scripts/eval/hoi.py --run emr=hoi/hand_first --clips hoi_small17 --out hoi/tables/small17
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from extreme_motion_retargeting._platform import pin_process_to_cores


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--clips", nargs="+", default=["hoi_small17"])
    ap.add_argument("--out", default=None, help="table path without suffix, relative to the outputs root")
    ap.add_argument("--groups", action="store_true", help="also one table per group of the clip list")
    ap.add_argument("--by-tag", action="store_true", help="also one table per clip tag (rigid, articulated, tiers)")
    ap.add_argument("--metrics", default=None, help="metric config (default configs/benchmarks/hoi_metrics.json)")
    ap.add_argument("--no-f1", action="store_true", help="skip the contact F1 (the slowest metric)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--floating-ref", default=None, help="run folder whose results keep the floating-hand solves "
                    "(extra_floating_q_<side>; e.g. hoi/small/decoupled): the reference of the palm-pose rows")
    ap.add_argument("--allow-scaled-object", action="store_true",
                    help="keep the human-scene rows (Contact@, F1, Eq. 18, wrist / palm offsets) of a result whose "
                    "object_scale != 1 (biased; by default they are NaN and the eval json records object_scale_not_1)")
    ap.add_argument("--cores", default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def runs_of(args: argparse.Namespace) -> dict[str, Path]:
    from extreme_motion_retargeting import paths

    out = {}
    for r in args.run:
        name, _, d = r.partition("=")
        p = Path(d or name)
        out[name] = p if p.is_absolute() else paths.OUTPUTS_DIR / p
    return out


def score(args: argparse.Namespace, entries: list) -> None:
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.datasets.hoi_clips import load_hoi_clip
    from extreme_motion_retargeting.eval.hoi import build_context, evaluate_result, load_metrics_config, to_jsonable
    from extreme_motion_retargeting.tasks.hoi import HOIResult

    cfg = load_metrics_config(args.metrics)
    runs = runs_of(args)
    ctx = {}
    clips = {}
    for e in entries:
        for label, d in runs.items():
            js = d / f"{e.name}.json"
            ev = d / "eval" / f"{e.name}.json"
            if not js.is_file() or (ev.is_file() and not args.overwrite):
                continue
            res = HOIResult.load(js)
            mf = res.meta.get("max_frames")
            if (e.id, mf) not in clips:
                clips = {(e.id, mf): load_hoi_clip(e, max_frames=mf)}  # one clip in memory at a time
            if res.robot not in ctx:
                ctx[res.robot] = build_context(res.robot)
            t0 = time.perf_counter()
            fq = None
            if args.floating_ref:
                ref = paths.OUTPUTS_DIR / args.floating_ref / f"{e.name}.json"
                if ref.is_file():
                    rr = HOIResult.load(ref)
                    fq = {s: rr.extra[f"floating_q_{s}"] for s in ("right", "left") if f"floating_q_{s}" in rr.extra}
            row = evaluate_result(res, clips[(e.id, mf)], ctx[res.robot], f1=not args.no_f1, config=cfg, floating_ref=fq,
                                  allow_scaled_object=args.allow_scaled_object)
            row["eval_s"] = time.perf_counter() - t0
            ev.parent.mkdir(parents=True, exist_ok=True)
            ev.write_text(json.dumps(to_jsonable(row), indent=1) + "\n", encoding="utf-8")
            failed = [g for g, ok in row["gates"].items() if ok is False]
            print(f"{label} {e.name}: pass {row['pass']:.0f} round two {row['pass_r2']:.0f} (failed: {', '.join(failed) or '-'}) within10 "
                  f"{row.get('hands_within10')} contact5 {row.get('hands_contact5')} ({row['eval_s']:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retarget"))
    from hoi import expand_clips, parse_cores, strip_args  # scripts/retarget/hoi.py

    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.datasets.hoi_clips import is_clip_list, read_groups
    from extreme_motion_retargeting.eval.hoi import load_metrics_config, markdown_table, summarize, to_jsonable

    paths.use_relative_warning_paths()
    entries = expand_clips(args.clips)
    cores = parse_cores(args.cores)
    if args.worker or len(cores) <= 1:
        if len(cores) == 1:
            pin_process_to_cores(cores)
        import torch

        torch.set_num_threads(1)
        score(args, entries)
        if args.worker:
            return 0
    else:
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        procs = [subprocess.Popen([sys.executable, __file__, "--worker", *strip_args(argv if argv is not None else sys.argv[1:]),
                                   "--cores", str(c), "--clips", *[e.id for e in entries[k::len(cores)]]], env=env)
                 for k, c in enumerate(cores) if entries[k::len(cores)]]
        if any(p.wait() for p in procs):
            print("workers failed", file=sys.stderr)
            return 1
    cfg = load_metrics_config(args.metrics)
    runs = runs_of(args)
    rows = {label: [] for label in runs}
    for e in entries:
        for label, d in runs.items():
            ev = d / "eval" / f"{e.name}.json"
            if ev.is_file():
                rows[label].append(json.loads(ev.read_text(encoding="utf-8")))
    groups = {"all": [e.name for e in entries]}
    if args.groups:
        for it in args.clips:
            if is_clip_list(it):
                groups.update(read_groups(it))
    if args.by_tag:
        for e in entries:
            for t in e.tags:
                groups.setdefault(f"tag:{t}", []).append(e.name)
    text, pooled = [], {}
    for g, names in groups.items():
        summ = {label: summarize([r for r in rs if r["clip"] in names], cfg) for label, rs in rows.items()
                if any(r["clip"] in names for r in rs)}
        pooled[g] = summ
        text.append(markdown_table(summ, f"{g} ({len(names)} clips)", cfg))
        missing = {label: sorted(set(names) - {r["clip"] for r in rows[label]}) for label in rows}
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            text.append(f"Missing results: {json.dumps(missing)}\n")
    from extreme_motion_retargeting.eval.hoi import per_clip_table

    text.append(per_clip_table(rows, groups["all"], cfg))
    report = "\n".join(text)
    print(report)
    if args.out:
        out = paths.OUTPUTS_DIR / args.out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(report, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(to_jsonable(
            {"runs": {k: paths.show_path(v) for k, v in runs.items()}, "clips": args.clips, "summary": pooled}),
            indent=1) + "\n", encoding="utf-8")
        print(f"wrote {paths.show_path(out.with_suffix('.md'))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
