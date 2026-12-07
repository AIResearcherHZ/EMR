"""Time and check the GRAB contact extraction and Eq. 18 scoring, exact vs certified geometry.

For each clip of the 100-clip manifest (or ``--clips``): load the GRAB episode, extract the
contact anchors from scratch (no anchor cache), then score stored trajectories (``--run-dir``,
``q_<method>`` of a scripts/retarget/dexterous.py per-clip npz) with the App. G metrics. ``--mode exact``
runs the plain exact geometry (``EMR_CERTIFIED_GEOMETRY=0``), ``--mode certified`` the certified
shortcuts (``extreme_motion_retargeting.geometry.certified``). Writes one npz per clip (anchors,
metrics, timings) and ``timings.json`` to ``--out`` (relative to the repository). ``--compare A B``
then checks two such outputs, the anchor cache and the run dir against each other bit for bit and
prints a timing table. GRAB / MANO roots: ``EMR_GRAB_DIR`` / ``EMR_MANO_DIR`` (default under the
data root).

Examples::

    uv run python scripts/tools/check_certified_geometry.py --mode exact --out outputs/geom_exact \
        --run-dir outputs/grab_to_robot_hand/grab_runs_s0
    uv run python scripts/tools/check_certified_geometry.py --mode certified --out outputs/geom_cert \
        --run-dir outputs/grab_to_robot_hand/grab_runs_s0
    uv run python scripts/tools/check_certified_geometry.py --compare outputs/geom_exact outputs/geom_cert \
        --run-dir outputs/grab_to_robot_hand/grab_runs_s0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from extreme_motion_retargeting.paths import resolve_repo_path


def rel(p: str | Path) -> Path:
    return resolve_repo_path(p)


def run(args) -> None:
    os.environ["EMR_CERTIFIED_GEOMETRY"] = "1" if args.mode == "certified" else "0"
    torch.set_num_threads(1)
    from extreme_motion_retargeting.contact import ContactAnchors, anchors_from_source
    from extreme_motion_retargeting.datasets.grab import load_grab_sequence, read_manifest, resolve_grab_root
    from extreme_motion_retargeting.eval.bench import BenchClip, evaluate_clip
    from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST, clip_label, grab_contact_source
    from extreme_motion_retargeting.robots import RobotHand

    root = resolve_grab_root(None)
    seqs = args.clips or read_manifest(DEFAULT_MANIFEST)[: args.num_clips]
    out = rel(args.out)
    out.mkdir(parents=True, exist_ok=True)
    robot = RobotHand.from_config("sharpa_wave", dtype=torch.float32)
    run_dir = rel(args.run_dir) if args.run_dir else None
    timings = {}
    tj = out / "timings.json"
    if tj.is_file():
        timings = json.loads(tj.read_text(encoding="utf-8"))
    for i, seq in enumerate(seqs):
        label = clip_label(seq)
        if label in timings and (out / f"{label}.npz").is_file():
            continue
        t0 = time.perf_counter()
        ep = load_grab_sequence(seq, root, fps=30, crop="contact", contact_pad_s=0.5, hand_template=args.hand_template)
        t1 = time.perf_counter()
        anchors = anchors_from_source(ep.hand, grab_contact_source(ep))
        t2 = time.perf_counter()
        anchors = ContactAnchors(region_names=anchors.region_names, c=anchors.c, d=anchors.d, F=anchors.F,
                                 active=anchors.active, fps=anchors.fps, meta=dict(anchors.meta))
        arrays = dict(anchors.to_npz_dict("anchors_"))
        rec = {"frames": int(ep.num_frames), "load_s": t1 - t0, "extract_s": t2 - t1, "score_s": {}}
        if run_dir is not None and (run_dir / f"{label}.npz").is_file():
            # Score against the stored run's anchors (the ones its metrics were computed with).
            with np.load(run_dir / f"{label}.npz") as z:
                stored = ContactAnchors.from_npz_dict(z, "anchors_")
                qs = {m: z[f"q_{m}"] for m in args.methods if f"q_{m}" in z.files}
            for m, q in qs.items():
                bench = BenchClip("grab", 0, "grab", ep, stored, label=label,
                                  penetration_solid=_solid_for(ep, args))
                ts = time.perf_counter()
                metrics = evaluate_clip(robot, q, bench)
                rec["score_s"][m] = time.perf_counter() - ts
                arrays.update(metrics.to_npz_dict(f"metrics_{m}_"))
        np.savez_compressed(out / f"{label}.npz", **arrays)
        timings[label] = rec
        tj.write_text(json.dumps(timings, indent=1), encoding="utf-8")
        print(f"[{i + 1}/{len(seqs)}] {label}: {rec['frames']} f, extract {rec['extract_s']:.1f}s, score "
              + ", ".join(f"{m} {s:.1f}s" for m, s in rec["score_s"].items()), flush=True)


_SOLIDS: dict = {}


def _solid_for(ep, args):
    """The cavity-filled solid make_grab_clip attaches (None for objects without an open cavity)."""
    if args.pen_fill != "cavity":
        return None
    from extreme_motion_retargeting.eval.grab_bench import scoring_solid

    key = id(ep.object_mesh)
    if key not in _SOLIDS:
        solid = scoring_solid(ep.object_mesh, None, label=str(ep.meta.get("object")))
        _SOLIDS[key] = solid if solid is not None and solid.cavity_ratio >= 1.0 else None
    return _SOLIDS[key]


def compare(args) -> None:
    a, b = rel(args.compare[0]), rel(args.compare[1])
    ta, tb = (json.loads((d / "timings.json").read_text(encoding="utf-8")) for d in (a, b))
    labels = sorted(set(ta) & set(tb))
    from extreme_motion_retargeting.eval.grab_bench import default_cache_dir

    cache = default_cache_dir()
    run_dir = rel(args.run_dir) if args.run_dir else None
    bad_ab, bad_cache, bad_run, n_cache, n_run = [], [], [], 0, 0
    maxdiff: dict[str, dict[str, float]] = {"ab": {}, "cache": {}, "run": {}}

    def note(kind, k, x, y):
        if x.dtype.kind in "fiub" and y.dtype.kind in "fiub" and x.shape == y.shape:
            d = float(np.nanmax(np.abs(x.astype(float) - y.astype(float)))) if x.size else 0.0
        else:
            d = float("inf")
        maxdiff[kind][k] = max(maxdiff[kind].get(k, 0.0), d)

    for lab in labels:
        with np.load(a / f"{lab}.npz") as za, np.load(b / f"{lab}.npz") as zb:
            keys = sorted((set(za.files) | set(zb.files)) - {"anchors_meta"})
            diff = [k for k in keys if k not in za.files or k not in zb.files
                    or not np.array_equal(za[k], zb[k], equal_nan=za[k].dtype.kind == "f")]
            for k in diff:
                if k in za.files and k in zb.files:
                    note("ab", k, za[k], zb[k])
            if diff:
                bad_ab.append((lab, diff[:4]))
            anc_b = {k: zb[k] for k in zb.files if k.startswith("anchors_") and k != "anchors_meta"}
            met_b = {k: zb[k] for k in zb.files if k.startswith("metrics_")}
        # The anchor cache entry the stored run used: the one equal to the run's anchors (the
        # cache may also hold entries of other settings, e.g. the mean-shape hand template).
        hits = sorted(cache.glob(f"{lab}_*.npz"))
        if run_dir is not None and (run_dir / f"{lab}.npz").is_file():
            with np.load(run_dir / f"{lab}.npz") as zr:
                run_active = zr["anchors_active"] if "anchors_active" in zr.files else None
            if run_active is not None:
                def same(h, run_active=run_active, lab=lab):
                    with np.load(h) as z:
                        return "anchors_active" in z.files and z["anchors_active"].shape == run_active.shape \
                            and np.array_equal(z["anchors_c"], np.load(run_dir / f"{lab}.npz")["anchors_c"])
                hits = [h for h in hits if same(h)] or hits
        if hits:
            n_cache += 1
            with np.load(hits[-1]) as zc:
                d = [k for k in anc_b if k in zc.files and not np.array_equal(zc[k], anc_b[k])]
                for k in d:
                    note("cache", k, zc[k], anc_b[k])
                d += [k for k in anc_b if k not in zc.files]
            if d:
                bad_cache.append((lab, d[:4]))
        if run_dir is not None and (run_dir / f"{lab}.npz").is_file() and met_b:
            n_run += 1
            with np.load(run_dir / f"{lab}.npz") as zr:
                d = [k for k in met_b if k in zr.files
                     and not np.array_equal(zr[k], met_b[k], equal_nan=zr[k].dtype.kind == "f")]
                for k in d:
                    note("run", k, zr[k], met_b[k])
            if d:
                bad_run.append((lab, d[:4]))

    def tot(t, key, m=None):
        return sum((t[x][key] if m is None else t[x][key].get(m, 0.0)) for x in labels)

    def worst(t):
        return max(1000 * t[x]["extract_s"] / t[x]["frames"] for x in labels)

    frames = sum(ta[x]["frames"] for x in labels)
    methods = sorted({m for x in labels for m in ta[x]["score_s"]})
    print(f"{len(labels)} clips, {frames} frames")
    print(f"| | {a.name} | {b.name} | speed-up |\n|---|---:|---:|---:|")
    ea, eb = tot(ta, "extract_s"), tot(tb, "extract_s")
    print(f"| extraction total (s) | {ea:.0f} | {eb:.0f} | {ea / eb:.1f}x |")
    print(f"| extraction worst clip (ms/frame) | {worst(ta):.0f} | {worst(tb):.0f} | |")
    for m in methods:
        sa, sb = tot(ta, "score_s", m), tot(tb, "score_s", m)
        print(f"| scoring {m} (s) | {sa:.0f} | {sb:.0f} | {sa / max(sb, 1e-9):.1f}x |")
    print(f"| loading (s) | {tot(ta, 'load_s'):.0f} | {tot(tb, 'load_s'):.0f} | |")
    print(f"\n{a.name} vs {b.name}: {len(labels) - len(bad_ab)}/{len(labels)} clips identical", bad_ab[:5])
    print(f"{b.name} anchors vs anchor cache: {n_cache - len(bad_cache)}/{n_cache} identical", bad_cache[:5])
    if run_dir is not None:
        print(f"{b.name} metrics vs stored run: {n_run - len(bad_run)}/{n_run} identical", bad_run[:5])
    print("max |diff| of the differing arrays:", json.dumps(maxdiff))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("exact", "certified"))
    p.add_argument("--out")
    p.add_argument("--clips", nargs="+")
    p.add_argument("--num-clips", type=int, default=100)
    p.add_argument("--hand-template", default="subject")
    p.add_argument("--run-dir", help="per-clip run dir whose q_<method> trajectories are scored")
    p.add_argument("--methods", nargs="+", default=["contact_frax", "contact_surface"],
                   help="stored methods to score (missing ones are skipped)")
    p.add_argument("--pen-fill", choices=("cavity", "none"), default="cavity")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = p.parse_args()
    if args.compare:
        return compare(args)
    if not (args.mode and args.out):
        p.error("--mode and --out are required unless --compare is given")
    run(args)


if __name__ == "__main__":
    sys.exit(main())
