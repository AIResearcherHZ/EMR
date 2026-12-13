"""PARC parkour mocap -> humanoid on its terrain: the parkour task's entry point.

Clips are PARC MS files (``<clip>/<clip>.pkl``, 15-body humanoid with its heightfield) of the hhtools parkour mocap
(``scripts/data/parkour/download_parkour_mocap.py``), found under ``--data`` (default ``$EMR_PARKOUR_DIR``, else
``<data root>/raw_datasets/parkour/hhtools_parkour_mocap``). Pick them by ``--clips`` (ids, folder names or unique
substrings, e.g. ``PKO007_梯形越障_高_01``), by ``--tasks`` (``PKO001`` ... ``PKO015``, ``flat`` for the clips
without obstacles) or ``--all``.

Each clip is subsampled to the config's rate (30 fps) and
:class:`~emr.tasks.parkour.ParkourRetargeter` solves it on the scaled terrain (registered
config ``parkour/parc_to_<robot>.json`` or ``--config``) in four stages: the scene (terrain patches, contact
episodes), the robot's anchors and root path, a trust-region SQP per frame with hard terrain / self-collision / joint
limit rows, and a whole-clip smoothing with a penetration guard (``--no-refine`` leaves it out). ``--terrain-scale``
overrides the config's (``leg``: the leg-length ratio, ``chain``: the mean of the leg and arm ratios, or a number;
``1.0`` keeps the terrain's true size). ``--processes N`` spreads the clips over N processes (one CPU core each).
``--eval`` adds the honest parkour metrics (:mod:`emr.eval.parkour`) of each clip to the
summary.

Writes ``<out-dir>/<clip>.npz`` (:class:`~emr.tasks.parkour.ParkourResult`: ``q`` = base
position, base wxyz quaternion, joints; the robot's terrain; the contact labels; the anchors with their patches,
the convergence statistics and the relaxed anchors in the metadata) and ``<out-dir>/summary.json``: per clip the
frames, timing (solve and refine, without compile and preparation) and metrics, and the pooled solve FPS (all frames
over all solve seconds). ``--out-dir`` is relative to the outputs root (``EMR_OUTPUTS_DIR``, default ``outputs/``)
unless absolute; default ``parkour/<robot>``.

Examples::

    uv run python scripts/retarget/parkour.py --robot unitree_g1 --clips PKO001_长方形越障_低_01 --eval
    uv run python scripts/retarget/parkour.py --robot roboparty_rp1 --tasks PKO013 PKO015 --processes 4 --eval
    uv run python scripts/retarget/parkour.py --robot unitree_g1 --all --processes 8 --out-dir parkour/g1_all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="unitree_g1", help="humanoid with a parkour config (params.TASKS['parkour'])")
    ap.add_argument("--clips", nargs="*", default=[], help="clip ids, folder names or unique substrings")
    ap.add_argument("--tasks", nargs="*", default=[], help="task ids: PKO001 ... PKO015, flat")
    ap.add_argument("--all", action="store_true", help="every clip of the dataset")
    ap.add_argument("--data", default=None, help="clip root (default $EMR_PARKOUR_DIR or the data layout)")
    ap.add_argument("--config", default=None, help="parkour config (default: the registered one of the robot)")
    ap.add_argument("--out-dir", default=None, help="output directory (default <outputs>/parkour/<robot>)")
    ap.add_argument("--start", type=int, default=0, help="first frame (after the bind frames, at the source rate)")
    ap.add_argument("--max-frames", type=int, default=None, help="keep N frames of each clip (at the source rate)")
    ap.add_argument("--no-self-collision", dest="self_collision", action="store_false", help="drop the capsule rows")
    ap.add_argument("--terrain-scale", default=None, help="'leg', 'chain' or a number (default: the config's)")
    ap.add_argument("--no-refine", dest="refine", action="store_false", help="leave out the whole-clip smoothing")
    ap.add_argument(
        "--direct",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="use single-stage direct global trajectory optimisation (default: config, pass --no-direct for two-stage)",
    )
    ap.add_argument("--processes", type=int, default=1, help="worker processes (one core each)")
    ap.add_argument("--eval", action="store_true", help="add the parkour metrics of each clip to the summary")
    return ap.parse_args(argv)


def _select(args: argparse.Namespace) -> list[str]:
    from emr.datasets.parc_ms import default_parkour_dir, list_clips, resolve_clip

    root = Path(args.data) if args.data else default_parkour_dir()
    names: list[str] = []
    if args.all or args.tasks:
        names += [Path(p).stem for p in list_clips(root, tuple(args.tasks) if args.tasks else None)]
    names += [resolve_clip(c, root).stem for c in args.clips]
    return list(dict.fromkeys(names))


def _load(args: argparse.Namespace, name: str) -> Any:
    from emr.datasets.parc_ms import load_parkour_clip

    clip = load_parkour_clip(name, args.data)
    if args.start or args.max_frames:
        stop = None if args.max_frames is None else args.start + args.max_frames
        clip = clip.slice(args.start, stop)
    return clip


def _worker(args: argparse.Namespace, names: list[str], out_dir: str) -> list[dict[str, Any]]:
    """Solve (and evaluate) ``names`` in this process; returns one summary row per clip."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env, set_cpu_device_count

    configure_jax_env()
    set_cpu_device_count(1)
    import torch

    from emr import paths
    from emr.tasks.parkour import ParkourRetargeter

    torch.set_num_threads(1)
    paths.use_relative_warning_paths()
    eng = ParkourRetargeter(
        args.robot,
        args.config,
        self_collision=args.self_collision,
        terrain_scale=args.terrain_scale,
        refine=None if args.refine else False,
        direct=args.direct,
    )
    rows = []
    for name in names:
        t0 = time.perf_counter()
        clip = _load(args, name)
        prepared = eng.prepare(clip)
        prep_s = time.perf_counter() - t0
        q, info, timing = eng.solve(prepared)
        res = eng.result(prepared, q, info, {**timing, "prepare_s": prep_s})
        path = Path(out_dir) / f"{name}.npz"
        res.save(path)
        busy = timing["solve_s"] + timing.get("refine_s", 0.0)
        row: dict[str, Any] = {
            "clip": name,
            "task": clip.task,
            "frames": int(res.num_frames),
            "solve_s": float(busy),
            "compile_s": float(timing["compile_s"]),
            "prepare_s": float(prep_s),
            "solve_fps": float(res.num_frames / max(busy, 1e-9)),
            "terrain_scale": float(res.meta["terrain_scale"]),
            "human_contact_frames": res.meta["human_contact_frames"],
            "convergence": res.meta["convergence"],
            "anchor_stats": res.meta["anchor_stats"],
            "refine": res.meta["refine"],
        }
        if args.eval:
            from emr.eval.parkour import honest_metrics, robot_checks

            row["metrics"] = {**robot_checks(res, eng), **honest_metrics(res, prepared["clip"])}
        rows.append(row)
        m = row.get("metrics", {})
        print(
            f"{name}: {row['frames']} frames, solve {row['solve_s']:.1f} s ({row['solve_fps']:.0f} FPS), "
            f"hard rows left {row['convergence']['violation_max_mm']:.2f} mm"
            + (
                f", mesh pen max {m['pen_mesh_max_mm']:.1f} mm, swept {m['pen_swept_max_mm']:.1f} mm, foot contact "
                f"{m.get('semantic_foot_contact_acc_pct', float('nan')):.1f} %"
                if args.eval
                else ""
            ),
            flush=True,
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.processes < 1:
        raise SystemExit("--processes must be >= 1")
    from emr import paths

    names = _select(args)
    if not names:
        print("nothing to do: pass --clips, --tasks or --all", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else Path("parkour") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    n = min(args.processes, len(names))
    if n == 1:
        rows = _worker(args, names, str(out_dir))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor

        chunks = [names[i::n] for i in range(n)]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(n, mp_context=ctx) as ex:
            futures = [ex.submit(_worker, args, c, str(out_dir)) for c in chunks]
            rows = [r for f in futures for r in f.result()]
    wall_s = time.perf_counter() - t0
    frames = sum(r["frames"] for r in rows)
    solve_s = sum(r["solve_s"] for r in rows)
    from emr.tasks.parkour import load_parkour_config

    # relative to the config root (a config outside it: its file name)
    cfg_name = (load_parkour_config(args.config) if args.config else load_parkour_config("parc", args.robot)).path
    summary: dict[str, Any] = {
        "robot": args.robot,
        "config": cfg_name,
        "self_collision": args.self_collision,
        "terrain_scale": args.terrain_scale,
        "refine": args.refine,
        "processes": n,
        "clips": {r["clip"]: r for r in rows},
        "frames": frames,
        "solve_s": solve_s,
        "solve_fps_per_process": frames / max(solve_s, 1e-9),
        "solve_fps_pooled": n * frames / max(solve_s, 1e-9),
        "wall_s": wall_s,
    }
    if args.eval and rows:
        from emr.eval.parkour import summarize

        skip = ("effectors", "honest_effectors", "worst", "human_terrain_misfit")
        summary["metrics"] = summarize(
            [{**{k: v for k, v in r["metrics"].items() if k not in skip}, "frames": r["frames"]} for r in rows]
        )
    paths.check_relative(summary)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        f"{len(rows)} clips, {frames} frames, solve {solve_s:.1f} s: {summary['solve_fps_per_process']:.0f} FPS per "
        f"process ({n} processes); wall {wall_s:.1f} s; wrote {paths.show_path(out_dir)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
