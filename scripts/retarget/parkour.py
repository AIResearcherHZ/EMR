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

Checkpoint / resume protection is on by default: clips whose valid ``<out-dir>/<clip>.npz`` already exists with
matching robot and solver settings are skipped unless ``--overwrite`` is passed, corrupted outputs are automatically
re-solved, and each finished clip is written atomically before the next clip starts.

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
import zipfile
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
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="re-solve clips whose valid output .npz already exists (default: resume and skip existing clips)",
    )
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


def _read_prev_summary(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "summary.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _terrain_scale_matches(stored: Any, requested: str) -> bool:
    if str(stored) == str(requested):
        return True
    try:
        return abs(float(stored) - float(requested)) <= 1e-6
    except (TypeError, ValueError):
        return False


def _try_resume_parkour(path: Path, args: argparse.Namespace, cfg: Any) -> tuple[Any | None, str | None]:
    """Return ``(ParkourResult, None)`` when ``path`` is intact and matches ``args`` / ``cfg``,
    else ``(None, reason)``."""
    import numpy as np

    from emr.tasks.parkour.result import ParkourResult

    if not path.is_file():
        return None, None
    try:
        res = ParkourResult.load(path)
    except (OSError, EOFError, zipfile.BadZipFile, ValueError, KeyError, json.JSONDecodeError):
        return None, "corrupt or unreadable .npz"
    if res.num_frames <= 0 or not np.isfinite(res.q).all():
        return None, "empty or non-finite trajectory"
    if res.robot != args.robot:
        return None, f"robot mismatch ({res.robot!r} != {args.robot!r})"
    if res.meta.get("config") != cfg.path:
        return None, "config changed"
    if bool(res.meta.get("self_collision", True)) != bool(args.self_collision):
        return None, "self_collision setting changed"
    if args.terrain_scale is not None and not _terrain_scale_matches(
        res.meta.get("terrain_scale_mode"), args.terrain_scale
    ):
        return None, "terrain-scale setting changed"
    if int(res.meta.get("cli_start", 0)) != int(args.start):
        return None, "start frame changed"
    if res.meta.get("cli_max_frames") != args.max_frames:
        return None, "max-frames setting changed"
    if res.num_frames > 4:
        ref = res.meta.get("refine", {})
        ref_enabled = bool(ref.get("enabled", False)) if isinstance(ref, dict) else False
        expect_refine = bool(cfg.refine.enabled) and bool(args.refine)
        if ref_enabled != expect_refine:
            return None, "refine setting changed"
        if expect_refine and bool(cfg.traj_opt.enabled):
            expect_direct = bool(cfg.traj_opt.direct) if args.direct is None else bool(args.direct)
            stored_direct = isinstance(ref, dict) and ref.get("method") == "direct_traj_opt"
            if stored_direct != expect_direct:
                return None, "direct solver setting changed"
    return res, None


def _row_from_result(name: str, res: Any, task_name: str | None = None) -> dict[str, Any]:
    timing = res.timing
    busy = float(timing.get("solve_s", 0.0)) + float(timing.get("refine_s", 0.0))
    hm = res.meta.get("human_meta", {})
    task = task_name or (hm.get("task") if isinstance(hm, dict) else None) or "unknown"
    return {
        "clip": name,
        "task": task,
        "frames": int(res.num_frames),
        "solve_s": float(busy),
        "compile_s": float(timing.get("compile_s", 0.0)),
        "prepare_s": float(timing.get("prepare_s", 0.0)),
        "solve_fps": float(res.num_frames / max(busy, 1e-9)),
        "terrain_scale": float(res.meta["terrain_scale"]),
        "human_contact_frames": res.meta["human_contact_frames"],
        "convergence": res.meta["convergence"],
        "anchor_stats": res.meta["anchor_stats"],
        "refine": res.meta["refine"],
    }


def _worker(
    args: argparse.Namespace, names: list[str], out_dir: str, eval_only: list[str] | None = None
) -> list[dict[str, Any]]:
    """Solve (and evaluate) ``names`` in this process, plus evaluate any resumed ``eval_only`` clips."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env, set_cpu_device_count

    configure_jax_env()
    set_cpu_device_count(1)
    import torch

    from emr import paths
    from emr.tasks.parkour import ParkourRetargeter
    from emr.tasks.parkour.result import ParkourResult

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
    for name in eval_only or ():
        clip = _load(args, name)
        prepared = eng.prepare(clip)
        res = ParkourResult.load(Path(out_dir) / f"{name}.npz")
        row = _row_from_result(name, res, task_name=clip.task)
        from emr.eval.parkour import honest_metrics, robot_checks

        row["metrics"] = {**robot_checks(res, eng), **honest_metrics(res, prepared["clip"])}
        rows.append(row)
        m = row["metrics"]
        print(
            f"{name}: resumed + evaluated ({row['frames']} frames, mesh pen max {m['pen_mesh_max_mm']:.1f} mm, "
            f"swept {m['pen_swept_max_mm']:.1f} mm)",
            flush=True,
        )
    for name in names:
        t0 = time.perf_counter()
        clip = _load(args, name)
        prepared = eng.prepare(clip)
        prep_s = time.perf_counter() - t0
        q, info, timing = eng.solve(prepared)
        res = eng.result(prepared, q, info, {**timing, "prepare_s": prep_s})
        if args.start:
            res.meta["cli_start"] = int(args.start)
        if args.max_frames is not None:
            res.meta["cli_max_frames"] = int(args.max_frames)
        path = Path(out_dir) / f"{name}.npz"
        res.save(path)
        row = _row_from_result(name, res, task_name=clip.task)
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
    from emr.io import atomic_write_json
    from emr.tasks.parkour import load_parkour_config

    names = _select(args)
    if not names:
        print("nothing to do: pass --clips, --tasks or --all", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else Path("parkour") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_parkour_config(args.config) if args.config else load_parkour_config("parc", args.robot)
    prev_summary = _read_prev_summary(out_dir)
    prev_clips = prev_summary.get("clips", {}) if isinstance(prev_summary.get("clips"), dict) else {}

    resumed_rows: dict[str, dict[str, Any]] = {}
    need_eval: list[str] = []
    pending: list[str] = []
    for name in names:
        if not args.overwrite:
            existing, reason = _try_resume_parkour(out_dir / f"{name}.npz", args, cfg)
            if existing is not None:
                prev_row = prev_clips.get(name)
                if (
                    isinstance(prev_row, dict)
                    and prev_row.get("frames") == existing.num_frames
                    and (not args.eval or isinstance(prev_row.get("metrics"), dict))
                ):
                    resumed_rows[name] = prev_row
                    print(f"{name}: exists ({existing.num_frames} frames), skipped", flush=True)
                elif args.eval:
                    need_eval.append(name)
                else:
                    resumed_rows[name] = _row_from_result(name, existing)
                    print(f"{name}: exists ({existing.num_frames} frames), skipped", flush=True)
                continue
            if reason is not None:
                print(f"{name}: re-solving ({reason})", flush=True)
        pending.append(name)

    t0 = time.perf_counter()
    worker_rows: list[dict[str, Any]] = []
    work_total = len(pending) + len(need_eval)
    n = min(args.processes, max(work_total, 1)) if work_total else 0
    if work_total:
        if n == 1:
            worker_rows = _worker(args, pending, str(out_dir), eval_only=need_eval)
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            solve_chunks = [pending[i::n] for i in range(n)]
            eval_chunks = [need_eval[i::n] for i in range(n)]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(n, mp_context=ctx) as ex:
                futures = [
                    ex.submit(_worker, args, sc, str(out_dir), ec)
                    for sc, ec in zip(solve_chunks, eval_chunks, strict=True)
                    if sc or ec
                ]
                worker_rows = [r for f in futures for r in f.result()]
    wall_s = time.perf_counter() - t0

    by_clip = {**resumed_rows, **{r["clip"]: r for r in worker_rows}}
    rows = [by_clip[name] for name in names if name in by_clip]
    frames = sum(r["frames"] for r in rows)
    solve_s = sum(r["solve_s"] for r in rows)
    resumed_count = len(resumed_rows) + len(need_eval)
    summary: dict[str, Any] = {
        "robot": args.robot,
        "config": cfg.path,
        "self_collision": args.self_collision,
        "terrain_scale": args.terrain_scale,
        "refine": args.refine,
        "processes": n or 1,
        "resumed_clips": resumed_count,
        "solved_clips": len(pending),
        "clips": {r["clip"]: r for r in rows},
        "frames": frames,
        "solve_s": solve_s,
        "solve_fps_per_process": frames / max(solve_s, 1e-9),
        "solve_fps_pooled": (n or 1) * frames / max(solve_s, 1e-9),
        "wall_s": wall_s,
    }
    if args.eval and rows:
        from emr.eval.parkour import summarize

        skip = ("effectors", "honest_effectors", "worst", "human_terrain_misfit")
        summary["metrics"] = summarize(
            [{**{k: v for k, v in r["metrics"].items() if k not in skip}, "frames": r["frames"]} for r in rows]
        )
    paths.check_relative(summary)
    atomic_write_json(out_dir / "summary.json", summary, indent=1, ensure_ascii=False)
    if not pending and not need_eval:
        print(
            f"all {len(rows)} clip(s) already exist in {paths.show_path(out_dir)} (pass --overwrite to re-solve)"
        )
    else:
        resumed_note = f" (resumed {resumed_count}, solved {len(pending)})" if resumed_count else ""
        print(
            f"{len(rows)} clips, {frames} frames, solve {solve_s:.1f} s: {summary['solve_fps_per_process']:.0f} FPS "
            f"per process ({n} processes); wall {wall_s:.1f} s{resumed_note}; wrote {paths.show_path(out_dir)}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
