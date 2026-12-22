"""Remove hand-object penetration from MANO motion (experimental): GRAB / ARCTIC / OakInk2 or own clips, no robot.

Examples::

    # the first 20 GRAB clips, right hands, with before / after metrics
    uv run python scripts/optimize/mano.py --dataset grab --limit 20 --processes 4 --eval

    # both hands of one ARCTIC clip, solved together, with a side-by-side video
    uv run python scripts/optimize/mano.py --dataset arctic --clips s01/box_use_01 --bimanual --eval --render

    # your own clip
    uv run python scripts/optimize/mano.py --mano-npz hand.npz --object-mesh cup.obj --object-poses cup_poses.npy \
        --side right --out outputs/mano_opt/cup.npz

Every hand is written to its own ``.npz`` (``ManoOptResult``; ``_left`` for left hands, whose parameters drive
``MANO_LEFT``) and the run to ``summary.json``. Finished clips are skipped on the next run; ``--overwrite`` redoes them.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from emr.io import atomic_write_json, is_valid_npz
from emr.paths import OUTPUTS_DIR, resolve_repo_path, show_path, use_relative_warning_paths
from emr.tasks.mano_opt.result import RESULT_KEYS, ManoOptResult, ManoOptSettings

TABLE = (
    ("deepest point (mm)", "pen_max_mm", "median"),
    ("deepest point, p95 (mm)", "pen_max_mm", "p95"),
    ("deepest point, max (mm)", "pen_max_mm", "max"),
    ("penetration volume (cm^3)", "pen_vol_cm3", "median"),
    ("acceleration RMS (m/s^2)", "accel_rms", None),
    ("velocity flips (%)", "vel_flip_pct", None),
)
KEPT = (
    ("palmar contacts kept (%)", "contact_retention_pct"),
    ("region contacts kept (%)", "region_retention_pct"),
    ("vertex displacement (mm)", "v2v_mm"),
    ("keypoint displacement (mm)", "mpjpe_mm"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = p.add_argument_group("dataset clips")
    data.add_argument("--dataset", choices=("grab", "arctic", "oakink2"))
    data.add_argument("--clips", nargs="+", help="sequences (default: every clip of the dataset)")
    data.add_argument("--limit", type=int, help="only the first N clips")
    data.add_argument("--root", type=Path, help="dataset root (default: the dataset's EMR_*_DIR or data folder)")
    data.add_argument("--manifest", type=Path, help="OakInk2 clip manifest (default: the tracked 48-clip one)")
    data.add_argument("--bimanual", action="store_true", help="solve both hands of every clip together")
    data.add_argument("--fps", type=float, default=30.0, help="frame rate of the clips (divides the source's)")
    data.add_argument(
        "--crop", choices=("contact", "none"), default="contact", help="keep the frames around contact, or all"
    )
    own = p.add_argument_group("your own clip")
    own.add_argument(
        "--mano-npz", type=Path, help="global_orient, hand_pose, transl [, betas or template, flat_hand_mean, fps]"
    )
    own.add_argument("--object-mesh", type=Path, nargs="+", help="object mesh in metres (one per rigid body)")
    own.add_argument("--object-poses", type=Path, nargs="+", help=".npy / .npz of [T, 4, 4] poses, one per body")
    own.add_argument("--out", type=Path, help="output .npz")
    p.add_argument("--side", choices=("right", "left"), default="right")
    p.add_argument(
        "--mano-dir", type=Path, help="folder with MANO_RIGHT.pkl (default: $EMR_MANO_DIR or the data folder)"
    )
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "mano_opt", help="output folder of dataset clips")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="override ManoOptSettings fields")
    p.add_argument("--processes", type=int, default=1, help="clips solved at the same time (one core each)")
    p.add_argument("--eval", action="store_true", help="before / after metrics (exact mesh distances and volumes)")
    p.add_argument("--render", action="store_true", help="side-by-side before / after .mp4 next to every result")
    p.add_argument("--overwrite", action="store_true", help="solve clips again whose result exists")
    args = p.parse_args(argv)
    if (args.dataset is None) == (args.mano_npz is None):
        p.error("pass either --dataset or --mano-npz")
    if args.mano_npz is not None and (args.object_mesh is None or args.out is None):
        p.error("--mano-npz needs --object-mesh and --out")
    if args.mano_npz is not None and args.bimanual:
        p.error("--bimanual needs --dataset")
    try:
        args.settings = parse_settings(args.set)
    except ValueError as exc:
        p.error(str(exc))
    return args


def parse_settings(pairs: list[str]) -> ManoOptSettings:
    """``ManoOptSettings`` with ``KEY=VALUE`` overrides."""
    kinds, values = {f.name: type(f.default) for f in fields(ManoOptSettings)}, {}
    for pair in pairs:
        key, _, text = pair.partition("=")
        if key not in kinds:
            raise ValueError(f"unknown setting {key!r}; one of {', '.join(kinds)}")
        values[key] = text.lower() in ("1", "true", "yes") if kinds[key] is bool else kinds[key](text)
    return ManoOptSettings(**values)


def clip_label(clip: str) -> str:
    """File name of a clip."""
    return clip.removesuffix(".npz").replace("\\", "_").replace("/", "_")


def outputs(args: argparse.Namespace, clip: str) -> dict[str, Path]:
    """The result file of each hand of a clip."""
    if args.mano_npz is not None:
        return {args.side: resolve_repo_path(args.out)}
    stem = resolve_repo_path(args.out_dir) / args.dataset / clip_label(clip)
    sides = ("right", "left") if args.bimanual else (args.side,)
    return {s: stem.with_name(stem.name + ("_left" if s == "left" else "") + ".npz") for s in sides}


def clip_options(args: argparse.Namespace) -> dict[str, Any]:
    """What besides the settings decides a result (a stored result with other options is solved again)."""
    if args.mano_npz is not None:
        return {}
    return {"fps": args.fps, "crop": args.crop, "bimanual": args.bimanual}


def stored_results(args: argparse.Namespace, clip: str) -> list[ManoOptResult] | None:
    """The clip's finished results, or ``None`` when one is missing, broken or from other settings."""
    paths = outputs(args, clip).values()
    if args.overwrite or not all(is_valid_npz(p, RESULT_KEYS) for p in paths):
        return None
    results = [ManoOptResult.load(p) for p in paths]
    wanted = (args.settings.to_dict(), clip_options(args))
    return results if all((r.report.get("settings"), r.report.get("options")) == wanted for r in results) else None


def load_episodes(args: argparse.Namespace, clip: str) -> list[Any]:
    """The clip's input episodes, one per hand."""
    from emr.tasks.mano_opt.clips import load_clip, load_generic

    if args.mano_npz is not None:
        return [load_generic(args.mano_npz, args.object_mesh, args.object_poses, args.side, args.mano_dir)]
    return load_clip(
        args.dataset,
        clip,
        tuple(outputs(args, clip)),
        root=args.root,
        mano_dir=args.mano_dir,
        fps=args.fps,
        crop=args.crop,
        manifest=args.manifest,
    )


@lru_cache(maxsize=1)
def _optimizer(settings: ManoOptSettings) -> Any:
    from emr.tasks.mano_opt.optimizer import ManoOptimizer

    return ManoOptimizer(settings)


def solve_clip(args: argparse.Namespace, clip: str) -> tuple[str, list[dict[str, Any]]]:
    """Optimize (or reuse), evaluate, render and save one clip; one summary row per hand."""
    from emr.tasks.mano_opt.clips import mirrored_form, own_side
    from emr.tasks.mano_opt.evaluate import evaluate_mano_opt
    from emr.tasks.mano_opt.optimizer import optimize_episode, with_motion

    use_relative_warning_paths()
    paths, results, episodes = outputs(args, clip), stored_results(args, clip), None
    if results is None:
        episodes = load_episodes(args, clip)
        solved = optimize_episode(*episodes, optimizer=_optimizer(args.settings))
        results = [
            replace(
                own_side(r, args.mano_dir),
                report={
                    **r.report,
                    "options": clip_options(args),
                    "clip": {k: ep.meta.get(k) for k in ("dataset", "sequence", "object", "fps", "source_frames")},
                },
            )
            for ep, (_, r) in zip(episodes, solved, strict=True)
        ]
        for path, result in zip(paths.values(), results, strict=True):
            result.save(path)
    unscored = args.eval and any("metrics" not in r.report for r in results)
    if unscored or args.render:
        episodes = episodes or load_episodes(args, clip)
        moved = [with_motion(ep, mirrored_form(r, args.mano_dir)) for ep, r in zip(episodes, results, strict=True)]
        if unscored:
            for k, (path, ep, after) in enumerate(zip(paths.values(), episodes, moved, strict=True)):
                report = {**results[k].report, "metrics": evaluate_mano_opt(ep, after)}
                results[k] = replace(results[k], report=report)
                results[k].save(path)
        if args.render:
            _visualizer().render_comparison(episodes, moved, next(iter(paths.values())).with_suffix(".mp4"), clip)
    return clip, [summary_row(p, r) for p, r in zip(paths.values(), results, strict=True)]


@lru_cache(maxsize=1)
def _visualizer() -> Any:
    path = Path(__file__).resolve().parents[1] / "visualize" / "mano_optimize.py"
    spec = importlib.util.spec_from_file_location("emr_scripts_visualize_mano_optimize", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load visualizer module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary_row(path: Path, result: ManoOptResult) -> dict[str, Any]:
    """One hand's entry of ``summary.json``."""
    r = result.report
    return {
        "file": path.name,
        "side": result.side,
        "frames": result.num_frames,
        **{k: r[k] for k in ("solve_fps", "solve_s", "compile_s", "sdf_s")},
        "depth_before_mm": float(np.median(result.depth_before_mm)),
        "depth_after_mm": float(np.median(result.depth_after_mm)),
        **({"metrics": r["metrics"]} if "metrics" in r else {}),
    }


def summarize(rows: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Pooled speed (trajectory frames over solve seconds) and the mean over hands of every metric."""
    frames, seconds = (sum(r[0][k] for r in rows.values()) for k in ("frames", "solve_s"))
    out: dict[str, Any] = {
        "clips": len(rows),
        "frames": frames,
        "solve_fps": frames / seconds if seconds else None,
        "compile_s": sum(r[0]["compile_s"] for r in rows.values()),
        "sdf_s": sum(r[0]["sdf_s"] for r in rows.values()),
    }
    scored = [h["metrics"] for r in rows.values() for h in r if "metrics" in h]
    if scored:
        for _, key, stat in TABLE:
            name = key if stat is None else f"{key}_{stat}"
            out[name] = {
                when: float(np.mean([m[key][when] if stat is None else m[key][when][stat] for m in scored]))
                for when in ("before", "after")
            }
        out.update({key: float(np.mean([m[key] for m in scored])) for _, key in KEPT})
    return out


def print_summary(total: dict[str, Any]) -> None:
    """The run's totals as a table."""
    print(
        f"{total['clips']} clips, {total['frames']} frames: {total['solve_fps']:.0f} solve FPS "
        f"(compile {total['compile_s']:.1f} s, distance grids {total['sdf_s']:.1f} s)"
    )
    if "v2v_mm" in total:
        print(f"{'mean over hands':32s} {'before':>8s} {'after':>8s}")
        for title, key, stat in TABLE:
            row = total[key if stat is None else f"{key}_{stat}"]
            print(f"{title:32s} {row['before']:8.2f} {row['after']:8.2f}")
        for title, key in KEPT:
            print(f"{title:32s} {'':8s} {total[key]:8.2f}")


def main(argv: list[str] | None = None) -> int:
    """Run the command line; 1 when a clip failed."""
    use_relative_warning_paths()
    args = parse_args(argv)
    if args.mano_npz is not None:
        clips, summary_path = [args.mano_npz.stem], None
    else:
        from emr.tasks.mano_opt.clips import list_clips

        clips = (args.clips or list_clips(args.dataset, args.root, args.manifest))[: args.limit]
        summary_path = resolve_repo_path(args.out_dir) / args.dataset / "summary.json"
    rows: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    t0 = time.perf_counter()

    def done(clip: str, get: Any) -> None:
        try:
            _, rows[clip] = get()
            r = rows[clip][0]
            note = f"{r['solve_fps']:.0f} FPS, deepest point " + ", ".join(
                f"{h['depth_before_mm']:.2f} -> {h['depth_after_mm']:.2f} mm" for h in rows[clip]
            )
        except Exception as exc:  # one broken clip must not stop a dataset run
            errors[clip] = note = f"{type(exc).__name__}: {exc}"
        print(f"[{time.perf_counter() - t0:6.1f}s] {len(rows) + len(errors)}/{len(clips)} {clip}: {note}", flush=True)
        if summary_path is not None and rows:
            atomic_write_json(
                summary_path,
                {
                    "settings": args.settings.to_dict(),
                    "options": clip_options(args),
                    "total": summarize(rows),
                    "clips": rows,
                    "errors": errors,
                },
            )

    if args.processes > 1 and len(clips) > 1:
        workers = min(args.processes, len(clips))
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = {pool.submit(solve_clip, args, c): c for c in clips}
            for job in as_completed(jobs):
                done(jobs[job], job.result)
    else:
        for clip in clips:
            done(clip, lambda c=clip: solve_clip(args, c))
    if rows:
        print_summary(summarize(rows))
        print(f"results: {show_path(summary_path.parent if summary_path else resolve_repo_path(args.out))}")
    if errors:
        print(f"{len(errors)} clips failed: {json.dumps(errors, indent=1)}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
