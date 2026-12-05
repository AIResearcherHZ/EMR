"""Evaluate locomotion retargeting runs against their human source motions.

Each run is a directory written by ``scripts/retarget/locomotion.py`` (``<clip>.npz`` results and
``summary.json``). For every result the human motion is rebuilt from the result's metadata (the
SOMA or SMPL-X ``.npz`` relative to the data root, the same frames) and scored with
:mod:`extreme_motion_retargeting.eval.locomotion` on the robot's MuJoCo evaluation model (optional
``eval`` extra): limb direction, pelvis / heading and end-effector errors, root trajectory, sole
penetration (> 1 / 2 / 3 / 5 mm), body-floor penetration, skating, floating, self-collision,
joint-limit violations, jerk and joint jumps, with the thresholds of EMR's locomotion evaluation
protocol (``docs/benchmarks/locomotion.md``). Floor, sole and self-collision metrics are scored on the
robot's evaluation geometry (the true foot geometry and the visual meshes of links without collision
geometry, ``evaluation.geometry``) and again on the collision geoms alone (``bench_*``).

Writes ``<out>/eval.json`` (per clip rows and per run summaries) and ``<out>/eval.md``. Paths in
both are relative (outputs root / data root).

Usage::

    uv run --extra eval python scripts/eval/locomotion.py \\
        --run g1=locomotion/g1 --run g1_sca=locomotion/g1_sca --out locomotion/eval
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True,
                    help="NAME=DIR: a run directory (relative to the outputs root unless absolute)")
    ap.add_argument("--out", required=True, help="output directory (relative to the outputs root unless absolute)")
    ap.add_argument("--clips", nargs="*", default=None, help="only these clips (file stems)")
    ap.add_argument("--body-models", default=None, help="folder with smplx/ (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument("--title", default="Locomotion retargeting evaluation")
    ap.add_argument("--reference-dir", default=None,
                    help="score every clip against <dir>/<source stem>.npz (relative to the data root; SMPL-X or "
                         "SOMA, same frames) instead of the run's own source, e.g. a SOMA-input run against the "
                         "SMPL-X conversion of the same clips")
    return ap.parse_args(argv)


def _out_path(p: str) -> Path:
    from extreme_motion_retargeting import paths

    path = Path(p)
    return path if path.is_absolute() else paths.OUTPUTS_DIR / path


def load_human(meta: dict, cache: dict, body_models: str | None, reference_dir: str | None = None):
    """The human motion of a result (cached by source); ``reference_dir`` swaps the source for the
    file of the same stem in that folder (format read from the file)."""
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.human.smplx import load_smplx_npz
    from extreme_motion_retargeting.human.soma import load_soma_npz

    hm = dict(meta["human_meta"])
    if hm.get("format") == "auto":  # shared result format: read by content
        from extreme_motion_retargeting.human.soma import is_soma_npz

        root = {"data": paths.DATA_DIR, "repo": paths.REPO_ROOT}[hm.get("source_root", "data")]
        hm["format"] = "soma_npz" if is_soma_npz(root / hm["source"]) else "amass_npz"
    if reference_dir is not None:
        from extreme_motion_retargeting.human.soma import is_soma_npz

        src = Path(reference_dir) / (Path(hm["source"]).stem + ".npz")
        hm.update(source=src.as_posix(), source_root="data",
                  format="soma_npz" if is_soma_npz(paths.resolve_data_path(src)) else "amass_npz")
    if hm.get("format") not in ("amass_npz", "soma_npz"):
        raise NotImplementedError(f"human source format {hm.get('format')!r} (AMASS-like SMPL-X or SOMA-X npz)")
    root = hm.get("source_root", "data")
    if root not in ("data", "repo"):
        raise KeyError(f"unknown source root {root!r}")
    source = paths.resolve_data_path(hm["source"]) if root == "data" else paths.REPO_ROOT / hm["source"]
    key = hm["source"]
    if key not in cache:
        if hm["format"] == "soma_npz":
            cache[key] = load_soma_npz(source)
        else:
            cache[key] = load_smplx_npz(source, model_dir=body_models)
    motion = cache[key]
    if "frames" in hm:
        start, stop, step = hm["frames"]
        motion = motion.slice(start, stop, step)
    return motion


def own_limits(model, run_dir: Path, config_name: str | None, robot: str) -> tuple[np.ndarray, str]:
    """The robot limits with the locomotion config's overrides (the limits the solve used)."""
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config

    cfg = None
    for cand in ([config_name, str(run_dir / "config.json")] if config_name else [str(run_dir / "config.json")]):
        try:
            cfg = load_locomotion_config(cand)
            break
        except FileNotFoundError:
            continue
    if cfg is None:
        cfg = load_locomotion_config("smplx", robot)
    lim = model.limits.copy()
    for name, (lo, hi) in cfg.joint_limit_overrides.items():
        lim[model.joint_names.index(name)] = (lo, hi)
    return lim, cfg.path or cfg.name


def markdown(title: str, report: dict) -> str:
    from extreme_motion_retargeting.eval.locomotion import SUMMARY_KEYS, fmt

    runs = list(report["runs"])
    lines = [f"# {title}", "",
             "Reference: the human joints of each clip's source (SMPL-X or SOMA; benchmark definitions and "
             "thresholds). "
             "Means over clips; `*_max_*` and `max_step_deg` are maxima over clips, `step_events` a sum. "
             "Fractions are of frames (penetration, self-collision, limits) or foot-frames (floating, contact). "
             "Floor, sole and self-collision metrics use the evaluation geometry (true foot geometry, visual meshes "
             "of links without collision geometry); `bench_*` rows are the same metrics on the benchmark's "
             "collision geometry and sole points.", "",
             "| metric | " + " | ".join(runs) + " |", "|---|" + "---:|" * len(runs)]
    for k in SUMMARY_KEYS:
        lines.append(f"| {k} | " + " | ".join(fmt(report["runs"][r]["summary"].get(k), k) for r in runs) + " |")
    def speed(t: dict) -> str:
        fps = t.get("solve_fps")
        return "n/a" if fps is None else f"{fps:,.0f}" + (f" ({t['devices']} dev)" if t.get("devices") else "")

    lines.append("| solve fps | " + " | ".join(speed(report["runs"][r]["timing"]) for r in runs) + " |")
    lines.append("| clips / frames | " + " | ".join(
        f"{report['runs'][r]['clips']} / {report['runs'][r]['frames']}" for r in runs) + " |")
    lines += ["", "## Per clip", "",
              "| run | clip | frames | limb deg | EE cm | foot pen >1/2/5 mm | worst foot mm | bench worst foot mm | "
              "body pen >1 mm | self-coll | bench self-coll | jerk RMS | jumps |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["rows"]:
        lines.append(
            f"| {row['run']} | {row['clip']} | {row['n_frames']} | {row['limb_err_mean_deg']:.2f} | "
            f"{100 * row['ee_err_m']:.2f} | {100 * row['foot_pen_frac']:.2f} / {100 * row['foot_pen_frac_2mm']:.2f} / "
            f"{100 * row['foot_pen_frac_5mm']:.3f}% | {1000 * row['foot_pen_max_m']:.1f} | "
            f"{1000 * row.get('bench_foot_pen_max_m', float('nan')):.1f} | "
            f"{100 * row['body_pen_frac']:.2f}% | {100 * row['self_coll_frac']:.2f}% | "
            f"{100 * row.get('bench_self_coll_frac', float('nan')):.2f}% | {row['jjerk_rms']:.0f} | "
            f"{row['step_events']} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.eval.locomotion import evaluate_trajectory, human_reference, summarize
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel
    from extreme_motion_retargeting.tasks.locomotion.result import load_any

    paths.use_relative_warning_paths()
    out = _out_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models: dict[str, MjRobotModel] = {}
    humans: dict = {}
    report: dict = {"runs": {}, "rows": [], "extra": {}}
    t0 = time.perf_counter()
    for spec in args.run:
        name, _, rel = spec.partition("=")
        run_dir = _out_path(rel)
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        files = sorted(f for f in run_dir.glob("*.npz") if args.clips is None or f.stem in args.clips)
        rows = []
        solve_s: list[float | None] = []
        for f in files:
            res = load_any(f)
            solve_s.append(res.timing.get("solve_s"))
            model = models.get(res.robot) or models.setdefault(res.robot, MjRobotModel(res.robot))
            if list(res.joint_names) != list(model.joint_names):
                order = [res.joint_names.index(n) for n in model.joint_names]
                dof = res.dof_pos[:, order]
            else:
                dof = res.dof_pos
            lim, cfg_name = own_limits(model, run_dir, res.meta.get("config"), res.robot)
            motion = load_human(res.meta, humans, args.body_models, args.reference_dir)
            if motion.num_frames != res.num_frames:
                raise ValueError(f"{f.name}: {res.num_frames} robot frames vs {motion.num_frames} human frames")
            row, extra = evaluate_trajectory(model, human_reference(motion), res.root_pos, res.root_quat, dof,
                                             res.fps, own_limits=lim)
            row = {"run": name, "clip": f.stem, "robot": res.robot, "n_frames": res.num_frames, **row}
            rows.append(row)
            report["extra"][f"{name}/{f.stem}"] = {**extra, "config": cfg_name, "spheres": res.meta.get("spheres"),
                                                   "self_collision": res.meta.get("self_collision")}
            print(f"{name:20s} {f.stem:26s} limb {row['limb_err_mean_deg']:5.2f} deg  EE {100 * row['ee_err_m']:5.2f} cm"
                  f"  foot>1/2mm {100 * row['foot_pen_frac']:5.2f}/{100 * row['foot_pen_frac_2mm']:5.2f}%"
                  f"  worst {1000 * row['foot_pen_max_m']:4.1f} mm (bench {1000 * row['bench_foot_pen_max_m']:4.1f})"
                  f"  body>1mm {100 * row['body_pen_frac']:5.2f}%"
                  f"  self {100 * row['self_coll_frac']:5.2f}%  jl {100 * row['jl_frac']:.2f}%"
                  f"  jumps {row['step_events']}", flush=True)
        report["rows"] += rows
        if not summary and rows and all(x is not None for x in solve_s):  # shared-format results with solve times
            summary = {"solve_s": float(sum(solve_s)), "solve_fps": sum(r["n_frames"] for r in rows) / sum(solve_s)}
        report["runs"][name] = {
            "dir": paths.show_path(run_dir) if run_dir.is_relative_to(paths.REPO_ROOT) else run_dir.name,
            "clips": len(rows), "frames": int(sum(r["n_frames"] for r in rows)),
            "summary": summarize(rows),
            "summary_frame_weighted": summarize(rows, weight="frames"),
            "timing": {"solve_fps": summary.get("solve_fps"), "solve_s": summary.get("solve_s"),
                       "compile_s": summary.get("compile_s"), "devices": summary.get("devices")},
            "settings": {k: summary.get(k) for k in ("robot", "config", "spheres", "self_collision", "floor")},
        }
    report["eval_s"] = time.perf_counter() - t0
    (out / "eval.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=float), encoding="utf-8")
    (out / "eval.md").write_text(markdown(args.title, report), encoding="utf-8")
    print(f"wrote {paths.show_path(out / 'eval.md')} ({len(report['rows'])} rows, {report['eval_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
