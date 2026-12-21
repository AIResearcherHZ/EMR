"""Evaluate locomotion retargeting runs against their human source motions."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--run",
        action="append",
        required=True,
        help="NAME=DIR: a run directory (relative to the outputs root unless absolute)",
    )
    ap.add_argument("--out", required=True, help="output directory (relative to the outputs root unless absolute)")
    ap.add_argument("--clips", nargs="*", default=None, help="only these clips (file stems)")
    ap.add_argument("--body-models", default=None, help="folder with smplx/ (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument("--title", default="Locomotion retargeting evaluation")
    ap.add_argument(
        "--reference-dir",
        default=None,
        help="score every clip against <dir>/<source stem>.npz (relative to the data root; SMPL-X or "
        "SOMA, same frames) instead of the run's own source, e.g. a SOMA-input run against the "
        "SMPL-X conversion of the same clips",
    )
    return ap.parse_args(argv)


def _out_path(p: str) -> Path:
    from emr import paths

    path = Path(p)
    return path if path.is_absolute() else paths.OUTPUTS_DIR / path


def load_human(meta: dict, cache: dict, body_models: str | None, reference_dir: str | None = None):
    """The human motion of a result (cached by source); ``reference_dir`` swaps the source for the file of the same stem
    in that folder (format read from the file).
    """
    from emr import paths
    from emr.datasets.hoi_body import is_hoi_dataset_npz, load_hoi_body
    from emr.datasets.humanml3d import is_humanml3d_smplx_npz, load_humanml3d_smplx
    from emr.human.smplx import load_smplx_npz
    from emr.human.soma import is_soma_npz, load_soma_npz

    hm = dict(meta["human_meta"])
    if reference_dir is None and (
        hm.get("format") == "synthetic_teleop" or (hm.get("format") is None and hm.get("dataset") == "synthetic")
    ):
        import importlib.util

        frames = hm.get("frames")
        n_total = int(hm.get("num_frames", frames[1] if frames is not None else 60))
        fps = float(hm.get("fps", 60.0))
        key = ("synthetic_teleop", n_total, fps)
        if key not in cache:
            script = Path(__file__).resolve().parents[1] / "teleop" / "locomotion.py"
            spec = importlib.util.spec_from_file_location("emr_scripts_teleop_locomotion", script)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cache[key] = mod.generate_synthetic_locomotion_motion(num_frames=n_total, fps=fps)
        motion = cache[key]
        return motion.slice(*frames) if frames is not None else motion
    if hm.get("format") == "auto":
        root_dir = {"data": paths.DATA_DIR, "repo": paths.REPO_ROOT}[hm.get("source_root", "data")]
        src_p = root_dir / hm["source"]
        hm["format"] = (
            "soma_npz"
            if is_soma_npz(src_p)
            else (
                "hoi_dataset_npz"
                if is_hoi_dataset_npz(src_p)
                else ("humanml3d_smplx_npz" if is_humanml3d_smplx_npz(src_p) else "amass_npz")
            )
        )
    if reference_dir is not None:
        src = Path(reference_dir) / (Path(hm["source"]).stem + ".npz")
        ref_path = paths.resolve_data_path(src)
        hm.update(
            source=src.as_posix(),
            source_root="data",
            format=(
                "soma_npz"
                if is_soma_npz(ref_path)
                else (
                    "hoi_dataset_npz"
                    if is_hoi_dataset_npz(ref_path)
                    else ("humanml3d_smplx_npz" if is_humanml3d_smplx_npz(ref_path) else "amass_npz")
                )
            ),
        )
    if hm.get("format") not in ("amass_npz", "soma_npz", "hoi_dataset_npz", "humanml3d_smplx_npz"):
        raise NotImplementedError(f"human source format {hm.get('format')!r}")
    root = hm.get("source_root", "data")
    if root not in ("data", "repo"):
        raise KeyError(f"unknown source root {root!r}")
    source, key = (
        (paths.resolve_data_path(hm["source"]) if root == "data" else paths.REPO_ROOT / hm["source"]),
        hm["source"],
    )
    if key not in cache:
        if hm["format"] == "soma_npz":
            cache[key] = load_soma_npz(source)
        elif hm["format"] == "hoi_dataset_npz":
            cache[key] = load_hoi_body(source, model_dir=body_models)
        elif hm["format"] == "humanml3d_smplx_npz":
            cache[key] = load_humanml3d_smplx(source, model_dir=body_models)
        else:
            cache[key] = load_smplx_npz(source, model_dir=body_models)
    motion = cache[key]
    return motion.slice(*hm["frames"]) if "frames" in hm else motion


def own_limits(model, run_dir: Path, config_name: str | None, robot: str):
    """The robot limits with the locomotion config's overrides (the limits the solve used)."""
    from emr.tasks.locomotion.config import load_locomotion_config

    cfg = None
    for cand in [config_name, str(run_dir / "config.json")] if config_name else [str(run_dir / "config.json")]:
        try:
            cfg = load_locomotion_config(cand)
            break
        except FileNotFoundError:
            continue
    cfg = cfg or load_locomotion_config("smplx", robot)
    lim = model.limits.copy()
    for name, (lo, hi) in cfg.joint_limit_overrides.items():
        lim[model.joint_names.index(name)] = (lo, hi)
    return lim, cfg.path or cfg.name


def markdown(title: str, report: dict) -> str:
    from emr.eval.locomotion import SUMMARY_KEYS, fmt

    def speed(t: dict) -> str:
        return (
            "n/a"
            if t.get("solve_fps") is None
            else f"{t['solve_fps']:,.0f}" + (f" ({t['devices']} dev)" if t.get("devices") else "")
        )

    runs = list(report["runs"])
    lines = [f"# {title}", "", "| metric | " + " | ".join(runs) + " |", "|---|" + "---:|" * len(runs)]
    for k in SUMMARY_KEYS:
        lines.append(f"| {k} | " + " | ".join(fmt(report["runs"][r]["summary"].get(k), k) for r in runs) + " |")
    lines.append("| solve fps | " + " | ".join(speed(report["runs"][r]["timing"]) for r in runs) + " |")
    lines.append(
        "| clips / frames | "
        + " | ".join(f"{report['runs'][r]['clips']} / {report['runs'][r]['frames']}" for r in runs)
        + " |"
    )
    lines += [
        "",
        "## Per clip",
        "",
        "| run | clip | frames | limb deg | EE cm | foot pen >1/2/5 mm | worst foot mm | bench worst foot mm | body "
        "pen >1 mm | self-coll | bench self-coll | jerk RMS | jumps |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['run']} | {row['clip']} | {row['n_frames']} | {row['limb_err_mean_deg']:.2f} | "
            f"{100 * row['ee_err_m']:.2f} | {100 * row['foot_pen_frac']:.2f} / {100 * row['foot_pen_frac_2mm']:.2f} / "
            f"{100 * row['foot_pen_frac_5mm']:.3f}% | {1000 * row['foot_pen_max_m']:.1f} | "
            f"{1000 * row.get('bench_foot_pen_max_m', float('nan')):.1f} | {100 * row['body_pen_frac']:.2f}% | "
            f"{100 * row['self_coll_frac']:.2f}% | {100 * row.get('bench_self_coll_frac', float('nan')):.2f}% | "
            f"{row['jjerk_rms']:.0f} | {row['step_events']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from emr import paths
    from emr.eval.locomotion import evaluate_trajectory, human_reference, summarize
    from emr.eval.robot_model import MjRobotModel
    from emr.tasks.locomotion.result import load_any

    paths.use_relative_warning_paths()
    out = _out_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models, humans, report, t0 = {}, {}, {"runs": {}, "rows": [], "extra": {}}, time.perf_counter()
    for spec in args.run:
        name, _, rel = spec.partition("=")
        run_dir = _out_path(rel)
        sp = run_dir / "summary.json"
        summary = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        files = sorted(f for f in run_dir.glob("*.npz") if args.clips is None or f.stem in args.clips)
        rows, solve_s = [], []
        for f in files:
            res = load_any(f)
            solve_s.append(res.timing.get("solve_s"))
            model = models.get(res.robot) or models.setdefault(res.robot, MjRobotModel(res.robot))
            dof = (
                res.dof_pos[:, [res.joint_names.index(n) for n in model.joint_names]]
                if list(res.joint_names) != list(model.joint_names)
                else res.dof_pos
            )
            lim, cfg_name = own_limits(model, run_dir, res.meta.get("config"), res.robot)
            motion = load_human(res.meta, humans, args.body_models, args.reference_dir)
            if motion.num_frames != res.num_frames:
                raise ValueError(f"{f.name}: {res.num_frames} robot frames vs {motion.num_frames} human frames")
            row, extra = evaluate_trajectory(
                model, human_reference(motion), res.root_pos, res.root_quat, dof, res.fps, own_limits=lim
            )
            row = {"run": name, "clip": f.stem, "robot": res.robot, "n_frames": res.num_frames, **row}
            rows.append(row)
            report["extra"][f"{name}/{f.stem}"] = {
                **extra,
                "config": cfg_name,
                "spheres": res.meta.get("spheres"),
                "self_collision": res.meta.get("self_collision"),
            }
            print(
                f"{name:20s} {f.stem:26s} limb {row['limb_err_mean_deg']:5.2f} deg  EE {100 * row['ee_err_m']:5.2f} "
                f"cm  foot>1/2mm {100 * row['foot_pen_frac']:5.2f}/{100 * row['foot_pen_frac_2mm']:5.2f}%  self "
                f"{100 * row['self_coll_frac']:5.2f}%  jumps {row['step_events']}",
                flush=True,
            )
        report["rows"] += rows
        if not summary and rows and all(x is not None for x in solve_s):
            summary = {"solve_s": float(sum(solve_s)), "solve_fps": sum(r["n_frames"] for r in rows) / sum(solve_s)}
        report["runs"][name] = {
            "dir": paths.show_path(run_dir) if run_dir.is_relative_to(paths.REPO_ROOT) else run_dir.name,
            "clips": len(rows),
            "frames": int(sum(r["n_frames"] for r in rows)),
            "summary": summarize(rows),
            "summary_frame_weighted": summarize(rows, weight="frames"),
            "timing": {k: summary.get(k) for k in ("solve_fps", "solve_s", "compile_s", "devices")},
            "settings": {k: summary.get(k) for k in ("robot", "config", "spheres", "self_collision", "floor")},
        }
    report["eval_s"] = time.perf_counter() - t0
    (out / "eval.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=float), encoding="utf-8")
    (out / "eval.md").write_text(markdown(args.title, report), encoding="utf-8")
    print(f"wrote {paths.show_path(out / 'eval.md')} ({len(report['rows'])} rows, {report['eval_s']:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
