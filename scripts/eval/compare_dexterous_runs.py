"""Compare GRAB dexterous runs stored by scripts/retarget/dexterous.py in different run dirs.

Each ``--run LABEL=RUN_DIR:METHOD`` names a per-clip run dir (``<out-dir>/grab_runs<tag>``) and the
method stored in it (``contact_frax``, ``contact_surface``, ``interaction_mesh``, ...). ``RUN_DIR`` and
``--out`` are absolute, or relative to the repository when their first folder exists in it
(``outputs/grab_to_robot_hand/grab_runs``), else relative to the outputs root (``EMR_OUTPUTS_DIR``), where
``scripts/retarget/dexterous.py`` writes (``grab_to_robot_hand/grab_runs``). Only clips present in every
run are compared; a missing run dir is a usage error (exit 2), no common clip exits 1. For the whole set and
for each ``--subset NAME=FILE`` (a JSON list of clip labels, e.g.
``extreme_motion_retargeting/configs/datasets/grab_dev22.json``; the rest of the clips form
``not NAME``), the Tab. 1 rows (``eval.aggregate`` over the stored per-clip metrics), FPS (frames /
solve seconds), the fraction of frames whose per-frame solution passes the hard tests, and the
feasible-box check of the per-frame solutions ``q_<method>_raw`` (the run's robot hand's joint limits,
velocity caps).

Consistency checks between the first run and the others: the stored anchors and ``q^init``
(``q_<method>_init``) must match, so every method saw the same targets.

``--objective N``: for N clips (evenly spread over the sorted list, 0 = all) the GRAB clip is
rebuilt (cached anchors) and the Eq. 1 objective (``tasks.dexterous.costs.evaluate_costs``, torch,
float64, CPU) is evaluated along every run's per-frame trajectory with its own sequential state,
and the JAX objective of the frax solver (``tasks.dexterous.model.card_cost``) on the same poses
(objective parity); SHARPA Wave runs only. GRAB / MANO roots: ``EMR_GRAB_DIR`` / ``EMR_MANO_DIR``
(default under the data root).

Example::

    uv run python scripts/eval/compare_dexterous_runs.py \
        --run "fast=outputs/grab_to_robot_hand/grab_runs_s0:contact_frax" \
        --run "surface=outputs/grab_to_robot_hand/grab_runs_s0:contact_surface" \
        --subset dev22=extreme_motion_retargeting/configs/datasets/grab_dev22.json --objective 20 \
        --out outputs/grab_to_robot_hand/compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from extreme_motion_retargeting import params
from extreme_motion_retargeting.eval import aggregate
from extreme_motion_retargeting.eval.metrics import ClipMetrics
from extreme_motion_retargeting.paths import OUTPUTS_DIR, REPO_ROOT, resolve_repo_path, use_relative_warning_paths

ROWS = [("Contact rate (%) ↑", "contact_rate", "rate"), ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"), ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
        ("Penetration (mm) ↓", "pen_mm_tab1", "mm"), ("Correct pad (%) ↑", "correct_pad_rate", "rate")]


def resolve(p: str | Path) -> Path:
    return resolve_repo_path(p)


def resolve_dir(p: str | Path) -> Path:
    """A run dir or ``--out`` stem: as given when absolute; relative to the repository when its first folder
    exists there (the meaning before 0.1.9); else relative to the outputs root."""
    p = Path(p)
    if p.is_absolute():
        return p
    if not p.parts or (REPO_ROOT / p.parts[0]).exists():
        return REPO_ROOT / p
    return OUTPUTS_DIR / p


def run_robot(row: dict) -> str:
    """The robot hand of a stored clip: ``settings["robot"]``, else its task config's robot, else SHARPA Wave."""
    settings = row.get("settings", {})
    if settings.get("robot"):
        return str(settings["robot"])
    if settings.get("task_config"):
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

        return load_task_config(resolve_repo_path(settings["task_config"])).robot
    return "sharpa_wave"


def fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    return {"rate": f"{100 * v:.1f}", "mm": f"{v:.2f}", "fps": f"{v:.1f}", "count": f"{int(v)}",
            "pct": f"{100 * v:.2f}"}[kind]


def parse_run(spec: str) -> tuple[str, Path, str]:
    label, rest = spec.split("=", 1)
    run_dir, method = rest.rsplit(":", 1)
    return label, resolve_dir(run_dir), method


def load(run_dir: Path, method: str, clips: list[str]) -> dict:
    out = {}
    for c in clips:
        row = json.loads((run_dir / f"{c}.json").read_text(encoding="utf-8"))
        with np.load(run_dir / f"{c}.npz") as z:
            raw_key, init_key = f"q_{method}_raw", f"q_{method}_init"
            out[c] = {"row": row, "m": row["methods"][method],
                      "metrics": ClipMetrics.from_npz_dict(z, f"metrics_{method}_"),
                      "q_raw": z[raw_key] if raw_key in z else None,
                      "q_init": z[init_key] if init_key in z else None,
                      "anchors": {k: z[k] for k in z.files if k.startswith("anchors_") and z[k].dtype.kind in "biuf"}}
    return out


def box_check(q: np.ndarray, lo: np.ndarray, hi: np.ndarray, cap_t: float, cap_th: float) -> dict:
    d = np.abs(np.diff(q, axis=0))
    return {"t_step_excess_mm": float(max(0.0, (d[:, :3] - cap_t).max(initial=0.0)) * 1e3),
            "theta_step_excess_rad": float(max(0.0, (d[:, 6:] - cap_th).max(initial=0.0))),
            "limit_excess_rad": float(max(0.0, (lo - q[:, 6:]).max(), (q[:, 6:] - hi).max()))}


def objective(clip_label: str, seq: str, runs: dict, args, cache: dict) -> dict:
    """Eq. 1 (torch, float64) along every run's q_raw, and its JAX parity."""
    from extreme_motion_retargeting.datasets.grab import resolve_grab_root
    from extreme_motion_retargeting.eval.grab_bench import make_grab_clip
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.dexterous.costs import FrameTargets, evaluate_costs
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import build_pseudo_object
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup

    robots = {run_robot(r[clip_label]["row"]) for r in runs.values()}
    if robots != {"sharpa_wave"}:
        raise SystemExit(f"--objective evaluates SHARPA Wave runs only; the runs are of {sorted(robots)}")
    if "robot" not in cache:
        cache["robot"] = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
        cfg = load_task_config(params.task_config_path("dexterous", "mano", "sharpa_wave")).objective
        if args.thumb_map:
            cfg = cfg.replace(init_thumb_map=None if args.thumb_map == "synthetic" else args.thumb_map)
        cache["cfg"] = cfg
        cache["setup"] = DexterousSetup(cache["robot"], cfg)
        from extreme_motion_retargeting.tasks.dexterous.solver import FraxRetargeter

        cache["frax"] = FraxRetargeter(cache["robot"], cfg)
    robot, cfg, setup, fx = cache["robot"], cache["cfg"], cache["setup"], cache["frax"]
    run_max = next(iter(runs.values()))[clip_label]["row"].get("settings", {}).get("max_frames")
    clip = make_grab_clip(seq, resolve_grab_root(None), hand_template="subject", max_frames=run_max)
    hand, anchors = clip.hand, clip.anchors
    pads = setup.pad_anchors(hand, anchors)
    obj = build_pseudo_object(hand, anchors, cfg)
    w_obj = cfg.object_weight(obj.kind)
    apex_h, normal_h = hand.palmar_apex(), hand.pad_normals()
    axis_h = hand.region_axes()[:, setup.style_regions]
    T, F = hand.num_frames, len(robot.pad_links)
    from extreme_motion_retargeting.tasks.dexterous import solver as FS

    data = fx.frame_data(hand, anchors, obj)
    comp, _ = fx.compiled(data["cfg"], data["fr"]["obj_n"].shape[1])
    out = {}
    for label, r in runs.items():
        q = r[clip_label]["q_raw"]
        q_prev, prev_s, prev_active = None, np.full((F, 3), np.nan), np.zeros(F, bool)
        tot, pen, palm = np.zeros(T), np.zeros(T), np.zeros(T)
        for t in range(T):
            tg = FrameTargets.build(robot, cfg, c=pads["c"][t], d=pads["d"][t], force=pads["force"][t],
                                    active=pads["active"][t], u=pads["u"][t], prev_s_local=prev_s,
                                    prev_active=prev_active, apex_h=apex_h[t], normal_h=normal_h[t], axis_h=axis_h[t],
                                    q_prev=q_prev, object_fn=obj.for_frame(t), w_obj=w_obj)
            with torch.no_grad():
                ct = evaluate_costs(robot, torch.as_tensor(q[t][None]), tg, cfg)
            tot[t], pen[t], palm[t] = float(ct.total[0]), float(ct.max_penetration_mm[0]), float(ct.min_palm_gap_mm[0])
            new_s = np.full((F, 3), np.nan)
            idx = tg.pads.numpy()
            if len(idx):
                new_s[idx] = ct.s_star_local[0].numpy()
            q_prev, prev_s, prev_active = q[t], new_s, pads["active"][t].copy()
        res = {"total_sum": float(tot.sum()), "total_mean": float(tot.mean()), "frames": T,
               "hard_pass": float(np.mean((pen <= cfg.delta_max_mm) & (palm >= cfg.m_mm)))}
        js = FS.score_trajectory(fx.model, data["cfg"], data["fr"], np.asarray(q, np.float64), comp)
        res["parity_total_maxrel"] = float(np.max(np.abs(js["total"] - tot) / np.maximum(np.abs(tot), 1.0)))
        res["parity_pen_maxabs_mm"] = float(np.max(np.abs(js["max_penetration_mm"] - pen)))
        jpass = (js["max_penetration_mm"] <= cfg.delta_max_mm) & (js["palm_gap_lb_mm"] >= cfg.m_mm)
        res["parity_hard_test_agree"] = float(np.mean(jpass == ((pen <= cfg.delta_max_mm) & (palm >= cfg.m_mm))))
        out[label] = res
    return out


def main(argv: list[str] | None = None) -> None:
    use_relative_warning_paths()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR:METHOD (repeatable)")
    p.add_argument("--subset", action="append", default=[], help="NAME=FILE: JSON list of clip labels")
    p.add_argument("--objective", type=int, default=None, help="evaluate the Eq. 1 objective on N clips (0 = all)")
    p.add_argument("--thumb-map", default=None,
                   help="initializer thumb map of the runs (repo-relative; 'synthetic' = the synthetic default; "
                        "default: the task config's; only for --objective)")
    p.add_argument("--out", required=True,
                   help="output stem (writes .md and .json): absolute, repository-relative when its first folder "
                        "exists in the repository, else under the outputs root")
    args = p.parse_args(argv)
    specs = []
    for s in args.run:
        if "=" not in s or ":" not in s.split("=", 1)[1]:
            p.error(f"--run {s}: expected LABEL=RUN_DIR:METHOD")
        label, d, m = parse_run(s)
        if not d.is_dir():
            p.error(f"--run {s}: no such run dir in the repository or the outputs root (EMR_OUTPUTS_DIR)")
        specs.append((label, d, m))
    common = None
    for label, d, m in specs:
        names = {f.stem for f in d.glob("*.json")}
        names = {n for n in names if m in json.loads((d / f"{n}.json").read_text(encoding="utf-8")).get("methods", {})}
        if not names:
            print(f"run {label}: no clip of method {m} in its run dir", file=sys.stderr)
        common = names if common is None else common & names
    clips = sorted(common or [])
    if not clips:
        sys.exit("no clip is stored in every run")
    runs = {label: load(d, m, clips) for label, d, m in specs}
    labels = list(runs)
    subsets = {"all": clips}
    for s in args.subset:
        name, f = s.split("=", 1)
        members = set(json.loads(resolve(f).read_text(encoding="utf-8")))
        subsets[name] = [c for c in clips if c in members]
        subsets[f"not {name}"] = [c for c in clips if c not in members]

    # consistency of the targets
    first = runs[labels[0]]
    checks = {}
    for lab in labels[1:]:
        a_diff = max(max(float(np.abs(first[c]["anchors"][k].astype(float) - runs[lab][c]["anchors"][k].astype(float)).max())
                         for k in first[c]["anchors"]) for c in clips)
        qi = [float(np.abs(first[c]["q_init"] - runs[lab][c]["q_init"]).max()) for c in clips
              if first[c]["q_init"] is not None and runs[lab][c]["q_init"] is not None]
        checks[lab] = {"anchors_maxabs": a_diff, "q_init_maxabs": max(qi) if qi else None,
                       "q_init_clips": len(qi), "frames_equal": all(first[c]["row"]["frames"] == runs[lab][c]["row"]["frames"]
                                                                   for c in clips)}

    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig

    limits = {}  # per run: the joint limits of the run's robot hand (box check)
    for lab in labels:
        name = run_robot(runs[lab][clips[0]]["row"])
        if name not in limits:
            robot = RobotHand.from_config(name, dtype=torch.float64)
            limits[name] = (robot.q_lower.numpy(), robot.q_upper.numpy())
        limits[lab] = limits[name]
    cfg = SolverConfig()
    result: dict = {"clips": len(clips), "checks": checks, "subsets": {}}
    md = ["# GRAB comparison", "", f"{len(clips)} clips stored in every run. Runs: "
          + "; ".join(f"{lab} = `{d.relative_to(REPO_ROOT).as_posix() if d.is_relative_to(REPO_ROOT) else d.name}` "
                      f"({m})" for lab, d, m in specs) + ".", ""]
    for name, members in subsets.items():
        agg = {lab: aggregate([runs[lab][c]["metrics"] for c in members]) for lab in labels}
        extra = {}
        for lab in labels:
            frames = sum(runs[lab][c]["row"]["frames"] for c in members)
            secs = sum(runs[lab][c]["m"]["solve_seconds"] for c in members)
            # interaction_mesh runs store no feasible_frames (no hard test): their hard_pass is None
            has_feas = all("feasible_frames" in runs[lab][c]["m"] for c in members)
            feas = (sum(runs[lab][c]["m"]["feasible_frames"] * runs[lab][c]["row"]["frames"] for c in members)
                    if has_feas else None)
            boxes = [box_check(runs[lab][c]["q_raw"], *limits[lab], cfg.vel_cap_t_m, cfg.vel_cap_theta_rad)
                     for c in members if runs[lab][c]["q_raw"] is not None]
            extra[lab] = {"fps": frames / secs if secs > 0 else None, "hard_pass": feas / frames if frames and feas is not None else None,
                          "frames": frames,
                          "box_t_excess_mm": max((b["t_step_excess_mm"] for b in boxes), default=None),
                          "box_theta_excess_rad": max((b["theta_step_excess_rad"] for b in boxes), default=None),
                          "limit_excess_rad": max((b["limit_excess_rad"] for b in boxes), default=None)}
        result["subsets"][name] = {lab: {**{k: v for k, v in agg[lab].items() if k != "per_clip"}, **extra[lab]}
                                   for lab in labels}
        md += [f"## {name} ({len(members)} clips)", "", "| Metric | " + " | ".join(labels) + " |",
               "|---|" + "---:|" * len(labels)]
        for row_label, key, kind in ROWS:
            md.append(f"| {row_label} | " + " | ".join(fmt(agg[lab].get(key), kind) for lab in labels) + " |")
        md.append("| Anchor-frames | " + " | ".join(fmt(agg[lab]["n_anchor_frames"], "count") for lab in labels) + " |")
        md.append("| FPS (frames / solve s) | " + " | ".join(fmt(extra[lab]["fps"], "fps") for lab in labels) + " |")
        md.append("| Hard tests passed (% frames) | " + " | ".join(fmt(extra[lab]["hard_pass"], "pct") for lab in labels)
                  + " |")
        md.append("| Box: max t-step excess (mm) / theta-step excess (rad) / limit excess (rad) | "
                  + " | ".join("–" if extra[lab]["box_t_excess_mm"] is None else
                               f"{extra[lab]['box_t_excess_mm']:.1e} / {extra[lab]['box_theta_excess_rad']:.1e} / "
                               f"{extra[lab]['limit_excess_rad']:.1e}" for lab in labels) + " |")
        md.append("")
    md += ["## Consistency of the targets", "", f"Against {labels[0]}:", ""]
    for lab, c in checks.items():
        qi = "–" if c["q_init_maxabs"] is None else f"{c['q_init_maxabs']:.2e}"
        md.append(f"* {lab}: anchors max |diff| {c['anchors_maxabs']:.2e}, q_init max |diff| {qi} "
                  f"({c['q_init_clips']} clips), frame counts equal: {c['frames_equal']}")
    md.append("")
    if args.objective is not None:
        sel = clips if args.objective in (0, None) or args.objective >= len(clips) else \
            [clips[i] for i in np.linspace(0, len(clips) - 1, args.objective).round().astype(int)]
        cache: dict = {}
        per = {}
        for i, c in enumerate(sel):
            seq = first[c]["row"]["sequence"]
            per[c] = objective(c, seq, runs, args, cache)
            print(f"objective {i + 1}/{len(sel)} {c}: "
                  + "  ".join(f"{lab} {per[c][lab]['total_mean']:.1f}" for lab in labels), flush=True)
        result["objective"] = per
        md += ["## Eq. 1 along the per-frame solutions", "",
               f"{len(sel)} clips; evaluate_costs (torch, float64, CPU) with each trajectory's own sequential state.",
               "", "| Subset | " + " | ".join(f"{lab} mean Eq. 1 / frame" for lab in labels)
               + " | " + " | ".join(f"{lab} below {labels[0]} (% clips)" for lab in labels[1:]) + " |",
               "|---|" + "---:|" * (2 * len(labels) - 1)]
        for name, members in subsets.items():
            ms = [c for c in members if c in per]
            if not ms:
                continue
            means = [sum(per[c][lab]["total_sum"] for c in ms) / sum(per[c][lab]["frames"] for c in ms) for lab in labels]
            wins = [np.mean([per[c][lab]["total_sum"] < per[c][labels[0]]["total_sum"] for c in ms]) for lab in labels[1:]]
            md.append(f"| {name} ({len(ms)}) | " + " | ".join(f"{m:.1f}" for m in means) + " | "
                      + " | ".join(f"{100 * w:.0f}" for w in wins) + " |")
        if any("parity_total_maxrel" in per[c][labels[0]] for c in per):
            md += ["", "Objective parity, JAX (tasks.dexterous.model.card_cost) vs torch (tasks.dexterous.costs) on the same poses, worst over "
                   "frames and clips:", ""]
            for lab in labels:
                pt = max(per[c][lab]["parity_total_maxrel"] for c in per)
                pp = max(per[c][lab]["parity_pen_maxabs_mm"] for c in per)
                ag = min(per[c][lab]["parity_hard_test_agree"] for c in per)
                md.append(f"* on {lab} poses: total max rel diff {pt:.1e}, max penetration max |diff| {pp:.1e} mm, "
                          f"hard-test verdict agreement (worst clip) {100 * ag:.2f}%")
        md.append("")
    out = resolve_dir(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
