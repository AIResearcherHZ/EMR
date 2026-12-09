"""Compare GRAB dexterous runs stored by scripts/retarget/dexterous.py in different run dirs."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from extreme_motion_retargeting.paths import OUTPUTS_DIR, REPO_ROOT, resolve_repo_path, use_relative_warning_paths

ROWS = [
    ("Contact rate (%) ↑", "contact_rate", "rate"),
    ("Correct region (%) ↑", "correct_region_rate", "rate"),
    ("In-cone (%) ↑", "in_cone_rate", "rate"),
    ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
    ("Penetration (mm) ↓", "pen_mm_tab1", "mm"),
    ("Correct pad (%) ↑", "correct_pad_rate", "rate"),
]


def resolve_dir(p: str | Path) -> Path:
    """A run dir or ``--out`` stem: as given when absolute; relative to the repository when its first folder exists
    there (the meaning before 0.1.9); else relative to the outputs root.
    """
    p = Path(p)
    return (
        p
        if p.is_absolute()
        else ((REPO_ROOT / p) if (not p.parts or (REPO_ROOT / p.parts[0]).exists()) else (OUTPUTS_DIR / p))
    )


def run_robot(row: dict) -> str:
    """The robot hand of a stored clip: ``settings["robot"]``, else its task config's robot, else SHARPA Wave."""
    settings = row.get("settings", {})
    if settings.get("robot"):
        return str(settings["robot"])
    if settings.get("task_config"):
        from extreme_motion_retargeting.tasks.dexterous.config import load_task_config

        return load_task_config(resolve_repo_path(settings["task_config"])).robot
    return "sharpa_wave"


def fmt(v, kind: str) -> str:
    return (
        "–"
        if (v is None or (isinstance(v, float) and not math.isfinite(v)))
        else {
            "rate": f"{100 * v:.1f}",
            "mm": f"{v:.2f}",
            "fps": f"{v:.1f}",
            "count": f"{int(v)}",
            "pct": f"{100 * v:.2f}",
        }[kind]
    )


def parse_run(spec: str) -> tuple[str, Path, str]:
    label, rest = spec.split("=", 1)
    run_dir, method = rest.rsplit(":", 1)
    return label, resolve_dir(run_dir), method


def load(run_dir: Path, method: str, clips: list[str]) -> dict:
    import numpy as np
    from extreme_motion_retargeting.eval.metrics import ClipMetrics

    out = {}
    for c in clips:
        row = json.loads((run_dir / f"{c}.json").read_text(encoding="utf-8"))
        with np.load(run_dir / f"{c}.npz") as z:
            rk, ik = f"q_{method}_raw", f"q_{method}_init"
            out[c] = {
                "row": row,
                "m": row["methods"][method],
                "metrics": ClipMetrics.from_npz_dict(z, f"metrics_{method}_"),
                "q_raw": z[rk] if rk in z else None,
                "q_init": z[ik] if ik in z else None,
                "anchors": {k: z[k] for k in z.files if k.startswith("anchors_") and z[k].dtype.kind in "biuf"},
            }
    return out


def box_check(q, lo, hi, cap_t: float, cap_th: float) -> dict:
    import numpy as np

    d = np.abs(np.diff(q, axis=0))
    return {
        "t_step_excess_mm": float(max(0.0, (d[:, :3] - cap_t).max(initial=0.0)) * 1e3),
        "theta_step_excess_rad": float(max(0.0, (d[:, 6:] - cap_th).max(initial=0.0))),
        "limit_excess_rad": float(max(0.0, (lo - q[:, 6:]).max(), (q[:, 6:] - hi).max())),
    }


def objective(clip_label: str, seq: str, runs: dict, args, cache: dict) -> dict:
    """Eq. 1 (torch, float64) along every run's q_raw, and its JAX parity."""
    import numpy as np
    import torch
    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.datasets.grab import resolve_grab_root
    from extreme_motion_retargeting.eval.grab_bench import make_grab_clip
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous import solver as FS
    from extreme_motion_retargeting.tasks.dexterous.config import load_task_config
    from extreme_motion_retargeting.tasks.dexterous.costs import FrameTargets, evaluate_costs
    from extreme_motion_retargeting.tasks.dexterous.pseudo_object import build_pseudo_object
    from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup
    from extreme_motion_retargeting.tasks.dexterous.solver import FraxRetargeter

    robots = {run_robot(r[clip_label]["row"]) for r in runs.values()}
    if robots != {"sharpa_wave"}:
        raise SystemExit(f"--objective evaluates SHARPA Wave runs only; the runs are of {sorted(robots)}")
    if "robot" not in cache:
        cache["robot"] = RobotHand.from_config("sharpa_wave", dtype=torch.float64)
        cfg = load_task_config(params.task_config_path("dexterous", "mano", "sharpa_wave")).objective
        if args.thumb_map:
            cfg = cfg.replace(init_thumb_map=None if args.thumb_map == "synthetic" else args.thumb_map)
        cache["cfg"], cache["setup"], cache["frax"] = (
            cfg,
            DexterousSetup(cache["robot"], cfg),
            FraxRetargeter(cache["robot"], cfg),
        )
    robot, cfg, setup, fx = cache["robot"], cache["cfg"], cache["setup"], cache["frax"]
    run_max = next(iter(runs.values()))[clip_label]["row"].get("settings", {}).get("max_frames")
    clip = make_grab_clip(seq, resolve_grab_root(None), hand_template="subject", max_frames=run_max)
    hand, anchors = clip.hand, clip.anchors
    pads, obj = setup.pad_anchors(hand, anchors), build_pseudo_object(hand, anchors, cfg)
    w_obj = cfg.object_weight(obj.kind)
    apex_h, normal_h, axis_h = hand.palmar_apex(), hand.pad_normals(), hand.region_axes()[:, setup.style_regions]
    T, F = hand.num_frames, len(robot.pad_links)
    data = fx.frame_data(hand, anchors, obj)
    comp, _ = fx.compiled(data["cfg"], data["fr"]["obj_n"].shape[1])
    out = {}
    for label, r in runs.items():
        q = r[clip_label]["q_raw"]
        q_prev, prev_s, prev_active = None, np.full((F, 3), np.nan), np.zeros(F, bool)
        tot, pen, palm = np.zeros(T), np.zeros(T), np.zeros(T)
        for t in range(T):
            tg = FrameTargets.build(
                robot,
                cfg,
                c=pads["c"][t],
                d=pads["d"][t],
                force=pads["force"][t],
                active=pads["active"][t],
                u=pads["u"][t],
                prev_s_local=prev_s,
                prev_active=prev_active,
                apex_h=apex_h[t],
                normal_h=normal_h[t],
                axis_h=axis_h[t],
                q_prev=q_prev,
                object_fn=obj.for_frame(t),
                w_obj=w_obj,
            )
            with torch.no_grad():
                ct = evaluate_costs(robot, torch.as_tensor(q[t][None]), tg, cfg)
            tot[t], pen[t], palm[t] = float(ct.total[0]), float(ct.max_penetration_mm[0]), float(ct.min_palm_gap_mm[0])
            new_s, idx = np.full((F, 3), np.nan), tg.pads.numpy()
            if len(idx):
                new_s[idx] = ct.s_star_local[0].numpy()
            q_prev, prev_s, prev_active = q[t], new_s, pads["active"][t].copy()
        js = FS.score_trajectory(fx.model, data["cfg"], data["fr"], np.asarray(q, np.float64), comp)
        tpass = (pen <= cfg.delta_max_mm) & (palm >= cfg.m_mm)
        jpass = (js["max_penetration_mm"] <= cfg.delta_max_mm) & (js["palm_gap_lb_mm"] >= cfg.m_mm)
        out[label] = {
            "total_sum": float(tot.sum()),
            "total_mean": float(tot.mean()),
            "frames": T,
            "hard_pass": float(np.mean(tpass)),
            "parity_total_maxrel": float(np.max(np.abs(js["total"] - tot) / np.maximum(np.abs(tot), 1.0))),
            "parity_pen_maxabs_mm": float(np.max(np.abs(js["max_penetration_mm"] - pen))),
            "parity_hard_test_agree": float(np.mean(jpass == tpass)),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    use_relative_warning_paths()
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--run", dict(action="append", required=True, help="LABEL=RUN_DIR:METHOD (repeatable)")),
        ("--subset", dict(action="append", default=[], help="NAME=FILE: JSON list of clip labels")),
        ("--objective", dict(type=int, default=None, help="evaluate the Eq. 1 objective on N clips (0 = all)")),
        (
            "--thumb-map",
            dict(
                default=None,
                help="initializer thumb map of the runs (repo-relative; 'synthetic' = the synthetic default; "
                "default: the task config's; only for --objective)",
            ),
        ),
        (
            "--out",
            dict(
                required=True,
                help="output stem (writes .md and .json): absolute, repository-relative when its first folder "
                "exists in the repository, else under the outputs root",
            ),
        ),
    ):
        p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    specs = []
    for s in args.run:
        if "=" not in s or ":" not in s.split("=", 1)[1]:
            p.error(f"--run {s}: expected LABEL=RUN_DIR:METHOD")
        label, d, m = parse_run(s)
        if not d.is_dir():
            p.error(f"--run {s}: no such run dir in the repository or the outputs root (EMR_OUTPUTS_DIR)")
        specs.append((label, d, m))
    import numpy as np
    import torch
    from extreme_motion_retargeting.eval import aggregate
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig

    common = None
    for label, d, m in specs:
        names = {
            f.stem
            for f in d.glob("*.json")
            if m in json.loads((d / f"{f.stem}.json").read_text(encoding="utf-8")).get("methods", {})
        }
        if not names:
            print(f"run {label}: no clip of method {m} in its run dir", file=sys.stderr)
        common = names if common is None else common & names
    clips = sorted(common or [])
    if not clips:
        sys.exit("no clip is stored in every run")
    runs = {label: load(d, m, clips) for label, d, m in specs}
    labels, subsets = list(runs), {"all": clips}
    for s in args.subset:
        name, f = s.split("=", 1)
        members = set(json.loads(resolve_repo_path(f).read_text(encoding="utf-8")))
        subsets[name], subsets[f"not {name}"] = (
            [c for c in clips if c in members],
            [c for c in clips if c not in members],
        )
    first, checks = runs[labels[0]], {}
    for lab in labels[1:]:
        a_diff = max(
            max(
                float(np.abs(first[c]["anchors"][k].astype(float) - runs[lab][c]["anchors"][k].astype(float)).max())
                for k in first[c]["anchors"]
            )
            for c in clips
        )
        qi = [
            float(np.abs(first[c]["q_init"] - runs[lab][c]["q_init"]).max())
            for c in clips
            if first[c]["q_init"] is not None and runs[lab][c]["q_init"] is not None
        ]
        checks[lab] = {
            "anchors_maxabs": a_diff,
            "q_init_maxabs": max(qi) if qi else None,
            "q_init_clips": len(qi),
            "frames_equal": all(first[c]["row"]["frames"] == runs[lab][c]["row"]["frames"] for c in clips),
        }
    limits: dict = {}
    for lab in labels:
        name = run_robot(runs[lab][clips[0]]["row"])
        if name not in limits:
            robot = RobotHand.from_config(name, dtype=torch.float64)
            limits[name] = (robot.q_lower.numpy(), robot.q_upper.numpy())
        limits[lab] = limits[name]
    cfg, result = SolverConfig(), {"clips": len(clips), "checks": checks, "subsets": {}}
    md = [
        "# GRAB comparison",
        "",
        f"{len(clips)} clips stored in every run. Runs: "
        + "; ".join(
            f"{lab} = `{d.relative_to(REPO_ROOT).as_posix() if d.is_relative_to(REPO_ROOT) else d.name}` ({m})"
            for lab, d, m in specs
        )
        + ".",
        "",
    ]
    for name, members in subsets.items():
        agg, extra = {lab: aggregate([runs[lab][c]["metrics"] for c in members]) for lab in labels}, {}
        for lab in labels:
            frames, secs = (
                sum(runs[lab][c]["row"]["frames"] for c in members),
                sum(runs[lab][c]["m"]["solve_seconds"] for c in members),
            )
            feas = (
                sum(runs[lab][c]["m"]["feasible_frames"] * runs[lab][c]["row"]["frames"] for c in members)
                if all("feasible_frames" in runs[lab][c]["m"] for c in members)
                else None
            )
            boxes = [
                box_check(runs[lab][c]["q_raw"], *limits[lab], cfg.vel_cap_t_m, cfg.vel_cap_theta_rad)
                for c in members
                if runs[lab][c]["q_raw"] is not None
            ]
            extra[lab] = {
                "fps": frames / secs if secs > 0 else None,
                "hard_pass": feas / frames if frames and feas is not None else None,
                "frames": frames,
                "box_t_excess_mm": max((b["t_step_excess_mm"] for b in boxes), default=None),
                "box_theta_excess_rad": max((b["theta_step_excess_rad"] for b in boxes), default=None),
                "limit_excess_rad": max((b["limit_excess_rad"] for b in boxes), default=None),
            }
        result["subsets"][name] = {
            lab: {**{k: v for k, v in agg[lab].items() if k != "per_clip"}, **extra[lab]} for lab in labels
        }
        md += [
            f"## {name} ({len(members)} clips)",
            "",
            "| Metric | " + " | ".join(labels) + " |",
            "|---|" + "---:|" * len(labels),
            *(f"| {rl} | " + " | ".join(fmt(agg[lab].get(k), kd) for lab in labels) + " |" for rl, k, kd in ROWS),
            "| Anchor-frames | " + " | ".join(fmt(agg[lab]["n_anchor_frames"], "count") for lab in labels) + " |",
            "| FPS (frames / solve s) | " + " | ".join(fmt(extra[lab]["fps"], "fps") for lab in labels) + " |",
            "| Hard tests passed (% frames) | "
            + " | ".join(fmt(extra[lab]["hard_pass"], "pct") for lab in labels)
            + " |",
            "| Box: max t-step excess (mm) / theta-step excess (rad) / limit excess (rad) | "
            + " | ".join(
                "–"
                if extra[lab]["box_t_excess_mm"] is None
                else (
                    f"{extra[lab]['box_t_excess_mm']:.1e} / {extra[lab]['box_theta_excess_rad']:.1e} / "
                    f"{extra[lab]['limit_excess_rad']:.1e}"
                )
                for lab in labels
            )
            + " |",
            "",
        ]
    md += [
        "## Consistency of the targets",
        "",
        f"Against {labels[0]}:",
        "",
        *(
            f"* {lab}: anchors max |diff| {c['anchors_maxabs']:.2e}, q_init max |diff| "
            f"{'–' if (qv := c['q_init_maxabs']) is None else f'{qv:.2e}'} ({c['q_init_clips']} clips), frame counts "
            f"equal: {c['frames_equal']}"
            for lab, c in checks.items()
        ),
        "",
    ]
    if args.objective is not None:
        sel = (
            clips
            if args.objective in (0, None) or args.objective >= len(clips)
            else [clips[i] for i in np.linspace(0, len(clips) - 1, args.objective).round().astype(int)]
        )
        cache: dict = {}
        result["objective"] = per = {c: objective(c, first[c]["row"]["sequence"], runs, args, cache) for c in sel}
        md += [
            "## Eq. 1 along the per-frame solutions",
            "",
            "| Subset | "
            + " | ".join(f"{lab} mean Eq. 1 / frame" for lab in labels)
            + " | "
            + " | ".join(f"{lab} below {labels[0]} (% clips)" for lab in labels[1:])
            + " |",
            "|---|" + "---:|" * (2 * len(labels) - 1),
        ]
        for name, members in subsets.items():
            if ms := [c for c in members if c in per]:
                means = [
                    sum(per[c][lab]["total_sum"] for c in ms) / sum(per[c][lab]["frames"] for c in ms) for lab in labels
                ]
                wins = [
                    np.mean([per[c][lab]["total_sum"] < per[c][labels[0]]["total_sum"] for c in ms])
                    for lab in labels[1:]
                ]
                md.append(
                    f"| {name} ({len(ms)}) | "
                    + " | ".join(f"{m:.1f}" for m in means)
                    + " | "
                    + " | ".join(f"{100 * w:.0f}" for w in wins)
                    + " |"
                )
        md.append("")
    out = resolve_dir(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
