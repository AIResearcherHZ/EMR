"""Single-core profiling and metric-budget harness for HOI retargeting."""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

FULL_TARGET, AT_LIMIT_DEG, MIN_SIDE_FRAMES, WORKER_SENTINEL = 0.999, 1.0, 5, "_EMR_HOI_PROFILE_PINNED"
STAGE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("scene_solve_s", "scene"),
    ("right_hand_solve_s", "R-hand"),
    ("left_hand_solve_s", "L-hand"),
    ("hand_solve_s", "hands"),
    ("body_prep_s", "body_prep"),
    ("topology_body_solve_s", "topo_body"),
    ("body_solve_s", "body_solve"),
    ("refit_solve_s", "refit"),
    ("feedback_solve_s", "feedback"),
)
THREAD_ENV: dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_X64": "1",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
}
CORE_METRIC_SPECS: tuple[tuple[str, str, float], ...] = (
    ("hands_contact2_p3", "higher", 0.0),
    ("hands_contact5_p2", "higher", 0.0),
    ("hands_f1_5", "higher", 0.0),
    ("hands_within10", "higher", 0.0),
    ("hands_within5", "higher", 0.0),
    ("bimanual_sync", "higher", 0.0),
    ("hands_false_contact", "lower", 0.25),
    ("hands_near_within10", "higher", 0.0),
    ("hands_far_false_contact", "lower", 0.25),
    ("head_near_absdiff_median", "lower", 0.5),
    ("hands_wrist_rot_obj", "lower", 0.25),
    ("hands_wrist_pos_obj", "lower", 0.25),
    ("obj_place_pos_mean", "lower", 0.5),
    ("obj_place_rot_mean", "lower", 0.25),
    ("obj_body_frame_err", "lower", 0.5),
    ("hands_palm_rot_vs_floating_contact", "lower", 0.15),
    ("hands_palm_pos_vs_floating_contact", "lower", 0.15),
    ("hands_e_dir", "lower", 0.25),
    ("hands_e_key", "lower", 0.25),
    ("hands_e_dist", "lower", 0.25),
    ("dir_torso", "lower", 0.25),
    ("dir_upper_arm", "lower", 0.25),
    ("dir_forearm", "lower", 0.25),
    ("dir_thigh", "lower", 0.25),
    ("dir_shank", "lower", 0.25),
    ("dir_limb_mean", "lower", 0.15),
    ("feet_pos_err", "lower", 0.1),
    ("pelvis_height_err", "lower", 0.5),
    ("head_up_err", "lower", 0.25),
    ("hands_obj_max_median", "lower", 0.15),
    ("hands_obj_max@worst", "lower", 0.15),
    ("hands_obj_p99", "lower", 0.15),
    ("hands_obj_pct_gt2", "lower", 0.25),
    ("hands_eq18_median", "lower", 0.15),
    ("body_obj_max@worst", "lower", 0.25),
    ("floor_max@worst", "lower", 0.25),
    ("table_max@worst", "lower", 0.25),
    ("self_body_max@worst", "lower", 0.15),
    ("hand_body_max@worst", "lower", 0.15),
    ("hand_hand_max@worst", "lower", 0.15),
    ("hands_finger_self_pct_gt2", "lower", 0.25),
    ("foot_slide_speed", "lower", 0.05),
    ("foot_float", "lower", 0.05),
    ("acc_rms", "lower", 0.05),
    ("acc_p99", "lower", 0.15),
    ("pelvis_acc_rms", "lower", 0.02),
    ("jerk_rms", "lower", 1.0),
    ("hands_wrist_ang_acc", "lower", 0.25),
    ("hands_finger_acc_rms", "lower", 0.25),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        (
            "--clips",
            dict(nargs="+", default=["hoi_smoke6"], help="clip lists (hoi_smoke6, hoi_small17, ...) and / or clip ids"),
        ),
        (
            "--method",
            dict(
                default="hand_first",
                help=(
                    "registered HOI method: hand_first (default), hand_first_fast, two_stage (alias arch_b), decoupled"
                ),
            ),
        ),
        ("--robot", dict(default="unitree_g1_sharpa_wave")),
        (
            "--object-parts",
            dict(
                default=os.environ.get("EMR_GRAB_PARTS_DIR"), help="GRAB convex parts folder (or $EMR_GRAB_PARTS_DIR)"
            ),
        ),
        (
            "--arctic-parts",
            dict(
                default=os.environ.get("EMR_ARCTIC_PARTS_DIR"),
                help="ARCTIC convex parts folder (or $EMR_ARCTIC_PARTS_DIR)",
            ),
        ),
        (
            "--humoto-parts",
            dict(
                default=os.environ.get("EMR_HUMOTO_PARTS_DIR"),
                help="HUMOTO convex parts folder (or $EMR_HUMOTO_PARTS_DIR)",
            ),
        ),
        ("--set", dict(nargs="*", default=[], metavar="KEY=VALUE", help="method setting overrides (JSON values)")),
        ("--max-frames", dict(type=int, default=None, help="keep first N frames per clip (smoke checks)")),
        ("--hand-template", dict(default="auto", choices=("auto", "subject", "mean"))),
        (
            "--core",
            dict(
                default="auto", help="CPU core index to pin (e.g. 2), 'auto' for least-busy P-core on Linux, or 'none'"
            ),
        ),
        (
            "--jax-cache-dir",
            dict(
                default="auto",
                help="JAX persistent cache dir ('auto' = worktree-local outputs/.jax_cache to avoid lock contention)",
            ),
        ),
        ("--no-reexec", dict(action="store_true", help="run in current process without thread-env re-exec")),
        ("--warmup", dict(type=int, default=1, help="untimed warmup passes over the clip set (default: 1)")),
        ("--repeats", dict(type=int, default=3, help="steady-state timed passes over the clip set (default: 3)")),
        (
            "--deep-profile",
            dict(
                action=argparse.BooleanOptionalAction,
                default=True,
                help="collect fine-grained sub-stage timings (default: True)",
            ),
        ),
        (
            "--verify-hooks",
            dict(
                action="store_true",
                help="verify bit-identical outputs between instrumented and uninstrumented runs on clip 0",
            ),
        ),
        (
            "--eval",
            dict(
                action=argparse.BooleanOptionalAction,
                default=True,
                help="score retargeted trajectories with eval/hoi.py (default: True)",
            ),
        ),
        ("--no-f1", dict(action="store_true", help="skip F1@5 during eval for quick iteration")),
        (
            "--wrist-bound",
            dict(
                action=argparse.BooleanOptionalAction,
                default=True,
                help="report the wrist-bound diagnostic of the results with palm targets (default: True)",
            ),
        ),
        (
            "--out",
            dict(
                default=None, help="output report stem (relative to outputs/ unless inside repo; writes .json and .md)"
            ),
        ),
        ("--save-results", dict(action="store_true", help="also write <out>_runs/<clip>.npz/.json")),
        ("--baseline", dict(default=None, help="baseline profile .json to compare speed and <= 5%% budget against")),
        ("--budget-pct", dict(type=float, default=5.0, help="allowed core-metric degradation %% (default: 5.0)")),
        ("--enforce-budget", dict(action="store_true", help="exit 1 if any hard gate or core-metric budget fails")),
    ):
        ap.add_argument(flag, **kw)
    return ap.parse_args(argv)


def _cpu_max_khz(core: int) -> int:
    try:
        return int(
            Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq").read_text(encoding="utf-8").strip()
        )
    except OSError:
        return 0


def _online_cpus() -> list[int]:
    try:
        cpus: list[int] = []
        for part in filter(None, Path("/sys/devices/system/cpu/online").read_text(encoding="utf-8").strip().split(",")):
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
        if cpus:
            return cpus
    except (OSError, ValueError):
        pass
    return list(range(os.cpu_count() or 1))


def _p_cores() -> list[int]:
    online = _online_cpus()
    freqs = {c: _cpu_max_khz(c) for c in online}
    peak = max(freqs.values(), default=0)
    return ([c for c in online if freqs[c] >= int(0.97 * peak)] or online) if peak > 0 else online


def _sample_core_busy_pct(duration_s: float = 0.25) -> dict[int, float]:
    stat_path = Path("/proc/stat")
    if not stat_path.is_file():
        return {}

    def read() -> dict[int, tuple[int, int]]:
        out: dict[int, tuple[int, int]] = {}
        for line in stat_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                parts = line.split()
                vals = [int(x) for x in parts[1:]]
                out[int(parts[0][3:])] = (vals[3] + vals[4], sum(vals))
        return out

    a = read()
    time.sleep(max(duration_s, 0.05))
    b = read()
    return {c: 100.0 * (1.0 - (b[c][0] - i0) / max(b[c][1] - t0, 1)) for c, (i0, t0) in a.items() if c in b}


def resolve_core(spec: str) -> int | None:
    text = str(spec).strip().lower()
    if text in ("none", "", "off"):
        return None
    if text != "auto":
        return int(text)
    if sys.platform != "linux":
        return None
    allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set(_online_cpus())
    candidates, busy = [c for c in _p_cores() if c in allowed] or sorted(allowed), _sample_core_busy_pct(0.25)
    return min(candidates, key=lambda c: (busy.get(c, 100.0), c)) if busy else candidates[0]


def ensure_pinned_single_thread(args: argparse.Namespace) -> int | None:
    """Re-exec with single-thread BLAS/XLA env vars if needed, then pin CPU affinity."""
    core, target_env, jspec = resolve_core(args.core), dict(THREAD_ENV), str(args.jax_cache_dir).strip()
    if jspec.lower() not in ("none", "off", "", "shared"):
        repo_root = Path(__file__).resolve().parents[2]
        out_root = Path(os.environ.get("EMR_OUTPUTS_DIR", repo_root / "outputs"))
        cdir = (
            (out_root if out_root.is_absolute() else repo_root / out_root) / ".jax_cache"
            if jspec.lower() == "auto"
            else Path(jspec).resolve()
        )
        cdir.mkdir(parents=True, exist_ok=True)
        target_env.update(JAX_COMPILATION_CACHE_DIR=str(cdir), JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
    if (
        not args.no_reexec
        and os.environ.get(WORKER_SENTINEL) != "1"
        and any(os.environ.get(k) != v for k, v in target_env.items() if k != "XLA_FLAGS")
    ):
        argv = list(sys.argv[1:])
        if core is not None:
            if "--core" not in argv and not any(a.startswith("--core=") for a in argv):
                argv += ["--core", str(core)]
            else:
                out_argv, skip = [], False
                for a in argv:
                    out_argv.append(str(core) if skip else (f"--core={core}" if a.startswith("--core=") else a))
                    skip = a == "--core"
                argv = out_argv
        raise SystemExit(
            subprocess.call([sys.executable, __file__, *argv], env={**os.environ, **target_env, WORKER_SENTINEL: "1"})
        )
    for k, v in target_env.items():
        os.environ.setdefault(k, v)
    if core is not None:
        from extreme_motion_retargeting._platform import pin_process_to_cores

        pin_process_to_cores([core])
    return core


def parse_method_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = {
        key: str(Path(val).resolve())
        for attr, key in (
            ("object_parts", "object_parts"),
            ("arctic_parts", "object_parts_arctic"),
            ("humoto_parts", "object_parts_humoto"),
        )
        if (val := getattr(args, attr, None)) is not None
    }
    literals = {"True": True, "False": False, "None": None}
    for kv in args.set:
        k, _, v = kv.partition("=")
        if v in literals:
            cfg[k] = literals[v]
        else:
            try:
                cfg[k] = json.loads(v)
            except json.JSONDecodeError:
                cfg[k] = v
    return cfg


def reset_clip_runtime_caches(clip: Any) -> None:
    """Clear per-clip caches attached to ``ObjectPart.__dict__`` during a previous ``retarget`` call."""
    for part in getattr(clip, "parts", ()):
        for key in ("_hull_points", "_vertex_tree", "_head_hull"):
            part.__dict__.pop(key, None)


class SubstageRecorder:
    """Zero-mutation wall-clock and CPU-time accumulator for ``HOIPipeline`` sub-stages."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.wall_s, self.cpu_s, self.calls, self.counters = (
            defaultdict(float),
            defaultdict(float),
            defaultdict(int),
            defaultdict(float),
        )

    @contextlib.contextmanager
    def section(self, name: str):
        w0, c0 = time.perf_counter(), time.process_time()
        try:
            yield
        finally:
            self.wall_s[name] += time.perf_counter() - w0
            self.cpu_s[name] += time.process_time() - c0
            self.calls[name] += 1

    def add_span(self, name: str, wall: float, cpu: float = 0.0, calls: int = 1) -> None:
        self.wall_s[name] += float(wall)
        self.cpu_s[name] += float(cpu)
        self.calls[name] += int(calls)

    def snapshot(self) -> dict[str, Any]:
        return {
            "wall_s": dict(self.wall_s),
            "cpu_s": dict(self.cpu_s),
            "calls": dict(self.calls),
            "counters": dict(self.counters),
        }


@contextlib.contextmanager
def _wrap_attrs(pairs: list[tuple[Any, str, str]], rec: SubstageRecorder):
    patches: list[tuple[Any, str, Any]] = []
    for obj, attr, name in pairs:
        if hasattr(obj, attr):
            orig = getattr(obj, attr)
            patches.append((obj, attr, orig))

            def make(fn, tag):
                @functools.wraps(fn)
                def wrapped(*a, **kw):
                    with rec.section(tag):
                        return fn(*a, **kw)

                return wrapped

            setattr(obj, attr, make(orig, name))
    try:
        yield
    finally:
        for obj, attr, orig in reversed(patches):
            setattr(obj, attr, orig)


def instrumenter(method: Any, rec: SubstageRecorder) -> Any:
    """The deep-profile hooks of a method instance: ``hand_first``'s sub-stages, ``two_stage``'s stages, or none."""
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.two_stage import TwoStagePipeline

    if isinstance(method, HOIPipeline):
        method._setup()
        return _wrap_attrs(
            [
                (method, "floating_hands", "s2.floating_hands_total"),
                (method, "_build_stage3_targets", "s3_prep.build_targets_total"),
                (method, "_apply_topology_and_head_turn", "s3_topo.total"),
                (method, "_apply_head_relation", "s3_head.total"),
                (method, "feedback", "s4.feedback"),
            ],
            rec,
        )
    if isinstance(method, TwoStagePipeline):
        from extreme_motion_retargeting.tasks.hoi import two_stage as ts_mod

        method._setup()
        return _wrap_attrs(
            [
                (method, "scene_map", "b1.scene_map"),
                (ts_mod, "place_object", "b1.place_object"),
                (method.hands, "solve", "b2.hand_stage"),
                (method, "_release_hand_programs", "b2.release_programs"),
                (method.body, "solve", "b3.body_total"),
                (method, "_refit", "b4.refit_total"),
                (method.hands, "refit", "b4.refit"),
                (ts_mod, "plan_floating_q", "b5.floating_reference"),
            ],
            rec,
        )
    return contextlib.nullcontext()


def wrist_bound(results: list[Any], clips: list[Any], mj: Any, hoi_cfg: Any) -> dict[str, Any] | None:
    """Wrist-bound diagnostic on the hand-frames whose palm target is fully object-relative (``extra_palm_blend`` >=
    0.999; a side with fewer than 5 such frames in a clip is left out):
    """
    import numpy as np

    lim, m = {n: mj.limits[i] for i, n in enumerate(mj.joint_names)}, mj.model
    tot, dev_all, per_clip = {"hand_frames": 0, "outside": 0, "at_limit": 0}, [], {}
    for res, clip in zip(results, clips, strict=True):
        if "palm_target" not in res.extra or "palm_blend" not in res.extra:
            continue
        col, q = [res.joint_names.index(n) for n in mj.joint_names], np.asarray(res.q, dtype=np.float64)
        elbow, Re = {s: m.body(f"{s}_elbow_link").id for s in ("right", "left")}, np.zeros((len(q), 2, 3, 3))
        for t in range(len(q)):
            mj.set_qpos(q[t, :3], q[t, 3:7], q[t, 7:][col])
            for k, side in enumerate(("right", "left")):
                Re[t, k] = mj.data.xmat[elbow[side]].reshape(3, 3)
        tgt, blend, body = np.asarray(res.extra["palm_target"]), np.asarray(res.extra["palm_blend"]), clip.body
        c, dev_c = {"hand_frames": 0, "outside": 0, "at_limit": 0}, []
        for k, side in enumerate(("right", "left")):
            sel = blend[:, k] >= FULL_TARGET
            if sel.sum() < MIN_SIDE_FRAMES:
                continue
            req = np.einsum(
                "tji,tjk->tik",
                Re[:, k],
                np.einsum("tij,kj->tik", tgt[:, k, :3, :3], hoi_cfg.mount_transform(side)[:3, :3]),
            )
            box = {
                "pitch": np.arcsin(np.clip(req[..., 0, 2], -1.0, 1.0)),
                "yaw": np.arctan2(-req[..., 0, 1], req[..., 0, 0]),
            }
            out, at = np.zeros(len(q), dtype=bool), np.zeros(len(q), dtype=bool)
            for j in ("pitch", "yaw"):
                name = f"{side}_wrist_{j}_joint"
                lo, hi = lim[name]
                out |= (box[j] < lo) | (box[j] > hi)
                qa = q[:, 7 + res.joint_names.index(name)]
                at |= (np.abs(qa - lo) < np.radians(AT_LIMIT_DEG)) | (np.abs(qa - hi) < np.radians(AT_LIMIT_DEG))
            fh = body.positions[:, body.index(f"{side}_wrist")] - body.positions[:, body.index(f"{side}_elbow")]
            fh /= np.linalg.norm(fh, axis=1, keepdims=True)
            c["hand_frames"] += int(sel.sum())
            c["outside"] += int(out[sel].sum())
            c["at_limit"] += int(at[sel].sum())
            dev_c.append(np.degrees(np.arccos(np.clip(np.einsum("ti,ti->t", Re[:, k, :, 0], fh)[sel], -1.0, 1.0))))
        for key in tot:
            tot[key] += c[key]
        dev_all += dev_c
        n = max(c["hand_frames"], 1)
        per_clip[res.clip] = {
            "hand_frames": c["hand_frames"],
            "outside_box_pct": 100.0 * c["outside"] / n,
            "at_limit_pct": 100.0 * c["at_limit"] / n,
            "forearm_dev_deg": float(np.concatenate(dev_c).mean()) if dev_c else None,
        }
    if not per_clip:
        return None
    n = max(tot["hand_frames"], 1)
    return {
        "hand_frames": tot["hand_frames"],
        "outside_box_pct": 100.0 * tot["outside"] / n,
        "at_limit_pct": 100.0 * tot["at_limit"] / n,
        "forearm_dev_deg": float(np.concatenate(dev_all).mean()) if dev_all else None,
        "per_clip": per_clip,
    }


def compare_against_baseline(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    timing_agg: dict[str, Any],
    baseline_data: dict[str, Any],
    budget_pct: float,
) -> dict[str, Any]:
    """Check hard gates and <= ``budget_pct``% core-metric budget against a baseline report."""
    base_sum, base_rows, base_time, tol = (
        baseline_data["eval"]["summary"],
        {r["clip"]: r for r in baseline_data["eval"]["per_clip"]},
        baseline_data["timing"],
        float(budget_pct) / 100.0,
    )
    gate_regressions = [
        {"clip": r["clip"], "gate": g, "baseline": True, "candidate": False}
        for r in rows
        if r["clip"] in base_rows
        for g, ok in (r.get("gates") or {}).items()
        if (base_rows[r["clip"]].get("gates") or {}).get(g) is True and ok is False
    ]
    gate_regressions += [
        {"clip": "ALL", "gate": zk, "baseline": 0, "candidate": summary.get(zk)}
        for zk in ("limit_viol_frames", "jump_frames", "obj_rest_moved_frames", "floor_frames_gt10")
        if base_sum.get(zk) == 0 and summary.get(zk) not in (0, None)
    ]
    metric_checks, failed_metrics = [], []
    for key, direction, abs_floor in CORE_METRIC_SPECS:
        bval, cval = base_sum.get(key), summary.get(key)
        if bval is None or cval is None:
            metric_checks.append(
                {
                    "key": key,
                    "direction": direction,
                    "baseline": bval,
                    "candidate": cval,
                    "rel_deg_pct": None,
                    "bound": None,
                    "passed": True,
                }
            )
            continue
        b, c = float(bval), float(cval)
        if direction == "higher":
            bound, rel_deg, passed = (1.0 - tol) * b, 100.0 * (b - c) / max(abs(b), 1e-9), c >= (1.0 - tol) * b - 1e-9
        else:
            bound = max((1.0 + tol) * b, b + abs_floor)
            rel_deg, passed = (
                (100.0 * (c - b) / max(abs(b), 1e-9) if abs(b) > 1e-9 else (0.0 if c <= abs_floor else 100.0)),
                c <= bound + 1e-9,
            )
        if not passed:
            failed_metrics.append(key)
        metric_checks.append(
            {
                "key": key,
                "direction": direction,
                "baseline": b,
                "candidate": c,
                "abs_delta": c - b,
                "rel_deg_pct": rel_deg,
                "bound": bound,
                "passed": passed,
            }
        )

    def spd(bk: str, ck: str) -> float | None:
        return base_time.get(bk, base_time["median_wall_s"]) / timing_agg[ck] if timing_agg[ck] > 0 else None

    return {
        "passed": not gate_regressions and not failed_metrics,
        "budget_pct": float(budget_pct),
        "solve_speedup_x": spd("median_solve_s", "median_solve_s"),
        "wall_speedup_x": spd("median_wall_s", "median_wall_s"),
        "cpu_speedup_x": spd("median_cpu_s", "median_cpu_s"),
        "gate_regressions": gate_regressions,
        "failed_metrics": failed_metrics,
        "metric_checks": metric_checks,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    env, tm = report["environment"], report["timing"]
    n_fr, stages = (
        max(tm["total_frames"], 1),
        [(k, lb) for k, lb in STAGE_COLUMNS if any(k in c["stage_s"] for c in report["per_clip_timing"])],
    )
    lines = [
        f"# HOI Single-Core Profile: `{report['method']}` on `{report['robot']}`",
        "",
        f"- **CPU**: {env['cpu_model']} | **Core**: `{env['pinned_core']}` ({env['core_tier']}) | **Residency**: "
        f"`{tm['median_cpu_residency_pct']:.1f}%`",
        f"- **Clips**: `{len(report['clips'])}` (`{tm['total_frames']}` frames) | **Solve**: "
        f"`{tm['median_solve_s']:.3f}s` (`{tm['median_solve_fps']:.2f} FPS`) | **Wall**: `{tm['median_wall_s']:.3f}s`",
        "",
        "## Per-Clip Breakdown",
        "",
        "| Clip | Frames | Tags | solve_s | solve FPS | wall_s | cpu_s | " + " | ".join(lb for _, lb in stages) + " |",
        "|---|---:|---|---:|---:|---:|---:|" + "---:|" * len(stages),
        *[
            f"| `{c['clip']}` | {c['frames']} | {','.join(c['tags'][:3])} | {c['solve_s']:.3f} | {c['solve_fps']:.1f} "
            f"| {c['wall_s']:.3f} | {c['cpu_s']:.3f} | "
            + " | ".join(f"{c['stage_s'].get(k, 0.0):.3f}" for k, _ in stages)
            + " |"
            for c in report["per_clip_timing"]
        ],
    ]
    if sub := report.get("substages"):
        lines += [
            "",
            "## Sub-Stages",
            "",
            "| Sub-stage | Calls | Wall (s) | CPU (s) | ms / frame |",
            "|---|---:|---:|---:|---:|",
            *[
                f"| `{n}` | {sub['calls'].get(n, 0)} | {sub['wall_s'][n]:.3f} | {sub['cpu_s'].get(n, 0.0):.3f} | "
                f"{1e3 * sub['wall_s'][n] / n_fr:.2f} |"
                for n in sorted(sub["wall_s"])
            ],
        ]
    if wb := report.get("wrist_bound"):
        base, cols = (
            report.get("baseline_wrist_bound"),
            ("hand_frames", "outside_box_pct", "at_limit_pct", "forearm_dev_deg"),
        )

        def cell(v: Any) -> str:
            return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))

        lines += [
            "",
            "## Wrist-Bound Diagnostic (palm blend >= 0.999)",
            "",
            "| Clip | Hand-frames | Target outside wrist box (%) | Wrist at a limit (%) | Forearm vs human (deg) |",
            "|---|---:|---:|---:|---:|",
            *[f"| `{name}` | " + " | ".join(cell(row[k]) for k in cols) + " |" for name, row in wb["per_clip"].items()],
            "| **all** | " + " | ".join(cell(wb[k]) for k in cols) + " |",
        ]
        if base:
            lines.append("| baseline, all | " + " | ".join(cell(base.get(k)) for k in cols) + " |")
    if report.get("eval"):
        lines += ["", "## Evaluation (`eval/hoi.py`)", "", report["eval"]["markdown_table"].strip()]
    if cmp := report.get("comparison"):
        lines += [
            "",
            f"## Budget Comparison vs Baseline ({'PASS' if cmp['passed'] else 'FAIL'}, <= {cmp['budget_pct']:.1f}%)",
            f"- **Speedup (`solve_s`)**: `{cmp['solve_speedup_x']:.2f}x` | **Gate regressions**: "
            f"`{len(cmp['gate_regressions'])}` | **Failed**: `{cmp['failed_metrics']}`",
        ]
    return "\n".join(lines) + "\n"


def resolve_output_stem(out_arg: str) -> Path:
    from extreme_motion_retargeting import paths

    p = Path(out_arg)
    p = p.with_suffix("") if p.suffix in (".json", ".md") else p
    return (
        p
        if p.is_absolute()
        else (paths.REPO_ROOT / p if (p.parts and p.parts[0] == "outputs") else paths.OUTPUTS_DIR / p)
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    pinned_core = ensure_pinned_single_thread(args)
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting._platform import peak_rss_gb
    from extreme_motion_retargeting.datasets.hoi_clips import expand, load_hoi_clip
    from extreme_motion_retargeting.eval.hoi import (
        build_context,
        evaluate_result,
        load_metrics_config,
        markdown_table,
        per_clip_table,
        summarize,
        to_jsonable,
    )
    from extreme_motion_retargeting.solvers.block_programs import map_count, map_limit
    from extreme_motion_retargeting.tasks.hoi import HOIRetargeter
    from extreme_motion_retargeting.tasks.hoi.floating import PARTS_SETTINGS

    paths.use_relative_warning_paths()
    loadavg_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    core_tier = (
        "unpinned"
        if pinned_core is None
        else ("P-core" if pinned_core in (set(_p_cores()) if sys.platform == "linux" else set()) else "E-core")
    )
    if not (entries := expand(args.clips)):
        raise ValueError(f"no clips matched {args.clips!r}")
    cfg, t_load0, loaded_clips = parse_method_config(args), time.perf_counter(), []
    for e in entries:
        tc0 = time.perf_counter()
        clip = load_hoi_clip(e, hand_template=args.hand_template, max_frames=args.max_frames)
        clip.meta.setdefault(
            "input",
            {
                k: clip.meta.get(k)
                for k in (
                    "clip_id",
                    "dataset",
                    "sequence",
                    "source_frames",
                    "hand_template",
                    "object",
                    "intent",
                    "tags",
                )
            },
        )
        loaded_clips.append((e, clip, time.perf_counter() - tc0))
    total_load_s, total_frames, t_setup0 = (
        time.perf_counter() - t_load0,
        sum(c.num_frames for _, c, _ in loaded_clips),
        time.perf_counter(),
    )
    rt = HOIRetargeter(args.robot, config=cfg, method=args.method)
    if hasattr(rt.method, "_setup"):
        rt.method._setup()
    setup_s = time.perf_counter() - t_setup0

    def run_pass(label: str, deep: bool) -> dict[str, Any]:
        rec, results, clip_rows, maps_peak = SubstageRecorder(), [], [], map_count() or 0
        w_p0, c_p0 = time.perf_counter(), time.process_time()
        with instrumenter(rt.method, rec) if deep else contextlib.nullcontext():
            for e, clip, load_s in loaded_clips:
                reset_clip_runtime_caches(clip)
                mb, w0, c0 = map_count() or 0, time.perf_counter(), time.process_time()
                res = rt.retarget(clip)
                ws, cs, ma = time.perf_counter() - w0, time.process_time() - c0, map_count() or 0
                maps_peak = max(maps_peak, mb, ma)
                res.meta["input"], res.meta["max_frames"] = dict(clip.meta["input"]), args.max_frames
                results.append(res)
                tm = dict(res.timing)
                clip_rows.append(
                    {
                        "clip": e.name,
                        "clip_id": e.id,
                        "frames": int(clip.num_frames),
                        "tags": list(clip.tags),
                        "load_s": float(load_s),
                        "solve_s": float(tm["solve_s"]),
                        "solve_fps": float(clip.num_frames / tm["solve_s"]) if tm["solve_s"] > 0 else 0.0,
                        "compile_s": float(tm.get("compile_s", 0.0)),
                        "wall_s": float(ws),
                        "cpu_s": float(cs),
                        "cpu_residency_pct": 100.0 * cs / max(ws, 1e-9),
                        "maps_before": int(mb),
                        "maps_after": int(ma),
                        "stage_s": {k: float(v) for k, v in tm.items() if isinstance(v, (int, float))},
                        "diagnostics": to_jsonable(res.diagnostics),
                    }
                )
        pw, pc = time.perf_counter() - w_p0, time.process_time() - c_p0
        return {
            "label": label,
            "solve_s": sum(r["solve_s"] for r in clip_rows),
            "compile_s": sum(r["compile_s"] for r in clip_rows),
            "wall_s": pw,
            "cpu_s": pc,
            "cpu_residency_pct": 100.0 * pc / max(pw, 1e-9),
            "peak_maps": maps_peak,
            "clips": clip_rows,
            "substages": rec.snapshot() if deep else None,
            "results": results,
        }

    warmup_info = None
    for wi in range(max(int(args.warmup), 0)):
        wp = run_pass(f"warmup-{wi}", False)
        if wi == 0:
            warmup_info = {k: wp[k] for k in ("solve_s", "compile_s", "wall_s", "cpu_s", "peak_maps")}
    repeats = max(int(args.repeats), 1)
    timed_passes = [run_pass(f"repeat-{ri}", bool(args.deep_profile)) for ri in range(repeats)]
    med_idx = sorted(range(repeats), key=lambda i: (timed_passes[i]["solve_s"], i))[repeats // 2]
    med_pass = timed_passes[med_idx]
    final_results = med_pass["results"]
    sl, wl, cl = (
        [p["solve_s"] for p in timed_passes],
        [p["wall_s"] for p in timed_passes],
        [p["cpu_s"] for p in timed_passes],
    )
    ms, mw, mc = float(statistics.median(sl)), float(statistics.median(wl)), float(statistics.median(cl))
    timing_agg = {
        "total_frames": int(total_frames),
        "setup_s": float(setup_s),
        "load_s": float(total_load_s),
        "median_solve_s": ms,
        "min_solve_s": float(min(sl)),
        "max_solve_s": float(max(sl)),
        "median_solve_fps": float(total_frames / ms) if ms > 0 else 0.0,
        "median_wall_s": mw,
        "min_wall_s": float(min(wl)),
        "max_wall_s": float(max(wl)),
        "median_wall_fps": float(total_frames / mw) if mw > 0 else 0.0,
        "median_cpu_s": mc,
        "min_cpu_s": float(min(cl)),
        "max_cpu_s": float(max(cl)),
        "median_cpu_fps": float(total_frames / mc) if mc > 0 else 0.0,
        "median_steady_compile_s": float(statistics.median([p["compile_s"] for p in timed_passes])),
        "median_cpu_residency_pct": float(statistics.median([p["cpu_residency_pct"] for p in timed_passes])),
    }
    eval_payload, ctx = None, None
    if args.eval:
        t_ev0, mcfg, ctx = (
            time.perf_counter(),
            load_metrics_config(),
            build_context(args.robot, mj=getattr(rt.method, "_mj", None)),
        )
        eval_rows = [
            evaluate_result(
                res,
                clip,
                ctx,
                f1=not args.no_f1,
                config=mcfg,
                floating_ref={
                    s: res.extra[f"floating_q_{s}"] for s in ("right", "left") if f"floating_q_{s}" in res.extra
                }
                or None,
            )
            for (_, clip, _), res in zip(loaded_clips, final_results, strict=True)
        ]
        summ = summarize(eval_rows, mcfg)
        eval_payload = {
            "eval_s": float(time.perf_counter() - t_ev0),
            "summary": to_jsonable(summ),
            "per_clip": to_jsonable(eval_rows),
            "markdown_table": markdown_table({args.method: summ}, f"{args.method} ({len(eval_rows)} clips)", mcfg)
            + "\n"
            + per_clip_table({args.method: eval_rows}, [e.name for e, _, _ in loaded_clips], mcfg),
        }
    wrist = None
    if args.wrist_bound:
        from extreme_motion_retargeting.eval.robot_model import MjRobotModel
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

        wrist = wrist_bound(
            final_results,
            [c for _, c, _ in loaded_clips],
            ctx.mj if ctx is not None else MjRobotModel(args.robot),
            HOIRobotConfig.load(args.robot),
        )
    clean_settings = {
        **{k: v for k, v in cfg.items() if k not in PARTS_SETTINGS},
        **{
            f"{pk}_name": Path(cfg[pk]).name
            for pk in ("object_parts", "object_parts_arctic", "object_parts_humoto")
            if cfg.get(pk) is not None
        },
    }
    comparison, base_data = None, {}
    if args.baseline:
        if eval_payload is None:
            raise ValueError("--baseline requires --eval")
        base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        comparison = compare_against_baseline(
            eval_payload["summary"], eval_payload["per_clip"], timing_agg, base_data, args.budget_pct
        )
    cpu_model = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").is_file():
        cpu_model = next(
            (
                ln.split(":", 1)[1].strip()
                for ln in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines()
                if "model name" in ln.lower()
            ),
            cpu_model,
        )
    report = to_jsonable(
        {
            "schema": "emr_hoi_profile_v1",
            "robot": args.robot,
            "method": args.method,
            "settings": clean_settings,
            "clips": [e.id for e, _, _ in loaded_clips],
            "max_frames": args.max_frames,
            "warmup_passes": int(args.warmup),
            "repeats": repeats,
            "median_repeat_index": int(med_idx),
            "error_count": 0,
            "work_count_clips": len(final_results),
            "work_count_frames": int(total_frames),
            "work_checksum": float(sum(float(np.linalg.norm(r.q)) for r in final_results)),
            "environment": {
                "platform": sys.platform,
                "python": platform.python_version(),
                "cpu_model": cpu_model,
                "cpu_count": os.cpu_count(),
                "pinned_core": pinned_core,
                "core_tier": core_tier,
                "loadavg_start": [round(x, 2) for x in loadavg_start],
                "loadavg_end": [round(x, 2) for x in (os.getloadavg() if hasattr(os, "getloadavg") else [])],
                "peak_rss_gb": peak_rss_gb(),
                "peak_maps": int(max(p["peak_maps"] for p in timed_passes)),
                "map_limit": int(map_limit() or 0),
            },
            "warmup": warmup_info,
            "timing": timing_agg,
            "per_clip_timing": med_pass["clips"],
            "substages": med_pass["substages"],
            "eval": eval_payload,
            "wrist_bound": wrist,
            "baseline_wrist_bound": base_data.get("wrist_bound"),
            "comparison": comparison,
        }
    )
    paths.check_relative(report["settings"], "settings")
    md_text = format_markdown_report(report)
    print("\n" + md_text, flush=True)
    if args.out:
        stem = resolve_output_stem(args.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        stem.with_suffix(".md").write_text(md_text, encoding="utf-8")
        if args.save_results:
            for res in final_results:
                res.save(stem.parent / f"{stem.name}_runs")
    return 1 if (args.enforce_budget and comparison is not None and not comparison["passed"]) else 0


if __name__ == "__main__":
    sys.exit(main())
