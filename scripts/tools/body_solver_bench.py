"""Benchmark of the two-stage HOI body solver (:class:`~extreme_motion_retargeting.tasks.hoi.body_solver.BodySolver`).

``time``: the body solver alone on a clip set (the hand plans solved once beforehand), pinned to one core with
one thread: per pass its solve time (``solve_s`` = prep + sweep + refine + projection + object) and per-stage
µs/frame, after untimed warm-up passes::

    python scripts/tools/body_solver_bench.py time --robot unitree_g1_sharpa_wave --clips hoi_smoke6 --core 6

``eval``: ``two_stage`` with ``BodySolver`` overrides (``--set``, any :data:`BODY_DEFAULTS` key too), run through
``profile_hoi.py`` (its arguments after ``--``)::

    python scripts/tools/body_solver_bench.py eval -- --clips hoi_smoke6 --core 6 --baseline B0.json --enforce-budget
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _profile_hoi() -> Any:
    spec = importlib.util.spec_from_file_location("emr_profile_hoi", HERE / "profile_hoi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _overrides(items: list[str]) -> dict[str, Any]:
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("time", "eval"))
    ap.add_argument("--robot", default="unitree_g1_sharpa_wave")
    ap.add_argument("--clips", nargs="+", default=["hoi_smoke6"])
    ap.add_argument("--object-parts", default=os.environ.get("EMR_GRAB_PARTS_DIR"))
    ap.add_argument("--arctic-parts", default=os.environ.get("EMR_ARCTIC_PARTS_DIR"))
    ap.add_argument("--humoto-parts", default=os.environ.get("EMR_HUMOTO_PARTS_DIR"))
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="body-solver settings (JSON values)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--core", default="auto", help="core to pin ('auto': least busy P-core, 'none')")
    ap.add_argument("--jax-cache-dir", default="auto")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None, help="time mode: JSON report path")
    return ap.parse_args(argv), rest


def install(overrides: dict[str, Any]) -> None:
    """Make every ``BodySolver`` take ``overrides`` on top of its settings."""
    from extreme_motion_retargeting.tasks.hoi import body_solver as bs_mod

    if not overrides:
        return
    orig_init = bs_mod.BodySolver.__init__

    def patched_init(self: Any, robot: str = "unitree_g1_sharpa_wave", cfg: dict[str, Any] | None = None) -> None:
        orig_init(self, robot, {**(cfg or {}), **overrides})

    bs_mod.BodySolver.__init__ = patched_init


def run_time(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from extreme_motion_retargeting.datasets.hoi_clips import expand, load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.body_solver import BodySolver
    from extreme_motion_retargeting.tasks.hoi.object_stage import moved, place_object
    from extreme_motion_retargeting.tasks.hoi.two_stage import TwoStagePipeline

    clips = [load_hoi_clip(e, max_frames=args.max_frames) for e in expand(args.clips)]
    base_cfg = {"object_parts": args.object_parts,
                "object_parts_arctic": args.arctic_parts, "object_parts_humoto": args.humoto_parts}
    pipe = TwoStagePipeline(args.robot, base_cfg)
    pipe._setup()
    prepared = []
    for clip in clips:
        scene, params = pipe.scene_map(clip)
        placed = moved(clip.part_poses(), place_object(clip, scene))
        plan = pipe.hands.solve(clip, scene)
        prepared.append((clip, scene, params, plan, placed))
    pipe.hands.release_programs()
    solver = BodySolver(args.robot, {**base_cfg, **_overrides(args.set)})
    frames = sum(c.num_frames for c in clips)

    def one_pass(label: str) -> dict[str, Any]:
        rows = []
        w0, c0 = time.perf_counter(), time.process_time()
        for clip, scene, params, plan, placed in prepared:
            w, c = time.perf_counter(), time.process_time()
            res = solver.solve(clip, scene, params, plan, placed)
            rows.append({"clip": clip.name, "frames": int(clip.num_frames), **res.timing,
                         "wall_s": time.perf_counter() - w, "cpu_s": time.process_time() - c})
        out = {
            "label": label,
            "solve_s": sum(r["solve_s"] for r in rows),
            "prep_s": sum(r["prep_s"] for r in rows),
            "sweep_s": sum(r["sweep_s"] for r in rows),
            "refine_s": sum(r["refine_s"] for r in rows),
            "projection_s": sum(r["projection_s"] for r in rows),
            "wall_s": time.perf_counter() - w0,
            "cpu_s": time.process_time() - c0,
            "clips": rows,
        }
        out["sweep_us_per_frame"] = 1e6 * out["sweep_s"] / max(frames, 1)
        out["refine_us_per_frame"] = 1e6 * out["refine_s"] / max(frames, 1)
        out["projection_us_per_frame"] = 1e6 * out["projection_s"] / max(frames, 1)
        out["cpu_residency_pct"] = 100.0 * out["cpu_s"] / max(out["wall_s"], 1e-9)
        print(
            f"[body_solver_bench] {label}: solve {out['solve_s']:.3f} s "
            f"(prep {out['prep_s']:.3f}s, sweep {out['sweep_us_per_frame']:.0f} us/fr, "
            f"refine {out['refine_us_per_frame']:.0f} us/fr, proj {out['projection_us_per_frame']:.0f} us/fr), "
            f"cpu {out['cpu_s']:.3f} s ({out['cpu_residency_pct']:.0f}% residency)",
            flush=True,
        )
        return out

    for i in range(max(args.warmup, 0)):
        one_pass(f"warmup-{i}")
    passes = [one_pass(f"repeat-{i}") for i in range(max(args.repeats, 1))]
    med = sorted(passes, key=lambda p: p["solve_s"])[len(passes) // 2]
    report = {
        "robot": args.robot,
        "clips": args.clips,
        "frames": frames,
        "settings": _overrides(args.set),
        "median_solve_s": statistics.median(p["solve_s"] for p in passes),
        "median_prep_s": statistics.median(p["prep_s"] for p in passes),
        "median_sweep_s": statistics.median(p["sweep_s"] for p in passes),
        "median_refine_s": statistics.median(p["refine_s"] for p in passes),
        "median_projection_s": statistics.median(p["projection_s"] for p in passes),
        "sweep_us_per_frame": statistics.median(p["sweep_us_per_frame"] for p in passes),
        "refine_us_per_frame": statistics.median(p["refine_us_per_frame"] for p in passes),
        "projection_us_per_frame": statistics.median(p["projection_us_per_frame"] for p in passes),
        "median_wall_s": statistics.median(p["wall_s"] for p in passes),
        "median_cpu_s": statistics.median(p["cpu_s"] for p in passes),
        "median_cpu_residency_pct": statistics.median(p["cpu_residency_pct"] for p in passes),
        "median_pass": med,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args, rest = parse_args(argv)
    ph = _profile_hoi()
    env = dict(ph.THREAD_ENV)
    cache = ph._resolve_jax_cache_dir(args.jax_cache_dir)
    if cache is not None:
        env.update(JAX_COMPILATION_CACHE_DIR=cache, JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
    if os.environ.get(ph.WORKER_SENTINEL) != "1" and any(os.environ.get(k) != v for k, v in env.items() if k != "XLA_FLAGS"):
        import subprocess

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        return subprocess.call([sys.executable, __file__, *raw_argv], env={**os.environ, **env, ph.WORKER_SENTINEL: "1"})
    if args.mode == "eval":
        install(_overrides(args.set))
        extra = ["--robot", args.robot, "--method", "two_stage", "--no-reexec"]
        for flag, val in (("--object-parts", args.object_parts), ("--arctic-parts", args.arctic_parts),
                          ("--humoto-parts", args.humoto_parts)):
            if val and flag not in rest:
                extra += [flag, val]
        if "--clips" not in rest:
            extra += ["--clips", *args.clips]
        return ph.main([*rest, *extra])
    core = ph.resolve_core(args.core)
    if core is not None:
        from extreme_motion_retargeting._platform import pin_process_to_cores

        pin_process_to_cores([core])
    run_time(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
