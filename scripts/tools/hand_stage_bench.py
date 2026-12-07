"""Benchmark of the two-stage HOI hand stage (:class:`~extreme_motion_retargeting.tasks.hoi.hand_stage.HandStage`).

``time``: the hand stage alone on a clip set, pinned to one core with one thread: per pass its solve time (the
plan's ``solve_s``), CPU and wall seconds, after untimed warm-up passes (compilation)::

    python scripts/tools/hand_stage_bench.py time --robot unitree_g1_sharpa_wave --clips hoi_smoke6 --core 5

``eval``: ``hand_first`` with its floating hands taken from the hand stage, through ``profile_hoi.py`` (its
arguments after ``--``; its report, metrics and ``--baseline`` budget check)::

    python scripts/tools/hand_stage_bench.py eval --set topology_stride=1 -- --clips hoi_smoke6 --core 5 \\
        --baseline B0.json --enforce-budget

``--set KEY=VALUE`` (JSON values) overrides hand-stage settings in both modes. The convex parts come from
``$EMR_GRAB_PARTS_DIR`` / ``$EMR_ARCTIC_PARTS_DIR`` / ``$EMR_HUMOTO_PARTS_DIR`` (or the flags).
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
from types import SimpleNamespace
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
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="hand-stage settings (JSON values)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--core", default="auto", help="core to pin ('auto': least busy P-core, 'none')")
    ap.add_argument("--jax-cache-dir", default="auto")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None, help="time mode: JSON report path")
    return ap.parse_args(argv), rest


def install(overrides: dict[str, Any]) -> None:
    """``HOIPipeline.floating_hands`` replaced by the hand stage's floating hands (its plan's per-side solve
    time as the stage-2 time)."""
    import numpy as np

    from extreme_motion_retargeting.solvers.block_programs import map_count
    from extreme_motion_retargeting.tasks.hoi.hand_stage import SIDES, HandStage
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap

    def floating_hands(self: Any, clip: Any) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, Any]]:
        hs = self.__dict__.get("_hand_stage")
        if hs is None:
            hs = self._hand_stage = HandStage(self.robot, {**self.config, **overrides})
        plan = hs.solve(clip, SceneMap())
        d = plan.diagnostics
        self._last_floating = {s: SimpleNamespace(part_index=plan.part[:, k], palm_in_part=plan.palm_in_part[:, k])
                               for k, s in enumerate(SIDES)}
        left = float(d["left_solve_s"] + d["left_plan_s"])
        timing = {"right_hand_solve_s": float(plan.solve_s) - left, "left_hand_solve_s": left,
                  "right_hand_compile_s": float(d["compile_s"]), "left_hand_compile_s": 0.0}
        maps = map_count()
        if maps is None or maps > self.body._compiled.map_budget:
            hs.release_programs()
        return {s: hs.last_q[s] for s in SIDES}, timing, {f"hand_stage_{k}": v for k, v in d.items()}

    HOIPipeline.floating_hands = floating_hands


def run_time(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    from extreme_motion_retargeting.datasets.hoi_clips import expand, load_hoi_clip
    from extreme_motion_retargeting.tasks.hoi.hand_stage import HandStage
    from extreme_motion_retargeting.tasks.hoi.scene import SceneMap

    clips = [load_hoi_clip(e, max_frames=args.max_frames) for e in expand(args.clips)]
    cfg = {"object_parts": args.object_parts, "object_parts_arctic": args.arctic_parts,
           "object_parts_humoto": args.humoto_parts, **_overrides(args.set)}
    hs = HandStage(args.robot, cfg)
    frames = sum(c.num_frames for c in clips)

    def one_pass(label: str) -> dict[str, Any]:
        rows = []
        w0, c0 = time.perf_counter(), time.process_time()
        for clip in clips:
            w, c = time.perf_counter(), time.process_time()
            plan = hs.solve(clip, SceneMap())
            rows.append({"clip": clip.name, "frames": int(clip.num_frames), "solve_s": float(plan.solve_s),
                         "wall_s": time.perf_counter() - w, "cpu_s": time.process_time() - c,
                         "diagnostics": {k: v for k, v in plan.diagnostics.items() if not isinstance(v, dict)}})
        out = {"label": label, "solve_s": sum(r["solve_s"] for r in rows), "wall_s": time.perf_counter() - w0,
               "cpu_s": time.process_time() - c0, "clips": rows}
        out["cpu_residency_pct"] = 100.0 * out["cpu_s"] / max(out["wall_s"], 1e-9)
        print(f"[hand_stage_bench] {label}: solve {out['solve_s']:.3f} s ({frames / out['solve_s']:.0f} FPS), "
              f"wall {out['wall_s']:.3f} s, cpu {out['cpu_s']:.3f} s ({out['cpu_residency_pct']:.0f}% residency)",
              flush=True)
        return out

    for i in range(max(args.warmup, 0)):
        one_pass(f"warmup-{i}")
    passes = [one_pass(f"repeat-{i}") for i in range(max(args.repeats, 1))]
    med = sorted(passes, key=lambda p: p["solve_s"])[len(passes) // 2]
    report = {"robot": args.robot, "clips": args.clips, "frames": frames, "settings": _overrides(args.set),
              "median_solve_s": statistics.median(p["solve_s"] for p in passes),
              "median_wall_s": statistics.median(p["wall_s"] for p in passes),
              "median_cpu_s": statistics.median(p["cpu_s"] for p in passes),
              "median_cpu_residency_pct": statistics.median(p["cpu_residency_pct"] for p in passes),
              "passes": [{k: p[k] for k in ("label", "solve_s", "wall_s", "cpu_s", "cpu_residency_pct")} for p in passes],
              "median_pass": med}
    for c in med["clips"]:
        d = c["diagnostics"]
        print(f"  {c['clip']:32s} {c['frames']:4d} fr  solve {c['solve_s']:.3f} s  wall {c['wall_s']:.3f} s  "
              + "  ".join(f"{s[0].upper()}: {'idle' if d.get(f'{s}_idle') else str(d.get(f'{s}_solved_frames')) + '+' + str(d.get(f'{s}_resolved_frames'))}"
                          for s in ("right", "left")))
    print(f"[hand_stage_bench] median: solve {report['median_solve_s']:.3f} s, cpu {report['median_cpu_s']:.3f} s, "
          f"wall {report['median_wall_s']:.3f} s", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    args, rest = parse_args(argv)
    ph = _profile_hoi()
    if args.mode == "eval":
        install(_overrides(args.set))
        extra = ["--robot", args.robot, "--no-reexec"]
        for flag, val in (("--object-parts", args.object_parts), ("--arctic-parts", args.arctic_parts),
                          ("--humoto-parts", args.humoto_parts)):
            if val and flag not in rest:
                extra += [flag, val]
        if "--clips" not in rest:
            extra += ["--clips", *args.clips]
        return ph.main([*rest, *extra])
    core = ph.resolve_core(args.core)
    env = dict(ph.THREAD_ENV)
    cache = ph._resolve_jax_cache_dir(args.jax_cache_dir)
    if cache is not None:
        env.update(JAX_COMPILATION_CACHE_DIR=cache, JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
    if os.environ.get(ph.WORKER_SENTINEL) != "1" and any(os.environ.get(k) != v for k, v in env.items() if k != "XLA_FLAGS"):
        import subprocess

        argv = list(sys.argv[1:] if argv is None else argv)
        if core is not None:
            argv += ["--core", str(core)]
        return subprocess.call([sys.executable, __file__, *argv], env={**os.environ, **env, ph.WORKER_SENTINEL: "1"})
    if core is not None:
        from extreme_motion_retargeting._platform import pin_process_to_cores

        pin_process_to_cores([core])
    run_time(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
