"""Single-core profiling, sub-stage flame breakdown and metric-budget harness for HOI retargeting.

Pins execution to one CPU core with single-threaded OpenMP / OpenBLAS / MKL / XLA (re-executing this
script before importing NumPy, SciPy, PyTorch or JAX when thread variables are unset), warms up
compiled JAX programs across the requested clips so cold compilation is separated from steady-state
execution, records wall-clock and process-CPU times across ``--repeats`` passes, instruments every
stage and sub-stage of ``hand_first`` (and the stages of ``two_stage``) without mutating results, scores
trajectories with :mod:`extreme_motion_retargeting.eval.hoi`, reports the wrist-bound diagnostic
(:func:`wrist_bound`: palm targets outside the wrist pitch / yaw box given the achieved forearm, wrists at a
limit, forearm deviation from the human's), and optionally verifies the ``<= 5%`` core-metric degradation
budget and hard gates against a saved baseline report.

Examples::

    uv run python scripts/tools/profile_hoi.py --clips hoi_smoke6 \\
        --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS \\
        --core auto --warmup 1 --repeats 3 --out hoi/profile/baseline_smoke6

    uv run python scripts/tools/profile_hoi.py --clips hoi_smoke6 \\
        --object-parts $GRAB_PARTS --arctic-parts $ARCTIC_PARTS \\
        --method hand_first --set smooth_iters=2 \\
        --baseline outputs/hoi/profile/baseline_smoke6.json --enforce-budget

    uv run python scripts/tools/profile_hoi.py --method two_stage --robot unitree_h2_sharpa_wave \\
        --clips hoi_h2_batch8 --object-parts $GRAB_PARTS --core auto --warmup 1 --repeats 1 \\
        --baseline outputs/hoi/profile/h2_batch8_hand_first.json --out hoi/profile/h2_batch8_two_stage
"""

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

FULL_TARGET = 0.999  # palm blend of frames whose palm target is fully object-relative
AT_LIMIT_DEG = 1.0
MIN_SIDE_FRAMES = 5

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

WORKER_SENTINEL = "_EMR_HOI_PROFILE_PINNED"

# Core metrics in configs/benchmarks/hoi_metrics.json checked under the <= 5% relative degradation
# budget, alongside every per-clip gate in hoi_metrics.json (which are hard pass/fail invariants).
# Format: (summary_key, direction, abs_floor) where direction is "higher" (cand >= (1 - tol) * base)
# or "lower" (cand <= max((1 + tol) * base, base + abs_floor)).
CORE_METRIC_SPECS: tuple[tuple[str, str, float], ...] = (
    # Group 1: Contact preservation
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
    # Group 2: Interaction fidelity (object-centric)
    ("hands_wrist_rot_obj", "lower", 0.25),
    ("hands_wrist_pos_obj", "lower", 0.25),
    ("obj_place_pos_mean", "lower", 0.5),
    ("obj_place_rot_mean", "lower", 0.25),
    ("obj_body_frame_err", "lower", 0.5),
    ("hands_palm_rot_vs_floating_contact", "lower", 0.15),
    ("hands_palm_pos_vs_floating_contact", "lower", 0.15),
    # Group 3: Hand shape
    ("hands_e_dir", "lower", 0.25),
    ("hands_e_key", "lower", 0.25),
    ("hands_e_dist", "lower", 0.25),
    # Group 4: Body fidelity
    ("dir_torso", "lower", 0.25),
    ("dir_upper_arm", "lower", 0.25),
    ("dir_forearm", "lower", 0.25),
    ("dir_thigh", "lower", 0.25),
    ("dir_shank", "lower", 0.25),
    ("dir_limb_mean", "lower", 0.15),
    ("feet_pos_err", "lower", 0.1),
    ("pelvis_height_err", "lower", 0.5),
    ("head_up_err", "lower", 0.25),
    # Group 5: Physical plausibility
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
    # Group 6: Smoothness
    ("acc_rms", "lower", 0.05),
    ("acc_p99", "lower", 0.15),
    ("pelvis_acc_rms", "lower", 0.02),
    ("jerk_rms", "lower", 1.0),
    ("hands_wrist_ang_acc", "lower", 0.25),
    ("hands_finger_acc_rms", "lower", 0.25),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", default=["hoi_smoke6"],
                    help="clip lists (hoi_smoke6, hoi_small17, ...) and / or clip ids")
    ap.add_argument("--method", default="hand_first",
                    help="registered HOI method: hand_first (default), hand_first_fast, two_stage (alias arch_b), decoupled")
    ap.add_argument("--robot", default="unitree_g1_sharpa_wave")
    ap.add_argument("--object-parts", default=os.environ.get("EMR_GRAB_PARTS_DIR"),
                    help="GRAB convex parts folder (or $EMR_GRAB_PARTS_DIR)")
    ap.add_argument("--arctic-parts", default=os.environ.get("EMR_ARCTIC_PARTS_DIR"),
                    help="ARCTIC convex parts folder (or $EMR_ARCTIC_PARTS_DIR)")
    ap.add_argument("--humoto-parts", default=os.environ.get("EMR_HUMOTO_PARTS_DIR"),
                    help="HUMOTO convex parts folder (or $EMR_HUMOTO_PARTS_DIR)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="method setting overrides (JSON values)")
    ap.add_argument("--max-frames", type=int, default=None, help="keep first N frames per clip (smoke checks)")
    ap.add_argument("--hand-template", default="auto", choices=("auto", "subject", "mean"))
    ap.add_argument("--core", default="auto",
                    help="CPU core index to pin (e.g. 2), 'auto' for least-busy P-core on Linux, or 'none'")
    ap.add_argument("--jax-cache-dir", default="auto",
                    help="JAX persistent cache dir ('auto' = worktree-local outputs/.jax_cache to avoid lock contention)")
    ap.add_argument("--no-reexec", action="store_true", help="run in current process without thread-env re-exec")
    ap.add_argument("--warmup", type=int, default=1, help="untimed warmup passes over the clip set (default: 1)")
    ap.add_argument("--repeats", type=int, default=3, help="steady-state timed passes over the clip set (default: 3)")
    ap.add_argument("--deep-profile", action=argparse.BooleanOptionalAction, default=True,
                    help="collect fine-grained sub-stage timings (default: True)")
    ap.add_argument("--verify-hooks", action="store_true",
                    help="verify bit-identical outputs between instrumented and uninstrumented runs on clip 0")
    ap.add_argument("--eval", action=argparse.BooleanOptionalAction, default=True,
                    help="score retargeted trajectories with eval/hoi.py (default: True)")
    ap.add_argument("--no-f1", action="store_true", help="skip F1@5 during eval for quick iteration")
    ap.add_argument("--wrist-bound", action=argparse.BooleanOptionalAction, default=True,
                    help="report the wrist-bound diagnostic of the results with palm targets (default: True)")
    ap.add_argument("--out", default=None,
                    help="output report stem (relative to outputs/ unless inside repo; writes .json and .md)")
    ap.add_argument("--save-results", action="store_true", help="also write <out>_runs/<clip>.npz/.json")
    ap.add_argument("--baseline", default=None, help="baseline profile .json to compare speed and <= 5%% budget against")
    ap.add_argument("--budget-pct", type=float, default=5.0, help="allowed core-metric degradation %% (default: 5.0)")
    ap.add_argument("--enforce-budget", action="store_true", help="exit 1 if any hard gate or core-metric budget fails")
    return ap.parse_args(argv)


def _cpu_max_khz(core: int) -> int:
    path = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/cpuinfo_max_freq")
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except OSError:
        return 0


def _online_cpus() -> list[int]:
    """Every online CPU (``/sys/devices/system/cpu/online``, e.g. ``0-19``), whatever this process's affinity."""
    try:
        text = Path("/sys/devices/system/cpu/online").read_text(encoding="utf-8").strip()
        cpus = []
        for part in filter(None, text.split(",")):
            lo, _, hi = part.partition("-")
            cpus.extend(range(int(lo), int(hi or lo) + 1))
        if cpus:
            return cpus
    except (OSError, ValueError):
        pass
    return list(range(os.cpu_count() or 1))


def _p_cores() -> list[int]:
    """Performance cores on Linux: the highest max-frequency tier among all online CPUs, or all of them when
    uniform. The tier is taken over every online CPU, not only this process's affinity mask: under
    ``taskset -c 16-17`` (two E-cores of a Core Ultra 7 265K) the mask alone would make its own peak the
    P-core tier and label the E-cores P-cores."""
    online = _online_cpus()
    freqs = {c: _cpu_max_khz(c) for c in online}
    peak = max(freqs.values(), default=0)
    if peak <= 0:
        return online
    # Intel hybrid P-cores sit within ~3% of peak boost (e.g. 6800-6900 MHz vs 6500 MHz E-cores on 265K).
    p = [c for c in online if freqs[c] >= int(0.97 * peak)]
    return p or online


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
    busy: dict[int, float] = {}
    for c, (i0, t0) in a.items():
        if c in b:
            di = b[c][0] - i0
            dt = max(b[c][1] - t0, 1)
            busy[c] = 100.0 * (1.0 - di / dt)
    return busy


def resolve_core(spec: str) -> int | None:
    text = str(spec).strip().lower()
    if text in ("none", "", "off"):
        return None
    if text != "auto":
        return int(text)
    if sys.platform != "linux":
        return None
    allowed = set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set(_online_cpus())
    # the least busy P-core this process may run on; its allowed cores when none of them is a P-core
    candidates = [c for c in _p_cores() if c in allowed] or sorted(allowed)
    busy = _sample_core_busy_pct(0.25)
    if not busy:
        return candidates[0]
    return min(candidates, key=lambda c: (busy.get(c, 100.0), c))


def _resolve_jax_cache_dir(spec: str) -> str | None:
    text = str(spec).strip()
    if text.lower() in ("none", "off", ""):
        return None
    if text.lower() == "shared":
        return None
    if text.lower() == "auto":
        repo_root = Path(__file__).resolve().parents[2]
        out_root = Path(os.environ.get("EMR_OUTPUTS_DIR", repo_root / "outputs"))
        if not out_root.is_absolute():
            out_root = repo_root / out_root
        cache_dir = out_root / ".jax_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return str(cache_dir)
    p = Path(text).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def ensure_pinned_single_thread(args: argparse.Namespace) -> int | None:
    """Re-exec with single-thread BLAS/XLA env vars if needed, then pin CPU affinity."""
    core = resolve_core(args.core)
    jax_cache = _resolve_jax_cache_dir(args.jax_cache_dir)
    target_env = dict(THREAD_ENV)
    if jax_cache is not None:
        target_env["JAX_COMPILATION_CACHE_DIR"] = jax_cache
        target_env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    needs_env = any(os.environ.get(k) != v for k, v in target_env.items() if k != "XLA_FLAGS")
    if not args.no_reexec and os.environ.get(WORKER_SENTINEL) != "1" and needs_env:
        env = {**os.environ, **target_env, WORKER_SENTINEL: "1"}
        argv = list(sys.argv[1:])
        if core is not None and "--core" not in argv and not any(a.startswith("--core=") for a in argv):
            argv += ["--core", str(core)]
        elif core is not None:
            # Replace --core auto with the resolved integer core so parent and child agree.
            replaced: list[str] = []
            skip = False
            for a in argv:
                if skip:
                    replaced.append(str(core))
                    skip = False
                elif a == "--core":
                    replaced.append(a)
                    skip = True
                elif a.startswith("--core="):
                    replaced.append(f"--core={core}")
                else:
                    replaced.append(a)
            argv = replaced
        raise SystemExit(subprocess.call([sys.executable, __file__, *argv], env=env))

    for k, v in target_env.items():
        os.environ.setdefault(k, v)
    if core is not None:
        from extreme_motion_retargeting._platform import pin_process_to_cores

        pin_process_to_cores([core])
    return core


def parse_method_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if args.object_parts is not None:
        cfg["object_parts"] = str(Path(args.object_parts).resolve())
    if args.arctic_parts is not None:
        cfg["object_parts_arctic"] = str(Path(args.arctic_parts).resolve())
    if args.humoto_parts is not None:
        cfg["object_parts_humoto"] = str(Path(args.humoto_parts).resolve())
    literals = {"True": True, "False": False, "None": None}
    for kv in args.set:
        k, _, v = kv.partition("=")
        if v in literals:
            cfg[k] = literals[v]
            continue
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
        self.wall_s: dict[str, float] = defaultdict(float)
        self.cpu_s: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.counters: dict[str, float] = defaultdict(float)

    @contextlib.contextmanager
    def section(self, name: str):
        w0 = time.perf_counter()
        c0 = time.process_time()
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
def instrument_hoi_pipeline(pipe: Any, rec: SubstageRecorder):
    """Temporarily wrap methods and module functions of ``HOIPipeline`` for fine-grained profiling."""
    import scipy.linalg

    from extreme_motion_retargeting.tasks.dexterous import (
        interaction_mesh as im_mod,
        pipeline as dex_pipe_mod,
    )
    from extreme_motion_retargeting.tasks.hoi import (
        body_stage as bs_mod,
        elbow_rows as er_mod,
        head_avoidance as ha_mod,
        object_stage as os_mod,
        pipeline as hoi_pipe_mod,
    )

    patches: list[tuple[Any, str, Any]] = []

    def patch(obj: Any, attr: str, wrapper_fn: Any) -> None:
        orig = getattr(obj, attr)
        patches.append((obj, attr, orig))
        setattr(obj, attr, wrapper_fn(orig))

    def timed(name: str):
        def make(orig):
            @functools.wraps(orig)
            def wrapped(*a, **kw):
                with rec.section(name):
                    return orig(*a, **kw)
            return wrapped
        return make

    pipe._setup()
    body = pipe.body
    fl = pipe._floating
    fl._setup()
    dpipe = fl._pipe

    # Stage 1 & Stage 4 / object_stage helpers
    patch(os_mod, "place_object", timed("s1.place_object"))
    patch(hoi_pipe_mod, "place_object", timed("s1.place_object"))
    patch(os_mod, "hand_object_distance", timed("s3_prep.hand_object_distance"))
    patch(hoi_pipe_mod, "hand_object_distance", timed("s3_prep.hand_object_distance"))
    patch(os_mod, "smooth_off_contact", timed("s3_prep.smooth_off_contact"))
    patch(hoi_pipe_mod, "smooth_off_contact", timed("s3_prep.smooth_off_contact"))
    patch(os_mod, "rest_hold", timed("s4.rest_hold"))
    patch(hoi_pipe_mod, "rest_hold", timed("s4.rest_hold"))

    # Stage 2: floating hands & dexterous interaction-mesh internals
    patch(pipe, "floating_hands", timed("s2.floating_hands_total"))
    patch(fl, "object", timed("s2.clip_object_parts"))
    patch(fl, "_floating_hand", timed("s2.floating_hand_post"))
    patch(fl, "overlap_mm", timed("s2.hand_hand_overlap_mj"))
    patch(fl, "release_programs", timed("s2.release_programs"))
    patch(dex_pipe_mod, "cavity_plug", timed("s2.cavity_plug"))

    kp_solver = dpipe.keypoints
    patch(kp_solver, "frame_data", timed("s2.im_frame_data_total"))
    in_im = {"active": False}

    def wrap_im_lap(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            tag = "s2.im_delaunay_topology" if in_im["active"] else "s3_topo.delaunay_laplacian"
            with rec.section(tag):
                return orig(*a, **kw)
        return wrapped

    patch(im_mod, "laplacian_topology", wrap_im_lap)
    patch(im_mod, "savgol_filter", timed("s2.im_savgol_filter"))
    orig_kp_retarget = kp_solver.retarget

    @functools.wraps(orig_kp_retarget)
    def wrapped_kp_retarget(*a, **kw):
        in_im["active"] = True
        d0_w = rec.wall_s["s2.im_delaunay_topology"]
        d0_c = rec.cpu_s["s2.im_delaunay_topology"]
        f0_w = rec.wall_s["s2.im_frame_data_total"]
        f0_c = rec.cpu_s["s2.im_frame_data_total"]
        s0_w = rec.wall_s["s2.im_savgol_filter"]
        s0_c = rec.cpu_s["s2.im_savgol_filter"]
        w0, c0 = time.perf_counter(), time.process_time()
        try:
            res = orig_kp_retarget(*a, **kw)
        finally:
            in_im["active"] = False
        wt, ct = time.perf_counter() - w0, time.process_time() - c0
        tm = res.timing
        fd_w, fd_c = rec.wall_s["s2.im_frame_data_total"] - f0_w, rec.cpu_s["s2.im_frame_data_total"] - f0_c
        dl_w, dl_c = rec.wall_s["s2.im_delaunay_topology"] - d0_w, rec.cpu_s["s2.im_delaunay_topology"] - d0_c
        sg_w, sg_c = rec.wall_s["s2.im_savgol_filter"] - s0_w, rec.cpu_s["s2.im_savgol_filter"] - s0_c
        rec.add_span("s2.im_retarget_total", wt, ct)
        rec.add_span("s2.im_prep_frame_data", max(0.0, fd_w - dl_w), max(0.0, fd_c - dl_c))
        rec.add_span("s2.im_compile", tm.get("compile_s", 0.0))
        scan_w = tm.get("scan_s", 0.0)
        # Attribute remaining CPU inside retarget (after frame_data, compile and savgol) to JAX scan + post-unwrap
        rem_c = max(0.0, ct - fd_c - sg_c - tm.get("compile_s", 0.0))
        rem_w = max(1e-9, wt - fd_w - sg_w - tm.get("compile_s", 0.0))
        scan_c = rem_c * min(1.0, scan_w / rem_w)
        rec.add_span("s2.im_jax_scan_sqp", scan_w, scan_c)
        rec.add_span("s2.im_post_unwrap", max(0.0, rem_w - scan_w), max(0.0, rem_c - scan_c))
        rec.counters["s2.im_stage1_iters_sum"] += float(res.diagnostics.get("stage1_iters_mean", 0.0))
        rec.counters["s2.im_stage2_iters_sum"] += float(res.diagnostics.get("stage2_iters_mean", 0.0))
        return res

    patches.append((kp_solver, "retarget", orig_kp_retarget))
    kp_solver.retarget = wrapped_kp_retarget

    # Stage 3 prep, topology & head avoidance
    patch(pipe, "_build_stage3_targets", timed("s3_prep.build_targets_total"))
    patch(body, "frames", timed("s3_prep.loco_frames"))
    patch(body, "trunk_targets", timed("s3_prep.trunk_targets"))
    patch(pipe, "_apply_topology_and_head_turn", timed("s3_topo.total"))
    patch(pipe, "topology_offset", timed("s3_topo.topology_offset"))
    patch(pipe, "head_turn", timed("s3_topo.head_turn"))
    patch(pipe, "_apply_head_relation", timed("s3_head.total"))
    patch(pipe, "head_offset", timed("s3_head.head_offset"))
    patch(pipe, "head_repush", timed("s3_head.head_repush"))
    patch(pipe, "_head_tables", timed("s3_head.head_tables"))
    patch(ha_mod, "hull_points", timed("s1_s3.hull_points"))

    # Stage 3 BodyStage passes
    in_topo = {"active": False}
    orig_apply_topo = pipe._apply_topology_and_head_turn

    @functools.wraps(orig_apply_topo)
    def mark_topo(*a, **kw):
        in_topo["active"] = True
        try:
            return orig_apply_topo(*a, **kw)
        finally:
            in_topo["active"] = False

    pipe._apply_topology_and_head_turn = mark_topo

    def wrap_pass1(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            tag = "s3_topo.body_pass1_and_select" if in_topo["active"] else "s3_ik.pass1_and_select"
            with rec.section(tag):
                return orig(*a, **kw)
        return wrapped

    in_resolve = {"active": False}

    def wrap_resolve(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            in_resolve["active"] = True
            w0, c0 = time.perf_counter(), time.process_time()
            try:
                out = orig(*a, **kw)
                wt, ct = time.perf_counter() - w0, time.process_time() - c0
                comp = float(out[1].get("compile_s", 0.0))
                ratio = ct / max(wt, 1e-9)
                rec.add_span("s3_head.body_resolve_solve", max(0.0, wt - comp), max(0.0, ct - comp * ratio))
                if comp > 0:
                    rec.add_span("s3_compile.head_resolve", comp, comp * ratio)
                rec.counters["s3_head.resolve_inner_passes"] += float(out[1].get("resolve_passes", 0))
                return out
            finally:
                in_resolve["active"] = False
        return wrapped

    def wrap_pass2(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            tag = "s3_head.resolve_pass2_solve" if in_resolve["active"] else "s3_ik.pass2_solve"
            ctag = "s3_compile.resolve_pass2" if in_resolve["active"] else "s3_compile.pass2"
            w0, c0 = time.perf_counter(), time.process_time()
            out = orig(*a, **kw)
            wt, ct = time.perf_counter() - w0, time.process_time() - c0
            comp = float(out[1].get("compile_s", 0.0))
            ratio = ct / max(wt, 1e-9)
            rec.add_span(tag, max(0.0, wt - comp), max(0.0, ct - comp * ratio))
            if comp > 0:
                rec.add_span(ctag, comp, comp * ratio)
            return out
        return wrapped

    patch(body, "_pass1", wrap_pass1)
    patch(body, "resolve", wrap_resolve)
    patch(body, "_pass2", wrap_pass2)
    patch(body, "select_pairs", timed("s3_ik.select_pairs_all"))
    patch(body, "_bound_gaps", timed("s3_ik.select_broad_gaps"))
    patch(body, "_narrow", timed("s3_ik.select_narrow_spheres"))

    # Stage 3 smoothing internals
    in_smooth = {"active": False}
    wrapped_progs: set[int] = set()
    orig_lin_prog = body._linearize_program

    @functools.wraps(orig_lin_prog)
    def wrapped_lin_prog(*a, **kw):
        progs, comp = orig_lin_prog(*a, **kw)
        if id(progs) not in wrapped_progs:
            wrapped_progs.add(id(progs))
            for k, label in (
                ("lin", "s3_smooth.jax_lin"),
                ("sc", "s3_smooth.jax_sc"),
                ("diff", "s3_smooth.jax_diff"),
                ("integ", "s3_smooth.jax_integ"),
            ):
                if k in progs:
                    orig_p = progs[k]

                    class _TimedProg:
                        def __init__(self, inner: Any, name: str) -> None:
                            self._inner = inner
                            self._name = name

                        def __getattr__(self, item: str) -> Any:
                            return getattr(self._inner, item)

                        def __call__(self, *pa: Any, **pkw: Any) -> Any:
                            with rec.section(self._name):
                                return self._inner(*pa, **pkw)

                    progs[k] = _TimedProg(orig_p, label)
        return progs, comp

    patches.append((body, "_linearize_program", orig_lin_prog))
    body._linearize_program = wrapped_lin_prog

    def wrap_smooth(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            in_smooth["active"] = True
            w0, c0 = time.perf_counter(), time.process_time()
            try:
                out = orig(*a, **kw)
                wt, ct = time.perf_counter() - w0, time.process_time() - c0
                comp = float(out[1].get("smooth_compile_s", 0.0))
                ratio = ct / max(wt, 1e-9)
                rec.add_span("s3_smooth.solve_total", max(0.0, wt - comp), max(0.0, ct - comp * ratio))
                if comp > 0:
                    rec.add_span("s3_compile.smooth", comp, comp * ratio)
                return out
            finally:
                in_smooth["active"] = False
        return wrapped

    patch(body, "smooth", wrap_smooth)
    patch(bs_mod, "_normal", timed("s3_smooth.normal_blocks"))
    patch(bs_mod, "_active_rows", timed("s3_smooth.active_rows"))
    patch(bs_mod._Band, "assemble", timed("s3_smooth.band_assemble"))
    patch(bs_mod.SmoothLegRows, "add", timed("s3_smooth.leg_rows"))
    patch(bs_mod.SmoothElbowRows, "add_at", timed("s3_smooth.elbow_rows"))
    patch(er_mod, "null_vectors", timed("s3_smooth.elbow_svd"))

    orig_solveh = scipy.linalg.solveh_banded

    @functools.wraps(orig_solveh)
    def wrapped_solveh(*a, **kw):
        if in_smooth["active"]:
            with rec.section("s3_smooth.solveh_banded"):
                return orig_solveh(*a, **kw)
        return orig_solveh(*a, **kw)

    patches.append((scipy.linalg, "solveh_banded", orig_solveh))
    scipy.linalg.solveh_banded = wrapped_solveh

    # Stage 3 Pass 3 tracking
    def wrap_track(orig):
        @functools.wraps(orig)
        def wrapped(*a, **kw):
            w0, c0 = time.perf_counter(), time.process_time()
            out = orig(*a, **kw)
            wt, ct = time.perf_counter() - w0, time.process_time() - c0
            comp = float(out[1].get("track_compile_s", 0.0))
            ratio = ct / max(wt, 1e-9)
            rec.add_span("s3_track.solve_total", max(0.0, wt - comp), max(0.0, ct - comp * ratio))
            if comp > 0:
                rec.add_span("s3_compile.track", comp, comp * ratio)
            return out
        return wrapped

    patch(body, "track", wrap_track)
    patch(body, "_root_poses", timed("s3_track.root_poses_fk"))

    # Stage 4 & post-solve diagnostics
    patch(body, "palm_poses", timed("s4.palm_poses_fk"))
    patch(pipe, "feedback", timed("s4.feedback"))
    patch(pipe, "_collect_palm_diagnostics", timed("s4.palm_diagnostics"))

    try:
        yield
    finally:
        for obj, attr, orig in reversed(patches):
            setattr(obj, attr, orig)
        # Unwrap any _TimedProg wrappers stored in body._compiled[("lin2", ...)]
        for k, v in list(body._compiled.items()):
            if isinstance(k, tuple) and k[:1] == ("lin2",) and isinstance(v, dict):
                for pk, pv in list(v.items()):
                    if hasattr(pv, "_inner"):
                        v[pk] = pv._inner


@contextlib.contextmanager
def instrument_two_stage(pipe: Any, rec: SubstageRecorder):
    """Temporarily wrap the stages of ``TwoStagePipeline`` (and the sub-stages its hand stage and body solver
    expose) for wall-clock and CPU timing. A stage's time includes any compilation it triggers. The stage labels
    (``b1.*`` ... ``b5.*``) are part of the stored profile reports and stay as they are."""
    from extreme_motion_retargeting.tasks.hoi import two_stage as ts_mod

    patches: list[tuple[Any, str, Any]] = []

    def patch(obj: Any, attr: str, name: str) -> None:
        orig = getattr(obj, attr)
        patches.append((obj, attr, orig))

        @functools.wraps(orig)
        def wrapped(*a, **kw):
            with rec.section(name):
                return orig(*a, **kw)

        setattr(obj, attr, wrapped)

    pipe._setup()
    patch(pipe, "scene_map", "b1.scene_map")
    patch(ts_mod, "place_object", "b1.place_object")
    patch(pipe.hands, "solve", "b2.hand_stage")
    patch(pipe, "_release_hand_programs", "b2.release_programs")
    patch(pipe.body, "solve", "b3.body_total")
    for attr in ("object_model", "sweep", "refine", "project"):
        patch(pipe.body, attr, f"b3.{attr}")
    patch(pipe, "_refit", "b4.refit_total")
    patch(pipe.hands, "refit", "b4.refit")
    patch(ts_mod, "plan_floating_q", "b5.floating_reference")
    try:
        yield
    finally:
        for obj, attr, orig in reversed(patches):
            setattr(obj, attr, orig)


instrument_arch_b = instrument_two_stage  # the name up to 0.1.8


def instrumenter(method: Any, rec: SubstageRecorder) -> Any:
    """The deep-profile hooks of a method instance: ``hand_first``'s sub-stages, ``two_stage``'s stages, or none."""
    from extreme_motion_retargeting.tasks.hoi.pipeline import HOIPipeline
    from extreme_motion_retargeting.tasks.hoi.two_stage import TwoStagePipeline

    if isinstance(method, HOIPipeline):
        return instrument_hoi_pipeline(method, rec)
    if isinstance(method, TwoStagePipeline):
        return instrument_two_stage(method, rec)
    return contextlib.nullcontext()


def verify_instrumentation_bit_identical(rt: Any, clip: Any) -> dict[str, Any]:
    """Run one clip without and with deep-profile hooks on warm ``rt`` and assert identical trajectories."""
    import numpy as np

    reset_clip_runtime_caches(clip)
    res_plain = rt.retarget(clip)

    reset_clip_runtime_caches(clip)
    rec = SubstageRecorder()
    with instrumenter(rt.method, rec):
        res_inst = rt.retarget(clip)

    q_max_abs = float(np.max(np.abs(res_plain.q - res_inst.q)))
    obj_max_abs = float(np.max(np.abs(res_plain.object_poses - res_inst.object_poses)))
    if q_max_abs != 0.0 or obj_max_abs != 0.0:
        raise AssertionError(f"instrumentation changed output: max|dq|={q_max_abs}, max|dO|={obj_max_abs}")
    return {"clip": clip.name, "q_bit_identical": True, "object_poses_bit_identical": True}


def _wrist_pitch_yaw(R: Any) -> tuple[Any, Any]:
    """Pitch and yaw (rad) of the roll-pitch-yaw wrist chain from its rotation ``R [..., 3, 3]`` in the elbow link."""
    import numpy as np

    return np.arcsin(np.clip(R[..., 0, 2], -1.0, 1.0)), np.arctan2(-R[..., 0, 1], R[..., 0, 0])


def wrist_bound(results: list[Any], clips: list[Any], mj: Any, hoi_cfg: Any) -> dict[str, Any] | None:
    """Wrist-bound diagnostic on the hand-frames whose palm target is fully object-relative (``extra_palm_blend``
    >= 0.999; a side with fewer than 5 such frames in a clip is left out):

    * ``outside_box_pct``: the palm target (``extra_palm_target``) needs a wrist pitch or yaw outside the joint
      limits, given the achieved elbow link;
    * ``at_limit_pct``: the achieved wrist pitch or yaw lies within 1 deg of a limit;
    * ``forearm_dev_deg``: mean angle between the robot forearm (the elbow link's x axis) and the human's
      (elbow -> wrist).

    ``mj``: the robot's :class:`~extreme_motion_retargeting.eval.robot_model.MjRobotModel` (forward kinematics and
    joint limits); ``hoi_cfg``: its :class:`~extreme_motion_retargeting.robots.hoi_robot.HOIRobotConfig` (the hand
    mounts). Returns totals and ``per_clip``, or None when no result carries palm targets."""
    import numpy as np

    lim = {n: mj.limits[i] for i, n in enumerate(mj.joint_names)}
    m = mj.model
    tot = {"hand_frames": 0, "outside": 0, "at_limit": 0}
    dev_all: list[Any] = []
    per_clip: dict[str, dict[str, Any]] = {}
    for res, clip in zip(results, clips, strict=True):
        if "palm_target" not in res.extra or "palm_blend" not in res.extra:
            continue
        col = [res.joint_names.index(n) for n in mj.joint_names]
        q = np.asarray(res.q, dtype=np.float64)
        elbow = {s: m.body(f"{s}_elbow_link").id for s in ("right", "left")}
        Re = np.zeros((len(q), 2, 3, 3))
        for t in range(len(q)):
            mj.set_qpos(q[t, :3], q[t, 3:7], q[t, 7:][col])
            for k, side in enumerate(("right", "left")):
                Re[t, k] = mj.data.xmat[elbow[side]].reshape(3, 3)
        tgt, blend = np.asarray(res.extra["palm_target"]), np.asarray(res.extra["palm_blend"])
        body = clip.body
        c = {"hand_frames": 0, "outside": 0, "at_limit": 0}
        dev_c: list[Any] = []
        for k, side in enumerate(("right", "left")):
            sel = blend[:, k] >= FULL_TARGET
            if sel.sum() < MIN_SIDE_FRAMES:
                continue
            M = hoi_cfg.mount_transform(side)[:3, :3]
            req = np.einsum("tji,tjk->tik", Re[:, k], np.einsum("tij,kj->tik", tgt[:, k, :3, :3], M))
            pitch, yaw = _wrist_pitch_yaw(req)
            box = {"pitch": pitch, "yaw": yaw}
            out = np.zeros(len(q), dtype=bool)
            at = np.zeros(len(q), dtype=bool)
            for j in ("pitch", "yaw"):
                name = f"{side}_wrist_{j}_joint"
                lo, hi = lim[name]
                out |= (box[j] < lo) | (box[j] > hi)
                qa = q[:, 7 + res.joint_names.index(name)]
                at |= (np.abs(qa - lo) < np.radians(AT_LIMIT_DEG)) | (np.abs(qa - hi) < np.radians(AT_LIMIT_DEG))
            fh = body.positions[:, body.index(f"{side}_wrist")] - body.positions[:, body.index(f"{side}_elbow")]
            fh = fh / np.linalg.norm(fh, axis=1, keepdims=True)
            cos = np.einsum("ti,ti->t", Re[:, k, :, 0], fh)
            c["hand_frames"] += int(sel.sum())
            c["outside"] += int(out[sel].sum())
            c["at_limit"] += int(at[sel].sum())
            dev_c.append(np.degrees(np.arccos(np.clip(cos[sel], -1.0, 1.0))))
        for key in tot:
            tot[key] += c[key]
        dev_all += dev_c
        n = max(c["hand_frames"], 1)
        per_clip[res.clip] = {"hand_frames": c["hand_frames"], "outside_box_pct": 100.0 * c["outside"] / n,
                              "at_limit_pct": 100.0 * c["at_limit"] / n,
                              "forearm_dev_deg": float(np.concatenate(dev_c).mean()) if dev_c else None}
    if not per_clip:
        return None
    n = max(tot["hand_frames"], 1)
    return {"hand_frames": tot["hand_frames"], "outside_box_pct": 100.0 * tot["outside"] / n,
            "at_limit_pct": 100.0 * tot["at_limit"] / n,
            "forearm_dev_deg": float(np.concatenate(dev_all).mean()) if dev_all else None, "per_clip": per_clip}


def compare_against_baseline(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    timing_agg: dict[str, Any],
    baseline_data: dict[str, Any],
    budget_pct: float,
) -> dict[str, Any]:
    """Check hard gates and <= ``budget_pct``% core-metric budget against a baseline report."""
    base_sum = baseline_data["eval"]["summary"]
    base_rows = {r["clip"]: r for r in baseline_data["eval"]["per_clip"]}
    base_time = baseline_data["timing"]
    tol = float(budget_pct) / 100.0

    gate_regressions: list[dict[str, Any]] = []
    for r in rows:
        br = base_rows.get(r["clip"])
        if br is None:
            continue
        for gname, ok in (r.get("gates") or {}).items():
            bok = (br.get("gates") or {}).get(gname)
            if bok is True and ok is False:
                gate_regressions.append({"clip": r["clip"], "gate": gname, "baseline": True, "candidate": False})

    # Zero-tolerance count invariants across all clips
    zero_tol_keys = ("limit_viol_frames", "jump_frames", "obj_rest_moved_frames", "floor_frames_gt10")
    for zk in zero_tol_keys:
        bval = base_sum.get(zk)
        cval = summary.get(zk)
        if bval == 0 and cval not in (0, None):
            gate_regressions.append({"clip": "ALL", "gate": zk, "baseline": bval, "candidate": cval})

    metric_checks: list[dict[str, Any]] = []
    failed_metrics: list[str] = []
    for key, direction, abs_floor in CORE_METRIC_SPECS:
        bval = base_sum.get(key)
        cval = summary.get(key)
        if bval is None or cval is None:
            metric_checks.append({"key": key, "direction": direction, "baseline": bval, "candidate": cval,
                                  "rel_deg_pct": None, "bound": None, "passed": True})
            continue
        b = float(bval)
        c = float(cval)
        if direction == "higher":
            bound = (1.0 - tol) * b
            rel_deg = 100.0 * (b - c) / max(abs(b), 1e-9)
            passed = c >= bound - 1e-9
        else:
            bound = max((1.0 + tol) * b, b + abs_floor)
            rel_deg = 100.0 * (c - b) / max(abs(b), 1e-9) if abs(b) > 1e-9 else (0.0 if c <= abs_floor else 100.0)
            passed = c <= bound + 1e-9
        if not passed:
            failed_metrics.append(key)
        metric_checks.append({
            "key": key,
            "direction": direction,
            "baseline": b,
            "candidate": c,
            "abs_delta": c - b,
            "rel_deg_pct": rel_deg,
            "bound": bound,
            "passed": passed,
        })

    solve_speedup = (base_time["median_solve_s"] / timing_agg["median_solve_s"]
                     if timing_agg["median_solve_s"] > 0 else None)
    wall_speedup = (base_time["median_wall_s"] / timing_agg["median_wall_s"]
                    if timing_agg["median_wall_s"] > 0 else None)
    cpu_speedup = (base_time.get("median_cpu_s", base_time["median_wall_s"]) / timing_agg["median_cpu_s"]
                   if timing_agg["median_cpu_s"] > 0 else None)
    passed_all = (len(gate_regressions) == 0) and (len(failed_metrics) == 0)
    return {
        "passed": passed_all,
        "budget_pct": float(budget_pct),
        "solve_speedup_x": solve_speedup,
        "wall_speedup_x": wall_speedup,
        "cpu_speedup_x": cpu_speedup,
        "gate_regressions": gate_regressions,
        "failed_metrics": failed_metrics,
        "metric_checks": metric_checks,
    }


def format_markdown_report(report: dict[str, Any]) -> str:
    env = report["environment"]
    tm = report["timing"]
    lines = [
        f"# HOI Single-Core Profile: `{report['method']}` on `{report['robot']}`",
        "",
        "## Environment & Harness",
        f"- **CPU**: {env['cpu_model']} | **Pinned core**: `{env['pinned_core']}` ({env['core_tier']}) | "
        f"**Logical CPUs**: {env['cpu_count']}",
        f"- **Load avg (start -> end)**: `{env['loadavg_start']}` -> `{env['loadavg_end']}` | "
        f"**CPU residency**: `{tm['median_cpu_residency_pct']:.1f}%`",
        f"- **Clips**: `{len(report['clips'])}` (`{tm['total_frames']}` frames) | "
        f"**Warmup**: `{report['warmup_passes']}` | **Timed repeats**: `{report['repeats']}` | "
        f"**Peak RSS**: `{env['peak_rss_gb']:.3f} GB` | **Peak maps**: `{env['peak_maps']}` / `{env['map_limit']}`",
        f"- **Errors**: `{report['error_count']}` | **Trajectory checksum**: `{report['work_checksum']:.6f}`",
        "",
        "## Aggregate Single-Core Speed (Median across repeats)",
        "",
        "| Metric | Median | Min | Max | Per Frame (ms) | Effective FPS |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `solve_s` (EMR solve-only) | {tm['median_solve_s']:.3f} s | {tm['min_solve_s']:.3f} s | "
        f"{tm['max_solve_s']:.3f} s | {1e3 * tm['median_solve_s'] / tm['total_frames']:.2f} | "
        f"{tm['median_solve_fps']:.2f} |",
        f"| `wall_s` (warm retarget wall) | {tm['median_wall_s']:.3f} s | {tm['min_wall_s']:.3f} s | "
        f"{tm['max_wall_s']:.3f} s | {1e3 * tm['median_wall_s'] / tm['total_frames']:.2f} | "
        f"{tm['median_wall_fps']:.2f} |",
        f"| `cpu_s` (warm process CPU) | {tm['median_cpu_s']:.3f} s | {tm['min_cpu_s']:.3f} s | "
        f"{tm['max_cpu_s']:.3f} s | {1e3 * tm['median_cpu_s'] / tm['total_frames']:.2f} | "
        f"{tm['median_cpu_fps']:.2f} |",
        f"| `compile_s` (inside steady pass) | {tm['median_steady_compile_s']:.3f} s | - | - | "
        f"{1e3 * tm['median_steady_compile_s'] / tm['total_frames']:.2f} | - |",
    ]
    if report.get("warmup"):
        w = report["warmup"]
        lines.append(
            f"| Warmup pass (pass 0) | wall {w['wall_s']:.3f} s (solve {w['solve_s']:.3f} s, "
            f"compile {w['compile_s']:.3f} s) | - | - | - | - |"
        )

    stages = [(k, label) for k, label in STAGE_COLUMNS if any(k in c["stage_s"] for c in report["per_clip_timing"])]
    lines += [
        "",
        "## Per-Clip Breakdown (Median repeat)",
        "",
        "| Clip | Frames | Tags | solve_s | solve FPS | wall_s | cpu_s | " + " | ".join(lb for _, lb in stages) + " |",
        "|---|---:|---|---:|---:|---:|---:|" + "---:|" * len(stages),
    ]
    for c in report["per_clip_timing"]:
        st = c["stage_s"]
        lines.append(
            f"| `{c['clip']}` | {c['frames']} | {','.join(c['tags'][:3])} | "
            f"{c['solve_s']:.3f} | {c['solve_fps']:.1f} | {c['wall_s']:.3f} | {c['cpu_s']:.3f} | "
            + " | ".join(f"{st.get(k, 0.0):.3f}" for k, _ in stages) + " |"
        )

    if report.get("substages"):
        sub = report["substages"]
        tot_w = max(tm["median_wall_s"], 1e-9)
        tot_c = max(tm["median_cpu_s"], 1e-9)
        tot_s = max(tm["median_solve_s"], 1e-9)
        n_fr = max(tm["total_frames"], 1)
        lines += [
            "",
            "## Fine-Grained Sub-Stage Flame Table (Median repeat)",
            "",
            "| Sub-stage | Calls | Wall (s) | CPU (s) | ms / frame (wall) | ms / frame (CPU) | % of wall_s | % of cpu_s | % of solve_s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name in sorted(sub["wall_s"]):
            ws = sub["wall_s"][name]
            cs = sub["cpu_s"].get(name, 0.0)
            calls = sub["calls"].get(name, 0)
            lines.append(
                f"| `{name}` | {calls} | {ws:.3f} | {cs:.3f} | {1e3 * ws / n_fr:.2f} | "
                f"{1e3 * cs / n_fr:.2f} | {100.0 * ws / tot_w:.1f}% | {100.0 * cs / tot_c:.1f}% | "
                f"{100.0 * ws / tot_s:.1f}% |"
            )

    if report.get("wrist_bound"):
        wb = report["wrist_bound"]
        base = report.get("baseline_wrist_bound")
        cols = ("hand_frames", "outside_box_pct", "at_limit_pct", "forearm_dev_deg")

        def cell(v: Any) -> str:
            return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))

        lines += [
            "",
            "## Wrist-Bound Diagnostic (palm blend >= 0.999)",
            "",
            "| Clip | Hand-frames | Target outside wrist box (%) | Wrist at a limit (%) | Forearm vs human (deg) |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in wb["per_clip"].items():
            lines.append(f"| `{name}` | " + " | ".join(cell(row[k]) for k in cols) + " |")
        lines.append("| **all** | " + " | ".join(cell(wb[k]) for k in cols) + " |")
        if base:
            lines.append("| baseline, all | " + " | ".join(cell(base.get(k)) for k in cols) + " |")

    if report.get("eval"):
        lines += ["", "## Evaluation (`eval/hoi.py`)", "", report["eval"]["markdown_table"].strip()]

    if report.get("comparison"):
        cmp = report["comparison"]
        verdict = "PASS" if cmp["passed"] else "FAIL"
        lines += [
            "",
            f"## Budget Comparison vs Baseline ({verdict}, <= {cmp['budget_pct']:.1f}% degradation)",
            f"- **Speedup (`solve_s`)**: `{cmp['solve_speedup_x']:.2f}x` | "
            f"**Speedup (`wall_s`)**: `{cmp['wall_speedup_x']:.2f}x` | "
            f"**Speedup (`cpu_s`)**: `{cmp['cpu_speedup_x']:.2f}x`",
            f"- **Gate regressions**: `{len(cmp['gate_regressions'])}` | "
            f"**Failed core metrics**: `{cmp['failed_metrics']}`",
            "",
            "| Core Metric | Dir | Baseline | Candidate | Bound | Rel Deg (%) | Status |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for mc in cmp["metric_checks"]:
            if mc["baseline"] is None or mc["candidate"] is None:
                continue
            lines.append(
                f"| `{mc['key']}` | {mc['direction']} | {mc['baseline']:.3f} | {mc['candidate']:.3f} | "
                f"{mc['bound']:.3f} | {mc['rel_deg_pct']:+.2f}% | {'PASS' if mc['passed'] else 'FAIL'} |"
            )
    return "\n".join(lines) + "\n"


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "model name" in line.lower():
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def resolve_output_stem(out_arg: str) -> Path:
    from extreme_motion_retargeting import paths

    p = Path(out_arg)
    if p.suffix in (".json", ".md"):
        p = p.with_suffix("")
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == "outputs":
        return paths.REPO_ROOT / p
    return paths.OUTPUTS_DIR / p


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
    from extreme_motion_retargeting.solvers.jax_setup import PROGRAMS
    from extreme_motion_retargeting.tasks.hoi import HOIRetargeter
    from extreme_motion_retargeting.tasks.hoi.floating import PARTS_SETTINGS

    paths.use_relative_warning_paths()
    loadavg_start = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    p_set = set(_p_cores()) if sys.platform == "linux" else set()
    core_tier = "unpinned" if pinned_core is None else ("P-core" if pinned_core in p_set else "E-core")

    entries = expand(args.clips)
    if not entries:
        raise ValueError(f"no clips matched {args.clips!r}")
    cfg = parse_method_config(args)

    print(f"[profile_hoi] Loading {len(entries)} clip(s) on core={pinned_core} ({core_tier})...", flush=True)
    t_load0 = time.perf_counter()
    loaded_clips = []
    for e in entries:
        tc0 = time.perf_counter()
        clip = load_hoi_clip(e, hand_template=args.hand_template, max_frames=args.max_frames)
        clip.meta.setdefault(
            "input",
            {k: clip.meta.get(k) for k in ("clip_id", "dataset", "sequence", "source_frames",
                                           "hand_template", "object", "intent", "tags")},
        )
        loaded_clips.append((e, clip, time.perf_counter() - tc0))
    total_load_s = time.perf_counter() - t_load0
    total_frames = sum(c.num_frames for _, c, _ in loaded_clips)
    print(f"[profile_hoi] Loaded {len(loaded_clips)} clips ({total_frames} frames) in {total_load_s:.2f} s", flush=True)

    t_setup0 = time.perf_counter()
    rt = HOIRetargeter(args.robot, config=cfg, method=args.method)
    if hasattr(rt.method, "_setup"):
        rt.method._setup()
    setup_s = time.perf_counter() - t_setup0

    def run_pass(pass_label: str, deep: bool) -> dict[str, Any]:
        rec = SubstageRecorder()
        ctx_mgr = instrumenter(rt.method, rec) if deep else contextlib.nullcontext()
        results = []
        clip_rows = []
        maps_peak_pass = map_count() or 0
        w_pass0, c_pass0 = time.perf_counter(), time.process_time()
        with ctx_mgr:
            for e, clip, load_s in loaded_clips:
                reset_clip_runtime_caches(clip)
                maps_before = map_count() or 0
                w0, c0 = time.perf_counter(), time.process_time()
                res = rt.retarget(clip)
                wall_s = time.perf_counter() - w0
                cpu_s = time.process_time() - c0
                maps_after = map_count() or 0
                maps_peak_pass = max(maps_peak_pass, maps_before, maps_after)
                res.meta["input"] = dict(clip.meta["input"])
                res.meta["max_frames"] = args.max_frames
                results.append(res)
                tm = dict(res.timing)
                clip_rows.append({
                    "clip": e.name,
                    "clip_id": e.id,
                    "frames": int(clip.num_frames),
                    "tags": list(clip.tags),
                    "load_s": float(load_s),
                    "solve_s": float(tm["solve_s"]),
                    "solve_fps": float(clip.num_frames / tm["solve_s"]) if tm["solve_s"] > 0 else 0.0,
                    "compile_s": float(tm.get("compile_s", 0.0)),
                    "wall_s": float(wall_s),
                    "cpu_s": float(cpu_s),
                    "cpu_residency_pct": 100.0 * cpu_s / max(wall_s, 1e-9),
                    "maps_before": int(maps_before),
                    "maps_after": int(maps_after),
                    "stage_s": {k: float(v) for k, v in tm.items() if isinstance(v, (int, float))},
                    "diagnostics": to_jsonable(res.diagnostics),
                })
        pass_wall_s = time.perf_counter() - w_pass0
        pass_cpu_s = time.process_time() - c_pass0
        pass_solve_s = sum(r["solve_s"] for r in clip_rows)
        pass_compile_s = sum(r["compile_s"] for r in clip_rows)
        print(
            f"[profile_hoi] {pass_label}: solve={pass_solve_s:.3f}s ({total_frames / pass_solve_s:.1f} FPS), "
            f"wall={pass_wall_s:.3f}s ({total_frames / pass_wall_s:.1f} FPS), "
            f"cpu={pass_cpu_s:.3f}s ({100.0 * pass_cpu_s / max(pass_wall_s, 1e-9):.1f}% residency), "
            f"compile={pass_compile_s:.3f}s, maps={maps_peak_pass}",
            flush=True,
        )
        return {
            "label": pass_label,
            "solve_s": pass_solve_s,
            "compile_s": pass_compile_s,
            "wall_s": pass_wall_s,
            "cpu_s": pass_cpu_s,
            "cpu_residency_pct": 100.0 * pass_cpu_s / max(pass_wall_s, 1e-9),
            "peak_maps": maps_peak_pass,
            "clips": clip_rows,
            "substages": rec.snapshot() if deep else None,
            "results": results,
        }

    warmup_info = None
    for w_idx in range(max(int(args.warmup), 0)):
        wp = run_pass(f"warmup-{w_idx}", deep=False)
        if w_idx == 0:
            warmup_info = {k: wp[k] for k in ("solve_s", "compile_s", "wall_s", "cpu_s", "peak_maps")}

    hook_check = None
    if args.verify_hooks:
        hook_check = verify_instrumentation_bit_identical(rt, loaded_clips[0][1])
        print(f"[profile_hoi] Verified bit-identical hooks on {hook_check['clip']}", flush=True)

    repeats = max(int(args.repeats), 1)
    timed_passes = [run_pass(f"repeat-{r_idx}", deep=bool(args.deep_profile)) for r_idx in range(repeats)]

    # Pick median pass by solve_s (breaking ties by middle index) as the representative detailed breakdown.
    ordered = sorted(range(len(timed_passes)), key=lambda i: (timed_passes[i]["solve_s"], i))
    med_idx = ordered[len(ordered) // 2]
    med_pass = timed_passes[med_idx]
    final_results = med_pass["results"]

    work_checksum = float(sum(float(np.linalg.norm(r.q)) for r in final_results))
    solve_list = [p["solve_s"] for p in timed_passes]
    wall_list = [p["wall_s"] for p in timed_passes]
    cpu_list = [p["cpu_s"] for p in timed_passes]
    comp_list = [p["compile_s"] for p in timed_passes]
    res_list = [p["cpu_residency_pct"] for p in timed_passes]

    med_solve = float(statistics.median(solve_list))
    med_wall = float(statistics.median(wall_list))
    med_cpu = float(statistics.median(cpu_list))
    timing_agg = {
        "total_frames": int(total_frames),
        "setup_s": float(setup_s),
        "load_s": float(total_load_s),
        "median_solve_s": med_solve,
        "min_solve_s": float(min(solve_list)),
        "max_solve_s": float(max(solve_list)),
        "median_solve_fps": float(total_frames / med_solve) if med_solve > 0 else 0.0,
        "median_wall_s": med_wall,
        "min_wall_s": float(min(wall_list)),
        "max_wall_s": float(max(wall_list)),
        "median_wall_fps": float(total_frames / med_wall) if med_wall > 0 else 0.0,
        "median_cpu_s": med_cpu,
        "min_cpu_s": float(min(cpu_list)),
        "max_cpu_s": float(max(cpu_list)),
        "median_cpu_fps": float(total_frames / med_cpu) if med_cpu > 0 else 0.0,
        "median_steady_compile_s": float(statistics.median(comp_list)),
        "median_cpu_residency_pct": float(statistics.median(res_list)),
        "all_repeats": [
            {k: p[k] for k in ("label", "solve_s", "wall_s", "cpu_s", "compile_s", "cpu_residency_pct", "peak_maps")}
            for p in timed_passes
        ],
    }

    eval_payload = None
    ctx = None
    if args.eval:
        print(f"[profile_hoi] Scoring {len(final_results)} clip(s) with eval/hoi.py...", flush=True)
        t_ev0 = time.perf_counter()
        mcfg = load_metrics_config()
        mj_shared = getattr(rt.method, "_mj", None)
        ctx = build_context(args.robot, mj=mj_shared)
        eval_rows = []
        for (_, clip, _), res in zip(loaded_clips, final_results, strict=True):
            fq = {s: res.extra[f"floating_q_{s}"] for s in ("right", "left") if f"floating_q_{s}" in res.extra}
            row = evaluate_result(res, clip, ctx, f1=not args.no_f1, config=mcfg, floating_ref=fq or None)
            eval_rows.append(row)
        eval_s = time.perf_counter() - t_ev0
        summ = summarize(eval_rows, mcfg)
        md_tbl = (
            markdown_table({args.method: summ}, f"{args.method} ({len(eval_rows)} clips)", mcfg)
            + "\n"
            + per_clip_table({args.method: eval_rows}, [e.name for e, _, _ in loaded_clips], mcfg)
        )
        eval_payload = {
            "eval_s": float(eval_s),
            "summary": to_jsonable(summ),
            "per_clip": to_jsonable(eval_rows),
            "markdown_table": md_tbl,
        }
        print(
            f"[profile_hoi] Eval done in {eval_s:.2f}s: pass={summ.get('pass_count')}/{len(eval_rows)}, "
            f"pass_r2={summ.get('pass_r2_count')}/{len(eval_rows)}, "
            f"Contact@5/P2={summ.get('hands_contact5_p2')}, F1@5={summ.get('hands_f1_5')}",
            flush=True,
        )

    wrist = None
    if args.wrist_bound:
        from extreme_motion_retargeting.eval.robot_model import MjRobotModel
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

        mj = ctx.mj if ctx is not None else MjRobotModel(args.robot)
        wrist = wrist_bound(final_results, [c for _, c, _ in loaded_clips], mj, HOIRobotConfig.load(args.robot))
        if wrist is not None:
            print(f"[profile_hoi] Wrist bound: {wrist['outside_box_pct']:.2f}% outside the box, "
                  f"{wrist['at_limit_pct']:.2f}% at a limit, forearm {wrist['forearm_dev_deg']:.2f} deg off "
                  f"({wrist['hand_frames']} hand-frames)", flush=True)

    loadavg_end = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    peak_maps = max([p["peak_maps"] for p in timed_passes] + ([warmup_info["peak_maps"]] if warmup_info else [0]))
    body_dropped = getattr(getattr(getattr(rt.method, "body", None), "_compiled", None), "dropped", 0)

    clean_settings = {k: v for k, v in cfg.items() if k not in PARTS_SETTINGS}
    for pk in ("object_parts", "object_parts_arctic", "object_parts_humoto"):
        if pk in cfg and cfg[pk] is not None:
            clean_settings[f"{pk}_name"] = Path(cfg[pk]).name

    comparison = None
    base_data: dict[str, Any] = {}
    if args.baseline:
        if eval_payload is None:
            raise ValueError("--baseline requires --eval")
        base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        comparison = compare_against_baseline(
            eval_payload["summary"], eval_payload["per_clip"], timing_agg, base_data, args.budget_pct
        )

    report = to_jsonable({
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
        "work_checksum": work_checksum,
        "hook_verification": hook_check,
        "environment": {
            "platform": sys.platform,
            "python": platform.python_version(),
            "cpu_model": _cpu_model_name(),
            "cpu_count": os.cpu_count(),
            "pinned_core": pinned_core,
            "core_tier": core_tier,
            "loadavg_start": [round(x, 2) for x in loadavg_start],
            "loadavg_end": [round(x, 2) for x in loadavg_end],
            "peak_rss_gb": peak_rss_gb(),
            "peak_maps": int(peak_maps),
            "map_limit": int(map_limit() or 0),
            "body_programs_dropped": int(body_dropped),
            "dex_programs_dropped": int(PROGRAMS.dropped),
            "jax_caches_cleared": int(PROGRAMS.cleared),
        },
        "warmup": warmup_info,
        "timing": timing_agg,
        "per_clip_timing": med_pass["clips"],
        "substages": med_pass["substages"],
        "eval": eval_payload,
        "wrist_bound": wrist,
        "baseline_wrist_bound": base_data.get("wrist_bound"),
        "comparison": comparison,
    })

    paths.check_relative(report["settings"], "settings")
    md_text = format_markdown_report(report)
    print("\n" + md_text, flush=True)

    if args.out:
        stem = resolve_output_stem(args.out)
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        stem.with_suffix(".md").write_text(md_text, encoding="utf-8")
        if args.save_results:
            runs_dir = stem.parent / f"{stem.name}_runs"
            for res in final_results:
                res.save(runs_dir)
        print(f"[profile_hoi] Wrote {paths.show_path(stem.with_suffix('.json'))} and .md", flush=True)

    if args.enforce_budget and comparison is not None and not comparison["passed"]:
        print("[profile_hoi] Budget or gate check FAILED.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
