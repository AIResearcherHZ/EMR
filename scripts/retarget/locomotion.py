"""SMPL-X / SOMA -> humanoid: whole-body locomotion retargeting on frax (GMR-style entry point).

Inputs (any mix of one body model):

* ``--motion``: AMASS-like SMPL-X ``.npz`` files, SOMA-X ``.npz`` animations, or canonical ``hoi_dataset``
  v2 whole-body ``.npz`` files (``omomo``, ``parahome``, ``grab``, ``arctic``), or directories of them (as given,
  else relative to the repository, else to the data root ``EMR_DATA_DIR`` and its ``datasets/<task>/`` folders,
  e.g. ``lafan1_smplx``); the format is read from each file (see :func:`emr.human.smplx.read_smplx_npz`,
  :func:`emr.human.soma.load_soma_npz`, :func:`emr.datasets.hoi_body.load_hoi_body`);
* ``--grab``: GRAB sequences (``s1/apple_lift``), full body with hands from ``body.params`` and the
  subject template, subsampled to 30 fps (``--grab-fps``).

Each clip is run through the body model's forward kinematics (hand joints kept), scaled per subject
to the robot and retargeted by :class:`emr.tasks.locomotion.LocomotionRetargeter`
with the registered config of ``<body model> -> <robot>`` (or ``--config``). ``--devices N`` batches the
clips over N CPU devices with frax's ``OfflineRetargeter`` (more cores, more frames per second); with
one device the clips are solved one after the other. Self-collision avoidance is on by default
(``--no-self-collision`` turns it off; ``--self-collision`` is accepted and changes nothing);
``--spheres`` picks another collision sphere set of the robot config (e.g.
``fitted_collision_geoms``: the 4 MJCF sole spheres per G1 foot instead of the foot support points).

``--smooth-output`` (off by default) filters each solved trajectory before it is written, for playback and
demo videos: a Savitzky-Golay filter of ``--smooth-window`` frames (default 9: 0.3 s at 30 fps) on the joints
and the root, joints clipped to their limits, and a smooth root lift that keeps the robot's lowest floor point
no lower than in the solved trajectory (:mod:`emr.tasks.locomotion.postfilter`). It
removes one-frame jerks at foot contact changes at the price of a little tracking accuracy; without the flag
the output is the solved trajectory, unchanged. The filter is not part of the solve time.

``--window-repair`` (off by default) re-solves short windows (21 frames) around the one-frame pops that the
per-frame solve cannot avoid (a self-collision row switching on at a cross-step, a joint at its speed cap): a
smooth correction of the window minimises tracking error plus acceleration and jerk, with joint limits, joint
speed limits, floor and self-collision as constraints over the whole window
(:mod:`emr.tasks.locomotion.window_repair`). Frames outside the repaired windows are
unchanged; a window whose limits, floor or self-collision would be worse than the solve's is kept as solved.
It runs before ``--smooth-output`` and is not part of the solve time (``window_repair`` in summary.json).

Checkpoint / resume protection is on by default: clips whose valid ``<out-dir>/<clip>.npz`` already exists
with matching robot and solver settings are skipped unless ``--overwrite`` is passed, corrupted outputs are
automatically re-solved, and pending clips are saved atomically in chunks of ``--chunk-size`` (default 64)
alongside an up-to-date ``<out-dir>/summary.json``.

Writes ``<out-dir>/<clip>.npz`` (:class:`~emr.tasks.locomotion.LocomotionResult`:
``q`` = base position, base wxyz quaternion, joints in ``joint_names`` order) and
``<out-dir>/summary.json`` (timing and quick sanity checks per clip). ``--out-dir`` is relative to the
outputs root (``EMR_OUTPUTS_DIR``, default ``outputs/``) unless absolute.

Examples::

    uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion lafan1_smplx --devices 4
    uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion lafan1_smplx/walk1_subject1.npz \\
        --no-self-collision --out-dir locomotion/g1_no_sca
    uv run python scripts/retarget/locomotion.py --robot unitree_g1 --grab s1/apple_lift s1/airplane_fly_1
    uv run python scripts/retarget/locomotion.py --robot unitree_h2 --motion 100style_soma_bench800
    uv run python scripts/retarget/locomotion.py --robot unitree_g1 --motion lafan1_soma --smooth-output \\
        --out-dir locomotion/g1_smoothed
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
    ap.add_argument("--robot", default="unitree_g1", help="registered humanoid (params.ROBOTS)")
    ap.add_argument("--motion", nargs="*", default=[], help="SMPL-X or SOMA-X .npz files or directories")
    ap.add_argument("--grab", nargs="*", default=[], help="GRAB sequences, e.g. s1/apple_lift")
    ap.add_argument(
        "--grab-root", default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)"
    )
    ap.add_argument("--grab-fps", type=float, default=30.0, help="GRAB frame rate after subsampling 120 fps")
    ap.add_argument(
        "--config", default=None, help="locomotion IK config (default: registry <body model of the clips> -> robot)"
    )
    ap.add_argument("--out-dir", default=None, help="output directory (default <outputs>/smplx_to_robot/<robot>)")
    ap.add_argument(
        "--self-collision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="self-collision avoidance (default on; --no-self-collision: off, about 25-40 %% more frames per "
        "second, most on one thread)",
    )
    ap.add_argument("--no-floor", action="store_true", help="drop the floor constraint")
    ap.add_argument("--spheres", default=None, help="collision sphere set of the robot config")
    ap.add_argument("--devices", type=int, default=1, help="CPU devices to batch clips over")
    ap.add_argument("--bucket", type=int, default=None, help="pad clip lengths to multiples of this")
    ap.add_argument("--max-frames", type=int, default=None, help="keep the first N frames of each clip")
    ap.add_argument("--body-models", default=None, help="folder with smplx/ (default $EMR_BODY_MODELS_DIR)")
    ap.add_argument(
        "--smooth-output",
        action="store_true",
        help="filter each solved trajectory before writing it (Savitzky-Golay on joints and root, joint "
        "limits and floor kept); off by default: the solved trajectory is written unchanged",
    )
    ap.add_argument(
        "--smooth-window",
        type=int,
        default=9,
        help="filter length in frames for --smooth-output (odd; default 9: 0.3 s at 30 fps)",
    )
    ap.add_argument(
        "--window-repair",
        action="store_true",
        help="re-solve short windows around one-frame pops (constraint switches, speed caps) after the solve; "
        "off by default: the solved trajectory is written unchanged",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="re-solve clips whose valid output .npz already exists (default: resume and skip existing clips)",
    )
    ap.add_argument(
        "--chunk-size",
        type=int,
        default=64,
        help="flush solved clips and summary.json to disk every N pending clips (default 64; 0 = all at once)",
    )
    return ap.parse_args(argv)


def _read_prev_summary(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "summary.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


def _try_resume_locomotion(
    path: Path, args: argparse.Namespace, explicit_cfg_path: str | None
) -> tuple[Any | None, str | None]:
    """Return ``(LocomotionResult, None)`` when ``path`` is intact and matches ``args``, else ``(None, reason)``."""
    import numpy as np

    from emr.tasks.locomotion.config import load_locomotion_config
    from emr.tasks.locomotion.result import LocomotionResult

    if not path.is_file():
        return None, None
    try:
        res = LocomotionResult.load(path)
    except (OSError, EOFError, zipfile.BadZipFile, ValueError, KeyError, json.JSONDecodeError):
        return None, "corrupt or unreadable .npz"
    if res.num_frames <= 0 or not np.isfinite(res.q).all():
        return None, "empty or non-finite trajectory"
    if res.robot != args.robot:
        return None, f"robot mismatch ({res.robot!r} != {args.robot!r})"
    if explicit_cfg_path is not None and res.meta.get("config") != explicit_cfg_path:
        return None, "config changed"
    if bool(res.meta.get("self_collision", True)) != bool(args.self_collision):
        return None, "self_collision setting changed"
    if args.spheres is not None and res.meta.get("spheres") != args.spheres:
        return None, "spheres setting changed"
    stored_floor = res.meta.get("floor_constraint")
    if args.no_floor:
        if stored_floor is not False:
            return None, "floor_constraint setting changed"
    elif stored_floor is False:
        hm = res.meta.get("human_model")
        try:
            if args.config:
                cfg = load_locomotion_config(args.config)
            elif isinstance(hm, str) and hm:
                cfg = load_locomotion_config(hm, args.robot)
            else:
                cfg = None
            if cfg is not None and cfg.floor.constraint:
                return None, "floor_constraint setting changed"
        except (OSError, KeyError, ValueError):
            pass
    pf = res.meta.get("post_filter")
    if args.smooth_output:
        if not isinstance(pf, dict) or int(pf.get("window", -1)) != int(args.smooth_window):
            return None, "smooth-output setting changed"
    elif pf is not None:
        return None, "smooth-output setting changed"
    wr = res.meta.get("window_repair")
    if args.window_repair:
        if not isinstance(wr, dict):
            return None, "window-repair setting changed"
    elif wr is not None:
        return None, "window-repair setting changed"
    if res.meta.get("max_frames") != args.max_frames:
        return None, "max-frames setting changed"
    return res, None


def _clip_summary_entry(
    res: Any, args: argparse.Namespace, checks: dict[str, Any] | None = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "frames": res.num_frames,
        "fps": res.fps,
        "clip_params": res.meta.get("clip_params"),
        "timing": res.timing,
    }
    if checks is not None:
        entry["sanity"] = checks
    if args.smooth_output and "post_filter" in res.meta:
        entry["post_filter"] = res.meta["post_filter"]
    if args.window_repair and "window_repair" in res.meta:
        wr = res.meta["window_repair"]
        keys = ("pops", "windows", "kept", "rejected", "reasons", "kept_windows")
        entry["window_repair"] = {k: wr[k] for k in keys if k in wr}
    return entry


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.motion and not args.grab:
        print("nothing to do: pass --motion and/or --grab", file=sys.stderr)
        return 2
    if args.devices < 1:
        raise SystemExit("--devices must be >= 1")
    if args.chunk_size < 0:
        raise SystemExit("--chunk-size must be >= 0")
    if args.smooth_output and (args.smooth_window % 2 != 1 or args.smooth_window < 3):
        raise SystemExit("--smooth-window must be odd and >= 3")

    from emr import paths
    from emr.io import atomic_write_bytes, atomic_write_json
    from emr.tasks.locomotion.config import load_locomotion_config, resolve_locomotion_config

    paths.use_relative_warning_paths()
    files: list[Path] = []
    for item in args.motion:
        # as given, else relative to the repository, else relative to the data root (task layout included)
        p = next(
            (c for c in (Path(item), paths.resolve_repo_path(item), paths.resolve_data_path(item)) if c.exists()), None
        )
        if p is None:
            raise SystemExit(f"motion not found: {item}")
        files += sorted(p.glob("*.npz")) if p.is_dir() else [p]
    files = [f for f in files if f.name != "conversion_summary.npz"]
    specs: list[tuple[str, Any, str]] = [("motion", f, f.stem) for f in files]
    for seq in args.grab:
        specs.append(("grab", seq, "grab_" + seq.replace("/", "_").removesuffix(".npz")))

    out_dir = Path(args.out_dir) if args.out_dir else Path("smplx_to_robot") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    explicit_cfg_path = load_locomotion_config(args.config).path if args.config is not None else None
    prev_summary = _read_prev_summary(out_dir)
    prev_clips = prev_summary.get("clips", {}) if isinstance(prev_summary.get("clips"), dict) else {}

    resumed: dict[str, Any] = {}
    pending: list[tuple[str, Any, str]] = []
    for kind, src, name in specs:
        if not args.overwrite:
            existing, reason = _try_resume_locomotion(out_dir / f"{name}.npz", args, explicit_cfg_path)
            if existing is not None:
                resumed[name] = existing
                print(f"{name:32s} T={existing.num_frames:6d} exists, skipped", flush=True)
                continue
            if reason is not None:
                print(f"{name:32s} re-solving ({reason})", flush=True)
        pending.append((kind, src, name))

    summary_clips: dict[str, Any] = {}
    for _, _, name in specs:
        if name not in resumed:
            continue
        res = resumed[name]
        prev_entry = prev_clips.get(name)
        if isinstance(prev_entry, dict) and prev_entry.get("frames") == res.num_frames:
            summary_clips[name] = prev_entry
        else:
            summary_clips[name] = _clip_summary_entry(res, args)

    if not pending:
        first_res = next(iter(resumed.values()), None)
        summary: dict[str, Any] = {
            "robot": args.robot,
            "config": first_res.meta.get("config") if first_res is not None else explicit_cfg_path,
            "self_collision": args.self_collision,
            "floor": first_res.meta.get("floor_constraint", not args.no_floor)
            if first_res is not None
            else (not args.no_floor),
            "spheres": first_res.meta.get("spheres") if first_res is not None else args.spheres,
            "devices": args.devices,
            "resumed_clips": len(resumed),
            "solved_clips": 0,
            "frames": sum(r.num_frames for r in resumed.values()),
            "solve_s": 0.0,
            "compile_s": 0.0,
            "clips": summary_clips,
        }
        atomic_write_json(out_dir / "summary.json", summary, indent=1, sort_keys=True)
        print(
            f"all {len(resumed)} clip(s) already exist in {paths.show_path(out_dir)} (pass --overwrite to re-solve)",
            flush=True,
        )
        return 0

    # JAX: CPU, float64, single-threaded XLA, N CPU devices; before JAX initialises.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from emr.solvers import configure_jax_env, set_cpu_device_count

    configure_jax_env()
    n_dev = set_cpu_device_count(args.devices)
    import torch

    from emr.datasets.grab import load_grab_body
    from emr.human.soma import load_motion_npz
    from emr.tasks.locomotion.engine import LocomotionRetargeter

    torch.set_num_threads(max(1, min(args.devices, 4)))
    devices = min(args.devices, n_dev)
    step = len(pending) if args.chunk_size == 0 else max(args.chunk_size, devices)

    eng: LocomotionRetargeter | None = None
    expected_human_model: str | None = None
    load_s = build_s = total_s = repair_s = smooth_s = 0.0
    repair_solve_s = repair_compile_s = 0.0
    solve_s = compile_s = 0.0
    solved_frames = solved_clips = 0

    def _write_summary() -> None:
        assert eng is not None
        ordered_clips = {name: summary_clips[name] for _, _, name in specs if name in summary_clips}
        payload: dict[str, Any] = {
            "robot": args.robot,
            "config": eng.config.path,
            "self_collision": args.self_collision,
            "floor": eng.floor,
            "spheres": eng.model.spheres,
            "devices": devices,
            "load_s": load_s,
            "build_s": build_s,
            "retarget_wall_s": total_s,
            "resumed_clips": len(resumed),
            "solved_clips": solved_clips,
            "frames": solved_frames,
            "solve_s": solve_s,
            "compile_s": compile_s,
            "solve_fps": solved_frames / max(solve_s, 1e-12),
            "clips": ordered_clips,
        }
        if args.smooth_output:
            payload["post_filter"] = {"type": "savgol", "window": args.smooth_window, "wall_s": smooth_s}
        if args.window_repair:
            payload["window_repair"] = {
                "wall_s": repair_s,
                "repair_s": repair_solve_s,
                "compile_s": repair_compile_s,
            }
        atomic_write_json(out_dir / "summary.json", payload, indent=1, sort_keys=True)

    for chunk_start in range(0, len(pending), step):
        chunk = pending[chunk_start : chunk_start + step]
        t0 = time.perf_counter()
        motions = []
        chunk_names: list[str] = []
        for kind, src, name in chunk:
            if kind == "motion":
                m = load_motion_npz(src, model_dir=args.body_models)
            else:
                m = load_grab_body(src, args.grab_root, target_fps=args.grab_fps, model_dir=args.body_models)
            if args.max_frames:
                m = m.slice(0, args.max_frames)
            motions.append(m)
            chunk_names.append(name)
        chunk_load_s = time.perf_counter() - t0
        load_s += chunk_load_s
        print(
            f"loaded {len(motions)} clips ({sum(m.num_frames for m in motions)} frames) in {chunk_load_s:.1f} s",
            flush=True,
        )

        human_models = sorted({m.human_model for m in motions})
        if len(human_models) != 1:
            raise SystemExit(f"one body model per run, got {human_models}")
        if expected_human_model is None:
            expected_human_model = human_models[0]
        elif human_models[0] != expected_human_model:
            raise SystemExit(f"one body model per run, got {[expected_human_model, human_models[0]]}")

        if eng is None:
            t0 = time.perf_counter()
            eng = LocomotionRetargeter(
                args.robot,
                args.config,
                human_model=expected_human_model,
                self_collision=args.self_collision,
                spheres=args.spheres,
                floor=False if args.no_floor else None,
            )
            if eng.config.human_model != expected_human_model:
                raise SystemExit(
                    f"config {eng.config.path} is for {eng.config.human_model!r}, the motions are "
                    f"{expected_human_model!r}"
                )
            build_s = time.perf_counter() - t0
            if args.config is not None:  # keep the IK config next to the results (scripts/eval/locomotion.py reads it)
                atomic_write_bytes(out_dir / "config.json", resolve_locomotion_config(args.config).read_bytes())
            for name, res in resumed.items():
                if "sanity" not in summary_clips[name]:
                    summary_clips[name]["sanity"] = eng.sanity(res.q)

        t0 = time.perf_counter()
        results = eng.retarget_many(motions, devices=devices, bucket=args.bucket)
        total_s += time.perf_counter() - t0
        batches = {r.timing["batch_index"]: r.timing for r in results}  # one batch per frame rate in this chunk
        solve_s += sum(t["batch_solve_s"] for t in batches.values())
        compile_s += sum(t["batch_compile_s"] for t in batches.values())

        if args.window_repair:  # after the solve, before --smooth-output; not in the solve time
            from emr.tasks.locomotion.window_repair import window_repair

            t0 = time.perf_counter()
            results = [window_repair(eng, r, eng.frames(m)) for r, m in zip(results, motions, strict=True)]
            repair_s += time.perf_counter() - t0
            repair_solve_s += sum(r.timing["window_repair_s"] for r in results)
            repair_compile_s += sum(r.timing["window_repair_compile_s"] for r in results)
        if args.smooth_output:  # after the solve; not in the solve time
            t0 = time.perf_counter()
            results = [eng.smooth(r, window=args.smooth_window) for r in results]
            smooth_s += time.perf_counter() - t0

        for name, res in zip(chunk_names, results, strict=True):
            if args.max_frames is not None:
                res.meta["max_frames"] = int(args.max_frames)
            res.save(out_dir / f"{name}.npz")
            checks = eng.sanity(res.q)
            summary_clips[name] = _clip_summary_entry(res, args, checks=checks)
            solved_frames += res.num_frames
            solved_clips += 1
            print(
                f"{name:32s} T={res.num_frames:6d} leg={res.meta['clip_params']['leg_scale']:.3f} "
                f"root_z={checks['root_z_median']:.3f} "
                f"sphere_min={checks.get('sphere_bottom_min', float('nan')) * 1e3:6.1f}mm "
                f"limit_viol={checks['limit_violation_config']:.1e} nonfinite={int(checks['nonfinite'])}",
                flush=True,
            )
        _write_summary()

    resumed_note = f" (resumed {len(resumed)}, solved {solved_clips})" if resumed else ""
    print(
        f"{solved_frames} frames: solve {solve_s:.2f} s ({solved_frames / max(solve_s, 1e-12):.0f} fps on {devices} "
        f"device(s)), compile {compile_s:.1f} s{resumed_note}; wrote {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
