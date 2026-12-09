"""SMPL-X / SOMA -> humanoid: whole-body locomotion retargeting on frax (GMR-style entry point).

Inputs (any mix of one body model):

* ``--motion``: AMASS-like SMPL-X ``.npz`` files or SOMA-X ``.npz`` animations, or directories of
  them (as given, else relative to the repository, else to the data root ``EMR_DATA_DIR`` and its
  ``datasets/<task>/`` folders, e.g. ``lafan1_smplx``); the format is read from each file (see
  :func:`extreme_motion_retargeting.human.smplx.read_smplx_npz`,
  :func:`extreme_motion_retargeting.human.soma.load_soma_npz`);
* ``--grab``: GRAB sequences (``s1/apple_lift``), full body with hands from ``body.params`` and the
  subject template, subsampled to 30 fps (``--grab-fps``).

Each clip is run through the body model's forward kinematics (hand joints kept), scaled per subject
to the robot and retargeted by :class:`extreme_motion_retargeting.tasks.locomotion.LocomotionRetargeter`
with the registered config of ``<body model> -> <robot>`` (or ``--config``). ``--devices N`` batches the
clips over N CPU devices with frax's ``OfflineRetargeter`` (more cores, more frames per second); with
one device the clips are solved one after the other. Self-collision avoidance is on by default
(``--no-self-collision`` turns it off; ``--self-collision`` is accepted and changes nothing);
``--spheres`` picks another collision sphere set of the robot config (e.g.
``fitted_collision_geoms``: the 4 MJCF sole spheres per G1 foot instead of the foot support points).

``--smooth-output`` (off by default) filters each solved trajectory before it is written, for playback and
demo videos: a Savitzky-Golay filter of ``--smooth-window`` frames (default 9: 0.3 s at 30 fps) on the joints
and the root, joints clipped to their limits, and a smooth root lift that keeps the robot's lowest floor point
no lower than in the solved trajectory (:mod:`extreme_motion_retargeting.tasks.locomotion.postfilter`). It
removes one-frame jerks at foot contact changes at the price of a little tracking accuracy; without the flag
the output is the solved trajectory, unchanged. The filter is not part of the solve time.

``--window-repair`` (off by default) re-solves short windows (21 frames) around the one-frame pops that the
per-frame solve cannot avoid (a self-collision row switching on at a cross-step, a joint at its speed cap): a
smooth correction of the window minimises tracking error plus acceleration and jerk, with joint limits, joint
speed limits, floor and self-collision as constraints over the whole window
(:mod:`extreme_motion_retargeting.tasks.locomotion.window_repair`). Frames outside the repaired windows are
unchanged; a window whose limits, floor or self-collision would be worse than the solve's is kept as solved.
It runs before ``--smooth-output`` and is not part of the solve time (``window_repair`` in summary.json).

Writes ``<out-dir>/<clip>.npz`` (:class:`~extreme_motion_retargeting.tasks.locomotion.LocomotionResult`:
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
import shutil
import sys
import time
from pathlib import Path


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
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.motion and not args.grab:
        print("nothing to do: pass --motion and/or --grab", file=sys.stderr)
        return 2
    if args.devices < 1:
        raise SystemExit("--devices must be >= 1")
    if args.smooth_output and (args.smooth_window % 2 != 1 or args.smooth_window < 3):
        raise SystemExit("--smooth-window must be odd and >= 3")
    # JAX: CPU, float64, single-threaded XLA, N CPU devices; before JAX initialises.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from extreme_motion_retargeting.solvers import configure_jax_env, set_cpu_device_count

    configure_jax_env()
    n_dev = set_cpu_device_count(args.devices)
    import torch
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.datasets.grab import load_grab_body
    from extreme_motion_retargeting.human.soma import load_motion_npz
    from extreme_motion_retargeting.tasks.locomotion.config import resolve_locomotion_config
    from extreme_motion_retargeting.tasks.locomotion.engine import LocomotionRetargeter

    torch.set_num_threads(max(1, min(args.devices, 4)))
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
    t0 = time.perf_counter()
    motions = [load_motion_npz(f, model_dir=args.body_models) for f in files]
    names = [f.stem for f in files]
    for seq in args.grab:
        motions.append(load_grab_body(seq, args.grab_root, target_fps=args.grab_fps, model_dir=args.body_models))
        names.append("grab_" + seq.replace("/", "_").removesuffix(".npz"))
    if args.max_frames:
        motions = [m.slice(0, args.max_frames) for m in motions]
    load_s = time.perf_counter() - t0
    print(f"loaded {len(motions)} clips ({sum(m.num_frames for m in motions)} frames) in {load_s:.1f} s", flush=True)
    t0 = time.perf_counter()
    human_models = sorted({m.human_model for m in motions})
    if len(human_models) != 1:
        raise SystemExit(f"one body model per run, got {human_models}")
    eng = LocomotionRetargeter(
        args.robot,
        args.config,
        human_model=human_models[0],
        self_collision=args.self_collision,
        spheres=args.spheres,
        floor=False if args.no_floor else None,
    )
    if eng.config.human_model != human_models[0]:
        raise SystemExit(
            f"config {eng.config.path} is for {eng.config.human_model!r}, the motions are {human_models[0]!r}"
        )
    build_s, devices, t0 = time.perf_counter() - t0, min(args.devices, n_dev), time.perf_counter()
    results = eng.retarget_many(motions, devices=devices, bucket=args.bucket)
    total_s = time.perf_counter() - t0
    repair_s = 0.0
    if args.window_repair:  # after the solve, before --smooth-output; not in the solve time
        from extreme_motion_retargeting.tasks.locomotion.window_repair import window_repair

        t0 = time.perf_counter()
        results = [window_repair(eng, r, eng.frames(m)) for r, m in zip(results, motions, strict=True)]
        repair_s = time.perf_counter() - t0
    smooth_s = 0.0
    if args.smooth_output:  # after the solve; not in the solve time
        t0 = time.perf_counter()
        results = [eng.smooth(r, window=args.smooth_window) for r in results]
        smooth_s = time.perf_counter() - t0
    out_dir = Path(args.out_dir) if args.out_dir else Path("smplx_to_robot") / args.robot
    out_dir = out_dir if out_dir.is_absolute() else paths.OUTPUTS_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "robot": args.robot,
        "config": eng.config.path,
        "self_collision": args.self_collision,
        "floor": eng.floor,
        "spheres": eng.model.spheres,
        "devices": devices,
        "load_s": load_s,
        "build_s": build_s,
        "retarget_wall_s": total_s,
        "clips": {},
    }
    if args.config is not None:  # keep the IK config next to the results (scripts/eval/locomotion.py reads it)
        shutil.copyfile(resolve_locomotion_config(args.config), out_dir / "config.json")
    if args.smooth_output:
        summary["post_filter"] = {"type": "savgol", "window": args.smooth_window, "wall_s": smooth_s}
    if args.window_repair:
        summary["window_repair"] = {
            "wall_s": repair_s,
            "repair_s": sum(r.timing["window_repair_s"] for r in results),
            "compile_s": sum(r.timing["window_repair_compile_s"] for r in results),
        }
    for name, res in zip(names, results, strict=True):
        res.save(out_dir / f"{name}.npz")
        checks = eng.sanity(res.q)
        summary["clips"][name] = {
            "frames": res.num_frames,
            "fps": res.fps,
            "clip_params": res.meta["clip_params"],
            "timing": res.timing,
            "sanity": checks,
        }
        if args.smooth_output:
            summary["clips"][name]["post_filter"] = res.meta["post_filter"]
        if args.window_repair:
            wr = res.meta["window_repair"]
            keys = ("pops", "windows", "kept", "rejected", "reasons", "kept_windows")
            summary["clips"][name]["window_repair"] = {k: wr[k] for k in keys}
        print(
            f"{name:32s} T={res.num_frames:6d} leg={res.meta['clip_params']['leg_scale']:.3f} "
            f"root_z={checks['root_z_median']:.3f} "
            f"sphere_min={checks.get('sphere_bottom_min', float('nan')) * 1e3:6.1f}mm "
            f"limit_viol={checks['limit_violation_config']:.1e} nonfinite={int(checks['nonfinite'])}",
            flush=True,
        )
    frames = sum(r.num_frames for r in results)
    batches = {r.timing["batch_index"]: r.timing for r in results}  # one batch per frame rate
    solve = sum(t["batch_solve_s"] for t in batches.values())
    compile_s = sum(t["batch_compile_s"] for t in batches.values())
    summary.update(frames=frames, solve_s=solve, compile_s=compile_s, solve_fps=frames / max(solve, 1e-12))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    print(
        f"{frames} frames: solve {solve:.2f} s ({frames / max(solve, 1e-12):.0f} fps on {devices} device(s)), "
        f"compile {compile_s:.1f} s; wrote {paths.show_path(out_dir)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
