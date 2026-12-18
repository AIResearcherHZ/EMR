"""Whole-body HOI (GRAB, ARCTIC, HUMOTO) -> humanoid with dexterous hands, with a registered HOI method.

For every clip of a clip list (``--clips hoi_small17`` (default), ``hoi_grab22``, ``hoi_arctic4``, any clip list path,
or clip ids ``grab:s1/cup_drink_1`` / ``arctic:s01/box_use_01``) the clip is loaded (SMPL-X body, both MANO hands,
contact anchors, the object's parts, the table if any; preprocessing, not timed), retargeted by ``--method`` (default
``hand_first``; ``hand_first_fast``: the same cascade with fewer iterations; ``two_stage`` (alias ``arch_b``): keyframed
hand stage, held-object-as-link body solve and finger refit; ``decoupled``: body and hands solved independently) and
stored as ``<outputs>/<out-dir>/<method><tag>/<clip>.npz/.json``. A clip whose result exists is skipped unless
``--overwrite``.

Speed: every method reports ``timing.solve_s``, the solve-only time over the clip's real frames (no JIT compile,
preprocessing, start-up or writing); the summary prints frames / solve_s per clip and over all clips.

Cores: ``--cores 0-3`` (a CPU list; pick idle cores, each process needs a few GB of memory) runs one process per clip,
at most one per core at a time, each pinned to its core with JAX / BLAS single-threaded (a fresh process per clip
bounds memory: compiled programs accumulate over clips). ``--clips-per-process N`` lets each worker run N clips before
a fresh one takes over, which saves the start-up and most of the compilation of the later clips. A worker that fails
on a clip stops there: the rest of its batch is not run (run again; stored results are skipped). Without ``--cores``
everything runs in this process. Pinning to cores is Linux only: on macOS and Windows ``--cores`` sets how many
workers run at once. On Linux, wrap wide runs in ``systemd-run --user --scope -p MemoryMax=...``.

Object geometry: ``--object-parts DIR`` (convex parts of GRAB objects, ``DIR/<object>/``), ``--arctic-parts DIR``
(``DIR/<object>/<body>/``) and ``--humoto-parts DIR``. Method settings: ``--set key=value`` (JSON values; the method's
``DEFAULTS``).

Examples::

    uv run python scripts/retarget/hoi.py --clips hoi_small17 --cores 0-3 \\
        --object-parts <GRAB parts folder> --arctic-parts <ARCTIC parts folder>
    uv run python scripts/retarget/hoi.py --clips grab:s1/cup_drink_1@132-1018 --object-parts <GRAB parts folder> \\
        --set smooth=false --tag _nosmooth
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from emr._platform import peak_rss_gb, pin_process_to_cores


def parse_cores(text: str | None) -> list[int]:
    """CPU list text (``0-3,8``) -> core ids; empty or None -> []."""
    out: list[int] = []
    for part in filter(None, (text or "").split(",")):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line (module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--clips",
        nargs="+",
        default=["hoi_small17"],
        help="clip lists (hoi_small17, a path) and / or clip ids (grab:s1/cup_drink_1, arctic:s01/box_use_01)",
    )
    ap.add_argument(
        "--method",
        default="hand_first",
        help="registered HOI method (hand_first, hand_first_fast, two_stage, decoupled)",
    )
    ap.add_argument("--robot", default="unitree_g1_sharpa_wave", help="HOI robot (configs/robots/<name>.json)")
    ap.add_argument("--out-dir", default="hoi", help="relative to the outputs root (default: hoi)")
    ap.add_argument("--tag", default="", help="suffix of the run folder <method><tag>")
    ap.add_argument("--object-parts", default=None, help="convex parts folder of GRAB objects (setting object_parts)")
    ap.add_argument(
        "--arctic-parts",
        default=None,
        help="convex parts folder of ARCTIC objects, <dir>/<object>/<body>/ (setting object_parts_arctic)",
    )
    ap.add_argument(
        "--humoto-parts",
        default=None,
        help="convex parts folder of HUMOTO objects (setting object_parts_humoto; "
        "scripts/data/hoi/humoto_object_parts.py writes <data>/datasets/hoi/humoto_parts)",
    )
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="method settings (JSON values)")
    ap.add_argument("--max-frames", type=int, default=None, help="keep the first frames only (quick runs)")
    ap.add_argument(
        "--hand-template",
        default="auto",
        choices=("auto", "subject", "mean"),
        help="GRAB MANO hand template: the subject's, the mean, or auto (the subject's when it is on disk)",
    )
    ap.add_argument("--cores", default=None, help="CPU list (e.g. 0-3): one worker per core, pinned to it on Linux")
    ap.add_argument(
        "--clips-per-process",
        type=int,
        default=1,
        help="with --cores: clips a worker process runs before a fresh one takes over (default 1; "
        "more saves the start-up and most of the compilation of the later clips)",
    )
    ap.add_argument("--overwrite", action="store_true", help="solve clips whose result exists again")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def expand_clips(items: list[str]) -> list:
    """Clip list names / paths and clip ids (``grab:s1/cup_drink_1``, ``arctic:s01/box_use_01``, a GRAB
    sequence ``s1/cup_drink_1`` or a clip name) -> clip entries
    (:mod:`emr.datasets.hoi_clips`)."""

    from emr.datasets.hoi_clips import expand

    return expand(items)


def method_config(args: argparse.Namespace) -> dict:
    """The method settings of the command line: the parts folders (absolute at run time only; the
    results keep relative paths) and every ``--set key=value``."""
    cfg: dict = {}
    for attr, key in (
        ("object_parts", "object_parts"),
        ("arctic_parts", "object_parts_arctic"),
        ("humoto_parts", "object_parts_humoto"),
    ):
        val = getattr(args, attr)
        if val is not None:
            cfg[key] = str(Path(val).resolve())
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


def run_dir(args: argparse.Namespace) -> Path:
    """The run folder ``<outputs>/<out-dir>/<method><tag>``."""

    from emr import paths

    return paths.OUTPUTS_DIR / args.out_dir / f"{args.method}{args.tag}"


def _load_resumable_hoi(out: Path, name: str) -> tuple[dict | None, str | None]:
    """Return ``(info, None)`` when both ``<name>.json`` and ``<name>.npz`` are intact, else ``(None, reason)``."""
    from emr.io import is_valid_npz

    js, npz = out / f"{name}.json", out / f"{name}.npz"
    if not js.is_file() and not npz.is_file():
        return None, None
    if not js.is_file():
        return None, "missing .json sidecar"
    if not is_valid_npz(npz, required_keys=("q",)):
        return None, "missing or corrupt .npz"
    try:
        info = json.loads(js.read_text(encoding="utf-8"))
        timing = info.get("timing")
        if not isinstance(info, dict) or not isinstance(timing, dict):
            return None, "malformed .json"
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None, "corrupt .json"
    return info, None


def run_clips(args: argparse.Namespace, entries: list) -> list[dict]:
    """Retarget and store the clips in this process (existing results are skipped unless ``--overwrite``);
    one summary row per clip."""

    from emr import paths
    from emr.datasets.hoi_clips import load_hoi_clip
    from emr.tasks.hoi import HOIRetargeter

    out = run_dir(args)
    rt: HOIRetargeter | None = None
    rows = []
    for e in entries:
        name = e.name
        if not args.overwrite:
            info, reason = _load_resumable_hoi(out, name)
            if info is not None:
                rows.append(
                    {"clip": name, "status": "exists", **{k: info["timing"].get(k) for k in ("solve_s", "frames")}}
                )
                print(f"{name}: exists", flush=True)
                continue
            if reason is not None:
                print(f"{name}: re-solving ({reason})", flush=True)
        if rt is None:
            rt = HOIRetargeter(args.robot, config=method_config(args), method=args.method)
        t0 = time.perf_counter()
        clip = load_hoi_clip(e, hand_template=args.hand_template, max_frames=args.max_frames)
        load_s, t1 = time.perf_counter() - t0, time.perf_counter()
        res, wall = rt.retarget(clip), time.perf_counter() - t1
        res.timing.update(load_s=load_s, wall_s=wall)
        res.diagnostics["peak_rss_gb"] = peak_rss_gb()
        res.meta.setdefault(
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
        res.meta["max_frames"] = args.max_frames
        path = res.save(out)
        rows.append({"clip": name, "status": "done", "solve_s": res.timing["solve_s"], "frames": res.timing["frames"]})
        print(
            f"{name}: {clip.num_frames} frames, solve {res.timing['solve_s']:.2f} s ({res.timing['fps']:.1f} FPS), "
            f"wall {wall:.1f} s -> {paths.show_path(path)}",
            flush=True,
        )
    return rows


def strip_args(argv: list[str]) -> list[str]:
    """Command line without ``--clips ...`` / ``--cores X`` (a worker gets its own)."""
    out, skip = [], False
    for a in argv:
        if a in ("--clips", "--cores"):
            skip = True
            continue
        if skip and not a.startswith("--"):
            continue
        skip = False
        out.append(a)
    return out


def main(argv: list[str] | None = None) -> int:
    """Run the clips in this process, or in one pinned worker process per core, and print the speed summary."""
    args = parse_args(argv)
    from emr.paths import show_path, use_relative_warning_paths

    use_relative_warning_paths()
    entries, cores = expand_clips(args.clips), parse_cores(args.cores)
    if args.worker or not cores:
        if len(cores) == 1:
            pin_process_to_cores(cores)
        if "torch" in sys.modules:
            sys.modules["torch"].set_num_threads(1)
        rows = run_clips(args, entries)
    else:
        out = run_dir(args)
        per = max(int(args.clips_per_process), 1)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        base = strip_args(argv if argv is not None else sys.argv[1:])
        queue = []
        for e in entries:
            if not args.overwrite:
                info, reason = _load_resumable_hoi(out, e.name)
                if info is not None:
                    print(f"{e.name}: exists", flush=True)
                    continue
                if reason is not None:
                    print(f"{e.name}: re-solving ({reason})", flush=True)
            queue.append(e)
        running = {}
        failed = []
        while queue or running:
            for core in cores:
                if core not in running and queue:
                    batch, queue = queue[:per], queue[per:]
                    running[core] = (
                        subprocess.Popen(
                            [
                                sys.executable,
                                __file__,
                                "--worker",
                                *base,
                                "--cores",
                                str(core),
                                "--clips",
                                *(e.id for e in batch),
                            ],
                            env=env,
                        ),
                        ", ".join(e.name for e in batch),
                    )
            time.sleep(1.0)
            for core, (p, name) in list(running.items()):
                if p.poll() is not None:
                    if p.returncode:
                        failed.append((name, p.returncode))
                    del running[core]
        if failed:
            print(f"clips failed: {failed}", file=sys.stderr)
            return 1
        rows = []
        for e in entries:
            info, _ = _load_resumable_hoi(out, e.name)
            if info is not None:
                rows.append({"clip": e.name, **{k: info["timing"].get(k) for k in ("solve_s", "frames")}})
    done = [r for r in rows if r.get("solve_s")]
    if done:
        frames, solve = sum(r["frames"] for r in done), sum(r["solve_s"] for r in done)
        print(
            f"{len(done)} clips, {frames:.0f} frames, solve {solve:.1f} s: {frames / solve:.1f} FPS "
            f"(solve-only, one core per clip), {solve / len(done):.1f} s per clip -> {show_path(run_dir(args))}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
