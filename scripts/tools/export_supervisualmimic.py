"""EMR results -> a SuperVisualMimic clip set (``<out-dir>/train``, ``<out-dir>/test``, ``manifest.json``).

Each :class:`~emr.tasks.parkour.ParkourResult` (heightfield terrain) or
:class:`~emr.tasks.locomotion.LocomotionResult` (flat ground) ``.npz`` becomes one ``<prefix>__<name>.npz`` that
SuperVisualMimic trains on (https://github.com/SuperVisualMimic/SuperVisualMimic, ``docs/DATA.md``): root and
joints at ``--fps`` (50) in the order of the robot's MJCF, the terrain as at most ``--max-boxes`` (16)
ground-resting yawed boxes in ``--num-variants`` (10) variants (variant 0 the fit, the others widened across the
reference's path without shrinking its support), and PHP's 15-way direction command per frame
(:mod:`emr.tasks.parkour.export_svm`).

``--input``: result files or directories, in order of preference (a clip stem found twice is taken from the first);
a path that does not exist as given is read relative to the outputs root (``EMR_OUTPUTS_DIR``, default
``outputs/``). ``--test-clips`` (stems or unique parts) go to ``test/`` and each group (the dataset task, e.g.
``PKO001``) adds evenly spaced clips up to ``--test-fraction`` of it. ``--exclude`` skips clips;
``--max-height-err`` skips clips whose boxes miss the terrain under the reference's path by more than that (m).
``--trim-idle-s 0.5`` cuts the standing ends of each clip, keeping 0.5 s around its motion.
``--ascii-names`` (default) folds the names to ASCII so every shell and OS can glob them; ``manifest.json`` keeps
each clip's original name, source folder, frames, box count and fit errors.

Examples::

    uv run python scripts/tools/export_supervisualmimic.py --input parkour/roboparty_rp1 --out-dir svm/rp1 --prefix rp1
    uv run python scripts/tools/export_supervisualmimic.py \\
        --input parkour/roboparty_rp1 parkour/all/roboparty_rp1 --out-dir svm/rp1_parkour --prefix rp1 \\
        --test-clips PKO008_梯形越障_斜坡_01 --max-height-err 0.10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True, help="result .npz files or directories, preferred first")
    ap.add_argument("--out-dir", required=True, help="clip set directory (relative: to the outputs root)")
    ap.add_argument("--fps", type=float, default=50.0, help="frame rate of the clips (SuperVisualMimic: 50)")
    ap.add_argument("--max-boxes", type=int, default=16, help="boxes per clip (SuperVisualMimic's pool: 16)")
    ap.add_argument("--num-variants", type=int, default=10, help="terrain variants (trained on 0-7, scored on 8-9)")
    ap.add_argument("--max-widen", type=float, default=0.30, help="largest widening of a variant's obstacle (m)")
    ap.add_argument(
        "--trim-idle-s",
        type=float,
        default=None,
        help="cut the standing ends, keeping this many seconds around the motion (default: whole clips)",
    )
    ap.add_argument("--prefix", default="emr", help="group of the clip names: <prefix>__<name>.npz")
    ap.add_argument(
        "--ascii-names", action=argparse.BooleanOptionalAction, default=True, help="fold clip names to ASCII"
    )
    ap.add_argument("--test-fraction", type=float, default=0.1, help="share of each group held out in test/")
    ap.add_argument("--test-clips", nargs="*", default=[], help="clips (stems or unique parts) put in test/")
    ap.add_argument("--exclude", nargs="*", default=[], help="clips (stems or unique parts) left out")
    ap.add_argument("--max-height-err", type=float, default=None, help="leave out clips whose path error is larger")
    ap.add_argument("--seed", type=int, default=0, help="seed of the terrain variants")
    ap.add_argument("--overwrite", action="store_true", help="replace the clips of a non-empty --out-dir")
    return ap.parse_args(argv)


def _resolve(path: str) -> Path:
    from emr import paths

    p = Path(path)
    return p if p.is_absolute() or p.exists() else paths.OUTPUTS_DIR / p


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from emr.paths import show_path
    from emr.tasks.parkour.export_svm import export_supervisualmimic_dir

    inputs = [_resolve(p) for p in args.input]
    if missing := [show_path(p) for p in inputs if not p.exists()]:
        print(f"error: no such input: {', '.join(missing)}", file=sys.stderr)
        return 2
    out = _resolve(args.out_dir)
    manifest = export_supervisualmimic_dir(
        inputs,
        out,
        prefix=args.prefix,
        ascii_names=args.ascii_names,
        test_fraction=args.test_fraction,
        test_clips=args.test_clips,
        exclude=args.exclude,
        max_height_err=args.max_height_err,
        seed=args.seed,
        overwrite=args.overwrite,
        fps=args.fps,
        max_boxes=args.max_boxes,
        num_variants=args.num_variants,
        max_widen=args.max_widen,
        trim_idle_s=args.trim_idle_s,
    )
    clips = manifest["clips"]
    boxes = [c["num_boxes"] for c in clips]
    errs = sorted(c["path_height_err_m"] for c in clips)
    print(
        f"{len(clips)} clips ({manifest['splits']['train']} train, {manifest['splits']['test']} test), "
        f"{manifest['frames']} frames ({manifest['frames'] / args.fps / 60:.1f} min) -> {show_path(out)}"
    )
    if clips:
        print(
            f"boxes per clip {min(boxes)}-{max(boxes)}; path height error median "
            f"{errs[len(errs) // 2] * 1000:.1f} mm, max {errs[-1] * 1000:.1f} mm"
        )
    for item in manifest["excluded"]:
        print(f"left out {item['original']}: {item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
