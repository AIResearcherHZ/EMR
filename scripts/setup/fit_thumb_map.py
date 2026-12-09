"""Fit the Eq. 8 thumb map of the dexterous initializer on recorded GRAB hands (CARD App. C protocol)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from extreme_motion_retargeting.paths import (
    CACHE_DIR,
    CONFIG_DIR,
    resolve_repo_path,
    show_path,
    use_relative_warning_paths,
)

DEFAULT_EXCLUDE, DEFAULT_MANIFEST = (
    ("s1/banana_eat_1.npz", "s1/cup_pour_1.npz", "s1/mug_lift.npz"),
    CONFIG_DIR / "dexterous" / "grab_eval_30.txt",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        (
            "--grab-root",
            dict(
                type=Path, default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)"
            ),
        ),
        (
            "--mano-dir",
            dict(
                type=Path,
                default=None,
                help="directory with MANO_RIGHT.pkl (default $EMR_MANO_DIR or <data>/body_models)",
            ),
        ),
        ("--subjects", dict(nargs="+", default=["s1"])),
        (
            "--exclude-manifest",
            dict(
                type=Path,
                nargs="*",
                default=[DEFAULT_MANIFEST],
                help="manifests whose clips are never used for the fit (evaluation sets)",
            ),
        ),
        ("--exclude", dict(nargs="*", default=list(DEFAULT_EXCLUDE), help="further clips never used")),
        ("--num-clips", dict(type=int, default=20)),
        ("--frames-per-clip", dict(type=int, default=36)),
        ("--heldout", dict(type=int, default=4, help="clips left out to measure the held-out error")),
        ("--min-contact-s", dict(type=float, default=1.0)),
        ("--fps", dict(type=float, default=30.0)),
        ("--hand-template", dict(choices=("auto", "subject", "mean"), default="auto")),
        ("--robot", dict(default="sharpa_wave", help="robot hand config")),
        ("--out", dict(type=Path, default=None, help="default: <cache>/thumb_maps/<robot>_grab_s1.json")),
    ):
        p.add_argument(flag, **kw)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    use_relative_warning_paths()
    args = parse_args(argv)
    import torch

    from extreme_motion_retargeting.datasets.grab import (
        list_sequences,
        load_grab_sequence,
        read_manifest,
        relative_sequence_path,
        resolve_grab_root,
        select_clips,
        sequence_stats,
    )
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.tasks.dexterous.thumb_map import fit_thumb_map_on_hands

    root = resolve_grab_root(args.grab_root)
    excluded = {relative_sequence_path(c, root) for c in args.exclude} | {
        s for m in args.exclude_manifest for s in read_manifest(resolve_repo_path(m))
    }
    chosen = select_clips(
        [sequence_stats(s, root) for s in list_sequences(root, args.subjects) if s not in excluded],
        args.num_clips,
        args.min_contact_s,
    )
    if len(chosen) < args.num_clips:
        raise SystemExit(f"only {len(chosen)} eligible clips outside the evaluation sets")
    robot, t0 = RobotHand.from_config(args.robot, dtype=torch.float32), time.perf_counter()
    hands = [
        load_grab_sequence(
            s, root, mano_dir=args.mano_dir, fps=args.fps, hand_template=args.hand_template, load_table=False
        ).hand
        for s in chosen
    ]
    meta = {
        "source": "grab",
        "subjects": list(args.subjects),
        "fps": float(args.fps),
        "crop": "contact",
        "hand_template": args.hand_template,
        "excluded_manifests": [show_path(resolve_repo_path(m)) for m in args.exclude_manifest],
        "excluded_clips": sorted(set(args.exclude)),
        "selection": "datasets.grab.select_clips on the remaining sequences",
    }
    out = fit_thumb_map_on_hands(
        robot, hands, chosen, frames_per_clip=args.frames_per_clip, heldout=args.heldout, meta=meta
    ).save(resolve_repo_path(args.out) if args.out else CACHE_DIR / "thumb_maps" / f"{args.robot}_grab_s1.json")
    print(f"wrote {show_path(out)} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()
