"""Fit the Eq. 8 thumb map of the dexterous initializer on recorded GRAB hands (CARD App. C protocol).

App. C (l.1457-1472) fits ``theta_thumb = A x + b`` "by ridge regression over 720 frames of
20 video clips", i.e. on real human thumbs, so that the map reproduces the per-frame
least-squares minimizer. The package default map is fitted on synthetic thumbs and is a
mean 13.4 deg off that minimizer on GRAB, which leaves the robot thumb far from its anchors
in ``q^init`` and, through the warm start ``1/2 q^- + 1/2 q^init``, in every solved frame.

The clips are disjoint from every evaluation clip: they are the first ``--num-clips``
sequences of the bench selection rule (``datasets.grab.select_clips``: right-hand contact
>= 1 s, round-robin over objects in SHA-1 order) after removing the evaluation manifest and
``--exclude``. Each clip is loaded like the bench (30 fps, contact crop), ``--frames-per-clip``
evenly spaced frames are taken (36 x 20 = 720), the targets are the App. C minimizers, and
the held-out error of the protocol is measured on ``--heldout`` left-out clips first.

``--robot`` picks the robot hand (default ``sharpa_wave``). The shipped SHARPA Wave map
``extreme_motion_retargeting/configs/dexterous/thumb_maps/sharpa_wave_grab_s1.json``
was fitted this way with ``--hand-template subject`` (720 training frames from 20 s1 clips, held-out
error 2.53 deg mean). A refit reproduces it to about 5e-6 in ``A`` / ``b`` (not bit for bit across
thread counts), so the shipped file is kept for the published numbers; ``meta`` records the fit time.
Writes ``--out`` (``.json`` or ``.npz``; default: a new file under the cache root, so the shipped map
is only replaced on purpose).

Example::

    uv run python scripts/setup/fit_thumb_map.py --hand-template subject
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from extreme_motion_retargeting.datasets.grab import (
    DEFAULT_TARGET_FPS,
    list_sequences,
    load_grab_sequence,
    read_manifest,
    relative_sequence_path,
    resolve_grab_root,
    select_clips,
    sequence_stats,
)
from extreme_motion_retargeting.eval.grab_bench import DEFAULT_MANIFEST
from extreme_motion_retargeting.paths import CACHE_DIR, resolve_repo_path, show_path, use_relative_warning_paths
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.thumb_map import fit_thumb_map_on_hands

# Clips evaluated outside the manifest (the 3-clip GRAB bed; mug_lift is also in the manifest).
DEFAULT_EXCLUDE = ("s1/banana_eat_1.npz", "s1/cup_pour_1.npz", "s1/mug_lift.npz")


def resolve(path: Path) -> Path:
    return resolve_repo_path(path)


def show(path: Path) -> str:
    return show_path(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grab-root", type=Path, default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)")
    p.add_argument("--mano-dir", type=Path, default=None, help="directory with MANO_RIGHT.pkl (default $EMR_MANO_DIR or <data>/body_models)")
    p.add_argument("--subjects", nargs="+", default=["s1"])
    p.add_argument("--exclude-manifest", type=Path, nargs="*", default=[DEFAULT_MANIFEST],
                   help="manifests whose clips are never used for the fit (evaluation sets)")
    p.add_argument("--exclude", nargs="*", default=list(DEFAULT_EXCLUDE), help="further clips never used")
    p.add_argument("--num-clips", type=int, default=20)
    p.add_argument("--frames-per-clip", type=int, default=36)
    p.add_argument("--heldout", type=int, default=4, help="clips left out to measure the held-out error")
    p.add_argument("--min-contact-s", type=float, default=1.0)
    p.add_argument("--fps", type=float, default=DEFAULT_TARGET_FPS)
    p.add_argument("--hand-template", choices=("auto", "subject", "mean"), default="auto")
    p.add_argument("--robot", default="sharpa_wave", help="robot hand config")
    p.add_argument("--out", type=Path, default=None, help="default: <cache>/thumb_maps/<robot>_grab_s1.json")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    use_relative_warning_paths()
    args = parse_args(argv)
    root = resolve_grab_root(args.grab_root)
    excluded = {relative_sequence_path(c, root) for c in args.exclude}
    for m in args.exclude_manifest:
        excluded |= set(read_manifest(resolve(m)))
    candidates = [s for s in list_sequences(root, args.subjects) if s not in excluded]
    stats = [sequence_stats(s, root) for s in candidates]
    chosen = select_clips(stats, args.num_clips, args.min_contact_s)
    if len(chosen) < args.num_clips:
        raise SystemExit(f"only {len(chosen)} eligible clips outside the evaluation sets")
    assert not set(chosen) & excluded

    robot = RobotHand.from_config(args.robot, dtype=torch.float32)
    t0 = time.perf_counter()
    hands = []
    for s in chosen:
        ep = load_grab_sequence(s, root, mano_dir=args.mano_dir, fps=args.fps, hand_template=args.hand_template,
                                load_table=False)
        hands.append(ep.hand)
        print(f"  {s}: {ep.num_frames} frames ({time.perf_counter() - t0:.0f}s)", flush=True)
    meta = {
        "source": "grab",
        "subjects": list(args.subjects),
        "fps": float(args.fps),
        "crop": "contact",
        "hand_template": args.hand_template,
        "excluded_manifests": [show(resolve(m)) for m in args.exclude_manifest],
        "excluded_clips": sorted(set(args.exclude)),
        "selection": "datasets.grab.select_clips on the remaining sequences",
    }
    m = fit_thumb_map_on_hands(robot, hands, chosen, frames_per_clip=args.frames_per_clip, heldout=args.heldout,
                               meta=meta)
    out = m.save(resolve(args.out) if args.out else CACHE_DIR / "thumb_maps" / f"{args.robot}_grab_s1.json")
    fmt = lambda d: {k: round(v, 2) for k, v in d.items()}  # noqa: E731
    print(f"train frames {m.meta['num_frames']}, train error deg {fmt(m.meta['train_error_deg'])}")
    if "heldout_error_deg" in m.meta:
        print(f"held-out ({len(m.meta['heldout_clips'])} clips, {m.meta['heldout_frames']} frames) "
              f"error deg {fmt(m.meta['heldout_error_deg'])}")
    print(f"wrote {show(out)} ({time.perf_counter() - t0:.0f}s)")
    assert not any(Path(c).is_absolute() for c in m.meta["train_clips"]), "absolute clip paths in meta"


if __name__ == "__main__":
    main()
