"""Dexterous retargeting of GRAB / ARCTIC / OakInk2 clips (MANO hands) to robot hands.

For every selected clip: rebuild the hand with MANO, extract the contact anchors (App. I proximity rule, 4.5 mm,
cached unless ``--no-anchor-cache``), retarget with the frax solver (CARD's objective) and grade the trajectory with
the App. G metrics against the same anchors.

Methods: ``contact_surface`` (Hand mesh + Object mesh; needs ``--object-parts``, the default when they are given),
``interaction_mesh`` (Keypoints + Object mesh; needs ``--object-parts``), ``contact_frax`` (Hand mesh only, the
anchors' pseudo-object as the object) and ``contact_surface_strict``. With both hands (``--sides right left``)
``contact_surface`` runs the alternating two-hand solve (``--pair-rounds``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from extreme_motion_retargeting.paths import (
    CONFIG_DIR,
    OUTPUTS_DIR,
    resolve_repo_path,
    show_path,
    use_relative_warning_paths,
)

METHODS: dict[str, str] = {
    "contact_frax": "fast",
    "contact_surface": "surface",
    "contact_surface_strict": "surface_strict",
}
IM_METHOD, ROBOT, HUMAN = "interaction_mesh", "sharpa_wave", "mano"
LABELS = {
    "contact_frax": "CARD + frax",
    "contact_surface": "Anchors on a keypoint prior + surface polish",
    "contact_surface_strict": "Anchors on a keypoint prior + strict surface polish",
    IM_METHOD: "Interaction mesh (keypoints + object mesh)",
}
ROWS = [
    ("Contact rate (%) ↑", "contact_rate", "rate"),
    ("Correct region (%) ↑", "correct_region_rate", "rate"),
    ("In-cone (%) ↑", "in_cone_rate", "rate"),
    ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
    ("Penetration (mm) ↓", "pen_mm_tab1", "mm"),
    ("Correct pad (%) ↑", "correct_pad_rate", "rate"),
    ("Anchor-frames", "n_anchor_frames", "count"),
    ("Clips", "n_clips", "count"),
]
ROBOT_TITLES = {
    "sharpa_wave": "SHARPA Wave",
    "unitree_dex5": "Unitree Dex5-1",
    "wuji_hand2": "Wuji Hand 2.2",
    "rp_hand": "RoboParty RP Hand",
    "linker_hand_l20": "Linker Hand L20",
    "linker_hand_o6": "Linker Hand O6",
    "brainco_revo2": "BrainCo Revo2",
}
DEFAULT_MANIFEST = CONFIG_DIR / "datasets" / "grab_manifest.json"
ARCTIC_MANIFEST, OAKINK2_MANIFEST = (
    DEFAULT_MANIFEST.with_name("arctic_s01_use.json"),
    DEFAULT_MANIFEST.with_name("oakink2_sub48.json"),
)
_CLI_SPECS = (
    ("--dataset", dict(choices=("grab", "arctic", "oakink2"), default="grab", help="dataset of the clips")),
    ("--robot", dict(choices=tuple(ROBOT_TITLES), default=ROBOT, help="robot hand (default: SHARPA Wave)")),
    (
        "--grab-root",
        dict(type=Path, default=None, help="GRAB root (default $EMR_GRAB_DIR or <data>/raw_datasets/dexterous/grab)"),
    ),
    (
        "--arctic-root",
        dict(
            type=Path,
            default=None,
            help="ARCTIC arctic_data/data directory (default $EMR_ARCTIC_DIR or <data>/raw_datasets/dexterous/arctic)",
        ),
    ),
    (
        "--oakink2-root",
        dict(
            type=Path,
            default=None,
            help="OakInk2 data directory (default $EMR_OAKINK2_DIR or <data>/raw_datasets/dexterous/oakink2)",
        ),
    ),
    (
        "--mano-dir",
        dict(
            type=Path, default=None, help="directory with MANO_RIGHT.pkl (default $EMR_MANO_DIR or <data>/body_models)"
        ),
    ),
    (
        "--manifest",
        dict(
            type=Path,
            default=DEFAULT_MANIFEST,
            help="clip manifest (relative paths resolve against the repository root; default: the tracked 100-clip "
            "manifest)",
        ),
    ),
    ("--rebuild-manifest", dict(action="store_true", help="re-select the clips and overwrite --manifest")),
    ("--clips", dict(nargs="+", default=None, help="clips relative to the dataset root (overrides --manifest)")),
    ("--num-clips", dict(type=int, default=100, help="number of clips (first N of the manifest)")),
    ("--subjects", dict(nargs="+", default=None, help="subjects considered when building the manifest")),
    (
        "--min-contact-s",
        dict(type=float, default=1.0, help="selection: minimum right-hand contact duration in GRAB's labels (s)"),
    ),
    ("--fps", dict(type=float, default=30.0, help="target frame rate (divides 120)")),
    (
        "--crop",
        dict(
            choices=("contact", "none"),
            default="contact",
            help="cut each clip to the hand's contact window +- --contact-pad-s",
        ),
    ),
    ("--contact-pad-s", dict(type=float, default=0.5, help="padding (s) around the contact window of --crop contact")),
    ("--max-frames", dict(type=int, default=None, help="keep only the first N frames of each clip (quick runs)")),
    (
        "--hand-template",
        dict(
            choices=("auto", "subject", "mean"),
            default="auto",
            help="MANO hand shape: the subject's, the mean hand, or auto (the dataset's choice)",
        ),
    ),
    (
        "--methods",
        dict(
            nargs="+",
            choices=tuple(METHODS) + (IM_METHOD,),
            default=None,
            help="default: contact_surface with --object-parts (Hand mesh + Object mesh), else contact_frax (Hand "
            "mesh only); interaction_mesh = Keypoints + Object mesh",
        ),
    ),
    (
        "--frax-set",
        dict(
            nargs="+",
            default=None,
            metavar="KEY=VALUE",
            help="override FraxSettings fields of every frax variant run (e.g. surface_iters=0, prior_first=0)",
        ),
    ),
    (
        "--task-config",
        dict(
            type=Path, default=None, help="dexterous task config JSON (default: the registry's mano -> --robot config)"
        ),
    ),
    (
        "--thumb-map",
        dict(
            default=None,
            help="Eq. 8 thumb map (.json / .npz, repo-relative or absolute) overriding the task config's; 'synthetic' "
            "= the default map fitted on synthetic thumbs (cached)",
        ),
    ),
    (
        "--proximity-threshold",
        dict(type=float, default=0.0045, help="contact distance in m (default: 0.0045, the App. I GRAB rule)"),
    ),
    (
        "--onset-sync-mode",
        dict(
            choices=("first", "last"),
            default="last",
            help="contact onsets of one grasp (within 0.2 s) move to the group's last (default) or first onset",
        ),
    ),
    ("--no-anchor-cache", dict(action="store_true", help="always recompute the contact anchors")),
    (
        "--pen-fill",
        dict(
            choices=("cavity", "none"),
            default="cavity",
            help="Eq. 18 on open-cavity objects: also against the cavity-filled solid (default) or shell only",
        ),
    ),
    ("--threads", dict(type=int, default=1, help="torch threads of this process (JAX always uses one)")),
    ("--no-resume", dict(action="store_true", help="rerun clips whose per-clip result already exists")),
    (
        "--out-dir",
        dict(
            type=Path,
            default=OUTPUTS_DIR / "grab_to_robot_hand",
            help="output folder (per-clip results under <dataset>_runs<tag>, summary tables next to them)",
        ),
    ),
    ("--tag", dict(default="", help="suffix of the output file names")),
    (
        "--object-parts",
        dict(
            type=Path,
            default=None,
            help="folder with <object>/collision.json (or <object>/mesh.stl) convex parts: collide with the real "
            "object instead of the anchor pseudo-object (relative to the repository)",
        ),
    ),
    ("--object-max-planes", dict(type=int, default=32, help="planes kept per convex part")),
    (
        "--fix-penetration",
        dict(
            action="store_true",
            help="solve on a penetration-corrected human hand and the anchors extracted from it; the metrics still "
            "grade against the original anchors",
        ),
    ),
    (
        "--anchor-source",
        dict(
            choices=("mesh", "keypoints"),
            default="mesh",
            help="anchors the solver sees: App. I from the hand mesh (default) or from keypoints + object mesh",
        ),
    ),
    (
        "--sides",
        dict(
            nargs="+",
            choices=("right", "left"),
            default=None,
            help="hands to retarget (default right; for OakInk2 the hands each manifest clip lists)",
        ),
    ),
    (
        "--no-score",
        dict(
            action="store_true",
            help="timing runs: retarget without grading; every clip is solved again and written to "
            "<dataset>_runs<tag>_timing",
        ),
    ),
    (
        "--pair-rounds",
        dict(
            type=int,
            default=None,
            help="two-hand clips: rounds of the alternating symmetric solve (0: each hand alone; default 2 when "
            "contact_surface runs on both hands)",
        ),
    ),
    ("--pair-margin-mm", dict(type=float, default=2.0, help="hand-hand margin of --pair-rounds (split in two)")),
    ("--pair-weight", dict(type=float, default=100.0, help="weight (per mm) of the hand-hand rows of --pair-rounds")),
    (
        "--fast-prep",
        dict(
            action="store_true",
            help="reuse the per-object preparation (shell, distance grids, surface polish warm-up) across the clips "
            "of this process: identical results, less time per clip",
        ),
    ),
    (
        "--queue",
        dict(
            type=Path,
            default=None,
            help="worker mode: claim clips from this folder, so several processes with the same arguments share the "
            "clip list; each writes its own summary",
        ),
    ),
    (
        "--order",
        dict(
            choices=("manifest", "object"),
            default="manifest",
            help="clip order: as listed, or grouped by object (reuses the object's grids and programs on consecutive "
            "clips)",
        ),
    ),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the command line."""
    p = argparse.ArgumentParser(description=__doc__)
    for flag, kw in _CLI_SPECS:
        p.add_argument(flag, **kw)
    args = p.parse_args(argv)
    args.methods = list(
        dict.fromkeys(args.methods or ["contact_surface" if args.object_parts is not None else "contact_frax"])
    )
    if IM_METHOD in args.methods and args.object_parts is None:
        p.error(f"--methods {IM_METHOD} needs --object-parts")
    if args.sides is None:
        args.sides = ["right", "left"] if args.dataset == "oakink2" else ["right"]
    if args.dataset in ("oakink2", "arctic"):
        if args.fix_penetration or args.anchor_source != "mesh" or args.rebuild_manifest:
            p.error(
                f"--dataset {args.dataset} does not support --fix-penetration, --anchor-source keypoints or "
                "--rebuild-manifest"
            )
        if args.manifest == DEFAULT_MANIFEST:
            args.manifest = OAKINK2_MANIFEST if args.dataset == "oakink2" else ARCTIC_MANIFEST
    return args


def aggregate(xs):
    """Pool clip metrics; rates are fractions in [0, 1], distances in mm."""
    from extreme_motion_retargeting.eval import aggregate as agg

    return agg(xs)


def fmt(v, kind: str) -> str:
    """Display format of a metric value (the benchmark's units: %, cm, cm/s, deg)."""
    return (
        "–"
        if (v is None or (isinstance(v, float) and not math.isfinite(v)))
        else {"rate": f"{100 * v:.1f}", "mm": f"{v:.2f}", "count": f"{int(v)}", "fps": f"{v:.1f}"}[kind]
    )


def solver_config(args: argparse.Namespace, base):
    """The task config's objective with the CLI overrides (thumb map)."""
    cfg = base.replace(
        **(
            {}
            if args.thumb_map is None
            else {"init_thumb_map": None if args.thumb_map == "synthetic" else args.thumb_map}
        )
    )
    if cfg.init_thumb_map is not None and not resolve_repo_path(cfg.init_thumb_map).is_file():
        raise SystemExit(
            f"thumb map {cfg.init_thumb_map} not found (pass --thumb-map synthetic or refit with "
            "scripts/setup/fit_thumb_map.py)"
        )
    return cfg


def bimanual_summary(
    robot,
    run_dir: Path,
    rows: list[dict],
    metrics: dict,
    methods: list[str],
    pair_rounds: int = 0,
    paired: list[str] | None = None,
) -> list[str]:
    """Per-hand App. G tables and the gap between the two robot hands (both sides retargeted). ``paired``: the methods
    that had the two-hand solve of ``pair_rounds`` rounds (default: every method); the others are labelled as solved
    one hand at a time.
    """
    import numpy as np
    from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm

    out = [
        "",
        "Per hand:",
        "",
        "| Metric | " + " | ".join(f"{LABELS[m]} {s}" for m in methods for s in ("right", "left")) + " |",
        "|---|" + "---:|" * (2 * len(methods)),
    ]
    per = {
        (m, s): aggregate([mc for mc, r in zip(metrics[m], rows, strict=False) if r.get("side", "right") == s])
        for m in methods
        for s in ("right", "left")
    }
    out += [
        f"| {lab} | " + " | ".join(fmt(per[(m, s)].get(k), kind) for m in methods for s in ("right", "left")) + " |"
        for lab, k, kind in ROWS
    ]
    by_seq: dict[str, dict[str, str]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], {})[r.get("side", "right")] = r["clip"]
    for m in methods:
        gaps = []
        for sides in by_seq.values():
            if {"right", "left"} <= set(sides):
                with np.load(run_dir / f"{sides['right']}.npz") as a, np.load(run_dir / f"{sides['left']}.npz") as b:
                    gaps.append(hand_gap_mm(robot, a[f"q_{m}"], b[f"q_{m}"]))
        if gaps:
            g = np.concatenate(gaps)
            how = (
                f"two-hand solve, {pair_rounds} rounds"
                if pair_rounds and (paired is None or m in paired)
                else "the hands are solved independently"
            )
            out += [
                "",
                f"{LABELS[m]}: hand-hand gap over {len(gaps)} two-hand clips: frames with overlap "
                f"{100 * np.mean(g < 0):.1f}%, overlap > 5 mm {100 * np.mean(g < -5):.1f}%, deepest "
                f"{max(0.0, -g.min()):.1f} mm (collision capsules; {how}).",
            ]
    return out


def pair_job_order(jobs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The jobs with each sequence's right hand before its left one (the two-hand solve starts from the right-hand job
    and hands the left result on), each sequence at the place of its first job; the order of the sequences and of
    their other jobs is kept. ``--sides right left`` jobs come back unchanged.
    """
    by_seq: dict[str, list[str]] = {}
    for seq, side in jobs:
        by_seq.setdefault(seq, []).append(side)
    return [
        (seq, side) for seq, _ in jobs if seq in by_seq for side in sorted(by_seq.pop(seq), key=lambda s: s != "right")
    ]


def trajectory_frames(rows: list[dict]) -> int:
    """Trajectory frames of the result rows: a two-hand time step is one frame (both hands of a sequence share one crop
    window, so a sequence counts its longest hand clip once); one-hand runs: the sum of the clips' frames.
    """
    per_seq: dict[str, int] = {}
    for r in rows:
        per_seq[r["sequence"]] = max(per_seq.get(r["sequence"], 0), int(r["frames"]))
    return sum(per_seq.values())


def job_object(seq: str, entries: dict | None) -> str:
    """The object of a clip for ``--order object``: the ``object`` (or ``object_id``) field of its manifest entry when
    the manifest lists entries (OakInk2, or any dataset whose manifest names the object), else the clip name's first
    word (GRAB ``s1/apple_lift.npz`` -> apple, ARCTIC ``s01/box_use_01`` -> box).
    """
    c = (entries or {}).get(seq)
    return (
        str(c.get("object") or c.get("object_id"))
        if isinstance(c, dict) and (c.get("object") or c.get("object_id"))
        else Path(str(seq)).name.split("_")[0]
    )


def claim(folder: Path, label: str) -> bool:
    """Atomically claim clip ``label`` in ``folder`` (worker mode); False when another process has."""
    try:
        fd = os.open(folder / f"{label}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def _typed_sets(obj, pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if not hasattr(obj, key):
            raise SystemExit(f"unknown setting {key!r} for {type(obj).__name__}")
        cur = getattr(obj, key)
        out[key] = (value.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(value)
    return out


def main(argv: list[str] | None = None) -> None:
    """Retarget the selected clips and write the trajectories, per-clip metrics and the summary tables."""
    use_relative_warning_paths()
    args = parse_args(argv)
    import numpy as np
    import torch
    from extreme_motion_retargeting import params
    from extreme_motion_retargeting.contact.pipeline import ContactPipelineConfig
    from extreme_motion_retargeting.contact.postprocess import PostprocessConfig
    from extreme_motion_retargeting.datasets.grab import read_manifest, resolve_grab_root, resolved_hand_template
    from extreme_motion_retargeting.eval.bench import human_eq18, to_jsonable
    from extreme_motion_retargeting.eval.grab_bench import (
        GRAB_CACHE_VERSION,
        RESULT_VERSION,
        clip_from_episode,
        clip_label,
        code_fingerprint,
        load_clip,
        make_grab_clip,
        path_digest,
        select_sequences,
        settings_key,
    )
    from extreme_motion_retargeting.geometry.cavity import CAVITY_FILL_VERSION
    from extreme_motion_retargeting.human.mano import resolve_mano_path
    from extreme_motion_retargeting.prep import FAST_PREP_ENV
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.solvers.jax_setup import PROGRAMS
    from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings, load_task_config
    from extreme_motion_retargeting.tasks.dexterous.pipeline import KEYPOINTS, DexterousPipeline, clip_object

    if args.fast_prep:
        os.environ[FAST_PREP_ENV] = "1"
    torch.set_num_threads(max(1, args.threads))
    task_path = args.task_config or params.task_config_path("dexterous", HUMAN, args.robot)
    task = load_task_config(resolve_repo_path(task_path))
    if args.frax_set:
        task = replace(
            task, frax={name: replace(st, **_typed_sets(st, args.frax_set)) for name, st in task.frax.items()}
        )
    cfg, arctic, oakink2 = solver_config(args, task.objective), args.dataset == "arctic", args.dataset == "oakink2"
    if arctic:
        from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence, resolve_arctic_root

        root = resolve_arctic_root(args.arctic_root)
    elif oakink2:
        from extreme_motion_retargeting.datasets.oakink2 import (
            load_oakink2_clip,
            read_oakink2_manifest,
            resolve_oakink2_root,
        )

        root = resolve_oakink2_root(args.oakink2_root)
    else:
        root = resolve_grab_root(args.grab_root)
    out_dir = resolve_repo_path(args.out_dir)
    run_dir = out_dir / (f"{args.dataset}_runs{args.tag}" + ("_timing" if args.no_score else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    pipeline = (
        ContactPipelineConfig(
            postprocess=replace(PostprocessConfig.for_source("proximity"), onset_sync_mode=args.onset_sync_mode)
        )
        if args.onset_sync_mode != PostprocessConfig().onset_sync_mode
        else None
    )
    settings = {
        "version": RESULT_VERSION,
        "fps": args.fps,
        "crop": args.crop,
        "contact_pad_s": args.contact_pad_s,
        "max_frames": args.max_frames,
        "hand_template": args.hand_template,
        "proximity_threshold": args.proximity_threshold,
        "onset_sync_mode": args.onset_sync_mode,
        "pen_fill": args.pen_fill,
        "task_config": show_path(resolve_repo_path(task_path)),
        "solver_config": cfg.to_dict(),
        "frax": {m: task.settings(METHODS[m]).__dict__ for m in args.methods if m in METHODS},
        "grab_cache_version": GRAB_CACHE_VERSION,
        "cavity_fill_version": CAVITY_FILL_VERSION,
        "code": code_fingerprint(),
        "grab_root": path_digest(root),
        "mano_model": path_digest(resolve_mano_path(args.mano_dir)),
    }
    if args.robot != ROBOT:
        settings.update(robot=args.robot)
    if arctic or oakink2:
        settings[f"{args.dataset}_root"] = settings.pop("grab_root")
        settings.update(dataset=args.dataset)
    contact_hands = "both" if len(set(args.sides)) > 1 else None
    if args.anchor_source != "mesh":
        settings.update(anchor_source=args.anchor_source)
    if args.fix_penetration:
        from extreme_motion_retargeting.human.penetration_fix import PenetrationFixSettings

        settings.update(penetration_fix=PenetrationFixSettings().to_dict())
    if args.sides != ["right"]:
        settings.update(sides=list(args.sides), contact_hands=contact_hands)
    if args.pair_rounds is None:
        args.pair_rounds = (
            2
            if (
                any(METHODS.get(m, m) == "surface" for m in args.methods)
                and len(set(args.sides)) > 1
                and not args.fix_penetration
                and args.anchor_source == "mesh"
            )
            else 0
        )
    if args.pair_rounds > 0:
        if args.fix_penetration or args.anchor_source != "mesh":
            raise SystemExit("--pair-rounds does not support --fix-penetration or --anchor-source keypoints")
        settings.update(
            pair_rounds=args.pair_rounds,
            pair_margin_mm=args.pair_margin_mm,
            pair_weight=args.pair_weight,
            pair_window=True,
            pair_window_pad=2,
            pair_window_slack_mm=1.0,
            pair_window_tol=[1e-4, 1e-3, 1e-2],
            pair_window_tail=32,
            pair_window_blend=8,
            pair_shared_program=True,
        )
    parts_dir = None if args.object_parts is None else resolve_repo_path(args.object_parts)
    if parts_dir is not None:
        settings.update(object_parts=show_path(parts_dir), object_max_planes=args.object_max_planes)
    kp_prior = any(task.settings(METHODS[m]).init_source == "keypoints" for m in args.methods if m in METHODS)
    if kp_prior and parts_dir is None:
        raise SystemExit("init_source 'keypoints' (e.g. --methods contact_surface) needs --object-parts")
    kp_settings = InteractionMeshSettings() if (IM_METHOD in args.methods or kp_prior) else None
    if kp_settings is not None:
        settings.update(interaction_mesh=kp_settings.to_dict())
    key, manifest, oak_clips = settings_key(settings), resolve_repo_path(args.manifest), None
    if arctic:
        sequences = (args.clips or read_manifest(manifest))[: args.num_clips]
    elif oakink2:
        oak_clips = {c["id"]: c for c in read_oakink2_manifest(manifest)}
        sequences = (args.clips or list(oak_clips))[: args.num_clips]
    else:
        sequences = select_sequences(
            root,
            clips=args.clips,
            manifest=manifest,
            num_clips=args.num_clips,
            rebuild=args.rebuild_manifest,
            min_contact_s=args.min_contact_s,
            subjects=args.subjects,
        )
    robot = RobotHand.from_config(args.robot, dtype=torch.float32)
    pipe = DexterousPipeline(robot, task, objective=cfg, keypoint_settings=kp_settings, score=not args.no_score)
    names = [METHODS.get(m, m) for m in args.methods]
    pair_names = [n for n in names if n == "surface"] or None
    metrics, rows, t_start = {m: [] for m in args.methods}, [], time.perf_counter()
    jobs = [(seq, side) for seq in sequences for side in args.sides if not oakink2 or side in oak_clips[seq]["sides"]]
    if args.order == "object":
        jobs.sort(key=lambda j: job_object(j[0], oak_clips))
    if args.pair_rounds > 0:
        jobs = pair_job_order(jobs)
    claims = resolve_repo_path(args.queue) if args.queue is not None else None
    if claims is not None:
        claims.mkdir(parents=True, exist_ok=True)
    jobset, pending, owned_left = set(jobs), {}, set()

    def expected_template(seq: str, side: str):
        return (
            None
            if args.no_resume
            else (
                (f"{args.dataset}_betas" + (" (mirrored)" if side == "left" else ""))
                if (arctic or oakink2)
                else resolved_hand_template(seq, root, args.hand_template)
            )
        )

    def load_clip_obj(seq: str, side: str):
        cache = False if args.no_anchor_cache else None
        if arctic or oakink2:
            ep = (
                load_arctic_sequence(
                    seq,
                    root,
                    mano_dir=args.mano_dir,
                    fps=args.fps,
                    crop=args.crop,
                    contact_pad_s=args.contact_pad_s,
                    side=side,
                    contact_hands=contact_hands,
                )
                if arctic
                else load_oakink2_clip(
                    oak_clips[seq], root, mano_dir=args.mano_dir, fps=args.fps, pad_s=args.contact_pad_s, side=side
                )
            )
            clip = clip_from_episode(
                ep,
                threshold=args.proximity_threshold,
                pipeline=pipeline,
                cache_dir=cache,
                max_frames=args.max_frames,
                pen_fill=args.pen_fill,
            )
        else:
            clip = make_grab_clip(
                seq,
                root,
                mano_dir=args.mano_dir,
                fps=args.fps,
                crop=args.crop,
                contact_pad_s=args.contact_pad_s,
                hand_template=args.hand_template,
                max_frames=args.max_frames,
                threshold=args.proximity_threshold,
                pipeline=pipeline,
                cache_dir=cache,
                pen_fill=args.pen_fill,
                side=side,
                contact_hands=contact_hands,
            )
        return clip, (None if parts_dir is None else clip_object(clip, parts_dir, args.object_max_planes))

    for i, (seq, side) in enumerate(jobs):
        label = (seq if oakink2 else clip_label(seq)) + ("_left" if side == "left" else "")
        paired_job = args.pair_rounds > 0 and (seq, "right") in jobset and (seq, "left") in jobset
        if paired_job and side == "left":
            if claims is not None and seq not in owned_left:
                continue
        elif claims is not None:
            if not claim(claims, label):
                continue
            if paired_job:
                claim(claims, label + "_left")
                owned_left.add(seq)
        tc, score0, expected = time.perf_counter(), pipe.score_seconds, expected_template(seq, side)
        hit = (
            None
            if ((seq, side) in pending or expected is None or args.no_score)
            else load_clip(run_dir, label, key, args.methods, expected)
        )
        if hit is not None and paired_job and side == "right":
            exp_l = expected_template(seq, "left")
            if exp_l is None or load_clip(run_dir, label + "_left", key, args.methods, exp_l) is None:
                hit = None
        if hit is not None:
            (row, clip_metrics), status = hit, "resumed"
        else:
            paired = pending.pop((seq, side), None)
            if paired is None:
                clip, obj = load_clip_obj(seq, side)
                load_s = time.perf_counter() - tc
            else:
                clip, obj, by_name, load_s = paired
            solver_anchors = solver_hand = None
            if args.fix_penetration:
                from extreme_motion_retargeting.eval.grab_bench import default_cache_dir
                from extreme_motion_retargeting.human.penetration_fix import fixed_episode

                cache = None if args.no_anchor_cache else default_cache_dir()
                ep_fix, fix_report = fixed_episode(clip.episode, cache_dir=None if cache is None else cache / "sdf")
                fixed = make_grab_clip(
                    seq,
                    root,
                    fps=args.fps,
                    crop=args.crop,
                    contact_pad_s=args.contact_pad_s,
                    hand_template=args.hand_template,
                    max_frames=args.max_frames,
                    threshold=args.proximity_threshold,
                    pipeline=pipeline,
                    cache_dir=False if args.no_anchor_cache else None,
                    pen_fill=args.pen_fill,
                    side=side,
                    contact_hands=contact_hands,
                    episode=ep_fix,
                )
                solver_anchors, solver_hand = fixed.anchors, fixed.hand
            if args.anchor_source == "keypoints":
                from extreme_motion_retargeting.contact.keypoint_anchors import anchors_from_keypoints

                solver_anchors = anchors_from_keypoints(
                    clip.hand.keypoints, clip.episode.object_mesh, clip.episode.object_poses, fps=clip.hand.fps
                )
            if paired is None:
                if paired_job and side == "right":
                    tl = time.perf_counter()
                    clip_l, obj_l = load_clip_obj(seq, "left")
                    by_name, by_name_l, _ = pipe.run_pair(
                        clip,
                        clip_l,
                        names,
                        obj,
                        obj_l,
                        rounds=args.pair_rounds,
                        margin_mm=args.pair_margin_mm,
                        weight=args.pair_weight,
                        pair=pair_names,
                    )
                    pending[(seq, "left")] = (clip_l, obj_l, by_name_l, time.perf_counter() - tl)
                else:
                    by_name = pipe.run_clip(clip, names, obj, solver_anchors=solver_anchors, solver_hand=solver_hand)
            runs, meta = {m: by_name[n] for m, n in zip(args.methods, names, strict=False)}, clip.episode.meta
            row = {
                "clip": clip.name,
                "sequence": seq,
                "side": side,
                "subject": meta["subject"],
                "object": meta["object"],
                "intent": meta["intent"],
                "frames": clip.num_frames,
                "source_frames": [meta["source_frames"][0], meta["source_frames"][-1] + 1],
                "hand_template": meta["hand_template"],
                "anchor_frames": int(clip.anchors.active.sum()),
                "anchor_seconds": clip.anchor_seconds,
                "load_seconds": load_s,
                "settings_key": key,
                "settings": settings,
                "methods": {},
                "object_open_cavity": bool(meta.get("object_open_cavity", False)),
            }
            if not args.no_score:
                ts = time.perf_counter()
                row["human_eq18"] = human_eq18(clip, next(iter(runs.values())).metrics.frame_has_anchor)
                pipe.score_seconds += time.perf_counter() - ts
            if args.fix_penetration:
                row["penetration_fix"] = {**fix_report, "solver_anchor_frames": int(solver_anchors.active.sum())}
            arrays = {f"q_{m}": r.q for m, r in runs.items()}
            for m, r in runs.items():
                row["methods"][m] = {
                    "summary": None if r.metrics is None else r.metrics.summary(),
                    "fps": r.fps,
                    "seconds": r.seconds,
                    "solve_seconds": r.info["timing"]["solve_s"],
                    **{k: v for k, v in r.info.items() if k not in ("q_raw", "q_init")},
                }
                if r.metrics is not None:
                    arrays.update(r.metrics.to_npz_dict(f"metrics_{m}_"))
                arrays[f"q_{m}_raw"], arrays[f"q_{m}_init"] = r.info["q_raw"], r.info["q_init"]
            if side == "left":
                from extreme_motion_retargeting.tasks.dexterous.bimanual import left_from_mirrored

                for m, r in runs.items():
                    arrays[f"q_{m}_left_robot"] = left_from_mirrored(r.q, args.robot, list(robot.joint_names))
            arrays.update(clip.anchors.to_npz_dict("anchors_"))
            arrays["meta"] = np.asarray(json.dumps(to_jsonable({**meta, "methods": list(runs)})))
            row["clip_seconds"], row["score_seconds"], row["run"] = (
                time.perf_counter() - tc,
                pipe.score_seconds - score0,
                {"fast_prep": bool(args.fast_prep), "queue": claims is not None, "order": args.order},
            )
            np.savez_compressed(run_dir / f"{clip.name}.npz", **arrays)
            (run_dir / f"{clip.name}.json").write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")
            clip_metrics, status = {m: r.metrics for m, r in runs.items()}, f"{row['clip_seconds']:.1f}s"
        rows.append(row)
        if args.no_score:
            print(
                f"[{time.perf_counter() - t_start:7.1f}s] {i + 1}/{len(jobs)} {label} ({row['frames']} f): {status}",
                flush=True,
            )
            continue
        for m in args.methods:
            metrics[m].append(clip_metrics[m])
        print(
            f"[{time.perf_counter() - t_start:7.1f}s] {i + 1}/{len(jobs)} {label} ({row['frames']} f): "
            + "  ".join(f"{m} CR {100 * (clip_metrics[m].summary()['contact_rate'] or 0):.1f}" for m in args.methods)
            + f"  ({status})",
            flush=True,
        )
    print(PROGRAMS.summary(), flush=True)
    if args.no_score:
        print(f"{len(rows)} clips, {sum(r['frames'] for r in rows)} frames, wall {time.perf_counter() - t_start:.1f}s")
        return
    results = {m: aggregate(metrics[m]) for m in args.methods}
    frames, traj_frames = sum(r["frames"] for r in rows), trajectory_frames(rows)
    two_hand = traj_frames != frames
    fps = {m: traj_frames / max(1e-12, sum(r["methods"][m]["solve_seconds"] for r in rows)) for m in args.methods}
    md = [
        f"# {dict(grab='GRAB', arctic='ARCTIC', oakink2='OakInk2')[args.dataset]} -> {ROBOT_TITLES[args.robot]}: "
        "dexterous retargeting (frax)",
        "",
        f"{len(rows)} clips, {frames} frames"
        + (f" ({traj_frames} trajectory frames: a two-hand time step counts once)" if two_hand else "")
        + f"; hand template(s) {', '.join(sorted({r['hand_template'] for r in rows}))}; frax: CPU, one thread, JIT "
        "compilation excluded from FPS.",
        "",
        "| Metric | " + " | ".join(LABELS[m] for m in args.methods) + " |",
        "|---|" + "---:|" * len(args.methods),
    ]
    md += [
        f"| {lab} | " + " | ".join(fmt(results[m].get(k), kind) for m in args.methods) + " |" for lab, k, kind in ROWS
    ]
    fps_label = (
        "FPS (trajectory frames / solve s of both hands; a two-hand time step is one frame)"
        if two_hand
        else "FPS (frames / solve s)"
    )
    md.append(f"| {fps_label} | " + " | ".join(fmt(fps[m], "fps") for m in args.methods) + " |")
    if len(set(args.sides)) > 1:
        paired_methods = [
            m
            for m, n in zip(args.methods, names, strict=False)
            if args.pair_rounds > 0 and n != KEYPOINTS and (pair_names is None or n in pair_names)
        ]
        md += bimanual_summary(robot, run_dir, rows, metrics, args.methods, args.pair_rounds, paired_methods)
    stem = f"{args.dataset}_results{args.tag}" + ("" if claims is None else f"_w{os.getpid()}")
    (out_dir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    payload = {
        "settings": {
            **settings,
            "methods": args.methods,
            "num_clips": len(rows),
            "manifest": None if args.clips else show_path(manifest),
        },
        "fps": fps,
        "results": {m: {k: v for k, v in a.items() if k != "per_clip"} for m, a in results.items()},
        "clips": [{k: v for k, v in r.items() if k != "settings"} for r in rows],
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(payload), indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {stem}.md / .json to {show_path(out_dir)}")


if __name__ == "__main__":
    sys.exit(main())
