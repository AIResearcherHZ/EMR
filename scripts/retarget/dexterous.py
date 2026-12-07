"""Dexterous retargeting of GRAB / ARCTIC / OakInk2 clips (MANO hands) to the SHARPA Wave
(``--robot unitree_dex5``: the Unitree Dex5-1; ``--robot wuji_hand2``: the Wuji Hand 2.2).

For every selected GRAB sequence: rebuild the right hand with MANO, extract the contact force
targets with the App. I proximity rule (4.5 mm) on the true object mesh (cached under the cache
root unless ``--no-anchor-cache``), retarget with the frax solver of
:mod:`extreme_motion_retargeting.tasks.dexterous` (CARD's objective), and grade the trajectory with
the App. G metrics against the same anchors. By default the retargeter sees only the anchors (its
object field is the App. D pseudo-object) and the GRAB mesh only scores penetration (Eq. 18).
With ``--object-parts DIR`` its collision terms use the real object instead: the convex parts of
``DIR/<object>/`` (:func:`extreme_motion_retargeting.tasks.dexterous.object_parts.load_object_parts`,
e.g. a CoACD decomposition), moved by the GRAB object poses.

``--methods contact_surface`` (needs ``--object-parts``; the default when they are given) is the
hand mesh + object mesh mode (the ``surface`` preset of the task config): the keypoints + object mesh solution is
solved first and is the solver's start and prior trajectory, the output filter works in the object's
frame, anchors deeper than 1 mm inside the object are moved out to 1 mm, and a surface polish
against the object mesh's signed-distance grid ends the solve. An open thin-walled object (a cup, a
scanned vessel) counts as solid inside, except where the human hand itself reaches in. Less
penetration and a hand pose closer to the human's than ``contact_frax``. On an articulated object
(ARCTIC) the object-frame filter is skipped, the depth bound acts in the union of the rigid bodies
and the surface polish runs against one signed-distance grid per rigid body. With both hands
(``--sides right left``) it runs the alternating two-hand solve by default (``--pair-rounds``).

``--methods interaction_mesh`` (needs ``--object-parts``) is the "keypoints + object mesh" mode: the
interaction-mesh solver of :mod:`extreme_motion_retargeting.tasks.dexterous.interaction_mesh`
(TopoRetarget's method) sees only the 21 hand keypoints, the object mesh, its convex parts and poses;
no anchors and no hand mesh. It is graded against the same App. I anchors.

``--anchor-source keypoints`` (an ablation of the anchor objective) feeds the frax methods anchors
derived from the keypoints and the object mesh
(:func:`extreme_motion_retargeting.contact.keypoint_anchors.anchors_from_keypoints`) instead of the
mesh-derived App. I ones.

``--dataset arctic`` runs ARCTIC instead (:mod:`extreme_motion_retargeting.datasets.arctic`; root from
``--arctic-root`` / ``EMR_ARCTIC_DIR``; default clips: the tracked s01 "use" manifest): two hands on an
articulated object, which is two rigid bodies (``--object-parts DIR`` then reads
``DIR/<object>/<body>/``, one convex decomposition per body).

``--dataset oakink2`` runs OakInk2 primitives (:mod:`extreme_motion_retargeting.datasets.oakink2`; root
from ``--oakink2-root`` / ``EMR_OAKINK2_DIR``; default clips: the tracked ``oakink2_sub48`` manifest):
each manifest clip is one primitive with one object, cut to its frame range +- ``--contact-pad-s``,
with the hands it lists (right, left or both; ``--sides`` filters them).

``--sides right left`` retargets both hands of every clip (one crop window from both hands'
contact): the left hand is loaded mirrored into a right-hand episode (clip ``<clip>_left``; see
:mod:`extreme_motion_retargeting.tasks.dexterous.bimanual`), solved and graded as such, and its
left-robot trajectory in the world is stored as ``q_<method>_left_robot``. The summary adds the
per-hand tables and the gap between the two robot hands (collision capsules).

``--fast-prep`` (opt-in) reuses the per-object preparation (the object's shell and distance grids, the
surface polish's warm-up) across the clips of one process, with identical results; most useful for a
worker that solves many clips of the same objects (``--queue``, ``--order object``).

Methods (``--methods``; default ``contact_surface`` with ``--object-parts``, else ``contact_frax``):
``contact_surface`` (above), ``contact_surface_strict`` (frax variant "surface_strict": anchors on
the surface, a tighter hard-test floor), ``contact_frax`` (frax variant "fast": the hand mesh only
mode; with ``--object-parts`` it collides with the object's convex parts) and ``interaction_mesh``
(keypoints + object mesh, above). Objective weights and frax settings come from ``--task-config``
(default: the registry's mano -> robot config); ``--frax-set KEY=VALUE`` overrides
:class:`~extreme_motion_retargeting.tasks.dexterous.config.FraxSettings` fields of every frax
method run (the ablations of the paper, e.g. ``surface_iters=0`` or ``filter_frame=world``).

Roots: GRAB from ``--grab-root`` / ``EMR_GRAB_DIR`` (default ``<data>/raw_datasets/dexterous/grab``),
MANO from ``--mano-dir`` / ``EMR_MANO_DIR`` (default ``<data>/body_models``); ``--out-dir`` relative to the
repository (default ``outputs/grab_to_robot_hand``). Writes per clip
``<out-dir>/<dataset>_runs<tag>/<clip>.json/.npz`` (metrics, timing, ``q_<method>``, ``q_<method>_raw``,
``q_<method>_init``, the anchors), resumed when the settings key matches, and
``<out-dir>/<dataset>_results<tag>.md/.json``. ``--no-score`` timing runs write their per-clip files to
``<out-dir>/<dataset>_runs<tag>_timing`` instead, so they never replace graded results. Runs on the CPU,
one thread per process; split ``--clips`` over several processes to run in parallel.

Examples::

    uv run python scripts/retarget/dexterous.py --hand-template subject --tag _s0     # 100 clips
    uv run python scripts/retarget/dexterous.py --clips s1/mug_pass_1 --max-frames 30 \\
        --methods contact_frax --tag _quick                                            # quick look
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

import numpy as np
import torch

from extreme_motion_retargeting import params
from extreme_motion_retargeting.contact.pipeline import ContactPipelineConfig
from extreme_motion_retargeting.contact.postprocess import ONSET_SYNC_MODES, PostprocessConfig
from extreme_motion_retargeting.contact.sources import GRAB_PROXIMITY_THRESHOLD
from extreme_motion_retargeting.datasets.grab import (
    DEFAULT_CONTACT_PAD_S,
    DEFAULT_TARGET_FPS,
    GRAB_DIR_ENV,
    resolve_grab_root,
    resolved_hand_template,
)
from extreme_motion_retargeting.eval import aggregate
from extreme_motion_retargeting.eval.bench import human_eq18, to_jsonable
from extreme_motion_retargeting.eval.grab_bench import (
    DEFAULT_MANIFEST,
    clip_from_episode,
    GRAB_CACHE_VERSION,
    PEN_FILL_MODES,
    RESULT_VERSION,
    clip_label,
    code_fingerprint,
    load_clip,
    make_grab_clip,
    path_digest,
    select_sequences,
    settings_key,
)
from extreme_motion_retargeting.geometry.cavity import CAVITY_FILL_VERSION
from extreme_motion_retargeting.human.mano import MANO_DIR_ENV, resolve_mano_path
from extreme_motion_retargeting.paths import OUTPUTS_DIR, resolve_repo_path, show_path, use_relative_warning_paths
from extreme_motion_retargeting.robots import RobotHand
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig, load_task_config
from extreme_motion_retargeting.tasks.dexterous.pipeline import KEYPOINTS, DexterousPipeline, clip_object

# method -> frax variant of the task config
METHODS: dict[str, str] = {"contact_frax": "fast", "contact_surface": "surface", "contact_surface_strict": "surface_strict"}
# the keypoints + object mesh method (no anchors, no hand mesh; needs --object-parts)
IM_METHOD = KEYPOINTS
LABELS = {"contact_frax": "CARD + frax", "contact_surface": "Anchors on a keypoint prior + surface polish",
          "contact_surface_strict": "Anchors on a keypoint prior + strict surface polish",
          IM_METHOD: "Interaction mesh (keypoints + object mesh)"}
ROWS = [("Contact rate (%) ↑", "contact_rate", "rate"), ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"), ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
        ("Penetration (mm) ↓", "pen_mm_tab1", "mm"), ("Correct pad (%) ↑", "correct_pad_rate", "rate"),
        ("Anchor-frames", "n_anchor_frames", "count"), ("Clips", "n_clips", "count")]
ROBOT = "sharpa_wave"  # default robot
ROBOT_TITLES = {"sharpa_wave": "SHARPA Wave", "unitree_dex5": "Unitree Dex5-1",
                "wuji_hand2": "Wuji Hand 2.2", "rp_hand": "RoboParty RP Hand",
                "linker_hand_l20": "Linker Hand L20", "linker_hand_o6": "Linker Hand O6"}
HUMAN = "mano"
ARCTIC_MANIFEST = DEFAULT_MANIFEST.with_name("arctic_s01_use.json")
OAKINK2_MANIFEST = DEFAULT_MANIFEST.with_name("oakink2_sub48.json")


def canonical_methods(names: list[str]) -> list[str]:
    """``names`` without repeats, in order."""
    return list(dict.fromkeys(names))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("grab", "arctic", "oakink2"), default="grab")
    p.add_argument("--robot", choices=tuple(ROBOT_TITLES), default=ROBOT, help="robot hand (default: SHARPA Wave)")
    p.add_argument("--grab-root", type=Path, default=None,
                   help=f"GRAB root (default ${GRAB_DIR_ENV} or <data>/raw_datasets/dexterous/grab)")
    p.add_argument("--arctic-root", type=Path, default=None,
                   help="ARCTIC arctic_data/data directory (default $EMR_ARCTIC_DIR or "
                        "<data>/raw_datasets/dexterous/arctic)")
    p.add_argument("--oakink2-root", type=Path, default=None,
                   help="OakInk2 data directory (default $EMR_OAKINK2_DIR or <data>/raw_datasets/dexterous/oakink2)")
    p.add_argument("--mano-dir", type=Path, default=None,
                   help=f"directory with MANO_RIGHT.pkl (default ${MANO_DIR_ENV} or <data>/body_models)")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                   help="clip manifest (relative paths resolve against the repository root; default: the tracked "
                        "100-clip manifest)")
    p.add_argument("--rebuild-manifest", action="store_true", help="re-select the clips and overwrite --manifest")
    p.add_argument("--clips", nargs="+", default=None, help="GRAB sequences relative to the root (overrides --manifest)")
    p.add_argument("--num-clips", type=int, default=100, help="number of clips (first N of the manifest)")
    p.add_argument("--subjects", nargs="+", default=None, help="subjects considered when building the manifest")
    p.add_argument("--min-contact-s", type=float, default=1.0,
                   help="selection: minimum right-hand contact duration in GRAB's labels (s)")
    p.add_argument("--fps", type=float, default=DEFAULT_TARGET_FPS, help="target frame rate (divides 120)")
    p.add_argument("--crop", choices=("contact", "none"), default="contact",
                   help="cut each clip to the right-hand contact window +- --contact-pad-s")
    p.add_argument("--contact-pad-s", type=float, default=DEFAULT_CONTACT_PAD_S)
    p.add_argument("--max-frames", type=int, default=None, help="keep only the first N frames of each clip (quick runs)")
    p.add_argument("--hand-template", choices=("auto", "subject", "mean"), default="auto")
    p.add_argument("--methods", nargs="+", choices=tuple(METHODS) + (IM_METHOD,), default=None,
                   help="default: contact_surface with --object-parts (hand mesh + object mesh), else contact_frax "
                        "(hand mesh only)")
    p.add_argument("--frax-set", nargs="+", default=None, metavar="KEY=VALUE",
                   help="override FraxSettings fields of every frax variant run (ablations; e.g. surface_iters=0)")
    p.add_argument("--task-config", type=Path, default=None,
                   help="dexterous task config JSON (default: the registry's mano -> sharpa_wave config)")
    p.add_argument("--thumb-map", default=None,
                   help="Eq. 8 thumb map (.json / .npz, repo-relative or absolute) overriding the task config's; "
                        "'synthetic' = the default map fitted on synthetic thumbs (cached)")
    p.add_argument("--proximity-threshold", type=float, default=GRAB_PROXIMITY_THRESHOLD,
                   help="contact distance in m (default: 0.0045, the App. I GRAB rule)")
    p.add_argument("--onset-sync-mode", choices=ONSET_SYNC_MODES, default=PostprocessConfig().onset_sync_mode)
    p.add_argument("--no-anchor-cache", action="store_true", help="always recompute the contact anchors")
    p.add_argument("--pen-fill", choices=PEN_FILL_MODES, default="cavity",
                   help="Eq. 18 on open-cavity objects: also against the cavity-filled solid (default) or shell only")
    p.add_argument("--threads", type=int, default=1, help="torch threads of this process (JAX always uses one)")
    p.add_argument("--no-resume", action="store_true", help="rerun clips whose per-clip result already exists")
    p.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "grab_to_robot_hand")
    p.add_argument("--tag", default="", help="suffix of the output file names")
    p.add_argument("--object-parts", type=Path, default=None,
                   help="folder with <object>/collision.json (or <object>/mesh.stl) convex parts: collide with the "
                        "real object instead of the anchor pseudo-object (relative to the repository)")
    p.add_argument("--object-max-planes", type=int, default=32, help="planes kept per convex part")
    p.add_argument("--fix-penetration", action="store_true",
                   help="solve on a penetration-corrected human hand (human/penetration_fix.py) and the anchors "
                        "extracted from it; the metrics still grade against the original anchors")
    p.add_argument("--anchor-source", choices=("mesh", "keypoints"), default="mesh",
                   help="anchors the solver sees: App. I from the hand mesh (default) or from keypoints + object mesh")
    p.add_argument("--sides", nargs="+", choices=("right", "left"), default=None,
                   help="hands to retarget (both: one crop window from both hands' contact; default right, for "
                        "OakInk2 the hands each manifest clip lists)")
    p.add_argument("--no-score", action="store_true",
                   help="timing runs: retarget without grading (no App. G metrics in the outputs, no summary table). "
                        "Every clip is solved again (no resume) and its files go to <dataset>_runs<tag>_timing, "
                        "a folder of their own, so a timing run never overwrites the graded results of a run "
                        "with the same settings")
    p.add_argument("--pair-rounds", type=int, default=None,
                   help="two-hand clips: rounds of the alternating symmetric solve (each hand re-solved against the "
                        "other's previous result; DexterousPipeline.run_pair); 0: each hand alone. Default: 2 when "
                        "a Hand mesh + Object mesh method (contact_surface) runs on both hands with mesh anchors, "
                        "else 0. When contact_surface runs, only it gets the rounds; other methods in the same "
                        "run keep their one-hand solve")
    p.add_argument("--pair-margin-mm", type=float, default=2.0, help="hand-hand margin of --pair-rounds (split in two)")
    p.add_argument("--pair-weight", type=float, default=100.0, help="weight (per mm) of the hand-hand rows of --pair-rounds")
    p.add_argument("--fast-prep", action="store_true",
                   help="opt-in: reuse the per-object preparation (the object's shell and distance grids, the "
                        "surface polish's warm-up) across the clips of this process (sets EMR_FAST_PREP; "
                        "extreme_motion_retargeting/prep.py): identical results, less time per clip, a little "
                        "more memory per process")
    p.add_argument("--queue", type=Path, default=None,
                   help="worker mode: claim clips from this folder (one claim file per clip), so several "
                        "processes started with the same arguments share the clip list; each writes its own "
                        "summary (<stem>_w<pid>)")
    p.add_argument("--order", choices=("manifest", "object"), default="manifest",
                   help="clip order: as listed, or grouped by object (a worker then reuses the object's "
                        "grids and compiled programs on consecutive clips)")
    args = p.parse_args(argv)
    if args.methods is None:
        args.methods = ["contact_surface" if args.object_parts is not None else "contact_frax"]
    args.methods = canonical_methods(args.methods)
    if IM_METHOD in args.methods and args.object_parts is None:
        p.error(f"--methods {IM_METHOD} needs --object-parts")
    if args.sides is None:
        args.sides = ["right", "left"] if args.dataset == "oakink2" else ["right"]
    if args.dataset == "oakink2":
        if args.fix_penetration or args.anchor_source != "mesh" or args.rebuild_manifest:
            p.error("--dataset oakink2 does not support --fix-penetration, --anchor-source keypoints or --rebuild-manifest")
        if args.manifest == DEFAULT_MANIFEST:
            args.manifest = OAKINK2_MANIFEST
    if args.dataset == "arctic":
        if args.fix_penetration or args.anchor_source != "mesh" or args.rebuild_manifest:
            p.error("--dataset arctic does not support --fix-penetration, --anchor-source keypoints or --rebuild-manifest")
        if args.manifest == DEFAULT_MANIFEST:
            args.manifest = ARCTIC_MANIFEST
    return args


def solver_config(args: argparse.Namespace, base: SolverConfig) -> SolverConfig:
    """The task config's objective with the CLI overrides (thumb map)."""
    over: dict[str, object] = {}
    if args.thumb_map == "synthetic":
        over["init_thumb_map"] = None
    elif args.thumb_map is not None:
        over["init_thumb_map"] = args.thumb_map
    cfg = base.replace(**over)
    if cfg.init_thumb_map is not None and not resolve_repo_path(cfg.init_thumb_map).is_file():
        raise SystemExit(f"thumb map {cfg.init_thumb_map} not found (pass --thumb-map synthetic or refit it with "
                         "scripts/setup/fit_thumb_map.py)")
    return cfg


def bimanual_summary(robot, run_dir: Path, rows: list[dict], metrics: dict, methods: list[str],
                     pair_rounds: int = 0, paired: list[str] | None = None) -> list[str]:
    """Per-hand App. G tables and the gap between the two robot hands (both sides retargeted).
    ``paired``: the methods that had the two-hand solve of ``pair_rounds`` rounds (default: every method);
    the others are labelled as solved one hand at a time."""
    from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm

    out = ["", "Per hand:", "", "| Metric | " + " | ".join(f"{LABELS[m]} {s}" for m in methods for s in ("right", "left"))
           + " |", "|---|" + "---:|" * (2 * len(methods))]
    per = {(m, s): aggregate([mc for mc, r in zip(metrics[m], rows, strict=False) if r.get("side", "right") == s])
           for m in methods for s in ("right", "left")}
    for lab, k, kind in ROWS:
        out.append(f"| {lab} | " + " | ".join(fmt(per[(m, s)].get(k), kind) for m in methods for s in ("right", "left"))
                   + " |")
    by_seq: dict[str, dict[str, str]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], {})[r.get("side", "right")] = r["clip"]
    for m in methods:
        gaps = []
        for _seq, sides in by_seq.items():
            if {"right", "left"} <= set(sides):
                with np.load(run_dir / f"{sides['right']}.npz") as a, np.load(run_dir / f"{sides['left']}.npz") as b:
                    gaps.append(hand_gap_mm(robot, a[f"q_{m}"], b[f"q_{m}"]))
        if gaps:
            g = np.concatenate(gaps)
            how = (f"two-hand solve, {pair_rounds} rounds" if pair_rounds and (paired is None or m in paired)
                   else "the hands are solved independently")
            out += ["", f"{LABELS[m]}: hand-hand gap over {len(gaps)} two-hand clips: frames with overlap "
                        f"{100 * np.mean(g < 0):.1f}%, overlap > 5 mm {100 * np.mean(g < -5):.1f}%, "
                        f"deepest {max(0.0, -g.min()):.1f} mm (collision capsules; {how})."]
    return out


def pair_job_order(jobs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The jobs with each sequence's right hand before its left one (the two-hand solve starts from the
    right-hand job and hands the left result on), each sequence at the place of its first job; the order
    of the sequences and of their other jobs is kept. ``--sides right left`` jobs come back unchanged."""
    by_seq: dict[str, list[str]] = {}
    for seq, side in jobs:
        by_seq.setdefault(seq, []).append(side)
    out: list[tuple[str, str]] = []
    for seq, _ in jobs:
        if seq in by_seq:
            out += [(seq, side) for side in sorted(by_seq.pop(seq), key=lambda s: s != "right")]
    return out


def trajectory_frames(rows: list[dict]) -> int:
    """Trajectory frames of the result rows: a two-hand time step is one frame (both hands of a sequence
    share one crop window, so a sequence counts its longest hand clip once); one-hand runs: the sum of
    the clips' frames."""
    per_seq: dict[str, int] = {}
    for r in rows:
        per_seq[r["sequence"]] = max(per_seq.get(r["sequence"], 0), int(r["frames"]))
    return sum(per_seq.values())


def job_object(seq: str, entries: dict | None) -> str:
    """The object of a clip for ``--order object``: the ``object`` (or ``object_id``) field of its manifest
    entry when the manifest lists entries (OakInk2, or any dataset whose manifest names the object), else
    the clip name's first word (GRAB ``s1/apple_lift.npz`` -> apple, ARCTIC ``s01/box_use_01`` -> box)."""
    c = (entries or {}).get(seq)
    if isinstance(c, dict) and (c.get("object") or c.get("object_id")):
        return str(c.get("object") or c.get("object_id"))
    return Path(str(seq)).name.split("_")[0]


def claim(folder: Path, label: str) -> bool:
    """Atomically claim clip ``label`` in ``folder`` (worker mode); False when another process has."""
    try:
        fd = os.open(folder / f"{label}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def fmt(v, kind):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    return {"rate": f"{100 * v:.1f}", "mm": f"{v:.2f}", "count": f"{int(v)}", "fps": f"{v:.1f}"}[kind]


def _typed_sets(obj, pairs: list[str]) -> dict:
    """``KEY=VALUE`` strings as fields of the dataclass ``obj``, each value cast to the field's current type."""
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        if not hasattr(obj, key):
            raise SystemExit(f"unknown setting {key!r} for {type(obj).__name__}")
        cur = getattr(obj, key)
        out[key] = (value.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(value)
    return out


def main(argv: list[str] | None = None) -> None:
    use_relative_warning_paths()  # kept logs must not hold absolute paths
    args = parse_args(argv)
    if args.fast_prep:
        import os

        from extreme_motion_retargeting.prep import FAST_PREP_ENV

        os.environ[FAST_PREP_ENV] = "1"
    torch.set_num_threads(max(1, args.threads))
    task_path = args.task_config or params.task_config_path("dexterous", HUMAN, args.robot)
    task = load_task_config(resolve_repo_path(task_path))
    if args.frax_set:
        task = replace(task, frax={name: replace(st, **_typed_sets(st, args.frax_set)) for name, st in task.frax.items()})
    cfg = solver_config(args, task.objective)
    arctic = args.dataset == "arctic"
    oakink2 = args.dataset == "oakink2"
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
    # timing runs (--no-score) never overwrite graded results: per-clip files of their own
    run_dir = out_dir / (f"{args.dataset}_runs{args.tag}" + ("_timing" if args.no_score else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    pipeline = None
    if args.onset_sync_mode != PostprocessConfig().onset_sync_mode:
        pipeline = ContactPipelineConfig(
            postprocess=replace(PostprocessConfig.for_source("proximity"), onset_sync_mode=args.onset_sync_mode))
    settings = {
        "version": RESULT_VERSION, "fps": args.fps, "crop": args.crop, "contact_pad_s": args.contact_pad_s,
        "max_frames": args.max_frames, "hand_template": args.hand_template,
        "proximity_threshold": args.proximity_threshold, "onset_sync_mode": args.onset_sync_mode,
        "pen_fill": args.pen_fill, "task_config": show_path(resolve_repo_path(task_path)),
        "solver_config": cfg.to_dict(),
        "frax": {m: task.settings(METHODS[m]).__dict__ for m in args.methods if m in METHODS},
        "grab_cache_version": GRAB_CACHE_VERSION, "cavity_fill_version": CAVITY_FILL_VERSION,
        "code": code_fingerprint(), "grab_root": path_digest(root), "mano_model": path_digest(resolve_mano_path(args.mano_dir)),
    }
    if args.robot != ROBOT:  # the SHARPA runs keep their settings key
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
    if args.pair_rounds is None:  # the default: the two-hand solve for the Hand mesh + Object mesh method
        surface = any(METHODS.get(m, m) == "surface" for m in args.methods)
        args.pair_rounds = 2 if (surface and len(set(args.sides)) > 1 and not args.fix_penetration
                                 and args.anchor_source == "mesh") else 0
    if args.pair_rounds > 0:  # part of the results' key (a resumed clip must come from the same solve)
        settings.update(pair_rounds=args.pair_rounds, pair_margin_mm=args.pair_margin_mm, pair_weight=args.pair_weight)
        # the extra rounds re-solve only the frames where the hands are close and reuse round 0's compiled
        # programs (DexterousPipeline.run_pair's defaults)
        settings.update(pair_window=True, pair_window_pad=2, pair_window_slack_mm=1.0,
                        pair_window_tol=[1e-4, 1e-3, 1e-2], pair_window_tail=32, pair_window_blend=8,
                        pair_shared_program=True)
    parts_dir = None if args.object_parts is None else resolve_repo_path(args.object_parts)
    if parts_dir is not None:
        settings.update(object_parts=show_path(parts_dir), object_max_planes=args.object_max_planes)
    kp_prior = any(task.settings(METHODS[m]).init_source == "keypoints" for m in args.methods if m in METHODS)
    if kp_prior and parts_dir is None:
        raise SystemExit("init_source 'keypoints' (e.g. --methods contact_surface) needs --object-parts: the "
                         "keypoints + object mesh solve is its reference")
    kp_settings = None
    if IM_METHOD in args.methods or kp_prior:
        from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings

        kp_settings = InteractionMeshSettings()
        settings.update(interaction_mesh=kp_settings.to_dict())
    key = settings_key(settings)
    manifest = resolve_repo_path(args.manifest)
    if arctic:
        from extreme_motion_retargeting.datasets.grab import read_manifest

        sequences = (args.clips or read_manifest(manifest))[: args.num_clips]
    elif oakink2:
        oak_clips = {c["id"]: c for c in read_oakink2_manifest(manifest)}
        sequences = (args.clips or list(oak_clips))[: args.num_clips]
    else:
        sequences = select_sequences(root, clips=args.clips, manifest=manifest, num_clips=args.num_clips,
                                     rebuild=args.rebuild_manifest, min_contact_s=args.min_contact_s,
                                     subjects=args.subjects)
    robot = RobotHand.from_config(args.robot, dtype=torch.float32)
    # every method runs through the package's clip pipeline (one code path with the other callers)
    pipe = DexterousPipeline(robot, task, objective=cfg, keypoint_settings=kp_settings, score=not args.no_score)
    names = [METHODS.get(m, m) for m in args.methods]  # frax variants / the keypoints method
    # the methods the two-hand solve acts on: the Hand mesh + Object mesh method when it runs (the default two-hand
    # method; surface_strict and the others keep their one-hand solve, whatever runs with them), else every frax method
    pair_names = [n for n in names if n == "surface"] or None
    metrics = {m: [] for m in args.methods}
    rows = []
    t_start = time.perf_counter()
    if oakink2:  # the hands each primitive lists
        jobs = [(seq, side) for seq in sequences for side in args.sides if side in oak_clips[seq]["sides"]]
    else:
        jobs = [(seq, side) for seq in sequences for side in args.sides]
    if args.order == "object":  # stable: the listed order within an object
        jobs.sort(key=lambda j: job_object(j[0], oak_clips if oakink2 else None))
        groups = len({job_object(j[0], oak_clips if oakink2 else None) for j in jobs})
        print(f"--order object: {len(jobs)} hand clips of {groups} objects", flush=True)
        if groups == len(jobs) > 1:  # e.g. clip names that do not start with the object's name
            print("  warning: no two clips share an object name; give the manifest entries an 'object' field",
                  flush=True)
    if args.pair_rounds > 0:  # the two-hand solve starts from the right hand: whatever the --sides order
        jobs = pair_job_order(jobs)
    claims = None
    if args.queue is not None:
        claims = resolve_repo_path(args.queue)
        claims.mkdir(parents=True, exist_ok=True)
    if args.pair_rounds > 0 and (args.fix_penetration or args.anchor_source != "mesh"):
        raise SystemExit("--pair-rounds does not support --fix-penetration or --anchor-source keypoints")
    jobset = set(jobs)
    pending: dict = {}  # (seq, "left") -> the left hand solved with its right hand (--pair-rounds)
    owned_left: set = set()  # worker mode: sequences whose left hand this worker claimed with the right one

    def expected_template(seq: str, side: str):  # the hand template a resumed clip must have (None: no resume)
        if args.no_resume:
            return None
        if arctic or oakink2:
            return f"{args.dataset}_betas" + (" (mirrored)" if side == "left" else "")
        return resolved_hand_template(seq, root, args.hand_template)

    def load_clip_obj(seq: str, side: str):
        cache = False if args.no_anchor_cache else None
        if arctic or oakink2:
            if arctic:
                episode = load_arctic_sequence(seq, root, mano_dir=args.mano_dir, fps=args.fps, crop=args.crop,
                                               contact_pad_s=args.contact_pad_s, side=side,
                                               contact_hands=contact_hands)
            else:
                episode = load_oakink2_clip(oak_clips[seq], root, mano_dir=args.mano_dir, fps=args.fps,
                                            pad_s=args.contact_pad_s, side=side)
            clip = clip_from_episode(episode, threshold=args.proximity_threshold, pipeline=pipeline, cache_dir=cache,
                                     max_frames=args.max_frames, pen_fill=args.pen_fill)
        else:
            clip = make_grab_clip(
                seq, root, mano_dir=args.mano_dir, fps=args.fps, crop=args.crop, contact_pad_s=args.contact_pad_s,
                hand_template=args.hand_template, max_frames=args.max_frames, threshold=args.proximity_threshold,
                pipeline=pipeline, cache_dir=cache, pen_fill=args.pen_fill, side=side, contact_hands=contact_hands)
        # preprocessing (not solve time): the object's convex parts on the clip's poses
        obj = None if parts_dir is None else clip_object(clip, parts_dir, args.object_max_planes)
        return clip, obj

    for i, (seq, side) in enumerate(jobs):
        label = (seq if oakink2 else clip_label(seq)) + ("_left" if side == "left" else "")
        paired_job = args.pair_rounds > 0 and (seq, "right") in jobset and (seq, "left") in jobset
        if paired_job and side == "left":
            # the left hand of a two-hand clip belongs to the worker that claimed its right hand (solved with
            # it, or alone when the right hand was resumed); another worker must not take it alone
            if claims is not None and seq not in owned_left:
                continue
        elif claims is not None:
            if not claim(claims, label):
                continue  # another worker has it
            if paired_job:  # take the left hand at once, so no other worker solves it alone
                claim(claims, label + "_left")
                owned_left.add(seq)
        tc = time.perf_counter()
        score0 = pipe.score_seconds
        expected = expected_template(seq, side)
        if (seq, side) in pending:  # the left hand solved with its right hand just now: keep the pair together
            hit = None
        else:
            hit = None if expected is None or args.no_score else load_clip(run_dir, label, key, args.methods, expected)
        if hit is not None and paired_job and side == "right":
            # a resumed right hand needs its left one under the same (two-hand) key; else solve the pair again,
            # so the left hand is never solved alone and stored under the paired settings
            exp_l = expected_template(seq, "left")
            if exp_l is None or load_clip(run_dir, label + "_left", key, args.methods, exp_l) is None:
                hit = None
        if hit is not None:
            row, clip_metrics = hit
            status = "resumed"
        else:
            paired = pending.pop((seq, side), None)  # a left hand solved with its right hand (--pair-rounds)
            if paired is None:
                clip, obj = load_clip_obj(seq, side)
                load_s = time.perf_counter() - tc
            else:
                clip, obj, by_name, load_s = paired
            solver_anchors = solver_hand = None
            if args.fix_penetration:  # preprocessing (not solve time): re-posed hand, its anchors
                from extreme_motion_retargeting.eval.grab_bench import default_cache_dir
                from extreme_motion_retargeting.human.penetration_fix import fixed_episode

                cache = None if args.no_anchor_cache else default_cache_dir()
                ep_fix, fix_report = fixed_episode(clip.episode, cache_dir=None if cache is None else cache / "sdf")
                fixed = make_grab_clip(
                    seq, root, fps=args.fps, crop=args.crop, contact_pad_s=args.contact_pad_s,
                    hand_template=args.hand_template, max_frames=args.max_frames, threshold=args.proximity_threshold,
                    pipeline=pipeline, cache_dir=False if args.no_anchor_cache else None, pen_fill=args.pen_fill,
                    side=side, contact_hands=contact_hands, episode=ep_fix)
                solver_anchors, solver_hand = fixed.anchors, fixed.hand
            if args.anchor_source == "keypoints":  # preprocessing (not solve time)
                from extreme_motion_retargeting.contact.keypoint_anchors import anchors_from_keypoints

                ep = clip.episode
                solver_anchors = anchors_from_keypoints(clip.hand.keypoints, ep.object_mesh, ep.object_poses,
                                                        fps=clip.hand.fps)
            # Keypoint prior, open-object solid, anchor depth band and surface polish: as each
            # method's settings ask (DexterousPipeline.run_clip).
            left = (seq, "left")
            if paired is not None:
                pass
            elif paired_job and side == "right":
                tl = time.perf_counter()
                clip_l, obj_l = load_clip_obj(seq, "left")
                load_l = time.perf_counter() - tl
                by_name, by_name_l, _ = pipe.run_pair(clip, clip_l, names, obj, obj_l, rounds=args.pair_rounds,
                                                      margin_mm=args.pair_margin_mm, weight=args.pair_weight,
                                                      pair=pair_names)
                pending[left] = (clip_l, obj_l, by_name_l, load_l)
            else:
                by_name = pipe.run_clip(clip, names, obj, solver_anchors=solver_anchors, solver_hand=solver_hand)
            runs = {m: by_name[n] for m, n in zip(args.methods, names, strict=False)}
            meta = clip.episode.meta
            row = {
                "clip": clip.name, "sequence": seq, "side": side, "subject": meta["subject"], "object": meta["object"],
                "intent": meta["intent"], "frames": clip.num_frames,
                "source_frames": [meta["source_frames"][0], meta["source_frames"][-1] + 1],
                "hand_template": meta["hand_template"], "anchor_frames": int(clip.anchors.active.sum()),
                "anchor_seconds": clip.anchor_seconds, "load_seconds": load_s, "settings_key": key,
                "settings": settings, "methods": {}, "object_open_cavity": bool(meta.get("object_open_cavity", False)),
            }
            if not args.no_score:
                ts = time.perf_counter()
                row["human_eq18"] = human_eq18(clip, next(iter(runs.values())).metrics.frame_has_anchor)
                pipe.score_seconds += time.perf_counter() - ts
            if args.fix_penetration:
                row["penetration_fix"] = {**fix_report, "solver_anchor_frames": int(solver_anchors.active.sum())}
            arrays = {f"q_{m}": r.q for m, r in runs.items()}
            for m, r in runs.items():
                row["methods"][m] = {"summary": None if r.metrics is None else r.metrics.summary(), "fps": r.fps,
                                     "seconds": r.seconds,
                                     "solve_seconds": r.info["timing"]["solve_s"],
                                     **{k: v for k, v in r.info.items() if k not in ("q_raw", "q_init")}}
                if r.metrics is not None:
                    arrays.update(r.metrics.to_npz_dict(f"metrics_{m}_"))
                arrays[f"q_{m}_raw"], arrays[f"q_{m}_init"] = r.info["q_raw"], r.info["q_init"]
            if side == "left":
                from extreme_motion_retargeting.tasks.dexterous.bimanual import left_from_mirrored

                for m, r in runs.items():
                    arrays[f"q_{m}_left_robot"] = left_from_mirrored(r.q, args.robot, list(robot.joint_names))
            arrays.update(clip.anchors.to_npz_dict("anchors_"))
            arrays["meta"] = np.asarray(json.dumps(to_jsonable({**meta, "methods": list(runs)})))
            row["clip_seconds"] = time.perf_counter() - tc
            row["score_seconds"] = pipe.score_seconds - score0  # App. G grading inside the clip (not retargeting)
            row["run"] = {"fast_prep": bool(args.fast_prep), "queue": claims is not None, "order": args.order}
            np.savez_compressed(run_dir / f"{clip.name}.npz", **arrays)
            (run_dir / f"{clip.name}.json").write_text(json.dumps(to_jsonable(row), indent=1), encoding="utf-8")
            clip_metrics = {m: r.metrics for m, r in runs.items()}
            status = f"{row['clip_seconds']:.1f}s"
        rows.append(row)
        if args.no_score:
            print(f"[{time.perf_counter() - t_start:7.1f}s] {i + 1}/{len(jobs)} {label} ({row['frames']} f): "
                  f"{status}", flush=True)
            continue
        for m in args.methods:
            metrics[m].append(clip_metrics[m])
        msg = "  ".join(f"{m} CR {100 * (clip_metrics[m].summary()['contact_rate'] or 0):.1f}" for m in args.methods)
        print(f"[{time.perf_counter() - t_start:7.1f}s] {i + 1}/{len(jobs)} {label} ({row['frames']} f): "
              f"{msg}  ({status})", flush=True)

    from extreme_motion_retargeting.solvers.jax_setup import PROGRAMS

    print(PROGRAMS.summary(), flush=True)  # the compiled programs' memory maps (vm.max_map_count)
    if args.no_score:  # timing run: per-clip json / npz only
        print(f"{len(rows)} clips, {sum(r['frames'] for r in rows)} frames, wall {time.perf_counter() - t_start:.1f}s")
        return
    results = {m: aggregate(metrics[m]) for m in args.methods}
    frames = sum(r["frames"] for r in rows)
    # FPS per trajectory frame: a two-hand time step is one frame, its solve time that of both hands
    traj_frames = trajectory_frames(rows)
    two_hand = traj_frames != frames
    fps = {m: traj_frames / max(1e-12, sum(r["methods"][m]["solve_seconds"] for r in rows)) for m in args.methods}
    md = [f"# {dict(grab='GRAB', arctic='ARCTIC', oakink2='OakInk2')[args.dataset]} -> {ROBOT_TITLES[args.robot]}: dexterous retargeting (frax)", "",
          f"{len(rows)} clips, {frames} frames"
          + (f" ({traj_frames} trajectory frames: a two-hand time step counts once)" if two_hand else "")
          + f"; hand template(s) {', '.join(sorted({r['hand_template'] for r in rows}))}; "
          "frax: CPU, one thread, JIT compilation excluded from FPS.", "",
          "| Metric | " + " | ".join(LABELS[m] for m in args.methods) + " |", "|---|" + "---:|" * len(args.methods)]
    for lab, k, kind in ROWS:
        md.append(f"| {lab} | " + " | ".join(fmt(results[m].get(k), kind) for m in args.methods) + " |")
    fps_label = ("FPS (trajectory frames / solve s of both hands; a two-hand time step is one frame)"
                 if two_hand else "FPS (frames / solve s)")
    md.append(f"| {fps_label} | " + " | ".join(fmt(fps[m], "fps") for m in args.methods) + " |")
    if len(set(args.sides)) > 1:
        paired_methods = [m for m, n in zip(args.methods, names, strict=False)
                          if args.pair_rounds > 0 and n != KEYPOINTS and (pair_names is None or n in pair_names)]
        md += bimanual_summary(robot, run_dir, rows, metrics, args.methods, args.pair_rounds, paired_methods)
    stem = f"{args.dataset}_results{args.tag}" + ("" if claims is None else f"_w{os.getpid()}")
    (out_dir / f"{stem}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    payload = {"settings": {**settings, "methods": args.methods, "num_clips": len(rows),
                            "manifest": None if args.clips else show_path(manifest)},
               "fps": fps, "results": {m: {k: v for k, v in a.items() if k != "per_clip"} for m, a in results.items()},
               "clips": [{k: v for k, v in r.items() if k != "settings"} for r in rows]}
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(payload), indent=1), encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {stem}.md / .json to {show_path(out_dir)}")


if __name__ == "__main__":
    sys.exit(main())
