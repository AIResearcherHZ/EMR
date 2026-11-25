"""Dexterous retargeting of GRAB / ARCTIC / OakInk2 clips (MANO hands) to the SHARPA Wave
(``--robot unitree_dex5``: the Unitree Dex5-1).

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
frame, anchors are moved into a band 0.5-1 mm inside the object, and a surface polish
against the object mesh's signed-distance grid ends the solve. An open thin-walled object (a cup, a
scanned vessel) counts as solid inside, except where the human hand itself reaches in. Less
penetration and a hand pose closer to the human's than ``contact_frax``. On an articulated object
(ARCTIC) the depth bound and the object-frame filter are skipped and the surface polish runs
against one signed-distance grid per rigid body.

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

Methods (``--methods``; default ``contact_surface`` with ``--object-parts``, else ``contact_frax``):
``contact_surface`` (above), ``contact_surface_strict`` (frax variant "surface_strict": anchors on
the surface, a tighter hard-test floor), ``contact_frax`` (frax variant "fast": the hand mesh only
mode; with ``--object-parts`` it collides with the object's convex parts) and ``interaction_mesh``
(keypoints + object mesh, above). Objective weights and frax settings come from ``--task-config``
(default: the registry's mano -> robot config); ``--frax-set KEY=VALUE`` overrides
:class:`~extreme_motion_retargeting.tasks.dexterous.config.FraxSettings` fields of every frax
method run (the ablations of the paper, e.g. ``surface_iters=0`` or ``filter_frame=world``).

Roots: GRAB from ``--grab-root`` / ``EMR_GRAB_DIR`` (default ``<data>/grab``), MANO from
``--mano-dir`` / ``EMR_MANO_DIR`` (default ``<data>/body_models``); ``--out-dir`` relative to the
repository (default ``outputs/grab_to_robot_hand``). Writes per clip
``<out-dir>/<dataset>_runs<tag>/<clip>.json/.npz`` (metrics, timing, ``q_<method>``, ``q_<method>_raw``,
``q_<method>_init``, the anchors), resumed when the settings key matches, and
``<out-dir>/<dataset>_results<tag>.md/.json``. Runs on the CPU, one thread per process; split
``--clips`` over several processes to run in parallel.

Examples::

    uv run python scripts/retarget/dexterous.py --hand-template subject --tag _s0     # 100 clips
    uv run python scripts/retarget/dexterous.py --clips s1/mug_pass_1 --max-frames 30 \\
        --methods contact_frax --tag _quick                                            # quick look
"""

from __future__ import annotations

import argparse
import json
import math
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
ROBOT_TITLES = {"sharpa_wave": "SHARPA Wave", "unitree_dex5": "Unitree Dex5-1"}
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
    p.add_argument("--grab-root", type=Path, default=None, help=f"GRAB root (default ${GRAB_DIR_ENV} or <data>/grab)")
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


def bimanual_summary(robot, run_dir: Path, rows: list[dict], metrics: dict, methods: list[str]) -> list[str]:
    """Per-hand App. G tables and the gap between the two robot hands (both sides retargeted)."""
    from extreme_motion_retargeting.tasks.dexterous.bimanual import hand_gap_mm

    out = ["", "Per hand:", "", "| Metric | " + " | ".join(f"{LABELS[m]} {s}" for m in methods for s in ("right", "left"))
           + " |", "|---|" + "---:|" * (2 * len(methods))]
    per = {(m, s): aggregate([mc for mc, r in zip(metrics[m], rows) if r.get("side", "right") == s])
           for m in methods for s in ("right", "left")}
    for lab, k, kind in ROWS:
        out.append(f"| {lab} | " + " | ".join(fmt(per[(m, s)].get(k), kind) for m in methods for s in ("right", "left"))
                   + " |")
    by_seq: dict[str, dict[str, str]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], {})[r.get("side", "right")] = r["clip"]
    for m in methods:
        gaps = []
        for seq, sides in by_seq.items():
            if {"right", "left"} <= set(sides):
                with np.load(run_dir / f"{sides['right']}.npz") as a, np.load(run_dir / f"{sides['left']}.npz") as b:
                    gaps.append(hand_gap_mm(robot, a[f"q_{m}"], b[f"q_{m}"]))
        if gaps:
            g = np.concatenate(gaps)
            out += ["", f"{LABELS[m]}: hand-hand gap over {len(gaps)} two-hand clips: frames with overlap "
                        f"{100 * np.mean(g < 0):.1f}%, overlap > 5 mm {100 * np.mean(g < -5):.1f}%, "
                        f"deepest {max(0.0, -g.min()):.1f} mm (collision capsules; the hands are solved independently)."]
    return out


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
    run_dir = out_dir / f"{args.dataset}_runs{args.tag}"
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
    pipe = DexterousPipeline(robot, task, objective=cfg, keypoint_settings=kp_settings)
    names = [METHODS.get(m, m) for m in args.methods]  # frax variants / the keypoints method
    metrics = {m: [] for m in args.methods}
    rows = []
    t_start = time.perf_counter()
    if oakink2:  # the hands each primitive lists
        jobs = [(seq, side) for seq in sequences for side in args.sides if side in oak_clips[seq]["sides"]]
    else:
        jobs = [(seq, side) for seq in sequences for side in args.sides]
    for i, (seq, side) in enumerate(jobs):
        label = (seq if oakink2 else clip_label(seq)) + ("_left" if side == "left" else "")
        tc = time.perf_counter()
        if args.no_resume:
            expected = None
        elif arctic or oakink2:
            expected = f"{args.dataset}_betas" + (" (mirrored)" if side == "left" else "")
        else:
            expected = resolved_hand_template(seq, root, args.hand_template)
        hit = None if expected is None else load_clip(run_dir, label, key, args.methods, expected)
        if hit is not None:
            row, clip_metrics = hit
            status = "resumed"
        else:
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
            load_s = time.perf_counter() - tc
            # preprocessing (not solve time): the object's convex parts on the clip's poses
            obj = None if parts_dir is None else clip_object(clip, parts_dir, args.object_max_planes)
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
            by_name = pipe.run_clip(clip, names, obj, solver_anchors=solver_anchors, solver_hand=solver_hand)
            runs = {m: by_name[n] for m, n in zip(args.methods, names)}
            meta = clip.episode.meta
            row = {
                "clip": clip.name, "sequence": seq, "side": side, "subject": meta["subject"], "object": meta["object"],
                "intent": meta["intent"], "frames": clip.num_frames,
                "source_frames": [meta["source_frames"][0], meta["source_frames"][-1] + 1],
                "hand_template": meta["hand_template"], "anchor_frames": int(clip.anchors.active.sum()),
                "anchor_seconds": clip.anchor_seconds, "load_seconds": load_s, "settings_key": key,
                "settings": settings, "methods": {}, "object_open_cavity": bool(meta.get("object_open_cavity", False)),
            }
            row["human_eq18"] = human_eq18(clip, next(iter(runs.values())).metrics.frame_has_anchor)
            if args.fix_penetration:
                row["penetration_fix"] = {**fix_report, "solver_anchor_frames": int(solver_anchors.active.sum())}
            arrays = {f"q_{m}": r.q for m, r in runs.items()}
            for m, r in runs.items():
                row["methods"][m] = {"summary": r.metrics.summary(), "fps": r.fps, "seconds": r.seconds,
                                     "solve_seconds": r.info["timing"]["solve_s"],
                                     **{k: v for k, v in r.info.items() if k not in ("q_raw", "q_init")}}
                arrays.update(r.metrics.to_npz_dict(f"metrics_{m}_"))
                arrays[f"q_{m}_raw"], arrays[f"q_{m}_init"] = r.info["q_raw"], r.info["q_init"]
            if side == "left":
                from extreme_motion_retargeting.tasks.dexterous.bimanual import left_from_mirrored

                for m, r in runs.items():
                    arrays[f"q_{m}_left_robot"] = left_from_mirrored(r.q, args.robot, list(robot.joint_names))
            arrays.update(clip.anchors.to_npz_dict("anchors_"))
            arrays["meta"] = np.asarray(json.dumps(to_jsonable({**meta, "methods": list(runs)})))
            row["clip_seconds"] = time.perf_counter() - tc
            np.savez_compressed(run_dir / f"{clip.name}.npz", **arrays)
            (run_dir / f"{clip.name}.json").write_text(json.dumps(to_jsonable(row), indent=1))
            clip_metrics = {m: r.metrics for m, r in runs.items()}
            status = f"{row['clip_seconds']:.1f}s"
        for m in args.methods:
            metrics[m].append(clip_metrics[m])
        rows.append(row)
        msg = "  ".join(f"{m} CR {100 * (clip_metrics[m].summary()['contact_rate'] or 0):.1f}" for m in args.methods)
        print(f"[{time.perf_counter() - t_start:7.1f}s] {i + 1}/{len(jobs)} {label} ({row['frames']} f): "
              f"{msg}  ({status})", flush=True)

    results = {m: aggregate(metrics[m]) for m in args.methods}
    frames = sum(r["frames"] for r in rows)
    fps = {m: frames / max(1e-12, sum(r["methods"][m]["solve_seconds"] for r in rows)) for m in args.methods}
    md = [f"# {dict(grab='GRAB', arctic='ARCTIC', oakink2='OakInk2')[args.dataset]} -> {ROBOT_TITLES[args.robot]}: dexterous retargeting (frax)", "",
          f"{len(rows)} clips, {frames} frames; hand template(s) {', '.join(sorted({r['hand_template'] for r in rows}))}; "
          "frax: CPU, one thread, JIT compilation excluded from FPS.", "",
          "| Metric | " + " | ".join(LABELS[m] for m in args.methods) + " |", "|---|" + "---:|" * len(args.methods)]
    for lab, k, kind in ROWS:
        md.append(f"| {lab} | " + " | ".join(fmt(results[m].get(k), kind) for m in args.methods) + " |")
    md.append("| FPS (frames / solve s) | " + " | ".join(fmt(fps[m], "fps") for m in args.methods) + " |")
    if len(set(args.sides)) > 1:
        md += bimanual_summary(robot, run_dir, rows, metrics, args.methods)
    stem = f"{args.dataset}_results{args.tag}"
    (out_dir / f"{stem}.md").write_text("\n".join(md) + "\n")
    payload = {"settings": {**settings, "methods": args.methods, "num_clips": len(rows),
                            "manifest": None if args.clips else show_path(manifest)},
               "fps": fps, "results": {m: {k: v for k, v in a.items() if k != "per_clip"} for m, a in results.items()},
               "clips": [{k: v for k, v in r.items() if k != "settings"} for r in rows]}
    (out_dir / f"{stem}.json").write_text(json.dumps(to_jsonable(payload), indent=1))
    print("\n".join(md))
    print(f"wrote {stem}.md / .json to {show_path(out_dir)}")


if __name__ == "__main__":
    sys.exit(main())
