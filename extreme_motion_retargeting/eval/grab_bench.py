"""GRAB bench: GRAB sequence -> anchors -> retargeting -> App. G metrics (CARD Tab. 1 protocol).

One GRAB bench clip is a :class:`extreme_motion_retargeting.datasets.grab.GrabEpisode` (right hand rebuilt with
MANO, object mesh and poses) with its contact force targets from
:meth:`extreme_motion_retargeting.contact.ProximityContact.grab` (App. I rule: contact where the hand-object
distance is at most 4.5 mm) on the true object mesh, App. A clean-up and whole-clip grasp
balance (source kind ``"proximity"``, App. A: "GRAB provides contact from hand-object
proximity in place of pressure"). The grading is that of :mod:`extreme_motion_retargeting.eval.bench`:
the retargeter sees only the anchors (its object field is the App. D pseudo-object), and the GRAB
mesh is used only to score penetration (Eq. 18).

Several GRAB contact meshes (bowl, coffeemug, cup, fryingpan, mug, teapot, wineglass) are
open thin shells, so Eq. 18 against the shell alone is capped at about half the wall
thickness (3-10 mm). By default (``pen_fill="cavity"``) such an object is also scored
against its cavity-filled voxel solid (:mod:`extreme_motion_retargeting.geometry.cavity`): Eq. 18 is the per-frame
maximum of both depths and ``meta['penetration_source']`` is ``'mesh+cavity_fill'``.
``pen_fill="none"`` keeps the shell only. The filled solids are cached in the ``solids/``
subdirectory of the anchor cache.

The contact extraction is the expensive part of a clip, so its anchors are cached (by
default under ``<CACHE_DIR>/grab_anchors``, which git ignores). The cache key hashes
everything the anchors depend on: the hand vertices (so the MANO model, hand template, frame
rate and window), the object mesh and poses, the threshold, the pipeline settings and
:data:`GRAB_CACHE_VERSION`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.contact import ContactAnchors, anchors_from_source
from extreme_motion_retargeting.contact.pipeline import ContactPipelineConfig
from extreme_motion_retargeting.contact.postprocess import PostprocessConfig
from extreme_motion_retargeting.contact.sources import GRAB_PROXIMITY_THRESHOLD, proximity_contact
from extreme_motion_retargeting.datasets.bodies import object_bodies
from extreme_motion_retargeting.eval.bench import BenchClip, cut_clip
from extreme_motion_retargeting.geometry.cavity import CAVITY_FILL_VERSION, DEFAULT_MIN_CAVITY_RATIO, DEFAULT_PITCH, FilledSolid, cavity_fill
from extreme_motion_retargeting.paths import CONFIG_DIR, PACKAGE_DIR, REPO_ROOT

GRAB_MODE = "grab"
# Bump when the anchor extraction changes in a way the key below does not see.
GRAB_CACHE_VERSION = 1
GRAB_CACHE_SUBDIR = "grab_anchors"
PEN_FILL_MODES: tuple[str, ...] = ("cavity", "none")
SOLID_CACHE_SUBDIR = "solids"  # cavity-filled solids, below the anchor cache directory
_SOLID_MEMO: dict[str, FilledSolid] = {}


def clip_label(sequence: str) -> str:
    """File stem of a GRAB clip: ``s1/banana_eat_1.npz`` -> ``s1_banana_eat_1``."""
    s = str(sequence)
    s = s[:-4] if s.endswith(".npz") else s
    return s.replace("/", "_")


def grab_contact_source(episode: Any, threshold: float = GRAB_PROXIMITY_THRESHOLD) -> Any:
    """Proximity contact on the true object mesh (App. I rule by default); for an articulated
    object, on the union of its bodies."""
    return proximity_contact(object_bodies(episode), threshold=threshold)


def _pipeline_dict(pipeline: ContactPipelineConfig | None) -> dict[str, Any]:
    cfg = pipeline or ContactPipelineConfig()
    out = asdict(cfg)
    # The default clean-up depends on the source kind; record the one actually used.
    out["postprocess"] = (cfg.postprocess or PostprocessConfig.for_source("proximity")).to_dict()
    return out


def anchor_cache_key(episode: Any, threshold: float, pipeline: ContactPipelineConfig | None) -> str:
    """SHA-1 over everything the clip's anchors depend on (see the module docstring)."""
    h = hashlib.sha1()
    settings = {
        "version": GRAB_CACHE_VERSION,
        "threshold": float(threshold),
        "fps": float(episode.hand.fps),
        "pipeline": _pipeline_dict(pipeline),
        "sequence": episode.meta.get("sequence"),
        "source_frames": episode.meta.get("source_frames"),
        "hand_template": episode.meta.get("hand_template"),
    }
    h.update(json.dumps(settings, sort_keys=True, default=str).encode())
    hand = episode.hand
    for arr in (hand.vertices, hand.faces, hand.vertex_region, hand.tip_apex_vertex,
                np.asarray(episode.object_mesh.vertices), np.asarray(episode.object_mesh.faces), episode.object_poses):
        a = np.ascontiguousarray(arr)
        # Float inputs are hashed at float32 precision so that harmless round-off does not miss.
        h.update((a.astype(np.float32) if a.dtype.kind == "f" else a.astype(np.int64)).tobytes())
    for b in getattr(episode, "object_bodies", None) or ():  # articulated: every body
        for arr in (np.asarray(b.mesh.vertices), np.asarray(b.mesh.faces), b.poses):
            a = np.ascontiguousarray(arr)
            h.update((a.astype(np.float32) if a.dtype.kind == "f" else a.astype(np.int64)).tobytes())
    if hand.vertex_palmar is not None:
        h.update(np.ascontiguousarray(hand.vertex_palmar, dtype=np.int8).tobytes())
    return h.hexdigest()


def default_cache_dir() -> Path:
    """Cache folder of the GRAB benchmark's derived data (under the cache root)."""
    from extreme_motion_retargeting.paths import CACHE_DIR

    return CACHE_DIR / GRAB_CACHE_SUBDIR


def scoring_solid(
    mesh: Any,
    cache_dir: str | os.PathLike[str] | None | bool = None,
    *,
    pitch: float = DEFAULT_PITCH,
    label: str = "object",
) -> FilledSolid:
    """Cavity-filled voxel solid of ``mesh`` (memoized in process and cached on disk)."""
    h = hashlib.sha1()
    h.update(json.dumps({"version": CAVITY_FILL_VERSION, "pitch": float(pitch)}).encode())
    h.update(np.ascontiguousarray(np.asarray(mesh.vertices), dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(np.asarray(mesh.faces), dtype=np.int64).tobytes())
    key = h.hexdigest()[:20]
    path = None
    if cache_dir is not False:
        base = Path(cache_dir) if cache_dir not in (None, True) else default_cache_dir()
        path = base / SOLID_CACHE_SUBDIR / f"{label}_{key}.npz"
    solid = _SOLID_MEMO.get(key)
    if solid is None and path is not None and path.is_file():
        try:
            with np.load(path) as data:
                solid = FilledSolid.from_npz_dict(data)
        except (OSError, KeyError, ValueError):
            solid = None
    stale = False
    if solid is None:
        solid = cavity_fill(mesh, pitch)
        stale = True
    if path is not None and (stale or not path.is_file()):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
        np.savez_compressed(tmp, **solid.to_npz_dict())
        os.replace(tmp, path)
    _SOLID_MEMO[key] = solid
    return solid


def make_grab_clip(
    sequence: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    *,
    mano: Any = None,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float | None = None,
    crop: str = "contact",
    contact_pad_s: float | None = None,
    window: tuple[int, int] | None = None,
    hand_template: str = "auto",
    max_frames: int | None = None,
    threshold: float = GRAB_PROXIMITY_THRESHOLD,
    pipeline: ContactPipelineConfig | None = None,
    cache_dir: str | os.PathLike[str] | None | bool = None,
    episode: Any = None,
    pen_fill: str = "cavity",
    min_cavity_ratio: float = DEFAULT_MIN_CAVITY_RATIO,
    side: str = "right",
    contact_hands: str | None = None,
) -> BenchClip:
    """Episode + anchors of one GRAB bench clip (``mode = "grab"``).

    Args:
        sequence: GRAB sequence relative to the root (``"s1/banana_eat_1.npz"``).
        root, mano, mano_dir, fps, crop, contact_pad_s, window, hand_template: forwarded to
            :func:`extreme_motion_retargeting.datasets.grab.load_grab_sequence` (``fps`` / ``contact_pad_s``
            default to its 30 fps / 0.5 s).
        max_frames: keep only the first ``max_frames`` frames (quick runs). As in
            :func:`extreme_motion_retargeting.eval.bench.make_clip`, the anchors are extracted on the whole loaded
            clip first and then cut.
        threshold: proximity contact distance (default: App. I, 4.5 mm).
        pipeline: :class:`extreme_motion_retargeting.contact.pipeline.ContactPipelineConfig` (default settings,
            clean-up for kind ``"proximity"``).
        cache_dir: anchor cache directory (default :func:`default_cache_dir`); ``False``
            disables the cache.
        episode: an already loaded :class:`extreme_motion_retargeting.datasets.grab.GrabEpisode` (skips loading).
        pen_fill: ``"cavity"`` (default) also scores Eq. 18 against the cavity-filled solid
            when the object has an open cavity (cavity voxels at least ``min_cavity_ratio``
            times the shell's, :mod:`extreme_motion_retargeting.geometry.cavity`); ``"none"`` scores the shell
            only. The cavity-filled solid is cached in ``cache_dir`` as well.
        side, contact_hands: forwarded to ``load_grab_sequence``. A left hand is loaded
            mirrored into a right-hand episode; its clip label (and cache files) end in ``_left``.
    """
    from extreme_motion_retargeting.datasets.grab import DEFAULT_CONTACT_PAD_S, DEFAULT_TARGET_FPS, load_grab_sequence

    if episode is None:
        episode = load_grab_sequence(
            sequence, root, mano=mano, mano_dir=mano_dir, fps=DEFAULT_TARGET_FPS if fps is None else fps,
            crop=crop, contact_pad_s=DEFAULT_CONTACT_PAD_S if contact_pad_s is None else contact_pad_s,
            window=window, hand_template=hand_template, side=side, contact_hands=contact_hands,
        )
    return clip_from_episode(episode, threshold=threshold, pipeline=pipeline, cache_dir=cache_dir,
                             max_frames=max_frames, pen_fill=pen_fill, min_cavity_ratio=min_cavity_ratio)


def clip_from_episode(
    episode: Any,
    *,
    threshold: float = GRAB_PROXIMITY_THRESHOLD,
    pipeline: ContactPipelineConfig | None = None,
    cache_dir: str | os.PathLike[str] | None | bool = None,
    max_frames: int | None = None,
    pen_fill: str = "cavity",
    min_cavity_ratio: float = DEFAULT_MIN_CAVITY_RATIO,
) -> BenchClip:
    """Anchors (cached) and scoring solids of a loaded hand-object episode (GRAB, ARCTIC): the
    second half of :func:`make_grab_clip`, whose arguments these are. The clip label comes from
    ``meta['sequence']`` (``_left`` appended for a mirrored left hand); an articulated object gets
    one cavity-filled solid per body."""
    if pen_fill not in PEN_FILL_MODES:
        raise ValueError(f"pen_fill must be one of {PEN_FILL_MODES}, got {pen_fill!r}")
    rel = str(episode.meta["sequence"])
    mirrored = bool(episode.meta.get("mirrored"))
    label = clip_label(rel) + ("_left" if mirrored else "")
    anchors = None
    path = None
    seconds = 0.0
    cached = False
    if cache_dir is not False:
        base = Path(cache_dir) if cache_dir not in (None, True) else default_cache_dir()
        path = base / f"{label}_{anchor_cache_key(episode, threshold, pipeline)[:20]}.npz"
        if path.is_file():
            try:
                with np.load(path) as data:
                    anchors = ContactAnchors.from_npz_dict(data, "anchors_")
                    seconds = float(data["anchor_seconds"])
                cached = True
            except (OSError, KeyError, ValueError):
                anchors = None
    if anchors is None:
        t0 = time.perf_counter()
        anchors = anchors_from_source(episode.hand, grab_contact_source(episode, threshold), pipeline)
        seconds = time.perf_counter() - t0
        anchors = ContactAnchors(
            region_names=anchors.region_names, c=anchors.c, d=anchors.d, F=anchors.F, active=anchors.active,
            fps=anchors.fps, meta={**anchors.meta, "grab_sequence": rel, "threshold": float(threshold)},
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
            np.savez_compressed(tmp, anchor_seconds=np.asarray(seconds), **anchors.to_npz_dict("anchors_"))
            os.replace(tmp, path)
    extracted_frames = episode.num_frames
    if max_frames is not None and max_frames < episode.num_frames:
        episode, anchors = cut_clip(episode, anchors, slice(0, int(max_frames)))
    episode.meta["anchor_cache_hit"] = cached
    episode.meta["anchor_extraction_frames"] = int(extracted_frames)
    pen_solid = None
    episode.meta["pen_fill"] = pen_fill
    bodies = getattr(episode, "object_bodies", None)
    if pen_fill == "cavity":
        name = re.sub(r"[^A-Za-z0-9_-]", "_", str(episode.meta.get("object", "object"))) + ("_mirrored" if mirrored else "")
        if bodies:  # one solid per body (None where the body has no open cavity)
            solids = [scoring_solid(b.mesh, cache_dir, label=f"{name}_{b.name}") for b in bodies]
            episode.meta["object_cavity_ratio"] = {b.name: sd.cavity_ratio
                                                   for b, sd in zip(bodies, solids, strict=True)}
            pen_solid = [sd if sd.cavity_ratio >= min_cavity_ratio else None for sd in solids]
            if all(sd is None for sd in pen_solid):
                pen_solid = None
        else:
            solid = scoring_solid(episode.object_mesh, cache_dir, label=name)
            episode.meta["object_cavity_ratio"] = solid.cavity_ratio
            if solid.cavity_ratio >= min_cavity_ratio:
                pen_solid = solid
    episode.meta["object_open_cavity"] = pen_solid is not None
    episode.meta["penetration_source"] = ("mesh" if pen_solid is None else "mesh+cavity_fill" if bodies
                                          else f"mesh+{pen_solid.kind}")
    name = (rel[:-4] if rel.endswith(".npz") else rel) + ("_left" if mirrored else "")
    return BenchClip(name, 0, GRAB_MODE, episode, anchors, seconds, label=label,
                     penetration_solid=pen_solid)


# --------------------------------------------------------------------------- bench runs
# The 100-clip GRAB evaluation manifest (selection rule: datasets.grab.select_clips), tracked.
DEFAULT_MANIFEST = CONFIG_DIR / "datasets" / "grab_manifest.json"
RESULT_VERSION = 3


def code_fingerprint(root: Path = PACKAGE_DIR) -> str:
    """SHA-1 over the relative paths and contents of the package sources and configs.

    Any change in them invalidates resumed per-clip results (16 hex digits).
    """
    h = hashlib.sha1()
    files = sorted(f for f in root.rglob("*") if f.is_file() and f.suffix in (".py", ".json")
                   and "__pycache__" not in f.parts)
    for f in files:
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def path_digest(path: Path | None) -> str | None:
    """Short hash of a resolved path, so that a root change is seen without storing it."""
    return None if path is None else hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:12]


def settings_key(settings: dict) -> str:
    """16-hex-digit key of a settings dict (resume only reuses an identical match)."""
    from extreme_motion_retargeting.eval.bench import to_jsonable

    return hashlib.sha1(json.dumps(to_jsonable(settings), sort_keys=True).encode()).hexdigest()[:16]


def select_sequences(root: Path, *, clips: list[str] | None = None, manifest: Path = DEFAULT_MANIFEST,
                     num_clips: int = 100, rebuild: bool = False, min_contact_s: float = 1.0,
                     subjects: list[str] | None = None) -> list[str]:
    """GRAB sequences of a run: ``clips`` (relative to the root) or the first ``num_clips`` of the
    manifest (built with :func:`extreme_motion_retargeting.datasets.grab.build_manifest` when it is
    missing or ``rebuild`` is set)."""
    from extreme_motion_retargeting.datasets.grab import SelectionRule, build_manifest, read_manifest, relative_sequence_path

    if clips:
        return [relative_sequence_path(c, root) for c in clips][:num_clips]
    manifest = Path(manifest)
    if rebuild or not manifest.is_file():
        rule = SelectionRule(num_clips=num_clips, min_contact_s=min_contact_s,
                             subjects=None if subjects is None else tuple(subjects))
        shown = manifest.resolve().relative_to(REPO_ROOT).as_posix() if manifest.resolve().is_relative_to(REPO_ROOT) \
            else manifest.name
        print(f"selecting clips -> {shown}", flush=True)
        build_manifest(manifest, root, rule)
    seqs = read_manifest(manifest)
    if len(seqs) < num_clips:
        print(f"note: the manifest lists {len(seqs)} clips (< {num_clips} requested)")
    return seqs[:num_clips]


def load_clip(run_dir: Path, label: str, key: str, methods: list[str],
              hand_template: str | None = None) -> tuple[dict, dict] | None:
    """Stored result of a clip when it matches ``key``, ``methods`` and (if given) the hand
    template the current settings resolve to; None otherwise."""
    from extreme_motion_retargeting.eval.metrics import ClipMetrics

    js, npz = run_dir / f"{label}.json", run_dir / f"{label}.npz"
    if not (js.is_file() and npz.is_file()):
        return None
    try:
        row = json.loads(js.read_text(encoding="utf-8"))
        if row.get("settings_key") != key or not set(methods) <= set(row.get("methods", {})):
            return None
        if hand_template is not None and row.get("hand_template") != hand_template:
            return None
        with np.load(npz) as data:
            metrics = {m: ClipMetrics.from_npz_dict(data, f"metrics_{m}_") for m in methods}
    except (OSError, KeyError, ValueError, json.JSONDecodeError):
        return None
    return row, metrics


__all__ = [
    "DEFAULT_MANIFEST",
    "GRAB_CACHE_VERSION",
    "RESULT_VERSION",
    "GRAB_MODE",
    "PEN_FILL_MODES",
    "anchor_cache_key",
    "clip_from_episode",
    "clip_label",
    "code_fingerprint",
    "default_cache_dir",
    "grab_contact_source",
    "load_clip",
    "make_grab_clip",
    "path_digest",
    "scoring_solid",
    "select_sequences",
    "settings_key",
]
