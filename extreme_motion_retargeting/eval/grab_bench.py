"""GRAB bench: GRAB sequence -> anchors -> retargeting -> App. G metrics (CARD Tab. 1 protocol)."""

from __future__ import annotations

import contextlib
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
from extreme_motion_retargeting.eval.bench import BenchClip, cut_clip, to_jsonable
from extreme_motion_retargeting.geometry.cavity import (
    CAVITY_FILL_VERSION,
    DEFAULT_MIN_CAVITY_RATIO,
    DEFAULT_PITCH,
    FilledSolid,
    cavity_fill,
)
from extreme_motion_retargeting.paths import CACHE_DIR, CONFIG_DIR, PACKAGE_DIR, REPO_ROOT

GRAB_MODE, GRAB_CACHE_VERSION, RESULT_VERSION = "grab", 1, 3
GRAB_CACHE_SUBDIR, SOLID_CACHE_SUBDIR, PEN_FILL_MODES = "grab_anchors", "solids", ("cavity", "none")
_SOLID_MEMO: dict[str, FilledSolid] = {}
DEFAULT_MANIFEST = CONFIG_DIR / "datasets" / "grab_manifest.json"


def clip_label(sequence: str) -> str:
    """File stem of a GRAB clip: ``s1/banana_eat_1.npz`` -> ``s1_banana_eat_1``."""
    return str(sequence).removesuffix(".npz").replace("/", "_")


def grab_contact_source(episode: Any, threshold: float = GRAB_PROXIMITY_THRESHOLD) -> Any:
    """Proximity contact on the true object mesh (App. I rule by default); for an articulated object, on the union of
    its bodies.
    """
    return proximity_contact(object_bodies(episode), threshold=threshold)


def default_cache_dir() -> Path:
    """Cache folder of the GRAB benchmark's derived data (under the cache root)."""
    return CACHE_DIR / GRAB_CACHE_SUBDIR


def anchor_cache_key(episode: Any, threshold: float, pipeline: ContactPipelineConfig | None) -> str:
    """SHA-1 over everything the clip's anchors depend on (see the module docstring)."""
    cfg = pipeline or ContactPipelineConfig()
    p_dict = {**asdict(cfg), "postprocess": (cfg.postprocess or PostprocessConfig.for_source("proximity")).to_dict()}
    h = hashlib.sha1(
        json.dumps(
            {
                "version": GRAB_CACHE_VERSION,
                "threshold": float(threshold),
                "fps": float(episode.hand.fps),
                "pipeline": p_dict,
                "sequence": episode.meta.get("sequence"),
                "source_frames": episode.meta.get("source_frames"),
                "hand_template": episode.meta.get("hand_template"),
            },
            sort_keys=True,
            default=str,
        ).encode()
    )
    hand = episode.hand
    arrays = [
        hand.vertices,
        hand.faces,
        hand.vertex_region,
        hand.tip_apex_vertex,
        np.asarray(episode.object_mesh.vertices),
        np.asarray(episode.object_mesh.faces),
        episode.object_poses,
        *(
            x
            for b in (getattr(episode, "object_bodies", None) or ())
            for x in (np.asarray(b.mesh.vertices), np.asarray(b.mesh.faces), b.poses)
        ),
    ]
    for arr in arrays:
        a = np.ascontiguousarray(arr)
        h.update((a.astype(np.float32) if a.dtype.kind == "f" else a.astype(np.int64)).tobytes())
    if hand.vertex_palmar is not None:
        h.update(np.ascontiguousarray(hand.vertex_palmar, dtype=np.int8).tobytes())
    return h.hexdigest()


def _reflect_solid(src: FilledSolid) -> FilledSolid:
    out = FilledSolid(
        np.array(
            [-(src.origin[0] + (src.filled.shape[0] - 1) * src.pitch), src.origin[1], src.origin[2]], dtype=np.float64
        ),
        src.pitch,
        np.ascontiguousarray(src.filled[::-1, :, :]),
        src.solid_voxels,
        src.cavity_voxels,
        src.kind,
    )
    if src._depth is not None:
        out._depth = np.ascontiguousarray(src._depth[::-1, :, :])
    return out


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def scoring_solid(
    mesh: Any,
    cache_dir: str | os.PathLike[str] | None | bool = None,
    *,
    pitch: float = DEFAULT_PITCH,
    label: str = "object",
) -> FilledSolid:
    """Cavity-filled voxel solid of ``mesh`` (memoized in process and cached on disk)."""
    h = hashlib.sha1(json.dumps({"version": CAVITY_FILL_VERSION, "pitch": float(pitch)}).encode())
    h.update(
        np.ascontiguousarray(np.asarray(mesh.vertices), dtype=np.float32).tobytes()
        + np.ascontiguousarray(np.asarray(mesh.faces), dtype=np.int64).tobytes()
    )
    key = h.hexdigest()[:20]
    path = (
        None
        if cache_dir is False
        else (Path(cache_dir) if cache_dir not in (None, True) else default_cache_dir())
        / SOLID_CACHE_SUBDIR
        / f"{label}_{key}.npz"
    )
    solid, stale = _SOLID_MEMO.get(key), False
    if solid is None and path is not None and path.is_file():
        with contextlib.suppress(OSError, KeyError, ValueError), np.load(path) as data:
            solid = FilledSolid.from_npz_dict(data)
    if solid is None:
        src = getattr(mesh, "_emr_mirror_of", None)
        solid, stale = (
            (
                _reflect_solid(scoring_solid(src, cache_dir, pitch=pitch, label=label.replace("_mirrored", "")))
                if src is not None
                else cavity_fill(mesh, pitch)
            ),
            True,
        )
    if path is not None and (stale or not path.is_file()):
        _atomic_save_npz(path, **solid.to_npz_dict())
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
    """Episode + anchors of one GRAB bench clip (``mode = "grab"``)."""
    from extreme_motion_retargeting.datasets.grab import DEFAULT_CONTACT_PAD_S, DEFAULT_TARGET_FPS, load_grab_sequence

    episode = (
        load_grab_sequence(
            sequence,
            root,
            mano=mano,
            mano_dir=mano_dir,
            fps=DEFAULT_TARGET_FPS if fps is None else fps,
            crop=crop,
            contact_pad_s=DEFAULT_CONTACT_PAD_S if contact_pad_s is None else contact_pad_s,
            window=window,
            hand_template=hand_template,
            side=side,
            contact_hands=contact_hands,
        )
        if episode is None
        else episode
    )
    return clip_from_episode(
        episode,
        threshold=threshold,
        pipeline=pipeline,
        cache_dir=cache_dir,
        max_frames=max_frames,
        pen_fill=pen_fill,
        min_cavity_ratio=min_cavity_ratio,
    )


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
    """Anchors (cached) and scoring solids of a loaded hand-object episode (GRAB, ARCTIC): the second half of
    :func:`make_grab_clip`, whose arguments these are. The clip label comes from ``meta['sequence']`` (``_left``
    appended for a mirrored left hand); an articulated object gets one cavity-filled solid per body.
    """
    if pen_fill not in PEN_FILL_MODES:
        raise ValueError(f"pen_fill must be one of {PEN_FILL_MODES}, got {pen_fill!r}")
    rel, mirrored = str(episode.meta["sequence"]), bool(episode.meta.get("mirrored"))
    label, anchors, path, seconds, cached = clip_label(rel) + ("_left" if mirrored else ""), None, None, 0.0, False
    if cache_dir is not False:
        base = Path(cache_dir) if cache_dir not in (None, True) else default_cache_dir()
        path = base / f"{label}_{anchor_cache_key(episode, threshold, pipeline)[:20]}.npz"
        if path.is_file():
            with contextlib.suppress(OSError, KeyError, ValueError), np.load(path) as data:
                anchors, seconds, cached = (
                    ContactAnchors.from_npz_dict(data, "anchors_"),
                    float(data["anchor_seconds"]),
                    True,
                )
    if anchors is None:
        t0 = time.perf_counter()
        anc = anchors_from_source(episode.hand, grab_contact_source(episode, threshold), pipeline)
        seconds = time.perf_counter() - t0
        anchors = ContactAnchors(
            anc.region_names,
            anc.c,
            anc.d,
            anc.F,
            anc.active,
            anc.fps,
            {**anc.meta, "grab_sequence": rel, "threshold": float(threshold)},
        )
        if path is not None:
            _atomic_save_npz(path, anchor_seconds=np.asarray(seconds), **anchors.to_npz_dict("anchors_"))
    extracted_frames = episode.num_frames
    if max_frames is not None and max_frames < episode.num_frames:
        episode, anchors = cut_clip(episode, anchors, slice(0, int(max_frames)))
    episode.meta.update(anchor_cache_hit=cached, anchor_extraction_frames=int(extracted_frames), pen_fill=pen_fill)
    pen_solid, bodies = None, getattr(episode, "object_bodies", None)
    if pen_fill == "cavity":
        obj_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(episode.meta.get("object", "object"))) + (
            "_mirrored" if mirrored else ""
        )
        if bodies:
            solids = [scoring_solid(b.mesh, cache_dir, label=f"{obj_name}_{b.name}") for b in bodies]
            episode.meta["object_cavity_ratio"] = {
                b.name: sd.cavity_ratio for b, sd in zip(bodies, solids, strict=True)
            }
            cand = [sd if sd.cavity_ratio >= min_cavity_ratio else None for sd in solids]
            pen_solid = None if all(sd is None for sd in cand) else cand
        else:
            solid = scoring_solid(episode.object_mesh, cache_dir, label=obj_name)
            episode.meta["object_cavity_ratio"] = solid.cavity_ratio
            pen_solid = solid if solid.cavity_ratio >= min_cavity_ratio else None
    episode.meta.update(
        object_open_cavity=pen_solid is not None,
        penetration_source="mesh"
        if pen_solid is None
        else ("mesh+cavity_fill" if bodies else f"mesh+{pen_solid.kind}"),
    )
    return BenchClip(
        rel.removesuffix(".npz") + ("_left" if mirrored else ""),
        0,
        GRAB_MODE,
        episode,
        anchors,
        seconds,
        label=label,
        penetration_solid=pen_solid,
    )


def code_fingerprint(root: Path = PACKAGE_DIR) -> str:
    """SHA-1 over the relative paths and contents of the package sources and configs."""
    h = hashlib.sha1()
    for f in sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts
    ):
        h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:16]


def path_digest(path: Path | None) -> str | None:
    """Short hash of a resolved path, so that a root change is seen without storing it."""
    return None if path is None else hashlib.sha1(str(Path(path).resolve()).encode()).hexdigest()[:12]


def settings_key(settings: dict) -> str:
    """16-hex-digit key of a settings dict (resume only reuses an identical match)."""
    return hashlib.sha1(json.dumps(to_jsonable(settings), sort_keys=True).encode()).hexdigest()[:16]


def select_sequences(
    root: Path,
    *,
    clips: list[str] | None = None,
    manifest: Path = DEFAULT_MANIFEST,
    num_clips: int = 100,
    rebuild: bool = False,
    min_contact_s: float = 1.0,
    subjects: list[str] | None = None,
) -> list[str]:
    """GRAB sequences of a run: ``clips`` (relative to the root) or the first ``num_clips`` of the manifest (built with
    :func:`extreme_motion_retargeting.datasets.grab.build_manifest` when it is missing or ``rebuild`` is set).
    """
    from extreme_motion_retargeting.datasets.grab import (
        SelectionRule,
        build_manifest,
        read_manifest,
        relative_sequence_path,
    )

    if clips:
        return [relative_sequence_path(c, root) for c in clips][:num_clips]
    manifest = Path(manifest)
    if rebuild or not manifest.is_file():
        resolved = manifest.resolve()
        shown = resolved.relative_to(REPO_ROOT).as_posix() if resolved.is_relative_to(REPO_ROOT) else manifest.name
        print(f"selecting clips -> {shown}", flush=True)
        build_manifest(
            manifest, root, SelectionRule(num_clips, min_contact_s, None if subjects is None else tuple(subjects))
        )
    return read_manifest(manifest)[:num_clips]


def load_clip(
    run_dir: Path, label: str, key: str, methods: list[str], hand_template: str | None = None
) -> tuple[dict, dict] | None:
    """Stored result of a clip when it matches ``key``, ``methods`` and (if given) the hand template the current
    settings resolve to; None otherwise.
    """
    from extreme_motion_retargeting.eval.metrics import ClipMetrics

    js, npz = run_dir / f"{label}.json", run_dir / f"{label}.npz"
    if not (js.is_file() and npz.is_file()):
        return None
    with contextlib.suppress(OSError, KeyError, ValueError, json.JSONDecodeError):
        row = json.loads(js.read_text(encoding="utf-8"))
        if (
            row.get("settings_key") == key
            and set(methods) <= set(row.get("methods", {}))
            and (hand_template is None or row.get("hand_template") == hand_template)
        ):
            with np.load(npz) as data:
                return row, {m: ClipMetrics.from_npz_dict(data, f"metrics_{m}_") for m in methods}
    return None


__all__ = [
    "DEFAULT_MANIFEST",
    "GRAB_CACHE_VERSION",
    "GRAB_MODE",
    "PEN_FILL_MODES",
    "RESULT_VERSION",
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
