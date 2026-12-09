"""GRAB whole-body HOI clips (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`)."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

HOI_FPS, CONTACT_PAD_S = 30.0, 0.5
CLIP_LISTS: dict[str, str] = {k: f"datasets/{k}.json" for k in ("hoi_grab22", "hoi_tune4", "hoi_bimanual4")}


def clip_list_path(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a clip list given by name or path
    (:func:`~extreme_motion_retargeting.datasets.hoi_clips.clip_list_path`).
    """
    from extreme_motion_retargeting.datasets.hoi_clips import clip_list_path as _path

    return _path(name_or_path)


def read_clip_list(name_or_path: str | os.PathLike[str]) -> list[str]:
    """GRAB sequences (``"s1/cup_drink_1"``) of a clip list (``"hoi_tune4"`` or a path); other datasets' clips are left
    out (:func:`extreme_motion_retargeting.datasets.hoi_clips.read_clip_entries` reads them all).
    """
    from extreme_motion_retargeting.datasets.hoi_clips import read_clip_entries

    return [e.sequence for e in read_clip_entries(name_or_path) if e.dataset == "grab"]


def clip_name(sequence: str) -> str:
    """``"s1/cup_drink_1"`` -> ``"s1_cup_drink_1"``."""
    from extreme_motion_retargeting.eval.grab_bench import clip_label

    return clip_label(sequence)


def sequence_of(clip: str) -> str:
    """``"s1_cup_drink_1"`` -> ``"s1/cup_drink_1"`` (inverse of :func:`clip_name`)."""
    subject, rest = clip.split("_", 1)
    return f"{subject}/{rest}"


def _unmirror_hand(hand: Any) -> Any:
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    return replace(
        hand,
        keypoints=hand.keypoints @ MIRROR_X,
        vertices=hand.vertices @ MIRROR_X,
        vertex_normals=hand.vertex_normals @ MIRROR_X,
        faces=np.ascontiguousarray(np.asarray(hand.faces)[:, ::-1]),
        side="left",
        meta={**hand.meta, "mirrored": None},
    )


def _unmirror_anchors(anchors: Any) -> Any:
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    return replace(anchors, c=anchors.c @ MIRROR_X, d=anchors.d @ MIRROR_X, meta={**anchors.meta, "side": "left"})


def _hoi_from_dex(
    fps: float, body: Any, dex: dict[str, Any], mesh: Any, poses: Any, meta: dict[str, Any], **kw: Any
) -> Any:
    from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

    contact = {s: dex[s].anchors.active.any(1) for s in SIDES}
    return HOIInput(
        human_model="smplx",
        fps=float(fps),
        body=body,
        hands={"right": dex["right"].episode.hand, "left": _unmirror_hand(dex["left"].episode.hand)},
        object_vertices=np.asarray(mesh.vertices, dtype=np.float64),
        object_faces=np.asarray(mesh.faces, dtype=np.int64),
        object_poses=np.asarray(poses),
        contacts={"right": dex["right"].anchors, "left": _unmirror_anchors(dex["left"].anchors)},
        meta=meta,
        contact_frames=contact,
        **{"label_frames": dict(contact), "dexterous": dex, **kw},
    )


def body_on_frames(sequence: str, frames: np.ndarray, fps: float, root: Any = None, model_dir: Any = None) -> Any:
    """SMPL-X body motion of a GRAB sequence on the given 120 fps source frames."""
    from extreme_motion_retargeting.datasets.grab import read_grab_body
    from extreme_motion_retargeting.human.smplx import smplx_motion

    p = read_grab_body(sequence, root, target_fps=None)
    stride = int(np.round(np.median(np.diff(frames)))) if len(frames) > 1 else 1
    return smplx_motion(
        replace(
            p,
            poses=p.poses[frames],
            trans=p.trans[frames],
            fps=float(fps),
            expression=None if p.expression is None else p.expression[frames],
            meta={**(p.meta or {}), "source_frames": [int(frames[0]), int(frames[-1]) + 1], "stride": stride},
        ),
        model_dir,
    )


def load_grab_hoi(
    sequence: str,
    root: str | os.PathLike[str] | None = None,
    *,
    fps: float = HOI_FPS,
    contact_pad_s: float = CONTACT_PAD_S,
    hand_template: str = "auto",
    max_frames: int | None = None,
    anchor_cache: bool = True,
    body_models: str | os.PathLike[str] | None = None,
    mano_dir: str | os.PathLike[str] | None = None,
    window: tuple[int, int] | None = None,
) -> Any:
    """One GRAB sequence (``"s1/cup_drink_1"``) as a :class:`~extreme_motion_retargeting.tasks.hoi.HOIInput` (module
    docstring). ``window``: ``[start, stop)`` source frames (120 fps) instead of the contact crop (the clip lists'
    windows). ``max_frames`` keeps the first frames only (quick runs).
    """
    from extreme_motion_retargeting.datasets.grab import resolve_grab_root
    from extreme_motion_retargeting.eval.grab_bench import make_grab_clip
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    base = resolve_grab_root(root)
    dex = {
        s: make_grab_clip(
            sequence,
            base,
            mano_dir=mano_dir,
            fps=fps,
            crop="contact" if window is None else "none",
            window=window,
            contact_pad_s=contact_pad_s,
            hand_template=hand_template,
            max_frames=max_frames,
            cache_dir=None if anchor_cache else False,
            side=s,
            contact_hands="both",
        )
        for s in SIDES
    }
    ep_r, ep_l = dex["right"].episode, dex["left"].episode
    frames = np.asarray(ep_r.meta["source_frames"], dtype=np.int64)[: ep_r.num_frames]
    if not np.array_equal(frames, np.asarray(ep_l.meta["source_frames"])[: ep_l.num_frames]):
        raise ValueError(f"{sequence}: the two hands' crops differ")
    lr, ll, tm = ep_r.right_hand_object_contact(), ep_l.right_hand_object_contact(), ep_r.table_mesh
    meta = {
        "clip": clip_name(sequence),
        "dataset": "grab",
        "sequence": str(ep_r.meta["sequence"]),
        "subject": ep_r.meta["subject"],
        "gender": ep_r.meta.get("gender"),
        "object": ep_r.meta["object"],
        "intent": ep_r.meta["intent"],
        "fps": float(fps),
        "source_fps": ep_r.meta["source_fps"],
        "source_frames": frames.tolist(),
        "crop": "contact_both" if window is None else "window",
        "window_src": None if window is None else list(window),
        "contact_pad_s": float(contact_pad_s),
        "hand_template": ep_r.meta["hand_template"],
        "object_mesh": ep_r.meta["object_mesh"],
        "table_mesh": ep_r.meta.get("table_mesh"),
        "object_open_cavity": bool(ep_r.meta.get("object_open_cavity", False)),
        "anchor_frames": {s: int(dex[s].anchors.active.any(1).sum()) for s in SIDES},
    }
    return _hoi_from_dex(
        fps,
        body_on_frames(sequence, frames, fps, base, body_models),
        dex,
        ep_r.object_mesh,
        ep_r.object_poses,
        meta,
        table_vertices=None if tm is None else np.asarray(tm.vertices, dtype=np.float64),
        table_faces=None if tm is None else np.asarray(tm.faces, dtype=np.int64),
        table_poses=None if ep_r.table_poses is None else np.asarray(ep_r.table_poses),
        label_frames={"right": lr.any(1), "left": ll.any(1)},
        contact_vertices={"right": lr, "left": ll},
    )


__all__ = [
    "CLIP_LISTS",
    "CONTACT_PAD_S",
    "HOI_FPS",
    "body_on_frames",
    "clip_list_path",
    "clip_name",
    "load_grab_hoi",
    "read_clip_list",
    "sequence_of",
]
