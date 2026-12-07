"""GRAB whole-body HOI clips (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`).

One GRAB sequence becomes one clip at 30 fps (stride 4 from 120 fps), cut to the union of both
hands' GRAB contact windows plus 0.5 s on either side (the crop of the ``hoi_grab22`` clip list and
of the dexterous task's two-hand runs, ``contact_hands="both"``). Per clip:

* the body: SMPL-X with both hands (GRAB ``body.params.fullpose``, the subject's template mesh) on
  exactly the clip's source frames (:func:`extreme_motion_retargeting.datasets.grab.read_grab_body`);
* both MANO hands and their contact force targets from EMR's ``contact/`` pipeline (App. I proximity
  rule on the true object mesh, cached under the cache root): the dexterous task's clip
  (:func:`extreme_motion_retargeting.eval.grab_bench.make_grab_clip`) per side, the left one
  mirrored into a right-hand problem (kept as ``HOIInput.dexterous``), and the same hands and
  anchors in the real world (``hands``, ``contacts``; left reflected back);
* the object (mesh in its frame, poses; one part), the table, GRAB's per-vertex contact labels per
  hand. Contact frames are the anchors' frames (the HOI evaluator's contact frames); GRAB's own labels are kept
  as ``label_frames``.

The GRAB root comes from ``root`` / ``$EMR_GRAB_DIR`` (default ``<data>/raw_datasets/dexterous/grab``),
SMPL-X from ``$EMR_BODY_MODELS_DIR``, MANO from ``$EMR_MANO_DIR``. Clip lists:
``configs/datasets/hoi_grab22.json``, ``hoi_tune4.json``, ``hoi_bimanual4.json``
(:func:`read_clip_list`).
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np


HOI_FPS = 30.0
CONTACT_PAD_S = 0.5
CLIP_LISTS: dict[str, str] = {"hoi_grab22": "datasets/hoi_grab22.json", "hoi_tune4": "datasets/hoi_tune4.json",
                              "hoi_bimanual4": "datasets/hoi_bimanual4.json"}


def clip_list_path(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a clip list given by name or path
    (:func:`~extreme_motion_retargeting.datasets.hoi_clips.clip_list_path`)."""
    from extreme_motion_retargeting.datasets.hoi_clips import clip_list_path as _path

    return _path(name_or_path)


def read_clip_list(name_or_path: str | os.PathLike[str]) -> list[str]:
    """GRAB sequences (``"s1/cup_drink_1"``) of a clip list (``"hoi_tune4"`` or a path); other
    datasets' clips are left out (:func:`extreme_motion_retargeting.datasets.hoi_clips.read_clip_entries`
    reads them all)."""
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
    """A mirrored-scene (right MANO) hand reflected back by ``MIRROR_X``: the real left hand."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    faces = np.ascontiguousarray(np.asarray(hand.faces)[:, ::-1])
    return replace(hand, keypoints=hand.keypoints @ MIRROR_X, vertices=hand.vertices @ MIRROR_X,
                   vertex_normals=hand.vertex_normals @ MIRROR_X, faces=faces, side="left",
                   meta={**hand.meta, "mirrored": None})


def _unmirror_anchors(anchors: Any) -> Any:
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    return replace(anchors, c=anchors.c @ MIRROR_X, d=anchors.d @ MIRROR_X, meta={**anchors.meta, "side": "left"})


def body_on_frames(sequence: str, frames: np.ndarray, fps: float, root: Any = None, model_dir: Any = None) -> Any:
    """SMPL-X body motion of a GRAB sequence on the given 120 fps source frames."""
    from extreme_motion_retargeting.datasets.grab import read_grab_body
    from extreme_motion_retargeting.human.smplx import smplx_motion

    p = read_grab_body(sequence, root, target_fps=None)
    p = replace(p, poses=p.poses[frames], trans=p.trans[frames], fps=float(fps),
                expression=None if p.expression is None else p.expression[frames],
                meta={**(p.meta or {}), "source_frames": [int(frames[0]), int(frames[-1]) + 1],
                      "stride": int(np.round(np.median(np.diff(frames)))) if len(frames) > 1 else 1})
    return smplx_motion(p, model_dir)


def load_grab_hoi(sequence: str, root: str | os.PathLike[str] | None = None, *, fps: float = HOI_FPS,
                  contact_pad_s: float = CONTACT_PAD_S, hand_template: str = "auto", max_frames: int | None = None,
                  anchor_cache: bool = True, body_models: str | os.PathLike[str] | None = None,
                  mano_dir: str | os.PathLike[str] | None = None, window: tuple[int, int] | None = None) -> Any:
    """One GRAB sequence (``"s1/cup_drink_1"``) as a :class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`
    (module docstring). ``window``: ``[start, stop)`` source frames (120 fps) instead of the contact
    crop (the clip lists' windows). ``max_frames`` keeps the first frames only (quick runs)."""
    from extreme_motion_retargeting.datasets.grab import resolve_grab_root
    from extreme_motion_retargeting.eval.grab_bench import make_grab_clip
    from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

    base = resolve_grab_root(root)
    dex = {}
    for side in SIDES:
        dex[side] = make_grab_clip(sequence, base, mano_dir=mano_dir, fps=fps,
                                   crop="contact" if window is None else "none", window=window,
                                   contact_pad_s=contact_pad_s, hand_template=hand_template, max_frames=max_frames,
                                   cache_dir=None if anchor_cache else False, side=side, contact_hands="both")
    ep_r, ep_l = dex["right"].episode, dex["left"].episode
    frames = np.asarray(ep_r.meta["source_frames"], dtype=np.int64)[: ep_r.num_frames]
    if not np.array_equal(frames, np.asarray(ep_l.meta["source_frames"])[: ep_l.num_frames]):
        raise ValueError(f"{sequence}: the two hands' crops differ")
    body = body_on_frames(sequence, frames, fps, base, body_models)
    name = clip_name(sequence)
    labels_r = ep_r.right_hand_object_contact()
    labels_l = ep_l.right_hand_object_contact()  # the mirrored episode's labels are swapped: left hand
    meta = {
        "clip": name, "dataset": "grab", "sequence": str(ep_r.meta["sequence"]), "subject": ep_r.meta["subject"],
        "gender": ep_r.meta.get("gender"), "object": ep_r.meta["object"], "intent": ep_r.meta["intent"],
        "fps": float(fps), "source_fps": ep_r.meta["source_fps"], "source_frames": frames.tolist(),
        "crop": "contact_both" if window is None else "window", "window_src": None if window is None else list(window),
        "contact_pad_s": float(contact_pad_s), "hand_template": ep_r.meta["hand_template"],
        "object_mesh": ep_r.meta["object_mesh"], "table_mesh": ep_r.meta.get("table_mesh"),
        "object_open_cavity": bool(ep_r.meta.get("object_open_cavity", False)),
        "anchor_frames": {"right": int(dex["right"].anchors.active.any(1).sum()),
                          "left": int(dex["left"].anchors.active.any(1).sum())},
    }
    tm = ep_r.table_mesh
    return HOIInput(
        human_model="smplx", fps=float(fps), body=body,
        hands={"right": ep_r.hand, "left": _unmirror_hand(ep_l.hand)},
        object_vertices=np.asarray(ep_r.object_mesh.vertices, dtype=np.float64),
        object_faces=np.asarray(ep_r.object_mesh.faces, dtype=np.int64), object_poses=np.asarray(ep_r.object_poses),
        contacts={"right": dex["right"].anchors, "left": _unmirror_anchors(dex["left"].anchors)},
        meta=meta,
        table_vertices=None if tm is None else np.asarray(tm.vertices, dtype=np.float64),
        table_faces=None if tm is None else np.asarray(tm.faces, dtype=np.int64),
        table_poses=None if ep_r.table_poses is None else np.asarray(ep_r.table_poses),
        contact_frames={s: dex[s].anchors.active.any(1) for s in SIDES},
        label_frames={"right": labels_r.any(1), "left": labels_l.any(1)},
        contact_vertices={"right": labels_r, "left": labels_l},
        dexterous=dex,
    )


__all__ = ["CLIP_LISTS", "CONTACT_PAD_S", "HOI_FPS", "body_on_frames", "clip_list_path", "clip_name", "load_grab_hoi",
           "read_clip_list", "sequence_of"]
