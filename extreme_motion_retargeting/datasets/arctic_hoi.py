"""ARCTIC whole-body HOI clips (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`): an articulated object.

One ARCTIC sequence (``"s01/box_use_01"``) becomes one clip at 30 fps (ARCTIC's own rate), cut to
the frames where either hand is within 1 cm of the object plus 0.5 s on either side (the dexterous
task's two-hand crop, :func:`extreme_motion_retargeting.datasets.arctic.load_arctic_sequence` with
``contact_hands="both"``). Per clip:

* the body: SMPL-X from ``raw_seqs/<subject>/<seq>.smplx.npy`` (``transl``, ``global_orient``,
  ``body_pose``, jaw / eye poses, 45-D axis-angle hand poses) on the subject's template mesh
  (``meta/subject_vtemplates/<subject>.obj``) and gender (``meta/misc.json``). The hand poses are
  absolute (``flat_hand_mean=True``: the SMPL-X fingers then agree with the ARCTIC MANO hands to a
  p90 of 20 mm relative to the wrist, against 37 mm with the mean pose added). ARCTIC's world is z up
  with the floor near z = 0 (``meta["floor_estimate_m"]`` records the lowest sole estimate);
* both MANO hands, their contact anchors (EMR's ``contact/`` pipeline: proximity on the object's
  bodies, as the dexterous ARCTIC runs) and the dexterous clips (left mirrored);
* the object as two parts, ``"bottom"`` (the base) and ``"top"`` (rotated about the base's -z axis by
  the articulation angle), ``articulation`` the angle per frame. No support surface (no table).

The ARCTIC root comes from ``root`` / ``$EMR_ARCTIC_DIR`` (default ``<data>/raw_datasets/dexterous/arctic``).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from extreme_motion_retargeting.datasets.grab_hoi import CONTACT_PAD_S, HOI_FPS, _unmirror_anchors, _unmirror_hand


def clip_name(sequence: str) -> str:
    """``"s01/box_use_01"`` -> ``"arctic_s01_box_use_01"``."""
    return "arctic_" + str(sequence).replace("/", "_")


def arctic_body(sequence: str, frames: np.ndarray, fps: float, root: Any = None, model_dir: Any = None) -> Any:
    """SMPL-X body motion of an ARCTIC sequence on the given (30 fps) source frames."""
    import trimesh

    from extreme_motion_retargeting.datasets.arctic import parse_sequence, resolve_arctic_root
    from extreme_motion_retargeting.human.smplx import SMPLXParams, smplx_motion

    base = resolve_arctic_root(root)
    info = parse_sequence(sequence)
    rel = f"{info['subject']}/{info['object']}_{info['intent']}_{info['take']}"
    d = np.load(base / "raw_seqs" / f"{rel}.smplx.npy", allow_pickle=True).item()
    T = len(d["transl"])
    poses = np.concatenate([d["global_orient"][:, None], np.asarray(d["body_pose"]).reshape(T, 21, 3),
                            d["jaw_pose"][:, None], d["leye_pose"][:, None], d["reye_pose"][:, None],
                            np.asarray(d["left_hand_pose"]).reshape(T, 15, 3),
                            np.asarray(d["right_hand_pose"]).reshape(T, 15, 3)], axis=1)[frames]
    vt_rel = f"meta/subject_vtemplates/{info['subject']}.obj"
    vt = np.asarray(trimesh.load(base / vt_rel, process=False, force="mesh").vertices, dtype=np.float64)
    gender = json.loads((base / "meta" / "misc.json").read_text(encoding="utf-8"))[info["subject"]]["gender"]
    meta = {"format": "arctic", "dataset": "arctic", "source": f"raw_seqs/{rel}.smplx.npy", "source_root": "arctic",
            "vtemplate": vt_rel, "subject": info["subject"], "object": info["object"], "intent": info["intent"],
            "source_fps": 30.0, "source_frames": [int(frames[0]), int(frames[-1]) + 1]}
    params = SMPLXParams(poses=poses, trans=np.asarray(d["transl"], np.float64)[frames], betas=np.zeros(0),
                         gender=gender, fps=float(fps), flat_hand_mean=True, v_template=vt, floor_z=0.0, meta=meta)
    return smplx_motion(params, model_dir)


def load_arctic_hoi(sequence: str, root: str | os.PathLike[str] | None = None, *, fps: float = HOI_FPS,
                    contact_pad_s: float = CONTACT_PAD_S, max_frames: int | None = None, anchor_cache: bool = True,
                    body_models: str | os.PathLike[str] | None = None,
                    mano_dir: str | os.PathLike[str] | None = None, window: tuple[int, int] | None = None) -> Any:
    """One ARCTIC sequence as an :class:`~extreme_motion_retargeting.tasks.hoi.HOIInput` (module docstring);
    ``window``: ``[start, stop)`` source frames instead of the proximity crop."""
    from extreme_motion_retargeting.datasets.arctic import load_arctic_sequence, resolve_arctic_root
    from extreme_motion_retargeting.eval.grab_bench import clip_from_episode
    from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput, ObjectPart

    base = resolve_arctic_root(root)
    dex = {}
    for side in SIDES:
        ep = load_arctic_sequence(sequence, base, mano_dir=mano_dir, fps=fps,
                                  crop="contact" if window is None else "none", window=window,
                                  contact_pad_s=contact_pad_s, side=side, contact_hands="both")
        dex[side] = clip_from_episode(ep, cache_dir=None if anchor_cache else False, max_frames=max_frames)
    ep_r, ep_l = dex["right"].episode, dex["left"].episode
    frames = np.asarray(ep_r.meta["source_frames"], dtype=np.int64)[: ep_r.num_frames]
    if not np.array_equal(frames, np.asarray(ep_l.meta["source_frames"])[: ep_l.num_frames]):
        raise ValueError(f"{sequence}: the two hands' crops differ")
    body = arctic_body(sequence, frames, fps, base, body_models)
    params = np.load(base / "raw_seqs" / f"{ep_r.meta['sequence']}.object.npy", allow_pickle=True)
    parts = [ObjectPart(b.name, np.asarray(b.mesh.vertices, np.float64), np.asarray(b.mesh.faces, np.int64),
                        np.asarray(b.poses)) for b in ep_r.object_bodies]
    feet = body.positions[:, body.indices(["left_foot", "right_foot"]), 2].min(1)
    meta = {
        "clip": clip_name(ep_r.meta["sequence"]), "dataset": "arctic", "sequence": str(ep_r.meta["sequence"]),
        "subject": ep_r.meta["subject"], "object": ep_r.meta["object"], "intent": ep_r.meta["intent"],
        "fps": float(fps), "source_fps": ep_r.meta["source_fps"], "source_frames": frames.tolist(),
        "crop": "contact_both" if window is None else "window", "window_src": None if window is None else list(window),
        "contact_pad_s": float(contact_pad_s), "hand_template": ep_r.meta["hand_template"],
        "object_mesh": ep_r.meta["object_mesh"], "table_mesh": None, "articulated": True,
        "articulation_axis": "base part -z through its origin (ARCTIC common/object_tensors.py)",
        "object_open_cavity": False,
        "anchor_frames": {s: int(dex[s].anchors.active.any(1).sum()) for s in SIDES},
        "floor_estimate_m": float(np.percentile(feet, 5)) - float(body.rest_point("left_foot")[1] - body.rest_ground),
    }
    contact = {s: dex[s].anchors.active.any(1) for s in SIDES}
    return HOIInput(
        human_model="smplx", fps=float(fps), body=body,
        hands={"right": ep_r.hand, "left": _unmirror_hand(ep_l.hand)},
        object_vertices=np.asarray(ep_r.object_mesh.vertices, np.float64),
        object_faces=np.asarray(ep_r.object_mesh.faces, np.int64), object_poses=np.asarray(ep_r.object_poses),
        contacts={"right": dex["right"].anchors, "left": _unmirror_anchors(dex["left"].anchors)},
        meta=meta, contact_frames=contact, label_frames=dict(contact), dexterous=dex, parts=parts,
        articulation=np.asarray(params[frames, 0], np.float64))


__all__ = ["arctic_body", "clip_name", "load_arctic_hoi"]
