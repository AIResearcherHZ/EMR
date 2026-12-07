"""HUMOTO whole-body HOI clips (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`): one rigid object.

Reads the converted sequences of ``scripts/data/hoi/humoto_to_smplx.py``
(``<data>/datasets/hoi/humoto_smplx/<name>.npz``; the method is in
:mod:`extreme_motion_retargeting.datasets.humoto`). One sequence becomes one clip at the converted
rate (30 fps), cut to the frames where either MANO hand is within 1 cm of the object plus 0.5 s on
either side (as ARCTIC: :func:`extreme_motion_retargeting.datasets.arctic.load_arctic_sequence` with
``contact_hands="both"``), or to ``window`` (``[start, stop)`` in the converted 30 fps frames). Per clip:

* the body: SMPL-X (neutral, the character's 16 betas, ``flat_hand_mean=True``) on the clip's frames;
  floor at z = 0;
* both MANO hands (the character's 10 betas; the left one rebuilt as a mirrored right hand for the
  dexterous problem, as ARCTIC's), their contact anchors (EMR's ``contact/`` pipeline: proximity on
  the object mesh) and the dexterous clips;
* the object: one rigid part at real size (scale 1). A sequence with several objects takes the one
  the hands are near on most frames, or the one named in the sequence (``"<name>/<object>"``); the
  others are listed in ``meta["other_objects"]``. No support surface (no table).

Sequence ids: ``"humoto:<name>"``, ``"humoto:<name>/<object>"``, with an optional window
``"@start-stop"``; clip names ``"humoto_<name>"`` (``"humoto_<name>_<object>"``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.datasets.grab_hoi import (
    CONTACT_PAD_S,
    _unmirror_anchors,
    _unmirror_hand,
)

CROP_THRESHOLD = 0.010  # m, a MANO vertex this close to an object vertex (ARCTIC's crop rule)
_ADAPTERS: dict[tuple[str, str, bytes], tuple[Any, np.ndarray]] = {}


def split_sequence(sequence: str) -> tuple[str, str | None]:
    """``"<name>"`` / ``"<name>/<object>"`` -> ``(name, object or None)``."""
    name, _, obj = str(sequence).partition("/")
    return name, (obj or None)


def clip_name(sequence: str) -> str:
    """``"<name>"`` -> ``"humoto_<name>"`` (``"<name>/<object>"`` -> ``"humoto_<name>_<object>"``)."""
    return "humoto_" + str(sequence).replace("/", "_")


def converted_path(name: str, data_dir: str | os.PathLike[str] | None = None) -> Path:
    """Path of a converted HUMOTO clip; FileNotFoundError (with the conversion command) when it is missing."""
    from extreme_motion_retargeting.datasets.humoto import converted_dir

    path = converted_dir(data_dir) / f"{name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"HUMOTO clip {name} is not converted: run scripts/data/hoi/humoto_to_smplx.py {name}")
    return path


def read_converted(name: str, data_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The arrays of a converted HUMOTO clip, with its ``meta`` parsed from JSON."""
    with np.load(converted_path(name, data_dir), allow_pickle=False) as d:
        out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


def objects_of(d: dict[str, Any]) -> list[dict[str, Any]]:
    """The converted objects: name, vertices, faces (object frame, m), poses ``[T, 4, 4]`` (Z-up world)."""
    vo, fo = d["object_vertex_offsets"], d["object_face_offsets"]
    out = []
    for k, name in enumerate(d["object_names"]):
        f = d["object_faces"][fo[k]:fo[k + 1]]
        out.append({"name": str(name), "vertices": np.asarray(d["object_vertices"][vo[k]:vo[k + 1]], np.float64),
                    "faces": np.asarray(f, np.int64), "poses": np.asarray(d["object_poses"][:, k], np.float64)})
    return out


def _hand_adapter(side: str, betas: np.ndarray, mano_dir: Any) -> tuple[Any, np.ndarray]:
    """``(right-hand ManoAdapter on the character's shaped template (mirrored for the left), the side's
    shaped template)``; ``flat_hand_mean=True``."""
    import smplx
    import torch

    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path

    path = resolve_mano_path(mano_dir)
    b = np.asarray(betas, np.float64).reshape(10)
    key = (str(path.resolve()), side, b.tobytes())
    if key not in _ADAPTERS:
        model = path if side == "right" else path.with_name("MANO_LEFT.pkl")
        layer = smplx.MANO(model_path=str(model), is_rhand=side == "right", use_pca=False, flat_hand_mean=True,
                           dtype=torch.float64)
        with torch.no_grad():
            shaped = (layer.v_template + torch.einsum("vck,k->vc", layer.shapedirs, torch.as_tensor(b))).numpy()
        adapter = ManoAdapter(path, flat_hand_mean=True, v_template=shaped if side == "right" else shaped @ MIRROR_X,
                              template_name="humoto_betas" + (" (mirrored)" if side == "left" else ""))
        _ADAPTERS[key] = (adapter, shaped)
    return _ADAPTERS[key]


def _hand_inputs(d: dict[str, Any], side: str, idx: np.ndarray, mano_dir: Any) -> dict[str, Any]:
    """MANO inputs of ``side`` on frames ``idx`` as a right hand (mirrored for the left), as
    :func:`extreme_motion_retargeting.datasets.arctic._raw_hand`."""
    from extreme_motion_retargeting.datasets.grab import (
        _AA_MIRROR,
        MIRROR_X,
        mirror_translation_offset,
    )

    adapter, template = _hand_adapter(side, d["mano_betas"], mano_dir)
    go = np.asarray(d[f"mano_{side}_rot"], np.float64)[idx]
    pose = np.asarray(d[f"mano_{side}_pose"], np.float64)[idx]
    transl = np.asarray(d[f"mano_{side}_trans"], np.float64)[idx]
    if side == "left":
        go = go * _AA_MIRROR
        pose = (pose.reshape(len(idx), -1, 3) * _AA_MIRROR).reshape(pose.shape)
        key = "humoto:" + hashlib.sha1(np.asarray(d["mano_betas"], np.float64).tobytes()).hexdigest()[:16]
        transl = transl @ MIRROR_X + mirror_translation_offset(mano_dir, template, key)
    return {"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl}


def _near(verts: np.ndarray, obj: dict[str, Any], frames: np.ndarray, threshold: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    out = np.zeros(len(frames), bool)
    tree = cKDTree(obj["vertices"])
    for i, t in enumerate(frames):
        P = obj["poses"][t]
        local = (verts[i] - P[:3, 3]) @ P[:3, :3]
        out[i] = tree.query(local, distance_upper_bound=threshold)[0].min() <= threshold
    return out


def humoto_body(d: dict[str, Any], frames: np.ndarray, name: str, model_dir: Any = None) -> Any:
    """The SMPL-X body motion of converted HUMOTO data ``d`` on ``frames``."""
    from extreme_motion_retargeting.human.smplx import SMPLXParams, smplx_motion

    fps = float(d["fps"])
    meta = {"format": "humoto", "dataset": "humoto", "source": f"datasets/hoi/humoto_smplx/{name}.npz",
            "source_root": "data", "source_fps": fps, "source_frames": [int(frames[0]), int(frames[-1]) + 1]}
    params = SMPLXParams(poses=np.asarray(d["poses"], np.float64)[frames], trans=np.asarray(d["trans"], np.float64)[frames],
                         betas=np.asarray(d["betas"], np.float64), gender=str(d["gender"]), fps=fps,
                         flat_hand_mean=bool(d["flat_hand_mean"]), floor_z=float(d["floor_z"]), meta=meta)
    return smplx_motion(params, model_dir)


def load_humoto_hoi(sequence: str, root: str | os.PathLike[str] | None = None, *, contact_pad_s: float = CONTACT_PAD_S,
                    max_frames: int | None = None, anchor_cache: bool = True,
                    body_models: str | os.PathLike[str] | None = None, mano_dir: str | os.PathLike[str] | None = None,
                    window: tuple[int, int] | None = None) -> Any:
    """One HUMOTO sequence as an :class:`~extreme_motion_retargeting.tasks.hoi.HOIInput` (module docstring).
    ``root``: the converted set's folder (default ``<data>/datasets/hoi/humoto_smplx``)."""
    import trimesh

    from extreme_motion_retargeting.datasets.grab import (
        GrabEpisode,
        contact_window,
        mirror_mesh,
        mirror_poses,
    )
    from extreme_motion_retargeting.eval.grab_bench import clip_from_episode
    from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

    name, want = split_sequence(sequence)
    d = read_converted(name, root)
    fps = float(d["fps"])
    n_src = len(d["poses"])
    objs = objects_of(d)
    if not objs:
        raise ValueError(f"{name}: no object")
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if stop <= start:
        raise ValueError(f"{name}: empty window {window}")
    src = np.arange(start, stop)
    verts = {}
    for s in SIDES:
        raw = _hand_inputs(d, s, src, mano_dir)
        v, _ = raw["adapter"].forward(raw["global_orient"], raw["hand_pose"], transl=raw["transl"])
        if s == "left":  # the mirrored hand: back to the real left hand
            from extreme_motion_retargeting.datasets.grab import MIRROR_X

            v = v @ MIRROR_X
        verts[s] = v
    near = {o["name"]: {s: _near(verts[s], o, src, CROP_THRESHOLD) for s in SIDES} for o in objs}
    if want is not None:
        if want not in near:
            raise ValueError(f"{name}: no object {want!r} (objects: {sorted(near)})")
        obj_name = want
    else:
        obj_name = max(near, key=lambda k: int((near[k]["right"] | near[k]["left"]).sum()))
    obj = next(o for o in objs if o["name"] == obj_name)
    crop = "window"
    if window is None:
        win = contact_window(near[obj_name]["right"] | near[obj_name]["left"], fps, contact_pad_s)
        crop = "contact_both"
        if win is not None:
            start, stop = start + win[0], start + win[1]
    idx = np.arange(start, stop)
    mesh = trimesh.Trimesh(obj["vertices"], obj["faces"], process=False)
    seq = name if want is None else f"{name}/{obj_name}"
    dex = {}
    for side in SIDES:
        raw = _hand_inputs(d, side, idx, mano_dir)
        hand = raw["adapter"].sequence(raw["global_orient"], raw["hand_pose"], transl=raw["transl"], fps=fps,
                                       meta={"dataset": "humoto", "sequence": seq, "hand_template": "humoto_betas"})
        mirror = side == "left"
        P = obj["poses"][idx]
        meta = {"dataset": "humoto", "sequence": seq, "object": obj_name, "source_fps": fps, "fps": fps, "stride": 1,
                "source_num_frames": n_src, "source_frames": idx.tolist(), "crop": crop,
                "contact_pad_s": float(contact_pad_s) if window is None else None,
                "crop_threshold": CROP_THRESHOLD if window is None else None,
                "window": None if window is None else [int(window[0]), int(window[1])], "hand": side,
                "mirrored": "x" if mirror else None, "hand_pose": "absolute", "flat_hand_mean": True,
                "hand_template": raw["adapter"].template_name, "object_mesh": f"humoto_smplx/{name}.npz:{obj_name}"}
        ep = GrabEpisode(hand=hand, object_mesh=mirror_mesh(mesh) if mirror else mesh,
                         object_poses=mirror_poses(P) if mirror else P, meta=meta, mano_inputs=raw)
        dex[side] = clip_from_episode(ep, cache_dir=None if anchor_cache else False, max_frames=max_frames)
    ep_r, ep_l = dex["right"].episode, dex["left"].episode
    frames = np.asarray(ep_r.meta["source_frames"], dtype=np.int64)[: ep_r.num_frames]
    body = humoto_body(d, frames, name, body_models)
    meta = {
        "clip": clip_name(seq), "dataset": "humoto", "sequence": seq, "humoto_name": name, "object": obj_name,
        "other_objects": [o["name"] for o in objs if o["name"] != obj_name], "fps": fps,
        "source_fps": float(d["source_fps"]), "converted_fps": fps, "source_frames": frames.tolist(),
        "crop": crop, "window_src": None if window is None else list(window), "contact_pad_s": float(contact_pad_s),
        "hand_template": ep_r.meta["hand_template"], "object_mesh": ep_r.meta["object_mesh"], "table_mesh": None,
        "articulated": False, "object_open_cavity": bool(ep_r.meta.get("object_open_cavity", False)),
        "anchor_frames": {s: int(dex[s].anchors.active.any(1).sum()) for s in SIDES},
        "near_frames_1cm": {s: int(near[obj_name][s][frames - src[0]].sum()) for s in SIDES},
        "conversion": {k: d["meta"].get(k) for k in ("tool", "version", "arm_ik_to_mano", "source")},
    }
    contact = {s: dex[s].anchors.active.any(1) for s in SIDES}
    return HOIInput(
        human_model="smplx", fps=fps, body=body, hands={"right": ep_r.hand, "left": _unmirror_hand(ep_l.hand)},
        object_vertices=np.asarray(mesh.vertices, np.float64), object_faces=np.asarray(mesh.faces, np.int64),
        object_poses=np.asarray(ep_r.object_poses),
        contacts={"right": dex["right"].anchors, "left": _unmirror_anchors(dex["left"].anchors)},
        meta=meta, contact_frames=contact, label_frames=dict(contact), dexterous=dex)


__all__ = ["CROP_THRESHOLD", "clip_name", "converted_path", "humoto_body", "load_humoto_hoi", "objects_of",
           "read_converted", "split_sequence"]
