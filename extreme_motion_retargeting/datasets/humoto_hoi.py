"""HUMOTO whole-body HOI clips (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`): one rigid object."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.datasets.grab import (
    MIRROR_X,
    GrabEpisode,
    beta_mano_adapter,
    contact_window,
    mirror_mano_motion,
    mirror_mesh,
    mirror_poses,
)
from extreme_motion_retargeting.datasets.grab_hoi import CONTACT_PAD_S, _hoi_from_dex

CROP_THRESHOLD = 0.010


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
    return [
        {
            "name": str(n),
            "vertices": np.asarray(d["object_vertices"][vo[k] : vo[k + 1]], np.float64),
            "faces": np.asarray(d["object_faces"][fo[k] : fo[k + 1]], np.int64),
            "poses": np.asarray(d["object_poses"][:, k], np.float64),
        }
        for k, n in enumerate(d["object_names"])
    ]


def _hand_inputs(d: dict[str, Any], side: str, idx: np.ndarray, mano_dir: Any) -> dict[str, Any]:
    adapter, template, _, _ = beta_mano_adapter(mano_dir, side, d["mano_betas"], label="humoto_betas", float64=True)
    go, pose, transl = mirror_mano_motion(
        np.asarray(d[f"mano_{side}_rot"], np.float64)[idx],
        np.asarray(d[f"mano_{side}_pose"], np.float64)[idx],
        np.asarray(d[f"mano_{side}_trans"], np.float64)[idx],
        side,
        mano_dir,
        template,
        "humoto:" + hashlib.sha1(np.asarray(d["mano_betas"], np.float64).tobytes()).hexdigest()[:16],
    )
    return {"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl}


def _near(verts: np.ndarray, obj: dict[str, Any], frames: np.ndarray, threshold: float) -> np.ndarray:
    from scipy.spatial import cKDTree

    P = obj["poses"][frames]
    local = np.einsum("tji,tvj->tvi", P[:, :3, :3], verts - P[:, None, :3, 3])
    return (
        cKDTree(obj["vertices"])
        .query(local.reshape(-1, 3), distance_upper_bound=threshold)[0]
        .reshape(len(frames), -1)
        .min(1)
        <= threshold
    )


def humoto_body(d: dict[str, Any], frames: np.ndarray, name: str, model_dir: Any = None) -> Any:
    """The SMPL-X body motion of converted HUMOTO data ``d`` on ``frames``."""
    from extreme_motion_retargeting.human.smplx import SMPLXParams, smplx_motion

    fps = float(d["fps"])
    meta = {
        "format": "humoto",
        "dataset": "humoto",
        "source": f"datasets/hoi/humoto_smplx/{name}.npz",
        "source_root": "data",
        "source_fps": fps,
        "source_frames": [int(frames[0]), int(frames[-1]) + 1],
    }
    return smplx_motion(
        SMPLXParams(
            poses=np.asarray(d["poses"], np.float64)[frames],
            trans=np.asarray(d["trans"], np.float64)[frames],
            betas=np.asarray(d["betas"], np.float64),
            gender=str(d["gender"]),
            fps=fps,
            flat_hand_mean=bool(d["flat_hand_mean"]),
            floor_z=float(d["floor_z"]),
            meta=meta,
        ),
        model_dir,
    )


def load_humoto_hoi(
    sequence: str,
    root: str | os.PathLike[str] | None = None,
    *,
    contact_pad_s: float = CONTACT_PAD_S,
    max_frames: int | None = None,
    anchor_cache: bool = True,
    body_models: str | os.PathLike[str] | None = None,
    mano_dir: str | os.PathLike[str] | None = None,
    window: tuple[int, int] | None = None,
) -> Any:
    """One HUMOTO sequence as an :class:`~extreme_motion_retargeting.tasks.hoi.HOIInput` (module docstring). ``root``:
    the converted set's folder (default ``<data>/datasets/hoi/humoto_smplx``).
    """
    import trimesh
    from extreme_motion_retargeting.eval.grab_bench import clip_from_episode
    from extreme_motion_retargeting.tasks.hoi.types import SIDES

    name, want = split_sequence(sequence)
    d = read_converted(name, root)
    fps, n_src, objs = float(d["fps"]), len(d["poses"]), objects_of(d)
    if not objs:
        raise ValueError(f"{name}: no object")
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if stop <= start:
        raise ValueError(f"{name}: empty window {window}")
    src = np.arange(start, stop)
    verts = {
        s: (v @ MIRROR_X if s == "left" else v)
        for s in SIDES
        for raw in [_hand_inputs(d, s, src, mano_dir)]
        for v, _ in [raw["adapter"].forward(raw["global_orient"], raw["hand_pose"], transl=raw["transl"])]
    }
    near = {o["name"]: {s: _near(verts[s], o, src, CROP_THRESHOLD) for s in SIDES} for o in objs}
    if want is not None and want not in near:
        raise ValueError(f"{name}: no object {want!r} (objects: {sorted(near)})")
    obj_name = want if want is not None else max(near, key=lambda k: int((near[k]["right"] | near[k]["left"]).sum()))
    obj, crop = next(o for o in objs if o["name"] == obj_name), ("window" if window is not None else "contact_both")
    if (
        window is None
        and (win := contact_window(near[obj_name]["right"] | near[obj_name]["left"], fps, contact_pad_s)) is not None
    ):
        start, stop = start + win[0], start + win[1]
    idx, mesh, seq = (
        np.arange(start, stop),
        trimesh.Trimesh(obj["vertices"], obj["faces"], process=False),
        (name if want is None else f"{name}/{obj_name}"),
    )
    dex = {}
    for side in SIDES:
        raw, mirror, P = _hand_inputs(d, side, idx, mano_dir), side == "left", obj["poses"][idx]
        hand = raw["adapter"].sequence(
            raw["global_orient"],
            raw["hand_pose"],
            transl=raw["transl"],
            fps=fps,
            meta={"dataset": "humoto", "sequence": seq, "hand_template": "humoto_betas"},
        )
        ep_meta = {
            "dataset": "humoto",
            "sequence": seq,
            "object": obj_name,
            "source_fps": fps,
            "fps": fps,
            "stride": 1,
            "source_num_frames": n_src,
            "source_frames": idx.tolist(),
            "crop": crop,
            "contact_pad_s": float(contact_pad_s) if window is None else None,
            "crop_threshold": CROP_THRESHOLD if window is None else None,
            "window": None if window is None else [int(window[0]), int(window[1])],
            "hand": side,
            "mirrored": "x" if mirror else None,
            "hand_pose": "absolute",
            "flat_hand_mean": True,
            "hand_template": raw["adapter"].template_name,
            "object_mesh": f"humoto_smplx/{name}.npz:{obj_name}",
        }
        dex[side] = clip_from_episode(
            GrabEpisode(
                hand=hand,
                object_mesh=mirror_mesh(mesh) if mirror else mesh,
                object_poses=mirror_poses(P) if mirror else P,
                meta=ep_meta,
                mano_inputs=raw,
            ),
            cache_dir=None if anchor_cache else False,
            max_frames=max_frames,
        )
    ep_r = dex["right"].episode
    frames = np.asarray(ep_r.meta["source_frames"], dtype=np.int64)[: ep_r.num_frames]
    meta = {
        "clip": clip_name(seq),
        "dataset": "humoto",
        "sequence": seq,
        "humoto_name": name,
        "object": obj_name,
        "other_objects": [o["name"] for o in objs if o["name"] != obj_name],
        "fps": fps,
        "source_fps": float(d["source_fps"]),
        "converted_fps": fps,
        "source_frames": frames.tolist(),
        "crop": crop,
        "window_src": None if window is None else list(window),
        "contact_pad_s": float(contact_pad_s),
        "hand_template": ep_r.meta["hand_template"],
        "object_mesh": ep_r.meta["object_mesh"],
        "table_mesh": None,
        "articulated": False,
        "object_open_cavity": bool(ep_r.meta.get("object_open_cavity", False)),
        "anchor_frames": {s: int(dex[s].anchors.active.any(1).sum()) for s in SIDES},
        "near_frames_1cm": {s: int(near[obj_name][s][frames - src[0]].sum()) for s in SIDES},
        "conversion": {k: d["meta"].get(k) for k in ("tool", "version", "arm_ik_to_mano", "source")},
    }
    return _hoi_from_dex(fps, humoto_body(d, frames, name, body_models), dex, mesh, ep_r.object_poses, meta)


__all__ = [
    "CROP_THRESHOLD",
    "clip_name",
    "converted_path",
    "humoto_body",
    "load_humoto_hoi",
    "objects_of",
    "read_converted",
    "split_sequence",
]
