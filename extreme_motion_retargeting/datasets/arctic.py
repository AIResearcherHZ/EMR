"""ARCTIC loader: two MANO hands manipulating an articulated object (Fan et al., CVPR 2023).

ARCTIC is licensed and never bundled. Download it from https://arctic.is.tue.mpg.de and point
``$EMR_ARCTIC_DIR`` (or the ``root`` argument) at the release's ``arctic_data/data`` directory,
which holds ``raw_seqs/<subject>/<object>_<intent>_<take>.{mano,object}.npy`` and
``meta/object_vtemplates/<object>/``. Every path this module records is relative to that root.

Conventions, as in ARCTIC's own code (``common/body_models.py``, ``common/object_tensors.py``)
and checked on the data (``tests/test_data_arctic.py`` pins them when the data is available):

* ``mano.npy`` holds, per hand, ``rot [T, 3]``, ``pose [T, 45]`` (axis-angle, MANO with
  ``flat_hand_mean=False``), ``trans [T, 3]`` (m) and ``shape [10]``. Here each hand is rebuilt
  with ``flat_hand_mean=True`` and the pose plus that hand model's mean pose, on the subject's
  shaped template (the betas baked into the template), so the hand is the same mesh.
* ``object.npy`` is ``[T, 7]``: the articulation angle (rad), the object rotation (axis-angle) and
  its translation (mm). The object is ``meta/object_vtemplates/<object>/mesh.obj`` (mm) split by
  ``parts.json``: vertices labelled 0 form the articulated top, 1 the bottom (the inverse of the
  release notes; ARCTIC's code and the separate ``top.obj`` / ``bottom.obj`` agree on 0 = top).
  World vertices are ``R(rot) R_z(-angle) v + trans`` for the top and ``R(rot) v + trans`` for the
  bottom. The object is two :class:`~extreme_motion_retargeting.datasets.bodies.RigidBody` s,
  ``"bottom"`` and ``"top"``; a face whose vertices carry both labels goes with the label of
  most of its vertices.
* Sequences are 30 fps. ARCTIC has no contact labels: the ``"contact"`` crop uses the hands'
  proximity to the object (a hand vertex within ``crop_threshold`` of an object vertex).

A left hand is loaded mirrored across the world YZ plane, as GRAB's
(:func:`extreme_motion_retargeting.datasets.grab.load_grab_sequence`): the left MANO hand rebuilt
as a right one, with the object bodies mirrored too.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.bodies import RigidBody
from extreme_motion_retargeting.datasets.grab import (
    _AA_MIRROR,
    DEFAULT_CONTACT_PAD_S,
    MIRROR_X,
    GrabEpisode,
    contact_window,
    mirror_mesh,
    mirror_poses,
    mirror_translation_offset,
    resample_indices,
)

ARCTIC_SOURCE_FPS: float = 30.0
TOP_LABEL = 0  # parts.json label of the articulated part
ARTICULATION_AXIS = np.array([0.0, 0.0, -1.0])  # ARCTIC common/object_tensors.py: z_axis
# Contact crop: a hand vertex this close to an object vertex. The object meshes have a few mm
# between vertices, so this is looser than the 4.5 mm App. I rule; the crop pads 0.5 s anyway.
DEFAULT_CROP_THRESHOLD: float = 0.010
_SEQUENCE = re.compile(r"^(s\d+)/([a-z]+)_(use|grab)_(\d+(?:_retake\d*)?)$")

_OBJECT_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_ADAPTER_CACHE: dict[tuple[str, str, bytes], tuple[Any, np.ndarray, np.ndarray]] = {}


def resolve_arctic_root(root: str | os.PathLike[str] | None = None) -> Path:
    """ARCTIC root from ``root``, ``$EMR_ARCTIC_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/arctic``.

    Raises:
        FileNotFoundError: if it has no ``raw_seqs`` directory.
    """
    from extreme_motion_retargeting.paths import ARCTIC_ENV, default_arctic_dir

    path = Path(root) if root is not None else default_arctic_dir()
    if not (path / "raw_seqs").is_dir():
        raise FileNotFoundError(
            f"ARCTIC directory not found: {path.name}. Pass root or set ${ARCTIC_ENV} (default <data root>/raw_datasets/"
            "dexterous/arctic) to the release's arctic_data/data directory (raw_seqs/, meta/; "
            "https://arctic.is.tue.mpg.de).")
    return path


def parse_sequence(sequence: str) -> dict[str, str]:
    """``"s01/box_use_01"`` -> subject, object, intent, take."""
    m = _SEQUENCE.match(str(sequence).removesuffix(".mano.npy"))
    if m is None:
        raise ValueError(f"not an ARCTIC sequence name: {sequence!r} (expected e.g. 's01/box_use_01')")
    return dict(zip(("subject", "object", "intent", "take"), m.groups(), strict=True))


def list_sequences(root: str | os.PathLike[str] | None = None, subjects: Sequence[str] | None = None,
                   intents: Sequence[str] = ("use", "grab")) -> list[str]:
    """Sequences ``"<subject>/<object>_<intent>_<take>"`` under the root, sorted."""
    base = resolve_arctic_root(root)
    out = []
    for f in sorted((base / "raw_seqs").glob("s*/*.mano.npy")):
        seq = f"{f.parent.name}/{f.name.removesuffix('.mano.npy')}"
        info = parse_sequence(seq)
        if (subjects is None or info["subject"] in subjects) and info["intent"] in intents:
            out.append(seq)
    return out


def load_arctic_object(name: str, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The object's rest mesh (m, object frame) and its ``"bottom"`` / ``"top"`` body meshes."""
    base = resolve_arctic_root(root)
    key = (str(base), name)
    if key not in _OBJECT_CACHE:
        folder = base / "meta" / "object_vtemplates" / name
        mesh = trimesh.load(folder / "mesh.obj", process=False, force="mesh")
        mesh = trimesh.Trimesh(np.asarray(mesh.vertices, np.float64) / 1000.0, np.asarray(mesh.faces), process=False)
        labels = np.asarray(json.loads((folder / "parts.json").read_text(encoding="utf-8")), np.int64)
        if len(labels) != len(mesh.vertices):
            raise ValueError(f"{name}: {len(labels)} part labels for {len(mesh.vertices)} vertices")
        face_top = (labels[np.asarray(mesh.faces)] == TOP_LABEL).sum(1) >= 2
        bodies = {}
        for body, sel in (("bottom", ~face_top), ("top", face_top)):
            sub = mesh.submesh([np.flatnonzero(sel)], append=True)
            bodies[body] = trimesh.Trimesh(np.asarray(sub.vertices), np.asarray(sub.faces), process=False)
        _OBJECT_CACHE[key] = {"mesh": mesh, "bodies": bodies, "labels": labels,
                              "mesh_path": f"meta/object_vtemplates/{name}/mesh.obj"}
    return _OBJECT_CACHE[key]


def object_body_poses(params: np.ndarray) -> dict[str, np.ndarray]:
    """``object.npy`` rows ``[T, 7]`` -> ``"bottom"`` / ``"top"`` body-to-world poses ``[T, 4, 4]``."""
    p = np.asarray(params, np.float64)
    T = len(p)
    base = np.tile(np.eye(4), (T, 1, 1))
    base[:, :3, :3] = Rotation.from_rotvec(p[:, 1:4]).as_matrix()
    base[:, :3, 3] = p[:, 4:7] / 1000.0
    hinge = np.tile(np.eye(4), (T, 1, 1))
    hinge[:, :3, :3] = Rotation.from_rotvec(ARTICULATION_AXIS[None] * p[:, :1]).as_matrix()
    return {"bottom": base, "top": base @ hinge}


def _hand_model(mano_dir: Any, side: str, betas: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
    """``(adapter, hand_mean, left_template)``: a right-hand MANO adapter (``flat_hand_mean=True``)
    on the subject's shaped template (mirrored for the left hand), the ``side`` model's mean pose
    and, for the left hand, its shaped template (for :func:`mirror_translation_offset`)."""
    import smplx
    import torch

    from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path

    path = resolve_mano_path(mano_dir)
    b = np.asarray(betas, np.float32).reshape(10)
    key = (str(path.resolve()), side, b.tobytes())
    if key not in _ADAPTER_CACHE:
        model = path if side == "right" else path.with_name("MANO_LEFT.pkl")
        layer = smplx.MANO(model_path=str(model), is_rhand=side == "right", use_pca=False, flat_hand_mean=False)
        with torch.no_grad():
            shaped = (layer.v_template + torch.einsum("vck,k->vc", layer.shapedirs, torch.as_tensor(b))).numpy()
        hand_mean = layer.hand_mean.detach().cpu().numpy().astype(np.float64)
        template = shaped.astype(np.float64)
        adapter = ManoAdapter(path, flat_hand_mean=True, v_template=template if side == "right" else template @ MIRROR_X,
                              template_name="arctic_betas" + (" (mirrored)" if side == "left" else ""))
        _ADAPTER_CACHE[key] = (adapter, hand_mean, template)
    return _ADAPTER_CACHE[key]


def proximity_frames(hand_vertices: np.ndarray, bodies: Sequence[RigidBody], threshold: float) -> np.ndarray:
    """``[T]`` bool: frames on which a hand vertex lies within ``threshold`` of an object vertex."""
    v = np.asarray(hand_vertices, np.float64)
    out = np.zeros(len(v), bool)
    for t in range(len(v)):
        pts = np.concatenate([np.asarray(b.mesh.vertices) @ b.poses[t, :3, :3].T + b.poses[t, :3, 3] for b in bodies])
        out[t] = cKDTree(pts).query(v[t], distance_upper_bound=threshold)[0].min() <= threshold
    return out


def _raw_hand(mano: dict, side: str, idx: np.ndarray, mano_dir: Any) -> dict[str, Any]:
    """MANO inputs of ``side`` on frames ``idx`` as a right hand (mirrored for the left)."""
    h = mano[side]
    adapter, hand_mean, template = _hand_model(mano_dir, side, h["shape"])
    go = np.asarray(h["rot"], np.float64)[idx]
    pose = np.asarray(h["pose"], np.float64)[idx] + hand_mean
    transl = np.asarray(h["trans"], np.float64)[idx]
    if side == "left":
        go = go * _AA_MIRROR
        pose = (pose.reshape(len(idx), -1, 3) * _AA_MIRROR).reshape(pose.shape)
        key = "arctic:" + hashlib.sha1(np.asarray(h["shape"], np.float32).tobytes()).hexdigest()[:16]
        transl = transl @ MIRROR_X + mirror_translation_offset(mano_dir, template, key)
    return {"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl}


def load_arctic_sequence(
    sequence: str,
    root: str | os.PathLike[str] | None = None,
    *,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float = ARCTIC_SOURCE_FPS,
    crop: Literal["contact", "none"] = "contact",
    contact_pad_s: float = DEFAULT_CONTACT_PAD_S,
    crop_threshold: float = DEFAULT_CROP_THRESHOLD,
    window: tuple[int, int] | None = None,
    side: Literal["right", "left"] = "right",
    contact_hands: Literal["right", "left", "both"] | None = None,
) -> GrabEpisode:
    """Load one ARCTIC sequence as a hand-object episode with an articulated object.

    Args:
        sequence: ``"<subject>/<object>_<intent>_<take>"``, e.g. ``"s01/box_use_01"``.
        root: ARCTIC root (default ``$EMR_ARCTIC_DIR``).
        mano_dir: MANO models (``MANO_RIGHT.pkl`` and ``MANO_LEFT.pkl``; default ``$EMR_MANO_DIR``).
        fps: target frame rate (frame striding from 30 fps).
        crop: ``"contact"`` cuts the clip to the frames where the ``contact_hands`` are within
            ``crop_threshold`` of the object, plus ``contact_pad_s`` seconds on either side.
        window: optional ``(start, stop)`` source-frame window applied before the crop.
        side: the hand to load (``"left"``: mirrored into a right hand, ``meta["mirrored"] = "x"``).
        contact_hands: hands whose proximity sets the crop (default ``side``; ``"both"`` gives the
            two hands of a clip the same window).
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    info = parse_sequence(sequence)
    rel = f"{info['subject']}/{info['object']}_{info['intent']}_{info['take']}"
    base = resolve_arctic_root(root)
    mano = np.load(base / "raw_seqs" / f"{rel}.mano.npy", allow_pickle=True).item()
    params = np.load(base / "raw_seqs" / f"{rel}.object.npy", allow_pickle=True)
    n_src = len(params)
    if any(len(mano[s]["rot"]) != n_src for s in ("right", "left")):
        raise ValueError(f"{rel}: hand and object frame counts differ")
    obj = load_arctic_object(info["object"], base)
    poses = object_body_poses(params)
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if crop == "contact":
        hands = {"right": ("right",), "left": ("left",), "both": ("right", "left")}[contact_hands or side]
        src = np.arange(start, stop)
        bodies = [RigidBody(k, m, poses[k][src]) for k, m in obj["bodies"].items()]
        near = np.zeros(len(src), bool)
        for s in hands:
            raw = _raw_hand(mano, s, src, mano_dir)
            verts, _ = raw["adapter"].forward(raw["global_orient"], raw["hand_pose"], transl=raw["transl"])
            if s == "left":  # the mirrored hand against the unmirrored object: mirror it back
                verts = verts @ MIRROR_X
            near |= proximity_frames(verts, bodies, crop_threshold)
        win = contact_window(near, ARCTIC_SOURCE_FPS, contact_pad_s)
        if win is not None:
            start, stop = start + win[0], start + win[1]
    elif crop != "none":
        raise ValueError(f"crop must be 'contact' or 'none', got {crop!r}")
    idx = resample_indices(n_src, ARCTIC_SOURCE_FPS, fps, start, stop)
    mirror = side == "left"
    raw = _raw_hand(mano, side, idx, mano_dir)
    hand = raw["adapter"].sequence(raw["global_orient"], raw["hand_pose"], transl=raw["transl"], fps=float(fps),
                                   meta={"dataset": "arctic", "sequence": rel, "hand_template": "arctic_betas"})
    bodies = []
    for name in ("bottom", "top"):
        mesh, P = obj["bodies"][name], poses[name][idx]
        bodies.append(RigidBody(name, mirror_mesh(mesh), mirror_poses(P)) if mirror else RigidBody(name, mesh, P))
    meta: dict[str, Any] = {
        "dataset": "arctic",
        "sequence": rel,
        "subject": info["subject"],
        "object": info["object"],
        "intent": info["intent"],
        "source_fps": ARCTIC_SOURCE_FPS,
        "fps": float(fps),
        "stride": int(round(ARCTIC_SOURCE_FPS / fps)),
        "source_num_frames": n_src,
        "source_frames": idx.tolist(),
        "crop": crop,
        "contact_pad_s": float(contact_pad_s) if crop == "contact" else None,
        "crop_threshold": float(crop_threshold) if crop == "contact" else None,
        "window": None if window is None else [int(window[0]), int(window[1])],
        "hand": side,
        "mirrored": "x" if mirror else None,
        "hand_pose": "pose + hand_mean",
        "flat_hand_mean": True,
        "hand_template": raw["adapter"].template_name,
        "object_mesh": obj["mesh_path"],
        "articulation_rad": [float(params[idx, 0].min()), float(params[idx, 0].max())],
    }
    rest, base_poses = obj["mesh"], poses["bottom"][idx]
    return GrabEpisode(
        hand=hand,
        object_mesh=mirror_mesh(rest) if mirror else rest,
        object_poses=mirror_poses(base_poses) if mirror else base_poses,
        meta=meta,
        mano_inputs=raw,
        object_bodies=tuple(bodies),
    )


__all__ = [
    "ARCTIC_SOURCE_FPS",
    "DEFAULT_CROP_THRESHOLD",
    "list_sequences",
    "load_arctic_object",
    "load_arctic_sequence",
    "object_body_poses",
    "parse_sequence",
    "proximity_frames",
    "resolve_arctic_root",
]
