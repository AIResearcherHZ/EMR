"""GRAB loader for the Tab. 1 GRAB bed (Sec. 4.1; GRAB: Taheri et al., ECCV 2020)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from emr.datasets.bodies import RigidBody
from emr.human.hand import HumanHandSequence

GRAB_DIR_ENV, GRAB_SOURCE_FPS, DEFAULT_TARGET_FPS, DEFAULT_CONTACT_PAD_S = "EMR_GRAB_DIR", 120.0, 30.0, 0.5
_FINGERS = ("Index", "Middle", "Pinky", "Ring", "Thumb")
LEFT_HAND_PART_IDS: dict[str, int] = {
    "L_Hand": 21,
    **{f"L_{f}{s}": 26 + 3 * i + s - 1 for i, f in enumerate(_FINGERS) for s in (1, 2, 3)},
}
RIGHT_HAND_PART_IDS: dict[str, int] = {
    "R_Hand": 22,
    **{f"R_{f}{s}": 41 + 3 * i + s - 1 for i, f in enumerate(_FINGERS) for s in (1, 2, 3)},
}
_RIGHT_IDS, _LEFT_IDS = (
    np.array(sorted(RIGHT_HAND_PART_IDS.values()), dtype=np.int64),
    np.array(sorted(LEFT_HAND_PART_IDS.values()), dtype=np.int64),
)
MIRROR_X, _AA_MIRROR, _SUBJECT_DIR = np.diag([-1.0, 1.0, 1.0]), np.array([1.0, -1.0, -1.0]), re.compile(r"^s\d+$")
HandTemplate = Literal["auto", "subject", "mean"]
Crop = Literal["contact", "none"]
ManoLike = Any
_WARNED_TEMPLATES: set[str] = set()
_MESH_CACHE: OrderedDict[Path, trimesh.Trimesh] = OrderedDict()
_ADAPTER_CACHE: OrderedDict[tuple[str, str | None, bool], Any] = OrderedDict()
_BETA_ADAPTER_CACHE: OrderedDict[tuple, tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_MIRROR_OFFSET_CACHE: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
_MESH_CACHE_MAX, _ADAPTER_CACHE_MAX, _BETA_ADAPTER_CACHE_MAX, _MIRROR_OFFSET_CACHE_MAX = 4, 2, 4, 16


def _lru_put(cache: dict, key: Any, value: Any, limit: int) -> Any:
    cache[key] = value
    if isinstance(cache, OrderedDict):
        cache.move_to_end(key)
    while len(cache) > limit:
        cache.pop(next(iter(cache)))
    return value


def _lru_touch(cache: dict, key: Any) -> Any:
    if isinstance(cache, OrderedDict):
        cache.move_to_end(key)
    return cache[key]


def resolve_grab_root(root: str | os.PathLike[str] | None = None) -> Path:
    """GRAB root from ``root``, ``$EMR_GRAB_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/grab``
    (:mod:`emr.paths`).
    """
    from emr.paths import default_grab_dir

    path = Path(root) if root is not None else default_grab_dir()
    if not path.is_dir():
        raise FileNotFoundError(
            f"GRAB directory not found: {path.name}. Pass root or set ${GRAB_DIR_ENV} to the GRAB directory."
        )
    return path


def relative_sequence_path(sequence: str | os.PathLike[str], root: str | os.PathLike[str]) -> str:
    """POSIX path of ``sequence`` relative to the GRAB ``root`` (``.npz`` appended if missing)."""
    p = Path(sequence)
    p = p if p.suffix == ".npz" else p.with_name(p.name + ".npz")
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(Path(root).resolve())
        except ValueError as exc:
            raise ValueError(f"sequence {p.name} is not inside the GRAB root") from exc
    rel = p.as_posix()
    if rel.startswith("../") or "/../" in rel:
        raise ValueError(f"sequence path {rel!r} leaves the GRAB root")
    return rel


def list_sequences(root: str | os.PathLike[str] | None = None, subjects: Sequence[str] | None = None) -> list[str]:
    """Sorted relative paths ``<subject>/<name>.npz`` of every sequence under the root."""
    base = resolve_grab_root(root)
    return [
        f"{sub.name}/{f.name}"
        for sub in sorted(p for p in base.iterdir() if p.is_dir() and _SUBJECT_DIR.match(p.name))
        if subjects is None or sub.name in subjects
        for f in sorted(sub.glob("*.npz"))
    ]


def load_grab_npz(path: str | os.PathLike[str], keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Raw content of one GRAB sequence file (all keys, or only ``keys`` that exist)."""
    with np.load(path, allow_pickle=True) as data:
        want = data.files if keys is None else [k for k in keys if k in data.files]
        return {k: (v.item() if (v := data[k]).ndim == 0 else v) for k in want}


def _internal_path(root: Path, rel: str) -> Path:
    return root / Path(str(rel).replace("\\", "/"))


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Mesh at ``path`` without processing (vertex order kept for the contact labels), cached."""
    key = path.resolve()
    if key not in _MESH_CACHE:
        return _lru_put(_MESH_CACHE, key, trimesh.load(key, process=False, force="mesh"), _MESH_CACHE_MAX)
    return _lru_touch(_MESH_CACHE, key)


def object_poses_from_params(global_orient: np.ndarray, transl: np.ndarray) -> np.ndarray:
    """Object-to-world transforms ``[T, 4, 4]`` of GRAB object (or table) parameters."""
    go, tr = (
        np.asarray(global_orient, dtype=np.float64).reshape(-1, 3),
        np.asarray(transl, dtype=np.float64).reshape(-1, 3),
    )
    poses = np.tile(np.eye(4), (len(go), 1, 1))
    poses[:, :3, :3], poses[:, :3, 3] = np.swapaxes(Rotation.from_rotvec(go).as_matrix(), 1, 2), tr
    return poses


def resample_indices(
    num_frames: int,
    source_fps: float = GRAB_SOURCE_FPS,
    target_fps: float = DEFAULT_TARGET_FPS,
    start: int = 0,
    stop: int | None = None,
) -> np.ndarray:
    """Source frame indices of a ``target_fps`` clip by frame striding over ``[start, stop)``."""
    ratio = float(source_fps) / float(target_fps)
    stride = int(round(ratio))
    if stride < 1 or abs(stride - ratio) > 1e-6:
        raise ValueError(f"target fps {target_fps} must divide the source fps {source_fps}")
    start, stop = max(0, int(start)), (num_frames if stop is None else min(int(stop), num_frames))
    if start >= stop:
        raise ValueError(f"empty frame window [{start}, {stop})")
    return np.arange(start, stop, stride, dtype=np.int64)


def _isin(labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    from emr.prep import fast_prep

    labels = np.asarray(labels)
    if fast_prep() and labels.dtype in (np.int8, np.uint8):
        lut = np.zeros(256, bool)
        lut[np.asarray(ids, np.int64) & 255] = True
        return lut[labels.view(np.uint8)]
    return np.isin(labels, ids)


def right_hand_contact(labels: np.ndarray) -> np.ndarray:
    """``[T, V]`` bool: object vertices GRAB labels as touched by a right-hand part."""
    return _isin(labels, _RIGHT_IDS)


def left_hand_contact(labels: np.ndarray) -> np.ndarray:
    """``[T, V]`` bool: object vertices GRAB labels as touched by a left-hand part."""
    return _isin(labels, _LEFT_IDS)


def swap_hand_labels(labels: np.ndarray) -> np.ndarray:
    """GRAB contact labels with every left-hand part id and its right-hand twin exchanged (the labels of the mirrored
    scene).
    """
    out = np.asarray(labels).copy()
    for name, lid in LEFT_HAND_PART_IDS.items():
        rid = RIGHT_HAND_PART_IDS["R" + name[1:]]
        out[labels == lid], out[labels == rid] = rid, lid
    return out


def mirror_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` reflected by :data:`MIRROR_X` (faces reversed, so normals still point outward)."""
    out = trimesh.Trimesh(np.asarray(mesh.vertices) @ MIRROR_X, np.asarray(mesh.faces)[:, ::-1], process=False)
    out._emr_mirror_of = getattr(mesh, "_emr_mirror_of", mesh)
    return out


def mirror_poses(poses: np.ndarray) -> np.ndarray:
    """Object poses ``[T, 4, 4]`` of the mirrored scene (``M P M`` with ``M = diag(MIRROR_X, 1)``)."""
    M = np.diag([-1.0, 1.0, 1.0, 1.0])
    return M @ np.asarray(poses) @ M


def contact_window(
    contact_frames: np.ndarray, fps: float = GRAB_SOURCE_FPS, pad_s: float = DEFAULT_CONTACT_PAD_S
) -> tuple[int, int] | None:
    """``[start, stop)`` from the first to the last contact frame, padded by ``pad_s`` seconds."""
    if not len(idx := np.flatnonzero(np.asarray(contact_frames, dtype=bool))):
        return None
    pad = int(round(pad_s * fps))
    return max(0, int(idx[0]) - pad), min(len(contact_frames), int(idx[-1]) + 1 + pad)


@dataclass(eq=False)
class GrabEpisode:
    """One hand-object sequence (GRAB, or ARCTIC: :mod:`emr.datasets.arctic`), resampled, with
    the right hand as a MANO mesh sequence.
    """

    hand: HumanHandSequence
    object_mesh: trimesh.Trimesh
    object_poses: np.ndarray
    meta: dict[str, Any]
    object_contact: np.ndarray | None = None
    table_mesh: trimesh.Trimesh | None = None
    table_poses: np.ndarray | None = None
    mano_inputs: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    object_bodies: tuple[RigidBody, ...] | None = None

    @property
    def num_frames(self) -> int:
        return int(self.hand.num_frames)

    def right_hand_object_contact(self) -> np.ndarray:
        """``[T, V_obj]`` bool: GRAB's right-hand contact labels per object vertex."""
        if self.object_contact is None:
            raise ValueError("this episode carries no GRAB contact labels")
        return right_hand_contact(self.object_contact)

    def right_hand_contact_frames(self) -> np.ndarray:
        """``[T]`` bool: frames on which GRAB labels some right-hand contact."""
        return np.asarray(self.right_hand_object_contact().any(axis=1), dtype=bool)

    def object_vertices_world(self, t: int) -> np.ndarray:
        """Object vertices of frame ``t`` in the world frame."""
        return np.asarray(self.object_mesh.vertices) @ self.object_poses[t, :3, :3].T + self.object_poses[t, :3, 3]

    def select_frames(self, frames: Sequence[int] | slice | np.ndarray) -> GrabEpisode:
        """Copy restricted to ``frames`` (hand, poses, labels and ``meta['source_frames']``)."""
        idx = np.arange(self.num_frames)[frames] if isinstance(frames, slice) else np.asarray(frames, dtype=np.int64)
        h, meta = self.hand, dict(self.meta)
        if "source_frames" in meta:
            meta["source_frames"] = [meta["source_frames"][i] for i in idx]
        return replace(
            self,
            hand=replace(h, keypoints=h.keypoints[idx], vertices=h.vertices[idx], vertex_normals=h.vertex_normals[idx]),
            object_poses=self.object_poses[idx],
            object_contact=None if self.object_contact is None else self.object_contact[idx],
            table_poses=None if self.table_poses is None else self.table_poses[idx],
            meta=meta,
            mano_inputs=None
            if self.mano_inputs is None
            else {
                k: (np.asarray(v)[idx] if k in ("global_orient", "hand_pose", "transl") else v)
                for k, v in self.mano_inputs.items()
            },
            object_bodies=None if self.object_bodies is None else tuple(b.select(idx) for b in self.object_bodies),
        )


def _default_adapter(
    mano_dir: str | os.PathLike[str] | None, template: Path | None, template_name: str, mirror: bool = False
) -> Any:
    from emr.human.mano import ManoAdapter, load_mano_numpy, resolve_mano_path

    model_path = resolve_mano_path(mano_dir)
    key = (str(model_path.resolve()), None if template is None else str(template.resolve()), bool(mirror))
    if key not in _ADAPTER_CACHE:
        v_template = None if template is None else np.asarray(load_mesh(template).vertices)
        if mirror:
            if v_template is None:
                left = load_mano_numpy(model_path.with_name("MANO_LEFT.pkl"), flat_hand_mean=True, dtype=np.float32)
                v_template = np.asarray(left.v_template, np.float64)
            v_template = v_template @ MIRROR_X
        try:
            _lru_put(
                _ADAPTER_CACHE,
                key,
                ManoAdapter(
                    model_path, flat_hand_mean=True, v_template=v_template, template_name=template_name
                ),
                _ADAPTER_CACHE_MAX,
            )
        except ValueError as exc:
            if template is None:
                raise
            raise ValueError(f"bad GRAB subject hand template {template_name}: {exc}") from exc
    else:
        _lru_touch(_ADAPTER_CACHE, key)
    return _ADAPTER_CACHE[key]


def beta_mano_adapter(
    mano_dir: Any, side: str, betas: np.ndarray, *, label: str, flat_hand_mean: bool = True, float64: bool = False
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    """MANO layer of ``side`` shaped by ``betas`` (cached): ``(ManoAdapter, shaped template, root joint, hand_mean)``; a
    left hand gets the mirrored right-hand adapter, labelled ``label (mirrored)``.
    """
    from emr.human.mano import ManoAdapter, load_mano_numpy, resolve_mano_path

    path = resolve_mano_path(mano_dir)
    dt = np.float64 if float64 else np.float32
    b = np.asarray(betas, dt).reshape(10)
    key = (str(path.resolve()), side, label, flat_hand_mean, float64, b.tobytes())
    if key not in _BETA_ADAPTER_CACHE:
        layer = load_mano_numpy(
            path if side == "right" else path.with_name("MANO_LEFT.pkl"),
            flat_hand_mean=flat_hand_mean,
            dtype=dt,
        )
        shaped = layer.v_template + np.einsum("vck,k->vc", layer.shapedirs, b)
        root = (layer.J_regressor[0] @ shaped).astype(np.float64)
        tmpl = shaped.astype(np.float64)
        hand_mean = np.asarray(layer.hand_mean, dtype=np.float64).copy()
        adapter = ManoAdapter(
            path,
            flat_hand_mean=True,
            v_template=tmpl if side == "right" else tmpl @ MIRROR_X,
            template_name=label + (" (mirrored)" if side == "left" else ""),
        )
        _lru_put(_BETA_ADAPTER_CACHE, key, (adapter, tmpl, root, hand_mean), _BETA_ADAPTER_CACHE_MAX)
    else:
        _lru_touch(_BETA_ADAPTER_CACHE, key)
    return _BETA_ADAPTER_CACHE[key]


def mirror_mano_motion(
    go: np.ndarray,
    pose: np.ndarray,
    transl: np.ndarray,
    side: str,
    mano_dir: Any,
    template: np.ndarray | None,
    key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MANO global orientation, pose and translation of a left hand mirrored into right-hand form (unchanged for the
    right hand).
    """
    if side != "left":
        return go, pose, transl
    return (
        go * _AA_MIRROR,
        (pose.reshape(len(go), -1, 3) * _AA_MIRROR).reshape(pose.shape),
        transl @ MIRROR_X + mirror_translation_offset(mano_dir, template, key),
    )


def _template_choice(root: Path, vtemp_rel: str | None, hand_template: str) -> tuple[Path | None, bool]:
    template = None if vtemp_rel is None else _internal_path(root, vtemp_rel)
    return template, (template is not None and template.is_file() and hand_template != "mean")


def resolved_hand_template(
    sequence: str | os.PathLike[str], root: str | os.PathLike[str] | None = None, hand_template: HandTemplate = "auto"
) -> str | None:
    """``meta['hand_template']`` that :func:`load_grab_sequence` would record now, without MANO."""
    if hand_template not in ("auto", "subject", "mean"):
        raise ValueError(f"hand_template must be 'auto', 'subject' or 'mean', got {hand_template!r}")
    base = resolve_grab_root(root)
    vtemp_rel = load_grab_npz(base / relative_sequence_path(sequence, base), ("rhand",)).get("rhand", {}).get("vtemp")
    _, use_subject = _template_choice(base, vtemp_rel, hand_template)
    return (
        None if (hand_template == "subject" and not use_subject) else (str(vtemp_rel) if use_subject else "mano_mean")
    )


def mirror_translation_offset(mano_dir: Any, template_vertices: np.ndarray | None, key: str) -> np.ndarray:
    """Constant ``c`` with ``M v_left(theta, t) = v_right(M theta, 0) + M t + c`` (m)."""
    from emr.human.mano import load_mano_numpy, resolve_mano_path

    path = resolve_mano_path(mano_dir)
    ck = (str(path.resolve()), key)
    if ck not in _MIRROR_OFFSET_CACHE:
        left = load_mano_numpy(
            path.with_name("MANO_LEFT.pkl"),
            flat_hand_mean=True,
            v_template=None if template_vertices is None else np.asarray(template_vertices, np.float32),
            dtype=np.float32,
        )
        right = load_mano_numpy(
            path,
            flat_hand_mean=True,
            v_template=(left.v_template @ MIRROR_X).astype(np.float32),
            dtype=np.float32,
        )
        z = {
            k: np.zeros((1, n), dtype=np.float32)
            for k, n in (("betas", 10), ("global_orient", 3), ("hand_pose", 45), ("transl", 3))
        }
        offset = (left(**z).vertices[0] @ MIRROR_X - right(**z).vertices[0]).mean(0).astype(np.float64)
        _lru_put(_MIRROR_OFFSET_CACHE, ck, offset, _MIRROR_OFFSET_CACHE_MAX)
    else:
        _lru_touch(_MIRROR_OFFSET_CACHE, ck)
    return _MIRROR_OFFSET_CACHE[ck]


def _hand_adapter(
    mano: ManoLike,
    mano_dir: Any,
    root: Path,
    vtemp_rel: str | None,
    hand_template: HandTemplate,
    subject: str,
    mirror: bool = False,
) -> Any:
    from emr.human.mano import ManoAdapter

    if hand_template not in ("auto", "subject", "mean"):
        raise ValueError(f"hand_template must be 'auto', 'subject' or 'mean', got {hand_template!r}")
    template, use_subject = _template_choice(root, vtemp_rel, hand_template)
    if hand_template == "subject" and not use_subject:
        raise FileNotFoundError(f"subject hand template not found: {vtemp_rel} (relative to the GRAB root)")
    if not use_subject and hand_template == "auto" and subject not in _WARNED_TEMPLATES:
        _WARNED_TEMPLATES.add(subject)
        warnings.warn(
            f"GRAB subject hand template {vtemp_rel} not found; using mean MANO shape for {subject}.",
            RuntimeWarning,
            stacklevel=3,
        )
    name = (str(vtemp_rel) if use_subject else "mano_mean") + (" (mirrored)" if mirror else "")
    if isinstance(mano, ManoAdapter):
        if mirror:
            raise ValueError("a left hand needs the default MANO adapter (it is rebuilt mirrored)")
        if use_subject and mano.template_name == "mano_mean":
            warnings.warn(
                "an injected mean-shape MANO adapter ignores the subject hand template", RuntimeWarning, stacklevel=3
            )
        adapter, name = mano, mano.template_name
    elif mano is not None:
        verts = np.asarray(load_mesh(template).vertices) if use_subject else None
        if mirror and verts is None:
            raise ValueError("a mirrored left hand from a MANO factory needs the subject template")
        adapter = mano(verts @ MIRROR_X if mirror else verts)
    else:
        adapter = _default_adapter(mano_dir, template if use_subject else None, name, mirror)
    if np.abs(np.asarray(adapter.flat_hand_pose)).max() > 1e-8:
        raise ValueError("GRAB hands need a MANO model built with flat_hand_mean=True")
    return adapter, name


def load_grab_sequence(
    sequence: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    *,
    mano: ManoLike = None,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float = DEFAULT_TARGET_FPS,
    crop: Crop = "contact",
    contact_pad_s: float = DEFAULT_CONTACT_PAD_S,
    window: tuple[int, int] | None = None,
    hand_template: HandTemplate = "auto",
    load_table: bool = True,
    side: Literal["right", "left"] = "right",
    contact_hands: Literal["right", "left", "both"] | None = None,
) -> GrabEpisode:
    """Load one GRAB sequence as a :class:`GrabEpisode`."""
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    raw = load_grab_npz(base / rel)
    src_fps, n_src, labels = (
        float(raw.get("framerate", GRAB_SOURCE_FPS)),
        int(raw.get("n_frames", len(raw["rhand"]["params"]["transl"]))),
        np.asarray(raw["contact"]["object"]),
    )
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if crop == "contact":
        lab, ch = labels[start:stop], (side if contact_hands is None else contact_hands)
        frames = (
            right_hand_contact(lab)
            if ch == "right"
            else left_hand_contact(lab)
            if ch == "left"
            else (right_hand_contact(lab) | left_hand_contact(lab))
        ).any(axis=1)
        if (win := contact_window(frames, src_fps, contact_pad_s)) is not None:
            start, stop = start + win[0], start + win[1]
    elif crop != "none":
        raise ValueError(f"crop must be 'contact' or 'none', got {crop!r}")
    idx, subject, mirror = (
        resample_indices(n_src, src_fps, fps, start, stop),
        str(raw.get("sbj_id", Path(rel).parent.name)),
        side == "left",
    )
    rhand = raw["lhand" if mirror else "rhand"]
    adapter, template_name = _hand_adapter(mano, mano_dir, base, rhand.get("vtemp"), hand_template, subject, mirror)
    params, obj_rel = rhand["params"], str(raw["object"]["object_mesh"])
    meta: dict[str, Any] = {
        "dataset": "grab",
        "sequence": rel,
        "subject": subject,
        "gender": str(raw.get("gender", "")),
        "object": str(raw.get("obj_name", Path(obj_rel).stem)),
        "intent": str(raw.get("motion_intent", "")),
        "source_fps": src_fps,
        "fps": float(fps),
        "stride": int(round(src_fps / fps)),
        "source_num_frames": n_src,
        "source_frames": idx.tolist(),
        "crop": crop,
        "contact_pad_s": float(contact_pad_s) if crop == "contact" else None,
        "window": None if window is None else [int(window[0]), int(window[1])],
        "hand": side,
        "mirrored": "x" if mirror else None,
        "hand_pose": "fullpose",
        "flat_hand_mean": True,
        "hand_template": template_name,
        "object_mesh": obj_rel,
    }
    tmpl_path, use_subject = _template_choice(base, rhand.get("vtemp"), hand_template)
    go, pose, transl = mirror_mano_motion(
        np.asarray(params["global_orient"])[idx],
        np.asarray(params["fullpose"])[idx],
        np.asarray(params["transl"])[idx],
        side,
        mano_dir,
        np.asarray(load_mesh(tmpl_path).vertices) if (mirror and use_subject) else None,
        template_name,
    )
    hand = adapter.sequence(
        go,
        pose,
        transl=transl,
        fps=float(fps),
        meta={"dataset": "grab", "sequence": rel, "hand_template": template_name},
    )
    obj = raw["object"]["params"]
    object_mesh, object_poses, contact = (
        load_mesh(_internal_path(base, obj_rel)),
        object_poses_from_params(np.asarray(obj["global_orient"])[idx], np.asarray(obj["transl"])[idx]),
        labels[idx],
    )
    if mirror:
        object_mesh, object_poses, contact = (
            mirror_mesh(object_mesh),
            mirror_poses(object_poses),
            swap_hand_labels(contact),
        )
    episode = GrabEpisode(
        hand=hand,
        object_mesh=object_mesh,
        object_poses=object_poses,
        meta=meta,
        object_contact=contact,
        mano_inputs={"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl},
    )
    if episode.object_contact.shape[1] != len(episode.object_mesh.vertices):
        raise ValueError(
            f"{rel}: {episode.object_contact.shape[1]} contact labels for {len(episode.object_mesh.vertices)} object "
            f"vertices ({obj_rel})"
        )
    table = raw.get("table")
    if (
        load_table
        and isinstance(table, dict)
        and "table_mesh" in table
        and (table_path := _internal_path(base, str(table["table_mesh"]))).is_file()
    ):
        tp = table["params"]
        episode.table_mesh = mirror_mesh(load_mesh(table_path)) if mirror else load_mesh(table_path)
        tposes = object_poses_from_params(np.asarray(tp["global_orient"])[idx], np.asarray(tp["transl"])[idx])
        episode.table_poses, meta["table_mesh"] = (mirror_poses(tposes) if mirror else tposes), str(table["table_mesh"])
    return episode


def sequence_stats(sequence: str, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Selection statistics of one sequence from GRAB's own contact labels (no MANO needed)."""
    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    raw = load_grab_npz(base / rel, ("sbj_id", "obj_name", "motion_intent", "framerate", "contact"))
    src_fps, frames = (
        float(raw.get("framerate", GRAB_SOURCE_FPS)),
        right_hand_contact(raw["contact"]["object"]).any(axis=1),
    )
    win = contact_window(frames, src_fps, 0.0)
    return {
        "sequence": rel,
        "subject": str(raw.get("sbj_id", Path(rel).parent.name)),
        "object": str(raw.get("obj_name", "")),
        "intent": str(raw.get("motion_intent", "")),
        "source_fps": src_fps,
        "num_frames": int(len(frames)),
        "rh_contact_frames": int(frames.sum()),
        "rh_contact_s": float(frames.sum() / src_fps),
        "rh_window_s": 0.0 if win is None else float((win[1] - win[0]) / src_fps),
    }


def _hash_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def select_clips(stats: Sequence[dict[str, Any]], num_clips: int = 100, min_contact_s: float = 1.0) -> list[str]:
    """Deterministic clip selection with object diversity."""
    by_object: dict[str, list[dict[str, Any]]] = {}
    for s in stats:
        if s["rh_contact_s"] >= min_contact_s:
            by_object.setdefault(s["object"], []).append(s)
    keyed = [
        (rank, _hash_key(s["sequence"]), s["sequence"])
        for group in by_object.values()
        for rank, s in enumerate(sorted(group, key=lambda x: _hash_key(x["sequence"])))
    ]
    return [seq for _, _, seq in sorted(keyed)[: max(0, int(num_clips))]]


def write_manifest(path: str | os.PathLike[str], sequences: Sequence[str], **info: Any) -> Path:
    """Write a clip manifest: relative sequence paths plus JSON-serializable ``info``."""
    seqs = [str(s) for s in sequences]
    if bad := [s for s in seqs if Path(s).is_absolute() or s.startswith("..")]:
        raise ValueError(f"manifest sequences must be relative to the GRAB root: {bad[:3]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"dataset": "grab", "root_env": GRAB_DIR_ENV, **info, "num_clips": len(seqs), "sequences": seqs}, indent=1
        ),
        encoding="utf-8",
    )
    return path


def read_manifest(path: str | os.PathLike[str]) -> list[str]:
    """Relative sequence paths of a manifest written by :func:`write_manifest`."""
    return [str(s) for s in json.loads(Path(path).read_text(encoding="utf-8"))["sequences"]]


@dataclass(frozen=True)
class SelectionRule:
    """Settings of :func:`select_clips`, stored in the manifest."""

    num_clips: int = 100
    min_contact_s: float = 1.0
    subjects: tuple[str, ...] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": "rh_contact_s >= min_contact_s; round-robin over objects, sha1(path) order",
            "num_clips": self.num_clips,
            "min_contact_s": self.min_contact_s,
            "subjects": None if self.subjects is None else list(self.subjects),
            **self.extra,
        }


def build_manifest(
    path: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    rule: SelectionRule | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Select clips under ``root`` with ``rule`` and write the manifest to ``path``."""
    rule, seqs, stats = rule or SelectionRule(), list_sequences(root, (rule or SelectionRule()).subjects), []
    for i, s in enumerate(seqs):
        stats.append(sequence_stats(s, root))
        if progress is not None:
            progress(i + 1, len(seqs))
    chosen = select_clips(stats, rule.num_clips, rule.min_contact_s)
    chosen_set = set(chosen)
    write_manifest(
        path,
        chosen,
        selection=rule.to_dict(),
        num_candidates=len(stats),
        num_eligible=int(sum(s["rh_contact_s"] >= rule.min_contact_s for s in stats)),
        subjects=sorted({s["subject"] for s in stats}),
        num_objects=len({s["object"] for s in stats if s["sequence"] in chosen_set}),
        stats={
            s["sequence"]: {k: v for k, v in s.items() if k != "sequence"} for s in stats if s["sequence"] in chosen_set
        },
    )
    return chosen


def read_grab_body(
    sequence: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    target_fps: float | None = DEFAULT_TARGET_FPS,
) -> Any:
    """SMPL-X parameters of a GRAB sequence's full body, with hands."""
    from emr.human.smplx import SMPLXParams

    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    data = load_grab_npz(base / rel, ["body", "gender", "sbj_id", "framerate", "obj_name", "motion_intent"])
    params, fps, stride = data["body"]["params"], float(data.get("framerate", GRAB_SOURCE_FPS)), 1
    if target_fps is not None and target_fps < fps:
        stride = int(round(fps / target_fps))
        if abs(fps / stride - target_fps) > 1e-6:
            raise ValueError(f"cannot subsample {fps} fps to {target_fps} fps by an integer stride")
    vtemp_rel = str(data["body"]["vtemp"]).replace("\\", "/")
    vtemp = np.asarray(load_mesh(_internal_path(base, vtemp_rel)).vertices, dtype=np.float64)
    poses = np.asarray(params["fullpose"], dtype=np.float64).reshape(len(params["transl"]), 55, 3)[::stride]
    meta = {
        "format": "grab",
        "dataset": "grab",
        "source": rel,
        "source_root": "grab",
        "vtemp": vtemp_rel,
        "subject": str(data.get("sbj_id", rel.split("/")[0])),
        "object": str(data.get("obj_name", "")),
        "intent": str(data.get("motion_intent", "")),
        "source_fps": fps,
        "stride": stride,
    }
    return SMPLXParams(
        poses=poses,
        trans=np.asarray(params["transl"], dtype=np.float64)[::stride],
        betas=np.zeros(0),
        gender=str(data.get("gender", "male")),
        fps=fps / stride,
        flat_hand_mean=True,
        v_template=vtemp,
        expression=np.asarray(params["expression"], dtype=np.float64)[::stride] if "expression" in params else None,
        floor_z=0.0,
        meta=meta,
    )


def load_grab_body(
    sequence: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    target_fps: float | None = DEFAULT_TARGET_FPS,
    model_dir: str | os.PathLike[str] | None = None,
) -> Any:
    """:class:`~emr.human.body.HumanMotion` of a GRAB sequence's body and hands (SMPL-X forward
    kinematics of :func:`read_grab_body`).
    """
    from emr.human.smplx import smplx_motion

    return smplx_motion(read_grab_body(sequence, root, target_fps), model_dir)


__all__ = [
    "DEFAULT_CONTACT_PAD_S",
    "DEFAULT_TARGET_FPS",
    "GRAB_DIR_ENV",
    "GRAB_SOURCE_FPS",
    "LEFT_HAND_PART_IDS",
    "MIRROR_X",
    "RIGHT_HAND_PART_IDS",
    "GrabEpisode",
    "SelectionRule",
    "build_manifest",
    "contact_window",
    "left_hand_contact",
    "mirror_mesh",
    "mirror_poses",
    "mirror_translation_offset",
    "swap_hand_labels",
    "list_sequences",
    "load_grab_body",
    "load_grab_npz",
    "load_grab_sequence",
    "load_mesh",
    "object_poses_from_params",
    "read_grab_body",
    "read_manifest",
    "relative_sequence_path",
    "resample_indices",
    "resolve_grab_root",
    "resolved_hand_template",
    "right_hand_contact",
    "select_clips",
    "sequence_stats",
    "write_manifest",
]
