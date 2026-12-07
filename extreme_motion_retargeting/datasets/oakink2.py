"""OakInk2 loader: MANO hands manipulating objects, cut into the dataset's primitives (Zhan et al., CVPR 2024).

OakInk2 is licensed and never bundled. Download it from https://oakink.net/v2 and point
``$EMR_OAKINK2_DIR`` (or the ``root`` argument) at the release's ``data`` directory, which holds
``anno_preview/<sequence>.pkl``, ``program/program_info/<sequence>.json`` and
``object_repair/align_ds/<object id>/model.obj`` (``object_raw/align_ds`` for the objects the repair
set lacks). Every path this module records is relative to that root.

Conventions (OakInk2's toolkit, checked on the data by ``tests/test_data_oakink2.py`` when it is
available):

* ``anno_preview/<sequence>.pkl`` holds, per mocap frame (120 fps), ``raw_mano[f]`` with
  ``{rh,lh}__pose_coeffs [1, 16, 4]`` (unit quaternions, w first: the root then 15 joints),
  ``{rh,lh}__tsl [1, 3]`` and ``{rh,lh}__betas [1, 10]``, and ``obj_transf[object][f]`` (4 x 4,
  object to world, m). The hands are manotorch MANO layers with ``flat_hand_mean=True`` and
  ``center_idx=0``: vertices are ``lbs(pose, betas) - J_0(betas) + tsl``. Here each hand is rebuilt
  on its subject's shaped template (the betas baked in) with the translation shifted by ``J_0``.
* ``program_info/<sequence>.json`` lists the primitives: keys ``"(lh_range, rh_range)"`` (source
  frame ranges or ``None``) with the primitive name, ``interaction_mode`` (``rh_main``,
  ``lh_main``, ``bh_main``) and the objects of each hand.
* The pickles are read with a restricted unpickler that only rebuilds torch / numpy arrays.

A clip is one primitive with one object (a manifest entry, see
``configs/datasets/oakink2_sub48.json``): its frame range +- ``pad_s`` seconds, resampled to
``fps``. A left hand is loaded mirrored across the world YZ plane, as GRAB's and ARCTIC's: the left
MANO hand rebuilt as a right one, with the object mirrored too. Both hands of a two-hand
primitive share the clip's window.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import (
    _AA_MIRROR,
    DEFAULT_CONTACT_PAD_S,
    MIRROR_X,
    GrabEpisode,
    mirror_mesh,
    mirror_poses,
    mirror_translation_offset,
)

OAKINK2_SOURCE_FPS: float = 120.0
_PREFIX = {"right": "rh__", "left": "lh__"}

_ALLOWED_GLOBALS = {
    ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"), ("torch", "DoubleStorage"), ("torch", "LongStorage"), ("torch", "IntStorage"),
    ("torch", "BoolStorage"), ("torch.storage", "_load_from_bytes"), ("collections", "OrderedDict"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
    ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
}
_ADAPTER_CACHE: dict[tuple[str, str, bytes], tuple[Any, np.ndarray, np.ndarray]] = {}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global {module}.{name} in an OakInk2 annotation")
        return super().find_class(module, name)


def resolve_oakink2_root(root: str | os.PathLike[str] | None = None) -> Path:
    """OakInk2 root from ``root``, ``$EMR_OAKINK2_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/oakink2``.

    Raises:
        FileNotFoundError: if it has no ``anno_preview`` directory.
    """
    from extreme_motion_retargeting.paths import OAKINK2_ENV, default_oakink2_dir

    path = Path(root) if root is not None else default_oakink2_dir()
    if not (path / "anno_preview").is_dir():
        raise FileNotFoundError(
            f"OakInk2 directory not found: {path.name}. Pass root or set ${OAKINK2_ENV} (default <data root>/"
            "raw_datasets/dexterous/oakink2) to the release's data directory (anno_preview/, program/, "
            "object_repair/; https://oakink.net/v2).")
    return path


@lru_cache(maxsize=2)
def load_annotation(path: str) -> dict[str, Any]:
    """One ``anno_preview`` pickle (restricted unpickler; the last two are cached)."""
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


ANNO_CACHE_SUBDIR = "oakink2_anno"  # under CACHE_DIR: the fields a clip needs, per sequence (git ignores cache/)
_MANO_KEYS = tuple(p + k for p in ("rh__", "lh__") for k in ("pose_coeffs", "tsl", "betas"))


@lru_cache(maxsize=2)
def load_clip_annotation(path: str) -> dict[str, Any]:
    """``mocap_frame_id_list``, ``raw_mano`` and ``obj_transf`` of one ``anno_preview`` pickle (the
    fields :func:`load_oakink2_clip` reads; values as numpy arrays, equal to the pickle's).

    The first read of a sequence unpickles the whole file (about 6 s, mostly camera and SMPL-X data)
    and stores these fields under ``<CACHE_DIR>/oakink2_anno/<sequence>.npz``, keyed by the pickle's
    size and modification time; later reads load that (well under a second). ``$EMR_CACHE_DIR``
    moves it; a failed write only skips the cache."""
    from extreme_motion_retargeting.paths import CACHE_DIR

    src = Path(path)
    st = src.stat()
    stamp = f"{st.st_size}:{st.st_mtime_ns}"
    cache = CACHE_DIR / ANNO_CACHE_SUBDIR / (src.stem + ".npz")
    if cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as z:
                if str(z["stamp"]) == stamp:
                    return _unpack_annotation({k: z[k] for k in z.files})
        except (OSError, KeyError, ValueError):
            pass
    anno = load_annotation(path)
    packed = _pack_annotation(anno)
    if packed is None:  # an unexpected layout: the pickle's own fields, uncached
        return {k: anno[k] for k in ("mocap_frame_id_list", "raw_mano", "obj_transf")}
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, stamp=np.asarray(stamp), **packed)
        os.replace(tmp, cache)
    except OSError:
        pass
    return _unpack_annotation(packed)


def _pack_annotation(anno: dict[str, Any]) -> dict[str, np.ndarray] | None:
    raw = anno["raw_mano"]
    frames = sorted(raw)
    if any(set(raw[f]) != set(_MANO_KEYS) for f in frames):
        return None
    out = {"mocap": np.asarray(anno["mocap_frame_id_list"]), "mano_frames": np.asarray(frames, np.int64)}
    for k in _MANO_KEYS:
        out["mano/" + k] = np.stack([np.asarray(raw[f][k]) for f in frames])
    names = sorted(anno["obj_transf"])
    out["objects"] = np.asarray(names, dtype=str)
    for i, name in enumerate(names):
        tr = anno["obj_transf"][name]
        fr = sorted(tr)
        out[f"obj{i}/frames"] = np.asarray(fr, np.int64)
        out[f"obj{i}/transf"] = np.stack([np.asarray(tr[f]) for f in fr]) if fr else np.zeros((0, 4, 4))
    return out


def _unpack_annotation(z: dict[str, np.ndarray]) -> dict[str, Any]:
    frames = z["mano_frames"].tolist()
    cols = [(k, z["mano/" + k]) for k in _MANO_KEYS]
    raw = {f: {k: a[i] for k, a in cols} for i, f in enumerate(frames)}
    transf = {}
    for i, name in enumerate(z["objects"].tolist()):
        tr = z[f"obj{i}/transf"]
        transf[name] = {f: tr[j] for j, f in enumerate(z[f"obj{i}/frames"].tolist())}
    return {"mocap_frame_id_list": z["mocap"].tolist() if z["mocap"].ndim else z["mocap"], "raw_mano": raw,
            "obj_transf": transf}


def read_primitives(sequence: str, root: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """The primitives of ``sequence`` from ``program/program_info``: dicts with ``lh_range`` /
    ``rh_range`` (``[start, stop)`` source frames or None) and the program's fields."""
    import ast

    base = resolve_oakink2_root(root)
    info = json.loads((base / "program" / "program_info" / f"{sequence}.json").read_text(encoding="utf-8"))
    out = []
    for key, v in info.items():
        lh, rh = ast.literal_eval(key)
        out.append({"lh_range": None if lh is None else [int(lh[0]), int(lh[1])],
                    "rh_range": None if rh is None else [int(rh[0]), int(rh[1])], **v})
    return out


def object_mesh_path(obj: str, root: str | os.PathLike[str] | None = None) -> str:
    """Root-relative mesh of object ``obj``: the repaired mesh, else the raw one."""
    base = resolve_oakink2_root(root)
    for rel in (f"object_repair/align_ds/{obj}/model.obj", f"object_raw/align_ds/{obj}/model.obj"):
        if (base / rel).is_file():
            return rel
    raise FileNotFoundError(f"OakInk2 object {obj} has no model.obj in object_repair/ or object_raw/")


def load_object_mesh(obj: str, root: str | os.PathLike[str] | None = None) -> trimesh.Trimesh:
    """An OakInk2 object's mesh (float64 vertices, not processed)."""
    base = resolve_oakink2_root(root)
    mesh = trimesh.load(base / object_mesh_path(obj, base), process=False, force="mesh", skip_materials=True)
    return trimesh.Trimesh(np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces), process=False)


def _quat_wxyz_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    return Rotation.from_quat(np.concatenate([q[..., 1:], q[..., :1]], -1).reshape(-1, 4)).as_rotvec().reshape(
        *q.shape[:-1], 3)


def _hand_model(mano_dir: Any, side: str, betas: np.ndarray) -> tuple[Any, np.ndarray, np.ndarray]:
    """``(adapter, root_joint, template)``: a right-hand MANO adapter (``flat_hand_mean=True``) on
    the ``side`` model's shaped template (mirrored for the left hand), that model's rest root joint
    (manotorch's ``center_idx=0`` shift) and its shaped template."""
    import smplx
    import torch

    from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path

    path = resolve_mano_path(mano_dir)
    b = np.asarray(betas, np.float32).reshape(10)
    key = (str(path.resolve()), side, b.tobytes())
    if key not in _ADAPTER_CACHE:
        model = path if side == "right" else path.with_name("MANO_LEFT.pkl")
        layer = smplx.MANO(model_path=str(model), is_rhand=side == "right", use_pca=False, flat_hand_mean=True)
        with torch.no_grad():
            shaped = (layer.v_template + torch.einsum("vck,k->vc", layer.shapedirs, torch.as_tensor(b))).numpy()
            root = (layer.J_regressor[0] @ torch.as_tensor(shaped)).numpy()
        template = shaped.astype(np.float64)
        name = "oakink2_betas" + (" (mirrored)" if side == "left" else "")
        adapter = ManoAdapter(path, flat_hand_mean=True, v_template=template if side == "right" else template @ MIRROR_X,
                              template_name=name)
        _ADAPTER_CACHE[key] = (adapter, root.astype(np.float64), template)
    return _ADAPTER_CACHE[key]


def _raw_hand(anno: dict, side: str, fids: list[int], mano_dir: Any) -> dict[str, Any]:
    """MANO inputs of ``side`` on source frames ``fids`` as a right hand (mirrored for the left)."""
    pre = _PREFIX[side]
    raw = anno["raw_mano"]
    pose = np.stack([np.asarray(raw[f][pre + "pose_coeffs"])[0] for f in fids])  # [T, 16, 4] wxyz
    tsl = np.stack([np.asarray(raw[f][pre + "tsl"])[0] for f in fids]).astype(np.float64)
    betas_all = np.stack([np.asarray(raw[f][pre + "betas"])[0] for f in fids]).astype(np.float64)
    betas = betas_all[0]
    adapter, root_joint, template = _hand_model(mano_dir, side, betas)
    aa = _quat_wxyz_to_rotvec(pose)  # [T, 16, 3]
    go, hand_pose = aa[:, 0], aa[:, 1:].reshape(len(fids), 45)
    transl = tsl - root_joint  # manotorch center_idx=0 -> smplx transl
    if side == "left":
        go = go * _AA_MIRROR
        hand_pose = (hand_pose.reshape(len(fids), -1, 3) * _AA_MIRROR).reshape(hand_pose.shape)
        key = "oakink2:" + hashlib.sha1(np.asarray(betas, np.float32).tobytes()).hexdigest()[:16]
        transl = transl @ MIRROR_X + mirror_translation_offset(mano_dir, template, key)
    return {"adapter": adapter, "global_orient": go, "hand_pose": hand_pose, "transl": transl,
            "betas_spread": float(np.abs(betas_all - betas).max())}


def load_oakink2_clip(
    clip: dict[str, Any],
    root: str | os.PathLike[str] | None = None,
    *,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float = 30.0,
    pad_s: float = DEFAULT_CONTACT_PAD_S,
    side: Literal["right", "left"] = "right",
) -> GrabEpisode:
    """Load one OakInk2 primitive (a manifest entry) as a hand-object episode.

    Args:
        clip: ``{"id", "sequence", "start", "stop", "object", ...}``: the primitive's source frame
            range ``[start, stop)`` (both hands' ranges for a two-hand primitive) and its object.
        root: OakInk2 root (default ``$EMR_OAKINK2_DIR``).
        mano_dir: MANO models (``MANO_RIGHT.pkl`` and ``MANO_LEFT.pkl``; default ``$EMR_MANO_DIR``).
        fps: target frame rate (frame striding from 120 fps; must divide it).
        pad_s: seconds kept on either side of the primitive.
        side: the hand to load (``"left"``: mirrored into a right hand, ``meta["mirrored"] = "x"``).

    Raises:
        ValueError: if a frame of the window lacks hand or object annotation.
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    stride = OAKINK2_SOURCE_FPS / fps
    if abs(stride - round(stride)) > 1e-9:
        raise ValueError(f"fps {fps} does not divide OakInk2's {OAKINK2_SOURCE_FPS:g} fps")
    stride = int(round(stride))
    base = resolve_oakink2_root(root)
    seq, obj = clip["sequence"], clip["object"]
    anno = load_clip_annotation(str(base / "anno_preview" / f"{seq}.pkl"))
    mocap = anno["mocap_frame_id_list"]
    pad = int(round(pad_s * OAKINK2_SOURCE_FPS))
    lo, hi = max(int(mocap[0]), int(clip["start"]) - pad), min(int(mocap[-1]) + 1, int(clip["stop"]) + pad)
    fids = list(range(lo, hi, stride))
    transf = anno["obj_transf"].get(obj)
    missing = [f for f in fids if f not in anno["raw_mano"] or transf is None or f not in transf]
    if missing:
        raise ValueError(f"{clip['id']}: {len(missing)} of {len(fids)} frames lack hand or object annotation")
    raw = _raw_hand(anno, side, fids, mano_dir)
    hand = raw["adapter"].sequence(raw["global_orient"], raw["hand_pose"], transl=raw["transl"], fps=float(fps),
                                   meta={"dataset": "oakink2", "sequence": clip["id"], "hand_template": "oakink2_betas"})
    mesh = load_object_mesh(obj, base)
    poses = np.stack([np.asarray(transf[f], np.float64) for f in fids])
    mirror = side == "left"
    meta: dict[str, Any] = {
        "dataset": "oakink2",
        "sequence": clip["id"],
        "oakink2_sequence": seq,
        "subject": seq.split("++")[0],
        "object": obj,
        "object_name": clip.get("object_name"),
        "intent": clip.get("primitive"),
        "interaction_mode": clip.get("mode"),
        "source_fps": OAKINK2_SOURCE_FPS,
        "fps": float(fps),
        "stride": stride,
        "source_frames": fids,
        "primitive_range": [int(clip["start"]), int(clip["stop"])],
        "pad_s": float(pad_s),
        "hand": side,
        "mirrored": "x" if mirror else None,
        "flat_hand_mean": True,
        "hand_template": raw["adapter"].template_name,
        "betas_spread": raw["betas_spread"],
        "object_mesh": object_mesh_path(obj, base),
    }
    inputs = {k: raw[k] for k in ("adapter", "global_orient", "hand_pose", "transl")}
    return GrabEpisode(
        hand=hand,
        object_mesh=mirror_mesh(mesh) if mirror else mesh,
        object_poses=mirror_poses(poses) if mirror else poses,
        meta=meta,
        mano_inputs=inputs,
    )


def read_oakink2_manifest(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The clips of an OakInk2 manifest (``configs/datasets/oakink2_*.json``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("dataset") != "oakink2":
        raise ValueError(f"{Path(path).name} is not an OakInk2 manifest")
    return list(data["clips"])


__all__ = [
    "OAKINK2_SOURCE_FPS",
    "load_annotation",
    "load_clip_annotation",
    "load_object_mesh",
    "load_oakink2_clip",
    "object_mesh_path",
    "read_oakink2_manifest",
    "read_primitives",
    "resolve_oakink2_root",
]
