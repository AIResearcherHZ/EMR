"""OakInk2 loader: MANO hands manipulating objects, cut into the dataset's primitives (Zhan et al., CVPR 2024)."""

from __future__ import annotations

import ast
import contextlib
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
    DEFAULT_CONTACT_PAD_S,
    GrabEpisode,
    beta_mano_adapter,
    mirror_mano_motion,
    mirror_mesh,
    mirror_poses,
)

OAKINK2_SOURCE_FPS: float = 120.0
_PREFIX, ANNO_CACHE_SUBDIR = {"right": "rh__", "left": "lh__"}, "oakink2_anno"
_MANO_KEYS = tuple(p + k for p in ("rh__", "lh__") for k in ("pose_coeffs", "tsl", "betas"))
_ALLOWED_GLOBALS = {
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"),
    ("torch", "DoubleStorage"),
    ("torch", "LongStorage"),
    ("torch", "IntStorage"),
    ("torch", "BoolStorage"),
    ("torch.storage", "_load_from_bytes"),
    ("collections", "OrderedDict"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}
_OBJ_MESH_CACHE: dict[tuple[str, str], trimesh.Trimesh] = {}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global {module}.{name} in an OakInk2 annotation")
        return super().find_class(module, name)


def resolve_oakink2_root(root: str | os.PathLike[str] | None = None) -> Path:
    """OakInk2 root from ``root``, ``$EMR_OAKINK2_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/oakink2``."""
    from extreme_motion_retargeting.paths import OAKINK2_ENV, default_oakink2_dir

    path = Path(root) if root is not None else default_oakink2_dir()
    if not (path / "anno_preview").is_dir():
        raise FileNotFoundError(
            f"OakInk2 directory not found: {path.name}. Pass root or set ${OAKINK2_ENV} to OakInk2 data."
        )
    return path


@lru_cache(maxsize=2)
def load_annotation(path: str) -> dict[str, Any]:
    """One ``anno_preview`` pickle (restricted unpickler; the last two are cached)."""
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


@lru_cache(maxsize=2)
def load_clip_annotation(path: str) -> dict[str, Any]:
    """``mocap_frame_id_list``, ``raw_mano`` and ``obj_transf`` of one ``anno_preview`` pickle (the fields
    :func:`load_oakink2_clip` reads; values as numpy arrays, equal to the pickle's).
    """
    from extreme_motion_retargeting.paths import CACHE_DIR

    src = Path(path)
    st = src.stat()
    stamp, cache = f"{st.st_size}:{st.st_mtime_ns}", CACHE_DIR / ANNO_CACHE_SUBDIR / (src.stem + ".npz")
    if cache.is_file():
        with contextlib.suppress(OSError, KeyError, ValueError), np.load(cache, allow_pickle=False) as z:
            if str(z["stamp"]) == stamp:
                return _unpack_annotation({k: z[k] for k in z.files})
    anno = load_annotation(path)
    if (packed := _pack_annotation(anno)) is None:
        return {k: anno[k] for k in ("mocap_frame_id_list", "raw_mano", "obj_transf")}
    with contextlib.suppress(OSError):
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
        np.savez(tmp, stamp=np.asarray(stamp), **packed)
        os.replace(tmp, cache)
    return _unpack_annotation(packed)


def _pack_annotation(anno: dict[str, Any]) -> dict[str, np.ndarray] | None:
    raw = anno["raw_mano"]
    frames = sorted(raw)
    if any(set(raw[f]) != set(_MANO_KEYS) for f in frames):
        return None
    names = sorted(anno["obj_transf"])
    out = {
        "mocap": np.asarray(anno["mocap_frame_id_list"]),
        "mano_frames": np.asarray(frames, np.int64),
        "objects": np.asarray(names, dtype=str),
        **{f"mano/{k}": np.stack([np.asarray(raw[f][k]) for f in frames]) for k in _MANO_KEYS},
    }
    for i, name in enumerate(names):
        fr = sorted(tr := anno["obj_transf"][name])
        out[f"obj{i}/frames"], out[f"obj{i}/transf"] = (
            np.asarray(fr, np.int64),
            (np.stack([np.asarray(tr[f]) for f in fr]) if fr else np.zeros((0, 4, 4))),
        )
    return out


def _unpack_annotation(z: dict[str, np.ndarray]) -> dict[str, Any]:
    cols = [(k, z["mano/" + k]) for k in _MANO_KEYS]
    raw = {f: {k: a[i] for k, a in cols} for i, f in enumerate(z["mano_frames"].tolist())}
    transf = {
        name: {f: z[f"obj{i}/transf"][j] for j, f in enumerate(z[f"obj{i}/frames"].tolist())}
        for i, name in enumerate(z["objects"].tolist())
    }
    return {
        "mocap_frame_id_list": z["mocap"].tolist() if z["mocap"].ndim else z["mocap"],
        "raw_mano": raw,
        "obj_transf": transf,
    }


def read_primitives(sequence: str, root: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    """The primitives of ``sequence`` from ``program/program_info``: dicts with ``lh_range`` / ``rh_range`` (``[start,
    stop)`` source frames or None) and the program's fields.
    """
    info = json.loads(
        (resolve_oakink2_root(root) / "program" / "program_info" / f"{sequence}.json").read_text(encoding="utf-8")
    )
    return [
        {
            "lh_range": None if lh is None else [int(lh[0]), int(lh[1])],
            "rh_range": None if rh is None else [int(rh[0]), int(rh[1])],
            **v,
        }
        for key, v in info.items()
        for lh, rh in [ast.literal_eval(key)]
    ]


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
    key = (str(base), obj)
    if key not in _OBJ_MESH_CACHE:
        m = trimesh.load(base / object_mesh_path(obj, base), process=False, force="mesh", skip_materials=True)
        _OBJ_MESH_CACHE[key] = trimesh.Trimesh(np.asarray(m.vertices, np.float64), np.asarray(m.faces), process=False)
    return _OBJ_MESH_CACHE[key]


def _quat_wxyz_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, np.float64)
    return (
        Rotation.from_quat(np.concatenate([q[..., 1:], q[..., :1]], -1).reshape(-1, 4))
        .as_rotvec()
        .reshape(*q.shape[:-1], 3)
    )


def _raw_hand(anno: dict, side: str, fids: list[int], mano_dir: Any) -> dict[str, Any]:
    pre, raw = _PREFIX[side], anno["raw_mano"]
    pose = np.stack([np.asarray(raw[f][pre + "pose_coeffs"])[0] for f in fids])
    tsl = np.stack([np.asarray(raw[f][pre + "tsl"])[0] for f in fids]).astype(np.float64)
    betas_all = np.stack([np.asarray(raw[f][pre + "betas"])[0] for f in fids]).astype(np.float64)
    adapter, template, root_joint, _ = beta_mano_adapter(mano_dir, side, betas_all[0], label="oakink2_betas")
    aa = _quat_wxyz_to_rotvec(pose)
    go, hand_pose, transl = mirror_mano_motion(
        aa[:, 0],
        aa[:, 1:].reshape(len(fids), 45),
        tsl - root_joint,
        side,
        mano_dir,
        template,
        "oakink2:" + hashlib.sha1(np.asarray(betas_all[0], np.float32).tobytes()).hexdigest()[:16],
    )
    return {
        "adapter": adapter,
        "global_orient": go,
        "hand_pose": hand_pose,
        "transl": transl,
        "betas_spread": float(np.abs(betas_all - betas_all[0]).max()),
    }


def load_oakink2_clip(
    clip: dict[str, Any],
    root: str | os.PathLike[str] | None = None,
    *,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float = 30.0,
    pad_s: float = DEFAULT_CONTACT_PAD_S,
    side: Literal["right", "left"] = "right",
) -> GrabEpisode:
    """Load one OakInk2 primitive (a manifest entry) as a hand-object episode."""
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    stride = OAKINK2_SOURCE_FPS / fps
    if abs(stride - round(stride)) > 1e-9:
        raise ValueError(f"fps {fps} does not divide OakInk2's {OAKINK2_SOURCE_FPS:g} fps")
    stride, base, seq, obj = int(round(stride)), resolve_oakink2_root(root), clip["sequence"], clip["object"]
    anno = load_clip_annotation(str(base / "anno_preview" / f"{seq}.pkl"))
    mocap, pad = anno["mocap_frame_id_list"], int(round(pad_s * OAKINK2_SOURCE_FPS))
    fids = list(
        range(max(int(mocap[0]), int(clip["start"]) - pad), min(int(mocap[-1]) + 1, int(clip["stop"]) + pad), stride)
    )
    transf = anno["obj_transf"].get(obj)
    if missing := [f for f in fids if f not in anno["raw_mano"] or transf is None or f not in transf]:
        raise ValueError(f"{clip['id']}: {len(missing)} of {len(fids)} frames lack hand or object annotation")
    raw = _raw_hand(anno, side, fids, mano_dir)
    hand = raw["adapter"].sequence(
        raw["global_orient"],
        raw["hand_pose"],
        transl=raw["transl"],
        fps=float(fps),
        meta={"dataset": "oakink2", "sequence": clip["id"], "hand_template": "oakink2_betas"},
    )
    mesh, poses, mirror = (
        load_object_mesh(obj, base),
        np.stack([np.asarray(transf[f], np.float64) for f in fids]),
        side == "left",
    )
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
    return GrabEpisode(
        hand=hand,
        object_mesh=mirror_mesh(mesh) if mirror else mesh,
        object_poses=mirror_poses(poses) if mirror else poses,
        meta=meta,
        mano_inputs={k: raw[k] for k in ("adapter", "global_orient", "hand_pose", "transl")},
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
