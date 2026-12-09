"""ARCTIC loader: two MANO hands manipulating an articulated object (Fan et al., CVPR 2023)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import weakref
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.array_cache import array_key, cached_arrays
from extreme_motion_retargeting.datasets.bodies import RigidBody
from extreme_motion_retargeting.datasets.grab import (
    DEFAULT_CONTACT_PAD_S,
    MIRROR_X,
    GrabEpisode,
    beta_mano_adapter,
    contact_window,
    mirror_mano_motion,
    mirror_mesh,
    mirror_poses,
    resample_indices,
)

ARCTIC_SOURCE_FPS, TOP_LABEL, DEFAULT_CROP_THRESHOLD = 30.0, 0, 0.010
ARTICULATION_AXIS = np.array([0.0, 0.0, -1.0])
_SEQUENCE = re.compile(r"^(s\d+)/([a-z]+)_(use|grab)_(\d+(?:_retake\d*)?)$")
_OBJECT_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_BODY_TREE_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[cKDTree, np.ndarray, np.ndarray]] = (
    weakref.WeakKeyDictionary()
)


def resolve_arctic_root(root: str | os.PathLike[str] | None = None) -> Path:
    """ARCTIC root from ``root``, ``$EMR_ARCTIC_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/arctic``."""
    from extreme_motion_retargeting.paths import ARCTIC_ENV, default_arctic_dir

    path = Path(root) if root is not None else default_arctic_dir()
    if not (path / "raw_seqs").is_dir():
        raise FileNotFoundError(
            f"ARCTIC directory not found: {path.name}. Pass root or set ${ARCTIC_ENV} to arctic_data/data."
        )
    return path


def parse_sequence(sequence: str) -> dict[str, str]:
    """``"s01/box_use_01"`` -> subject, object, intent, take."""
    if (m := _SEQUENCE.match(str(sequence).removesuffix(".mano.npy"))) is None:
        raise ValueError(f"not an ARCTIC sequence name: {sequence!r} (expected e.g. 's01/box_use_01')")
    return dict(zip(("subject", "object", "intent", "take"), m.groups(), strict=True))


def list_sequences(
    root: str | os.PathLike[str] | None = None,
    subjects: Sequence[str] | None = None,
    intents: Sequence[str] = ("use", "grab"),
) -> list[str]:
    """Sequences ``"<subject>/<object>_<intent>_<take>"`` under the root, sorted."""
    base = resolve_arctic_root(root)
    return [
        seq
        for f in sorted((base / "raw_seqs").glob("s*/*.mano.npy"))
        for seq in [f"{f.parent.name}/{f.name.removesuffix('.mano.npy')}"]
        for info in [parse_sequence(seq)]
        if (subjects is None or info["subject"] in subjects) and info["intent"] in intents
    ]


def load_arctic_object(name: str, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The object's rest mesh (m, object frame) and its ``"bottom"`` / ``"top"`` body meshes."""
    base = resolve_arctic_root(root)
    key = (str(base), name)
    if key not in _OBJECT_CACHE:
        folder = base / "meta" / "object_vtemplates" / name
        raw = trimesh.load(folder / "mesh.obj", process=False, force="mesh")
        mesh = trimesh.Trimesh(np.asarray(raw.vertices, np.float64) / 1000.0, np.asarray(raw.faces), process=False)
        labels = np.asarray(json.loads((folder / "parts.json").read_text(encoding="utf-8")), np.int64)
        if len(labels) != len(mesh.vertices):
            raise ValueError(f"{name}: {len(labels)} part labels for {len(mesh.vertices)} vertices")
        face_top = (labels[np.asarray(mesh.faces)] == TOP_LABEL).sum(1) >= 2
        bodies = {
            body: trimesh.Trimesh(np.asarray(sub.vertices), np.asarray(sub.faces), process=False)
            for body, sel in (("bottom", ~face_top), ("top", face_top))
            for sub in [mesh.submesh([np.flatnonzero(sel)], append=True)]
        }
        _OBJECT_CACHE[key] = {
            "mesh": mesh,
            "bodies": bodies,
            "labels": labels,
            "mesh_path": f"meta/object_vtemplates/{name}/mesh.obj",
        }
    return _OBJECT_CACHE[key]


def object_body_poses(params: np.ndarray) -> dict[str, np.ndarray]:
    """``object.npy`` rows ``[T, 7]`` -> ``"bottom"`` / ``"top"`` body-to-world poses ``[T, 4, 4]``."""
    p = np.asarray(params, np.float64)
    base, hinge = np.tile(np.eye(4), (len(p), 1, 1)), np.tile(np.eye(4), (len(p), 1, 1))
    base[:, :3, :3], base[:, :3, 3] = Rotation.from_rotvec(p[:, 1:4]).as_matrix(), p[:, 4:7] / 1000.0
    hinge[:, :3, :3] = Rotation.from_rotvec(ARTICULATION_AXIS[None] * p[:, :1]).as_matrix()
    return {"bottom": base, "top": base @ hinge}


def _body_tree(mesh: trimesh.Trimesh) -> tuple[cKDTree, np.ndarray, np.ndarray]:
    if (hit := _BODY_TREE_CACHE.get(mesh)) is None:
        verts = np.asarray(mesh.vertices, np.float64)
        hit = _BODY_TREE_CACHE[mesh] = (cKDTree(verts), verts.min(axis=0), verts.max(axis=0))
    return hit


def proximity_frames(hand_vertices: np.ndarray, bodies: Sequence[RigidBody], threshold: float) -> np.ndarray:
    """``[T]`` bool: frames on which a hand vertex lies within ``threshold`` of an object vertex."""
    v, th, out = np.asarray(hand_vertices, np.float64), float(threshold), np.zeros(len(hand_vertices), bool)
    for b in bodies:
        if not len(rem := np.flatnonzero(~out)):
            break
        tree, lo, hi = _body_tree(b.mesh)
        P = np.asarray(b.poses, np.float64)[rem]
        x, R = v[rem] - P[:, None, :3, 3], P[:, :3, :3]
        loc = x[..., 0, None] * R[:, None, 0] + x[..., 1, None] * R[:, None, 1] + x[..., 2, None] * R[:, None, 2]
        ti, vi = np.nonzero(np.all((loc >= lo - th - 1e-9) & (loc <= hi + th + 1e-9), axis=-1))
        if len(ti):
            out[rem[np.unique(ti[tree.query(loc[ti, vi], distance_upper_bound=th)[0] <= th])]] = True
    return out


def _raw_hand(mano: dict, side: str, idx: np.ndarray, mano_dir: Any) -> dict[str, Any]:
    h = mano[side]
    adapter, template, _, hand_mean = beta_mano_adapter(
        mano_dir, side, h["shape"], label="arctic_betas", flat_hand_mean=False
    )
    go, pose, transl = mirror_mano_motion(
        np.asarray(h["rot"], np.float64)[idx],
        np.asarray(h["pose"], np.float64)[idx] + hand_mean,
        np.asarray(h["trans"], np.float64)[idx],
        side,
        mano_dir,
        template,
        "arctic:" + hashlib.sha1(np.asarray(h["shape"], np.float32).tobytes()).hexdigest()[:16],
    )
    return {"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl}


@lru_cache(maxsize=4)
def _load_raw_seq(mano_path: str, mtime_m: int, obj_path: str, mtime_o: int) -> tuple[dict, np.ndarray]:
    del mtime_m, mtime_o
    return np.load(mano_path, allow_pickle=True).item(), np.load(obj_path, allow_pickle=True)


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
    """Load one ARCTIC sequence as a hand-object episode with an articulated object."""
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    info, base = parse_sequence(sequence), resolve_arctic_root(root)
    rel = f"{info['subject']}/{info['object']}_{info['intent']}_{info['take']}"
    mp, op = base / "raw_seqs" / f"{rel}.mano.npy", base / "raw_seqs" / f"{rel}.object.npy"
    mano, params = _load_raw_seq(str(mp), mp.stat().st_mtime_ns, str(op), op.stat().st_mtime_ns)
    n_src = len(params)
    if any(len(mano[s]["rot"]) != n_src for s in ("right", "left")):
        raise ValueError(f"{rel}: hand and object frame counts differ")
    obj, poses = load_arctic_object(info["object"], base), object_body_poses(params)
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if crop == "contact":
        hands = {"right": ("right",), "left": ("left",), "both": ("right", "left")}[contact_hands or side]
        ckey = array_key(
            "arctic_crop_v1",
            rel,
            start,
            stop,
            hands,
            float(crop_threshold),
            np.asarray(params[start:stop], np.float32),
            *(np.asarray(mano[s]["trans"][start:stop], np.float32) for s in hands),
        )

        def _build_near() -> dict[str, np.ndarray]:
            src = np.arange(start, stop)
            bds, mask = [RigidBody(k, m, poses[k][src]) for k, m in obj["bodies"].items()], np.zeros(len(src), bool)
            for s in hands:
                rh = _raw_hand(mano, s, src, mano_dir)
                verts, _ = rh["adapter"].forward(rh["global_orient"], rh["hand_pose"], transl=rh["transl"])
                mask |= proximity_frames(verts @ MIRROR_X if s == "left" else verts, bds, crop_threshold)
            return {"near": mask}

        if (
            win := contact_window(
                np.asarray(cached_arrays("arctic_crop", ckey, _build_near)["near"], dtype=bool),
                ARCTIC_SOURCE_FPS,
                contact_pad_s,
            )
        ) is not None:
            start, stop = start + win[0], start + win[1]
    elif crop != "none":
        raise ValueError(f"crop must be 'contact' or 'none', got {crop!r}")
    idx, mirror = resample_indices(n_src, ARCTIC_SOURCE_FPS, fps, start, stop), side == "left"
    raw = _raw_hand(mano, side, idx, mano_dir)
    hand = raw["adapter"].sequence(
        raw["global_orient"],
        raw["hand_pose"],
        transl=raw["transl"],
        fps=float(fps),
        meta={"dataset": "arctic", "sequence": rel, "hand_template": "arctic_betas"},
    )
    bodies = [
        RigidBody(
            n,
            mirror_mesh(obj["bodies"][n]) if mirror else obj["bodies"][n],
            mirror_poses(poses[n][idx]) if mirror else poses[n][idx],
        )
        for n in ("bottom", "top")
    ]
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
    return GrabEpisode(
        hand=hand,
        object_mesh=mirror_mesh(obj["mesh"]) if mirror else obj["mesh"],
        object_poses=mirror_poses(poses["bottom"][idx]) if mirror else poses["bottom"][idx],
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
