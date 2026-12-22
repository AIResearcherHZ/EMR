"""Clips of the MANO optimization: dataset sequences, own ``.npz`` + mesh files, and left hands' two conventions."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from emr.datasets.bodies import RigidBody
from emr.datasets.grab import (
    MIRROR_X,
    GrabEpisode,
    load_mesh,
    mirror_mano_motion,
    mirror_mesh,
    mirror_poses,
    mirror_translation_offset,
)
from emr.paths import CONFIG_DIR
from emr.tasks.mano_opt.result import ManoOptResult

DATASETS = ("grab", "arctic", "oakink2")
OAKINK2_MANIFEST = CONFIG_DIR / "datasets" / "oakink2_sub48.json"
SIDES = ("right", "left")


def list_clips(dataset: str, root: Any = None, manifest: Any = None) -> list[str]:
    """Every clip of a dataset: GRAB / ARCTIC sequences, or the ids of an OakInk2 manifest."""
    if dataset == "grab":
        from emr.datasets.grab import list_sequences

        return list_sequences(root)
    if dataset == "arctic":
        from emr.datasets import arctic

        return arctic.list_sequences(root)
    from emr.datasets.oakink2 import read_oakink2_manifest

    return [c["id"] for c in read_oakink2_manifest(manifest or OAKINK2_MANIFEST)]


def load_clip(
    dataset: str,
    clip: str,
    sides: Sequence[str] = ("right",),
    *,
    root: Any = None,
    mano_dir: Any = None,
    fps: float = 30.0,
    crop: str = "contact",
    manifest: Any = None,
) -> list[GrabEpisode]:
    """One episode per side, on the same frames. ``crop="contact"`` keeps the frames around the contact of any of the
    ``sides`` (OakInk2 clips are cut already).
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")
    if dataset == "oakink2":
        from emr.datasets.oakink2 import load_oakink2_clip, read_oakink2_manifest

        entry = {c["id"]: c for c in read_oakink2_manifest(manifest or OAKINK2_MANIFEST)}[clip]
        return [load_oakink2_clip(entry, root, mano_dir=mano_dir, fps=fps, side=s) for s in sides]
    if dataset == "arctic":
        from emr.datasets.arctic import load_arctic_sequence as load
    else:
        from emr.datasets.grab import load_grab_sequence as load
    contact_hands = "both" if len(sides) == 2 else None
    return [load(clip, root, mano_dir=mano_dir, fps=fps, crop=crop, side=s, contact_hands=contact_hands) for s in sides]


def _read_poses(path: Any, frames: int) -> np.ndarray:
    if path is None:
        return np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
    data = np.load(path, allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        with data:
            if len(data.files) != 1 and "poses" not in data.files:
                raise ValueError(f"{Path(path).name}: expected an array 'poses', got {data.files}")
            data = data["poses" if "poses" in data.files else data.files[0]]
    poses = np.asarray(data, np.float64)
    if poses.shape != (frames, 4, 4):
        raise ValueError(f"{Path(path).name}: object poses must be [{frames}, 4, 4], got {poses.shape}")
    return poses


def load_generic(
    mano_npz: str | os.PathLike[str],
    object_meshes: Sequence[str | os.PathLike[str]],
    object_poses: Sequence[str | os.PathLike[str]] | None = None,
    side: str = "right",
    mano_dir: Any = None,
) -> GrabEpisode:
    """An episode from files. ``mano_npz``: ``global_orient [T, 3]``, ``hand_pose [T, 45]``, ``transl [T, 3]`` and,
    optionally, ``betas [10]`` or a shaped ``template [778, 3]``, ``flat_hand_mean`` (default True) and ``fps`` (default
    30). ``object_meshes``: one mesh (m) per rigid body; ``object_poses``: one ``.npy`` / ``.npz`` of object-to-world
    matrices ``[T, 4, 4]`` per body (without it the object stays at the origin).
    """
    from emr.human.mano import ManoAdapter, load_mano_numpy, resolve_mano_path

    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if object_poses is not None and len(object_poses) != len(object_meshes):
        raise ValueError(f"{len(object_poses)} pose files for {len(object_meshes)} object meshes")
    name = Path(mano_npz).stem
    with np.load(mano_npz, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    if missing := [k for k in ("global_orient", "hand_pose", "transl") if k not in raw]:
        raise ValueError(f"{Path(mano_npz).name}: missing {missing}")
    T = len(raw["transl"])
    go, pose, transl = (
        np.asarray(raw[k], np.float64).reshape(T, n)
        for k, n in (("global_orient", 3), ("hand_pose", 45), ("transl", 3))
    )
    path = resolve_mano_path(mano_dir)
    layer = load_mano_numpy(
        path if side == "right" else path.with_name(path.name.replace("RIGHT", "LEFT")),
        flat_hand_mean=bool(raw.get("flat_hand_mean", True)),
        dtype=np.float64,
    )
    template = raw.get("template")
    if template is None:
        betas = np.zeros(layer.num_betas) if "betas" not in raw else np.asarray(raw["betas"], np.float64)
        betas = betas.reshape(-1, layer.num_betas)
        if np.ptp(betas, axis=0).any():
            raise ValueError(f"{Path(mano_npz).name}: betas change over time; pass one shape [{layer.num_betas}]")
        template = layer.v_template + np.einsum("vck,k->vc", layer.shapedirs, betas[0])
    mirror, template = side == "left", np.asarray(template, np.float64)
    go, pose, transl = mirror_mano_motion(
        go, pose + layer.hand_mean, transl, side, mano_dir, template, _template_key(template)
    )
    adapter = ManoAdapter(
        path, flat_hand_mean=True, v_template=template @ MIRROR_X if mirror else template, template_name=name
    )
    fps = float(raw.get("fps", 30.0))
    bodies = []
    for k, mesh_path in enumerate(object_meshes):
        mesh, poses = load_mesh(Path(mesh_path)), _read_poses(object_poses and object_poses[k], T)
        bodies.append(
            RigidBody(f"body{k}", mirror_mesh(mesh) if mirror else mesh, mirror_poses(poses) if mirror else poses)
        )
    return GrabEpisode(
        hand=adapter.sequence(go, pose, transl=transl, fps=fps, meta={"dataset": "generic", "sequence": name}),
        object_mesh=bodies[0].mesh if len(bodies) == 1 else trimesh.util.concatenate([b.mesh for b in bodies]),
        object_poses=bodies[0].poses,
        meta={
            "dataset": "generic",
            "sequence": name,
            "object": Path(object_meshes[0]).stem,
            "fps": fps,
            "source_frames": list(range(T)),
            "hand": side,
            "mirrored": "x" if mirror else None,
        },
        mano_inputs={"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl},
        object_bodies=tuple(bodies) if len(bodies) > 1 else None,
    )


def _template_key(template: np.ndarray) -> str:
    return "mano_opt:" + hashlib.sha1(np.asarray(template, np.float32).tobytes()).hexdigest()[:16]


def own_side(result: ManoOptResult, mano_dir: Any = None) -> ManoOptResult:
    """A ``mirrored`` left hand's result for the ``MANO_LEFT`` layer in the original world (others unchanged)."""
    if not result.mirrored:
        return result
    template = np.asarray(result.template @ MIRROR_X, np.float32)
    key = _template_key(template)
    go, pose, _ = mirror_mano_motion(
        result.global_orient, result.hand_pose, result.transl, "left", mano_dir, template, key
    )
    transl = (result.transl - mirror_translation_offset(mano_dir, template, key)) @ MIRROR_X
    return replace(result, global_orient=go, hand_pose=pose, transl=transl, template=template, mirrored=False)


def mirrored_form(result: ManoOptResult, mano_dir: Any = None) -> ManoOptResult:
    """The inverse of :func:`own_side`: a left hand's result as the mirrored right hand the episodes hold."""
    if result.side == "right" or result.mirrored:
        return result
    go, pose, transl = mirror_mano_motion(
        result.global_orient,
        result.hand_pose,
        result.transl,
        "left",
        mano_dir,
        result.template,
        _template_key(result.template),
    )
    template = np.asarray(result.template @ MIRROR_X, np.float32)
    return replace(result, global_orient=go, hand_pose=pose, transl=transl, template=template, mirrored=True)


__all__ = [
    "DATASETS",
    "OAKINK2_MANIFEST",
    "SIDES",
    "list_clips",
    "load_clip",
    "load_generic",
    "mirrored_form",
    "own_side",
]
