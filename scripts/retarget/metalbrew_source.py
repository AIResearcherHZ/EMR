"""Read Any4HDMI source observations for fixed-base retargeting (no target IK)."""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np

from emr.tasks.teleop.anchor1 import validate_right_handed_rotations

_SIDES = ("left", "right")
_ARMS = tuple(f"{s}_{j}_joint" for s in _SIDES for j in
              ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"))
_WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
# OakInk's tabletop: -Y points forward, +X left, +Z up. Never infer yaw from crossing hands.
_OAK_TO_ROBOT = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float32)


@dataclass(frozen=True)
class Clip:
    path: Path
    relative: Path  # dataset-prefixed output key, excluding the motions/ container
    kind: Literal["g1", "oakink"]
    fps: float
    columns: tuple[int, ...] = ()  # arms then waist, mapped by this manifest's joint names
    width: int = 0


@dataclass(frozen=True)
class Targets:
    """Native-rate observations; side axis always (left, right), positions in metres.

    G1 positions and hand frames are torso-local; waist columns are yaw, roll, pitch
    in radians. OakInk wrist poses share a fixed tabletop frame (+X forward, +Y left,
    +Z up), not a guessed torso origin. Hand +X points to fingers and +Z to thumb.
    """
    fps: float
    wrists: np.ndarray       # (T,2,3)
    rotations: np.ndarray    # (T,2,3,3), hand-local to observation frame, basis in columns
    elbows: np.ndarray | None = None
    shoulders: np.ndarray | None = None
    waist: np.ndarray | None = None


def discover(source: Path) -> Iterator[Clip]:
    """Discover G1 manifests (including nested Weave objects) and OakInk's segment index."""
    source = Path(source).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    for directory, children, files in os.walk(source):
        children[:] = sorted(d for d in children if not d.startswith("."))
        root = Path(directory)
        prefix = root.relative_to(source) if root != source else Path(root.name)
        if "manifest.json" in files:
            m = json.loads((root / "manifest.json").read_text())
            if "motions_subdir" in m and "qpos_names" in m:
                names = m["qpos_names"]
                cols = tuple(names.index(name) for name in _ARMS + _WAIST)
                motions = root / m["motions_subdir"]
                fps = 1.0 / m["timestep"]
                for subdir, dirs, files in os.walk(motions):
                    dirs.sort()
                    for name in sorted(files):
                        if name.endswith(".npz"):
                            p = Path(subdir) / name
                            yield Clip(p, prefix / p.relative_to(motions), "g1", fps, cols, len(names))
                children.clear()
        elif "index.json" in files:
            index = json.loads((root / "index.json").read_text())
            if index.get("schema") == "dex-track-motion-folders-v2":
                for entry in index["motions"]:
                    stage = (root / entry["path"]).parent
                    yield Clip(stage / "mano.npz", prefix / (stage.name + ".npz"), "oakink", index["fps"])
                children.clear()


@cache
def _g1_model(assets: Path):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(assets / "g1" / "g1_29dof.xml"))
    qadr = np.array([model.joint(n).qposadr.item() for n in _ARMS])
    ids = np.array([[model.body(f"{side}_{link}_link").id for side in _SIDES]
                    for link in ("shoulder_pitch", "elbow", "wrist_yaw")])
    return model, qadr, ids, model.body("torso_link").id


def _g1(clip: Clip, assets: Path, frames: slice) -> Targets:
    import mujoco

    with np.load(clip.path, allow_pickle=False) as src:
        q = src["qpos"][frames]
    if q.ndim != 2 or q.shape[1] != clip.width:
        raise ValueError(f"{clip.path}: expected qpos[T,{clip.width}], got {q.shape}")
    named = q[:, clip.columns].T  # contiguous rows of time series, no root, hands, object or legs
    model, qadr, (shoulder_ids, elbow_ids, wrist_ids), torso = _g1_model(assets)
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    origin = data.xpos[torso].copy()
    basis = data.xmat[torso].reshape(3, 3).copy()
    T = len(q)
    shoulders = np.broadcast_to((data.xpos[shoulder_ids] - origin) @ basis, (T, 2, 3))
    elbows = np.empty((T, 2, 3))
    wrists = np.empty_like(elbows)
    rotations = np.empty((T, 2, 3, 3))
    for t, angles in enumerate(named[:len(_ARMS)].T):
        data.qpos[qadr] = angles  # every non-arm joint stays at model reference throughout
        mujoco.mj_kinematics(model, data)
        elbows[t] = data.xpos[elbow_ids]
        wrists[t] = data.xpos[wrist_ids]
        rotations[t] = data.xmat[wrist_ids].reshape(2, 3, 3)
    return Targets(clip.fps, (wrists - origin) @ basis, basis.T @ rotations,
                   (elbows - origin) @ basis, shoulders, named[len(_ARMS):].T)


def _unit(v: np.ndarray, path: Path) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(norm > 1e-7):
        raise ValueError(f"{path}: degenerate or nonfinite MANO palm landmarks")
    return v / norm


def _oakink(clip: Clip, frames: slice) -> Targets:
    meta = json.loads(clip.path.with_name("metadata.json").read_text())
    wrists, rotations = [], []
    with np.load(clip.path, allow_pickle=False) as src:
        for side in _SIDES:
            key = f"mano_{side}_"
            wrist = src[key + "wrist_pos"][frames]
            joints = src[key + "joints"][frames]
            names = meta[key + "joint_names"]
            # MCP anchors are on the palm; unlike fingertips they do not move when gripping.
            index, pinky = (joints[:, names.index(f"{f}_proximal")] for f in ("index", "pinky"))
            x = _unit((index + pinky) * 0.5 - wrist, clip.path)
            y = _unit(np.cross(index - pinky, x), clip.path)
            z = np.cross(x, y)
            wrists.append(wrist @ _OAK_TO_ROBOT.T)
            rotations.append(_OAK_TO_ROBOT @ np.stack((x, y, z), axis=-1))
    return Targets(clip.fps, np.stack(wrists, axis=1), np.stack(rotations, axis=1))


def load_targets(clip: Clip, assets: Path, frames: slice = slice(None)) -> Targets:
    """Convert one source clip. Optional frame slice selects a contiguous native-rate window."""
    if frames.step not in (None, 1):
        raise ValueError("load_targets requires contiguous native-rate frames")
    targets = _oakink(clip, frames) if clip.kind == "oakink" else _g1(clip, Path(assets), frames)
    validate_right_handed_rotations(targets.rotations, label=str(clip.path))
    return targets
