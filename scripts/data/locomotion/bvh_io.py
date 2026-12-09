"""Standalone BVH loader for the locomotion dataset converters (LAFAN1, 100STYLE, BONES-SEED)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

Y_UP_TO_Z_UP, CM_TO_M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]), 0.01


@dataclass
class BvhMotion:
    names: list[str]
    parents: np.ndarray
    offsets: np.ndarray
    fps: float
    pos: np.ndarray
    rot: np.ndarray

    @property
    def num_frames(self) -> int:
        return self.pos.shape[0]

    def index(self, name: str) -> int:
        return self.names.index(name)

    def joint_pos(self, name: str) -> np.ndarray:
        return self.pos[:, self.index(name)]

    def joint_rot(self, name: str) -> np.ndarray:
        return self.rot[:, self.index(name)]


def parse_bvh(path: Path | str):
    """Parse a BVH file."""
    names, parents, offsets, channels, stack, in_end, depth, frame_time, i = [], [], [], [], [], False, 0, None, 0
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    while i < len(lines):
        tok = lines[i].split()
        i += 1
        if not tok:
            continue
        k = tok[0]
        if in_end:
            depth += (k == "{") - (k == "}")
            in_end = depth > 0
        elif k in ("ROOT", "JOINT"):
            parents.append(stack[-1] if stack else -1)
            names.append(tok[1])
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
        elif k == "End":
            in_end, depth = True, 0
        elif k == "{":
            stack.append(len(names) - 1)
        elif k == "}":
            stack.pop()
        elif k == "OFFSET":
            offsets[-1] = [float(x) for x in tok[1:4]]
        elif k == "CHANNELS":
            channels[-1] = tok[2 : 2 + int(tok[1])]
        elif k == "Frame" and len(tok) >= 3 and tok[1] == "Time:":
            frame_time = float(tok[2])
            break
    if frame_time is None:
        raise ValueError(f"{path}: no 'Frame Time:' line")
    motion = np.asarray([ln.split() for ln in lines[i:] if ln.strip()], dtype=np.float64)
    n_ch = sum(len(c) for c in channels)
    if motion.ndim != 2 or motion.shape[1] != n_ch or not np.isfinite(motion).all():
        raise ValueError(f"{path}: invalid motion shape {motion.shape} (expected {n_ch} channels)")
    return names, np.asarray(parents), np.asarray(offsets), channels, frame_time, motion


def load_bvh(
    path: Path | str,
    to_world: np.ndarray = Y_UP_TO_Z_UP,
    scale: float = CM_TO_M,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> BvhMotion:
    """Load a BVH file and return global joint poses in the Z-up meter world."""
    names, parents, offsets, channels, frame_time, motion = parse_bvh(path)
    motion = motion[start:stop:step]
    t, j, col = len(motion), len(names), 0
    local_pos, local_rot = np.broadcast_to(offsets, (t, j, 3)).copy(), np.broadcast_to(np.eye(3), (t, j, 3, 3)).copy()
    for k, chans in enumerate(channels):
        vals = motion[:, col : col + len(chans)]
        col += len(chans)
        rot_axes, rot_cols = [], []
        for c_idx, c in enumerate(chans):
            if c.endswith("position"):
                local_pos[:, k, "XYZ".index(c[0].upper())] = vals[:, c_idx]
            elif c.endswith("rotation"):
                rot_axes.append(c[0].upper())
                rot_cols.append(c_idx)
        if rot_axes:
            local_rot[:, k] = Rotation.from_euler("".join(rot_axes), vals[:, rot_cols], degrees=True).as_matrix()
    g_pos, g_rot = np.zeros((t, j, 3)), np.zeros((t, j, 3, 3))
    for k, p in enumerate(parents):
        g_rot[:, k] = local_rot[:, k] if p < 0 else g_rot[:, p] @ local_rot[:, k]
        g_pos[:, k] = local_pos[:, k] if p < 0 else g_pos[:, p] + np.einsum("tij,tj->ti", g_rot[:, p], local_pos[:, k])
    c = np.asarray(to_world, dtype=np.float64)
    return BvhMotion(
        list(names),
        parents,
        offsets,
        float(np.round(1.0 / (frame_time * step), 2)),
        scale * g_pos @ c.T,
        np.einsum("ij,tkjl->tkil", c, g_rot),
    )


def bvh_fk(text: str) -> tuple[list[str], np.ndarray]:
    """Joint world positions (T, J, 3) in BVH units from BVH text (position channels replace offsets; rotation channels
    applied in the listed order, intrinsic). Reads back the SOMA BVHs the converters write (``--check-bvh``).
    """
    lines, names, parents, offsets, channels, stack, i = text.splitlines(), [], [], [], [], [], 0
    while not lines[i].strip().startswith("MOTION"):
        tok = lines[i].split()
        if tok and tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
        elif tok and tok[0] == "OFFSET" and len(offsets) < len(names):
            offsets.append([float(v) for v in tok[1:4]])
        elif tok and tok[0] == "CHANNELS":
            channels.append(tok[2:])
        elif tok and tok[0] == "{":
            stack.append(len(names) - 1)
        elif tok and tok[0] == "}":
            stack.pop()
        i += 1
    data = np.array([[float(v) for v in ln.split()] for ln in lines[i + 3 : i + 3 + int(lines[i + 1].split()[-1])]])
    t, col, pos, rot = len(data), 0, np.zeros((len(data), len(names), 3)), np.zeros((len(data), len(names), 3, 3))
    for j, ch in enumerate(channels):
        vals = data[:, col : col + len(ch)]
        col += len(ch)
        local_t = (
            np.stack([vals[:, ch.index(f"{a}position")] for a in "XYZ"], axis=1)
            if any(c.endswith("position") for c in ch)
            else np.tile(np.asarray(offsets[j]), (t, 1))
        )
        r_ch = [c for c in ch if c.endswith("rotation")]
        local_r = (
            Rotation.from_euler(
                "".join(c[0] for c in r_ch).upper(),
                np.stack([vals[:, ch.index(c)] for c in r_ch], axis=1),
                degrees=True,
            ).as_matrix()
            if r_ch
            else np.tile(np.eye(3), (t, 1, 1))
        )
        p = parents[j]
        pos[:, j] = local_t if p < 0 else pos[:, p] + np.einsum("tab,tb->ta", rot[:, p], local_t)
        rot[:, j] = local_r if p < 0 else rot[:, p] @ local_r
    return names, pos
