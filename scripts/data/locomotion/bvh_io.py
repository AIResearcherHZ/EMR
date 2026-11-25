"""Standalone BVH loader for the locomotion dataset converters (LAFAN1, 100STYLE, BONES-SEED).

Parses a BVH file, runs forward kinematics, and returns global joint positions
and orientations in a Z-up, meter world frame (or any ``to_world`` / ``scale``).
Only numpy and scipy are used, so the converters do not depend on any
retargeting library. ``bvh_fk`` reads back the SOMA BVH text the converters write.

Conventions (identical to FRAX ``frax.ik.load_bvh`` with ``Y_UP_TO_Z_UP`` and
to GMR ``utils.lafan1.load_bvh_file``):

* Euler channels are intrinsic rotations applied in channel order, e.g.
  ``Zrotation Yrotation Xrotation`` -> ``R = Rz(a) @ Ry(b) @ Rx(c)``.
* Global joint rotation ``R_g = R_g(parent) @ R_local``; global position
  ``p = p(parent) + R_g(parent) @ offset`` (root: channel positions).
* BVH world (Y-up, centimeters) -> evaluation world (Z-up, meters):
  ``p_z = 0.01 * C @ p_y`` and ``R_z = C @ R_y`` with
  ``C = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]`` (x stays, BVH y becomes z,
  BVH z becomes -y).

The rotations ``R_z`` are joint *frame* orientations expressed in the Z-up
world; their local axes are LAFAN1's bone axes (e.g. the Hips frame has +x up
and +z to the subject's left in the rest pose), not robot axes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# BVH Y-up -> Z-up rotation (same matrix FRAX and GMR use for LAFAN1).
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
CM_TO_M = 0.01


@dataclass
class BvhMotion:
    names: list[str]
    parents: np.ndarray  # (J,) int, -1 for the root
    offsets: np.ndarray  # (J, 3) rest offsets, BVH units and axes
    fps: float
    pos: np.ndarray  # (T, J, 3) global joint positions, Z-up, meters
    rot: np.ndarray  # (T, J, 3, 3) global joint frame orientations, Z-up world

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
    """Parse a BVH file.

    Returns:
        names, parents, offsets (J, 3), channels (list of channel-name lists),
        frame_time (s), motion (T, C) raw channel values.
    """
    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    in_end_site = False
    end_site_depth = 0
    frame_time = None
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        tokens = lines[i].split()
        i += 1
        if not tokens:
            continue
        key = tokens[0]
        if in_end_site:
            if key == "{":
                end_site_depth += 1
            elif key == "}":
                end_site_depth -= 1
                if end_site_depth == 0:
                    in_end_site = False
            continue
        if key in ("ROOT", "JOINT"):
            parents.append(stack[-1] if stack else -1)
            names.append(tokens[1])
            offsets.append([0.0, 0.0, 0.0])
            channels.append([])
        elif key == "End":
            in_end_site = True
            end_site_depth = 0
        elif key == "{":
            stack.append(len(names) - 1)
        elif key == "}":
            stack.pop()
        elif key == "OFFSET":
            offsets[-1] = [float(x) for x in tokens[1:4]]
        elif key == "CHANNELS":
            n = int(tokens[1])
            channels[-1] = tokens[2 : 2 + n]
        elif key == "MOTION":
            continue
        elif key == "Frames:":
            continue
        elif key == "Frame" and len(tokens) >= 3 and tokens[1] == "Time:":
            frame_time = float(tokens[2])
            break
    if frame_time is None:
        raise ValueError(f"{path}: no 'Frame Time:' line")
    rows = [ln.split() for ln in lines[i:] if ln.strip()]
    motion = np.asarray(rows, dtype=np.float64)
    n_channels = sum(len(c) for c in channels)
    if motion.ndim != 2 or motion.shape[1] != n_channels:
        raise ValueError(f"{path}: expected {n_channels} channels, got {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError(f"{path}: non-finite motion values")
    return names, np.asarray(parents), np.asarray(offsets), channels, frame_time, motion


def load_bvh(
    path: Path | str,
    to_world: np.ndarray = Y_UP_TO_Z_UP,
    scale: float = CM_TO_M,
    start: int = 0,
    stop: int | None = None,
    step: int = 1,
) -> BvhMotion:
    """Load a BVH file and return global joint poses in the Z-up meter world.

    ``start``/``stop``/``step`` select frames after parsing (python slice); ``fps`` is divided by ``step``.
    """
    names, parents, offsets, channels, frame_time, motion = parse_bvh(path)
    motion = motion[start:stop:step]
    frame_time *= step
    t, j = motion.shape[0], len(names)
    local_pos = np.broadcast_to(offsets, (t, j, 3)).copy()
    local_rot = np.broadcast_to(np.eye(3), (t, j, 3, 3)).copy()
    col = 0
    for k, chans in enumerate(channels):
        values = motion[:, col : col + len(chans)]
        col += len(chans)
        rot_axes, rot_cols = [], []
        for c_idx, c in enumerate(chans):
            if c.endswith("position"):
                local_pos[:, k, "XYZ".index(c[0].upper())] = values[:, c_idx]
            elif c.endswith("rotation"):
                rot_axes.append(c[0].upper())
                rot_cols.append(c_idx)
        if rot_axes:
            # Upper-case axes = intrinsic rotations in channel order.
            local_rot[:, k] = Rotation.from_euler(
                "".join(rot_axes), values[:, rot_cols], degrees=True
            ).as_matrix()
    g_pos = np.zeros((t, j, 3))
    g_rot = np.zeros((t, j, 3, 3))
    for k, p in enumerate(parents):
        if p < 0:
            g_rot[:, k] = local_rot[:, k]
            g_pos[:, k] = local_pos[:, k]
        else:
            g_rot[:, k] = g_rot[:, p] @ local_rot[:, k]
            g_pos[:, k] = g_pos[:, p] + np.einsum("tij,tj->ti", g_rot[:, p], local_pos[:, k])
    c = np.asarray(to_world, dtype=np.float64)
    pos = scale * g_pos @ c.T
    rot = np.einsum("ij,tkjl->tkil", c, g_rot)
    return BvhMotion(
        names=list(names),
        parents=parents,
        offsets=offsets,
        # LAFAN1 stores 0.033333 s; round so 30 fps clips map frame-exactly.
        fps=float(np.round(1.0 / frame_time, 2)),
        pos=pos,
        rot=rot,
    )


def bvh_fk(text: str) -> tuple[list[str], np.ndarray]:
    """Joint world positions (T, J, 3) in BVH units from BVH text (position channels replace
    offsets; rotation channels applied in the listed order, intrinsic). Reads back the SOMA BVHs
    the converters write (``--check-bvh``)."""
    lines = text.splitlines()
    names, parents, offsets, channels = [], [], [], []
    stack, i = [], 0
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
    n_frames = int(lines[i + 1].split()[-1])
    data = np.array([[float(v) for v in ln.split()] for ln in lines[i + 3:i + 3 + n_frames]])
    t = len(data)
    pos = np.zeros((t, len(names), 3))
    rot = np.zeros((t, len(names), 3, 3))
    col = 0
    for j, ch in enumerate(channels):
        local_t = np.tile(np.asarray(offsets[j]), (t, 1))
        p_ch = [c for c in ch if c.endswith("position")]
        r_ch = [c for c in ch if c.endswith("rotation")]
        vals = data[:, col:col + len(ch)]
        col += len(ch)
        if p_ch:
            local_t = np.stack([vals[:, ch.index(f"{a}position")] for a in "XYZ"], axis=1)
        if r_ch:
            order = "".join(c[0] for c in r_ch)
            ang = np.stack([vals[:, ch.index(c)] for c in r_ch], axis=1)
            local_r = Rotation.from_euler(order.upper(), ang, degrees=True).as_matrix()
        else:
            local_r = np.tile(np.eye(3), (t, 1, 1))
        p = parents[j]
        if p < 0:
            pos[:, j], rot[:, j] = local_t, local_r
        else:
            pos[:, j] = pos[:, p] + np.einsum("tab,tb->ta", rot[:, p], local_t)
            rot[:, j] = rot[:, p] @ local_r
    return names, pos
