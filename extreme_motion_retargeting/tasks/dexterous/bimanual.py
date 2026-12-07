"""Two hands: the left hand is retargeted as a mirrored right hand and mapped back.

:func:`extreme_motion_retargeting.datasets.grab.load_grab_sequence` with ``side="left"`` loads
the left hand mirrored across the world YZ plane (``MIRROR_X``), so the right-hand pipeline
(initializer, anchors, solver, metrics) runs on it unchanged; distances, and so every App. G
metric, are the same in the mirrored scene. The robot side mirrors as well: a left robot hand
that is the right one reflected in its base frame (SHARPA Wave: across the base y axis, same
joint angles and limits, checked against the vendor's left URDF in the tests) puts each link at

    T_left_link = W T_right_link M,    W = MIRROR_X (world),  M = ROBOT_LOCAL_MIRROR (link frame)

so the left robot's base pose is ``R_L = W R M``, ``t_L = W t`` with the same joints.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X

# The left hand's URDF is the right one reflected by this matrix in every link frame.
# RP Hand: across the base y axis like SHARPA, same joint angles; the vendor's left DH116S differs
# from the reflected right by its own CAD (link origins up to 1.5 mm, fingertip frames up to 2.8 mm
# in the tests). Linker Hand O6: across the base y axis, exactly the vendor's left O6 with the same
# joint angles. Linker Hand L20: across the base y axis; the vendor's left L20 is its own CAD (fingers
# within 0.6 mm, the thumb chain up to 8 mm off at the tip in the tests).
ROBOT_LOCAL_MIRROR: dict[str, np.ndarray] = {"sharpa_wave": np.diag([1.0, -1.0, 1.0]),
                                             "unitree_dex5": np.diag([1.0, 1.0, -1.0]),
                                             "wuji_hand2": np.diag([1.0, -1.0, 1.0]),
                                             "rp_hand": np.diag([1.0, -1.0, 1.0]),
                                             "linker_hand_l20": np.diag([1.0, -1.0, 1.0]),
                                             "linker_hand_o6": np.diag([1.0, -1.0, 1.0])}
# Joints whose angle changes sign on the left hand (right URDF joint names; others keep theirs).
# Dex5-1: the left URDF is the right one reflected across the base z axis, with the thumb's CMC
# roll and every abduction roll reversed (checked against the vendor's left URDF in the tests).
# Linker Hand L20: every MCP roll (abduction about the palm normal) reversed, the thumb unchanged.
LEFT_NEGATED_JOINTS: dict[str, tuple[str, ...]] = {
    "unitree_dex5": ("Roll_12R", "Roll_21R", "Roll_31R", "Roll_41R", "Roll_51R"),
    "linker_hand_l20": ("index_mcp_roll", "middle_mcp_roll", "ring_mcp_roll", "pinky_mcp_roll")}


def left_from_mirrored(q: np.ndarray, robot: str = "sharpa_wave", joint_names: list[str] | None = None) -> np.ndarray:
    """``[T, 6 + n]`` (base translation, base rotation vector, joints) of the LEFT robot hand in
    the world, from the right robot's solution ``q`` in the mirrored scene. ``joint_names`` (the
    right robot's, in ``q`` order) is needed for robots with :data:`LEFT_NEGATED_JOINTS`."""
    q = np.asarray(q, np.float64)
    M = ROBOT_LOCAL_MIRROR[robot]
    R = MIRROR_X @ Rotation.from_rotvec(q[:, 3:6]).as_matrix() @ M
    theta = q[:, 6:].copy()
    negated = LEFT_NEGATED_JOINTS.get(robot, ())
    if negated:
        if joint_names is None:
            raise ValueError(f"{robot}: left_from_mirrored needs joint_names")
        for n in negated:
            theta[:, list(joint_names).index(n)] *= -1.0
    return np.concatenate([q[:, :3] @ MIRROR_X, Rotation.from_matrix(R).as_rotvec(), theta], axis=1)


def _segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Distances between segments ``p0p1`` and ``q0q1`` (broadcast over leading axes)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    b, c, f = (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
    den = np.maximum(a * e - b * b, 1e-18)
    s = np.clip((b * f - c * e) / den, 0.0, 1.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-18), 0.0, 1.0)
    s = np.clip((b * t - c) / np.maximum(a, 1e-18), 0.0, 1.0)
    return np.linalg.norm(p0 + d1 * s[..., None] - q0 - d2 * t[..., None], axis=-1)


def _segment_points(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest points of segments ``p0p1`` and ``q0q1`` (broadcast over leading axes; as :func:`_segment_distance`)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
    b, c, f = (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
    den = np.maximum(a * e - b * b, 1e-18)
    s = np.clip((b * f - c * e) / den, 0.0, 1.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-18), 0.0, 1.0)
    s = np.clip((b * t - c) / np.maximum(a, 1e-18), 0.0, 1.0)
    return p0 + d1 * s[..., None], q0 + d2 * t[..., None]


def _hand_capsules(robot: Any, q: np.ndarray, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    import torch

    with torch.no_grad():
        P = robot.link_poses(torch.as_tensor(np.asarray(q), dtype=robot.dtype)).double().numpy()
    T = P[:, robot.capsule_link_index.cpu().numpy()]
    a = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p0.double().cpu().numpy()) + T[..., :3, 3]
    b = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p1.double().cpu().numpy()) + T[..., :3, 3]
    return (a @ MIRROR_X, b @ MIRROR_X) if mirror else (a, b)


def separate_hands(robot: Any, q_right: np.ndarray, q_left_mirrored: np.ndarray, margin_mm: float = 0.5, *,
                   iters: int = 8, ramp: int = 4) -> tuple[np.ndarray, np.ndarray, dict]:
    """Both hands of a two-hand clip moved apart where their collision capsules overlap: on every frame
    closer than ``margin_mm``, each hand's base moves by half the shortfall along the normal of the closest
    capsule pair (the joints are kept), and the move fades out over ``ramp`` frames on either side (raised
    cosine, the largest neighbouring move wins), so the trajectory stays smooth. Repeated until no frame
    overlaps (at most ``iters`` times). ``q_left_mirrored``: the left hand's solution in its mirrored scene, as
    :func:`hand_gap_mm` takes it. Returns both trajectories and a report (frames moved, largest base move in
    mm, gaps before / after)."""
    qr = np.array(q_right, dtype=np.float64, copy=True)
    ql = np.array(q_left_mirrored, dtype=np.float64, copy=True)
    T = len(qr)
    rad = robot.capsule_radius.double().cpu().numpy()
    m = 1e-3 * float(margin_mm)
    k = np.arange(-int(ramp), int(ramp) + 1)
    taper = 0.5 * (1.0 + np.cos(np.pi * k / (int(ramp) + 1)))
    total = np.zeros((T, 3))
    gap0 = None
    done = 0
    for _ in range(int(iters)):
        ra, rb = _hand_capsules(robot, qr, False)
        la, lb = _hand_capsules(robot, ql, True)
        pa, pb = _segment_points(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None])  # [T, C, C, 3]
        dist = np.linalg.norm(pa - pb, axis=-1)
        gap = (dist - rad[:, None] - rad[None, :]).reshape(T, -1)
        j = gap.argmin(1)
        g = gap[np.arange(T), j]
        if gap0 is None:
            gap0 = g.copy()
        if float(g.min()) >= 0.0:
            break
        done += 1
        need = np.maximum(m - g, 0.0)
        va = pa.reshape(T, -1, 3)[np.arange(T), j] - pb.reshape(T, -1, 3)[np.arange(T), j]
        nrm = np.linalg.norm(va, axis=-1, keepdims=True)
        fallback = qr[:, :3] - ql[:, :3] @ MIRROR_X  # bases' offset where the axes cross
        va = np.where(nrm > 1e-9, va / np.maximum(nrm, 1e-12),
                      fallback / np.maximum(np.linalg.norm(fallback, axis=-1, keepdims=True), 1e-12))
        shift = 0.5 * need[:, None] * va  # right hand's move (world); the left hand moves by -shift
        # spread every move over its neighbours: the largest tapered move per frame
        pad_need = np.pad(need, int(ramp))
        cand = np.stack([taper[i] * pad_need[i: i + T] for i in range(len(k))])  # [K, T]
        best = cand.argmax(0)
        src = np.clip(np.arange(T) + k[best], 0, T - 1)
        move = taper[best][:, None] * shift[src] * (cand.max(0) > 0)[:, None]
        qr[:, :3] += move
        ql[:, :3] -= move @ MIRROR_X  # the left base in the mirrored scene (world = mirrored @ MIRROR_X)
        total += move
    ra, rb = _hand_capsules(robot, qr, False)
    la, lb = _hand_capsules(robot, ql, True)
    d = _segment_distance(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None]) - rad[:, None] - rad[None, :]
    gap1 = d.reshape(T, -1).min(1)
    moved = np.linalg.norm(total, axis=-1) > 0
    report = {"margin_mm": float(margin_mm), "iterations": done, "frames_moved": int(moved.sum()),
              "max_move_mm": float(1e3 * np.linalg.norm(total, axis=-1).max()) if T else 0.0,  # each hand's base
              "min_gap_before_mm": float(1e3 * gap0.min()) if gap0 is not None and T else None,
              "min_gap_after_mm": float(1e3 * gap1.min()) if T else None,
              "overlap_frames_before": int((gap0 < 0).sum()) if gap0 is not None else 0,
              "overlap_frames_after": int((gap1 < 0).sum())}
    return qr, ql, report


def hand_gap_mm(robot: Any, q_right: np.ndarray, q_left_mirrored: np.ndarray) -> np.ndarray:
    """Smallest gap (mm, negative = overlap) between the two robot hands per frame, over the
    robot's collision capsules: the right hand at ``q_right`` (world) and the left hand from its
    mirrored-scene solution ``q_left_mirrored`` (reflected back by ``MIRROR_X``)."""
    import torch

    def capsules(q, mirror):
        with torch.no_grad():
            P = robot.link_poses(torch.as_tensor(np.asarray(q), dtype=robot.dtype)).double().numpy()
        T = P[:, robot.capsule_link_index.cpu().numpy()]
        a = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p0.double().cpu().numpy()) + T[..., :3, 3]
        b = np.einsum("tcij,cj->tci", T[..., :3, :3], robot.capsule_p1.double().cpu().numpy()) + T[..., :3, 3]
        return (a @ MIRROR_X, b @ MIRROR_X) if mirror else (a, b)

    ra, rb = capsules(q_right, False)
    la, lb = capsules(q_left_mirrored, True)
    rad = robot.capsule_radius.double().cpu().numpy()
    d = _segment_distance(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None]) - rad[:, None] - rad[None, :]
    return d.reshape(len(d), -1).min(1) * 1000.0


__all__ = ["LEFT_NEGATED_JOINTS", "ROBOT_LOCAL_MIRROR", "hand_gap_mm", "left_from_mirrored", "separate_hands"]
