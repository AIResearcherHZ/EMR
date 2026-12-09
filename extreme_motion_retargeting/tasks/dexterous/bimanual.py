"""Two hands: the left hand is retargeted as a mirrored right hand and mapped back."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.grab import MIRROR_X

ROBOT_LOCAL_MIRROR: dict[str, np.ndarray] = {
    k: np.diag([1.0, 1.0, -1.0] if k == "unitree_dex5" else [1.0, -1.0, 1.0])
    for k in (
        "sharpa_wave",
        "unitree_dex5",
        "wuji_hand2",
        "rp_hand",
        "linker_hand_l20",
        "linker_hand_o6",
        "brainco_revo2",
    )
}
LEFT_NEGATED_JOINTS: dict[str, tuple[str, ...]] = {
    "unitree_dex5": ("Roll_12R", "Roll_21R", "Roll_31R", "Roll_41R", "Roll_51R"),
    "linker_hand_l20": ("index_mcp_roll", "middle_mcp_roll", "ring_mcp_roll", "pinky_mcp_roll"),
}


def left_from_mirrored(q: np.ndarray, robot: str = "sharpa_wave", joint_names: list[str] | None = None) -> np.ndarray:
    """``[T, 6 + n]`` (base translation, base rotation vector, joints) of the LEFT robot hand in the world, from the
    right robot's solution ``q`` in the mirrored scene. ``joint_names`` (the right robot's, in ``q`` order) is needed
    for robots with :data:`LEFT_NEGATED_JOINTS`.
    """
    q = np.asarray(q, np.float64)
    R, theta = MIRROR_X @ Rotation.from_rotvec(q[:, 3:6]).as_matrix() @ ROBOT_LOCAL_MIRROR[robot], q[:, 6:].copy()
    if negated := LEFT_NEGATED_JOINTS.get(robot, ()):
        if joint_names is None:
            raise ValueError(f"{robot}: left_from_mirrored needs joint_names")
        names = list(joint_names)
        for n in negated:
            theta[:, names.index(n)] *= -1.0
    return np.concatenate([q[:, :3] @ MIRROR_X, Rotation.from_matrix(R).as_rotvec(), theta], axis=1)


def _segment_points(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b, c, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
    s = np.clip((b * f - c * e) / np.maximum(a * e - b * b, 1e-18), 0.0, 1.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-18), 0.0, 1.0)
    return p0 + d1 * np.clip((b * t - c) / np.maximum(a, 1e-18), 0.0, 1.0)[..., None], q0 + d2 * t[..., None]


def _segment_distance(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    pa, pb = _segment_points(p0, p1, q0, q1)
    return np.linalg.norm(pa - pb, axis=-1)


def _hand_capsules(robot: Any, q: np.ndarray, mirror: bool) -> tuple[np.ndarray, np.ndarray]:
    a, b = robot.capsules_world_np(q)
    return (a @ MIRROR_X, b @ MIRROR_X) if mirror else (a, b)


def separate_hands(
    robot: Any,
    q_right: np.ndarray,
    q_left_mirrored: np.ndarray,
    margin_mm: float = 0.5,
    *,
    iters: int = 8,
    ramp: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Both hands of a two-hand clip moved apart where their collision capsules overlap: on every frame closer than
    ``margin_mm``, each hand's base moves by half the shortfall along the normal of the closest capsule pair (the
    joints are kept), and the move fades out over ``ramp`` frames on either side (raised cosine, the largest
    neighbouring move wins), so the trajectory stays smooth.
    """
    qr, ql = np.array(q_right, dtype=np.float64, copy=True), np.array(q_left_mirrored, dtype=np.float64, copy=True)
    T, rad, m, k = len(qr), robot._cap_rad_np, 1e-3 * float(margin_mm), np.arange(-int(ramp), int(ramp) + 1)
    taper, total, gap0, done = 0.5 * (1.0 + np.cos(np.pi * k / (int(ramp) + 1))), np.zeros((T, 3)), None, 0
    for _ in range(int(iters)):
        ra, rb, la, lb = *_hand_capsules(robot, qr, False), *_hand_capsules(robot, ql, True)
        pa, pb = _segment_points(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None])
        gap = (np.linalg.norm(pa - pb, axis=-1) - rad[:, None] - rad[None, :]).reshape(T, -1)
        j = gap.argmin(1)
        g = gap[np.arange(T), j]
        gap0 = g.copy() if gap0 is None else gap0
        if float(g.min()) >= 0.0:
            break
        done, need = done + 1, np.maximum(m - g, 0.0)
        va = pa.reshape(T, -1, 3)[np.arange(T), j] - pb.reshape(T, -1, 3)[np.arange(T), j]
        nrm, fallback = np.linalg.norm(va, axis=-1, keepdims=True), qr[:, :3] - ql[:, :3] @ MIRROR_X
        va = np.where(
            nrm > 1e-9,
            va / np.maximum(nrm, 1e-12),
            fallback / np.maximum(np.linalg.norm(fallback, axis=-1, keepdims=True), 1e-12),
        )
        shift, pad_need = 0.5 * need[:, None] * va, np.pad(need, int(ramp))
        cand = np.stack([taper[i] * pad_need[i : i + T] for i in range(len(k))])
        best = cand.argmax(0)
        move = taper[best][:, None] * shift[np.clip(np.arange(T) + k[best], 0, T - 1)] * (cand.max(0) > 0)[:, None]
        qr[:, :3] += move
        ql[:, :3] -= move @ MIRROR_X
        total += move
    ra, rb, la, lb = *_hand_capsules(robot, qr, False), *_hand_capsules(robot, ql, True)
    gap1 = (
        (_segment_distance(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None]) - rad[:, None] - rad[None, :])
        .reshape(T, -1)
        .min(1)
    )
    return (
        qr,
        ql,
        {
            "margin_mm": float(margin_mm),
            "iterations": done,
            "frames_moved": int((np.linalg.norm(total, axis=-1) > 0).sum()),
            "max_move_mm": float(1e3 * np.linalg.norm(total, axis=-1).max()) if T else 0.0,
            "min_gap_before_mm": float(1e3 * gap0.min()) if gap0 is not None and T else None,
            "min_gap_after_mm": float(1e3 * gap1.min()) if T else None,
            "overlap_frames_before": int((gap0 < 0).sum()) if gap0 is not None else 0,
            "overlap_frames_after": int((gap1 < 0).sum()),
        },
    )


def hand_gap_mm(robot: Any, q_right: np.ndarray, q_left_mirrored: np.ndarray) -> np.ndarray:
    """Smallest gap (mm, negative = overlap) between the two robot hands per frame, over the robot's collision capsules:
    the right hand at ``q_right`` (world) and the left hand from its mirrored-scene solution ``q_left_mirrored``
    (reflected back by ``MIRROR_X``).
    """
    ra, rb, la, lb = *_hand_capsules(robot, q_right, False), *_hand_capsules(robot, q_left_mirrored, True)
    rad = robot._cap_rad_np
    return (
        _segment_distance(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None]) - rad[:, None] - rad[None, :]
    ).reshape(len(ra), -1).min(1) * 1000.0


__all__ = ["LEFT_NEGATED_JOINTS", "ROBOT_LOCAL_MIRROR", "hand_gap_mm", "left_from_mirrored", "separate_hands"]
