"""The PARC humanoid (15 bodies) and its motions as :class:`~emr.human.body.HumanMotion`.

PARC (Physics-based Augmentation with Reinforcement learning for Character controllers) stores motions in its
``MSFileData`` pickles (:mod:`emr.datasets.parc_ms`) as a root position, a root rotation and
14 joint rotations, one per non-root body of its character ``data/assets/humanoid.xml``. The bodies, in the DFS
order of that MJCF (``joint_rot[..., j - 1]`` drives body ``j``), are :data:`PARC_JOINT_NAMES`; each body frame is
its joint (``*_thigh`` = hip, ``*_shin`` = knee, ``*_foot`` = ankle, ``*_upper_arm`` = shoulder, ``*_lower_arm`` =
elbow, ``*_hand`` = wrist). Every body has an identity rest rotation, so the zero pose is a T-pose with every frame
along the world axes: x forward, y left, z up. Forward kinematics (``KinCharModel.forward_kinematics`` in PARC, the
same in human-humanoid-tools' ``fk_parc_ms``)::

    pos[j] = pos[p] + R[p] @ offset[j]
    R[j]   = R[p] @ joint_rot[j - 1]

with ``offset`` the ``pos`` of each body in the MJCF (:data:`PARC_LOCAL_TRANSLATION`). Quaternions are
``(x, y, z, w)``.

The foot geometry is a box under the ankle (:data:`PARC_FOOT_BOX`): its bottom is 5 cm below the ankle joint, so a
planted foot leaves the ankle 5 cm above the terrain (:data:`PARC_SOLE_OFFSET`). :func:`parc_foot_sole_points` gives
the four bottom corners of that box per foot, :func:`parc_contact_points` the contact point of each body (the sole
centre, the hand sphere's centre, ...).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from emr.human.body import HumanMotion

PARC_JOINT_NAMES: tuple[str, ...] = (
    "pelvis",
    "torso",
    "head",
    "right_upper_arm",
    "right_lower_arm",
    "right_hand",
    "left_upper_arm",
    "left_lower_arm",
    "left_hand",
    "right_thigh",
    "right_shin",
    "right_foot",
    "left_thigh",
    "left_shin",
    "left_foot",
)
PARC_PARENTS: tuple[int, ...] = (-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 0, 12, 13)
PARC_LOCAL_TRANSLATION: np.ndarray = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.236151],
        [0.0, 0.0, 0.223894],
        [-0.02405, -0.18311, 0.24350],
        [0.0, -0.274788, 0.0],
        [0.0, -0.258947, 0.0],
        [-0.02405, 0.18311, 0.24350],
        [0.0, 0.274788, 0.0],
        [0.0, 0.258947, 0.0],
        [0.0, -0.084887, 0.0],
        [0.0, 0.0, -0.421546],
        [0.0, 0.0, -0.409870],
        [0.0, 0.084887, 0.0],
        [0.0, 0.0, -0.421546],
        [0.0, 0.0, -0.409870],
    ]
)
PARC_UP: np.ndarray = np.array([0.0, 0.0, 1.0])
PARC_FOOT_BOX: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (0.045, 0.0, -0.0225),
    (0.0885, 0.045, 0.0275),
)
PARC_SOLE_OFFSET: float = PARC_FOOT_BOX[0][2] - PARC_FOOT_BOX[1][2]
PARC_HAND_RADIUS: float = 0.04
PARC_CONTACT_OFFSETS: dict[str, tuple[float, float, float]] = {
    "pelvis": (0.0, 0.0, 0.07),
    "torso": (0.0, 0.0, 0.12),
    "head": (0.0, 0.0, 0.175),
    "right_upper_arm": (0.0, -0.13, 0.0),
    "right_lower_arm": (0.0, -0.11, 0.0),
    "right_hand": (0.0, 0.0, 0.0),
    "left_upper_arm": (0.0, 0.13, 0.0),
    "left_lower_arm": (0.0, 0.11, 0.0),
    "left_hand": (0.0, 0.0, 0.0),
    "right_thigh": (0.0, 0.0, -0.2),
    "right_shin": (0.0, 0.0, -0.19),
    "right_foot": (0.045, 0.0, PARC_SOLE_OFFSET),
    "left_thigh": (0.0, 0.0, -0.2),
    "left_shin": (0.0, 0.0, -0.19),
    "left_foot": (0.045, 0.0, PARC_SOLE_OFFSET),
}
PARC_CONTACT_RADII: dict[str, float] = {
    "pelvis": 0.09,
    "torso": 0.11,
    "head": 0.095,
    "right_upper_arm": 0.045,
    "right_lower_arm": 0.04,
    "right_hand": PARC_HAND_RADIUS,
    "left_upper_arm": 0.045,
    "left_lower_arm": 0.04,
    "left_hand": PARC_HAND_RADIUS,
    "right_thigh": 0.055,
    "right_shin": 0.05,
    "right_foot": 0.0,
    "left_thigh": 0.055,
    "left_shin": 0.05,
    "left_foot": 0.0,
}


def _rotations_xyzw(q: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.all(n > 1e-8):
        raise ValueError("PARC quaternions must be non-zero")
    return Rotation.from_quat((q / n).reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def parc_forward_kinematics(
    root_pos: np.ndarray, root_rot_xyzw: np.ndarray, joint_rot_xyzw: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Body positions ``[T, 15, 3]`` and world rotations ``[T, 15, 3, 3]`` of PARC motion data: ``root_pos [T, 3]``,
    ``root_rot [T, 4]`` and ``joint_rot [T, 14, 4]`` (xyzw; the local rotations of the 14 non-root bodies)."""
    jr = np.asarray(joint_rot_xyzw, dtype=np.float64)
    nb = len(PARC_JOINT_NAMES)
    if jr.shape[1:] != (nb - 1, 4):
        raise ValueError(f"joint_rot must be [T, {nb - 1}, 4], got {jr.shape}")
    rp = np.asarray(root_pos, dtype=np.float64)
    t = len(rp)
    if rp.shape != (t, 3) or np.shape(root_rot_xyzw) != (t, 4) or len(jr) != t:
        raise ValueError("root_pos [T, 3], root_rot [T, 4] and joint_rot [T, 14, 4] must have the same T")
    local = _rotations_xyzw(jr)
    rot = np.empty((t, nb, 3, 3))
    pos = np.empty((t, nb, 3))
    rot[:, 0], pos[:, 0] = _rotations_xyzw(root_rot_xyzw), rp
    for j in range(1, nb):
        p = PARC_PARENTS[j]
        rot[:, j] = rot[:, p] @ local[:, j - 1]
        pos[:, j] = pos[:, p] + rot[:, p] @ PARC_LOCAL_TRANSLATION[j]
    return pos, rot


def parc_rest_positions() -> np.ndarray:
    """``[15, 3]`` body positions of the zero pose (T-pose), pelvis at the origin."""
    pos = np.zeros((len(PARC_JOINT_NAMES), 3))
    for j in range(1, len(PARC_JOINT_NAMES)):
        pos[j] = pos[PARC_PARENTS[j]] + PARC_LOCAL_TRANSLATION[j]
    return pos


def parc_rest_ground() -> float:
    """Height of the soles in the zero pose, pelvis at the origin (m; the rest-pose ground of the subject)."""
    return float(parc_rest_positions()[PARC_JOINT_NAMES.index("left_foot"), 2] + PARC_SOLE_OFFSET)


def parc_motion(
    root_pos: np.ndarray,
    root_rot_xyzw: np.ndarray,
    joint_rot_xyzw: np.ndarray,
    fps: float,
    meta: dict[str, Any] | None = None,
    floor_z: float = 0.0,
) -> HumanMotion:
    """:class:`HumanMotion` (``human_model="parc"``, the 15 bodies, z up, metres) of PARC motion data."""
    pos, rot = parc_forward_kinematics(root_pos, root_rot_xyzw, joint_rot_xyzw)
    return HumanMotion(
        "parc",
        float(fps),
        PARC_JOINT_NAMES,
        np.asarray(PARC_PARENTS, dtype=np.int64),
        pos,
        rot,
        parc_rest_positions(),
        rest_up=PARC_UP,
        rest_ground=parc_rest_ground(),
        floor_z=float(floor_z),
        meta=dict(meta or {}),
    )


class ParcLimb(NamedTuple):
    """A limb of the PARC humanoid. ``rest_hinge`` is the axis its middle joint flexes about: the knees bend the shin
    backward, the elbows the forearm forward."""

    bodies: tuple[str, str, str]
    rest_bone: tuple[float, float, float]
    rest_hinge: tuple[float, float, float]


PARC_LIMBS: dict[str, ParcLimb] = {
    "left_leg": ParcLimb(("left_thigh", "left_shin", "left_foot"), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "right_leg": ParcLimb(("right_thigh", "right_shin", "right_foot"), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "left_arm": ParcLimb(("left_upper_arm", "left_lower_arm", "left_hand"), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "right_arm": ParcLimb(("right_upper_arm", "right_lower_arm", "right_hand"), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
}


def parc_limb_twist(motion: HumanMotion, limb: str, min_bend_deg: float = 30.0) -> tuple[float, int]:
    """Twist of a limb's frames about its bone (deg) and the number of frames it was measured on.

    Where the knee / elbow is bent by more than ``min_bend_deg`` the plane of the two bones fixes the hinge axis; the
    twist is the angle about the upper bone from the hinge axis the upper segment's rotation implies (its rest hinge
    axis, :data:`PARC_LIMBS`, carried by the rotation) to that plane normal, the circular median over those frames.
    A skeleton whose joint rotations follow the PARC rest frames gives about 0; a motion converted with a different
    rest frame per bone gives that difference (the hhtools parkour mocap: -90 or +90 deg on the legs depending on the
    clip, and other values on the arms; :mod:`emr.tasks.parkour.frames` rebuilds the limb
    frames from the bones instead)."""
    (a, b, w), _, hinge = PARC_LIMBS[limb]
    ia, ib, iw = motion.indices((a, b, w))
    p, r = motion.positions, motion.rotations
    u, v = p[:, ib] - p[:, ia], p[:, iw] - p[:, ib]
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    plane = np.cross(u, v)
    bent = np.linalg.norm(plane, axis=-1) > np.sin(np.radians(min_bend_deg))
    if not bent.any():
        return float("nan"), 0
    nrm = plane[bent] / np.linalg.norm(plane[bent], axis=-1, keepdims=True)
    own = np.einsum("tij,j->ti", r[bent, ia], np.asarray(hinge))
    ang = np.arctan2(np.einsum("ti,ti->t", np.cross(own, nrm), u[bent]), np.einsum("ti,ti->t", own, nrm))
    centre = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())
    dev = (ang - centre + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(centre + np.median(dev))), int(bent.sum())


def parc_foot_sole_points(motion: HumanMotion, side: str) -> np.ndarray:
    """``[T, 4, 3]`` world positions of the four bottom corners of the PARC foot box of ``side`` (``"left"`` /
    ``"right"``): toe-outer, toe-inner, heel-outer, heel-inner."""
    (cx, cy, cz), (hx, hy, hz) = PARC_FOOT_BOX
    corners = np.array([[cx + sx * hx, cy + sy * hy, cz - hz] for sx in (1.0, -1.0) for sy in (1.0, -1.0)])
    j = motion.index(f"{side}_foot")
    return motion.positions[:, j, None] + np.einsum("tab,kb->tka", motion.rotations[:, j], corners)


def parc_contact_points(motion: HumanMotion, bodies: tuple[str, ...] | None = None) -> np.ndarray:
    """``[T, B, 3]`` world contact points (:data:`PARC_CONTACT_OFFSETS`) of ``bodies`` (default all 15, in
    :data:`PARC_JOINT_NAMES` order)."""
    names = PARC_JOINT_NAMES if bodies is None else bodies
    idx = motion.indices(names)
    off = np.array([PARC_CONTACT_OFFSETS[n] for n in names])
    return motion.positions[:, idx] + np.einsum("tbij,bj->tbi", motion.rotations[:, idx], off)


__all__ = [
    "PARC_CONTACT_OFFSETS",
    "PARC_CONTACT_RADII",
    "PARC_FOOT_BOX",
    "PARC_HAND_RADIUS",
    "PARC_JOINT_NAMES",
    "PARC_LIMBS",
    "PARC_LOCAL_TRANSLATION",
    "PARC_PARENTS",
    "PARC_SOLE_OFFSET",
    "PARC_UP",
    "ParcLimb",
    "parc_contact_points",
    "parc_foot_sole_points",
    "parc_forward_kinematics",
    "parc_limb_twist",
    "parc_motion",
    "parc_rest_ground",
    "parc_rest_positions",
]
