"""Arm segment rotations built from the bones and the elbow plane.

A human skeleton's joint rotations can split the arm twist between the shoulder and the elbow in any
way: a mocap solve or a rotation transfer often puts part of the upper-arm rotation or the forearm
pronation into the elbow joint. A robot arm cannot: its 3-DoF shoulder sets the upper-arm twist,
its elbow is a hinge, and pronation lives in the wrist. Tracking the human joint rotations of the
upper arm and forearm then asks the robot for a twist it can only reach by mis-pointing the forearm,
and the wrist bends to its limits to keep the hand orientation (internally rotated poses such as
hands on hips).

:func:`bone_arm_rotations` replaces those two rotations with frames the robot can follow. The upper
arm frame is fixed by the bone direction (shoulder -> elbow) and the elbow hinge axis, the normal of
the plane of the upper arm and forearm; the forearm frame by its direction and the same axis, so the
two differ by a pure hinge rotation. Directions follow the rotations, not the joint positions: the
forearm direction is the rest upper-arm bone carried by the elbow rotation, so a skeleton whose rest
arm is not straight (SMPL-X) still counts its rest pose as a straight arm, as the configs' rotation
offsets assume. Near a straight arm the plane is undefined and the axis blends into the one implied
by the human shoulder rotation (fully at a straight arm, not at all beyond ``blend_deg`` of bend). The
plane normal is taken on that axis' side (the elbow bends one way) and fades into it between 60 and
90 deg apart, where the side is ambiguous; the shoulder twist is thus corrected by up to 60 deg. Both frames are relative to the rest
frame (rest bone and hinge axis ``bone x forward``), so the rest pose keeps identity rotations. The
hand keeps the human wrist rotation; the pronation the human put into the elbow reaches the robot's
wrist through it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _unit(v: np.ndarray, axis: int = -1) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=axis, keepdims=True), 1e-12)


def _frame(a: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Rotation matrices ``[..., 3, 3]`` with columns ``a``, ``n``, ``a x n`` (``n`` orthogonalised)."""
    a = _unit(a)
    n = _unit(n - np.sum(n * a, axis=-1, keepdims=True) * a)
    return np.stack([a, n, np.cross(a, n)], axis=-1)


def bone_arm_rotations(rotations: np.ndarray, positions: np.ndarray, chain: Sequence[int],
                       forward: Sequence[float] = (0.0, 0.0, 1.0),
                       blend_deg: float = 20.0,
                       reference: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Upper-arm and forearm rotations ``[T, 3, 3]`` (world, same convention as ``rotations``).

    Args:
        rotations: ``[T, J, 3, 3]`` global joint rotations of the human.
        positions: ``[T, J, 3]`` joint positions.
        chain: joint indices of the shoulder, elbow and wrist (the wrist is used only with
            ``reference``).
        forward: the body's forward axis in the shoulder joint's rest frame (SMPL-X and SOMA: +z);
            the rest hinge axis is ``bone x forward``, an elbow that bends the forearm forward.
        blend_deg: elbow bend (deg) below which the hinge axis blends into the one of the human
            shoulder rotation (all of it at a straight arm).
        reference: the canonical arm direction the rotation offsets assume (``rest_calibration``;
            e.g. +x for the left arm). Given, the frames are relative to the canonical straight arm
            along it instead of the subject's rest upper-arm bone, and the forearm direction is the
            rest forearm bone (elbow -> wrist) carried by the elbow rotation: a rest pose whose arm
            hangs below level or is bent (SMPL-X) then maps onto the robot as the pose it is. For a
            rest arm straight along ``reference`` (SOMA) both choices agree.
    """
    s, e, w = chain
    rs, re = rotations[:, s], rotations[:, e]
    # rest upper-arm bone in the shoulder joint's frame (constant for a rigid skeleton; median against noise)
    d0 = _unit(np.median(np.einsum("tji,tj->ti", rs, positions[:, e] - positions[:, s]), axis=0))
    n0 = _unit(np.cross(d0, np.asarray(forward, dtype=float)))
    u = np.einsum("tij,j->ti", rs, d0)  # upper-arm direction
    if reference is None:
        rest = _frame(d0, n0)
        v = np.einsum("tij,j->ti", re, d0)  # forearm direction (rest upper-arm bone carried by the elbow rotation)
    else:
        ref = _unit(np.asarray(reference, dtype=float))
        rest = _frame(ref, np.cross(ref, np.asarray(forward, dtype=float)))
        d0f = _unit(np.median(np.einsum("tji,tj->ti", re, positions[:, w] - positions[:, e]), axis=0))
        v = np.einsum("tij,j->ti", re, d0f)  # forearm direction (rest forearm bone carried by the elbow rotation)
    own = np.einsum("tij,j->ti", rs, n0)  # the hinge axis the human shoulder rotation implies
    plane = np.cross(u, v)  # |plane| = sin(elbow bend)
    # the elbow bends one way only: use the plane normal on the side of the shoulder's own axis. Where the two are
    # close to perpendicular that side is ambiguous (a sign flip would turn the upper arm by 180 deg), so between
    # 60 and 90 deg apart the normal fades into the shoulder's own axis
    c = np.sum(_unit(plane) * own, axis=-1, keepdims=True)
    trust = np.clip(np.abs(c) / 0.5, 0.0, 1.0)
    plane = np.linalg.norm(plane, axis=-1, keepdims=True) * (trust * np.sign(c) * _unit(plane) + (1.0 - trust) * own)
    k = np.sin(np.radians(blend_deg))
    w = k * np.clip(1.0 - np.linalg.norm(plane, axis=-1, keepdims=True) / k, 0.0, 1.0) ** 2
    hinge = plane + w * own
    r_upper = _frame(u, hinge) @ rest.T
    r_fore = _frame(v, hinge) @ rest.T
    return r_upper, r_fore


__all__ = ["bone_arm_rotations"]
