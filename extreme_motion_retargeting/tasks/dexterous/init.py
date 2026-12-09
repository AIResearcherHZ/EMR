"""Geometric initializer of App. C (Eqs. 5-9): ``q^init = (t^init, omega^init, theta^init)``."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch

from extreme_motion_retargeting.geometry.rotations import matrix_to_axis_angle
from extreme_motion_retargeting.human.hand import (
    HumanHandSequence,
    bone_directions_from_keypoints,
    palm_frames_from_keypoints,
)
from extreme_motion_retargeting.human.regions import FINGER_KEYPOINTS, FINGERS, WRIST, distal_region, region_index
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS
from extreme_motion_retargeting.tasks.dexterous.thumb_map import (
    DEFAULT_BONE_WEIGHTS,
    DEFAULT_NORMAL_WEIGHT,
    THUMB_BONES,
    ThumbAffineMap,
    default_thumb_map,
    solve_thumb_lstsq,
    thumb_features_from_arrays,
    thumb_joint_indices,
    thumb_joint_names,
)

if TYPE_CHECKING:
    from extreme_motion_retargeting.robots.hand_model import RobotHand

ThumbMode = Literal["affine", "lstsq"]
McpMode = Literal["decomposed", "literal"]
LONG_FINGERS: tuple[str, ...] = FINGERS[1:]
HINGE_BONES: tuple[tuple[int, int], ...] = ((0, 1), (1, 2), (2, 3))
FUSED_HINGE, _SMALL_ANGLE = len(HINGE_BONES), 1e-9


def wrist_rotation(hand: HumanHandSequence, W_R: np.ndarray) -> np.ndarray:
    """Eq. 7: ``R^init[T, 3, 3] = W^H (W^R)^T`` with ``W^H`` from the hand keypoints."""
    return palm_frames_from_keypoints(hand.keypoints) @ np.asarray(W_R, np.float64).T


def continuous_axis_angle(R: np.ndarray, omega_prev: np.ndarray | None = None) -> np.ndarray:
    """``omega[T, 3] = log R[T]``, each frame re-charted to the representative nearest the previous."""
    w, ref = (
        matrix_to_axis_angle(torch.as_tensor(np.asarray(R, np.float64))).numpy().copy(),
        (None if omega_prev is None else np.asarray(omega_prev, np.float64)),
    )
    for t in range(len(w)):
        if ref is not None:
            theta = np.linalg.norm(w[t])
            if theta > _SMALL_ANGLE:
                u = w[t] / theta
                w[t] = u * (theta + 2.0 * np.pi * np.round((u @ ref - theta) / (2.0 * np.pi)))
            else:
                r = float(np.linalg.norm(ref))
                k = np.round(r / (2.0 * np.pi))
                if k != 0:
                    w[t] = (2.0 * np.pi * k / r) * ref
        ref = w[t]
    return w


def flexion_angles(
    bones: np.ndarray, W_H: np.ndarray | None = None, side: str = "right", mcp_mode: McpMode = "literal"
) -> np.ndarray:
    """Eq. 5 hinge angles ``[T, 4, 3]`` (index..pinky x MCP, PIP, DIP), radians."""
    if mcp_mode not in ("decomposed", "literal"):
        raise ValueError(f"mcp_mode must be 'decomposed' or 'literal', got {mcp_mode!r}")
    bones, bases = np.asarray(bones, np.float64), [4 * FINGERS.index(fg) for fg in LONG_FINGERS]
    out = np.stack(
        [
            np.stack(
                [
                    np.arccos(np.clip(np.sum(bones[:, b + k] * bones[:, b + l], axis=-1), -1.0, 1.0))
                    for k, l in HINGE_BONES
                ],
                -1,
            )
            for b in bases
        ],
        1,
    )
    if mcp_mode == "decomposed":
        if W_H is None or side not in ("right", "left"):
            raise ValueError("mcp_mode='decomposed' needs W_H and side in ('right', 'left')")
        W = np.asarray(W_H, np.float64)
        f, p = W[:, :, 0], (1.0 if side == "right" else -1.0) * W[:, :, 2]

        def phi(e):
            return np.arctan2(np.sum(e * p, axis=-1), np.sum(e * f, axis=-1))

        for i, b in enumerate(bases):
            out[:, i, 0] = phi(bones[:, b + 1]) - phi(bones[:, b])
    return out


def abduction_angles(bones: np.ndarray, W_H: np.ndarray, mcp_mode: McpMode = "literal") -> np.ndarray:
    """Eq. 6 angles ``[T, 4]`` (index..pinky), positive toward the thumb, radians."""
    if mcp_mode not in ("decomposed", "literal"):
        raise ValueError(f"mcp_mode must be 'decomposed' or 'literal', got {mcp_mode!r}")
    bones, W = np.asarray(bones, np.float64), np.asarray(W_H, np.float64)
    if mcp_mode == "decomposed":

        def lat(e):
            return np.arcsin(np.clip(np.sum(e * W[:, :, 1], axis=-1), -1.0, 1.0))

        mid_l = lat(bones[:, 4 * FINGERS.index("middle") + 1])
        return np.stack(
            [
                np.zeros(len(bones)) if fg == "middle" else (mid_l - lat(bones[:, 4 * FINGERS.index(fg) + 1]))
                for fg in LONG_FINGERS
            ],
            1,
        )
    n = W[:, :, 2]

    def proj(v):
        return v - np.sum(v * n, axis=-1, keepdims=True) * n

    mid = proj(bones[:, 4 * FINGERS.index("middle") + 1])
    angles = []
    for fg in LONG_FINGERS:
        e = proj(bones[:, 4 * FINGERS.index(fg) + 1])
        angles.append(np.arctan2(np.sum(np.cross(e, mid) * n, axis=-1), np.sum(e * mid, axis=-1)))
    return np.stack(angles, 1)


def fused_chord_angles(keypoints: np.ndarray) -> np.ndarray:
    """``[T, 4]`` (index..pinky) angle between the proximal bone MCP -> PIP and the chord PIP -> TIP, radians: the hinge
    a fused finger's PIP copies (module docstring).
    """
    kp = np.asarray(keypoints, np.float64)
    angles = []
    for fg in LONG_FINGERS:
        mcp, pip, _, tip = FINGER_KEYPOINTS[fg]
        prox, chord = kp[:, pip] - kp[:, mcp], kp[:, tip] - kp[:, pip]
        cos = np.sum(prox * chord, -1) / np.maximum(
            np.linalg.norm(prox, axis=-1) * np.linalg.norm(chord, axis=-1), 1e-12
        )
        angles.append(np.arccos(np.clip(cos, -1.0, 1.0)))
    return np.stack(angles, 1)


def fused_rest_bends(robot: "RobotHand", mcp_mode: McpMode = "decomposed") -> np.ndarray:
    """``[4, 2]`` rest bends ``beta`` (MCP, PIP) of the fused fingers among index..pinky, radians: the robot's own hinge
    readings at ``theta = 0`` (its keypoints read as a human hand: the Eq. 5 MCP in ``mcp_mode`` and
    :func:`fused_chord_angles`) less ``flexion_sign`` x its joint angles there (``p_j(0)``, the follower's offset).
    """
    out, fused = (
        np.zeros((len(LONG_FINGERS), 2)),
        [i for i, f in enumerate(LONG_FINGERS) if robot.config.fingers[f].segments == FUSED_SEGMENTS],
    )
    if not fused:
        return out
    hand = robot_hand_sequence(robot, np.zeros((1, 6 + robot.n_joints)))
    flex, chord, sign = (
        flexion_angles(hand.bone_directions(), palm_frames_from_keypoints(hand.keypoints), hand.side, mcp_mode),
        fused_chord_angles(hand.keypoints),
        float(robot.config.flexion_sign),
    )
    for i in fused:
        at_rest = [robot.joint_coupling[j][1][0] for j in robot.config.fingers[LONG_FINGERS[i]].flexion_joints]
        out[i] = flex[0, i, 0] - sign * at_rest[0], chord[0, i] - sign * at_rest[1]
    return out


def _fit_column(phi: np.ndarray, hinges: list[tuple[int, int, tuple[float, ...]]], iters: int = 20) -> np.ndarray:
    poly, coef, target = (
        np.polynomial.polynomial,
        [np.asarray(c, np.float64) for _, _, c in hinges],
        [phi[:, i, h] for i, h, _ in hinges],
    )
    c1 = [c[1] if len(c) > 1 else 0.0 for c in coef]
    theta = sum(a * (t - c[0]) for a, t, c in zip(c1, target, coef, strict=True)) / sum(a * a for a in c1)
    if all(len(c) <= 2 for c in coef):
        return theta
    dcoef = [poly.polyder(c) for c in coef]
    for _ in range(iters):
        g = [poly.polyval(theta, d) for d in dcoef]
        theta = theta - sum(a * (poly.polyval(theta, c) - t) for a, c, t in zip(g, coef, target, strict=True)) / sum(
            a * a for a in g
        )
    return theta


def robot_keypoints(robot: "RobotHand", q: np.ndarray | torch.Tensor) -> np.ndarray:
    """Robot keypoints ``[B, 21, 3]`` in the MANO order of :mod:`extreme_motion_retargeting.human.regions`."""
    q_np = q.detach().cpu().double().numpy() if isinstance(q, torch.Tensor) else np.asarray(q, np.float64)
    poses, idx, cfg = robot.link_poses_np(q_np.reshape(-1, robot.dof)), robot.link_index, robot.config
    kp = np.zeros((len(poses), 21, 3))
    kp[:, WRIST] = poses[:, idx[cfg.palm_keypoint_links["hand_centre"]], :3, 3]
    for finger in FINGERS:
        spec = cfg.fingers[finger]
        links = [spec.segment_links[s] for s in spec.segments] + [spec.tip_frame]
        if spec.segments == FUSED_SEGMENTS:
            mcp, pip, dip, tip = FINGER_KEYPOINTS[finger]
            kp[:, mcp], kp[:, pip], kp[:, tip] = (poses[:, idx[l], :3, 3] for l in links)
            kp[:, dip] = 0.5 * (kp[:, pip] + kp[:, tip])
        else:
            for j, link in zip(FINGER_KEYPOINTS[finger], links, strict=False):
                kp[:, j] = poses[:, idx[link], :3, 3]
    return kp


def robot_hand_sequence(robot: "RobotHand", q: np.ndarray | torch.Tensor, fps: float = 30.0) -> HumanHandSequence:
    """A minimal :class:`HumanHandSequence` generated by the robot at configurations ``q[T, dof]``."""
    q_np = (q.detach().cpu().double().numpy() if isinstance(q, torch.Tensor) else np.asarray(q, np.float64)).reshape(
        -1, robot.dof
    )
    Tt = robot.link_poses_np(q_np)[:, robot._tip_link_np]
    apex, belly = (
        np.einsum("bfij,fj->bfi", Tt[..., :3, :3], robot._apex_np) + Tt[..., :3, 3],
        np.einsum("bfij,fj->bfi", Tt[..., :3, :3], robot._belly_np),
    )
    belly /= np.linalg.norm(belly, axis=-1, keepdims=True)
    return HumanHandSequence(
        keypoints=robot_keypoints(robot, q_np),
        vertices=apex,
        faces=np.zeros((0, 3), np.int64),
        vertex_normals=belly,
        vertex_region=np.asarray([region_index(distal_region(f)) for f in FINGERS]),
        fps=fps,
        tip_apex_vertex=np.arange(len(FINGERS)),
        side=robot.config.side,
        vertex_palmar=np.ones(len(FINGERS), bool),
        meta={"source": f"robot:{robot.name}"},
    )


class GeometricInitializer:
    """App. C geometric initializer: ``.initialize(hand) -> q^init[T, dof]``."""

    def __init__(
        self,
        robot: "RobotHand",
        thumb_map: ThumbAffineMap | None = None,
        *,
        flexion_gain: float = 1.0,
        mcp_mode: McpMode = "decomposed",
        thumb_mode: ThumbMode = "affine",
        thumb_weights: tuple[float, float, float] = DEFAULT_BONE_WEIGHTS,
        thumb_normal_weight: float = DEFAULT_NORMAL_WEIGHT,
    ) -> None:
        if thumb_mode not in ("affine", "lstsq") or mcp_mode not in ("decomposed", "literal"):
            raise ValueError(f"invalid thumb_mode={thumb_mode!r} or mcp_mode={mcp_mode!r}")
        self.robot, self.mcp_mode, self.flexion_gain, self.thumb_mode = robot, mcp_mode, float(flexion_gain), thumb_mode
        self.thumb_weights, self.thumb_normal_weight = (
            tuple(float(w) for w in thumb_weights),
            float(thumb_normal_weight),
        )
        self._thumb_map, self._warned_domain = thumb_map, False
        if thumb_map is not None and thumb_map.joint_names != thumb_joint_names(robot):
            raise ValueError(f"thumb map joints {thumb_map.joint_names} do not match {thumb_joint_names(robot)}")
        self.W_R = robot.rest_palm_frame().detach().cpu().double().numpy()
        self.lower, self.upper, self.flexion_sign, self.thumb_index = (
            robot._q_lo_np.copy(),
            robot._q_hi_np.copy(),
            float(robot.config.flexion_sign),
            thumb_joint_indices(robot),
        )
        groups: dict[int, list[tuple[int, int, tuple[float, ...]]]] = {}
        for i, f in enumerate(LONG_FINGERS):
            spec = robot.config.fingers[f]
            for h, joint in enumerate(spec.flexion_joints):
                col, law = robot.joint_coupling[joint]
                groups.setdefault(col, []).append(
                    (i, FUSED_HINGE if (spec.segments == FUSED_SEGMENTS and h == 1) else h, tuple(law))
                )
        self.flexion_groups = list(groups.items())
        self.fused = np.asarray([robot.config.fingers[f].segments == FUSED_SEGMENTS for f in LONG_FINGERS])
        self.has_fused, self.fused_bend = bool(self.fused.any()), fused_rest_bends(robot, mcp_mode)
        abd, abd_fingers = [], []
        for i, f in enumerate(LONG_FINGERS):
            if robot.abduction_joint_index[f]:
                if len(robot.abduction_joint_index[f]) != 1:
                    raise ValueError(f"{f}: Eq. 6 needs exactly one abduction joint")
                abd.append(robot.abduction_joint_index[f][0]), abd_fingers.append(i)
        self.abduction_index, self.abduction_fingers = np.asarray(abd, np.int64), np.asarray(abd_fingers, np.int64)
        self.abduction_sign = np.asarray([robot.abduction_sign[LONG_FINGERS[i]] for i in abd_fingers])
        assigned = set(self.thumb_index) | set(groups) | set(self.abduction_index)
        self.unassigned_joints = [robot.joint_names[j] for j in range(robot.n_joints) if j not in assigned]

    @property
    def thumb_map(self) -> ThumbAffineMap:
        """The Eq. 8 map (default map fitted and cached on first access)."""
        if self._thumb_map is None:
            self._thumb_map = default_thumb_map(self.robot)
        return self._thumb_map

    def _check_side(self, hand: HumanHandSequence) -> None:
        if hand.side != self.robot.config.side:
            raise ValueError(f"{hand.side} human hand cannot initialize a {self.robot.config.side} robot hand")

    def wrist_rotation(self, hand: HumanHandSequence) -> np.ndarray:
        """Eq. 7: ``R^init[T, 3, 3] = W^H (W^R)^T``."""
        self._check_side(hand)
        return wrist_rotation(hand, self.W_R)

    def _thumb(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.thumb_mode == "lstsq":
            return solve_thumb_lstsq(self.robot, x, self.thumb_weights, self.thumb_normal_weight), np.ones(len(x), bool)
        m = self.thumb_map
        inside = m.in_domain(x)
        if not inside.all() and not self._warned_domain:
            self._warned_domain = True
            warnings.warn(
                f"{int((~inside).sum())} of {len(x)} frames have Eq. 8 thumb features outside the thumb map's "
                "training range",
                RuntimeWarning,
                stacklevel=3,
            )
        return m(x), inside

    def angles_from_keypoints(
        self, keypoints: np.ndarray, thumb_normal: np.ndarray, side: str = "right"
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Joint angles from MANO keypoints ``[T, 21, 3]`` (flexion, abduction and the Eq. 8 thumb map), clipped to the
        joint limits, and the intermediate quantities.
        """
        L = np.asarray(keypoints, np.float64)
        W_H, bones, theta = (
            palm_frames_from_keypoints(L),
            bone_directions_from_keypoints(L),
            np.zeros((len(L), self.robot.n_joints)),
        )
        R = W_H @ self.W_R.T
        flex = flexion_angles(bones, W_H, side, self.mcp_mode)
        phi, fused = self.flexion_gain * self.flexion_sign * flex, (fused_chord_angles(L) if self.has_fused else None)
        if fused is not None:
            phi[:, :, 0] = np.where(
                self.fused[None],
                self.flexion_sign * (self.flexion_gain * flex[:, :, 0] - self.fused_bend[None, :, 0]),
                phi[:, :, 0],
            )
            phi = np.concatenate(
                [phi, (self.flexion_sign * (self.flexion_gain * fused - self.fused_bend[None, :, 1]))[:, :, None]],
                axis=2,
            )
        for col, hinges in self.flexion_groups:
            theta[:, col] = (
                phi[:, hinges[0][0], hinges[0][1]]
                if len(hinges) == 1 and hinges[0][2] == (0.0, 1.0)
                else _fit_column(phi, hinges)
            )
        abd = abduction_angles(bones, W_H, self.mcp_mode)
        theta[:, self.abduction_index] = self.abduction_sign[None] * abd[:, self.abduction_fingers]
        x = thumb_features_from_arrays(bones[:, list(THUMB_BONES)], thumb_normal, R)
        th_thumb, thumb_in_domain = self._thumb(x)
        theta[:, self.thumb_index] = th_thumb
        return np.clip(theta, self.lower, self.upper), {
            "R_init": R,
            "theta_init": theta,
            "flexion": flex,
            "flexion_fused": fused,
            "abduction": abd,
            "x_thumb": x,
            "theta_thumb": th_thumb,
            "thumb_in_domain": thumb_in_domain,
        }

    def components(self, hand: HumanHandSequence) -> dict[str, Any]:
        """All intermediate quantities, for diagnostics (numpy float64)."""
        self._check_side(hand)
        clipped, info = self.angles_from_keypoints(hand.keypoints, hand.pad_normals()[:, 0], hand.side)
        R, Tt = info["R_init"], self.robot.link_poses_from_theta_np(clipped)[:, self.robot._tip_link_np]
        apex = np.einsum("tfij,fj->tfi", Tt[..., :3, :3], self.robot._apex_np) + Tt[..., :3, 3]
        return {
            **info,
            "omega_init": continuous_axis_angle(R),
            "t_init": hand.fingertips().mean(1) - np.einsum("tij,tj->ti", R, apex.mean(1)),
            "theta": clipped,
            "apex_wrist": apex,
        }

    def initialize(self, hand: HumanHandSequence) -> np.ndarray:
        """``q^init[T, dof]`` (float64) in the layout ``[t, omega, theta]`` (App. C)."""
        c = self.components(hand)
        return np.concatenate([c["t_init"], c["omega_init"], c["theta"]], axis=-1)

    __call__ = initialize


__all__ = [
    "GeometricInitializer",
    "HINGE_BONES",
    "LONG_FINGERS",
    "abduction_angles",
    "continuous_axis_angle",
    "flexion_angles",
    "fused_chord_angles",
    "fused_rest_bends",
    "robot_hand_sequence",
    "robot_keypoints",
    "wrist_rotation",
]
