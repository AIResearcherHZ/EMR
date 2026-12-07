"""Streaming frame, calibration, step-output, and latency types for teleoperation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from extreme_motion_retargeting.human.body import HumanMotion

TeleopMode = Literal["full", "five_point", "four_point"]
HandSide = Literal["right", "left"]
HandInputMode = Literal["keypoints", "mano"]

FIVE_POINT_JOINTS: dict[str, dict[str, str]] = {
    "smplx": {
        "root": "pelvis",
        "chest": "spine3",
        "left_hand": "left_wrist",
        "right_hand": "right_wrist",
        "left_ankle": "left_ankle",
        "left_toe": "left_foot",
        "right_ankle": "right_ankle",
        "right_toe": "right_foot",
    },
    "soma": {
        "root": "Hips",
        "chest": "Chest",
        "left_hand": "LeftHand",
        "right_hand": "RightHand",
        "left_ankle": "LeftFoot",
        "left_toe": "LeftToeBase",
        "right_ankle": "RightFoot",
        "right_toe": "RightToeBase",
    },
}

FOUR_POINT_JOINTS: dict[str, dict[str, str]] = {
    model: {k: v for k, v in mapping.items() if k != "chest"}
    for model, mapping in FIVE_POINT_JOINTS.items()
}


def normalize_quat_wxyz(quat: np.ndarray, *, canonical: bool = False) -> np.ndarray:
    """Unit wxyz quaternions (ValueError on a wrong shape, non-finite values or zero norm); ``canonical``: w >= 0."""
    q = np.asarray(quat, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"expected quaternion last dim 4, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("quaternion contains non-finite values")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("quaternion norm must be non-zero")
    q = q / norm
    if canonical:
        sign = np.where(q[..., :1] < 0.0, -1.0, 1.0)
        q = q * sign
    return np.ascontiguousarray(q, dtype=np.float64)


def _vec3(x: np.ndarray, name: str) -> np.ndarray:
    v = np.asarray(x, dtype=np.float64)
    if v.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {v.shape}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} contains non-finite values")
    return np.ascontiguousarray(v, dtype=np.float64)


@dataclass(frozen=True)
class Pose:
    """Rigid 3D pose in z-up world coordinates (meters, unit wxyz quaternion)."""

    pos: np.ndarray
    quat_wxyz: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos", _vec3(self.pos, "pos"))
        object.__setattr__(self, "quat_wxyz", normalize_quat_wxyz(self.quat_wxyz))

    @classmethod
    def identity(cls) -> Pose:
        return cls(np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    @classmethod
    def from_matrix(cls, tf_or_rot: np.ndarray, pos: np.ndarray | None = None) -> Pose:
        arr = np.asarray(tf_or_rot, dtype=np.float64)
        if arr.shape == (4, 4) and pos is None:
            rot, p = arr[:3, :3], arr[:3, 3]
        elif arr.shape == (3, 3) and pos is not None:
            rot, p = arr, pos
        else:
            raise ValueError(f"expected (4, 4) transform or (3, 3) rotation + pos, got {arr.shape}")
        q = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        return cls(p, q)

    @classmethod
    def from_rotvec(cls, pos: np.ndarray, rotvec: np.ndarray) -> Pose:
        q = Rotation.from_rotvec(_vec3(rotvec, "rotvec")).as_quat(scalar_first=True)
        return cls(pos, q)

    @classmethod
    def from_vec7(cls, vec7: np.ndarray) -> Pose:
        v = np.asarray(vec7, dtype=np.float64)
        if v.shape != (7,):
            raise ValueError(f"vec7 must have shape (7,), got {v.shape}")
        return cls(v[:3], v[3:7])

    def as_rotation_matrix(self) -> np.ndarray:
        return Rotation.from_quat(self.quat_wxyz, scalar_first=True).as_matrix()

    def as_matrix(self) -> np.ndarray:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = self.as_rotation_matrix()
        tf[:3, 3] = self.pos
        return tf

    def as_rotvec(self) -> np.ndarray:
        return Rotation.from_quat(self.quat_wxyz, scalar_first=True).as_rotvec()

    def as_vec7(self) -> np.ndarray:
        return np.concatenate([self.pos, self.quat_wxyz])


@dataclass(frozen=True)
class FullBodyFrame:
    """Single-frame full-body human joint poses keyed by joint name."""

    joints: dict[str, Pose]
    timestamp: float | None = None

    def __post_init__(self) -> None:
        if not self.joints:
            raise ValueError("FullBodyFrame requires at least one joint pose")
        if self.timestamp is not None and not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")
        object.__setattr__(self, "joints", dict(self.joints))

    @classmethod
    def from_arrays(
        cls,
        joint_names: Sequence[str],
        positions: np.ndarray,
        rotations: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> FullBodyFrame:
        pos = np.asarray(positions, dtype=np.float64)
        rot = np.asarray(rotations, dtype=np.float64)
        n = len(joint_names)
        if pos.shape != (n, 3):
            raise ValueError(f"positions must have shape ({n}, 3), got {pos.shape}")
        if rot.shape == (n, 3, 3):
            quats = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        elif rot.shape == (n, 4):
            quats = normalize_quat_wxyz(rot)
        else:
            raise ValueError(f"rotations must have shape ({n}, 4) or ({n}, 3, 3), got {rot.shape}")
        return cls({str(name): Pose(pos[i], quats[i]) for i, name in enumerate(joint_names)}, timestamp=timestamp)

    @classmethod
    def from_motion(cls, motion: HumanMotion, index: int) -> FullBodyFrame:
        t = int(index)
        if not 0 <= t < motion.num_frames:
            raise IndexError(f"frame index {t} out of range [0, {motion.num_frames})")
        ts = t / float(motion.fps)
        return cls.from_arrays(motion.joint_names, motion.positions[t], motion.rotations[t], timestamp=ts)

    def pose_array(self, pos_names: Sequence[str], rot_names: Sequence[str] | None = None) -> np.ndarray:
        rnames = pos_names if rot_names is None else rot_names
        out = np.empty((len(pos_names), 7), dtype=np.float64)
        for i, (pn, rn) in enumerate(zip(pos_names, rnames, strict=True)):
            out[i, :3] = self.joints[pn].pos
            out[i, 3:7] = self.joints[rn].quat_wxyz
        return out


@dataclass(frozen=True)
class FivePointFrame:
    """Single-frame 5-point VR/tracker input: hands, feet, chest pose, and pelvis rotation."""

    left_hand: Pose
    right_hand: Pose
    left_foot: Pose
    right_foot: Pose
    chest: Pose
    root_rot: np.ndarray
    root_pos: np.ndarray | None = None
    timestamp: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_rot", normalize_quat_wxyz(self.root_rot))
        if self.root_pos is not None:
            object.__setattr__(self, "root_pos", _vec3(self.root_pos, "root_pos"))
        if self.timestamp is not None and not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")

    @classmethod
    def from_motion(
        cls,
        motion: HumanMotion,
        index: int,
        *,
        include_root_pos: bool = False,
        joint_map: Mapping[str, str] | None = None,
    ) -> FivePointFrame:
        t = int(index)
        if not 0 <= t < motion.num_frames:
            raise IndexError(f"frame index {t} out of range [0, {motion.num_frames})")
        jm = dict(FIVE_POINT_JOINTS.get(motion.human_model, FIVE_POINT_JOINTS["smplx"]))
        if joint_map is not None:
            jm.update(joint_map)

        def pose_of(pos_key: str, rot_key: str | None = None) -> Pose:
            pi = motion.index(jm[pos_key])
            ri = motion.index(jm[rot_key or pos_key])
            return Pose.from_matrix(motion.rotations[t, ri], motion.positions[t, pi])

        root_i = motion.index(jm["root"])
        root_q = Rotation.from_matrix(motion.rotations[t, root_i]).as_quat(scalar_first=True)
        root_p = motion.positions[t, root_i].copy() if include_root_pos else None
        return cls(
            left_hand=pose_of("left_hand"),
            right_hand=pose_of("right_hand"),
            left_foot=pose_of("left_ankle", "left_toe"),
            right_foot=pose_of("right_ankle", "right_toe"),
            chest=pose_of("chest"),
            root_rot=root_q,
            root_pos=root_p,
            timestamp=t / float(motion.fps),
        )


@dataclass(frozen=True)
class FourPointFrame:
    """Single-frame 4-point tracker input: hands and feet only (no chest or pelvis tracker).

    ``root_rot`` and ``root_pos`` default to ``None``; when omitted, the retargeter infers pelvis
    orientation (yaw from feet + uncrossed hands) and position causally from the four end-effectors.
    """

    left_hand: Pose
    right_hand: Pose
    left_foot: Pose
    right_foot: Pose
    root_rot: np.ndarray | None = None
    root_pos: np.ndarray | None = None
    timestamp: float | None = None

    def __post_init__(self) -> None:
        if self.root_rot is not None:
            object.__setattr__(self, "root_rot", normalize_quat_wxyz(self.root_rot))
        if self.root_pos is not None:
            object.__setattr__(self, "root_pos", _vec3(self.root_pos, "root_pos"))
        if self.timestamp is not None and not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")

    @classmethod
    def from_motion(
        cls,
        motion: HumanMotion,
        index: int,
        *,
        include_root_rot: bool = False,
        include_root_pos: bool = False,
        joint_map: Mapping[str, str] | None = None,
    ) -> FourPointFrame:
        t = int(index)
        if not 0 <= t < motion.num_frames:
            raise IndexError(f"frame index {t} out of range [0, {motion.num_frames})")
        jm = dict(FOUR_POINT_JOINTS.get(motion.human_model, FOUR_POINT_JOINTS["smplx"]))
        if joint_map is not None:
            jm.update(joint_map)

        def pose_of(pos_key: str, rot_key: str | None = None) -> Pose:
            pi = motion.index(jm[pos_key])
            ri = motion.index(jm[rot_key or pos_key])
            return Pose.from_matrix(motion.rotations[t, ri], motion.positions[t, pi])

        root_i = motion.index(jm["root"])
        root_q = (
            Rotation.from_matrix(motion.rotations[t, root_i]).as_quat(scalar_first=True)
            if include_root_rot
            else None
        )
        root_p = motion.positions[t, root_i].copy() if include_root_pos else None
        return cls(
            left_hand=pose_of("left_hand"),
            right_hand=pose_of("right_hand"),
            left_foot=pose_of("left_ankle", "left_toe"),
            right_foot=pose_of("right_ankle", "right_toe"),
            root_rot=root_q,
            root_pos=root_p,
            timestamp=t / float(motion.fps),
        )


@dataclass(frozen=True)
class HandTeleopFrame:
    """Single-frame human hand teleoperation input (21 keypoints and/or MANO mesh/params)."""

    side: HandSide = "right"
    keypoints: np.ndarray | None = None
    vertices: np.ndarray | None = None
    vertex_normals: np.ndarray | None = None
    mano_pose: np.ndarray | None = None
    mano_betas: np.ndarray | None = None
    mano_trans: np.ndarray | None = None
    timestamp: float | None = None

    def __post_init__(self) -> None:
        if self.side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {self.side!r}")
        if self.keypoints is None and self.mano_pose is None:
            raise ValueError("HandTeleopFrame requires keypoints (21, 3) or mano_pose")
        if self.keypoints is not None:
            kp = np.asarray(self.keypoints, dtype=np.float64)
            if kp.shape != (21, 3) or not np.all(np.isfinite(kp)):
                raise ValueError(f"keypoints must be finite with shape (21, 3), got {kp.shape}")
            object.__setattr__(self, "keypoints", np.ascontiguousarray(kp, dtype=np.float64))
        if self.vertices is not None:
            verts = np.asarray(self.vertices, dtype=np.float64)
            if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0 or not np.all(np.isfinite(verts)):
                raise ValueError(f"vertices must be finite (V, 3), got {verts.shape}")
            object.__setattr__(self, "vertices", np.ascontiguousarray(verts, dtype=np.float64))
            if self.vertex_normals is not None:
                nrm = np.asarray(self.vertex_normals, dtype=np.float64)
                if nrm.shape != verts.shape or not np.all(np.isfinite(nrm)):
                    raise ValueError(f"vertex_normals must match vertices shape {verts.shape}, got {nrm.shape}")
                object.__setattr__(self, "vertex_normals", np.ascontiguousarray(nrm, dtype=np.float64))
        if self.mano_pose is not None:
            mp = np.asarray(self.mano_pose, dtype=np.float64).reshape(-1)
            if mp.size not in (45, 48, 51) or not np.all(np.isfinite(mp)):
                raise ValueError(f"mano_pose must have 45, 48, or 51 finite elements, got {mp.shape}")
            object.__setattr__(self, "mano_pose", np.ascontiguousarray(mp, dtype=np.float64))
        if self.mano_betas is not None:
            mb = np.asarray(self.mano_betas, dtype=np.float64).reshape(-1)
            if not np.all(np.isfinite(mb)):
                raise ValueError("mano_betas must be finite")
            object.__setattr__(self, "mano_betas", np.ascontiguousarray(mb, dtype=np.float64))
        if self.mano_trans is not None:
            object.__setattr__(self, "mano_trans", _vec3(self.mano_trans, "mano_trans"))
        if self.timestamp is not None and not np.isfinite(self.timestamp):
            raise ValueError("timestamp must be finite")


@dataclass(frozen=True)
class CalibrationData:
    """Subject-to-robot kinematic scale and floor alignment computed once before streaming.

    ``root_to_hip_center`` is the human hip center relative to the human root joint, in the root joint's frame
    (m); ``None`` means the robot's own pelvis-to-hip-center offset."""

    leg_scale: float
    upper_scale: float
    floor_dz: float
    human_floor_z: float = 0.0
    human_leg_length: float | None = None
    human_upper_length: float | None = None
    human_ankle_height: float | None = None
    spine_offset_robot: np.ndarray | None = None
    hand_scale: float = 1.0
    root_to_hip_center: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.leg_scale <= 0.0 or self.upper_scale <= 0.0 or self.hand_scale <= 0.0:
            raise ValueError("scales must be strictly positive")
        if not np.all(np.isfinite([self.leg_scale, self.upper_scale, self.floor_dz, self.human_floor_z, self.hand_scale])):
            raise ValueError("CalibrationData scalars must be finite")
        if self.spine_offset_robot is not None:
            object.__setattr__(self, "spine_offset_robot", _vec3(self.spine_offset_robot, "spine_offset_robot"))
        if self.root_to_hip_center is not None:
            object.__setattr__(self, "root_to_hip_center", _vec3(self.root_to_hip_center, "root_to_hip_center"))

    def params_vector(self) -> np.ndarray:
        return np.array([self.leg_scale, self.upper_scale, self.floor_dz], dtype=np.float64)


@dataclass(frozen=True)
class LatencyStats:
    """Per-step solve latency summary in milliseconds (excluding one-time compilation)."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    hz: float
    compile_s: float = 0.0

    @classmethod
    def from_samples_ms(cls, samples_ms: Sequence[float] | np.ndarray, *, compile_s: float = 0.0) -> LatencyStats:
        arr = np.asarray(samples_ms, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return cls(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(compile_s))
        mean = float(arr.mean())
        p50, p95, p99, mx = (float(x) for x in np.percentile(arr, [50.0, 95.0, 99.0, 100.0]))
        hz = 1000.0 / mean if mean > 0.0 else float("inf")
        return cls(int(arr.size), mean, p50, p95, p99, mx, hz, float(compile_s))


@dataclass
class LocomotionStepResult:
    """Single-step output of streaming humanoid teleoperation."""

    q: np.ndarray
    joint_vel: np.ndarray
    ee_poses: dict[str, Pose]
    ee_pos_error_m: dict[str, float]
    ee_rot_error_deg: dict[str, float]
    latency_ms: float
    converged: bool = True
    step_index: int = 0

    @property
    def root_pos(self) -> np.ndarray:
        return self.q[:3]

    @property
    def root_quat_wxyz(self) -> np.ndarray:
        return self.q[3:7]

    @property
    def dof_pos(self) -> np.ndarray:
        return self.q[7:]


@dataclass
class DexterousStepResult:
    """Single-step output of streaming dexterous hand teleoperation."""

    q: np.ndarray
    wrist_pose: Pose
    joint_pos: np.ndarray
    fingertip_pos: np.ndarray
    tip_pos_error_m: float
    pinch_error_m: float
    latency_ms: float
    side: HandSide = "right"
    left_q: np.ndarray | None = None
    left_wrist_pose: Pose | None = None
    left_joint_pos: np.ndarray | None = None
    left_fingertip_pos: np.ndarray | None = None
    hand_gap_mm: float | None = None
    step_index: int = 0


__all__ = [
    "FIVE_POINT_JOINTS",
    "FOUR_POINT_JOINTS",
    "CalibrationData",
    "DexterousStepResult",
    "FivePointFrame",
    "FourPointFrame",
    "FullBodyFrame",
    "HandInputMode",
    "HandSide",
    "HandTeleopFrame",
    "LatencyStats",
    "LocomotionStepResult",
    "Pose",
    "TeleopMode",
    "normalize_quat_wxyz",
]
