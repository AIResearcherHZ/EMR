"""Streaming frame, calibration, step-output, and latency types for teleoperation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from emr.human.body import HumanMotion

TeleopMode = Literal["full", "five_point", "four_point", "anchor5"]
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
    m: {k: v for k, v in mp.items() if k != "chest"} for m, mp in FIVE_POINT_JOINTS.items()
}


def _finite_f64(x: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if (shape is not None and arr.shape != shape) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite with shape {shape}, got {arr.shape}")
    return arr


def normalize_quat_wxyz(quat: np.ndarray, *, canonical: bool = False) -> np.ndarray:
    """Unit wxyz quaternions (ValueError on a wrong shape, non-finite values or zero norm); ``canonical``: w >= 0."""
    q = _finite_f64(quat, "quaternion")
    if q.shape[-1] != 4:
        raise ValueError(f"invalid quaternion shape {q.shape} or zero norm")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError(f"invalid quaternion shape {q.shape} or zero norm")
    q = q / norm
    return np.ascontiguousarray(q * np.where(q[..., :1] < 0.0, -1.0, 1.0) if canonical else q, dtype=np.float64)


def resolve_step_dt(
    timestamp: float | None, prev_timestamp: float | None, dt: float | None, fps: float, max_dt: float
) -> tuple[float, float | None]:
    """The step length of a streamed frame and the latest timestamp seen: ``dt`` when given, else the gap
    to the previous timestamp, else ``1 / fps``, capped at ``max_dt``."""
    if dt is not None:
        if dt <= 0.0 or not math.isfinite(dt):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        step_dt = float(dt)
    elif timestamp is not None and prev_timestamp is not None and timestamp > prev_timestamp:
        step_dt = float(timestamp - prev_timestamp)
    else:
        step_dt = 1.0 / fps
    if timestamp is not None and (prev_timestamp is None or float(timestamp) > prev_timestamp):
        prev_timestamp = float(timestamp)
    return min(step_dt, max_dt), prev_timestamp


def _check_ts(ts: float | None) -> None:
    if ts is not None and not np.isfinite(ts):
        raise ValueError("timestamp must be finite")


@dataclass(frozen=True)
class Pose:
    """Rigid 3D pose in z-up world coordinates (meters, unit wxyz quaternion)."""

    pos: np.ndarray
    quat_wxyz: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "pos", _finite_f64(self.pos, "pos", (3,)))
        object.__setattr__(self, "quat_wxyz", normalize_quat_wxyz(self.quat_wxyz))

    @classmethod
    def _fast(cls, pos: np.ndarray, quat_wxyz: np.ndarray) -> Pose:
        obj = object.__new__(cls)
        object.__setattr__(obj, "pos", pos)
        object.__setattr__(obj, "quat_wxyz", quat_wxyz)
        return obj

    @classmethod
    def identity(cls) -> Pose:
        return cls._fast(np.zeros(3, dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))

    @classmethod
    def from_matrix(cls, tf_or_rot: np.ndarray, pos: np.ndarray | None = None) -> Pose:
        arr = np.asarray(tf_or_rot, dtype=np.float64)
        if not ((arr.shape == (4, 4) and pos is None) or (arr.shape == (3, 3) and pos is not None)):
            raise ValueError(f"expected (4, 4) transform or (3, 3) rotation + pos, got {arr.shape}")
        return cls(arr[:3, 3] if pos is None else pos, Rotation.from_matrix(arr[:3, :3]).as_quat(scalar_first=True))

    @classmethod
    def from_rotvec(cls, pos: np.ndarray, rotvec: np.ndarray) -> Pose:
        return cls(pos, Rotation.from_rotvec(_finite_f64(rotvec, "rotvec", (3,))).as_quat(scalar_first=True))

    @classmethod
    def from_vec7(cls, vec7: np.ndarray) -> Pose:
        v = _finite_f64(vec7, "vec7", (7,))
        return cls(v[:3], v[3:7])

    def as_rotation_matrix(self) -> np.ndarray:
        return Rotation.from_quat(self.quat_wxyz, scalar_first=True).as_matrix()

    def as_matrix(self) -> np.ndarray:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3], tf[:3, 3] = self.as_rotation_matrix(), self.pos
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
    _pos_arr: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _quat_arr: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)
    _name_map: dict[str, int] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.joints:
            raise ValueError("FullBodyFrame requires at least one joint pose")
        _check_ts(self.timestamp)
        object.__setattr__(self, "joints", dict(self.joints))

    @classmethod
    def from_arrays(
        cls, joint_names: Sequence[str], positions: np.ndarray, rotations: np.ndarray, *, timestamp: float | None = None
    ) -> FullBodyFrame:
        n = len(joint_names)
        pos = _finite_f64(positions, "positions", (n, 3))
        rot = np.asarray(rotations, dtype=np.float64)
        if rot.shape not in ((n, 3, 3), (n, 4)):
            raise ValueError(f"rotations must have shape ({n}, 4) or ({n}, 3, 3), got {rot.shape}")
        quats = (
            np.ascontiguousarray(Rotation.from_matrix(rot).as_quat(scalar_first=True), dtype=np.float64)
            if rot.ndim == 3
            else normalize_quat_wxyz(rot)
        )
        names = [str(nm) for nm in joint_names]
        obj = cls({nm: Pose._fast(pos[i], quats[i]) for i, nm in enumerate(names)}, timestamp=timestamp)
        for k, v in (("_pos_arr", pos), ("_quat_arr", quats), ("_name_map", {nm: i for i, nm in enumerate(names)})):
            object.__setattr__(obj, k, v)
        return obj

    @classmethod
    def from_motion(cls, motion: HumanMotion, index: int) -> FullBodyFrame:
        t = int(index)
        if not 0 <= t < motion.num_frames:
            raise IndexError(f"frame index {t} out of range [0, {motion.num_frames})")
        return cls.from_arrays(
            motion.joint_names, motion.positions[t], motion.rotations[t], timestamp=t / float(motion.fps)
        )

    def pose_array(self, pos_names: Sequence[str], rot_names: Sequence[str] | None = None) -> np.ndarray:
        rn = pos_names if rot_names is None else rot_names
        out = np.empty((len(pos_names), 7), dtype=np.float64)
        if (
            self._name_map is not None
            and self._pos_arr is not None
            and self._quat_arr is not None
            and all(p in self._name_map for p in pos_names)
            and all(r in self._name_map for r in rn)
        ):
            out[:, :3], out[:, 3:7] = (
                self._pos_arr[[self._name_map[p] for p in pos_names]],
                self._quat_arr[[self._name_map[r] for r in rn]],
            )
            return out
        for i, (p, r) in enumerate(zip(pos_names, rn, strict=True)):
            out[i, :3], out[i, 3:7] = self.joints[p].pos, self.joints[r].quat_wxyz
        return out


def _sparse_from_motion(
    motion: HumanMotion, index: int, table: dict[str, dict[str, str]], joint_map: Mapping[str, str] | None
) -> tuple[int, int, Any]:
    t = int(index)
    if not 0 <= t < motion.num_frames:
        raise IndexError(f"frame index {t} out of range [0, {motion.num_frames})")
    jm = {**table.get(motion.human_model, table["smplx"]), **(joint_map or {})}
    return (
        t,
        motion.index(jm["root"]),
        lambda pk, rk=None: Pose.from_matrix(
            motion.rotations[t, motion.index(jm[rk or pk])], motion.positions[t, motion.index(jm[pk])]
        ),
    )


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
            object.__setattr__(self, "root_pos", _finite_f64(self.root_pos, "root_pos", (3,)))
        _check_ts(self.timestamp)

    @classmethod
    def from_motion(
        cls,
        motion: HumanMotion,
        index: int,
        *,
        include_root_pos: bool = False,
        joint_map: Mapping[str, str] | None = None,
    ) -> FivePointFrame:
        t, ri, po = _sparse_from_motion(motion, index, FIVE_POINT_JOINTS, joint_map)
        return cls(
            po("left_hand"),
            po("right_hand"),
            po("left_ankle", "left_toe"),
            po("right_ankle", "right_toe"),
            po("chest"),
            Rotation.from_matrix(motion.rotations[t, ri]).as_quat(scalar_first=True),
            motion.positions[t, ri].copy() if include_root_pos else None,
            t / float(motion.fps),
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
            object.__setattr__(self, "root_pos", _finite_f64(self.root_pos, "root_pos", (3,)))
        _check_ts(self.timestamp)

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
        t, ri, po = _sparse_from_motion(motion, index, FOUR_POINT_JOINTS, joint_map)
        return cls(
            po("left_hand"),
            po("right_hand"),
            po("left_ankle", "left_toe"),
            po("right_ankle", "right_toe"),
            Rotation.from_matrix(motion.rotations[t, ri]).as_quat(scalar_first=True) if include_root_rot else None,
            motion.positions[t, ri].copy() if include_root_pos else None,
            t / float(motion.fps),
        )


@dataclass(frozen=True)
class Anchor5Frame:
    """Single-frame Anchor 1 five-pose sparse input: pelvis, both wrists, and both ankles (no chest tracker).

    Matches Archon Robotics' Anchor 1 VR-5 link order
    ``(Hips, LeftHand, RightHand, LeftFoot, RightFoot)``.
    """

    pelvis: Pose
    left_hand: Pose
    right_hand: Pose
    left_foot: Pose
    right_foot: Pose
    timestamp: float | None = None

    def __post_init__(self) -> None:
        _check_ts(self.timestamp)

    @classmethod
    def from_vr5_arrays(
        cls,
        position_vr5: np.ndarray,
        quaternion_wxyz_vr5: np.ndarray,
        *,
        timestamp: float | None = None,
    ) -> Anchor5Frame:
        """Build an :class:`Anchor5Frame` from ``(5, 3)`` positions and ``(5, 4)`` wxyz quaternions."""
        pos = _finite_f64(position_vr5, "position_vr5", (5, 3))
        quat = normalize_quat_wxyz(_finite_f64(quaternion_wxyz_vr5, "quaternion_wxyz_vr5", (5, 4)))
        return cls(
            pelvis=Pose._fast(pos[0], quat[0]),
            left_hand=Pose._fast(pos[1], quat[1]),
            right_hand=Pose._fast(pos[2], quat[2]),
            left_foot=Pose._fast(pos[3], quat[3]),
            right_foot=Pose._fast(pos[4], quat[4]),
            timestamp=timestamp,
        )

    @classmethod
    def from_motion(
        cls,
        motion: HumanMotion,
        index: int,
        *,
        use_toe_rot: bool = True,
        joint_map: Mapping[str, str] | None = None,
    ) -> Anchor5Frame:
        t, ri, po = _sparse_from_motion(motion, index, FOUR_POINT_JOINTS, joint_map)
        pelvis = Pose.from_matrix(motion.rotations[t, ri], motion.positions[t, ri])
        lf_rot = "left_toe" if use_toe_rot else None
        rf_rot = "right_toe" if use_toe_rot else None
        return cls(
            pelvis=pelvis,
            left_hand=po("left_hand"),
            right_hand=po("right_hand"),
            left_foot=po("left_ankle", lf_rot),
            right_foot=po("right_ankle", rf_rot),
            timestamp=t / float(motion.fps),
        )

    def to_vr5_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pos_vr5 [5,3] f32, quat_wxyz_vr5 [5,4] f32)`` in Anchor 1 VR-5 order."""
        poses = (self.pelvis, self.left_hand, self.right_hand, self.left_foot, self.right_foot)
        pos = np.stack([p.pos for p in poses], axis=0).astype(np.float32)
        quat = np.stack([p.quat_wxyz for p in poses], axis=0).astype(np.float32)
        return pos, quat

    def to_four_point_frame(self) -> FourPointFrame:
        """Convert to :class:`FourPointFrame` carrying full pelvis pose in ``root_pos`` and ``root_rot``."""
        return FourPointFrame(
            left_hand=self.left_hand,
            right_hand=self.right_hand,
            left_foot=self.left_foot,
            right_foot=self.right_foot,
            root_rot=self.pelvis.quat_wxyz,
            root_pos=self.pelvis.pos,
            timestamp=self.timestamp,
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
        if self.side not in ("right", "left") or (self.keypoints is None and self.mano_pose is None):
            raise ValueError(f"invalid side {self.side!r} or missing keypoints/mano_pose")
        if self.keypoints is not None:
            object.__setattr__(self, "keypoints", _finite_f64(self.keypoints, "keypoints", (21, 3)))
        if self.vertices is not None:
            verts = _finite_f64(self.vertices, "vertices")
            if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
                raise ValueError(f"vertices must be finite (V, 3), got {verts.shape}")
            object.__setattr__(self, "vertices", verts)
            if self.vertex_normals is not None:
                object.__setattr__(
                    self, "vertex_normals", _finite_f64(self.vertex_normals, "vertex_normals", verts.shape)
                )
        if self.mano_pose is not None:
            mp = _finite_f64(np.asarray(self.mano_pose).reshape(-1), "mano_pose")
            if mp.size not in (45, 48, 51):
                raise ValueError(f"mano_pose must have 45, 48, or 51 finite elements, got {mp.shape}")
            object.__setattr__(self, "mano_pose", mp)
        if self.mano_betas is not None:
            object.__setattr__(self, "mano_betas", _finite_f64(np.asarray(self.mano_betas).reshape(-1), "mano_betas"))
        if self.mano_trans is not None:
            object.__setattr__(self, "mano_trans", _finite_f64(self.mano_trans, "mano_trans", (3,)))
        _check_ts(self.timestamp)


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
        if min(self.leg_scale, self.upper_scale, self.hand_scale) <= 0.0 or not np.all(
            np.isfinite([self.leg_scale, self.upper_scale, self.floor_dz, self.human_floor_z, self.hand_scale])
        ):
            raise ValueError("CalibrationData scales must be > 0 and scalars finite")
        for nm in ("spine_offset_robot", "root_to_hip_center"):
            val = getattr(self, nm)
            if val is not None:
                object.__setattr__(self, nm, _finite_f64(val, nm, (3,)))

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
        mean, (p50, p95, p99, mx) = float(arr.mean()), (float(x) for x in np.percentile(arr, [50.0, 95.0, 99.0, 100.0]))
        return cls(
            int(arr.size), mean, p50, p95, p99, mx, 1000.0 / mean if mean > 0.0 else float("inf"), float(compile_s)
        )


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
    "Anchor5Frame",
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
