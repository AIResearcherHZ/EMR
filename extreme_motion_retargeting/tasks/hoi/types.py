"""HOI input and result records, and the stored result format.

A result is stored as two files with the same stem, ``<run dir>/<clip>.npz`` (arrays) and
``<clip>.json`` (everything else; JSON, relative paths only):

npz:
    ``q``             ``[T, 7 + n]`` robot configuration per frame: base position (m), base quaternion
                      (wxyz), the robot's joints in ``joint_names`` order (for
                      ``unitree_g1_sharpa_wave``: 29 body, 22 right hand, 22 left hand joints).
    ``object_poses``  ``[T, 4, 4]`` object-to-world transform of the object the robot handles, in the
                      robot's world (the object mesh is the input's, scaled by ``object_scale`` in its
                      own frame).
    ``part_poses``    ``[T, P, 4, 4]`` part-to-world transform of every object part (``part_names`` in the
                      json; a rigid object is one part, ``part_poses[:, 0] == object_poses``). An
                      articulated object (ARCTIC) has one part per rigid body; ``object_poses`` is
                      then its base part's.
    ``table_poses``   ``[T, 4, 4]`` the same for the support surface (optional; mesh scaled by
                      ``table_scale``; ARCTIC has none).
    ``frames``        ``[T]`` index of each result frame into the input clip's frames (default
                      ``arange(T)``: one result frame per input frame).
    any other array a method wants to keep (prefix ``extra_``).
json:
    ``robot``, ``method``, ``clip``, ``fps``, ``joint_names``, ``part_names``, ``object_scale``, ``table_scale``,
    ``timing`` (``solve_s`` = solve-only seconds over the clip's real frames: no compile, no
    preprocessing, no start-up, no writing; ``frames``; ``fps`` = frames / solve_s; anything else,
    e.g. ``compile_s``, ``preprocess_s``, per stage ``<stage>_solve_s``), ``diagnostics``, ``meta``
    (method settings and provenance; relative paths only), ``format`` (:data:`RESULT_FORMAT`)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.paths import check_relative

RESULT_FORMAT, SIDES = "emr_hoi_result_v1", ("right", "left")


def _trimesh(v: Any, f: Any) -> Any:
    import trimesh

    return trimesh.Trimesh(v, f, process=False)


@dataclass
class ObjectPart:
    """One rigid part of the object: mesh in the part frame (m), ``[T, 4, 4]`` part-to-world poses."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    poses: np.ndarray

    def mesh(self) -> Any:
        """The part's mesh (trimesh, unprocessed)."""
        return _trimesh(self.vertices, self.faces)


@dataclass
class HOIInput:
    """A whole-body human-object interaction clip: the body motion with hands (world frame, z up, floor at z = 0), the
    MANO hands per side, the object (mesh and ``[T, 4, 4]`` poses; ``parts``: one per rigid body, a rigid object is
    one part), the human contacts and contact frames per side, the per-side dexterous clips the hand solvers read, an
    optional table, and ``meta`` (dataset, sequence, clip name)."""

    human_model: str
    fps: float
    body: Any
    hands: dict[str, Any]
    object_vertices: np.ndarray
    object_faces: np.ndarray
    object_poses: np.ndarray
    contacts: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    table_vertices: np.ndarray | None = None
    table_faces: np.ndarray | None = None
    table_poses: np.ndarray | None = None
    contact_frames: dict[str, np.ndarray] = field(default_factory=dict)
    contact_vertices: dict[str, np.ndarray] = field(default_factory=dict)
    dexterous: dict[str, Any] = field(default_factory=dict, repr=False)
    label_frames: dict[str, np.ndarray] = field(default_factory=dict)
    parts: list[ObjectPart] = field(default_factory=list)
    articulation: np.ndarray | None = None
    tags: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.parts and len(self.object_vertices):
            self.parts = [
                ObjectPart(
                    "object",
                    np.asarray(self.object_vertices),
                    np.asarray(self.object_faces),
                    np.asarray(self.object_poses),
                )
            ]

    @property
    def part_names(self) -> list[str]:
        """The object parts' names."""
        return [p.name for p in self.parts]

    @property
    def articulated(self) -> bool:
        """Whether the object has more than one part (ARCTIC)."""
        return len(self.parts) > 1

    @property
    def num_frames(self) -> int:
        """The number of frames."""
        return int(len(self.object_poses))

    @property
    def name(self) -> str:
        """The clip name (``meta["clip"]``)."""
        return str(self.meta.get("clip", "clip"))

    def part_poses(self) -> np.ndarray:
        """``[T, P, 4, 4]`` the parts' poses."""
        return np.stack([p.poses for p in self.parts], axis=1)

    def object_mesh(self) -> Any:
        """The object's mesh (trimesh, unprocessed)."""
        return _trimesh(self.object_vertices, self.object_faces)

    def table_mesh(self) -> Any:
        """The table's mesh, or None."""
        return None if self.table_vertices is None else _trimesh(self.table_vertices, self.table_faces)

    def bimanual(self, min_frames: int = 1) -> bool:
        """Whether both hands are in contact on at least ``min_frames`` frames."""
        return all(int(np.sum(self.contact_frames.get(s, 0))) >= min_frames for s in SIDES)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return (
        x.tolist()
        if isinstance(x, np.ndarray)
        else x.item()
        if isinstance(x, (np.floating, np.integer, np.bool_))
        else x.as_posix()
        if isinstance(x, Path)
        else x
    )


@dataclass
class HOIResult:
    """A humanoid-with-hands trajectory and the object it handles (stored format: module docstring): ``robot``,
    ``method``, ``clip``, ``fps``, ``q [T, 7 + n]`` (base position, base quaternion wxyz, ``joint_names``), the
    object, part and table poses and scales, ``frames``, ``timing``, ``diagnostics``, ``meta`` and ``extra`` arrays."""

    robot: str
    method: str
    clip: str
    fps: float
    q: np.ndarray
    joint_names: list[str]
    object_poses: np.ndarray
    object_scale: float = 1.0
    table_poses: np.ndarray | None = None
    table_scale: float = 1.0
    frames: np.ndarray | None = None
    timing: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    part_poses: np.ndarray | None = None
    part_names: list[str] | None = None

    def __post_init__(self) -> None:
        self.q, self.object_poses = (
            np.asarray(self.q, dtype=np.float64),
            np.asarray(self.object_poses, dtype=np.float64),
        )
        n = len(self.q)
        if self.q.ndim != 2 or self.q.shape[1] != 7 + len(self.joint_names):
            raise ValueError(f"q must be [T, 7 + {len(self.joint_names)}], got {self.q.shape}")
        if self.object_poses.shape != (n, 4, 4):
            raise ValueError(f"object_poses must be [{n}, 4, 4], got {self.object_poses.shape}")
        if self.table_poses is not None:
            self.table_poses = np.asarray(self.table_poses, dtype=np.float64)
            if self.table_poses.shape != (n, 4, 4):
                raise ValueError(f"table_poses must be [{n}, 4, 4], got {self.table_poses.shape}")
        self.frames = np.arange(n) if self.frames is None else np.asarray(self.frames, dtype=np.int64)
        if self.part_poses is None:
            self.part_poses, self.part_names = (
                self.object_poses[:, None].copy(),
                list(self.part_names or ["object"])[:1],
            )
        self.part_poses = np.asarray(self.part_poses, dtype=np.float64)
        if self.part_names is None or self.part_poses.shape != (n, len(self.part_names), 4, 4):
            raise ValueError(f"part_poses {self.part_poses.shape} do not match part_names {self.part_names}")

    @staticmethod
    def parts_like(object_poses: np.ndarray, clip: HOIInput, frames: np.ndarray | None = None) -> np.ndarray:
        """``[T, P, 4, 4]`` part poses that move with ``object_poses`` (the base part) and keep the human's
        articulation: ``P_k = O_robot O_human^-1 P_k,human``."""
        fr = np.arange(len(object_poses)) if frames is None else np.asarray(frames)
        return np.asarray(object_poses)[:, None] @ (
            np.linalg.inv(np.asarray(clip.object_poses)[fr])[:, None] @ clip.part_poses()[fr]
        )

    @property
    def num_frames(self) -> int:
        """The number of frames."""
        return int(len(self.q))

    @property
    def root_pos(self) -> np.ndarray:
        """``[T, 3]`` base positions."""
        return self.q[:, :3]

    @property
    def root_quat(self) -> np.ndarray:
        """``[T, 4]`` base quaternions (wxyz)."""
        return self.q[:, 3:7]

    @property
    def dof_pos(self) -> np.ndarray:
        """``[T, n]`` joint angles in ``joint_names`` order."""
        return self.q[:, 7:]

    def joints(self, names: list[str] | tuple[str, ...]) -> np.ndarray:
        """``[T, len(names)]`` joint angles by name."""
        return self.q[:, 7:][:, [self.joint_names.index(n) for n in names]]

    def save(self, run_dir: str | os.PathLike[str]) -> Path:
        """Write ``<run_dir>/<clip>.npz`` and ``.json``; returns the npz path."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        info = _jsonable(
            {
                "format": RESULT_FORMAT,
                "robot": self.robot,
                "method": self.method,
                "clip": self.clip,
                "fps": float(self.fps),
                "joint_names": list(self.joint_names),
                "part_names": list(self.part_names),
                "object_scale": float(self.object_scale),
                "table_scale": float(self.table_scale),
                "timing": self.timing,
                "diagnostics": self.diagnostics,
                "meta": self.meta,
            }
        )
        check_relative(info["meta"], "meta")
        check_relative(info["diagnostics"], "diagnostics")
        arrays = {
            "q": self.q,
            "object_poses": self.object_poses,
            "frames": self.frames,
            "part_poses": self.part_poses,
            **({} if self.table_poses is None else {"table_poses": self.table_poses}),
            **{f"extra_{k}": np.asarray(v) for k, v in self.extra.items()},
        }
        npz = run_dir / f"{self.clip}.npz"
        tmp = npz.with_name(f"{npz.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, npz)
        (run_dir / f"{self.clip}.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
        return npz

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> HOIResult:
        """Read a stored result (``<clip>.npz`` or ``<clip>.json``)."""
        path = Path(path)
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if info.get("format") != RESULT_FORMAT:
            raise ValueError(f"{path.with_suffix('.json').name}: not an {RESULT_FORMAT} result")
        with np.load(path.with_suffix(".npz")) as d:
            arrays = {k: d[k] for k in d.files}
        return cls(
            robot=info["robot"],
            method=info["method"],
            clip=info["clip"],
            fps=float(info["fps"]),
            q=arrays["q"],
            joint_names=list(info["joint_names"]),
            object_poses=arrays["object_poses"],
            object_scale=float(info.get("object_scale", 1.0)),
            table_poses=arrays.get("table_poses"),
            table_scale=float(info.get("table_scale", 1.0)),
            frames=arrays.get("frames"),
            timing=dict(info.get("timing", {})),
            diagnostics=dict(info.get("diagnostics", {})),
            meta=dict(info.get("meta", {})),
            extra={k[6:]: v for k, v in arrays.items() if k.startswith("extra_")},
            part_poses=arrays.get("part_poses"),
            part_names=info.get("part_names"),
        )


@dataclass(frozen=True)
class SceneMap:
    """``x -> scale * x + offset`` (human world -> robot world)."""

    scale: float = 1.0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_clip_params(cls, params: dict | object) -> SceneMap:
        """The locomotion task's map from its clip parameters (``leg_scale == upper_scale``, ``floor_dz``); non-uniform
        scaling has no single map and is refused."""
        get = params.__getitem__ if isinstance(params, dict) else lambda k: getattr(params, k)
        leg = float(get("leg_scale"))
        upper = float(get("upper_scale"))
        dz = float(get("floor_dz"))
        if abs(leg - upper) > 1e-9:
            raise ValueError("the scene map needs uniform scaling (leg_scale == upper_scale)")
        return cls(leg, (0.0, 0.0, -dz))

    def points(self, x: np.ndarray) -> np.ndarray:
        """Points ``[..., 3]`` moved by the map."""
        return self.scale * np.asarray(x, dtype=np.float64) + np.asarray(self.offset)

    def poses(self, T: np.ndarray) -> np.ndarray:
        """Rigid poses ``[..., 4, 4]`` moved by the map (rotation kept, origin mapped)."""
        out = np.array(T, dtype=np.float64, copy=True)
        out[..., :3, 3] = self.points(out[..., :3, 3])
        return out

    def to_dict(self) -> dict:
        """The map as JSON-ready ``{"scale", "offset"}``."""
        return {"scale": float(self.scale), "offset": [float(x) for x in self.offset]}


def pose_matrix(t: np.ndarray, R: np.ndarray) -> np.ndarray:
    """``[..., 4, 4]`` from translations ``[..., 3]`` and rotations ``[..., 3, 3]``."""
    t = np.asarray(t, dtype=np.float64)
    out = np.zeros(t.shape[:-1] + (4, 4))
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def invert(T: np.ndarray) -> np.ndarray:
    """Inverse of rigid transforms ``[..., 4, 4]``."""
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    return pose_matrix(-np.einsum("...ij,...j->...i", R, T[..., :3, 3]), R)


def floating_q(T_palm: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Floating-hand configuration ``[T, 6 + n]`` (palm position, rotation vector, joints) of the dexterous task from
    palm poses ``[T, 4, 4]`` and joint angles."""
    return np.concatenate(
        [T_palm[:, :3, 3], Rotation.from_matrix(T_palm[:, :3, :3]).as_rotvec(), np.asarray(theta, dtype=np.float64)],
        axis=1,
    )


def palm_from_floating(q: np.ndarray) -> np.ndarray:
    """``[T, 4, 4]`` palm poses of floating-hand configurations ``[T, 6 + n]``."""
    q = np.asarray(q, dtype=np.float64)
    return pose_matrix(q[:, :3], Rotation.from_rotvec(q[:, 3:6]).as_matrix())


def mirror_pose(T: np.ndarray, hand_mirror: np.ndarray) -> np.ndarray:
    """A left-hand link pose in the world -> the right-hand link pose in the world reflected by ``MIRROR_X`` (the left
    hand's mirrored scene of the dexterous task), and back (an involution): ``T' = W T M``."""
    from extreme_motion_retargeting.datasets.grab import MIRROR_X

    out = np.array(T, dtype=np.float64, copy=True)
    out[..., :3, :3], out[..., :3, 3] = MIRROR_X @ T[..., :3, :3] @ hand_mirror, T[..., :3, 3] @ MIRROR_X
    return out


__all__ = [
    "RESULT_FORMAT",
    "SIDES",
    "HOIInput",
    "HOIResult",
    "ObjectPart",
    "SceneMap",
    "floating_q",
    "invert",
    "mirror_pose",
    "palm_from_floating",
    "pose_matrix",
]
