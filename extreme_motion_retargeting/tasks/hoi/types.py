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
    (method settings and provenance; relative paths only), ``format`` (:data:`RESULT_FORMAT`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

RESULT_FORMAT = "emr_hoi_result_v1"  # v1 + part_poses / part_names (read back without them: one part)
SIDES: tuple[str, ...] = ("right", "left")


@dataclass
class ObjectPart:
    """One rigid part of the object: mesh in the part frame (m), ``[T, 4, 4]`` part-to-world poses."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    poses: np.ndarray

    def mesh(self) -> Any:
        import trimesh

        return trimesh.Trimesh(self.vertices, self.faces, process=False)


@dataclass
class HOIInput:
    """A whole-body human-object interaction clip (both hands, one rigid object, a table).

    Attributes:
        human_model: registry key of the body model (``"smplx"``).
        fps: frame rate.
        body: the body motion with hands (:class:`~extreme_motion_retargeting.human.body.HumanMotion`),
            world frame (z up, floor at z = 0).
        hands: per side (``"right"`` / ``"left"``) the MANO hand
            (:class:`extreme_motion_retargeting.human.HumanHandSequence`) in the world frame; the
            left one is the real left hand (``side == "left"``).
        object_vertices: ``[V, 3]`` object mesh vertices in its own frame; ``object_faces`` ``[F, 3]``
            (an articulated object: its whole mesh at the rest articulation, for display).
        object_poses: ``[T, 4, 4]`` object-to-world transforms (articulated: the base part's).
        contacts: per side the contact force targets
            (:class:`extreme_motion_retargeting.contact.ContactAnchors`, EMR's ``contact/``
            pipeline on GRAB's proximity labels) in the world frame.
        meta: source information (relative paths only): ``clip``, ``sequence``, ``source_frames``, ...
        table_vertices, table_faces, table_poses: the support surface, like the object (None without
            one: ARCTIC).
        contact_frames: per side ``[T]`` bool, frames where the hand has at least one contact anchor
            (the "contact frames" of the HOI metrics, :mod:`extreme_motion_retargeting.eval.hoi`).
        label_frames: per side ``[T]`` bool, the dataset's own hand-object contact labels where it has
            them (GRAB), else the anchors' frames.
        contact_vertices: per side ``[T, V]`` bool, GRAB's per-object-vertex contact labels (GRAB only).
        parts: the object's rigid parts (:class:`ObjectPart`; a rigid object is one part, ``"object"``).
        articulation: ``[T]`` articulation angle (rad) of an articulated object, else None.
        tags: clip tags of the clip list (``rigid`` / ``articulated``, tiers, ...).
        dexterous: per side the dexterous task's clip
            (:class:`extreme_motion_retargeting.eval.bench.BenchClip`: episode and anchors) as
            :class:`~extreme_motion_retargeting.tasks.dexterous.FraxRetargeter` takes it. The
            left one is mirrored across the world YZ plane into a right-hand problem
            (:mod:`extreme_motion_retargeting.tasks.dexterous.bimanual`); its anchors are the
            ``contacts["left"]`` reflected by ``MIRROR_X``. Not stored.
    """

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
            self.parts = [ObjectPart("object", np.asarray(self.object_vertices), np.asarray(self.object_faces),
                                     np.asarray(self.object_poses))]

    @property
    def part_names(self) -> list[str]:
        return [p.name for p in self.parts]

    @property
    def articulated(self) -> bool:
        return len(self.parts) > 1

    def part_poses(self) -> np.ndarray:
        """``[T, P, 4, 4]`` the parts' poses."""
        return np.stack([p.poses for p in self.parts], axis=1)

    @property
    def num_frames(self) -> int:
        return int(len(self.object_poses))

    @property
    def name(self) -> str:
        return str(self.meta.get("clip", "clip"))

    def object_mesh(self) -> Any:
        import trimesh

        return trimesh.Trimesh(self.object_vertices, self.object_faces, process=False)

    def table_mesh(self) -> Any:
        import trimesh

        return None if self.table_vertices is None else trimesh.Trimesh(self.table_vertices, self.table_faces,
                                                                          process=False)

    def bimanual(self, min_frames: int = 1) -> bool:
        return all(int(np.sum(self.contact_frames.get(s, 0))) >= min_frames for s in SIDES)


def _check_relative(obj: Any, where: str) -> None:
    """Refuse absolute paths in stored metadata."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_relative(v, f"{where}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_relative(v, f"{where}[{i}]")
    elif isinstance(obj, str) and (obj.startswith("/") or (len(obj) > 2 and obj[1] == ":" and obj[2] in "\\/")):
        raise ValueError(f"{where} holds an absolute path: {obj!r}")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, Path):
        return x.as_posix()
    return x


@dataclass
class HOIResult:
    """A humanoid-with-hands trajectory and the object it handles (stored format: module docstring).

    Attributes:
        robot: registry key of the robot (``"unitree_g1_sharpa_wave"``).
        method: registry key of the method that made it.
        clip: clip name (``"s1_cup_drink_1"``).
        fps: frame rate.
        q: ``[T, 7 + n]`` configurations (base position, base quaternion wxyz, joints).
        joint_names: the joints of ``q[:, 7:]``.
        object_poses: ``[T, 4, 4]`` the object in the robot's world (articulated: its base part);
            ``object_scale`` its mesh scale (every part's).
        part_poses: ``[T, P, 4, 4]`` every part in the robot's world, ``part_names`` their names (None:
            one part, ``object_poses``). :meth:`parts_like` builds them from ``object_poses`` keeping the
            human's articulation.
        table_poses: ``[T, 4, 4]`` or None; ``table_scale`` its mesh scale.
        frames: ``[T]`` input frame of each result frame.
        timing: ``solve_s``, ``frames``, ``fps`` and more (solve-only, see the module docstring).
        diagnostics: method statistics (JSON-serializable).
        meta: settings and provenance (JSON-serializable, relative paths only).
        extra: further arrays to store (``extra_<name>`` in the npz).
    """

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
        self.q = np.asarray(self.q, dtype=np.float64)
        self.object_poses = np.asarray(self.object_poses, dtype=np.float64)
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
            self.part_poses = self.object_poses[:, None].copy()
            self.part_names = list(self.part_names or ["object"])[:1]
        self.part_poses = np.asarray(self.part_poses, dtype=np.float64)
        if self.part_names is None or self.part_poses.shape != (n, len(self.part_names), 4, 4):
            raise ValueError(f"part_poses {self.part_poses.shape} do not match part_names {self.part_names}")

    @staticmethod
    def parts_like(object_poses: np.ndarray, clip: HOIInput, frames: np.ndarray | None = None) -> np.ndarray:
        """``[T, P, 4, 4]`` part poses that move with ``object_poses`` (the base part) and keep the
        human's articulation: ``P_k = O_robot O_human^-1 P_k,human``."""
        fr = np.arange(len(object_poses)) if frames is None else np.asarray(frames)
        Oh = np.asarray(clip.object_poses)[fr]
        rel = np.linalg.inv(Oh)[:, None] @ clip.part_poses()[fr]
        return np.asarray(object_poses)[:, None] @ rel

    @property
    def num_frames(self) -> int:
        return int(len(self.q))

    @property
    def root_pos(self) -> np.ndarray:
        return self.q[:, :3]

    @property
    def root_quat(self) -> np.ndarray:
        return self.q[:, 3:7]

    @property
    def dof_pos(self) -> np.ndarray:
        return self.q[:, 7:]

    def joints(self, names: list[str] | tuple[str, ...]) -> np.ndarray:
        """``[T, len(names)]`` joint angles by name."""
        idx = [self.joint_names.index(n) for n in names]
        return self.q[:, 7:][:, idx]

    # ------------------------------------------------------------------ storage
    def save(self, run_dir: str | os.PathLike[str]) -> Path:
        """Write ``<run_dir>/<clip>.npz`` and ``.json``; returns the npz path."""
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        info = _jsonable({
            "format": RESULT_FORMAT, "robot": self.robot, "method": self.method, "clip": self.clip,
            "fps": float(self.fps), "joint_names": list(self.joint_names), "part_names": list(self.part_names),
            "object_scale": float(self.object_scale),
            "table_scale": float(self.table_scale), "timing": self.timing, "diagnostics": self.diagnostics,
            "meta": self.meta})
        _check_relative(info["meta"], "meta")
        _check_relative(info["diagnostics"], "diagnostics")
        arrays = {"q": self.q, "object_poses": self.object_poses, "frames": self.frames, "part_poses": self.part_poses}
        if self.table_poses is not None:
            arrays["table_poses"] = self.table_poses
        arrays.update({f"extra_{k}": np.asarray(v) for k, v in self.extra.items()})
        npz = run_dir / f"{self.clip}.npz"
        tmp = npz.with_name(f"{npz.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, npz)
        (run_dir / f"{self.clip}.json").write_text(json.dumps(info, indent=1) + "\n")
        return npz

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> HOIResult:
        """Read a stored result (``<clip>.npz`` or ``<clip>.json``)."""
        path = Path(path)
        npz, js = path.with_suffix(".npz"), path.with_suffix(".json")
        info = json.loads(js.read_text())
        if info.get("format") != RESULT_FORMAT:
            raise ValueError(f"{js.name}: not an {RESULT_FORMAT} result")
        with np.load(npz) as d:
            arrays = {k: d[k] for k in d.files}
        return cls(robot=info["robot"], method=info["method"], clip=info["clip"], fps=float(info["fps"]),
                   q=arrays["q"], joint_names=list(info["joint_names"]), object_poses=arrays["object_poses"],
                   object_scale=float(info.get("object_scale", 1.0)), table_poses=arrays.get("table_poses"),
                   table_scale=float(info.get("table_scale", 1.0)), frames=arrays.get("frames"),
                   timing=dict(info.get("timing", {})), diagnostics=dict(info.get("diagnostics", {})),
                   meta=dict(info.get("meta", {})),
                   extra={k[len("extra_"):]: v for k, v in arrays.items() if k.startswith("extra_")},
                   part_poses=arrays.get("part_poses"), part_names=info.get("part_names"))


__all__ = ["RESULT_FORMAT", "SIDES", "HOIInput", "HOIResult", "ObjectPart"]
