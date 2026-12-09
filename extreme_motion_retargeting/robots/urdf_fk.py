"""Batched URDF forward kinematics in torch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh
import yourdfpy

from extreme_motion_retargeting.geometry.rotations import axis_angle_to_matrix, invert_transform

_ACTUATED_TYPES = ("revolute", "continuous", "prismatic")


def aa_to_matrix_np(v: np.ndarray) -> np.ndarray:
    """Rotation matrices of axis-angle vectors ``(..., 3)`` (Rodrigues, with a series near zero)."""
    v = np.asarray(v, np.float64)
    th2 = np.sum(v * v, axis=-1)
    small = th2 < 1e-16
    th = np.sqrt(np.where(small, 1.0, th2))
    s, c = (
        np.where(small, 1.0 - th2 / 6.0, np.sin(th) / th),
        np.where(small, 0.5 - th2 / 24.0, (1.0 - np.cos(th)) / np.where(small, 1.0, th2)),
    )
    vx, vy, vz, z = v[..., 0], v[..., 1], v[..., 2], np.zeros_like(v[..., 0])
    K = np.stack([np.stack([z, -vz, vy], -1), np.stack([vz, z, -vx], -1), np.stack([-vy, vx, z], -1)], -2)
    return np.eye(3) + s[..., None, None] * K + c[..., None, None] * (K @ K)


@dataclass(frozen=True)
class GeometrySpec:
    """One visual or collision element of a link (link-frame ``origin``)."""

    kind: str
    origin: np.ndarray
    mesh_path: Path | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    size: tuple[float, ...] = ()

    def load(self) -> trimesh.Trimesh:
        """Return the geometry as a mesh in the link frame."""
        if self.kind == "mesh":
            assert self.mesh_path is not None
            mesh = trimesh.load(self.mesh_path, force="mesh")
            mesh.apply_scale(self.scale)
        elif self.kind == "box":
            mesh = trimesh.creation.box(extents=self.size)
        elif self.kind == "cylinder":
            mesh = trimesh.creation.cylinder(radius=self.size[0], height=self.size[1])
        elif self.kind == "sphere":
            mesh = trimesh.creation.icosphere(subdivisions=3, radius=self.size[0])
        else:
            raise ValueError(f"unsupported geometry kind {self.kind!r}")
        mesh.apply_transform(self.origin)
        return mesh


@dataclass(frozen=True)
class JointSpec:
    """A URDF joint with its parent-frame ``origin`` and joint-frame ``axis``."""

    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None = None
    coupling: tuple[str, tuple[float, ...]] | None = None


def resolve_mesh_uri(uri: str, urdf_dir: Path) -> Path:
    """Resolve a URDF mesh URI against the URDF's directory."""
    if uri.startswith("package://"):
        rel = Path(uri[len("package://") :])
        rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    else:
        rel = Path(uri[len("file://") :] if uri.startswith("file://") else uri)
    for candidate in (urdf_dir / rel, urdf_dir / "meshes" / rel.name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"mesh {uri!r} not found next to the URDF")


def _geometry_specs(elements: list, urdf_dir: Path) -> list[GeometrySpec]:
    specs = []
    for el in elements:
        origin, g = (np.eye(4) if el.origin is None else np.asarray(el.origin, np.float64)), el.geometry
        if g.mesh is not None:
            specs.append(
                GeometrySpec(
                    "mesh",
                    origin,
                    resolve_mesh_uri(g.mesh.filename, urdf_dir),
                    np.ones(3) if g.mesh.scale is None else np.broadcast_to(np.asarray(g.mesh.scale, float), 3).copy(),
                )
            )
        elif g.box is not None:
            specs.append(GeometrySpec("box", origin, size=tuple(float(s) for s in g.box.size)))
        elif g.cylinder is not None:
            specs.append(GeometrySpec("cylinder", origin, size=(float(g.cylinder.radius), float(g.cylinder.length))))
        elif g.sphere is not None:
            specs.append(GeometrySpec("sphere", origin, size=(float(g.sphere.radius),)))
    return specs


def _follower_limited(
    coef: np.ndarray, lo: float, hi: float, f_lo: float, f_hi: float, name: str
) -> tuple[float, float]:
    if not (np.isfinite(f_lo) or np.isfinite(f_hi)):
        return lo, hi
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise NotImplementedError(f"{name}: a limited follower needs a limited source")
    p = lambda x: np.polynomial.polynomial.polyval(x, coef)  # noqa: E731
    if not np.all(np.diff(p(np.linspace(lo, hi, 1001))) > 0.0):
        raise NotImplementedError(f"{name}: the coupling polynomial must increase over its source's range")
    if p(hi) < f_lo or p(lo) > f_hi:
        raise ValueError(f"{name}: the follower never reaches its range")

    def solve(target: float) -> float:
        a, b = lo, hi
        for _ in range(200):
            m = 0.5 * (a + b)
            a, b = (m, b) if p(m) < target else (a, m)
        return 0.5 * (a + b)

    return float(solve(f_lo) if p(lo) < f_lo else lo), float(solve(f_hi) if p(hi) > f_hi else hi)


class KinematicTree(torch.nn.Module):
    """Forward kinematics of a URDF tree."""

    lower: torch.Tensor
    upper: torch.Tensor

    def __init__(
        self,
        joints: list[JointSpec],
        root_link: str,
        collision: dict[str, list[GeometrySpec]],
        visual: dict[str, list[GeometrySpec]],
        base_link: str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.root_link, self.base_link, self.collision, self.visual = (
            root_link,
            (base_link or root_link),
            collision,
            visual,
        )
        children: dict[str, list[JointSpec]] = {}
        for j in joints:
            children.setdefault(j.parent, []).append(j)
        self.joints, frontier = [], [root_link]
        while frontier:
            level = [j for link in frontier for j in children.get(link, [])]
            self.joints.extend(level)
            frontier = [j.child for j in level]
        if len(self.joints) != len(joints):
            raise ValueError("URDF joints do not form a single tree rooted at " + root_link)
        self.link_names = [root_link] + [j.child for j in self.joints]
        self.link_index = {name: i for i, name in enumerate(self.link_names)}
        if self.base_link not in self.link_index:
            raise KeyError(f"base link {self.base_link!r} not in the URDF")
        actuated = [j for j in joints if j.type in _ACTUATED_TYPES and j.mimic is None and j.coupling is None]
        self.joint_names = [j.name for j in actuated]
        self.joint_index = {name: i for i, name in enumerate(self.joint_names)}
        for j in joints:
            if j.type not in _ACTUATED_TYPES + ("fixed",):
                raise NotImplementedError(f"joint type {j.type!r} ({j.name}) is not supported")

        src, mult, offs, kind = [], [], [], []
        for j in self.joints:
            if j.type == "fixed":
                src.append(0), mult.append(0.0), offs.append(0.0), kind.append(0)
            else:
                s, m, o = (
                    (self.joint_index[j.coupling[0]], 0.0, 0.0)
                    if j.coupling is not None
                    else (
                        (self.joint_index[j.name], 1.0, 0.0)
                        if j.mimic is None
                        else (self.joint_index[j.mimic[0]], j.mimic[1], j.mimic[2])
                    )
                )
                src.append(s), mult.append(m), offs.append(o), kind.append(2 if j.type == "prismatic" else 1)
        coupled = [(k, j) for k, j in enumerate(self.joints) if j.coupling is not None]
        self._poly_rows, coef = [k for k, _ in coupled], np.zeros((len(coupled), 5))
        for i, (_, j) in enumerate(coupled):
            coef[i, : len(j.coupling[1])] = j.coupling[1]
        lower, upper = (
            np.asarray([j.lower for j in actuated], np.float64),
            np.asarray([j.upper for j in actuated], np.float64),
        )
        self.declared_lower, self.declared_upper = lower.copy(), upper.copy()
        for i, (_, j) in enumerate(coupled):
            s = self.joint_index[j.coupling[0]]
            lower[s], upper[s] = _follower_limited(coef[i], lower[s], upper[s], j.lower, j.upper, j.name)
        for j in self.joints:  # a linear <mimic> follower bounds its source as well (MuJoCo limits both joints)
            if j.mimic is not None and j.type != "fixed" and j.mimic[1] != 0.0:
                s, (m, o) = self.joint_index[j.mimic[0]], j.mimic[1:]
                a, b = sorted(((j.lower - o) / m, (j.upper - o) / m))
                lower[s], upper[s] = max(lower[s], a), min(upper[s], b)
                if lower[s] > upper[s]:
                    raise ValueError(f"{j.name}: the follower never reaches its range")

        self._origin_np, self._axis_np = (
            np.stack([np.asarray(j.origin, np.float64) for j in self.joints]),
            np.stack([np.asarray(j.axis, np.float64) for j in self.joints]),
        )
        self._src_np, self._mult_np, self._offset_np, self._kind_np = (
            np.asarray(src, np.int64),
            np.asarray(mult, np.float64),
            np.asarray(offs, np.float64),
            np.asarray(kind, np.int64),
        )
        self._parent_list, self._poly_src_np, self._poly_coef_np = (
            [self.link_index[j.parent] for j in self.joints],
            np.asarray([self.joint_index[j.coupling[0]] for _, j in coupled], np.int64),
            coef,
        )
        for bname, arr, bdt in (
            ("_origin", self._origin_np, dtype),
            ("_axis", self._axis_np, dtype),
            ("_src", self._src_np, torch.long),
            ("_mult", self._mult_np, dtype),
            ("_offset", self._offset_np, dtype),
            ("_kind", self._kind_np, torch.long),
            ("_parent", self._parent_list, torch.long),
            ("lower", lower, dtype),
            ("upper", upper, dtype),
            ("_poly_row", self._poly_rows, torch.long),
            ("_poly_src", self._poly_src_np, torch.long),
            ("_poly_coef", coef, dtype),
        ):
            self.register_buffer(bname, torch.as_tensor(arr, dtype=bdt))

    @classmethod
    def from_urdf(
        cls,
        path: str | Path,
        base_link: str | None = None,
        dtype: torch.dtype = torch.float32,
        coupling: Mapping[str, Any] | None = None,
    ) -> "KinematicTree":
        """Parse ``path`` (meshes resolved next to the URDF, see :func:`resolve_mesh_uri`)."""
        coupling, path = dict(coupling or {}), Path(path)
        robot = yourdfpy.URDF.load(
            str(path), load_meshes=False, build_scene_graph=False, build_collision_scene_graph=False
        ).robot
        joints = []
        for j in robot.joints:
            origin, axis = (
                (np.eye(4) if j.origin is None else np.asarray(j.origin, np.float64)),
                (np.array([1.0, 0.0, 0.0]) if j.axis is None else np.asarray(j.axis, np.float64)),
            )
            axis = axis / norm if (norm := np.linalg.norm(axis)) > 0 else axis
            lower, upper = (
                (-np.inf, np.inf)
                if (j.type == "continuous" or j.limit is None)
                else (float(j.limit.lower), float(j.limit.upper))
            )
            mimic, poly = (
                (
                    None
                    if j.mimic is None
                    else (
                        j.mimic.joint,
                        1.0 if j.mimic.multiplier is None else float(j.mimic.multiplier),
                        0.0 if j.mimic.offset is None else float(j.mimic.offset),
                    )
                ),
                None,
            )
            if j.name in coupling:
                if j.type not in _ACTUATED_TYPES:
                    raise ValueError(f"coupled joint {j.name!r} is {j.type}")
                c = coupling.pop(j.name)
                mimic, poly = None, (str(c.source), tuple(float(v) for v in c.polycoef))
            joints.append(JointSpec(j.name, j.type, j.parent, j.child, origin, axis, lower, upper, mimic, poly))
        if coupling:
            raise KeyError(f"coupled joints not in the URDF: {sorted(coupling)}")
        if len(roots := [l.name for l in robot.links if l.name not in {j.child for j in joints}]) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        return cls(
            joints,
            roots[0],
            {l.name: _geometry_specs(l.collisions, path.parent) for l in robot.links},
            {l.name: _geometry_specs(l.visuals, path.parent) for l in robot.links},
            base_link=base_link,
            dtype=dtype,
        )

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def joint_values(self, theta: torch.Tensor) -> torch.Tensor:
        """Per-joint (all joints in ``self.joints`` order) values ``[B, J]``, mimic and coupling resolved."""
        q = theta[:, self._src] * self._mult + self._offset
        if self._poly_rows:
            x, val = theta[:, self._poly_src], self._poly_coef[:, -1].expand(theta.shape[0], len(self._poly_rows))
            for k in range(self._poly_coef.shape[1] - 2, -1, -1):
                val = val * x + self._poly_coef[:, k]
            q = q.index_copy(1, self._poly_row, val)
        return q

    def local_transforms(self, theta: torch.Tensor) -> torch.Tensor:
        """Parent-to-child transforms ``[B, J, 4, 4]`` of every joint."""
        qj = self.joint_values(theta)
        motion = torch.zeros(*qj.shape, 4, 4, dtype=qj.dtype, device=qj.device)
        motion[..., :3, :3] = axis_angle_to_matrix(self._axis * (qj * (self._kind == 1).to(qj.dtype))[..., None])
        motion[..., :3, 3], motion[..., 3, 3] = self._axis * (qj * (self._kind == 2).to(qj.dtype))[..., None], 1.0
        return self._origin @ motion

    def forward(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> torch.Tensor:
        """Link poses ``[B, L, 4, 4]`` in the frame given by ``base_T``."""
        local, B = self.local_transforms(theta), theta.shape[0]
        poses = [torch.eye(4, dtype=theta.dtype, device=theta.device).expand(B, 4, 4)]
        for k, p in enumerate(self._parent_list):
            poses.append(poses[p] @ local[:, k])
        out = torch.stack(poses, dim=1)
        if self.base_link != self.root_link:
            out = invert_transform(out[:, self.link_index[self.base_link]])[:, None] @ out
        return base_T.expand(B, 4, 4)[:, None] @ out if base_T is not None else out

    def forward_dict(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` but as ``{link name: [B, 4, 4]}``."""
        out = self.forward(theta, base_T)
        return {name: out[:, i] for i, name in enumerate(self.link_names)}

    def forward_numpy(self, theta: np.ndarray, base_T: np.ndarray | None = None) -> np.ndarray:
        """NumPy :meth:`forward`: link poses ``(B, L, 4, 4)`` for actuated angles ``theta`` ``(B, A)`` and an optional
        base transform.
        """
        th = np.asarray(theta, np.float64)
        q = th[:, self._src_np] * self._mult_np + self._offset_np
        if self._poly_rows:
            x = th[:, self._poly_src_np]
            val = np.broadcast_to(self._poly_coef_np[:, -1], x.shape).copy()
            for k in range(self._poly_coef_np.shape[1] - 2, -1, -1):
                val = val * x + self._poly_coef_np[:, k]
            q[:, self._poly_rows] = val
        B, J = q.shape
        motion = np.zeros((B, J, 4, 4), np.float64)
        motion[..., :3, :3] = aa_to_matrix_np(self._axis_np * (q * (self._kind_np == 1))[..., None])
        motion[..., :3, 3], motion[..., 3, 3] = self._axis_np * (q * (self._kind_np == 2))[..., None], 1.0
        local, poses = self._origin_np @ motion, [np.broadcast_to(np.eye(4), (B, 4, 4)).copy()]
        for k, p in enumerate(self._parent_list):
            poses.append(poses[p] @ local[:, k])
        out = np.stack(poses, axis=1)
        if self.base_link != self.root_link:
            Tb = out[:, self.link_index[self.base_link]]
            RbT, inv = np.swapaxes(Tb[:, :3, :3], -1, -2), np.zeros((B, 4, 4), np.float64)
            inv[:, :3, :3], inv[:, :3, 3], inv[:, 3, 3] = RbT, -np.einsum("bij,bj->bi", RbT, Tb[:, :3, 3]), 1.0
            out = inv[:, None] @ out
        return np.broadcast_to(np.asarray(base_T, np.float64), (B, 4, 4))[:, None] @ out if base_T is not None else out


__all__ = ["GeometrySpec", "JointSpec", "KinematicTree", "aa_to_matrix_np", "resolve_mesh_uri"]
