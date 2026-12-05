"""Batched URDF forward kinematics in torch.

The URDF is parsed once (with ``yourdfpy``, meshes are not loaded) into fixed joint
tensors; :meth:`KinematicTree.forward` then evaluates all link poses for a batch of joint
configurations with one vectorized local-transform computation and one matrix product per
joint. Supports revolute, continuous, prismatic and fixed joints, URDF mimic joints, and passive
joints coupled to an actuated one by a polynomial (``coupling``, e.g. a vendor MJCF's
``equality/joint``), which replaces the joint's URDF mimic.
"""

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


@dataclass(frozen=True)
class GeometrySpec:
    """One visual or collision element of a link (link-frame ``origin``)."""

    kind: str  # "mesh", "box", "cylinder" or "sphere"
    origin: np.ndarray  # [4, 4]
    mesh_path: Path | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    size: tuple[float, ...] = ()  # box extents, (radius, length) or (radius,)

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
    origin: np.ndarray  # [4, 4]
    axis: np.ndarray  # [3], unit
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None = None  # (source joint, multiplier, offset)
    # (source joint, polycoef): value = sum_k polycoef[k] * source**k; set instead of ``mimic``
    coupling: tuple[str, tuple[float, ...]] | None = None


def resolve_mesh_uri(uri: str, urdf_dir: Path) -> Path:
    """Resolve a URDF mesh URI against the URDF's directory.

    ``package://<pkg>/<rel>`` resolves to ``urdf_dir/<rel>`` (the package root is taken to be
    the URDF folder, which is how robot description packages ship their meshes), with a
    fallback to ``urdf_dir/meshes/<basename>``; ``file://`` and relative paths resolve
    against ``urdf_dir``.
    """
    if uri.startswith("package://"):
        rel = Path(uri[len("package://") :])
        rel = Path(*rel.parts[1:]) if len(rel.parts) > 1 else rel
    elif uri.startswith("file://"):
        rel = Path(uri[len("file://") :])
    else:
        rel = Path(uri)
    # ASSUMPTION: package roots are not resolved through ROS; the package root is the URDF
    # folder, with a flat urdf_dir/meshes/<basename> fallback.
    for candidate in (urdf_dir / rel, urdf_dir / "meshes" / rel.name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"mesh {uri!r} not found next to the URDF")


def _geometry_specs(elements: list, urdf_dir: Path) -> list[GeometrySpec]:
    specs = []
    for el in elements:
        origin = np.eye(4) if el.origin is None else np.asarray(el.origin, dtype=np.float64)
        g = el.geometry
        if g.mesh is not None:
            scale = np.ones(3) if g.mesh.scale is None else np.broadcast_to(np.asarray(g.mesh.scale, float), 3).copy()
            specs.append(GeometrySpec("mesh", origin, resolve_mesh_uri(g.mesh.filename, urdf_dir), scale))
        elif g.box is not None:
            specs.append(GeometrySpec("box", origin, size=tuple(float(s) for s in g.box.size)))
        elif g.cylinder is not None:
            specs.append(GeometrySpec("cylinder", origin, size=(float(g.cylinder.radius), float(g.cylinder.length))))
        elif g.sphere is not None:
            specs.append(GeometrySpec("sphere", origin, size=(float(g.sphere.radius),)))
    return specs


class KinematicTree(torch.nn.Module):
    """Forward kinematics of a URDF tree.

    Attributes:
        joint_names: actuated (non-fixed, non-mimic, uncoupled) joints in URDF order; the columns
            of ``theta`` in :meth:`forward`.
        lower, upper: ``[N]`` joint limits (``-inf / inf`` for continuous joints). A source of a
            polynomial coupling is limited further so that its follower stays within its own
            limits (MuJoCo limits both joints); ``declared_lower / declared_upper`` keep the URDF's.
        link_names: all links, root first, in a parent-before-child order; the link axis of
            the output of :meth:`forward`.
        link_index: link name -> position in ``link_names``.
        joints: all joints (``JointSpec``) in parent-before-child order.
        collision, visual: link name -> list of ``GeometrySpec``.
        root_link, base_link: the URDF root and the link whose frame is the output frame.
    """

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
        self.root_link = root_link
        self.base_link = base_link or root_link
        self.collision = collision
        self.visual = visual

        children: dict[str, list[JointSpec]] = {}
        for j in joints:
            children.setdefault(j.parent, []).append(j)
        # Breadth-first from the root: parents precede children, siblings keep URDF order.
        self.joints: list[JointSpec] = []
        frontier = [root_link]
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
                continue
            if j.coupling is not None:  # value set by the polynomial in joint_values
                src.append(self.joint_index[j.coupling[0]]), mult.append(0.0), offs.append(0.0)
            elif j.mimic is None:
                src.append(self.joint_index[j.name]), mult.append(1.0), offs.append(0.0)
            else:
                src.append(self.joint_index[j.mimic[0]]), mult.append(j.mimic[1]), offs.append(j.mimic[2])
            kind.append(2 if j.type == "prismatic" else 1)
        coupled = [(k, j) for k, j in enumerate(self.joints) if j.coupling is not None]
        self._poly_rows = [k for k, _ in coupled]  # positions in self.joints (empty: no polynomial)
        coef = np.zeros((len(coupled), 5))
        for i, (_, j) in enumerate(coupled):
            coef[i, : len(j.coupling[1])] = j.coupling[1]
        lower = np.asarray([j.lower for j in actuated], np.float64)
        upper = np.asarray([j.upper for j in actuated], np.float64)
        self.declared_lower, self.declared_upper = lower.copy(), upper.copy()
        for i, (_, j) in enumerate(coupled):
            s = self.joint_index[j.coupling[0]]
            lower[s], upper[s] = _follower_limited(coef[i], lower[s], upper[s], j.lower, j.upper, j.name)
        self.register_buffer("_origin", torch.as_tensor(np.stack([j.origin for j in self.joints]), dtype=dtype))
        self.register_buffer("_axis", torch.as_tensor(np.stack([j.axis for j in self.joints]), dtype=dtype))
        self.register_buffer("_src", torch.as_tensor(src, dtype=torch.long))
        self.register_buffer("_mult", torch.as_tensor(mult, dtype=dtype))
        self.register_buffer("_offset", torch.as_tensor(offs, dtype=dtype))
        self.register_buffer("_kind", torch.as_tensor(kind, dtype=torch.long))
        self.register_buffer("_parent", torch.as_tensor([self.link_index[j.parent] for j in self.joints]))
        self.register_buffer("lower", torch.as_tensor(lower, dtype=dtype))
        self.register_buffer("upper", torch.as_tensor(upper, dtype=dtype))
        self.register_buffer("_poly_row", torch.as_tensor(self._poly_rows, dtype=torch.long))
        self.register_buffer("_poly_src", torch.as_tensor([self.joint_index[j.coupling[0]] for _, j in coupled],
                                                          dtype=torch.long))
        self.register_buffer("_poly_coef", torch.as_tensor(coef, dtype=dtype))

    @classmethod
    def from_urdf(
        cls, path: str | Path, base_link: str | None = None, dtype: torch.dtype = torch.float32,
        coupling: Mapping[str, Any] | None = None,
    ) -> "KinematicTree":
        """Parse ``path`` (meshes resolved next to the URDF, see :func:`resolve_mesh_uri`).

        ``coupling``: {joint: object with ``source`` and ``polycoef``} (``RobotConfig.joint_coupling``);
        each named joint follows its source by the polynomial instead of its URDF ``<mimic>``.
        """
        coupling = dict(coupling or {})
        path = Path(path)
        urdf = yourdfpy.URDF.load(
            str(path), load_meshes=False, build_scene_graph=False, build_collision_scene_graph=False
        )
        robot = urdf.robot
        joints = []
        for j in robot.joints:
            origin = np.eye(4) if j.origin is None else np.asarray(j.origin, dtype=np.float64)
            axis = np.array([1.0, 0.0, 0.0]) if j.axis is None else np.asarray(j.axis, dtype=np.float64)
            norm = np.linalg.norm(axis)
            axis = axis / norm if norm > 0 else axis
            if j.type == "continuous" or j.limit is None:
                lower, upper = -np.inf, np.inf
            else:
                lower, upper = float(j.limit.lower), float(j.limit.upper)
            mimic = None
            if j.mimic is not None:
                mult = 1.0 if j.mimic.multiplier is None else float(j.mimic.multiplier)
                offset = 0.0 if j.mimic.offset is None else float(j.mimic.offset)
                mimic = (j.mimic.joint, mult, offset)
            poly = None
            if j.name in coupling:
                c = coupling.pop(j.name)
                if j.type not in _ACTUATED_TYPES:
                    raise ValueError(f"coupled joint {j.name!r} is {j.type}")
                mimic, poly = None, (str(c.source), tuple(float(v) for v in c.polycoef))
            joints.append(JointSpec(j.name, j.type, j.parent, j.child, origin, axis, lower, upper, mimic, poly))
        if coupling:
            raise KeyError(f"coupled joints not in the URDF: {sorted(coupling)}")
        child_links = {j.child for j in joints}
        roots = [l.name for l in robot.links if l.name not in child_links]
        if len(roots) != 1:
            raise ValueError(f"expected one root link, found {roots}")
        urdf_dir = path.parent
        collision = {l.name: _geometry_specs(l.collisions, urdf_dir) for l in robot.links}
        visual = {l.name: _geometry_specs(l.visuals, urdf_dir) for l in robot.links}
        return cls(joints, roots[0], collision, visual, base_link=base_link, dtype=dtype)

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def joint_values(self, theta: torch.Tensor) -> torch.Tensor:
        """Per-joint (all joints in ``self.joints`` order) values ``[B, J]``, mimic and coupling resolved."""
        q = theta[:, self._src] * self._mult + self._offset
        if self._poly_rows:
            x = theta[:, self._poly_src]
            val = self._poly_coef[:, -1].expand_as(x)
            for k in range(self._poly_coef.shape[1] - 2, -1, -1):  # Horner
                val = val * x + self._poly_coef[:, k]
            q = q.index_copy(1, self._poly_row, val)
        return q

    def local_transforms(self, theta: torch.Tensor) -> torch.Tensor:
        """Parent-to-child transforms ``[B, J, 4, 4]`` of every joint."""
        qj = self.joint_values(theta)
        B, J = qj.shape
        revolute = (self._kind == 1).to(qj.dtype)
        prismatic = (self._kind == 2).to(qj.dtype)
        motion = torch.zeros(B, J, 4, 4, dtype=qj.dtype, device=qj.device)
        motion[..., :3, :3] = axis_angle_to_matrix(self._axis * (qj * revolute)[..., None])
        motion[..., :3, 3] = self._axis * (qj * prismatic)[..., None]
        motion[..., 3, 3] = 1.0
        return self._origin @ motion

    def forward(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> torch.Tensor:
        """Link poses ``[B, L, 4, 4]`` in the frame given by ``base_T``.

        Args:
            theta: ``[B, N]`` actuated joint values (``joint_names`` order).
            base_T: optional ``[B, 4, 4]`` (or ``[4, 4]``) world pose of ``base_link``;
                identity if omitted, i.e. poses are expressed in the ``base_link`` frame.
        """
        local = self.local_transforms(theta)
        B = theta.shape[0]
        eye = torch.eye(4, dtype=theta.dtype, device=theta.device).expand(B, 4, 4)
        poses = [eye]
        parent = self._parent.tolist()
        for k in range(local.shape[1]):
            poses.append(poses[parent[k]] @ local[:, k])
        out = torch.stack(poses, dim=1)
        if self.base_link != self.root_link:
            out = invert_transform(out[:, self.link_index[self.base_link]])[:, None] @ out
        if base_T is not None:
            out = base_T.expand(B, 4, 4)[:, None] @ out
        return out

    def forward_dict(self, theta: torch.Tensor, base_T: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Same as :meth:`forward` but as ``{link name: [B, 4, 4]}``."""
        out = self.forward(theta, base_T)
        return {name: out[:, i] for i, name in enumerate(self.link_names)}


def _follower_limited(coef: np.ndarray, lo: float, hi: float, f_lo: float, f_hi: float,
                      name: str) -> tuple[float, float]:
    """The part of a source's range ``[lo, hi]`` where its polynomial follower stays within
    ``[f_lo, f_hi]``; needs the polynomial increasing on ``[lo, hi]``."""
    if not (np.isfinite(f_lo) or np.isfinite(f_hi)):
        return lo, hi
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise NotImplementedError(f"{name}: a limited follower needs a limited source")
    p = lambda x: np.polynomial.polynomial.polyval(x, coef)  # noqa: E731
    grid = np.linspace(lo, hi, 1001)
    if not np.all(np.diff(p(grid)) > 0.0):
        raise NotImplementedError(f"{name}: the coupling polynomial must increase over its source's range")

    def solve(target: float) -> float:
        a, b = lo, hi
        for _ in range(200):
            m = 0.5 * (a + b)
            a, b = (m, b) if p(m) < target else (a, m)
        return 0.5 * (a + b)

    if p(hi) < f_lo or p(lo) > f_hi:
        raise ValueError(f"{name}: the follower never reaches its range")
    new_lo = solve(f_lo) if p(lo) < f_lo else lo
    new_hi = solve(f_hi) if p(hi) > f_hi else hi
    return float(new_lo), float(new_hi)


__all__ = ["GeometrySpec", "JointSpec", "KinematicTree", "resolve_mesh_uri"]
