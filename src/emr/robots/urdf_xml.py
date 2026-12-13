"""Lightweight pure-NumPy URDF XML kinematics parser (zero torch / trimesh / yourdfpy)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emr.geometry import so3

_ACTUATED_TYPES = ("revolute", "continuous", "prismatic")


def aa_to_matrix_np(v: np.ndarray) -> np.ndarray:
    """Rotation matrices of axis-angle vectors ``(..., 3)`` (Rodrigues, with a series near zero)."""
    return so3.rodrigues(v)


def _rpy_to_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _origin_matrix(el: ET.Element | None) -> np.ndarray:
    tf = np.eye(4, dtype=np.float64)
    if el is None:
        return tf
    if (xyz := el.attrib.get("xyz")) is not None:
        tf[:3, 3] = [float(x) for x in xyz.split()]
    if (rpy := el.attrib.get("rpy")) is not None:
        vals = [float(x) for x in rpy.split()]
        tf[:3, :3] = _rpy_to_matrix((vals[0], vals[1], vals[2]))
    return tf


@dataclass(frozen=True)
class GeometrySpec:
    """One visual or collision element of a link (link-frame ``origin``)."""

    kind: str
    origin: np.ndarray
    mesh_path: Path | None = None
    scale: np.ndarray = field(default_factory=lambda: np.ones(3))
    size: tuple[float, ...] = ()

    def load(self) -> Any:
        """Return the geometry as a trimesh.Trimesh in the link frame."""
        import trimesh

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


def _geometry_specs_xml(elements: list[ET.Element], urdf_dir: Path) -> list[GeometrySpec]:
    specs: list[GeometrySpec] = []
    for el in elements:
        geom = el.find("geometry")
        if geom is None:
            continue
        origin = _origin_matrix(el.find("origin"))
        if (m := geom.find("mesh")) is not None:
            sc_raw = m.attrib.get("scale")
            scale = (
                np.ones(3, dtype=np.float64)
                if sc_raw is None
                else np.broadcast_to(np.asarray([float(x) for x in sc_raw.split()], np.float64), 3).copy()
            )
            specs.append(GeometrySpec("mesh", origin, resolve_mesh_uri(m.attrib["filename"], urdf_dir), scale))
        elif (b := geom.find("box")) is not None:
            specs.append(GeometrySpec("box", origin, size=tuple(float(s) for s in b.attrib["size"].split())))
        elif (c := geom.find("cylinder")) is not None:
            specs.append(
                GeometrySpec("cylinder", origin, size=(float(c.attrib["radius"]), float(c.attrib["length"])))
            )
        elif (s := geom.find("sphere")) is not None:
            specs.append(GeometrySpec("sphere", origin, size=(float(s.attrib["radius"]),)))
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


def parse_urdf_xml(
    path: str | Path, coupling: Mapping[str, Any] | None = None
) -> tuple[list[JointSpec], str, dict[str, list[GeometrySpec]], dict[str, list[GeometrySpec]]]:
    """Parse URDF links and joints with stdlib XML (no yourdfpy/trimesh/torch)."""
    coupling_map, path = dict(coupling or {}), Path(path)
    root = ET.parse(path).getroot()
    links = root.findall("link")
    joints: list[JointSpec] = []
    for j in root.findall("joint"):
        jname, jtype = j.attrib["name"], j.attrib["type"]
        parent = j.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = j.find("child").attrib["link"]  # type: ignore[union-attr]
        origin = _origin_matrix(j.find("origin"))
        ax_el = j.find("axis")
        axis = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if ax_el is None or "xyz" not in ax_el.attrib
            else np.asarray([float(x) for x in ax_el.attrib["xyz"].split()], dtype=np.float64)
        )
        if (norm := float(np.linalg.norm(axis))) > 0.0:
            axis = axis / norm
        lim = j.find("limit")
        if jtype == "continuous" or lim is None:
            lower, upper = -np.inf, np.inf
        else:
            lower = float(lim.attrib.get("lower", "0.0"))
            upper = float(lim.attrib.get("upper", "0.0"))
        mim_el = j.find("mimic")
        mimic: tuple[str, float, float] | None = (
            None
            if mim_el is None
            else (
                mim_el.attrib["joint"],
                float(mim_el.attrib.get("multiplier", "1.0")),
                float(mim_el.attrib.get("offset", "0.0")),
            )
        )
        poly: tuple[str, tuple[float, ...]] | None = None
        if jname in coupling_map:
            if jtype not in _ACTUATED_TYPES:
                raise ValueError(f"coupled joint {jname!r} is {jtype}")
            c = coupling_map.pop(jname)
            mimic, poly = None, (str(c.source), tuple(float(v) for v in c.polycoef))
        joints.append(JointSpec(jname, jtype, parent, child, origin, axis, lower, upper, mimic, poly))
    if coupling_map:
        raise KeyError(f"coupled joints not in the URDF: {sorted(coupling_map)}")
    children_set = {j.child for j in joints}
    roots = [el.attrib["name"] for el in links if el.attrib["name"] not in children_set]
    if len(roots) != 1:
        raise ValueError(f"expected one root link, found {roots}")
    collision = {el.attrib["name"]: _geometry_specs_xml(el.findall("collision"), path.parent) for el in links}
    visual = {el.attrib["name"]: _geometry_specs_xml(el.findall("visual"), path.parent) for el in links}
    return joints, roots[0], collision, visual


class URDFKinematics:
    """Pure-NumPy URDF forward kinematics (shared base of :class:`KinematicTree` and teleop)."""

    def __init__(
        self,
        joints: list[JointSpec],
        root_link: str,
        collision: dict[str, list[GeometrySpec]],
        visual: dict[str, list[GeometrySpec]],
        base_link: str | None = None,
    ) -> None:
        self.root_link, self.base_link, self.collision, self.visual = (
            root_link,
            (base_link or root_link),
            collision,
            visual,
        )
        children: dict[str, list[JointSpec]] = {}
        for j in joints:
            children.setdefault(j.parent, []).append(j)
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
        lower = np.asarray([j.lower for j in actuated], np.float64)
        upper = np.asarray([j.upper for j in actuated], np.float64)
        self.declared_lower, self.declared_upper = lower.copy(), upper.copy()
        for i, (_, j) in enumerate(coupled):
            s = self.joint_index[j.coupling[0]]
            lower[s], upper[s] = _follower_limited(coef[i], lower[s], upper[s], j.lower, j.upper, j.name)
        for j in self.joints:
            if j.mimic is not None and j.type != "fixed" and j.mimic[1] != 0.0:
                s, (m, o) = self.joint_index[j.mimic[0]], j.mimic[1:]
                a, b = sorted(((j.lower - o) / m, (j.upper - o) / m))
                lower[s], upper[s] = max(lower[s], a), min(upper[s], b)
                if lower[s] > upper[s]:
                    raise ValueError(f"{j.name}: the follower never reaches its range")

        self.lower_np, self.upper_np = lower, upper
        self._origin_np = np.stack([np.asarray(j.origin, np.float64) for j in self.joints])
        self._axis_np = np.stack([np.asarray(j.axis, np.float64) for j in self.joints])
        self._src_np = np.asarray(src, np.int64)
        self._mult_np = np.asarray(mult, np.float64)
        self._offset_np = np.asarray(offs, np.float64)
        self._kind_np = np.asarray(kind, np.int64)
        self._parent_list = [self.link_index[j.parent] for j in self.joints]
        self._poly_src_np = np.asarray([self.joint_index[j.coupling[0]] for _, j in coupled], np.int64)
        self._poly_coef_np = coef

    @classmethod
    def from_urdf(
        cls, path: str | Path, base_link: str | None = None, coupling: Mapping[str, Any] | None = None
    ) -> URDFKinematics:
        joints, root_link, collision, visual = parse_urdf_xml(path, coupling=coupling)
        return cls(joints, root_link, collision, visual, base_link=base_link)

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def forward_numpy(self, theta: np.ndarray, base_T: np.ndarray | None = None) -> np.ndarray:
        """NumPy forward kinematics: link poses ``(B, L, 4, 4)`` for actuated angles ``theta`` ``(B, A)``."""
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


__all__ = [
    "GeometrySpec",
    "JointSpec",
    "URDFKinematics",
    "aa_to_matrix_np",
    "parse_urdf_xml",
    "resolve_mesh_uri",
]
