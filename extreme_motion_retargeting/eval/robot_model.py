"""MuJoCo model of a humanoid for evaluation and sphere fitting (needs the optional ``eval`` extra).

The evaluation scores every retargeted trajectory on one MuJoCo model per robot, built from the
robot config's ``evaluation.model`` (relative to the assets root):

* an MJCF is used as is (Unitree G1: ``g1_29dof_rev_1_0.xml`` of unitree_ros, identical to the one
  frax ships apart from its mesh directory);
* a URDF is compiled by MuJoCo (fixed links fused into their parent, mesh collision geoms become
  their convex hulls) and gets a free joint on the root link (Unitree H2: ``H2.urdf``; the loop
  MJCF ``H2_loop.xml`` adds closed-chain ankle / knee / waist linkages that ``mj_kinematics``
  cannot close).

A floor plane at z = 0 is added when the model has none. The visual geoms are kept (a URDF is
compiled with ``discardvisual`` off; they do not collide unless selected below), so the model also
serves the renderer (:mod:`extreme_motion_retargeting.vis.robot`).

Evaluation geometry (``evaluation.geometry`` of the robot config, :data:`GEOMETRY_MODES`):

* ``"collision"``: the collision geoms only (the collision-geometry protocol, "the benchmark" below);
* ``"visual_supplement"``: the collision geoms plus the visual meshes of the links whose collision
  geometry is missing (H2: hip pitch, ankle roll, waist, head pitch and wrist roll / pitch links;
  G1: the waist links) or only spheres (G1's feet, 4 sole spheres of 5 mm; H2's hip roll links),
  plus the visual meshes of the links listed in ``evaluation.supplement_links`` whatever their
  collision geometry (LimX Oli's feet, whose only collision geom is a 2 cm sole box under the foot).
  The selected visual meshes collide as their convex hulls like every MuJoCo mesh.

The sole points (``evaluation.foot_geometry``, :data:`FOOT_GEOMETRY_MODES`): ``"auto"`` takes the
foot's visual meshes when its collision geometry is only spheres (G1: the foot mesh instead of the
4 sole spheres) and its collision geoms otherwise (H2: the foot mesh); ``"collision"`` and
``"visual"`` force one or the other.

:class:`MjRobotModel` provides batch forward kinematics (keypoints, pelvis rotations), the lowest
sole points, floor penetration of the other geoms and self-penetration with the benchmark's filter
(MuJoCo's parent-child exclusion, body pairs at most ``tree_distance`` joints apart, pairs in
contact at the zero pose), each on the evaluation geometry and again on the collision geoms alone
with their own sole points (``bench_*`` fields of :class:`RobotTrajectory`). "The benchmark" in this
module is this collision-geometry protocol of EMR's locomotion evaluation
(``docs/benchmarks/locomotion.md``). :func:`collision_parts` exports each link's evaluation geometry in its
link frame for :mod:`extreme_motion_retargeting.geometry.sphere_fit`.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import numpy as np

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.geometry.sphere_fit import CapsulePart, HullPart, Part, SpherePart, box_vertices, \
    cylinder_vertices
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig


def _mujoco():
    try:
        import mujoco
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the MuJoCo evaluation model needs the optional 'eval' extra "
                          "(uv sync --extra eval)") from exc
    return mujoco


def evaluation_model_path(config: HumanoidConfig) -> Path:
    """Path of a humanoid's evaluation model: the config's ``evaluation.model``, else its MJCF, else its URDF."""
    rel = config.evaluation.get("model") or config.mjcf or config.urdf
    return paths.ASSETS_DIR / rel


GEOMETRY_MODES: tuple[str, ...] = ("collision", "visual_supplement")
FOOT_GEOMETRY_MODES: tuple[str, ...] = ("auto", "collision", "visual")
VISUAL_TAG = "emr_visual_"  # name given to unnamed visual geoms so that they can be found after compiling


@dataclass(frozen=True)
class EvalGeoms:
    """Geom ids of a compiled evaluation model.

    Attributes:
        collision: the source model's collision geoms (the benchmark's evaluation geometry).
        visual: the source model's visual geoms (``contype = conaffinity = 0``).
        supplement: visual meshes switched on for collision by ``evaluation.geometry``.
    """

    collision: tuple[int, ...]
    visual: tuple[int, ...]
    supplement: tuple[int, ...]

    @property
    def evaluation(self) -> tuple[int, ...]:
        return tuple(sorted(self.collision + self.supplement))


def _is_collision(m: Any, g: int) -> bool:
    import mujoco

    return bool(m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE


def supplement_geoms(m: Any, visual: Sequence[int], geometry: str, links: Sequence[str] = ()) -> list[int]:
    """Visual meshes of a compiled model that ``geometry`` adds to the collision geoms (see the
    module docstring): those of the links without collision geometry or with only spheres, and those
    of ``links`` (``evaluation.supplement_links``) in any case. A visual mesh that is also a collision
    geom of its body is never added."""
    import mujoco

    if geometry not in GEOMETRY_MODES:
        raise ValueError(f"evaluation geometry must be one of {GEOMETRY_MODES}, got {geometry!r}")
    unknown = set(links) - {m.body(b).name for b in range(m.nbody)}
    if unknown:
        raise ValueError(f"supplement links {sorted(unknown)} are not bodies of the model")
    if geometry == "collision":
        return []
    out = []
    for b in sorted({int(m.geom_bodyid[g]) for g in visual}):
        col = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and _is_collision(m, g)]
        col_meshes = {int(m.geom_dataid[g]) for g in col if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
        vis = [g for g in visual if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
               and int(m.geom_dataid[g]) not in col_meshes]
        only_spheres = all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE for g in col)  # also true if none
        if only_spheres or m.body(b).name in links:
            out += vis
    return sorted(out)


def _spec(config: HumanoidConfig) -> tuple[Any, Path | None]:
    mujoco = _mujoco()
    if config.evaluation.get("builder") == "humanoid_with_hands":  # built in memory (robots/hoi_robot.py)
        from extreme_motion_retargeting.robots.hoi_robot import build_mj_spec

        spec, path = build_mj_spec(config.evaluation["hoi_config"]), None
    else:
        path = evaluation_model_path(config)
        if not path.is_file():
            raise FileNotFoundError(f"evaluation model not found: {paths.show_path(path)} (scripts/setup/fetch_assets.py)")
        if path.suffix.lower() == ".urdf":
            urdf_root = ET.parse(path).getroot()
            mj = urdf_root.find("mujoco")
            comp = mj.find("compiler") if mj is not None else None
            if comp is not None and comp.get("discardvisual", "").lower() == "false":
                spec = mujoco.MjSpec.from_file(str(path))  # transient absolute path for MuJoCo's parser, never stored
                spec.meshdir = ""  # URDF mesh file names already include their directory
            else:
                # MuJoCo's URDF parser defaults to discardvisual=true before MjSpec returns; inject
                # discardvisual=false in memory so visual geoms are preserved for rendering without
                # modifying the upstream URDF file.
                if mj is None:
                    mj = ET.SubElement(urdf_root, "mujoco")
                if comp is None:
                    comp = ET.SubElement(mj, "compiler")
                comp.set("discardvisual", "false")
                comp.attrib.setdefault("strippath", "false")
                spec = mujoco.MjSpec.from_string(ET.tostring(urdf_root, encoding="unicode"))
                spec.meshdir = str(path.parent)
            spec.compiler.discardvisual = False  # visual geoms are kept (contype = conaffinity = 0)
        else:
            spec = mujoco.MjSpec.from_file(str(path))  # transient absolute path for MuJoCo's parser, never stored
    root = spec.body(config.root_link)
    if root is None:
        raise ValueError(f"{config.name}: the evaluation model has no body {config.root_link!r}")
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints):
        root.add_freejoint()
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.worldbody.geoms):
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    return spec, path


def _compile(spec: Any) -> Any:
    from extreme_motion_retargeting.robots.hoi_robot import compile_spec

    return compile_spec(spec)


def compile_eval_model(config: HumanoidConfig, geometry: str | None = None) -> tuple[Any, EvalGeoms]:
    """Compiled ``mujoco.MjModel`` of a robot config's evaluation model with its visual geoms and
    the geom sets of :class:`EvalGeoms`; ``geometry`` defaults to the config's
    ``evaluation.geometry`` (else ``"collision"``)."""
    mujoco = _mujoco()
    geometry = geometry or config.evaluation.get("geometry", "collision")
    spec, _ = _spec(config)
    used = {g.name for g in spec.geoms if g.name}
    visual_names = set()
    for k, g in enumerate(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE or g.contype or g.conaffinity:
            continue
        if not g.name:
            name = f"{VISUAL_TAG}{k}"
            while name in used:
                name += "_"
            g.name = name
            used.add(name)
        visual_names.add(g.name)
    m = _compile(spec)

    def ids(names: set[str]) -> list[int]:
        return [g for g in range(m.ngeom) if m.geom(g).name in names]

    supplement = supplement_geoms(m, ids(visual_names), geometry, config.evaluation.get("supplement_links", ()))
    if supplement:
        chosen = {m.geom(g).name for g in supplement}
        for g in spec.geoms:
            if g.name in chosen:
                g.contype, g.conaffinity = 1, 1
        m = _compile(spec)
        supplement = ids(chosen)
    visual = ids(visual_names)
    collision = [g for g in range(m.ngeom) if _is_collision(m, g) and g not in set(supplement)]
    return m, EvalGeoms(tuple(collision), tuple(visual), tuple(supplement))


def build_mj_model(config: HumanoidConfig, geometry: str | None = None) -> Any:
    """Compiled ``mujoco.MjModel`` of a robot config's evaluation model (module docstring)."""
    return compile_eval_model(config, geometry)[0]


def velocity_limits_from_urdf(path: Path, joint_names: tuple[str, ...]) -> np.ndarray:
    """``[n]`` joint velocity limits (rad/s) from URDF ``<limit velocity=...>`` (inf when missing).

    A non-positive (or NaN) velocity counts as missing: vendor URDFs write ``velocity="0"``
    for "not given" (the Unitree Dex5-1 ``Roll_41R`` / ``Roll_51R``), not for "must not move".
    """
    root = ET.parse(path).getroot()
    vel = {}
    for j in root.iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity") is not None:
            v = float(lim.get("velocity"))
            if v > 0:  # False for 0, negative and NaN
                vel[j.get("name")] = v
    return np.array([vel.get(n, np.inf) for n in joint_names], dtype=np.float64)


@dataclass
class RobotTrajectory:
    """Kinematics and contacts of one trajectory on the evaluation model (``T`` frames).

    Attributes:
        keypoints: name -> ``[T, 3]`` body-frame origins.
        pelvis_rot: ``[T, 3, 3]`` root link rotations.
        foot_points: ``[T, 2, P, 3]`` sole points of the left / right foot on the evaluation's
            foot geometry (sphere centers, hull vertices; NaN padded).
        foot_radius: ``[2, P]`` radius of each sole point (0 for hull vertices).
        floor_pen_body: ``[T]`` deepest floor penetration of the evaluation geoms of the other
            links (m, >= 0).
        self_pen: ``[T]`` deepest filtered self-penetration of the evaluation geoms (m, >= 0).
        self_pairs: (body, body) -> frames in self-penetration.
        bench_*: the same on the benchmark's geometry (collision geoms only, the benchmark's sole
            points: sole spheres when the foot has them); equal to the above when the evaluation
            geometry is ``"collision"``.
    """

    keypoints: dict[str, np.ndarray]
    pelvis_rot: np.ndarray
    foot_points: np.ndarray
    foot_radius: np.ndarray
    floor_pen_body: np.ndarray
    self_pen: np.ndarray
    self_pairs: dict[tuple[str, str], int]
    bench_foot_points: np.ndarray | None = None
    bench_foot_radius: np.ndarray | None = None
    bench_floor_pen_body: np.ndarray | None = None
    bench_self_pen: np.ndarray | None = None
    bench_self_pairs: dict[tuple[str, str], int] | None = None


@dataclass
class _SolePoints:
    geoms: list[list[int]]  # per foot
    local: np.ndarray  # [2, P, 3] in the geom frames
    owner: np.ndarray  # [2, P] geom id, -1 = padding
    radius: np.ndarray  # [2, P]

    @property
    def geom_set(self) -> set[int]:
        return {g for gs in self.geoms for g in gs}


class MjRobotModel:
    """Evaluation model of a humanoid config (see the module docstring).

    Args:
        config: the robot config (registry name, path or parsed).
        tree_distance: self-collision filter, body pairs at most this many joints apart are not
            scored (benchmark: 2).
        geometry: evaluation geometry (:data:`GEOMETRY_MODES`; default the config's
            ``evaluation.geometry``, else ``"collision"``).
        foot_geometry: sole points (:data:`FOOT_GEOMETRY_MODES`; default the config's
            ``evaluation.foot_geometry``, else ``"auto"``).
    """

    def __init__(self, config: HumanoidConfig | str, tree_distance: int | None = None, geometry: str | None = None,
                 foot_geometry: str | None = None) -> None:
        mujoco = _mujoco()
        self.mujoco = mujoco
        self.config = config if isinstance(config, HumanoidConfig) else HumanoidConfig.load(config)
        ev = self.config.evaluation
        self.geometry = geometry or ev.get("geometry", "collision")
        self.foot_geometry = foot_geometry or ev.get("foot_geometry", "auto")
        if self.foot_geometry not in FOOT_GEOMETRY_MODES:
            raise ValueError(f"foot geometry must be one of {FOOT_GEOMETRY_MODES}, got {self.foot_geometry!r}")
        self.model, self.geoms = compile_eval_model(self.config, self.geometry)
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.joint_names = self.config.joint_names
        self.qpos_adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.joint_names])
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.free_adr = int(m.jnt_qposadr[free[0]])
        self.limits = np.array([m.jnt_range[m.joint(n).id] for n in self.joint_names], dtype=np.float64)
        self.vel_limits = velocity_limits_from_urdf(self.config.urdf_path, self.joint_names)
        # A keypoint is a body name (its frame origin) or {"body": name, "offset": [x, y, z]}: a point fixed in
        # that body's frame, for a robot without a body at the joint (Booster K1's hands: no wrist link).
        kps = dict(ev.get("keypoints", {}))
        self.keypoint_bodies: dict[str, str] = {k: v if isinstance(v, str) else v["body"] for k, v in kps.items()}
        self.kp_ids = {k: m.body(b).id for k, b in self.keypoint_bodies.items()}
        self.kp_offsets = {k: np.asarray(v["offset"], dtype=np.float64) for k, v in kps.items()
                           if not isinstance(v, str) and any(v.get("offset", (0, 0, 0)))}
        self.root_id = m.body(self.config.root_link).id
        self.floor_geoms = {g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE}
        self.collision_geoms = list(self.geoms.collision)  # the benchmark's geometry
        self.eval_geoms = list(self.geoms.evaluation)
        self.visual_geoms = list(self.geoms.visual)
        ee = self.config.end_effectors
        self.foot_links = tuple(self.config.joint_to_child[ee[s].parent_joint] for s in ("left_foot", "right_foot"))
        self.foot_body_ids = {m.body(b).id for b in self.foot_links}
        self._bench_soles = self._sole_points("collision")
        self._soles = self._sole_points(self.foot_geometry)
        self.foot_geoms = self._soles.geoms
        self.foot_radius = self._soles.radius
        self.foot_geom_set = self._soles.geom_set
        self.bench_foot_geoms = self._bench_soles.geoms
        self.bench_foot_radius = self._bench_soles.radius
        self.tree_distance = int(ev.get("self_collision_tree_distance", 2) if tree_distance is None else tree_distance)
        self.bench_excluded_body_pairs = self._excluded_pairs(set(self.collision_geoms))
        self.excluded_body_pairs = self._excluded_pairs(set(self.eval_geoms))

    # ------------------------------------------------------------------ geometry
    def foot_geom_ids(self, link: str, mode: str) -> list[int]:
        """Geoms that make up a foot's sole points: ``"collision"`` the benchmark's (the foot's
        collision spheres when it has any, else all its collision geoms), ``"visual"`` the foot
        link's visual meshes, ``"auto"`` the visual meshes when the collision geoms are only
        spheres (and visual meshes exist), else ``"collision"``."""
        m, mujoco = self.model, self.mujoco
        bid = m.body(link).id
        col = [g for g in self.collision_geoms if m.geom_bodyid[g] == bid]
        vis = [g for g in self.visual_geoms if m.geom_bodyid[g] == bid and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        spheres = [g for g in col if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
        if mode == "auto":
            mode = "visual" if vis and col and len(spheres) == len(col) else "collision"
        use = vis if mode == "visual" else (spheres if spheres else col)
        if not use:
            raise ValueError(f"foot link {link} has no {mode} geoms")
        return use

    def _sole_points(self, mode: str) -> _SolePoints:
        geoms, local_pts, local_r, owners = [], [], [], []
        for link in self.foot_links:
            use = self.foot_geom_ids(link, mode)
            pts, rad, own = [], [], []
            for g in use:
                p, r = geom_points(self.model, g)
                pts.append(p)
                rad.append(r)
                own.append(np.full(len(p), g))
            geoms.append(use)
            local_pts.append(np.concatenate(pts))
            local_r.append(np.concatenate(rad))
            owners.append(np.concatenate(own))
        n = max(len(p) for p in local_pts)
        local = np.full((2, n, 3), np.nan)
        owner = np.full((2, n), -1, dtype=np.int64)
        radius = np.full((2, n), np.nan)
        for s in range(2):
            k = len(local_pts[s])
            local[s, :k], owner[s, :k], radius[s, :k] = local_pts[s], owners[s], local_r[s]
        return _SolePoints(geoms, local, owner, radius)

    def _ancestors(self, b: int) -> list[int]:
        out = [b]
        while b != 0:
            b = int(self.model.body_parentid[b])
            out.append(b)
        return out

    def tree_distance_between(self, a: int, b: int) -> int:
        """Bodies between two bodies along the kinematic tree (the benchmark's definition; every
        body of the evaluation models has a joint, so it is the number of joints)."""
        aa, bb = self._ancestors(a), self._ancestors(b)
        common = next(x for x in aa if x in bb)
        return aa.index(common) + bb.index(common)

    def _excluded_pairs(self, geoms: set[int]) -> set[tuple[int, int]]:
        """Body pairs not scored for self-collision on a geom set: at most ``tree_distance`` joints
        apart, or in contact at the zero pose."""
        m, mujoco = self.model, self.mujoco
        bodies = sorted({int(m.geom_bodyid[g]) for g in geoms})
        excluded = {(a, b) for i, a in enumerate(bodies) for b in bodies[i + 1:]
                    if self.tree_distance_between(a, b) <= self.tree_distance}
        self.set_qpos(np.array([0.0, 0.0, 2.0]), np.array([1.0, 0, 0, 0]), np.zeros(len(self.joint_names)))
        mujoco.mj_collision(m, self.data)
        for c in self.data.contact[:self.data.ncon]:
            if c.geom1 not in geoms or c.geom2 not in geoms:
                continue
            b1, b2 = sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))
            excluded.add((b1, b2))
        return excluded

    def excluded_pair_names(self, bench: bool = False) -> list[tuple[str, str]]:
        m = self.model
        pairs = self.bench_excluded_body_pairs if bench else self.excluded_body_pairs
        return sorted((m.body(a).name, m.body(b).name) for a, b in pairs)

    # ------------------------------------------------------------------ kinematics
    def set_qpos(self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dof_pos: np.ndarray) -> None:
        d = self.data
        d.qpos[:] = self.model.qpos0
        d.qpos[self.free_adr:self.free_adr + 3] = root_pos
        d.qpos[self.free_adr + 3:self.free_adr + 7] = root_quat_wxyz
        d.qpos[self.qpos_adr] = dof_pos
        self.mujoco.mj_kinematics(self.model, d)

    def zero_pose_keypoints(self, base_height: float | None = None) -> dict[str, np.ndarray]:
        """Keypoints at the zero pose with the base at ``base_height`` (default the config's)."""
        z = self.config.default_base_height if base_height is None else base_height
        self.set_qpos(np.array([0.0, 0.0, z]), np.array([1.0, 0, 0, 0]), np.zeros(len(self.joint_names)))
        return {k: self._keypoint(k, b) for k, b in self.kp_ids.items()}

    def _keypoint(self, name: str, body: int) -> np.ndarray:
        """World position of a keypoint at the current kinematics (body origin, or the offset point)."""
        d = self.data
        off = self.kp_offsets.get(name)
        if off is None:
            return d.xpos[body].copy()
        return d.xpos[body] + d.xmat[body].reshape(3, 3) @ off

    def lowest_point(self, q: np.ndarray | None = None, bench: bool = False) -> float:
        """Height of the lowest point of the evaluation geometry (``bench``: the collision geoms) at
        a configuration ``[7 + n]`` (default the zero pose at the origin)."""
        if q is None:
            q = np.r_[0.0, 0.0, 0.0, 1.0, 0, 0, 0, np.zeros(len(self.joint_names))]
        self.set_qpos(q[:3], q[3:7], q[7:])
        low = np.inf
        for g in (self.collision_geoms if bench else self.eval_geoms):
            pts, rad = world_points(self.model, self.data, g)
            low = min(low, float((pts[:, 2] - rad).min()))
        return low

    def _world_soles(self, soles: _SolePoints, out: np.ndarray) -> None:
        d = self.data
        for s in range(2):
            valid = soles.owner[s] >= 0
            own = soles.owner[s, valid]
            rot = d.geom_xmat[own].reshape(-1, 3, 3)
            out[s, valid] = d.geom_xpos[own] + np.einsum("kij,kj->ki", rot, soles.local[s, valid])

    def run(self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dof_pos: np.ndarray,
            contacts: bool = True) -> RobotTrajectory:
        """Kinematics and contacts of a trajectory (``[T, 3]``, ``[T, 4]`` wxyz, ``[T, n]``)."""
        m, d, mujoco = self.model, self.data, self.mujoco
        t = len(dof_pos)
        kp = {k: np.zeros((t, 3)) for k in self.kp_ids}
        pelvis_rot = np.zeros((t, 3, 3))
        foot_pts = np.full((t, 2, self._soles.local.shape[1], 3), np.nan)
        bench_pts = np.full((t, 2, self._bench_soles.local.shape[1], 3), np.nan)
        floor_pen, bench_floor = np.zeros(t), np.zeros(t)
        self_pen, bench_self = np.zeros(t), np.zeros(t)
        pairs: dict[tuple[str, str], int] = {}
        bench_pairs: dict[tuple[str, str], int] = {}
        bench_geoms, eval_geoms = set(self.collision_geoms), set(self.eval_geoms)
        bench_foot = self._bench_soles.geom_set
        for i in range(t):
            self.set_qpos(root_pos[i], root_quat_wxyz[i], dof_pos[i])
            for k, b in self.kp_ids.items():
                kp[k][i] = self._keypoint(k, b)
            pelvis_rot[i] = d.xmat[self.root_id].reshape(3, 3)
            self._world_soles(self._soles, foot_pts[i])
            self._world_soles(self._bench_soles, bench_pts[i])
            if not contacts:
                continue
            mujoco.mj_collision(m, d)
            seen, bench_seen = set(), set()
            for c in d.contact[:d.ncon]:
                if c.dist >= 0:
                    continue
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in self.floor_geoms or g2 in self.floor_geoms:
                    other = g2 if g1 in self.floor_geoms else g1
                    if other in eval_geoms and int(m.geom_bodyid[other]) not in self.foot_body_ids:
                        floor_pen[i] = max(floor_pen[i], -c.dist)
                    if other in bench_geoms and other not in bench_foot:
                        bench_floor[i] = max(bench_floor[i], -c.dist)
                    continue
                b1, b2 = sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))
                key = (m.body(b1).name, m.body(b2).name)
                if g1 in eval_geoms and g2 in eval_geoms and (b1, b2) not in self.excluded_body_pairs:
                    self_pen[i] = max(self_pen[i], -c.dist)
                    seen.add(key)
                if g1 in bench_geoms and g2 in bench_geoms and (b1, b2) not in self.bench_excluded_body_pairs:
                    bench_self[i] = max(bench_self[i], -c.dist)
                    bench_seen.add(key)
            # sorted: set order depends on PYTHONHASHSEED and would reorder tied pairs in the reports
            for key in sorted(seen):
                pairs[key] = pairs.get(key, 0) + 1
            for key in sorted(bench_seen):
                bench_pairs[key] = bench_pairs.get(key, 0) + 1
        return RobotTrajectory(kp, pelvis_rot, foot_pts, self._soles.radius.copy(), floor_pen, self_pen, pairs,
                               bench_pts, self._bench_soles.radius.copy(), bench_floor, bench_self, bench_pairs)


# ------------------------------------------------------------------------- geometry export

def _mesh_vertices(m: Any, g: int) -> np.ndarray:
    mid = int(m.geom_dataid[g])
    adr, num = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
    return np.asarray(m.mesh_vert[adr:adr + num], dtype=np.float64)


def geom_points(m: Any, g: int) -> tuple[np.ndarray, np.ndarray]:
    """Points (in the geom frame) and radii whose spheres / hull bound a geom from below: a
    sphere's center and radius, a capsule's segment ends and radius, a box's corners, a cylinder's
    circumscribing prism, a mesh's hull vertices (radius 0)."""
    import mujoco

    t = m.geom_type[g]
    size = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.zeros((1, 3)), np.array([size[0]])
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.array([[0, 0, -size[1]], [0, 0, size[1]]]), np.full(2, size[0])
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return box_vertices(size), np.zeros(8)
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        v = cylinder_vertices(size[0], size[1])
        return v, np.zeros(len(v))
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        from scipy.spatial import ConvexHull

        v = _mesh_vertices(m, g)
        v = v[ConvexHull(v).vertices]
        return v, np.zeros(len(v))
    raise NotImplementedError(f"geom type {mujoco.mjtGeom(t).name} is not supported")


def world_points(m: Any, d: Any, g: int) -> tuple[np.ndarray, np.ndarray]:
    """A geom's bounding points (:func:`geom_points`) in the world frame, and their radii."""
    p, r = geom_points(m, g)
    return d.geom_xpos[g] + p @ d.geom_xmat[g].reshape(3, 3).T, r


def geom_part(m: Any, g: int, rot: np.ndarray, pos: np.ndarray) -> Part:
    """A collision geom as a sphere-fit part, in the frame where the geom sits at ``(rot, pos)``."""
    import mujoco

    t = m.geom_type[g]
    size = m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return SpherePart(tuple(float(x) for x in pos), float(size[0]))
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        a, b = pos - size[1] * rot[:, 2], pos + size[1] * rot[:, 2]
        return CapsulePart(tuple(map(float, a)), tuple(map(float, b)), float(size[0]))
    p, _ = geom_points(m, g)
    return HullPart(p @ rot.T + pos)


def collision_parts(m: Any, links: tuple[str, ...], root_link: str,
                    geoms: Sequence[int] | None = None) -> dict[str, list[Part]]:
    """Collision geoms of a compiled model as sphere-fit parts in their link frames.

    Every collision geom (``contype`` or ``conaffinity`` set: on an evaluation model, the
    evaluation geometry; or the given ``geoms``) is assigned to the closest ancestor body (itself
    included) that is one of ``links``; its pose relative to that link is taken at ``qpos0``
    (``mj_kinematics``), which handles geoms of fixed child bodies that were not fused.
    """
    import mujoco

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    names = {m.body(b).name: b for b in range(m.nbody)}
    link_ids = {names[n]: n for n in links if n in names}
    parts: dict[str, list[Part]] = {}
    for g in (range(m.ngeom) if geoms is None else geoms):
        if geoms is None and not _is_collision(m, g):
            continue
        b = int(m.geom_bodyid[g])
        while b not in link_ids and b != 0:
            b = int(m.body_parentid[b])
        if b == 0:
            raise ValueError(f"collision geom {g} is not on a robot link")
        r_link, p_link = d.xmat[b].reshape(3, 3), d.xpos[b]
        r_geom, p_geom = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        rot = r_link.T @ r_geom
        pos = r_link.T @ (p_geom - p_link)
        parts.setdefault(link_ids[b], []).append(geom_part(m, g, rot, pos))
    return parts


__all__ = [
    "FOOT_GEOMETRY_MODES",
    "GEOMETRY_MODES",
    "EvalGeoms",
    "MjRobotModel",
    "RobotTrajectory",
    "build_mj_model",
    "collision_parts",
    "compile_eval_model",
    "evaluation_model_path",
    "geom_part",
    "geom_points",
    "supplement_geoms",
    "velocity_limits_from_urdf",
    "world_points",
]
