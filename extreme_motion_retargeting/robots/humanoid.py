"""Humanoid robots as frax models, built from ``configs/robots/<robot>.json``.

A humanoid config names (all paths relative, resolved at run time):

* ``urdf`` (and ``mjcf``): robot description relative to the assets root
  (:data:`extreme_motion_retargeting.paths.ASSETS_DIR`, fetched by ``scripts/setup/fetch_assets.py``);
* ``root_link`` and ``joint_to_child``: the actuated joints in frax's joint order and the link
  each one moves (frax needs one child link per joint to attach collision spheres);
* ``end_effectors``: parent joint and offset (m, in the joint frame) of the hands and feet;
* ``default_base_height``: pelvis height when standing with all joints at zero;
* ``ankle_height``: ankle (foot parent joint) height above the sole when standing, used to put the
  retargeted feet on the floor;
* ``collision_spheres``: named sphere sets (bubblify YAML, ``collision_spheres: {link: [{center,
  radius}]}``) and ``default_spheres``. A set is a source string or ``{"source": ..., "self_collision":
  {...}}`` with its own self-collision pairs (the fitted sets, whose pairs
  ``scripts/setup/fit_collision_spheres.py`` derives). A source is ``"frax:<path>"`` (inside the installed
  frax package's ``frax/assets``, resolved at run time), ``"config:<path>"`` (relative to the
  package config root, for the fitted sets) or ``"assets:<path>"`` (relative to the assets root).
  A YAML may also list ``floor_points: {link: [[x, y, z], ...]}``, points in link frames that stand
  in for that link's spheres in a floor constraint (:meth:`HumanoidModel.floor_points`);
* ``self_collision``: link pairs checked for self-collision (``mirror``: also the left/right mirror
  image of every pair), used by sphere sets without their own pairs;
* ``evaluation`` (optional): the MuJoCo model the evaluation scores on (``model``, relative to the
  assets root), its keypoint bodies and self-collision filter (:mod:`extreme_motion_retargeting.eval`).

:func:`load_humanoid` returns a :class:`HumanoidModel`: the frax :class:`~frax.core.humanoid.Humanoid`
with a quaternion floating base (``q = [base position, base quaternion wxyz, joints]``) and name
lookups for the retargeting tasks.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.array_cache import array_key, cached_arrays

EE_NAMES: tuple[str, ...] = ("left_hand", "right_hand", "left_foot", "right_foot")
# Virtual joints frax adds in front of the actuated joints for a floating base; the last one moves
# the root link.
FLOATING_JOINTS: tuple[str, ...] = (
    "x_prismatic", "y_prismatic", "z_prismatic", "roll_joint", "pitch_joint", "yaw_joint",
)


@dataclass(frozen=True)
class EndEffector:
    """An end-effector frame: a fixed offset from a parent joint's frame."""
    parent_joint: str
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def transform(self) -> np.ndarray:
        tf = np.eye(4)
        tf[:3, 3] = self.offset
        return tf


@dataclass(frozen=True)
class HumanoidConfig:
    """Parsed ``configs/robots/<robot>.json`` of a humanoid (see the module docstring)."""

    name: str
    urdf: str
    root_link: str
    joint_to_child: dict[str, str]
    end_effectors: dict[str, EndEffector]
    default_base_height: float
    ankle_height: float
    collision_spheres: dict[str, str] = field(default_factory=dict)
    default_spheres: str | None = None
    self_collision_pairs: tuple[tuple[str, str], ...] = ()
    mjcf: str | None = None
    description: str = ""
    path: str | None = None  # config file, relative to the config root
    sphere_pairs: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> HumanoidConfig:
        for key in ("urdf", "mjcf"):
            if data.get(key) is not None and Path(data[key]).is_absolute():
                raise ValueError(f"robot config {key} must be relative to the assets root")
        ees = {k: EndEffector(v["parent_joint"], tuple(float(x) for x in v.get("offset", (0, 0, 0))))
               for k, v in data["end_effectors"].items()}
        missing = set(EE_NAMES) - set(ees)
        if missing:
            raise ValueError(f"robot config lacks end effectors {sorted(missing)}")
        sc = data.get("self_collision", {})
        pairs = [tuple(p) for p in sc.get("pairs", [])]
        spheres, sphere_pairs = {}, {}
        for name, entry in data.get("collision_spheres", {}).items():
            if isinstance(entry, str):
                spheres[name] = entry
                continue
            spheres[name] = entry["source"]
            if "self_collision" in entry:
                own = entry["self_collision"]
                sphere_pairs[name] = expand_link_pairs([tuple(p) for p in own.get("pairs", [])],
                                                       bool(own.get("mirror", False)))
        ev = dict(data.get("evaluation", {}))
        if ev.get("model") is not None and Path(ev["model"]).is_absolute():
            raise ValueError("robot config evaluation.model must be relative to the assets root")
        joint_to_child = dict(data["joint_to_child"])
        for ee in ees.values():
            if ee.parent_joint not in joint_to_child:
                raise ValueError(f"end effector parent {ee.parent_joint!r} is not an actuated joint")
        return cls(
            name=data["name"], urdf=data["urdf"], root_link=data["root_link"], joint_to_child=joint_to_child,
            end_effectors=ees, default_base_height=float(data["default_base_height"]),
            ankle_height=float(data["ankle_height"]), collision_spheres=spheres,
            default_spheres=data.get("default_spheres"),
            self_collision_pairs=expand_link_pairs(pairs, bool(sc.get("mirror", False))),
            mjcf=data.get("mjcf"), description=data.get("description", ""), path=path,
            sphere_pairs=sphere_pairs, evaluation=ev)

    @classmethod
    def load(cls, name_or_path: str | os.PathLike[str]) -> HumanoidConfig:
        """Config of a registered robot (``params.ROBOTS``) or from a JSON file."""
        path = resolve_humanoid_config(name_or_path)
        rel = path.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix() \
            if path.resolve().is_relative_to(paths.CONFIG_DIR.resolve()) else path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") == "humanoid_with_hands":  # a humanoid with dexterous hands (robots/hoi_robot.py)
            from extreme_motion_retargeting.robots.hoi_robot import humanoid_dict

            data = humanoid_dict(data, rel)
        return cls.from_dict(data, rel)

    @property
    def urdf_path(self) -> Path:
        """The URDF: relative to the assets root, or ``cache:<path>`` relative to the cache root (a
        derived model, e.g. the HOI robot of :mod:`extreme_motion_retargeting.robots.hoi_robot`)."""
        if self.urdf.startswith("cache:"):
            return paths.CACHE_DIR / self.urdf[len("cache:"):]
        return paths.ASSETS_DIR / self.urdf

    @property
    def mjcf_path(self) -> Path | None:
        return None if self.mjcf is None else paths.ASSETS_DIR / self.mjcf

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Actuated joints in the order of ``q[7:]``."""
        return tuple(self.joint_to_child)

    @property
    def link_names(self) -> tuple[str, ...]:
        """The root link, then the child link of each actuated joint."""
        return (self.root_link, *self.joint_to_child.values())

    def sphere_source(self, spheres: str | None = None) -> str | None:
        """Source string of a named sphere set (default ``default_spheres``); None for ``"none"``."""
        name = spheres if spheres is not None else self.default_spheres
        if name in (None, "none"):
            return None
        try:
            return self.collision_spheres[name]
        except KeyError:
            raise KeyError(f"{self.name} has no sphere set {name!r}; sets: {sorted(self.collision_spheres)}") from None


    def pairs_for(self, spheres: str | None = None) -> tuple[tuple[str, str], ...]:
        """Self-collision link pairs of a sphere set (its own pairs, else ``self_collision``)."""
        name = spheres if spheres is not None else self.default_spheres
        return self.sphere_pairs.get(name, self.self_collision_pairs)


def resolve_humanoid_config(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a humanoid config: a registered robot's config file, else the given path (a relative one that does
    not exist is taken under the config root); KeyError / FileNotFoundError when there is none."""
    from extreme_motion_retargeting import params

    if isinstance(name_or_path, str) and name_or_path in params.ROBOTS:
        entry = params.ROBOTS[name_or_path]
        if entry.config_path is None:
            raise KeyError(f"robot {name_or_path!r} has no EMR config yet (status {entry.status})")
        return entry.config_path
    path = Path(name_or_path)
    if not path.is_absolute() and not path.exists():
        path = paths.CONFIG_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"robot config not found: {paths.show_path(path)}")
    return path


def format_config_json(data: Any, indent: int = 2, width: int = 110) -> str:
    """JSON text of a config with short lists (of scalars, or of short scalar lists such as link
    pairs) and short scalar dicts kept on one line, the style of the hand-written configs."""

    def scalar(x: Any) -> bool:
        return not isinstance(x, (dict, list, tuple))

    def inline(x: Any) -> str | None:
        if scalar(x):
            return json.dumps(x)
        if isinstance(x, (list, tuple)) and all(scalar(v) for v in x):
            text = "[" + ", ".join(json.dumps(v) for v in x) + "]"
        elif isinstance(x, dict) and all(scalar(v) for v in x.values()):
            text = "{" + ", ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in x.items()) + "}"
        else:
            return None
        return text if len(text) <= width else None

    def emit(x: Any, level: int) -> str:
        one = inline(x)
        if one is not None:
            return one
        pad, inner = " " * (indent * level), " " * (indent * (level + 1))
        if isinstance(x, dict):
            items = [f"{inner}{json.dumps(k)}: {emit(v, level + 1)}" for k, v in x.items()]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}" if items else "{}"
        items = [inner + emit(v, level + 1) for v in x]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]" if items else "[]"

    return emit(data, 0) + "\n"


def mirror_link(link: str) -> str:
    """The other side's name of a ``left_`` / ``right_`` link (other names unchanged)."""
    for a, b in (("left_", "right_"), ("right_", "left_")):
        if link.startswith(a):
            return b + link[len(a):]
    return link


def expand_link_pairs(pairs: Iterable[Sequence[str]], mirror: bool) -> tuple[tuple[str, str], ...]:
    """Sorted, de-duplicated link pairs, each followed by its mirror image when ``mirror``
    (the order of ``frax.robots.unitree_g1.self_collision_link_pairs``)."""
    out: dict[tuple[str, str], None] = {}
    for a, b in pairs:
        variants = ((a, b), (mirror_link(a), mirror_link(b))) if mirror else ((a, b),)
        for pair in variants:
            out[tuple(sorted(pair))] = None
    return tuple(out)


def resolve_sphere_source(source: str) -> Path:
    """Path of a sphere YAML from its source string (``frax:``, ``config:`` or ``assets:``)."""
    scheme, _, rel = source.partition(":")
    if not rel or Path(rel).is_absolute():
        raise ValueError(f"sphere source {source!r} must be '<frax|config|assets>:<relative path>'")
    if scheme == "frax":
        from frax.assets import ASSETS_DIR as FRAX_ASSETS

        base = Path(FRAX_ASSETS)
    elif scheme == "config":
        base = paths.CONFIG_DIR
    elif scheme == "assets":
        base = paths.ASSETS_DIR
    else:
        raise ValueError(f"unknown sphere source scheme {scheme!r}")
    path = base / rel
    if not path.is_file():
        raise FileNotFoundError(f"collision spheres not found: {source}")
    return path


@dataclass
class HumanoidModel:
    """A frax humanoid and its config.

    Attributes:
        robot: the frax :class:`~frax.core.humanoid.Humanoid` (quaternion floating base).
        config: the parsed robot config.
        spheres: name of the collision sphere set in use (None: no collision model).
    """

    robot: Any
    config: HumanoidConfig
    spheres: str | None
    _floor_points: Any = field(default=None, init=False, repr=False, compare=False)  # parsed once
    _zero_tfs: Any = field(default=None, init=False, repr=False, compare=False)  # built once

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Actuated joints, the order of ``q[7:]``."""
        return tuple(self.robot.joint_names[self.robot.nv_floating:])

    def link_joint_index(self, link: str) -> int:
        """frax joint index (into ``joint_to_world_transforms``) whose frame is ``link``'s frame."""
        if link == self.config.root_link:
            return self.robot.joint_name_to_index[FLOATING_JOINTS[-1]]
        for joint, child in self.config.joint_to_child.items():
            if child == link:
                return self.robot.joint_name_to_index[joint]
        raise KeyError(f"{self.name} has no link {link!r}")

    def joint_index(self, joint: str) -> int:
        """Index of an actuated joint in the velocity vector ``v``."""
        return self.robot.joint_name_to_index[joint]

    def floor_points(self) -> dict[str, np.ndarray]:
        """``floor_points`` of the sphere set in use: ``{link: [P, 3]}`` points in link frames that
        bound the link from below better than its spheres (``scripts/setup/fit_collision_spheres.py``
        writes them for feet that are meshes); empty without a sphere set or such points."""
        if self.spheres is None:
            return {}
        if self._floor_points is None:  # the file is parsed once per model (libyaml's parser when built in)
            import yaml

            text = resolve_sphere_source(self.config.sphere_source(self.spheres)).read_text(encoding="utf-8")
            data = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            self._floor_points = data.get("floor_points") or {}
        return {link: np.asarray(pts, dtype=np.float64).reshape(-1, 3) for link, pts in self._floor_points.items()}

    def sphere_links(self) -> np.ndarray:
        """frax joint index (as :meth:`link_joint_index`) of each collision sphere, in frax's flat
        sphere order."""
        return np.asarray(self.robot.flat_collision_parent_idxs)

    def zero_pose_transforms(self) -> np.ndarray:
        """``[nv, 4, 4]`` joint frames at the default configuration (base at ``default_base_height``).

        Read-only. Outside a compiled program frax's kinematics run one small JAX operation at a time
        (about 1 s for a humanoid), so the table is kept on disk
        (:mod:`extreme_motion_retargeting.array_cache`), keyed by the URDF's content, the joint order,
        the default configuration and the frax / JAX code that computes it."""
        if self._zero_tfs is None:
            q0 = np.asarray(self.robot.default_configuration)
            tfs = cached_arrays("zero_pose", self._kinematics_key(q0), lambda: {
                "tfs": np.asarray(self.robot.joint_to_world_transforms(q0))})["tfs"]
            tfs.setflags(write=False)
            self._zero_tfs = tfs
        return self._zero_tfs

    def zero_pose_sc_distances(self) -> np.ndarray:
        """``[num_sc_pairs]`` frax's ``self_collision_distances`` at the default configuration, from the
        disk cache as :meth:`zero_pose_transforms` (keyed by the kinematics, the spheres and the pairs)."""
        r = self.robot
        q0 = np.asarray(r.default_configuration)
        spheres = [np.asarray(getattr(r, name)) for name in (
            "padded_collision_positions", "collision_slice_indices", "flat_collision_radii", "root_collision_positions",
            "root_collision_radii", "sc_pairs", "sc_tols")]
        key = array_key(self._kinematics_key(q0), spheres)
        return cached_arrays("zero_pose_sc", key, lambda: {"d": np.asarray(r.self_collision_distances(q0))})["d"]

    def _kinematics_key(self, q: np.ndarray) -> str:
        """Key of a table that depends on the robot's kinematics at ``q`` only."""
        import inspect

        import jax

        frax_code = Path(inspect.getsourcefile(type(self.robot).joint_to_world_transforms))
        return array_key(self.config.urdf_path, tuple(self.robot.joint_names), q, int(self.robot.nq),
                         frax_code, jax.__version__, np.__version__)

    def link_position(self, links: str | Sequence[str], transforms: np.ndarray | None = None) -> np.ndarray:
        """Frame origin of a link (or the mean over links) at the default configuration."""
        tfs = self.zero_pose_transforms() if transforms is None else transforms
        links = [links] if isinstance(links, str) else list(links)
        return np.mean([tfs[self.link_joint_index(link), :3, 3] for link in links], axis=0)


def load_humanoid(robot: str | os.PathLike[str] | HumanoidConfig, spheres: str | None = None,
                  floating_base: str = "quaternion",
                  extra_pairs: Iterable[Sequence[str]] = ()) -> HumanoidModel:
    """frax humanoid of a registered robot (``"unitree_g1"``), a config file or a parsed config.

    Configures JAX for the CPU and float64 (:mod:`extreme_motion_retargeting.solvers.jax_setup`).

    Args:
        robot: registry name, config path or :class:`HumanoidConfig`.
        spheres: collision sphere set (``config.collision_spheres`` key, ``"none"`` for no collision
            model); default the config's ``default_spheres``.
        floating_base: ``"quaternion"`` (default) or ``"euler"``, as in frax.
        extra_pairs: self-collision link pairs added to the sphere set's pairs.
    """
    from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64

    configure_jax_env()  # CPU, float64 (frax's kinematics run in JAX)
    enable_x64()
    from frax.core.humanoid import Humanoid
    from frax.utils.collision_utils import bubblify_to_mine, link_pairs_to_sc_data

    cfg = robot if isinstance(robot, HumanoidConfig) else HumanoidConfig.load(robot)
    urdf = cfg.urdf_path
    if not urdf.is_file():
        raise FileNotFoundError(f"{cfg.name} URDF not found: {paths.show_path(urdf)} (run scripts/setup/fetch_assets.py "
                                f"or set {paths.ASSETS_ENV})")
    name = spheres if spheres is not None else cfg.default_spheres
    source = cfg.sphere_source(name)
    collision = None
    if source is not None:
        yml = resolve_sphere_source(source)
        pairs = cfg.pairs_for(name)
        extra = [tuple(p) for p in extra_pairs if tuple(p) not in pairs and tuple(p)[::-1] not in pairs]
        pairs = tuple(pairs) + tuple((str(a), str(b)) for a, b in extra)
        sc_data = link_pairs_to_sc_data(yml, pairs) if pairs else None
        collision = bubblify_to_mine(yml, cfg.joint_to_child, root_link_name=cfg.root_link,
                                     add_floating_base=floating_base is not None, sc_data=sc_data, verbose=False)
    joints = cfg.joint_names
    default_q = None
    if floating_base is not None:
        orientation = [1.0, 0.0, 0.0, 0.0] if floating_base == "quaternion" else [0.0, 0.0, 0.0]
        default_q = np.concatenate([[0.0, 0.0, cfg.default_base_height], orientation, np.zeros(len(joints))])
    ee = cfg.end_effectors
    model = Humanoid(
        str(urdf),  # transient absolute path for frax's URDF parser, never stored
        ee["left_hand"].parent_joint, ee["right_hand"].parent_joint,
        ee["left_foot"].parent_joint, ee["right_foot"].parent_joint,
        left_hand_ee_offset=ee["left_hand"].transform(), right_hand_ee_offset=ee["right_hand"].transform(),
        left_foot_ee_offset=ee["left_foot"].transform(), right_foot_ee_offset=ee["right_foot"].transform(),
        joint_ordering=joints, floating_base=floating_base, default_configuration=default_q,
        collision_data=collision)
    return HumanoidModel(model, cfg, None if source is None else name)


__all__ = [
    "EE_NAMES",
    "FLOATING_JOINTS",
    "EndEffector",
    "HumanoidConfig",
    "HumanoidModel",
    "expand_link_pairs",
    "format_config_json",
    "load_humanoid",
    "mirror_link",
    "resolve_humanoid_config",
    "resolve_sphere_source",
]
