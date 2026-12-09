"""Humanoid robots as frax models, built from ``configs/robots/<robot>.json``."""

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
FLOATING_JOINTS: tuple[str, ...] = (
    "x_prismatic",
    "y_prismatic",
    "z_prismatic",
    "roll_joint",
    "pitch_joint",
    "yaw_joint",
)


def farthest_points(points: np.ndarray, k: int) -> np.ndarray:
    if len(pts := np.asarray(points, dtype=np.float64)) <= k or k <= 0:
        return np.arange(len(pts))
    idx, d = [0], np.linalg.norm(pts - pts[0], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[idx[-1]], axis=1))
    return np.array(idx)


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
    path: str | None = None
    sphere_pairs: dict[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> HumanoidConfig:
        for k, val in (
            ("urdf", data.get("urdf")),
            ("mjcf", data.get("mjcf")),
            ("evaluation.model", data.get("evaluation", {}).get("model")),
        ):
            if val is not None and Path(val).is_absolute():
                raise ValueError(f"robot config {k} must be relative to the assets root")
        ees = {
            k: EndEffector(v["parent_joint"], tuple(float(x) for x in v.get("offset", (0, 0, 0))))
            for k, v in data["end_effectors"].items()
        }
        if missing := set(EE_NAMES) - set(ees):
            raise ValueError(f"robot config lacks end effectors {sorted(missing)}")
        j2c, sc, spheres, sphere_pairs = dict(data["joint_to_child"]), data.get("self_collision", {}), {}, {}
        for ee in ees.values():
            if ee.parent_joint not in j2c:
                raise ValueError(f"end effector parent {ee.parent_joint!r} is not an actuated joint")
        for name, entry in data.get("collision_spheres", {}).items():
            spheres[name] = entry if isinstance(entry, str) else entry["source"]
            if not isinstance(entry, str) and (own := entry.get("self_collision")) is not None:
                sphere_pairs[name] = expand_link_pairs(
                    [tuple(p) for p in own.get("pairs", [])], bool(own.get("mirror", False))
                )
        return cls(
            data["name"],
            data["urdf"],
            data["root_link"],
            j2c,
            ees,
            float(data["default_base_height"]),
            float(data["ankle_height"]),
            spheres,
            data.get("default_spheres"),
            expand_link_pairs([tuple(p) for p in sc.get("pairs", [])], bool(sc.get("mirror", False))),
            data.get("mjcf"),
            data.get("description", ""),
            path,
            sphere_pairs,
            dict(data.get("evaluation", {})),
        )

    @classmethod
    def load(cls, name_or_path: str | os.PathLike[str]) -> HumanoidConfig:
        """Config of a registered robot (``params.ROBOTS``) or from a JSON file."""
        path = resolve_humanoid_config(name_or_path)
        rel = (
            path.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix()
            if path.resolve().is_relative_to(paths.CONFIG_DIR.resolve())
            else path.name
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kind") == "humanoid_with_hands":
            from extreme_motion_retargeting.robots.hoi_robot import humanoid_dict

            data = humanoid_dict(data, rel)
        return cls.from_dict(data, rel)

    @property
    def urdf_path(self) -> Path:
        """The URDF: relative to the assets root, or ``cache:<path>`` relative to the cache root (a derived model, e.g.
        the HOI robot of :mod:`extreme_motion_retargeting.robots.hoi_robot`).
        """
        return paths.CACHE_DIR / self.urdf[6:] if self.urdf.startswith("cache:") else paths.ASSETS_DIR / self.urdf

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
        if (name := spheres if spheres is not None else self.default_spheres) in (None, "none"):
            return None
        if name not in self.collision_spheres:
            raise KeyError(f"{self.name} has no sphere set {name!r}; sets: {sorted(self.collision_spheres)}")
        return self.collision_spheres[name]

    def pairs_for(self, spheres: str | None = None) -> tuple[tuple[str, str], ...]:
        """Self-collision link pairs of a sphere set (its own pairs, else ``self_collision``)."""
        return self.sphere_pairs.get(
            spheres if spheres is not None else self.default_spheres, self.self_collision_pairs
        )


def resolve_humanoid_config(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a humanoid config: a registered robot's config file, else the given path (a relative one that does not
    exist is taken under the config root); KeyError / FileNotFoundError when there is none.
    """
    from extreme_motion_retargeting import params

    if isinstance(name_or_path, str) and name_or_path in params.ROBOTS:
        if (cfg_p := params.ROBOTS[name_or_path].config_path) is None:
            raise KeyError(
                f"robot {name_or_path!r} has no EMR config yet (status {params.ROBOTS[name_or_path].status})"
            )
        return cfg_p
    path = paths.CONFIG_DIR / p if (not (p := Path(name_or_path)).is_absolute() and not p.exists()) else p
    if not path.is_file():
        raise FileNotFoundError(f"robot config not found: {paths.show_path(path)}")
    return path


def format_config_json(data: Any, indent: int = 2, width: int = 110) -> str:
    """JSON text of a config with short lists (of scalars, or of short scalar lists such as link pairs) and short scalar
    dicts kept on one line, the style of the hand-written configs.
    """

    def emit(x: Any, level: int) -> str:
        if not isinstance(x, (dict, list, tuple)):
            return json.dumps(x)
        one = (
            ("[" + ", ".join(json.dumps(v) for v in x) + "]")
            if (isinstance(x, (list, tuple)) and not any(isinstance(v, (dict, list, tuple)) for v in x))
            else (
                ("{" + ", ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in x.items()) + "}")
                if (isinstance(x, dict) and not any(isinstance(v, (dict, list, tuple)) for v in x.values()))
                else None
            )
        )
        if one is not None and len(one) <= width:
            return one
        pad, inn = " " * (indent * level), " " * (indent * (level + 1))
        if isinstance(x, dict):
            return (
                "{\n"
                + ",\n".join(f"{inn}{json.dumps(k)}: {emit(v, level + 1)}" for k, v in x.items())
                + "\n"
                + pad
                + "}"
                if x
                else "{}"
            )
        return "[\n" + ",\n".join(inn + emit(v, level + 1) for v in x) + "\n" + pad + "]" if x else "[]"

    return emit(data, 0) + "\n"


def mirror_link(link: str) -> str:
    """The other side's name of a ``left_`` / ``right_`` link (other names unchanged)."""
    return (
        ("right_" + link[5:])
        if link.startswith("left_")
        else (("left_" + link[6:]) if link.startswith("right_") else link)
    )


def expand_link_pairs(pairs: Iterable[Sequence[str]], mirror: bool) -> tuple[tuple[str, str], ...]:
    """Sorted, de-duplicated link pairs, each followed by its mirror image when ``mirror`` (the order of
    ``frax.robots.unitree_g1.self_collision_link_pairs``).
    """
    return tuple(
        dict.fromkeys(
            tuple(sorted(p))
            for a, b in pairs
            for p in (((a, b), (mirror_link(a), mirror_link(b))) if mirror else ((a, b),))
        )
    )


def resolve_sphere_source(source: str) -> Path:
    """Path of a sphere YAML from its source string (``frax:``, ``config:`` or ``assets:``)."""
    scheme, _, rel = source.partition(":")
    if not rel or Path(rel).is_absolute():
        raise ValueError(f"sphere source {source!r} must be '<frax|config|assets>:<relative path>'")
    if scheme == "frax":
        from frax.assets import ASSETS_DIR as FRAX_ASSETS

        base = Path(FRAX_ASSETS)
    elif scheme in ("config", "assets"):
        base = paths.CONFIG_DIR if scheme == "config" else paths.ASSETS_DIR
    else:
        raise ValueError(f"unknown sphere source scheme {scheme!r}")
    if not (path := base / rel).is_file():
        raise FileNotFoundError(f"collision spheres not found: {source}")
    return path


def _yaml_floor_points(source: str) -> dict[str, Any]:
    import yaml

    return (
        yaml.load(
            resolve_sphere_source(source).read_text(encoding="utf-8"),
            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
        ).get("floor_points")
        or {}
    )


@dataclass
class HumanoidModel:
    """A frax humanoid and its config."""

    robot: Any
    config: HumanoidConfig
    spheres: str | None
    _floor_points: Any = field(default=None, init=False, repr=False, compare=False)
    _zero_tfs: Any = field(default=None, init=False, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Actuated joints, the order of ``q[7:]``."""
        return tuple(self.robot.joint_names[self.robot.nv_floating :])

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
        """``floor_points`` of the sphere set in use: ``{link: [P, 3]}`` points in link frames that bound the link from
        below better than its spheres (``scripts/setup/fit_collision_spheres.py`` writes them for feet that are meshes);
        empty without a sphere set or such points.
        """
        if self.spheres is None:
            return {}
        if self._floor_points is None:
            self._floor_points = _yaml_floor_points(self.config.sphere_source(self.spheres))
        return {k: np.asarray(v, dtype=np.float64).reshape(-1, 3) for k, v in self._floor_points.items()}

    def load_body_floor_points(self, source: str | None, exclude: Iterable[str] = ()) -> dict[str, np.ndarray]:
        """Floor points per link from the ``body_points`` YAML ``source`` (none when it is None), links in ``exclude``
        left out.
        """
        if source is None:
            return {}
        data, excl = _yaml_floor_points(source), set(exclude)
        if bad := [k for k in data if k not in set(self.config.link_names)]:
            raise ValueError(f"body_points links {bad} are not links of {self.name}")
        return {k: np.asarray(v, dtype=np.float64).reshape(-1, 3) for k, v in data.items() if k not in excl}

    def sphere_links(self) -> np.ndarray:
        """frax joint index (as :meth:`link_joint_index`) of each collision sphere, in frax's flat sphere order."""
        return np.asarray(self.robot.flat_collision_parent_idxs)

    def _kinematics_key(self, q: np.ndarray) -> str:
        import inspect
        import jax

        return array_key(
            self.config.urdf_path,
            tuple(self.robot.joint_names),
            q,
            int(self.robot.nq),
            Path(inspect.getsourcefile(type(self.robot).joint_to_world_transforms)),
            jax.__version__,
            np.__version__,
        )

    def zero_pose_transforms(self) -> np.ndarray:
        """``[nv, 4, 4]`` joint frames at the default configuration (base at ``default_base_height``)."""
        if self._zero_tfs is None:
            q0 = np.asarray(self.robot.default_configuration)
            tfs = cached_arrays(
                "zero_pose",
                self._kinematics_key(q0),
                lambda: {"tfs": np.asarray(self.robot.joint_to_world_transforms(q0))},
            )["tfs"]
            tfs.setflags(write=False)
            self._zero_tfs = tfs
        return self._zero_tfs

    def zero_pose_sc_distances(self) -> np.ndarray:
        """``[num_sc_pairs]`` frax's ``self_collision_distances`` at the default configuration, from the disk cache as
        :meth:`zero_pose_transforms` (keyed by the kinematics, the spheres and the pairs).
        """
        r, q0 = self.robot, np.asarray(self.robot.default_configuration)
        names = (
            "padded_collision_positions",
            "collision_slice_indices",
            "flat_collision_radii",
            "root_collision_positions",
            "root_collision_radii",
            "sc_pairs",
            "sc_tols",
        )
        return cached_arrays(
            "zero_pose_sc",
            array_key(self._kinematics_key(q0), [np.asarray(getattr(r, n)) for n in names]),
            lambda: {"d": np.asarray(r.self_collision_distances(q0))},
        )["d"]

    def link_position(self, links: str | Sequence[str], transforms: np.ndarray | None = None) -> np.ndarray:
        """Frame origin of a link (or the mean over links) at the default configuration."""
        tfs = self.zero_pose_transforms() if transforms is None else transforms
        return np.mean(
            [tfs[self.link_joint_index(lk), :3, 3] for lk in ([links] if isinstance(links, str) else list(links))],
            axis=0,
        )


def load_humanoid(
    robot: str | os.PathLike[str] | HumanoidConfig,
    spheres: str | None = None,
    floating_base: str = "quaternion",
    extra_pairs: Iterable[Sequence[str]] = (),
) -> HumanoidModel:
    """frax humanoid of a registered robot (``"unitree_g1"``), a config file or a parsed config."""
    from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64

    configure_jax_env()
    enable_x64()
    from frax.core.humanoid import Humanoid
    from frax.utils.collision_utils import bubblify_to_mine, link_pairs_to_sc_data

    cfg = robot if isinstance(robot, HumanoidConfig) else HumanoidConfig.load(robot)
    if not (urdf := cfg.urdf_path).is_file():
        raise FileNotFoundError(
            f"{cfg.name} URDF not found: {paths.show_path(urdf)} (run scripts/setup/fetch_assets.py or set "
            f"{paths.ASSETS_ENV})"
        )
    name = spheres if spheres is not None else cfg.default_spheres
    source, collision = cfg.sphere_source(name), None
    if source is not None:
        yml, pairs = resolve_sphere_source(source), cfg.pairs_for(name)
        pairs = tuple(pairs) + tuple(
            (str(a), str(b)) for a, b in extra_pairs if (a, b) not in pairs and (b, a) not in pairs
        )
        collision = bubblify_to_mine(
            yml,
            cfg.joint_to_child,
            root_link_name=cfg.root_link,
            add_floating_base=floating_base is not None,
            sc_data=link_pairs_to_sc_data(yml, pairs) if pairs else None,
            verbose=False,
        )
    default_q = (
        None
        if floating_base is None
        else np.concatenate(
            [
                [0.0, 0.0, cfg.default_base_height],
                [1.0, 0.0, 0.0, 0.0] if floating_base == "quaternion" else [0.0, 0.0, 0.0],
                np.zeros(len(cfg.joint_names)),
            ]
        )
    )
    ee = cfg.end_effectors
    model = Humanoid(
        str(urdf),
        ee["left_hand"].parent_joint,
        ee["right_hand"].parent_joint,
        ee["left_foot"].parent_joint,
        ee["right_foot"].parent_joint,
        left_hand_ee_offset=ee["left_hand"].transform(),
        right_hand_ee_offset=ee["right_hand"].transform(),
        left_foot_ee_offset=ee["left_foot"].transform(),
        right_foot_ee_offset=ee["right_foot"].transform(),
        joint_ordering=cfg.joint_names,
        floating_base=floating_base,
        default_configuration=default_q,
        collision_data=collision,
    )
    return HumanoidModel(model, cfg, None if source is None else name)


__all__ = [
    "EE_NAMES",
    "FLOATING_JOINTS",
    "EndEffector",
    "HumanoidConfig",
    "HumanoidModel",
    "expand_link_pairs",
    "farthest_points",
    "format_config_json",
    "load_humanoid",
    "mirror_link",
    "resolve_humanoid_config",
    "resolve_sphere_source",
]
