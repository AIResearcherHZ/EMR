"""Humanoids with a dexterous hand on both wrists (the HOI robot), built from a robot config.

A config of kind ``"humanoid_with_hands"`` (``configs/robots/unitree_g1_sharpa_wave.json``, ``unitree_g1_dex5``,
``unitree_h2_sharpa_wave``, ``unitree_h2_dex5``, ``roboparty_rp1_rp_hand``) names

* ``body``: a humanoid config (``unitree_g1``, ``unitree_h2``, ``roboparty_rp1``): its URDF, evaluation model, end
effectors, sphere set and evaluation settings are reused; * ``hand``: a robot hand config (``sharpa_wave``,
``unitree_dex5``, ``rp_hand``): its right URDF and its palm link (the hand's root); * ``hand_mount``: where the right
hand's root sits in the body's right wrist link; the left mount follows by mirroring; * ``mirror``: ``body_axis`` (the
body's sagittal mirror in the link frames), ``hand_local`` (the reflection, in every hand link frame, that turns the
right hand into the left one) and ``rename`` (regex rules from right to left names); ``rename_right`` (optional): rules
that rename the right hand's links and joints too; * ``remove_body_meshes``: meshes of the body model that the hands
replace; * ``hand_collision.convex_slabs`` (optional): hand links whose non-convex collision mesh becomes one MuJoCo
geom per slab; * ``left_hand`` (optional): the vendor's own left hand (``urdf``, ``mount``) instead of the mirrored
right one; * ``collision_spheres`` / ``default_spheres``: the whole robot's sphere set.

The combined URDF (kinematics only) and the compiled MuJoCo model are cached (:func:`ensure_urdf`,
:func:`build_mj_model`); :func:`robot_pack` holds the joint names and limits the HOI methods use."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from emr import paths

KIND, SIDES = "humanoid_with_hands", ("right", "left")
CACHE_SUBDIR = "robots/hoi"
BUILD_VERSION = 1
PACK_VERSION = 2
_AXES = {"x": 0, "y": 1, "z": 2}
_CFG_MEMO: dict[tuple[str, str], HOIRobotConfig] = {}
_URDF_EL_MEMO: dict[tuple[str, str, str], tuple[list[ET.Element], list[ET.Element]]] = {}
_PACK_MEMO: dict[tuple[str, str, str], HOIRobotPack] = {}


def _as_cfg(x: str | HOIRobotConfig) -> HOIRobotConfig:
    return x if isinstance(x, HOIRobotConfig) else HOIRobotConfig.load(x)


@dataclass(frozen=True)
class HandMount:
    """The right hand's root link in the body's right wrist link."""

    parent_link: str
    rotation: np.ndarray
    translation: np.ndarray

    def transform(self) -> np.ndarray:
        """``[4, 4]`` the mount as a transform."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.rotation, self.translation
        return T


@dataclass(frozen=True)
class WristChain:
    """One wrist of a humanoid: its three revolute joints above the hand's mount parent, elbow side first, their limits
    and the wrist's canonical ``frame``."""

    joints: tuple[str, str, str]
    limits: np.ndarray
    frame: np.ndarray

    @property
    def canonical(self) -> bool:
        """``frame`` is the identity (the G1 / H2 roll, pitch +y, yaw +z wrist)."""
        return bool(np.array_equal(self.frame, np.eye(3)))


@dataclass(frozen=True)
class HOIRobotPack:
    """The joint names and limits of a humanoid with hands (body joints, then both hands'), its leg length and ankle
    height (cached on disk per robot)."""

    cfg: HOIRobotConfig
    body_joint_names: tuple[str, ...]
    full_joint_names: tuple[str, ...]
    full_q_min: np.ndarray
    full_q_max: np.ndarray
    robot_leg: float
    ankle_height: float


@dataclass(frozen=True)
class HOIRobotConfig:
    """Parsed ``configs/robots/<name>.json`` of kind ``humanoid_with_hands`` (module docstring)."""

    name: str
    body: str
    hand: str
    mount: HandMount
    body_mirror: np.ndarray
    hand_mirror: np.ndarray
    rename: tuple[tuple[str, str], ...]
    remove_body_meshes: tuple[str, ...]
    raw: dict[str, Any]
    path: str | None = None
    rename_right: tuple[tuple[str, str], ...] = ()
    left_urdf: str | None = None
    left_mount: HandMount | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> HOIRobotConfig:
        """The config of a parsed JSON ``data`` (``path``: its config-relative path)."""
        if data.get("kind") != KIND:
            raise ValueError(f"not a {KIND} config")
        m = data["hand_mount"]
        mirror = data.get("mirror", {})
        body_mirror = np.eye(3)
        body_mirror[_AXES[mirror.get("body_axis", "y")], _AXES[mirror.get("body_axis", "y")]] = -1.0
        if (hand_local := mirror.get("hand_local")) is None:
            from emr.tasks.dexterous.bimanual import ROBOT_LOCAL_MIRROR

            hand_mirror = np.asarray(ROBOT_LOCAL_MIRROR[data["hand"]], dtype=np.float64)
        else:
            hand_mirror = np.diag(np.asarray(hand_local, dtype=np.float64))
        rot = np.asarray(m["rotation"], dtype=np.float64)
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-9) or np.linalg.det(rot) < 0:
            raise ValueError(f"{data['name']}: hand_mount.rotation is not a rotation")
        left, left_mount = data.get("left_hand"), None
        if left is not None:
            from emr.robots.humanoid import mirror_link

            lrot = np.asarray(left["mount"]["rotation"], dtype=np.float64)
            if not np.allclose(lrot @ lrot.T, np.eye(3), atol=1e-9) or np.linalg.det(lrot) < 0:
                raise ValueError(f"{data['name']}: left_hand.mount.rotation is not a rotation")
            left_mount = HandMount(mirror_link(m["parent_link"]), lrot, np.asarray(left["mount"]["translation"], float))
        return cls(
            name=data["name"],
            body=data["body"],
            hand=data["hand"],
            mount=HandMount(m["parent_link"], rot, np.asarray(m["translation"], dtype=np.float64)),
            body_mirror=body_mirror,
            hand_mirror=hand_mirror,
            rename=tuple((str(a), str(b)) for a, b in mirror.get("rename", [["^right_", "left_"]])),
            remove_body_meshes=tuple(data.get("remove_body_meshes", ())),
            raw=dict(data),
            path=path,
            rename_right=tuple((str(a), str(b)) for a, b in mirror.get("rename_right", [])),
            left_urdf=None if left is None else str(left["urdf"]),
            left_mount=left_mount,
        )

    @classmethod
    def load(cls, name_or_path: str | os.PathLike[str]) -> HOIRobotConfig:
        """The config of a robot name or config path (memoised)."""
        from emr.robots.humanoid import resolve_humanoid_config

        p, cdir = resolve_humanoid_config(name_or_path).resolve(), paths.CONFIG_DIR.resolve()
        key = (str(p), str(cdir))
        if key not in _CFG_MEMO:
            _CFG_MEMO[key] = cls.from_dict(
                json.loads(p.read_text(encoding="utf-8")),
                p.relative_to(cdir).as_posix() if p.is_relative_to(cdir) else p.name,
            )
        return _CFG_MEMO[key]

    def left_name(self, name: str) -> str:
        """Left-hand name of a right-hand link / joint (``rename`` rules)."""
        out = name
        for pat, rep in self.rename:
            out = re.sub(pat, rep, out)
        if out == name:
            raise ValueError(f"{self.name}: rename rules leave {name!r} unchanged")
        return out

    def right_name(self, name: str) -> str:
        """Right-hand name of a link / joint of the hand's URDF (``rename_right`` rules; none: unchanged)."""
        for pat, rep in self.rename_right:
            name = re.sub(pat, rep, name)
        return name

    def hand_name(self, name: str, side: str) -> str:
        """The robot's name of a right-hand URDF link / joint on ``side``."""
        return self.right_name(name) if side == "right" else self.left_name(name)

    def own_left(self) -> bool:
        """The left hand is the vendor's left URDF (``left_hand``), not the right one mirrored."""
        return self.left_urdf is not None

    def mount_transform(self, side: str) -> np.ndarray:
        """``[4, 4]`` hand root in its wrist link (left: ``left_hand.mount``, else the mirrored right mount)."""
        if side == "right":
            return self.mount.transform()
        if self.left_mount is not None:
            return self.left_mount.transform()
        W, M = np.eye(4), np.eye(4)
        W[:3, :3], M[:3, :3] = self.body_mirror, self.hand_mirror
        return W @ self.mount.transform() @ M

    def mount_parent(self, side: str) -> str:
        """The body link the side's hand is mounted on."""
        from emr.robots.humanoid import mirror_link

        return self.mount.parent_link if side == "right" else mirror_link(self.mount.parent_link)

    def _body_joints_by_child(self) -> dict[str, ET.Element]:
        out: dict[str, ET.Element] = {}
        for j in ET.parse(self.body_config().urdf_path).getroot().iter("joint"):
            child = j.find("child")
            if child is not None and (link := child.get("link")) is not None:
                out[link] = j
        return out

    def wrist_chain(self, side: str) -> WristChain:
        """The side's wrist (:class:`WristChain`): the body URDF's three revolute joints above the hand's mount parent,
        elbow side first; the first turns about the forearm axis, the other two about the link y and z axes in either
        order and with either sign."""
        by_child = self._body_joints_by_child()
        link = self.mount_parent(side)
        chain = []
        between = []
        while len(chain) < 3:
            if (j := by_child.get(link)) is None:
                raise ValueError(f"{self.name}: fewer than 3 joints above {self.mount_parent(side)}")
            if j.get("type") in ("revolute", "continuous"):
                chain.append(j)
            between.append(j)
            link = j.find("parent").get("link")
        chain = chain[::-1]
        for j in between:
            rpy = np.asarray(
                (org.get("rpy", "0 0 0") if (org := j.find("origin")) is not None else "0 0 0").split(), float
            )
            if not np.allclose(rpy, 0.0):
                raise ValueError(f"{self.name}: wrist joint {j.get('name')} has a rotated origin (rpy {rpy.tolist()})")
        axes = [
            a / np.linalg.norm(a)
            for a in (
                np.asarray((j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split(), float)
                for j in chain
            )
        ]
        coord = [int(np.argmax(np.abs(a))) for a in axes]
        if (
            any(not np.isclose(abs(a[c]), 1.0) for a, c in zip(axes, coord, strict=True))
            or coord[0] != 0
            or sorted(coord[1:]) != [1, 2]
        ):
            raise ValueError(
                f"{self.name}: the {side} wrist joints {[j.get('name') for j in chain]} turn about "
                f"{[a.tolist() for a in axes]}: a roll about x then y and z (either order) is needed"
            )
        limits = np.array(
            [
                (-np.inf, np.inf)
                if (lim := j.find("limit")) is None or j.get("type") == "continuous"
                else (float(lim.get("lower")), float(lim.get("upper")))
                for j in chain
            ],
            float,
        )
        e_x = np.eye(3)[0]
        return WristChain(
            tuple(j.get("name") for j in chain),
            limits,
            np.stack([e_x, -np.cross(e_x, axes[2]), np.cross(e_x, axes[1])]),
        )

    def forearm_links(self, side: str) -> tuple[str, ...]:
        """The side's forearm: the body links from the hand's mount parent up to the elbow link, the mount
        parent first."""
        by_child = self._body_joints_by_child()
        link: str | None = self.mount_parent(side)
        out: list[str] = []
        n_rev = 0
        while link is not None:
            out.append(link)
            if (j := by_child.get(link)) is None or n_rev == 3:
                return tuple(out)
            n_rev += j.get("type") in ("revolute", "continuous")
            parent = j.find("parent")
            link = parent.get("link") if parent is not None else None
        return tuple(out)

    def wrist_limits(self, side: str) -> np.ndarray:
        """``[3, 2]`` lower / upper limits (rad) of the side's wrist joints (:meth:`wrist_chain`), elbow side first."""
        return self.wrist_chain(side).limits

    def hand_config(self) -> Any:
        """The hand's robot config."""
        from emr.robots.config import RobotConfig

        return RobotConfig.load(self.hand)

    def hand_urdf_path(self, side: str = "right") -> Path:
        """The URDF a hand is built from: the hand config's (right) one; the left hand's own (``left_hand.urdf``) for
        ``side="left"`` when given."""
        return paths.ASSETS_DIR / (
            self.left_urdf if side == "left" and self.left_urdf is not None else self.hand_config().urdf
        )

    def body_config(self) -> Any:
        """The body's humanoid config."""
        from emr.robots.humanoid import HumanoidConfig

        return HumanoidConfig.load(self.body)


def _rpy_matrix(text: str | None) -> np.ndarray:
    return Rotation.from_euler("xyz", [float(x) for x in (text or "0 0 0").split()]).as_matrix()


def _fmt(values: Any) -> str:
    return " ".join(f"{float(x):.12g}" for x in np.asarray(values).ravel())


def _quat_of(R: np.ndarray) -> list[float]:
    return Rotation.from_matrix(R).as_quat(scalar_first=True).tolist()


def _rot_of(q: Any) -> np.ndarray:
    return Rotation.from_quat(np.asarray(q, float), scalar_first=True).as_matrix()


def _urdf_rel(fn: str) -> str:
    return fn[10:].split("/", 1)[1] if fn.startswith("package://") else fn


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(R).as_euler("xyz")


def _mirror_origin(el: ET.Element | None, M: np.ndarray) -> None:
    if el is not None:
        el.set("xyz", _fmt(M @ np.array([float(x) for x in el.get("xyz", "0 0 0").split()])))
        el.set("rpy", _fmt(_euler_xyz(M @ _rpy_matrix(el.get("rpy")) @ M)))


def _strip_geometry(link: ET.Element) -> None:
    for tag in ("visual", "collision"):
        for child in list(link.findall(tag)):
            link.remove(child)


def hand_urdf_elements(cfg: HOIRobotConfig, side: str) -> tuple[list[ET.Element], list[ET.Element]]:
    """Links and joints of one hand (geometry stripped), renamed per side; the left ones mirrored, or taken from the
    vendor's left URDF (``left_hand``) as they are."""
    urdf_path = cfg.hand_urdf_path(side)
    mkey = (cfg.name, side, str(urdf_path))
    if mkey not in _URDF_EL_MEMO:
        root = ET.parse(urdf_path).getroot()
        links, joints = [copy.deepcopy(lk) for lk in root.iter("link")], [copy.deepcopy(j) for j in root.iter("joint")]
        M = cfg.hand_mirror
        mirrored = side == "left" and not cfg.own_left()
        rename = side == "left" or bool(cfg.rename_right)
        for lk in links:
            _strip_geometry(lk)
            if rename:
                lk.set("name", cfg.hand_name(lk.get("name"), side))
            if mirrored and (inert := lk.find("inertial")) is not None:
                _mirror_origin(inert.find("origin"), M)
                if (t := inert.find("inertia")) is not None:
                    k = {a: float(t.get(a, 0.0)) for a in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
                    Inn = (
                        M
                        @ np.array(
                            [
                                [k["ixx"], k["ixy"], k["ixz"]],
                                [k["ixy"], k["iyy"], k["iyz"]],
                                [k["ixz"], k["iyz"], k["izz"]],
                            ]
                        )
                        @ M
                    )
                    for a, (i, j) in (
                        ("ixx", (0, 0)),
                        ("ixy", (0, 1)),
                        ("ixz", (0, 2)),
                        ("iyy", (1, 1)),
                        ("iyz", (1, 2)),
                        ("izz", (2, 2)),
                    ):
                        t.set(a, f"{Inn[i, j]:.12g}")
        for j in joints:
            if rename:
                j.set("name", cfg.hand_name(j.get("name"), side))
                for tag in ("parent", "child"):
                    j.find(tag).set("link", cfg.hand_name(j.find(tag).get("link"), side))
            if mirrored:
                _mirror_origin(j.find("origin"), M)
                if (ax := j.find("axis")) is not None:
                    ax.set("xyz", _fmt(-M @ np.array([float(x) for x in ax.get("xyz").split()])))
            for el in list(j.findall("mimic")):
                el.set("joint", cfg.hand_name(el.get("joint"), side))
        _URDF_EL_MEMO[mkey] = (links, joints)
    links, joints = _URDF_EL_MEMO[mkey]
    return [copy.deepcopy(lk) for lk in links], [copy.deepcopy(j) for j in joints]


def hand_joint_children(cfg: HOIRobotConfig, side: str) -> dict[str, str]:
    """Movable joints of one hand (URDF order) -> their child links."""
    out: dict[str, str] = {}
    for j in hand_urdf_elements(cfg, side)[1]:
        if j.get("type") != "fixed":
            name, child = j.get("name"), j.find("child")
            if name is not None and child is not None and (link := child.get("link")) is not None:
                out[name] = link
    return out


def combined_urdf_text(cfg: HOIRobotConfig) -> str:
    """URDF of the whole robot without geometry (kinematics and inertials only, nothing absolute)."""
    g1 = ET.parse(cfg.body_config().urdf_path).getroot()
    out = ET.Element("robot", name=cfg.name)
    drop = set(cfg.remove_body_meshes)
    for lk in g1.iter("link"):
        if lk.get("name") not in drop:
            lk = copy.deepcopy(lk)
            _strip_geometry(lk)
            out.append(lk)
    for j in g1.iter("joint"):
        if j.find("child").get("link") not in drop:
            out.append(copy.deepcopy(j))
    palm = cfg.hand_config().palm_link
    for side in SIDES:
        links, joints = hand_urdf_elements(cfg, side)
        out.extend(links)
        mount, T = ET.SubElement(out, "joint", name=f"{side}_hand_mount_joint", type="fixed"), cfg.mount_transform(side)
        ET.SubElement(mount, "origin", xyz=_fmt(T[:3, 3]), rpy=_fmt(_euler_xyz(T[:3, :3])))
        ET.SubElement(mount, "parent", link=cfg.mount_parent(side))
        ET.SubElement(mount, "child", link=cfg.hand_name(palm, side))
        out.extend(joints)
    ET.indent(out)
    return ET.tostring(out, encoding="unicode")


def build_key(cfg: HOIRobotConfig) -> str:
    """Hash of everything the derived URDF depends on."""
    h = hashlib.sha1(json.dumps({"v": BUILD_VERSION, "cfg": cfg.raw}, sort_keys=True, default=str).encode())
    h.update(cfg.body_config().urdf_path.read_bytes() + cfg.hand_urdf_path().read_bytes())
    if cfg.own_left():
        h.update(cfg.hand_urdf_path("left").read_bytes())
    return h.hexdigest()[:12]


def ensure_urdf(cfg: HOIRobotConfig) -> str:
    """Write the combined URDF to the cache if missing; returns its ``cache:`` source string."""
    rel = f"{CACHE_SUBDIR}/{cfg.name}_{build_key(cfg)}.urdf"
    if not (path := paths.CACHE_DIR / rel).is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        tmp.write_text('<?xml version="1.0"?>\n' + combined_urdf_text(cfg) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return f"cache:{rel}"


def robot_pack(name_or_cfg: str | HOIRobotConfig) -> HOIRobotPack:
    """The :class:`HOIRobotPack` of a robot (process memo, then the disk cache, else built)."""
    cfg = _as_cfg(name_or_cfg)
    pkey = (cfg.name, str(paths.ASSETS_DIR), str(paths.CACHE_DIR))
    if pkey in _PACK_MEMO:
        return _PACK_MEMO[pkey]
    cache_path = paths.CACHE_DIR / CACHE_SUBDIR / f"{cfg.name}_{build_key(cfg)}.pack.npz"
    if cache_path.is_file():
        with np.load(cache_path) as d:
            meta = json.loads(str(d["meta"]))
            if meta.get("pack_version") == PACK_VERSION:
                _PACK_MEMO[pkey] = HOIRobotPack(
                    cfg,
                    tuple(meta["body_joints"]),
                    tuple(meta["full_joints"]),
                    np.asarray(d["q_min"], float),
                    np.asarray(d["q_max"], float),
                    float(meta["robot_leg"]),
                    float(meta["ankle_height"]),
                )
                return _PACK_MEMO[pkey]
    body_cfg, urdf_path = cfg.body_config(), paths.CACHE_DIR / ensure_urdf(cfg)[6:]
    body_joints = tuple(body_cfg.joint_names)
    full_joints = body_joints + hand_joints(cfg, "right") + hand_joints(cfg, "left")
    lmap = {
        j.get("name"): (-np.inf, np.inf)
        if (lim := j.find("limit")) is None or j.get("type") == "continuous"
        else (float(lim.get("lower", -np.inf)), float(lim.get("upper", np.inf)))
        for j in ET.parse(urdf_path).getroot().iter("joint")
        if j.get("type") != "fixed"
    }
    q_min = np.array([lmap[n][0] for n in full_joints], float)
    q_max = np.array([lmap[n][1] for n in full_joints], float)
    broot = ET.parse(body_cfg.urdf_path).getroot()
    children = {}
    has_p = set()
    for j in broot.iter("joint"):
        c, T = j.find("child").get("link"), np.eye(4)
        has_p.add(c)
        if (org := j.find("origin")) is not None:
            T[:3, :3], T[:3, 3] = _rpy_matrix(org.get("rpy")), [float(x) for x in org.get("xyz", "0 0 0").split()]
        children.setdefault(j.find("parent").get("link"), []).append((c, T))
    roots = list({lk.get("name") for lk in broot.iter("link")} - has_p)
    poses, stack = {r: np.eye(4) for r in roots}, list(roots)
    while stack:
        for c, T in children.get(p := stack.pop(), ()):
            poses[c] = poses[p] @ T
            stack.append(c)
    from emr.tasks.locomotion.config import load_locomotion_config
    from emr.tasks.locomotion.engine import chain_length

    lcfg = load_locomotion_config("smplx", body_cfg.name)
    robot_leg = float(np.mean([chain_length([poses[lk][:3, 3] for lk in ch]) for ch in lcfg.scaling.leg.robot]))
    pack = HOIRobotPack(cfg, body_joints, full_joints, q_min, q_max, robot_leg, float(body_cfg.ankle_height))
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp,
            q_min=q_min,
            q_max=q_max,
            meta=np.asarray(
                json.dumps(
                    {
                        "pack_version": PACK_VERSION,
                        "body_joints": list(body_joints),
                        "full_joints": list(full_joints),
                        "robot_leg": robot_leg,
                        "ankle_height": pack.ankle_height,
                    }
                )
            ),
        )
        os.replace(tmp, cache_path)
    except OSError:
        pass
    _PACK_MEMO[pkey] = pack
    return pack


def humanoid_dict(data: dict[str, Any], path: str | None = None) -> dict[str, Any]:
    """A humanoid config dict (``HumanoidConfig.from_dict``) for a ``humanoid_with_hands`` config: the body's fields,
    the combined URDF, the hands' joints, the whole robot's sphere set and an evaluation entry that builds the MuJoCo
    model in memory."""
    cfg = HOIRobotConfig.from_dict(data, path)
    body = json.loads(paths.CONFIG_DIR.joinpath(cfg.body_config().path).read_text(encoding="utf-8"))
    out = {k: v for k, v in body.items() if k not in ("collision_spheres", "default_spheres", "self_collision")}
    out.update(
        name=cfg.name,
        description=data.get("description", ""),
        urdf=ensure_urdf(cfg),
        mjcf=None,
        joint_to_child={
            **body["joint_to_child"],
            **hand_joint_children(cfg, "right"),
            **hand_joint_children(cfg, "left"),
        },
    )
    if "collision_spheres" in data:
        out["collision_spheres"], out["default_spheres"] = data["collision_spheres"], data.get("default_spheres")
    ev = {**body.get("evaluation", {}), **data.get("evaluation", {}), "builder": KIND, "hoi_config": path or cfg.name}
    ev.pop("model", None)
    out["evaluation"] = ev
    return out


def _fix_collision_meshes(spec: Any, urdf: Path) -> None:
    col_files = {
        lk.get("name"): [
            None if (m := c.find("geometry/mesh")) is None else _urdf_rel(m.get("filename"))
            for c in lk.findall("collision")
        ]
        for lk in ET.parse(urdf).getroot().iter("link")
    }
    meshes = {me.name: me for me in spec.meshes}
    for b in spec.bodies:
        if not (files := col_files.get(b.name)):
            continue
        geoms = [g for g in b.geoms if g.contype or g.conaffinity]
        if len(geoms) != len(files):
            raise ValueError(f"{urdf.name}: {b.name} has {len(geoms)} collision geoms, its URDF {len(files)}")
        for g, rel in zip(geoms, files, strict=True):
            if rel is None or not g.meshname or meshes[g.meshname].file == str(urdf.parent / rel):
                continue
            if (name := f"{Path(rel).stem}_collision") not in meshes:
                me = spec.add_mesh(name=name, file=str(urdf.parent / rel))
                me.scale = meshes[g.meshname].scale
                meshes[name] = me
            g.meshname = name


def _build_slab_arrays(
    file_path: str, scale: np.ndarray, axis: int, slab: float, pad: float, n_samp: int
) -> dict[str, np.ndarray]:
    import trimesh

    tm = trimesh.load(file_path, force="mesh", process=False)
    tm.vertices = np.asarray(tm.vertices, dtype=np.float64) * scale
    v = np.concatenate([np.asarray(tm.vertices), np.asarray(trimesh.sample.sample_surface_even(tm, n_samp, seed=0)[0])])
    verts = []
    faces = []
    v_cnt = []
    f_cnt = []
    ks = []
    for k, a in enumerate(np.arange(v[:, axis].min(), v[:, axis].max(), slab)):
        if (sel := (v[:, axis] >= a - pad) & (v[:, axis] <= a + slab + pad)).sum() >= 4:
            hull = trimesh.convex.convex_hull(v[sel])
            hv, hf = np.asarray(hull.vertices, float).ravel(), np.asarray(hull.faces, np.int64).ravel()
            verts.append(hv)
            faces.append(hf)
            v_cnt.append(len(hv))
            f_cnt.append(len(hf))
            ks.append(k)
    return {
        "verts": np.concatenate(verts),
        "faces": np.concatenate(faces),
        "v_cnt": np.asarray(v_cnt, np.int64),
        "f_cnt": np.asarray(f_cnt, np.int64),
        "ks": np.asarray(ks, np.int64),
    }


def _convex_slabs(spec: Any, slabs: dict[str, Any]) -> None:
    if not slabs:
        return
    import mujoco

    from emr.array_cache import array_key, cached_arrays

    meshes = {me.name: me for me in spec.meshes}
    for link, opt in slabs.items():
        if (body := spec.body(link)) is None:
            raise ValueError(f"convex_slabs: no link {link!r}")
        if not (geoms := [g for g in body.geoms if (g.contype or g.conaffinity) and g.meshname]):
            raise ValueError(f"convex_slabs: {link} has no collision mesh")
        axis = _AXES[opt.get("axis", "y")]
        slab = float(opt.get("slab_m", 0.005))
        pad = float(opt.get("pad_m", 0.001))
        n_samp = int(opt.get("samples", 40000))
        for g in geoms:
            src, sc = meshes[g.meshname], np.asarray(meshes[g.meshname].scale, dtype=np.float64)
            skey = array_key("hoi_convex_slabs_v1", Path(src.file).read_bytes(), sc, axis, slab, pad, n_samp)
            dat = cached_arrays(
                "hoi_convex_slabs",
                skey,
                lambda f=src.file, s=sc, ax=axis, sl=slab, pd=pad, ns=n_samp: _build_slab_arrays(f, s, ax, sl, pd, ns),
            )
            v_off = f_off = 0
            for idx, (k, vc, fc) in enumerate(zip(dat["ks"], dat["v_cnt"], dat["f_cnt"], strict=True)):
                me = spec.add_mesh(name=f"{src.name}_slab{int(k):02d}")
                me.uservert = dat["verts"][v_off : v_off + int(vc)].tolist()
                me.userface = dat["faces"][f_off : f_off + int(fc)].tolist()
                v_off, f_off = v_off + int(vc), f_off + int(fc)
                if idx == 0:
                    g.meshname = me.name
                else:
                    body.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=me.name,
                        pos=g.pos,
                        quat=g.quat,
                        contype=g.contype,
                        conaffinity=g.conaffinity,
                        group=g.group,
                        rgba=g.rgba,
                    )


def _couple_spec(cfg: HOIRobotConfig, spec: Any) -> None:
    if not (coupling := cfg.hand_config().joint_coupling):
        return
    import mujoco

    eqs = {e.name1: e for e in spec.equalities if e.type == mujoco.mjtEq.mjEQ_JOINT}
    for joint, c in coupling.items():
        if (e := eqs.get(joint)) is None or e.name2 != c.source:
            raise ValueError(f"{cfg.name}: coupled joint {joint!r} has no URDF mimic of {c.source!r}")
        data = np.zeros(max(len(e.data), 5), dtype=np.float64)
        data[5:], data[: len(c.polycoef)] = np.asarray(e.data, dtype=np.float64)[5:], c.polycoef
        e.data = data


def _rename_spec(cfg: HOIRobotConfig, spec: Any, side: str) -> None:
    for me in spec.meshes:
        old, me.name = me.name, cfg.hand_name(me.name, side)
        for g in spec.geoms:
            if g.meshname == old:
                g.meshname = me.name
    for g in spec.geoms:
        if g.name:
            g.name = cfg.hand_name(g.name, side)
    for b in spec.bodies:
        if b.name != "world":
            b.name = cfg.hand_name(b.name, side)
    for j in spec.joints:
        j.name = cfg.hand_name(j.name, side)
    for e in spec.equalities:
        e.name1, e.name2 = cfg.hand_name(e.name1, side), cfg.hand_name(e.name2, side)


def _urdf_spec(path: Path) -> tuple[Any, bool]:
    import mujoco

    root = ET.parse(path).getroot()
    mj = root.find("mujoco")
    comp = mj.find("compiler") if mj is not None else None
    if comp is not None and comp.get("discardvisual", "").lower() == "false":
        return mujoco.MjSpec.from_file(str(path)), False
    mj = ET.SubElement(root, "mujoco") if mj is None else mj
    comp = ET.SubElement(mj, "compiler") if comp is None else comp
    comp.set("discardvisual", "false")
    comp.attrib.setdefault("strippath", "false")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.meshdir = str(path.parent)
    return spec, True


def _hand_spec(cfg: HOIRobotConfig, side: str) -> Any:
    import trimesh

    urdf = cfg.hand_urdf_path(side)
    spec, _ = _urdf_spec(urdf)
    rels = [_urdf_rel(el.get("filename")) for el in ET.parse(urdf).getroot().iter("mesh")]
    for me in spec.meshes:
        me.file = str(urdf.parent / "meshes" / Path(me.file).name)
        if not Path(me.file).is_file():
            me.file = str(urdf.parent / next(r for r in rels if Path(r).name == Path(me.file).name))
    _fix_collision_meshes(spec, urdf)
    _convex_slabs(spec, cfg.raw.get("hand_collision", {}).get("convex_slabs", {}))
    _couple_spec(cfg, spec)
    if side == "right" or cfg.own_left():
        if side == "left" or cfg.rename_right:
            _rename_spec(cfg, spec, side)
        return spec
    M, meshes = cfg.hand_mirror, {}
    for me in list(spec.meshes):
        tm = (
            trimesh.load(me.file, force="mesh", process=False)
            if me.file
            else trimesh.Trimesh(
                np.asarray(me.uservert, float).reshape(-1, 3),
                np.asarray(me.userface, np.int64).reshape(-1, 3),
                process=False,
            )
        )
        v = (np.asarray(tm.vertices, float) * np.asarray(me.scale, float)) @ M
        f = np.asarray(tm.faces, np.int64)[:, ::-1]
        old = me.name
        me.name = f"{side}_{old}" if not old.startswith("right_") else cfg.left_name(old)
        me.file = ""
        me.scale = [1.0, 1.0, 1.0]
        me.uservert = v.ravel().tolist()
        me.userface = f.ravel().tolist()
        meshes[old] = me.name
    for g in spec.geoms:
        if g.meshname:
            g.meshname = meshes.get(g.meshname, g.meshname)
        g.pos, g.quat = (M @ np.asarray(g.pos)).tolist(), _quat_of(M @ _rot_of(g.quat) @ M)
        if g.name:
            g.name = cfg.hand_name(g.name, side) if re.search(cfg.rename[0][0], g.name) else f"{side}_{g.name}"
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.name, b.pos, b.quat = (
            cfg.left_name(b.name),
            (M @ np.asarray(b.pos)).tolist(),
            _quat_of(M @ _rot_of(b.quat) @ M),
        )
        b.ipos, b.iquat = (M @ np.asarray(b.ipos)).tolist(), _quat_of(M @ _rot_of(b.iquat) @ M)
        fi = np.asarray(b.fullinertia, float)
        if np.any(fi != 0) and not np.all(np.isnan(fi)):
            Inn = M @ np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]]) @ M
            b.fullinertia = [Inn[0, 0], Inn[1, 1], Inn[2, 2], Inn[0, 1], Inn[0, 2], Inn[1, 2]]
    for j in spec.joints:
        j.name, j.axis, j.pos = (
            cfg.left_name(j.name),
            (-M @ np.asarray(j.axis)).tolist(),
            (M @ np.asarray(j.pos)).tolist(),
        )
    for e in spec.equalities:
        e.name1, e.name2 = cfg.left_name(e.name1), cfg.left_name(e.name2)
    return spec


def build_mj_spec(name_or_cfg: str | HOIRobotConfig = "unitree_g1_sharpa_wave") -> Any:
    """MjSpec of the whole robot: the body's MJCF without ``remove_body_meshes``, both hands attached at their mounts
    (built in memory)."""
    import mujoco

    from emr.eval.robot_model import evaluation_model_path

    cfg = _as_cfg(name_or_cfg)
    body = cfg.body_config()
    path = evaluation_model_path(body)
    urdf = path.suffix.lower() == ".urdf"
    spec, added = _urdf_spec(path) if urdf else (mujoco.MjSpec.from_file(str(path)), False)
    if urdf:
        if not added:
            spec.meshdir = ""
        spec.compiler.discardvisual, spec.compiler.fusestatic = False, False
        root = spec.body(body.root_link)
        if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints):
            root.add_freejoint()
    for g in list(spec.geoms):
        if g.meshname in cfg.remove_body_meshes:
            spec.delete(g)
    for me in list(spec.meshes):
        if me.name in cfg.remove_body_meshes:
            spec.delete(me)
    for name in cfg.remove_body_meshes:
        if (b := spec.body(name)) is not None and not list(b.bodies) and not list(b.geoms):
            spec.delete(b)
    palm = cfg.hand_config().palm_link
    for side in SIDES:
        hs, T = _hand_spec(cfg, side), cfg.mount_transform(side)
        frame = spec.body(cfg.mount_parent(side)).add_frame(pos=T[:3, 3].tolist(), quat=_quat_of(T[:3, :3]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame.attach_body(hs.body(cfg.hand_name(palm, side)), "", "")
    return spec


def _save_mjb(m: Any, mjb_path: Path | None) -> None:
    if mjb_path is not None:
        import mujoco

        try:
            mjb_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = mjb_path.with_name(f"{mjb_path.stem}.{os.getpid()}.tmp.mjb")
            mujoco.mj_saveModel(m, str(tmp), None)
            os.replace(tmp, mjb_path)
        except Exception:
            pass


def compile_spec(spec: Any) -> Any:
    """``spec.compile()`` without MuJoCo's "empty prefix" warning (the hands' names are unique)."""
    import mujoco

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*empty prefix.*")
        try:
            h = hashlib.sha1(f"mj={mujoco.__version__}|dir={spec.meshdir}|".encode() + spec.to_xml().encode())
            for me in spec.meshes:
                h.update(f"{me.name}:{me.file}:{len(me.uservert)}:{len(me.userface)};".encode())
                if me.uservert:
                    h.update(np.asarray(me.uservert[:: max(1, len(me.uservert) // 32)], np.float32).tobytes())
            mjb_path: Path | None = paths.CACHE_DIR / CACHE_SUBDIR / f"mjspec_{h.hexdigest()[:16]}.mjb"
            if mjb_path.is_file():
                return mujoco.MjModel.from_binary_path(str(mjb_path))
        except Exception:
            mjb_path = None
        m = spec.compile()
    _save_mjb(m, mjb_path)
    return m


def build_mj_model(name_or_cfg: str | HOIRobotConfig = "unitree_g1_sharpa_wave") -> Any:
    """The compiled MuJoCo model of a humanoid with hands (:func:`build_mj_spec`; cached as ``.mjb``)."""
    import mujoco

    cfg = _as_cfg(name_or_cfg)
    mjb_path = paths.CACHE_DIR / CACHE_SUBDIR / f"{cfg.name}_{build_key(cfg)}_{mujoco.__version__}.mjb"
    if mjb_path.is_file():
        return mujoco.MjModel.from_binary_path(str(mjb_path))
    m = compile_spec(build_mj_spec(cfg))
    _save_mjb(m, mjb_path)
    return m


def hand_links(name_or_cfg: str | HOIRobotConfig, side: str) -> tuple[str, ...]:
    """Every link of one hand (fixed ones included), in URDF order."""
    return tuple(name for lk in hand_urdf_elements(_as_cfg(name_or_cfg), side)[0] if (name := lk.get("name")))


def hand_joints(name_or_cfg: str | HOIRobotConfig, side: str) -> tuple[str, ...]:
    """Movable joints of one hand in its URDF order: the hand robot's ``q[6:]`` order, coupled followers included."""
    return tuple(hand_joint_children(_as_cfg(name_or_cfg), side))


def hand_followers(hand: Any) -> tuple[tuple[str, int, tuple[float, ...]], ...]:
    """The moving joints of a hand model that follow an actuated one, by a URDF ``<mimic>`` or the config's
    ``joint_coupling``: ``(URDF joint name, column of its source in the hand's joint angles, polynomial coefficients,
    constant first)``."""
    return tuple(
        (n, int(src), tuple(float(c) for c in coef))
        for n, (src, coef) in hand.joint_coupling.items()
        if n not in hand.joint_index
    )


def follower_value(coef: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    """A follower's angle at its source's angles ``x``: ``sum_k coef[k] x**k`` (Horner)."""
    x = np.asarray(x, dtype=np.float64)
    out = 0.0 * x + coef[-1]
    for c in reversed(coef[:-1]):
        out = out * x + c
    return out


__all__ = [
    "KIND",
    "SIDES",
    "HOIRobotConfig",
    "HOIRobotPack",
    "HandMount",
    "WristChain",
    "build_mj_model",
    "build_mj_spec",
    "combined_urdf_text",
    "compile_spec",
    "ensure_urdf",
    "follower_value",
    "hand_followers",
    "hand_joints",
    "hand_links",
    "humanoid_dict",
    "robot_pack",
]
