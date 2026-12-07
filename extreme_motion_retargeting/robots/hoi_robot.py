"""Humanoids with a dexterous hand on both wrists (the HOI robot), built from a robot config.

A config of kind ``"humanoid_with_hands"`` (``configs/robots/unitree_g1_sharpa_wave.json``; the grid
body {G1, H2} x hand {SHARPA Wave, Dex5-1}: ``unitree_g1_sharpa_wave``, ``unitree_g1_dex5``,
``unitree_h2_sharpa_wave``, ``unitree_h2_dex5``) names

* ``body``: a humanoid config (``unitree_g1``, ``unitree_h2``): its URDF, evaluation model (G1: its
  MJCF; H2: ``H2.urdf`` compiled by MuJoCo, fixed links kept as bodies), end effectors, sphere set
  and evaluation settings are reused;
* ``hand``: a robot hand config (``sharpa_wave``, ``unitree_dex5``): its right URDF and its palm
  link (the hand's root);
* ``hand_mount``: where the right hand's root sits in the body's right wrist link (rotation and
  translation); the left mount follows by mirroring;
* ``mirror``: ``body_axis`` (the body's sagittal mirror in the link frames, G1: y),
  ``hand_local`` (the reflection, in every hand link frame, that turns the right hand into the left
  one; SHARPA Wave: across its base y axis, as
  :data:`extreme_motion_retargeting.tasks.dexterous.bimanual.ROBOT_LOCAL_MIRROR`) and ``rename``
  (regex rules from right to left names, ``[["^right_", "left_"]]``; Dex5, whose names carry no
  side prefix: ``[["^", "left_"]]``);
* ``remove_body_meshes``: meshes of the body model that the hands replace (the G1 rubber hands; the
  H2 hand links, whose links also leave both models);
* ``hand_collision.convex_slabs`` (optional): hand links whose non-convex collision mesh becomes one
  MuJoCo geom per slab (the Dex5 palm; MuJoCo collides every mesh as its convex hull);
* ``mirror.rename_right`` (optional): regex rules that rename the right hand's links and joints too
  (RP Hand on RP1: ``[["^", "rh_"]]``, the names of the vendor's ``rp1_hand.urdf``; its palm
  ``base_link`` would clash with the body's root); without them the right hand keeps its URDF names;
* ``left_hand`` (optional): the vendor's own left hand instead of the mirrored right one: ``urdf``
  (the left URDF, the same joints as the right one with the same angles; links and joints renamed
  by ``mirror.rename``, nothing reflected) and ``mount`` (``rotation`` / ``translation`` of its root
  in the left wrist link, in place of the mirrored right mount). RoboParty RP1 + RP Hand: the
  vendor's DH116S left hand and mount of ``rp1_hand.urdf`` (the left hand is not an exact mirror
  image of the right one);
* ``collision_spheres`` / ``default_spheres``: the sphere set of the whole robot
  (``scripts/setup/build_hoi_robot.py`` writes it: the body's fitted spheres plus spheres fitted to
  the hands' collision meshes, and the self-collision link pairs).

Without ``left_hand``, the left hand is the right one reflected: every link frame ``T_left = W T_right M`` with ``W`` the
body's mirror and ``M = hand_local``. In a URDF that is ``origin -> M origin M`` (rotation ``M R M``,
translation ``M p``) and ``axis -> -M axis`` with the same joint angles and limits, so a joint
angle vector of the right hand means the mirrored pose on the left hand. (The dexterous task's
:func:`~extreme_motion_retargeting.tasks.dexterous.bimanual.left_from_mirrored` maps to the vendor's
left URDF instead; for SHARPA Wave that is the same; for Dex5 it negates some joints
(``LEFT_NEGATED_JOINTS``): use the mirrored-scene angles as they are with this model, and negate
those five joints of angles meant for the vendor's left URDF.) The left mount is ``W A_right M``
(``left_hand.mount`` when given).

Coupled hand joints (URDF ``<mimic>`` followers, or the hand config's ``joint_coupling``, RP Hand's
quadratic laws): both models carry every moving joint; ``q`` holds the followers' angles too, set by
their law from their source (:func:`hand_followers`, :func:`follower_value`); the MuJoCo model
carries the laws as ``<equality><joint polycoef>`` (the config's polynomial replaces the URDF's
linear mimic). frax treats a follower as a joint of its own: the HOI solvers hold the finger joints
fixed.

Two models of the same robot, equal in their kinematics (``tests/test_hoi_robot.py``):

* frax: a URDF without geometry (body + both hands + fixed mount joints), written on demand to
  ``<cache>/robots/hoi/<name>_<hash>.urdf``; :func:`load_hoi_humanoid` (or
  :func:`extreme_motion_retargeting.robots.humanoid.load_humanoid` with the robot name) builds the
  frax humanoid. ``q = [base position, base quaternion wxyz, body joints, right hand joints, left
  hand joints]``.
* MuJoCo: the body's MJCF with the hands attached through ``MjSpec`` at the same mounts, built in
  memory (:func:`build_mj_spec`; the left hand's meshes are mirrored in memory, nothing is
  written). The evaluation model (:class:`extreme_motion_retargeting.eval.robot_model.MjRobotModel`)
  and the renderer use it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths

KIND = "humanoid_with_hands"
SIDES: tuple[str, ...] = ("right", "left")
CACHE_SUBDIR = "robots/hoi"
BUILD_VERSION = 1
_AXES = {"x": 0, "y": 1, "z": 2}


def _is_hoi_dict(data: dict[str, Any]) -> bool:
    return data.get("kind") == KIND


@dataclass(frozen=True)
class HandMount:
    """The right hand's root link in the body's right wrist link."""

    parent_link: str
    rotation: np.ndarray  # [3, 3]
    translation: np.ndarray  # [3]

    def transform(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.rotation, self.translation
        return T


@dataclass(frozen=True)
class WristChain:
    """One wrist of a humanoid: its three revolute joints above the hand's mount parent, elbow side first.

    The forearm direction (the elbow link's x axis, the roll axis) read in the mount parent's frame is
    ``a = frame^T (cos q3 cos q2, -sin q3 cos q2, sin q2)`` at the angles ``q2`` / ``q3`` of the second and
    third joint, whatever their axes' order and signs; ``frame a`` is that canonical vector (``frame`` = I on
    G1 and H2, whose wrists turn roll, pitch +y, yaw +z), so ``q2 = asin((frame a)_z)`` and
    ``q3 = atan2(-(frame a)_y, (frame a)_x)``.
    """

    joints: tuple[str, str, str]  # URDF joint names: roll, then the two joints after it
    limits: np.ndarray  # [3, 2] lower / upper limits (rad), the order of ``joints``
    frame: np.ndarray  # [3, 3] rotation or reflection from the mount parent's link frame to the canonical one

    @property
    def canonical(self) -> bool:
        """``frame`` is the identity (the G1 / H2 roll, pitch +y, yaw +z wrist)."""
        return bool(np.array_equal(self.frame, np.eye(3)))


@dataclass(frozen=True)
class HOIRobotConfig:
    """Parsed ``configs/robots/<name>.json`` of kind ``humanoid_with_hands`` (module docstring)."""

    name: str
    body: str
    hand: str
    mount: HandMount
    body_mirror: np.ndarray  # [3, 3] reflection of the body's link frames (left = W right W)
    hand_mirror: np.ndarray  # [3, 3] reflection in the hand's link frames
    rename: tuple[tuple[str, str], ...]
    remove_body_meshes: tuple[str, ...]
    raw: dict[str, Any]
    path: str | None = None
    rename_right: tuple[tuple[str, str], ...] = ()  # rules renaming the right hand too (none: its URDF names)
    left_urdf: str | None = None  # the vendor's left hand URDF (assets-relative); None: the right one mirrored
    left_mount: HandMount | None = None  # its root in the left wrist link; None: the mirrored right mount

    @classmethod
    def from_dict(cls, data: dict[str, Any], path: str | None = None) -> HOIRobotConfig:
        if not _is_hoi_dict(data):
            raise ValueError(f"not a {KIND} config")
        m = data["hand_mount"]
        mirror = data.get("mirror", {})
        body_mirror = np.eye(3)
        body_mirror[_AXES[mirror.get("body_axis", "y")], _AXES[mirror.get("body_axis", "y")]] = -1.0
        hand_local = mirror.get("hand_local")
        if hand_local is None:
            from extreme_motion_retargeting.tasks.dexterous.bimanual import ROBOT_LOCAL_MIRROR

            hand_mirror = np.asarray(ROBOT_LOCAL_MIRROR[data["hand"]], dtype=np.float64)
        else:
            hand_mirror = np.diag(np.asarray(hand_local, dtype=np.float64))
        rot = np.asarray(m["rotation"], dtype=np.float64)
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-9) or np.linalg.det(rot) < 0:
            raise ValueError(f"{data['name']}: hand_mount.rotation is not a rotation")
        left = data.get("left_hand")
        left_mount = None
        if left is not None:
            from extreme_motion_retargeting.robots.humanoid import mirror_link

            lrot = np.asarray(left["mount"]["rotation"], dtype=np.float64)
            if not np.allclose(lrot @ lrot.T, np.eye(3), atol=1e-9) or np.linalg.det(lrot) < 0:
                raise ValueError(f"{data['name']}: left_hand.mount.rotation is not a rotation")
            left_mount = HandMount(mirror_link(m["parent_link"]), lrot,
                                   np.asarray(left["mount"]["translation"], dtype=np.float64))
        return cls(
            name=data["name"], body=data["body"], hand=data["hand"],
            mount=HandMount(m["parent_link"], rot, np.asarray(m["translation"], dtype=np.float64)),
            body_mirror=body_mirror, hand_mirror=hand_mirror,
            rename=tuple((str(a), str(b)) for a, b in mirror.get("rename", [["^right_", "left_"]])),
            remove_body_meshes=tuple(data.get("remove_body_meshes", ())), raw=dict(data), path=path,
            rename_right=tuple((str(a), str(b)) for a, b in mirror.get("rename_right", [])),
            left_urdf=None if left is None else str(left["urdf"]), left_mount=left_mount)

    @classmethod
    def load(cls, name_or_path: str | os.PathLike[str]) -> HOIRobotConfig:
        from extreme_motion_retargeting.robots.humanoid import resolve_humanoid_config

        path = resolve_humanoid_config(name_or_path)
        rel = path.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix() \
            if path.resolve().is_relative_to(paths.CONFIG_DIR.resolve()) else path.name
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), rel)

    # ------------------------------------------------------------------ names and frames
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
        out = name
        for pat, rep in self.rename_right:
            out = re.sub(pat, rep, out)
        return out

    def hand_name(self, name: str, side: str) -> str:
        """The robot's name of a right-hand URDF link / joint on ``side``."""
        return self.right_name(name) if side == "right" else self.left_name(name)

    def own_left(self) -> bool:
        """The left hand is the vendor's left URDF (``left_hand``), not the right one mirrored."""
        return self.left_urdf is not None

    def mount_transform(self, side: str) -> np.ndarray:
        """``[4, 4]`` hand root in its wrist link (left: ``left_hand.mount``, else ``W A M``)."""
        A = self.mount.transform()
        if side == "right":
            return A
        if self.left_mount is not None:
            return self.left_mount.transform()
        W = np.eye(4)
        W[:3, :3] = self.body_mirror
        M = np.eye(4)
        M[:3, :3] = self.hand_mirror
        return W @ A @ M

    def mount_parent(self, side: str) -> str:
        from extreme_motion_retargeting.robots.humanoid import mirror_link

        return self.mount.parent_link if side == "right" else mirror_link(self.mount.parent_link)

    def wrist_chain(self, side: str) -> WristChain:
        """The side's wrist (:class:`WristChain`): the body URDF's three revolute joints above the hand's mount
        parent, elbow side first. The first (the roll) turns about the forearm axis (the link x axis, either
        sign); the other two about the link y and z axes in either order and with either sign (G1 / H2: roll,
        pitch +y, yaw +z; RP1: roll, yaw -z, pitch -y / +y). The joints' origins (and those of fixed joints
        in between) carry no rotation. ValueError for any other wrist."""
        root = ET.parse(self.body_config().urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.iter("joint")}
        link, chain, between = self.mount_parent(side), [], []
        while len(chain) < 3:
            j = by_child.get(link)
            if j is None:
                raise ValueError(f"{self.name}: fewer than 3 joints above {self.mount_parent(side)}")
            if j.get("type") in ("revolute", "continuous"):
                chain.append(j)
            between.append(j)
            link = j.find("parent").get("link")
        chain = chain[::-1]
        for j in between:
            org = j.find("origin")
            rpy = np.asarray((org.get("rpy", "0 0 0") if org is not None else "0 0 0").split(), float)
            if not np.allclose(rpy, 0.0):
                raise ValueError(f"{self.name}: wrist joint {j.get('name')} has a rotated origin (rpy {rpy.tolist()})")
        axes = []
        for j in chain:
            ax = np.asarray((j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split(), float)
            axes.append(ax / np.linalg.norm(ax))
        coord = [int(np.argmax(np.abs(a))) for a in axes]
        if (any(not np.isclose(abs(a[c]), 1.0) for a, c in zip(axes, coord, strict=True))
                or coord[0] != 0 or sorted(coord[1:]) != [1, 2]):
            raise ValueError(f"{self.name}: the {side} wrist joints {[j.get('name') for j in chain]} turn about "
                             f"{[a.tolist() for a in axes]}: a roll about x then y and z (either order) is needed")
        limits = np.zeros((3, 2))
        for k, j in enumerate(chain):
            lim = j.find("limit")
            limits[k] = (-np.inf, np.inf) if lim is None or j.get("type") == "continuous" else (
                float(lim.get("lower")), float(lim.get("upper")))
        e_x = np.eye(3)[0]
        b2, b3 = np.cross(e_x, axes[1]), np.cross(e_x, axes[2])
        frame = np.stack([e_x, -b3, b2])
        return WristChain(joints=tuple(j.get("name") for j in chain), limits=limits, frame=frame)

    def forearm_links(self, side: str) -> tuple[str, ...]:
        """The side's forearm: the body links from the hand's mount parent up to the parent link of the third
        revolute joint above it (the elbow link; G1 / H2: elbow, wrist roll, pitch and yaw links; RP1: elbow,
        wrist roll, yaw and pitch links), the mount parent first. Self-collision pairs of these links with
        their own hand's links are left out: the wrist keeps the hand clear of its forearm."""
        root = ET.parse(self.body_config().urdf_path).getroot()
        by_child = {j.find("child").get("link"): j for j in root.iter("joint")}
        link, out, n_rev = self.mount_parent(side), [], 0
        while True:
            out.append(link)
            j = by_child.get(link)
            if j is None or n_rev == 3:
                break
            n_rev += j.get("type") in ("revolute", "continuous")
            link = j.find("parent").get("link")
        return tuple(out)

    def wrist_limits(self, side: str) -> np.ndarray:
        """``[3, 2]`` lower / upper limits (rad) of the side's wrist joints (:meth:`wrist_chain`), elbow side
        first: the roll, then the joint that tilts the forearm out of the hand's plane of the last joint (the
        "pitch" of :func:`~extreme_motion_retargeting.tasks.hoi.hand_stage.wrist_row_planes`; G1 / H2: the
        pitch joint, RP1: the yaw joint), then the last joint (its "yaw"; G1 / H2: yaw, RP1: pitch)."""
        return self.wrist_chain(side).limits

    # ------------------------------------------------------------------ sources
    def hand_config(self) -> Any:
        from extreme_motion_retargeting.robots.config import RobotConfig

        return RobotConfig.load(self.hand)

    def hand_urdf_path(self, side: str = "right") -> Path:
        """The URDF a hand is built from: the hand config's (right) one; the left hand's own
        (``left_hand.urdf``) for ``side="left"`` when given."""
        if side == "left" and self.left_urdf is not None:
            return paths.ASSETS_DIR / self.left_urdf
        return paths.ASSETS_DIR / self.hand_config().urdf

    def body_config(self) -> Any:
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

        return HumanoidConfig.load(self.body)


# ------------------------------------------------------------------------- URDF helpers

def _rpy_matrix(text: str | None) -> np.ndarray:
    rpy = [float(x) for x in (text or "0 0 0").split()]
    return Rotation.from_euler("xyz", rpy).as_matrix()


def _fmt(values: Any) -> str:
    return " ".join(f"{float(x):.12g}" for x in np.asarray(values).ravel())


def _euler_xyz(R: np.ndarray) -> np.ndarray:
    import warnings

    with warnings.catch_warnings():  # gimbal lock: scipy still returns an exact representation
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(R).as_euler("xyz")


def _mirror_origin(el: ET.Element | None, M: np.ndarray) -> None:
    if el is None:
        return
    p = np.array([float(x) for x in el.get("xyz", "0 0 0").split()])
    R = _rpy_matrix(el.get("rpy"))
    el.set("xyz", _fmt(M @ p))
    el.set("rpy", _fmt(_euler_xyz(M @ R @ M)))


def _strip_geometry(link: ET.Element) -> None:
    for tag in ("visual", "collision"):
        for child in list(link.findall(tag)):
            link.remove(child)


def _mirror_inertial(link: ET.Element, M: np.ndarray) -> None:
    inert = link.find("inertial")
    if inert is None:
        return
    _mirror_origin(inert.find("origin"), M)
    tensor = inert.find("inertia")
    if tensor is not None:
        k = {a: float(tensor.get(a, 0.0)) for a in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
        Inn = np.array([[k["ixx"], k["ixy"], k["ixz"]], [k["ixy"], k["iyy"], k["iyz"]], [k["ixz"], k["iyz"], k["izz"]]])
        Inn = M @ Inn @ M
        for a, (i, j) in {"ixx": (0, 0), "ixy": (0, 1), "ixz": (0, 2), "iyy": (1, 1), "iyz": (1, 2), "izz": (2, 2)}.items():
            tensor.set(a, f"{Inn[i, j]:.12g}")


def hand_urdf_elements(cfg: HOIRobotConfig, side: str) -> tuple[list[ET.Element], list[ET.Element]]:
    """Links and joints of one hand (geometry stripped), renamed per side; the left ones mirrored,
    or taken from the vendor's left URDF (``left_hand``) as they are."""
    root = ET.parse(cfg.hand_urdf_path(side)).getroot()
    links = [copy.deepcopy(lk) for lk in root.iter("link")]
    joints = [copy.deepcopy(j) for j in root.iter("joint")]
    M = cfg.hand_mirror
    mirrored = side == "left" and not cfg.own_left()
    rename = side == "left" or bool(cfg.rename_right)
    for lk in links:
        _strip_geometry(lk)
        if rename:
            lk.set("name", cfg.hand_name(lk.get("name"), side))
        if mirrored:
            _mirror_inertial(lk, M)
    for j in joints:
        if rename:
            j.set("name", cfg.hand_name(j.get("name"), side))
            for tag in ("parent", "child"):
                el = j.find(tag)
                el.set("link", cfg.hand_name(el.get("link"), side))
        if mirrored:
            _mirror_origin(j.find("origin"), M)
            ax = j.find("axis")
            if ax is not None:
                a = np.array([float(x) for x in ax.get("xyz").split()])
                ax.set("xyz", _fmt(-M @ a))
        for tag in ("mimic", "dynamics", "safety_controller", "calibration"):
            for el in list(j.findall(tag)):
                if tag == "mimic":
                    el.set("joint", cfg.hand_name(el.get("joint"), side))
    return links, joints


def hand_joint_children(cfg: HOIRobotConfig, side: str) -> dict[str, str]:
    """Movable joints of one hand (URDF order) -> their child links."""
    _, joints = hand_urdf_elements(cfg, side)
    return {j.get("name"): j.find("child").get("link") for j in joints if j.get("type") != "fixed"}


def combined_urdf_text(cfg: HOIRobotConfig) -> str:
    """URDF of the whole robot without geometry (kinematics and inertials only, nothing absolute)."""
    body = cfg.body_config()
    g1 = ET.parse(body.urdf_path).getroot()
    out = ET.Element("robot", name=cfg.name)
    drop = {lk.get("name") for lk in g1.iter("link") if lk.get("name") in cfg.remove_body_meshes}  # G1 rubber hands
    for lk in g1.iter("link"):
        if lk.get("name") in drop:
            continue
        lk = copy.deepcopy(lk)
        _strip_geometry(lk)
        out.append(lk)
    for j in g1.iter("joint"):
        if j.find("child").get("link") in drop:
            continue
        out.append(copy.deepcopy(j))
    palm = cfg.hand_config().palm_link
    for side in SIDES:
        links, joints = hand_urdf_elements(cfg, side)
        for lk in links:
            out.append(lk)
        mount = ET.SubElement(out, "joint", name=f"{side}_hand_mount_joint", type="fixed")
        T = cfg.mount_transform(side)
        ET.SubElement(mount, "origin", xyz=_fmt(T[:3, 3]), rpy=_fmt(_euler_xyz(T[:3, :3])))
        ET.SubElement(mount, "parent", link=cfg.mount_parent(side))
        ET.SubElement(mount, "child", link=cfg.hand_name(palm, side))
        for j in joints:
            out.append(j)
    ET.indent(out)
    return ET.tostring(out, encoding="unicode")


def build_key(cfg: HOIRobotConfig) -> str:
    """Hash of everything the derived URDF depends on."""
    h = hashlib.sha1()
    h.update(json.dumps({"v": BUILD_VERSION, "cfg": cfg.raw}, sort_keys=True, default=str).encode())
    h.update(cfg.body_config().urdf_path.read_bytes())
    h.update(cfg.hand_urdf_path().read_bytes())
    if cfg.own_left():
        h.update(cfg.hand_urdf_path("left").read_bytes())
    return h.hexdigest()[:12]


def ensure_urdf(cfg: HOIRobotConfig) -> str:
    """Write the combined URDF to the cache if missing; returns its ``cache:`` source string."""
    rel = f"{CACHE_SUBDIR}/{cfg.name}_{build_key(cfg)}.urdf"
    path = paths.CACHE_DIR / rel
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        tmp.write_text('<?xml version="1.0"?>\n<!-- generated by extreme_motion_retargeting.robots.hoi_robot -->\n'
                       + combined_urdf_text(cfg) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return f"cache:{rel}"


def humanoid_dict(data: dict[str, Any], path: str | None = None) -> dict[str, Any]:
    """A humanoid config dict (``robots.humanoid.HumanoidConfig.from_dict``) for a
    ``humanoid_with_hands`` config: the body's fields, the combined URDF, the hands' joints, the
    whole robot's sphere set and an evaluation entry that builds the MuJoCo model in memory."""
    cfg = HOIRobotConfig.from_dict(data, path)
    body = json.loads(paths.CONFIG_DIR.joinpath(cfg.body_config().path).read_text(encoding="utf-8"))
    out = {k: v for k, v in body.items() if k not in ("collision_spheres", "default_spheres", "self_collision")}
    out["name"] = cfg.name
    out["description"] = data.get("description", "")
    out["urdf"] = ensure_urdf(cfg)
    out["mjcf"] = None
    joint_to_child = dict(body["joint_to_child"])
    for side in SIDES:
        joint_to_child.update(hand_joint_children(cfg, side))
    out["joint_to_child"] = joint_to_child
    if "collision_spheres" in data:
        out["collision_spheres"] = data["collision_spheres"]
        out["default_spheres"] = data.get("default_spheres")
    ev = dict(body.get("evaluation", {}))
    ev.update(data.get("evaluation", {}))
    ev["builder"] = KIND
    ev["hoi_config"] = path or cfg.name
    ev.pop("model", None)
    out["evaluation"] = ev
    return out


def is_hoi_config(name_or_path: str | os.PathLike[str]) -> bool:
    """Whether a robot name or config path is a humanoid with a hand on each wrist."""
    from extreme_motion_retargeting.robots.humanoid import resolve_humanoid_config

    try:
        return _is_hoi_dict(json.loads(resolve_humanoid_config(name_or_path).read_text(encoding="utf-8")))
    except (FileNotFoundError, KeyError):
        return False


def load_hoi_humanoid(name: str = "unitree_g1_sharpa_wave", spheres: str | None = None, **kwargs: Any) -> Any:
    """frax :class:`~extreme_motion_retargeting.robots.humanoid.HumanoidModel` of the whole robot."""
    from extreme_motion_retargeting.robots.humanoid import load_humanoid

    return load_humanoid(name, spheres=spheres, **kwargs)


# ------------------------------------------------------------------------- MuJoCo model

def _quat_of(R: np.ndarray) -> list[float]:
    return Rotation.from_matrix(R).as_quat(scalar_first=True).tolist()


def _rot_of(quat_wxyz: Any) -> np.ndarray:
    return Rotation.from_quat(np.asarray(quat_wxyz, dtype=np.float64), scalar_first=True).as_matrix()


def _urdf_rel(filename: str) -> str:
    """A URDF mesh filename relative to the URDF's folder (``package://<pkg>/`` dropped)."""
    if filename.startswith("package://"):
        filename = filename[len("package://"):].split("/", 1)[1]
    return filename


def _fix_collision_meshes(spec: Any, urdf: Path) -> None:
    """Point every collision geom at its own URDF collision mesh.

    MuJoCo names a URDF mesh after its file stem and keeps one mesh per name, so a link whose
    visual and collision meshes share a stem (Dex5: ``meshes/<link>.STL`` and
    ``collision/<link>.stl``) gets the visual mesh on its collision geom. Such geoms get the
    collision file as a mesh of their own (``<stem>_collision``); hands whose collision meshes have
    stems of their own (SHARPA Wave) are left as they are."""
    root = ET.parse(urdf).getroot()
    col_files: dict[str, list[str | None]] = {}
    for lk in root.iter("link"):
        files = []
        for c in lk.findall("collision"):
            mesh = c.find("geometry/mesh")
            files.append(None if mesh is None else _urdf_rel(mesh.get("filename")))
        col_files[lk.get("name")] = files
    meshes = {me.name: me for me in spec.meshes}
    for b in spec.bodies:
        files = col_files.get(b.name)
        if not files:
            continue
        geoms = [g for g in b.geoms if g.contype or g.conaffinity]
        if len(geoms) != len(files):
            raise ValueError(f"{urdf.name}: {b.name} has {len(geoms)} collision geoms, its URDF {len(files)}")
        for g, rel in zip(geoms, files, strict=True):
            if rel is None or not g.meshname or meshes[g.meshname].file == str(urdf.parent / rel):
                continue
            name = f"{Path(rel).stem}_collision"
            if name not in meshes:
                me = spec.add_mesh(name=name, file=str(urdf.parent / rel))  # transient absolute path
                me.scale = meshes[g.meshname].scale
                meshes[name] = me
            g.meshname = name


def _convex_slabs(spec: Any, slabs: dict[str, Any]) -> None:
    """Replace the collision mesh of each listed link by the convex hulls of slices of it.

    MuJoCo collides (and the evaluator samples) every mesh as its convex hull. A collision mesh
    that is not convex (Dex5's palm: the union of 5 mm slab hulls, scripts/setup/derive_dex5.py)
    becomes one geom per slab instead: ``axis`` (link frame), ``slab_m`` thick, each slab's hull
    from the mesh vertices and its even surface samples within ``pad_m`` of the slab (the
    construction of that union)."""
    import mujoco
    import trimesh

    if not slabs:
        return
    meshes = {me.name: me for me in spec.meshes}
    for link, opt in slabs.items():
        body = spec.body(link)
        if body is None:
            raise ValueError(f"convex_slabs: no link {link!r}")
        geoms = [g for g in body.geoms if (g.contype or g.conaffinity) and g.meshname]
        if not geoms:
            raise ValueError(f"convex_slabs: {link} has no collision mesh")
        axis, slab, pad = _AXES[opt.get("axis", "y")], float(opt.get("slab_m", 0.005)), float(opt.get("pad_m", 0.001))
        for g in geoms:
            src = meshes[g.meshname]
            tm = trimesh.load(src.file, force="mesh", process=False)
            tm.vertices = np.asarray(tm.vertices, dtype=np.float64) * np.asarray(src.scale, dtype=np.float64)
            pts, _ = trimesh.sample.sample_surface_even(tm, int(opt.get("samples", 40000)), seed=0)
            v = np.concatenate([np.asarray(tm.vertices), np.asarray(pts)])
            lo, hi = v[:, axis].min(), v[:, axis].max()
            first = True
            for k, a in enumerate(np.arange(lo, hi, slab)):
                sel = (v[:, axis] >= a - pad) & (v[:, axis] <= a + slab + pad)
                if sel.sum() < 4:
                    continue
                hull = trimesh.convex.convex_hull(v[sel])
                me = spec.add_mesh(name=f"{src.name}_slab{k:02d}")
                me.uservert = np.asarray(hull.vertices, dtype=np.float64).ravel().tolist()
                me.userface = np.asarray(hull.faces, dtype=np.int64).ravel().tolist()
                if first:
                    g.meshname = me.name
                    first = False
                else:
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=me.name, pos=g.pos, quat=g.quat,
                                  contype=g.contype, conaffinity=g.conaffinity, group=g.group, rgba=g.rgba)


def _couple_spec(cfg: HOIRobotConfig, spec: Any) -> None:
    """The hand config's coupling laws (``joint_coupling``, RP Hand's quadratic ones) on the joint
    equalities MuJoCo makes of the URDF's ``<mimic>`` (linear: ``polycoef = [offset, multiplier]``);
    a hand without couplings is left as it is."""
    import mujoco

    coupling = cfg.hand_config().joint_coupling
    if not coupling:
        return
    eqs = {e.name1: e for e in spec.equalities if e.type == mujoco.mjtEq.mjEQ_JOINT}
    for joint, c in coupling.items():
        e = eqs.get(joint)
        if e is None or e.name2 != c.source:
            raise ValueError(f"{cfg.name}: coupled joint {joint!r} has no URDF mimic of {c.source!r} to carry its law")
        data = np.array(e.data, dtype=np.float64)
        data[:5] = 0.0
        data[: len(c.polycoef)] = c.polycoef
        e.data = data


def _rename_spec(cfg: HOIRobotConfig, spec: Any, side: str) -> None:
    """Rename a hand's bodies, joints, named geoms, meshes and joint equalities for ``side``
    (:meth:`HOIRobotConfig.hand_name`), nothing reflected."""
    for me in spec.meshes:
        old = me.name
        me.name = cfg.hand_name(old, side)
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
    """MjSpec of a URDF with its visual geoms, and whether its compiler element was added here.

    A URDF whose ``<mujoco><compiler discardvisual="false">`` keeps them (H2, SHARPA Wave, Dex5-1) is
    parsed from its file as before; one without (RP1, RP Hand) gets that element in memory, as
    ``eval.robot_model`` compiles such a body (MuJoCo's URDF parser drops visual geoms by default),
    its mesh paths resolved from the file's folder."""
    import mujoco

    root = ET.parse(path).getroot()
    mj = root.find("mujoco")
    comp = mj.find("compiler") if mj is not None else None
    if comp is not None and comp.get("discardvisual", "").lower() == "false":
        return mujoco.MjSpec.from_file(str(path)), False  # transient absolute path, never stored
    if mj is None:
        mj = ET.SubElement(root, "mujoco")
    if comp is None:
        comp = ET.SubElement(mj, "compiler")
    comp.set("discardvisual", "false")
    comp.attrib.setdefault("strippath", "false")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.meshdir = str(path.parent)  # transient absolute path for MuJoCo's loader, never stored
    return spec, True


def _hand_spec(cfg: HOIRobotConfig, side: str) -> Any:
    """MjSpec of one hand from its URDF (left: mirrored and renamed in memory, or the vendor's left
    URDF renamed; right: renamed by ``rename_right`` when given)."""
    import trimesh

    urdf = cfg.hand_urdf_path(side)
    spec, _ = _urdf_spec(urdf)  # with its visual geoms (their meshes and the collision ones re-pointed below)
    mesh_dir = urdf.parent / "meshes"
    rels = [_urdf_rel(el.get("filename")) for el in ET.parse(urdf).getroot().iter("mesh")]
    for me in spec.meshes:
        me.file = str(mesh_dir / Path(me.file).name)  # transient absolute path for MuJoCo's loader
        if not Path(me.file).is_file():  # a mesh outside meshes/ (Dex5: collision/<finger>_cap_R.stl)
            me.file = str(urdf.parent / next(r for r in rels if Path(r).name == Path(me.file).name))
    _fix_collision_meshes(spec, urdf)
    _convex_slabs(spec, cfg.raw.get("hand_collision", {}).get("convex_slabs", {}))
    _couple_spec(cfg, spec)
    if side == "right" or cfg.own_left():
        if side == "left" or cfg.rename_right:
            _rename_spec(cfg, spec, side)
        return spec
    M = cfg.hand_mirror
    meshes = {}
    for me in list(spec.meshes):
        if me.file:
            tm = trimesh.load(me.file, force="mesh", process=False)
        else:  # a mesh built in memory (_convex_slabs)
            tm = trimesh.Trimesh(np.asarray(me.uservert, dtype=np.float64).reshape(-1, 3),
                                 np.asarray(me.userface, dtype=np.int64).reshape(-1, 3), process=False)
        scale = np.asarray(me.scale, dtype=np.float64)
        v = (np.asarray(tm.vertices, dtype=np.float64) * scale) @ M
        f = np.asarray(tm.faces, dtype=np.int64)[:, ::-1]  # reflection flips the winding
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
        g.pos = (M @ np.asarray(g.pos)).tolist()
        g.quat = _quat_of(M @ _rot_of(g.quat) @ M)
        if g.name:
            g.name = cfg.hand_name(g.name, side) if re.search(cfg.rename[0][0], g.name) else f"{side}_{g.name}"
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.name = cfg.left_name(b.name)
        b.pos = (M @ np.asarray(b.pos)).tolist()
        b.quat = _quat_of(M @ _rot_of(b.quat) @ M)
        b.ipos = (M @ np.asarray(b.ipos)).tolist()
        b.iquat = _quat_of(M @ _rot_of(b.iquat) @ M)
        if np.any(np.asarray(b.fullinertia) != 0) and not np.all(np.isnan(np.asarray(b.fullinertia))):
            fi = np.asarray(b.fullinertia, dtype=np.float64)  # xx yy zz xy xz yz
            Inn = np.array([[fi[0], fi[3], fi[4]], [fi[3], fi[1], fi[5]], [fi[4], fi[5], fi[2]]])
            Inn = M @ Inn @ M
            b.fullinertia = [Inn[0, 0], Inn[1, 1], Inn[2, 2], Inn[0, 1], Inn[0, 2], Inn[1, 2]]
    for j in spec.joints:
        j.name = cfg.left_name(j.name)
        j.axis = (-M @ np.asarray(j.axis)).tolist()
        j.pos = (M @ np.asarray(j.pos)).tolist()
    for e in spec.equalities:  # coupling laws (joint equalities) follow their joints' names
        e.name1, e.name2 = cfg.left_name(e.name1), cfg.left_name(e.name2)
    return spec


def build_mj_spec(name_or_cfg: str | HOIRobotConfig = "unitree_g1_sharpa_wave") -> Any:
    """MjSpec of the whole robot: the body's MJCF without ``remove_body_meshes``, both hands attached
    at their mounts (built in memory)."""
    import warnings

    import mujoco

    from extreme_motion_retargeting.eval.robot_model import evaluation_model_path

    cfg = name_or_cfg if isinstance(name_or_cfg, HOIRobotConfig) else HOIRobotConfig.load(name_or_cfg)
    body = cfg.body_config()
    path = evaluation_model_path(body)  # the body's evaluation model (G1: its MJCF; H2: H2.urdf; RP1: rp1.urdf)
    urdf = path.suffix.lower() == ".urdf"
    spec, added = _urdf_spec(path) if urdf else (mujoco.MjSpec.from_file(str(path)), False)  # transient path
    if urdf:  # as eval.robot_model compiles a URDF body
        if not added:  # mesh file names that already include their directory (H2)
            spec.meshdir = ""
        spec.compiler.discardvisual = False
        # keep the hands' fixed links (palm, fingertips) as bodies, as on an MJCF body; the URDF
        # body's own fixed links without geometry (H2: imu and camera frames) stay as empty bodies
        spec.compiler.fusestatic = False
        root = spec.body(body.root_link)
        if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in root.joints):
            root.add_freejoint()  # a URDF has no floating base (the G1 MJCF has one)
    for g in list(spec.geoms):
        if g.meshname in cfg.remove_body_meshes:
            spec.delete(g)
    for me in list(spec.meshes):
        if me.name in cfg.remove_body_meshes:
            spec.delete(me)
    for name in cfg.remove_body_meshes:  # a URDF's fixed hand link (H2: <side>_hand_link) goes as well
        b = spec.body(name)
        if b is not None and not list(b.bodies) and not list(b.geoms):
            spec.delete(b)
    palm = cfg.hand_config().palm_link
    for side in SIDES:
        hs = _hand_spec(cfg, side)
        T = cfg.mount_transform(side)
        frame = spec.body(cfg.mount_parent(side)).add_frame(pos=T[:3, 3].tolist(), quat=_quat_of(T[:3, :3]))
        root = hs.body(cfg.hand_name(palm, side))
        with warnings.catch_warnings():  # "empty prefix" warning: the hands' names are unique already
            warnings.simplefilter("ignore")
            frame.attach_body(root, "", "")
    return spec


def compile_spec(spec: Any) -> Any:
    """``spec.compile()`` without MuJoCo's "empty prefix" warning (the hands' names are unique)."""
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*empty prefix.*")
        return spec.compile()


def build_mj_model(name_or_cfg: str | HOIRobotConfig = "unitree_g1_sharpa_wave") -> Any:
    """The compiled MuJoCo model of a humanoid with hands (:func:`build_mj_spec`)."""
    return compile_spec(build_mj_spec(name_or_cfg))


def hand_links(name_or_cfg: str | HOIRobotConfig, side: str) -> tuple[str, ...]:
    """Every link of one hand (fixed ones included), in URDF order."""
    cfg = name_or_cfg if isinstance(name_or_cfg, HOIRobotConfig) else HOIRobotConfig.load(name_or_cfg)
    links, _ = hand_urdf_elements(cfg, side)
    return tuple(lk.get("name") for lk in links)


def hand_joints(name_or_cfg: str | HOIRobotConfig, side: str) -> tuple[str, ...]:
    """Movable joints of one hand in its URDF order: the hand robot's ``q[6:]`` order, coupled
    followers included (RP Hand: 6 actuated + 5 followers; the hand robot's ``q`` holds the 6)."""
    cfg = name_or_cfg if isinstance(name_or_cfg, HOIRobotConfig) else HOIRobotConfig.load(name_or_cfg)
    return tuple(hand_joint_children(cfg, side))


def hand_followers(hand: Any) -> tuple[tuple[str, int, tuple[float, ...]], ...]:
    """The moving joints of a hand model (:class:`~extreme_motion_retargeting.robots.hand_model.RobotHand`)
    that follow an actuated one, by a URDF ``<mimic>`` or the config's ``joint_coupling``: ``(URDF
    joint name, column of its source in the hand's joint angles, polynomial coefficients, constant
    first)``. Empty for hands whose moving joints are all actuated (SHARPA Wave, Dex5-1); RP Hand: its
    PIPs and thumb IP by the vendor MJCF's quadratic laws."""
    return tuple((n, int(src), tuple(float(c) for c in coef)) for n, (src, coef) in hand.joint_coupling.items()
                 if n not in hand.joint_index)


def follower_value(coef: tuple[float, ...], x: np.ndarray) -> np.ndarray:
    """A follower's angle at its source's angles ``x``: ``sum_k coef[k] x**k`` (Horner, the order of
    :meth:`~extreme_motion_retargeting.robots.urdf_fk.KinematicTree.joint_values`)."""
    x = np.asarray(x, dtype=np.float64)
    out = 0.0 * x + coef[-1]
    for c in reversed(coef[:-1]):
        out = out * x + c
    return out


__all__ = [
    "KIND",
    "SIDES",
    "HOIRobotConfig",
    "HandMount",
    "WristChain",
    "build_mj_model",
    "build_mj_spec",
    "combined_urdf_text",
    "ensure_urdf",
    "follower_value",
    "hand_followers",
    "hand_joints",
    "hand_links",
    "humanoid_dict",
    "is_hoi_config",
    "load_hoi_humanoid",
]
