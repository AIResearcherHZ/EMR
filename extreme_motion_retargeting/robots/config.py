"""Robot hand configuration (``configs/<name>.json``) as frozen dataclasses.

A config names the URDF (relative to ``extreme_motion_retargeting.paths.ASSETS_DIR``), the per-finger link chains
and joint groups, the semantic map of App. D / Fig. 10 (human region -> robot link), which
links' collision meshes form each pad, and the links that define the rest palm frame of
Eq. 7. Everything metric (pad samples, palmar directions, apexes, capsules) is derived
from the URDF and meshes by :mod:`extreme_motion_retargeting.robots.pad_geometry`, never typed into the config.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from extreme_motion_retargeting.paths import ASSETS_DIR
from extreme_motion_retargeting.paths import CONFIG_DIR as _PACKAGE_CONFIG_DIR

# Robot configs shipped with the package (extreme_motion_retargeting/configs/robots/<name>.json).
CONFIG_DIR = _PACKAGE_CONFIG_DIR / "robots"

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
SEGMENTS: tuple[str, ...] = ("proximal", "middle", "distal")
# A finger whose middle and distal phalanges are one rigid link (RP Hand: the PIP drives a link that
# runs to the fingertip, no DIP) lists only these two segments; its distal link takes the human
# middle and distal regions.
FUSED_SEGMENTS: tuple[str, ...] = ("proximal", "distal")
PALM_KEYPOINTS: tuple[str, ...] = ("hand_centre", "index_knuckle", "middle_knuckle", "pinky_knuckle")


@dataclass(frozen=True)
class FingerConfig:
    """Kinematic description of one finger.

    ``flexion_joints[k]`` is the own flexion joint of segment ``segments[k]`` (for the thumb
    CMC_FE, MCP_FE, IP), ordered base to tip; the hinge pairs of Eq. 5 and the synergy of
    the tactile tracker use the same list. A flexion joint may be a URDF mimic follower (RP
    Hand: the PIPs), which the hand model maps to its actuated source.
    """

    name: str
    segment_links: dict[str, str]
    tip_frame: str
    joints: tuple[str, ...]
    flexion_joints: tuple[str, ...]
    abduction_joints: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.segments not in (SEGMENTS, FUSED_SEGMENTS):
            raise ValueError(f"{self.name}: segment_links must list {SEGMENTS} or {FUSED_SEGMENTS} in order")
        if len(self.flexion_joints) != len(self.segments):
            raise ValueError(f"{self.name}: need one flexion joint per segment")

    @property
    def segments(self) -> tuple[str, ...]:
        """The finger's segments, base to tip (``SEGMENTS`` or ``FUSED_SEGMENTS``)."""
        return tuple(self.segment_links)


@dataclass(frozen=True)
class JointCoupling:
    """A passive joint driven by an actuated one through a polynomial (MuJoCo ``equality/joint``).

    ``value = sum_k polycoef[k] * source**k`` (radians), MuJoCo's ``polycoef`` with the joints'
    reference positions at 0. It replaces a URDF ``<mimic>`` of the same joint, whose law is
    linear (RP Hand: the vendor MJCF couples the PIPs and the thumb IP quadratically).
    """

    source: str
    polycoef: tuple[float, ...]

    def __post_init__(self) -> None:
        if not 2 <= len(self.polycoef) <= 5:
            raise ValueError(f"polycoef needs 2 to 5 coefficients (MuJoCo's quartic), got {self.polycoef}")

    def value(self, x: Any) -> Any:
        """The follower's angle at source angle(s) ``x`` (Horner; NumPy, torch or JAX arrays)."""
        out = 0.0 * x + self.polycoef[-1]
        for c in reversed(self.polycoef[:-1]):
            out = out * x + c
        return out

    def mujoco_equality(self, joint: str, name: str | None = None) -> str:
        """The MJCF ``<joint>`` element of ``<equality>`` that imposes this coupling on ``joint``."""
        coef = " ".join(f"{c:.9g}" for c in (*self.polycoef, *(0.0,) * (5 - len(self.polycoef))))
        label = f' name="{name}"' if name else ""
        return f'<joint{label} joint1="{joint}" joint2="{self.source}" polycoef="{coef}"/>'


@dataclass(frozen=True)
class GeometryParams:
    """Parameters of the pad-geometry derivation. None of them is given in the paper."""

    # ASSUMPTION: 1.5 mm pad sample spacing (task guidance: 1-2 mm), coarsened per link
    # until at most `max_pad_samples` remain (keeps the padded [F, S_max] tensors small;
    # only the large palm and metacarpal bodies are affected).
    pad_spacing: float = 0.0015
    max_pad_samples: int = 2048
    # ASSUMPTION: 3 mm spacing for the whole-hand collision samples of Eq. 12 / Eq. 18.
    surface_spacing: float = 0.003
    # ASSUMPTION: a pad sample is on the palmar face (App. G, S^pal) if its normal is within
    # 60 deg of the link's palmar direction, or if it lies on a tactile pad component (the
    # extra links of `RobotConfig.pad_geometry`, e.g. the SHARPA fingertip elastomer).
    palmar_cos: float = 0.5
    # ASSUMPTION: the pad apex is searched in the distal 2/3 of the distal pad's extent
    # along the long axis, as the centre of the samples within 1 mm of the maximum palmar
    # protrusion; its belly axis averages normals within 3 mm of the apex.
    apex_distal_fraction: float = 2.0 / 3.0
    apex_plateau_tol: float = 0.001
    belly_radius: float = 0.003
    # ASSUMPTION: the palmar centerline (psi_f of Eq. 2) follows the outermost front-facing pad samples (along the
    # palmar direction) within 3 mm of the plane spanned by the long axis and the palmar direction, in 3 mm axial
    # bins, and is stored as a polyline of `centerline_nodes` nodes uniform in u.
    centerline_band: float = 0.003
    centerline_nodes: int = 17
    # ASSUMPTION: capsule radius = 95th percentile of the lateral half-width of the link's
    # surface samples about the PCA axis (see pad_geometry.derive_hand_geometry).
    capsule_radius_percentile: float = 95.0
    seed: int = 0


@dataclass(frozen=True)
class RobotConfig:
    """A robot hand config; see ``configs/robots/sharpa_wave.json`` for the documented example."""

    name: str
    urdf: str
    side: str
    palm_link: str
    # Sign of the robot's flexion convention (Eq. 5): +1 when positive joint angles flex.
    flexion_sign: float
    fingers: dict[str, FingerConfig]
    semantic_map: dict[str, str | None]
    pad_geometry: dict[str, tuple[str, ...]]
    palm_group_links: tuple[str, ...]
    # ASSUMPTION: the robot "hand centre" of Eq. 7 is the origin of the link named here for
    # "hand_centre" (SHARPA: the palm frame at the wrist mount), the knuckles the origins of
    # the MCP_FE joint frames (the paper names the points, not the robot frames).
    palm_keypoint_links: dict[str, str]
    capsule_segments: tuple[str, ...]
    # ASSUMPTION: segments tested by the palm-finger hard test (App. D); links attached to
    # the palm (the proximal segments) touch it by construction and are excluded.
    palm_test_segments: tuple[str, ...]
    # Links left out of the palm-finger hard test although their segment is tested: a link that
    # rests against the palm body by construction (Dex5-1: the thumb's Link_13R, which touches the
    # palm housing in the zero pose) would reject every pose.
    palm_test_exclude: tuple[str, ...] = ()
    # Cap on the palm hull's planes for the palm-finger test (None: every hull facet). A capped hull is
    # an outer approximation (the most spread normals, each offset to the farthest hull vertex), so it
    # contains the true hull. Dex5-1's slab-union palm has a 3,126-facet hull, which 512 planes
    # approximate closely at a fraction of the cost.
    palm_hull_max_planes: int | None = None
    # Passive joints whose law is given here instead of by the URDF (follower -> coupling); the
    # kinematics, solvers and evaluator then move them with their source (RobotHand.joint_coupling).
    joint_coupling: dict[str, JointCoupling] = field(default_factory=dict)
    geometry: GeometryParams = field(default_factory=GeometryParams)
    description: str = ""
    notes: tuple[str, ...] = ()

    @property
    def urdf_path(self) -> Path:
        return ASSETS_DIR / self.urdf

    @property
    def semantic_links(self) -> list[str]:
        """Distinct robot links receiving contacts, in first-appearance order of the map."""
        return list(dict.fromkeys(link for link in self.semantic_map.values() if link is not None))

    def pad_links_of(self, link: str) -> tuple[str, ...]:
        """Links whose collision meshes form the pad of semantic link ``link``."""
        return self.pad_geometry.get(link, (link,))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RobotConfig":
        fingers = {
            name: FingerConfig(
                name=name,
                segment_links=dict(spec["segment_links"]),
                tip_frame=spec["tip_frame"],
                joints=tuple(spec["joints"]),
                flexion_joints=tuple(spec["flexion_joints"]),
                abduction_joints=tuple(spec.get("abduction_joints", ())),
            )
            for name, spec in data["fingers"].items()
        }
        if tuple(fingers) != FINGERS:
            raise ValueError(f"fingers must be listed as {FINGERS}")
        keypoints = dict(data["palm_keypoint_links"])
        if tuple(keypoints) != PALM_KEYPOINTS:
            raise ValueError(f"palm_keypoint_links must list {PALM_KEYPOINTS} in order")
        known = {f.name for f in fields(GeometryParams)}
        geom = data.get("geometry", {})
        if set(geom) - known:
            raise ValueError(f"unknown geometry parameters {sorted(set(geom) - known)}")
        return cls(
            name=data["name"],
            urdf=data["urdf"],
            side=data.get("side", "right"),
            palm_link=data["palm_link"],
            flexion_sign=float(data.get("flexion_sign", 1.0)),
            fingers=fingers,
            semantic_map=dict(data["semantic_map"]),
            pad_geometry={k: tuple(v) for k, v in data.get("pad_geometry", {}).items()},
            palm_group_links=tuple(data.get("palm_group_links", (data["palm_link"],))),
            palm_keypoint_links=keypoints,
            capsule_segments=tuple(data.get("capsule_segments", SEGMENTS)),
            palm_test_segments=tuple(data.get("palm_test_segments", ("middle", "distal"))),
            palm_test_exclude=tuple(data.get("palm_test_exclude", ())),
            palm_hull_max_planes=data.get("palm_hull_max_planes"),
            joint_coupling={
                name: JointCoupling(c["source"], tuple(float(v) for v in c["polycoef"]))
                for name, c in data.get("joint_coupling", {}).items()
            },
            geometry=GeometryParams(**geom),
            description=data.get("description", ""),
            notes=tuple(data.get("notes", ())),
        )

    @classmethod
    def load(cls, name_or_path: str | Path) -> "RobotConfig":
        """Load ``configs/<name>.json`` by robot name, or a JSON file by path."""
        return cls.from_dict(json.loads(resolve_config_path(name_or_path).read_text(encoding="utf-8")))


def resolve_config_path(name_or_path: str | Path) -> Path:
    """Path of a robot hand config: a ``.json`` path as given, else ``<name>.json`` in the robot config folder."""
    path = Path(name_or_path)
    if path.suffix == ".json":
        return path
    return CONFIG_DIR / f"{name_or_path}.json"


__all__ = [
    "CONFIG_DIR",
    "FINGERS",
    "SEGMENTS",
    "FUSED_SEGMENTS",
    "PALM_KEYPOINTS",
    "FingerConfig",
    "GeometryParams",
    "JointCoupling",
    "RobotConfig",
    "resolve_config_path",
]
