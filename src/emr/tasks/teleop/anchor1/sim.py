"""Pure-Python CPU MuJoCo Sim-Deploy runtime for Archon Robotics Anchor 1 (Unitree G1 + BrainCo Revo2).

Provides:
- :class:`Anchor1RobotFK`: pure-NumPy port of Archon's ``fk.cpp`` over ``g1_29dof_validated_v1.xml``
  (matches MuJoCo FK to ``< 1e-15 m``; requires neither ``mujoco`` nor ``onnxruntime``).
- :class:`Anchor1PolicyRuntime`: exact 50 Hz ONNX encoder (327D -> 64D token) + decoder (1319D ->
  29D action with 10-frame state history) supporting ``global`` and ``relocate`` frames plus a safe
  managed lifecycle state machine (``STAND_HOLD`` -> smooth ``BLEND_IN`` -> ``TELEOP`` -> automatic
  ``STAND_HOLD`` fallback on live source timeout).
- :func:`build_anchor1_articulated_revo2_scene`: builds an articulated 22-joint BrainCo Revo2 G1
  display scene when EMR's ``brainco_revo2_emr`` URDF assets are present, falling back gracefully to
  static hands otherwise (physics always runs on the official ``brainco_matched.xml``).
- :func:`draw_anchor1_reference_ghost`: renders the translucent 14-link ``H'`` reference ghost
  skeleton, echo afterimages, and fading 5-point trajectory ribbons directly into a MuJoCo scene.
- :class:`Anchor1MuJoCoSim`: closed-loop 200 Hz MuJoCo PD physics / 50 Hz policy simulator for live
  ZMQ Protocol-v5 streaming, offline ``hprime.npz`` replay, interactive viewer, and MP4 recording
  (with optional ghost overlay and occlusion-free hand close-up PiP).

All optional dependencies (``mujoco``, ``onnxruntime``, ``PIL``, ``imageio_ffmpeg``) are imported
lazily inside constructors/methods so importing this module pulls in only ``numpy`` and stdlib.
"""

from __future__ import annotations

import importlib
import math
import time
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from emr import paths
from emr.geometry.so3 import quat_conj, quat_mul
from emr.tasks.teleop.anchor1.common import (
    ANCHOR1_DT,
    ANCHOR1_FPS,
    ANCHOR1_REVO2_UPPER_LIMITS,
    quat_rotate_wxyz,
)
from emr.tasks.teleop.anchor1.protocol import Anchor1ZMQSubscriber

# --------------------------------------------------------------------------- exact Anchor 1 G1 constants

_ARMATURE_5020 = 0.003609725
_ARMATURE_7520_14 = 0.010177520
_ARMATURE_7520_22 = 0.025101925
_ARMATURE_4010 = 0.00425

_NATURAL_FREQ = 10.0 * 2.0 * 3.1415926535
_DAMPING_RATIO = 2.0

_STIFFNESS_5020 = _ARMATURE_5020 * _NATURAL_FREQ * _NATURAL_FREQ
_STIFFNESS_7520_14 = _ARMATURE_7520_14 * _NATURAL_FREQ * _NATURAL_FREQ
_STIFFNESS_7520_22 = _ARMATURE_7520_22 * _NATURAL_FREQ * _NATURAL_FREQ
_STIFFNESS_4010 = _ARMATURE_4010 * _NATURAL_FREQ * _NATURAL_FREQ

_DAMPING_5020 = 2.0 * _DAMPING_RATIO * _ARMATURE_5020 * _NATURAL_FREQ
_DAMPING_7520_14 = 2.0 * _DAMPING_RATIO * _ARMATURE_7520_14 * _NATURAL_FREQ
_DAMPING_7520_22 = 2.0 * _DAMPING_RATIO * _ARMATURE_7520_22 * _NATURAL_FREQ
_DAMPING_4010 = 2.0 * _DAMPING_RATIO * _ARMATURE_4010 * _NATURAL_FREQ

_EFFORT_LIMIT_5020 = 25.0
_EFFORT_LIMIT_7520_14 = 88.0
_EFFORT_LIMIT_7520_22 = 139.0
_EFFORT_LIMIT_4010 = 5.0

ANCHOR1_ISAACLAB_TO_MUJOCO = np.array(
    [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28],
    dtype=np.int64,
)
ANCHOR1_MUJOCO_TO_ISAACLAB = np.array(
    [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28],
    dtype=np.int64,
)

ANCHOR1_G1_ACTION_SCALE = np.array(
    [
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_7520_14 / _STIFFNESS_7520_14,
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_7520_14 / _STIFFNESS_7520_14,
        0.25 * _EFFORT_LIMIT_7520_22 / _STIFFNESS_7520_22,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_7520_14 / _STIFFNESS_7520_14,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_4010 / _STIFFNESS_4010,
        0.25 * _EFFORT_LIMIT_4010 / _STIFFNESS_4010,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_5020 / _STIFFNESS_5020,
        0.25 * _EFFORT_LIMIT_4010 / _STIFFNESS_4010,
        0.25 * _EFFORT_LIMIT_4010 / _STIFFNESS_4010,
    ],
    dtype=np.float64,
)

ANCHOR1_G1_KPS = np.array(
    [
        _STIFFNESS_7520_22, _STIFFNESS_7520_22, _STIFFNESS_7520_14, _STIFFNESS_7520_22,
        2.0 * _STIFFNESS_5020, 2.0 * _STIFFNESS_5020,
        _STIFFNESS_7520_22, _STIFFNESS_7520_22, _STIFFNESS_7520_14, _STIFFNESS_7520_22,
        2.0 * _STIFFNESS_5020, 2.0 * _STIFFNESS_5020,
        _STIFFNESS_7520_14, 2.0 * _STIFFNESS_5020, 2.0 * _STIFFNESS_5020,
        _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020,
        _STIFFNESS_4010, _STIFFNESS_4010,
        _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020, _STIFFNESS_5020,
        _STIFFNESS_4010, _STIFFNESS_4010,
    ],
    dtype=np.float64,
)

ANCHOR1_G1_KDS = np.array(
    [
        _DAMPING_7520_22, _DAMPING_7520_22, _DAMPING_7520_14, _DAMPING_7520_22,
        2.0 * _DAMPING_5020, 2.0 * _DAMPING_5020,
        _DAMPING_7520_22, _DAMPING_7520_22, _DAMPING_7520_14, _DAMPING_7520_22,
        2.0 * _DAMPING_5020, 2.0 * _DAMPING_5020,
        _DAMPING_7520_14, 2.0 * _DAMPING_5020, 2.0 * _DAMPING_5020,
        _DAMPING_5020, _DAMPING_5020, _DAMPING_5020, _DAMPING_5020, _DAMPING_5020,
        _DAMPING_4010, _DAMPING_4010,
        _DAMPING_5020, _DAMPING_5020, _DAMPING_5020, _DAMPING_5020, _DAMPING_5020,
        _DAMPING_4010, _DAMPING_4010,
    ],
    dtype=np.float64,
)

ANCHOR1_G1_DEFAULT_ANGLES = np.array(
    [
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
        0.0, 0.0, 0.0,
        0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
        0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    ],
    dtype=np.float64,
)

ANCHOR1_VR5_LINK_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)

ANCHOR1_G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

_H_PRIME_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2), (2, 3), (3, 4),
    (1, 5), (5, 6), (6, 7),
    (0, 8), (8, 9), (9, 10),
    (0, 11), (11, 12), (12, 13),
    (2, 5),
    (8, 11),
)

_REVO2_MIMIC_RATIOS: dict[str, tuple[str, float]] = {
    "thumb_distal_joint": ("thumb_proximal_joint", 1.0945),
    "index_distal_joint": ("index_proximal_joint", 1.131),
    "middle_distal_joint": ("middle_proximal_joint", 1.267),
    "ring_distal_joint": ("ring_proximal_joint", 1.252),
    "pinky_distal_joint": ("pinky_proximal_joint", 1.271),
}


def default_anchor1_assets_dir() -> Path:
    """Default root where ``scripts/setup/fetch_anchor1.py`` installs Anchor 1 policy & MuJoCo assets."""
    return paths.ASSETS_DIR / "policies" / "anchor1"


def resolve_anchor1_policy_dir(assets_dir: Path | str | None = None) -> Path:
    """Resolve the Anchor 1 policy directory containing ``encoder.onnx``, ``decoder.onnx``, and FK XML."""
    root = default_anchor1_assets_dir() if assets_dir is None else Path(assets_dir)
    for candidate in (
        root / "policy" / "anchor_1_release_v0",
        root / "policy" / "policy" / "anchor_1_release_v0",
        root / "anchor_1_release_v0",
        root,
    ):
        if (candidate / "encoder.onnx").is_file() and (candidate / "decoder.onnx").is_file():
            return candidate
    raise FileNotFoundError(
        f"Anchor 1 ONNX policy weights not found under {root}. "
        "Download them once with `uv run python scripts/setup/fetch_anchor1.py`."
    )


def resolve_anchor1_sim_dir(assets_dir: Path | str | None = None) -> Path:
    """Resolve the Anchor 1 MuJoCo asset directory containing ``brainco_matched.xml`` and ``scene.xml``."""
    root = default_anchor1_assets_dir() if assets_dir is None else Path(assets_dir)
    for candidate in (
        root / "assets" / "_assets" / "g1_brainco_fk_matched",
        root / "_assets" / "g1_brainco_fk_matched",
        root / "g1_brainco_fk_matched",
        root,
    ):
        if (candidate / "brainco_matched.xml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Anchor 1 MuJoCo scene assets (brainco_matched.xml) not found under {root}. "
        "Download them once with `uv run python scripts/setup/fetch_anchor1.py`."
    )


# --------------------------------------------------------------------------- pure-NumPy math helpers


def _quat_unit(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / max(n, 1e-12)


def _quat_from_angle_axis(angle: float, axis: np.ndarray) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    ax = ax / max(n, 1e-12)
    half = 0.5 * float(angle)
    s = math.sin(half)
    return _quat_unit(np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64))


def _calc_heading(q: np.ndarray) -> float:
    rot_dir = quat_rotate_wxyz(q, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    return math.atan2(float(rot_dir[1]), float(rot_dir[0]))


def _calc_heading_quat(q: np.ndarray) -> np.ndarray:
    return _quat_from_angle_axis(_calc_heading(q), np.array([0.0, 0.0, 1.0], dtype=np.float64))


def _calc_heading_quat_inv(q: np.ndarray) -> np.ndarray:
    return _quat_from_angle_axis(-_calc_heading(q), np.array([0.0, 0.0, 1.0], dtype=np.float64))


def _quat_slerp_single(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    q1_adj = -q1 if dot < 0.0 else q1
    dot = abs(dot)
    if dot > 0.9995:
        return _quat_unit((1.0 - t) * q0 + t * q1_adj)
    theta = math.acos(min(1.0, dot))
    sin_t = math.sin(theta)
    return _quat_unit((math.sin((1.0 - t) * theta) / sin_t) * q0 + (math.sin(t * theta) / sin_t) * q1_adj)


def _quat_to_rot6d_rows(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_unit(q)
    return np.array(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        dtype=np.float64,
    )


def _quat_angle_deg(q_a: np.ndarray, q_b: np.ndarray) -> float:
    dot = min(1.0, abs(float(np.dot(_quat_unit(q_a), _quat_unit(q_b)))))
    return math.degrees(2.0 * math.acos(dot))


# --------------------------------------------------------------------------- Anchor1RobotFK & PolicyRuntime


class Anchor1RobotFK:
    """Pure-NumPy forward kinematics matching Archon's ``fk.cpp`` over ``g1_29dof_validated_v1.xml``."""

    def __init__(self, xml_path: Path | str | None = None, *, root_element: ET.Element | None = None) -> None:
        if root_element is None:
            if xml_path is None:
                raise ValueError("Provide xml_path or root_element to Anchor1RobotFK")
            root_element = ET.parse(xml_path).getroot()
        wb = root_element.find("worldbody")
        if wb is None:
            raise ValueError("FK XML missing <worldbody>")
        root_body = wb.find("body")
        if root_body is None:
            raise ValueError("FK XML missing root <body>")
        self.names: list[str] = []
        self.axes: list[np.ndarray] = []
        self.translations: list[np.ndarray] = []
        self.rest_rotations: list[np.ndarray] = []
        self.children: list[list[int]] = []
        self._add_node(root_body)
        self.vr5_indices: list[int] = [self.names.index(n) for n in ANCHOR1_VR5_LINK_NAMES]

    @classmethod
    def from_xml_string(cls, xml_text: str) -> Anchor1RobotFK:
        return cls(root_element=ET.fromstring(xml_text))

    def _add_node(self, node: ET.Element) -> None:
        idx = len(self.names)
        self.names.append(node.attrib.get("name", ""))
        self.children.append([])
        jnt = node.find("joint")
        axis = (
            np.fromstring(jnt.attrib["axis"], sep=" ", dtype=np.float64)
            if jnt is not None and "axis" in jnt.attrib
            else np.zeros(3, dtype=np.float64)
        )
        self.axes.append(axis)
        self.translations.append(np.fromstring(node.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float64))
        self.rest_rotations.append(np.fromstring(node.attrib.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64))
        for ch in node.findall("body"):
            cidx = len(self.names)
            self._add_node(ch)
            self.children[idx].append(cidx)

    def do_fk(
        self, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, q_mujoco: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(positions [N, 3], quaternions_wxyz [N, 4])`` for every body in world coordinates."""
        n = len(self.names)
        pos_w = np.zeros((n, 3), dtype=np.float64)
        rot_w = np.zeros((n, 4), dtype=np.float64)
        pos_w[0] = np.asarray(root_pos, dtype=np.float64)
        rot_w[0] = _quat_unit(root_quat_wxyz)

        def rec(pidx: int) -> None:
            p_pos = pos_w[pidx]
            p_rot = rot_w[pidx]
            for cidx in self.children[pidx]:
                pos_w[cidx] = p_pos + quat_rotate_wxyz(p_rot, self.translations[cidx])
                crot = _quat_from_angle_axis(
                    float(q_mujoco[cidx - 1]),
                    quat_rotate_wxyz(self.rest_rotations[cidx], self.axes[cidx]),
                )
                rot_w[cidx] = quat_mul(p_rot, quat_mul(crot, self.rest_rotations[cidx]))
                rec(cidx)

        rec(0)
        return pos_w, rot_w


PolicyLifecycleState = Literal["STAND_HOLD", "BLEND_IN", "TELEOP"]


class Anchor1PolicyRuntime:
    """Pure-Python 50 Hz Anchor 1 policy runtime mirroring ``offline_policy.cpp`` & ``sparse_observation.cpp``.

    Supports both raw :meth:`step` (matching offline evaluation) and managed live teleop via
    :meth:`step_managed` with automatic ``STAND_HOLD`` -> smooth 200 ms ``BLEND_IN`` -> ``TELEOP``
    and source-timeout fallback to ``STAND_HOLD``.
    """

    def __init__(
        self,
        policy_dir: Path | str | None = None,
        *,
        reference_frame: Literal["global", "relocate"] = "relocate",
        error_source: Literal["reference", "reconstructed"] = "reference",
        action_clip: float = 20.0,
        stand_blend_ticks: int = 10,
        blend_in_ticks: int = 10,
        source_timeout_s: float = 0.25,
        fk: Anchor1RobotFK | None = None,
        encoder_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        decoder_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        intra_op_threads: int = 1,
    ) -> None:
        if reference_frame not in ("global", "relocate"):
            raise ValueError(f"reference_frame must be 'global' or 'relocate', got {reference_frame!r}")
        if error_source not in ("reference", "reconstructed"):
            raise ValueError(f"error_source must be 'reference' or 'reconstructed', got {error_source!r}")
        self.reference_frame = reference_frame
        self.error_source = error_source
        self.source_bit = 1.0 if error_source == "reference" else 0.0
        self.action_clip = float(action_clip)
        self.stand_blend_ticks = max(1, int(stand_blend_ticks))
        self.blend_in_ticks = max(1, int(blend_in_ticks))
        self.source_timeout_s = float(source_timeout_s)

        if fk is not None and encoder_fn is not None and decoder_fn is not None:
            self.fk = fk
            self._encoder_fn = encoder_fn
            self._decoder_fn = decoder_fn
            self._encoder_sess: Any = None
            self._decoder_sess: Any = None
        else:
            pdir = resolve_anchor1_policy_dir() if policy_dir is None else Path(policy_dir)
            self.fk = fk or Anchor1RobotFK(pdir / "g1_29dof_validated_v1.xml")
            try:
                ort: Any = importlib.import_module("onnxruntime")
            except ImportError as exc:
                raise ImportError(
                    "onnxruntime is required to run Anchor 1 policy inference "
                    "(install with `uv sync --extra sim-deploy`)."
                ) from exc
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(intra_op_threads)
            opts.inter_op_num_threads = 1
            self._encoder_sess = ort.InferenceSession(
                str(pdir / "encoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._decoder_sess = ort.InferenceSession(
                str(pdir / "decoder.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._encoder_fn = lambda enc_in: self._encoder_sess.run(["encoded_tokens"], {"obs_dict": enc_in})[0][0]
            self._decoder_fn = lambda dec_in: self._decoder_sess.run(["action"], {"obs_dict": dec_in})[0][0]

        self.reset()

    def reset(self) -> None:
        self.history: deque[dict[str, np.ndarray]] = deque(maxlen=32)
        self.previous = np.zeros(29, dtype=np.float64)
        self.heading_alignment = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.human_session_origin_w = np.zeros(3, dtype=np.float64)
        self.robot_session_origin_w = np.zeros(3, dtype=np.float64)
        self.initialized = False
        self.was_standing = False
        self.stand_from_pos: np.ndarray | None = None
        self.stand_from_quat: np.ndarray | None = None
        self.stand_to_pos: np.ndarray | None = None
        self.stand_to_quat: np.ndarray | None = None
        self.stand_tick = 0
        # Managed live lifecycle state
        self.lifecycle_state: PolicyLifecycleState = "STAND_HOLD"
        self._blend_tick = 0
        self._blend_from_pos: np.ndarray | None = None
        self._blend_from_quat: np.ndarray | None = None
        self._last_valid_time: float | None = None
        self._last_window_pos: np.ndarray | None = None
        self._last_window_quat: np.ndarray | None = None

    def _capture_hold_window(
        self, root_pos: np.ndarray, root_quat: np.ndarray, q_mujoco: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pos_w, rot_w = self.fk.do_fk(root_pos, root_quat, q_mujoco)
        idx = self.fk.vr5_indices
        p5 = pos_w[idx]
        q5 = rot_w[idx]
        return np.repeat(p5[None, :, :], 4, axis=0), np.repeat(q5[None, :, :], 4, axis=0)

    def build_sparse_observation(
        self,
        window_pos: np.ndarray,
        window_quat: np.ndarray,
        heading_align: np.ndarray,
        root_pos_w: np.ndarray,
        root_quat_wxyz: np.ndarray,
        q_mujoco: np.ndarray,
        human_origin_w: np.ndarray,
        robot_origin_w: np.ndarray,
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Build the exact 324D sparse observation vector matching Archon's ``sparse_observation.cpp``."""
        num_frames = int(window_pos.shape[0])
        if num_frames < 4:
            raise ValueError(f"Expected window with >= 4 frames, got {num_frames}")
        root_position = root_pos_w if self.reference_frame == "global" else np.zeros(3, dtype=np.float64)
        root_quat = _quat_unit(root_quat_wxyz)
        robot_pos_w, robot_rot_w = self.fk.do_fk(root_position, root_quat, q_mujoco)
        links = self.fk.vr5_indices

        align = _quat_unit(heading_align)
        inv_root = quat_conj(root_quat)

        frame_begin = num_frames - 4
        anchor_frame = frame_begin - 1 if frame_begin > 0 else 0
        packet_ref_origin = window_pos[anchor_frame, 0]

        target_pos = np.zeros((4, 5, 3), dtype=np.float64)
        target_quat = np.zeros((4, 5, 4), dtype=np.float64)
        for f in range(4):
            src = frame_begin + f
            for p in range(5):
                ref_origin = human_origin_w if self.reference_frame == "global" else packet_ref_origin
                rel = window_pos[src, p] - ref_origin
                transformed = quat_rotate_wxyz(align, rel)
                if self.reference_frame == "global":
                    transformed = transformed + robot_origin_w
                target_pos[f, p] = transformed
                target_quat[f, p] = _quat_unit(quat_mul(align, window_quat[src, p]))

        out = np.empty(324, dtype=np.float64)
        cursor = 0
        for f in range(4):
            for p in range(5):
                out[cursor : cursor + 3] = quat_rotate_wxyz(inv_root, target_pos[f, p] - root_position)
                cursor += 3
        for f in range(4):
            for p in range(1, 5):
                out[cursor : cursor + 3] = quat_rotate_wxyz(inv_root, target_pos[f, p] - robot_pos_w[links[p]])
                cursor += 3
        for f in range(4):
            out[cursor : cursor + 6] = _quat_to_rot6d_rows(quat_mul(inv_root, target_quat[f, 0]))
            cursor += 6
        for f in range(4):
            for p in range(1, 5):
                out[cursor : cursor + 6] = _quat_to_rot6d_rows(quat_mul(inv_root, target_quat[f, p]))
                cursor += 6
        for f in range(4):
            for p in range(1, 5):
                inv_robot = quat_conj(_quat_unit(robot_rot_w[links[p]]))
                out[cursor : cursor + 6] = _quat_to_rot6d_rows(quat_mul(inv_robot, target_quat[f, p]))
                cursor += 6
        assert cursor == 324

        if self.reference_frame == "global":
            cur_target_w = target_pos[0].copy()
            cur_robot_w = robot_pos_w[links].copy()
        else:
            cur_target_w = target_pos[0] + root_pos_w[None, :]
            cur_robot_w = robot_pos_w[links] + root_pos_w[None, :]
        return out, (cur_target_w, target_quat[0].copy()), (cur_robot_w, robot_rot_w[links].copy())

    def step(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        ang_vel_body: np.ndarray,
        q_mujoco: np.ndarray,
        dq_mujoco: np.ndarray,
        window_pos: np.ndarray,
        window_quat_wxyz: np.ndarray,
        *,
        standing: bool = False,
        blend_from_window: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> dict[str, Any]:
        """Run one 50 Hz Anchor 1 policy tick and return target joint angles + tracking diagnostics."""
        t0 = time.perf_counter()
        root_pos = np.asarray(root_pos, dtype=np.float64)
        root_quat = _quat_unit(root_quat_wxyz)
        q_mujoco = np.asarray(q_mujoco, dtype=np.float64)
        dq_mujoco = np.asarray(dq_mujoco, dtype=np.float64)
        window_pos = np.asarray(window_pos, dtype=np.float64)
        window_quat_wxyz = np.asarray(window_quat_wxyz, dtype=np.float64)

        if not self.initialized:
            self.initialized = True
            self.human_session_origin_w = np.array([window_pos[0, 0, 0], window_pos[0, 0, 1], 0.0], dtype=np.float64)
            self.robot_session_origin_w = np.array([root_pos[0], root_pos[1], 0.0], dtype=np.float64)
            self.heading_alignment = quat_mul(
                _calc_heading_quat(root_quat), _calc_heading_quat_inv(window_quat_wxyz[0, 0])
            )

        q_rel_isaac = (q_mujoco - ANCHOR1_G1_DEFAULT_ANGLES)[ANCHOR1_MUJOCO_TO_ISAACLAB]
        dq_isaac = dq_mujoco[ANCHOR1_MUJOCO_TO_ISAACLAB]
        self.history.append(
            {
                "base_quat": root_quat.copy(),
                "base_ang_vel": np.asarray(ang_vel_body, dtype=np.float64).copy(),
                "body_q": q_rel_isaac.copy(),
                "body_dq": dq_isaac.copy(),
                "last_action": self.previous.copy(),
            }
        )

        sel_window_pos = window_pos
        sel_window_quat = window_quat_wxyz
        sel_human_origin = self.human_session_origin_w
        sel_robot_origin = self.robot_session_origin_w
        sel_heading = self.heading_alignment

        if standing:
            if not self.was_standing or self.stand_to_pos is None:
                hold_root = root_pos if self.reference_frame == "global" else np.zeros(3, dtype=np.float64)
                self.stand_from_pos, self.stand_from_quat = self._capture_hold_window(hold_root, root_quat, q_mujoco)
                self.stand_to_pos, self.stand_to_quat = self._capture_hold_window(
                    hold_root, _calc_heading_quat(root_quat), ANCHOR1_G1_DEFAULT_ANGLES
                )
                self.stand_tick = 0
            assert self.stand_from_pos is not None and self.stand_from_quat is not None
            assert self.stand_to_pos is not None and self.stand_to_quat is not None
            alpha = min(1.0, self.stand_tick / float(self.stand_blend_ticks))
            self.stand_tick += 1
            sel_window_pos = (1.0 - alpha) * self.stand_from_pos + alpha * self.stand_to_pos
            sel_window_quat = np.empty_like(self.stand_to_quat)
            for f in range(4):
                for p in range(5):
                    sel_window_quat[f, p] = _quat_slerp_single(
                        self.stand_from_quat[f, p], self.stand_to_quat[f, p], alpha
                    )
            sel_human_origin = np.zeros(3, dtype=np.float64)
            sel_robot_origin = np.zeros(3, dtype=np.float64)
            sel_heading = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            if self.was_standing:
                self.human_session_origin_w = np.array(
                    [window_pos[0, 0, 0], window_pos[0, 0, 1], 0.0], dtype=np.float64
                )
                self.robot_session_origin_w = np.array([root_pos[0], root_pos[1], 0.0], dtype=np.float64)
                self.heading_alignment = quat_mul(
                    _calc_heading_quat(root_quat), _calc_heading_quat_inv(window_quat_wxyz[0, 0])
                )
                sel_human_origin = self.human_session_origin_w
                sel_robot_origin = self.robot_session_origin_w
                sel_heading = self.heading_alignment

            if blend_from_window is not None:
                from_p, from_q, alpha = blend_from_window
                alpha = max(0.0, min(1.0, float(alpha)))
                # Blend in robot-aligned frame then pass identity alignment
                aligned_p = np.empty((4, 5, 3), dtype=np.float64)
                aligned_q = np.empty((4, 5, 4), dtype=np.float64)
                f0 = window_pos.shape[0] - 4
                anchor_f = f0 - 1 if f0 > 0 else 0
                pkt_ref = window_pos[anchor_f, 0]
                for f in range(4):
                    src = f0 + f
                    for p in range(5):
                        ref_o = sel_human_origin if self.reference_frame == "global" else pkt_ref
                        tp = quat_rotate_wxyz(sel_heading, window_pos[src, p] - ref_o)
                        if self.reference_frame == "global":
                            tp = tp + sel_robot_origin
                        tq = _quat_unit(quat_mul(sel_heading, window_quat_wxyz[src, p]))
                        aligned_p[f, p] = (1.0 - alpha) * from_p[f, p] + alpha * tp
                        aligned_q[f, p] = _quat_slerp_single(from_q[f, p], tq, alpha)
                sel_window_pos = aligned_p
                sel_window_quat = aligned_q
                sel_human_origin = np.zeros(3, dtype=np.float64)
                sel_robot_origin = np.zeros(3, dtype=np.float64)
                sel_heading = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self.was_standing = standing

        sparse324, target_w, robot_w = self.build_sparse_observation(
            sel_window_pos,
            sel_window_quat,
            sel_heading,
            root_pos,
            root_quat,
            q_mujoco,
            sel_human_origin,
            sel_robot_origin,
        )

        enc_in = np.zeros((1, 327), dtype=np.float32)
        enc_in[0, 3:] = sparse324.astype(np.float32)
        token64 = np.asarray(self._encoder_fn(enc_in), dtype=np.float32).reshape(64)

        hist_list = list(self.history)
        hist10 = [hist_list[0]] * (10 - len(hist_list)) + hist_list if len(hist_list) < 10 else hist_list[-10:]

        dec_in = np.empty(1319, dtype=np.float32)
        c = 0
        dec_in[c : c + 64] = token64
        c += 64
        dec_in[c : c + 324] = sparse324.astype(np.float32)
        c += 324
        for e in hist10:
            dec_in[c : c + 3] = e["base_ang_vel"]
            c += 3
        for e in hist10:
            dec_in[c : c + 29] = e["body_q"]
            c += 29
        for e in hist10:
            dec_in[c : c + 29] = e["body_dq"]
            c += 29
        for e in hist10:
            dec_in[c : c + 29] = e["last_action"]
            c += 29
        gravity_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for e in hist10:
            dec_in[c : c + 3] = quat_rotate_wxyz(quat_conj(e["base_quat"]), gravity_w)
            c += 3
        dec_in[c] = self.source_bit
        c += 1
        assert c == 1319

        raw_action = np.asarray(self._decoder_fn(dec_in[None, :]), dtype=np.float64).reshape(29)
        clipped = np.clip(raw_action, -self.action_clip, self.action_clip)
        self.previous = clipped.copy()
        q_target = ANCHOR1_G1_DEFAULT_ANGLES + clipped[ANCHOR1_ISAACLAB_TO_MUJOCO] * ANCHOR1_G1_ACTION_SCALE
        infer_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "q_target": q_target,
            "action": clipped,
            "sparse_obs": sparse324,
            "token": token64,
            "target_pos_w": target_w[0],
            "target_quat_w": target_w[1],
            "robot_pos_w": robot_w[0],
            "robot_quat_w": robot_w[1],
            "infer_ms": infer_ms,
        }

    def step_managed(
        self,
        root_pos: np.ndarray,
        root_quat_wxyz: np.ndarray,
        ang_vel_body: np.ndarray,
        q_mujoco: np.ndarray,
        dq_mujoco: np.ndarray,
        *,
        packet: Mapping[str, Any] | None = None,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Managed live-teleop tick with ``STAND_HOLD`` -> ``BLEND_IN`` -> ``TELEOP`` & source timeout watchdog."""
        stamp = time.monotonic() if now_s is None else float(now_s)
        if packet is not None:
            self._last_window_pos = np.asarray(packet["sparse_position"], dtype=np.float64)
            self._last_window_quat = np.asarray(packet["sparse_orientation"], dtype=np.float64)
            self._last_valid_time = stamp

        source_fresh = (
            self._last_valid_time is not None
            and self._last_window_pos is not None
            and self._last_window_quat is not None
            and (stamp - self._last_valid_time) <= self.source_timeout_s
        )

        if not source_fresh:
            self.lifecycle_state = "STAND_HOLD"
            hold_root = np.asarray(root_pos, dtype=np.float64) if self.reference_frame == "global" else np.zeros(3)
            dummy_p, dummy_q = self._capture_hold_window(hold_root, _quat_unit(root_quat_wxyz), q_mujoco)
            res = self.step(
                root_pos, root_quat_wxyz, ang_vel_body, q_mujoco, dq_mujoco, dummy_p, dummy_q, standing=True
            )
            res["lifecycle_state"] = self.lifecycle_state
            return res

        assert self._last_window_pos is not None and self._last_window_quat is not None
        blend_arg: tuple[np.ndarray, np.ndarray, float] | None = None
        if self.lifecycle_state == "STAND_HOLD":
            hold_root = np.asarray(root_pos, dtype=np.float64) if self.reference_frame == "global" else np.zeros(3)
            self._blend_from_pos, self._blend_from_quat = self._capture_hold_window(
                hold_root, _quat_unit(root_quat_wxyz), q_mujoco
            )
            self._blend_tick = 1
            self.lifecycle_state = "BLEND_IN"

        if self.lifecycle_state == "BLEND_IN":
            assert self._blend_from_pos is not None and self._blend_from_quat is not None
            alpha = min(1.0, self._blend_tick / float(self.blend_in_ticks))
            blend_arg = (self._blend_from_pos, self._blend_from_quat, alpha)
            self._blend_tick += 1
            if alpha >= 1.0:
                self.lifecycle_state = "TELEOP"

        res = self.step(
            root_pos,
            root_quat_wxyz,
            ang_vel_body,
            q_mujoco,
            dq_mujoco,
            self._last_window_pos,
            self._last_window_quat,
            standing=False,
            blend_from_window=blend_arg,
        )
        res["lifecycle_state"] = self.lifecycle_state
        return res


# --------------------------------------------------------------------------- Articulated Revo2 display & Ghost overlay


def _rpy_to_quat_wxyz_str(rpy_str: str) -> str:
    from scipy.spatial.transform import Rotation

    r, p, y = (float(x) for x in rpy_str.split())
    q_xyzw = Rotation.from_euler("xyz", [r, p, y]).as_quat()
    return f"{q_xyzw[3]:.9g} {q_xyzw[0]:.9g} {q_xyzw[1]:.9g} {q_xyzw[2]:.9g}"


def _build_revo2_hand_subtree(
    urdf_path: Path,
    mesh_dir: Path,
    asset_el: ET.Element,
    mount_pos: str,
    mount_euler: str,
    side: str,
) -> ET.Element:
    urdf = ET.parse(urdf_path).getroot()
    links = {lk.attrib["name"]: lk for lk in urdf.findall("link")}
    children_by_parent: dict[str, list[ET.Element]] = {}
    for j in urdf.findall("joint"):
        parent_el = j.find("parent")
        if parent_el is not None:
            children_by_parent.setdefault(parent_el.attrib["link"], []).append(j)
    added_meshes: set[str] = set()

    def add_visuals(body_el: ET.Element, link_name: str) -> None:
        lk = links[link_name]
        ET.SubElement(body_el, "inertial", pos="0 0 0", mass="0.005", diaginertia="1e-6 1e-6 1e-6")
        for vi, vis in enumerate(lk.findall("visual")):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            rel_file = mesh_el.attrib["filename"]
            abs_mesh = (urdf_path.parent / rel_file).resolve()
            if not abs_mesh.is_file():
                abs_mesh = (mesh_dir / rel_file).resolve()
            if not abs_mesh.is_file():
                raise FileNotFoundError(f"Missing Revo2 mesh {rel_file!r} (checked {abs_mesh})")
            mname = f"revo2_emr_{link_name}_{vi}"
            if mname not in added_meshes:
                ET.SubElement(asset_el, "mesh", name=mname, file=str(abs_mesh))
                added_meshes.add(mname)
            if "touch" in link_name:
                rgba = "0.22 0.24 0.28 1"
            elif "base_visual" in rel_file:
                rgba = "0.25 0.27 0.32 1"
            elif "base" in link_name:
                rgba = "0.86 0.88 0.91 1"
            else:
                rgba = "0.94 0.95 0.97 1"
            ET.SubElement(
                body_el,
                "geom",
                type="mesh",
                mesh=mname,
                contype="0",
                conaffinity="0",
                group="1",
                density="0",
                rgba=rgba,
            )

    def build_body(
        link_name: str,
        body_pos: str,
        body_euler: str | None = None,
        body_quat: str | None = None,
        joint_el: ET.Element | None = None,
    ) -> ET.Element:
        attr = {"name": f"revo2_{link_name}", "pos": body_pos}
        if body_euler is not None:
            attr["euler"] = body_euler
        if body_quat is not None:
            attr["quat"] = body_quat
        body = ET.Element("body", **attr)
        add_visuals(body, link_name)
        if joint_el is not None:
            axis_el = joint_el.find("axis")
            lim_el = joint_el.find("limit")
            if axis_el is not None and lim_el is not None:
                ET.SubElement(
                    body,
                    "joint",
                    name=joint_el.attrib["name"],
                    type="hinge",
                    pos="0 0 0",
                    axis=axis_el.attrib["xyz"],
                    range=f"{lim_el.attrib['lower']} {lim_el.attrib['upper']}",
                )
        for ch_j in children_by_parent.get(link_name, []):
            ch_el = ch_j.find("child")
            if ch_el is None:
                continue
            ch_link = ch_el.attrib["link"]
            org = ch_j.find("origin")
            xyz = org.attrib.get("xyz", "0 0 0") if org is not None else "0 0 0"
            rpy = org.attrib.get("rpy", "0 0 0") if org is not None else "0 0 0"
            qstr = _rpy_to_quat_wxyz_str(rpy)
            jtype = ch_j.attrib["type"]
            if jtype == "fixed":
                if links[ch_link].findall("visual"):
                    body.append(build_body(ch_link, xyz, body_quat=qstr, joint_el=None))
            elif jtype == "revolute":
                body.append(build_body(ch_link, xyz, body_quat=qstr, joint_el=ch_j))
        return body

    return build_body(f"{side}_base_link", mount_pos, body_euler=mount_euler, joint_el=None)


def build_anchor1_articulated_revo2_scene(
    sim_assets_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
    revo2_urdf_dir: Path | str | None = None,
    revo2_mesh_dir: Path | str | None = None,
) -> tuple[Path, bool]:
    """Build an articulated 22-joint BrainCo Revo2 G1 display scene XML, or fall back to static hands.

    Returns ``(scene_xml_path, articulated_available)``. Physics always runs untouched on
    ``brainco_matched.xml``; the articulated XML is used solely for rendering/visualizing Revo2
    finger motion when EMR's ``brainco_revo2_emr`` assets are present.
    """
    src_dir = Path(sim_assets_dir)
    fallback_scene = src_dir / "scene.xml"
    urdf_dir = (
        Path(revo2_urdf_dir)
        if revo2_urdf_dir is not None
        else (paths.ASSETS_DIR / "robots" / "brainco_revo2_emr")
    )
    mesh_dir = Path(revo2_mesh_dir) if revo2_mesh_dir is not None else (paths.ASSETS_DIR / "robots" / "brainco_revo2")
    left_urdf = urdf_dir / "revo2_left_hand_emr.urdf"
    right_urdf = urdf_dir / "revo2_right_hand_emr.urdf"
    if not (left_urdf.is_file() and right_urdf.is_file()):
        return fallback_scene, False

    out_dir = Path(output_dir) if output_dir is not None else (paths.CACHE_DIR / "anchor1_sim")
    out_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(src_dir / "brainco_matched.xml")
    root = tree.getroot()
    comp = root.find("compiler")
    asset_el = root.find("asset")
    if comp is None or asset_el is None:
        return fallback_scene, False
    comp.attrib["meshdir"] = str((src_dir / comp.attrib["meshdir"]).resolve())

    for side, mount_euler in (("left", "-1.570796326 0 -1.570796326"), ("right", "1.570796326 0 1.570796326")):
        wrist_body = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        if wrist_body is None:
            return fallback_scene, False
        old_base = wrist_body.find(f"body[@name='{side}_base_link']")
        if old_base is None:
            return fallback_scene, False
        mount_pos = old_base.attrib["pos"]
        wrist_body.remove(old_base)
        urdf_path = left_urdf if side == "left" else right_urdf
        wrist_body.append(_build_revo2_hand_subtree(urdf_path, mesh_dir, asset_el, mount_pos, mount_euler, side))

    robot_out = out_dir / "g1_brainco_articulated.xml"
    ET.indent(tree, space="  ")
    tree.write(robot_out, encoding="utf-8")

    scene_out = out_dir / "scene_brainco_articulated.xml"
    scene_out.write_text(
        f"""<mujoco model="g1_29dof_brainco_articulated scene">
  <include file="{robot_out.name}" />
  <statistic center="0 0 0.5" extent="2.0" />
  <visual>
    <headlight diffuse="0.65 0.65 0.65" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15" />
    <rgba haze="0.15 0.25 0.35 1" />
    <global azimuth="-130" elevation="-20" offwidth="1280" offheight="720" />
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.30 0.48 0.68" rgb2="0.04 0.06 0.10" width="512" height="3072" />
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.20 0.30 0.40" rgb2="0.11 0.20 0.30"
      markrgb="0.75 0.80 0.85" width="300" height="300" />
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.18" />
  </asset>
  <worldbody>
    <light pos="0.5 0.5 2.4" dir="-0.2 -0.2 -1" directional="true" />
    <light pos="-1.0 1.2 1.8" dir="0.4 -0.4 -0.8" directional="true" diffuse="0.35 0.35 0.40" />
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" />
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    return scene_out, True


def set_revo2_slots_on_mujoco_data(model: Any, data: Any, side: str, slots_01: np.ndarray) -> None:
    """Apply Anchor 1 ``[0, 1]`` Revo2 motor slots onto an articulated MuJoCo display ``MjData``."""
    mujoco: Any = importlib.import_module("mujoco")
    s = np.clip(np.asarray(slots_01, dtype=np.float64), 0.0, 1.0)
    upper = np.asarray(ANCHOR1_REVO2_UPPER_LIMITS, dtype=np.float64)
    rad_by_suffix = {
        "thumb_proximal_joint": s[0] * upper[0],
        "thumb_metacarpal_joint": s[1] * upper[1],
        "index_proximal_joint": s[2] * upper[2],
        "middle_proximal_joint": s[3] * upper[3],
        "ring_proximal_joint": s[4] * upper[4],
        "pinky_proximal_joint": s[5] * upper[5],
    }
    for suffix, val in rad_by_suffix.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{suffix}")
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val
    for distal_suffix, (driver_suffix, ratio) in _REVO2_MIMIC_RATIOS.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_{distal_suffix}")
        if jid >= 0:
            lo, hi = model.jnt_range[jid]
            data.qpos[model.jnt_qposadr[jid]] = float(np.clip(rad_by_suffix[driver_suffix] * ratio, lo, hi))


def draw_anchor1_reference_ghost(
    scn: Any,
    *,
    hp14_world: np.ndarray | None = None,
    vr5_world: np.ndarray | None = None,
    vr5_trail: Sequence[np.ndarray] | None = None,
    ghost_history: Sequence[np.ndarray] | None = None,
) -> None:
    """Draw the translucent scaled ``H'`` reference ghost skeleton & fading 5-point trails into ``MjvScene``."""
    mujoco: Any = importlib.import_module("mujoco")

    def add_sphere(pos: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, radius, radius], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.array(rgba, dtype=np.float32),
        )
        scn.ngeom += 1

    def add_capsule(p0: np.ndarray, p1: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        if scn.ngeom >= scn.maxgeom:
            return
        a = np.asarray(p0, dtype=np.float64)
        b = np.asarray(p1, dtype=np.float64)
        if np.linalg.norm(b - a) < 1e-5:
            return
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scn.ngeom += 1

    if ghost_history is not None and len(ghost_history) >= 14:
        for idx_back, alpha in ((-14, 0.12), (-7, 0.20)):
            pts_past = ghost_history[idx_back]
            for a, b in _H_PRIME_EDGES[:13]:
                add_capsule(pts_past[a], pts_past[b], 0.015, (0.12, 0.85, 0.92, alpha))

    if vr5_trail is not None and len(vr5_trail) >= 2:
        trail_rgb = (
            (0.15, 0.88, 1.00),
            (0.18, 0.98, 0.45),
            (0.18, 0.98, 0.45),
            (1.00, 0.68, 0.15),
            (1.00, 0.68, 0.15),
        )
        n_t = len(vr5_trail)
        indices = list(range(0, n_t, 2))
        if indices[-1] != n_t - 1:
            indices.append(n_t - 1)
        for seg_k in range(len(indices) - 1):
            i0, i1 = indices[seg_k], indices[seg_k + 1]
            frac = (seg_k + 1) / float(len(indices) - 1)
            alpha = 0.08 + 0.56 * (frac ** 1.5)
            radius = 0.0045 + 0.0055 * frac
            p_prev, p_next = vr5_trail[i0], vr5_trail[i1]
            for pt_i in range(5):
                r, g, b = trail_rgb[pt_i]
                add_capsule(p_prev[pt_i], p_next[pt_i], radius, (r, g, b, alpha))

    if hp14_world is not None:
        for edge_i, (a, b) in enumerate(_H_PRIME_EDGES):
            if edge_i == 0:
                rad, rgba = 0.030, (0.12, 0.92, 0.82, 0.42)
            elif edge_i >= 13:
                rad, rgba = 0.014, (0.12, 0.92, 0.82, 0.30)
            else:
                rad, rgba = 0.020, (0.14, 0.95, 0.72, 0.44)
            add_capsule(hp14_world[a], hp14_world[b], rad, rgba)
        vr5_colors = {
            0: (0.15, 0.90, 1.00, 0.88),
            4: (0.15, 0.98, 0.40, 0.88),
            7: (0.15, 0.98, 0.40, 0.88),
            10: (1.00, 0.68, 0.15, 0.88),
            13: (1.00, 0.68, 0.15, 0.88),
        }
        for j in range(14):
            if j in vr5_colors:
                add_sphere(hp14_world[j], 0.026 if j == 0 else 0.022, vr5_colors[j])
            else:
                add_sphere(hp14_world[j], 0.021, (0.18, 0.94, 0.78, 0.48))
    elif vr5_world is not None:
        vr5_colors_5 = (
            (0.15, 0.90, 1.00, 0.88),
            (0.15, 0.98, 0.40, 0.88),
            (0.15, 0.98, 0.40, 0.88),
            (1.00, 0.68, 0.15, 0.88),
            (1.00, 0.68, 0.15, 0.88),
        )
        for pt_i in range(5):
            add_sphere(vr5_world[pt_i], 0.026 if pt_i == 0 else 0.022, vr5_colors_5[pt_i])


# --------------------------------------------------------------------------- Anchor1MuJoCoSim


@dataclass
class Anchor1SimMetrics:
    """Summary telemetry from an :class:`Anchor1MuJoCoSim` rollout."""

    ticks: int
    fell: bool
    min_pelvis_z_m: float
    mean_wrist_err_mm: float
    mean_ankle_err_mm: float
    mean_wrist_rot_err_deg: float
    mean_policy_ms: float
    p95_policy_ms: float
    torque_sat_ticks: int


class Anchor1MuJoCoSim:
    """Closed-loop pure-Python CPU MuJoCo Sim-Deploy runner for Anchor 1 (G1 + optional Revo2 hands)."""

    def __init__(
        self,
        *,
        assets_dir: Path | str | None = None,
        policy_dir: Path | str | None = None,
        sim_dir: Path | str | None = None,
        reference_frame: Literal["global", "relocate"] = "relocate",
        error_source: Literal["reference", "reconstructed"] = "reference",
        source_timeout_s: float = 0.25,
        articulated_hands: bool = True,
        physics_substeps: int = 4,
    ) -> None:
        try:
            self._mujoco: Any = importlib.import_module("mujoco")
        except ImportError as exc:
            raise ImportError(
                "mujoco is required for Anchor1MuJoCoSim (install with `uv sync --extra sim-deploy`)."
            ) from exc

        pdir = resolve_anchor1_policy_dir(assets_dir) if policy_dir is None else Path(policy_dir)
        sdir = resolve_anchor1_sim_dir(assets_dir) if sim_dir is None else Path(sim_dir)
        self.policy_dir = pdir
        self.sim_dir = sdir
        self.physics_substeps = max(1, int(physics_substeps))

        self.policy = Anchor1PolicyRuntime(
            pdir,
            reference_frame=reference_frame,
            error_source=error_source,
            source_timeout_s=source_timeout_s,
        )

        self.model = self._mujoco.MjModel.from_xml_path(str(sdir / "scene.xml"))
        self.model.opt.timestep = ANCHOR1_DT / float(self.physics_substeps)
        self.data = self._mujoco.MjData(self.model)

        self.articulated_hands = False
        if articulated_hands:
            disp_scene, self.articulated_hands = build_anchor1_articulated_revo2_scene(sdir)
        else:
            disp_scene = sdir / "scene.xml"

        if self.articulated_hands:
            self.disp_model = self._mujoco.MjModel.from_xml_path(str(disp_scene))
            self.disp_data = self._mujoco.MjData(self.disp_model)
            self._disp_body_qpos_adr = [
                int(self.disp_model.jnt_qposadr[self._mujoco.mj_name2id(
                    self.disp_model, self._mujoco.mjtObj.mjOBJ_JOINT, nm
                )])
                for nm in ANCHOR1_G1_JOINT_NAMES
            ]
            self._hand_geom_mask = self._compute_hand_geom_mask(self.disp_model)
        else:
            self.disp_model = self.model
            self.disp_data = self.data
            self._disp_body_qpos_adr = []
            self._hand_geom_mask = None

        self._ctrl_lo = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_hi = self.model.actuator_ctrlrange[:, 1].copy()
        self.reset()

    @staticmethod
    def _compute_hand_geom_mask(model: Any) -> dict[str, np.ndarray]:
        masks: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            mask = np.zeros(model.ngeom, dtype=bool)
            for gid in range(model.ngeom):
                bname = model.body(int(model.geom_bodyid[gid])).name
                if bname.startswith(f"revo2_{side}_") or bname == f"{side}_wrist_yaw_link":
                    mask[gid] = True
            masks[side] = mask
        return masks

    def reset(
        self,
        *,
        root_pos: Sequence[float] = (0.0, 0.0, 0.793),
        root_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    ) -> None:
        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = np.asarray(root_pos, dtype=np.float64)
        self.data.qpos[3:7] = _quat_unit(np.asarray(root_quat_wxyz, dtype=np.float64))
        self.data.qpos[7:36] = ANCHOR1_G1_DEFAULT_ANGLES
        self.data.qvel[:] = 0.0
        self._mujoco.mj_forward(self.model, self.data)
        self.policy.reset()
        self._sync_display(None, None)

    def _sync_display(self, left_slots: np.ndarray | None, right_slots: np.ndarray | None) -> None:
        if not self.articulated_hands:
            return
        self.disp_data.qpos[:7] = self.data.qpos[:7]
        for idx, adr in enumerate(self._disp_body_qpos_adr):
            self.disp_data.qpos[adr] = self.data.qpos[7 + idx]
        if left_slots is not None:
            set_revo2_slots_on_mujoco_data(self.disp_model, self.disp_data, "left", left_slots)
        if right_slots is not None:
            set_revo2_slots_on_mujoco_data(self.disp_model, self.disp_data, "right", right_slots)
        self._mujoco.mj_forward(self.disp_model, self.disp_data)

    def _apply_pd_substeps(self, q_target: np.ndarray) -> bool:
        saturated = False
        for _ in range(self.physics_substeps):
            q = self.data.qpos[7:36]
            dq = self.data.qvel[6:35]
            tau = ANCHOR1_G1_KPS * (q_target - q) - ANCHOR1_G1_KDS * dq
            clipped = np.clip(tau, self._ctrl_lo, self._ctrl_hi)
            if np.any(np.abs(tau - clipped) > 1e-3):
                saturated = True
            self.data.ctrl[:] = clipped
            self._mujoco.mj_step(self.model, self.data)
        return saturated

    def step_tick(
        self,
        window_pos: np.ndarray,
        window_quat_wxyz: np.ndarray,
        *,
        standing: bool = False,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Execute one 50 Hz Anchor 1 policy step + 200 Hz MuJoCo PD physics substeps."""
        root_pos = self.data.qpos[:3].copy()
        root_quat = self.data.qpos[3:7].copy()
        ang_vel = self.data.qvel[3:6].copy()
        q = self.data.qpos[7:36].copy()
        dq = self.data.qvel[6:35].copy()

        pol = self.policy.step(
            root_pos, root_quat, ang_vel, q, dq, window_pos, window_quat_wxyz, standing=standing
        )
        sat = self._apply_pd_substeps(pol["q_target"])
        self._sync_display(left_hand_revo2, right_hand_revo2)

        t_pos, r_pos = pol["target_pos_w"], pol["robot_pos_w"]
        t_q, r_q = pol["target_quat_w"], pol["robot_quat_w"]
        wrist_err_mm = float(np.mean(np.linalg.norm(r_pos[1:3] - t_pos[1:3], axis=-1)) * 1000.0)
        ankle_err_mm = float(np.mean(np.linalg.norm(r_pos[3:5] - t_pos[3:5], axis=-1)) * 1000.0)
        wrist_rot_deg = 0.5 * (_quat_angle_deg(r_q[1], t_q[1]) + _quat_angle_deg(r_q[2], t_q[2]))
        return {
            **pol,
            "pelvis_z": float(self.data.qpos[2]),
            "wrist_err_mm": wrist_err_mm,
            "ankle_err_mm": ankle_err_mm,
            "wrist_rot_err_deg": wrist_rot_deg,
            "torque_saturated": sat,
        }

    def step_managed_tick(
        self,
        *,
        packet: Mapping[str, Any] | None = None,
        now_s: float | None = None,
    ) -> dict[str, Any]:
        """Execute one managed live-teleop tick (with automatic ``STAND_HOLD`` watchdog)."""
        root_pos = self.data.qpos[:3].copy()
        root_quat = self.data.qpos[3:7].copy()
        ang_vel = self.data.qvel[3:6].copy()
        q = self.data.qpos[7:36].copy()
        dq = self.data.qvel[6:35].copy()

        pol = self.policy.step_managed(root_pos, root_quat, ang_vel, q, dq, packet=packet, now_s=now_s)
        sat = self._apply_pd_substeps(pol["q_target"])

        lh = None if packet is None or "left_hand_revo2" not in packet else np.asarray(packet["left_hand_revo2"][-1])
        rh = None if packet is None or "right_hand_revo2" not in packet else np.asarray(packet["right_hand_revo2"][-1])
        self._sync_display(lh, rh)

        t_pos, r_pos = pol["target_pos_w"], pol["robot_pos_w"]
        t_q, r_q = pol["target_quat_w"], pol["robot_quat_w"]
        wrist_err_mm = float(np.mean(np.linalg.norm(r_pos[1:3] - t_pos[1:3], axis=-1)) * 1000.0)
        ankle_err_mm = float(np.mean(np.linalg.norm(r_pos[3:5] - t_pos[3:5], axis=-1)) * 1000.0)
        wrist_rot_deg = 0.5 * (_quat_angle_deg(r_q[1], t_q[1]) + _quat_angle_deg(r_q[2], t_q[2]))
        return {
            **pol,
            "pelvis_z": float(self.data.qpos[2]),
            "wrist_err_mm": wrist_err_mm,
            "ankle_err_mm": ankle_err_mm,
            "wrist_rot_err_deg": wrist_rot_deg,
            "torque_saturated": sat,
            "left_hand_revo2": lh,
            "right_hand_revo2": rh,
        }

    def _render_hand_pip(self, pip_renderer: Any, side: str) -> np.ndarray:
        """Render an occlusion-free close-up of the articulated left or right BrainCo Revo2 hand."""
        assert self._hand_geom_mask is not None
        orig_rgba = self.disp_model.geom_rgba.copy()
        try:
            self.disp_model.geom_rgba[~self._hand_geom_mask[side], 3] = 0.0
            bid = self.disp_model.body(f"revo2_{side}_base_link").id
            hand_pos = self.disp_data.xpos[bid]
            hand_rot = self.disp_data.xmat[bid].reshape(3, 3)
            center = hand_pos + hand_rot @ np.array([0.0, 0.0, 0.075], dtype=np.float64)
            cam = self._mujoco.MjvCamera()
            cam.type = self._mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = center
            cam.distance = 0.25
            cam.azimuth = -135.0 if side == "left" else 135.0
            cam.elevation = -16.0
            pip_renderer.update_scene(self.disp_data, camera=cam)
            return np.asarray(pip_renderer.render(), dtype=np.uint8)
        finally:
            self.disp_model.geom_rgba[:] = orig_rgba

    def run_zmq(
        self,
        subscriber: Anchor1ZMQSubscriber,
        *,
        viewer: bool = True,
        show_ghost: bool = True,
        max_seconds: float | None = None,
        realtime: bool = True,
    ) -> Anchor1SimMetrics:
        """Run the live 50 Hz MuJoCo Sim-Deploy loop fed by an :class:`Anchor1ZMQSubscriber`."""
        self.reset()
        vr5_trail: deque[np.ndarray] = deque(maxlen=30)
        policy_ms_list: list[float] = []
        wrist_errs: list[float] = []
        ankle_errs: list[float] = []
        wrist_rots: list[float] = []
        min_pz = float(self.data.qpos[2])
        sat_ticks = 0
        ticks = 0
        t_start = time.monotonic()

        viewer_ctx: Any = None
        if viewer:
            mv = importlib.import_module("mujoco.viewer")
            viewer_ctx = mv.launch_passive(self.disp_model, self.disp_data)

        try:
            while True:
                t_loop = time.monotonic()
                if max_seconds is not None and (t_loop - t_start) >= max_seconds:
                    break
                if viewer_ctx is not None and not viewer_ctx.is_running():
                    break

                pkt = subscriber.recv_latest(now=t_loop)
                res = self.step_managed_tick(packet=pkt, now_s=t_loop)
                ticks += 1
                policy_ms_list.append(float(res["infer_ms"]))
                min_pz = min(min_pz, float(res["pelvis_z"]))
                if res["torque_saturated"]:
                    sat_ticks += 1
                if res["lifecycle_state"] == "TELEOP":
                    wrist_errs.append(float(res["wrist_err_mm"]))
                    ankle_errs.append(float(res["ankle_err_mm"]))
                    wrist_rots.append(float(res["wrist_rot_err_deg"]))
                    vr5_trail.append(res["target_pos_w"].copy())
                else:
                    vr5_trail.clear()

                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        viewer_ctx.user_scn.ngeom = 0
                        if show_ghost and res["lifecycle_state"] != "STAND_HOLD":
                            draw_anchor1_reference_ghost(
                                viewer_ctx.user_scn,
                                vr5_world=res["target_pos_w"],
                                vr5_trail=vr5_trail,
                            )
                    viewer_ctx.sync()

                if realtime:
                    sleep_s = ANCHOR1_DT - (time.monotonic() - t_loop)
                    if sleep_s > 0.0:
                        time.sleep(sleep_s)
        finally:
            if viewer_ctx is not None:
                viewer_ctx.close()

        return Anchor1SimMetrics(
            ticks=ticks,
            fell=bool(min_pz < 0.35),
            min_pelvis_z_m=min_pz,
            mean_wrist_err_mm=float(np.mean(wrist_errs)) if wrist_errs else 0.0,
            mean_ankle_err_mm=float(np.mean(ankle_errs)) if ankle_errs else 0.0,
            mean_wrist_rot_err_deg=float(np.mean(wrist_rots)) if wrist_rots else 0.0,
            mean_policy_ms=float(np.mean(policy_ms_list)) if policy_ms_list else 0.0,
            p95_policy_ms=float(np.percentile(policy_ms_list, 95)) if policy_ms_list else 0.0,
            torque_sat_ticks=sat_ticks,
        )

    def run_replay(
        self,
        vr5_pos: np.ndarray,
        vr5_quat_wxyz: np.ndarray,
        *,
        h_prime_pos: np.ndarray | None = None,
        left_hand_revo2: np.ndarray | None = None,
        right_hand_revo2: np.ndarray | None = None,
        warmup_ticks: int = 35,
        viewer: bool = False,
        video_path: Path | str | None = None,
        show_ghost: bool = True,
        hand_pip: bool = False,
        width: int = 960,
        height: int = 540,
        camera_distance: float = 2.6,
        camera_azimuth: float = 135.0,
        camera_elevation: float = -15.0,
        title: str = "EMR -> Anchor 1 MuJoCo Sim-Deploy",
    ) -> Anchor1SimMetrics:
        """Closed-loop 50 Hz replay of a calibrated ``H'_5`` (+ optional Revo2 hands) sequence."""
        vp = np.asarray(vr5_pos, dtype=np.float64)
        vq = np.asarray(vr5_quat_wxyz, dtype=np.float64)
        n_frames = len(vp)
        if n_frames < 5:
            raise ValueError(f"Replay requires at least 5 frames, got {n_frames}")

        self.reset()
        vr5_trail: deque[np.ndarray] = deque(maxlen=30)
        ghost_hist: deque[np.ndarray] = deque(maxlen=20)
        policy_ms_list: list[float] = []
        wrist_errs: list[float] = []
        ankle_errs: list[float] = []
        wrist_rots: list[float] = []
        min_pz = float(self.data.qpos[2])
        sat_ticks = 0

        renderer: Any = None
        pip_renderer: Any = None
        writer: Any = None
        viewer_ctx: Any = None
        pil_image: Any = None
        pil_draw: Any = None

        if video_path is not None:
            imageio_ffmpeg: Any = importlib.import_module("imageio_ffmpeg")
            pil_image = importlib.import_module("PIL.Image")
            pil_draw = importlib.import_module("PIL.ImageDraw")
            dst = Path(video_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio_ffmpeg.write_frames(
                str(dst),
                (width, height),
                fps=ANCHOR1_FPS,
                pix_fmt_out="yuv420p",
                quality=7,
            )
            writer.send(None)
            renderer = self._mujoco.Renderer(self.disp_model, height=height, width=width)
            if hand_pip and self.articulated_hands:
                pip_renderer = self._mujoco.Renderer(self.disp_model, height=192, width=192)
        elif viewer:
            mv = importlib.import_module("mujoco.viewer")
            viewer_ctx = mv.launch_passive(self.disp_model, self.disp_data)

        def aligned_hp14(frame_idx: int, res: dict[str, Any]) -> np.ndarray | None:
            if h_prime_pos is None:
                return None
            pts = np.asarray(h_prime_pos[frame_idx], dtype=np.float64)
            shift = res["target_pos_w"][0] - quat_rotate_wxyz(self.policy.heading_alignment, pts[0])
            return quat_rotate_wxyz(self.policy.heading_alignment[None, :], pts) + shift[None, :]

        def render_frame(phase: str, sim_t: float, res: dict[str, Any], hp14_w: np.ndarray | None) -> None:
            if renderer is None or writer is None:
                return
            cam = self._mujoco.MjvCamera()
            cam.type = self._mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [self.data.qpos[0], self.data.qpos[1], 0.85]
            cam.distance = camera_distance
            cam.azimuth = camera_azimuth
            cam.elevation = camera_elevation
            renderer.update_scene(self.disp_data, camera=cam)
            if show_ghost and phase == "TELEOP":
                draw_anchor1_reference_ghost(
                    renderer.scene,
                    hp14_world=hp14_w,
                    vr5_world=res["target_pos_w"],
                    vr5_trail=vr5_trail,
                    ghost_history=ghost_hist if hp14_w is not None else None,
                )
            rgb = np.asarray(renderer.render(), dtype=np.uint8)
            img = pil_image.fromarray(rgb)
            if pip_renderer is not None:
                l_pip = self._render_hand_pip(pip_renderer, "left")
                r_pip = self._render_hand_pip(pip_renderer, "right")
                img.paste(pil_image.fromarray(l_pip), (14, height - 206))
                img.paste(pil_image.fromarray(r_pip), (width - 206, height - 206))
            draw = pil_draw.Draw(img, "RGBA")
            draw.rectangle([(0, 0), (width, 34)], fill=(12, 18, 28, 200))
            hud = (
                f"{title}  |  {phase}  |  t={sim_t:4.1f}s  |  "
                f"wrist={res['wrist_err_mm']:4.1f}mm ({res['wrist_rot_err_deg']:3.1f}deg)  "
                f"ankle={res['ankle_err_mm']:4.1f}mm  |  ONNX={res['infer_ms']:4.1f}ms"
            )
            draw.text((12, 10), hud, fill=(225, 240, 250, 255))
            writer.send(np.asarray(img, dtype=np.uint8))

        total_ticks = 0
        try:
            # 1. Canonical standing warmup ticks
            w0_p = np.repeat(vp[0:1], 5, axis=0)
            w0_q = np.repeat(vq[0:1], 5, axis=0)
            for k in range(max(0, int(warmup_ticks))):
                res = self.step_tick(w0_p, w0_q, standing=True)
                total_ticks += 1
                policy_ms_list.append(float(res["infer_ms"]))
                min_pz = min(min_pz, float(res["pelvis_z"]))
                render_frame("STAND_HOLD", k * ANCHOR1_DT, res, None)
                if viewer_ctx is not None:
                    if not viewer_ctx.is_running():
                        break
                    viewer_ctx.sync()
                    time.sleep(ANCHOR1_DT)

            # 2. Causal 5-frame streaming ticks
            for t in range(4, n_frames):
                if viewer_ctx is not None and not viewer_ctx.is_running():
                    break
                win_p = vp[t - 4 : t + 1]
                win_q = vq[t - 4 : t + 1]
                lh = None if left_hand_revo2 is None else left_hand_revo2[t]
                rh = None if right_hand_revo2 is None else right_hand_revo2[t]
                res = self.step_tick(win_p, win_q, standing=False, left_hand_revo2=lh, right_hand_revo2=rh)
                total_ticks += 1
                policy_ms_list.append(float(res["infer_ms"]))
                min_pz = min(min_pz, float(res["pelvis_z"]))
                wrist_errs.append(float(res["wrist_err_mm"]))
                ankle_errs.append(float(res["ankle_err_mm"]))
                wrist_rots.append(float(res["wrist_rot_err_deg"]))
                if res["torque_saturated"]:
                    sat_ticks += 1
                vr5_trail.append(res["target_pos_w"].copy())
                hp14_w = aligned_hp14(t, res)
                if hp14_w is not None:
                    ghost_hist.append(hp14_w.copy())
                render_frame("TELEOP", (t - 4) * ANCHOR1_DT, res, hp14_w)
                if viewer_ctx is not None:
                    with viewer_ctx.lock():
                        viewer_ctx.user_scn.ngeom = 0
                        if show_ghost:
                            draw_anchor1_reference_ghost(
                                viewer_ctx.user_scn,
                                hp14_world=hp14_w,
                                vr5_world=res["target_pos_w"],
                                vr5_trail=vr5_trail,
                                ghost_history=ghost_hist if hp14_w is not None else None,
                            )
                    viewer_ctx.sync()
                    time.sleep(ANCHOR1_DT)
        finally:
            if writer is not None:
                writer.close()
            if renderer is not None:
                renderer.close()
            if pip_renderer is not None:
                pip_renderer.close()
            if viewer_ctx is not None:
                viewer_ctx.close()

        return Anchor1SimMetrics(
            ticks=total_ticks,
            fell=bool(min_pz < 0.35),
            min_pelvis_z_m=min_pz,
            mean_wrist_err_mm=float(np.mean(wrist_errs)) if wrist_errs else 0.0,
            mean_ankle_err_mm=float(np.mean(ankle_errs)) if ankle_errs else 0.0,
            mean_wrist_rot_err_deg=float(np.mean(wrist_rots)) if wrist_rots else 0.0,
            mean_policy_ms=float(np.mean(policy_ms_list)) if policy_ms_list else 0.0,
            p95_policy_ms=float(np.percentile(policy_ms_list, 95)) if policy_ms_list else 0.0,
            torque_sat_ticks=sat_ticks,
        )
