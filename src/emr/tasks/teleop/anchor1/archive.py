"""Offline H' trajectory archives and training-record exporters for Archon Robotics Anchor 1."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from emr.tasks.teleop.anchor1.common import (
    ANCHOR1_FPS,
    ANCHOR1_H_PRIME_LINKS,
    ANCHOR1_HUMAN_SCALED_SCHEMA,
    ANCHOR1_VR5_LINKS,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
)
from emr.tasks.teleop.types import Anchor5Frame, normalize_quat_wxyz


@dataclass(frozen=True)
class Anchor1HPrimeTrajectory:
    """Calibrated 14-link ``H'`` and 5-link VR-5 trajectory matching Anchor 1's offline ``hprime.npz``."""

    vr5_position: np.ndarray
    vr5_quaternion_wxyz: np.ndarray
    h_prime_position: np.ndarray
    h_prime_quaternion_wxyz: np.ndarray
    fps: float = ANCHOR1_FPS
    source: str = "emr_anchor1_calibrator"
    source_fps: float = ANCHOR1_FPS

    def __post_init__(self) -> None:
        vp = np.ascontiguousarray(self.vr5_position, dtype=np.float32)
        vq = np.ascontiguousarray(self.vr5_quaternion_wxyz, dtype=np.float32)
        hp = np.ascontiguousarray(self.h_prime_position, dtype=np.float32)
        hq = np.ascontiguousarray(self.h_prime_quaternion_wxyz, dtype=np.float32)
        n_frames = vp.shape[0]
        if vp.shape != (n_frames, 5, 3) or vq.shape != (n_frames, 5, 4):
            raise ValueError(f"Invalid VR-5 shapes: {vp.shape}, {vq.shape}")
        if hp.shape != (n_frames, 14, 3) or hq.shape != (n_frames, 14, 4):
            raise ValueError(f"Invalid H-prime shapes: {hp.shape}, {hq.shape}")
        object.__setattr__(self, "vr5_position", vp)
        object.__setattr__(self, "vr5_quaternion_wxyz", vq)
        object.__setattr__(self, "h_prime_position", hp)
        object.__setattr__(self, "h_prime_quaternion_wxyz", hq)

    @property
    def num_frames(self) -> int:
        return int(self.vr5_position.shape[0])

    def to_anchor5_frames(self) -> list[Anchor5Frame]:
        """Convert the VR-5 sequence to EMR :class:`Anchor5Frame` objects (at Unitree G1 scale)."""
        dt = 1.0 / float(self.fps)
        return [
            Anchor5Frame.from_vr5_arrays(
                self.vr5_position[t], self.vr5_quaternion_wxyz[t], timestamp=t * dt
            )
            for t in range(self.num_frames)
        ]

    def save_npz(self, path: Path | str) -> Path:
        return save_anchor1_hprime_npz(self, path)

    def to_training_record(self, *, source_frame_interval: int | None = 1) -> dict[str, Any]:
        return build_anchor1_training_record(self, source_frame_interval=source_frame_interval)


def save_anchor1_hprime_npz(traj: Anchor1HPrimeTrajectory, path: Path | str) -> Path:
    """Save an :class:`Anchor1HPrimeTrajectory` in Anchor 1's exact release ``hprime.npz`` schema."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        dst,
        position=np.ascontiguousarray(traj.vr5_position, dtype=np.float32),
        quaternion=np.ascontiguousarray(traj.vr5_quaternion_wxyz, dtype=np.float32),
        h_prime_position=np.ascontiguousarray(traj.h_prime_position, dtype=np.float32),
        h_prime_quaternion=np.ascontiguousarray(traj.h_prime_quaternion_wxyz, dtype=np.float32),
        fps=np.float64(traj.fps),
        source=np.str_(traj.source),
        source_fps=np.float64(traj.source_fps),
    )
    return dst


def load_anchor1_hprime_npz(path: Path | str) -> Anchor1HPrimeTrajectory:
    """Load an Anchor 1 release ``hprime.npz`` archive."""
    src = Path(path)
    with np.load(src, allow_pickle=False) as archive:
        required = {"position", "quaternion", "h_prime_position", "h_prime_quaternion", "fps"}
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"{src}: missing required hprime.npz keys {missing}")
        fps = float(archive["fps"])
        return Anchor1HPrimeTrajectory(
            vr5_position=np.asarray(archive["position"], dtype=np.float32),
            vr5_quaternion_wxyz=np.asarray(archive["quaternion"], dtype=np.float32),
            h_prime_position=np.asarray(archive["h_prime_position"], dtype=np.float32),
            h_prime_quaternion_wxyz=np.asarray(archive["h_prime_quaternion"], dtype=np.float32),
            fps=fps,
            source=str(archive["source"]) if "source" in archive.files else src.stem,
            source_fps=float(archive["source_fps"]) if "source_fps" in archive.files else fps,
        )


def build_anchor1_training_record(
    traj: Anchor1HPrimeTrajectory, *, source_frame_interval: int | None = 1
) -> dict[str, Any]:
    """Build Anchor 1's ``soma_sparse_ik_targets_v1`` training/replay sidecar record dict."""
    record: dict[str, Any] = {
        "schema_version": ANCHOR1_HUMAN_SCALED_SCHEMA,
        "fps": float(traj.fps),
        "coordinate_frame": "global",
        "rotation_representation": "quaternion",
        "quaternion_component_order": ["x", "y", "z", "w"],
        "source_frame_interval": source_frame_interval,
        "ik_target_link_names": list(ANCHOR1_H_PRIME_LINKS),
        "ik_target_pos": np.ascontiguousarray(traj.h_prime_position, dtype=np.float32),
        "ik_target_quat_xyzw": np.ascontiguousarray(
            quat_wxyz_to_xyzw(traj.h_prime_quaternion_wxyz), dtype=np.float32
        ),
    }
    if source_frame_interval is None:
        record["source_frame_ratio"] = float(traj.source_fps) / max(float(traj.fps), 1e-6)
        record["resample_method"] = "interpolation"
    return record


def validate_anchor1_training_record(
    record: Mapping[str, Any],
    *,
    expected_num_frames: int | None = None,
    expected_fps: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy counterpart to Anchor 1's ``validate_and_select_human_scaled_vr5``."""
    required = {
        "schema_version",
        "fps",
        "coordinate_frame",
        "rotation_representation",
        "quaternion_component_order",
        "source_frame_interval",
        "ik_target_link_names",
        "ik_target_pos",
        "ik_target_quat_xyzw",
    }
    missing = sorted(required.difference(record))
    if missing:
        raise ValueError(f"Training record missing required fields: {missing}")
    if record["schema_version"] != ANCHOR1_HUMAN_SCALED_SCHEMA:
        raise ValueError(f"Unexpected schema_version {record['schema_version']!r}")
    if record["coordinate_frame"] != "global" or record["rotation_representation"] != "quaternion":
        raise ValueError("Record must use global coordinate_frame and quaternion rotation_representation")
    if list(record["quaternion_component_order"]) != ["x", "y", "z", "w"]:
        raise ValueError("quaternion_component_order must be ['x', 'y', 'z', 'w']")

    interval = record["source_frame_interval"]
    if interval is None:
        ratio = record.get("source_frame_ratio")
        if (
            not isinstance(ratio, (int, float, np.integer, np.floating))
            or not math.isfinite(float(ratio))
            or float(ratio) <= 0.0
            or record.get("resample_method") != "interpolation"
        ):
            raise ValueError("Non-integral resampling requires positive source_frame_ratio and interpolation")
    elif not isinstance(interval, (int, np.integer)) or isinstance(interval, (bool, np.bool_)) or int(interval) <= 0:
        raise ValueError("source_frame_interval must be a positive integer or None")

    fps = float(record["fps"])
    if expected_fps is not None and abs(fps - float(expected_fps)) > 1e-4:
        raise ValueError(f"fps={fps}, expected {expected_fps}")

    names = [str(nm) for nm in np.asarray(record["ik_target_link_names"]).tolist()]
    if len(names) != 14 or len(set(names)) != 14:
        raise ValueError(f"Expected 14 unique ik_target_link_names, got {names}")
    missing_vr5 = [nm for nm in ANCHOR1_VR5_LINKS if nm not in names]
    if missing_vr5:
        raise ValueError(f"Missing VR-5 links: {missing_vr5}")

    pos = np.asarray(record["ik_target_pos"], dtype=np.float32)
    quat_xyzw = np.asarray(record["ik_target_quat_xyzw"], dtype=np.float32)
    n_frames = pos.shape[0] if expected_num_frames is None else int(expected_num_frames)
    if pos.shape != (n_frames, 14, 3) or quat_xyzw.shape != (n_frames, 14, 4):
        raise ValueError(f"Unexpected shapes: pos={pos.shape}, quat={quat_xyzw.shape}, expected ({n_frames}, 14, 3/4)")
    if not np.isfinite(pos).all() or not np.isfinite(quat_xyzw).all():
        raise ValueError("IK targets contain NaN or Inf")

    vr5_idx = [names.index(nm) for nm in ANCHOR1_VR5_LINKS]
    vr5_pos = np.ascontiguousarray(pos[:, vr5_idx], dtype=np.float32)
    vr5_quat_wxyz = normalize_quat_wxyz(quat_xyzw_to_wxyz(quat_xyzw[:, vr5_idx])).astype(np.float32)
    return vr5_pos, vr5_quat_wxyz
