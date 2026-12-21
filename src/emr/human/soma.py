"""SOMA body motions to :class:`~emr.human.body.HumanMotion`."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from emr.human.body import HumanMotion
from emr.human.smplx import _source_meta

_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def _hand(side: str) -> tuple[str, ...]:
    return tuple(
        n
        for f in _FINGERS
        for n in ([f"{side}Hand{f}{k}" for k in range(1, 4 if f == "Thumb" else 5)] + [f"{side}Hand{f}End"])
    )


SOMA_JOINT_NAMES: tuple[str, ...] = (
    (
        "Hips",
        "Spine1",
        "Spine2",
        "Chest",
        "Neck1",
        "Neck2",
        "Head",
        "HeadEnd",
        "Jaw",
        "LeftEye",
        "RightEye",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
    )
    + _hand("Left")
    + ("RightShoulder", "RightArm", "RightForeArm", "RightHand")
    + _hand("Right")
    + (
        "LeftLeg",
        "LeftShin",
        "LeftFoot",
        "LeftToeBase",
        "LeftToeEnd",
        "RightLeg",
        "RightShin",
        "RightFoot",
        "RightToeBase",
        "RightToeEnd",
    )
)
SOMA_PARENTS: tuple[int, ...] = (
    -1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    6,
    6,
    6,
    3,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    14,
    19,
    20,
    21,
    22,
    14,
    24,
    25,
    26,
    27,
    14,
    29,
    30,
    31,
    32,
    14,
    34,
    35,
    36,
    37,
    3,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    42,
    47,
    48,
    49,
    50,
    42,
    52,
    53,
    54,
    55,
    42,
    57,
    58,
    59,
    60,
    42,
    62,
    63,
    64,
    65,
    0,
    67,
    68,
    69,
    70,
    0,
    72,
    73,
    74,
    75,
)
NUM_JOINTS, SOMA_UP, Y_UP_TO_Z_UP = (
    77,
    np.array([0.0, 1.0, 0.0]),
    np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
)
_UNITS = {"meters": 1.0, "centimeters": 0.01, "millimeters": 0.001}


def soma_rest_from_identity(
    identity_model_type: str,
    identity_coeffs: np.ndarray,
    scale_params: np.ndarray | None = None,
    assets: str | os.PathLike[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Rest-pose joints ``[77, 3]`` (Y-up, metres, Hips at the origin) and the lowest rest-pose mesh height of a SOMA
    identity, computed with SOMA-X (optional dependency, not installed with EMR).
    """
    try:
        import torch
        from soma import SOMALayer  # ty: ignore[import-not-found]
    except ImportError as e:
        raise ImportError("this SOMA file has no 'rest_joints'; computing them needs SOMA-X ($SOMA_X_ASSETS)") from e
    if not (assets := assets or os.environ.get("SOMA_X_ASSETS")):
        raise ValueError("set SOMA_X_ASSETS to the SOMA-X asset folder")
    layer = SOMALayer(
        str(Path(assets).resolve()),
        identity_model_type=identity_model_type,
        device="cpu",
        enable_procedural_transforms=False,
    )
    with torch.no_grad():
        layer.prepare_identity(
            torch.as_tensor(np.asarray(identity_coeffs, dtype=np.float32)),
            scale_params=None if scale_params is None else torch.as_tensor(np.asarray(scale_params, dtype=np.float32)),
        )
        out = layer.pose(torch.zeros(1, NUM_JOINTS, 3), transl=torch.zeros(1, 3), apply_correctives=False)
    return out["joints"][0].double().numpy(), float(out["vertices"][0, :, 1].min())


def soma_forward_kinematics(
    poses: np.ndarray, transl: np.ndarray, rest_joints: np.ndarray, parents: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Global joint positions ``[T, 77, 3]`` and rotations ``[T, 77, 3, 3]`` in the file's frame from T-pose-relative
    axis-angle ``poses`` ``[T, 77, 3]``, the Hips translation and the rest joints (see the module docstring).
    """
    from scipy.spatial.transform import Rotation

    t, j = poses.shape[:2]
    local = Rotation.from_rotvec(np.asarray(poses, dtype=np.float64).reshape(-1, 3)).as_matrix().reshape(t, j, 3, 3)
    rot, pos, rest = np.empty_like(local), np.empty((t, j, 3)), np.asarray(rest_joints, dtype=np.float64)
    for k in range(j):
        p = int(parents[k])
        rot[:, k] = local[:, k] if p < 0 else rot[:, p] @ local[:, k]
        pos[:, k] = (
            np.asarray(transl, dtype=np.float64) + rest[k]
            if p < 0
            else pos[:, p] + np.einsum("tab,b->ta", rot[:, p], rest[k] - rest[p])
        )
    return pos, rot


def load_soma_npz(path: str | os.PathLike[str], data_root: str | os.PathLike[str] | None = None) -> HumanMotion:
    """:class:`HumanMotion` (77 SOMA joints, z up, metres) of a SOMA-X ``.npz`` animation."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if [str(n) for n in d["joint_names"]] != list(SOMA_JOINT_NAMES):
        raise ValueError(f"{path.name}: joints are not the 77 public SOMA joints")
    if bool(d.get("absolute_pose", False)):
        raise ValueError(f"{path.name}: absolute poses are not supported")
    poses = np.asarray(d["poses"], dtype=np.float64)
    if str(d.get("rotation_repr", "rotvec")) == "matrix":
        from scipy.spatial.transform import Rotation

        poses = Rotation.from_matrix(poses.reshape(-1, 3, 3)).as_rotvec().reshape(len(poses), NUM_JOINTS, 3)
    transl = np.asarray(d["transl"], dtype=np.float64) * _UNITS[str(d.get("unit", "meters"))]
    parents = np.asarray(d["joint_parents"] if "joint_parents" in d else SOMA_PARENTS, dtype=np.int64)
    rest, rest_ground = (
        (np.asarray(d["rest_joints"], dtype=np.float64), float(d["rest_ground_y"]))
        if "rest_joints" in d
        else soma_rest_from_identity(str(d["identity_model_type"]), d["identity_coeffs"], d.get("scale_params"))
    )
    up = str(d.get("up", "y"))
    pos, rot = soma_forward_kinematics(poses, transl, rest, parents)
    if up == "y":
        pos, rot = pos @ Y_UP_TO_Z_UP.T, np.einsum("ab,tjbc->tjac", Y_UP_TO_Z_UP, rot)
    elif up != "z":
        raise ValueError(f"{path.name}: up axis {up!r}")
    meta: dict[str, Any] = {
        "format": "soma_npz",
        "ground": "data",
        **_source_meta(path, data_root),
        "identity_model_type": str(d.get("identity_model_type", "")),
    }
    if "source_file" in d:
        meta["converted_from"] = str(d["source_file"])
    if "converter" in d:
        try:
            meta["converter"] = json.loads(str(d["converter"])).get("tool", "unknown")
        except json.JSONDecodeError:
            meta["converter"] = "unknown"
    return HumanMotion(
        "soma",
        float(d["fps"]) if "fps" in d else 30.0,
        SOMA_JOINT_NAMES,
        parents,
        pos,
        rot,
        rest,
        rest_up=SOMA_UP,
        rest_ground=rest_ground,
        floor_z=0.0,
        meta=meta,
    )


def is_soma_npz(path: str | os.PathLike[str]) -> bool:
    """Whether an ``.npz`` is a SOMA-X animation (has ``identity_model_type``)."""
    with np.load(path, allow_pickle=False) as f:
        return "identity_model_type" in f.files


def load_motion_npz(
    path: str | os.PathLike[str], model_dir: Any = None, data_root: str | os.PathLike[str] | None = None
) -> HumanMotion:
    """A SOMA-X, AMASS-like SMPL-X, canonical ``hoi_dataset`` v2, or HumanML3D Y-up SMPL-X ``.npz``, by content."""
    if is_soma_npz(path):
        return load_soma_npz(path, data_root)
    from emr.datasets.hoi_body import is_hoi_dataset_npz, load_hoi_body

    if is_hoi_dataset_npz(path):
        return load_hoi_body(path, model_dir=model_dir, data_root=data_root)
    from emr.datasets.humanml3d import is_humanml3d_smplx_npz, load_humanml3d_smplx

    if is_humanml3d_smplx_npz(path):
        return load_humanml3d_smplx(path, model_dir=model_dir, data_root=data_root)
    from emr.human.smplx import load_smplx_npz

    return load_smplx_npz(path, model_dir=model_dir, data_root=data_root)


__all__ = [
    "NUM_JOINTS",
    "SOMA_JOINT_NAMES",
    "SOMA_PARENTS",
    "SOMA_UP",
    "is_soma_npz",
    "load_motion_npz",
    "load_soma_npz",
    "soma_forward_kinematics",
    "soma_rest_from_identity",
]
