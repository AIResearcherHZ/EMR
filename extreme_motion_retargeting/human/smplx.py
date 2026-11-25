"""SMPL-X body motions (with hands) to :class:`~extreme_motion_retargeting.human.body.HumanMotion`.

Forward kinematics runs with the ``smplx`` package (``smplx.create`` for the model, ``smplx.lbs``
for the kinematic chain) in float64 on the CPU, on the 55 kinematic joints only (no mesh per frame):
the pelvis, the 21 body joints, jaw and eyes, and the 15 joints of each hand. The hand joints are
kept so that hand retargeting can use them later; locomotion tracks the body joints and wrists.

Two input layouts are read:

* AMASS-like ``.npz`` (:func:`load_smplx_npz`), e.g. the LAFAN1 conversion's ``<clip>.npz``: ``trans``
  ``[T, 3]``, ``poses`` ``[T, 55, 3]`` (or ``[T, 165]``; or ``root_orient`` + ``pose_body``
  [+ ``pose_hand``]) in axis-angle, ``betas``, ``gender``, ``fps`` / ``mocap_frame_rate``, z up.
* GRAB full-body sequences (:func:`extreme_motion_retargeting.datasets.grab.load_grab_body`):
  ``body.params`` with a per-subject template mesh ``vtemp`` instead of betas.

The body models (``smplx/SMPLX_{NEUTRAL,MALE,FEMALE}.npz``) are looked up in ``model_dir``,
default :func:`extreme_motion_retargeting.paths.default_body_models_dir`.

Ground: the motion is used as stored, floor at z = 0. EMR's SMPL-X conversions
(``scripts/data/locomotion/*_to_smplx.py``) are ground aligned; the constant they added to
``trans[:, 2]`` is kept in the file as ``ground_offset_z`` and copied into the motion's metadata.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.human.body import HumanMotion

# The 55 kinematic joints of SMPL-X (smplx.joint_names.JOINT_NAMES[:55]).
SMPLX_BODY_JOINTS: tuple[str, ...] = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
    "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
)
SMPLX_FACE_JOINTS: tuple[str, ...] = ("jaw", "left_eye_smplhf", "right_eye_smplhf")
_FINGERS = ("index", "middle", "pinky", "ring", "thumb")
SMPLX_HAND_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(f"{side}_{f}{k}" for f in _FINGERS for k in (1, 2, 3)) for side in ("left", "right")
}
SMPLX_JOINT_NAMES: tuple[str, ...] = (
    SMPLX_BODY_JOINTS + SMPLX_FACE_JOINTS + SMPLX_HAND_JOINTS["left"] + SMPLX_HAND_JOINTS["right"]
)
NUM_JOINTS = 55
# Canonical frame of SMPL-X: x the subject's left, y up, z forward.
SMPLX_UP = np.array([0.0, 1.0, 0.0])
# Canonical frame -> z-up world for a subject standing upright facing +x: x -> +y, y -> +z, z -> +x.
SMPLX_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass
class SMPLXParams:
    """SMPL-X parameters of a motion.

    Attributes:
        poses: ``[T, 55, 3]`` axis-angle full pose (global orientation, 21 body joints, jaw, eyes,
            15 + 15 hand joints).
        trans: ``[T, 3]`` the model's ``transl``.
        betas: ``[B]`` shape coefficients (may be empty when ``v_template`` is given).
        gender: body model gender.
        fps: frame rate.
        flat_hand_mean: False adds the model's mean hand pose to the hand joints (the smplx
            default); True uses the hand poses as given.
        v_template: optional ``[10475, 3]`` subject template mesh replacing the model's.
        expression: optional ``[T, E]`` expression coefficients (they move the face joints).
        floor_z: world height of the floor.
        meta: source information (relative paths only).
    """

    poses: np.ndarray
    trans: np.ndarray
    betas: np.ndarray
    gender: str
    fps: float
    flat_hand_mean: bool = False
    v_template: np.ndarray | None = None
    expression: np.ndarray | None = None
    floor_z: float = 0.0
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        poses = np.asarray(self.poses, dtype=np.float64)
        self.poses = poses.reshape(poses.shape[0], NUM_JOINTS, 3)
        self.trans = np.asarray(self.trans, dtype=np.float64).reshape(-1, 3)
        self.betas = np.asarray(self.betas, dtype=np.float64).reshape(-1)
        if len(self.trans) != len(self.poses):
            raise ValueError(f"trans has {len(self.trans)} frames, poses {len(self.poses)}")
        self.gender = str(self.gender).lower()
        if self.meta is None:
            self.meta = {}


_MODEL_CACHE: dict[tuple, Any] = {}


def _torch():
    import torch

    return torch


def create_body_model(gender: str = "neutral", num_betas: int = 10, flat_hand_mean: bool = False,
                      v_template: np.ndarray | None = None, model_dir: str | os.PathLike[str] | None = None):
    """``smplx.create(..., model_type="smplx", use_pca=False)`` in float64 (cached without a template)."""
    import smplx

    torch = _torch()
    model_dir = Path(model_dir) if model_dir is not None else paths.default_body_models_dir()
    key = (str(model_dir), gender, int(num_betas), bool(flat_hand_mean))
    if v_template is None and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if not (model_dir / "smplx" / f"SMPLX_{gender.upper()}.npz").is_file():
        raise FileNotFoundError(f"SMPL-X {gender} model not found under {paths.show_path(model_dir)}/smplx; "
                                f"set {paths.BODY_MODELS_ENV}")
    kwargs = {}
    if v_template is not None:
        kwargs["v_template"] = torch.as_tensor(np.asarray(v_template), dtype=torch.float64)
    model = smplx.create(str(model_dir), model_type="smplx", gender=gender, use_pca=False,
                         num_betas=int(num_betas), flat_hand_mean=bool(flat_hand_mean), dtype=torch.float64,
                         **kwargs)
    if v_template is None:
        _MODEL_CACHE[key] = model
    return model


def _global_rotations(pose: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """``[n, J, 3, 3]`` global joint rotations of axis-angle poses ``[n, J, 3]`` along the chain.

    Computed with scipy rather than taken from smplx's chain: ``smplx.lbs.batch_rodrigues`` adds
    1e-8 to the rotation vectors, which leaves its matrices non-orthonormal by about 1e-8."""
    from scipy.spatial.transform import Rotation

    n, j = pose.shape[:2]
    local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(n, j, 3, 3)
    out = np.empty_like(local)
    for k in range(j):  # parents precede their children
        out[:, k] = local[:, k] if parents[k] < 0 else out[:, parents[k]] @ local[:, k]
    return out


def smplx_forward_kinematics(params: SMPLXParams, model_dir: str | os.PathLike[str] | None = None,
                             batch: int = 2048) -> dict[str, np.ndarray]:
    """Global joint positions / rotations and the rest pose of an SMPL-X motion.

    Returns a dict with ``positions`` ``[T, 55, 3]``, ``rotations`` ``[T, 55, 3, 3]``,
    ``rest_positions`` ``[55, 3]`` (zero pose, no translation, zero expression), ``rest_ground``
    (lowest rest-pose vertex along +y) and ``parents`` ``[55]``. The positions equal the joints of
    the full ``smplx`` forward pass (``output.joints[:, :55]``) to float64 round-off; the rotations
    are the exact chain products of the axis-angle pose (hand mean included).
    """
    from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

    torch = _torch()
    num_betas = max(len(params.betas), 1)
    model = create_body_model(params.gender, num_betas, params.flat_hand_mean, params.v_template, model_dir)
    betas = np.zeros((1, num_betas))
    betas[0, : len(params.betas)] = params.betas
    with torch.no_grad():
        betas_t = torch.as_tensor(betas, dtype=torch.float64)
        v_shaped = model.v_template[None] + blend_shapes(betas_t, model.shapedirs)
        rest_joints = vertices2joints(model.J_regressor, v_shaped)[0]  # [55, 3]
        rest_ground = float(v_shaped[0, :, 1].min())
        parents = model.parents.clone()
        pose_mean = model.pose_mean.reshape(NUM_JOINTS, 3)
        # Expression blend shapes move the face vertices and, through the joint regressor, the face
        # joints; the map is linear, so it is applied to the joints directly.
        expr_joints = None
        if params.expression is not None and np.any(params.expression):
            n_expr = min(params.expression.shape[1], model.expr_dirs.shape[-1])
            jx = torch.einsum("jv,vck->jck", model.J_regressor, model.expr_dirs[..., :n_expr])
            expr_joints = torch.einsum("jck,tk->tjc", jx, torch.as_tensor(params.expression[:, :n_expr],
                                                                         dtype=torch.float64))
        positions, rotations = [], []
        for s in range(0, len(params.poses), batch):
            pose = torch.as_tensor(params.poses[s:s + batch], dtype=torch.float64) + pose_mean
            n = pose.shape[0]
            rot = batch_rodrigues(pose.reshape(-1, 3)).reshape(n, NUM_JOINTS, 3, 3)
            joints = rest_joints.expand(n, -1, -1)
            if expr_joints is not None:
                joints = joints + expr_joints[s:s + n]
            posed, _ = batch_rigid_transform(rot, joints.contiguous(), parents, dtype=torch.float64)
            positions.append((posed + torch.as_tensor(params.trans[s:s + n], dtype=torch.float64)[:, None]).numpy())
            rotations.append(_global_rotations(pose.numpy(), parents.numpy()))
    return {
        "positions": np.concatenate(positions).astype(np.float64),
        "rotations": np.concatenate(rotations).astype(np.float64),
        "rest_positions": rest_joints.numpy().astype(np.float64),
        "rest_ground": rest_ground,
        "parents": parents.numpy().astype(np.int64),
    }


def smplx_motion(params: SMPLXParams, model_dir: str | os.PathLike[str] | None = None) -> HumanMotion:
    """:class:`HumanMotion` of all 55 SMPL-X joints."""
    fk = smplx_forward_kinematics(params, model_dir)
    meta = dict(params.meta or {})
    meta.update(gender=params.gender, num_betas=int(len(params.betas)), flat_hand_mean=bool(params.flat_hand_mean),
                subject_template=params.v_template is not None)
    return HumanMotion(
        human_model="smplx", fps=float(params.fps), joint_names=SMPLX_JOINT_NAMES, parents=fk["parents"],
        positions=fk["positions"], rotations=fk["rotations"], rest_positions=fk["rest_positions"],
        rest_up=SMPLX_UP, rest_ground=fk["rest_ground"], floor_z=float(params.floor_z), meta=meta)


def _source_meta(path: Path, root: Path | None) -> dict[str, str]:
    """``source`` relative to the dataset root (else to the repository, else the file name)."""
    path = Path(path).resolve()
    for name, base in (("data", Path(root).resolve() if root is not None else paths.DATA_DIR.resolve()),
                       ("repo", paths.REPO_ROOT.resolve())):
        if path.is_relative_to(base):
            return {"source": path.relative_to(base).as_posix(), "source_root": name}
    return {"source": path.name, "source_root": "unknown"}


def read_smplx_npz(path: str | os.PathLike[str], flat_hand_mean: bool | None = None,
                   data_root: str | os.PathLike[str] | None = None) -> SMPLXParams:
    """SMPL-X parameters from an AMASS-like ``.npz`` (z up, floor at z = 0).

    Args:
        path: the file.
        flat_hand_mean: hand pose convention; default the file's ``flat_hand_mean`` key, else False
            (the smplx default, used by the LAFAN1 conversion and GMR's loader).
        data_root: root that ``meta["source"]`` is relative to (default the EMR data root).
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if "poses" in d:
        poses = np.asarray(d["poses"], dtype=np.float64).reshape(len(d["poses"]), -1, 3)
    elif "root_orient" in d and "pose_body" in d:
        t = len(d["root_orient"])
        poses = np.zeros((t, NUM_JOINTS, 3))
        poses[:, 0] = d["root_orient"]
        poses[:, 1:22] = np.asarray(d["pose_body"]).reshape(t, 21, 3)
        if "pose_hand" in d:
            poses[:, 25:55] = np.asarray(d["pose_hand"]).reshape(t, 30, 3)
    else:
        raise KeyError(f"{path.name}: neither 'poses' nor 'root_orient' + 'pose_body'")
    if poses.shape[1] == 52:  # SMPL-H layout: no jaw / eyes
        poses = np.concatenate([poses[:, :22], np.zeros((len(poses), 3, 3)), poses[:, 22:]], axis=1)
    if poses.shape[1] != NUM_JOINTS:
        raise ValueError(f"{path.name}: {poses.shape[1]} pose joints, expected 55 (SMPL-X) or 52 (SMPL-H)")
    up = str(d.get("output_up", "z"))
    if up != "z":
        raise ValueError(f"{path.name}: up axis {up!r}; only z-up files are supported")
    fps = float(d["fps"]) if "fps" in d else float(d.get("mocap_frame_rate", 30.0))
    trans = np.asarray(d["trans"], dtype=np.float64).copy()
    offset = float(d["ground_offset_z"]) if "ground_offset_z" in d else 0.0
    if flat_hand_mean is None:
        flat_hand_mean = bool(d["flat_hand_mean"]) if "flat_hand_mean" in d else False
    meta: dict[str, Any] = {"format": "amass_npz", "ground": "data", "ground_offset_z": offset,
                            **_source_meta(path, data_root)}
    if "source_file" in d:
        meta["converted_from"] = str(d["source_file"])
    if "converter" in d:
        try:
            meta["converter"] = json.loads(str(d["converter"])).get("tool", "unknown")
        except json.JSONDecodeError:
            meta["converter"] = "unknown"
    return SMPLXParams(poses=poses, trans=trans, betas=np.asarray(d.get("betas", np.zeros(10))),
                       gender=str(d.get("gender", "neutral")), fps=fps, flat_hand_mean=flat_hand_mean,
                       floor_z=0.0, meta=meta)


def load_smplx_npz(path: str | os.PathLike[str], flat_hand_mean: bool | None = None,
                   model_dir: str | os.PathLike[str] | None = None,
                   data_root: str | os.PathLike[str] | None = None) -> HumanMotion:
    """:class:`HumanMotion` of an AMASS-like SMPL-X ``.npz`` (see :func:`read_smplx_npz`)."""
    return smplx_motion(read_smplx_npz(path, flat_hand_mean, data_root), model_dir)


__all__ = [
    "NUM_JOINTS",
    "SMPLXParams",
    "SMPLX_BODY_JOINTS",
    "SMPLX_FACE_JOINTS",
    "SMPLX_HAND_JOINTS",
    "SMPLX_JOINT_NAMES",
    "SMPLX_TO_WORLD",
    "SMPLX_UP",
    "create_body_model",
    "load_smplx_npz",
    "read_smplx_npz",
    "smplx_forward_kinematics",
    "smplx_motion",
]
