"""SMPL-X body motions (with hands) to :class:`~emr.human.body.HumanMotion`."""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.human.body import HumanMotion

SMPLX_BODY_JOINTS: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
SMPLX_FACE_JOINTS: tuple[str, ...] = ("jaw", "left_eye_smplhf", "right_eye_smplhf")
_FINGERS = ("index", "middle", "pinky", "ring", "thumb")
SMPLX_HAND_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(f"{side}_{f}{k}" for f in _FINGERS for k in (1, 2, 3)) for side in ("left", "right")
}
SMPLX_JOINT_NAMES: tuple[str, ...] = (
    SMPLX_BODY_JOINTS + SMPLX_FACE_JOINTS + SMPLX_HAND_JOINTS["left"] + SMPLX_HAND_JOINTS["right"]
)
NUM_JOINTS, SMPLX_UP, SMPLX_TO_WORLD = (
    55,
    np.array([0.0, 1.0, 0.0]),
    np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
)
_MODEL_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_NP_SMPLX_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_COMPACT_BETAS = 16
_COMPACT_EXPR = 10


@dataclass
class SMPLXParams:
    """SMPL-X parameters of a motion."""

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
        self.poses, self.trans, self.betas = (
            poses.reshape(poses.shape[0], NUM_JOINTS, 3),
            np.asarray(self.trans, dtype=np.float64).reshape(-1, 3),
            np.asarray(self.betas, dtype=np.float64).reshape(-1),
        )
        if len(self.trans) != len(self.poses):
            raise ValueError(f"trans has {len(self.trans)} frames, poses {len(self.poses)}")
        self.gender, self.meta = str(self.gender).lower(), (self.meta if self.meta is not None else {})


def create_body_model(
    gender: str = "neutral",
    num_betas: int = 10,
    flat_hand_mean: bool = False,
    v_template: np.ndarray | None = None,
    model_dir: str | os.PathLike[str] | None = None,
):
    """``smplx.create(..., model_type="smplx", use_pca=False)`` in float64 (cached without a template)."""
    import smplx
    import torch

    model_dir = Path(model_dir) if model_dir is not None else paths.default_body_models_dir()
    key = (str(model_dir), gender, int(num_betas), bool(flat_hand_mean))
    if v_template is None and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if not (model_dir / "smplx" / f"SMPLX_{gender.upper()}.npz").is_file():
        raise FileNotFoundError(
            f"SMPL-X {gender} model not found under {paths.show_path(model_dir)}/smplx; set {paths.BODY_MODELS_ENV}"
        )
    kwargs = {} if v_template is None else {"v_template": torch.as_tensor(np.asarray(v_template), dtype=torch.float64)}
    model = smplx.create(
        str(model_dir),
        model_type="smplx",
        gender=gender,
        use_pca=False,
        num_betas=int(num_betas),
        flat_hand_mean=bool(flat_hand_mean),
        dtype=torch.float64,
        **kwargs,
    )
    if v_template is None:
        if len(_MODEL_CACHE) >= 2:
            _MODEL_CACHE.popitem(last=False)
        _MODEL_CACHE[key] = model
    return model


def _load_smplx_np(model_dir: Path, gender: str) -> dict[str, Any]:
    """Compact pure-NumPy SMPL-X arrays (~4 MB vs ~300 MB smplx.create with unused posedirs)."""
    key = (str(model_dir), gender)
    if (hit := _NP_SMPLX_CACHE.get(key)) is not None:
        _NP_SMPLX_CACHE.move_to_end(key)
        return hit
    npz_path = model_dir / "smplx" / f"SMPLX_{gender.upper()}.npz"
    if not npz_path.is_file():
        raise FileNotFoundError(
            f"SMPL-X {gender} model not found under {paths.show_path(model_dir)}/smplx; set {paths.BODY_MODELS_ENV}"
        )
    with np.load(npz_path, allow_pickle=False) as z:
        v_tmpl = np.asarray(z["v_template"], dtype=np.float32)
        j_reg = np.asarray(z["J_regressor"], dtype=np.float32)
        sdirs = z["shapedirs"]
        b_dirs = np.asarray(sdirs[..., : min(_COMPACT_BETAS, sdirs.shape[-1])], dtype=np.float32)
        n_expr = max(0, min(_COMPACT_EXPR, sdirs.shape[-1] - 300))
        expr_j = (
            np.einsum(
                "jv,vck->jck",
                j_reg.astype(np.float64),
                np.asarray(sdirs[..., 300 : 300 + n_expr], dtype=np.float32).astype(np.float64),
            )
            if n_expr > 0
            else np.zeros((NUM_JOINTS, 3, 0), dtype=np.float64)
        )
        parents = np.asarray(z["kintree_table"][0], dtype=np.int64).copy()
        parents[0] = -1
        hm_l = np.asarray(z["hands_meanl"], dtype=np.float32).copy()
        hm_r = np.asarray(z["hands_meanr"], dtype=np.float32).copy()
    data = {
        "path": npz_path,
        "v_template": v_tmpl,
        "J_regressor": j_reg,
        "b_dirs": b_dirs,
        "expr_j": expr_j,
        "parents": parents,
        "hands_meanl": hm_l,
        "hands_meanr": hm_r,
    }
    if len(_NP_SMPLX_CACHE) >= 2:
        _NP_SMPLX_CACHE.popitem(last=False)
    _NP_SMPLX_CACHE[key] = data
    return data


def _smplx_rodrigues_np(rot_vecs: np.ndarray) -> np.ndarray:
    """Match ``smplx.lbs.batch_rodrigues`` (including its ``+ 1e-8`` norm shift) in pure NumPy."""
    rv = np.asarray(rot_vecs, dtype=np.float64).reshape(-1, 3)
    angle = np.linalg.norm(rv + 1e-8, axis=1, keepdims=True)
    rdir = rv / angle
    cos, sin = np.cos(angle)[:, :, None], np.sin(angle)[:, :, None]
    rx, ry, rz = rdir[:, 0], rdir[:, 1], rdir[:, 2]
    z = np.zeros_like(rx)
    K = np.stack([z, -rz, ry, rz, z, -rx, -ry, rx, z], axis=1).reshape(-1, 3, 3)
    return np.eye(3, dtype=np.float64)[None] + sin * K + (1.0 - cos) * (K @ K)


def _global_rotations(pose: np.ndarray, parents: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(*pose.shape[:2], 3, 3)
    out = np.empty_like(local)
    for k in range(pose.shape[1]):
        out[:, k] = local[:, k] if parents[k] < 0 else out[:, parents[k]] @ local[:, k]
    return out


def smplx_forward_kinematics(
    params: SMPLXParams, model_dir: str | os.PathLike[str] | None = None, batch: int = 2048
) -> dict[str, Any]:
    """Global joint positions / rotations and the rest pose of an SMPL-X motion (pure NumPy, zero torch/smplx)."""
    from scipy.spatial.transform import Rotation

    mdir = Path(model_dir) if model_dir is not None else paths.default_body_models_dir()
    num_betas = max(len(params.betas), 1)
    data = _load_smplx_np(mdir, params.gender)
    j_reg = data["J_regressor"].astype(np.float64)
    v_tmpl = (
        data["v_template"].astype(np.float64)
        if params.v_template is None
        else np.asarray(params.v_template, dtype=np.float64)
    )
    need_expr = params.expression is not None and bool(np.any(params.expression))
    n_expr_req = int(params.expression.shape[1]) if need_expr else 0
    if num_betas <= data["b_dirs"].shape[-1] and n_expr_req <= data["expr_j"].shape[-1]:
        b_dirs = data["b_dirs"][..., :num_betas].astype(np.float64)
        expr_j_basis = data["expr_j"][..., :n_expr_req] if need_expr else None
    else:
        with np.load(data["path"], allow_pickle=False) as z:
            sdirs = z["shapedirs"]
            b_dirs = np.asarray(sdirs[..., :num_betas], dtype=np.float32).astype(np.float64)
            if need_expr:
                ne = min(n_expr_req, max(0, sdirs.shape[-1] - 300))
                expr_j_basis = np.einsum(
                    "jv,vck->jck", j_reg, np.asarray(sdirs[..., 300 : 300 + ne], dtype=np.float32).astype(np.float64)
                )
            else:
                expr_j_basis = None
    betas = np.zeros(num_betas, dtype=np.float64)
    betas[: len(params.betas)] = params.betas
    v_shaped = v_tmpl + np.einsum("vck,k->vc", b_dirs, betas)
    rest_joints, rest_ground = j_reg @ v_shaped, float(v_shaped[:, 1].min())
    parents = data["parents"]
    pose_mean = np.zeros((NUM_JOINTS, 3), dtype=np.float64)
    if not params.flat_hand_mean:
        pose_mean[25:40] = data["hands_meanl"].astype(np.float64).reshape(15, 3)
        pose_mean[40:55] = data["hands_meanr"].astype(np.float64).reshape(15, 3)
    expr_joints = (
        np.einsum("jck,tk->tjc", expr_j_basis, np.asarray(params.expression[:, : expr_j_basis.shape[-1]], np.float64))
        if expr_j_basis is not None and expr_j_basis.shape[-1] > 0
        else None
    )
    T = len(params.poses)
    positions = np.empty((T, NUM_JOINTS, 3), dtype=np.float64)
    rotations = np.empty((T, NUM_JOINTS, 3, 3), dtype=np.float64)
    chunk = max(1, min(int(batch), 512))
    for s in range(0, T, chunk):
        e = min(s + chunk, T)
        pose = params.poses[s:e] + pose_mean[None]
        local = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(e - s, NUM_JOINTS, 3, 3)
        local_pos = _smplx_rodrigues_np(pose).reshape(e - s, NUM_JOINTS, 3, 3)
        g_pos = np.empty_like(local_pos)
        j_cur = rest_joints[None] if expr_joints is None else (rest_joints[None] + expr_joints[s:e])
        for k in range(NUM_JOINTS):
            par = int(parents[k])
            if par < 0:
                rotations[s:e, k] = local[:, k]
                g_pos[:, k] = local_pos[:, k]
                positions[s:e, k] = j_cur[:, k]
            else:
                rotations[s:e, k] = rotations[s:e, par] @ local[:, k]
                g_pos[:, k] = g_pos[:, par] @ local_pos[:, k]
                positions[s:e, k] = positions[s:e, par] + np.einsum(
                    "tij,tj->ti", g_pos[:, par], j_cur[:, k] - j_cur[:, par]
                )
        positions[s:e] += params.trans[s:e, None, :]
    return {
        "positions": positions,
        "rotations": rotations,
        "rest_positions": rest_joints.astype(np.float64),
        "rest_ground": rest_ground,
        "parents": parents.copy(),
    }


def smplx_motion(params: SMPLXParams, model_dir: str | os.PathLike[str] | None = None) -> HumanMotion:
    """:class:`HumanMotion` of all 55 SMPL-X joints."""
    fk = smplx_forward_kinematics(params, model_dir)
    meta = {
        **(params.meta or {}),
        "gender": params.gender,
        "num_betas": int(len(params.betas)),
        "flat_hand_mean": bool(params.flat_hand_mean),
        "subject_template": params.v_template is not None,
    }
    return HumanMotion(
        human_model="smplx",
        fps=float(params.fps),
        joint_names=SMPLX_JOINT_NAMES,
        parents=fk["parents"],
        positions=fk["positions"],
        rotations=fk["rotations"],
        rest_positions=fk["rest_positions"],
        rest_up=SMPLX_UP,
        rest_ground=fk["rest_ground"],
        floor_z=float(params.floor_z),
        meta=meta,
    )


def _source_meta(path: Path, root: Path | None) -> dict[str, str]:
    for name, base in (("data", root if root is not None else paths.DATA_DIR), ("repo", paths.REPO_ROOT)):
        if (rel := paths.relative_to_root(path, base)) is not None:
            return {"source": rel, "source_root": name}
    return {"source": Path(path).name, "source_root": "unknown"}


def read_smplx_npz(
    path: str | os.PathLike[str], flat_hand_mean: bool | None = None, data_root: str | os.PathLike[str] | None = None
) -> SMPLXParams:
    """SMPL-X parameters from an AMASS-like ``.npz`` (z up, floor at z = 0)."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if "poses" in d:
        poses = np.asarray(d["poses"], dtype=np.float64).reshape(len(d["poses"]), -1, 3)
    elif "root_orient" in d and "pose_body" in d:
        t = len(d["root_orient"])
        poses = np.zeros((t, NUM_JOINTS, 3))
        poses[:, 0], poses[:, 1:22] = d["root_orient"], np.asarray(d["pose_body"]).reshape(t, 21, 3)
        if "pose_hand" in d:
            poses[:, 25:55] = np.asarray(d["pose_hand"]).reshape(t, 30, 3)
    else:
        raise KeyError(f"{path.name}: neither 'poses' nor 'root_orient' + 'pose_body'")
    if poses.shape[1] == 52:
        poses = np.concatenate([poses[:, :22], np.zeros((len(poses), 3, 3)), poses[:, 22:]], axis=1)
    if poses.shape[1] != NUM_JOINTS:
        raise ValueError(f"{path.name}: {poses.shape[1]} pose joints, expected 55 (SMPL-X) or 52 (SMPL-H)")
    if (up := str(d.get("output_up", "z"))) != "z":
        raise ValueError(f"{path.name}: up axis {up!r}; only z-up files are supported")
    fps = float(d["fps"]) if "fps" in d else float(d.get("mocap_frame_rate", 30.0))
    fhm = (bool(d["flat_hand_mean"]) if "flat_hand_mean" in d else False) if flat_hand_mean is None else flat_hand_mean
    meta: dict[str, Any] = {
        "format": "amass_npz",
        "ground": "data",
        "ground_offset_z": float(d["ground_offset_z"]) if "ground_offset_z" in d else 0.0,
        **_source_meta(path, data_root),
    }
    if "source_file" in d:
        meta["converted_from"] = str(d["source_file"])
    if "converter" in d:
        try:
            meta["converter"] = json.loads(str(d["converter"])).get("tool", "unknown")
        except json.JSONDecodeError:
            meta["converter"] = "unknown"
    return SMPLXParams(
        poses=poses,
        trans=np.asarray(d["trans"], dtype=np.float64).copy(),
        betas=np.asarray(d.get("betas", np.zeros(10))),
        gender=str(d.get("gender", "neutral")),
        fps=fps,
        flat_hand_mean=fhm,
        floor_z=0.0,
        meta=meta,
    )


def load_smplx_npz(
    path: str | os.PathLike[str],
    flat_hand_mean: bool | None = None,
    model_dir: str | os.PathLike[str] | None = None,
    data_root: str | os.PathLike[str] | None = None,
) -> HumanMotion:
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
