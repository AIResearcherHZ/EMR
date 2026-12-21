"""Loader for HumanML3D ``motion272``-derived SMPL-X ``.npz`` files (Y-up, pelvis-joint ``trans``).

Files produced by ``motion272_to_smpl.py`` differ from AMASS-style SMPL-X files read by
:func:`emr.human.smplx.read_smplx_npz` in two critical ways:

* ``output_up == "y"`` (``+Y`` up, ``+Z`` forward, ``+X`` left) instead of ``+Z`` up;
* ``trans`` stores the recovered **pelvis joint** trajectory (floor near ``y = 0``), NOT SMPL-X ``transl``
  (``transl = pelvis - J0``, where ``J0`` is the rest-pose pelvis joint offset of the neutral SMPL-X model).

This module rotates root orientation and translation into EMR's Z-up world frame via
:data:`emr.human.smplx.SMPLX_TO_WORLD` (``+Y -> +Z``, ``+Z -> +X``, ``+X -> +Y``), subtracts ``J0``
to obtain exact SMPL-X ``transl``, sets ``flat_hand_mean=True`` (hands/jaw/eyes are zero), strips
foreign absolute ``source_file`` paths, and optionally applies simple filtering or ``sole_p01 -> z = 0``
re-grounding via :mod:`emr.datasets.hoi_body`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.datasets.hoi_body import _scalar_float, _scalar_str, _source_meta
from emr.human.body import HumanMotion
from emr.human.smplx import NUM_JOINTS, SMPLX_TO_WORLD, SMPLXParams, smplx_forward_kinematics, smplx_motion

_REQUIRED_KEYS = frozenset({"poses", "trans", "output_up"})
_J0_CACHE: dict[tuple[str, str, int], np.ndarray] = {}


def resolve_humanml3d_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the HumanML3D SMPL-X directory (argument, ``$EMR_HUMANML3D_DIR``, or default)."""
    if root is not None:
        return Path(root)
    return paths.default_humanml3d_dir()


def is_humanml3d_smplx_npz(path: str | os.PathLike[str]) -> bool:
    """Return ``True`` if ``path`` looks like a HumanML3D Y-up pelvis-``trans`` SMPL-X ``.npz``."""
    p = Path(path)
    if p.suffix.lower() != ".npz" or not p.is_file():
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            if not _REQUIRED_KEYS.issubset(z.files):
                return False
            if _scalar_str(z["output_up"]).lower() != "y":
                return False
            note = _scalar_str(z["note"]).lower() if "note" in z.files else ""
            if "pelvis joint" in note or "272-dim" in note:
                return True
            src = _scalar_str(z["source_file"]).lower() if "source_file" in z.files else ""
            return "humanml3d" in src or "motion272" in src
    except (OSError, ValueError):
        return False


def list_humanml3d_clips(
    root: str | os.PathLike[str] | None = None,
    *,
    include_mirrors: bool = True,
) -> list[Path]:
    """List sorted HumanML3D SMPL-X ``.npz`` files (optionally dropping ``M*.npz`` mirrors)."""
    base = resolve_humanml3d_root(root)
    if not base.is_dir():
        raise FileNotFoundError(
            f"HumanML3D SMPL-X directory not found: {base}. Pass root or set ${paths.HUMANML3D_ENV}."
        )
    files = sorted(base.glob("*.npz"))
    if not include_mirrors:
        files = [p for p in files if not p.stem.startswith("M")]
    return files


def rest_pelvis_offset(
    gender: str = "neutral",
    num_betas: int = 10,
    model_dir: str | os.PathLike[str] | None = None,
) -> np.ndarray:
    """Return rest-pose pelvis joint offset ``J0`` (shape ``(3,)``) for ``smplx_forward_kinematics``."""
    mdir = str(Path(model_dir) if model_dir is not None else paths.default_body_models_dir())
    key = (mdir, gender.lower(), int(num_betas))
    if key not in _J0_CACHE:
        _J0_CACHE[key] = _rest_pelvis(np.zeros(int(num_betas), dtype=np.float64), gender, model_dir)
    return _J0_CACHE[key]


def _rest_pelvis(betas: np.ndarray, gender: str, model_dir: str | os.PathLike[str] | None) -> np.ndarray:
    fk0 = smplx_forward_kinematics(
        SMPLXParams(
            poses=np.zeros((1, NUM_JOINTS, 3), dtype=np.float64),
            trans=np.zeros((1, 3), dtype=np.float64),
            betas=betas,
            gender=gender,
            fps=30.0,
            flat_hand_mean=True,
        ),
        model_dir=model_dir,
    )
    return np.asarray(fk0["positions"][0, 0], dtype=np.float64).copy()


def read_humanml3d_smplx(
    path: str | os.PathLike[str],
    *,
    data_root: str | os.PathLike[str] | None = None,
    model_dir: str | os.PathLike[str] | None = None,
    simple_filter: bool = False,
    ground: bool = False,
    strict_floor: bool = False,
) -> SMPLXParams:
    """Read a HumanML3D Y-up pelvis-``trans`` SMPL-X ``.npz`` into Z-up :class:`SMPLXParams`."""
    from scipy.spatial.transform import Rotation

    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        missing = _REQUIRED_KEYS.difference(z.files)
        if missing:
            raise KeyError(f"{p.name}: missing required keys {sorted(missing)}")
        up = _scalar_str(z["output_up"]).lower()
        if up != "y":
            raise ValueError(f"{p.name}: expected output_up='y' for HumanML3D SMPL-X, got {up!r}")
        poses_y = np.asarray(z["poses"], dtype=np.float64)
        pelvis_y = np.asarray(z["trans"], dtype=np.float64)
        betas = (
            np.asarray(z["betas"], dtype=np.float64).reshape(-1)
            if "betas" in z.files
            else np.zeros(10, dtype=np.float64)
        )
        fps = (
            _scalar_float(z["fps"], 30.0)
            if "fps" in z.files
            else _scalar_float(z["mocap_frame_rate"], 30.0)
            if "mocap_frame_rate" in z.files
            else 30.0
        )
        gender = _scalar_str(z["gender"]).lower() if "gender" in z.files else "neutral"

    if poses_y.ndim != 3 or poses_y.shape[1:] != (NUM_JOINTS, 3):
        raise ValueError(f"{p.name}: expected poses shape (T, {NUM_JOINTS}, 3), got {poses_y.shape}")
    if pelvis_y.shape != (len(poses_y), 3):
        raise ValueError(f"{p.name}: trans shape {pelvis_y.shape} does not match poses length {len(poses_y)}")
    if not (np.all(np.isfinite(poses_y)) and np.all(np.isfinite(pelvis_y)) and np.all(np.isfinite(betas))):
        raise ValueError(f"{p.name}: non-finite values in HumanML3D SMPL-X arrays")

    poses_z = poses_y.copy()
    r_world = Rotation.from_matrix(SMPLX_TO_WORLD) * Rotation.from_rotvec(poses_y[:, 0, :])
    poses_z[:, 0, :] = r_world.as_rotvec()
    pelvis_z = pelvis_y @ SMPLX_TO_WORLD.T
    j0 = (
        rest_pelvis_offset(gender=gender, num_betas=len(betas), model_dir=model_dir)
        if np.all(betas == 0)
        else _rest_pelvis(betas, gender, model_dir)
    )
    transl_z = pelvis_z - j0

    meta: dict[str, Any] = {
        "format": "humanml3d_smplx_npz",
        "ground": "data",
        "dataset": "humanml3d",
        "clip_id": f"humanml3d__{p.stem}",
        "is_mirror": p.stem.startswith("M"),
        "body_model_source": "motion272_smplx_yup_pelvis",
        **_source_meta(p, data_root),
    }
    params = SMPLXParams(
        poses=poses_z,
        trans=transl_z,
        betas=betas,
        gender=gender,
        fps=fps,
        flat_hand_mean=True,
        floor_z=0.0,
        meta=meta,
    )
    if simple_filter:
        from emr.datasets.hoi_body import simple_filter_body_params

        params, _ = simple_filter_body_params(params)
    if ground:
        from emr.datasets.hoi_body import ground_smplx_params

        params, _ = ground_smplx_params(params, model_dir=model_dir, strict=strict_floor)
    return params


def load_humanml3d_smplx(
    path: str | os.PathLike[str],
    *,
    model_dir: str | os.PathLike[str] | None = None,
    data_root: str | os.PathLike[str] | None = None,
    simple_filter: bool = False,
    ground: bool = True,
    strict_floor: bool = False,
) -> HumanMotion:
    """Load a HumanML3D SMPL-X ``.npz`` as a Z-up grounded :class:`~emr.human.body.HumanMotion`."""
    params = read_humanml3d_smplx(
        path,
        data_root=data_root,
        model_dir=model_dir,
        simple_filter=simple_filter,
        ground=ground,
        strict_floor=strict_floor,
    )
    return smplx_motion(params, model_dir=model_dir)


__all__ = [
    "is_humanml3d_smplx_npz",
    "list_humanml3d_clips",
    "load_humanml3d_smplx",
    "read_humanml3d_smplx",
    "resolve_humanml3d_root",
    "rest_pelvis_offset",
]
