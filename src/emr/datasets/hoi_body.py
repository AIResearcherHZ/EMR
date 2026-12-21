"""Whole-body human motion loader and quality screening for ``hoi_dataset`` v2 (OMOMO, ParaHome, GRAB, ARCTIC).

Only the canonical ``+Z``-up (``T_world_from_src = I``) whole-body datasets that passed kinematic
and repairability screening are enabled:

* ``omomo`` (``omomo_smplx24``: verified against 16-beta SMPL-X FK to 0.28 mm mean / 0.72 mm max local offset)
* ``parahome`` (``smplx``, 20 betas, ``flat_hand_mean=True``)
* ``grab`` (``smplx``, 10 betas, ``flat_hand_mean=True``; default clip listing restricts to ``T0_GT``)
* ``arctic`` (``smplx``, 10 betas, ``flat_hand_mean=True``; screened with ``CALIBRATED_QUALITY_FILTER``)

The loader reads standardized ``original/motions/<dataset>/<clip>.npz`` files with ``allow_pickle=False``,
validates frame convention and finiteness, optionally applies hemisphere-continuous quaternion median +
Savitzky-Golay smoothing (off by default), optionally grounds ``sole_p01`` to ``z = 0``, and exports clean
AMASS-style SMPL-X ``.npz`` files with relative paths only.
"""

from __future__ import annotations

import json
import os
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.human.body import HumanMotion
from emr.human.smplx import NUM_JOINTS, SMPLXParams, smplx_forward_kinematics, smplx_motion

SUPPORTED_DATASETS: tuple[str, ...] = ("omomo", "parahome", "grab", "arctic")
HOI_BODY_DATASETS: tuple[str, ...] = SUPPORTED_DATASETS
SUPPORTED_BODY_MODELS: tuple[str, ...] = ("smplx", "omomo_smplx24")
T0_TIERS: tuple[str, ...] = ("T0A_native_gt", "T0B_curated_gt")
_REQUIRED_KEYS = frozenset({"body_model", "body_pose", "body_global_orient", "body_transl", "body_betas"})
_BODY_JOINTS = 22
_FOOT_JOINTS = (7, 8, 10, 11)
_COMPACT_BETAS = 16


@dataclass(frozen=True)
class BodyQualityFilter:
    """Strict whole-body kinematic and grounding quality thresholds (at 30 fps)."""

    min_frames: int = 60
    max_root_vel: float = 2.5
    max_root_acc: float = 25.0
    max_disp_5fr: float = 0.60
    max_ang_vel: float = 12.0
    max_p995_ang_vel: float = 6.0
    min_path_len: float = 0.5
    pelvis_z_range: tuple[float, float] = (0.4, 1.3)
    max_abs_floor_shift: float = 0.15
    max_floor_outlier_gap: float = 0.05


DEFAULT_QUALITY_FILTER = BodyQualityFilter()
CALIBRATED_QUALITY_FILTER = BodyQualityFilter(
    min_frames=60,
    max_root_vel=3.0,
    max_root_acc=25.0,
    max_disp_5fr=0.60,
    max_ang_vel=20.0,
    max_p995_ang_vel=10.0,
    min_path_len=0.5,
    pelvis_z_range=(0.4, 1.3),
    max_abs_floor_shift=0.15,
    max_floor_outlier_gap=0.05,
)


def resolve_hoi_dataset_root(root: str | os.PathLike[str] | None = None) -> Path:
    """``hoi_dataset`` root: explicit ``root``, else ``$EMR_HOI_DATASET_DIR`` or ``<data>/datasets/hoi/hoi_dataset``."""
    return Path(root) if root is not None else paths.default_hoi_dataset_dir()


def _scalar_str(arr: np.ndarray) -> str:
    return str(arr.item() if arr.ndim == 0 else arr.reshape(-1)[0])


def _scalar_float(arr: np.ndarray, default: float = 30.0) -> float:
    return float(arr.item() if arr.ndim == 0 else arr.reshape(-1)[0]) if arr is not None else default


def _scalar_bool(arr: np.ndarray | None, default: bool = False) -> bool:
    if arr is None:
        return default
    return bool(arr.item() if arr.ndim == 0 else arr.reshape(-1)[0])


def is_hoi_dataset_npz(path: str | os.PathLike[str]) -> bool:
    """Whether an ``.npz`` matches the standardized ``hoi_dataset`` v2 whole-body schema."""
    try:
        with np.load(path, allow_pickle=False) as f:
            return _REQUIRED_KEYS.issubset(f.files)
    except (OSError, EOFError, zipfile.BadZipFile, ValueError):
        return False


def _source_meta(path: Path, data_root: str | os.PathLike[str] | None) -> dict[str, str]:
    bases: list[tuple[str, Path]] = [
        ("data", Path(data_root) if data_root is not None else paths.DATA_DIR),
        ("repo", paths.REPO_ROOT),
    ]
    for name, base in bases:
        if (rel := paths.relative_to_root(path, base)) is not None:
            return {"source": rel, "source_root": name}
    return {"source": path.name, "source_root": "unknown"}


def read_tier_clip_ids(
    dataset: str,
    root: str | os.PathLike[str] | None = None,
    tiers: tuple[str, ...] = T0_TIERS,
) -> set[str]:
    """Clip ids and clip keys for ``dataset`` listed in ``metadata/tiers/<tier>.jsonl``."""
    base = resolve_hoi_dataset_root(root) / "metadata" / "tiers"
    ids: set[str] = set()
    for tier in tiers:
        p = base / f"{tier}.jsonl"
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("dataset") != dataset:
                    continue
                if row.get("clip_id"):
                    ids.add(str(row["clip_id"]))
                if row.get("clip_key"):
                    ids.add(str(row["clip_key"]))
    return ids


def list_hoi_body_clips(
    dataset: str,
    root: str | os.PathLike[str] | None = None,
    *,
    require_t0: bool | None = None,
    split: str = "original",
) -> list[Path]:
    """Sorted motion ``.npz`` files of a supported ``hoi_dataset`` whole-body dataset.

    ``require_t0`` defaults to ``True`` for ``grab`` (Vicon GT subset) and ``False`` for ``omomo`` / ``parahome``.
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"unsupported hoi_dataset whole-body dataset {dataset!r}; supported: {', '.join(SUPPORTED_DATASETS)}"
        )
    if require_t0 is None:
        require_t0 = dataset == "grab"
    motion_dir = resolve_hoi_dataset_root(root) / split / "motions" / dataset
    if not motion_dir.is_dir():
        raise FileNotFoundError(
            f"{dataset} motions not found at {paths.show_path(motion_dir)}; set {paths.HOI_DATASET_ENV}"
        )
    files = sorted(motion_dir.glob("*.npz"))
    if not require_t0:
        return files
    allowed = read_tier_clip_ids(dataset, root=root)
    kept: list[Path] = []
    for p in files:
        if p.stem in allowed:
            kept.append(p)
            continue
        with np.load(p, allow_pickle=False) as z:
            cid = _scalar_str(z["clip_id"]) if "clip_id" in z.files else ""
        if cid in allowed:
            kept.append(p)
    return kept


def geodesic_angular_speed(rotvecs: np.ndarray, fps: float) -> np.ndarray:
    """Geodesic angular speed ``[T - 1, J]`` (rad/s) from axis-angle rotations ``[T, J, 3]``."""
    from scipy.spatial.transform import Rotation

    rv = np.asarray(rotvecs, dtype=np.float64)
    T, J, _ = rv.shape
    if T < 2:
        return np.zeros((0, J), dtype=np.float64)
    R = Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(T, J, 3, 3)
    tr = np.einsum("tjab,tjab->tj", R[:-1], R[1:])
    return np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)) * float(fps)


def audit_body_params(
    params: SMPLXParams,
    filter_cfg: BodyQualityFilter = DEFAULT_QUALITY_FILTER,
) -> dict[str, Any]:
    """Screen a whole-body :class:`SMPLXParams` sequence against strict kinematic thresholds."""
    poses = np.asarray(params.poses, dtype=np.float64)
    trans = np.asarray(params.trans, dtype=np.float64)
    betas = np.asarray(params.betas, dtype=np.float64)
    n = int(len(poses))
    fps = float(params.fps)
    reasons: list[str] = []

    if not (np.all(np.isfinite(poses)) and np.all(np.isfinite(trans)) and np.all(np.isfinite(betas))):
        return {"passed": False, "reasons": ["nonfinite"], "frames": n}
    if n < filter_cfg.min_frames:
        return {"passed": False, "reasons": ["too_short"], "frames": n}

    dv = np.linalg.norm(np.diff(trans, axis=0), axis=1) * fps
    da = np.linalg.norm(np.diff(trans, n=2, axis=0), axis=1) * (fps**2) if n >= 3 else np.zeros(1)
    disp5 = np.linalg.norm(trans[5:] - trans[:-5], axis=1) if n >= 6 else np.zeros(1)
    path_len = float(np.sum(np.linalg.norm(np.diff(trans, axis=0), axis=1)))
    av = geodesic_angular_speed(poses[:, :_BODY_JOINTS, :], fps)
    max_av = float(av.max()) if av.size else 0.0
    p995_av = float(np.percentile(av, 99.5)) if av.size else 0.0
    max_av_joint = int(np.unravel_index(np.argmax(av), av.shape)[1]) if av.size else 0
    pelvis_z_med = float(np.median(trans[:, 2]))

    max_rv = float(dv.max())
    max_ra = float(da.max())
    max_disp5 = float(disp5.max())

    if max_rv >= filter_cfg.max_root_vel:
        reasons.append("root_vel")
    if max_ra >= filter_cfg.max_root_acc:
        reasons.append("root_acc")
    if max_disp5 >= filter_cfg.max_disp_5fr:
        reasons.append("teleport_5fr")
    if max_av >= filter_cfg.max_ang_vel:
        reasons.append("ang_vel")
    if p995_av >= filter_cfg.max_p995_ang_vel:
        reasons.append("p995_ang_vel")
    if path_len < filter_cfg.min_path_len:
        reasons.append("low_path_len")
    lo, hi = filter_cfg.pelvis_z_range
    if not (lo <= pelvis_z_med <= hi):
        reasons.append("pelvis_z_range")

    return {
        "passed": not reasons,
        "reasons": reasons,
        "frames": n,
        "fps": fps,
        "path_len": round(path_len, 4),
        "max_rv": round(max_rv, 4),
        "max_ra": round(max_ra, 4),
        "max_disp5": round(max_disp5, 4),
        "max_av": round(max_av, 4),
        "p995_av": round(p995_av, 4),
        "max_av_joint": max_av_joint,
        "pelvis_z_med": round(pelvis_z_med, 4),
    }


def simple_filter_body_params(
    params: SMPLXParams,
    *,
    window: int = 7,
    polyorder: int = 2,
) -> tuple[SMPLXParams, dict[str, float]]:
    """Hemisphere-continuous 3-frame quaternion median + Savitzky-Golay filter on root and 22 body joints.

    Opt-in helper for repairability checks or light jitter removal; hand joints (25:55) are left untouched.
    """
    from scipy.signal import savgol_filter
    from scipy.spatial.transform import Rotation

    if window % 2 != 1 or window < 3:
        raise ValueError(f"window must be odd and >= 3, got {window}")
    poses = np.asarray(params.poses, dtype=np.float64).copy()
    trans = np.asarray(params.trans, dtype=np.float64)
    T = len(poses)

    pm = trans.copy()
    if T >= 3:
        pm[1:-1] = np.median(np.stack([trans[:-2], trans[1:-1], trans[2:]], axis=0), axis=0)
    win = min(window, T if T % 2 == 1 else T - 1)
    tf = savgol_filter(pm, window_length=win, polyorder=polyorder, axis=0) if win >= polyorder + 2 else pm
    pos_err_mm = np.linalg.norm(tf - trans, axis=-1) * 1e3

    rv = poses[:, :_BODY_JOINTS, :]
    R = Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(T, _BODY_JOINTS, 3, 3)
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(T, _BODY_JOINTS, 4)
    for t in range(1, T):
        dot = np.sum(q[t - 1] * q[t], axis=-1, keepdims=True)
        q[t] = np.where(dot < 0.0, -q[t], q[t])
    qm = q.copy()
    if T >= 3:
        qm[1:-1] = np.median(np.stack([q[:-2], q[1:-1], q[2:]], axis=0), axis=0)
    qf = savgol_filter(qm, window_length=win, polyorder=polyorder, axis=0) if win >= polyorder + 2 else qm
    qf /= np.maximum(np.linalg.norm(qf, axis=-1, keepdims=True), 1e-12)
    Rf = Rotation.from_quat(qf.reshape(-1, 4)).as_matrix().reshape(T, _BODY_JOINTS, 3, 3)
    poses[:, :_BODY_JOINTS, :] = Rotation.from_matrix(Rf.reshape(-1, 3, 3)).as_rotvec().reshape(T, _BODY_JOINTS, 3)

    tr = np.einsum("tjab,tjab->tj", R, Rf)
    ang_deg = np.degrees(np.arccos(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    stats = {
        "pos_mean_mm": round(float(pos_err_mm.mean()), 3),
        "pos_p99_mm": round(float(np.percentile(pos_err_mm, 99)), 3),
        "ang_mean_deg": round(float(ang_deg.mean()), 3),
        "ang_p99_deg": round(float(np.percentile(ang_deg, 99)), 3),
    }
    meta = {**(params.meta or {}), "simple_filter": {"window": window, "polyorder": polyorder, **stats}}
    return replace(params, poses=poses, trans=tf, meta=meta), stats


def ground_smplx_params(
    params: SMPLXParams,
    *,
    model_dir: str | os.PathLike[str] | None = None,
    filter_cfg: BodyQualityFilter = DEFAULT_QUALITY_FILTER,
    strict: bool = True,
) -> tuple[SMPLXParams, dict[str, float]]:
    """Shift ``trans[:, 2]`` so the 1st-percentile estimated sole height sits at ``z = 0.0``."""
    fk = smplx_forward_kinematics(params, model_dir=model_dir)
    foot_z = fk["positions"][:, _FOOT_JOINTS, 2]
    rest_foot_h = float(fk["rest_positions"][list(_FOOT_JOINTS), 1].min() - fk["rest_ground"])
    sole_z_min = float(foot_z.min()) - rest_foot_h
    sole_z_p01 = float(np.percentile(foot_z, 1.0)) - rest_foot_h
    if strict and (
        abs(sole_z_p01) > filter_cfg.max_abs_floor_shift
        or (sole_z_p01 - sole_z_min) > filter_cfg.max_floor_outlier_gap
    ):
        raise ValueError(
            f"floor check failed: sole_z_p01={sole_z_p01:.3f} m, sole_z_min={sole_z_min:.3f} m"
        )
    trans_g = params.trans.copy()
    trans_g[:, 2] -= sole_z_p01
    info = {
        "ground_offset_z": round(-sole_z_p01, 5),
        "sole_z_min_raw": round(sole_z_min, 5),
        "sole_z_p01_raw": round(sole_z_p01, 5),
    }
    meta = {**(params.meta or {}), "ground_rule": "sole_p01_to_z0", **info}
    return replace(params, trans=trans_g, floor_z=0.0, meta=meta), info


def read_hoi_body(
    path: str | os.PathLike[str],
    *,
    data_root: str | os.PathLike[str] | None = None,
    include_hands: bool = True,
    max_betas: int = _COMPACT_BETAS,
    simple_filter: bool = False,
    ground: bool = False,
    model_dir: str | os.PathLike[str] | None = None,
    strict_floor: bool = False,
) -> SMPLXParams:
    """Read a canonical ``hoi_dataset`` v2 whole-body ``.npz`` into :class:`SMPLXParams`."""
    p = Path(path)
    with np.load(p, allow_pickle=False) as z:
        missing = _REQUIRED_KEYS.difference(z.files)
        if missing:
            raise KeyError(f"{p.name}: missing required hoi_dataset keys {sorted(missing)}")
        bm = _scalar_str(z["body_model"])
        if bm not in SUPPORTED_BODY_MODELS:
            raise ValueError(
                f"{p.name}: body_model {bm!r} is not supported; expected one of {SUPPORTED_BODY_MODELS}"
            )
        if "T_world_from_src" in z.files:
            Tmat = np.asarray(z["T_world_from_src"], dtype=np.float64)
            if not np.allclose(Tmat, np.eye(4), atol=1e-5):
                raise ValueError(
                    f"{p.name}: non-identity T_world_from_src is not supported (only canonical +Z-up datasets)"
                )
        bp = np.asarray(z["body_pose"], dtype=np.float64)
        bgo = np.asarray(z["body_global_orient"], dtype=np.float64)
        bt = np.asarray(z["body_transl"], dtype=np.float64)
        bb = np.asarray(z["body_betas"], dtype=np.float64).reshape(-1)
        if bp.ndim != 2 or bp.shape[1] < 63:
            raise ValueError(f"{p.name}: unexpected body_pose shape {bp.shape}")
        n = len(bp)
        if bgo.shape != (n, 3) or bt.shape != (n, 3):
            raise ValueError(f"{p.name}: shape mismatch body_pose={bp.shape}, orient={bgo.shape}, transl={bt.shape}")
        if not (
            np.all(np.isfinite(bp[:, :63]))
            and np.all(np.isfinite(bgo))
            and np.all(np.isfinite(bt))
            and np.all(np.isfinite(bb))
        ):
            raise ValueError(f"{p.name}: non-finite values in body motion arrays")

        poses = np.zeros((n, NUM_JOINTS, 3), dtype=np.float64)
        poses[:, 0] = bgo
        poses[:, 1:22] = bp[:, :63].reshape(n, 21, 3)
        if include_hands:
            for side, sl in (("lhand", slice(25, 40)), ("rhand", slice(40, 55))):
                pkey, flag_key = f"{side}_pose", f"{side}_present"
                if pkey in z.files and _scalar_bool(z[flag_key] if flag_key in z.files else None, default=False):
                    hp = np.asarray(z[pkey], dtype=np.float64)
                    if hp.shape == (n, 45) and np.all(np.isfinite(hp)):
                        poses[:, sl] = hp.reshape(n, 15, 3)

        fps = _scalar_float(z["fps"], 30.0) if "fps" in z.files else 30.0
        gender = _scalar_str(z["body_gender"]).lower() if "body_gender" in z.files else "neutral"
        dataset = _scalar_str(z["dataset"]) if "dataset" in z.files else p.parent.name
        clip_id = _scalar_str(z["clip_id"]) if "clip_id" in z.files else p.stem

    betas = bb[:max_betas] if max_betas > 0 and len(bb) > max_betas else bb
    meta: dict[str, Any] = {
        "format": "hoi_dataset_npz",
        "ground": "data",
        "dataset": dataset,
        "clip_id": clip_id,
        "body_model_source": bm,
        **_source_meta(p, data_root),
    }
    params = SMPLXParams(
        poses=poses,
        trans=bt,
        betas=betas,
        gender=gender,
        fps=fps,
        flat_hand_mean=True,
        floor_z=0.0,
        meta=meta,
    )
    if simple_filter:
        params, _ = simple_filter_body_params(params)
    if ground:
        params, _ = ground_smplx_params(params, model_dir=model_dir, strict=strict_floor)
    return params


def load_hoi_body(
    path: str | os.PathLike[str],
    *,
    model_dir: str | os.PathLike[str] | None = None,
    data_root: str | os.PathLike[str] | None = None,
    include_hands: bool = True,
    simple_filter: bool = False,
    ground: bool = True,
    strict_floor: bool = False,
) -> HumanMotion:
    """Load a canonical ``hoi_dataset`` v2 whole-body ``.npz`` as :class:`~emr.human.body.HumanMotion`."""
    params = read_hoi_body(
        path,
        data_root=data_root,
        include_hands=include_hands,
        simple_filter=simple_filter,
        ground=ground,
        model_dir=model_dir,
        strict_floor=strict_floor,
    )
    return smplx_motion(params, model_dir=model_dir)


def save_smplx_npz(
    params: SMPLXParams,
    out_path: str | os.PathLike[str],
    *,
    converter_meta: dict[str, Any] | None = None,
) -> Path:
    """Write ``params`` as an ``allow_pickle=False`` AMASS-style SMPL-X ``.npz`` readable by ``read_smplx_npz``."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = params.meta or {}
    source_file = str(meta.get("source") or meta.get("clip_id") or out.stem)
    conv = {
        "tool": "emr.datasets.hoi_body",
        "source_dataset": str(meta.get("dataset", "unknown")),
        "source_body_model": str(meta.get("body_model_source", "smplx")),
        **(converter_meta or {}),
    }
    from emr.io import atomic_savez

    paths.check_relative(source_file, "source_file")
    paths.check_relative(conv, "converter")
    return atomic_savez(
        out,
        poses=np.asarray(params.poses, dtype=np.float32),
        trans=np.asarray(params.trans, dtype=np.float32),
        betas=np.asarray(params.betas, dtype=np.float32),
        gender=np.array(str(params.gender).lower()),
        fps=np.float64(params.fps),
        mocap_frame_rate=np.int64(round(params.fps)),
        output_up=np.array("z"),
        flat_hand_mean=np.bool_(params.flat_hand_mean),
        ground_offset_z=np.float64(meta.get("ground_offset_z", 0.0)),
        source_file=np.array(source_file),
        converter=np.array(json.dumps(conv, sort_keys=True)),
    )


def saved_clip_record(out_path: str | os.PathLike[str], name: str, **extra: Any) -> dict[str, Any] | None:
    """Manifest record of an intact :func:`save_smplx_npz` output (a resumed clip), or None when it must be
    converted again."""
    from emr.io import is_valid_npz

    if not is_valid_npz(out_path, required_keys=("poses", "fps", "gender")):
        return None
    try:
        with np.load(out_path, allow_pickle=False) as z:
            return {
                "status": "ok",
                "name": name,
                **extra,
                "frames": int(z["poses"].shape[0]),
                "fps": float(z["fps"]),
                "gender": str(z["gender"]),
                "resumed": True,
            }
    except (OSError, EOFError, zipfile.BadZipFile, KeyError, ValueError):
        return None


__all__ = [
    "BodyQualityFilter",
    "CALIBRATED_QUALITY_FILTER",
    "DEFAULT_QUALITY_FILTER",
    "HOI_BODY_DATASETS",
    "SUPPORTED_BODY_MODELS",
    "SUPPORTED_DATASETS",
    "T0_TIERS",
    "audit_body_params",
    "geodesic_angular_speed",
    "ground_smplx_params",
    "is_hoi_dataset_npz",
    "list_hoi_body_clips",
    "load_hoi_body",
    "read_hoi_body",
    "read_tier_clip_ids",
    "resolve_hoi_dataset_root",
    "save_smplx_npz",
    "saved_clip_record",
    "simple_filter_body_params",
]
