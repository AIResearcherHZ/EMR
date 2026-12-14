"""Optional MANO adapter (``smplx.MANO``) producing :class:`HumanHandSequence` objects."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from emr.geometry import so3
from emr.human.hand import (
    HumanHandSequence,
    compute_vertex_normals,
    fallback_palmar_directions,
    find_tip_apex_vertices,
    label_palm_points,
    palm_frames_from_keypoints,
    palmar_directions_from_mesh,
    palmar_face_mask,
)
from emr.human.regions import (
    FINGER_KEYPOINTS,
    FINGERS,
    INDEX_MCP,
    NUM_KEYPOINTS,
    REGION_INDEX,
    SEGMENTS,
)
from emr.prep import BoundedLRU

MANO_DIR_ENV, MANO_NUM_JOINTS, THUMB_PAD_TOWARD_INDEX = "EMR_MANO_DIR", 16, 0.5
MANO_FINGER_ORDER: tuple[str, ...] = ("index", "middle", "pinky", "ring", "thumb")
MANO_FINGER_BASE: dict[str, int] = {f: 1 + 3 * i for i, f in enumerate(MANO_FINGER_ORDER)}
MANO_PART_REGION: np.ndarray = np.array(
    [-1] + [REGION_INDEX[f"{f}_{s}"] for f in MANO_FINGER_ORDER for s in SEGMENTS], dtype=np.int64
)
MANO_TIP_VERTEX_IDS: tuple[int, ...] = (744, 320, 443, 554, 671)
KEYPOINT_FROM_MANO: np.ndarray = np.zeros(NUM_KEYPOINTS, dtype=np.int64)
for _k, _f in enumerate(FINGERS):
    _ids = FINGER_KEYPOINTS[_f]
    KEYPOINT_FROM_MANO[list(_ids[:3])] = MANO_FINGER_BASE[_f] + np.arange(3)
    KEYPOINT_FROM_MANO[_ids[3]] = MANO_NUM_JOINTS + _k
_MANO_CACHE: BoundedLRU[tuple[str, bool, str], Any] = BoundedLRU(4)
_MANO_RAW_CACHE: BoundedLRU[str, dict[str, Any]] = BoundedLRU(4)


def _rodrigues_np(rot_vecs: np.ndarray, dtype: Any) -> np.ndarray:
    return so3.rodrigues(rot_vecs).astype(dtype, copy=False)


def _load_raw_mano(path: Path) -> dict[str, Any]:
    key = str(path.resolve())
    if key in _MANO_RAW_CACHE:
        return _MANO_RAW_CACHE.touch(key)
    ext = path.suffix.lstrip(".").lower()
    if ext == "pkl":
        with open(path, "rb") as f:
            raw = pickle.load(f, encoding="latin1")
    elif ext == "npz":
        with np.load(path, allow_pickle=True) as z:
            raw = {k: z[k] for k in z.files}
    else:
        raise ValueError(f"Unknown MANO extension: {ext}")
    j_reg = raw["J_regressor"]
    if hasattr(j_reg, "toarray"):
        j_reg = j_reg.toarray()
    parents = np.asarray(raw["kintree_table"][0], dtype=np.int64).copy()
    parents[0] = -1
    shapedirs = np.asarray(raw["shapedirs"], dtype=np.float64)[..., :10]
    posedirs = np.asarray(raw["posedirs"], dtype=np.float64)
    if posedirs.ndim == 3:
        posedirs = posedirs.reshape(-1, posedirs.shape[-1]).T
    out = {
        "v_template": np.asarray(raw["v_template"], dtype=np.float64),
        "shapedirs": shapedirs,
        "posedirs": posedirs,
        "J_regressor": np.asarray(j_reg, dtype=np.float64),
        "lbs_weights": np.asarray(raw["weights"], dtype=np.float64),
        "parents": parents,
        "faces": np.asarray(raw["f"], dtype=np.int64),
        "hands_mean": np.asarray(raw["hands_mean"], dtype=np.float64).reshape(-1),
    }
    return _MANO_RAW_CACHE.put(key, out)


class _NumpyManoModel:
    """Pure-NumPy MANO linear blend skinning (matches ``smplx.MANO`` without importing torch/smplx)."""

    _is_numpy_mano = True

    def __init__(
        self,
        path: Path,
        *,
        flat_hand_mean: bool = False,
        v_template: np.ndarray | None = None,
        dtype: Any = np.float32,
    ) -> None:
        raw = _load_raw_mano(path)
        self.dtype = np.dtype(dtype)
        self.v_template = (
            raw["v_template"].astype(self.dtype, copy=True)
            if v_template is None
            else np.asarray(v_template, dtype=self.dtype).copy()
        )
        self.shapedirs = raw["shapedirs"].astype(self.dtype, copy=False)
        self.posedirs = raw["posedirs"].astype(self.dtype, copy=False)
        self.J_regressor = raw["J_regressor"].astype(self.dtype, copy=False)
        self.lbs_weights = raw["lbs_weights"].astype(self.dtype, copy=False)
        self.parents = raw["parents"]
        self.faces = raw["faces"]
        self.num_betas = int(self.shapedirs.shape[-1])
        self.hand_mean = (
            np.zeros_like(raw["hands_mean"], dtype=self.dtype)
            if flat_hand_mean
            else raw["hands_mean"].astype(self.dtype, copy=False)
        )
        self.pose_mean = np.concatenate([np.zeros(3, dtype=self.dtype), self.hand_mean])

    def __call__(
        self,
        *,
        betas: np.ndarray,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        transl: np.ndarray,
    ) -> SimpleNamespace:
        dt = self.dtype
        b = np.asarray(betas, dtype=dt)
        go = np.asarray(global_orient, dtype=dt)
        hp = np.asarray(hand_pose, dtype=dt)
        tr = np.asarray(transl, dtype=dt)
        full_pose = np.concatenate([go, hp], axis=1) + self.pose_mean[None, :]
        B = full_pose.shape[0]
        v_shaped = self.v_template[None, :, :] + np.einsum("bl,mkl->bmk", b, self.shapedirs)
        J = np.einsum("bik,ji->bjk", v_shaped, self.J_regressor)
        rot_mats = _rodrigues_np(full_pose.reshape(B, MANO_NUM_JOINTS, 3), dt)
        ident = np.eye(3, dtype=dt)
        pose_feat = (rot_mats[:, 1:] - ident[None, None]).reshape(B, -1)
        v_posed = v_shaped + (pose_feat @ self.posedirs).reshape(B, -1, 3)

        rel_j = J.copy()
        rel_j[:, 1:] = J[:, 1:] - J[:, self.parents[1:]]
        G = np.zeros((B, MANO_NUM_JOINTS, 4, 4), dtype=dt)
        G[:, :, 3, 3] = 1.0
        G[:, 0, :3, :3] = rot_mats[:, 0]
        G[:, 0, :3, 3] = rel_j[:, 0]
        for i in range(1, MANO_NUM_JOINTS):
            p = int(self.parents[i])
            G[:, i, :3, :3] = G[:, p, :3, :3] @ rot_mats[:, i]
            G[:, i, :3, 3] = np.einsum("bij,bj->bi", G[:, p, :3, :3], rel_j[:, i]) + G[:, p, :3, 3]
        J_out = G[:, :, :3, 3] + tr[:, None, :]
        A = G.copy()
        A[:, :, :3, 3] -= np.einsum("bnij,bnj->bni", G[:, :, :3, :3], J)
        T = np.einsum("vn,bnij->bvij", self.lbs_weights, A)
        verts = np.einsum("bvij,bvj->bvi", T[..., :3, :3], v_posed) + T[..., :3, 3] + tr[:, None, :]
        return SimpleNamespace(vertices=verts, joints=J_out)


def load_mano_numpy(
    path: str | os.PathLike[str],
    *,
    flat_hand_mean: bool = False,
    v_template: np.ndarray | None = None,
    dtype: Any = np.float32,
) -> _NumpyManoModel:
    """Load a pure-NumPy MANO model from ``MANO_RIGHT.pkl`` / ``MANO_LEFT.pkl`` (or ``.npz``)."""
    p = Path(path)
    dt_name = np.dtype(dtype).name
    key = (str(p.resolve()), bool(flat_hand_mean), dt_name)
    if v_template is None and key in _MANO_CACHE:
        return _MANO_CACHE.touch(key)
    model = _NumpyManoModel(p, flat_hand_mean=flat_hand_mean, v_template=v_template, dtype=dtype)
    if v_template is None:
        _MANO_CACHE[key] = model
    return model


def resolve_mano_path(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """Path of ``MANO_RIGHT.pkl`` from ``model_dir``, ``$EMR_MANO_DIR`` or ``<DATA_DIR>/body_models``."""
    from emr.paths import default_mano_dir

    path = Path(model_dir) if model_dir is not None else default_mano_dir()
    if path.is_dir():
        candidates = [path / "MANO_RIGHT.pkl", path / "MANO_RIGHT.npz", path / "mano" / "MANO_RIGHT.pkl"]
        path = next((c for c in candidates if c.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(
            f"MANO model file not found: {path.name}. Pass model_dir or set ${MANO_DIR_ENV} to the directory "
            "containing MANO_RIGHT.pkl."
        )
    return path


def _numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class ManoAdapter:
    """Build :class:`HumanHandSequence` objects from MANO parameters (right hand)."""

    def __init__(
        self,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        flat_hand_mean: bool = False,
        tip_vertex_ids: tuple[int, ...] = MANO_TIP_VERTEX_IDS,
        model: Any | None = None,
        v_template: np.ndarray | None = None,
        template_name: str | None = None,
    ) -> None:
        if model is None:
            path = resolve_mano_path(model_dir)
            tmpl: np.ndarray | None = None
            if v_template is not None:
                tmpl = np.asarray(v_template, dtype=np.float32)
                if tmpl.ndim != 2 or tmpl.shape[1] != 3:
                    raise ValueError(f"v_template must be [V, 3], got {tmpl.shape}")
            model = load_mano_numpy(path, flat_hand_mean=flat_hand_mean, v_template=tmpl, dtype=np.float32)
            if tmpl is not None:
                n_verts = int(model.lbs_weights.shape[0])
                if tmpl.shape[0] != n_verts:
                    raise ValueError(f"v_template must be [{n_verts}, 3], got {tmpl.shape}")
        elif v_template is not None:
            raise ValueError("v_template is only used when the adapter builds the model")
        self.model, self.template_name = model, template_name or ("mano_mean" if v_template is None else "custom")
        self.faces, self.tip_vertex_ids = (
            np.asarray(_numpy(model.faces), dtype=np.int64),
            np.asarray(tip_vertex_ids, dtype=np.int64),
        )
        self.part = np.argmax(_numpy(model.lbs_weights), axis=1)
        if self.part.max() >= MANO_NUM_JOINTS:
            raise ValueError("expected 16 MANO skinning parts")
        self.flat_hand_pose, self.num_betas, self._zero_labels = (
            -_numpy(model.pose_mean).reshape(-1)[3:],
            int(getattr(model, "num_betas", 10)),
            None,
        )

    def forward(
        self,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        betas: np.ndarray | None = None,
        transl: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """MANO vertices ``[T, 778, 3]`` and our 21 keypoints ``[T, 21, 3]``."""
        go = np.atleast_2d(np.asarray(global_orient, dtype=np.float64))
        t = len(go)
        hp = np.asarray(hand_pose, dtype=np.float64).reshape(t, -1)
        b = np.zeros((t, self.num_betas)) if betas is None else np.broadcast_to(betas, (t, self.num_betas)).copy()
        tr = np.zeros((t, 3)) if transl is None else np.asarray(transl, dtype=np.float64).reshape(t, 3)
        if getattr(self.model, "_is_numpy_mano", False):
            out = self.model(betas=b, global_orient=go, hand_pose=hp, transl=tr)
            verts, joints = (
                np.asarray(out.vertices, dtype=np.float64),
                np.asarray(out.joints, dtype=np.float64)[:, :MANO_NUM_JOINTS],
            )
            return verts, np.concatenate([joints, verts[:, self.tip_vertex_ids]], axis=1)[:, KEYPOINT_FROM_MANO]

        import torch

        ref = getattr(self.model, "shapedirs", torch.zeros(1))

        def as_t(x: np.ndarray) -> Any:
            return torch.as_tensor(np.ascontiguousarray(x), dtype=ref.dtype, device=ref.device)

        with torch.no_grad():
            out = self.model(betas=as_t(b), global_orient=as_t(go), hand_pose=as_t(hp), transl=as_t(tr))
        verts, joints = (
            _numpy(out.vertices).astype(np.float64),
            _numpy(out.joints).astype(np.float64)[:, :MANO_NUM_JOINTS],
        )
        return verts, np.concatenate([joints, verts[:, self.tip_vertex_ids]], axis=1)[:, KEYPOINT_FROM_MANO]

    def reference_labels(self, betas: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Region labels, palmar-face mask and tip apices from the flat rest pose."""
        if betas is None and self._zero_labels is not None:
            return {k: v.copy() for k, v in self._zero_labels.items()}
        verts, kp = (x[0] for x in self.forward(np.zeros((1, 3)), self.flat_hand_pose[None], betas))
        region = MANO_PART_REGION[self.part].copy()
        region[region < 0] = label_palm_points(verts[region < 0], kp)
        normals, ref, palm_normal = (
            compute_vertex_normals(verts, self.faces),
            fallback_palmar_directions(kp),
            palm_frames_from_keypoints(kp)[:, 2],
        )
        toward_index = kp[INDEX_MCP] - kp[FINGER_KEYPOINTS["thumb"][1]]
        toward_index /= np.linalg.norm(toward_index)
        thumb = FINGER_KEYPOINTS["thumb"]
        for i, s in enumerate(SEGMENTS):
            axis = kp[thumb[i + 1]] - kp[thumb[i]]
            axis /= np.linalg.norm(axis)
            d = palm_normal + THUMB_PAD_TOWARD_INDEX * toward_index
            d -= (d @ axis) * axis
            ref[REGION_INDEX[f"thumb_{s}"]] = d / np.linalg.norm(d)
        palmar = palmar_face_mask(normals, region, ref)
        out = {
            "vertex_region": region,
            "vertex_palmar": palmar,
            "tip_apex_vertex": find_tip_apex_vertices(
                verts, kp, region, palmar_directions_from_mesh(kp, normals, region, palmar), palmar
            ),
        }
        if betas is None:
            self._zero_labels = {k: v.copy() for k, v in out.items()}
        return out

    def sequence(
        self,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        betas: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        fps: float = 30.0,
        meta: dict[str, Any] | None = None,
    ) -> HumanHandSequence:
        """:class:`HumanHandSequence` for a MANO parameter sequence (see :meth:`forward`)."""
        labels = self.reference_labels(np.asarray(betas)[0] if (betas is not None and np.ndim(betas) == 2) else betas)
        verts, kp = self.forward(global_orient, hand_pose, betas, transl)
        return HumanHandSequence(
            keypoints=kp,
            vertices=verts,
            faces=self.faces,
            vertex_normals=compute_vertex_normals(verts, self.faces),
            fps=fps,
            side="right",
            meta={"source": "mano", **(meta or {})},
            **labels,
        )


__all__ = [
    "KEYPOINT_FROM_MANO",
    "MANO_DIR_ENV",
    "MANO_FINGER_ORDER",
    "MANO_PART_REGION",
    "MANO_TIP_VERTEX_IDS",
    "ManoAdapter",
    "resolve_mano_path",
]
