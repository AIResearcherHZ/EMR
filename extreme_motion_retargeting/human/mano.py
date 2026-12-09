"""Optional MANO adapter (``smplx.MANO``) producing :class:`HumanHandSequence` objects."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.human.hand import (
    HumanHandSequence,
    compute_vertex_normals,
    fallback_palmar_directions,
    find_tip_apex_vertices,
    label_palm_points,
    palm_frames_from_keypoints,
    palmar_directions_from_mesh,
    palmar_face_mask,
)
from extreme_motion_retargeting.human.regions import (
    FINGER_KEYPOINTS,
    FINGERS,
    INDEX_MCP,
    NUM_KEYPOINTS,
    REGION_INDEX,
    SEGMENTS,
)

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
_MANO_CACHE: dict[tuple[str, bool], Any] = {}


def resolve_mano_path(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """Path of ``MANO_RIGHT.pkl`` from ``model_dir``, ``$EMR_MANO_DIR`` or ``<DATA_DIR>/body_models``."""
    from extreme_motion_retargeting.paths import default_mano_dir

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
            key = (str(path.resolve()), bool(flat_hand_mean))
            if v_template is None and key in _MANO_CACHE:
                model = _MANO_CACHE[key]
            else:
                import smplx

                extra: dict[str, Any] = {}
                if v_template is not None:
                    tmpl = np.asarray(v_template, dtype=np.float32)
                    if tmpl.ndim != 2 or tmpl.shape[1] != 3:
                        raise ValueError(f"v_template must be [V, 3], got {tmpl.shape}")
                    extra["v_template"] = tmpl
                model = smplx.MANO(
                    model_path=str(path),
                    is_rhand=True,
                    use_pca=False,
                    flat_hand_mean=flat_hand_mean,
                    ext=path.suffix.lstrip("."),
                    **extra,
                )
                if v_template is not None:
                    n_verts = int(_numpy(model.lbs_weights).shape[0])
                    if extra["v_template"].shape[0] != n_verts:
                        raise ValueError(f"v_template must be [{n_verts}, 3], got {extra['v_template'].shape}")
                else:
                    _MANO_CACHE[key] = model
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
        import torch

        go = np.atleast_2d(np.asarray(global_orient, dtype=np.float64))
        t = len(go)
        hp = np.asarray(hand_pose, dtype=np.float64).reshape(t, -1)
        b = np.zeros((t, self.num_betas)) if betas is None else np.broadcast_to(betas, (t, self.num_betas)).copy()
        tr = np.zeros((t, 3)) if transl is None else np.asarray(transl, dtype=np.float64).reshape(t, 3)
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
