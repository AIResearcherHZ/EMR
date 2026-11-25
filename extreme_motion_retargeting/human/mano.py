"""Optional MANO adapter (``smplx.MANO``) producing :class:`HumanHandSequence` objects.

The MANO model files are licensed and never bundled: pass the directory holding
``MANO_RIGHT.pkl`` (or the file itself) explicitly, or set the ``EMR_MANO_DIR`` environment
variable. ``smplx`` and ``torch`` are imported lazily. The original MANO pickles reference
``chumpy``; if loading fails for that reason, convert the file to plain numpy arrays first
(e.g. with the ``clean_ch.py`` tool shipped in the smplx repository).

Region labels (Sec. 3.1, Fig. 11): every vertex takes the MANO part with the largest
skinning weight. MANO's 16 parts are the root (palm) and three segments per finger; the root
part is split into ``palm``, ``upper_palm`` and ``pinky_base`` by
:func:`extreme_motion_retargeting.human.hand.label_palm_points` (geometric ASSUMPTION, documented there).
"""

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
    WRIST,
)

MANO_DIR_ENV = "EMR_MANO_DIR"
MANO_NUM_JOINTS = 16
# MANO joint order: wrist, index1-3, middle1-3, pinky1-3, ring1-3, thumb1-3. Joint j's
# skinning column moves the segment distal to it (thumb1 = CMC moves the metacarpal).
MANO_FINGER_ORDER: tuple[str, ...] = ("index", "middle", "pinky", "ring", "thumb")
MANO_FINGER_BASE: dict[str, int] = {f: 1 + 3 * i for i, f in enumerate(MANO_FINGER_ORDER)}
# Region index of every MANO part (part 0 = root, carved afterwards; -1 marks it).
MANO_PART_REGION: np.ndarray = np.array(
    [-1] + [REGION_INDEX[f"{f}_{s}"] for f in MANO_FINGER_ORDER for s in SEGMENTS], dtype=np.int64
)
# Fingertip vertices (thumb, index, middle, ring, pinky): the ids used by smplx
# (``smplx.vertex_ids.vertex_ids["mano"]``), the common choice for MANO TIP keypoints.
MANO_TIP_VERTEX_IDS: tuple[int, ...] = (744, 320, 443, 554, 671)
# Our 21 keypoints from [16 MANO joints | 5 tip vertices] (tips appended as 16..20).
KEYPOINT_FROM_MANO: np.ndarray = np.zeros(NUM_KEYPOINTS, dtype=np.int64)
KEYPOINT_FROM_MANO[WRIST] = 0
for _k, _f in enumerate(FINGERS):
    _ids = FINGER_KEYPOINTS[_f]
    KEYPOINT_FROM_MANO[list(_ids[:3])] = MANO_FINGER_BASE[_f] + np.arange(3)
    KEYPOINT_FROM_MANO[_ids[3]] = MANO_NUM_JOINTS + _k
# ASSUMPTION: in the flat rest pose the thumb pad faces between the palmar normal and the
# index knuckle; this weight of the knuckle direction defines the thumb's palmar face.
THUMB_PAD_TOWARD_INDEX = 0.5


def resolve_mano_path(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """Path of ``MANO_RIGHT.pkl`` from ``model_dir``, ``$EMR_MANO_DIR`` or ``<DATA_DIR>/body_models``.

    Raises:
        FileNotFoundError: if no model file can be found.
    """
    from extreme_motion_retargeting.paths import default_mano_dir

    path = Path(model_dir) if model_dir is not None else default_mano_dir()
    if path.is_dir():
        candidates = [path / "MANO_RIGHT.pkl", path / "MANO_RIGHT.npz", path / "mano" / "MANO_RIGHT.pkl"]
        path = next((c for c in candidates if c.is_file()), candidates[0])
    if not path.is_file():
        raise FileNotFoundError(
            f"MANO model file not found: {path.name}. Pass model_dir or set ${MANO_DIR_ENV} (default <data root>/"
            "body_models) to the directory containing MANO_RIGHT.pkl (https://mano.is.tue.mpg.de).")
    return path


def _numpy(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class ManoAdapter:
    """Build :class:`HumanHandSequence` objects from MANO parameters (right hand).

    Args:
        model_dir: directory with ``MANO_RIGHT.pkl`` (or the file); default ``$EMR_MANO_DIR``.
        flat_hand_mean: forwarded to ``smplx.MANO`` (``False`` adds the MANO mean pose to
            ``hand_pose``, the smplx default).
        tip_vertex_ids: fingertip vertices used as TIP keypoints (thumb .. pinky).
        model: an already constructed MANO-like model (``smplx.MANO`` interface: ``faces``,
            ``lbs_weights``, ``pose_mean`` and ``__call__(betas, global_orient, hand_pose,
            transl)`` returning ``vertices`` and 16 ``joints``); overrides ``model_dir``.
        v_template: optional personalized rest-pose template ``[778, 3]`` (m) that replaces
            the MANO mean shape, e.g. a GRAB subject hand (``smplx.MANO(v_template=...)``).
            Only used when the adapter builds the model itself; an injected ``model`` must
            already carry its template.
        template_name: label of the rest shape recorded by callers (default ``"mano_mean"``
            without ``v_template``, ``"custom"`` with one).
    """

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
            import smplx  # lazy: optional dependency path

            path = resolve_mano_path(model_dir)
            extra: dict[str, Any] = {}
            if v_template is not None:
                tmpl = np.asarray(v_template, dtype=np.float32)
                if tmpl.ndim != 2 or tmpl.shape[1] != 3:
                    raise ValueError(f"v_template must be [V, 3], got {tmpl.shape}")
                extra["v_template"] = tmpl
            model = smplx.MANO(
                model_path=str(path), is_rhand=True, use_pca=False, flat_hand_mean=flat_hand_mean,
                ext=path.suffix.lstrip("."), **extra,
            )
            if v_template is not None:
                # smplx accepts any vertex count here and only fails in the first forward pass.
                n_verts = int(_numpy(model.lbs_weights).shape[0])
                if extra["v_template"].shape[0] != n_verts:
                    raise ValueError(f"v_template must be [{n_verts}, 3], got {extra['v_template'].shape}")
        elif v_template is not None:
            raise ValueError("v_template is only used when the adapter builds the model; "
                             "build the injected model with its template instead")
        self.model = model
        self.template_name = template_name or ("mano_mean" if v_template is None else "custom")
        self.faces = np.asarray(_numpy(model.faces), dtype=np.int64)
        self.tip_vertex_ids = np.asarray(tip_vertex_ids, dtype=np.int64)
        self.part = np.argmax(_numpy(model.lbs_weights), axis=1)
        if self.part.max() >= MANO_NUM_JOINTS:
            raise ValueError("expected 16 MANO skinning parts")
        # Hand pose giving the flat hand (zero full pose) for the reference labelling.
        self.flat_hand_pose = -_numpy(model.pose_mean).reshape(-1)[3:]
        self.num_betas = int(getattr(model, "num_betas", 10))

    # --- raw forward -----------------------------------------------------------------------

    def forward(
        self,
        global_orient: np.ndarray,
        hand_pose: np.ndarray,
        betas: np.ndarray | None = None,
        transl: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """MANO vertices ``[T, 778, 3]`` and our 21 keypoints ``[T, 21, 3]``.

        ``global_orient [T, 3]`` and ``hand_pose [T, 45]`` are axis-angle, ``betas`` is
        ``[10]`` or ``[T, 10]`` and ``transl [T, 3]`` (meters).
        """
        import torch

        go = np.atleast_2d(np.asarray(global_orient, dtype=np.float64))
        t = go.shape[0]
        hp = np.asarray(hand_pose, dtype=np.float64).reshape(t, -1)
        b = np.zeros((t, self.num_betas)) if betas is None else np.broadcast_to(betas, (t, self.num_betas))
        tr = np.zeros((t, 3)) if transl is None else np.asarray(transl, dtype=np.float64).reshape(t, 3)
        # Inputs follow the model's dtype and device (e.g. after ``adapter.model.to("cuda")``).
        ref = getattr(self.model, "shapedirs", torch.zeros(1))

        def as_tensor(x: np.ndarray) -> Any:
            return torch.as_tensor(np.ascontiguousarray(x), dtype=ref.dtype, device=ref.device)

        with torch.no_grad():
            out = self.model(
                betas=as_tensor(b), global_orient=as_tensor(go), hand_pose=as_tensor(hp),
                transl=as_tensor(tr),
            )
        verts = _numpy(out.vertices).astype(np.float64)
        joints = _numpy(out.joints).astype(np.float64)[:, :MANO_NUM_JOINTS]
        both = np.concatenate([joints, verts[:, self.tip_vertex_ids]], axis=1)
        return verts, both[:, KEYPOINT_FROM_MANO]

    # --- labels ----------------------------------------------------------------------------

    def reference_labels(self, betas: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Region labels, palmar-face mask and tip apices from the flat rest pose."""
        verts, kp = self.forward(np.zeros((1, 3)), self.flat_hand_pose[None], betas)
        verts, kp = verts[0], kp[0]
        region = MANO_PART_REGION[self.part].copy()
        root = region < 0
        region[root] = label_palm_points(verts[root], kp)
        normals = compute_vertex_normals(verts, self.faces)

        ref = fallback_palmar_directions(kp)  # exact for the four flat fingers
        palm_normal = palm_frames_from_keypoints(kp)[:, 2]
        thumb_mcp = kp[FINGER_KEYPOINTS["thumb"][1]]
        toward_index = kp[INDEX_MCP] - thumb_mcp
        toward_index /= np.linalg.norm(toward_index)
        thumb = FINGER_KEYPOINTS["thumb"]
        for i, s in enumerate(SEGMENTS):
            r = REGION_INDEX[f"thumb_{s}"]
            axis = kp[thumb[i + 1]] - kp[thumb[i]]
            axis /= np.linalg.norm(axis)
            d = palm_normal + THUMB_PAD_TOWARD_INDEX * toward_index
            d -= (d @ axis) * axis
            ref[r] = d / np.linalg.norm(d)
        palmar = palmar_face_mask(normals, region, ref)
        dirs = palmar_directions_from_mesh(kp, normals, region, palmar)
        apex = find_tip_apex_vertices(verts, kp, region, dirs, palmar)
        return {"vertex_region": region, "vertex_palmar": palmar, "tip_apex_vertex": apex}

    # --- sequences -------------------------------------------------------------------------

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
        if betas is not None and np.ndim(betas) == 2:
            ref_betas = np.asarray(betas)[0]  # labels from the first frame's shape
        else:
            ref_betas = betas
        labels = self.reference_labels(ref_betas)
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
