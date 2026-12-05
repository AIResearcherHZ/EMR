"""GRAB loader for the Tab. 1 GRAB bed (Sec. 4.1; GRAB: Taheri et al., ECCV 2020).

GRAB is licensed and never bundled. Download it from https://grab.is.tue.mpg.de and point
``$EMR_GRAB_DIR`` (or the ``root`` argument) at the directory that holds the subject
folders (``s1/*.npz``, ...) and ``tools/object_meshes/contact_meshes/*.ply``. Every path
stored in a sequence file (``tools/...``) and every path this module writes (episode meta,
manifests) is relative to that root.

Conventions, checked on the real data (``tests/test_data_grab.py`` pins them when the data
is available):

* The right hand is rebuilt with MANO from ``rhand.params``: ``global_orient``, ``transl``
  and the 45-D axis-angle ``fullpose`` with ``flat_hand_mean=True``. ``fullpose`` equals the
  official PCA path (``hand_pose`` with ``num_pca_comps = n_comps``, ``flat_hand_mean=True``)
  to 1e-4 mm on ``s1/banana_eat_1``. With ``flat_hand_mean=False`` the object vertices that
  GRAB labels as touched by the right hand sit about 26 mm from the hand instead of 5 mm.
* Objects (and the table) follow GRAB's ``tools/objectmodel.py``: world vertices
  ``v @ R(global_orient) + transl`` with row vectors, i.e. the object-to-world rotation is
  ``R(global_orient)^T``. Under this convention the right-hand-labelled object vertices lie
  at a median 2.5-5.3 mm from the reconstructed hand on seven s1 sequences; under ``R v``
  they lie 8.7-25.6 mm away.
* ``contact.object[t, v]`` is 0 or the GRAB body-part id (``tools/utils.py: contact_ids``)
  touching object vertex ``v``; right-hand parts are ``R_Hand`` (22) and the 15 finger
  segments (41-55). The stored threshold 2e-5 is a squared distance, i.e. 4.47 mm, which
  is essentially the paper's App. I GRAB rule (4.5 mm).

ASSUMPTION: the subject hand templates (``tools/subject_meshes/<gender>/<sbj>_rhand.ply``)
are optional. Without them the mean MANO shape (betas = 0) is used, a warning is issued once
per subject and ``meta["hand_template"]`` records ``"mano_mean"``; the hand-size error is a
few mm (most of the median distances above).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.bodies import RigidBody
from extreme_motion_retargeting.human.hand import HumanHandSequence

GRAB_DIR_ENV = "EMR_GRAB_DIR"
GRAB_SOURCE_FPS: float = 120.0
# ASSUMPTION: the paper does not give the frame rate GRAB was retargeted at; 30 fps (stride
# 4) matches the other beds and gives about 1,000 anchor-frames per clip, as Tab. 8's
# 99,969 anchor-frames over 100 clips.
DEFAULT_TARGET_FPS: float = 30.0
# ASSUMPTION: clips are cut to the right hand's labelled contact window plus 0.5 s on either
# side (the cut App. I uses for its GRAB clips). Metrics only count anchor-frames, so frames
# far from any contact only cost time.
DEFAULT_CONTACT_PAD_S: float = 0.5
# GRAB tools/utils.py ``contact_ids``: hand part ids of the contact labels.
LEFT_HAND_PART_IDS: dict[str, int] = {
    "L_Hand": 21,
    **{f"L_{f}{s}": 26 + 3 * i + (s - 1) for i, f in enumerate(("Index", "Middle", "Pinky", "Ring", "Thumb"))
       for s in (1, 2, 3)},
}
RIGHT_HAND_PART_IDS: dict[str, int] = {
    "R_Hand": 22,
    **{f"R_{f}{s}": 41 + 3 * i + (s - 1) for i, f in enumerate(("Index", "Middle", "Pinky", "Ring", "Thumb"))
       for s in (1, 2, 3)},
}
_RIGHT_IDS = np.array(sorted(RIGHT_HAND_PART_IDS.values()), dtype=np.int64)
_LEFT_IDS = np.array(sorted(LEFT_HAND_PART_IDS.values()), dtype=np.int64)
# Left hands are loaded mirrored across the world YZ plane (x -> -x): the left MANO hand becomes a
# right MANO hand (template and axis-angles mirrored), so every right-hand stage applies as is.
MIRROR_X = np.diag([-1.0, 1.0, 1.0])
_AA_MIRROR = np.array([1.0, -1.0, -1.0])  # axis-angle of R -> axis-angle of MIRROR_X R MIRROR_X
_SUBJECT_DIR = re.compile(r"^s\d+$")

HandTemplate = Literal["auto", "subject", "mean"]
Crop = Literal["contact", "none"]
ManoLike = Any  # extreme_motion_retargeting.human.mano.ManoAdapter, or a callable template -> ManoAdapter

_WARNED_TEMPLATES: set[str] = set()
_MESH_CACHE: dict[Path, trimesh.Trimesh] = {}
_ADAPTER_CACHE: dict[tuple[str, str | None, bool], Any] = {}
_MIRROR_OFFSET_CACHE: dict[tuple[str, str], np.ndarray] = {}


# ----------------------------------------------------------------------------------------
# Paths and raw files
# ----------------------------------------------------------------------------------------


def resolve_grab_root(root: str | os.PathLike[str] | None = None) -> Path:
    """GRAB root from ``root``, ``$EMR_GRAB_DIR`` or ``<DATA_DIR>/raw_datasets/dexterous/grab``
    (:mod:`extreme_motion_retargeting.paths`).

    Raises:
        FileNotFoundError: if the directory does not exist.
    """
    from extreme_motion_retargeting.paths import default_grab_dir

    path = Path(root) if root is not None else default_grab_dir()
    if not path.is_dir():
        raise FileNotFoundError(
            f"GRAB directory not found: {path.name}. Pass root or set ${GRAB_DIR_ENV} "
            "(default <data root>/raw_datasets/dexterous/grab) to the directory holding the subject folders "
            "(s1, ...) and tools/object_meshes (https://grab.is.tue.mpg.de)."
        )
    return path


def relative_sequence_path(sequence: str | os.PathLike[str], root: str | os.PathLike[str]) -> str:
    """POSIX path of ``sequence`` relative to the GRAB ``root`` (``.npz`` appended if missing).

    A relative ``sequence`` is taken as relative to the root already (``"s1/banana_eat_1"``);
    an absolute one must lie inside the root.
    """
    p = Path(sequence)
    if p.suffix != ".npz":
        p = p.with_name(p.name + ".npz")
    if p.is_absolute():
        try:
            p = p.resolve().relative_to(Path(root).resolve())
        except ValueError as exc:
            raise ValueError(f"sequence {p.name} is not inside the GRAB root") from exc
    rel = p.as_posix()
    if rel.startswith("../") or "/../" in rel:
        raise ValueError(f"sequence path {rel!r} leaves the GRAB root")
    return rel


def list_sequences(root: str | os.PathLike[str] | None = None, subjects: Sequence[str] | None = None) -> list[str]:
    """Sorted relative paths ``<subject>/<name>.npz`` of every sequence under the root."""
    base = resolve_grab_root(root)
    out = []
    for sub in sorted(p for p in base.iterdir() if p.is_dir() and _SUBJECT_DIR.match(p.name)):
        if subjects is not None and sub.name not in subjects:
            continue
        out += [f"{sub.name}/{f.name}" for f in sorted(sub.glob("*.npz"))]
    return out


def load_grab_npz(path: str | os.PathLike[str], keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Raw content of one GRAB sequence file (all keys, or only ``keys`` that exist)."""
    # GRAB stores nested dicts as pickled 0-d object arrays, so allow_pickle is required.
    # These files are the official GRAB release the user downloaded themselves.
    with np.load(path, allow_pickle=True) as data:
        out = {}
        for k in data.files if keys is None else [k for k in keys if k in data.files]:
            v = data[k]
            out[k] = v.item() if v.ndim == 0 else v  # 0-d arrays hold dicts, strings and scalars
    return out


def _internal_path(root: Path, rel: str) -> Path:
    """Resolve a path stored inside a GRAB file (``tools/...``) against the root."""
    return root / Path(str(rel).replace("\\", "/"))


def load_mesh(path: Path) -> trimesh.Trimesh:
    """Mesh at ``path`` without processing (vertex order kept for the contact labels), cached."""
    key = path.resolve()
    mesh = _MESH_CACHE.get(key)
    if mesh is None:
        mesh = trimesh.load(key, process=False, force="mesh")
        _MESH_CACHE[key] = mesh
    return mesh


# ----------------------------------------------------------------------------------------
# Conventions
# ----------------------------------------------------------------------------------------


def object_poses_from_params(global_orient: np.ndarray, transl: np.ndarray) -> np.ndarray:
    """Object-to-world transforms ``[T, 4, 4]`` of GRAB object (or table) parameters.

    GRAB's ``ObjectModel`` computes ``v_world = v @ R(global_orient) + transl`` with row
    vectors, so the rotation applied to column vectors is ``R(global_orient)^T``.
    """
    go = np.asarray(global_orient, dtype=np.float64).reshape(-1, 3)
    tr = np.asarray(transl, dtype=np.float64).reshape(-1, 3)
    poses = np.tile(np.eye(4), (go.shape[0], 1, 1))
    poses[:, :3, :3] = np.swapaxes(Rotation.from_rotvec(go).as_matrix(), 1, 2)
    poses[:, :3, 3] = tr
    return poses


def resample_indices(
    num_frames: int,
    source_fps: float = GRAB_SOURCE_FPS,
    target_fps: float = DEFAULT_TARGET_FPS,
    start: int = 0,
    stop: int | None = None,
) -> np.ndarray:
    """Source frame indices of a ``target_fps`` clip by frame striding over ``[start, stop)``.

    ASSUMPTION: plain striding, without temporal filtering; the ratio must be an integer.
    """
    ratio = float(source_fps) / float(target_fps)
    stride = int(round(ratio))
    if stride < 1 or abs(stride - ratio) > 1e-6:
        raise ValueError(f"target fps {target_fps} must divide the source fps {source_fps}")
    stop = num_frames if stop is None else min(int(stop), num_frames)
    start = max(0, int(start))
    if start >= stop:
        raise ValueError(f"empty frame window [{start}, {stop})")
    return np.arange(start, stop, stride, dtype=np.int64)


def _isin(labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """``np.isin`` of the integer labels; with ``EMR_FAST_PREP`` on, 8-bit labels by a 256-entry lookup table
    (the same booleans, ~9x faster on a whole clip's labels at 120 fps)."""
    from extreme_motion_retargeting.prep import fast_prep

    labels = np.asarray(labels)
    if fast_prep() and labels.dtype in (np.int8, np.uint8):  # GRAB stores int8 part ids
        lut = np.zeros(256, bool)
        lut[np.asarray(ids, np.int64) & 255] = True
        return lut[labels.view(np.uint8)]
    return np.isin(labels, ids)


def right_hand_contact(labels: np.ndarray) -> np.ndarray:
    """``[T, V]`` bool: object vertices GRAB labels as touched by a right-hand part."""
    return _isin(labels, _RIGHT_IDS)


def left_hand_contact(labels: np.ndarray) -> np.ndarray:
    """``[T, V]`` bool: object vertices GRAB labels as touched by a left-hand part."""
    return _isin(labels, _LEFT_IDS)


def swap_hand_labels(labels: np.ndarray) -> np.ndarray:
    """GRAB contact labels with every left-hand part id and its right-hand twin exchanged (the
    labels of the mirrored scene)."""
    out = np.asarray(labels).copy()
    for name, lid in LEFT_HAND_PART_IDS.items():
        rid = RIGHT_HAND_PART_IDS["R" + name[1:]]
        out[labels == lid] = rid
        out[labels == rid] = lid
    return out


def mirror_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """``mesh`` reflected by :data:`MIRROR_X` (faces reversed, so normals still point outward)."""
    return trimesh.Trimesh(np.asarray(mesh.vertices) @ MIRROR_X, np.asarray(mesh.faces)[:, ::-1], process=False)


def mirror_poses(poses: np.ndarray) -> np.ndarray:
    """Object poses ``[T, 4, 4]`` of the mirrored scene (``M P M`` with ``M = diag(MIRROR_X, 1)``)."""
    M = np.eye(4)
    M[:3, :3] = MIRROR_X
    return M @ np.asarray(poses) @ M


def contact_window(
    contact_frames: np.ndarray, fps: float = GRAB_SOURCE_FPS, pad_s: float = DEFAULT_CONTACT_PAD_S
) -> tuple[int, int] | None:
    """``[start, stop)`` from the first to the last contact frame, padded by ``pad_s`` seconds."""
    idx = np.flatnonzero(np.asarray(contact_frames, dtype=bool))
    if not len(idx):
        return None
    pad = int(round(pad_s * fps))
    return max(0, int(idx[0]) - pad), min(len(contact_frames), int(idx[-1]) + 1 + pad)


# ----------------------------------------------------------------------------------------
# Episodes
# ----------------------------------------------------------------------------------------


@dataclass(eq=False)
class GrabEpisode:
    """One hand-object sequence (GRAB, or ARCTIC: :mod:`extreme_motion_retargeting.datasets.arctic`),
    resampled, with the right hand as a MANO mesh sequence.

    Attributes:
        hand: the right hand (MANO, ``flat_hand_mean=True``) in GRAB's world frame.
        object_mesh: object surface in the object frame (unprocessed: vertex ``v`` is the
            column ``v`` of ``object_contact``).
        object_poses: ``[T, 4, 4]`` object-to-world transforms.
        meta: JSON-serializable description; every path is relative to the GRAB root.
        object_contact: ``[T, V_obj]`` GRAB's own labels (0 or the touching body-part id).
        table_mesh, table_poses: the table in the same conventions (optional).
        mano_inputs: what built ``hand``: the MANO ``adapter`` and its ``global_orient``,
            ``hand_pose`` and ``transl`` inputs (after mirroring for a left hand), so the hand
            can be re-posed (:mod:`extreme_motion_retargeting.human.penetration_fix`); not part of ``meta``.
        object_bodies: the rigid bodies of an articulated object
            (:class:`extreme_motion_retargeting.datasets.bodies.RigidBody`); None for a rigid object.
            When set they are the object; ``object_mesh`` / ``object_poses`` are then the object at
            its rest articulation moved by the base pose (for display only).
    """

    hand: HumanHandSequence
    object_mesh: trimesh.Trimesh
    object_poses: np.ndarray
    meta: dict[str, Any]
    object_contact: np.ndarray | None = None
    table_mesh: trimesh.Trimesh | None = None
    table_poses: np.ndarray | None = None
    mano_inputs: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    object_bodies: tuple[RigidBody, ...] | None = None

    @property
    def num_frames(self) -> int:
        return int(self.hand.num_frames)

    def right_hand_object_contact(self) -> np.ndarray:
        """``[T, V_obj]`` bool: GRAB's right-hand contact labels per object vertex."""
        if self.object_contact is None:
            raise ValueError("this episode carries no GRAB contact labels")
        return right_hand_contact(self.object_contact)

    def right_hand_contact_frames(self) -> np.ndarray:
        """``[T]`` bool: frames on which GRAB labels some right-hand contact."""
        return self.right_hand_object_contact().any(axis=1)

    def object_vertices_world(self, t: int) -> np.ndarray:
        """Object vertices of frame ``t`` in the world frame."""
        pose = self.object_poses[t]
        return np.asarray(self.object_mesh.vertices) @ pose[:3, :3].T + pose[:3, 3]

    def select_frames(self, frames: Sequence[int] | slice | np.ndarray) -> GrabEpisode:
        """Copy restricted to ``frames`` (hand, poses, labels and ``meta['source_frames']``)."""
        idx = np.arange(self.num_frames)[frames] if isinstance(frames, slice) else np.asarray(frames, dtype=np.int64)
        h = self.hand
        hand = replace(h, keypoints=h.keypoints[idx], vertices=h.vertices[idx], vertex_normals=h.vertex_normals[idx])
        meta = dict(self.meta)
        if "source_frames" in meta:
            meta["source_frames"] = [meta["source_frames"][i] for i in idx]
        return replace(
            self,
            hand=hand,
            object_poses=self.object_poses[idx],
            object_contact=None if self.object_contact is None else self.object_contact[idx],
            table_poses=None if self.table_poses is None else self.table_poses[idx],
            meta=meta,
            mano_inputs=None if self.mano_inputs is None else {
                k: (np.asarray(v)[idx] if k in ("global_orient", "hand_pose", "transl") else v)
                for k, v in self.mano_inputs.items()},
            object_bodies=None if self.object_bodies is None else tuple(b.select(idx) for b in self.object_bodies),
        )


def _default_adapter(mano_dir: str | os.PathLike[str] | None, template: Path | None, template_name: str,
                     mirror: bool = False) -> Any:
    from extreme_motion_retargeting.human.mano import ManoAdapter, resolve_mano_path

    model_path = resolve_mano_path(mano_dir)
    key = (str(model_path.resolve()), None if template is None else str(template.resolve()), bool(mirror))
    adapter = _ADAPTER_CACHE.get(key)
    if adapter is None:
        v_template = None if template is None else np.asarray(load_mesh(template).vertices)
        if mirror:
            if v_template is None:
                v_template = np.asarray(_mano_left_template(model_path)) @ MIRROR_X
            else:
                v_template = v_template @ MIRROR_X
        try:
            adapter = ManoAdapter(model_path, flat_hand_mean=True, v_template=v_template, template_name=template_name)
        except ValueError as exc:
            if template is None:
                raise
            # template_name is the GRAB-root-relative path of the template file.
            raise ValueError(f"bad GRAB subject hand template {template_name}: {exc}") from exc
        _ADAPTER_CACHE[key] = adapter
    return adapter


def _template_choice(root: Path, vtemp_rel: str | None, hand_template: str) -> tuple[Path | None, bool]:
    """Template file of a subject and whether it is used (it exists and the mode allows it)."""
    template = None if vtemp_rel is None else _internal_path(root, vtemp_rel)
    have = template is not None and template.is_file()
    return template, have and hand_template != "mean"


def resolved_hand_template(
    sequence: str | os.PathLike[str], root: str | os.PathLike[str] | None = None, hand_template: HandTemplate = "auto"
) -> str | None:
    """``meta['hand_template']`` that :func:`load_grab_sequence` would record now, without MANO.

    The GRAB-root-relative template path when the subject template is used, ``"mano_mean"``
    otherwise, and None when ``hand_template="subject"`` but the template is missing (the
    load would fail). Assumes the default adapter (no injected ``mano``).
    """
    if hand_template not in ("auto", "subject", "mean"):
        raise ValueError(f"hand_template must be 'auto', 'subject' or 'mean', got {hand_template!r}")
    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    vtemp_rel = load_grab_npz(base / rel, ("rhand",)).get("rhand", {}).get("vtemp")
    _, use_subject = _template_choice(base, vtemp_rel, hand_template)
    if hand_template == "subject" and not use_subject:
        return None
    return str(vtemp_rel) if use_subject else "mano_mean"


def _mano_left_template(right_model_path: Path) -> np.ndarray:
    """Mean-shape template of MANO_LEFT.pkl (next to the right model)."""
    import smplx

    left = smplx.MANO(model_path=str(right_model_path.with_name("MANO_LEFT.pkl")), is_rhand=False, use_pca=False,
                      flat_hand_mean=True)
    return np.asarray(left.v_template.detach().cpu().numpy(), np.float64)


def mirror_translation_offset(mano_dir: Any, template_vertices: np.ndarray | None, key: str) -> np.ndarray:
    """Constant ``c`` with ``M v_left(theta, t) = v_right(M theta, 0) + M t + c`` (m).

    The right model carrying the mirrored left template rotates about its own root joint; the
    left model about the left one. Their difference does not depend on the pose (verified to
    ~1e-5 m), so it is taken at the zero pose.
    """
    import smplx
    import torch

    from extreme_motion_retargeting.human.mano import resolve_mano_path

    path = resolve_mano_path(mano_dir)
    ck = (str(path.resolve()), key)
    if ck not in _MIRROR_OFFSET_CACHE:
        extra = {} if template_vertices is None else {"v_template": np.asarray(template_vertices, np.float32)}
        left = smplx.MANO(model_path=str(path.with_name("MANO_LEFT.pkl")), is_rhand=False, use_pca=False,
                          flat_hand_mean=True, **extra)
        tl = left.v_template.detach().cpu().numpy()
        right = smplx.MANO(model_path=str(path), is_rhand=True, use_pca=False, flat_hand_mean=True,
                           v_template=(tl @ MIRROR_X).astype(np.float32))
        z = {k: torch.zeros(1, n) for k, n in (("betas", 10), ("global_orient", 3), ("hand_pose", 45), ("transl", 3))}
        vl = left(**z).vertices.detach().cpu().numpy()[0]
        vr = right(**z).vertices.detach().cpu().numpy()[0]
        _MIRROR_OFFSET_CACHE[ck] = (vl @ MIRROR_X - vr).mean(0)
    return _MIRROR_OFFSET_CACHE[ck]


def _hand_adapter(
    mano: ManoLike, mano_dir: Any, root: Path, vtemp_rel: str | None, hand_template: HandTemplate, subject: str,
    mirror: bool = False,
) -> Any:
    """MANO adapter for the subject and the template label recorded in the meta."""
    from extreme_motion_retargeting.human.mano import ManoAdapter

    if hand_template not in ("auto", "subject", "mean"):
        raise ValueError(f"hand_template must be 'auto', 'subject' or 'mean', got {hand_template!r}")
    template, use_subject = _template_choice(root, vtemp_rel, hand_template)
    if hand_template == "subject" and not use_subject:
        raise FileNotFoundError(f"subject hand template not found: {vtemp_rel} (relative to the GRAB root)")
    if not use_subject and hand_template == "auto" and subject not in _WARNED_TEMPLATES:
        _WARNED_TEMPLATES.add(subject)
        warnings.warn(
            f"GRAB subject hand template {vtemp_rel} not found; using the mean MANO shape (betas = 0) for "
            f"subject {subject}. The hand size may be off by a few mm.",
            RuntimeWarning,
            stacklevel=3,
        )
    name = str(vtemp_rel) if use_subject else "mano_mean"
    if mirror:
        name = f"{name} (mirrored)"
    if isinstance(mano, ManoAdapter):
        if mirror:
            raise ValueError("a left hand needs the default MANO adapter (it is rebuilt mirrored)")
        if use_subject and mano.template_name == "mano_mean":
            warnings.warn("an injected mean-shape MANO adapter ignores the subject hand template", RuntimeWarning,
                          stacklevel=3)
        adapter = mano
        name = mano.template_name
    elif mano is not None:  # factory: template vertices (or None) -> adapter
        verts = np.asarray(load_mesh(template).vertices) if use_subject else None
        if mirror:
            if verts is None:
                raise ValueError("a mirrored left hand from a MANO factory needs the subject template")
            verts = verts @ MIRROR_X
        adapter = mano(verts)
    else:
        adapter = _default_adapter(mano_dir, template if use_subject else None, name, mirror)
    if np.abs(np.asarray(adapter.flat_hand_pose)).max() > 1e-8:
        raise ValueError("GRAB hands need a MANO model built with flat_hand_mean=True")
    return adapter, name


def load_grab_sequence(
    sequence: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    *,
    mano: ManoLike = None,
    mano_dir: str | os.PathLike[str] | None = None,
    fps: float = DEFAULT_TARGET_FPS,
    crop: Crop = "contact",
    contact_pad_s: float = DEFAULT_CONTACT_PAD_S,
    window: tuple[int, int] | None = None,
    hand_template: HandTemplate = "auto",
    load_table: bool = True,
    side: Literal["right", "left"] = "right",
    contact_hands: Literal["right", "left", "both"] | None = None,
) -> GrabEpisode:
    """Load one GRAB sequence as a :class:`GrabEpisode`.

    Args:
        sequence: path relative to the GRAB root (``"s1/banana_eat_1.npz"``; the suffix is
            optional) or an absolute path inside it.
        root: GRAB root (default ``$EMR_GRAB_DIR``).
        mano: a :class:`extreme_motion_retargeting.human.mano.ManoAdapter` built with ``flat_hand_mean=True`` (used
            as is), or a factory ``template_vertices | None -> ManoAdapter``; default: built
            from ``mano_dir`` / ``$EMR_MANO_DIR`` with the subject template when available.
        fps: target frame rate (frame striding from GRAB's 120 fps).
        crop: ``"contact"`` cuts the clip to GRAB's right-hand contact window plus
            ``contact_pad_s`` seconds on either side; ``"none"`` keeps every frame.
        window: optional ``(start, stop)`` source-frame window applied before the crop.
        hand_template: ``"auto"`` (subject template if present, else the mean shape with a
            warning), ``"subject"`` (required) or ``"mean"``.
        load_table: also load the table mesh and poses.
        side: ``"left"`` loads the left hand mirrored across the world YZ plane
            (:data:`MIRROR_X`): the left MANO hand rebuilt as a right one (mirrored template and
            axis-angles, translation by :func:`mirror_translation_offset`), with the object, the
            table and the contact labels (left and right part ids exchanged) mirrored as well,
            so the episode is an ordinary right-hand episode (``meta["mirrored"] = "x"``).
        contact_hands: hands whose GRAB contact sets the ``"contact"`` crop (default: ``side``;
            ``"both"`` gives the two hands of a bimanual clip the same window).
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    contact_hands = side if contact_hands is None else contact_hands
    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    raw = load_grab_npz(base / rel)
    src_fps = float(raw.get("framerate", GRAB_SOURCE_FPS))
    n_src = int(raw.get("n_frames", len(raw["rhand"]["params"]["transl"])))
    labels = np.asarray(raw["contact"]["object"])
    start, stop = (0, n_src) if window is None else (max(0, int(window[0])), min(n_src, int(window[1])))
    if crop == "contact":
        lab = labels[start:stop]
        frames = {"right": lambda: right_hand_contact(lab), "left": lambda: left_hand_contact(lab),
                  "both": lambda: right_hand_contact(lab) | left_hand_contact(lab)}[contact_hands]().any(axis=1)
        win = contact_window(frames, src_fps, contact_pad_s)
        if win is not None:
            start, stop = start + win[0], start + win[1]
    elif crop != "none":
        raise ValueError(f"crop must be 'contact' or 'none', got {crop!r}")
    idx = resample_indices(n_src, src_fps, fps, start, stop)

    subject = str(raw.get("sbj_id", Path(rel).parent.name))
    mirror = side == "left"
    rhand = raw["lhand" if mirror else "rhand"]
    adapter, template_name = _hand_adapter(mano, mano_dir, base, rhand.get("vtemp"), hand_template, subject, mirror)
    params = rhand["params"]
    obj_rel = str(raw["object"]["object_mesh"])
    meta: dict[str, Any] = {
        "dataset": "grab",
        "sequence": rel,
        "subject": subject,
        "gender": str(raw.get("gender", "")),
        "object": str(raw.get("obj_name", Path(obj_rel).stem)),
        "intent": str(raw.get("motion_intent", "")),
        "source_fps": src_fps,
        "fps": float(fps),
        "stride": int(round(src_fps / fps)),
        "source_num_frames": n_src,
        "source_frames": idx.tolist(),
        "crop": crop,
        "contact_pad_s": float(contact_pad_s) if crop == "contact" else None,
        "window": None if window is None else [int(window[0]), int(window[1])],
        "hand": side,
        "mirrored": "x" if mirror else None,
        "hand_pose": "fullpose",
        "flat_hand_mean": True,
        "hand_template": template_name,
        "object_mesh": obj_rel,
    }
    go = np.asarray(params["global_orient"])[idx]
    pose = np.asarray(params["fullpose"])[idx]
    transl = np.asarray(params["transl"])[idx]
    if mirror:
        go = go * _AA_MIRROR
        pose = (pose.reshape(len(idx), -1, 3) * _AA_MIRROR).reshape(pose.shape)
        tmpl_path, use_subject = _template_choice(base, rhand.get("vtemp"), hand_template)
        tmpl = np.asarray(load_mesh(tmpl_path).vertices) if use_subject else None
        transl = transl @ MIRROR_X + mirror_translation_offset(mano_dir, tmpl, template_name)
    hand = adapter.sequence(
        go,
        pose,
        transl=transl,
        fps=float(fps),
        meta={"dataset": "grab", "sequence": rel, "hand_template": template_name},
    )
    obj = raw["object"]["params"]
    object_mesh = load_mesh(_internal_path(base, obj_rel))
    object_poses = object_poses_from_params(np.asarray(obj["global_orient"])[idx], np.asarray(obj["transl"])[idx])
    contact = labels[idx]
    if mirror:
        object_mesh, object_poses, contact = mirror_mesh(object_mesh), mirror_poses(object_poses), swap_hand_labels(contact)
    episode = GrabEpisode(
        hand=hand,
        object_mesh=object_mesh,
        object_poses=object_poses,
        meta=meta,
        object_contact=contact,
        mano_inputs={"adapter": adapter, "global_orient": go, "hand_pose": pose, "transl": transl},
    )
    if episode.object_contact.shape[1] != len(episode.object_mesh.vertices):
        raise ValueError(f"{rel}: {episode.object_contact.shape[1]} contact labels for "
                         f"{len(episode.object_mesh.vertices)} object vertices ({obj_rel})")
    table = raw.get("table")
    if load_table and isinstance(table, dict) and "table_mesh" in table:
        table_path = _internal_path(base, str(table["table_mesh"]))
        if table_path.is_file():
            tp = table["params"]
            episode.table_mesh = load_mesh(table_path)
            episode.table_poses = object_poses_from_params(np.asarray(tp["global_orient"])[idx],
                                                           np.asarray(tp["transl"])[idx])
            if mirror:
                episode.table_mesh, episode.table_poses = mirror_mesh(episode.table_mesh), mirror_poses(episode.table_poses)
            meta["table_mesh"] = str(table["table_mesh"])
    return episode


# ----------------------------------------------------------------------------------------
# Clip selection and manifests
# ----------------------------------------------------------------------------------------


def sequence_stats(sequence: str, root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Selection statistics of one sequence from GRAB's own contact labels (no MANO needed)."""
    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    raw = load_grab_npz(base / rel, ("sbj_id", "obj_name", "motion_intent", "framerate", "contact"))
    src_fps = float(raw.get("framerate", GRAB_SOURCE_FPS))
    frames = right_hand_contact(raw["contact"]["object"]).any(axis=1)
    win = contact_window(frames, src_fps, 0.0)
    return {
        "sequence": rel,
        "subject": str(raw.get("sbj_id", Path(rel).parent.name)),
        "object": str(raw.get("obj_name", "")),
        "intent": str(raw.get("motion_intent", "")),
        "source_fps": src_fps,
        "num_frames": int(len(frames)),
        "rh_contact_frames": int(frames.sum()),
        "rh_contact_s": float(frames.sum() / src_fps),
        "rh_window_s": 0.0 if win is None else float((win[1] - win[0]) / src_fps),
    }


def _hash_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def select_clips(stats: Sequence[dict[str, Any]], num_clips: int = 100, min_contact_s: float = 1.0) -> list[str]:
    """Deterministic clip selection with object diversity.

    ASSUMPTION (the paper does not say how its 100 GRAB clips were chosen): a sequence is
    eligible when GRAB labels right-hand-object contact on at least ``min_contact_s``
    seconds of frames. Eligible sequences are ranked within their object by the SHA-1 of
    their relative path, and taken round-robin over objects (every object's rank-0 sequence,
    then every object's rank-1 sequence, ...), ties within a round broken by the same hash.
    The order of a sequence only depends on its own path and its object's other sequences,
    so adding subjects keeps the rule well defined.
    """
    eligible = [s for s in stats if s["rh_contact_s"] >= min_contact_s]
    by_object: dict[str, list[dict[str, Any]]] = {}
    for s in eligible:
        by_object.setdefault(s["object"], []).append(s)
    keyed = []
    for group in by_object.values():
        for rank, s in enumerate(sorted(group, key=lambda s: _hash_key(s["sequence"]))):
            keyed.append((rank, _hash_key(s["sequence"]), s["sequence"]))
    return [seq for _, _, seq in sorted(keyed)[: max(0, int(num_clips))]]


def write_manifest(path: str | os.PathLike[str], sequences: Sequence[str], **info: Any) -> Path:
    """Write a clip manifest: relative sequence paths plus JSON-serializable ``info``."""
    seqs = [str(s) for s in sequences]
    bad = [s for s in seqs if Path(s).is_absolute() or s.startswith("..")]
    if bad:
        raise ValueError(f"manifest sequences must be relative to the GRAB root: {bad[:3]}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": "grab", "root_env": GRAB_DIR_ENV, **info, "num_clips": len(seqs), "sequences": seqs}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def read_manifest(path: str | os.PathLike[str]) -> list[str]:
    """Relative sequence paths of a manifest written by :func:`write_manifest`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [str(s) for s in data["sequences"]]


@dataclass(frozen=True)
class SelectionRule:
    """Settings of :func:`select_clips`, stored in the manifest."""

    num_clips: int = 100
    min_contact_s: float = 1.0
    subjects: tuple[str, ...] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": "rh_contact_s >= min_contact_s; round-robin over objects, sha1(path) order",
            "num_clips": self.num_clips,
            "min_contact_s": self.min_contact_s,
            "subjects": None if self.subjects is None else list(self.subjects),
            **self.extra,
        }


def build_manifest(
    path: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    rule: SelectionRule | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[str]:
    """Select clips under ``root`` with ``rule`` and write the manifest to ``path``."""
    rule = rule or SelectionRule()
    seqs = list_sequences(root, rule.subjects)
    stats = []
    for i, s in enumerate(seqs):
        stats.append(sequence_stats(s, root))
        if progress is not None:
            progress(i + 1, len(seqs))
    chosen = select_clips(stats, rule.num_clips, rule.min_contact_s)
    eligible = sum(s["rh_contact_s"] >= rule.min_contact_s for s in stats)
    objects = sorted({s["object"] for s in stats if s["sequence"] in set(chosen)})
    write_manifest(
        path, chosen, selection=rule.to_dict(), num_candidates=len(stats), num_eligible=int(eligible),
        subjects=sorted({s["subject"] for s in stats}), num_objects=len(objects),
        stats={s["sequence"]: {k: v for k, v in s.items() if k != "sequence"} for s in stats if s["sequence"] in chosen},
    )
    return chosen



# ----------------------------------------------------------------------------------------
# Full body (SMPL-X with hands)
# ----------------------------------------------------------------------------------------


def read_grab_body(sequence: str | os.PathLike[str], root: str | os.PathLike[str] | None = None,
                   target_fps: float | None = DEFAULT_TARGET_FPS) -> Any:
    """SMPL-X parameters of a GRAB sequence's full body, with hands.

    GRAB stores ``body.params`` per frame (``transl``, ``global_orient``, ``body_pose``, ``jaw_pose``,
    eye poses, 24 PCA hand components per hand, ``expression``) and the axis-angle ``fullpose``
    ``[T, 165]``, plus the subject's template mesh ``body.vtemp`` (no betas). ``fullpose`` already
    holds the hands in absolute axis-angle: it equals the full pose of the official PCA path
    (``num_pca_comps = n_comps``, ``flat_hand_mean=False``), so it is used with
    ``flat_hand_mean=True`` (``tests/test_human_smplx.py`` pins this when GRAB is available).
    GRAB is z up with the floor at z = 0 (the lowest mesh vertex of standing frames lies 3 to 10 mm
    below it).

    Args:
        sequence: ``"s1/apple_lift"`` (relative to the root) or a path inside the root.
        root: GRAB root (default ``$EMR_GRAB_DIR`` or ``<data>/raw_datasets/dexterous/grab``).
        target_fps: subsample GRAB's 120 fps by an integer stride (None keeps 120 fps).

    Returns:
        :class:`~extreme_motion_retargeting.human.smplx.SMPLXParams`.
    """
    from extreme_motion_retargeting.human.smplx import SMPLXParams

    base = resolve_grab_root(root)
    rel = relative_sequence_path(sequence, base)
    data = load_grab_npz(base / rel, ["body", "gender", "sbj_id", "framerate", "obj_name", "motion_intent"])
    params = data["body"]["params"]
    fps = float(data.get("framerate", GRAB_SOURCE_FPS))
    stride = 1
    if target_fps is not None and target_fps < fps:
        stride = int(round(fps / target_fps))
        if abs(fps / stride - target_fps) > 1e-6:
            raise ValueError(f"cannot subsample {fps} fps to {target_fps} fps by an integer stride")
    vtemp_rel = str(data["body"]["vtemp"]).replace("\\", "/")
    vtemp = np.asarray(load_mesh(_internal_path(base, vtemp_rel)).vertices, dtype=np.float64)
    t = len(params["transl"])
    poses = np.asarray(params["fullpose"], dtype=np.float64).reshape(t, 55, 3)[::stride]
    meta = {"format": "grab", "dataset": "grab", "source": rel, "source_root": "grab", "vtemp": vtemp_rel,
            "subject": str(data.get("sbj_id", rel.split("/")[0])), "object": str(data.get("obj_name", "")),
            "intent": str(data.get("motion_intent", "")), "source_fps": fps, "stride": stride}
    return SMPLXParams(
        poses=poses, trans=np.asarray(params["transl"], dtype=np.float64)[::stride], betas=np.zeros(0),
        gender=str(data.get("gender", "male")), fps=fps / stride, flat_hand_mean=True, v_template=vtemp,
        expression=np.asarray(params["expression"], dtype=np.float64)[::stride] if "expression" in params else None,
        floor_z=0.0, meta=meta)


def load_grab_body(sequence: str | os.PathLike[str], root: str | os.PathLike[str] | None = None,
                   target_fps: float | None = DEFAULT_TARGET_FPS,
                   model_dir: str | os.PathLike[str] | None = None) -> Any:
    """:class:`~extreme_motion_retargeting.human.body.HumanMotion` of a GRAB sequence's body and hands
    (SMPL-X forward kinematics of :func:`read_grab_body`)."""
    from extreme_motion_retargeting.human.smplx import smplx_motion

    return smplx_motion(read_grab_body(sequence, root, target_fps), model_dir)

__all__ = [
    "DEFAULT_CONTACT_PAD_S",
    "DEFAULT_TARGET_FPS",
    "GRAB_DIR_ENV",
    "GRAB_SOURCE_FPS",
    "LEFT_HAND_PART_IDS",
    "MIRROR_X",
    "RIGHT_HAND_PART_IDS",
    "GrabEpisode",
    "SelectionRule",
    "build_manifest",
    "contact_window",
    "left_hand_contact",
    "mirror_mesh",
    "mirror_poses",
    "mirror_translation_offset",
    "swap_hand_labels",
    "list_sequences",
    "load_grab_body",
    "load_grab_npz",
    "load_grab_sequence",
    "load_mesh",
    "object_poses_from_params",
    "read_grab_body",
    "read_manifest",
    "relative_sequence_path",
    "resample_indices",
    "resolve_grab_root",
    "resolved_hand_template",
    "right_hand_contact",
    "select_clips",
    "sequence_stats",
    "write_manifest",
]
