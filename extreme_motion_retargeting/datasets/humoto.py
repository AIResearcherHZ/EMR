"""HUMOTO (Lu et al., 2025; github.com/adobe-research/humoto) to SMPL-X body + MANO hands.

HUMOTO is licensed (Adobe Research License v1.1: research only). Its converted motions are derived
data and are never published. The public subset is 70 sequences, each ``humoto/<name>/<name>.glb``
(Blender glTF export) next to an ``.fbx`` and a thumbnail; ``animations.json`` lists name, script and
scene. The root is ``root`` / ``$EMR_HUMOTO_DIR`` (default ``<data>/raw_datasets/hoi/humoto``).

What the ``.glb`` files hold (checked on all 70 with :mod:`extreme_motion_retargeting.datasets.gltf`):

* one Mixamo character (``mixamorig:*``, 65 joints incl. 4 joints per finger, the 4th the tip end),
  the same rig and mesh in every file, under a node ``Armature`` (scale 0.01: the rig is in cm);
  world Y up, metres, the character faces +z with its left at +x (SMPL-X's canonical axes), the
  floor at y = 0. Its bind pose is a T-pose (arms horizontal, hands flat, palms down).
* one animation per node group: ``Armature|Scene`` (the rig: per-joint rotations, the hips'
  translation; ``Armature``'s own channels are constant) and one per object (``<object>|Scene.001``).
  Keys are baked at 24 fps (key ``k`` at ``k / 24`` s, starting at ``k = 1``) with ``LINEAR``
  interpolation (``STEP`` for constant scales). The paper's capture rate is 30 fps; the export is 24.
* every object is one top-level mesh node with its own TRS animation (scale 1): rigid, no parts,
  no morph targets, no skin. Some clips have several objects (static furniture too: tables, sinks).

The conversion (:func:`convert_humoto`) samples the glTF animation at ``fps`` (default 30, the HOI
clips' rate; glTF's own linear / slerp interpolation between the 24 fps keys) and transfers the rig's
rotations as ``scripts/data/locomotion/100style_to_smplx.py`` does, extended to the fingers:

1. Body shape: 16 SMPL-X betas (neutral model) fitted once to the character's bind-pose limb
   lengths (thigh, shank, upper arm and forearm weighted x30, pelvis -> neck) and its mesh height
   (1.57 m), L2-regularised; joint widths are left out (fitting them made the body too wide and too tall). 10 MANO
   betas fitted to its hand bone lengths (wrist -> finger bases, the three phalanges, distal joint
   -> tip).
2. Rotations: each SMPL-X joint ``j`` takes the world rotation of its Mixamo joint relative to the
   bind pose, ``D(t) = G(t) G_bind^T``, times a rest offset ``O_j`` that turns SMPL-X's rest bone
   onto the Mixamo bind bone (limbs and fingers: smallest rotation; wrists: a Kabsch fit over the
   five finger-base bones, so the palm's roll is matched too; pelvis, spine, neck and collars:
   identity, see ``_BONES``): global
   ``R_j = D_src(j) O_j``, local ``R_parent^T R_j``. The 15 joints per hand come from Mixamo's
   ``Thumb/Index/Middle/Ring/Pinky 1-3`` (``4``, the tip end, is only used for offsets and checks).
   SMPL-X runs with ``flat_hand_mean=True`` (the hand poses are absolute, as ARCTIC's).
3. Root: global orientation ``C R_pelvis`` (``C``: Y up -> Z up); translation puts the centroid of
   the hips, knees, ankles, shoulders, elbows and wrists on the Mixamo joints per frame; then a
   constant per-clip lift so that the median lowest SMPL-X vertex equals the median lowest Mixamo
   vertex (the floor is z = 0).
4. MANO hands, per side: the same rotation transfer onto the MANO kinematic tree (the side's MANO
   model, the fitted betas, ``flat_hand_mean=True``), its canonical frame turned onto the bind-pose
   hand by a Kabsch fit; the translation puts the centroid of the 16 MANO joints on the Mixamo hand
   joints per frame. So the MANO hands sit where the source hands are.
5. Arms: a two-bone IK (:func:`arm_ik`) bends the SMPL-X elbows and swings the arms so that the
   SMPL-X wrists land on the MANO wrists (hand rotations kept) while the hand is near an object:
   body and MANO hands agree there, as GRAB's do. The target blends from the transferred wrist to
   the MANO wrist by a weight that is 1 on frames where a Mixamo hand joint is within
   ``IK_NEAR_M`` of any object (dilated by ``IK_PAD_S``, smoothed); free hands keep the transferred
   arm. The skeletons place their joints differently (Mixamo's shoulders sit ~4 cm further back and
   out than SMPL-X's), so a reaching arm bends or swings by some degrees (``arm_ik`` in the record).
   ``arm_ik_to_mano=False`` skips it.

Objects keep the scene's geometry at real size (scale 1, never rescaled): mesh in its node frame,
poses node-to-world in the Z-up world.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.datasets.gltf import GLBScene, skin_vertices

HUMOTO_ENV = "EMR_HUMOTO_DIR"
HUMOTO_SOURCE_FPS = 24.0
HUMOTO_FPS = 30.0
CONVERTED_SET = "humoto_smplx"  # <data>/datasets/hoi/<set>/<name>.npz
CONVERTER_VERSION = 1
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
MIX = "mixamorig:"

_FINGERS = ("index", "middle", "pinky", "ring", "thumb")  # SMPL-X / MANO order
_MIX_FINGER = {"index": "Index", "middle": "Middle", "pinky": "Pinky", "ring": "Ring", "thumb": "Thumb"}
_SIDE = {"left": "Left", "right": "Right"}
MANO_TIP_VERTS = {"thumb": 744, "index": 320, "middle": 443, "ring": 554, "pinky": 671}

SMPLX_BODY = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
              "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
_BODY_SOURCE = {
    "pelvis": "Hips", "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg", "spine1": "Spine", "left_knee": "LeftLeg",
    "right_knee": "RightLeg", "spine2": "Spine1", "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "spine3": "Spine2", "left_foot": "LeftToeBase", "right_foot": "RightToeBase", "neck": "Neck",
    "left_collar": "LeftShoulder", "right_collar": "RightShoulder", "head": "Head", "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm", "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm",
    "left_wrist": "LeftHand", "right_wrist": "RightHand",
}


def _hand_names(side: str) -> list[str]:
    return [f"{side}_{f}{k}" for f in _FINGERS for k in (1, 2, 3)]


def _mix_finger(side: str, finger: str, k: int) -> str:
    return f"{_SIDE[side]}Hand{_MIX_FINGER[finger]}{k}"


# SMPL-X joint (55 kinematic joints; jaw / eyes follow the head) -> Mixamo joint (without prefix).
SMPLX_SOURCE: dict[str, str] = dict(_BODY_SOURCE)
SMPLX_SOURCE.update({"jaw": "Head", "left_eye_smplhf": "Head", "right_eye_smplhf": "Head"})
for _s in ("left", "right"):
    for _f in _FINGERS:
        for _k in (1, 2, 3):
            SMPLX_SOURCE[f"{_s}_{_f}{_k}"] = _mix_finger(_s, _f, _k)
SMPLX_NAMES: tuple[str, ...] = SMPLX_BODY + ("jaw", "left_eye_smplhf", "right_eye_smplhf") + tuple(
    _hand_names("left")) + tuple(_hand_names("right"))

# Rest-offset bones: SMPL-X joint -> [(SMPL-X child point, Mixamo child joint), ...]. Points are SMPL-X
# joint names or fingertip names "<side>_<finger>_tip" (smplx's fingertip vertices). Only the limbs,
# wrists and fingers: the pelvis, spine, neck and collars keep the identity offset (both rest poses
# stand upright facing +z; their short bones end at joints the two skeletons place differently:
# aligning the collar bones dropped the SMPL-X shoulders by ~8 cm, Mixamo's shoulder joints sitting
# at the top and back of the shoulder).
_BONES: dict[str, list[tuple[str, str]]] = {
    "left_hip": [("left_knee", "LeftLeg")], "right_hip": [("right_knee", "RightLeg")],
    "left_knee": [("left_ankle", "LeftFoot")], "right_knee": [("right_ankle", "RightFoot")],
    "left_ankle": [("left_foot", "LeftToeBase")], "right_ankle": [("right_foot", "RightToeBase")],
    "left_shoulder": [("left_elbow", "LeftForeArm")], "right_shoulder": [("right_elbow", "RightForeArm")],
    "left_elbow": [("left_wrist", "LeftHand")], "right_elbow": [("right_wrist", "RightHand")],
}
for _s in ("left", "right"):
    _BONES[f"{_s}_wrist"] = [(f"{_s}_{f}1", _mix_finger(_s, f, 1)) for f in _FINGERS]
    for _f in _FINGERS:
        for _k in (1, 2):
            _BONES[f"{_s}_{_f}{_k}"] = [(f"{_s}_{_f}{_k + 1}", _mix_finger(_s, _f, _k + 1))]
        _BONES[f"{_s}_{_f}3"] = [(f"{_s}_{_f}_tip", _mix_finger(_s, _f, 4))]

# Compared by position (error report): no spine joints and no collars (their SMPL-X and Mixamo
# locations differ by definition). The neck, head and pelvis are reported but not used for the root
# translation (Mixamo's Head joint sits at the skull base, ~8 cm below SMPL-X's head joint).
BODY_PAIRS = ("pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot",
              "right_foot", "neck", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist")
ROOT_PAIRS = ("left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_shoulder",
              "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
# Lengths the SMPL-X betas are fitted to (weight): limbs (the arm bones weigh most: they place the
# hands, and longer SMPL-X arms would have to bend to reach the source hands) and, with STATURE_WEIGHT, the bind-pose mesh height. No joint widths: Mixamo's hip and
# shoulder joints sit wider than SMPL-X's, and fitting them gave a too wide SMPL-X body.
LIMBS = (("left_hip", "left_knee", 1.0), ("right_hip", "right_knee", 1.0), ("left_knee", "left_ankle", 1.0),
         ("right_knee", "right_ankle", 1.0), ("left_shoulder", "left_elbow", 30.0), ("right_shoulder", "right_elbow", 30.0),
         ("left_elbow", "left_wrist", 30.0), ("right_elbow", "right_wrist", 30.0), ("pelvis", "neck", 1.0))
STATURE_WEIGHT = 10.0
BETA_REG = 1e-3
IK_NEAR_M = 0.03  # hand joint centres to object vertices: about a finger's half-thickness plus 1-2 cm
IK_PAD_S = 0.5


def resolve_humoto_root(root: str | os.PathLike[str] | None = None) -> Path:
    """HUMOTO root (the repository clone: ``humoto/<name>/<name>.glb``, ``animations.json``)."""
    from extreme_motion_retargeting.paths import DATA_DIR, RAW_DATASETS

    if root is not None:
        path = Path(root)
    elif os.environ.get(HUMOTO_ENV):
        path = Path(os.environ[HUMOTO_ENV])
    else:
        path = DATA_DIR / RAW_DATASETS / "hoi" / "humoto"
    if not (path / "humoto").is_dir():
        raise FileNotFoundError(f"HUMOTO directory not found: {path.name}. Pass root or set ${HUMOTO_ENV} (default "
                                "<data root>/raw_datasets/hoi/humoto) to a clone of github.com/adobe-research/humoto.")
    return path


def converted_dir(out_dir: str | os.PathLike[str] | None = None) -> Path:
    """Folder of the converted clips: ``<data>/datasets/hoi/humoto_smplx`` unless given."""
    from extreme_motion_retargeting.paths import DATA_DIR, DATASETS

    return Path(out_dir) if out_dir is not None else DATA_DIR / DATASETS / "hoi" / CONVERTED_SET


def list_sequences(root: str | os.PathLike[str] | None = None) -> list[str]:
    """Names of the HUMOTO sequences (folders with their ``.glb``) under the HUMOTO root."""
    base = resolve_humoto_root(root) / "humoto"
    return sorted(p.name for p in base.iterdir() if (p / f"{p.name}.glb").is_file())


def glb_path(name: str, root: str | os.PathLike[str] | None = None) -> Path:
    """Path of a HUMOTO sequence's ``.glb`` file; FileNotFoundError when it is missing."""
    path = resolve_humoto_root(root) / "humoto" / name / f"{name}.glb"
    if not path.is_file():
        raise FileNotFoundError(f"HUMOTO sequence not found: {name}")
    return path


# ------------------------------------------------------------------------------------ reading
@dataclass
class MixamoClip:
    """A HUMOTO sequence sampled at ``fps``: Mixamo joints and objects in the glTF world (Y up, m)."""

    name: str
    fps: float
    times: np.ndarray  # [T] s
    joint_names: list[str]  # without the prefix
    joint_global: np.ndarray  # [T, J, 4, 4] (rotation part orthonormal)
    joint_bind: np.ndarray  # [J, 4, 4] bind pose (rotation part orthonormal)
    objects: list[dict[str, Any]] = field(default_factory=list)  # name, vertices, faces, poses [T, 4, 4]
    scene: GLBScene | None = field(default=None, repr=False)
    globals_all: np.ndarray | None = field(default=None, repr=False)  # [T, N, 4, 4] every node

    def index(self, joint: str) -> int:
        return self.joint_names.index(joint)

    def positions(self) -> np.ndarray:
        return self.joint_global[:, :, :3, 3]

    def bind_positions(self) -> dict[str, np.ndarray]:
        return {n: self.joint_bind[i, :3, 3] for i, n in enumerate(self.joint_names)}


def _orthonormal(M: np.ndarray) -> np.ndarray:
    """Rotation part of transforms ``[..., 4, 4]`` with the scale divided out."""
    out = np.array(M, dtype=np.float64)
    out[..., :3, :3] = out[..., :3, :3] / np.linalg.norm(out[..., :3, :3], axis=-2, keepdims=True)
    return out


def read_humoto(name: str, root: str | os.PathLike[str] | None = None, fps: float = HUMOTO_FPS) -> MixamoClip:
    """Sample a HUMOTO sequence at ``fps`` from its first to its last key (module docstring)."""
    sc = GLBScene.load(glb_path(name, root))
    keys = sc.key_times()
    times = np.arange(keys[0], keys[-1] + 1e-9, 1.0 / float(fps))
    G = sc.global_transforms(times)
    skin = sc.skin(0)
    joint_nodes = [int(j) for j in skin["joints"]]
    names = [sc.names[j].removeprefix(MIX) for j in joint_nodes]
    bind = _orthonormal(np.linalg.inv(skin["inverse_bind"]))
    objects = []
    for i in sc.mesh_nodes():
        node = sc.gltf["nodes"][i]
        if "skin" in node:
            continue
        m = sc.mesh(node["mesh"])
        P = G[:, i]
        scale = np.linalg.norm(P[:, :3, :3], axis=1)  # [T, 3]
        if np.ptp(scale, axis=0).max() > 1e-6:
            raise ValueError(f"{name}: object {sc.names[i]} changes scale over time")
        objects.append({"name": sc.names[i], "vertices": m["vertices"] * scale[0], "faces": m["faces"],
                        "poses": _orthonormal(P)})
    return MixamoClip(name, float(fps), times, names, _orthonormal(G[:, joint_nodes]), bind, objects, sc, G)


def source_hand_vertices(clip: MixamoClip, side: str, frames: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """``([T, V, 3] world vertices (Y up), [F, 3] faces)`` of the character's hand on ``side``: the
    body-mesh vertices whose largest skin weight is on the hand or a finger joint."""
    sc = clip.scene
    node = next(i for i in sc.mesh_nodes() if "skin" in sc.gltf["nodes"][i]
                and len(sc.mesh(sc.gltf["nodes"][i]["mesh"])["vertices"]) > 5000)
    mesh = sc.mesh(sc.gltf["nodes"][node]["mesh"])
    skin = sc.skin(sc.gltf["nodes"][node]["skin"])
    jn = [sc.names[j].removeprefix(MIX) for j in skin["joints"]]
    hand = {k for k, n in enumerate(jn) if n.startswith(f"{_SIDE[side]}Hand")}
    dom = mesh["joints"][np.arange(len(mesh["joints"])), np.argmax(mesh["weights"], axis=1)]
    sel = np.flatnonzero(np.isin(dom, list(hand)))
    remap = -np.ones(len(mesh["vertices"]), np.int64)
    remap[sel] = np.arange(len(sel))
    f = remap[mesh["faces"]]
    faces = f[(f >= 0).all(1)]
    G = clip.globals_all if frames is None else clip.globals_all[frames]
    return skin_vertices(mesh, skin, G, sel), faces


# ------------------------------------------------------------------------------------ geometry
def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction ``a`` onto direction ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    return Rotation.from_rotvec(v / np.linalg.norm(v) * np.arctan2(np.linalg.norm(v), c)).as_matrix()


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimising ``sum |R a_i - b_i|^2`` over rows ``a``, ``b`` ``[n, 3]`` (no centring)."""
    H = np.asarray(a).T @ np.asarray(b)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def _offset(x_dirs: list[np.ndarray], m_dirs: list[np.ndarray]) -> np.ndarray:
    if len(x_dirs) == 1:
        return min_rotation(x_dirs[0], m_dirs[0])
    a = np.stack([d / np.linalg.norm(d) for d in x_dirs])
    b = np.stack([d / np.linalg.norm(d) for d in m_dirs])
    return kabsch(a, b)


# ------------------------------------------------------------------------------------ SMPL-X
def _smplx_layer(body_models: Any = None, betas: np.ndarray | None = None, batch_size: int = 1) -> Any:
    import smplx
    import torch

    from extreme_motion_retargeting.paths import default_body_models_dir

    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float64)).reshape(1, -1)}
    return smplx.create(str(Path(body_models) if body_models is not None else default_body_models_dir()),
                        model_type="smplx", gender="neutral", use_pca=False, num_betas=16, flat_hand_mean=True,
                        batch_size=batch_size, dtype=torch.float64, **kw)


def _smplx_points(out: Any) -> dict[str, Any]:
    """Named points of an smplx output: the 55 joints and the fingertips ``<side>_<finger>_tip``."""
    from smplx.joint_names import JOINT_NAMES

    j = out.joints
    pts = {n: j[:, i] for i, n in enumerate(SMPLX_NAMES)}
    for s in ("left", "right"):
        for f in _FINGERS:
            pts[f"{s}_{f}_tip"] = j[:, JOINT_NAMES.index(f"{s}_{f}")]
    return pts


def fit_smplx_betas(bind: dict[str, np.ndarray], stature: float, body_models: Any = None,
                    reg: float = BETA_REG) -> tuple[np.ndarray, dict]:
    """16 neutral SMPL-X betas whose rest limb lengths and mesh height (``stature``, m) match the
    character's bind pose."""
    import torch

    bm = _smplx_layer(body_models)
    target = torch.tensor([np.linalg.norm(bind[_BODY_SOURCE[a]] - bind[_BODY_SOURCE[b]]) for a, b, _ in LIMBS]
                          + [float(stature)], dtype=torch.float64)
    weight = torch.tensor([w for _, _, w in LIMBS] + [STATURE_WEIGHT], dtype=torch.float64)
    betas = torch.zeros(1, 16, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([betas], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def lengths(b: Any) -> Any:
        out = bm(betas=b)
        p = _smplx_points(out)
        v = out.vertices[0, :, 1]
        return torch.stack([torch.linalg.norm(p[a][0] - p[c][0]) for a, c, _ in LIMBS] + [v.max() - v.min()])

    def closure() -> Any:
        opt.zero_grad()
        loss = (weight * (lengths(betas) - target) ** 2).sum() + reg * (betas ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        after, before = lengths(betas), lengths(torch.zeros(1, 16, dtype=torch.float64))
    report = {f"{a}-{c}": {"mixamo_m": round(float(t), 4), "smplx_m": round(float(x), 4), "beta0_m": round(float(y), 4)}
              for (a, c), t, x, y in zip([l[:2] for l in LIMBS] + [("stature", "")], target, after, before,
                                         strict=True)}
    return betas.detach().numpy()[0], report


def smplx_rest_points(betas: np.ndarray, body_models: Any = None) -> dict[str, np.ndarray]:
    import torch

    with torch.no_grad():
        p = _smplx_points(_smplx_layer(body_models, betas)())
    return {k: v[0].numpy() for k, v in p.items()}


def smplx_offsets(rest_x: dict[str, np.ndarray], bind: dict[str, np.ndarray]) -> np.ndarray:
    """``[55, 3, 3]`` rest offsets ``O_j`` (module docstring); identity for joints without bones."""
    out = np.repeat(np.eye(3)[None], len(SMPLX_NAMES), axis=0)
    for j, bones in _BONES.items():
        src = SMPLX_SOURCE[j]
        out[SMPLX_NAMES.index(j)] = _offset([rest_x[c] - rest_x[j] for c, _ in bones],
                                            [bind[m] - bind[src] for _, m in bones])
    return out


def _smplx_parents() -> np.ndarray:
    from extreme_motion_retargeting.human.smplx import SMPLX_JOINT_NAMES

    assert tuple(SMPLX_JOINT_NAMES) == SMPLX_NAMES
    layer = _smplx_layer()
    return layer.parents.numpy().astype(np.int64)


def transfer(clip: MixamoClip, names: tuple[str, ...] | list[str], sources: dict[str, str], offsets: np.ndarray,
             parents: np.ndarray, base: np.ndarray | None = None, return_global: bool = False) -> Any:
    """``[T, J, 3]`` axis-angle local rotations: ``R_j = D_src(j) O_j`` (glTF world), local
    ``R_parent^T R_j``, root ``C R_root``; ``base`` ``[3, 3]`` (MANO: canonical frame -> bind hand)
    is applied on the right of every global rotation. ``return_global`` also returns the global
    rotations ``[T, J, 3, 3]`` in the Z-up world."""
    T = len(clip.times)
    bind = clip.joint_bind[:, :3, :3]
    Rg = np.zeros((T, len(names), 3, 3))
    B = np.eye(3) if base is None else base
    for k, n in enumerate(names):
        m = clip.index(sources[n])
        D = clip.joint_global[:, m, :3, :3] @ bind[m].T
        Rg[:, k] = Y_UP_TO_Z_UP @ D @ offsets[k] @ B
    aa = _local_axis_angle(Rg, parents)
    return (aa, Rg) if return_global else aa


def _local_axis_angle(Rg: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Global rotations ``[T, J, 3, 3]`` (Z-up world) -> local axis-angle ``[T, J, 3]``."""
    local = np.zeros_like(Rg)
    for k in range(Rg.shape[1]):
        p = int(parents[k])
        local[:, k] = Rg[:, k] if p < 0 else np.swapaxes(Rg[:, p], -1, -2) @ Rg[:, k]
    T, J = Rg.shape[:2]
    return Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(T, J, 3)


def _rodrigues(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def arm_ik(Rg: np.ndarray, pts: dict[str, np.ndarray], targets: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Two-bone IK of the SMPL-X arms onto wrist targets ``{side: [T, 3]}`` (Z-up world).

    Per frame and side: the elbow bends about the arm plane's normal until shoulder -> wrist has the
    target's length (clipped to the reachable range), then the whole arm swings about the shoulder
    (smallest rotation) onto the target. The wrists keep their global rotation; the shoulder
    positions do not move. Returns the new global rotations and the per-side angle changes (deg)."""
    R = Rg.copy()
    idx = {n: i for i, n in enumerate(SMPLX_NAMES)}
    info = {}
    for side, W_t in targets.items():
        S, E, W = pts[f"{side}_shoulder"], pts[f"{side}_elbow"], pts[f"{side}_wrist"]
        a = np.linalg.norm(E - S, axis=1)
        b = np.linalg.norm(W - E, axis=1)
        d = np.clip(np.linalg.norm(W_t - S, axis=1), np.abs(a - b) + 1e-4, a + b - 1e-4)
        u, v = S - E, W - E
        theta = np.arccos(np.clip(np.sum(u * v, 1) / (a * b), -1.0, 1.0))
        theta_t = np.arccos(np.clip((a ** 2 + b ** 2 - d ** 2) / (2 * a * b), -1.0, 1.0))
        # Bend axis: the arm plane's normal, blended towards SMPL-X's own elbow flexion axis (the
        # elbow's rest y axis: -y left, +y right, bending the forearm forward) as the arm straightens,
        # so a straight arm bends forward instead of along a noisy plane.
        nat = R[:, idx[f"{side}_elbow"]] @ np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
        plane = np.cross(v, u) / (a * b)[:, None]  # |plane| = sin(theta)
        n = plane + 0.3 * nat
        n = n / np.linalg.norm(n, axis=1, keepdims=True)
        phi = theta - theta_t  # rotating v about n by +phi bends the elbow by about phi
        for _ in range(6):  # secant-free fixed point on the reached length
            W1 = E + np.einsum("tij,tj->ti", _rodrigues(n, phi), v)
            got = np.arccos(np.clip(np.sum(u * (W1 - E), 1) / (a * b), -1.0, 1.0))
            phi = phi + (got - theta_t)
        M_el = _rodrigues(n, phi)
        W1 = E + np.einsum("tij,tj->ti", M_el, v)
        swing = np.stack([min_rotation(W1[t] - S[t], W_t[t] - S[t]) for t in range(len(S))])
        i_sh, i_el = idx[f"{side}_shoulder"], idx[f"{side}_elbow"]
        R[:, i_sh] = swing @ R[:, i_sh]
        R[:, i_el] = swing @ M_el @ R[:, i_el]
        info[side] = {"elbow_change_deg_p95": round(float(np.degrees(np.percentile(np.abs(theta - theta_t), 95))), 1),
                      "length_err_mm_max": round(float(1e3 * np.abs(np.linalg.norm(W1 - S, axis=1) - d).max()), 2),
                      "swing_deg_p95": round(float(np.degrees(np.percentile(
                          Rotation.from_matrix(swing).magnitude(), 95))), 1),
                      "unreachable_frames": int(np.sum(np.linalg.norm(W_t - S, axis=1) > a + b - 1e-4))}
    return R, info


def _smplx_forward(betas: np.ndarray, poses: np.ndarray, trans: np.ndarray, body_models: Any = None,
                   batch: int = 256, vertices: bool = False) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    import torch

    T = len(poses)
    pts: dict[str, list[np.ndarray]] = {}
    low = []
    layer = _smplx_layer(body_models, betas, batch_size=batch)
    with torch.no_grad():
        for s in range(0, T, batch):
            n = min(batch, T - s)
            P = np.zeros((batch, 55, 3))
            P[:n] = poses[s:s + n]
            tr = np.zeros((batch, 3))
            tr[:n] = trans[s:s + n]
            def t(x: Any) -> Any:
                return torch.as_tensor(np.ascontiguousarray(x))

            out = layer(global_orient=t(P[:, 0]), body_pose=t(P[:, 1:22].reshape(batch, 63)),
                        jaw_pose=t(P[:, 22]), leye_pose=t(P[:, 23]), reye_pose=t(P[:, 24]),
                        left_hand_pose=t(P[:, 25:40].reshape(batch, 45)),
                        right_hand_pose=t(P[:, 40:55].reshape(batch, 45)), transl=t(tr))
            for k, v in _smplx_points(out).items():
                pts.setdefault(k, []).append(v[:n].numpy())
            if vertices:
                low.append(out.vertices[:n, :, 2].min(dim=1).values.numpy())
    return {k: np.concatenate(v) for k, v in pts.items()}, (np.concatenate(low) if vertices else None)


# ------------------------------------------------------------------------------------ MANO
MANO_JOINTS = ("wrist",) + tuple(f"{f}{k}" for f in _FINGERS for k in (1, 2, 3))
MANO_PARENTS = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14], np.int64)


def _mano_layer(side: str, betas: np.ndarray | None = None, mano_dir: Any = None) -> Any:
    import smplx
    import torch

    from extreme_motion_retargeting.human.mano import resolve_mano_path

    path = resolve_mano_path(mano_dir)
    model = path if side == "right" else path.with_name("MANO_LEFT.pkl")
    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float64)).reshape(1, -1)}
    return smplx.MANO(model_path=str(model), is_rhand=side == "right", use_pca=False, flat_hand_mean=True,
                      dtype=torch.float64, **kw)


def _mano_points(out: Any) -> dict[str, Any]:
    pts = {n: out.joints[:, i] for i, n in enumerate(MANO_JOINTS)}
    for f, v in MANO_TIP_VERTS.items():
        pts[f"{f}_tip"] = out.vertices[:, v]
    return pts


def _mano_bones(side: str) -> list[tuple[str, str, str, str]]:
    """(MANO a, MANO b, Mixamo a, Mixamo b) hand bones."""
    out = []
    for f in _FINGERS:
        out.append(("wrist", f"{f}1", f"{_SIDE[side]}Hand", _mix_finger(side, f, 1)))
        for k in (1, 2):
            out.append((f"{f}{k}", f"{f}{k + 1}", _mix_finger(side, f, k), _mix_finger(side, f, k + 1)))
        out.append((f"{f}3", f"{f}_tip", _mix_finger(side, f, 3), _mix_finger(side, f, 4)))
    return out


def fit_mano_betas(bind: dict[str, np.ndarray], side: str = "right", mano_dir: Any = None,
                   reg: float = 1e-3) -> tuple[np.ndarray, dict]:
    """10 MANO betas whose rest bone lengths match the character's bind-pose hand."""
    import torch

    layer = _mano_layer(side, mano_dir=mano_dir)
    bones = _mano_bones(side)
    target = torch.tensor([np.linalg.norm(bind[c] - bind[d]) for _, _, c, d in bones], dtype=torch.float64)
    betas = torch.zeros(1, 10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([betas], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def lengths(b: Any) -> Any:
        p = _mano_points(layer(betas=b))
        return torch.stack([torch.linalg.norm(p[a][0] - p[c][0]) for a, c, _, _ in bones])

    def closure() -> Any:
        opt.zero_grad()
        loss = ((lengths(betas) - target) ** 2).sum() + reg * (betas ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        after, before = lengths(betas), lengths(torch.zeros(1, 10, dtype=torch.float64))
    err = (after - target).abs().numpy()
    report = {"bone_abs_err_mean_mm": round(float(1e3 * err.mean()), 2), "bone_abs_err_max_mm": round(float(1e3 * err.max()), 2),
              "bone_abs_err_beta0_mean_mm": round(float(1e3 * (before - target).abs().mean()), 2),
              "wrist_to_middle_tip_mixamo_m": round(float(np.linalg.norm(bind[_mix_finger(side, "middle", 4)]
                                                                        - bind[f"{_SIDE[side]}Hand"])), 4)}
    return betas.detach().numpy()[0], report


def mano_hand(clip: MixamoClip, side: str, betas: np.ndarray, mano_dir: Any = None) -> tuple[dict[str, np.ndarray], dict]:
    """MANO parameters of one hand in the Z-up world (``rot``, ``pose`` (absolute, flat_hand_mean=True),
    ``trans``, ``shape``) and the fit errors to the Mixamo hand (module docstring, step 4)."""
    import torch

    layer = _mano_layer(side, betas, mano_dir)
    with torch.no_grad():
        rest = {k: v[0].numpy() for k, v in _mano_points(layer()).items()}
    bind = clip.bind_positions()
    src = {"wrist": f"{_SIDE[side]}Hand"}
    src.update({f"{f}{k}": _mix_finger(side, f, k) for f in _FINGERS for k in (1, 2, 3)})
    tips = {f"{f}_tip": _mix_finger(side, f, 4) for f in _FINGERS}
    pts = [n for n in MANO_JOINTS[1:]] + list(tips)
    allsrc = {**src, **tips}
    # Canonical MANO frame -> bind-pose hand (Kabsch on the joints relative to the wrist).
    Q = kabsch(np.stack([rest[p] - rest["wrist"] for p in pts]),
               np.stack([bind[allsrc[p]] - bind[src["wrist"]] for p in pts]))
    child: dict[str, list[str]] = {"wrist": [f"{f}1" for f in _FINGERS]}
    for f in _FINGERS:
        child[f"{f}1"], child[f"{f}2"], child[f"{f}3"] = [f"{f}2"], [f"{f}3"], [f"{f}_tip"]
    offsets = np.repeat(np.eye(3)[None], len(MANO_JOINTS), axis=0)
    for k, j in enumerate(MANO_JOINTS):
        offsets[k] = _offset([Q @ (rest[c] - rest[j]) for c in child[j]],
                             [bind[allsrc[c]] - bind[src[j]] for c in child[j]])
    aa = transfer(clip, MANO_JOINTS, src, offsets, MANO_PARENTS, base=Q)
    T = len(aa)
    with torch.no_grad():
        out = layer(global_orient=torch.as_tensor(aa[:, 0]), hand_pose=torch.as_tensor(aa[:, 1:].reshape(T, 45)),
                    betas=torch.as_tensor(np.repeat(np.asarray(betas, np.float64)[None], T, 0)))
        p = {k: v.numpy() for k, v in _mano_points(out).items()}
    mix = clip.positions() @ Y_UP_TO_Z_UP.T
    names = list(MANO_JOINTS)
    J = np.stack([p[n] for n in names], 1)
    M = np.stack([mix[:, clip.index(src[n])] for n in names], 1)
    trans = (M - J).mean(1)
    err = np.linalg.norm(J + trans[:, None] - M, axis=-1)
    tip_err = np.stack([np.linalg.norm(p[t] + trans - mix[:, clip.index(m)], axis=-1) for t, m in tips.items()], 1)
    report = {"joint_err_mean_mm": float(1e3 * err.mean()), "joint_err_p95_mm": float(1e3 * np.percentile(err, 95)),
              "wrist_err_mean_mm": float(1e3 * err[:, 0].mean()), "tip_err_mean_mm": float(1e3 * tip_err.mean()),
              "tip_err_p95_mm": float(1e3 * np.percentile(tip_err, 95))}
    params = {"rot": aa[:, 0], "pose": aa[:, 1:].reshape(T, 45), "trans": trans,
              "shape": np.asarray(betas, np.float64), "wrist": J[:, 0] + trans}
    return params, report


# ------------------------------------------------------------------------------------ conversion
def _body_mesh_node(sc: GLBScene) -> int:
    return next(i for i in sc.mesh_nodes() if "skin" in sc.gltf["nodes"][i]
                and len(sc.mesh(sc.gltf["nodes"][i]["mesh"])["vertices"]) > 5000)


def _bind_stature(clip: MixamoClip) -> float:
    """Height (m) of the character's body mesh in the bind pose (its stored positions: metres, Y up)."""
    sc = clip.scene
    v = sc.mesh(sc.gltf["nodes"][_body_mesh_node(sc)]["mesh"])["vertices"]
    return float(np.ptp(v[:, 1]))


def character_fit(clip: MixamoClip, body_models: Any = None, mano_dir: Any = None) -> dict[str, Any]:
    """Betas and offsets of the (single) HUMOTO character, from one clip's bind pose."""
    bind = clip.bind_positions()
    betas, limb = fit_smplx_betas(bind, _bind_stature(clip), body_models)
    rest_x = smplx_rest_points(betas, body_models)
    mano_betas, mano_rep = fit_mano_betas(bind, "right", mano_dir)
    return {"betas": betas, "limb_fit": limb, "offsets": smplx_offsets(rest_x, bind), "mano_betas": mano_betas,
            "mano_fit": mano_rep}


def _near_weight(clip: MixamoClip, side: str, fps: float) -> np.ndarray:
    """``[T]`` arm-IK weight of a hand: 1 where a Mixamo hand joint is within ``IK_NEAR_M`` of an
    object's vertices (any object, static ones too), dilated by ``IK_PAD_S``, smoothed (sigma
    ``IK_PAD_S / 3``) and clipped to ``[0, 1]``."""
    from scipy.ndimage import binary_dilation, gaussian_filter1d
    from scipy.spatial import cKDTree

    idx = [k for k, n in enumerate(clip.joint_names) if n.startswith(f"{_SIDE[side]}Hand")]
    J = clip.positions()[:, idx]  # glTF world, as the objects' poses
    near = np.zeros(len(J), bool)
    for o in clip.objects:
        tree = cKDTree(o["vertices"])
        P = o["poses"]
        local = np.einsum("tji,tkj->tki", P[:, :3, :3], J - P[:, None, :3, 3])
        d = tree.query(local.reshape(-1, 3), distance_upper_bound=IK_NEAR_M)[0].reshape(len(J), -1)
        near |= d.min(1) <= IK_NEAR_M
    pad = round(IK_PAD_S * fps)
    if pad and near.any():
        near = binary_dilation(near, iterations=pad)
    return np.clip(gaussian_filter1d(near.astype(np.float64), IK_PAD_S * fps / 3.0, mode="nearest"), 0.0, 1.0) \
        if near.any() else np.zeros(len(J))


def convert_humoto(name: str, root: Any = None, fps: float = HUMOTO_FPS, body_models: Any = None,
                   mano_dir: Any = None, character: dict[str, Any] | None = None, ground: bool = True,
                   arm_ik_to_mano: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """One sequence -> ``(npz arrays, report)`` (module docstring)."""
    clip = read_humoto(name, root, fps)
    ch = character or character_fit(clip, body_models, mano_dir)
    parents = _smplx_parents()
    aa, Rg = transfer(clip, SMPLX_NAMES, SMPLX_SOURCE, ch["offsets"], parents, return_global=True)
    T = len(aa)
    mix = clip.positions() @ Y_UP_TO_Z_UP.T

    def mixamo(n: str) -> np.ndarray:
        return mix[:, clip.index(SMPLX_SOURCE[n])]

    pts0, _ = _smplx_forward(ch["betas"], aa, np.zeros((T, 3)), body_models)
    trans = np.stack([mixamo(n) - pts0[n] for n in ROOT_PAIRS], 1).mean(1)
    pts, low = _smplx_forward(ch["betas"], aa, trans, body_models, vertices=True)
    # Mixamo lowest vertex per frame (the floor is y = 0 in the glTF world).
    sc = clip.scene
    node = next(i for i in sc.mesh_nodes() if "skin" in sc.gltf["nodes"][i]
                and len(sc.mesh(sc.gltf["nodes"][i]["mesh"])["vertices"]) > 5000)
    mesh = sc.mesh(sc.gltf["nodes"][node]["mesh"])
    feet = np.flatnonzero(mesh["vertices"][:, 1] < 0.25)  # bind pose: legs below 25 cm
    mix_low = skin_vertices(mesh, sc.skin(sc.gltf["nodes"][node]["skin"]), clip.globals_all, feet)[..., 1].min(1)
    dz = float(np.median(mix_low) - np.median(low)) if ground else 0.0
    trans[:, 2] += dz
    pts = {k: v + np.array([0.0, 0.0, dz]) for k, v in pts.items()}
    hands, hand_rep = {}, {}
    for s in ("right", "left"):
        hands[s], hand_rep[s] = mano_hand(clip, s, ch["mano_betas"], mano_dir)
    pre_wrist = {s: float(1e3 * np.linalg.norm(hands[s]["wrist"] - pts[f"{s}_wrist"], axis=-1).mean())
                 for s in ("right", "left")}
    ik_info: dict[str, Any] = {}
    if arm_ik_to_mano:
        w = {s: _near_weight(clip, s, fps) for s in ("right", "left")}
        targets = {s: pts[f"{s}_wrist"] + w[s][:, None] * (hands[s]["wrist"] - pts[f"{s}_wrist"]) for s in w}
        Rg, ik_info = arm_ik(Rg, pts, targets)
        for s, ws in w.items():
            ik_info[s]["weight_mean"] = round(float(ws.mean()), 3)
            ik_info[s]["near_frames"] = int((ws >= 0.999).sum())
        aa = _local_axis_angle(Rg, parents)
    pts, low = _smplx_forward(ch["betas"], aa, trans, body_models, vertices=True)
    err = np.linalg.norm(np.stack([pts[n] for n in BODY_PAIRS], 1) - np.stack([mixamo(n) for n in BODY_PAIRS], 1),
                         axis=-1)
    tips = {f"{s}_{f}_tip": _mix_finger(s, f, 4) for s in ("left", "right") for f in _FINGERS}
    tip_err = np.stack([np.linalg.norm(pts[t] - mix[:, clip.index(m)], axis=-1) for t, m in tips.items()], 1)
    hand_rel = []
    for s in ("left", "right"):
        w, mw = pts[f"{s}_wrist"], mixamo(f"{s}_wrist")
        for n in _hand_names(s) + [f"{s}_{f}_tip" for f in _FINGERS]:
            m = mix[:, clip.index(tips[n])] if n.endswith("_tip") else mixamo(n)
            hand_rel.append(np.linalg.norm((pts[n] - w) - (m - mw), axis=-1))
    hand_rel = np.stack(hand_rel, 1)
    for s in ("right", "left"):
        hand_rep[s]["mano_vs_smplx_wrist_mean_mm_before_ik"] = pre_wrist[s]
        hand_rep[s]["mano_vs_smplx_wrist_mean_mm"] = float(1e3 * np.linalg.norm(hands[s]["wrist"] - pts[f"{s}_wrist"],
                                                                                  axis=-1).mean())
    C4 = np.eye(4)
    C4[:3, :3] = Y_UP_TO_Z_UP
    objs = clip.objects
    data = {
        "poses": aa.astype(np.float64), "trans": trans, "betas": ch["betas"], "gender": np.str_("neutral"),
        "flat_hand_mean": np.bool_(True), "fps": np.float64(fps), "source_fps": np.float64(HUMOTO_SOURCE_FPS),
        "times": clip.times, "floor_z": np.float64(0.0), "ground_offset_z": np.float64(dz),
        "mixamo_joints": mix, "mixamo_joint_names": np.array(clip.joint_names),
        "object_names": np.array([o["name"] for o in objs]),
        "object_vertices": np.concatenate([o["vertices"] for o in objs]) if objs else np.zeros((0, 3)),
        "object_faces": np.concatenate([o["faces"] for o in objs]) if objs else np.zeros((0, 3), np.int64),
        "object_vertex_offsets": np.cumsum([0] + [len(o["vertices"]) for o in objs]),
        "object_face_offsets": np.cumsum([0] + [len(o["faces"]) for o in objs]),
        "object_poses": (np.stack([C4 @ o["poses"] for o in objs], 1) if objs else np.zeros((T, 0, 4, 4))),
        "mano_betas": ch["mano_betas"],
    }
    for s in ("right", "left"):
        for k in ("rot", "pose", "trans"):
            data[f"mano_{s}_{k}"] = hands[s][k]
    def r1(x: Any) -> float:
        return round(float(x), 1)

    report = {
        "clip": name, "frames": T, "fps": fps, "duration_s": round(float(clip.times[-1] - clip.times[0]), 3),
        "objects": [o["name"] for o in objs], "ground_offset_z_m": round(dz, 4),
        "body_joint_err_mean_mm": r1(1e3 * err.mean()), "body_joint_err_p95_mm": r1(1e3 * np.percentile(err, 95)),
        "body_joint_err_by_joint_mm": {n: r1(1e3 * err[:, k].mean()) for k, n in enumerate(BODY_PAIRS)},
        "smplx_fingertip_err_mean_mm": r1(1e3 * tip_err.mean()),
        "smplx_fingertip_err_p95_mm": r1(1e3 * np.percentile(tip_err, 95)),
        "smplx_hand_err_wrist_relative_mean_mm": r1(1e3 * hand_rel.mean()),
        "smplx_hand_err_wrist_relative_p95_mm": r1(1e3 * np.percentile(hand_rel, 95)),
        "lowest_vertex_mm": {"smplx_p5_p50": [r1(x) for x in 1e3 * np.percentile(low, [5, 50])],
                             "mixamo_p5_p50": [r1(x) for x in 1e3 * np.percentile(mix_low, [5, 50])]},
        "arm_ik": ik_info,
        "mano": {s: {k: r1(v) for k, v in r.items()} for s, r in hand_rep.items()},
    }
    return data, report


def converter_meta(fps: float, root: Path, character: dict[str, Any]) -> dict[str, Any]:
    return {"tool": "scripts/data/hoi/humoto_to_smplx.py", "version": CONVERTER_VERSION, "fps": float(fps),
            "source_fps": HUMOTO_SOURCE_FPS, "body_model": "SMPL-X neutral, 16 betas, flat_hand_mean=True",
            "hand_model": "MANO (side models), 10 betas, flat_hand_mean=True", "source_root": "raw_datasets/hoi/humoto",
            "limb_fit": character["limb_fit"], "mano_fit": character["mano_fit"]}


def save_converted(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> None:
    """Write a converted sequence (arrays + JSON ``meta``) to ``path`` atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **data, meta=np.str_(json.dumps(meta, sort_keys=True)))
    os.replace(tmp, path)


__all__ = ["CONVERTED_SET", "HUMOTO_ENV", "HUMOTO_FPS", "HUMOTO_SOURCE_FPS", "MixamoClip", "character_fit",
           "convert_humoto", "converted_dir", "glb_path", "list_sequences", "read_humoto", "resolve_humoto_root",
           "save_converted", "source_hand_vertices"]
