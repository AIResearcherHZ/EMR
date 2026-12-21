"""HUMOTO (Lu et al., 2025; github.com/adobe-research/humoto) to SMPL-X body + MANO hands."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from emr.datasets.gltf import GLBScene, skin_vertices

HUMOTO_ENV, HUMOTO_SOURCE_FPS, HUMOTO_FPS, CONVERTED_SET, CONVERTER_VERSION, MIX = (
    "EMR_HUMOTO_DIR",
    24.0,
    30.0,
    "humoto_smplx",
    1,
    "mixamorig:",
)
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
HUMOTO_SUPPORT_PAT = re.compile(
    r"(sit|seat|sitting|sofa|couch|bench|bed|lie|lying|recline|squat|kneel|crouch|lean|"
    r"stair|climb|ladder|ramp|slope|under_the_table|on_the_floor|stand_on|step_stool)",
    re.I,
)
_FINGERS = ("index", "middle", "pinky", "ring", "thumb")
_MIX_FINGER, _SIDE = {f: f.capitalize() for f in _FINGERS}, {"left": "Left", "right": "Right"}
MANO_TIP_VERTS = {"thumb": 744, "index": 320, "middle": 443, "ring": 554, "pinky": 671}
SMPLX_BODY = (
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
_BODY_SOURCE = dict(
    zip(
        SMPLX_BODY,
        (
            "Hips",
            "LeftUpLeg",
            "RightUpLeg",
            "Spine",
            "LeftLeg",
            "RightLeg",
            "Spine1",
            "LeftFoot",
            "RightFoot",
            "Spine2",
            "LeftToeBase",
            "RightToeBase",
            "Neck",
            "LeftShoulder",
            "RightShoulder",
            "Head",
            "LeftArm",
            "RightArm",
            "LeftForeArm",
            "RightForeArm",
            "LeftHand",
            "RightHand",
        ),
        strict=True,
    )
)


def _hand_names(side: str) -> list[str]:
    return [f"{side}_{f}{k}" for f in _FINGERS for k in (1, 2, 3)]


def _mix_finger(side: str, finger: str, k: int) -> str:
    return f"{_SIDE[side]}Hand{_MIX_FINGER[finger]}{k}"


SMPLX_SOURCE: dict[str, str] = {
    **_BODY_SOURCE,
    "jaw": "Head",
    "left_eye_smplhf": "Head",
    "right_eye_smplhf": "Head",
    **{f"{s}_{f}{k}": _mix_finger(s, f, k) for s in ("left", "right") for f in _FINGERS for k in (1, 2, 3)},
}
SMPLX_NAMES: tuple[str, ...] = (
    SMPLX_BODY
    + ("jaw", "left_eye_smplhf", "right_eye_smplhf")
    + tuple(_hand_names("left"))
    + tuple(_hand_names("right"))
)
_BONES: dict[str, list[tuple[str, str]]] = {
    p: [(c, _BODY_SOURCE[c])]
    for p, c in (
        ("left_hip", "left_knee"),
        ("right_hip", "right_knee"),
        ("left_knee", "left_ankle"),
        ("right_knee", "right_ankle"),
        ("left_ankle", "left_foot"),
        ("right_ankle", "right_foot"),
        ("left_shoulder", "left_elbow"),
        ("right_shoulder", "right_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_elbow", "right_wrist"),
    )
}
for _s in ("left", "right"):
    _BONES[f"{_s}_wrist"] = [(f"{_s}_{f}1", _mix_finger(_s, f, 1)) for f in _FINGERS]
    for _f in _FINGERS:
        _BONES[f"{_s}_{_f}1"], _BONES[f"{_s}_{_f}2"], _BONES[f"{_s}_{_f}3"] = (
            [(f"{_s}_{_f}2", _mix_finger(_s, _f, 2))],
            [(f"{_s}_{_f}3", _mix_finger(_s, _f, 3))],
            [(f"{_s}_{_f}_tip", _mix_finger(_s, _f, 4))],
        )

BODY_PAIRS = (
    "pelvis",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
    "neck",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
ROOT_PAIRS = (
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
LIMBS = (
    ("left_hip", "left_knee", 1.0),
    ("right_hip", "right_knee", 1.0),
    ("left_knee", "left_ankle", 1.0),
    ("right_knee", "right_ankle", 1.0),
    ("left_shoulder", "left_elbow", 30.0),
    ("right_shoulder", "right_elbow", 30.0),
    ("left_elbow", "left_wrist", 30.0),
    ("right_elbow", "right_wrist", 30.0),
    ("pelvis", "neck", 1.0),
)
STATURE_WEIGHT, BETA_REG, IK_NEAR_M, IK_PAD_S = 10.0, 1e-3, 0.03, 0.5
MANO_JOINTS = ("wrist",) + tuple(f"{f}{k}" for f in _FINGERS for k in (1, 2, 3))
MANO_PARENTS = np.array([-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14], np.int64)


def resolve_humoto_root(root: str | os.PathLike[str] | None = None) -> Path:
    """HUMOTO root (the repository clone: ``humoto/<name>/<name>.glb``, ``animations.json``)."""
    from emr.paths import DATA_DIR, RAW_DATASETS

    path = (
        Path(root)
        if root is not None
        else (
            Path(os.environ[HUMOTO_ENV]) if os.environ.get(HUMOTO_ENV) else DATA_DIR / RAW_DATASETS / "hoi" / "humoto"
        )
    )
    if not (path / "humoto").is_dir():
        raise FileNotFoundError(f"HUMOTO directory not found: {path.name}. Pass root or set ${HUMOTO_ENV}.")
    return path


def converted_dir(out_dir: str | os.PathLike[str] | None = None) -> Path:
    """Folder of the converted clips: ``<data>/datasets/hoi/humoto_smplx`` unless given."""
    from emr.paths import DATA_DIR, DATASETS

    return Path(out_dir) if out_dir is not None else DATA_DIR / DATASETS / "hoi" / CONVERTED_SET


def list_sequences(root: str | os.PathLike[str] | None = None) -> list[str]:
    """Names of the HUMOTO sequences (folders with their ``.glb``) under the HUMOTO root."""
    return sorted(p.name for p in (resolve_humoto_root(root) / "humoto").iterdir() if (p / f"{p.name}.glb").is_file())


def glb_path(name: str, root: str | os.PathLike[str] | None = None) -> Path:
    """Path of a HUMOTO sequence's ``.glb`` file; FileNotFoundError when it is missing."""
    path = resolve_humoto_root(root) / "humoto" / name / f"{name}.glb"
    if not path.is_file():
        raise FileNotFoundError(f"HUMOTO sequence not found: {name}")
    return path


@dataclass
class MixamoClip:
    """A HUMOTO sequence sampled at ``fps``: Mixamo joints and objects in the glTF world (Y up, m)."""

    name: str
    fps: float
    times: np.ndarray
    joint_names: list[str]
    joint_global: np.ndarray
    joint_bind: np.ndarray
    objects: list[dict[str, Any]] = field(default_factory=list)
    scene: GLBScene | None = field(default=None, repr=False)
    globals_all: np.ndarray | None = field(default=None, repr=False)

    def index(self, joint: str) -> int:
        return self.joint_names.index(joint)

    def positions(self) -> np.ndarray:
        return self.joint_global[:, :, :3, 3]

    def bind_positions(self) -> dict[str, np.ndarray]:
        return {n: self.joint_bind[i, :3, 3] for i, n in enumerate(self.joint_names)}


def _orthonormal(M: np.ndarray) -> np.ndarray:
    out = np.array(M, dtype=np.float64)
    out[..., :3, :3] /= np.linalg.norm(out[..., :3, :3], axis=-2, keepdims=True)
    return out


def read_humoto(name: str, root: str | os.PathLike[str] | None = None, fps: float = HUMOTO_FPS) -> MixamoClip:
    """Sample a HUMOTO sequence at ``fps`` from its first to its last key (module docstring)."""
    sc = GLBScene.load(glb_path(name, root))
    keys = sc.key_times()
    times = np.arange(keys[0], keys[-1] + 1e-9, 1.0 / float(fps))
    G, skin, objects = sc.global_transforms(times), sc.skin(0), []
    joint_nodes = [int(j) for j in skin["joints"]]
    for i in sc.mesh_nodes():
        if "skin" not in (node := sc.gltf["nodes"][i]):
            m, P = sc.mesh(node["mesh"]), G[:, i]
            scale = np.linalg.norm(P[:, :3, :3], axis=1)
            if np.ptp(scale, axis=0).max() > 1e-6:
                raise ValueError(f"{name}: object {sc.names[i]} changes scale over time")
            objects.append(
                {
                    "name": sc.names[i],
                    "vertices": m["vertices"] * scale[0],
                    "faces": m["faces"],
                    "poses": _orthonormal(P),
                }
            )
    return MixamoClip(
        name,
        float(fps),
        times,
        [sc.names[j].removeprefix(MIX) for j in joint_nodes],
        _orthonormal(G[:, joint_nodes]),
        _orthonormal(np.linalg.inv(skin["inverse_bind"])),
        objects,
        sc,
        G,
    )


def _body_mesh_node(sc: GLBScene) -> int:
    return next(
        i
        for i in sc.mesh_nodes()
        if "skin" in sc.gltf["nodes"][i] and len(sc.mesh(sc.gltf["nodes"][i]["mesh"])["vertices"]) > 5000
    )


def source_hand_vertices(
    clip: MixamoClip, side: str, frames: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """``([T, V, 3] world vertices (Y up), [F, 3] faces)`` of the character's hand on ``side``: the body-mesh vertices
    whose largest skin weight is on the hand or a finger joint.
    """
    sc = clip.scene
    assert sc is not None and clip.globals_all is not None
    nd = sc.gltf["nodes"][_body_mesh_node(sc)]
    mesh, skin = sc.mesh(nd["mesh"]), sc.skin(nd["skin"])
    hand = {k for k, j in enumerate(skin["joints"]) if sc.names[j].removeprefix(MIX).startswith(f"{_SIDE[side]}Hand")}
    sel = np.flatnonzero(
        np.isin(mesh["joints"][np.arange(len(mesh["joints"])), np.argmax(mesh["weights"], axis=1)], list(hand))
    )
    remap = -np.ones(len(mesh["vertices"]), np.int64)
    remap[sel] = np.arange(len(sel))
    f = remap[mesh["faces"]]
    return skin_vertices(mesh, skin, clip.globals_all if frames is None else clip.globals_all[frames], sel), f[
        (f >= 0).all(1)
    ]


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction ``a`` onto direction ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    return (
        np.eye(3) if (nv := np.linalg.norm(v)) < 1e-12 else Rotation.from_rotvec(v / nv * np.arctan2(nv, c)).as_matrix()
    )


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation ``R`` minimising ``sum |R a_i - b_i|^2`` over rows ``a``, ``b`` ``[n, 3]`` (no centring)."""
    U, _, Vt = np.linalg.svd(np.asarray(a).T @ np.asarray(b))
    return Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def _offset(x_dirs: list[np.ndarray], m_dirs: list[np.ndarray]) -> np.ndarray:
    return (
        min_rotation(x_dirs[0], m_dirs[0])
        if len(x_dirs) == 1
        else kabsch(
            np.stack([d / np.linalg.norm(d) for d in x_dirs]), np.stack([d / np.linalg.norm(d) for d in m_dirs])
        )
    )


def _smplx_layer(body_models: Any = None, betas: np.ndarray | None = None, batch_size: int = 1) -> Any:
    import smplx
    import torch

    from emr.paths import default_body_models_dir

    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float64)).reshape(1, -1)}
    return smplx.create(
        str(Path(body_models) if body_models is not None else default_body_models_dir()),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        num_betas=16,
        flat_hand_mean=True,
        batch_size=batch_size,
        dtype=torch.float64,
        **kw,
    )


def _smplx_points(out: Any) -> dict[str, Any]:
    from smplx.joint_names import JOINT_NAMES

    j = out.joints
    return {
        **{n: j[:, i] for i, n in enumerate(SMPLX_NAMES)},
        **{f"{s}_{f}_tip": j[:, JOINT_NAMES.index(f"{s}_{f}")] for s in ("left", "right") for f in _FINGERS},
    }


def _fit_betas(n_betas: int, target: Any, weight: Any, reg: float, lengths_fn: Any) -> tuple[np.ndarray, Any, Any]:
    import torch

    betas = torch.zeros(1, n_betas, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([betas], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> Any:
        opt.zero_grad()
        loss = (weight * (lengths_fn(betas) - target) ** 2).sum() + reg * (betas**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return betas.detach().numpy()[0], lengths_fn(betas), lengths_fn(torch.zeros(1, n_betas, dtype=torch.float64))


def fit_smplx_betas(
    bind: dict[str, np.ndarray], stature: float, body_models: Any = None, reg: float = BETA_REG
) -> tuple[np.ndarray, dict]:
    """16 neutral SMPL-X betas whose rest limb lengths and mesh height (``stature``, m) match the character's bind
    pose."""
    import torch

    bm = _smplx_layer(body_models)
    target = torch.tensor(
        [np.linalg.norm(bind[_BODY_SOURCE[a]] - bind[_BODY_SOURCE[b]]) for a, b, _ in LIMBS] + [float(stature)],
        dtype=torch.float64,
    )
    weight = torch.tensor([w for _, _, w in LIMBS] + [STATURE_WEIGHT], dtype=torch.float64)

    def lengths(b: Any) -> Any:
        out = bm(betas=b)
        p, v = _smplx_points(out), out.vertices[0, :, 1]
        return torch.stack([torch.linalg.norm(p[a][0] - p[c][0]) for a, c, _ in LIMBS] + [v.max() - v.min()])

    betas, after, before = _fit_betas(16, target, weight, reg, lengths)
    return betas, {
        f"{a}-{c}": {"mixamo_m": round(float(t), 4), "smplx_m": round(float(x), 4), "beta0_m": round(float(y), 4)}
        for (a, c), t, x, y in zip(
            [(a, c) for a, c, _ in LIMBS] + [("stature", "")], target, after, before, strict=True
        )
    }


def smplx_rest_points(betas: np.ndarray, body_models: Any = None) -> dict[str, np.ndarray]:
    import torch

    with torch.no_grad():
        return {k: v[0].numpy() for k, v in _smplx_points(_smplx_layer(body_models, betas)()).items()}


def smplx_offsets(rest_x: dict[str, np.ndarray], bind: dict[str, np.ndarray]) -> np.ndarray:
    """``[55, 3, 3]`` rest offsets ``O_j`` (module docstring); identity for joints without bones."""
    out = np.repeat(np.eye(3)[None], len(SMPLX_NAMES), axis=0)
    for j, bones in _BONES.items():
        out[SMPLX_NAMES.index(j)] = _offset(
            [rest_x[c] - rest_x[j] for c, _ in bones], [bind[m] - bind[SMPLX_SOURCE[j]] for _, m in bones]
        )
    return out


def _local_axis_angle(Rg: np.ndarray, parents: np.ndarray) -> np.ndarray:
    local = np.stack(
        [
            Rg[:, k] if int(parents[k]) < 0 else np.swapaxes(Rg[:, int(parents[k])], -1, -2) @ Rg[:, k]
            for k in range(Rg.shape[1])
        ],
        axis=1,
    )
    return Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(*Rg.shape[:2], 3)


def transfer(
    clip: MixamoClip,
    names: tuple[str, ...] | list[str],
    sources: dict[str, str],
    offsets: np.ndarray,
    parents: np.ndarray,
    base: np.ndarray | None = None,
    return_global: bool = False,
) -> Any:
    """``[T, J, 3]`` axis-angle local rotations: ``R_j = D_src(j) O_j`` (glTF world), local ``R_parent^T R_j``, root ``C
    R_root``; ``base`` ``[3, 3]`` (MANO: canonical frame -> bind hand) is applied on the right of every global rotation.
    ``return_global`` also returns the global rotations ``[T, J, 3, 3]`` in the Z-up world.
    """
    bind, B = clip.joint_bind[:, :3, :3], (np.eye(3) if base is None else base)
    Rg = np.stack(
        [
            Y_UP_TO_Z_UP
            @ (clip.joint_global[:, clip.index(sources[n]), :3, :3] @ bind[clip.index(sources[n])].T)
            @ offsets[k]
            @ B
            for k, n in enumerate(names)
        ],
        axis=1,
    )
    aa = _local_axis_angle(Rg, parents)
    return (aa, Rg) if return_global else aa


def arm_ik(Rg: np.ndarray, pts: dict[str, np.ndarray], targets: dict[str, np.ndarray]) -> tuple[np.ndarray, dict]:
    """Two-bone IK of the SMPL-X arms onto wrist targets ``{side: [T, 3]}`` (Z-up world)."""
    R, idx, info = Rg.copy(), {n: i for i, n in enumerate(SMPLX_NAMES)}, {}
    for side, W_t in targets.items():
        S, E, W = pts[f"{side}_shoulder"], pts[f"{side}_elbow"], pts[f"{side}_wrist"]
        a, b = np.linalg.norm(E - S, axis=1), np.linalg.norm(W - E, axis=1)
        d, u, v = np.clip(np.linalg.norm(W_t - S, axis=1), np.abs(a - b) + 1e-4, a + b - 1e-4), S - E, W - E
        theta, theta_t = (
            np.arccos(np.clip(np.sum(u * v, 1) / (a * b), -1.0, 1.0)),
            np.arccos(np.clip((a**2 + b**2 - d**2) / (2 * a * b), -1.0, 1.0)),
        )
        n = np.cross(v, u) / (a * b)[:, None] + 0.3 * (
            R[:, idx[f"{side}_elbow"]] @ np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
        )
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        phi = theta - theta_t
        for _ in range(6):
            W1 = E + np.einsum("tij,tj->ti", Rotation.from_rotvec(n * phi[:, None]).as_matrix(), v)
            phi = phi + (np.arccos(np.clip(np.sum(u * (W1 - E), 1) / (a * b), -1.0, 1.0)) - theta_t)
        M_el = Rotation.from_rotvec(n * phi[:, None]).as_matrix()
        W1 = E + np.einsum("tij,tj->ti", M_el, v)
        swing = np.stack([min_rotation(W1[t] - S[t], W_t[t] - S[t]) for t in range(len(S))])
        i_sh, i_el = idx[f"{side}_shoulder"], idx[f"{side}_elbow"]
        R[:, i_sh], R[:, i_el] = swing @ R[:, i_sh], swing @ M_el @ R[:, i_el]
        info[side] = {
            "elbow_change_deg_p95": round(float(np.degrees(np.percentile(np.abs(theta - theta_t), 95))), 1),
            "length_err_mm_max": round(float(1e3 * np.abs(np.linalg.norm(W1 - S, axis=1) - d).max()), 2),
            "swing_deg_p95": round(float(np.degrees(np.percentile(Rotation.from_matrix(swing).magnitude(), 95))), 1),
            "unreachable_frames": int(np.sum(np.linalg.norm(W_t - S, axis=1) > a + b - 1e-4)),
        }
    return R, info


def _smplx_forward(
    betas: np.ndarray,
    poses: np.ndarray,
    trans: np.ndarray,
    body_models: Any = None,
    batch: int = 256,
    vertices: bool = False,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    import torch

    T, pts, low, layer = len(poses), {}, [], _smplx_layer(body_models, betas, batch_size=batch)
    as_t = lambda x: torch.as_tensor(np.ascontiguousarray(x))  # noqa: E731
    with torch.no_grad():
        for s in range(0, T, batch):
            n, P, tr = min(batch, T - s), np.zeros((batch, 55, 3)), np.zeros((batch, 3))
            P[:n], tr[:n] = poses[s : s + n], trans[s : s + n]
            out = layer(
                global_orient=as_t(P[:, 0]),
                body_pose=as_t(P[:, 1:22].reshape(batch, 63)),
                jaw_pose=as_t(P[:, 22]),
                leye_pose=as_t(P[:, 23]),
                reye_pose=as_t(P[:, 24]),
                left_hand_pose=as_t(P[:, 25:40].reshape(batch, 45)),
                right_hand_pose=as_t(P[:, 40:55].reshape(batch, 45)),
                transl=as_t(tr),
            )
            for k, v in _smplx_points(out).items():
                pts.setdefault(k, []).append(v[:n].numpy())
            if vertices:
                low.append(out.vertices[:n, :, 2].min(dim=1).values.numpy())
    return {k: np.concatenate(v) for k, v in pts.items()}, (np.concatenate(low) if vertices else None)


def _mano_layer(side: str, betas: np.ndarray | None = None, mano_dir: Any = None) -> Any:
    import smplx
    import torch

    from emr.human.mano import resolve_mano_path

    path = resolve_mano_path(mano_dir)
    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float64)).reshape(1, -1)}
    return smplx.MANO(
        model_path=str(path if side == "right" else path.with_name("MANO_LEFT.pkl")),
        is_rhand=side == "right",
        use_pca=False,
        flat_hand_mean=True,
        dtype=torch.float64,
        **kw,
    )


def _mano_points(out: Any) -> dict[str, Any]:
    return {
        **{n: out.joints[:, i] for i, n in enumerate(MANO_JOINTS)},
        **{f"{f}_tip": out.vertices[:, v] for f, v in MANO_TIP_VERTS.items()},
    }


def fit_mano_betas(
    bind: dict[str, np.ndarray], side: str = "right", mano_dir: Any = None, reg: float = 1e-3
) -> tuple[np.ndarray, dict]:
    """10 MANO betas whose rest bone lengths match the character's bind-pose hand."""
    import torch

    layer = _mano_layer(side, mano_dir=mano_dir)
    bones = [
        x
        for f in _FINGERS
        for x in (
            ("wrist", f"{f}1", f"{_SIDE[side]}Hand", _mix_finger(side, f, 1)),
            (f"{f}1", f"{f}2", _mix_finger(side, f, 1), _mix_finger(side, f, 2)),
            (f"{f}2", f"{f}3", _mix_finger(side, f, 2), _mix_finger(side, f, 3)),
            (f"{f}3", f"{f}_tip", _mix_finger(side, f, 3), _mix_finger(side, f, 4)),
        )
    ]
    target = torch.tensor([np.linalg.norm(bind[c] - bind[d]) for _, _, c, d in bones], dtype=torch.float64)
    betas, after, before = _fit_betas(
        10,
        target,
        1.0,
        reg,
        lambda b: torch.stack(
            [torch.linalg.norm((p := _mano_points(layer(betas=b)))[a][0] - p[c][0]) for a, c, _, _ in bones]
        ),
    )
    err = (after - target).abs().numpy()
    return betas, {
        "bone_abs_err_mean_mm": round(float(1e3 * err.mean()), 2),
        "bone_abs_err_max_mm": round(float(1e3 * err.max()), 2),
        "bone_abs_err_beta0_mean_mm": round(float(1e3 * (before - target).abs().mean()), 2),
        "wrist_to_middle_tip_mixamo_m": round(
            float(np.linalg.norm(bind[_mix_finger(side, "middle", 4)] - bind[f"{_SIDE[side]}Hand"])), 4
        ),
    }


def mano_hand(
    clip: MixamoClip, side: str, betas: np.ndarray, mano_dir: Any = None
) -> tuple[dict[str, np.ndarray], dict]:
    """MANO parameters of one hand in the Z-up world (``rot``, ``pose`` (absolute, flat_hand_mean=True), ``trans``,
    ``shape``) and the fit errors to the Mixamo hand (module docstring, step 4).
    """
    import torch

    layer, bind = _mano_layer(side, betas, mano_dir), clip.bind_positions()
    with torch.no_grad():
        rest = {k: v[0].numpy() for k, v in _mano_points(layer()).items()}
    src, tips = (
        {"wrist": f"{_SIDE[side]}Hand", **{f"{f}{k}": _mix_finger(side, f, k) for f in _FINGERS for k in (1, 2, 3)}},
        {f"{f}_tip": _mix_finger(side, f, 4) for f in _FINGERS},
    )
    pts, allsrc = list(MANO_JOINTS[1:]) + list(tips), {**src, **tips}
    Q = kabsch(
        np.stack([rest[p] - rest["wrist"] for p in pts]), np.stack([bind[allsrc[p]] - bind[src["wrist"]] for p in pts])
    )
    child = {
        "wrist": [f"{f}1" for f in _FINGERS],
        **{f"{f}1": [f"{f}2"] for f in _FINGERS},
        **{f"{f}2": [f"{f}3"] for f in _FINGERS},
        **{f"{f}3": [f"{f}_tip"] for f in _FINGERS},
    }
    aa = transfer(
        clip,
        MANO_JOINTS,
        src,
        np.stack(
            [
                _offset([Q @ (rest[c] - rest[j]) for c in child[j]], [bind[allsrc[c]] - bind[src[j]] for c in child[j]])
                for j in MANO_JOINTS
            ]
        ),
        MANO_PARENTS,
        base=Q,
    )
    T = len(aa)
    with torch.no_grad():
        p = {
            k: v.numpy()
            for k, v in _mano_points(
                layer(
                    global_orient=torch.as_tensor(aa[:, 0]),
                    hand_pose=torch.as_tensor(aa[:, 1:].reshape(T, 45)),
                    betas=torch.as_tensor(np.repeat(np.asarray(betas, np.float64)[None], T, 0)),
                )
            ).items()
        }
    mix = clip.positions() @ Y_UP_TO_Z_UP.T
    J, M = np.stack([p[n] for n in MANO_JOINTS], 1), np.stack([mix[:, clip.index(src[n])] for n in MANO_JOINTS], 1)
    trans = (M - J).mean(1)
    err, tip_err = (
        np.linalg.norm(J + trans[:, None] - M, axis=-1),
        np.stack([np.linalg.norm(p[t] + trans - mix[:, clip.index(m)], axis=-1) for t, m in tips.items()], 1),
    )
    return {
        "rot": aa[:, 0],
        "pose": aa[:, 1:].reshape(T, 45),
        "trans": trans,
        "shape": np.asarray(betas, np.float64),
        "wrist": J[:, 0] + trans,
    }, {
        "joint_err_mean_mm": float(1e3 * err.mean()),
        "joint_err_p95_mm": float(1e3 * np.percentile(err, 95)),
        "wrist_err_mean_mm": float(1e3 * err[:, 0].mean()),
        "tip_err_mean_mm": float(1e3 * tip_err.mean()),
        "tip_err_p95_mm": float(1e3 * np.percentile(tip_err, 95)),
    }


def character_fit(clip: MixamoClip, body_models: Any = None, mano_dir: Any = None) -> dict[str, Any]:
    """Betas and offsets of the (single) HUMOTO character, from one clip's bind pose."""
    sc, bind = clip.scene, clip.bind_positions()
    assert sc is not None
    betas, limb = fit_smplx_betas(
        bind, float(np.ptp(sc.mesh(sc.gltf["nodes"][_body_mesh_node(sc)]["mesh"])["vertices"][:, 1])), body_models
    )
    mano_betas, mano_rep = fit_mano_betas(bind, "right", mano_dir)
    return {
        "betas": betas,
        "limb_fit": limb,
        "offsets": smplx_offsets(smplx_rest_points(betas, body_models), bind),
        "mano_betas": mano_betas,
        "mano_fit": mano_rep,
    }


def _near_weight(clip: MixamoClip, side: str, fps: float) -> np.ndarray:
    from scipy.ndimage import binary_dilation, gaussian_filter1d
    from scipy.spatial import KDTree

    J = clip.positions()[:, [k for k, n in enumerate(clip.joint_names) if n.startswith(f"{_SIDE[side]}Hand")]]
    near = np.zeros(len(J), bool)
    for o in clip.objects:
        P = o["poses"]
        near |= (
            KDTree(o["vertices"])
            .query(
                np.einsum("tji,tkj->tki", P[:, :3, :3], J - P[:, None, :3, 3]).reshape(-1, 3),
                distance_upper_bound=IK_NEAR_M,
            )[0]
            .reshape(len(J), -1)
            .min(1)
            <= IK_NEAR_M
        )
    if (pad := round(IK_PAD_S * fps)) and near.any():
        near = binary_dilation(near, iterations=pad)
    return (
        np.clip(gaussian_filter1d(near.astype(np.float64), IK_PAD_S * fps / 3.0, mode="nearest"), 0.0, 1.0)
        if near.any()
        else np.zeros(len(J))
    )


def convert_humoto(
    name: str,
    root: Any = None,
    fps: float = HUMOTO_FPS,
    body_models: Any = None,
    mano_dir: Any = None,
    character: dict[str, Any] | None = None,
    ground: bool = True,
    arm_ik_to_mano: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One sequence -> ``(npz arrays, report)`` (module docstring)."""
    clip = read_humoto(name, root, fps)
    ch, parents = (
        character or character_fit(clip, body_models, mano_dir),
        _smplx_layer().parents.numpy().astype(np.int64),
    )
    aa, Rg = transfer(clip, SMPLX_NAMES, SMPLX_SOURCE, ch["offsets"], parents, return_global=True)
    T, mix = len(aa), clip.positions() @ Y_UP_TO_Z_UP.T
    mixamo, r1 = lambda n: mix[:, clip.index(SMPLX_SOURCE[n])], lambda x: round(float(x), 1)
    pts0, _ = _smplx_forward(ch["betas"], aa, np.zeros((T, 3)), body_models)
    trans = np.stack([mixamo(n) - pts0[n] for n in ROOT_PAIRS], 1).mean(1)
    pts, low = _smplx_forward(ch["betas"], aa, trans, body_models, vertices=True)
    sc = clip.scene
    assert sc is not None and clip.globals_all is not None and low is not None
    nd = sc.gltf["nodes"][_body_mesh_node(sc)]
    mesh = sc.mesh(nd["mesh"])
    mix_low = skin_vertices(mesh, sc.skin(nd["skin"]), clip.globals_all, np.flatnonzero(mesh["vertices"][:, 1] < 0.25))[
        ..., 1
    ].min(1)
    dz = float(np.median(mix_low) - np.median(low)) if ground else 0.0
    trans[:, 2] += dz
    pts = {k: v + np.array([0.0, 0.0, dz]) for k, v in pts.items()}
    hands, hand_rep = {}, {}
    for s in ("right", "left"):
        hands[s], hand_rep[s] = mano_hand(clip, s, ch["mano_betas"], mano_dir)
    pre_wrist, ik_info = (
        {
            s: float(1e3 * np.linalg.norm(hands[s]["wrist"] - pts[f"{s}_wrist"], axis=-1).mean())
            for s in ("right", "left")
        },
        {},
    )
    if arm_ik_to_mano:
        w = {s: _near_weight(clip, s, fps) for s in ("right", "left")}
        Rg, ik_info = arm_ik(
            Rg, pts, {s: pts[f"{s}_wrist"] + w[s][:, None] * (hands[s]["wrist"] - pts[f"{s}_wrist"]) for s in w}
        )
        for s, ws in w.items():
            ik_info[s]["weight_mean"], ik_info[s]["near_frames"] = round(float(ws.mean()), 3), int((ws >= 0.999).sum())
        aa = _local_axis_angle(Rg, parents)
    pts, low = _smplx_forward(ch["betas"], aa, trans, body_models, vertices=True)
    assert low is not None
    err = np.linalg.norm(
        np.stack([pts[n] for n in BODY_PAIRS], 1) - np.stack([mixamo(n) for n in BODY_PAIRS], 1), axis=-1
    )
    tips = {f"{s}_{f}_tip": _mix_finger(s, f, 4) for s in ("left", "right") for f in _FINGERS}
    tip_err = np.stack([np.linalg.norm(pts[t] - mix[:, clip.index(m)], axis=-1) for t, m in tips.items()], 1)
    hand_rel_arr = np.stack(
        [
            np.linalg.norm(
                (pts[n] - pts[f"{s}_wrist"])
                - ((mix[:, clip.index(tips[n])] if n.endswith("_tip") else mixamo(n)) - mixamo(f"{s}_wrist")),
                axis=-1,
            )
            for s in ("left", "right")
            for n in _hand_names(s) + [f"{s}_{f}_tip" for f in _FINGERS]
        ],
        1,
    )
    for s in ("right", "left"):
        hand_rep[s].update(
            mano_vs_smplx_wrist_mean_mm_before_ik=pre_wrist[s],
            mano_vs_smplx_wrist_mean_mm=float(
                1e3 * np.linalg.norm(hands[s]["wrist"] - pts[f"{s}_wrist"], axis=-1).mean()
            ),
        )
    C4, objs = np.eye(4), clip.objects
    C4[:3, :3] = Y_UP_TO_Z_UP
    data: dict[str, Any] = {
        "poses": aa.astype(np.float64),
        "trans": trans,
        "betas": ch["betas"],
        "gender": np.str_("neutral"),
        "flat_hand_mean": np.bool_(True),
        "fps": np.float64(fps),
        "source_fps": np.float64(HUMOTO_SOURCE_FPS),
        "times": clip.times,
        "floor_z": np.float64(0.0),
        "ground_offset_z": np.float64(dz),
        "mixamo_joints": mix,
        "mixamo_joint_names": np.array(clip.joint_names),
        "object_names": np.array([o["name"] for o in objs]),
        "object_vertices": np.concatenate([o["vertices"] for o in objs]) if objs else np.zeros((0, 3)),
        "object_faces": np.concatenate([o["faces"] for o in objs]) if objs else np.zeros((0, 3), np.int64),
        "object_vertex_offsets": np.cumsum([0] + [len(o["vertices"]) for o in objs]),
        "object_face_offsets": np.cumsum([0] + [len(o["faces"]) for o in objs]),
        "object_poses": np.stack([C4 @ o["poses"] for o in objs], 1) if objs else np.zeros((T, 0, 4, 4)),
        "mano_betas": ch["mano_betas"],
        **{f"mano_{s}_{k}": hands[s][k] for s in ("right", "left") for k in ("rot", "pose", "trans")},
    }
    report = {
        "clip": name,
        "frames": T,
        "fps": fps,
        "duration_s": round(float(clip.times[-1] - clip.times[0]), 3),
        "objects": [o["name"] for o in objs],
        "ground_offset_z_m": round(dz, 4),
        "body_joint_err_mean_mm": r1(1e3 * err.mean()),
        "body_joint_err_p95_mm": r1(1e3 * np.percentile(err, 95)),
        "body_joint_err_by_joint_mm": {n: r1(1e3 * err[:, k].mean()) for k, n in enumerate(BODY_PAIRS)},
        "smplx_fingertip_err_mean_mm": r1(1e3 * tip_err.mean()),
        "smplx_fingertip_err_p95_mm": r1(1e3 * np.percentile(tip_err, 95)),
        "smplx_hand_err_wrist_relative_mean_mm": r1(1e3 * hand_rel_arr.mean()),
        "smplx_hand_err_wrist_relative_p95_mm": r1(1e3 * np.percentile(hand_rel_arr, 95)),
        "lowest_vertex_mm": {
            "smplx_p5_p50": [r1(x) for x in 1e3 * np.percentile(low, [5, 50])],
            "mixamo_p5_p50": [r1(x) for x in 1e3 * np.percentile(mix_low, [5, 50])],
        },
        "arm_ik": ik_info,
        "mano": {s: {k: r1(v) for k, v in r.items()} for s, r in hand_rep.items()},
    }
    return data, report


def converter_meta(fps: float, root: Path, character: dict[str, Any]) -> dict[str, Any]:
    del root
    return {
        "tool": "scripts/data/hoi/humoto_to_smplx.py",
        "version": CONVERTER_VERSION,
        "fps": float(fps),
        "source_fps": HUMOTO_SOURCE_FPS,
        "body_model": "SMPL-X neutral, 16 betas, flat_hand_mean=True",
        "hand_model": "MANO (side models), 10 betas, flat_hand_mean=True",
        "source_root": "raw_datasets/hoi/humoto",
        "limb_fit": character["limb_fit"],
        "mano_fit": character["mano_fit"],
    }


def save_converted(path: Path, data: dict[str, Any], meta: dict[str, Any]) -> None:
    """Write a converted sequence (arrays + JSON ``meta``) to ``path`` atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **data, meta=np.str_(json.dumps(meta, sort_keys=True)))
    os.replace(tmp, path)


__all__ = [
    "CONVERTED_SET",
    "HUMOTO_ENV",
    "HUMOTO_FPS",
    "HUMOTO_SUPPORT_PAT",
    "HUMOTO_SOURCE_FPS",
    "MixamoClip",
    "character_fit",
    "convert_humoto",
    "converted_dir",
    "glb_path",
    "list_sequences",
    "read_humoto",
    "resolve_humoto_root",
    "save_converted",
    "source_hand_vertices",
]
