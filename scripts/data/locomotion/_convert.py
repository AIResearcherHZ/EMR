"""Shared code of the locomotion dataset converters (100STYLE, BONES-SEED, CalTennis, LAFAN1 to SOMA or SMPL-X); each
``<dataset>_to_<model>.py`` script runs one ``main_*`` here.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_spec = importlib.util.spec_from_file_location(
    "emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py"
)
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_spec.name])
roots = sys.modules[_spec.name]
bvh = roots.load_sibling("bvh_io")
rel, THIRD_PARTY, STYLE_DIR, BODY_MODEL_ROOT = (
    roots.rel,
    roots.THIRD_PARTY,
    roots.RAW_DIR / "100style" / "100STYLE",
    roots.BODY_MODELS_DIR,
)
TYPES = ("BR", "BW", "FR", "FW", "ID", "SR", "SW", "TR1", "TR2", "TR3")
SMPLX_JOINTS = (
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
SMPLX_PARENT, Y_UP_TO_Z_UP = (
    (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19),
    bvh.Y_UP_TO_Z_UP,
)
_STYLE_SMPLX_SRC = dict(
    zip(
        SMPLX_JOINTS,
        (
            "Hips",
            "LeftHip",
            "RightHip",
            "Chest",
            "LeftKnee",
            "RightKnee",
            "Chest2",
            "LeftAnkle",
            "RightAnkle",
            "Chest4",
            "LeftToe",
            "RightToe",
            "Neck",
            "LeftCollar",
            "RightCollar",
            "Head",
            "LeftShoulder",
            "RightShoulder",
            "LeftElbow",
            "RightElbow",
            "LeftWrist",
            "RightWrist",
        ),
        strict=True,
    )
)
_SOMA_SMPLX_SRC = dict(
    zip(
        SMPLX_JOINTS,
        (
            "Hips",
            "LeftLeg",
            "RightLeg",
            "Spine1",
            "LeftShin",
            "RightShin",
            "Spine2",
            "LeftFoot",
            "RightFoot",
            "Chest",
            "LeftToeBase",
            "RightToeBase",
            "Neck1",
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
_SMPLX_CHILD_EDGES = (
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"),
    ("right_knee", "right_ankle"),
    ("left_ankle", "left_foot"),
    ("right_ankle", "right_foot"),
    ("spine1", "spine2"),
    ("spine2", "spine3"),
    ("spine3", "neck"),
    ("neck", "head"),
    ("left_collar", "left_shoulder"),
    ("right_collar", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"),
)
_SMPLX_POS_NAMES = (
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
_SMPLX_LIMB_PAIRS = (
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee"),
    ("left_knee", "left_ankle"),
    ("right_knee", "right_ankle"),
    ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"),
    ("pelvis", "neck"),
)
_SOMA_KEYS = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
)
_STYLE_SOMA_SRC = dict(
    zip(
        _SOMA_KEYS,
        (
            "Hips",
            "Chest",
            "Chest2",
            "Chest4",
            "Neck",
            "Head",
            "LeftCollar",
            "LeftShoulder",
            "LeftElbow",
            "LeftWrist",
            "RightCollar",
            "RightShoulder",
            "RightElbow",
            "RightWrist",
            "LeftHip",
            "LeftKnee",
            "LeftAnkle",
            "LeftToe",
            "RightHip",
            "RightKnee",
            "RightAnkle",
            "RightToe",
        ),
        strict=True,
    )
)
_LAFAN_SOMA_SRC = dict(
    zip(
        _SOMA_KEYS,
        (
            "Hips",
            "Spine",
            "Spine1",
            "Spine2",
            "Neck",
            "Head",
            "LeftShoulder",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "RightShoulder",
            "RightArm",
            "RightForeArm",
            "RightHand",
            "LeftUpLeg",
            "LeftLeg",
            "LeftFoot",
            "LeftToe",
            "RightUpLeg",
            "RightLeg",
            "RightFoot",
            "RightToe",
        ),
        strict=True,
    )
)
_SOMA_EDGES = (
    ("Spine1", "Spine2"),
    ("Spine2", "Chest"),
    ("Chest", "Neck1"),
    ("Neck1", "Head"),
    ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"),
    ("LeftForeArm", "LeftHand"),
    ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"),
    ("RightForeArm", "RightHand"),
    ("LeftLeg", "LeftShin"),
    ("LeftShin", "LeftFoot"),
    ("LeftFoot", "LeftToeBase"),
    ("RightLeg", "RightShin"),
    ("RightShin", "RightFoot"),
    ("RightFoot", "RightToeBase"),
)
_SOMA_POS_NAMES = (
    "LeftLeg",
    "RightLeg",
    "LeftShin",
    "RightShin",
    "LeftFoot",
    "RightFoot",
    "LeftToeBase",
    "RightToeBase",
    "Neck1",
    "Head",
    "LeftArm",
    "RightArm",
    "LeftForeArm",
    "RightForeArm",
    "LeftHand",
    "RightHand",
)
_SOMA_SCALED_PARENTS = {
    "LeftShin": "LeftLeg",
    "RightShin": "RightLeg",
    "LeftFoot": "LeftShin",
    "RightFoot": "RightShin",
    "LeftForeArm": "LeftArm",
    "RightForeArm": "RightArm",
    "LeftHand": "LeftForeArm",
    "RightHand": "RightForeArm",
}
_LAFAN_PRE_RAW = {
    **dict.fromkeys(("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"), [[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
    **dict.fromkeys(("LeftUpLeg", "LeftLeg", "RightUpLeg", "RightLeg"), [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]),
    **dict.fromkeys(("LeftFoot", "LeftToe", "RightFoot", "RightToe"), [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
    **dict.fromkeys(("LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand"), [[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
    **dict.fromkeys(("RightShoulder", "RightArm", "RightForeArm", "RightHand"), [[-1, 0, 0], [0, 0, -1], [0, -1, 0]]),
}


def _ap(*specs: tuple, description: str | None = None) -> argparse.ArgumentParser:
    """Argument parser with the ``(flag, keywords)`` rows ``specs``."""
    ap = argparse.ArgumentParser(description=description)
    for flag, kw in specs:
        ap.add_argument(flag, **kw)
    return ap


def frame_cuts(path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    with path.open(encoding="utf-8") as f:
        return {
            (r["STYLE_NAME"], t): (int(r[f"{t}_START"]), int(r[f"{t}_STOP"]))
            for r in csv.DictReader(f)
            for t in TYPES
            if r[f"{t}_START"] != "N/A"
        }


def rest_positions(path: Path) -> dict[str, np.ndarray]:
    """BVH rest-pose joint positions (m, Y-up) from the offsets."""
    names, parents, offsets, *_ = bvh.parse_bvh(path)
    pos = np.zeros((len(names), 3))
    for k, p in enumerate(parents):
        pos[k] = offsets[k] * bvh.CM_TO_M + (pos[p] if p >= 0 else 0.0)
    return dict(zip(names, pos, strict=True))


def read_windows(split: str) -> dict[str, list[int]]:
    """``{clip: [start, stop)}`` (60 fps source frames) of a split: a name in
    ``extreme_motion_retargeting/configs/benchmarks/`` or a JSON path.
    """
    p = (
        Path(split)
        if Path(split).suffix
        else roots.REPO_ROOT / "extreme_motion_retargeting" / "configs" / "benchmarks" / f"{split}.json"
    )
    d = json.loads(p.read_text(encoding="utf-8"))
    w = d.get("windows_60fps")
    if w is None:
        w = d.get("spans_60fps")
    if w is None:
        raise SystemExit(f"{p.name}: no windows_60fps")
    return dict(w) if isinstance(w, list) else w


def body_model(betas=None, batch_size: int = 1, model_root: Path | None = None):
    import smplx
    import torch

    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float32)).reshape(1, -1)}
    return smplx.create(
        str(model_root or BODY_MODEL_ROOT),
        model_type="smplx",
        gender="neutral",
        use_pca=False,
        num_betas=16,
        batch_size=batch_size,
        **kw,
    )


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix taking direction ``a`` onto direction ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    return (
        np.eye(3) if (nv := np.linalg.norm(v)) < 1e-9 else Rotation.from_rotvec(v / nv * np.arctan2(nv, c)).as_matrix()
    )


def fit_smplx_betas(
    rest: dict[str, np.ndarray],
    src_map: dict[str, str],
    label: str = "bvh_m",
    reg: float = 1e-3,
    model_root: Path | None = None,
) -> tuple[np.ndarray, dict]:
    import torch

    bm, idx = body_model(model_root=model_root), {n: i for i, n in enumerate(SMPLX_JOINTS)}
    limbs = [(a, b2, src_map[a], src_map[b2]) for a, b2 in _SMPLX_LIMB_PAIRS]
    target, betas = (
        torch.tensor([np.linalg.norm(rest[c] - rest[d]) for _, _, c, d in limbs], dtype=torch.float32),
        torch.zeros(1, 16, requires_grad=True),
    )
    opt = torch.optim.LBFGS([betas], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def lengths(b):  # limb lengths of the SMPL-X rest skeleton for betas b
        j = bm(betas=b).joints[0]
        return torch.stack([torch.linalg.norm(j[idx[a]] - j[idx[b2]]) for a, b2, _, _ in limbs])

    def closure():
        opt.zero_grad()
        loss = ((lengths(betas) - target) ** 2).sum() + reg * (betas**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        after = lengths(betas)
    return betas.detach().numpy()[0], {
        f"{c}-{d}": {label: round(float(t), 4), "smplx_m": round(float(a), 4)}
        for (_, _, c, d), t, a in zip(limbs, target, after, strict=True)
    }


def smplx_rest_offsets(rest: dict[str, np.ndarray], smplx_rest: np.ndarray, src_map: dict[str, str]) -> np.ndarray:
    """Per SMPL-X joint, the rotation that takes the source skeleton's rest bone directions (``rest``, mapped by
    ``src_map``) onto SMPL-X's.
    """
    idx, out = {n: i for i, n in enumerate(SMPLX_JOINTS)}, np.repeat(np.eye(3)[None], len(SMPLX_JOINTS), axis=0)
    for j, cx in _SMPLX_CHILD_EDGES:
        out[idx[j]] = min_rotation(smplx_rest[idx[cx]] - smplx_rest[idx[j]], rest[src_map[cx]] - rest[src_map[j]])
    return out


def _bvh_smplx_aa(g: np.ndarray, index_fn, src_map: dict[str, str], offsets: np.ndarray) -> np.ndarray:
    gx = np.stack([g[:, index_fn(src_map[nm])] @ offsets[k] for k, nm in enumerate(SMPLX_JOINTS)], 1)
    local = np.stack(
        [Y_UP_TO_Z_UP @ gx[:, 0]] + [np.swapaxes(gx[:, SMPLX_PARENT[k]], -1, -2) @ gx[:, k] for k in range(1, 22)],
        axis=1,
    )
    return Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(len(g), 22, 3)


class Body:
    """SOMA-X layer with the performer's identity, the rest pose and the rest offsets."""

    def __init__(self, rest_bvh: dict[str, np.ndarray], foot_offset: str = "flat", rig: dict | None = None) -> None:
        import torch
        from kimodo.skeleton.registry import build_skeleton
        from soma import SOMALayer

        rig = rig or {}
        self.rot_source = rig.get("rot_source", _STYLE_SOMA_SRC)
        bone_child = rig.get("bone_child", {p: (c, self.rot_source[c]) for p, c in _SOMA_EDGES})
        scaled = rig.get(
            "scaled", {c: (p, self.rot_source[p], self.rot_source[c]) for c, p in _SOMA_SCALED_PARENTS.items()}
        )
        self.pre = rig.get("pre", {})
        self.layer = SOMALayer(
            str((THIRD_PARTY / "SOMA-X" / "assets").resolve()),
            identity_model_type="soma",
            device="cpu",
            enable_procedural_transforms=False,
            low_lod=True,
        )
        self.names, self.sk = list(self.layer.public_joint_names)[1:], build_skeleton(77)
        self.parents, self.n_id = self.sk.joint_parents.tolist(), int(self.layer.identity_model.num_identity_coeffs)
        self.identity, self.scale, self.scale_report, spn = (
            torch.zeros(1, self.n_id),
            torch.ones(1, self.layer.num_scale_params),
            {},
            list(self.layer.scale_param_names),
        )
        self.prepare()
        neutral = self.rest()
        for child, (parent, a, b2) in scaled.items():
            sl, bl = (
                float(np.linalg.norm(neutral[self.idx(child)] - neutral[self.idx(parent)])),
                float(np.linalg.norm(rest_bvh[b2] - rest_bvh[a])),
            )
            self.scale[0, spn.index(child)] = bl / sl
            self.scale_report[f"{parent}-{child}"] = {
                "bvh_m": round(bl, 4),
                "soma_neutral_m": round(sl, 4),
                "scale": round(bl / sl, 4),
            }
        self._rest_bvh, self._bone_child, self._foot_offset, self._scaled, self._spn = (
            rest_bvh,
            bone_child,
            foot_offset,
            scaled,
            spn,
        )
        self.prepare()
        self.rest_joints, self.orient = self.rest(), self.layer.public_joint_orient()
        self._set_offsets()
        self._set_rest_ground()

    def idx(self, name: str) -> int:
        return self.names.index(name)

    def _set_rest_ground(self) -> None:
        import torch
        from soma import SOMALayer

        mid = SOMALayer(
            str((THIRD_PARTY / "SOMA-X" / "assets").resolve()),
            identity_model_type="soma",
            device="cpu",
            enable_procedural_transforms=False,
            low_lod=False,
        )
        with torch.no_grad():
            mid.prepare_identity(self.identity.clone(), scale_params=self.scale.clone())
            self.rest_ground_y = float(
                mid.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)["vertices"][
                    0, :, 1
                ].min()
            )

    def _set_offsets(self) -> None:
        self.offsets = np.repeat(np.eye(3)[None], len(self.names), axis=0)
        for j, (cs, cb) in self._bone_child.items():
            if not (self._foot_offset == "flat" and j in ("LeftFoot", "RightFoot")):
                self.offsets[self.idx(j)] = min_rotation(
                    self.rest_joints[self.idx(cs)] - self.rest_joints[self.idx(j)],
                    self._rest_bvh[cb] - self._rest_bvh[self.rot_source[j]],
                )

    def prepare(self) -> None:
        import torch

        with torch.no_grad():
            self.layer.prepare_identity(self.identity.clone(), scale_params=self.scale.clone())

    def rest(self) -> np.ndarray:
        import torch

        with torch.no_grad():
            return (
                self.layer.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)["joints"][0]
                .double()
                .numpy()
            )

    def pose(self, rotmats: np.ndarray, transl: np.ndarray, verts: bool = True):
        import torch

        with torch.no_grad():
            out = self.layer.pose(
                torch.from_numpy(rotmats).float(),
                transl=torch.from_numpy(transl).float(),
                pose2rot=False,
                apply_correctives=False,
                fk_only=not verts,
            )
        return out["joints"].double().numpy(), (out["vertices"].double().numpy() if verts else None)

    def fit_to_motion(
        self,
        samples: list,
        pairs: list,
        n_coeffs: int = 32,
        reg: float = 1e-5,
        rounds: int = 2,
        shoulder_range: tuple[float, float] = (0.85, 1.25),
    ) -> dict:
        """Fit the identity PCA coefficients and the shoulder-width scales so that, after the rotation transfer, the
        SOMA joints of ``pairs`` [(SOMA joint, BVH joint, weight)] match the BVH's relative to the hip centre on the
        frames of ``samples`` [(BvhMotion, frame indices)], alternating with the limb scales. SOMA's scale parameters
        cover the limbs only; the trunk, neck and shoulder placement come from the identity (Gauss-Newton with
        forward differences, ridge ``reg`` on the coefficients; the shoulder-width scales kept within
        ``shoulder_range``).
        """
        import torch

        si, hs = [self.idx(a) for a, _, _ in pairs], [self.idx("LeftLeg"), self.idx("RightLeg")]
        w, hip_b = (
            np.sqrt(np.array([wt for _, _, wt in pairs], dtype=float))[None, :, None],
            [b2 for a, b2, _ in pairs if a in ("LeftLeg", "RightLeg")],
        )
        targets = [
            m.pos[keep][:, [m.index(b2) for _, b2, _ in pairs]]
            - m.pos[keep][:, [m.index(b2) for b2 in hip_b]].mean(1, keepdims=True)
            for m, keep in samples
        ]
        shoulders, ankle, n_frames = (
            [self._spn.index(n) for n in ("LeftArm", "RightArm") if n in self._spn],
            self.idx("LeftFoot"),
            sum(len(k) for _, k in samples),
        )

        def apply(xv: np.ndarray) -> list[np.ndarray]:
            self.identity[0, :n_coeffs], self.scale[0, shoulders] = (
                torch.from_numpy(xv[:n_coeffs]).float(),
                torch.from_numpy(xv[n_coeffs:]).float(),
            )
            self.prepare()
            self.rest_joints = self.rest()
            self._set_offsets()
            with torch.no_grad():
                z = self.layer.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)
            self._sole = float(z["joints"][0, ankle, 1] - z["vertices"][0, :, 1].min())
            return [
                j[:, si] - j[:, hs].mean(1, keepdims=True)
                for m, keep in samples
                for j, _ in [self.pose(transfer(m, keep, self), np.zeros((len(keep), 3)), verts=False)]
            ]

        x = np.concatenate([self.identity[0, :n_coeffs].numpy(), self.scale[0, shoulders].numpy()]).astype(float)

        def err(xv):  # mean marker error per target, mm
            dist = [np.linalg.norm(a - t, axis=-1) for a, t in zip(apply(xv), targets, strict=False)]
            return (1e3 * np.concatenate(dist).mean(0)).round(1).tolist()

        before, sole0 = err(x), self._sole

        def residual(xv):
            return np.concatenate(
                [(w * (a - t)).ravel() for a, t in zip(apply(xv), targets, strict=False)]
                + [np.sqrt(reg * n_frames) * xv[:n_coeffs], [np.sqrt(n_frames) * 3.0 * (self._sole - sole0)]]
            )

        step = np.concatenate([np.full(n_coeffs, 0.05), np.full(len(x) - n_coeffs, 0.01)])
        for _ in range(rounds):
            for _ in range(10):
                r0 = residual(x)
                jac = np.stack(
                    [(residual(x + step[k] * np.eye(len(x))[k]) - r0) / step[k] for k in range(len(x))], axis=1
                )
                dx, t = np.linalg.lstsq(jac, -r0, rcond=None)[0], 1.0
                while t > 1e-3 and np.sum(residual(x + t * dx) ** 2) > np.sum(r0**2):
                    t *= 0.5
                if t <= 1e-3:
                    break
                x = np.r_[x[:n_coeffs] + t * dx[:n_coeffs], np.clip(x[n_coeffs:] + t * dx[n_coeffs:], *shoulder_range)]
                if np.linalg.norm(t * dx) < 1e-4:
                    break
            apply(x)
            for child, (parent, a, b2) in self._scaled.items():
                self.scale[0, self._spn.index(child)] *= float(
                    np.linalg.norm(self._rest_bvh[b2] - self._rest_bvh[a])
                ) / float(np.linalg.norm(self.rest_joints[self.idx(child)] - self.rest_joints[self.idx(parent)]))
            x = np.concatenate([x[:n_coeffs], self.scale[0, shoulders].numpy()])
        after, self.rest_joints = err(x), self.rest()
        self._set_offsets()
        self._set_rest_ground()
        self.fit_report = {
            "joints": [a for a, _, _ in pairs],
            "frames": int(n_frames),
            "err_before_mm": before,
            "err_after_mm": after,
            "coeffs": int(n_coeffs),
        }
        return self.fit_report


def transfer(m: bvh.BvhMotion, keep: np.ndarray, body: Body) -> np.ndarray:
    """T-pose-relative SOMA local rotations ``[T, 77, 3, 3]`` from the BVH global frames."""
    g, glob, local = m.rot[keep], np.zeros((len(keep), 77, 3, 3)), np.zeros((len(keep), 77, 3, 3))
    for j, name in enumerate(body.names):
        p = body.parents[j]
        glob[:, j] = (
            g[:, m.index(src)] @ body.pre.get(src, np.eye(3)) @ body.offsets[j]
            if (src := body.rot_source.get(name))
            else (glob[:, p] if p >= 0 else np.eye(3))
        )
        local[:, j] = glob[:, j] if p < 0 else np.swapaxes(glob[:, p], -1, -2) @ glob[:, j]
    return local


def bvh_text(body: Body, local: np.ndarray, transl: np.ndarray, fps: float) -> str:
    """Kimodo SOMA77 BVH with the subject's offsets (``bvh_neutral_joints`` set to the subject's joints)."""
    import torch
    from kimodo.exports.bvh import motion_to_bvh

    sk, par, rest_std = body.sk, body.sk.joint_parents.clone(), torch.from_numpy(body.rest_joints)
    bvh_off = torch.einsum(
        "jba,jb->ja", sk.global_rot_offsets.double()[par.clamp(min=0)], rest_std - rest_std[par.clamp(min=0)]
    )
    bvh_off[sk.root_idx], joints = 0.0, torch.zeros_like(bvh_off)
    for j in range(len(par)):
        if par[j] >= 0:
            joints[j] = joints[par[j]] + bvh_off[j]
    sk.bvh_neutral_joints = joints.to(sk.neutral_joints.dtype)
    return motion_to_bvh(torch.from_numpy(local).float(), torch.from_numpy(transl).float(), skeleton=sk, fps=fps)


def _style_todo(raw_dir: Path, styles_arg, types_arg, windows_arg, shard_arg: str):
    cuts = frame_cuts(raw_dir / "Frame_Cuts.csv")
    todo = [(s, t) for s in (styles_arg or sorted({s for s, _ in cuts})) for t in types_arg if (s, t) in cuts]
    if windows_arg is not None:
        cuts = {tuple(k.rsplit("_", 1)): (int(a), int(b2)) for k, (a, b2) in read_windows(windows_arg).items()}
        todo = [(s, t) for s, t in sorted(cuts) if (styles_arg is None or s in styles_arg) and t in types_arg]
    i, n = (int(x) for x in shard_arg.split("/"))
    return cuts, todo[i::n], i, n


def _write_summary(out_dir: Path, i: int, n: int, payload: dict, name: str | None = None) -> None:
    (out_dir / (name or ("conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json"))).write_text(
        json.dumps(payload, indent=1), encoding="utf-8"
    )


def _save_smplx_npz(
    out: Path,
    trans: np.ndarray,
    betas: np.ndarray,
    poses: np.ndarray,
    dz: float,
    fps: float,
    src: str,
    converter: dict,
    **extra,
) -> None:
    np.savez(
        out,
        trans=trans,
        gender=np.str_("neutral"),
        mocap_frame_rate=np.int64(round(fps)),
        betas=betas.astype(np.float32),
        poses=poses,
        ground_offset_z=np.float64(dz),
        root_orient=poses[:, 0].copy(),
        pose_body=poses[:, 1:22].reshape(len(poses), 63).copy(),
        fps=np.float64(fps),
        output_up=np.str_("z"),
        frame_start=np.int64(0),
        source_file=np.str_(src),
        converter=np.str_(json.dumps(converter, sort_keys=True)),
        **extra,
    )


def main_100style_smplx(argv: list[str] | None = None) -> None:
    """Convert 100STYLE BVH clips to SMPL-X (AMASS-style npz), the input every baseline reads."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ap = _ap(
        ("--styles", dict(nargs="*", default=None, help="style names (default: all)")),
        ("--types", dict(nargs="*", default=list(TYPES))),
        ("--raw-dir", dict(type=Path, default=STYLE_DIR, help="100STYLE release folder (Frame_Cuts.csv, <Style>/)")),
        ("--out-dir", dict(type=Path, default=roots.DATASETS_DIR / "100style_smplx")),
        ("--body-models", dict(type=Path, default=BODY_MODEL_ROOT, help="folder with smplx/")),
        (
            "--ground-align",
            dict(
                choices=("constant", "first_frame_mesh_min", "none"),
                default="constant",
            ),
        ),
        (
            "--ground-offset",
            dict(
                type=float, default=None, help="metres added to trans z with --ground-align constant (required there)"
            ),
        ),
        (
            "--windows",
            dict(
                default=None,
                help="a split with 'windows_60fps' {clip: [start, stop]} (a name in configs/benchmarks/, e.g. "
                "100style_bench800, or a JSON path): convert exactly these clips and windows instead of "
                "Frame_Cuts",
            ),
        ),
        (
            "--root-fit",
            dict(
                choices=("legs", "all"),
                default="all",
                help="joints the translation is fitted to: hips/knees/ankles (legs) or every pair (all)",
            ),
        ),
        ("--shard", dict(default="0/1", help="i/n: convert every n-th clip starting at i (parallel runs)")),
        ("--summary", dict(default=None, help="summary file name (default conversion_summary[_i].json)")),
        description=main_100style_smplx.__doc__,
    )
    args = ap.parse_args(argv)
    if args.ground_align == "constant" and args.ground_offset is None:
        ap.error("--ground-align constant needs --ground-offset")
    import torch

    torch.set_num_threads(1)
    cuts, todo, i, n = _style_todo(args.raw_dir, args.styles, args.types, args.windows, args.shard)
    rest = rest_positions(args.raw_dir / todo[0][0] / f"{todo[0][0]}_{todo[0][1]}.bvh")
    betas, limb_rep = fit_smplx_betas(rest, _STYLE_SMPLX_SRC, model_root=args.body_models)
    with torch.no_grad():
        smplx_rest = body_model(betas, model_root=args.body_models)().joints[0, :22].numpy()
    offsets, pos_pairs = (
        smplx_rest_offsets(rest, smplx_rest, _STYLE_SMPLX_SRC),
        [(x, _STYLE_SMPLX_SRC[x]) for x in _SMPLX_POS_NAMES],
    )
    fit_pairs, bm = (
        (pos_pairs[1:7] if args.root_fit == "legs" else pos_pairs),
        body_model(betas, batch_size=1024, model_root=args.body_models),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    converter, recs = (
        {
            "tool": "convert_100style_to_smplx",
            "num_betas": 16,
            "ground_align": args.ground_align,
            "ground_offset_m": args.ground_offset,
            "root_fit": args.root_fit,
            "fps": 30,
        },
        [],
    )
    for style, typ in todo:
        t0, src, span = time.perf_counter(), args.raw_dir / style / f"{style}_{typ}.bvh", cuts[(style, typ)]
        m = bvh.load_bvh(src, to_world=np.eye(3), scale=bvh.CM_TO_M, start=span[0], stop=span[1])
        keep = np.arange(0, m.num_frames, 2)
        p_bvh, t, aa = (
            m.pos[keep] @ Y_UP_TO_Z_UP.T,
            len(keep),
            _bvh_smplx_aa(m.rot[keep], m.index, _STYLE_SMPLX_SRC, offsets).astype(np.float32),
        )
        fxi, fbi = [SMPLX_JOINTS.index(a) for a, _ in fit_pairs], [m.index(b2) for _, b2 in fit_pairs]
        trans, joints, low = np.zeros((t, 3), np.float32), np.zeros((t, 22, 3), np.float32), np.zeros(t, np.float32)
        with torch.no_grad():
            for s in range(0, t, 1024):
                nb, go, bp = min(1024, t - s), np.zeros((1024, 3), np.float32), np.zeros((1024, 63), np.float32)
                go[:nb], bp[:nb] = aa[s : s + nb, 0], aa[s : s + nb, 1:].reshape(nb, 63)
                out_m = bm(global_orient=torch.from_numpy(go), body_pose=torch.from_numpy(bp))
                j = out_m.joints[:nb, :22].numpy()
                tr = (p_bvh[s : s + nb][:, fbi] - j[:, fxi]).mean(1)
                trans[s : s + nb], joints[s : s + nb], low[s : s + nb] = (
                    tr,
                    j + tr[:, None],
                    out_m.vertices[:nb, :, 2].min(1).values.numpy() + tr[:, 2],
                )
        dz = {"first_frame_mesh_min": float(-low[0]), "constant": float(args.ground_offset or 0.0), "none": 0.0}[
            args.ground_align
        ]
        trans[:, 2] += dz
        joints[:, :, 2] += dz
        err, poses = (
            np.linalg.norm(
                joints[:, [SMPLX_JOINTS.index(a) for a, _ in pos_pairs]]
                - p_bvh[:, [m.index(b2) for _, b2 in pos_pairs]],
                axis=-1,
            ),
            np.zeros((t, 55, 3), np.float32),
        )
        poses[:, :22], out, wall_s = aa, args.out_dir / f"{style}_{typ}.npz", round(time.perf_counter() - t0, 2)
        _save_smplx_npz(
            out,
            trans,
            betas,
            poses,
            dz,
            30.0,
            rel(src),
            {**converter, "wall_s": wall_s},
            source_frame_start_60fps=np.int64(span[0]),
        )
        recs.append(
            {
                "clip": f"{style}_{typ}",
                "frames": t,
                "fps": 30,
                "joint_err_mean_mm": float(1e3 * err.mean()),
                "wall_s": wall_s,
                "output": rel(out),
            }
        )
    _write_summary(
        args.out_dir,
        i,
        n,
        {"converter": converter, "betas": [float(b) for b in betas], "limb_fit": limb_rep, "clips": recs},
        args.summary,
    )


def _convert_soma_bvh(
    m: bvh.BvhMotion,
    keep: np.ndarray,
    body: Body,
    src_map: dict[str, str],
    root_fit: str,
    dz: float | None,
    check_bvh: bool,
    fps: float = 30.0,
):
    p_bvh, t, local = m.pos[keep], len(keep), transfer(m, keep, body)
    pos_pairs = [(x, src_map[x]) for x in _SOMA_POS_NAMES]
    fit = pos_pairs[:6] if root_fit == "legs" else pos_pairs
    si, bi, fsi, fbi = (
        [body.idx(a) for a, _ in pos_pairs],
        [m.index(b2) for _, b2 in pos_pairs],
        [body.idx(a) for a, _ in fit],
        [m.index(b2) for _, b2 in fit],
    )
    transl, joints, low = np.zeros((t, 3)), np.zeros((t, 77, 3)), np.zeros(t)
    for s in range(0, t, 1024):
        e = min(s + 1024, t)
        j, v = body.pose(local[s:e], np.zeros((e - s, 3)))
        tr = (p_bvh[s:e][:, fbi] - j[:, fsi]).mean(1)
        transl[s:e], joints[s:e], low[s:e] = tr, j + tr[:, None], v[:, :, 1].min(1) + tr[:, 1]
    dz_val = float(-low[0]) if dz is None else float(dz)
    transl[:, 1] += dz_val
    joints[:, :, 1] += dz_val
    low += dz_val
    err, text = np.linalg.norm(joints[:, si] - p_bvh[:, bi], axis=-1), bvh_text(body, local, transl, fps)
    rec = {
        "frames": t,
        "fps": fps,
        "ground_offset_m": round(dz_val, 5),
        "joint_err_mean_mm": float(1e3 * err.mean()),
        "joint_err_p99_mm": float(1e3 * np.percentile(err, 99)),
        "lowest_vertex_p1_p5_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 5, 50])],
    }
    if check_bvh:
        names, bpos = bvh.bvh_fk(text)
        rec["bvh_readback_max_mm"] = float(
            1e3 * np.abs(bpos[:, [names.index(x) for x in body.names]] / 100.0 - joints).max()
        )
    return (
        Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, 77, 3).astype(np.float32),
        transl.astype(np.float32),
        dz_val,
        text,
        rec,
    )


def _save_soma_clip(
    out_dir: Path,
    stem: str,
    body: Body,
    rotvec: np.ndarray,
    transl: np.ndarray,
    dz: float,
    text: str,
    src: Path,
    span0: int,
    fps: float,
    converter: dict,
    no_bvh: bool,
    rec: dict,
    t0: float,
) -> dict:
    from soma.io import save_soma_npz

    out, orient = out_dir / f"{stem}.npz", (body.orient[0] if isinstance(body.orient, tuple) else body.orient)
    meta = {
        "fps": np.float64(fps),
        "up": np.str_("y"),
        "frame_start": np.int64(span0),
        "source_file": np.str_(rel(src)),
        "ground_offset_m": np.float64(dz),
        "rest_joints": body.rest_joints.astype(np.float32),
        "rest_ground_y": np.float64(body.rest_ground_y),
        "joint_parents": np.asarray(body.parents, dtype=np.int64),
        "converter": np.str_(json.dumps(converter, sort_keys=True)),
    }
    save_soma_npz(
        out,
        np.concatenate([np.zeros_like(rotvec[:, :1]), rotvec], axis=1),
        transl,
        joint_names=["Root"] + body.names,
        identity_model_type="soma",
        identity_coeffs=body.identity.numpy(),
        scale_params=body.scale.numpy(),
        joint_orient=orient.detach().numpy(),
        unit="meters",
        keep_root=False,
        extra_arrays=meta,
    )
    if not no_bvh:
        (out_dir / f"{stem}.bvh").write_text(text, encoding="utf-8")
    rec.update(clip=stem, wall_s=round(time.perf_counter() - t0, 2), output=rel(out))
    return rec


def main_100style_soma(argv: list[str] | None = None) -> None:
    """Convert 100STYLE BVH clips directly to SOMA (no SMPL / SMPL-X anywhere in the chain)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    ap = _ap(
        ("--styles", dict(nargs="*", default=None, help="style names (default: all)")),
        ("--types", dict(nargs="*", default=list(TYPES))),
        ("--raw-dir", dict(type=Path, default=STYLE_DIR, help="100STYLE release folder (Frame_Cuts.csv, <Style>/)")),
        ("--out-dir", dict(type=Path, default=roots.DATASETS_DIR / "100style_soma")),
        (
            "--ground-align",
            dict(
                choices=("constant", "none"),
                default="constant",
            ),
        ),
        (
            "--ground-offset",
            dict(type=float, default=None, help="metres added to the Hips height (constant)"),
        ),
        ("--no-bvh", dict(action="store_true", help="skip the SOMA BVH output")),
        (
            "--root-fit",
            dict(
                choices=("legs", "all"),
                default="all",
                help="joints the Hips translation is fitted to: hips/knees/ankles (legs) or every pair (all)",
            ),
        ),
        (
            "--foot-offset",
            dict(
                choices=("bone", "flat"),
                default="flat",
                help="rest offset of the ankles: align the ankle -> toe bone (bone) or keep the flat-foot "
                "identity (flat), see FOOT_JOINTS",
            ),
        ),
        ("--check-bvh", dict(action="store_true", help="read each written BVH back and report the error")),
        (
            "--windows",
            dict(
                default=None,
                help="a split with 'windows_60fps' {clip: [start, stop]} (a name in configs/benchmarks/, e.g. "
                "100style_bench800, or a JSON path): convert exactly these clips and windows",
            ),
        ),
        ("--shard", dict(default="0/1", help="i/n: every n-th clip starting at i (parallel runs)")),
        description=main_100style_soma.__doc__,
    )
    args = ap.parse_args(argv)
    if args.ground_align == "constant" and args.ground_offset is None:
        ap.error("--ground-align constant needs --ground-offset")
    import torch

    torch.set_num_threads(1)
    cuts, todo, i, n = _style_todo(args.raw_dir, args.styles, args.types, args.windows, args.shard)
    body = Body(rest_positions(args.raw_dir / todo[0][0] / f"{todo[0][0]}_{todo[0][1]}.bvh"), args.foot_offset)
    converter, recs = (
        {
            "tool": "convert_100style_to_soma",
            "ground_align": args.ground_align,
            "ground_offset_m": args.ground_offset,
            "fps": 30,
            "foot_offset": args.foot_offset,
            "root_fit": args.root_fit,
            "up": "y",
            "unit": "meters",
        },
        [],
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for style, typ in todo:
        t0, src, span = time.perf_counter(), args.raw_dir / style / f"{style}_{typ}.bvh", cuts[(style, typ)]
        m = bvh.load_bvh(src, to_world=np.eye(3), scale=bvh.CM_TO_M, start=span[0], stop=span[1])
        rv, tr, dz_v, text, rec = _convert_soma_bvh(
            m,
            np.arange(0, m.num_frames, 2),
            body,
            _STYLE_SOMA_SRC,
            args.root_fit,
            float(args.ground_offset or 0.0) if args.ground_align == "constant" else 0.0,
            args.check_bvh,
        )
        recs.append(
            _save_soma_clip(
                args.out_dir,
                f"{style}_{typ}",
                body,
                rv,
                tr,
                dz_v,
                text,
                src,
                span[0],
                30.0,
                converter,
                args.no_bvh,
                rec,
                t0,
            )
        )
    _write_summary(args.out_dir, i, n, {"converter": converter, "bone_scales": body.scale_report, "clips": recs})


def main_bones_seed_soma(argv: list[str] | None = None) -> None:
    """Convert BONES-SEED SOMA Uniform BVH moves to SOMA-X ``.npz`` animations that EMR reads (30 fps)."""
    args = _ap(
        (
            "--raw-dir",
            dict(
                type=Path,
                default=Path("data/raw_datasets/locomotion/bones_seed"),
                help="BONES-SEED root (soma_uniform/, metadata/, soma_shapes/)",
            ),
        ),
        ("--metadata", dict(type=Path, default=None, help="default <raw-dir>/metadata/seed_metadata_v004.csv")),
        ("--out-dir", dict(type=Path, default=Path("data/datasets/locomotion/bones_seed_soma"))),
        ("--moves", dict(nargs="*", default=None, help="move names (default: all)")),
        ("--moves-file", dict(type=Path, default=None, help="text file with one move name per line")),
        ("--step", dict(type=int, default=4, help="keep every n-th frame (120 -> 30 fps)")),
        ("--shard", dict(default="0/1", help="i/n: convert every n-th move from the i-th")),
        ("--overwrite", dict(action="store_true")),
        description=main_bones_seed_soma.__doc__,
    ).parse_args(argv)
    from kimodo.skeleton.registry import build_skeleton

    with open(args.metadata or args.raw_dir / "metadata" / "seed_metadata_v004.csv", newline="", encoding="utf-8") as f:
        rows = {r["move_name"]: r for r in csv.DictReader(f)}
    moves = sorted(rows)
    if args.moves or args.moves_file:
        wanted = list(args.moves or []) + (
            args.moves_file.read_text(encoding="utf-8").split() if args.moves_file else []
        )
        if bad := [w for w in wanted if w not in rows]:
            raise SystemExit(f"unknown moves: {bad[:5]}")
        moves = sorted(set(wanted))
    i, n = (int(x) for x in args.shard.split("/"))
    sk, shape = build_skeleton(77), np.load(args.raw_dir / "soma_shapes" / "soma_base_fit_mhr_params.npz")
    names, parents, orient = (
        list(sk.bone_order_names),
        sk.joint_parents.numpy().astype(np.int64),
        sk.global_rot_offsets.double().numpy(),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    converter, records, rest_ref, feet_idx = (
        {
            "tool": "convert_bones_seed_to_soma",
            "step": args.step,
            "ankle_above_sole_m": 0.0665,
            "unit": "meters",
            "up": "y",
        },
        {},
        None,
        [names.index(f) for f in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")],
    )
    for move in moves[i::n]:
        out = args.out_dir / f"{move}.npz"
        try:
            m = bvh.load_bvh(
                args.raw_dir / rows[move]["move_soma_uniform_path"],
                to_world=np.eye(3),
                scale=bvh.CM_TO_M,
                step=args.step,
            )
            idx = [m.index(nm) for nm in names]
            g_std = np.einsum("tjab,jcb->tjac", m.rot[:, idx], orient)
            local = np.concatenate(
                [g_std[:, :1], np.einsum("tjba,tjbc->tjac", g_std[:, parents[1:]], g_std[:, 1:])], axis=1
            )
            poses = (
                Rotation.from_matrix(local.reshape(-1, 3, 3))
                .as_rotvec()
                .reshape(len(local), len(names), 3)
                .astype(np.float32)
            )
            offs, rest = np.asarray(m.offsets, dtype=np.float64)[idx] * bvh.CM_TO_M, np.zeros((len(names), 3))
            for j in range(1, len(names)):
                rest[j] = rest[parents[j]] + orient[parents[j]] @ offs[j]
            joints = m.pos[:, idx]
            spd = (
                np.linalg.norm(np.gradient(joints[:, feet_idx], axis=0), axis=-1) * m.fps
                if len(joints) > 1
                else np.zeros((len(joints), 4))
            )
            edges = np.diff(
                np.concatenate(
                    [
                        [0],
                        (
                            (joints[..., 1].min(1) > 0.10)
                            & ((spd[:, [0, 2]].max(1) < 0.20) | (spd[:, [1, 3]].max(1) < 0.20))
                        ).astype(int),
                        [0],
                    ]
                )
            )
            seg = [
                (int(a), int(b2))
                for a, b2 in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
                if b2 - a >= 10
            ]
            rest_ref = rest if rest_ref is None else rest_ref
            records[move] = rec = {
                "frames": len(local),
                "fps": m.fps,
                "elevated_frames": int(sum(b2 - a for a, b2 in seg)),
                "elevated_segments": seg,
                "rest_dev_mm": round(float(1e3 * np.abs(rest - rest_ref).max()), 3),
            }
            if not out.exists() or args.overwrite:
                np.savez(
                    out,
                    poses=poses,
                    transl=joints[:, 0].astype(np.float32),
                    joint_names=np.array(names),
                    unit=np.str_("meters"),
                    rotation_repr=np.str_("rotvec"),
                    absolute_pose=np.bool_(False),
                    keep_root=np.bool_(False),
                    identity_model_type=np.str_("mhr"),
                    identity_coeffs=shape["identity_params"],
                    scale_params=shape["scale_params"],
                    fps=np.float64(rec["fps"]),
                    up=np.str_("y"),
                    frame_start=np.int64(0),
                    source_file=np.str_(
                        str(Path("raw_datasets/locomotion/bones_seed") / rows[move]["move_soma_uniform_path"])
                    ),
                    ground_offset_m=np.float64(0.0),
                    rest_joints=rest.astype(np.float32),
                    rest_ground_y=np.float64(rest[names.index("LeftFoot"), 1] - 0.0665),
                    joint_parents=parents,
                    converter=np.str_(json.dumps(converter, sort_keys=True)),
                )
        except Exception as e:
            records[move] = {"error": repr(e)[:300]}
    _write_summary(args.out_dir, i, n, {"converter": converter, "moves": records})


def main_bones_seed_smplx(argv: list[str] | None = None) -> None:
    """Convert BONES-SEED SOMA moves to SMPL-X (AMASS-style npz) for the baselines that read only SMPL-X."""
    ap = _ap(
        (
            "--soma-dir",
            dict(type=Path, default=roots.DATASETS_DIR / "bones_seed_soma", help="bones_seed_to_soma.py output"),
        ),
        ("--out-dir", dict(type=Path, default=roots.DATASETS_DIR / "bones_seed_smplx")),
        ("--body-models", dict(type=Path, default=BODY_MODEL_ROOT, help="folder with smplx/")),
        ("--split", dict(default=None, help="a split name in configs/benchmarks/ or a JSON path: its clips")),
        ("--moves", dict(nargs="*", default=None)),
        (
            "--ground-offset",
            dict(type=float, required=True, help="metres added to trans z (module docstring)"),
        ),
        ("--shard", dict(default="0/1", help="i/n: convert every n-th move starting at i")),
        ("--batch", dict(type=int, default=512)),
        ("--fit-iters", dict(type=int, default=200, help="L-BFGS iterations of the pose fit (0: transfer only)")),
        ("--prior", dict(type=float, default=1e-4, help="weight of the pull to the transfer rotations (rad^2)")),
        ("--smooth", dict(type=float, default=1.0, help="weight of the joint acceleration term")),
        ("--device", dict(default=None, help="pose-fit device (default: cuda when available)")),
        description=main_bones_seed_smplx.__doc__,
    )
    args = ap.parse_args(argv)
    import torch
    from smplx.lbs import batch_rodrigues

    torch.set_num_threads(1)
    moves = list(args.moves or [])
    if args.split:
        p = (
            Path(args.split)
            if Path(args.split).suffix
            else roots.REPO_ROOT / "extreme_motion_retargeting" / "configs" / "benchmarks" / f"{args.split}.json"
        )
        moves += json.loads(p.read_text(encoding="utf-8"))["clips"]
    if not moves:
        ap.error("give --split or --moves")
    i, n = (int(x) for x in args.shard.split("/"))
    moves = sorted(set(moves))[i::n]
    z0 = np.load(args.soma_dir / f"{moves[0]}.npz")
    rest_y, names0 = z0["rest_joints"].astype(np.float64), [str(k) for k in z0["joint_names"]]
    rest = dict(zip(names0, rest_y, strict=True))
    betas, limb_rep = fit_smplx_betas(rest, _SOMA_SMPLX_SRC, label="soma_m", model_root=args.body_models)
    with torch.no_grad():
        smplx_rest = body_model(betas, model_root=args.body_models)().joints[0, :22].numpy()
    offsets, pos_pairs = (
        smplx_rest_offsets(rest, smplx_rest, _SOMA_SMPLX_SRC),
        [(x, _SOMA_SMPLX_SRC[x]) for x in _SMPLX_POS_NAMES],
    )
    xi, si = [SMPLX_JOINTS.index(a) for a, _ in pos_pairs], [names0.index(b2) for _, b2 in pos_pairs]
    aa_t = torch.tensor(
        Rotation.from_matrix(
            np.stack([offsets[0]] + [offsets[SMPLX_PARENT[k]].T @ offsets[k] for k in range(1, 22)])
        ).as_rotvec(),
        dtype=torch.float32,
    )
    with torch.no_grad():
        jt = (
            body_model(betas, model_root=args.body_models)(
                global_orient=aa_t[None, 0], body_pose=aa_t[None, 1:].reshape(1, 63)
            )
            .joints[0, :22]
            .numpy()
            .astype(np.float64)
        )
    marker, dev = (
        (jt + (rest_y[si] - jt[xi]).mean(0))[xi] - rest_y[si],
        args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
    )
    rj = torch.tensor(smplx_rest.astype(np.float64), dtype=torch.float64, device=dev)

    def fk22(rv, tr):
        rot = batch_rodrigues(rv.reshape(-1, 3)).reshape(-1, 22, 3, 3)
        g, p = [rot[:, 0]], [rj[0] + tr]
        for k in range(1, 22):
            q = SMPLX_PARENT[k]
            g.append(g[q] @ rot[:, k])
            p.append(p[q] + (g[q] @ (rj[k] - rj[q])[:, None])[..., 0])
        return torch.stack(p, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    converter, recs = (
        {"tool": "convert_bones_seed_to_smplx", "num_betas": 16, "ground_offset_m": args.ground_offset},
        {},
    )
    for move in moves:
        z = np.load(args.soma_dir / f"{move}.npz")
        parents, r_s, t, nj = z["joint_parents"], z["rest_joints"].astype(np.float64), *z["poses"].shape[:2]
        loc_s = Rotation.from_rotvec(z["poses"].reshape(-1, 3).astype(np.float64)).as_matrix().reshape(t, nj, 3, 3)
        g, p = np.zeros_like(loc_s), np.zeros((t, nj, 3))
        g[:, 0], p[:, 0] = loc_s[:, 0], z["transl"]
        for j in range(1, nj):
            g[:, j], p[:, j] = (
                g[:, parents[j]] @ loc_s[:, j],
                p[:, parents[j]] + g[:, parents[j]] @ (r_s[j] - r_s[parents[j]]),
            )
        target = (p[:, si] + np.einsum("tpab,pb->tpa", g[:, si], marker)) @ Y_UP_TO_Z_UP.T
        aa0, tgt = (
            torch.tensor(_bvh_smplx_aa(g, names0.index, _SOMA_SMPLX_SRC, offsets), dtype=torch.float64, device=dev),
            torch.tensor(target, dtype=torch.float64, device=dev),
        )
        with torch.no_grad():
            tr0 = (tgt - fk22(aa0, torch.zeros(t, 3, dtype=torch.float64, device=dev))[:, xi]).mean(1)
        aa, tr = aa0.clone().requires_grad_(True), tr0.clone().requires_grad_(True)
        if args.fit_iters > 0:
            opt = torch.optim.LBFGS(
                [aa, tr], lr=1.0, max_iter=args.fit_iters, history_size=20, line_search_fn="strong_wolfe"
            )

            def closure(opt=opt, aa=aa, tr=tr, tgt=tgt, aa0=aa0, t=t):
                opt.zero_grad()
                j = fk22(aa, tr)
                loss = (
                    ((j[:, xi] - tgt) ** 2).sum(-1).mean()
                    + args.prior * ((aa - aa0) ** 2).sum(-1).mean()
                    + (
                        args.smooth * ((j[2:] - 2 * j[1:-1] + j[:-2]) ** 2).sum(-1).mean()
                        if t > 2 and args.smooth > 0
                        else 0.0
                    )
                )
                loss.backward()
                return loss

            opt.step(closure)
        aa_out, trans, poses, fps = (
            aa.detach().cpu().numpy().astype(np.float32),
            tr.detach().cpu().numpy().astype(np.float32),
            np.zeros((t, 55, 3), np.float32),
            float(z["fps"]),
        )
        trans[:, 2] += args.ground_offset
        poses[:, :22] = aa_out
        _save_smplx_npz(
            args.out_dir / f"{move}.npz", trans, betas, poses, args.ground_offset, fps, str(z["source_file"]), converter
        )
        recs[move] = {"frames": t, "fps": fps}
    _write_summary(
        args.out_dir,
        i,
        n,
        {"converter": converter, "betas": [float(b) for b in betas], "limb_fit": limb_rep, "moves": recs},
    )


def main_caltennis_soma(argv: list[str] | None = None) -> None:
    """Convert HuggingFace CalTennis 3D stroke joints (nosuke113/caltennis-human-stroke-joints) to EMR SOMA .npz."""
    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.human.corrector import (
        SMPLX22_NAMES,
        CorrectorConfig,
        correct_smplx22_joints,
        reconstruct_smplx22_to_soma,
    )

    args = _ap(
        (
            "--raw-dir",
            dict(
                default="raw_datasets/locomotion/caltennis_stroke_joints",
                help="CalTennis stroke joints folder (relative to EMR data root or absolute)",
            ),
        ),
        (
            "--dst",
            dict(
                default="datasets/locomotion/caltennis_soma",
                help="output folder (relative to EMR data root or absolute)",
            ),
        ),
        ("--clips", dict(nargs="*", default=None, help="optional subset of clip_ids (e.g. clip_0000)")),
        ("--limit", dict(type=int, default=None, help="convert only the first N clips")),
        ("--no-correct", dict(action="store_true", help="disable the input-level motion corrector (ablation)")),
        ("--root-cutoff-hz", dict(type=float, default=CorrectorConfig.root_cutoff_hz)),
        ("--body-cutoff-hz", dict(type=float, default=CorrectorConfig.body_cutoff_hz)),
        ("--arm-cutoff-hz", dict(type=float, default=CorrectorConfig.arm_cutoff_hz)),
        ("--rot-smooth-sigma", dict(type=float, default=CorrectorConfig.rot_smooth_sigma_s)),
        description=main_caltennis_soma.__doc__,
    ).parse_args(argv)
    raw_dir, dst_dir = (Path(p) if Path(p).is_absolute() else paths.DATA_DIR / p for p in (args.raw_dir, args.dst))
    rows = [
        json.loads(ln) for ln in (raw_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    rows = [r for r in rows if not args.clips or r["clip_id"] in set(args.clips)][: args.limit]
    if not rows:
        raise SystemExit("no CalTennis clips matched")
    cfg, summary = (
        CorrectorConfig(
            root_cutoff_hz=args.root_cutoff_hz,
            body_cutoff_hz=args.body_cutoff_hz,
            arm_cutoff_hz=args.arm_cutoff_hz,
            rot_smooth_sigma_s=args.rot_smooth_sigma,
        ),
        [],
    )
    dst_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        with np.load(raw_dir / r["file"], allow_pickle=False) as z:
            if tuple(str(n) for n in z["joint_names"]) != SMPLX22_NAMES:
                raise ValueError(f"{r['file']}: unexpected joint_names")
            raw, fps, det = (
                np.asarray(z["joints_global"], dtype=np.float64),
                (float(z["fps"]) if "fps" in z else 30.0),
                (np.asarray(z["person_detected"], dtype=bool) if "person_detected" in z else None),
            )
        if not args.no_correct:
            joints, diag, rot_cfg = *correct_smplx22_joints(raw, fps=fps, person_detected=det, config=cfg), cfg
        else:
            joints = raw.copy()
            joints[:, :, 1] -= (
                float(np.percentile(np.minimum(joints[:, 10, 1], joints[:, 11, 1]), 5)) - cfg.sole_below_toe_m
            )
            foot_y = np.minimum(joints[:, 10, 1], joints[:, 11, 1])
            drift, acc = (
                float(np.percentile(foot_y, 90) - np.percentile(foot_y, 5)),
                float(
                    np.percentile(np.linalg.norm(np.diff(joints[:, [20, 21]], n=2, axis=0), axis=-1) * fps * fps, 95)
                ),
            )
            diag, rot_cfg = (
                {
                    "missing_frames": int((~det).sum()) if det is not None else 0,
                    "root_jumps": 0,
                    "joint_spikes": 0,
                    "raw_foot_y_drift_m": drift,
                    "post_foot_y_drift_m": drift,
                    "stance_fraction": 0.0,
                    "raw_wrist_p95_acc_mps2": acc,
                    "post_wrist_p95_acc_mps2": acc,
                    "mean_joint_disp_mm": 0.0,
                },
                dataclasses.replace(cfg, rot_smooth_sigma_s=0.0),
            )
        out = reconstruct_smplx22_to_soma(joints, fps=fps, config=rot_cfg)
        out.update(
            source_file=np.str_(r["file"]),
            stroke_type=np.str_(r.get("stroke_type", "")),
            converter=np.str_(
                json.dumps({"tool": "caltennis_to_soma", "corrected": not args.no_correct, "clip_id": r["clip_id"]})
            ),
        )
        np.savez(dst_dir / f"{r['clip_id']}_{r['stroke_type']}.npz", **out)
        summary.append(
            {"clip_id": r["clip_id"], "stroke_type": r.get("stroke_type", ""), "frames": len(joints), **diag}
        )
    (dst_dir / "conversion_summary.json").write_text(
        json.dumps({"corrected": not args.no_correct, "num_clips": len(summary), "clips": summary}, indent=1),
        encoding="utf-8",
    )


def main_lafan1_smplx(argv: list[str] | None = None) -> None:
    """Convert the benchmark LAFAN1 BVH clips to SMPL-X with upstream ``lafan_to_smplx``."""
    args = _ap(
        ("--clips", dict(nargs="*", default=None, help="clip names (default: every BVH in --bvh-dir)")),
        ("--bvh-dir", dict(type=Path, default=roots.RAW_DIR / "lafan1")),
        ("--out-dir", dict(type=Path, default=roots.DATASETS_DIR / "lafan1_smplx")),
        (
            "--body-model-root",
            dict(type=Path, default=BODY_MODEL_ROOT, help="folder that contains the 'smplx' body-model folder"),
        ),
        (
            "--ground-align",
            dict(
                choices=("first_frame_mesh_min", "none"),
                default="first_frame_mesh_min",
                help="raise trans so frame 0's lowest mesh vertex is at z=0 (as in UMR's shipped "
                "LAFAN1 sample), or keep the raw upstream trans",
            ),
        ),
        description=main_lafan1_smplx.__doc__,
    ).parse_args(argv)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if "torch" not in sys.modules:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    conv_dir, gmr_dir = THIRD_PARTY / "lafan_to_smplx", THIRD_PARTY / "GMR"
    for p in (str(gmr_dir), str(conv_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import general_motion_retargeting.utils.lafan1 as gmr_lafan1
    import smplx
    import torch

    if not hasattr(gmr_lafan1, "load_lafan1_file"):
        gmr_lafan1.load_lafan1_file = gmr_lafan1.load_bvh_file

    def git_rev(p):
        if not (p / ".git").exists():
            return "unknown"
        cmd = ["git", "-C", str(p), "rev-parse", "HEAD"]
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()

    commits, summary = {"lafan_to_smplx": git_rev(conv_dir), "gmr": git_rev(gmr_dir)}, []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for clip in args.clips or sorted(p.stem for p in args.bvh_dir.glob("*.bvh")):
        bvh_file, out_path = args.bvh_dir / f"{clip}.bvh", args.out_dir / f"{clip}.npz"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_out, old_argv = Path(tmp) / f"{clip}.npz", sys.argv
            sys.argv, t0 = (
                [
                    "lafan_to_smplx.py",
                    "--bvh_file",
                    str(bvh_file),
                    "--smplx_model_path",
                    str(args.body_model_root),
                    "--model_type",
                    "smplx",
                    "--output_file",
                    str(tmp_out),
                ],
                time.perf_counter(),
            )
            try:
                runpy.run_path(str(conv_dir / "lafan_to_smplx.py"), run_name="__main__")
            finally:
                sys.argv = old_argv
            wall_s = time.perf_counter() - t0
            with np.load(tmp_out, allow_pickle=False) as f:
                up = {k: f[k] for k in f.files}
        nf, fps, dz = int(up["poses"].shape[0]), float(up["mocap_frame_rate"]), 0.0
        if args.ground_align == "first_frame_mesh_min":
            bt = torch.from_numpy(np.asarray(up["betas"], np.float32).reshape(1, -1))
            bm, ps = (
                smplx.create(
                    model_path=str(args.body_model_root),
                    model_type="smplx",
                    use_pca=False,
                    num_betas=bt.shape[1],
                    batch_size=1,
                ),
                np.asarray(up["poses"], np.float32),
            )
            with torch.no_grad():
                dz = float(
                    -bm(
                        betas=bt,
                        global_orient=torch.from_numpy(ps[0:1, 0].copy()),
                        body_pose=torch.from_numpy(ps[0:1, 1:22].reshape(1, 63).copy()),
                        transl=torch.from_numpy(np.asarray(up["trans"][0:1], np.float32)),
                    )
                    .vertices[0, :, 2]
                    .min()
                )
            up["trans"] = np.asarray(up["trans"]).copy()
            up["trans"][:, 2] += np.float32(dz)
        np.savez(
            out_path,
            **up,
            ground_offset_z=np.float64(dz),
            root_orient=up["poses"][:, 0].copy(),
            pose_body=up["poses"][:, 1:22].reshape(nf, 63).copy(),
            fps=np.float64(fps),
            output_up=np.str_("z"),
            frame_start=np.int64(0),
            source_file=np.str_(rel(bvh_file)),
            converter=np.str_(
                json.dumps(
                    {
                        "tool": "lafan_to_smplx",
                        **commits,
                        "wall_s": wall_s,
                        "ground_align": args.ground_align,
                        "ground_offset_z": dz,
                    },
                    sort_keys=True,
                )
            ),
        )
        summary.append(
            {"clip": clip, "frames": nf, "fps": fps, "wall_s": wall_s, "ground_offset_z": dz, "output": rel(out_path)}
        )
    sp = args.out_dir / "conversion_summary.json"
    prev = {e["clip"]: e for e in json.loads(sp.read_text(encoding="utf-8")).get("clips", [])} if sp.exists() else {}
    ex = {**prev, **{e["clip"]: e for e in summary}}
    sp.write_text(
        json.dumps({"converter_commits": commits, "clips": [ex[c] for c in sorted(ex)]}, indent=2), encoding="utf-8"
    )


def main_lafan1_soma(argv: list[str] | None = None) -> None:
    """Convert LAFAN1 BVH clips directly to SOMA (no SMPL / SMPL-X anywhere in the chain)."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    args = _ap(
        ("--clips", dict(nargs="*", default=None, help="clip names (default: every BVH in the LAFAN1 folder)")),
        (
            "--raw-dir",
            dict(type=Path, default=roots.RAW_DIR / "lafan1", help="folder of the LAFAN1 BVH files"),
        ),
        ("--out-dir", dict(type=Path, default=roots.DATASETS_DIR / "lafan1_soma")),
        (
            "--root-fit",
            dict(
                choices=("legs", "all"),
                default="legs",
            ),
        ),
        (
            "--foot-offset",
            dict(
                choices=("bone", "flat"),
                default="flat",
            ),
        ),
        ("--no-bvh", dict(action="store_true", help="skip the SOMA BVH output")),
        (
            "--toe-lift",
            dict(
                action=argparse.BooleanOptionalAction,
                default=True,
                help="bend the (unanimated) toes up where they would go through the floor, see step 6",
            ),
        ),
        (
            "--fit-trunk",
            dict(
                action=argparse.BooleanOptionalAction,
                default=True,
                help="fit SOMA's trunk, neck and shoulders to each subject (identity PCA), see TRUNK_FIT",
            ),
        ),
        ("--check-bvh", dict(action="store_true", help="read each written BVH back and report the error")),
        ("--shard", dict(default="0/1", help="i/n: every n-th clip starting at i (parallel runs)")),
        description=main_lafan1_soma.__doc__,
    ).parse_args(argv)
    import torch

    torch.set_num_threads(1)
    pre = {
        k: np.array(v, dtype=np.float64)
        @ (Rotation.from_euler("x", -20.0, degrees=True).as_matrix() if k in ("LeftFoot", "RightFoot") else np.eye(3))
        for k, v in _LAFAN_PRE_RAW.items()
    }
    rig = {
        "rot_source": _LAFAN_SOMA_SRC,
        "bone_child": {p: (c, _LAFAN_SOMA_SRC[c]) for p, c in _SOMA_EDGES},
        "scaled": {c: (p, _LAFAN_SOMA_SRC[p], _LAFAN_SOMA_SRC[c]) for c, p in _SOMA_SCALED_PARENTS.items()},
        "pre": pre,
    }
    i, n = (int(x) for x in args.shard.split("/"))
    clips = (args.clips or sorted(p.stem for p in args.raw_dir.glob("*.bvh")))[i::n]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    converter, trunk_pairs, bodies, recs = (
        {
            "tool": "convert_lafan1_to_soma",
            "fps": 30,
            "foot_offset": args.foot_offset,
            "root_fit": args.root_fit,
            "fit_trunk": args.fit_trunk,
            "up": "y",
            "unit": "meters",
        },
        [(a, _LAFAN_SOMA_SRC[a], 0.0 if "Toe" in a else 1.0) for a in _SOMA_POS_NAMES],
        {},
        [],
    )
    for clip in clips:
        t0, src, subj = time.perf_counter(), args.raw_dir / f"{clip}.bvh", clip.rsplit("_", 1)[1]
        if subj not in bodies:
            nms, pars, offs, *_ = bvh.parse_bvh(src)
            vpos = np.zeros((len(nms), 3))
            for k, p in enumerate(pars):
                if p >= 0:
                    vpos[k] = vpos[p] + pre[nms[p]].T @ (np.asarray(offs[k]) * bvh.CM_TO_M)
            bodies[subj] = Body(dict(zip(nms, vpos, strict=True)), args.foot_offset, rig)
            if args.fit_trunk:
                bodies[subj].fit_to_motion(
                    [
                        (m, np.arange(0, m.num_frames, 90))
                        for f in sorted(args.raw_dir.glob(f"*_{subj}.bvh"))[:4]
                        for m in [bvh.load_bvh(f, to_world=np.eye(3), scale=bvh.CM_TO_M)]
                    ],
                    trunk_pairs,
                )
        m = bvh.load_bvh(src, to_world=np.eye(3), scale=bvh.CM_TO_M)
        rv, tr, dz_v, text, rec = _convert_soma_bvh(
            m, np.arange(m.num_frames), bodies[subj], _LAFAN_SOMA_SRC, args.root_fit, None, args.check_bvh
        )
        recs.append(
            _save_soma_clip(
                args.out_dir, clip, bodies[subj], rv, tr, dz_v, text, src, 0, 30.0, converter, args.no_bvh, rec, t0
            )
        )
    _write_summary(args.out_dir, i, n, {"converter": converter, "clips": recs})
