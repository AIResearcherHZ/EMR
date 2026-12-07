"""Convert 100STYLE BVH clips directly to SOMA (no SMPL / SMPL-X anywhere in the chain).

100STYLE (Mason et al. 2022, Zenodo 8127870) is CC BY 4.0; SOMA-X (NVlabs, the body model and
its native ``"soma"`` identity PCA) and Kimodo (nv-tlabs, the SOMA BVH writer) are Apache-2.0. The
output can therefore be shared with attribution, unlike an SMPL-X conversion (MPI licence).

Steps (same rotation transfer as ``100style_to_smplx.py``):

1. Frames: the official ``Frame_Cuts.csv`` span ``[START, STOP)`` of each clip, every second
   frame (60 -> 30 fps).
2. Body: SOMA-X ``SOMALayer(identity_model_type="soma")`` on the 78-joint rig
   (``enable_procedural_transforms=False``, no pose correctives), neutral identity (PCA 0) and
   SOMA's body-part bone-length scales set so thigh, shank, upper arm and forearm match the
   performer's BVH bones exactly (both arms / legs; other segments keep the neutral lengths: the
   torso and shoulders already match within 3%, and the BVH foot / toe joints sit at other points
   than SOMA's ToeBase).
3. Rotations: SOMA's zero pose is a standard T-pose with world-aligned joint frames, as the BVH's
   rest pose, and its poses are T-pose-relative local rotations (SMPL-style). Each mapped SOMA
   joint takes its BVH joint's global rotation times a rest offset ``O_j`` (smallest rotation
   taking the SOMA rest bone direction onto the BVH's); unmapped joints (Neck2, head end, jaw,
   eyes, fingers, toe ends) keep identity local rotations. The BVH's four chest joints drive
   Spine1 / Spine2 / Chest (Chest3 folded into Chest4 -> Chest). The ankles keep the identity offset
   (``--foot-offset flat``, default): both rest poses stand on flat feet, and aligning the ankle -> toe
   bone instead (``bone``) tilts SOMA's foot 6 deg toe-down, since the BVH toe joint sits further
   forward and lower than SOMA's ToeBase, and lifts standing ankles by about 2 cm.
4. Root: Hips translation such that the centroid of the paired joints matches the BVH's, per frame
   (``--root-fit all``, default: hip, knee, ankle, toe base, neck, head, shoulder, elbow, wrist). The
   toes, neck, head and arms sit 3-8 cm from the BVH's joints in frames that turn with the trunk, so
   stooped poses come out lifted (stance feet 2-3.5 cm up in Sweep / BentForward) and lean-back ones
   sunk; ``--root-fit legs`` fits the hips, knees and ankles only, which removes this. The 100STYLE
   benchmark data uses ``all``: retargeting has to cope with such input noise. World: Y-up metres,
   the BVH's own frame (z-up consumers rotate by ``(x, y, z) -> (x, -z, y)``).
5. Ground: one dataset-wide ``--ground-offset`` (m) added to the Hips height, measured as the
   median lowest-vertex height of the 100 idle (ID) clips without alignment
   (``--ground-align none --types ID``), as in the SMPL-X conversion: -0.0421 with flat feet
   (-0.0309 with ``bone``).

Input: ``<data>/raw_datasets/locomotion/100style/100STYLE/`` (``--raw-dir``). Outputs per clip in
``<data>/datasets/locomotion/100style_soma/``:

- ``<clip>.npz``: SOMA-X ``save_soma_npz`` (poses ``[T, 77, 3]`` rotvec T-pose-relative, transl,
  identity ``soma`` coeffs, scale params, joint orient, metres) plus ``fps``, ``up`` ("y"),
  ``frame_start`` (60 fps source frame), ``source_file`` (repo-relative), ``ground_offset_m``,
  and the subject's rest pose (``rest_joints`` [77, 3] Y-up metres with the Hips at the origin,
  ``rest_ground_y`` the lowest rest-pose mid-LOD vertex, ``joint_parents``) for readers without
  SOMA-X.
- ``<clip>.bvh``: Kimodo ``motion_to_bvh`` SOMA77 BVH (BONES-SEED rest convention, as
  SOMA-Retargeter reads) with the subject's bone offsets, 30 fps.
- ``conversion_summary[_i].json``: per-clip joint error to the BVH, lowest-vertex percentiles,
  BVH read-back error (``--check-bvh``).

Run with the SOMA-X conversion env (SOMA-X + Kimodo, CPU torch), from the repository root::

    third_party/SOMA-X/.venv_convert/bin/python scripts/data/locomotion/100style_to_soma.py \\
        --styles Aeroplane --types FW --ground-offset -0.0421
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only

HERE = Path(__file__).resolve().parent

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

import importlib.util  # noqa: E402

# siblings are loaded by file path (script names repeat across the scripts/ folders), see roots.py
_spec = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_spec.name])
roots = sys.modules[_spec.name]
bvh = roots.load_sibling("bvh_io")
rel, THIRD_PARTY = roots.rel, roots.THIRD_PARTY
_smplx = roots.load_sibling("100style_to_smplx")
STYLE_DIR, TYPES, frame_cuts, min_rotation, rest_positions, read_windows = (
    _smplx.STYLE_DIR, _smplx.TYPES, _smplx.frame_cuts, _smplx.min_rotation, _smplx.rest_positions, _smplx.read_windows)

OUT_DIR = roots.DATASETS_DIR / "100style_soma"
SRC_FPS, OUT_FPS = 60, 30
# SOMA joint -> BVH joint whose global frame it follows.
ROT_SOURCE = {
    "Hips": "Hips", "Spine1": "Chest", "Spine2": "Chest2", "Chest": "Chest4", "Neck1": "Neck", "Head": "Head",
    "LeftShoulder": "LeftCollar", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftElbow", "LeftHand": "LeftWrist",
    "RightShoulder": "RightCollar", "RightArm": "RightShoulder", "RightForeArm": "RightElbow",
    "RightHand": "RightWrist",
    "LeftLeg": "LeftHip", "LeftShin": "LeftKnee", "LeftFoot": "LeftAnkle", "LeftToeBase": "LeftToe",
    "RightLeg": "RightHip", "RightShin": "RightKnee", "RightFoot": "RightAnkle", "RightToeBase": "RightToe",
}
# Rest offsets from these bones: SOMA joint -> (SOMA child, BVH child).
BONE_CHILD = {
    "Spine1": ("Spine2", "Chest2"), "Spine2": ("Chest", "Chest4"), "Chest": ("Neck1", "Neck"),
    "Neck1": ("Head", "Head"),
    "LeftShoulder": ("LeftArm", "LeftShoulder"), "LeftArm": ("LeftForeArm", "LeftElbow"),
    "LeftForeArm": ("LeftHand", "LeftWrist"),
    "RightShoulder": ("RightArm", "RightShoulder"), "RightArm": ("RightForeArm", "RightElbow"),
    "RightForeArm": ("RightHand", "RightWrist"),
    "LeftLeg": ("LeftShin", "LeftKnee"), "LeftShin": ("LeftFoot", "LeftAnkle"), "LeftFoot": ("LeftToeBase", "LeftToe"),
    "RightLeg": ("RightShin", "RightKnee"), "RightShin": ("RightFoot", "RightAnkle"),
    "RightFoot": ("RightToeBase", "RightToe"),
}
# --foot-offset flat: the feet keep the identity rest offset. Both rest poses stand on flat feet,
# while the BVH toe joint sits further forward and lower than SOMA's ToeBase (ankle -> toe slopes
# 26.9 vs 20.9 deg), so aligning that bone tilts SOMA's foot 6 deg toe-down and lifts the ankle.
FOOT_JOINTS = ("LeftFoot", "RightFoot")
# Position pairs (translation fit and error report).
POS_PAIRS = (("LeftLeg", "LeftHip"), ("RightLeg", "RightHip"), ("LeftShin", "LeftKnee"), ("RightShin", "RightKnee"),
             ("LeftFoot", "LeftAnkle"), ("RightFoot", "RightAnkle"), ("LeftToeBase", "LeftToe"),
             ("RightToeBase", "RightToe"), ("Neck1", "Neck"), ("Head", "Head"), ("LeftArm", "LeftShoulder"),
             ("RightArm", "RightShoulder"), ("LeftForeArm", "LeftElbow"), ("RightForeArm", "RightElbow"),
             ("LeftHand", "LeftWrist"), ("RightHand", "RightWrist"))
# Root translation fit of --root-fit legs: the leg joints only. Their joint centres agree with the BVH's
# up to a few mm, while the toes, neck, head and arms sit 3-8 cm away from the BVH's joints in frames
# that turn with the trunk / feet, so a fit on all pairs lifts stooped poses (stance feet 2-3.5 cm up
# in Sweep / BentForward) and sinks lean-back ones.
ROOT_PAIRS = (("LeftLeg", "LeftHip"), ("RightLeg", "RightHip"), ("LeftShin", "LeftKnee"), ("RightShin", "RightKnee"),
              ("LeftFoot", "LeftAnkle"), ("RightFoot", "RightAnkle"))
# Bone-length scales set from the BVH: SOMA scale-param name (child joint) -> (SOMA parent, BVH a, BVH b).
SCALED = {
    "LeftShin": ("LeftLeg", "LeftHip", "LeftKnee"), "RightShin": ("RightLeg", "RightHip", "RightKnee"),
    "LeftFoot": ("LeftShin", "LeftKnee", "LeftAnkle"), "RightFoot": ("RightShin", "RightKnee", "RightAnkle"),
    "LeftForeArm": ("LeftArm", "LeftShoulder", "LeftElbow"), "RightForeArm": ("RightArm", "RightShoulder", "RightElbow"),
    "LeftHand": ("LeftForeArm", "LeftElbow", "LeftWrist"), "RightHand": ("RightForeArm", "RightElbow", "RightWrist"),
}


class Body:
    """SOMA-X layer with the performer's identity, the rest pose and the rest offsets.

    ``rest_bvh``: the BVH joints in a T-pose whose joint frames are world-aligned (100STYLE: the BVH's
    own rest pose). ``rig`` overrides the 100STYLE joint tables (``rot_source``, ``bone_child``,
    ``scaled``) and adds ``pre`` {BVH joint: 3x3}, a fixed rotation applied to that joint's global
    frame before the rest offset (for rigs whose rest frames are not world-aligned, e.g. LAFAN1).
    :meth:`fit_to_motion` additionally fits the trunk, neck and shoulders to the performer's motion."""

    def __init__(self, rest_bvh: dict[str, np.ndarray], foot_offset: str = "flat", rig: dict | None = None) -> None:
        import torch
        from kimodo.skeleton.registry import build_skeleton
        from soma import SOMALayer

        rig = rig or {}
        self.rot_source = rig.get("rot_source", ROT_SOURCE)
        bone_child = rig.get("bone_child", BONE_CHILD)
        scaled = rig.get("scaled", SCALED)
        self.pre = rig.get("pre", {})
        # Transient absolute path: SOMA-X's asset loader input only.
        self.layer = SOMALayer(str((THIRD_PARTY / "SOMA-X" / "assets").resolve()), identity_model_type="soma",
                               device="cpu", enable_procedural_transforms=False, low_lod=True)
        self.names = list(self.layer.public_joint_names)[1:]
        self.sk = build_skeleton(77)
        if list(self.sk.bone_order_names) != self.names:
            raise SystemExit("SOMA-X public joints do not match Kimodo somaskel77 order")
        self.parents = self.sk.joint_parents.tolist()
        self.n_id = int(self.layer.identity_model.num_identity_coeffs)
        self.identity = torch.zeros(1, self.n_id)
        spn = list(self.layer.scale_param_names)
        self.scale = torch.ones(1, self.layer.num_scale_params)
        self.scale_report = {}
        self.prepare()
        neutral = self.rest()
        for child, (parent, a, b) in scaled.items():
            soma_len = float(np.linalg.norm(neutral[self.idx(child)] - neutral[self.idx(parent)]))
            bvh_len = float(np.linalg.norm(rest_bvh[b] - rest_bvh[a]))
            self.scale[0, spn.index(child)] = bvh_len / soma_len
            self.scale_report[f"{parent}-{child}"] = {"bvh_m": round(bvh_len, 4), "soma_neutral_m": round(soma_len, 4),
                                                      "scale": round(bvh_len / soma_len, 4)}
        self._rest_bvh, self._bone_child, self._foot_offset, self._scaled, self._spn = (
            rest_bvh, bone_child, foot_offset, scaled, spn)
        self.prepare()
        self.rest_joints = self.rest()
        self._set_offsets()
        self.orient = self.layer.public_joint_orient()
        self._set_rest_ground()

    def idx(self, name: str) -> int:
        return self.names.index(name)

    def _set_rest_ground(self) -> None:
        """Rest ground for EMR's reader: lowest vertex of the rest-pose mid-LOD mesh (the low-LOD layer
        drives the posing; its joints are what the poses refer to)."""
        import torch
        from soma import SOMALayer

        mid = SOMALayer(str((THIRD_PARTY / "SOMA-X" / "assets").resolve()), identity_model_type="soma",
                        device="cpu", enable_procedural_transforms=False, low_lod=False)
        with torch.no_grad():
            mid.prepare_identity(self.identity.clone(), scale_params=self.scale.clone())
            z = mid.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)
        self.rest_ground_y = float(z["vertices"][0, :, 1].min())

    def _set_offsets(self) -> None:
        """Rest offsets: the smallest rotation taking each SOMA rest bone onto the BVH's (flat feet kept)."""
        self.offsets = np.repeat(np.eye(3)[None], len(self.names), axis=0)
        for j, (cs, cb) in self._bone_child.items():
            if self._foot_offset == "flat" and j in FOOT_JOINTS:
                continue
            d_s = self.rest_joints[self.idx(cs)] - self.rest_joints[self.idx(j)]
            d_b = self._rest_bvh[cb] - self._rest_bvh[self.rot_source[j]]
            self.offsets[self.idx(j)] = min_rotation(d_s, d_b)

    def fit_to_motion(self, samples: list, pairs: list, n_coeffs: int = 32, reg: float = 1e-5, rounds: int = 2,
                      shoulder_range: tuple[float, float] = (0.85, 1.25)) -> dict:
        """Fit the identity PCA coefficients and the shoulder-width scales so that, after the rotation
        transfer, the SOMA joints of ``pairs`` [(SOMA joint, BVH joint, weight)] match the BVH's relative to
        the hip centre on the frames of ``samples`` [(BvhMotion, frame indices)], alternating with the limb
        scales. SOMA's scale parameters cover the limbs only; the trunk, neck and shoulder placement come
        from the identity (Gauss-Newton with forward differences, ridge ``reg`` on the coefficients; the
        shoulder-width scales kept within ``shoulder_range``)."""
        import torch

        si = [self.idx(a) for a, _, _ in pairs]
        w = np.sqrt(np.array([wt for _, _, wt in pairs], dtype=float))[None, :, None]
        hs = [self.idx("LeftLeg"), self.idx("RightLeg")]
        hip_b = [b for a, b, _ in pairs if a in ("LeftLeg", "RightLeg")]
        targets = []
        for m, keep in samples:
            p = m.pos[keep][:, [m.index(b) for _, b, _ in pairs]]
            targets.append(p - m.pos[keep][:, [m.index(b) for b in hip_b]].mean(axis=1, keepdims=True))
        shoulders = [self._spn.index(n) for n in ("LeftArm", "RightArm") if n in self._spn]

        ankle = self.idx("LeftFoot")

        def sole_depth() -> float:
            """Height of the ankle joint above the lowest vertex of the rest mesh (low LOD)."""
            with torch.no_grad():
                z = self.layer.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)
            return float(z["joints"][0, ankle, 1] - z["vertices"][0, :, 1].min())

        def apply(x: np.ndarray) -> list[np.ndarray]:
            self.identity[0, :n_coeffs] = torch.from_numpy(x[:n_coeffs]).float()
            self.scale[0, shoulders] = torch.from_numpy(x[n_coeffs:]).float()
            self.prepare()
            self.rest_joints = self.rest()
            self._set_offsets()
            self._sole = sole_depth()
            out = []
            for m, keep in samples:
                j, _ = self.pose(transfer(m, keep, self), np.zeros((len(keep), 3)), verts=False)
                out.append(j[:, si] - j[:, hs].mean(axis=1, keepdims=True))
            return out

        n_frames = sum(len(k) for _, k in samples)

        def residual(x: np.ndarray) -> np.ndarray:
            # the identity is global: keep the foot (ankle above the sole) as it was, or the clip's ground
            # placement (lowest vertex) would lift or sink the whole motion
            return np.concatenate([(w * (a - t)).ravel() for a, t in zip(apply(x), targets, strict=False)]
                                  + [np.sqrt(reg * n_frames) * x[:n_coeffs],
                                     [np.sqrt(n_frames) * 3.0 * (self._sole - sole0)]])

        def err(x: np.ndarray) -> list[float]:
            e = np.concatenate([np.linalg.norm(a - t, axis=-1) for a, t in zip(apply(x), targets, strict=False)])
            return (1e3 * e.mean(axis=0)).round(1).tolist()

        x = np.concatenate([self.identity[0, :n_coeffs].numpy(), self.scale[0, shoulders].numpy()]).astype(float)
        before = err(x)
        sole0 = self._sole
        step = np.concatenate([np.full(n_coeffs, 0.05), np.full(len(x) - n_coeffs, 0.01)])
        for _ in range(rounds):
            for _ in range(10):
                r0 = residual(x)
                jac = np.stack([(residual(x + step[k] * np.eye(len(x))[k]) - r0) / step[k] for k in range(len(x))], axis=1)
                dx = np.linalg.lstsq(jac, -r0, rcond=None)[0]
                t = 1.0
                while t > 1e-3 and np.sum(residual(x + t * dx) ** 2) > np.sum(r0 ** 2):
                    t *= 0.5
                if t <= 1e-3:
                    break
                x = x + t * dx
                x[n_coeffs:] = np.clip(x[n_coeffs:], *shoulder_range)  # plausible shoulder widths
                if np.linalg.norm(t * dx) < 1e-4:
                    break
            apply(x)
            for child, (parent, a, b) in self._scaled.items():  # limbs back to the subject's lengths
                k = self._spn.index(child)
                soma_len = float(np.linalg.norm(self.rest_joints[self.idx(child)] - self.rest_joints[self.idx(parent)]))
                self.scale[0, k] *= float(np.linalg.norm(self._rest_bvh[b] - self._rest_bvh[a])) / soma_len
            x = np.concatenate([x[:n_coeffs], self.scale[0, shoulders].numpy()])
        after = err(x)
        self.rest_joints = self.rest()
        self._set_offsets()
        self._set_rest_ground()
        self.fit_report = {"joints": [a for a, _, _ in pairs], "frames": int(n_frames), "err_before_mm": before,
                           "err_after_mm": after, "coeffs": int(n_coeffs),
                           "ankle_above_sole_mm": [round(1e3 * sole0, 1), round(1e3 * self._sole, 1)]}
        return self.fit_report

    def prepare(self) -> None:
        import torch

        with torch.no_grad():  # copies: SOMA-X keeps the tensors it was given (in-place edits would be missed)
            self.layer.prepare_identity(self.identity.clone(), scale_params=self.scale.clone())

    def rest(self) -> np.ndarray:
        import torch

        with torch.no_grad():
            z = self.layer.pose(torch.zeros(1, 77, 3), transl=torch.zeros(1, 3), apply_correctives=False)
        return z["joints"][0].double().numpy()

    def pose(self, rotmats: np.ndarray, transl: np.ndarray, verts: bool = True):
        import torch

        with torch.no_grad():
            out = self.layer.pose(torch.from_numpy(rotmats).float(), transl=torch.from_numpy(transl).float(),
                                  pose2rot=False, apply_correctives=False, fk_only=not verts)
        return out["joints"].double().numpy(), (out["vertices"].double().numpy() if verts else None)


def transfer(m: bvh.BvhMotion, keep: np.ndarray, body: Body) -> np.ndarray:
    """T-pose-relative SOMA local rotations ``[T, 77, 3, 3]`` from the BVH global frames."""
    g = m.rot[keep]
    t = len(keep)
    glob = np.zeros((t, 77, 3, 3))
    local = np.zeros((t, 77, 3, 3))
    for j, name in enumerate(body.names):
        p = body.parents[j]
        if name in body.rot_source:
            src = body.rot_source[name]
            glob[:, j] = g[:, m.index(src)] @ body.pre.get(src, np.eye(3)) @ body.offsets[j]
        else:
            glob[:, j] = glob[:, p] if p >= 0 else np.eye(3)
        local[:, j] = glob[:, j] if p < 0 else np.swapaxes(glob[:, p], -1, -2) @ glob[:, j]
    return local


def bvh_text(body: Body, local: np.ndarray, transl: np.ndarray, fps: float) -> str:
    """Kimodo SOMA77 BVH with the subject's offsets (``bvh_neutral_joints`` set to the subject's joints)."""
    import torch
    from kimodo.exports.bvh import motion_to_bvh

    sk = body.sk
    par = sk.joint_parents.clone()
    rest_std = torch.from_numpy(body.rest_joints)
    o = sk.global_rot_offsets.double()
    std_off = rest_std - rest_std[par.clamp(min=0)]
    bvh_off = torch.einsum("jba,jb->ja", o[par.clamp(min=0)], std_off)
    bvh_off[sk.root_idx] = 0.0
    joints = torch.zeros_like(bvh_off)
    for j in range(len(par)):
        if par[j] >= 0:
            joints[j] = joints[par[j]] + bvh_off[j]
    sk.bvh_neutral_joints = joints.to(sk.neutral_joints.dtype)
    return motion_to_bvh(torch.from_numpy(local).float(), torch.from_numpy(transl).float(), skeleton=sk, fps=fps)


def convert_clip(style: str, typ: str, span: tuple[int, int], body: Body, ground_align: str, ground_offset: float,
                 check_bvh: bool, batch: int = 1024, root_fit: str = "all") -> tuple[dict, str, dict]:
    src = STYLE_DIR / style / f"{style}_{typ}.bvh"
    m = bvh.load_bvh(src, to_world=np.eye(3), scale=bvh.CM_TO_M, start=span[0], stop=span[1])
    assert abs(m.fps - SRC_FPS) < 1e-6, m.fps
    keep = np.arange(0, m.num_frames, SRC_FPS // OUT_FPS)
    p_bvh = m.pos[keep]  # Y-up m
    t = len(keep)
    local = transfer(m, keep, body)
    si = [body.idx(a) for a, _ in POS_PAIRS]
    bi = [m.index(b) for _, b in POS_PAIRS]
    fit = ROOT_PAIRS if root_fit == "legs" else POS_PAIRS
    fsi, fbi = [body.idx(a) for a, _ in fit], [m.index(b) for _, b in fit]
    transl = np.zeros((t, 3))
    joints = np.zeros((t, 77, 3))
    low = np.zeros(t)
    for s in range(0, t, batch):
        e = min(s + batch, t)
        j, v = body.pose(local[s:e], np.zeros((e - s, 3)))
        tr = (p_bvh[s:e][:, fbi] - j[:, fsi]).mean(axis=1)
        transl[s:e] = tr
        joints[s:e] = j + tr[:, None]
        low[s:e] = v[:, :, 1].min(axis=1) + tr[:, 1]
    dz = {"constant": float(ground_offset), "none": 0.0}[ground_align]
    transl[:, 1] += dz
    joints[:, :, 1] += dz
    low += dz
    err = np.linalg.norm(joints[:, si] - p_bvh[:, bi], axis=-1)
    rec = {
        "clip": f"{style}_{typ}", "style": style, "type": typ, "frames": t, "fps": OUT_FPS,
        "source_span_60fps": list(span), "ground_offset_m": dz,
        "joint_err_mean_mm": float(1e3 * err.mean()), "joint_err_p99_mm": float(1e3 * np.percentile(err, 99)),
        "joint_err_by_joint_mm": {a: round(float(1e3 * err[:, k].mean()), 1) for k, (a, _) in enumerate(POS_PAIRS)},
        "lowest_vertex_p1_p5_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 5, 50])],
    }
    text = bvh_text(body, local, transl, OUT_FPS)
    if check_bvh:
        names, bpos = bvh.bvh_fk(text)
        bpos = bpos / 100.0  # cm -> m, Y-up as here
        order = [names.index(x) for x in body.names]
        rec["bvh_readback_max_mm"] = float(1e3 * np.abs(bpos[:, order] - joints).max())
    rotvec = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, 77, 3).astype(np.float32)
    arrays = {"poses": rotvec, "transl": transl.astype(np.float32)}
    meta = {"fps": np.float64(OUT_FPS), "up": np.str_("y"), "frame_start": np.int64(span[0]),
            "source_file": np.str_(rel(src)), "ground_offset_m": np.float64(dz),
            # the subject's rest pose, so that readers need no SOMA-X (EMR's human/soma.py)
            "rest_joints": body.rest_joints.astype(np.float32), "rest_ground_y": np.float64(body.rest_ground_y),
            "joint_parents": np.asarray(body.parents, dtype=np.int64)}
    return {"arrays": arrays, "meta": meta}, text, rec


def main() -> None:
    global STYLE_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--styles", nargs="*", default=None, help="style names (default: all)")
    ap.add_argument("--types", nargs="*", default=list(TYPES))
    ap.add_argument("--raw-dir", type=Path, default=STYLE_DIR, help="100STYLE release folder (Frame_Cuts.csv, <Style>/)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--ground-align", choices=("constant", "none"), default="constant")
    ap.add_argument("--ground-offset", type=float, default=None, help="metres added to the Hips height (constant)")
    ap.add_argument("--no-bvh", action="store_true", help="skip the SOMA BVH output")
    ap.add_argument("--root-fit", choices=("legs", "all"), default="all",
                    help="joints the Hips translation is fitted to: hips/knees/ankles (legs) or every pair (all)")
    ap.add_argument("--foot-offset", choices=("bone", "flat"), default="flat",
                    help="rest offset of the ankles: align the ankle -> toe bone (bone) or keep the flat-foot "
                         "identity (flat), see FOOT_JOINTS")
    ap.add_argument("--check-bvh", action="store_true", help="read each written BVH back and report the error")
    ap.add_argument("--windows", default=None,
                    help="a split with 'windows_60fps' {clip: [start, stop]} (a name in configs/benchmarks/, e.g. "
                         "100style_bench800, or a JSON path): convert exactly these clips and windows")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th clip starting at i (parallel runs)")
    args = ap.parse_args()
    if args.ground_align == "constant" and args.ground_offset is None:
        ap.error("--ground-align constant needs --ground-offset (see the module docstring)")
    STYLE_DIR = args.raw_dir
    import torch
    from soma.io import save_soma_npz

    torch.set_num_threads(1)
    cuts = frame_cuts(STYLE_DIR / "Frame_Cuts.csv")
    styles = args.styles or sorted({s for s, _ in cuts})
    todo = [(s, t) for s in styles for t in args.types if (s, t) in cuts]
    if args.windows is not None:
        spans = read_windows(args.windows)
        cuts = {tuple(k.rsplit("_", 1)): (int(a), int(b)) for k, (a, b) in spans.items()}
        todo = [(s, t) for s, t in sorted(cuts) if (args.styles is None or s in args.styles) and t in args.types]
    i, n = (int(x) for x in args.shard.split("/"))
    todo = todo[i::n]
    body = Body(rest_positions(STYLE_DIR / todo[0][0] / f"{todo[0][0]}_{todo[0][1]}.bvh"), args.foot_offset)
    converter = {"tool": "convert_100style_to_soma", "body_model": "SOMA-X soma identity (PCA 0) + bone-length scales",
                 "rig": "SOMA 78-joint (enable_procedural_transforms=False), no correctives",
                 "ground_align": args.ground_align, "ground_offset_m": args.ground_offset, "fps": OUT_FPS,
                 "foot_offset": args.foot_offset, "root_fit": args.root_fit,
                 "frames": "Frame_Cuts.csv [START, STOP), every 2nd frame", "up": "y", "unit": "meters"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    orient = body.orient[0] if isinstance(body.orient, tuple) else body.orient
    for style, typ in todo:
        t0 = time.perf_counter()
        data, text, rec = convert_clip(style, typ, cuts[(style, typ)], body, args.ground_align,
                                       args.ground_offset or 0.0, args.check_bvh, root_fit=args.root_fit)
        out = args.out_dir / f"{style}_{typ}.npz"
        # SOMA-X's convention (tools/convert_amass_to_soma.py): poses / names with the virtual Root
        # (identity) at index 0, the full 78-joint orient; keep_root=False strips Root from the poses.
        poses = data["arrays"]["poses"]
        poses = np.concatenate([np.zeros_like(poses[:, :1]), poses], axis=1)
        save_soma_npz(out, poses, data["arrays"]["transl"], joint_names=["Root"] + body.names,
                      identity_model_type="soma", identity_coeffs=body.identity.numpy(),
                      scale_params=body.scale.numpy(), joint_orient=orient.detach().numpy(), unit="meters",
                      keep_root=False,
                      extra_arrays={**data["meta"], "converter": np.str_(json.dumps(converter, sort_keys=True))})
        if not args.no_bvh:
            (args.out_dir / f"{style}_{typ}.bvh").write_text(text, encoding="utf-8")
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        rec["output"] = rel(out)
        recs.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("clip", "frames", "joint_err_mean_mm", "joint_err_p99_mm",
                                                  "lowest_vertex_p1_p5_p50_mm", "bvh_readback_max_mm", "wall_s")}),
              flush=True)
    name = "conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json"
    (args.out_dir / name).write_text(json.dumps({"converter": converter, "bone_scales": body.scale_report,
                                                 "clips": recs}, indent=1))


if __name__ == "__main__":
    main()
