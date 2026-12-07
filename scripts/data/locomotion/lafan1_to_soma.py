"""Convert LAFAN1 BVH clips directly to SOMA (no SMPL / SMPL-X anywhere in the chain).

The same rotation transfer as ``100style_to_soma.py`` (its ``Body`` and BVH writer), with
LAFAN1's rig:

1. Joint frames: LAFAN1's zero-rotation pose lays every bone along its joint's local x axis, so its
   rest frames are not world-aligned. Each LAFAN1 joint gets a fixed frame change ``PRE`` (a 90-deg
   rotation; ``G_bvh @ PRE`` is world-aligned in a T-pose facing +z), the same for every clip and
   subject: estimated from the T-pose that opens every clip (frame 0, heading removed, averaged over
   the 77 clips) and snapped to the nearest 90-deg rotation (the frame-0 poses deviate from it by the
   performers' own T-pose: knees, toe-out, forearm and hand roll). The ankles also take the rig's foot
   pitch (``FOOT_PITCH_DEG``): a LAFAN1 foot standing flat has its frame pitched 20 deg toe-down from
   the snapped one (median over the 77 opening T-poses, both feet), so without it a flat BVH foot
   became a SOMA foot tilted 20 deg toe-down on top of SOMA's own flat foot (stance ankles 4 cm high).
2. Body: SOMA-X ``soma`` identity (PCA 0), thigh / shank / upper arm / forearm scaled to each
   subject's BVH bones (LAFAN1 has 5 subjects); rest offsets ``O_j`` align SOMA's rest bones with the
   subject's in the virtual T-pose (``G = PRE^T``); the ankles keep flat feet (``--foot-offset flat``).
   SOMA joint global rotation = ``G_bvh @ PRE @ O_j``.
3. Trunk (``--fit-trunk``, default): SOMA's scale parameters cover the limbs only, so the neutral trunk,
   neck and shoulders sat up to 9 cm from the subject's joints. Per subject, SOMA's identity PCA
   (32 coefficients) and the shoulder widths are fitted so that, after the rotation transfer, the hip,
   knee, ankle, neck, head, shoulder, elbow and wrist joints match the BVH's relative to the hip centre
   on frames of the subject's own clips, keeping the ankle's height above the sole (the ground placement
   rests on it), which about halves the root-relative distance to the BVH joints.
4. Root: Hips translation fitted per frame to the hips, knees and ankles (``--root-fit legs``,
   default; ``all`` adds toes, neck, head and arms, the fit the 100STYLE release keeps).
5. Ground: per clip, a constant height so that the lowest SOMA mesh vertex of frame 0 (the opening
   T-pose, standing) is at y = 0 (as UMR's LAFAN1 SMPL-X sample and ``lafan1_to_smplx.py``).
6. Toes (``--toe-lift``, default): LAFAN1's toe joints are not animated (the same 21.5 deg on every
   frame of every clip), so at push-off, with the heel up, SOMA's toes turned with the foot and went
   up to 5 cm through the floor (toes below -5 mm on a quarter of the frames). Per frame and foot the
   toes bend up about the toe joint's lateral axis by the smallest angle, at most ``TOE_LIFT_MAX_DEG``,
   that keeps every toe vertex at or above the floor. Only the toe rotation changes: the toe-joint
   (ToeBase) and ankle positions, which EMR tracks, stay as they were.

LAFAN1 (Ubisoft La Forge) is CC BY-NC-ND 4.0: the conversion is for local, non-commercial use and is
not to be published.

Input: ``<data>/raw_datasets/locomotion/lafan1/*.bvh`` (``--raw-dir``). Outputs per clip in
``<data>/datasets/locomotion/lafan1_soma/``: ``<clip>.npz`` (SOMA-X ``save_soma_npz`` plus ``fps``,
``up`` "y", ``frame_start`` 0, ``source_file``, ``ground_offset_m``, ``rest_joints``,
``rest_ground_y``, ``joint_parents``, as the 100STYLE release), ``<clip>.bvh`` (Kimodo SOMA77 BVH,
skipped with ``--no-bvh``) and ``conversion_summary[_i].json``.

Run with the SOMA-X conversion env, from the repository root::

    third_party/SOMA-X/.venv_convert/bin/python scripts/data/locomotion/lafan1_to_soma.py \\
        --clips walk1_subject1 dance1_subject2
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
rel = roots.rel
_soma = roots.load_sibling("100style_to_soma")
Body, bvh_text, transfer = _soma.Body, _soma.bvh_text, _soma.transfer

LAFAN1_BVH_DIR = roots.RAW_DIR / "lafan1"  # --raw-dir
OUT_DIR = roots.DATASETS_DIR / "lafan1_soma"
FPS = 30
ROT_SOURCE = {
    "Hips": "Hips", "Spine1": "Spine", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Neck", "Head": "Head",
    "LeftShoulder": "LeftShoulder", "LeftArm": "LeftArm", "LeftForeArm": "LeftForeArm", "LeftHand": "LeftHand",
    "RightShoulder": "RightShoulder", "RightArm": "RightArm", "RightForeArm": "RightForeArm", "RightHand": "RightHand",
    "LeftLeg": "LeftUpLeg", "LeftShin": "LeftLeg", "LeftFoot": "LeftFoot", "LeftToeBase": "LeftToe",
    "RightLeg": "RightUpLeg", "RightShin": "RightLeg", "RightFoot": "RightFoot", "RightToeBase": "RightToe",
}
BONE_CHILD = {
    "Spine1": ("Spine2", "Spine1"), "Spine2": ("Chest", "Spine2"), "Chest": ("Neck1", "Neck"), "Neck1": ("Head", "Head"),
    "LeftShoulder": ("LeftArm", "LeftArm"), "LeftArm": ("LeftForeArm", "LeftForeArm"),
    "LeftForeArm": ("LeftHand", "LeftHand"),
    "RightShoulder": ("RightArm", "RightArm"), "RightArm": ("RightForeArm", "RightForeArm"),
    "RightForeArm": ("RightHand", "RightHand"),
    "LeftLeg": ("LeftShin", "LeftLeg"), "LeftShin": ("LeftFoot", "LeftFoot"), "LeftFoot": ("LeftToeBase", "LeftToe"),
    "RightLeg": ("RightShin", "RightLeg"), "RightShin": ("RightFoot", "RightFoot"),
    "RightFoot": ("RightToeBase", "RightToe"),
}
SCALED = {
    "LeftShin": ("LeftLeg", "LeftUpLeg", "LeftLeg"), "RightShin": ("RightLeg", "RightUpLeg", "RightLeg"),
    "LeftFoot": ("LeftShin", "LeftLeg", "LeftFoot"), "RightFoot": ("RightShin", "RightLeg", "RightFoot"),
    "LeftForeArm": ("LeftArm", "LeftArm", "LeftForeArm"), "RightForeArm": ("RightArm", "RightArm", "RightForeArm"),
    "LeftHand": ("LeftForeArm", "LeftForeArm", "LeftHand"), "RightHand": ("RightForeArm", "RightForeArm", "RightHand"),
}
POS_PAIRS = (("LeftLeg", "LeftUpLeg"), ("RightLeg", "RightUpLeg"), ("LeftShin", "LeftLeg"), ("RightShin", "RightLeg"),
             ("LeftFoot", "LeftFoot"), ("RightFoot", "RightFoot"), ("LeftToeBase", "LeftToe"),
             ("RightToeBase", "RightToe"), ("Neck1", "Neck"), ("Head", "Head"), ("LeftArm", "LeftArm"),
             ("RightArm", "RightArm"), ("LeftForeArm", "LeftForeArm"), ("RightForeArm", "RightForeArm"),
             ("LeftHand", "LeftHand"), ("RightHand", "RightHand"))
ROOT_PAIRS = POS_PAIRS[:6]
# --fit-trunk: per subject, SOMA's trunk, neck and shoulders fitted (identity PCA, shoulder widths) so the
# joints below match the BVH's relative to the hip centre on frames of the subject's own clips (every
# FIT_STRIDE-th frame of up to FIT_CLIPS clips); without it SOMA keeps the neutral trunk.
TRUNK_FIT = [(a, b, 0.0 if "Toe" in a else 1.0) for a, b in POS_PAIRS]
FIT_CLIPS, FIT_STRIDE = 4, 90
# LAFAN1 joint -> fixed frame change (rows of the 90-deg rotation; see step 1 of the module docstring).
_TRUNK = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]
_LEG = [[0, -1, 0], [0, 0, 1], [-1, 0, 0]]
_FOOT = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
_LARM = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
_RARM = [[-1, 0, 0], [0, 0, -1], [0, -1, 0]]
# Rig foot pitch (deg, about the ankle's lateral axis): the snapped ankle frame of a flat standing foot
# is pitched this far toe-down (opening T-poses, per-clip median 20.1 / 19.8 deg left / right, IQR 18-22).
FOOT_PITCH_DEG = 20.0
TOE_LIFT_MAX_DEG = 60.0  # toe dorsiflexion cap of --toe-lift (a standing toe-off reaches about 40-50 deg)
PRE = {name: np.array(rows, dtype=np.float64) for name, rows in {
    "Hips": _TRUNK, "Spine": _TRUNK, "Spine1": _TRUNK, "Spine2": _TRUNK, "Neck": _TRUNK, "Head": _TRUNK,
    "LeftUpLeg": _LEG, "LeftLeg": _LEG, "RightUpLeg": _LEG, "RightLeg": _LEG,
    "LeftFoot": _FOOT, "LeftToe": _FOOT, "RightFoot": _FOOT, "RightToe": _FOOT,
    "LeftShoulder": _LARM, "LeftArm": _LARM, "LeftForeArm": _LARM, "LeftHand": _LARM,
    "RightShoulder": _RARM, "RightArm": _RARM, "RightForeArm": _RARM, "RightHand": _RARM}.items()}
for _ankle in ("LeftFoot", "RightFoot"):  # a flat BVH foot -> world-aligned frame -> SOMA's flat rest foot
    PRE[_ankle] = PRE[_ankle] @ Rotation.from_euler("x", -FOOT_PITCH_DEG, degrees=True).as_matrix()


def virtual_rest(path: Path) -> dict[str, np.ndarray]:
    """The subject's joints (m, Y-up) in the T-pose with world-aligned frames: every joint's global
    rotation ``PRE^T``, the BVH bone offsets."""
    names, parents, offsets, *_ = bvh.parse_bvh(path)
    pos = np.zeros((len(names), 3))
    for k, p in enumerate(parents):
        if p >= 0:
            pos[k] = pos[p] + PRE[names[p]].T @ (np.asarray(offsets[k]) * bvh.CM_TO_M)
    return dict(zip(names, pos, strict=True))


def global_rotations(local: np.ndarray, parents: list[int]) -> np.ndarray:
    """Global joint rotations ``[T, 77, 3, 3]`` of T-pose-relative local rotations (world-aligned rest frames)."""
    glob = np.empty_like(local)
    for j, p in enumerate(parents):
        glob[:, j] = local[:, j] if p < 0 else glob[:, p] @ local[:, j]
    return glob


TOE_AHEAD_M = 0.01  # toe vertices: at least this far in front of the toe joint (rest pose)


def toe_vertices(body: Body) -> dict[str, np.ndarray]:
    """Per side, the low-LOD vertices of the toes in the rest pose: nearest to ToeBase or ToeEnd and at least
    ``TOE_AHEAD_M`` in front of the toe joint (the forefoot behind it turns with the foot, not the toes)."""
    j, v = body.pose(np.repeat(np.eye(3)[None, None], len(body.names), axis=1), np.zeros((1, 3)))
    j, v = j[0], v[0]
    near = np.argmin(((v[:, None] - j[None]) ** 2).sum(-1), axis=1)
    out = {}
    for side in ("Left", "Right"):
        tb = body.idx(f"{side}ToeBase")
        ahead = v[:, 2] - j[tb, 2] >= TOE_AHEAD_M  # the rest pose faces +z
        out[side] = np.flatnonzero(np.isin(near, [tb, body.idx(f"{side}ToeEnd")]) & ahead)
    return out


def lift_toes(body: Body, local: np.ndarray, transl: np.ndarray, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Bend each foot's toes up by the smallest angle (<= ``TOE_LIFT_MAX_DEG``) that keeps every toe vertex at or
    above the floor (y = 0), see step 6 of the module docstring. Returns the new local rotations and the angles
    ``[T, 2]`` (deg, left / right)."""
    local = local.copy()
    tv = toe_vertices(body)
    cap = np.radians(TOE_LIFT_MAX_DEG)
    angles = np.zeros((len(local), 2))
    for s in range(0, len(local), batch):
        e = min(s + batch, len(local))
        j, v = body.pose(local[s:e], transl[s:e])
        glob = global_rotations(local[s:e], body.parents)
        for k, side in enumerate(("Left", "Right")):
            ti, fi = body.idx(f"{side}ToeBase"), body.idx(f"{side}Foot")
            a = -glob[:, ti, :, 0]  # toes up: about -x of the toe frame (the rest foot points +z, y up)
            r = v[:, tv[side]] - j[:, ti, None]  # toe vertices about the toe joint
            along = (r * a[:, None]).sum(-1, keepdims=True) * a[:, None]
            perp = r - along
            # height of a toe vertex after a turn by theta: c + A cos(theta) + B sin(theta)
            c = j[:, ti, None, 1] + along[..., 1]
            amp_a, amp_b = perp[..., 1], np.cross(a[:, None], perp)[..., 1]
            amp = np.hypot(amp_a, amp_b)
            below = c + amp_a < 0
            with np.errstate(invalid="ignore", divide="ignore"):
                half = np.arccos(np.clip(-c / amp, -1.0, 1.0))
                need = np.arctan2(amp_b, amp_a) - half  # first angle >= 0 at which the vertex reaches the floor
            # vertices the toe turn cannot lift (out of reach, or only by turning the other way) are left alone
            need = np.where(below & (need >= 0) & (c + amp >= 0), need, 0.0)
            theta = np.minimum(need.max(axis=1), cap)
            if theta.any():
                axis = np.einsum("tji,tj->ti", glob[:, fi], a)  # the same axis in the foot's frame
                lift = Rotation.from_rotvec(axis * theta[:, None]).as_matrix()
                local[s:e, ti] = lift @ local[s:e, ti]
            angles[s:e, k] = np.degrees(theta)
    return local, angles


def convert_clip(path: Path, body: Body, check_bvh: bool, root_fit: str, toe_lift: bool = True,
                 batch: int = 1024) -> tuple[dict, str, dict]:
    m = bvh.load_bvh(path, to_world=np.eye(3), scale=bvh.CM_TO_M)
    assert abs(m.fps - FPS) < 1e-6, m.fps
    keep = np.arange(m.num_frames)
    p_bvh = m.pos
    t = len(keep)
    local = transfer(m, keep, body)
    si, bi = [body.idx(a) for a, _ in POS_PAIRS], [m.index(b) for _, b in POS_PAIRS]
    fit = ROOT_PAIRS if root_fit == "legs" else POS_PAIRS
    fsi, fbi = [body.idx(a) for a, _ in fit], [m.index(b) for _, b in fit]
    transl, joints, low = np.zeros((t, 3)), np.zeros((t, 77, 3)), np.zeros(t)
    for s in range(0, t, batch):
        e = min(s + batch, t)
        j, v = body.pose(local[s:e], np.zeros((e - s, 3)))
        tr = (p_bvh[s:e][:, fbi] - j[:, fsi]).mean(axis=1)
        transl[s:e], joints[s:e] = tr, j + tr[:, None]
        low[s:e] = v[:, :, 1].min(axis=1) + tr[:, 1]
    dz = -float(low[0])  # frame 0: the opening T-pose, standing
    transl[:, 1] += dz
    joints[:, :, 1] += dz
    low += dz
    toe_deg = np.zeros((t, 2))
    if toe_lift:
        local, toe_deg = lift_toes(body, local, transl, batch)
        for s in range(0, t, batch):
            e = min(s + batch, t)
            j, v = body.pose(local[s:e], transl[s:e])
            joints[s:e], low[s:e] = j, v[:, :, 1].min(axis=1)
    err = np.linalg.norm(joints[:, si] - p_bvh[:, bi], axis=-1)
    rec = {"clip": path.stem, "frames": t, "fps": FPS, "ground_offset_m": round(dz, 5),
           "joint_err_mean_mm": float(1e3 * err.mean()), "joint_err_p99_mm": float(1e3 * np.percentile(err, 99)),
           "joint_err_by_joint_mm": {a: round(float(1e3 * err[:, k].mean()), 1) for k, (a, _) in enumerate(POS_PAIRS)},
           "lowest_vertex_p1_p5_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 5, 50])],
           "toe_lift_frames_pct": round(float(100 * (toe_deg > 0).mean()), 1),
           "toe_lift_deg_p50_p99_max": [round(float(x), 1) for x in np.percentile(toe_deg[toe_deg > 0], [50, 99, 100])]
           if (toe_deg > 0).any() else [0.0, 0.0, 0.0]}
    text = bvh_text(body, local, transl, FPS)
    if check_bvh:
        names, bpos = bvh.bvh_fk(text)
        order = [names.index(x) for x in body.names]
        rec["bvh_readback_max_mm"] = float(1e3 * np.abs(bpos[:, order] / 100.0 - joints).max())
    rotvec = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, 77, 3).astype(np.float32)
    meta = {"fps": np.float64(FPS), "up": np.str_("y"), "frame_start": np.int64(0), "source_file": np.str_(rel(path)),
            "ground_offset_m": np.float64(dz), "rest_joints": body.rest_joints.astype(np.float32),
            "rest_ground_y": np.float64(body.rest_ground_y), "joint_parents": np.asarray(body.parents, dtype=np.int64)}
    return {"arrays": {"poses": rotvec, "transl": transl.astype(np.float32)}, "meta": meta}, text, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*", default=None, help="clip names (default: every BVH in the LAFAN1 folder)")
    ap.add_argument("--raw-dir", type=Path, default=LAFAN1_BVH_DIR, help="folder of the LAFAN1 BVH files")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--root-fit", choices=("legs", "all"), default="legs")
    ap.add_argument("--foot-offset", choices=("bone", "flat"), default="flat")
    ap.add_argument("--no-bvh", action="store_true", help="skip the SOMA BVH output")
    ap.add_argument("--toe-lift", action=argparse.BooleanOptionalAction, default=True,
                    help="bend the (unanimated) toes up where they would go through the floor, see step 6")
    ap.add_argument("--fit-trunk", action=argparse.BooleanOptionalAction, default=True,
                    help="fit SOMA's trunk, neck and shoulders to each subject (identity PCA), see TRUNK_FIT")
    ap.add_argument("--check-bvh", action="store_true", help="read each written BVH back and report the error")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th clip starting at i (parallel runs)")
    args = ap.parse_args()
    import torch
    from soma.io import save_soma_npz

    torch.set_num_threads(1)
    clips = args.clips or sorted(p.stem for p in args.raw_dir.glob("*.bvh"))
    i, n = (int(x) for x in args.shard.split("/"))
    clips = clips[i::n]
    rig = {"rot_source": ROT_SOURCE, "bone_child": BONE_CHILD, "scaled": SCALED, "pre": PRE}
    converter = {"tool": "convert_lafan1_to_soma", "body_model": "SOMA-X soma identity (PCA 0) + bone-length scales",
                 "rig": "SOMA 78-joint (enable_procedural_transforms=False), no correctives", "fps": FPS,
                 "foot_offset": args.foot_offset, "root_fit": args.root_fit, "fit_trunk": args.fit_trunk,
                 "toe_lift_max_deg": TOE_LIFT_MAX_DEG if args.toe_lift else None,
                 "ground": "per clip: lowest mesh vertex of frame 0 at y = 0", "up": "y", "unit": "meters"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    bodies: dict[str, Body] = {}
    recs = []
    for clip in clips:
        t0 = time.perf_counter()
        src = args.raw_dir / f"{clip}.bvh"
        subject = clip.rsplit("_", 1)[1]
        if subject not in bodies:
            bodies[subject] = Body(virtual_rest(src), args.foot_offset, rig)
            if args.fit_trunk:
                own = sorted(p for p in args.raw_dir.glob(f"*_{subject}.bvh"))[:FIT_CLIPS]
                samples = []
                for f in own:
                    m = bvh.load_bvh(f, to_world=np.eye(3), scale=bvh.CM_TO_M)
                    samples.append((m, np.arange(0, m.num_frames, FIT_STRIDE)))
                print(json.dumps({"subject": subject, "trunk_fit": bodies[subject].fit_to_motion(samples, TRUNK_FIT)}),
                      flush=True)
        body = bodies[subject]
        data, text, rec = convert_clip(src, body, args.check_bvh, args.root_fit, args.toe_lift)
        out = args.out_dir / f"{clip}.npz"
        poses = np.concatenate([np.zeros_like(data["arrays"]["poses"][:, :1]), data["arrays"]["poses"]], axis=1)
        orient = body.orient[0] if isinstance(body.orient, tuple) else body.orient
        save_soma_npz(out, poses, data["arrays"]["transl"], joint_names=["Root"] + body.names,
                      identity_model_type="soma", identity_coeffs=body.identity.numpy(),
                      scale_params=body.scale.numpy(), joint_orient=orient.detach().numpy(), unit="meters",
                      keep_root=False, extra_arrays={**data["meta"], "converter": np.str_(json.dumps(converter, sort_keys=True))})
        if not args.no_bvh:
            (args.out_dir / f"{clip}.bvh").write_text(text, encoding="utf-8")
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        rec["output"] = rel(out)
        recs.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("clip", "frames", "joint_err_mean_mm", "joint_err_p99_mm",
                                                  "lowest_vertex_p1_p5_p50_mm", "toe_lift_frames_pct",
                                                  "toe_lift_deg_p50_p99_max", "bvh_readback_max_mm", "wall_s")}), flush=True)
    name = "conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json"
    (args.out_dir / name).write_text(json.dumps({"converter": converter, "bone_scales": {s: b.scale_report for s, b in bodies.items()},
                                                 "trunk_fit": {s: getattr(b, "fit_report", None) for s, b in bodies.items()},
                                                 "clips": recs}, indent=1))


if __name__ == "__main__":
    main()
