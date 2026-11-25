"""Convert 100STYLE BVH clips to SMPL-X (AMASS-style npz), the input every baseline reads.

100STYLE (Mason et al. 2022, Zenodo 8127870, CC BY 4.0) is one performer in 100 styles, 60 fps,
Y-up centimetres, rest pose a T-pose with world-aligned joint frames. The conversion follows
``lafan_to_smplx`` (rotation transfer, used for LAFAN1) with what 100STYLE needs on top:

1. Frames: the official ``Frame_Cuts.csv`` span of each clip ``[START, STOP)``, every second frame
   (60 -> 30 fps, the LAFAN1 rate).
2. Body shape: 16 SMPL-X betas fitted once to the performer's limb lengths (thigh, shank, upper
   arm, forearm, pelvis -> neck). Not fitted, because the BVH joints sit at other anatomical points
   than SMPL-X's: hip / shoulder widths, ankle -> toe (BVH 21 cm to near the toe tip, SMPL-X 15 cm
   to the ball) and neck -> head (BVH 9 cm to the skull base, SMPL-X 17 cm).
3. Rotations: the SMPL-X joint frames follow the BVH bones. Each SMPL-X joint ``j`` takes the global
   rotation of its BVH joint times a rest offset ``O_j`` (the smallest rotation taking the SMPL-X
   rest bone direction onto the BVH rest bone direction; SMPL-X's rest arms hang ~15 deg below the
   BVH's horizontal T-pose and its legs are spread), ``local_j = (G_p O_p)^T G_j O_j``. The BVH has
   four chest joints and SMPL-X three spine joints: spine3 takes Chest4 (Chest3's rotation is
   folded into it).
4. Root: global orientation ``C @ G_hips @ O_pelvis`` with ``C`` the Y-up -> Z-up rotation; the
   translation puts the centroid of the mapped joints on the BVH's, per frame (``--root-fit all``,
   default, as ``lafan_to_smplx`` matches all-joint centroids and as the benchmark data is made;
   ``legs``: hips, knees and ankles only, which avoids lifting stooped poses).
5. Ground: the BVH floor is z = 0 in every clip; the joint-centroid placement leaves the SMPL-X
   sole a constant ~1 cm below it (standing ID clips: lowest vertex -10.4 to -14.7 mm on every
   frame). ``--ground-align constant`` (default) raises ``trans`` by one dataset-wide
   ``--ground-offset`` (m): the median lowest-vertex height of the 100 ID (idle) clips without
   alignment, measured with ``--ground-align none --types ID``. The LAFAN1 conversion's rule (frame
   0's lowest vertex at z = 0) is available as ``first_frame_mesh_min`` but misplaces 100STYLE's
   running clips, whose cut spans can start in a flight phase (Aeroplane_SR sank 37 mm).
   Per-clip quality numbers go to the summary: joint position error to the BVH (mapped joints) and
   lowest-vertex height percentiles.

Run with the lafan_to_smplx environment (smplx, torch, scipy), from the repository root::

    third_party/lafan_to_smplx/.venv/bin/python scripts/data/locomotion/100style_to_smplx.py \\
        --styles Aeroplane Akimbo --types FW --ground-offset 0.0069

Input: ``<data>/raw_datasets/locomotion/100style/100STYLE/`` (``--raw-dir``). Output:
``<data>/datasets/locomotion/100style_smplx/<Style>_<TYPE>.npz`` and ``conversion_summary.json``
(paths stored relative to the data root). SMPL-X conversions are not to be published (MPI licence).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only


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

STYLE_DIR = roots.RAW_DIR / "100style" / "100STYLE"  # --raw-dir
OUT_DIR = roots.DATASETS_DIR / "100style_smplx"
BODY_MODEL_ROOT = roots.BODY_MODELS_DIR  # contains the "smplx" folder; --body-models
TYPES = ("BR", "BW", "FR", "FW", "ID", "SR", "SW", "TR1", "TR2", "TR3")
SRC_FPS, OUT_FPS = 60, 30

SMPLX_JOINTS = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
                "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
                "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
SMPLX_PARENT = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
# BVH joint whose global frame each SMPL-X joint follows.
ROT_SOURCE = {
    "pelvis": "Hips", "left_hip": "LeftHip", "right_hip": "RightHip", "spine1": "Chest", "left_knee": "LeftKnee",
    "right_knee": "RightKnee", "spine2": "Chest2", "left_ankle": "LeftAnkle", "right_ankle": "RightAnkle",
    "spine3": "Chest4", "left_foot": "LeftToe", "right_foot": "RightToe", "neck": "Neck",
    "left_collar": "LeftCollar", "right_collar": "RightCollar", "head": "Head", "left_shoulder": "LeftShoulder",
    "right_shoulder": "RightShoulder", "left_elbow": "LeftElbow", "right_elbow": "RightElbow",
    "left_wrist": "LeftWrist", "right_wrist": "RightWrist",
}
# Bone of each SMPL-X joint for the rest offset: (SMPL-X child, BVH child); joints not listed
# (branching or leaf joints) keep the identity offset.
BONE_CHILD = {
    "left_hip": ("left_knee", "LeftKnee"), "right_hip": ("right_knee", "RightKnee"),
    "left_knee": ("left_ankle", "LeftAnkle"), "right_knee": ("right_ankle", "RightAnkle"),
    "left_ankle": ("left_foot", "LeftToe"), "right_ankle": ("right_foot", "RightToe"),
    "spine1": ("spine2", "Chest2"), "spine2": ("spine3", "Chest4"), "spine3": ("neck", "Neck"),
    "neck": ("head", "Head"),
    "left_collar": ("left_shoulder", "LeftShoulder"), "right_collar": ("right_shoulder", "RightShoulder"),
    "left_shoulder": ("left_elbow", "LeftElbow"), "right_shoulder": ("right_elbow", "RightElbow"),
    "left_elbow": ("left_wrist", "LeftWrist"), "right_elbow": ("right_wrist", "RightWrist"),
}
# Joints compared by position (translation fit and the error report): no spine joints, whose
# SMPL-X and BVH locations differ by definition.
POS_PAIRS = (("pelvis", "Hips"), ("left_hip", "LeftHip"), ("right_hip", "RightHip"), ("left_knee", "LeftKnee"),
             ("right_knee", "RightKnee"), ("left_ankle", "LeftAnkle"), ("right_ankle", "RightAnkle"),
             ("left_foot", "LeftToe"), ("right_foot", "RightToe"), ("neck", "Neck"), ("head", "Head"),
             ("left_shoulder", "LeftShoulder"), ("right_shoulder", "RightShoulder"), ("left_elbow", "LeftElbow"),
             ("right_elbow", "RightElbow"), ("left_wrist", "LeftWrist"), ("right_wrist", "RightWrist"))
# Root translation fit of --root-fit legs: hips, knees, ankles (see 100style_to_soma.py ROOT_PAIRS).
ROOT_PAIRS = (("left_hip", "LeftHip"), ("right_hip", "RightHip"), ("left_knee", "LeftKnee"), ("right_knee", "RightKnee"),
              ("left_ankle", "LeftAnkle"), ("right_ankle", "RightAnkle"))
# Limb lengths the betas are fitted to: (SMPL-X a, SMPL-X b, BVH a, BVH b).
LIMBS = (("left_hip", "left_knee", "LeftHip", "LeftKnee"), ("right_hip", "right_knee", "RightHip", "RightKnee"),
         ("left_knee", "left_ankle", "LeftKnee", "LeftAnkle"), ("right_knee", "right_ankle", "RightKnee", "RightAnkle"),
         ("left_shoulder", "left_elbow", "LeftShoulder", "LeftElbow"),
         ("right_shoulder", "right_elbow", "RightShoulder", "RightElbow"),
         ("left_elbow", "left_wrist", "LeftElbow", "LeftWrist"), ("right_elbow", "right_wrist", "RightElbow", "RightWrist"),
         ("pelvis", "neck", "Hips", "Neck"))
Y_UP_TO_Z_UP = bvh.Y_UP_TO_Z_UP


def frame_cuts(path: Path) -> dict[tuple[str, str], tuple[int, int]]:
    out = {}
    for r in csv.DictReader(path.open()):
        for t in TYPES:
            a, b = r[f"{t}_START"], r[f"{t}_STOP"]
            if a != "N/A":
                out[(r["STYLE_NAME"], t)] = (int(a), int(b))
    return out


def rest_positions(path: Path) -> dict[str, np.ndarray]:
    """BVH rest-pose joint positions (m, Y-up) from the offsets."""
    names, parents, offsets, *_ = bvh.parse_bvh(path)
    pos = np.zeros((len(names), 3))
    for k, p in enumerate(parents):
        pos[k] = offsets[k] * bvh.CM_TO_M + (pos[p] if p >= 0 else 0.0)
    return dict(zip(names, pos))


def read_windows(split: str) -> dict[str, list[int]]:
    """``{clip: [start, stop)}`` (60 fps source frames) of a split: a name in
    ``extreme_motion_retargeting/configs/benchmarks/`` or a JSON path."""
    p = Path(split)
    if not p.suffix:
        p = roots.REPO_ROOT / "extreme_motion_retargeting" / "configs" / "benchmarks" / f"{split}.json"
    d = json.loads(p.read_text())
    w = d.get("windows_60fps", d.get("spans_60fps"))
    if w is None:
        raise SystemExit(f"{p.name}: no windows_60fps")
    return dict(w) if isinstance(w, list) else w


def body_model(betas=None, batch_size: int = 1):
    import smplx
    import torch

    kw = {} if betas is None else {"betas": torch.as_tensor(np.asarray(betas, np.float32)).reshape(1, -1)}
    return smplx.create(str(BODY_MODEL_ROOT), model_type="smplx", gender="neutral", use_pca=False, num_betas=16,
                        batch_size=batch_size, **kw)


def fit_betas(rest: dict[str, np.ndarray], reg: float = 1e-3) -> tuple[np.ndarray, dict]:
    """16 betas whose zero-pose limb lengths match the BVH's (least squares, L2 regularised)."""
    import torch

    bm = body_model()
    idx = {n: i for i, n in enumerate(SMPLX_JOINTS)}
    target = torch.tensor([np.linalg.norm(rest[c] - rest[d]) for _, _, c, d in LIMBS], dtype=torch.float32)
    betas = torch.zeros(1, 16, requires_grad=True)
    opt = torch.optim.LBFGS([betas], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def lengths(b):
        j = bm(betas=b).joints[0, :22]
        return torch.stack([torch.linalg.norm(j[idx[a]] - j[idx[b2]]) for a, b2, _, _ in LIMBS])

    def closure():
        opt.zero_grad()
        loss = ((lengths(betas) - target) ** 2).sum() + reg * (betas ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        before, after = lengths(torch.zeros(1, 16)), lengths(betas)
    report = {f"{c}-{d}": {"bvh_m": round(float(t), 4), "smplx_m": round(float(a), 4), "beta0_m": round(float(b0), 4)}
              for (_, _, c, d), t, a, b0 in zip(LIMBS, target, after, before)}
    return betas.detach().numpy()[0], report


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation matrix taking direction ``a`` onto direction ``b``."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    rv = v / np.linalg.norm(v) * np.arctan2(np.linalg.norm(v), c)
    return Rotation.from_rotvec(rv).as_matrix()


def rest_offsets(rest: dict[str, np.ndarray], smplx_rest: np.ndarray) -> np.ndarray:
    """``O_j`` for every SMPL-X joint (``[22, 3, 3]``), see the module docstring."""
    idx = {n: i for i, n in enumerate(SMPLX_JOINTS)}
    out = np.repeat(np.eye(3)[None], len(SMPLX_JOINTS), axis=0)
    for j, (cx, cb) in BONE_CHILD.items():
        d_x = smplx_rest[idx[cx]] - smplx_rest[idx[j]]
        d_b = rest[cb] - rest[ROT_SOURCE[j]]
        out[idx[j]] = min_rotation(d_x, d_b)
    return out


def convert_clip(style: str, typ: str, span: tuple[int, int], betas: np.ndarray, offsets: np.ndarray,
                 ground_align: str, ground_offset: float = 0.0, batch: int = 1024,
                 root_fit: str = "all") -> tuple[dict, dict]:
    import torch

    src = STYLE_DIR / style / f"{style}_{typ}.bvh"
    m = bvh.load_bvh(src, to_world=np.eye(3), scale=bvh.CM_TO_M, start=span[0], stop=span[1])
    assert abs(m.fps - SRC_FPS) < 1e-6, m.fps
    keep = np.arange(0, m.num_frames, SRC_FPS // OUT_FPS)
    g = m.rot[keep]  # [T, J, 3, 3] BVH global frames, Y-up
    p_bvh = (m.pos[keep] @ Y_UP_TO_Z_UP.T)  # Z-up metres
    t = len(keep)
    gx = np.stack([g[:, m.index(ROT_SOURCE[n])] @ offsets[i] for i, n in enumerate(SMPLX_JOINTS)], axis=1)
    local = np.zeros((t, 22, 3, 3))
    local[:, 0] = Y_UP_TO_Z_UP @ gx[:, 0]
    for i in range(1, 22):
        local[:, i] = np.swapaxes(gx[:, SMPLX_PARENT[i]], -1, -2) @ gx[:, i]
    aa = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, 22, 3).astype(np.float32)

    bm = body_model(betas, batch_size=batch)
    xi = [SMPLX_JOINTS.index(a) for a, _ in POS_PAIRS]
    bi = [m.index(b) for _, b in POS_PAIRS]
    fit = ROOT_PAIRS if root_fit == "legs" else POS_PAIRS
    fxi, fbi = [SMPLX_JOINTS.index(a) for a, _ in fit], [m.index(b) for _, b in fit]
    trans = np.zeros((t, 3), np.float32)
    joints = np.zeros((t, 22, 3), np.float32)
    low = np.zeros(t, np.float32)
    with torch.no_grad():
        for s in range(0, t, batch):
            n = min(batch, t - s)
            go = np.zeros((batch, 3), np.float32)
            bp = np.zeros((batch, 63), np.float32)
            go[:n], bp[:n] = aa[s:s + n, 0], aa[s:s + n, 1:].reshape(n, 63)
            out = bm(global_orient=torch.from_numpy(go), body_pose=torch.from_numpy(bp))
            j = out.joints[:n, :22].numpy()
            tr = (p_bvh[s:s + n][:, fbi] - j[:, fxi]).mean(axis=1)
            trans[s:s + n] = tr
            joints[s:s + n] = j + tr[:, None]
            low[s:s + n] = out.vertices[:n, :, 2].min(dim=1).values.numpy() + tr[:, 2]
    dz = {"first_frame_mesh_min": float(-low[0]), "constant": float(ground_offset), "none": 0.0}[ground_align]
    trans[:, 2] += dz
    joints[:, :, 2] += dz
    low += dz
    err = np.linalg.norm(joints[:, xi] - p_bvh[:, bi], axis=-1)  # [T, P]
    poses = np.zeros((t, 55, 3), np.float32)
    poses[:, :22] = aa
    rec = {
        "clip": f"{style}_{typ}", "style": style, "type": typ, "frames": t, "fps": OUT_FPS,
        "source_span_60fps": list(span), "ground_offset_z": dz,
        "joint_err_mean_mm": float(1e3 * err.mean()), "joint_err_p99_mm": float(1e3 * np.percentile(err, 99)),
        "joint_err_by_joint_mm": {a: round(float(1e3 * err[:, k].mean()), 1) for k, (a, _) in enumerate(POS_PAIRS)},
        "lowest_vertex_p1_p5_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 5, 50])],
    }
    data = {
        "trans": trans, "gender": np.str_("neutral"), "mocap_frame_rate": np.int64(OUT_FPS),
        "betas": betas.astype(np.float32), "poses": poses, "ground_offset_z": np.float64(dz),
        # AMASS-style aliases for GMR's SMPL-X loader (UMR reads "poses").
        "root_orient": poses[:, 0].copy(), "pose_body": poses[:, 1:22].reshape(t, 63).copy(),
        # frame_start: first frame of this file in the benchmark's SMPL-X frame index (as the LAFAN1
        # conversions: 0); the source BVH frame (60 fps) of frame 0 is source_frame_start_60fps.
        "fps": np.float64(OUT_FPS), "output_up": np.str_("z"), "frame_start": np.int64(0),
        "source_frame_start_60fps": np.int64(span[0]),
        "source_file": np.str_(rel(src)),
    }
    return data, rec


def main() -> None:
    global STYLE_DIR, BODY_MODEL_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--styles", nargs="*", default=None, help="style names (default: all)")
    ap.add_argument("--types", nargs="*", default=list(TYPES))
    ap.add_argument("--raw-dir", type=Path, default=STYLE_DIR, help="100STYLE release folder (Frame_Cuts.csv, <Style>/)")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--body-models", type=Path, default=BODY_MODEL_ROOT, help="folder with smplx/")
    ap.add_argument("--ground-align", choices=("constant", "first_frame_mesh_min", "none"), default="constant")
    ap.add_argument("--ground-offset", type=float, default=None,
                    help="metres added to trans z with --ground-align constant (required there)")
    ap.add_argument("--windows", default=None,
                    help="a split with 'windows_60fps' {clip: [start, stop]} (a name in configs/benchmarks/, e.g. "
                         "100style_bench800, or a JSON path): convert exactly these clips and windows instead of "
                         "Frame_Cuts")
    ap.add_argument("--root-fit", choices=("legs", "all"), default="all",
                    help="joints the translation is fitted to: hips/knees/ankles (legs) or every pair (all)")
    ap.add_argument("--shard", default="0/1", help="i/n: convert every n-th clip starting at i (parallel runs)")
    ap.add_argument("--summary", default=None, help="summary file name (default conversion_summary[_i].json)")
    args = ap.parse_args()
    if args.ground_align == "constant" and args.ground_offset is None:
        ap.error("--ground-align constant needs --ground-offset (see the module docstring)")
    STYLE_DIR, BODY_MODEL_ROOT = args.raw_dir, args.body_models
    import torch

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
    ref = STYLE_DIR / todo[0][0] / f"{todo[0][0]}_{todo[0][1]}.bvh"
    rest = rest_positions(ref)
    betas, limb_report = fit_betas(rest)
    import torch as _t

    with _t.no_grad():
        smplx_rest = body_model(betas)().joints[0, :22].numpy()
    # SMPL-X is Y-up in its own frame, as the BVH; the offsets are computed there.
    offsets = rest_offsets(rest, smplx_rest)
    converter = {"tool": "convert_100style_to_smplx", "body_model": "SMPL-X neutral (smplx/SMPLX_NEUTRAL.npz)",
                 "num_betas": 16, "ground_align": args.ground_align, "ground_offset_m": args.ground_offset,
                 "root_fit": args.root_fit,
                 "fps": OUT_FPS,
                 "frames": "Frame_Cuts.csv [START, STOP), every 2nd frame"}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for style, typ in todo:
        t0 = time.perf_counter()
        data, rec = convert_clip(style, typ, cuts[(style, typ)], betas, offsets, args.ground_align,
                                 args.ground_offset or 0.0, root_fit=args.root_fit)
        rec["wall_s"] = round(time.perf_counter() - t0, 2)
        out = args.out_dir / f"{style}_{typ}.npz"
        np.savez(out, **data, converter=np.str_(json.dumps({**converter, "wall_s": rec["wall_s"]}, sort_keys=True)))
        rec["output"] = rel(out)
        recs.append(rec)
        print(json.dumps({k: rec[k] for k in ("clip", "frames", "joint_err_mean_mm", "joint_err_p99_mm",
                                              "lowest_vertex_p1_p5_p50_mm", "wall_s")}), flush=True)
    name = args.summary or ("conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json")
    (args.out_dir / name).write_text(json.dumps({"converter": converter, "betas": [float(b) for b in betas],
                                                 "limb_fit": limb_report, "clips": recs}, indent=1))


if __name__ == "__main__":
    main()
