"""Convert BONES-SEED SOMA moves to SMPL-X (AMASS-style npz) for the baselines that read only SMPL-X.

Input: the SOMA-X ``.npz`` of ``bones_seed_to_soma.py`` (30 fps, Y-up metres, poses relative to SOMA's
standard T-pose, whose joint frames are world-aligned), so the SMPL-X frames match EMR's input frame
for frame. The method is ``100style_to_smplx.py``'s (rotation transfer), on the SOMA77 skeleton:

1. Body shape: 16 SMPL-X betas fitted once to the BONES-SEED uniform skeleton's limb lengths (thigh,
   shank, upper arm, forearm, pelvis -> neck); every move shares the skeleton, so every move shares
   the betas.
2. Rotations (initial): each SMPL-X joint ``j`` takes the global rotation of its SOMA joint
   (``ROT_SOURCE``) times a rest offset ``O_j`` (the smallest rotation taking the SMPL-X rest bone
   onto the SOMA T-pose bone), ``local_j = (G_p O_p)^T G_j O_j``. SOMA's three spine joints map to
   SMPL-X's three; SOMA's Neck2 rotation is folded into the head. Root orientation ``C @ G_hips @
   O_pelvis`` with ``C`` the Y-up -> Z-up rotation.
3. Pose fit (``--fit-iters``, default on): the two skeletons put their joints at different anatomical
   points (SOMA's hip joints 10 cm from the midline, SMPL-X's 6 cm; SOMA's Hips 5 cm behind SMPL-X's
   pelvis; head and neck), a constant offset of about 40 mm in the T-pose that is part of the joint
   definitions, not of the motion. Each SMPL-X joint therefore gets a marker rigidly attached to its
   SOMA joint at that rest offset (``c_j``, measured with the step-2 rotations in the T-pose), and the
   body pose and translation are optimised per move (L-BFGS on the GPU when there is one) to put the
   SMPL-X joints on these markers, with a pull towards the step-2 rotations (``--prior``: keeps the
   twists and the spine distribution the positions do not fix) and a joint acceleration term
   (``--smooth``). Without the fit (``--fit-iters 0``) the translation puts the centroid of the mapped
   joints on the markers' and the step-2 rotations are kept.
4. Ground: the SOMA floor is z = 0 in every move. ``--ground-offset`` (m) raises ``trans`` by one
   dataset-wide constant: the median lowest-vertex height of standing frames measured with
   ``--ground-offset 0`` (see the summary's ``lowest_vertex_p1_p5_p50_mm``).

Per-move quality numbers go to the summary: ``motion_err_*`` (SMPL-X joints to their SOMA-attached
markers: the error of the motion), ``joint_err_*`` (SMPL-X joints to the SOMA joints themselves: the
motion error plus the constant joint-definition offsets) and lowest-vertex height percentiles.

Run with the lafan_to_smplx environment (smplx, torch, scipy), from the repository root::

    third_party/lafan_to_smplx/.venv/bin/python scripts/data/locomotion/bones_seed_to_smplx.py \\
        --split bones_seed_bench1200 --ground-offset 0.0077

Output: ``<data>/datasets/locomotion/bones_seed_smplx/<move>.npz`` and ``conversion_summary[_i].json``.
BONES-SEED may not be redistributed and SMPL-X conversions fall under the MPI licence: never publish the output.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

_spec = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_spec.name])
roots = sys.modules[_spec.name]
_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
style = roots.load_sibling("100style_to_smplx")  # body_model, min_rotation, SMPLX_JOINTS / SMPLX_PARENT
if _cuda_env is None:  # that module hides the GPU (CPU-only script); the pose fit here may use it
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
rel = roots.rel

SOMA_DIR = roots.DATASETS_DIR / "bones_seed_soma"
OUT_DIR = roots.DATASETS_DIR / "bones_seed_smplx"
SMPLX_JOINTS, SMPLX_PARENT = style.SMPLX_JOINTS, style.SMPLX_PARENT
ROT_SOURCE = {
    "pelvis": "Hips", "left_hip": "LeftLeg", "right_hip": "RightLeg", "spine1": "Spine1", "left_knee": "LeftShin",
    "right_knee": "RightShin", "spine2": "Spine2", "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
    "spine3": "Chest", "left_foot": "LeftToeBase", "right_foot": "RightToeBase", "neck": "Neck1",
    "left_collar": "LeftShoulder", "right_collar": "RightShoulder", "head": "Head", "left_shoulder": "LeftArm",
    "right_shoulder": "RightArm", "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm",
    "left_wrist": "LeftHand", "right_wrist": "RightHand",
}
BONE_CHILD = {
    "left_hip": ("left_knee", "LeftShin"), "right_hip": ("right_knee", "RightShin"),
    "left_knee": ("left_ankle", "LeftFoot"), "right_knee": ("right_ankle", "RightFoot"),
    "left_ankle": ("left_foot", "LeftToeBase"), "right_ankle": ("right_foot", "RightToeBase"),
    "spine1": ("spine2", "Spine2"), "spine2": ("spine3", "Chest"), "spine3": ("neck", "Neck1"),
    "neck": ("head", "Head"),
    "left_collar": ("left_shoulder", "LeftArm"), "right_collar": ("right_shoulder", "RightArm"),
    "left_shoulder": ("left_elbow", "LeftForeArm"), "right_shoulder": ("right_elbow", "RightForeArm"),
    "left_elbow": ("left_wrist", "LeftHand"), "right_elbow": ("right_wrist", "RightHand"),
}
# Joints compared by position (translation fit and the error report); no spine joints.
POS_PAIRS = tuple((x, ROT_SOURCE[x]) for x in (
    "pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot",
    "right_foot", "neck", "head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
    "right_wrist"))
LIMBS = tuple((a, b, ROT_SOURCE[a], ROT_SOURCE[b]) for a, b in (
    ("left_hip", "left_knee"), ("right_hip", "right_knee"), ("left_knee", "left_ankle"), ("right_knee", "right_ankle"),
    ("left_shoulder", "left_elbow"), ("right_shoulder", "right_elbow"), ("left_elbow", "left_wrist"),
    ("right_elbow", "right_wrist"), ("pelvis", "neck")))
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def soma_globals(z: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray]:
    """Global joint rotations ``[T, J, 3, 3]`` (relative to the T-pose) and positions ``[T, J, 3]`` (Y-up)."""
    parents, rest = z["joint_parents"], z["rest_joints"].astype(np.float64)
    t, nj = z["poses"].shape[:2]
    local = Rotation.from_rotvec(z["poses"].reshape(-1, 3).astype(np.float64)).as_matrix().reshape(t, nj, 3, 3)
    g, p = np.zeros_like(local), np.zeros((t, nj, 3))
    g[:, 0], p[:, 0] = local[:, 0], z["transl"]
    for j in range(1, nj):  # parents precede children in SOMA77
        g[:, j] = g[:, parents[j]] @ local[:, j]
        p[:, j] = p[:, parents[j]] + g[:, parents[j]] @ (rest[j] - rest[parents[j]])
    return g, p


def fit_betas(rest: dict[str, np.ndarray], reg: float = 1e-3) -> tuple[np.ndarray, dict]:
    """16 betas whose zero-pose limb lengths match the SOMA skeleton's (least squares, L2 regularised)."""
    import torch

    bm = style.body_model()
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
        after = lengths(betas)
    report = {f"{c}-{d}": {"soma_m": round(float(t), 4), "smplx_m": round(float(a), 4)}
              for (_, _, c, d), t, a in zip(LIMBS, target, after)}
    return betas.detach().numpy()[0], report


def rest_offsets(rest: dict[str, np.ndarray], smplx_rest: np.ndarray) -> np.ndarray:
    idx = {n: i for i, n in enumerate(SMPLX_JOINTS)}
    out = np.repeat(np.eye(3)[None], len(SMPLX_JOINTS), axis=0)
    for j, (cx, cs) in BONE_CHILD.items():
        out[idx[j]] = style.min_rotation(smplx_rest[idx[cx]] - smplx_rest[idx[j]], rest[cs] - rest[ROT_SOURCE[j]])
    return out


def tpose_rotvec(offsets: np.ndarray) -> np.ndarray:
    """SMPL-X body rotations ``[22, 3]`` (Y-up) that put it in the SOMA T-pose (step 2 with ``G = I``)."""
    local = np.zeros((22, 3, 3))
    local[0] = offsets[0]
    for i in range(1, 22):
        local[i] = offsets[SMPLX_PARENT[i]].T @ offsets[i]
    return Rotation.from_matrix(local).as_rotvec()


def rotvec_to_matrix(v):
    import torch

    angle = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-12)
    k = v / angle
    kx, ky, kz = k.unbind(-1)
    zero = torch.zeros_like(kx)
    kmat = torch.stack([zero, -kz, ky, kz, zero, -kx, -ky, kx, zero], -1).reshape(*v.shape[:-1], 3, 3)
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device)
    return eye + s * kmat + (1 - c) * kmat @ kmat


def body_joints(rotvec, trans, rest_j):
    """SMPL-X body joints ``[T, 22, 3]``: forward kinematics of the shaped rest joints ``rest_j`` [22, 3]
    (what SMPL-X's skinning gives for its joints), root at ``rest_j[0] + trans``."""
    import torch

    rot = rotvec_to_matrix(rotvec)
    g, p = [rot[:, 0]], [rest_j[0] + trans]
    for i in range(1, 22):
        q = SMPLX_PARENT[i]
        g.append(g[q] @ rot[:, i])
        p.append(p[q] + (g[q] @ (rest_j[i] - rest_j[q])[:, None])[..., 0])
    return torch.stack(p, 1)


def convert_move(path: Path, bm, betas: np.ndarray, offsets: np.ndarray, marker: np.ndarray, rest_j: np.ndarray,
                 ground_offset: float, batch: int, fit: dict, device: str) -> tuple[dict, dict]:
    import torch

    z = np.load(path)
    names = [str(n) for n in z["joint_names"]]
    fps = float(z["fps"])
    g, p = soma_globals(z)
    xi = [SMPLX_JOINTS.index(a) for a, _ in POS_PAIRS]
    si = [names.index(b) for _, b in POS_PAIRS]
    p_soma = p[:, si] @ Y_UP_TO_Z_UP.T  # [T, P, 3] the SOMA joints
    target = (p[:, si] + np.einsum("tpab,pb->tpa", g[:, si], marker)) @ Y_UP_TO_Z_UP.T  # attached markers
    t = len(g)
    gx = np.stack([g[:, names.index(ROT_SOURCE[n])] @ offsets[i] for i, n in enumerate(SMPLX_JOINTS)], axis=1)
    local = np.zeros((t, 22, 3, 3))
    local[:, 0] = Y_UP_TO_Z_UP @ gx[:, 0]
    for i in range(1, 22):
        local[:, i] = np.swapaxes(gx[:, SMPLX_PARENT[i]], -1, -2) @ gx[:, i]
    aa0 = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, 22, 3)

    dt = torch.float64
    rj = torch.tensor(rest_j, dtype=dt, device=device)
    tgt = torch.tensor(target, dtype=dt, device=device)
    aa0_t = torch.tensor(aa0, dtype=dt, device=device)
    with torch.no_grad():
        j0 = body_joints(aa0_t, torch.zeros(t, 3, dtype=dt, device=device), rj)
        tr0 = (tgt - j0[:, xi]).mean(1)
    aa = aa0_t.clone().requires_grad_(True)
    tr = tr0.clone().requires_grad_(True)
    t0 = time.perf_counter()
    if fit["iters"] > 0:
        opt = torch.optim.LBFGS([aa, tr], lr=1.0, max_iter=fit["iters"], history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            j = body_joints(aa, tr, rj)
            loss = ((j[:, xi] - tgt) ** 2).sum(-1).mean() + fit["prior"] * ((aa - aa0_t) ** 2).sum(-1).mean()
            if t > 2 and fit["smooth"] > 0:
                acc = j[2:] - 2 * j[1:-1] + j[:-2]
                loss = loss + fit["smooth"] * (acc ** 2).sum(-1).mean()
            loss.backward()
            return loss

        opt.step(closure)
    fit_s = time.perf_counter() - t0
    aa_out = aa.detach().cpu().numpy().astype(np.float32)
    trans = tr.detach().cpu().numpy().astype(np.float32)
    joints = np.zeros((t, 22, 3), np.float32)
    low = np.zeros(t, np.float32)
    with torch.no_grad():
        for s in range(0, t, batch):
            n = min(batch, t - s)
            go = np.zeros((batch, 3), np.float32)
            bp = np.zeros((batch, 63), np.float32)
            go[:n], bp[:n] = aa_out[s:s + n, 0], aa_out[s:s + n, 1:].reshape(n, 63)
            out = bm(global_orient=torch.from_numpy(go), body_pose=torch.from_numpy(bp))
            joints[s:s + n] = out.joints[:n, :22].numpy() + trans[s:s + n, None]
            low[s:s + n] = out.vertices[:n, :, 2].min(dim=1).values.numpy() + trans[s:s + n, 2]
    trans[:, 2] += ground_offset
    joints[:, :, 2] += ground_offset
    low += ground_offset
    em = np.linalg.norm(joints[:, xi] - target - [0, 0, ground_offset], axis=-1)
    ej = np.linalg.norm(joints[:, xi] - p_soma - [0, 0, ground_offset], axis=-1)
    dev = np.degrees(np.linalg.norm(aa_out - aa0, axis=-1))
    poses = np.zeros((t, 55, 3), np.float32)
    poses[:, :22] = aa_out
    rec = {"frames": t, "fps": fps, "fit_s": round(fit_s, 2),
           "motion_err_mean_mm": round(float(1e3 * em.mean()), 2),
           "motion_err_p99_mm": round(float(1e3 * np.percentile(em, 99)), 2),
           "joint_err_mean_mm": round(float(1e3 * ej.mean()), 2),
           "joint_err_p99_mm": round(float(1e3 * np.percentile(ej, 99)), 2),
           "motion_err_by_joint_mm": {a: round(float(1e3 * em[:, k].mean()), 1) for k, (a, _) in enumerate(POS_PAIRS)},
           "rotation_change_from_transfer_deg_p50_p99": [round(float(x), 1) for x in np.percentile(dev, [50, 99])],
           "lowest_vertex_p1_p5_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 5, 50])],
           "lowest_soma_joint_p1_p50_mm": [round(float(x), 1) for x in
                                           1e3 * np.percentile((p @ Y_UP_TO_Z_UP.T)[..., 2].min(1), [1, 50])]}
    data = {
        "trans": trans, "gender": np.str_("neutral"), "mocap_frame_rate": np.int64(round(fps)),
        "betas": betas.astype(np.float32), "poses": poses, "ground_offset_z": np.float64(ground_offset),
        "root_orient": poses[:, 0].copy(), "pose_body": poses[:, 1:22].reshape(t, 63).copy(),  # AMASS aliases (GMR)
        "fps": np.float64(fps), "output_up": np.str_("z"), "frame_start": np.int64(0),
        "source_file": np.str_(str(z["source_file"])),
    }
    return data, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--soma-dir", type=Path, default=SOMA_DIR, help="bones_seed_to_soma.py output")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--body-models", type=Path, default=style.BODY_MODEL_ROOT, help="folder with smplx/")
    ap.add_argument("--split", default=None, help="a split name in configs/benchmarks/ or a JSON path: its clips")
    ap.add_argument("--moves", nargs="*", default=None)
    ap.add_argument("--ground-offset", type=float, required=True, help="metres added to trans z (module docstring)")
    ap.add_argument("--shard", default="0/1", help="i/n: convert every n-th move starting at i")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--fit-iters", type=int, default=200, help="L-BFGS iterations of the pose fit (0: transfer only)")
    ap.add_argument("--prior", type=float, default=1e-4, help="weight of the pull to the transfer rotations (rad^2)")
    ap.add_argument("--smooth", type=float, default=1.0, help="weight of the joint acceleration term")
    ap.add_argument("--device", default=None, help="pose-fit device (default: cuda when available)")
    args = ap.parse_args()
    style.BODY_MODEL_ROOT = args.body_models
    import torch

    torch.set_num_threads(1)
    moves = list(args.moves or [])
    if args.split:
        p = Path(args.split)
        if not p.suffix:
            p = roots.REPO_ROOT / "extreme_motion_retargeting" / "configs" / "benchmarks" / f"{args.split}.json"
        moves += json.loads(p.read_text())["clips"]
    if not moves:
        ap.error("give --split or --moves")
    i, n = (int(x) for x in args.shard.split("/"))
    moves = sorted(set(moves))[i::n]
    z = np.load(args.soma_dir / f"{moves[0]}.npz")
    rest_y = z["rest_joints"].astype(np.float64)
    rest = {str(k): rest_y[j] for j, k in enumerate(z["joint_names"])}
    betas, limb_report = fit_betas(rest)
    with torch.no_grad():
        smplx_rest = style.body_model(betas)().joints[0, :22].numpy()
    offsets = rest_offsets(rest, smplx_rest)  # both Y-up
    bm = style.body_model(betas, batch_size=args.batch)
    # markers: each mapped SMPL-X joint's offset from its SOMA joint with SMPL-X in the SOMA T-pose (Y-up)
    names = [str(k) for k in z["joint_names"]]
    aa_t = torch.tensor(tpose_rotvec(offsets), dtype=torch.float32)
    with torch.no_grad():
        jt = style.body_model(betas)(global_orient=aa_t[None, 0], body_pose=aa_t[None, 1:].reshape(1, 63)).joints[0, :22]
    jt = jt.numpy().astype(np.float64)
    xi = [SMPLX_JOINTS.index(a) for a, _ in POS_PAIRS]
    si = [names.index(b) for _, b in POS_PAIRS]
    jt += (rest_y[si] - jt[xi]).mean(0)
    marker = jt[xi] - rest_y[si]
    rest_j = smplx_rest.astype(np.float64)  # shaped zero-pose joints (the pose fit's forward kinematics)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    fit = {"iters": args.fit_iters, "prior": args.prior, "smooth": args.smooth}
    converter = {"tool": "convert_bones_seed_to_smplx", "body_model": "SMPL-X neutral (smplx/SMPLX_NEUTRAL.npz)",
                 "num_betas": 16, "source": "bones_seed_soma npz", "ground_offset_m": args.ground_offset,
                 "pose_fit": fit,
                 "rest_marker_offset_mm": {a: [round(float(1e3 * x), 1) for x in m]
                                           for (a, _), m in zip(POS_PAIRS, marker)}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    recs, t0 = {}, time.perf_counter()
    for k, move in enumerate(moves):
        data, rec = convert_move(args.soma_dir / f"{move}.npz", bm, betas, offsets, marker, rest_j, args.ground_offset,
                                 args.batch, fit, device)
        np.savez(args.out_dir / f"{move}.npz", **data, converter=np.str_(json.dumps(converter, sort_keys=True)))
        recs[move] = rec
        if (k + 1) % 100 == 0 or k + 1 == len(moves):
            print(f"{k + 1}/{len(moves)} moves, {time.perf_counter() - t0:.0f} s", flush=True)
    name = "conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json"
    (args.out_dir / name).write_text(json.dumps({"converter": converter, "betas": [float(b) for b in betas],
                                                 "limb_fit": limb_report, "moves": recs}, indent=1))
    em = [r["motion_err_mean_mm"] for r in recs.values()]
    ej = [r["joint_err_mean_mm"] for r in recs.values()]
    print(f"motion error median {np.median(em):.1f} mm (worst move {max(em):.1f}); joint error median "
          f"{np.median(ej):.1f} mm (worst {max(ej):.1f})")


if __name__ == "__main__":
    main()
