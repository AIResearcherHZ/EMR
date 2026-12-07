"""Convert BONES-SEED SOMA Uniform BVH moves to SOMA-X ``.npz`` animations that EMR reads (30 fps).

BONES-SEED (Bones Studio) ships every move already on the SOMA skeleton: ``soma_uniform/bvh`` holds
Kimodo-style SOMA77 BVH files (a ``Root`` wrapper plus the 77 public SOMA joints, centimetres, Y up,
120 fps), all on one uniform skeleton, with the BONES-SEED rest-pose convention. The data is
licensed (academic non-commercial / small startups) and must not be redistributed: neither may the
output of this script.

Steps:

1. Frames: every ``--step``-th BVH frame (120 -> 30 fps), from frame 0.
2. Rotations: the BVH's global joint rotations ``G`` (forward kinematics of its ZYX channels, the
   ``Root`` included) re-expressed in SOMA's standard T-pose, ``G_std = G @ O^T`` with ``O`` Kimodo's
   ``global_rot_offsets`` of the SOMA77 skeleton (what ``kimodo.exports.bvh.bvh_to_kimodo_motion``
   does), then T-pose-relative local rotations ``G_std[parent]^T @ G_std`` (SOMA-X ``save_soma_npz``
   poses). Hips translation = the BVH's Hips position.
3. Rest pose: the T-pose joints of the BVH skeleton, ``r_j = r_parent + O_parent @ offset_j`` (Hips at
   the origin). SOMA-X forward kinematics of steps 2-3 reproduces the BVH joints to < 0.001 mm.
   The BONES-SEED uniform identity (``soma_shapes/soma_base_fit_mhr_params.npz``, MHR) is stored for
   reference, but its SOMA-X rig differs from the BVH skeleton (shins about 4 cm shorter), so the
   rest joints come from the BVH.
4. Ground: the BVH floor (y = 0) as stored. ``rest_ground_y`` (the sole below the Hips in the rest
   pose, used for the ankle height above the floor) is ``LeftFoot`` minus ``ANKLE_ABOVE_SOLE_M``,
   the median height of standing ankles in the data (230 standing feet in 120 random standing moves
   without props: 66.5 mm, toe bases 17 mm).
5. Raised support check: frames where every joint is more than ``LIFT_M`` above the floor while a
   foot is still (below ``STILL_MPS``) for at least ``MIN_RUN`` frames (standing on steps, boxes,
   ladders). Recorded per move (``elevated_*``); ``bones_seed_splits.py`` uses it.

Output per move in ``--out-dir`` (default ``<data>/datasets/locomotion/bones_seed_soma``):
``<move_name>.npz`` with ``poses`` ``[T, 77, 3]`` (rotvec), ``transl``, ``joint_names``, ``unit``,
``rotation_repr``, ``absolute_pose``, ``keep_root``, the MHR identity (``identity_model_type`` "mhr",
``identity_coeffs``, ``scale_params``), ``fps``, ``up`` "y", ``frame_start`` 0, ``source_file``
(relative to the data root), ``ground_offset_m`` 0, ``rest_joints``, ``rest_ground_y``,
``joint_parents``, ``converter``; and ``conversion_summary[_i].json`` with the per-move records.

Run with the SOMA-X conversion env (Kimodo, numpy, scipy), from the repository root::

    third_party/SOMA-X/.venv_convert/bin/python scripts/data/locomotion/bones_seed_to_soma.py \\
        --moves walk_forward_001__A001 --shard 0/1
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

_spec = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_spec.name])
roots = sys.modules[_spec.name]
bvh_io = roots.load_sibling("bvh_io")

ANKLE_ABOVE_SOLE_M = 0.0665
LIFT_M, STILL_MPS, MIN_RUN = 0.10, 0.20, 10
FEET = ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")


def kimodo_skeleton():
    from kimodo.skeleton.registry import build_skeleton

    sk = build_skeleton(77)
    return list(sk.bone_order_names), sk.joint_parents.numpy().astype(np.int64), sk.global_rot_offsets.double().numpy()


def elevated(joints: np.ndarray, names: list[str], fps: float) -> list[tuple[int, int]]:
    """Frame runs ``[a, b)`` of at least ``MIN_RUN`` frames where every joint is above ``LIFT_M`` (Y up) while
    one foot is still."""
    low = joints[..., 1].min(axis=1)
    feet = joints[:, [names.index(f) for f in FEET]]
    speed = np.linalg.norm(np.gradient(feet, axis=0), axis=-1) * fps if len(joints) > 1 else np.zeros((len(joints), 4))
    still = (speed[:, [0, 2]].max(axis=1) < STILL_MPS) | (speed[:, [1, 3]].max(axis=1) < STILL_MPS)
    mask = np.concatenate([[0], ((low > LIFT_M) & still).astype(int), [0]])
    edges = np.diff(mask)
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)
            if b - a >= MIN_RUN]


def convert_move(bvh: Path, names: list[str], parents: np.ndarray, orient: np.ndarray, step: int) -> tuple[dict, dict]:
    m = bvh_io.load_bvh(bvh, to_world=np.eye(3), scale=bvh_io.CM_TO_M, step=step)
    idx = [m.index(n) for n in names]
    g_std = np.einsum("tjab,jcb->tjac", m.rot[:, idx], orient)  # G @ O^T
    local = g_std.copy()
    local[:, 1:] = np.einsum("tjba,tjbc->tjac", g_std[:, parents[1:]], g_std[:, 1:])
    t = len(local)
    poses = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(t, len(names), 3)
    offsets = np.asarray(m.offsets, dtype=np.float64)[idx] * bvh_io.CM_TO_M
    rest = np.zeros((len(names), 3))
    for j in range(1, len(names)):
        rest[j] = rest[parents[j]] + orient[parents[j]] @ offsets[j]
    joints = m.pos[:, idx]
    seg = elevated(joints, names, m.fps)
    low = joints[..., 1].min(axis=1)
    rec = {"frames": t, "fps": m.fps, "elevated_frames": int(sum(b - a for a, b in seg)), "elevated_segments": seg,
           "lowest_joint_p1_p50_mm": [round(float(x), 1) for x in 1e3 * np.percentile(low, [1, 50])]}
    arrays = {"poses": poses.astype(np.float32), "transl": joints[:, 0].astype(np.float32), "rest": rest}
    return arrays, rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_datasets/locomotion/bones_seed"),
                    help="BONES-SEED root (soma_uniform/, metadata/, soma_shapes/)")
    ap.add_argument("--metadata", type=Path, default=None, help="default <raw-dir>/metadata/seed_metadata_v004.csv")
    ap.add_argument("--out-dir", type=Path, default=Path("data/datasets/locomotion/bones_seed_soma"))
    ap.add_argument("--moves", nargs="*", default=None, help="move names (default: all)")
    ap.add_argument("--moves-file", type=Path, default=None, help="text file with one move name per line")
    ap.add_argument("--step", type=int, default=4, help="keep every n-th frame (120 -> 30 fps)")
    ap.add_argument("--shard", default="0/1", help="i/n: convert every n-th move from the i-th")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    meta_path = args.metadata or args.raw_dir / "metadata" / "seed_metadata_v004.csv"
    with open(meta_path, newline="") as f:
        rows = {r["move_name"]: r for r in csv.DictReader(f)}
    moves = sorted(rows)
    if args.moves or args.moves_file:
        wanted = list(args.moves or []) + (args.moves_file.read_text().split() if args.moves_file else [])
        missing = [w for w in wanted if w not in rows]
        if missing:
            raise SystemExit(f"unknown moves: {missing[:5]}")
        moves = sorted(set(wanted))
    i, n = (int(x) for x in args.shard.split("/"))
    moves = moves[i::n]
    names, parents, orient = kimodo_skeleton()
    shape = np.load(args.raw_dir / "soma_shapes" / "soma_base_fit_mhr_params.npz")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    converter = {"tool": "convert_bones_seed_to_soma", "source": "BONES-SEED soma_uniform BVH", "step": args.step,
                 "rest": "BVH skeleton", "ankle_above_sole_m": ANKLE_ABOVE_SOLE_M, "unit": "meters", "up": "y"}
    records, rest_ref, t0 = {}, None, time.perf_counter()
    for k, move in enumerate(moves):
        out = args.out_dir / f"{move}.npz"
        bvh = args.raw_dir / rows[move]["move_soma_uniform_path"]
        try:
            arrays, rec = convert_move(bvh, names, parents, orient, args.step)
        except Exception as e:  # keep going; the record names the failure
            records[move] = {"error": repr(e)[:300]}
            print(move, "ERROR", repr(e)[:200], flush=True)
            continue
        rest = arrays.pop("rest")
        if rest_ref is None:
            rest_ref = rest
        rec["rest_dev_mm"] = round(float(1e3 * np.abs(rest - rest_ref).max()), 3)
        records[move] = rec
        if out.exists() and not args.overwrite:
            continue
        foot = rest[names.index("LeftFoot"), 1]
        source = str(Path("raw_datasets/locomotion/bones_seed") / rows[move]["move_soma_uniform_path"])
        np.savez(out, **arrays, joint_names=np.array(names), unit=np.str_("meters"), rotation_repr=np.str_("rotvec"),
                 absolute_pose=np.bool_(False), keep_root=np.bool_(False), identity_model_type=np.str_("mhr"),
                 identity_coeffs=shape["identity_params"], scale_params=shape["scale_params"],
                 fps=np.float64(rec["fps"]), up=np.str_("y"), frame_start=np.int64(0), source_file=np.str_(source),
                 ground_offset_m=np.float64(0.0), rest_joints=rest.astype(np.float32),
                 rest_ground_y=np.float64(foot - ANKLE_ABOVE_SOLE_M), joint_parents=parents,
                 converter=np.str_(json.dumps(converter, sort_keys=True)))
        if (k + 1) % 200 == 0:
            print(f"{k + 1}/{len(moves)} moves, {time.perf_counter() - t0:.0f} s", flush=True)
    name = "conversion_summary.json" if n == 1 else f"conversion_summary_{i}.json"
    (args.out_dir / name).write_text(json.dumps({"converter": converter, "moves": records}, indent=1))
    print(f"{len(moves)} moves in {time.perf_counter() - t0:.0f} s; errors: "
          f"{sum('error' in r for r in records.values())}", flush=True)


if __name__ == "__main__":
    main()
