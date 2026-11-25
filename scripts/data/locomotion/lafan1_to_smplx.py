"""Convert the benchmark LAFAN1 BVH clips to SMPL-X with upstream ``lafan_to_smplx``.

This is the conversion route recommended by UMR's README
(https://github.com/jaraujo98/lafan_to_smplx). The upstream script is executed
unchanged; this wrapper only:

1. puts ``third_party/GMR`` on ``sys.path`` (the converter imports GMR's BVH
   loader) instead of installing GMR into the converter environment;
2. aliases ``general_motion_retargeting.utils.lafan1.load_lafan1_file`` to the
   current ``load_bvh_file`` when the old name is missing (GMR renamed the
   function after ``lafan_to_smplx`` was written; signature and return value
   ``(frames, human_height)`` are unchanged);
3. hides CUDA so the upstream script runs on CPU: upstream moves the betas and
   pose inputs to ``cuda`` when available but never moves the SMPL-X body
   model, which raises a device-mismatch error on any GPU machine;
4. adds UMR-compatible metadata keys (``fps``, ``output_up``, ``frame_start``,
   repo-relative ``source_file``, ``converter``) to the upstream output, keeping
   the upstream keys (``poses``, ``betas``, ``gender``, ``mocap_frame_rate``)
   byte-for-byte, plus ``root_orient``/``pose_body`` aliases sliced from
   ``poses`` so GMR's SMPL-X loader can read the same file;
5. ground-aligns ``trans`` (default ``--ground-align first_frame_mesh_min``):
   upstream places the body by matching the joint centroid to the BVH joints,
   which leaves the SMPL-X mesh 3-5 cm below the floor (median lowest vertex
   -4 to -8 cm per clip). UMR's shipped ``sample_data/lafan1_smplx/
   dance1_subject2.npz`` is exactly the upstream output with ``trans[:, 2]``
   raised by a constant equal to minus the lowest mesh vertex height of frame
   0 (+36.912 mm; poses and betas identical), so the same constant shift is
   applied here. The shift is stored as ``ground_offset_z`` (meters) and in
   the ``converter`` metadata. ``--ground-align none`` keeps the raw upstream
   ``trans``.

Run it with the converter environment, e.g.::

    third_party/lafan_to_smplx/.venv/bin/python scripts/data/locomotion/lafan1_to_smplx.py

Input: ``<data>/raw_datasets/locomotion/lafan1/*.bvh`` (``--bvh-dir``). Output:
``<data>/datasets/locomotion/lafan1_smplx/<clip>.npz`` for every clip (``--clips``) and a per-clip
timing summary ``conversion_summary.json`` there. SMPL-X conversions are not to be published.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
from pathlib import Path


import numpy as np  # noqa: E402

import importlib.util  # noqa: E402

# siblings are loaded by file path (script names repeat across the scripts/ folders), see roots.py
_spec = importlib.util.spec_from_file_location("emr_data_locomotion_roots", Path(__file__).resolve().parent / "roots.py")
if _spec.name not in sys.modules:
    sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_spec.name])
roots = sys.modules[_spec.name]
rel, THIRD_PARTY = roots.rel, roots.THIRD_PARTY
LAFAN1_BVH_DIR = roots.RAW_DIR / "lafan1"  # --bvh-dir
LAFAN1_SMPLX_DIR = roots.DATASETS_DIR / "lafan1_smplx"  # --out-dir

CONVERTER_DIR = THIRD_PARTY / "lafan_to_smplx"
GMR_DIR = THIRD_PARTY / "GMR"
BODY_MODEL_ROOT = roots.BODY_MODELS_DIR  # contains the "smplx" folder


def _git_commit(path: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _prepare_imports() -> None:
    for p in (str(GMR_DIR), str(CONVERTER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import general_motion_retargeting.utils.lafan1 as gmr_lafan1

    if not hasattr(gmr_lafan1, "load_lafan1_file"):
        # API drift shim: GMR renamed load_lafan1_file -> load_bvh_file.
        gmr_lafan1.load_lafan1_file = gmr_lafan1.load_bvh_file


def run_upstream(bvh_file: Path, model_root: Path, output_file: Path) -> None:
    """Run the unmodified upstream ``lafan_to_smplx.py`` main block in-process."""
    argv_backup = sys.argv
    # Absolute paths here are transient CLI inputs for the upstream script only.
    sys.argv = [
        "lafan_to_smplx.py",
        "--bvh_file", str(bvh_file),
        "--smplx_model_path", str(model_root),
        "--model_type", "smplx",
        "--output_file", str(output_file),
    ]
    try:
        runpy.run_path(str(CONVERTER_DIR / "lafan_to_smplx.py"), run_name="__main__")
    finally:
        sys.argv = argv_backup


def first_frame_ground_offset(upstream: dict, model_root: Path) -> float:
    """Height to add to ``trans[:, 2]`` so frame 0's lowest SMPL-X vertex is at z = 0.

    Uses the same neutral SMPL-X model and betas as the upstream converter.
    """
    import smplx
    import torch

    betas = torch.from_numpy(np.asarray(upstream["betas"], dtype=np.float32).reshape(1, -1))
    body_model = smplx.create(model_path=str(model_root), model_type="smplx", use_pca=False,
                              num_betas=betas.shape[1], batch_size=1)
    poses = np.asarray(upstream["poses"], dtype=np.float32)
    with torch.no_grad():
        out = body_model(
            betas=betas,
            global_orient=torch.from_numpy(poses[0:1, 0].copy()),
            body_pose=torch.from_numpy(poses[0:1, 1:22].reshape(1, 63).copy()),
            transl=torch.from_numpy(np.asarray(upstream["trans"][0:1], dtype=np.float32)),
        )
    return float(-out.vertices[0, :, 2].min())


def convert_clip(clip: str, bvh_dir: Path, out_dir: Path, model_root: Path, commits: dict,
                 ground_align: str = "first_frame_mesh_min") -> dict:
    import torch

    bvh_file = bvh_dir / f"{clip}.bvh"
    out_path = out_dir / f"{clip}.npz"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp) / f"{clip}.npz"
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_upstream(bvh_file, model_root, tmp_out)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        with np.load(tmp_out, allow_pickle=False) as f:
            upstream = {k: f[k] for k in f.files}

    n_frames = int(upstream["poses"].shape[0])
    fps = float(upstream["mocap_frame_rate"])
    ground_offset_z = 0.0
    if ground_align == "first_frame_mesh_min":
        ground_offset_z = first_frame_ground_offset(upstream, model_root)
        trans = np.asarray(upstream["trans"]).copy()
        trans[:, 2] += np.float32(ground_offset_z)
        upstream["trans"] = trans
    elif ground_align != "none":
        raise ValueError(f"unknown ground_align {ground_align!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        **upstream,
        ground_offset_z=np.float64(ground_offset_z),
        # AMASS-style aliases of poses[:, 0] and poses[:, 1:22] for GMR's
        # smplx_to_robot.py loader (UMR reads "poses" first and ignores these).
        root_orient=upstream["poses"][:, 0].copy(),
        pose_body=upstream["poses"][:, 1:22].reshape(n_frames, 63).copy(),
        fps=np.float64(fps),
        output_up=np.str_("z"),
        frame_start=np.int64(0),
        source_file=np.str_(rel(bvh_file)),
        converter=np.str_(
            json.dumps(
                {
                    "tool": "lafan_to_smplx",
                    "lafan_to_smplx_commit": commits["lafan_to_smplx"],
                    "gmr_commit": commits["gmr"],
                    "body_model": "SMPL-X neutral (smplx/SMPLX_NEUTRAL.npz)",
                    "device": "cuda" if torch.cuda.is_available() else "cpu",
                    "wall_s": wall_s,
                    "ground_align": ground_align,
                    "ground_offset_z": ground_offset_z,
                },
                sort_keys=True,
            )
        ),
    )
    return {"clip": clip, "frames": n_frames, "fps": fps, "frame_start": 0, "wall_s": wall_s,
            "ground_align": ground_align, "ground_offset_z": ground_offset_z, "output": rel(out_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", nargs="*", default=None, help="clip names (default: every BVH in --bvh-dir)")
    parser.add_argument("--bvh-dir", type=Path, default=LAFAN1_BVH_DIR)
    parser.add_argument("--out-dir", type=Path, default=LAFAN1_SMPLX_DIR)
    parser.add_argument("--body-model-root", type=Path, default=BODY_MODEL_ROOT,
                        help="folder that contains the 'smplx' body-model folder")
    parser.add_argument("--ground-align", choices=("first_frame_mesh_min", "none"), default="first_frame_mesh_min",
                        help="raise trans so frame 0's lowest mesh vertex is at z=0 (as in UMR's shipped "
                             "LAFAN1 sample), or keep the raw upstream trans")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    if "torch" not in sys.modules:
        # Upstream moves only the inputs/betas to CUDA but never the body model,
        # so it crashes with a device mismatch whenever CUDA is visible. Hide the
        # GPU to run the unmodified upstream code on CPU (its only working path).
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    _prepare_imports()
    commits = {"lafan_to_smplx": _git_commit(CONVERTER_DIR), "gmr": _git_commit(GMR_DIR)}

    summary = []
    for clip in args.clips or sorted(p.stem for p in args.bvh_dir.glob("*.bvh")):
        info = convert_clip(clip, args.bvh_dir, args.out_dir, args.body_model_root, commits, args.ground_align)
        print(json.dumps(info), flush=True)
        summary.append(info)

    summary_path = args.out_dir / "conversion_summary.json"
    existing = {}
    if summary_path.exists():
        existing = {e["clip"]: e for e in json.loads(summary_path.read_text())["clips"]}
    existing.update({e["clip"]: e for e in summary})
    summary_path.write_text(
        json.dumps({"converter_commits": commits, "clips": [existing[c] for c in sorted(existing)]}, indent=2)
    )


if __name__ == "__main__":
    main()
