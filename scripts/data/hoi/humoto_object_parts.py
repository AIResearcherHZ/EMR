"""Convex parts of HUMOTO objects (the ``object_parts_humoto`` folder of the HOI methods, ``--humoto-parts``).

``hand_first``'s floating hands (preset ``keypoints``) need the object as convex parts,
``<dir>/<object>/collision.json`` + ``collision/part_XX.stl`` (the layout TopoRetarget's importer
writes for GRAB; :func:`extreme_motion_retargeting.tasks.dexterous.object_parts.load_object_parts`).
GRAB's come from CoACD; CoACD is not in EMR's environment, so the HUMOTO objects are decomposed by
V-HACD (``vhacdx``, already in the locked environment, through ``trimesh``) with at most
``--max-parts`` hulls. The mesh is the converted one (object frame, m, real size).

Each part set is checked against the mesh and the numbers go to ``<dir>/<object>/parts_report.json``:
how far the parts reach outside the mesh (``outside_mm``: distance of part-surface samples that lie
outside the mesh to the mesh surface, p50 / p95 / max) and how much of the mesh surface the parts
leave uncovered (``uncovered_mm``: distance of mesh-surface samples to the nearest part, p95 / max).
An object name met in several sequences must have the same mesh (checked by a hash).

Run from the repository root (after ``humoto_to_smplx.py``)::

    .venv/bin/python scripts/data/hoi/humoto_object_parts.py drinking_from_mug_with_right_hand-815

Output: ``<data>/datasets/hoi/humoto_parts/<object>/`` (``--out-dir``); derived from licensed data,
never published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def mesh_hash(v: np.ndarray, f: np.ndarray) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(v, np.float32).tobytes())
    h.update(np.ascontiguousarray(f, np.int64).tobytes())
    return h.hexdigest()[:16]


def decompose(mesh, max_parts: int, resolution: int) -> list:
    import trimesh

    parts = mesh.convex_decomposition(maxConvexHulls=max_parts, resolution=resolution, maxNumVerticesPerCH=64,
                                      minimumVolumePercentErrorAllowed=0.5, maxRecursionDepth=12)
    if isinstance(parts, trimesh.Trimesh):
        parts = [parts]
    return [p if isinstance(p, trimesh.Trimesh) else trimesh.Trimesh(**p) for p in parts]


def check(mesh, parts: list, n: int = 20000) -> dict:
    import trimesh

    rng = np.random.default_rng(0)
    surf, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
    # Mesh surface -> nearest part: inside a part counts 0, else the distance to that part's surface.
    gap = np.full(len(surf), np.inf)
    for p in parts:
        inside = p.contains(surf) if p.is_watertight else np.zeros(len(surf), bool)
        d = np.abs(trimesh.proximity.closest_point(p, surf)[1])
        gap = np.minimum(gap, np.where(inside, 0.0, d))
    # Part surface samples outside the mesh -> distance to the mesh surface.
    pts = np.concatenate([trimesh.sample.sample_surface(p, max(200, n // max(len(parts), 1)), seed=int(rng.integers(1e9)))[0]
                          for p in parts])
    if mesh.is_watertight:
        out = ~mesh.contains(pts)
        d = np.abs(trimesh.proximity.closest_point(mesh, pts[out])[1]) if out.any() else np.zeros(1)
    else:  # open mesh: distance of every part sample to the surface (an upper bound of the reach)
        d = np.abs(trimesh.proximity.closest_point(mesh, pts)[1])
    def pct(x: np.ndarray, q: float) -> float:
        return round(float(1e3 * np.percentile(x, q)), 2)

    return {"parts": len(parts), "mesh_watertight": bool(mesh.is_watertight),
            "outside_mm": {"p50": pct(d, 50), "p95": pct(d, 95), "max": pct(d, 100)},
            "uncovered_mm": {"p95": pct(gap, 95), "max": pct(gap, 100)}}


def main() -> None:
    import trimesh

    from extreme_motion_retargeting.datasets.humoto_hoi import (
        objects_of,
        read_converted,
    )
    from extreme_motion_retargeting.paths import DATA_DIR, DATASETS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sequences", nargs="+", help="converted HUMOTO sequences")
    ap.add_argument("--objects", nargs="*", default=None, help="only these object names (default: every object)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <data>/datasets/hoi/humoto_parts")
    ap.add_argument("--max-parts", type=int, default=32)
    ap.add_argument("--resolution", type=int, default=200000)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out_dir = args.out_dir or DATA_DIR / DATASETS / "hoi" / "humoto_parts"
    for seq in args.sequences:
        for o in objects_of(read_converted(seq)):
            if args.objects and o["name"] not in args.objects:
                continue
            folder = out_dir / o["name"]
            h = mesh_hash(o["vertices"], o["faces"])
            rep_path = folder / "parts_report.json"
            if rep_path.is_file():
                old = json.loads(rep_path.read_text())
                if old.get("mesh_hash") != h:
                    raise SystemExit(f"{seq}: object {o['name']} has another mesh than the one decomposed before "
                                     f"({old.get('sequence')})")
                if not args.overwrite:
                    print(f"{o['name']}: exists ({old['check']['parts']} parts)")
                    continue
            mesh = trimesh.Trimesh(o["vertices"], o["faces"], process=True)
            parts = decompose(mesh, args.max_parts, args.resolution)
            (folder / "collision").mkdir(parents=True, exist_ok=True)
            geoms = []
            for k, p in enumerate(parts):
                f = f"collision/part_{k:02d}.stl"
                p.export(folder / f)
                geoms.append({"file": f, "type": "mesh"})
            (folder / "collision.json").write_text(json.dumps({"geoms": geoms}, indent=1))
            mesh.export(folder / "mesh.stl")
            rep = {"object": o["name"], "sequence": seq, "mesh_hash": h, "tool": "vhacdx via trimesh",
                   "max_parts": args.max_parts, "resolution": args.resolution, "check": check(mesh, parts)}
            rep_path.write_text(json.dumps(rep, indent=1))
            print(json.dumps({"object": o["name"], **rep["check"]}), flush=True)


if __name__ == "__main__":
    main()
