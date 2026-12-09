"""Convex parts of HUMOTO objects (the ``object_parts_humoto`` folder of the HOI methods, ``--humoto-parts``)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def mesh_hash(v: np.ndarray, f: np.ndarray) -> str:
    h = hashlib.sha1(np.ascontiguousarray(v, np.float32).tobytes())
    h.update(np.ascontiguousarray(f, np.int64).tobytes())
    return h.hexdigest()[:16]


def decompose(mesh, max_parts: int, resolution: int) -> list:
    import trimesh

    parts = mesh.convex_decomposition(
        maxConvexHulls=max_parts,
        resolution=resolution,
        maxNumVerticesPerCH=64,
        minimumVolumePercentErrorAllowed=0.5,
        maxRecursionDepth=12,
    )
    return [
        p if isinstance(p, trimesh.Trimesh) else trimesh.Trimesh(**p)
        for p in ([parts] if isinstance(parts, trimesh.Trimesh) else parts)
    ]


def check(mesh, parts: list, n: int = 20000) -> dict:
    import trimesh

    rng, (surf, _), gap = np.random.default_rng(0), trimesh.sample.sample_surface(mesh, n, seed=0), None
    gap = np.full(len(surf), np.inf)
    for p in parts:
        gap = np.minimum(
            gap,
            np.where(
                p.contains(surf) if p.is_watertight else np.zeros(len(surf), bool),
                0.0,
                np.abs(trimesh.proximity.closest_point(p, surf)[1]),
            ),
        )
    pts = np.concatenate(
        [
            trimesh.sample.sample_surface(p, max(200, n // max(len(parts), 1)), seed=int(rng.integers(1e9)))[0]
            for p in parts
        ]
    )
    out = ~mesh.contains(pts) if mesh.is_watertight else np.ones(len(pts), bool)
    d = np.abs(trimesh.proximity.closest_point(mesh, pts[out])[1]) if out.any() else np.zeros(1)
    pct = lambda x, q: round(float(1e3 * np.percentile(x, q)), 2)  # noqa: E731
    return {
        "parts": len(parts),
        "mesh_watertight": bool(mesh.is_watertight),
        "outside_mm": {"p50": pct(d, 50), "p95": pct(d, 95), "max": pct(d, 100)},
        "uncovered_mm": {"p95": pct(gap, 95), "max": pct(gap, 100)},
    }


def main() -> None:
    import trimesh

    from extreme_motion_retargeting.datasets.humoto_hoi import objects_of, read_converted
    from extreme_motion_retargeting.paths import DATA_DIR, DATASETS

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sequences", nargs="+", help="converted HUMOTO sequences")
    for flag, kw in (
        ("--objects", dict(nargs="*", default=None, help="only these object names (default: every object)")),
        ("--out-dir", dict(type=Path, default=None, help="default <data>/datasets/hoi/humoto_parts")),
        ("--max-parts", dict(type=int, default=32)),
        ("--resolution", dict(type=int, default=200000)),
        ("--overwrite", dict(action="store_true")),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    out_dir = args.out_dir or DATA_DIR / DATASETS / "hoi" / "humoto_parts"
    for seq in args.sequences:
        for o in objects_of(read_converted(seq)):
            if args.objects and o["name"] not in args.objects:
                continue
            folder, h = out_dir / o["name"], mesh_hash(o["vertices"], o["faces"])
            rep_path = folder / "parts_report.json"
            if rep_path.is_file():
                old = json.loads(rep_path.read_text(encoding="utf-8"))
                if old.get("mesh_hash") != h:
                    raise SystemExit(f"{seq}: object {o['name']} mesh differs from {old.get('sequence')}")
                if not args.overwrite:
                    continue
            mesh = trimesh.Trimesh(o["vertices"], o["faces"], process=True)
            parts = decompose(mesh, args.max_parts, args.resolution)
            (folder / "collision").mkdir(parents=True, exist_ok=True)
            geoms = []
            for k, p in enumerate(parts):
                p.export(folder / f"collision/part_{k:02d}.stl")
                geoms.append({"file": f"collision/part_{k:02d}.stl", "type": "mesh"})
            (folder / "collision.json").write_text(json.dumps({"geoms": geoms}, indent=1), encoding="utf-8")
            mesh.export(folder / "mesh.stl")
            rep = {
                "object": o["name"],
                "sequence": seq,
                "mesh_hash": h,
                "tool": "vhacdx via trimesh",
                "max_parts": args.max_parts,
                "resolution": args.resolution,
                "check": check(mesh, parts),
            }
            rep_path.write_text(json.dumps(rep, indent=1), encoding="utf-8")
            print(json.dumps({"object": o["name"], **rep["check"]}), flush=True)


if __name__ == "__main__":
    main()
