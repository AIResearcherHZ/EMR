"""Floor support points of every robot link other than the feet, for whole-body floor contact.

The feet are kept above the floor by ``floor_points`` of the sphere set (``scripts/setup/fit_collision_spheres.py``):
hull vertices that bound the foot from below in every orientation. The other links are kept above it by their
collision spheres, which cover the evaluation geometry only to within about a centimetre and miss what only the
visual meshes have (G1's rubber hands: about 13 cm of hand beyond the wrist's collision mesh; H2's knee shells
below the knee cylinder). This script gives every other link the same kind of points, on its *render geometry*:
the evaluation geometry plus every visual mesh of the link (meshes as convex hulls, spheres sampled on their
surface), so that what a video shows stays above the floor. The locomotion floor CBF uses them, when
``floor.constraint.body_points`` is set, instead of the link's spheres, with a fixed number of rows per link (its
lowest points each step).

Points: :func:`~extreme_motion_retargeting.geometry.sphere_fit.support_points` of the link's hull vertices, in the
link frame: the lowest point is within ``--tol`` on the 50,000 fitting directions only. Between them the error can be
larger; the check on 400,000 other directions (``max_error_mm`` per link in ``meta``) reaches about 1.2 mm with the
default 0.9 mm (G1: up to 1.20 mm on the wrist_yaw links, H2: up to 1.09 mm on the torso). Nothing warns when the
check exceeds ``--tol``.

Writes ``configs/robots/collision/<robot>_floor_points.yml`` (``floor_points: {link: [[x, y, z], ...]}`` and
``meta``: source model relative to the assets root, its sha256, the tolerance, the per-link report). Needs the
optional ``eval`` extra (MuJoCo).

Usage::

    uv run --extra eval python scripts/setup/fit_floor_points.py --robot unitree_g1
    uv run --extra eval python scripts/setup/fit_floor_points.py --robot unitree_h2
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.eval.robot_model import MjRobotModel, collision_parts, evaluation_model_path
from extreme_motion_retargeting.geometry.sphere_fit import (
    CapsulePart,
    HullPart,
    SpherePart,
    fibonacci_directions,
    support_points,
)
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

TOL = 0.0009  # m, as the feet's floor points; holds on the fitting directions only (other directions: up to
# about 1.2 mm, i.e. slightly more than the 1 mm floor margin of the locomotion configs; see meta max_error_mm)


def part_vertices(part) -> np.ndarray:
    """Points whose convex hull is (or, for round parts, closely contains) a part."""
    if isinstance(part, HullPart):
        return part.vertices
    dirs = fibonacci_directions(2000)
    if isinstance(part, SpherePart):
        return np.asarray(part.center) + part.radius * dirs
    if isinstance(part, CapsulePart):
        return np.concatenate([np.asarray(p) + part.radius * dirs for p in (part.p0, part.p1)])
    raise TypeError(f"unsupported part {type(part).__name__}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="registered humanoid (unitree_g1, unitree_h2) or config path")
    ap.add_argument("--tol", type=float, default=TOL,
                    help="support error (m) of the points on the fitting directions (default 0.0009)")
    ap.add_argument("--out", type=Path, default=None,
                    help="YAML path (default: <config root>/robots/collision/<robot>_floor_points.yml)")
    args = ap.parse_args(argv)

    cfg = HumanoidConfig.load(args.robot)
    default = paths.CONFIG_DIR / "robots" / "collision" / f"{cfg.name}_floor_points.yml"
    out = paths.resolve_repo_path(args.out or default)
    robot = MjRobotModel(cfg)
    m = robot.model
    geoms = sorted(set(robot.eval_geoms) | set(robot.visual_geoms))
    parts = collision_parts(m, cfg.link_names, cfg.root_link, geoms=geoms)
    points: dict[str, np.ndarray] = {}
    report: dict[str, dict] = {}
    for link in cfg.link_names:
        if link not in parts or link in robot.foot_links:
            continue
        verts = np.concatenate([part_vertices(p) for p in parts[link]])
        idx, rep = support_points(verts, args.tol)
        points[link] = verts[idx]
        report[link] = {"parts": len(parts[link]), **{k: (round(v, 4) if isinstance(v, float) else v)
                                                       for k, v in rep.items()}}
        print(f"{link:28s} {len(parts[link]):2d} parts {rep['hull_vertices']:5d} hull vertices -> {rep['points']:4d} "
              f"points, support error <= {rep['max_error_mm']:.3f} mm")
    model_path = evaluation_model_path(cfg)
    data = {
        "meta": {
            "robot": cfg.name,
            "generator": "scripts/setup/fit_floor_points.py",
            "source_model": f"assets:{model_path.relative_to(paths.ASSETS_DIR).as_posix()}",
            "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "geometry": "render geometry: the evaluation geometry plus every visual mesh of the link (MuJoCo-compiled, "
                        "mesh convex hulls, spheres sampled on their surface), in link frames at qpos0",
            "excluded": {"feet": list(robot.foot_links),
                         "note": "the feet have the floor points of the sphere set (fit_collision_spheres.py)"},
            "tol_mm": 1000.0 * args.tol,
            "num_points": int(sum(len(p) for p in points.values())),
            "links": report,
        },
        "floor_points": {link: [[round(float(x), 6) for x in p] for p in pts] for link, pts in points.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Generated by scripts/setup/fit_floor_points.py; do not edit by hand.\n"
                   + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120), encoding="utf-8")
    print(f"wrote {paths.show_path(out)} ({data['meta']['num_points']} points on {len(points)} links)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
