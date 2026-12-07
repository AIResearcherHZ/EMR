"""Fit collision spheres to a humanoid's evaluation geometry and derive its self-collision pairs.

The geometry is the robot's MuJoCo evaluation model (``evaluation.model`` of
``configs/robots/<robot>.json``), so the fitted spheres cover exactly what the locomotion
evaluation scores: MuJoCo compiles the MJCF / URDF (mesh geoms become their convex hulls, fixed
links are fused) and every geom of the evaluation geometry (``evaluation.geometry``: the collision
geoms plus the visual meshes of links whose collision geometry is missing or only spheres, see
:mod:`extreme_motion_retargeting.eval.robot_model`) is exported in its link frame
(:func:`extreme_motion_retargeting.eval.robot_model.collision_parts`). Spheres are copied, capsules
become sphere chains and hulls (meshes, boxes, cylinders) are covered greedily
(:mod:`extreme_motion_retargeting.geometry.sphere_fit`). Feet (the end-effector links of
``left_foot`` / ``right_foot``) without floor points get dense settings so that every foot surface
point lies at most about 2 mm outside the spheres; the other links, and feet with floor points
(whose spheres only serve self-collision; ``--dense-feet`` to fit them densely too), trade coverage
against sphere count.
``--geometry collision`` fits the collision geoms alone (the ``fitted_collision_geoms`` sets, with
``--no-floor-points`` for G1, whose feet are then the 4 MJCF sole spheres).

Floor points: spheres cannot cover a foot mesh without reaching below the sole (the inflation, up
to 5 mm), which would make the floor CBF hold the sole that far above the floor, and a foot
modelled by a few sole spheres (G1: 4 spheres of 5 mm at the sole corners) lets the corners of the
real foot dig into the floor when the foot pitches or rolls. The YAML therefore lists
``floor_points`` for every foot whose evaluation sole geometry (``evaluation.foot_geometry``: the
visual foot mesh for G1, the collision foot mesh for H2) is made of hulls: hull vertices that bound
the foot from below in every orientation to within ``--floor-point-tol``
(:func:`~extreme_motion_retargeting.geometry.sphere_fit.support_points`). The locomotion floor CBF
uses them instead of the foot's spheres (``floor.constraint.link_points``); the spheres still serve
self-collision.

Self-collision pairs: every pair of links with spheres that are more than ``--tree-distance``
joints apart in the kinematic tree (2, the evaluation's filter: excludes parent / child and links
two joints apart), minus the pairs whose spheres already overlap at the zero pose.

Writes (needs the optional ``eval`` extra for MuJoCo):

* ``configs/robots/collision/<robot>.yml``: bubblify format (``collision_spheres: {link: [{center,
  radius}]}``), ``floor_points`` and ``meta`` (source model relative to the assets root, its sha256
  and git commit, the evaluation geometry, the fitter settings, per-link coverage and inflation,
  the pairs that were dropped);
* with ``--write-config``: the ``fitted`` entry of ``configs/robots/<robot>.json`` (sphere source
  and self-collision pairs).

Usage::

    uv run --extra eval python scripts/setup/fit_collision_spheres.py --robot unitree_g1 --write-config
    uv run --extra eval python scripts/setup/fit_collision_spheres.py --robot unitree_h2 --write-config
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.eval.robot_model import GEOMETRY_MODES, MjRobotModel, collision_parts, \
    evaluation_model_path
from extreme_motion_retargeting.geometry.sphere_fit import FitSettings, HullPart, fit_link, spheres_overlap, support_points
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, format_config_json, resolve_humanoid_config

# Feet: every sampled surface point covered within 1.5 mm (checked within 2 mm on an independent
# sample), spheres reach at most 5 mm beyond the foot. Other links: 99% of the targets within 6 mm,
# at most 16 spheres per link, spheres reach at most 8 mm beyond the geometry.
FOOT = FitSettings(grid=0.005, inflate=0.005, tol=0.0015, target_frac=1.0, max_spheres=96, n_targets=16000,
                   n_check=40000)
BODY = FitSettings(grid=0.008, inflate=0.008, tol=0.006, target_frac=0.99, max_spheres=16, n_targets=8000,
                   n_check=20000)
# Floor points of the feet: every orientation's lowest point within 0.9 mm (below the 1 mm floor
# margin of the locomotion configs).
FLOOR_POINT_TOL = 0.0009


def git_commit(path: Path) -> str | None:
    """Upstream commit of the model at ``path``: the ``Commit:`` line of the ``SOURCE.txt`` that
    ``scripts/setup/fetch_assets.py`` writes into a downloaded asset folder, else the commit of the git
    checkout that holds ``path`` (assets linked from a pinned upstream checkout)."""
    for folder in path.parents:
        if folder == paths.ASSETS_DIR or not folder.is_relative_to(paths.ASSETS_DIR):
            break
        source = folder / "SOURCE.txt"
        if source.is_file():
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.startswith("Commit:"):
                    return line.removeprefix("Commit:").strip() or None
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path.resolve().parent, capture_output=True,
                             encoding="utf-8", check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def self_collision_pairs(robot: MjRobotModel, spheres: dict[str, tuple[np.ndarray, np.ndarray]],
                         tree_distance: int) -> tuple[list[list[str]], list[list[str]]]:
    """Link pairs more than ``tree_distance`` joints apart (kept, dropped-at-zero-pose)."""
    import mujoco

    m, d = robot.model, robot.data
    robot.set_qpos(np.array([0.0, 0.0, 2.0]), np.array([1.0, 0, 0, 0]), np.zeros(len(robot.joint_names)))
    world = {}
    for link, (c, r) in spheres.items():
        b = m.body(link).id
        world[link] = (d.xpos[b] + c @ d.xmat[b].reshape(3, 3).T, r)
    links = [link for link in robot.config.link_names if link in spheres]
    kept, dropped = [], []
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            if robot.tree_distance_between(m.body(a).id, m.body(b).id) <= tree_distance:
                continue
            gap = spheres_overlap(*world[a], *world[b])
            (dropped if gap < 0 else kept).append([a, b])
    del mujoco
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="registered humanoid (unitree_g1, unitree_h2) or config path")
    ap.add_argument("--name", default="fitted", help="sphere set name in the robot config (default: fitted)")
    ap.add_argument("--out", type=Path, default=None,
                    help="YAML path (default: <config root>/robots/collision/<robot>.yml)")
    ap.add_argument("--tree-distance", type=int, default=2)
    ap.add_argument("--write-config", action="store_true", help="update the robot config's sphere set entry")
    ap.add_argument("--set-default", action="store_true", help="also make the set the robot's default_spheres")
    ap.add_argument("--geometry", default=None, choices=GEOMETRY_MODES,
                    help="geometry to cover (default the robot config's evaluation.geometry)")
    ap.add_argument("--no-floor-points", action="store_true", help="do not derive floor points for the feet")
    ap.add_argument("--dense-feet", action="store_true",
                    help="fit feet with floor points with the dense foot settings too (default: body settings)")
    ap.add_argument("--floor-point-tol", type=float, default=FLOOR_POINT_TOL,
                    help="support error (m) of the floor points of hull-only feet (default 0.0009)")
    for prefix, s in (("foot", FOOT), ("body", BODY)):
        for key in ("grid", "inflate", "tol", "target_frac"):
            ap.add_argument(f"--{prefix}-{key.replace('_', '-')}", type=float, default=getattr(s, key))
        ap.add_argument(f"--{prefix}-max-spheres", type=int, default=s.max_spheres)
    args = ap.parse_args(argv)

    cfg_path = resolve_humanoid_config(args.robot)
    cfg = HumanoidConfig.load(args.robot)
    out = paths.resolve_repo_path(args.out or paths.CONFIG_DIR / "robots" / "collision" / f"{cfg.name}.yml")
    if args.write_config and not out.resolve().is_relative_to(paths.CONFIG_DIR.resolve()):
        # the robot config refers to the YAML as "config:<path relative to the config root>"
        ap.error(f"--write-config needs --out under the package config root ({paths.show_path(paths.CONFIG_DIR)}); "
                 f"got {paths.show_path(out)}")
    robot = MjRobotModel(cfg, geometry=args.geometry)
    settings = {
        p: FitSettings(**{**base.to_dict(), **{k: getattr(args, f"{p}_{k}") for k in
                                               ("grid", "inflate", "tol", "target_frac", "max_spheres")}})
        for p, base in (("foot", FOOT), ("body", BODY))}
    parts = collision_parts(robot.model, cfg.link_names, cfg.root_link)
    floor_points: dict[str, np.ndarray] = {}
    floor_report: dict[str, dict] = {}
    for link in () if args.no_floor_points else robot.foot_links:
        sole = collision_parts(robot.model, (link,), cfg.root_link,
                               geoms=robot.foot_geom_ids(link, robot.foot_geometry))[link]
        if all(isinstance(p, HullPart) for p in sole):
            verts = np.concatenate([p.vertices for p in sole])
            idx, rep = support_points(verts, args.floor_point_tol)
            floor_points[link] = verts[idx]
            floor_report[link] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}
            print(f"{link}: {rep['points']} floor points of {rep['hull_vertices']} hull vertices, "
                  f"support error <= {rep['max_error_mm']:.3f} mm")
    fitted: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    report: dict[str, dict] = {}
    print(f"{cfg.name}: {sum(len(p) for p in parts.values())} collision geoms on {len(parts)} links")
    print(f"{'link':28s} {'group':5s} {'parts':>5s} {'spheres':>7s} {'infl mm':>7s} {'<=2mm':>7s} {'p99 mm':>7s} "
          f"{'max mm':>7s}")
    for link in cfg.link_names:
        if link not in parts:
            continue
        # Feet with floor points: their spheres only serve self-collision, so they get the body settings.
        dense = link in robot.foot_links and (link not in floor_points or args.dense_feet)
        group = "foot" if dense else "body"
        fit = fit_link(parts[link], settings[group])
        fitted[link] = (fit.centers, fit.radii)
        cov = fit.report["coverage"]
        report[link] = {"group": group, "parts": fit.report["parts"], "spheres": fit.report["spheres"],
                        "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                        "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()}}
        print(f"{link:28s} {group:5s} {len(parts[link]):5d} {len(fit.radii):7d} {fit.report['inflation_bound_mm']:7.1f} "
              f"{100 * cov['frac_within_2mm']:6.1f}% {cov['under_p99_mm']:7.2f} {cov['under_max_mm']:7.2f}")
    kept, dropped = self_collision_pairs(robot, fitted, args.tree_distance)
    n_sph = sum(len(r) for _, r in fitted.values())
    n_sph_pairs = sum(len(fitted[a][1]) * len(fitted[b][1]) for a, b in kept)
    print(f"spheres: {n_sph}; self-collision link pairs: {len(kept)} kept ({n_sph_pairs} sphere pairs), "
          f"{len(dropped)} dropped (overlap at the zero pose): {dropped}")

    model_path = evaluation_model_path(cfg)
    model_rel = model_path.relative_to(paths.ASSETS_DIR).as_posix()
    meta = {
        "robot": cfg.name,
        "generator": "scripts/setup/fit_collision_spheres.py",
        "source_model": f"assets:{model_rel}",
        "source_model_sha256": sha256(model_path),
        "source_commit": git_commit(model_path),
        "geometry": ("MuJoCo-compiled collision geoms (mesh convex hulls) in link frames at qpos0"
                     if robot.geometry == "collision" else
                     "MuJoCo-compiled evaluation geometry (collision geoms plus the selected visual meshes; mesh convex "
                     "hulls) in link frames at qpos0"),
        "evaluation_geometry": robot.geometry,
        "visual_supplement": sorted({robot.model.body(int(robot.model.geom_bodyid[g])).name
                                     for g in robot.geoms.supplement}),
        "foot_geometry": robot.foot_geometry,
        "settings": {k: v.to_dict() for k, v in settings.items()},
        "foot_links": list(robot.foot_links),
        "num_spheres": n_sph,
        "self_collision": {"tree_distance": args.tree_distance, "pairs": len(kept), "sphere_pairs": n_sph_pairs,
                           "dropped_overlap_at_zero_pose": dropped},
        "links": report,
    }
    if floor_points:
        meta["floor_points"] = {
            "note": "hull vertices of the feet's evaluation sole geometry that bound the foot from below in every "
                    "orientation to within the support error (geometry/sphere_fit.py support_points); the floor CBF "
                    "uses them instead of the foot spheres",
            "links": floor_report}
    data = {
        "meta": meta,
        "collision_spheres": {
            link: [{"center": [round(float(x), 6) for x in c], "radius": round(float(r), 6)}
                   for c, r in zip(*fitted[link], strict=False)]
            for link in cfg.link_names if link in fitted},
    }
    if floor_points:
        data["floor_points"] = {link: [[round(float(x), 6) for x in p] for p in pts]
                                for link, pts in floor_points.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Generated by scripts/setup/fit_collision_spheres.py; do not edit by hand.\n"
                   + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120), encoding="utf-8")
    print(f"wrote {paths.show_path(out)}")
    if args.write_config:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        source = f"config:{out.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix()}"  # checked above
        spheres = dict(raw.get("collision_spheres", {}))
        covered = "collision geoms" if robot.geometry == "collision" else f"evaluation geometry ({robot.geometry})"
        spheres[args.name] = {
            "source": source,
            "note": f"fitted to the evaluation model's {covered} by scripts/setup/fit_collision_spheres.py ({n_sph} "
                    f"spheres; settings, coverage and provenance in the YAML meta)",
            "self_collision": {
                "note": f"link pairs more than {args.tree_distance} joints apart, without the pairs whose spheres "
                        f"overlap at the zero pose ({len(dropped)} dropped, listed in the YAML meta)",
                "pairs": kept}}
        raw["collision_spheres"] = spheres
        if args.set_default:
            raw["default_spheres"] = args.name
        cfg_path.write_text(format_config_json(raw), encoding="utf-8")
        print(f"updated {paths.show_path(cfg_path)} ({args.name}: {len(kept)} link pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
