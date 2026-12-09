"""Fit collision spheres to a humanoid's evaluation geometry and derive its self-collision pairs."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from extreme_motion_retargeting import paths

GEOMETRY_MODES, FLOOR_POINT_TOL = ("collision", "collision+visual_supplement", "visual"), 0.0009
FOOT_DEFAULTS = {
    "grid": 0.005,
    "inflate": 0.005,
    "tol": 0.0015,
    "target_frac": 1.0,
    "max_spheres": 96,
    "n_targets": 16000,
    "n_check": 40000,
}
BODY_DEFAULTS = {
    "grid": 0.008,
    "inflate": 0.008,
    "tol": 0.006,
    "target_frac": 0.99,
    "max_spheres": 16,
    "n_targets": 8000,
    "n_check": 20000,
}


def git_commit(path: Path) -> str | None:
    """Upstream commit of the model at ``path``: the ``Commit:`` line of the ``SOURCE.txt`` that
    ``scripts/setup/fetch_assets.py`` writes into a downloaded asset folder, else the commit of the git checkout that
    holds ``path`` (assets linked from a pinned upstream checkout).
    """
    for folder in path.parents:
        if folder == paths.ASSETS_DIR or not folder.is_relative_to(paths.ASSETS_DIR):
            break
        if (source := folder / "SOURCE.txt").is_file():
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.startswith("Commit:"):
                    return line.removeprefix("Commit:").strip() or None
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=path.resolve().parent,
                capture_output=True,
                encoding="utf-8",
                check=True,
            ).stdout.strip()
            or None
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--robot", dict(required=True, help="registered humanoid (unitree_g1, unitree_h2) or config path")),
        ("--name", dict(default="fitted", help="sphere set name in the robot config (default: fitted)")),
        (
            "--out",
            dict(type=Path, default=None, help="YAML path (default: <config root>/robots/collision/<robot>.yml)"),
        ),
        ("--tree-distance", dict(type=int, default=2)),
        ("--write-config", dict(action="store_true", help="update the robot config's sphere set entry")),
        ("--set-default", dict(action="store_true", help="also make the set the robot's default_spheres")),
        (
            "--geometry",
            dict(
                default=None,
                choices=GEOMETRY_MODES,
                help="geometry to cover (default the robot config's evaluation.geometry)",
            ),
        ),
        ("--no-floor-points", dict(action="store_true", help="do not derive floor points for the feet")),
        (
            "--dense-feet",
            dict(
                action="store_true",
                help="fit feet with floor points with the dense foot settings too (default: body settings)",
            ),
        ),
        (
            "--floor-point-tol",
            dict(
                type=float,
                default=FLOOR_POINT_TOL,
                help="support error (m) of the floor points of hull-only feet (default 0.0009)",
            ),
        ),
    ):
        ap.add_argument(flag, **kw)
    for prefix, s in (("foot", FOOT_DEFAULTS), ("body", BODY_DEFAULTS)):
        for key in ("grid", "inflate", "tol", "target_frac"):
            ap.add_argument(f"--{prefix}-{key.replace('_', '-')}", type=float, default=s[key])
        ap.add_argument(f"--{prefix}-max-spheres", type=int, default=s["max_spheres"])
    args = ap.parse_args(argv)
    import numpy as np
    import yaml

    from extreme_motion_retargeting.eval.robot_model import MjRobotModel, collision_parts, evaluation_model_path
    from extreme_motion_retargeting.geometry.sphere_fit import (
        FitSettings,
        HullPart,
        fit_link,
        spheres_overlap,
        support_points,
    )
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig, format_config_json, resolve_humanoid_config

    cfg_path, cfg = resolve_humanoid_config(args.robot), HumanoidConfig.load(args.robot)
    out = paths.resolve_repo_path(args.out or paths.CONFIG_DIR / "robots" / "collision" / f"{cfg.name}.yml")
    if args.write_config and not out.resolve().is_relative_to(paths.CONFIG_DIR.resolve()):
        ap.error(f"--write-config needs --out under {paths.show_path(paths.CONFIG_DIR)}; got {paths.show_path(out)}")
    robot = MjRobotModel(cfg, geometry=args.geometry)
    settings = {
        p: FitSettings(
            **{
                **base,
                **{k: getattr(args, f"{p}_{k}") for k in ("grid", "inflate", "tol", "target_frac", "max_spheres")},
            }
        )
        for p, base in (("foot", FOOT_DEFAULTS), ("body", BODY_DEFAULTS))
    }
    parts, floor_points, floor_report, fitted, report = (
        collision_parts(robot.model, cfg.link_names, cfg.root_link),
        {},
        {},
        {},
        {},
    )
    for link in () if args.no_floor_points else robot.foot_links:
        sole = collision_parts(
            robot.model, (link,), cfg.root_link, geoms=robot.foot_geom_ids(link, robot.foot_geometry)
        )[link]
        if all(isinstance(p, HullPart) for p in sole):
            verts = np.concatenate([p.vertices for p in sole])
            idx, rep = support_points(verts, args.floor_point_tol)
            floor_points[link] = verts[idx]
            floor_report[link] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}
    for link in cfg.link_names:
        if link in parts:
            group = "foot" if (link in robot.foot_links and (link not in floor_points or args.dense_feet)) else "body"
            fit = fit_link(parts[link], settings[group])
            fitted[link], cov = (fit.centers, fit.radii), fit.report["coverage"]
            report[link] = {
                "group": group,
                "parts": fit.report["parts"],
                "spheres": fit.report["spheres"],
                "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()},
            }
    m, d = robot.model, robot.data
    robot.set_qpos(np.array([0.0, 0.0, 2.0]), np.array([1.0, 0, 0, 0]), np.zeros(len(robot.joint_names)))
    world = {
        lk: (d.xpos[m.body(lk).id] + c @ d.xmat[m.body(lk).id].reshape(3, 3).T, r) for lk, (c, r) in fitted.items()
    }
    links, kept, dropped = [lk for lk in cfg.link_names if lk in fitted], [], []
    for i, a in enumerate(links):
        for b in links[i + 1 :]:
            if robot.tree_distance_between(m.body(a).id, m.body(b).id) > args.tree_distance:
                (dropped if spheres_overlap(*world[a], *world[b]) < 0 else kept).append([a, b])
    n_sph, model_path = sum(len(r) for _, r in fitted.values()), evaluation_model_path(cfg)
    meta = {
        "robot": cfg.name,
        "generator": "scripts/setup/fit_collision_spheres.py",
        "source_model": f"assets:{model_path.relative_to(paths.ASSETS_DIR).as_posix()}",
        "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "source_commit": git_commit(model_path),
        "evaluation_geometry": robot.geometry,
        "visual_supplement": sorted({m.body(int(m.geom_bodyid[g])).name for g in robot.geoms.supplement}),
        "foot_geometry": robot.foot_geometry,
        "settings": {k: v.to_dict() for k, v in settings.items()},
        "foot_links": list(robot.foot_links),
        "num_spheres": n_sph,
        "self_collision": {
            "tree_distance": args.tree_distance,
            "pairs": len(kept),
            "sphere_pairs": sum(len(fitted[a][1]) * len(fitted[b][1]) for a, b in kept),
            "dropped_overlap_at_zero_pose": dropped,
        },
        "links": report,
        **({"floor_points": {"links": floor_report}} if floor_points else {}),
    }
    data = {
        "meta": meta,
        "collision_spheres": {
            lk: [
                {"center": [round(float(x), 6) for x in c], "radius": round(float(r), 6)}
                for c, r in zip(*fitted[lk], strict=True)
            ]
            for lk in links
        },
        **(
            {"floor_points": {lk: [[round(float(x), 6) for x in p] for p in pts] for lk, pts in floor_points.items()}}
            if floor_points
            else {}
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Generated by scripts/setup/fit_collision_spheres.py; do not edit by hand.\n"
        + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120),
        encoding="utf-8",
    )
    if args.write_config:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        spheres = dict(raw.get("collision_spheres", {}))
        spheres[args.name] = {
            "source": f"config:{out.resolve().relative_to(paths.CONFIG_DIR.resolve()).as_posix()}",
            "note": f"fitted by scripts/setup/fit_collision_spheres.py ({n_sph} spheres)",
            "self_collision": {"pairs": kept},
        }
        raw["collision_spheres"] = spheres
        if args.set_default:
            raw["default_spheres"] = args.name
        cfg_path.write_text(format_config_json(raw), encoding="utf-8")
    print(f"wrote {paths.show_path(out)} ({n_sph} spheres, {len(kept)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
