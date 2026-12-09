"""Collision spheres and self-collision pairs of a humanoid with dexterous hands (the HOI robot)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace


def _stock_hand_links(hoi, body_cfg) -> list[str]:
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel

    body = MjRobotModel(body_cfg)
    m, links, out = body.model, set(body_cfg.link_names), []
    for g in body.eval_geoms:
        if m.geom_dataid[g] >= 0 and m.mesh(int(m.geom_dataid[g])).name in hoi.remove_body_meshes:
            b = int(m.geom_bodyid[g])
            while m.body(b).name not in links:
                b = int(m.body_parentid[b])
            if m.body(b).name not in out:
                out.append(m.body(b).name)
    return out


def _merge_palm_slabs(hoi, side: str, parts: list, group_m: float) -> list:
    import numpy as np

    from extreme_motion_retargeting.geometry.sphere_fit import HullPart

    if not (slabs := hoi.raw.get("hand_collision", {}).get("convex_slabs", {}).get(hoi.hand_config().palm_link)):
        return parts
    k, axis = (
        max(1, round(group_m / float(slabs.get("slab_m", 0.005)))),
        hoi.mount_transform(side)[:3, :3][:, "xyz".index(slabs.get("axis", "y"))],
    )
    hulls = sorted((p for p in parts if isinstance(p, HullPart)), key=lambda p: float(p.vertices.mean(0) @ axis))
    return [p for p in parts if not isinstance(p, HullPart)] + [
        HullPart(np.concatenate([p.vertices for p in hulls[i : i + k]])) for i in range(0, len(hulls), k)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        (
            "--robot",
            dict(default="unitree_g1_sharpa_wave", help="registered humanoid (unitree_g1, unitree_h2) or config path"),
        ),
        ("--tree-distance", dict(type=int, default=2)),
        ("--write-config", dict(action="store_true", help="update the robot config's sphere set entry")),
        (
            "--palm-slab-group-m",
            dict(
                type=float,
                default=0.025,
                help="a palm split into convex slabs (hand_collision.convex_slabs) is fitted as the hulls of groups "
                "of adjacent slabs this long (thin slabs only admit spheres as thick as the slab)",
            ),
        ),
        (
            "--palm-max-spheres",
            dict(
                type=int,
                default=48,
                help="sphere budget of the palm (default 48, SHARPA Wave's; the larger Dex5 palm takes 96)",
            ),
        ),
        (
            "--pairs-only",
            dict(
                action="store_true",
                help="keep the robot's sphere set (configs/robots/collision/<robot>.yml) as it is and only derive its "
                "self-collision pairs again (with --write-config: into configs/robots/<robot>.json)",
            ),
        ),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    import numpy as np
    import yaml

    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel, collision_parts
    from extreme_motion_retargeting.geometry.sphere_fit import FitSettings, fit_link, spheres_overlap
    from extreme_motion_retargeting.robots.hoi_robot import SIDES, HOIRobotConfig, hand_links
    from extreme_motion_retargeting.robots.humanoid import (
        HumanoidConfig,
        format_config_json,
        resolve_humanoid_config,
        resolve_sphere_source,
    )

    hand_cfg = FitSettings(
        grid=0.003,
        inflate=0.002,
        tol=0.0015,
        target_frac=0.99,
        max_spheres=16,
        n_targets=4000,
        min_radius=0.003,
        n_check=8000,
    )
    palm_cfg = replace(
        FitSettings(
            grid=0.004,
            inflate=0.002,
            tol=0.002,
            target_frac=0.99,
            max_spheres=48,
            n_targets=8000,
            min_radius=0.004,
            n_check=16000,
        ),
        max_spheres=args.palm_max_spheres,
    )
    hoi, cfg_path = HOIRobotConfig.load(args.robot), resolve_humanoid_config(args.robot)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("collision_spheres", None)
    raw.pop("default_spheres", None)
    cfg_path.write_text(format_config_json(raw), encoding="utf-8")
    cfg, body_cfg = HumanoidConfig.load(args.robot), hoi.body_config()
    body_yaml = yaml.safe_load(resolve_sphere_source(body_cfg.sphere_source()).read_text(encoding="utf-8"))
    body_pairs, robot = [list(p) for p in body_cfg.pairs_for()], MjRobotModel(cfg)
    m = robot.model
    hand_bodies = {side: set(hand_links(hoi, side)) for side in SIDES}
    all_hand = set().union(*hand_bodies.values())
    hand_geoms = [g for g in robot.eval_geoms if m.body(int(m.geom_bodyid[g])).name in all_hand]
    spheres = {
        link: (np.array([s["center"] for s in ss], float), np.array([s["radius"] for s in ss], float))
        for link, ss in body_yaml["collision_spheres"].items()
    }
    body_links, report, out = set(spheres), {}, paths.CONFIG_DIR / "robots" / "collision" / f"{hoi.name}.yml"
    prev = yaml.safe_load(out.read_text(encoding="utf-8")) if args.pairs_only else None
    stock, refit = ([] if prev is not None else _stock_hand_links(hoi, body_cfg)), {}
    if stock:
        body_settings = FitSettings(**body_yaml["meta"]["settings"]["body"])
        parts = collision_parts(
            m,
            cfg.link_names,
            cfg.root_link,
            geoms=[g for g in robot.eval_geoms if m.body(int(m.geom_bodyid[g])).name not in all_hand],
        )
        for link in stock:
            fit = fit_link(parts[link], body_settings)
            spheres[link], cov = (fit.centers, fit.radii), fit.report["coverage"]
            refit[link] = {
                "reason": "the body set covers the removed stock hand",
                "settings": "the body set's (meta.settings.body)",
                "parts": fit.report["parts"],
                "spheres": fit.report["spheres"],
                "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()},
            }
            print(f"body  {link:28s} refit: {fit.report['spheres']} spheres, <=2mm {100 * cov['frac_within_2mm']:.1f}%")
    hand_link_of: dict[str, str] = {}
    if prev is not None:
        spheres = {
            lk: (np.array([s["center"] for s in ss], float), np.array([s["radius"] for s in ss], float))
            for lk, ss in prev["collision_spheres"].items()
        }
        report = prev["meta"]["hand_links"]
        hand_link_of = {lk: r["side"] for lk, r in report.items()}
    for side in SIDES if prev is None else ():
        parts = collision_parts(
            m,
            cfg.link_names,
            cfg.root_link,
            geoms=[g for g in hand_geoms if m.body(int(m.geom_bodyid[g])).name in hand_bodies[side]],
        )
        for link, ps in parts.items():
            palm = link == hoi.mount_parent(side)
            ps = _merge_palm_slabs(hoi, side, ps, args.palm_slab_group_m) if palm else ps
            fit = fit_link(ps, palm_cfg if palm else hand_cfg)
            spheres[link] = (
                (np.concatenate([spheres[link][0], fit.centers]), np.concatenate([spheres[link][1], fit.radii]))
                if link in spheres
                else (fit.centers, fit.radii)
            )
            hand_link_of[link], cov = side, fit.report["coverage"]
            report[link] = {
                "group": "palm" if palm else "hand",
                "side": side,
                "parts": fit.report["parts"],
                "spheres": fit.report["spheres"],
                "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()},
            }
            print(
                f"{side:5s} {link:28s} {len(ps):3d} parts {fit.report['spheres']:3d} spheres infl "
                f"{fit.report['inflation_bound_mm']:.1f} mm <=2mm {100 * cov['frac_within_2mm']:.1f}%"
            )
    robot.set_qpos(np.array([0.0, 0.0, 2.0]), np.array([1.0, 0, 0, 0]), np.zeros(len(robot.joint_names)))
    d = robot.data
    world = {
        lk: (d.xpos[m.body(lk).id] + c @ d.xmat[m.body(lk).id].reshape(3, 3).T, r) for lk, (c, r) in spheres.items()
    }
    links, hand_only, kept, dropped = (
        [lk for lk in cfg.link_names if lk in spheres],
        {lk for lk in hand_link_of if lk not in body_links},
        [],
        [],
    )
    have, own_arm = (
        {tuple(sorted(p)) for p in body_pairs},
        {lk: side for side in SIDES for lk in hoi.forearm_links(side)},
    )
    for i, a in enumerate(links):
        for b in links[i + 1 :]:
            if (a not in hand_only and b not in hand_only) or (
                a in hand_only and b in hand_only and hand_link_of[a] == hand_link_of[b]
            ):
                continue
            hand, other = (a, b) if a in hand_only else (b, a)
            if (
                own_arm.get(other) != hand_link_of[hand]
                and robot.tree_distance_between(m.body(a).id, m.body(b).id) > args.tree_distance
                and tuple(sorted((a, b))) not in have
            ):
                (dropped if spheres_overlap(*world[a], *world[b]) < 0 else kept).append([a, b])
    pairs = body_pairs + kept
    n_sph, n_hand = (
        sum(len(r) for _, r in spheres.values()),
        sum(len(spheres[lk][1]) for lk in hand_only) + sum(report[lk]["spheres"] for lk in report if lk in body_links),
    )
    self_collision = {
        "tree_distance": args.tree_distance,
        "body_pairs": len(body_pairs),
        "hand_pairs": len(kept),
        "sphere_pairs": sum(len(spheres[a][1]) * len(spheres[b][1]) for a, b in pairs),
        "dropped_overlap_at_zero_pose": dropped,
    }
    meta = {
        "robot": hoi.name,
        "generator": "scripts/setup/build_hoi_robot.py",
        "body_spheres": body_cfg.sphere_source(),
        "hand": hoi.hand,
        "settings": {
            "hand": hand_cfg.to_dict(),
            "palm": palm_cfg.to_dict(),
            "palm_slab_group_m": args.palm_slab_group_m,
        },
        "num_spheres": n_sph,
        "num_hand_spheres": n_hand,
        "self_collision": self_collision,
        "hand_links": report,
        **({"body_refit": refit} if refit else {}),
    }
    data = {
        "meta": meta,
        "collision_spheres": {
            lk: [
                {"center": [round(float(x), 6) for x in c], "radius": round(float(r), 6)}
                for c, r in zip(*spheres[lk], strict=True)
            ]
            for lk in links
        },
        **({"floor_points": body_yaml["floor_points"]} if body_yaml.get("floor_points") else {}),
    }
    if prev is not None:
        data = prev
        data["meta"]["self_collision"] = self_collision
    out.write_text(
        "# Generated by scripts/setup/build_hoi_robot.py; do not edit by hand.\n"
        + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120),
        encoding="utf-8",
    )
    if args.write_config:
        raw["collision_spheres"] = {
            "fitted": {
                "source": f"config:robots/collision/{hoi.name}.yml",
                "note": f"fitted by scripts/setup/build_hoi_robot.py ({n_sph} spheres, {n_hand} on hands)",
                "self_collision": {"pairs": pairs},
            }
        }
        raw["default_spheres"] = "fitted"
    cfg_path.write_text(format_config_json(raw), encoding="utf-8")
    print(f"wrote {paths.show_path(out)} ({n_sph} spheres, {len(pairs)} pairs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
