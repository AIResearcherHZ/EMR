"""Collision spheres and self-collision pairs of a humanoid with dexterous hands (the HOI robot).

The body keeps its own fitted sphere set (``collision_spheres[default]`` of the body config, e.g.
``configs/robots/collision/unitree_g1.yml``: 248 spheres for G1, fitted to the G1 evaluation
geometry by ``fit_collision_spheres.py``). The hands get spheres fitted to their evaluation geometry
in the whole robot's MuJoCo model (:func:`extreme_motion_retargeting.robots.hoi_robot.build_mj_spec`;
SHARPA Wave: its URDF collision meshes, plus the visual mesh of links without collision geometry),
each geom assigned to its frax link (the palm is fixed to the wrist: its spheres join the wrist yaw
link's). The left hand is fitted on its own (mirrored) geometry.

Self-collision link pairs: the body set's pairs, plus every hand-body and hand-hand (left vs right)
pair of links more than ``--tree-distance`` joints apart (the evaluation's filter) whose spheres do
not overlap at the zero pose. Pairs between links of one hand are left to the dexterous terms
(fingers, palm: the palm's spheres ride on the wrist link, whose pairs with its own fingers are left
out too), as in the dexterous task, and pairs of a hand link and its own forearm (the wrist links up
to the elbow link, :meth:`HOIRobotConfig.forearm_links`) to the wrist, as in the two-stage body solve.
``--pairs-only`` keeps the sphere set as it is and only derives the pairs again.

Writes ``configs/robots/collision/<robot>.yml`` (bubblify format, the body's floor points, ``meta``)
and, with ``--write-config``, the ``fitted`` sphere set (source and pairs) of
``configs/robots/<robot>.json``.

Usage::

    uv run --extra eval python scripts/setup/build_hoi_robot.py --robot unitree_g1_sharpa_wave --write-config
    uv run --extra eval python scripts/setup/build_hoi_robot.py --robot unitree_h2_sharpa_wave --write-config
    uv run --extra eval python scripts/setup/build_hoi_robot.py --robot unitree_g1_dex5 --palm-max-spheres 96 --write-config
    uv run --extra eval python scripts/setup/build_hoi_robot.py --robot unitree_h2_dex5 --palm-max-spheres 96 --write-config
    uv run --extra eval python scripts/setup/build_hoi_robot.py --robot roboparty_rp1_rp_hand --pairs-only --write-config
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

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

# Hand links: 99% of the targets within 1.5 mm, spheres reach at most 2 mm beyond the geometry,
# at most 16 spheres per link (the palm 48); the finger links are 15-25 mm wide.
HAND = FitSettings(grid=0.003, inflate=0.002, tol=0.0015, target_frac=0.99, max_spheres=16, n_targets=4000,
                   min_radius=0.003, n_check=8000)
PALM = FitSettings(grid=0.004, inflate=0.002, tol=0.002, target_frac=0.99, max_spheres=48, n_targets=8000,
                   min_radius=0.004, n_check=16000)


def _stock_hand_links(hoi: HOIRobotConfig, body_cfg: HumanoidConfig) -> list[str]:
    """Links whose spheres in the body's set were fitted with a removed stock-hand mesh: the links
    that carry a ``remove_body_meshes`` mesh among the body evaluation model's evaluation geoms
    (H2: the wrist yaw links, into which the hand links are fused; G1: none, its rubber hands are
    visual only)."""
    body = MjRobotModel(body_cfg)
    m = body.model
    links = set(body_cfg.link_names)
    out = []
    for g in body.eval_geoms:
        if m.geom_dataid[g] < 0 or m.mesh(int(m.geom_dataid[g])).name not in hoi.remove_body_meshes:
            continue
        b = int(m.geom_bodyid[g])
        while m.body(b).name not in links:
            b = int(m.body_parentid[b])
        if m.body(b).name not in out:
            out.append(m.body(b).name)
    return out


def _merge_palm_slabs(hoi: HOIRobotConfig, side: str, parts: list, group_m: float) -> list:
    """The palm's slab hulls (``hand_collision.convex_slabs``, Dex5) as hulls of groups of adjacent
    slabs ``group_m`` long along the slab axis: the sphere fit's candidates are inscribed in one
    part, so 7 mm slabs would only admit 5.5 mm spheres. Other palms are returned as they are."""
    slabs = hoi.raw.get("hand_collision", {}).get("convex_slabs", {}).get(hoi.hand_config().palm_link)
    if not slabs:
        return parts
    from extreme_motion_retargeting.geometry.sphere_fit import HullPart

    k = max(1, round(group_m / float(slabs.get("slab_m", 0.005))))
    axis = hoi.mount_transform(side)[:3, :3][:, "xyz".index(slabs.get("axis", "y"))]  # slab axis in the wrist frame
    hulls = sorted((p for p in parts if isinstance(p, HullPart)), key=lambda p: float(p.vertices.mean(0) @ axis))
    rest = [p for p in parts if not isinstance(p, HullPart)]
    return rest + [HullPart(np.concatenate([p.vertices for p in hulls[i:i + k]])) for i in range(0, len(hulls), k)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", default="unitree_g1_sharpa_wave")
    ap.add_argument("--tree-distance", type=int, default=2)
    ap.add_argument("--write-config", action="store_true")
    ap.add_argument("--palm-slab-group-m", type=float, default=0.025,
                    help="a palm split into convex slabs (hand_collision.convex_slabs) is fitted as the hulls of groups "
                         "of adjacent slabs this long (thin slabs only admit spheres as thick as the slab)")
    ap.add_argument("--palm-max-spheres", type=int, default=PALM.max_spheres,
                    help="sphere budget of the palm (default 48, SHARPA Wave's; the larger Dex5 palm takes 96)")
    ap.add_argument("--pairs-only", action="store_true",
                    help="keep the robot's sphere set (configs/robots/collision/<robot>.yml) as it is and only derive its "
                         "self-collision pairs again (with --write-config: into configs/robots/<robot>.json)")
    args = ap.parse_args(argv)
    palm_settings = replace(PALM, max_spheres=args.palm_max_spheres)

    hoi = HOIRobotConfig.load(args.robot)
    cfg_path = resolve_humanoid_config(args.robot)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("collision_spheres", None)
    raw.pop("default_spheres", None)
    cfg_path.write_text(format_config_json(raw), encoding="utf-8")  # fit without a sphere set of its own
    cfg = HumanoidConfig.load(args.robot)
    body_cfg = hoi.body_config()
    body_yaml = yaml.safe_load(resolve_sphere_source(body_cfg.sphere_source()).read_text(encoding="utf-8"))
    body_pairs = [list(p) for p in body_cfg.pairs_for()]
    robot = MjRobotModel(cfg)
    m = robot.model
    hand_bodies = {side: set(hand_links(hoi, side)) for side in SIDES}
    all_hand = set().union(*hand_bodies.values())
    hand_geoms = [g for g in robot.eval_geoms if m.body(int(m.geom_bodyid[g])).name in all_hand]
    spheres: dict[str, tuple[np.ndarray, np.ndarray]] = {
        link: (np.array([s["center"] for s in ss], dtype=float), np.array([s["radius"] for s in ss], dtype=float))
        for link, ss in body_yaml["collision_spheres"].items()}
    body_links = set(spheres)
    report: dict[str, dict] = {}
    # a body set fitted with a stock hand that the dexterous hands replace (H2: <side>_hand_link, a
    # collision mesh fused into the wrist yaw link): that link is refitted to its own geometry in
    # the whole robot's model, with the body set's settings
    out = paths.CONFIG_DIR / "robots" / "collision" / f"{hoi.name}.yml"
    # --pairs-only: the robot's sphere set as it is (no fit), only its self-collision pairs derived again
    prev = yaml.load(out.read_text(encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) \
        if args.pairs_only else None
    stock = [] if prev is not None else _stock_hand_links(hoi, body_cfg)
    refit: dict[str, dict] = {}
    if stock:
        body_settings = FitSettings(**body_yaml["meta"]["settings"]["body"])
        body_geoms = [g for g in robot.eval_geoms if m.body(int(m.geom_bodyid[g])).name not in all_hand]
        parts = collision_parts(m, cfg.link_names, cfg.root_link, geoms=body_geoms)
        for link in stock:
            fit = fit_link(parts[link], body_settings)
            spheres[link] = (fit.centers, fit.radii)
            cov = fit.report["coverage"]
            refit[link] = {"reason": "the body set covers the removed stock hand", "settings": "the body set's (meta.settings.body)",
                            "parts": fit.report["parts"], "spheres": fit.report["spheres"],
                            "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                            "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()}}
            print(f"body  {link:28s} refit without the stock hand: {fit.report['spheres']} spheres, within 2 mm "
                  f"{100 * cov['frac_within_2mm']:.1f}%")
    hand_link_of: dict[str, str] = {}  # frax link -> side
    if prev is not None:
        spheres = {lk: (np.array([s["center"] for s in ss], dtype=float), np.array([s["radius"] for s in ss], dtype=float))
                   for lk, ss in prev["collision_spheres"].items()}
        report = prev["meta"]["hand_links"]
        hand_link_of = {lk: r["side"] for lk, r in report.items()}
    for side in SIDES if prev is None else ():
        geoms = [g for g in hand_geoms if m.body(int(m.geom_bodyid[g])).name in hand_bodies[side]]
        parts = collision_parts(m, cfg.link_names, cfg.root_link, geoms=geoms)
        for link, ps in parts.items():
            palm = link == hoi.mount_parent(side)
            if palm:
                ps = _merge_palm_slabs(hoi, side, ps, args.palm_slab_group_m)
            fit = fit_link(ps, palm_settings if palm else HAND)
            key = link
            if key in spheres:  # the palm on the wrist yaw link: body spheres + palm spheres
                c, r = spheres[key]
                spheres[key] = (np.concatenate([c, fit.centers]), np.concatenate([r, fit.radii]))
            else:
                spheres[key] = (fit.centers, fit.radii)
            hand_link_of[link] = side
            cov = fit.report["coverage"]
            report[link] = {"group": "palm" if palm else "hand", "side": side, "parts": fit.report["parts"],
                            "spheres": fit.report["spheres"],
                            "inflation_bound_mm": round(fit.report["inflation_bound_mm"], 3),
                            "coverage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cov.items()}}
            print(f"{side:5s} {link:28s} {len(ps):3d} parts {fit.report['spheres']:3d} spheres "
                  f"infl {fit.report['inflation_bound_mm']:.1f} mm  within 2 mm {100 * cov['frac_within_2mm']:.1f}%  "
                  f"max gap {cov['under_max_mm']:.2f} mm")
    # self-collision pairs: body set + hand-body + hand-hand
    robot.set_qpos(np.array([0.0, 0.0, 2.0]), np.array([1.0, 0, 0, 0]), np.zeros(len(robot.joint_names)))
    d = robot.data
    world = {}
    for link, (c, r) in spheres.items():
        b = m.body(link).id
        world[link] = (d.xpos[b] + c @ d.xmat[b].reshape(3, 3).T, r)
    links = [lk for lk in cfg.link_names if lk in spheres]
    hand_only = {lk for lk, s in hand_link_of.items() if lk not in body_links}
    kept, dropped = [], []
    have = {tuple(sorted(p)) for p in body_pairs}
    # each side's forearm (the mount parent, which carries the palm spheres, up to the elbow link): its pairs with
    # its own hand's links are left out, the palm's (within one hand) and the forearm's (the wrist keeps the hand
    # clear of its forearm; the two-stage body solve leaves them out too)
    own_arm = {lk: side for side in SIDES for lk in hoi.forearm_links(side)}
    for i, a in enumerate(links):
        for b in links[i + 1:]:
            if a not in hand_only and b not in hand_only:
                continue  # body-body pairs: the body set's (palm spheres ride on its wrist pairs)
            if a in hand_only and b in hand_only and hand_link_of[a] == hand_link_of[b]:
                continue  # one hand: the dexterous terms
            hand, other = (a, b) if a in hand_only else (b, a)
            if own_arm.get(other) == hand_link_of[hand]:
                continue  # a hand link and its own forearm or palm
            if robot.tree_distance_between(m.body(a).id, m.body(b).id) <= args.tree_distance:
                continue
            if tuple(sorted((a, b))) in have:
                continue
            gap = spheres_overlap(*world[a], *world[b])
            (dropped if gap < 0 else kept).append([a, b])
    pairs = body_pairs + kept
    n_sph = sum(len(r) for _, r in spheres.values())
    n_hand = sum(len(spheres[lk][1]) for lk in hand_only) + sum(
        report[lk]["spheres"] for lk in report if lk in body_links)
    n_sph_pairs = sum(len(spheres[a][1]) * len(spheres[b][1]) for a, b in pairs)
    print(f"spheres: {n_sph} ({n_hand} on the hands); link pairs: {len(body_pairs)} body + {len(kept)} hand "
          f"({n_sph_pairs} sphere pairs); dropped (overlap at the zero pose): {dropped}")
    self_collision = {"tree_distance": args.tree_distance, "body_pairs": len(body_pairs), "hand_pairs": len(kept),
                      "sphere_pairs": n_sph_pairs, "dropped_overlap_at_zero_pose": dropped,
                      "note": "pairs within one hand (its palm on the wrist link included) are left out (the "
                              "dexterous terms), and so are those of a hand and its own forearm"}
    meta = {
        "robot": hoi.name,
        "generator": "scripts/setup/build_hoi_robot.py",
        "body_spheres": body_cfg.sphere_source(),
        "hand": hoi.hand,
        "geometry": "body: the body set as fitted; hands: MuJoCo-compiled evaluation geometry of the hand links (collision "
                    "meshes as convex hulls, the visual mesh of links without collision geometry) in frax link frames "
                    "at qpos0, the palm's on the wrist yaw link",
        "settings": {"hand": HAND.to_dict(), "palm": palm_settings.to_dict(), "palm_slab_group_m": args.palm_slab_group_m},
        "num_spheres": n_sph,
        "num_hand_spheres": n_hand,
        "self_collision": self_collision,
        "hand_links": report,
    }
    if refit:
        meta["body_refit"] = refit
    data = {"meta": meta,
            "collision_spheres": {lk: [{"center": [round(float(x), 6) for x in c], "radius": round(float(r), 6)}
                                       for c, r in zip(*spheres[lk], strict=True)] for lk in links}}
    if body_yaml.get("floor_points"):
        data["floor_points"] = body_yaml["floor_points"]
    if prev is not None:  # the sphere set and its meta as they were, the new pair counts
        data = prev
        data["meta"]["self_collision"] = self_collision
    out.write_text("# Generated by scripts/setup/build_hoi_robot.py; do not edit by hand.\n"
                   + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120), encoding="utf-8")
    print(f"wrote {paths.show_path(out)}")
    if args.write_config:
        raw["collision_spheres"] = {"fitted": {
            "source": f"config:robots/collision/{hoi.name}.yml",
            "note": f"the body's fitted set plus spheres fitted to the hands (scripts/setup/build_hoi_robot.py; {n_sph} "
                    f"spheres, {n_hand} on the hands)",
            "self_collision": {
                "note": f"the body set's {len(body_pairs)} link pairs plus {len(kept)} hand-body and hand-hand pairs "
                        f"(more than {args.tree_distance} joints apart, not overlapping at the zero pose); pairs within "
                        "one hand (its palm on the wrist link included) are left to the dexterous terms, those of a "
                        "hand and its own forearm to the wrist",
                "pairs": pairs}}}
        raw["default_spheres"] = "fitted"
    cfg_path.write_text(format_config_json(raw), encoding="utf-8")
    print(f"updated {paths.show_path(cfg_path)}" if args.write_config else "config left without a sphere set")
    return 0


if __name__ == "__main__":
    sys.exit(main())
