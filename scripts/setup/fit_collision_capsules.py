"""Fit one or two collision capsules per robot link to its evaluation geometry, for capsule self-collision.

The geometry is the one the sphere sets cover (``scripts/setup/fit_collision_spheres.py``): the robot's MuJoCo
evaluation geometry (``evaluation.geometry``), every geom in its link frame (meshes as convex hulls, spheres
sampled on their surface). Per link:

* one capsule (segment ``p0 -> p1``, radius ``r``) of least volume that contains every hull vertex (``r`` is the
  largest distance of the vertices to the segment; the segment is searched from the principal axis by
  Nelder-Mead over its two end points);
* two capsules: a dense sample of the hull surfaces (and the vertices) split in two by 2-means along the
  principal axis, each capsule fitted alike to the hull of its side's points, then every sample point is
  covered (a point outside both grows the radius of the capsule it is closest to);
* the link keeps two capsules when they have at most ``--two-ratio`` of the one capsule's volume, or always when its
  name contains one of ``--two-links`` (default ``wrist_yaw,ankle``: the hand links and both ankle links of each leg,
  i.e. the foot and the small link above it; G1: ``*_ankle_roll_link`` is the foot, ``*_ankle_pitch_link`` the small
  one; H2: the other way round), two contact rows each instead of one;
  ``--split-axes`` (default: all three) tries the split along each principal axis and keeps the least-volume pair;
* ``--shrink-mm`` (default 5) / ``--shrink-links`` (default: every link) then reduce each radius by that much, but by
  at most 30 % of it (``max(r - shrink, 0.7 r)``), so the geometry may poke out by up to that much (less on small
  links: G1's ankle_pitch and waist_roll links 3.5-3.6 mm, H2's ankle_roll and waist_roll links 1.2-1.3 mm),
  like the sphere sets (up to about a centimetre). Capsules that contain the geometry (``--shrink-mm 0``) are larger
  than the geometry's hull and stop fast, close limb swings (a hand before the human's own contact) too early.

A capsule holds a convex hull when it holds the hull's vertices (checked on the sample; ``max_outside_mm`` reports
the shrink). Capsules can overlap near the joints where the geometry cannot (e.g. G1's hip_pitch and knee capsules,
H2's left hip_yaw and pelvis capsules): ``exclude_pairs`` lists the self-collision link pairs, at most
``--pair-tree-distance`` joints apart, whose capsules overlap in some of ``--pair-samples`` random poses of the joints
between them while their evaluation geoms never do; the capsule CBF leaves them out.

Writes ``configs/robots/collision/<robot>_capsules.yml`` (``capsules: {link: [{p0, p1, radius}]}`` and ``meta``:
source model relative to the assets root, its sha256, settings, per link the capsule count, capsule volume over
hull volume and the coverage check). Needs the optional ``eval`` extra (MuJoCo).

Usage::

    uv run --extra eval python scripts/setup/fit_collision_capsules.py --robot unitree_g1
    uv run --extra eval python scripts/setup/fit_collision_capsules.py --robot unitree_h2

``--out`` (relative to the repository root) writes a variant set elsewhere; without it the default capsule file is
overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from extreme_motion_retargeting import paths
from extreme_motion_retargeting.eval.robot_model import MjRobotModel, collision_parts, evaluation_model_path
from extreme_motion_retargeting.geometry.sphere_fit import CapsulePart, HullPart, SpherePart, fibonacci_directions
from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

TWO_RATIO = 0.8  # keep two capsules when their volume is at most this share of one capsule's
PAIR_SAMPLES = 2000  # random poses per link pair for the false-contact check
PAIR_TREE_DISTANCE = 4  # the check covers link pairs at most this many joints apart (few joints: well sampled)
TWO_LINKS = "wrist_yaw,ankle"  # hand links and both ankle links (foot and the small link above it) get two capsules
SPLIT_AXES = "0,1,2"  # the two-capsule split is tried along every principal axis
SHRINK_MM = 5.0  # every radius 5 mm smaller (at most 30 % of it): the geometry may poke out by up to 5 mm


def part_vertices(part) -> np.ndarray:
    if isinstance(part, HullPart):
        return part.vertices
    dirs = fibonacci_directions(400)
    if isinstance(part, SpherePart):
        return np.asarray(part.center) + part.radius * dirs
    if isinstance(part, CapsulePart):
        return np.concatenate([np.asarray(p) + part.radius * dirs for p in (part.p0, part.p1)])
    raise TypeError(f"unsupported part {type(part).__name__}")


def surface_sample(parts, n_per_area: float = 2e5, rng=None) -> np.ndarray:
    """Points on the surfaces of the parts' convex hulls (about ``n_per_area`` per m^2, at least 200 per part)."""
    rng = rng or np.random.default_rng(0)
    out = []
    for p in parts:
        v = part_vertices(p)
        hull = ConvexHull(v)
        tri = v[hull.simplices]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = max(200, int(area.sum() * n_per_area))
        k = rng.choice(len(tri), n, p=area / area.sum())
        u, w = rng.random(n), rng.random(n)
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        out.append(tri[k, 0] + u[:, None] * (tri[k, 1] - tri[k, 0]) + w[:, None] * (tri[k, 2] - tri[k, 0]))
        out.append(v)
    return np.concatenate(out)


def seg_dist(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip((x - a) @ ab / max(ab @ ab, 1e-18), 0.0, 1.0)
    return np.linalg.norm(x - (a + t[:, None] * ab), axis=1)


def volume(a: np.ndarray, b: np.ndarray, r: float) -> float:
    return float(np.pi * r * r * np.linalg.norm(b - a) + 4.0 / 3.0 * np.pi * r ** 3)


def fit_capsule(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-volume capsule containing the points ``x [N, 3]``."""
    c = x.mean(axis=0)
    u = np.linalg.svd(x - c, full_matrices=False)[2][0]
    t = (x - c) @ u
    best = None

    def cost(z):
        a, b = z[:3], z[3:]
        return volume(a, b, seg_dist(x, a, b).max())

    for f in (0.2, 0.5, 0.8):
        z0 = np.r_[c + f * t.min() * u, c + f * t.max() * u]
        res = minimize(cost, z0, method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-12})
        if best is None or res.fun < best.fun:
            best = res
    a, b = best.x[:3], best.x[3:]
    return a, b, float(seg_dist(x, a, b).max())


def split_two(verts: np.ndarray, sample: np.ndarray, axis: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Two capsules: the surface sample split by 2-means along principal axis ``axis`` of the vertices, each side's
    hull fitted, then every sample point covered (a point outside both grows the radius of the closer capsule)."""
    c = verts.mean(axis=0)
    u = np.linalg.svd(verts - c, full_matrices=False)[2][axis]
    t = (verts - c) @ u
    cut = np.median(t)
    for _ in range(20):  # 2-means along the axis
        lo, hi = t[t <= cut].mean(), t[t > cut].mean()
        new = 0.5 * (lo + hi)
        if abs(new - cut) < 1e-9:
            break
        cut = new
    # each capsule holds the hull of the surface sample on its side of the cut (dense: the hull faces that
    # cross the cut are covered up to the sample spacing, then exactly by the growth below)
    ts = (sample - c) @ u
    two = []
    for side in (sample[ts <= cut], sample[ts > cut]):
        two.append(fit_capsule(side[ConvexHull(side).vertices]))
    d = np.stack([seg_dist(sample, a, b) - r for a, b, r in two], axis=1)
    near = np.argmin(d, axis=1)
    out = d[np.arange(len(d)), near]
    for k in range(2):
        m = (near == k) & (out > 0)
        if m.any():
            a, b, r = two[k]
            two[k] = (a, b, r + float(out[m].max()))
    return two


def fit_link(parts, force_two: bool = False, split_axes: tuple[int, ...] = (0,),
             shrink: float = 0.0) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], dict]:
    """One or two capsules for a link. Two are tried split along each of ``split_axes`` (principal axes of the
    vertices, 0: the longest) and the least-volume pair is kept when it is at most ``TWO_RATIO`` of one capsule's
    volume, or always with ``force_two``. ``shrink`` (m) then reduces every radius by that much (at most 30 % of it):
    the geometry may poke out by up to ``shrink``, like the sphere sets' under-coverage."""
    verts = np.concatenate([part_vertices(p) for p in parts])
    verts = verts[ConvexHull(verts).vertices] if len(parts) == 1 else verts
    sample = surface_sample(parts)
    one = [fit_capsule(verts)]
    v1 = volume(*one[0])
    two = min((split_two(verts, sample, ax) for ax in split_axes), key=lambda c: sum(volume(*cap) for cap in c))
    v2 = sum(volume(*cap) for cap in two)
    caps = two if force_two or v2 <= TWO_RATIO * v1 else one
    if shrink > 0.0:
        caps = [(a, b, max(r - shrink, 0.7 * r)) for a, b, r in caps]
    hull_vol = sum(ConvexHull(part_vertices(p)).volume for p in parts)
    outside = np.min(np.stack([seg_dist(sample, a, b) - r for a, b, r in caps], axis=1), axis=1)
    report = {"capsules": len(caps), "volume_one_l": round(1e3 * v1, 4), "volume_two_l": round(1e3 * v2, 4),
              "volume_over_hulls": round(sum(volume(*cap) for cap in caps) / hull_vol, 3),
              "sample_points": int(len(sample)), "max_outside_mm": round(1e3 * float(max(outside.max(), 0.0)), 4)}
    if force_two:
        report["forced_two"] = True
    if shrink > 0.0:
        report["shrink_mm"] = round(1e3 * shrink, 3)
    return caps, report


def segment_distance(a0, a1, b0, b1, eps: float = 1e-12) -> np.ndarray:
    """Distance of segments ``a0 -> a1`` and ``b0 -> b1`` (``[..., 3]``; closed form, clamped)."""
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > eps, np.clip((b * f - c * e) / np.where(den > eps, den, 1.0), 0, 1), 0.0)
    s = np.where(e > eps, s, np.clip(-c / np.where(a > eps, a, 1.0), 0, 1))
    s = np.where(a > eps, s, 0.0)
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)
    tc = np.clip(t, 0, 1)
    s = np.where((t != tc) & (a > eps), np.clip((tc * b - c) / np.where(a > eps, a, 1.0), 0, 1), s)
    return np.linalg.norm(a0 + s[..., None] * d1 - b0 - tc[..., None] * d2, axis=-1)


def false_contact_pairs(robot: MjRobotModel, caps: dict, pairs, samples: int, max_tree_distance: int,
                        seed: int = 0) -> tuple[list[list[str]], dict]:
    """Link pairs whose capsules overlap in some poses but whose geometry never does: the relative pose of two links
    depends only on the joints between them, so ``samples`` random poses of those joints (uniform in their limits)
    cover it when they are few (``max_tree_distance``). A pair whose evaluation geoms never overlap there cannot
    collide, and a capsule row on it would only block motion (the capsules reach beyond the geometry)."""
    import mujoco

    m, d = robot.model, robot.data
    rng = np.random.default_rng(seed)
    ev = set(robot.eval_geoms)
    excluded, report = [], {}
    for a, b in pairs:
        ia, ib = m.body(a).id, m.body(b).id
        td = robot.tree_distance_between(ia, ib)
        if td > max_tree_distance or a not in caps or b not in caps:
            continue
        pa, pb = robot._ancestors(ia), robot._ancestors(ib)
        common = next(x for x in pa if x in pb)
        path = pa[:pa.index(common)] + pb[:pb.index(common)]
        joints = [j for bb in path for j in range(m.body_jntadr[bb], m.body_jntadr[bb] + m.body_jntnum[bb])
                  if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
        ga = [g for g in ev if m.geom_bodyid[g] == ia]
        gb = [g for g in ev if m.geom_bodyid[g] == ib]
        cap_overlap = mesh_overlap = false = 0
        fromto = np.zeros(6)
        for _ in range(samples):
            d.qpos[:] = m.qpos0
            d.qpos[robot.free_adr + 2] = 2.0
            for j in joints:
                lo, hi = m.jnt_range[j]
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
            mujoco.mj_kinematics(m, d)
            md = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto) for g1 in ga for g2 in gb)
            ra, rb = d.xmat[ia].reshape(3, 3), d.xmat[ib].reshape(3, 3)
            cd = min(float(segment_distance(d.xpos[ia] + ra @ ca[0], d.xpos[ia] + ra @ ca[1],
                                            d.xpos[ib] + rb @ cb[0], d.xpos[ib] + rb @ cb[1])) - ca[2] - cb[2]
                     for ca in caps[a] for cb in caps[b])
            cap_overlap += cd < 0
            mesh_overlap += md < 0
            false += cd < 0 and md >= 0
        report[f"{a} / {b}"] = {"tree_distance": td, "capsule_overlap": round(cap_overlap / samples, 4),
                                "geometry_overlap": round(mesh_overlap / samples, 4)}
        if mesh_overlap == 0 and false > 0:
            excluded.append([a, b])
    return excluded, report


def main(argv: list[str] | None = None) -> int:
    global TWO_RATIO
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", required=True, help="registered humanoid (unitree_g1, unitree_h2) or config path")
    ap.add_argument("--two-ratio", type=float, default=TWO_RATIO,
                    help="keep two capsules when their volume is at most this share of one (default 0.8)")
    ap.add_argument("--pair-samples", type=int, default=PAIR_SAMPLES,
                    help="random poses per link pair for the false-contact check (default 2000)")
    ap.add_argument("--pair-tree-distance", type=int, default=PAIR_TREE_DISTANCE,
                    help="check link pairs at most this many joints apart (default 4)")
    ap.add_argument("--two-links", default=TWO_LINKS,
                    help="comma-separated substrings: links whose name contains one always get two capsules (default "
                         f"{TWO_LINKS!r}: the hand links and both ankle links; '' for none)")
    ap.add_argument("--split-axes", default=SPLIT_AXES,
                    help=f"principal axes tried for the two-capsule split, comma-separated (default {SPLIT_AXES}; 0: "
                         "the longest)")
    ap.add_argument("--shrink-mm", type=float, default=SHRINK_MM,
                    help="reduce the radii of the --shrink-links capsules by this much (at most 30 %%; default "
                         f"{SHRINK_MM:g}; 0: the capsules contain the geometry)")
    ap.add_argument("--shrink-links", default="",
                    help="comma-separated substrings of the links to shrink (default: every link)")
    ap.add_argument("--out", type=Path, default=None,
                    help="YAML path (default: <config root>/robots/collision/<robot>_capsules.yml)")
    args = ap.parse_args(argv)
    TWO_RATIO = args.two_ratio

    cfg = HumanoidConfig.load(args.robot)
    out = paths.resolve_repo_path(args.out or paths.CONFIG_DIR / "robots" / "collision" / f"{cfg.name}_capsules.yml")
    robot = MjRobotModel(cfg)
    parts = collision_parts(robot.model, cfg.link_names, cfg.root_link, geoms=robot.eval_geoms)
    caps: dict[str, list] = {}
    report: dict[str, dict] = {}
    for link in cfg.link_names:
        if link not in parts:
            continue
        force = any(k and k in link for k in args.two_links.split(","))
        sub = [k for k in args.shrink_links.split(",") if k]
        shrink = 1e-3 * args.shrink_mm if not sub or any(k in link for k in sub) else 0.0
        caps[link], report[link] = fit_link(parts[link], force_two=force,
                                            split_axes=tuple(int(a) for a in args.split_axes.split(",")), shrink=shrink)
        r = report[link]
        print(f"{link:28s} {r['capsules']} capsule(s), volume {r['volume_over_hulls']:.2f} x hulls, "
              f"one {r['volume_one_l']:.3f} l / two {r['volume_two_l']:.3f} l, outside <= {r['max_outside_mm']} mm",
              flush=True)
    pairs = cfg.pairs_for(cfg.default_spheres)
    excluded, pair_report = false_contact_pairs(
        robot, {k: [(np.asarray(a), np.asarray(b), r) for a, b, r in c] for k, c in caps.items()}, pairs,
        args.pair_samples, args.pair_tree_distance)
    print(f"excluded link pairs (capsules overlap, geometry never does): {excluded}")
    model_path = evaluation_model_path(cfg)
    data = {
        "meta": {
            "robot": cfg.name,
            "generator": "scripts/setup/fit_collision_capsules.py",
            "source_model": f"assets:{model_path.relative_to(paths.ASSETS_DIR).as_posix()}",
            "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "geometry": f"MuJoCo-compiled evaluation geometry ({robot.geometry}; mesh convex hulls) in link frames at "
                        "qpos0",
            "two_ratio": TWO_RATIO,
            "two_links": [k for k in args.two_links.split(",") if k],
            "split_axes": [int(a) for a in args.split_axes.split(",")],
            "shrink_mm": args.shrink_mm,
            "shrink_links": [k for k in args.shrink_links.split(",") if k],
            "num_capsules": int(sum(len(c) for c in caps.values())),
            "links": report,
            "pair_check": {
                "note": "self-collision link pairs of the default sphere set at most tree_distance joints apart: share "
                        "of random poses of the joints between the two links (uniform in their limits) in which the "
                        "capsules / the evaluation geoms overlap; exclude_pairs: geometry never overlaps, capsules "
                        "do (rows on them would only block motion)",
                "samples": args.pair_samples, "tree_distance": args.pair_tree_distance, "pairs": pair_report},
        },
        "exclude_pairs": excluded,
        "capsules": {link: [{"p0": [round(float(x), 6) for x in a], "p1": [round(float(x), 6) for x in b],
                             "radius": round(float(r) + 5e-7, 6)}  # rounded up: the vertices stay inside
                            for a, b, r in c] for link, c in caps.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Generated by scripts/setup/fit_collision_capsules.py; do not edit by hand.\n"
                   + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120), encoding="utf-8")
    print(f"wrote {paths.show_path(out)} ({data['meta']['num_capsules']} capsules on {len(caps)} links)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
