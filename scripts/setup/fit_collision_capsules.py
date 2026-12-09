"""Fit one or two collision capsules per robot link to its evaluation geometry, for capsule self-collision."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, cKDTree

from extreme_motion_retargeting.geometry.sphere_fit import CapsulePart, HullPart, SpherePart, fibonacci_directions

TWO_RATIO, PAIR_SAMPLES, PAIR_TREE_DISTANCE, TWO_LINKS, SPLIT_AXES, SHRINK_MM = (
    0.8,
    2000,
    4,
    "wrist_yaw,ankle",
    "0,1,2",
    5.0,
)
MIRROR_SWAPS, MIRROR_SUFFIXES = (
    (("left", "right"), ("Left", "Right"), ("LEFT", "RIGHT"), ("_l_", "_r_"), ("_L_", "_R_")),
    (("_l", "_r"), ("_L", "_R")),
)


def part_vertices(part) -> np.ndarray:
    """Points whose convex hull is (or, for round parts, closely contains) a part."""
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
    rng, out = rng or np.random.default_rng(0), []
    for p in parts:
        v = part_vertices(p)
        tri = v[ConvexHull(v).simplices]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = max(200, int(area.sum() * n_per_area))
        k, u, w = rng.choice(len(tri), n, p=area / area.sum()), rng.random(n), rng.random(n)
        flip = u + w > 1
        u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
        out.extend((tri[k, 0] + u[:, None] * (tri[k, 1] - tri[k, 0]) + w[:, None] * (tri[k, 2] - tri[k, 0]), v))
    return np.concatenate(out)


def seg_dist(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    return np.linalg.norm(x - (a + np.clip((x - a) @ ab / max(ab @ ab, 1e-18), 0.0, 1.0)[:, None] * ab), axis=1)


def volume(a: np.ndarray, b: np.ndarray, r: float) -> float:
    return float(np.pi * r * r * np.linalg.norm(b - a) + 4.0 / 3.0 * np.pi * r**3)


def fit_capsule(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least-volume capsule containing the points ``x [N, 3]``."""
    c = x.mean(axis=0)
    u = np.linalg.svd(x - c, full_matrices=False)[2][0]
    t = (x - c) @ u
    cost = lambda z: volume(z[:3], z[3:], seg_dist(x, z[:3], z[3:]).max())  # noqa: E731
    best = min(
        (
            minimize(
                cost,
                np.r_[c + f * t.min() * u, c + f * t.max() * u],
                method="Nelder-Mead",
                options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-12},
            )
            for f in (0.2, 0.5, 0.8)
        ),
        key=lambda res: res.fun,
    )
    a, b = best.x[:3], best.x[3:]
    return a, b, float(seg_dist(x, a, b).max())


def split_two(verts: np.ndarray, sample: np.ndarray, axis: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Two capsules: the surface sample split by 2-means along principal axis ``axis`` of the vertices, each side's hull
    fitted, then every sample point covered (a point outside both grows the radius of the closer capsule).
    """
    c = verts.mean(axis=0)
    u = np.linalg.svd(verts - c, full_matrices=False)[2][axis]
    t = (verts - c) @ u
    cut = np.median(t)
    for _ in range(20):
        new = 0.5 * (t[t <= cut].mean() + t[t > cut].mean())
        if abs(new - cut) < 1e-9:
            break
        cut = new
    ts = (sample - c) @ u
    return cover(
        [fit_capsule(side[ConvexHull(side).vertices]) for side in (sample[ts <= cut], sample[ts > cut])], sample
    )


def transform_part(part, rot: np.ndarray, pos: np.ndarray):
    """``part`` under the affine map ``x -> rot @ x + pos`` (``rot`` may be a reflection)."""
    if isinstance(part, HullPart):
        return HullPart(part.vertices @ rot.T + pos)
    if isinstance(part, SpherePart):
        return SpherePart(tuple(rot @ np.asarray(part.center) + pos), part.radius)
    if isinstance(part, CapsulePart):
        return CapsulePart(tuple(rot @ np.asarray(part.p0) + pos), tuple(rot @ np.asarray(part.p1) + pos), part.radius)
    raise TypeError(f"unsupported part {type(part).__name__}")


def mirror_capsules(caps, rot: np.ndarray, pos: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Capsules under the affine map ``x -> rot @ x + pos``."""
    return [(rot @ a + pos, rot @ b + pos, r) for a, b, r in caps]


def cover(caps, sample: np.ndarray, tied: bool = False) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Capsules grown so that every sample point is inside one: a point outside all of them grows the radius of the
    capsule it is closest to (``tied``: both capsules by the larger growth, a mirror-image pair).
    """
    d = np.stack([seg_dist(sample, a, b) - r for a, b, r in caps], axis=1)
    near = np.argmin(d, axis=1)
    out = d[np.arange(len(d)), near]
    grow = [
        float(out[(near == k) & (out > 0)].max()) if ((near == k) & (out > 0)).any() else 0.0 for k in range(len(caps))
    ]
    return [(a, b, r + g) for (a, b, r), g in zip(caps, [max(grow)] * len(caps) if tied else grow, strict=True)]


def _ends(c, d) -> tuple[np.ndarray, np.ndarray]:
    return (
        (d[0], d[1])
        if np.linalg.norm(c[0] - d[0]) + np.linalg.norm(c[1] - d[1])
        <= np.linalg.norm(c[0] - d[1]) + np.linalg.norm(c[1] - d[0])
        else (d[1], d[0])
    )


def _cost(c, d) -> float:
    return float(sum(np.linalg.norm(x - y) for x, y in zip(c[:2], _ends(c, d), strict=True)))


def _mean(c, d):
    return (*(0.5 * (x + y) for x, y in zip(c[:2], _ends(c, d), strict=True)), max(c[2], d[2]))


def average_matched(caps, other) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Two fits of the same geometry (as many capsules each) averaged capsule by capsule, matched by their ends."""
    if len(caps) == 1:
        return [_mean(caps[0], other[0])]
    return (
        [_mean(caps[0], other[0]), _mean(caps[1], other[1])]
        if _cost(caps[0], other[0]) + _cost(caps[1], other[1]) <= _cost(caps[0], other[1]) + _cost(caps[1], other[0])
        else [_mean(caps[0], other[1]), _mean(caps[1], other[0])]
    )


def symmetrize(
    caps, rot: np.ndarray, pos: np.ndarray, sample: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Capsules of a link that is its own mirror image (``x -> rot @ x + pos``, an involution) made mirror-symmetric:
    each capsule averaged with the mirror image that matches it (itself, or the other capsule of a side-by-side pair,
    which is then replaced by the mirror image of the average), then grown to cover the (symmetric) sample.
    """
    m = mirror_capsules(caps, rot, pos)
    if len(caps) == 1:
        return cover([_mean(caps[0], m[0])], sample)
    if _cost(caps[0], m[0]) + _cost(caps[1], m[1]) <= _cost(caps[0], m[1]) + _cost(caps[1], m[0]):
        return cover([_mean(caps[0], m[0]), _mean(caps[1], m[1])], sample)
    c0 = _mean(caps[0], m[1])
    return cover([c0, *mirror_capsules([c0], rot, pos)], sample, tied=True)


def coverage_report(parts, caps, sample: np.ndarray | None = None) -> dict:
    """Capsule volume over the parts' hull volume, and how far the parts' surface sample pokes out of the capsules."""
    sample = surface_sample(parts) if sample is None else sample
    outside = np.min(np.stack([seg_dist(sample, a, b) - r for a, b, r in caps], axis=1), axis=1)
    return {
        "volume_over_hulls": round(
            sum(volume(*cap) for cap in caps) / sum(ConvexHull(part_vertices(p)).volume for p in parts), 3
        ),
        "sample_points": int(len(sample)),
        "max_outside_mm": round(1e3 * float(max(outside.max(), 0.0)), 4),
    }


def fit_raw(parts, force_two: bool = False, split_axes: tuple[int, ...] = (0,)):
    """The capsules :func:`fit_link` fits to ``parts`` before any shrink, with the one- and two-capsule volumes."""
    verts = np.concatenate([part_vertices(p) for p in parts])
    verts = verts[ConvexHull(verts).vertices] if len(parts) == 1 else verts
    sample, one = surface_sample(parts), [fit_capsule(verts)]
    v1, two = (
        volume(*one[0]),
        min((split_two(verts, sample, ax) for ax in split_axes), key=lambda c: sum(volume(*cap) for cap in c)),
    )
    v2 = sum(volume(*cap) for cap in two)
    return (two if force_two or v2 <= TWO_RATIO * v1 else one), v1, v2


def fit_link(
    parts,
    force_two: bool = False,
    split_axes: tuple[int, ...] = (0,),
    shrink: float = 0.0,
    fit_parts=None,
    symmetry=None,
    match=None,
):
    """One or two capsules for a link. Two are tried split along each of ``split_axes`` (principal axes of the vertices,
    0: the longest) and the least-volume pair is kept when it is at most ``TWO_RATIO`` of one capsule's volume, or
    always with ``force_two``. ``shrink`` (m) then reduces every radius by that much (at most 30 % of it): the
    geometry may poke out by up to ``shrink``, like the sphere sets' under-coverage.
    """
    fit_parts = parts if fit_parts is None else fit_parts
    caps, v1, v2 = fit_raw(parts, force_two, split_axes)
    sample = surface_sample(parts)
    if match is not None:
        both, opts = (
            surface_sample(fit_parts),
            [caps, match] + ([average_matched(caps, match)] if len(caps) == len(match) else []),
        )
        caps = min((cover(c, both) for c in opts), key=lambda c: sum(volume(*cap) for cap in c))
    if symmetry is not None:
        caps = symmetrize(caps, *symmetry, surface_sample(fit_parts))
    if shrink > 0.0:
        caps = [(a, b, max(r - shrink, 0.7 * r)) for a, b, r in caps]
    rep = {
        "capsules": len(caps),
        "volume_one_l": round(1e3 * v1, 4),
        "volume_two_l": round(1e3 * v2, 4),
        **coverage_report(parts, caps, sample),
        **({"forced_two": True} if force_two else {}),
        **({"shrink_mm": round(1e3 * shrink, 3)} if shrink > 0.0 else {}),
    }
    return caps, rep


def segment_distance(a0, a1, b0, b1, eps: float = 1e-12) -> np.ndarray:
    """Distance of segments ``a0 -> a1`` and ``b0 -> b1`` (``[..., 3]``; closed form, clamped)."""
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a, e, f, c, b = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1), (d1 * r).sum(-1), (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(
        a > eps,
        np.where(
            e > eps,
            np.where(den > eps, np.clip((b * f - c * e) / np.where(den > eps, den, 1.0), 0, 1), 0.0),
            np.clip(-c / np.where(a > eps, a, 1.0), 0, 1),
        ),
        0.0,
    )
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)
    tc = np.clip(t, 0, 1)
    s = np.where((t != tc) & (a > eps), np.clip((tc * b - c) / np.where(a > eps, a, 1.0), 0, 1), s)
    return np.linalg.norm(a0 + s[..., None] * d1 - b0 - tc[..., None] * d2, axis=-1)


def false_contact_pairs(robot, caps: dict, pairs, samples: int, max_tree_distance: int, seed: int = 0, geoms=None):
    """Link pairs whose capsules overlap in some poses but whose geometry never does: the relative pose of two links
    depends only on the joints between them, so ``samples`` random poses of those joints (uniform in their limits) cover
    it when they are few (``max_tree_distance``). A pair whose evaluation geoms never overlap there cannot collide, and
    a capsule row on it would only block motion (the capsules reach beyond the geometry).
    """
    import mujoco

    m, d, rng, ev, excluded, report = (
        robot.model,
        robot.data,
        np.random.default_rng(seed),
        set(robot.eval_geoms if geoms is None else geoms),
        [],
        {},
    )
    for a, b in pairs:
        ia, ib = m.body(a).id, m.body(b).id
        td = robot.tree_distance_between(ia, ib)
        if td > max_tree_distance or a not in caps or b not in caps:
            continue
        pa, pb = robot._ancestors(ia), robot._ancestors(ib)
        common = next(x for x in pa if x in pb)
        joints = [
            j
            for bb in pa[: pa.index(common)] + pb[: pb.index(common)]
            for j in range(m.body_jntadr[bb], m.body_jntadr[bb] + m.body_jntnum[bb])
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        ]
        ga, gb, cap_ov, mesh_ov, false, fromto = (
            [g for g in ev if m.geom_bodyid[g] == ia],
            [g for g in ev if m.geom_bodyid[g] == ib],
            0,
            0,
            0,
            np.zeros(6),
        )
        for _ in range(samples):
            d.qpos[:] = m.qpos0
            d.qpos[robot.free_adr + 2] = 2.0
            for j in joints:
                d.qpos[m.jnt_qposadr[j]] = rng.uniform(*m.jnt_range[j])
            mujoco.mj_kinematics(m, d)
            md = min(mujoco.mj_geomDistance(m, d, g1, g2, 0.05, fromto) for g1 in ga for g2 in gb)
            ra, rb = d.xmat[ia].reshape(3, 3), d.xmat[ib].reshape(3, 3)
            cd = min(
                float(
                    segment_distance(
                        d.xpos[ia] + ra @ ca[0],
                        d.xpos[ia] + ra @ ca[1],
                        d.xpos[ib] + rb @ cb[0],
                        d.xpos[ib] + rb @ cb[1],
                    )
                )
                - ca[2]
                - cb[2]
                for ca in caps[a]
                for cb in caps[b]
            )
            cap_ov += cd < 0
            mesh_ov += md < 0
            false += cd < 0 and md >= 0
        report[f"{a} / {b}"] = {
            "tree_distance": td,
            "capsule_overlap": round(cap_ov / samples, 4),
            "geometry_overlap": round(mesh_ov / samples, 4),
        }
        if mesh_ov == 0 and false > 0:
            excluded.append([a, b])
    return excluded, report


def mirror_link(name: str, names) -> str:
    """The link that mirrors ``name`` across the sagittal plane, by name (``left`` / ``right``, ``_l_`` / ``_r_``,
    ``_L`` / ``_R`` suffix); ``name`` itself when no such link is in ``names`` (a centreline link).
    """
    cands = [name.replace(x, y) for a, b in MIRROR_SWAPS for x, y in ((a, b), (b, a)) if x in name] + [
        name[: -len(x)] + y for a, b in MIRROR_SUFFIXES for x, y in ((a, b), (b, a)) if name.endswith(x)
    ]
    return next((c for c in cands if c != name and c in names), name)


def mirror_map(robot, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
    """``(rot, pos)``: a point ``x`` of link ``a``'s frame mirrored across the root's x-z plane (the sagittal plane) at
    the zero pose is ``rot @ x + pos`` in link ``b``'s frame (``rot`` a reflection).
    """
    import mujoco

    m, d = robot.model, robot.data
    d.qpos[:] = m.qpos0
    mujoco.mj_kinematics(m, d)
    root, ia, ib, flip = m.body(robot.config.root_link).id, m.body(a).id, m.body(b).id, np.diag([1.0, -1.0, 1.0])
    r0, p0 = d.xmat[root].reshape(3, 3), d.xpos[root]
    ra, pa, rb, pb = (
        r0.T @ d.xmat[ia].reshape(3, 3),
        r0.T @ (d.xpos[ia] - p0),
        r0.T @ d.xmat[ib].reshape(3, 3),
        r0.T @ (d.xpos[ib] - p0),
    )
    return rb.T @ flip @ ra, rb.T @ (flip @ pa - pb)


def mirror_asymmetry_mm(parts, other_mapped) -> float:
    """Largest distance (mm) from a surface sample of either geometry to the other's sample: how far a link's geometry
    is from its mirror partner's (mapped into its frame); about the sample spacing when they match.
    """
    a, b = surface_sample(parts), surface_sample(other_mapped)
    return round(1e3 * float(max(cKDTree(b).query(a)[0].max(), cKDTree(a).query(b)[0].max())), 2)


def symmetric_exclusions(excluded, pair_report: dict, names) -> list[list[str]]:
    """``exclude_pairs`` made mirror-symmetric: a pair is excluded when it or its mirror pair was flagged and neither
    pair's geometry ever overlapped in the check (a mirror pair outside the check counts as clear).
    """
    report, out = {tuple(sorted(k.split(" / "))): v for k, v in pair_report.items()}, set()
    for a, b in excluded:
        pair, mirror = tuple(sorted((a, b))), tuple(sorted((mirror_link(a, names), mirror_link(b, names))))
        if all(report.get(p, {}).get("geometry_overlap", 0.0) == 0.0 for p in (pair, mirror)):
            out |= {pair, mirror}
    return [list(p) for p in sorted(out)]


def main(argv: list[str] | None = None) -> int:
    global TWO_RATIO
    ap = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (
        ("--robot", dict(required=True, help="registered humanoid (unitree_g1, unitree_h2) or config path")),
        (
            "--two-ratio",
            dict(
                type=float,
                default=TWO_RATIO,
                help="keep two capsules when their volume is at most this share of one (default 0.8)",
            ),
        ),
        (
            "--pair-samples",
            dict(
                type=int,
                default=PAIR_SAMPLES,
                help="random poses per link pair for the false-contact check (default 2000)",
            ),
        ),
        (
            "--pair-tree-distance",
            dict(
                type=int, default=PAIR_TREE_DISTANCE, help="check link pairs at most this many joints apart (default 4)"
            ),
        ),
        (
            "--two-links",
            dict(
                default=TWO_LINKS,
                help="comma-separated substrings: links whose name contains one always get two capsules (default "
                f"{TWO_LINKS!r}: the hand links and both ankle links; '' for none)",
            ),
        ),
        (
            "--split-axes",
            dict(
                default=SPLIT_AXES,
                help=f"principal axes tried for the two-capsule split, comma-separated (default {SPLIT_AXES}; 0: "
                "the longest)",
            ),
        ),
        (
            "--split-axes-links",
            dict(
                default="",
                help="comma-separated substring=axes (e.g. trunk=2): links whose name contains the substring try "
                "only those principal axes (first match counts; default none)",
            ),
        ),
        (
            "--shrink-mm",
            dict(
                type=float,
                default=SHRINK_MM,
                help="reduce the radii of the --shrink-links capsules by this much (at most 30 %%; default "
                f"{SHRINK_MM:g}; 0: the capsules contain the geometry)",
            ),
        ),
        (
            "--shrink-links",
            dict(default="", help="comma-separated substrings of the links to shrink (default: every link)"),
        ),
        (
            "--shrink-mm-links",
            dict(
                default="",
                help="comma-separated substring=mm: links whose name contains the substring shrink by that much "
                "instead of --shrink-mm (the first match counts; default none)",
            ),
        ),
        (
            "--mirror",
            dict(
                action="store_true",
                help="mirror-symmetric capsules: a left / right link pair is fitted once to both links' geometry "
                "(the right one mirrored into the left frame) and the right link gets the mirror image, a "
                "centreline link's capsules are made mirror-symmetric, and exclude_pairs is made symmetric",
            ),
        ),
        (
            "--supplement-links",
            dict(
                default="",
                help="comma-separated links whose visual meshes are fitted (and checked) as well as their "
                "evaluation geometry, e.g. a shell the evaluation geometry leaves to a placeholder primitive",
            ),
        ),
        (
            "--out",
            dict(
                type=Path, default=None, help="YAML path (default: <config root>/robots/collision/<robot>_capsules.yml)"
            ),
        ),
    ):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(argv)
    TWO_RATIO = args.two_ratio
    import yaml

    from extreme_motion_retargeting import paths
    from extreme_motion_retargeting.eval.robot_model import (
        MjRobotModel,
        collision_parts,
        evaluation_model_path,
        supplement_geoms,
    )
    from extreme_motion_retargeting.robots.humanoid import HumanoidConfig

    cfg = HumanoidConfig.load(args.robot)
    out, robot = (
        paths.resolve_repo_path(args.out or paths.CONFIG_DIR / "robots" / "collision" / f"{cfg.name}_capsules.yml"),
        MjRobotModel(cfg),
    )
    geoms, supplement = list(robot.eval_geoms), [k for k in args.supplement_links.split(",") if k]
    if supplement:
        m = robot.model
        geoms = sorted(
            set(geoms)
            | {
                g
                for g in supplement_geoms(m, robot.visual_geoms, "visual_supplement", supplement)
                if m.body(int(m.geom_bodyid[g])).name in supplement
            }
        )
    parts = collision_parts(robot.model, cfg.link_names, cfg.root_link, geoms=geoms)
    link_shrink = {k: float(v) for k, v in (e.split("=") for e in args.shrink_mm_links.split(",") if e)}
    link_axes = {
        k: tuple(int(a) for a in v.split(":")) for k, v in (e.split("=") for e in args.split_axes_links.split(",") if e)
    }
    default_axes, caps, report = tuple(int(a) for a in args.split_axes.split(",")), {}, {}
    for link in cfg.link_names:
        if link not in parts or link in caps:
            continue
        force, sub = (
            any(k and k in link for k in args.two_links.split(",")),
            [k for k in args.shrink_links.split(",") if k],
        )
        shrink = (
            1e-3 * next((v for k, v in link_shrink.items() if k in link), args.shrink_mm)
            if not sub or any(k in link for k in sub)
            else 0.0
        )
        axes, partner = (
            next((v for k, v in link_axes.items() if k in link), default_axes),
            (mirror_link(link, parts) if args.mirror else link),
        )
        if partner != link:
            rot, pos = mirror_map(robot, partner, link)
            other = [transform_part(p, rot, pos) for p in parts[partner]]
            caps[link], report[link] = fit_link(
                parts[link],
                force_two=force,
                split_axes=axes,
                shrink=shrink,
                fit_parts=parts[link] + other,
                match=mirror_capsules(fit_raw(parts[partner], force, axes)[0], rot, pos),
            )
            report[link]["mirror_asymmetry_mm"] = mirror_asymmetry_mm(parts[link], other)
            caps[partner] = mirror_capsules(caps[link], *mirror_map(robot, link, partner))
            report[partner] = {
                "capsules": len(caps[partner]),
                "mirror_of": link,
                **coverage_report(parts[partner], caps[partner]),
                **{k: v for k, v in report[link].items() if k in ("forced_two", "shrink_mm")},
            }
        elif args.mirror:
            rot, pos = mirror_map(robot, link, link)
            own = [transform_part(p, rot, pos) for p in parts[link]]
            caps[link], report[link] = fit_link(
                parts[link],
                force_two=force,
                split_axes=axes,
                shrink=shrink,
                fit_parts=parts[link] + own,
                symmetry=(rot, pos),
            )
            report[link]["mirror_asymmetry_mm"] = mirror_asymmetry_mm(parts[link], own)
        else:
            caps[link], report[link] = fit_link(parts[link], force_two=force, split_axes=axes, shrink=shrink)
    order = {k: i for i, k in enumerate(cfg.link_names)}
    caps, report = (
        dict(sorted(caps.items(), key=lambda kv: order[kv[0]])),
        dict(sorted(report.items(), key=lambda kv: order[kv[0]])),
    )
    excluded, pair_report = false_contact_pairs(
        robot,
        {k: [(np.asarray(a), np.asarray(b), r) for a, b, r in c] for k, c in caps.items()},
        cfg.pairs_for(cfg.default_spheres),
        args.pair_samples,
        args.pair_tree_distance,
        geoms=geoms,
    )
    if args.mirror:
        excluded = symmetric_exclusions(excluded, pair_report, set(cfg.link_names))
    model_path = evaluation_model_path(cfg)
    data = {
        "meta": {
            "robot": cfg.name,
            "generator": "scripts/setup/fit_collision_capsules.py",
            "source_model": f"assets:{model_path.relative_to(paths.ASSETS_DIR).as_posix()}",
            "source_model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "two_ratio": TWO_RATIO,
            "two_links": [k for k in args.two_links.split(",") if k],
            "split_axes": [int(a) for a in args.split_axes.split(",")],
            **({"split_axes_links": {k: list(v) for k, v in link_axes.items()}} if link_axes else {}),
            "shrink_mm": args.shrink_mm,
            "shrink_links": [k for k in args.shrink_links.split(",") if k],
            **({"shrink_mm_links": link_shrink} if link_shrink else {}),
            **({"mirror": True} if args.mirror else {}),
            **({"supplement_links": supplement} if supplement else {}),
            "num_capsules": int(sum(len(c) for c in caps.values())),
            "links": report,
            "pair_check": {
                "samples": args.pair_samples,
                "tree_distance": args.pair_tree_distance,
                "pairs": pair_report,
            },
        },
        "exclude_pairs": excluded,
        "capsules": {
            link: [
                {
                    "p0": [round(float(x), 6) for x in a],
                    "p1": [round(float(x), 6) for x in b],
                    "radius": round(float(r) + 5e-7, 6),
                }
                for a, b, r in c
            ]
            for link, c in caps.items()
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Generated by scripts/setup/fit_collision_capsules.py; do not edit by hand.\n"
        + yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=120),
        encoding="utf-8",
    )
    print(f"wrote {paths.show_path(out)} ({data['meta']['num_capsules']} capsules on {len(caps)} links)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
