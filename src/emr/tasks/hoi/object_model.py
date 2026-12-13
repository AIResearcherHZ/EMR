"""The HOI object: its placement in the robot scene, the rest hold, the hand-object distance and blends, the robot head
geometry, and :class:`ObjectModel`, the object of one clip for the body solve (held part, hold weights, two-hand
shares, head and table gates, the held part's collision spheres)."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emr.array_cache import array_key, cached_arrays
from emr.tasks.hoi.types import HOIInput, SceneMap

_HULL_POINTS: OrderedDict[tuple[tuple[int, ...], bytes], np.ndarray] = OrderedDict()
_VERTEX_TREES: OrderedDict[tuple[tuple[int, ...], bytes], Any] = OrderedDict()
_ROBOT_HEAD_MEMO: OrderedDict[tuple[str, str, int, str], dict[str, Any] | None] = OrderedDict()
_MAX_MESH_CACHE = 16
_MAX_HEAD_MEMO = 8

OBJECT_DEFAULTS: dict[str, Any] = {
    "hold_lift_m": (0.005, 0.015),
    "object_spheres": 32,
    "object_sphere_inflate_m": 0.004,
    "head_relation": True,
    "head_near_m": 0.20,
    "head_far_m": 0.30,
    "head_sigma_frames": 2.0,
    "head_max_offset_m": 0.08,
    "table_near_m": 0.05,
    "rest_speed_mps": 0.01,
    "rest_ramp": "linear",
    "rest_ramp_frames": 4,
}


def _vertices_key(vertices: Any) -> tuple[np.ndarray, tuple[tuple[int, ...], bytes]]:
    vc = np.ascontiguousarray(vertices, dtype=np.float64)
    return vc, (vc.shape, hashlib.blake2b(memoryview(vc).cast("B"), digest_size=16).digest())


def _lru_put(cache: OrderedDict, key: Any, val: Any) -> Any:
    cache[key] = val
    if len(cache) > _MAX_MESH_CACHE:
        cache.popitem(last=False)
    return val


def human_leg(body: Any) -> float:
    """Hip -> knee -> ankle length of the rest pose, mean of both legs (the evaluator's ``s`` uses it)."""
    return float(
        np.mean(
            [
                np.linalg.norm(body.rest_point(f"{sd}_knee") - body.rest_point(f"{sd}_hip"))
                + np.linalg.norm(body.rest_point(f"{sd}_ankle") - body.rest_point(f"{sd}_knee"))
                for sd in ("left", "right")
            ]
        )
    )


def hull_points(part: Any) -> np.ndarray:
    """``[H, 3]`` the part's vertices that lie on its convex hull, in mesh order (computed once per part and kept on
    it). The lowest point of a posed part is one of them, so the per-frame searches run over a few hundred points
    instead of the whole mesh."""
    if (pts := part.__dict__.get("_hull_points")) is None:
        v, key = _vertices_key(part.vertices)
        if (pts := _HULL_POINTS.get(key)) is not None:
            _HULL_POINTS.move_to_end(key)
        else:
            from scipy.spatial import ConvexHull, QhullError

            try:
                pts = v[np.sort(ConvexHull(v).vertices)]
            except (QhullError, ValueError):
                pts = v
            _lru_put(_HULL_POINTS, key, pts)
        part.__dict__["_hull_points"] = pts
    return pts


def lowest_points(clip: HOIInput) -> np.ndarray:
    """``[T]`` height of the object's lowest vertex (over all parts) in the human scene."""
    return np.min(
        [(part.poses[:, 2, :3] @ hull_points(part).T + part.poses[:, 2, 3, None]).min(axis=1) for part in clip.parts],
        axis=0,
    )


def lowest_vertices(parts: Any, poses: np.ndarray) -> np.ndarray:
    """``[T, 3]`` lowest vertex (over all parts) per frame; ``poses [T, P, 4, 4]``."""
    best = None
    for j, part in enumerate(parts):
        pts = hull_points(part)
        z = poses[:, j, 2, :3] @ pts.T + poses[:, j, 2, 3, None]
        low = np.einsum("tij,tj->ti", poses[:, j, :3, :3], pts[np.argmin(z, axis=1)]) + poses[:, j, :3, 3]
        best = low if best is None else np.where((low[:, 2] < best[:, 2])[:, None], low, best)
    return np.zeros((len(poses), 3), dtype=np.float64) if best is None else best


def support_heights(clip: HOIInput, scene: SceneMap, xy: np.ndarray) -> np.ndarray:
    """``[T]`` support height under robot-world points ``xy [T, 2]``: the scaled table's top where the point is over its
    plate, else the floor (0)."""
    if clip.table_poses is None or clip.table_vertices is None:
        return np.zeros(len(xy))
    tab, tv = scene.poses(clip.table_poses), clip.table_vertices * scene.scale
    lo, hi = tv.min(0), tv.max(0)
    keep = [k for k in range(3) if k != int(np.argmin(hi - lo))]
    top = (tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max()
    loc = np.einsum("tji,tj->ti", tab[:, :3, :3], np.c_[xy, np.full(len(xy), top)] - tab[:, :3, 3])
    return np.where(np.all((loc[:, keep] >= lo[keep]) & (loc[:, keep] <= hi[keep]), axis=1), top, 0.0)


def _rest_mask(ho: np.ndarray, fps: float, speed: float) -> np.ndarray:
    v = np.linalg.norm(np.diff(ho, axis=0), axis=1) * float(fps) < speed
    return np.r_[v, False] | np.r_[False, v]


def rest_hold(
    clip: HOIInput, obj_poses: np.ndarray, speed: float, ramp: int = 4, shape: str = "linear", merge_m: float = 0.005
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """``[T, 3]`` the translation that holds the robot's object still where the human's rests (its speed
    below ``speed`` m/s between two frames): on each run the object sits at the run's mean position, ramped in and
    out over ``ramp`` frames outside the run.

    ``shape``: ``"linear"`` (ramp weights ``1 - k / (ramp + 1)``; the object's speed jumps at both ends of the ramp,
    and two runs a few frames apart hold the object at their own means, so it hops between them) or ``"smooth"``
    (half-cosine weights ``(1 + cos(pi k / (ramp + 1))) / 2``, and runs at most ``ramp`` frames apart across which
    the human's object moved less than ``merge_m`` are held as one run)."""
    if shape not in ("linear", "smooth"):
        raise ValueError(f"rest_hold shape {shape!r}: 'linear' or 'smooth'")
    ho = clip.object_poses[:, :3, 3]
    rest = _rest_mask(ho, float(clip.fps), speed)
    T = len(rest)
    out = np.zeros((len(rest), 3))
    w = np.zeros(len(rest))
    n = 0
    edges = np.flatnonzero(np.diff(np.r_[0, rest.astype(int), 0]))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= 2]
    if shape == "smooth":  # short gaps where the human's object barely moved: one run
        merged: list[tuple[int, int]] = []
        for a, b in runs:
            if merged and a - merged[-1][1] <= ramp and np.linalg.norm(ho[a] - ho[merged[-1][1] - 1]) < merge_m:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        runs = merged
    for a, b in runs:
        n += 1
        p = obj_poses[a:b, :3, 3]
        out[a:b], w[a:b] = p.mean(0) - p, 1.0
        for k in range(1, ramp + 1):  # ramps: the run's end offsets fade out
            f = 1.0 - k / (ramp + 1) if shape == "linear" else 0.5 * (1.0 + np.cos(np.pi * k / (ramp + 1)))
            if a - k >= 0 and w[a - k] < f:
                out[a - k], w[a - k] = f * out[a], f
            if b - 1 + k < T and w[b - 1 + k] < f:
                out[b - 1 + k], w[b - 1 + k] = f * out[b - 1], f
    return (
        (None, {})
        if n == 0
        else (
            out,
            {
                "rest_hold_runs": n,
                "rest_hold_frames": int((w == 1).sum()),
                "rest_hold_mm_max": float(1e3 * np.linalg.norm(out, axis=1).max()),
            },
        )
    )


def moved(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Poses ``[T, ..., 4, 4]`` translated by ``delta [T, 3]`` (rotation kept)."""
    out = np.array(T, dtype=np.float64, copy=True)
    out[..., :3, 3] += delta.reshape((len(delta),) + (1,) * (out.ndim - 3) + (3,))
    return out


def support_lift(clip: HOIInput, scene: SceneMap, delta: np.ndarray, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T]`` the lift that keeps the object (placed by ``delta``) ``lift_margin`` above its support where it is below
    it (0 elsewhere): :func:`place_object`'s rule, after a later offset."""
    lowest = lowest_vertices(clip.parts, moved(clip.part_poses(), delta))
    lift = np.maximum(0.0, support_heights(clip, scene, lowest[:, :2]) + lift_margin - lowest[:, 2])
    lift[lift <= lift_margin + 1e-9] = 0.0
    return lift


def place_object(clip: HOIInput, scene: SceneMap, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T, 3]`` world translation added to every part of the human's object: its centre mapped horizontally by the
    scene map and its lowest point vertically, so the object (real size) keeps ``s`` times the human's gap to its
    support; where that gap is negative the object is lifted to ``lift_margin`` above the support."""
    p, low = clip.object_poses[:, :3, 3], lowest_points(clip)
    target = scene.points(p)
    target[:, 2] = scene.scale * low + float(scene.offset[2]) + (p[:, 2] - low)
    delta = target - p
    delta[:, 2] += support_lift(clip, scene, delta, lift_margin)
    return delta


def vertex_tree(part: Any) -> Any:
    """A part's KD-tree of its vertices: kept on the part and, by vertex hash, across parts (and clips) with the same
    mesh."""
    tree, raw = part.__dict__.get("_vertex_tree"), part.vertices
    if tree is not None and getattr(tree, "n", -1) == len(raw):
        return tree
    from scipy.spatial import cKDTree

    v, key = _vertices_key(raw)
    if (tree := _VERTEX_TREES.get(key)) is not None:
        _VERTEX_TREES.move_to_end(key)
    else:
        tree = _lru_put(_VERTEX_TREES, key, cKDTree(v))
    part.__dict__["_vertex_tree"] = tree
    return tree


def hand_object_distance(
    clip: HOIInput, side: str, frames: np.ndarray | None = None, upper: float = np.inf
) -> np.ndarray:
    """``[T]`` distance (m) from the human hand (MANO vertices) to the object's vertices (all parts). ``frames`` (bool
    ``[T]``): only those frames are measured, the others get ``inf``; ``upper``: a distance beyond it is returned as
    ``inf`` (the tree search stops early)."""
    V = np.asarray(clip.hands[side].vertices, dtype=np.float64)[:, ::4]
    out, sel = np.full(len(V), np.inf), (np.arange(len(V)) if frames is None else np.flatnonzero(frames))
    if not len(sel):
        return out
    rows = np.arange(len(sel))
    for part in clip.parts:
        tree, P = vertex_tree(part), part.poses[sel]
        L = (V[sel] - P[:, None, :3, 3]) @ P[:, :3, :3]
        lb = np.linalg.norm(np.maximum(tree.mins - L, 0.0) + np.maximum(L - tree.maxes, 0.0), axis=2)
        v0 = np.argmin(lb, 1)
        best, _ = tree.query(L[rows, v0], distance_upper_bound=upper)
        ub = np.minimum(best, upper)
        cand = lb <= ub[:, None] + 1e-9
        cand[rows, v0] = False
        t_, v_ = np.nonzero(cand)
        if len(t_):
            b = ub[t_]
            group = np.searchsorted(np.quantile(b, np.linspace(0.0, 1.0, 17)[1:-1]), b)
            for g in np.unique(group):
                m = group == g
                d, _ = tree.query(L[t_[m], v_[m]], distance_upper_bound=min(upper, float(b[m].max()) + 1e-9))
                np.minimum.at(best, t_[m], d)
        out[sel] = np.minimum(out[sel], best)
    return out


def distance_blend(dist: np.ndarray, near: float, far: float) -> np.ndarray:
    """1 within ``near`` (m) of the object, a cosine ramp to 0 at ``far``."""
    return 0.5 + 0.5 * np.cos(np.pi * np.clip((np.asarray(dist) - near) / max(far - near, 1e-9), 0.0, 1.0))


def contact_blend(mask: np.ndarray, ramp: int) -> np.ndarray:
    """``[T]`` in [0, 1]: 1 on contact frames, a cosine ramp over ``ramp`` frames to 0 away from them."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(len(mask))
    d = np.abs(np.arange(len(mask))[:, None] - np.flatnonzero(mask)[None]).min(1).astype(np.float64)
    return (d == 0).astype(np.float64) if ramp <= 0 else 0.5 + 0.5 * np.cos(np.pi * np.clip(d / (ramp + 1), 0.0, 1.0))


def smooth_poses(T: np.ndarray, sigma: float) -> np.ndarray:
    """Poses ``[T, 4, 4]`` smoothed in time: positions by a Gaussian of ``sigma`` frames, rotations likewise as
    sign-aligned quaternions (renormalised)."""
    if sigma <= 0:
        return np.array(T, copy=True)
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    out, qt = np.array(T, dtype=np.float64, copy=True), Rotation.from_matrix(T[:, :3, :3]).as_quat()
    out[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], sigma, axis=0, mode="nearest")
    if len(qt) > 1:
        qt *= np.cumprod(np.r_[1.0, np.where((qt[1:] * qt[:-1]).sum(1) < 0, -1.0, 1.0)])[:, None]
    qt = gaussian_filter1d(qt, sigma, axis=0, mode="nearest")
    out[:, :3, :3] = Rotation.from_quat(qt / np.linalg.norm(qt, axis=1, keepdims=True)).as_matrix()
    return out


def blend_rotations(R0: np.ndarray, R1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``[T, 3, 3]``: ``R0`` rotated toward ``R1`` by the fraction ``w [T]`` (geodesic)."""
    from scipy.spatial.transform import Rotation

    rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", R0, R1)).as_rotvec() * np.asarray(w)[:, None]
    return np.einsum("tij,tjk->tik", R0, Rotation.from_rotvec(rel).as_matrix())


def smooth_off_contact(P: np.ndarray, contact: np.ndarray, ramp: int, pos_sigma: float, rot_sigma: float) -> np.ndarray:
    """Palm targets ``P [T, 4, 4]`` smoothed in time (world frame) off contact: position by ``pos_sigma`` frames,
    rotation by ``rot_sigma``, blended in by ``1 - contact_blend(contact, ramp)`` so contact frames keep ``P``."""
    if pos_sigma <= 0 and rot_sigma <= 0:
        return P
    c, out = contact_blend(contact, ramp), np.array(P, dtype=np.float64, copy=True)
    if pos_sigma > 0:
        out[:, :3, 3] = c[:, None] * P[:, :3, 3] + (1 - c[:, None]) * smooth_poses(P, pos_sigma)[:, :3, 3]
    if rot_sigma > 0:
        out[:, :3, :3] = blend_rotations(P[:, :3, :3], smooth_poses(P, rot_sigma)[:, :3, :3], 1 - c)
    return out


def robot_head_landmarks(robot: str) -> dict[str, np.ndarray] | None:
    """The head points labelled in the robot's config (``head_landmarks.points``: name -> [3], torso frame at the zero
    pose, m), from the robot config or, for a humanoid with hands, its ``body`` config; None without labels."""
    from emr.robots.humanoid import resolve_humanoid_config

    data = json.loads(resolve_humanoid_config(robot).read_text(encoding="utf-8"))
    lm = data.get("head_landmarks") or (
        json.loads(resolve_humanoid_config(data["body"]).read_text(encoding="utf-8")).get("head_landmarks")
        if data.get("body")
        else None
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in lm["points"].items()} if lm else None


def head_slabs(pts: np.ndarray, faces: np.ndarray, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The head mesh (``pts`` in the torso frame, triangles ``faces``) cut into ``n`` slabs of equal height across the
    torso's z axis, each slab's convex hull as ``(vertices, planes)``: together they cover the head, each narrower
    than the one hull."""
    import trimesh
    from scipy.spatial import ConvexHull

    if n <= 1:
        return [(pts[(h := ConvexHull(pts)).vertices], h.equations)]
    mesh = trimesh.Trimesh(pts, faces, process=False)
    z = np.linspace(pts[:, 2].min(), pts[:, 2].max(), n + 1)
    out = []
    for z0, z1 in zip(z[:-1], z[1:], strict=True):
        sl = trimesh.intersections.slice_mesh_plane(
            trimesh.intersections.slice_mesh_plane(mesh, (0.0, 0.0, 1.0), (0.0, 0.0, z0)),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, z1),
        )
        if len(v := np.asarray(sl.vertices, dtype=np.float64)) >= 4 and np.ptp(v, axis=0).min() >= 1e-6:
            out.append((v[(h := ConvexHull(v)).vertices], h.equations))
    return out


def reduce_head_pieces(head: dict[str, Any], n: int) -> dict[str, Any]:
    """``head`` with each of its ``pieces`` on a farthest-point subset of ``n`` of its vertices."""
    from scipy.spatial import ConvexHull

    from emr.tasks.locomotion.engine import farthest_points

    pieces = []
    for pts, planes in head["pieces"]:
        if len(pts) > int(n):
            pts = np.asarray(pts, dtype=np.float64)[farthest_points(np.asarray(pts, dtype=np.float64), int(n))]
            pts, planes = pts[(h := ConvexHull(pts)).vertices], h.equations
        pieces.append((pts, planes))
    return {**head, "pieces": pieces}


def robot_head(robot: str, torso: str, slabs: int) -> tuple[dict[str, Any] | None, Any]:
    """The robot head (the evaluator's head geom of the robot config): its centre and the planes of its convex hull
    pieces in the frame of the ``torso`` link, and the compiled MuJoCo model of ``robot`` (None for the head when the
    robot has no head geom)."""
    import mujoco
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    from emr.eval.robot_model import MjRobotModel

    mj = MjRobotModel(robot)
    m, head_mesh = mj.model, mj.config.evaluation.get("head_mesh", "head_link")
    geoms = [
        g
        for g in mj.eval_geoms + mj.visual_geoms
        if m.geom_dataid[g] >= 0
        and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and m.mesh(m.geom_dataid[g]).name == head_mesh
    ]
    if not geoms:
        return None, mj
    g, tb = geoms[0], m.body(torso).id
    mid, body = m.geom_dataid[g], int(m.geom_bodyid[g])
    v = np.asarray(m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], dtype=np.float64)
    R = Rotation.from_quat(np.asarray(m.geom_quat[g]), scalar_first=True).as_matrix()
    pos = np.asarray(m.geom_pos[g], dtype=np.float64)
    fixed = []
    if body != tb:
        b = body
        while b != tb:
            if b == 0:
                raise ValueError(f"{robot}: the head mesh {head_mesh!r} is not on {torso}")
            fixed += [m.joint(int(j)).name for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
            b = int(m.body_parentid[b])
        d = mujoco.MjData(m)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        Rt = d.xmat[tb].reshape(3, 3)
        R, pos = Rt.T @ d.geom_xmat[g].reshape(3, 3), Rt.T @ (d.geom_xpos[g] - d.xpos[tb])
    pts, faces = v @ R.T + pos, np.asarray(m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]])
    hull = ConvexHull(pts)
    if (fit := robot_head_landmarks(robot)) is None:
        raise ValueError(f"{robot}: a head mesh needs head_landmarks in its robot config")
    return {
        "link": torso,
        "mesh": head_mesh,
        "center": pos,
        "planes": hull.equations,
        "points": pts[hull.vertices],
        "eye": 0.5 * (fit["left_eye"] + fit["right_eye"]),
        "fit": fit,
        "landmarks": fit,
        "pieces": head_slabs(pts, faces, int(slabs)),
        "fixed_joints": tuple(reversed(fixed)),
    }, mj


def cached_robot_head(robot: str, torso: str, slabs: int) -> dict[str, Any] | None:
    """:func:`robot_head`'s head through the process memo and the disk cache (``array_cache``), keyed on the robot
    config, the torso link, the slab count and the head landmarks."""
    from emr import paths
    from emr.robots.humanoid import resolve_humanoid_config

    cfg_path = resolve_humanoid_config(robot)
    mkey = (str(cfg_path.resolve()), torso, int(slabs), str(paths.ASSETS_DIR))
    if mkey in _ROBOT_HEAD_MEMO:
        _ROBOT_HEAD_MEMO.move_to_end(mkey)
        return None if (cached := _ROBOT_HEAD_MEMO[mkey]) is None else dict(cached)
    ckey = array_key("hoi_robot_head_v1", cfg_path, torso, int(slabs), robot_head_landmarks(robot))

    def build_head() -> dict[str, np.ndarray]:
        if (hd := robot_head(robot, torso, slabs)[0]) is None:
            return {"is_none": np.array([1], dtype=np.int8)}
        meta = {
            "link": hd["link"],
            "mesh": hd["mesh"],
            "fixed_joints": list(hd["fixed_joints"]),
            "fit": {k: val.tolist() for k, val in hd["fit"].items()},
        }
        p_pts, p_pln = [p[0] for p in hd["pieces"]], [p[1] for p in hd["pieces"]]
        return {
            "is_none": np.array([0], dtype=np.int8),
            "center": hd["center"],
            "planes": hd["planes"],
            "points": hd["points"],
            "eye": hd["eye"],
            "meta": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8).copy(),
            "p_v": np.concatenate(p_pts) if p_pts else np.zeros((0, 3)),
            "p_vc": np.array([len(x) for x in p_pts], dtype=np.int64),
            "p_e": np.concatenate(p_pln) if p_pln else np.zeros((0, 4)),
            "p_ec": np.array([len(x) for x in p_pln], dtype=np.int64),
        }

    dat = cached_arrays("hoi_robot_head", ckey, build_head)
    if int(dat["is_none"][0]) == 1:
        _ROBOT_HEAD_MEMO[mkey] = None
        if len(_ROBOT_HEAD_MEMO) > _MAX_HEAD_MEMO:
            _ROBOT_HEAD_MEMO.popitem(last=False)
        return None
    meta = json.loads(bytes(dat["meta"]).decode("utf-8"))
    fit = {k: np.asarray(v, dtype=np.float64) for k, v in meta["fit"].items()}
    pieces = []
    vo = 0
    eo = 0
    for vc, ec in zip(dat["p_vc"], dat["p_ec"], strict=True):
        pieces.append((dat["p_v"][vo : vo + int(vc)], dat["p_e"][eo : eo + int(ec)]))
        vo, eo = vo + int(vc), eo + int(ec)
    _ROBOT_HEAD_MEMO[mkey] = out = {
        "link": meta["link"],
        "mesh": meta["mesh"],
        "center": dat["center"],
        "planes": dat["planes"],
        "points": dat["points"],
        "eye": dat["eye"],
        "fit": fit,
        "landmarks": fit,
        "pieces": pieces,
        "fixed_joints": tuple(meta["fixed_joints"]),
    }
    if len(_ROBOT_HEAD_MEMO) > _MAX_HEAD_MEMO:
        _ROBOT_HEAD_MEMO.popitem(last=False)
    return dict(out)


def object_pieces(clip: HOIInput, part: Any, parts_dir: Any) -> list[np.ndarray]:
    """Vertex sets (the part's frame) whose convex hulls stand for an object part: its convex decomposition
    (``parts_dir``) when the object has no open cavity, else the part's own vertices (one hull)."""
    v, meta = np.asarray(part.vertices, dtype=np.float64), (getattr(clip, "meta", None) or {})
    if meta.get("object_open_cavity", False) or parts_dir is None or (obj := meta.get("object")) is None:
        return [v]
    from emr.tasks.dexterous.object_parts import load_object_parts

    try:
        pieces = [
            np.asarray(x, dtype=np.float64)
            for x in load_object_parts(parts_dir, f"{obj}/{part.name}" if len(clip.parts) > 1 else obj)
        ]
    except FileNotFoundError:
        return [v]
    return [x for x in pieces if len(x) >= 4 and np.ptp(x, axis=0).min() > 1e-6] or [v]


def object_spheres(pieces: list[np.ndarray], max_spheres: int = 24, inflate: float = 0.002) -> np.ndarray:
    """``[N, 4]`` spheres ``(x, y, z, r)`` (part frame) covering the filled solid of the convex ``pieces``: a greedy
    cover of the surface of their union by spheres inscribed in the pieces plus ``inflate``, at most ``max_spheres``
    of them."""
    from emr.geometry.sphere_fit import FitSettings, HullPart, fit_link

    grid = float(np.clip(float(np.ptp(np.concatenate(pieces), axis=0).max()) / 14.0, 0.002, 0.008))
    fit = fit_link(
        [HullPart(v) for v in pieces],
        FitSettings(
            grid=grid,
            inflate=float(inflate),
            tol=0.0015,
            target_frac=0.995,
            max_spheres=int(max_spheres),
            n_targets=3000,
            min_radius=min(0.004, grid),
            n_check=500,
        ),
    )
    return np.c_[fit.centers, fit.radii]


def part_spheres(clip: HOIInput, part: Any, parts_dir: Any, max_spheres: int, inflate: float) -> np.ndarray:
    """:func:`object_spheres` of a part's convex pieces (:func:`object_pieces`), cached."""
    key = ("two_stage_spheres", int(max_spheres), float(inflate), None if parts_dir is None else str(parts_dir))
    if (cached := part.__dict__.get("_two_stage_spheres")) is not None and cached[0] == key:
        return cached[1]
    pcs = object_pieces(clip, part, parts_dir)
    ckey = array_key(
        "hoi_part_spheres_v1",
        int(max_spheres),
        round(float(inflate), 6),
        [(p.shape, np.ascontiguousarray(p[:: max(1, len(p) // 64)], np.float32)) for p in pcs],
    )
    spheres = cached_arrays("hoi_part_spheres", ckey, lambda: {"spheres": object_spheres(pcs, max_spheres, inflate)})[
        "spheres"
    ]
    part.__dict__["_two_stage_spheres"] = (key, spheres)
    return spheres


def torso_estimate(pelvis: np.ndarray, torso_rot: np.ndarray, pelvis_to_torso: np.ndarray) -> np.ndarray:
    """``[T, 4, 4]`` the robot torso link's pose from the pelvis target poses ``pelvis [T, 4, 4]``, the torso target
    rotations ``torso_rot [T, 3, 3]`` and the torso origin in the pelvis frame (zero pose)."""
    out = np.tile(np.eye(4), (len(pelvis), 1, 1))
    out[:, :3, :3] = torso_rot
    out[:, :3, 3] = pelvis[:, :3, 3] + np.einsum("tij,j->ti", pelvis[:, :3, :3], pelvis_to_torso)
    return out


def head_relation_offset(
    clip: HOIInput,
    scene: SceneMap,
    delta: np.ndarray,
    torso: np.ndarray,
    head: dict[str, Any],
    torso_offset: np.ndarray,
    settings: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    """Head phases (the human's object within ``head_near_m`` of the head, ramped to ``head_far_m``): the object offset
    ``[T, 3]`` that puts the object where the human's is relative to the head, scaled and turned with the robot torso
    ``torso [T, 4, 4]``, times the head weight, capped at ``head_max_offset_m``; also the head weights and
    diagnostics."""
    from scipy.ndimage import gaussian_filter1d

    b, ho = clip.body, clip.object_poses[:, :3, 3]
    w = distance_blend(
        np.linalg.norm(ho - b.positions[:, b.index("head")], axis=1),
        float(settings["head_near_m"]),
        float(settings["head_far_m"]),
    )
    if w.max() <= 0:
        return None, w, {}
    eh = b.positions[:, b.indices(["left_eye_smplhf", "right_eye_smplhf"])].mean(1)
    er = np.einsum("tij,j->ti", torso[:, :3, :3], head["eye"]) + torso[:, :3, 3]
    Rd = np.einsum("tij,jk,tlk->til", torso[:, :3, :3], np.asarray(torso_offset).T, b.rotations[:, b.index("head")])
    dh = w[:, None] * (er + np.einsum("tij,tj->ti", Rd, scene.scale * (ho - eh)) - (ho + delta))
    dh *= np.minimum(
        1.0, float(settings["head_max_offset_m"]) / np.maximum(np.linalg.norm(dh, axis=1, keepdims=True), 1e-12)
    )
    dh = gaussian_filter1d(dh, float(settings["head_sigma_frames"]), axis=0, mode="nearest")
    return (
        dh,
        w,
        {
            "head_phase_frames": int((w > 0.5).sum()),
            "head_offset_mm_max": float(1e3 * np.linalg.norm(dh, axis=1).max()),
        },
    )


@dataclass
class ObjectModel:
    """The object of one clip for the body solve: ``placed [T, P, 4, 4]`` (the parts where the scene puts them), its
    translation ``offset``, the ``held_part`` that can ride on the hands (-1: none, an articulated object), the
    ``hold`` weight, the hands' ``share`` and ``grasp`` (the part in each palm's frame), the ``carrier`` hand,
    two-hand weights and relative pose, the head and table gates, the held part's collision ``spheres``, and the
    rest-hold settings applied to the final poses."""

    placed: np.ndarray
    offset: np.ndarray
    held_part: int
    hold: np.ndarray
    share: np.ndarray
    grasp: np.ndarray
    carrier: np.ndarray
    two_hand: np.ndarray
    rel: np.ndarray
    head: np.ndarray
    table: np.ndarray
    spheres: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rest_speed: float = 0.0
    rest_ramp: tuple[int, str] = (4, "linear")
    _clip: Any = field(default=None, repr=False)

    @property
    def num_frames(self) -> int:
        """The number of frames."""
        return int(len(self.placed))

    @classmethod
    def build(
        cls,
        clip: HOIInput,
        plan: Any,
        scene: SceneMap,
        *,
        torso: np.ndarray | None = None,
        head: dict[str, Any] | None = None,
        torso_offset: np.ndarray | None = None,
        parts_dir: Any = None,
        settings: dict[str, Any] | None = None,
        placed: np.ndarray | None = None,
    ) -> ObjectModel:
        """The object model of ``clip`` for the hand plan ``plan``. ``torso`` (the robot torso's expected poses),
        ``head`` (:func:`robot_head`) and ``torso_offset`` turn the head-relation offset on; ``parts_dir``: the
        convex parts for the held part's spheres; ``settings``: :data:`OBJECT_DEFAULTS` keys (the rest hold: speed,
        ramp frames and shape); ``placed``: the stage-1 placement (default: :func:`place_object`)."""
        cfg, T = {**OBJECT_DEFAULTS, **(settings or {})}, clip.num_frames
        delta = (
            place_object(clip, scene)
            if placed is None
            else np.asarray(placed, dtype=np.float64)[:, 0, :3, 3] - clip.part_poses()[:, 0, :3, 3]
        )
        diag, hw = {}, np.zeros(T)
        if cfg["head_relation"] and head is not None and torso is not None:
            dh, hw, hd = head_relation_offset(clip, scene, delta, torso, head, torso_offset, cfg)
            diag.update(hd)
            if dh is not None:
                delta = delta + dh
        speed, in_rest = float(cfg["rest_speed_mps"]), np.zeros(T, dtype=bool)
        ramp, shape = int(cfg["rest_ramp_frames"]), str(cfg["rest_ramp"])
        if speed > 0.0 and T >= 2:
            rh, rd = rest_hold(clip, moved(clip.object_poses, delta), speed, ramp, shape)
            if rh is not None:
                delta = delta + rh
                diag.update(rd)
            if (rest := _rest_mask(clip.object_poses[:, :3, 3], float(clip.fps), speed)).any():
                from scipy.ndimage import binary_dilation

                in_rest = binary_dilation(rest, iterations=4)
        placed_p, held_part = moved(clip.part_poses(), delta), (-1 if clip.articulated else 0)
        hold = np.zeros(T)
        share = np.zeros((T, 2))
        grasp = np.linalg.inv(np.asarray(plan.palm_in_part, dtype=np.float64))
        carrier = np.zeros(T, dtype=np.int64)
        two = np.zeros(T)
        rel = np.tile(np.eye(4), (T, 1, 1))
        table = np.zeros(T, dtype=bool)
        spheres = np.zeros((0, 4))
        if held_part >= 0:
            low = lowest_vertices(clip.parts, placed_p)
            sup = support_heights(clip, scene, low[:, :2])
            height, (lo, hi) = low[:, 2] - sup, cfg["hold_lift_m"]
            lifted = np.clip((height - float(lo)) / max(float(hi) - float(lo), 1e-9), 0.0, 1.0)
            c = np.clip(np.asarray(plan.contact, dtype=np.float64), 0.0, 1.0) * (np.asarray(plan.part) == held_part)
            hold = (
                np.where(in_rest, np.minimum(lifted * c.max(1), 1.0 - 1e-6), lifted * c.max(1))
                if in_rest.any()
                else lifted * c.max(1)
            )
            tot = c.sum(axis=1, keepdims=True)
            share = np.where(tot > 0, c / np.maximum(tot, 1e-12), 0.0)
            carrier = np.argmax(c, axis=1)
            two = lifted * c.min(axis=1)
            idx = np.arange(T)
            rel = grasp[idx, carrier] @ np.asarray(plan.palm_in_part, dtype=np.float64)[idx, 1 - carrier]
            if clip.table_poses is not None and clip.table_vertices is not None:
                table = (sup > 0) & (height < float(cfg["table_near_m"])) & (hold > 0)
            spheres = part_spheres(
                clip,
                clip.parts[held_part],
                parts_dir,
                int(cfg["object_spheres"]),
                float(cfg["object_sphere_inflate_m"]),
            )
            diag.update(
                object_hold_frames=int((hold >= 1.0).sum()),
                object_two_hand_frames=int((two > 0.5).sum()),
                object_table_frames=int(table.sum()),
                object_spheres=int(len(spheres)),
            )
        return cls(
            placed=placed_p,
            offset=delta,
            held_part=held_part,
            hold=hold,
            share=share,
            grasp=grasp,
            carrier=carrier,
            two_hand=two,
            rel=rel,
            head=hw,
            table=table,
            spheres=spheres,
            diagnostics=diag,
            rest_speed=speed,
            rest_ramp=(ramp, shape),
            _clip=clip if speed > 0.0 else None,
        )

    def ride(self, palms: np.ndarray) -> np.ndarray:
        """``[T, 4, 4]`` the held part's pose on the hands with palms ``palms [T, 2, 4, 4]``: the carrier's ``palm G``,
        turned and moved toward the other hand's by that hand's share."""
        idx = np.arange(self.num_frames)
        X = palms @ self.grasp
        c = self.carrier
        Xc = X[idx, c]
        Xo = X[idx, 1 - c]
        a = self.share[idx, 1 - c]
        out = Xc.copy()
        if (mix := a > 0).any():
            out[mix, :3, 3] = (1.0 - a[mix])[:, None] * Xc[mix, :3, 3] + a[mix, None] * Xo[mix, :3, 3]
            out[mix, :3, :3] = blend_rotations(Xc[mix, :3, :3], Xo[mix, :3, :3], a[mix])
        return out

    def part_poses(self, palms: np.ndarray) -> np.ndarray:
        """``[T, P, 4, 4]`` the parts' poses with the achieved palms ``palms [T, 2, 4, 4]`` (right, left): the placed
        poses, the held part moved onto :meth:`ride` by ``hold``, then held still where the human's object rests
        (:func:`rest_hold`)."""
        out = np.array(self.placed, copy=True)
        if self.held_part < 0 or not (self.hold > 0).any():
            return out
        k = self.held_part
        X = self.ride(palms)
        h = self.hold
        P0 = self.placed[:, k]
        out[:, k, :3, 3] = (1.0 - h)[:, None] * P0[:, :3, 3] + h[:, None] * X[:, :3, 3]
        out[:, k, :3, :3] = blend_rotations(P0[:, :3, :3], X[:, :3, :3], h)
        out[h >= 1.0, k] = X[h >= 1.0]
        if (
            self._clip is not None
            and self.rest_speed > 0.0
            and (rh := rest_hold(self._clip, out[:, 0], self.rest_speed, *self.rest_ramp)[0]) is not None
        ):
            out[:, :, :3, 3] += rh[:, None]
        return out
