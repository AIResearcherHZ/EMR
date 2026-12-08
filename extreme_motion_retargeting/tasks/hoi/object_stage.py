"""Stage-1 object placement, rest-hold and palm-target blending helpers for HOI retargeting.

Pure NumPy / SciPy geometric utilities (no JAX or MuJoCo imports):

* human leg length (:func:`human_leg`) for the scene scale;
* convex-hull lowest points and table/floor support heights (:func:`hull_points`,
  :func:`lowest_points`, :func:`lowest_vertices`, :func:`support_heights`, :func:`support_lift`);
* initial real-size object placement (:func:`place_object`), pose translation (:func:`moved`),
  rigid object rotation (:func:`rotated_clip`), and resting-object stabilisation (:func:`rest_hold`);
* hand-to-object proximity and smooth contact/pose blending (:func:`hand_object_distance`,
  :func:`distance_blend`, :func:`contact_blend`, :func:`smooth_poses`, :func:`blend_rotations`,
  :func:`smooth_off_contact`).
"""

from __future__ import annotations

import dataclasses
import hashlib
from collections import OrderedDict
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
from extreme_motion_retargeting.tasks.hoi.types import HOIInput, ObjectPart

_HULL_POINTS: OrderedDict[tuple[tuple[int, ...], bytes], np.ndarray] = OrderedDict()
_VERTEX_TREES: OrderedDict[tuple[tuple[int, ...], bytes], Any] = OrderedDict()
_MAX_MESH_CACHE = 64


def _vertices_key(vertices: Any) -> tuple[np.ndarray, tuple[tuple[int, ...], bytes]]:
    vc = np.ascontiguousarray(vertices, dtype=np.float64)
    digest = hashlib.blake2b(memoryview(vc).cast("B"), digest_size=16).digest()
    return vc, (vc.shape, digest)


def human_leg(body: Any) -> float:
    """Hip -> knee -> ankle length of the rest pose, mean of both legs (the evaluator's ``s`` uses it)."""
    return float(np.mean([np.linalg.norm(body.rest_point(f"{sd}_knee") - body.rest_point(f"{sd}_hip"))
                          + np.linalg.norm(body.rest_point(f"{sd}_ankle") - body.rest_point(f"{sd}_knee"))
                          for sd in ("left", "right")]))


def hull_points(part: Any) -> np.ndarray:
    """``[H, 3]`` the part's vertices that lie on its convex hull, in mesh order (computed once per
    part and kept on it). The lowest point of a posed part is one of them, so the per-frame searches
    below run over a few hundred points instead of the whole mesh (20,000-50,000 vertices)."""
    pts = part.__dict__.get("_hull_points")
    if pts is None:
        v, key = _vertices_key(part.vertices)
        pts = _HULL_POINTS.get(key)
        if pts is None:
            from scipy.spatial import ConvexHull, QhullError

            try:
                pts = v[np.sort(ConvexHull(v).vertices)]
            except (QhullError, ValueError):  # a flat or degenerate mesh: every vertex
                pts = v
            _HULL_POINTS[key] = pts
            if len(_HULL_POINTS) > _MAX_MESH_CACHE:
                _HULL_POINTS.popitem(last=False)
        else:
            _HULL_POINTS.move_to_end(key)
        part.__dict__["_hull_points"] = pts
    return pts


def lowest_points(clip: HOIInput) -> np.ndarray:
    """``[T]`` height of the object's lowest vertex (over all parts) in the human scene."""
    low = np.full(clip.num_frames, np.inf)
    for part in clip.parts:
        P = part.poses
        z = np.einsum("tj,vj->tv", P[:, 2, :3], hull_points(part)) + P[:, 2, 3, None]
        low = np.minimum(low, z.min(axis=1))
    return low


def lowest_vertices(parts: Any, poses: np.ndarray) -> np.ndarray:
    """``[T, 3]`` lowest vertex (over all parts) per frame; ``poses [T, P, 4, 4]``."""
    best = None
    for j, part in enumerate(parts):
        pts = hull_points(part)
        z = np.einsum("tj,vj->tv", poses[:, j, 2, :3], pts) + poses[:, j, 2, 3, None]  # heights only
        low = np.einsum("tij,tj->ti", poses[:, j, :3, :3], pts[np.argmin(z, axis=1)]) + poses[:, j, :3, 3]
        best = low if best is None else np.where((low[:, 2] < best[:, 2])[:, None], low, best)
    return best


def support_heights(clip: HOIInput, scene: SceneMap, xy: np.ndarray) -> np.ndarray:
    """``[T]`` support height under robot-world points ``xy [T, 2]``: the scaled table's top where the
    point is over its plate, else the floor (0)."""
    if clip.table_poses is None or clip.table_vertices is None:
        return np.zeros(len(xy))
    tab = scene.poses(clip.table_poses)
    tv = clip.table_vertices * scene.scale
    lo, hi = tv.min(0), tv.max(0)
    thin = int(np.argmin(hi - lo))
    top = (tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max()
    loc = np.einsum("tji,tj->ti", tab[:, :3, :3], np.c_[xy, np.full(len(xy), top)] - tab[:, :3, 3])
    keep = [k for k in range(3) if k != thin]
    over = np.all((loc[:, keep] >= lo[keep]) & (loc[:, keep] <= hi[keep]), axis=1)
    return np.where(over, top, 0.0)


def rest_hold(clip: HOIInput, obj_poses: np.ndarray, speed: float, ramp: int = 4, shape: str = "linear",
              merge_m: float = 0.005) -> tuple[np.ndarray | None, dict[str, Any]]:
    """``[T, 3]`` the translation that holds the robot's object still where the human's rests (its speed
    below ``speed`` m/s between two frames): on each run the object sits at the run's mean
    position, ramped in and out over ``ramp`` frames outside the run. The head placement, the clearance
    pushes and the palms' feedback otherwise move an object the human holds still.

    ``shape``: ``"linear"`` (ramp weights ``1 - k / (ramp + 1)``; the object's speed jumps at both ends of the
    ramp, a one-frame pop of up to the run's offset / (ramp + 1) per frame; two runs a few frames apart hold the
    object at their own means and it hops between them) or ``"smooth"`` (half-cosine ramp weights
    ``(1 + cos(pi k / (ramp + 1))) / 2``, so the speed changes smoothly, and runs at most ``ramp`` frames apart
    across which the human's object moved less than ``merge_m`` are held as one run)."""
    if shape not in ("linear", "smooth"):
        raise ValueError(f"rest_hold shape {shape!r}: 'linear' or 'smooth'")
    ho = clip.object_poses[:, :3, 3]
    fps = float(clip.fps)
    T = len(ho)
    v = np.linalg.norm(np.diff(ho, axis=0), axis=1) * fps
    rest = np.zeros(T, bool)
    rest[1:] |= v < speed
    rest[:-1] |= v < speed
    out = np.zeros((T, 3))
    w = np.zeros(T)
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
    n = 0
    for a, b in runs:
        n += 1
        p = obj_poses[a:b, :3, 3]
        out[a:b] = p.mean(0) - p
        w[a:b] = 1.0
        for k in range(1, ramp + 1):  # ramps: the run's end offsets fade out
            f = 1.0 - k / (ramp + 1) if shape == "linear" else 0.5 * (1.0 + np.cos(np.pi * k / (ramp + 1)))
            if a - k >= 0 and w[a - k] < f:
                out[a - k] = f * out[a]
                w[a - k] = f
            if b - 1 + k < T and w[b - 1 + k] < f:
                out[b - 1 + k] = f * out[b - 1]
                w[b - 1 + k] = f
    if n == 0:
        return None, {}
    return out, {"rest_hold_runs": n, "rest_hold_frames": int((w == 1).sum()),
                 "rest_hold_mm_max": float(1e3 * np.linalg.norm(out, axis=1).max())}


def support_lift(clip: HOIInput, scene: SceneMap, delta: np.ndarray, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T]`` the lift that keeps the object (placed by ``delta``) ``lift_margin`` above its support where
    it is below it (0 elsewhere): :func:`place_object`'s rule, after a later offset."""
    lowest = lowest_vertices(clip.parts, moved(clip.part_poses(), delta))
    lift = np.maximum(0.0, support_heights(clip, scene, lowest[:, :2]) + lift_margin - lowest[:, 2])
    lift[lift <= lift_margin + 1e-9] = 0.0
    return lift


def rotated_clip(clip: HOIInput, E: np.ndarray) -> HOIInput:
    """The clip with its (single-part, rigid) object moved by the world transforms ``E [T, 4, 4]``; the
    part's cached hulls (part frame) are kept."""
    O = E @ clip.object_poses
    part = clip.parts[0]
    new = ObjectPart(part.name, part.vertices, part.faces, E @ part.poses)
    new.__dict__.update({k: v for k, v in part.__dict__.items() if k.startswith("_")})
    return dataclasses.replace(clip, object_poses=O, parts=[new])


def place_object(clip: HOIInput, scene: SceneMap, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T, 3]`` world translation added to every part of the human's object (stage 1).

    The object's centre is mapped horizontally by the scene map and its lowest point vertically,
    so the object (real size) keeps ``s`` times the human's gap to its support; where that gap is
    negative (the human's object sinks into the table, e.g. a stapler pressed down) the object is
    lifted to ``lift_margin`` above its support (table top over the plate, else the floor)."""
    s = scene.scale
    off = np.asarray(scene.offset, dtype=np.float64)
    p = clip.object_poses[:, :3, 3]
    target = scene.points(p)
    low = lowest_points(clip)
    target[:, 2] = s * low + off[2] + (p[:, 2] - low)  # lowest point -> s L + off_z, centre above it as the human's
    delta = target - p
    lowest = lowest_vertices(clip.parts, moved(clip.part_poses(), delta))
    lift = np.maximum(0.0, support_heights(clip, scene, lowest[:, :2]) + lift_margin - lowest[:, 2])
    lift[lift <= lift_margin + 1e-9] = 0.0  # only where the object really sinks
    delta[:, 2] += lift
    return delta


def moved(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Poses ``[T, ..., 4, 4]`` translated by ``delta [T, 3]`` (rotation kept)."""
    out = np.array(T, dtype=np.float64, copy=True)
    shape = (len(delta),) + (1,) * (out.ndim - 3) + (3,)
    out[..., :3, 3] += delta.reshape(shape)
    return out


def vertex_tree(part: Any) -> Any:
    """A part's KD-tree of its vertices: kept on the part and, by vertex hash, across parts (and clips)
    with the same mesh."""
    tree = part.__dict__.get("_vertex_tree")
    raw = part.vertices
    if tree is not None and getattr(tree, "n", -1) == len(raw):
        return tree
    from scipy.spatial import cKDTree

    v, key = _vertices_key(raw)
    tree = _VERTEX_TREES.get(key)
    if tree is None:
        tree = cKDTree(v)
        _VERTEX_TREES[key] = tree
        if len(_VERTEX_TREES) > _MAX_MESH_CACHE:
            _VERTEX_TREES.popitem(last=False)
    else:
        _VERTEX_TREES.move_to_end(key)
    part.__dict__["_vertex_tree"] = tree
    return tree


def hand_object_distance(clip: HOIInput, side: str, frames: np.ndarray | None = None,
                         upper: float = np.inf) -> np.ndarray:
    """``[T]`` distance (m) from the human hand (MANO vertices) to the object's vertices (all parts).
    ``frames`` (bool ``[T]``): only those frames are measured, the others get ``inf``; ``upper``: a
    distance beyond it is returned as ``inf`` (the tree search stops early). Both leave
    :func:`distance_blend` of the result unchanged when ``upper`` is its ``far`` and the skipped
    frames do not need it."""
    V = np.asarray(clip.hands[side].vertices, dtype=np.float64)[:, ::4]  # every 4th MANO vertex
    out = np.full(len(V), np.inf)
    sel = np.arange(len(V)) if frames is None else np.flatnonzero(frames)
    if not len(sel):
        return out
    rows = np.arange(len(sel))
    for part in clip.parts:
        tree = vertex_tree(part)
        P = part.poses[sel]
        L = np.einsum("tvj,tji->tvi", V[sel] - P[:, None, :3, 3], P[:, :3, :3])
        # The per-frame minimum, exactly, from fewer tree searches: the distance to the vertices' box
        # bounds each hand vertex's distance from below; the vertex nearest the box gives an upper
        # bound ``ub`` of the frame's minimum; only vertices whose lower bound is within ``ub`` (1 nm of
        # round-off) can reach it. Those are searched in groups of similar ``ub`` with that bound (a
        # tighter bound prunes the search; a vertex beyond it is not the minimum), so every frame's
        # minimum comes from the same tree query of the same point as a search over every vertex.
        lb = np.linalg.norm(np.maximum(tree.mins - L, 0.0) + np.maximum(L - tree.maxes, 0.0), axis=2)  # [t, v]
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
    x = np.clip((np.asarray(dist) - near) / max(far - near, 1e-9), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


def smooth_poses(T: np.ndarray, sigma: float) -> np.ndarray:
    """Poses ``[T, 4, 4]`` smoothed in time: positions by a Gaussian of ``sigma`` frames, rotations
    likewise as sign-aligned quaternions (renormalised)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    if sigma <= 0:
        return np.array(T, copy=True)
    out = np.array(T, dtype=np.float64, copy=True)
    out[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], sigma, axis=0, mode="nearest")
    qt = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    for t in range(1, len(qt)):
        if qt[t] @ qt[t - 1] < 0:
            qt[t] = -qt[t]
    qt = gaussian_filter1d(qt, sigma, axis=0, mode="nearest")
    out[:, :3, :3] = Rotation.from_quat(qt / np.linalg.norm(qt, axis=1, keepdims=True)).as_matrix()
    return out


def blend_rotations(R0: np.ndarray, R1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``[T, 3, 3]``: ``R0`` rotated toward ``R1`` by the fraction ``w [T]`` (geodesic)."""
    from scipy.spatial.transform import Rotation

    rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", R0, R1)).as_rotvec() * np.asarray(w)[:, None]
    return np.einsum("tij,tjk->tik", R0, Rotation.from_rotvec(rel).as_matrix())


def smooth_off_contact(P: np.ndarray, contact: np.ndarray, ramp: int, pos_sigma: float, rot_sigma: float) -> np.ndarray:
    """Palm targets ``P [T, 4, 4]`` smoothed in time (world frame) off contact: position by ``pos_sigma``
    frames, rotation by ``rot_sigma``, blended in by ``1 - contact_blend(contact, ramp)`` so contact frames
    keep ``P``."""
    if pos_sigma <= 0 and rot_sigma <= 0:
        return P
    c = contact_blend(contact, ramp)
    out = np.array(P, dtype=np.float64, copy=True)
    if pos_sigma > 0:
        out[:, :3, 3] = c[:, None] * P[:, :3, 3] + (1 - c[:, None]) * smooth_poses(P, pos_sigma)[:, :3, 3]
    if rot_sigma > 0:
        out[:, :3, :3] = blend_rotations(P[:, :3, :3], smooth_poses(P, rot_sigma)[:, :3, :3], 1 - c)
    return out


def contact_blend(mask: np.ndarray, ramp: int) -> np.ndarray:
    """``[T]`` in [0, 1]: 1 on contact frames, a cosine ramp over ``ramp`` frames to 0 away from them."""
    mask = np.asarray(mask, dtype=bool)
    T = len(mask)
    if not mask.any():
        return np.zeros(T)
    idx = np.flatnonzero(mask)
    d = np.abs(np.arange(T)[:, None] - idx[None]).min(1).astype(np.float64)
    if ramp <= 0:
        return (d == 0).astype(np.float64)
    x = np.clip(d / (ramp + 1), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


__all__ = [
    "blend_rotations",
    "contact_blend",
    "distance_blend",
    "hand_object_distance",
    "hull_points",
    "human_leg",
    "lowest_points",
    "lowest_vertices",
    "moved",
    "place_object",
    "rest_hold",
    "rotated_clip",
    "smooth_off_contact",
    "smooth_poses",
    "support_heights",
    "support_lift",
    "vertex_tree",
]
