"""Evaluator of whole-body HOI results (one for every method; needs the optional ``eval`` extra).

Implements the HOI benchmark's metrics: eight metric groups (1 contact preservation, 2 object-centric
interaction fidelity, 3 hand shape, 4 body fidelity, 5 physical plausibility, 6 smoothness, 7 speed,
8 clip pass rate) and the per-clip gates. Thresholds, table rows (labels, pooling) and gates are read
from a config (``configs/benchmarks/hoi_metrics.json``, :func:`load_metrics_config`), not hard-coded;
``docs/benchmarks/hoi.md`` (section "Metrics") summarises every metric.

Every stored :class:`~extreme_motion_retargeting.tasks.hoi.HOIResult` is put into the robot's MuJoCo
model (:mod:`extreme_motion_retargeting.robots.hoi_robot`) by joint name and scored against its input
clip (:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`, reloaded from GRAB or ARCTIC).
Geometry: the robot's evaluation geometry (collision geoms, plus visual meshes where a link has none;
meshes as convex hulls) as surface samples (body ~3 mm apart, hands ~1.5 mm); the object as one
signed distance grid per part (1.5 mm, distances to a dense surface sampling (0.4 mm on average)
within 3 cm of the surface; inside = the part's
voxel solid, plus its cavity for open-cavity objects, as Eq. 18 scores it) at the result's part
poses; the support surface (GRAB's 5 mm table plate) as a slab under its top; the floor at z = 0.
Hand and body distances to the object are the minimum over its parts, penetration the maximum;
articulated objects also get per-part rows. Robot hands are moved into the human's scene through
the object's base part frame for the dexterous metrics (contact@k, F1, Eq. 18, hand shape, wrist
pose); the left hand into its mirrored scene. Lengths in mm unless noted, angles in deg.

Object size is real (1.0) for every method and every baseline. A result with
``object_scale`` != 1 is warned about and its human-scene rows (:func:`human_scene_rows`) are NaN:
that mapping divides the hand's offset in the object frame by the scale while the hand keeps the
robot's size, which biases them. ``allow_scaled_object=True`` keeps these (biased) values.

:func:`evaluate_result` scores one result (with its gates); :func:`summarize` pools clips;
:func:`markdown_table` writes the grouped table and the per-gate pass rates.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths

SIDES: tuple[str, ...] = ("right", "left")
FPS_DEFAULT = 30.0
SDF_VERSION = 2
SDF_PITCH = 0.0015
SDF_BAND = 0.03  # exact distances within this band of the surface
SDF_MARGIN = 0.03
BODY_SPACING = 0.003
HAND_SPACING = 0.0015
HUMAN_SEGMENTS = {"upper_arm": ("shoulder", "elbow"), "forearm": ("elbow", "wrist"), "thigh": ("hip", "knee"),
                  "shank": ("knee", "ankle")}
ROBOT_SEGMENTS = {"upper_arm": ("shoulder_roll_link", "elbow_link"), "forearm": ("elbow_link", "wrist_roll_link"),
                  "thigh": ("hip_roll_link", "knee_link"), "shank": ("knee_link", "ankle_roll_link")}
ARM_JOINT_KEYS = ("shoulder", "elbow", "wrist")


# ----------------------------------------------------------------------------- geometry
def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1.0, 1.0)))


def hull_samples(points: np.ndarray, radii: np.ndarray, spacing: float, cap: int, seed: int = 0) -> np.ndarray:
    """Surface samples of the convex hull of a geom's points (spheres: around them)."""
    import trimesh

    if np.all(radii == 0):
        hull = trimesh.convex.convex_hull(points)
    else:
        ball = trimesh.creation.icosphere(subdivisions=2)
        hull = trimesh.convex.convex_hull(
            np.concatenate([p + r * ball.vertices for p, r in zip(points, radii, strict=False)]))
    n = int(np.clip(hull.area / spacing ** 2, 16, cap))
    pts, _ = trimesh.sample.sample_surface_even(hull, n, seed=seed)
    return np.concatenate([np.asarray(pts), np.asarray(hull.vertices)])


@dataclass
class ObjectSDF:
    """Signed distance grid of an object mesh in its own frame (m; negative inside)."""

    origin: np.ndarray
    pitch: float
    grid: np.ndarray
    info: dict = field(default_factory=dict)

    def __call__(self, local: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates

        x = (np.asarray(local, dtype=np.float64) - self.origin) / self.pitch
        hi = np.asarray(self.grid.shape) - 1
        xc = np.clip(x, 0, hi)
        out = map_coordinates(self.grid, xc.T, order=1, mode="nearest")
        return out + np.linalg.norm((x - xc) * self.pitch, axis=-1)  # outside the grid: plus the way to it

    @classmethod
    def build(cls, vertices: np.ndarray, faces: np.ndarray, cavity: bool, label: str = "object",
              cache: bool = True, pocket_points: np.ndarray | None = None, pocket_seed_m: float = 6e-3,
              pocket_radius_m: float = 10e-3) -> ObjectSDF:
        """Grid over the mesh's box plus 3 cm (cached under ``<cache>/hoi/sdf``). ``cavity``: the
        inside is the cavity-filled solid; with ``pocket_points`` (``[N, 3]`` human hand vertices
        in the object frame, the union over a clip) that solid minus the pocket the hand occupies in
        the cavity (:func:`~extreme_motion_retargeting.geometry.cavity.hand_free_solid` with
        ``pocket_seed_m`` / ``pocket_radius_m``; its defaults 6 mm / 10 mm are the dexterous
        solver's solid, the evaluator passes ``open_cavity_seed_mm`` / ``open_cavity_radius_mm``
        of the metric config); ``info["pocket_cm3"]``."""
        import trimesh
        from scipy.spatial import cKDTree

        from extreme_motion_retargeting.geometry.cavity import cavity_fill, hand_free_solid, shell_solid

        pocket = cavity and pocket_points is not None
        h = hashlib.sha1(json.dumps({"v": SDF_VERSION, "pitch": SDF_PITCH, "margin": SDF_MARGIN,
                                     "cavity": bool(cavity), "pocket": bool(pocket),
                                     **({"seed": float(pocket_seed_m), "radius": float(pocket_radius_m)} if pocket else {})}
                                    ).encode())
        h.update(np.ascontiguousarray(vertices, dtype=np.float32).tobytes())
        h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
        if pocket:
            h.update(np.ascontiguousarray(pocket_points, dtype=np.float32).tobytes())
        tag = "_handfree" if pocket else ""
        path = paths.CACHE_DIR / "hoi" / "sdf" / f"{label}{tag}_{h.hexdigest()[:16]}.npz"
        if cache and path.is_file():
            with np.load(path) as d:
                info = json.loads(str(d["info"])) if "info" in d.files else {}
                return cls(d["origin"], float(d["pitch"]), d["grid"], info)
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        lo = vertices.min(0) - SDF_MARGIN
        shape = np.ceil((vertices.max(0) + SDF_MARGIN - lo) / SDF_PITCH).astype(int) + 1
        axes = [lo[k] + SDF_PITCH * np.arange(shape[k]) for k in range(3)]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        n = int(min(3_000_000, max(50_000, mesh.area / 0.0004 ** 2)))  # uniform, ~0.4 mm apart on average
        surf, _ = trimesh.sample.sample_surface(mesh, n, seed=0)
        # exact (sampled) distances within SDF_BAND of the surface; farther nodes: the band plus the
        # distance transform to the band (only "farther than the band" matters there)
        dist, _ = cKDTree(np.concatenate([np.asarray(surf), vertices])).query(nodes, distance_upper_bound=SDF_BAND)
        far = ~np.isfinite(dist)
        if far.any():
            from scipy.ndimage import distance_transform_edt

            edt = distance_transform_edt(far.reshape(tuple(shape))).reshape(-1) * SDF_PITCH
            dist[far] = SDF_BAND + edt[far]
        s_lo, shell = shell_solid(mesh, 1e-3)

        def lookup(occ: np.ndarray, org: np.ndarray, pts: np.ndarray) -> np.ndarray:
            ijk = np.rint((pts - org) / 1e-3).astype(int)
            ok = np.all((ijk >= 0) & (ijk < np.asarray(occ.shape)), axis=1)
            out = np.zeros(len(pts), dtype=bool)
            out[ok] = occ[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            return out

        in_shell = lookup(shell, s_lo, nodes)
        sdf = np.where(in_shell, -dist, dist)
        info: dict[str, Any] = {}
        if cavity:
            solid = cavity_fill(mesh, 1e-3)
            if pocket:
                solid, info = hand_free_solid(solid, mesh, np.asarray(pocket_points, np.float64),
                                              seed_m=pocket_seed_m, radius_m=pocket_radius_m)
            in_fill = lookup(solid.filled, np.asarray(solid.origin), nodes)
            depth = solid.depth(nodes)
            sdf = np.where(in_fill, -np.maximum(np.where(in_shell, dist, 0.0), depth), sdf)
        out = cls(lo, SDF_PITCH, sdf.reshape(tuple(shape)).astype(np.float32), info)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(tmp, origin=out.origin, pitch=np.asarray(out.pitch), grid=out.grid,
                                info=np.asarray(json.dumps(info)))
            os.replace(tmp, path)
        return out


def box_sdf(half: np.ndarray, local: np.ndarray) -> np.ndarray:
    q = np.abs(local) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)


# ----------------------------------------------------------------------------- robot context
@dataclass
class RobotContext:
    """The robot's evaluation model and its sample sets (built once per robot)."""

    name: str
    mj: Any  # MjRobotModel
    hand_cfg: Any  # HOIRobotConfig
    hand_robot: Any  # RobotHand (one hand; the dexterous metrics)
    samples_local: np.ndarray  # [N, 3] in geom frames
    samples_geom: np.ndarray  # [N]
    sample_kind: np.ndarray  # [N] 0 body, 1 right hand, 2 left hand, 3 head
    hand_bodies: dict[str, set[int]]
    head_geom: int | None
    palm_body: dict[str, int]
    finger_hulls: Any = None
    sample_parts: np.ndarray | None = None
    mano_parts: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def pocket_params(th: dict[str, Any]) -> dict[str, float]:
    """The open-cavity pocket from the metric config's thresholds: seed distance from the
    wall and radius (``open_cavity_seed_mm`` / ``open_cavity_radius_mm``; defaults 6 / 10 mm, the
    solver solid's), as :meth:`ObjectSDF.build` keywords."""
    return {"pocket_seed_m": 1e-3 * float(th.get("open_cavity_seed_mm", 6.0)),
            "pocket_radius_m": 1e-3 * float(th.get("open_cavity_radius_mm", 10.0))}


def build_context(robot: str = "unitree_g1_sharpa_wave", mj: Any = None) -> RobotContext:
    """The evaluator's model of ``robot`` with its surface samples. ``mj``: a built, unused
    :class:`~extreme_motion_retargeting.eval.robot_model.MjRobotModel` of the same robot to take instead
    of building one (compiling the MuJoCo model takes about half a second).

    The surface samples depend on the compiled model only and are kept in the disk cache of derived
    tables (:mod:`extreme_motion_retargeting.array_cache`, keyed by the whole compiled model and the
    sampling code); a stored set is the computed one, bit for bit."""
    import mujoco
    import torch

    from extreme_motion_retargeting.array_cache import array_key, cached_arrays
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel, geom_points
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_links

    mj = MjRobotModel(robot) if mj is None else mj
    m = mj.model
    hoi = HOIRobotConfig.load(robot)
    hand_bodies = {s: {m.body(n).id for n in hand_links(hoi, s) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
                   for s in SIDES}
    head_mesh = mj.config.evaluation.get("head_mesh", "head_link")  # G1: its torso's head_link mesh; H2: head_yaw_link
    head = [g for g in mj.eval_geoms + mj.visual_geoms if m.geom_dataid[g] >= 0
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == head_mesh]
    head_geom = head[0] if head else None

    def samples() -> dict[str, np.ndarray]:
        loc, gid, kind = [], [], []
        for g in mj.eval_geoms:
            b = int(m.geom_bodyid[g])
            side = next((k for k, s in enumerate(SIDES) if b in hand_bodies[s]), None)
            p, r = geom_points(m, g)
            pts = hull_samples(p, r, HAND_SPACING if side is not None else BODY_SPACING, 800 if side is not None else 600,
                               seed=g)
            loc.append(pts)
            gid.append(np.full(len(pts), g))
            kind.append(np.full(len(pts), 0 if side is None else 1 + side))
        if head_geom is not None and head_geom not in mj.eval_geoms:  # the head as its own (visual) mesh
            p, r = geom_points(m, head_geom)
            pts = hull_samples(p, r, BODY_SPACING, 600)
            loc.append(pts)
            gid.append(np.full(len(pts), head_geom))
            kind.append(np.full(len(pts), 3))
        return {"loc": np.concatenate(loc), "gid": np.concatenate(gid), "kind": np.concatenate(kind)}

    import scipy
    import trimesh

    from extreme_motion_retargeting.eval import robot_model as rm

    blob = np.empty(mujoco.mj_sizeModel(m), dtype=np.uint8)  # every array of the compiled model
    mujoco.mj_saveModel(m, None, blob)
    code = (samples, hull_samples, geom_points, rm.box_vertices, rm.cylinder_vertices, rm._mesh_vertices)
    key = array_key(blob, [int(g) for g in mj.eval_geoms], {s: sorted(hand_bodies[s]) for s in SIDES}, head_geom,
                    HAND_SPACING, BODY_SPACING, code, np.__version__, scipy.__version__, trimesh.__version__)
    smp = cached_arrays("hoi_context_samples", key, samples)
    hand = RobotHand.from_config(hoi.hand, dtype=torch.float64)
    ctx = RobotContext(robot, mj, hoi, hand, smp["loc"], smp["gid"], smp["kind"],
                       hand_bodies, head_geom, {s: m.body(hoi.hand_name(hoi.hand_config().palm_link, s)).id for s in SIDES})
    if head_geom is not None and head_geom in mj.eval_geoms:  # head samples: the head mesh geom's own
        ctx.sample_kind[ctx.samples_geom == head_geom] = 3
    return ctx


# ----------------------------------------------------------------------------- dexterous parts
def _finger_metrics(ctx: RobotContext) -> None:
    """Part labels of the robot hand's surface samples and MANO's vertices; finger link hulls."""
    if ctx.finger_hulls is not None:
        return
    from scipy.spatial import ConvexHull

    from extreme_motion_retargeting.human.mano import resolve_mano_path

    robot = ctx.hand_robot
    parts = ("palm", "thumb", "index", "middle", "ring", "pinky")
    names = [robot.link_names[i] for i in robot.hand_surface_link_index.cpu().numpy()]

    def part(n: str) -> int:
        # the dexterous benchmark's rule (robot_sample_parts of its optional external kinematic scorer,
        # not shipped in this repository): Unitree Dex5 Link_<finger digit><segment>R, digit 1 = thumb (RP Hand
        # finger<digit><segment>_link likewise);
        # else by name (SHARPA; Dex5's <finger>_cap_R); the pinky metacarpal is palm, as MANO's
        dex5 = re.fullmatch(r"Link_([1-5])\d[RL]", n)
        if dex5:
            return int(dex5.group(1))
        rp = re.fullmatch(r"finger([1-5])\d_link", n)  # RP Hand: finger<digit><segment>_link, digit 1 = thumb
        if rp:
            return int(rp.group(1))
        for k, f in enumerate(parts[1:], 1):
            if (f"_{f}_" in n or n.startswith(f"{f}_")) and not n.endswith("pinky_MC"):
                return k
        return 0

    ctx.sample_parts = np.array([part(n) for n in names])
    local = robot.hand_surface_local.double().numpy()
    link = robot.hand_surface_link_index.cpu().numpy()
    hulls = []
    for li in np.unique(link):
        sel = link == li
        k = int(np.bincount(ctx.sample_parts[sel]).argmax())
        if k == 0 or sel.sum() < 8:
            continue
        hull = ConvexHull(local[sel])
        c = local[sel].mean(0)
        hulls.append((int(li), hull.equations, c, float(np.linalg.norm(local[sel] - c, axis=1).max()), k))
    ctx.finger_hulls = hulls
    try:
        import smplx

        mano = smplx.MANO(model_path=str(resolve_mano_path(None)), is_rhand=True, use_pca=False)
        jp = np.array([0] + [parts.index(f) for f in ("index", "middle", "pinky", "ring", "thumb") for _ in range(3)])
        ctx.mano_parts = jp[np.argmax(mano.lbs_weights.detach().cpu().numpy(), 1)]
    except Exception as exc:  # noqa: BLE001 - F1 is skipped without MANO
        ctx.extra["mano_error"] = type(exc).__name__


def _finger_self_depth_mm(ctx: RobotContext, P: np.ndarray, S: np.ndarray) -> np.ndarray:
    T = len(S)
    out = np.zeros(T)
    sp = ctx.sample_parts
    for li, eq, c, r, k in ctx.finger_hulls:
        mask = (sp > 0) & (sp != k)
        R, o = P[:, li, :3, :3], P[:, li, :3, 3]
        x = np.einsum("tji,tnj->tni", R, S[:, mask] - o[:, None])
        near = np.linalg.norm(x - c, axis=-1) < r
        for t in np.flatnonzero(near.any(1)):
            v = x[t, near[t]] @ eq[:, :3].T + eq[:, 3]
            out[t] = max(out[t], float(-v.max(1).min()) * 1e3)
    return np.maximum(out, 0.0)


def _bodies(dex_clip: Any) -> list[Any]:
    from extreme_motion_retargeting.datasets.bodies import object_bodies

    return object_bodies(dex_clip.episode)


def _human_contact_sets(ctx: RobotContext, dex_clip: Any, tau: float) -> tuple[list[set], np.ndarray]:
    """Per frame the set of (hand part, object vertex) within ``tau`` of the MANO hand surface (the
    part of the nearest triangle), and the vertex areas (vertices of all object parts, one index
    space); method independent, cached per clip in the context."""
    import trimesh
    from scipy.spatial import cKDTree

    ep = dex_clip.episode
    key = ("f1_human", str(ep.meta.get("sequence")), bool(ep.meta.get("mirrored")), int(ep.num_frames), float(tau))
    if key in ctx.extra:
        return ctx.extra[key]
    hand = dex_clip.hand
    bodies = _bodies(dex_clip)
    area = []
    for b in bodies:
        V, F = np.asarray(b.mesh.vertices), np.asarray(b.mesh.faces)
        a = np.zeros(len(V))
        fa = trimesh.Trimesh(V, F, process=False).area_faces
        for k in range(3):
            np.add.at(a, F[:, k], fa / 3.0)
        area.append(a)
    area = np.concatenate(area)
    faces = np.asarray(hand.faces)
    lab = ctx.mano_parts[faces]
    flab = np.where(lab[:, 1] == lab[:, 2], lab[:, 1], lab[:, 0])
    edge = float(np.linalg.norm(hand.vertices[0][faces[:, 0]] - hand.vertices[0][faces[:, 1]], axis=1).max())
    sets = []
    for t in range(hand.num_frames):
        X = _object_world(bodies, t)
        hv = hand.vertices[t]
        d0, _ = cKDTree(hv).query(X, distance_upper_bound=tau + edge)
        cand = np.flatnonzero(np.isfinite(d0))
        H = set()
        if len(cand):
            _, d, tri = trimesh.proximity.closest_point(trimesh.Trimesh(hv, faces, process=False), X[cand])
            H = {(int(flab[tr]), int(v)) for v, dd, tr in zip(cand, d, tri, strict=True) if dd <= tau}
        sets.append(H)
    ctx.extra = {k: v for k, v in ctx.extra.items() if not (isinstance(k, tuple) and k[0] == "f1_human")}
    ctx.extra[key] = (sets, area)
    return sets, area


def _object_world(bodies: list[Any], t: int) -> np.ndarray:
    return np.concatenate([np.asarray(b.mesh.vertices) @ b.poses[t, :3, :3].T + b.poses[t, :3, 3] for b in bodies])


def _contact_f1(ctx: RobotContext, dex_clip: Any, S: np.ndarray, tau: float) -> float | None:
    """Location-aware contact F1 at ``tau`` of one hand (its own scene); robot samples ``S[T, N, 3]``."""
    from scipy.spatial import cKDTree

    if ctx.mano_parts is None:
        return None
    sets, area = _human_contact_sets(ctx, dex_clip, tau)
    bodies = _bodies(dex_clip)
    tp = fp = fn = 0.0
    sp = ctx.sample_parts
    for t in range(len(S)):
        X = _object_world(bodies, t)
        lo, hi = S[t].min(0) - tau, S[t].max(0) + tau
        cand = np.flatnonzero(np.all((X >= lo) & (X <= hi), 1))
        B = set()
        for k in range(6) if len(cand) else ():
            pts = S[t, sp == k]
            if not len(pts):
                continue
            dk = cKDTree(pts).query(X[cand], distance_upper_bound=tau)[0]
            B |= {(k, int(v)) for v in cand[np.isfinite(dk)]}
        H = sets[t]
        tp += sum(area[v] for _, v in H & B)
        fp += sum(area[v] for _, v in B - H)
        fn += sum(area[v] for _, v in H - B)
    if tp + fn == 0:
        return None
    return float(2 * tp / max(2 * tp + fp + fn, 1e-18))


# ----------------------------------------------------------------------------- hand shape (21 keypoints)
TIPS = (4, 8, 12, 16, 20)
FINGER_BASES = (1, 5, 9, 13, 17)


def _palm_frames(kp: np.ndarray) -> np.ndarray:
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import palm_frame

    return np.stack([palm_frame(k) for k in kp])


def hand_shape_errors(kr: np.ndarray, kh: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame E_dir (deg), E_key (% palm length), E_dist (mm), palm orientation error (deg) and
    MCP-centroid distance (mm) of robot keypoints ``kr`` vs human ``kh`` (``[T, 21, 3]``, one scene),
    the dexterous benchmark's hand-shape definitions (Teleopit E_dir / E_key / E_dist)."""
    Rr, Rh = _palm_frames(kr), _palm_frames(kh)

    def feats(kp: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rays = np.einsum("tji,tkj->tki", R, kp[:, list(TIPS)] - kp[:, list(FINGER_BASES)])
        rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
        L = np.linalg.norm(kp[:, 9] - kp[:, 0], axis=-1)
        key = np.einsum("tji,tkj->tki", R, kp[:, list(TIPS)] - kp[:, :1]) / L[:, None, None]
        pinch = np.linalg.norm(kp[:, list(TIPS[1:])] - kp[:, TIPS[:1]], axis=-1)
        return rays, key, pinch

    ar, kr_, pr = feats(kr, Rr)
    ah, kh_, ph = feats(kh, Rh)
    dirs = np.degrees(np.arccos(np.clip(np.sum(ar * ah, -1), -1, 1))).mean(1)
    key = 100.0 * np.linalg.norm(kr_ - kh_, axis=-1).mean(1)
    dist = 1e3 * np.abs(pr - ph).mean(1)
    rel = np.einsum("tji,tjk->tik", Rr, Rh)
    rot = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    mcp = 1e3 * np.linalg.norm(kr[:, [5, 9, 13, 17]].mean(1) - kh[:, [5, 9, 13, 17]].mean(1), axis=-1)
    return {"e_dir": dirs, "e_key": key, "e_dist": dist, "rot": rot, "pos": mcp}


# ----------------------------------------------------------------------------- config
METRICS_CONFIG = "benchmarks/hoi_metrics.json"


def load_metrics_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The metric groups, thresholds and gates (``configs/benchmarks/hoi_metrics.json`` by default)."""
    p = Path(path or METRICS_CONFIG)
    return json.loads((p if p.is_absolute() or p.exists() else paths.CONFIG_DIR / p).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- evaluation
def _dexterous_metrics(hand: Any, q: np.ndarray, dex: Any, pad_finger: list, deltas: list, S: np.ndarray,
                       sdfs: list, part_poses: np.ndarray, mirrored: bool,
                       contact_pen: list | tuple = (), free_solid: Any = None) -> dict[str, Any]:
    """EMR's dexterous contact rates (App. G Eq. 15) of a floating-hand trajectory against the clip's
    anchors, and Eq. 18 on the anchor frames. For a rigid object (GRAB) this is the dexterous
    evaluation as it is. For an articulated object (ARCTIC's open part meshes) the dexterous Eq. 18
    builds a winding-number grid per mesh (8.6 GB for an ARCTIC part), so Eq. 15, which needs no object, runs without one and
    Eq. 18 (depth of the hand's surface samples ``S`` inside the object) comes from the evaluator's
    per-part distance grids (``sdfs`` at the human's ``part_poses``; ``S`` of a left hand is in its
    mirrored scene; no cavity fill)."""
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.eval.bench import evaluate_clip
    from extreme_motion_retargeting.eval.metrics import evaluate_trajectory

    exact = len(object_bodies(dex.episode)) == 1
    # a rigid object (GRAB; ~2 GB per process measured): the dexterous evaluation as it is, its Eq. 18
    # included; articulated objects (ARCTIC's large open part meshes): contact rates without the object,
    # Eq. 18 from the grids
    cm = evaluate_clip(hand, q, dex) if exact else evaluate_trajectory(hand, q, dex.anchors, name=dex.name)
    n = int(cm.num_anchor_frames)
    out: dict[str, Any] = {"anchor_frames": n, "eq18_source": "dexterous" if exact else "grid"}
    for dc in deltas:
        out[f"contact{dc}"] = (100.0 * cm.with_delta_c(dc / 1000.0, pad_finger).summary()["n_established"] / n
                               if n else None)
    W = S @ MIRROR_X if mirrored else S
    if contact_pen and n:
        out.update(_contact_pen(hand, cm, dex, S, W, sdfs, part_poses, exact, contact_pen, free_solid))
    if exact:
        eq18 = cm.summary().get("pen_mm_median")
        out["eq18_median"] = None if eq18 is None or not np.isfinite(eq18) else float(eq18)
        return out
    act = np.asarray(dex.anchors.active, bool).any(1)
    pen = np.zeros(len(S))
    for j, sdf in enumerate(sdfs):
        for t in np.flatnonzero(act):
            P = part_poses[t, j]
            pen[t] = max(pen[t], -float(sdf((W[t] - P[:3, 3]) @ P[:3, :3]).min()))
    out["eq18_median"] = 1e3 * float(np.median(np.maximum(pen[act], 0.0))) if act.any() else None
    return out


def _contact_pen(hand: Any, cm: Any, dex: Any, S: np.ndarray, W: np.ndarray, sdfs: list, part_poses: np.ndarray,
                 exact: bool, pairs: list | tuple, free_solid: Any = None) -> dict[str, Any]:
    """Contact@M/PN of the dexterous task (the dexterous benchmark's Contact@M/PN definition):
    per anchor-frame, established = (inside OR gap <= M mm) AND the nearest pad sample is palmar (the
    grouped Eq. 15) AND the Eq. 18 depth of ALL surface samples of the anchor's assigned pad link at
    that frame is <= N mm. Depth on a rigid object: the dexterous ``penetration_per_frame`` against the
    true mesh, max'ed with the clip's cavity-filled solid; on an articulated object: the evaluator's
    per-part grids (no cavity fill; the dexterous union-of-bodies depth needs ~8 GB on ARCTIC).
    Returns the counts (``n_est_<M>_<N>``) and rates; pooled over anchor-frames like the dexterous table.
    ``free_solid`` (an open object, the open-cavity rule): the depth max'es the mesh's with that solid (the
    filled solid minus the human hand's pocket) instead, and the clip's filled solid gives the
    ``_filled`` rows."""
    from extreme_motion_retargeting.eval.metrics import penetration_per_frame
    from extreme_motion_retargeting.geometry.cavity import penetration_solid_per_frame

    r = cm.records
    fr_, pad = np.asarray(r.frame), np.asarray(r.pad)
    link_of_sample = hand.hand_surface_link_index.cpu().numpy()
    pad_link = hand.pad_link_index.cpu().numpy()
    ep = dex.episode
    depth = np.zeros(len(fr_))
    depth_filled = np.zeros(len(fr_))
    for f in np.unique(pad):
        sel = np.flatnonzero(pad == f)
        frames = np.unique(fr_[sel])
        samples = np.flatnonzero(link_of_sample == pad_link[f])
        if exact:
            poses = np.asarray(ep.object_poses)[frames]
            pts = S[frames][:, samples]
            d = penetration_per_frame(pts, ep.object_mesh, poses) * 1e3
            d_mesh = d
            if dex.penetration_solid is not None:
                d = np.maximum(d_mesh, penetration_solid_per_frame(pts, dex.penetration_solid, poses) * 1e3)
            if free_solid is not None:
                depth_filled[sel] = d[np.searchsorted(frames, fr_[sel])]
                d = np.maximum(d_mesh, penetration_solid_per_frame(pts, free_solid, poses) * 1e3)
        else:
            d = np.zeros(len(frames))
            for k, t in enumerate(frames):
                for j, sdf in enumerate(sdfs):
                    P = part_poses[t, j]
                    d[k] = max(d[k], -1e3 * float(sdf((W[t, samples] - P[:3, 3]) @ P[:3, :3]).min()))
            d = np.maximum(d, 0.0)
        depth[sel] = d[np.searchsorted(frames, fr_[sel])]
    near = (np.asarray(r.inside, bool), np.asarray(r.gap_mm), np.asarray(r.nearest_sample_palmar, bool))
    if free_solid is None:
        depth_filled = depth
    out: dict[str, Any] = {}
    for m_mm, n_mm in pairs:
        for suffix, dd in (("", depth), ("_filled", depth_filled)):
            est = (near[0] | (near[1] <= m_mm)) & near[2] & (dd <= n_mm)
            out[f"n_est_{m_mm}_{n_mm}{suffix}"] = int(est.sum())
            out[f"contact{m_mm}_p{n_mm}{suffix}"] = 100.0 * float(est.mean())
    return out


def _pct(x: np.ndarray) -> float | None:
    return None if len(x) == 0 else 100.0 * float(np.mean(x))


def _free_frames(contact: np.ndarray, margin: int) -> np.ndarray:
    """Frames with no contact frame within ``margin`` frames."""
    c = np.asarray(contact, bool)
    near = c.copy()
    for k in range(1, margin + 1):
        near[k:] |= c[:-k]
        near[:-k] |= c[k:]
    return ~near


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    rel = np.einsum("...ji,...jk->...ik", Ra, Rb)
    return np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def _heading(R: np.ndarray, forward: int = 0) -> np.ndarray:
    """``[T, 3, 3]`` yaw-only frames (x forward, z up) from the ``forward`` axis of ``R`` (robot
    links: x; SMPL-X joints: z)."""
    x = R[:, :, forward].copy()
    x[:, 2] = 0.0
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    out = np.zeros_like(R)
    out[:, :, 0] = x
    out[:, :, 1] = np.stack([-x[:, 1], x[:, 0], np.zeros(len(x))], 1)
    out[:, 2, 2] = 1.0
    return out


OBJECT_SCALE_TOL = 1e-6


def human_scene_rows(th: dict[str, Any]) -> list[str]:
    """The rows that map the robot hand into the human's scene through the object frame (dividing its
    offset by ``object_scale``) and so are biased at an object scale != 1; :func:`evaluate_result` sets
    them to NaN on such a result. Per side and pooled (``hands_``): Contact@M/PN (``contact<M>_p<N>``,
    ``_filled``) and their counts (``n_est_<M>_<N>``, per side), the Eq. 15 contact rates
    (``contact<delta>``), contact F1 (``f1_5``), the Eq. 18 depth on the anchor frames
    (``eq18_median``), the wrist (MCP-centroid) distance to the human's (``wrist_pos_obj``, per side
    ``_max`` and ``_worst_frame``), the palm height over the human's object (``palm_height_median``,
    ``palm_height_absdiff_median``) and the palm offset to the floating-hand solve
    (``palm_pos_vs_floating_contact`` / ``_near``, per side ``_contact_max``). Rotations, hand shape,
    finger self-penetration and anchor counts are scale-free and kept; the robot-scene rows
    (within / near / hover / false contact, hand-object penetration, overlap, object, body,
    smoothness, speed) never use that mapping and are kept."""
    pairs = [tuple(x) for x in th.get("contact_pen_mm", [])]
    pooled = ([f"contact{m}_p{n}{x}" for m, n in pairs for x in ("", "_filled")]
              + [f"contact{dc}" for dc in th.get("contact_delta_mm", [])]
              + ["f1_5", "eq18_median", "wrist_pos_obj", "palm_height_median", "palm_height_absdiff_median",
                 "palm_pos_vs_floating_contact", "palm_pos_vs_floating_near"])
    side = [f"n_est_{m}_{n}{x}" for m, n in pairs for x in ("", "_filled")] + [
        "wrist_pos_obj_max", "wrist_pos_obj_worst_frame", "palm_pos_vs_floating_contact_max"]
    return ([f"{s}_{k}" for s in SIDES for k in pooled + side] + [f"hands_{k}" for k in pooled])


def guard_object_scale(out: dict[str, Any], th: dict[str, Any], clip: str, scale: float,
                       allow: bool = False) -> dict[str, Any]:
    """Object-size guard of one metric row ``out`` (in place): nothing at ``scale`` == 1 (within
    :data:`OBJECT_SCALE_TOL`); otherwise a warning, ``object_scale_not_1`` = True and, unless
    ``allow``, NaN in every :func:`human_scene_rows` row the row holds (``_worst_frame``: None)."""
    if abs(float(scale) - 1.0) <= OBJECT_SCALE_TOL:
        return out
    out["object_scale_not_1"] = True
    rows = [k for k in human_scene_rows(th) if k in out]
    if allow:
        warnings.warn(f"{clip}: object_scale {scale:g} != 1; the human-scene rows (Contact@, F1, Eq. 18, wrist / "
                      "palm offsets) are kept as asked and are biased (docs/benchmarks/hoi.md: object size is real)",
                      stacklevel=3)
        return out
    warnings.warn(f"{clip}: object_scale {scale:g} != 1; {len(rows)} human-scene rows (Contact@, F1, Eq. 18, "
                  "wrist / palm offsets) set to NaN (docs/benchmarks/hoi.md: object size is real; "
                  "allow_scaled_object keeps them)", stacklevel=3)
    for k in rows:
        out[k] = None if k.endswith("_worst_frame") else float("nan")
    return out


def human_scale(clip: Any, ctx: RobotContext) -> float:
    """s = robot leg / human leg (hip -> knee -> ankle; the method-independent map of the metric spec)."""
    body = clip.body
    leg_h = np.mean([np.linalg.norm(body.rest_point(f"{sd}_knee") - body.rest_point(f"{sd}_hip"))
                     + np.linalg.norm(body.rest_point(f"{sd}_ankle") - body.rest_point(f"{sd}_knee"))
                     for sd in ("left", "right")])
    if "robot_leg" not in ctx.extra:
        kp = ctx.mj.zero_pose_keypoints()
        ctx.extra["robot_leg"] = float(np.mean([np.linalg.norm(kp[f"{k}_knee"] - kp[f"{k}_hip"])
                                                + np.linalg.norm(kp[f"{k}_ankle"] - kp[f"{k}_knee"]) for k in "lr"]))
    return ctx.extra["robot_leg"] / float(leg_h)


def _build_eval_sdfs(clip: Any, clip_parts: list[Any], th: dict[str, Any]
                     ) -> tuple[list[ObjectSDF], dict[str, list[ObjectSDF]], dict[str, float], bool, bool, dict[str, float]]:
    """Object SDFs per part, plus per-hand pocket-carved SDFs when ``open_cavity_depth == "hand_free"``."""
    open_cavity = bool(clip.meta.get("object_open_cavity", False))
    sdfs = [ObjectSDF.build(p.vertices, p.faces, open_cavity,
                            label=f"{clip.meta.get('object', 'object')}_{p.name}") for p in clip_parts]
    hand_free = open_cavity and th.get("open_cavity_depth", "filled") == "hand_free"
    pocket_kw = pocket_params(th)
    hand_sdfs = {s: sdfs for s in SIDES}
    pocket_cm3: dict[str, float] = {}
    if hand_free:
        Pc = clip.part_poses()
        for s in SIDES:
            V = np.asarray(clip.hands[s].vertices, np.float64)
            hand_sdfs[s] = [ObjectSDF.build(
                p.vertices, p.faces, True, label=f"{clip.meta.get('object', 'object')}_{p.name}_{s}",
                pocket_points=np.einsum("tvi,tij->tvj", V - Pc[:, j, None, :3, 3], Pc[:, j, :3, :3]).reshape(-1, 3),
                **pocket_kw)
                for j, p in enumerate(clip_parts)]
            pocket_cm3[s] = float(sum(g.info.get("pocket_cm3", 0.0) for g in hand_sdfs[s]))
    return sdfs, hand_sdfs, pocket_cm3, hand_free, open_cavity, pocket_kw


def _build_table_slab(result: Any, clip: Any, th: dict[str, Any]
                      ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None]:
    """Table slab box parameters ``(tab_poses, t_center, t_half, top_z)`` or all ``None`` without a table."""
    tab = result.table_poses
    if tab is None or clip.table_vertices is None:
        return None, None, None, None
    tv = clip.table_vertices * float(result.table_scale)
    t_lo, t_hi = tv.min(0), tv.max(0)
    t_half, t_center = 0.5 * (t_hi - t_lo), 0.5 * (t_hi + t_lo)
    k = int(np.argmin(t_half))  # GRAB's table is a 5 mm plate: a slab under its top
    down = -np.sign(tab[0, 2, k]) or -1.0
    t_center, t_half = t_center.copy(), t_half.copy()
    t_center[k] += down * 0.5 * float(th["table_slab_m"])
    t_half[k] += 0.5 * float(th["table_slab_m"])
    top_z = float((tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max())
    return tab, t_center, t_half, top_z


def _eval_mj_frames(q: np.ndarray, Pr: np.ndarray, s_obj: float, sdfs: list[ObjectSDF],
                    hand_sdfs: dict[str, list[ObjectSDF]], tab: np.ndarray | None,
                    t_center: np.ndarray | None, t_half: np.ndarray | None, ctx: RobotContext) -> dict[str, Any]:
    """Per-frame MuJoCo kinematics, SDF queries and collision scan over ``T`` frames."""
    import mujoco

    mj, m = ctx.mj, ctx.mj.model
    d = mj.data
    T, P = len(q), len(sdfs)
    kind, gid, loc = ctx.sample_kind, ctx.samples_geom, ctx.samples_local
    hand_min = np.full((T, 2, P), np.inf)
    hand_min_filled = np.full((T, 2, P), np.inf)
    hand_tab = np.zeros((T, 2))
    body_obj = np.zeros(T)
    body_tab = np.zeros(T)
    head_pen = np.zeros(T)
    head_min = np.full(T, np.inf)  # robot head surface to the object (m, signed)
    floor = np.zeros(T)
    pen_cls = {c: np.zeros(T) for c in ("body", "hand_body", "hand_hand")}
    self_pairs: dict[str, int] = {}
    links = {k: np.zeros((T, 2, 3)) for k in ("shoulder_roll_link", "elbow_link", "wrist_roll_link", "hip_roll_link",
                                              "knee_link", "ankle_roll_link")}
    lid = {k: [m.body(f"{sd}_{k}").id for sd in ("left", "right")] for k in links}
    torso_R = np.zeros((T, 3, 3))
    pelvis_R = np.zeros((T, 3, 3))
    head = np.zeros((T, 3))
    palm = {s: np.zeros((T, 4, 4)) for s in SIDES}
    foot_low = np.zeros((T, 2))
    foot_bodies = [m.body(b).id for b in mj.foot_links]
    foot_mask = [np.isin(m.geom_bodyid[gid], [b]) & (kind == 0) for b in foot_bodies]
    hand_of_body = {b: s for s in SIDES for b in ctx.hand_bodies[s]}
    # the torso link (G1 / H2: torso_link; the robot config's evaluation.torso_link, RP1: waist_yaw_link)
    torso, pelvis = m.body(mj.config.evaluation.get("torso_link", "torso_link")).id, m.body(mj.config.root_link).id
    for t in range(T):
        mj.set_qpos(q[t, :3], q[t, 3:7], q[t, 7:])
        X = np.einsum("nij,nj->ni", d.geom_xmat[gid].reshape(-1, 3, 3), loc) + d.geom_xpos[gid]
        floor[t] = max(0.0, -float(X[:, 2].min()))
        for j in range(P):
            L = (X - Pr[t, j, :3, 3]) @ Pr[t, j, :3, :3] / s_obj
            sd = sdfs[j](L) * s_obj
            for k, s in enumerate(SIDES):
                hand_min_filled[t, k, j] = float(sd[kind == 1 + k].min())
                hand_min[t, k, j] = (hand_min_filled[t, k, j] if hand_sdfs[s] is sdfs else
                                     float(hand_sdfs[s][j](L[kind == 1 + k]).min() * s_obj))
            body_obj[t] = max(body_obj[t], -float(sd[(kind == 0) | (kind == 3)].min()))  # the head included
            if (kind == 3).any():
                head_pen[t] = max(head_pen[t], -float(sd[kind == 3].min()))
                head_min[t] = min(head_min[t], float(sd[kind == 3].min()))
        if tab is not None:
            lt = (X - tab[t, :3, 3]) @ tab[t, :3, :3] - t_center
            bs = box_sdf(t_half, lt)
            body_tab[t] = max(0.0, -float(bs[(kind == 0) | (kind == 3)].min()))
            for k in range(2):
                hand_tab[t, k] = max(0.0, -float(bs[kind == 1 + k].min()))
        for k in range(2):
            foot_low[t, k] = float(X[foot_mask[k], 2].min())
        for kk in links:
            links[kk][t] = d.xpos[lid[kk]]
        torso_R[t] = d.xmat[torso].reshape(3, 3)
        pelvis_R[t] = d.xmat[pelvis].reshape(3, 3)
        if ctx.head_geom is not None:
            head[t] = d.geom_xpos[ctx.head_geom]
        for s in SIDES:
            b = ctx.palm_body[s]
            palm[s][t, :3, :3] = d.xmat[b].reshape(3, 3)
            palm[s][t, :3, 3] = d.xpos[b]
            palm[s][t, 3, 3] = 1.0
        mujoco.mj_collision(m, d)
        seen = set()
        for c in d.contact[:d.ncon]:
            if c.dist >= 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in mj.floor_geoms or g2 in mj.floor_geoms or g1 not in mj.eval_geoms or g2 not in mj.eval_geoms:
                continue
            b1, b2 = sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))
            if (b1, b2) in mj.excluded_body_pairs:
                continue
            h1, h2 = hand_of_body.get(b1), hand_of_body.get(b2)
            if h1 is not None and h1 == h2:
                continue  # within one hand: finger self-penetration
            cls = "body" if h1 is None and h2 is None else "hand_hand" if (h1 and h2) else "hand_body"
            pen_cls[cls][t] = max(pen_cls[cls][t], -c.dist)
            seen.add(f"{m.body(b1).name}|{m.body(b2).name}")
        for key in seen:
            self_pairs[key] = self_pairs.get(key, 0) + 1
    return {
        "hand_min": hand_min, "hand_min_filled": hand_min_filled, "hand_tab": hand_tab,
        "body_obj": body_obj, "body_tab": body_tab, "head_pen": head_pen, "head_min": head_min,
        "floor": floor, "pen_cls": pen_cls, "self_pairs": self_pairs, "links": links,
        "torso_R": torso_R, "pelvis_R": pelvis_R, "head": head, "palm": palm, "foot_low": foot_low,
    }


def _eval_contact_and_penetration(out: dict[str, Any], clip: Any, clip_parts: list[Any], fr: np.ndarray,
                                  th: dict[str, Any], sdfs: list[ObjectSDF], hand_free: bool, open_cavity: bool,
                                  pocket_cm3: dict[str, float], mj_res: dict[str, Any]
                                  ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Group 1 proximity/contact/near/far/hover metrics and Group 5 hand-object penetration rows."""
    T, P = len(fr), len(clip_parts)
    hand_min, hand_min_filled, hand_tab = mj_res["hand_min"], mj_res["hand_min_filled"], mj_res["hand_tab"]
    hm_all = hand_min_filled.min(2)  # [T, 2] over parts (distances: the fully filled solid)
    cf = {s: np.asarray(clip.contact_frames[s], dtype=bool)[fr] for s in SIDES}
    free = {s: _free_frames(np.asarray(clip.contact_frames[s], bool), int(th["free_margin_frames"]))[fr] for s in SIDES}
    pooled: dict[int, list] = {mm: [] for mm in th["within_mm"]}
    false_c = []
    for k, s in enumerate(SIDES):
        out[f"{s}_contact_frames"] = int(cf[s].sum())
        out[f"{s}_free_frames"] = int(free[s].sum())
        for mm in th["within_mm"]:
            w = hm_all[cf[s], k] < mm / 1000.0
            pooled[mm].append(w)
            out[f"{s}_within{mm}"] = _pct(w)
        fc = hm_all[free[s], k] < float(th["false_contact_mm"]) / 1000.0
        false_c.append(fc)
        out[f"{s}_false_contact"] = _pct(fc)
        for j, part in enumerate(clip_parts):
            if P > 1:
                out[f"{s}_part_{part.name}_obj_max"] = float(1e3 * max(0.0, -hand_min[:, k, j].min()))
                out[f"{s}_part_{part.name}_gap_contact_median"] = (
                    1e3 * float(np.median(np.maximum(hand_min[cf[s], k, j], 0))) if cf[s].any() else None)
    # near / far frames by the human hand's own distance to the object (the same grids, deepest over parts)
    Ph = clip.part_poses()[fr]
    h_dist = np.full((T, 2), np.inf)
    for k, s in enumerate(SIDES):
        Vh = np.asarray(clip.hands[s].vertices, np.float64)[fr]
        for j in range(P):
            L = np.einsum("tvi,tij->tvj", Vh - Ph[:, j, None, :3, 3], Ph[:, j, :3, :3])
            h_dist[:, k] = np.minimum(h_dist[:, k], sdfs[j](L.reshape(-1, 3)).reshape(L.shape[:2]).min(1))
    near_m, far_m = 1e-3 * float(th.get("near_mm", 10)), 1e-3 * float(th.get("far_mm", 30))
    far_fc_m = 1e-3 * float(th.get("far_false_contact_mm", 5))
    near = {s: h_dist[:, k] < near_m for k, s in enumerate(SIDES)}
    near_w, far_fc = [], []
    for k, s in enumerate(SIDES):
        nr, fa = near[s], h_dist[:, k] > far_m
        out[f"{s}_near_frames"], out[f"{s}_near_no_anchor_frames"] = int(nr.sum()), int((nr & ~cf[s]).sum())
        w = hm_all[nr, k] < near_m
        near_w.append(w)
        out[f"{s}_near_within10"] = _pct(w)
        f_ = hm_all[fa, k] < far_fc_m
        far_fc.append(f_)
        out[f"{s}_far_frames"], out[f"{s}_far_false_contact_frames"] = int(fa.sum()), int(f_.sum())
        out[f"{s}_far_false_contact"] = _pct(f_)
    out["hands_near_frames"] = int(sum(out[f"{s}_near_frames"] for s in SIDES))
    out["hands_near_no_anchor_frames"] = int(sum(out[f"{s}_near_no_anchor_frames"] for s in SIDES))
    out["hands_near_within10"] = _pct(np.concatenate(near_w))
    out["hands_far_frames"] = int(sum(out[f"{s}_far_frames"] for s in SIDES))
    out["hands_far_false_contact_frames"] = int(sum(out[f"{s}_far_false_contact_frames"] for s in SIDES))
    out["hands_far_false_contact"] = _pct(np.concatenate(far_fc))
    hover_m = 1e-3 * float(th.get("hover_mm", 30))
    run_lim = int(th.get("hover_run_frames", 5))
    fa_min = int(th.get("far_false_contact_min_frames", 20))
    for k, s in enumerate(SIDES):
        nr, dist = near[s], hm_all[:, k]
        runs = _runs(nr & (dist > hover_m))
        out[f"{s}_near_hover_run_max"] = max((b - a for a, b in runs), default=0)
        out[f"{s}_hover_break_list"] = [t for a, b in runs if b - a > run_lim for t in range(a, b)]
        if nr.any():
            w = int(np.flatnonzero(nr)[np.argmax(dist[nr])])
            out[f"{s}_near_dist_max"], out[f"{s}_near_dist_worst_frame"] = 1e3 * float(dist[w]), w
        else:
            out[f"{s}_near_dist_max"], out[f"{s}_near_dist_worst_frame"] = None, None
    out["hands_near_hover_run_max"] = max(out[f"{s}_near_hover_run_max"] for s in SIDES)
    nd = [out[f"{s}_near_dist_max"] for s in SIDES if out[f"{s}_near_dist_max"] is not None]
    out["hands_near_dist_max"] = max(nd) if nd else None
    nw = [out[f"{s}_near_within10"] for s in SIDES if out[f"{s}_near_frames"] > 0]
    out["gate_near_within10_min"] = min(nw) if nw else None
    ff = [out[f"{s}_far_false_contact"] for s in SIDES if out[f"{s}_far_frames"] >= fa_min]
    out["gate_far_false_contact_max"] = max(ff) if ff else None
    for mm in th["within_mm"]:
        out[f"hands_within{mm}"] = _pct(np.concatenate(pooled[mm]))
    out["hands_contact_frames"] = int(sum(cf[s].sum() for s in SIDES))
    out["hands_free_frames"] = int(sum(free[s].sum() for s in SIDES))
    out["hands_false_contact"] = _pct(np.concatenate(false_c))
    both = cf["right"] & cf["left"]
    out["bimanual_frames"] = int(both.sum())
    sync = float(th["bimanual_sync_mm"]) / 1000.0
    out["bimanual_sync"] = _pct((hm_all[both, 0] < sync) & (hm_all[both, 1] < sync)) if both.any() else None
    within_hands = [out[f"{s}_within10"] for s in SIDES if out[f"{s}_contact_frames"] > 0]
    out["gate_within10_min"] = min(within_hands) if within_hands else None
    lo_mm, mid_mm, hi_mm = th["hand_pen_frames_mm"]
    out["open_cavity_depth"] = "hand_free" if hand_free else ("filled" if open_cavity else "mesh")
    for s in SIDES:
        out[f"{s}_pocket_cm3"] = pocket_cm3.get(s)
    for suffix, hmin in (("", hand_min), ("_filled", hand_min_filled)):
        hp = 1e3 * np.maximum(0.0, -hmin.min(2))  # [T, 2]
        frame_max = hp.max(1)
        for k, s in enumerate(SIDES):
            out[f"{s}_hand_obj_max{suffix}"] = float(hp[:, k].max())
            out[f"{s}_hand_obj_p99{suffix}"] = float(np.percentile(hp[:, k], 99))
            out[f"{s}_hand_obj_frames_gt{mid_mm}{suffix}"] = int((hp[:, k] > mid_mm).sum())
            out[f"{s}_hand_obj_gt{mid_mm}_list{suffix}"] = np.flatnonzero(hp[:, k] > mid_mm).tolist()
            out[f"{s}_hand_obj_worst_frame{suffix}"] = int(np.argmax(hp[:, k]))
        out[f"hands_obj_max{suffix}"] = float(frame_max.max())
        out[f"hands_obj_max_median{suffix}"] = float(np.median(frame_max))
        out[f"hands_obj_p99{suffix}"] = float(np.percentile(frame_max, 99))
        out[f"hands_obj_frames_gt5{suffix}"] = int((frame_max > mid_mm).sum())
        if suffix == "":
            c_lo, c_mid, c_hi = (float(x) for x in th.get("hand_obj_class_mm", [4, 5, 7]))
            mx, n5 = float(frame_max.max()), int((frame_max > c_mid).sum())
            cls = ("margin" if mx <= c_lo else "marginal_pass" if mx <= c_mid else
                   "marginal_fail" if n5 <= int(th.get("hand_obj_marginal_frames", 3)) and mx <= c_hi else "fail")
            out["hand_obj_class"] = cls
            for c in ("margin", "marginal_pass", "marginal_fail", "fail"):
                out[f"hand_obj_class_{c}"] = int(cls == c)
        for mm in (lo_mm, mid_mm, hi_mm):
            out[f"hands_obj_pct_gt{mm}{suffix}"] = 100.0 * float(np.mean(frame_max > mm))
    for k, s in enumerate(SIDES):
        out[f"{s}_hand_table_max"] = float(1e3 * hand_tab[:, k].max())
    return cf, free, near


def _eval_dexterous_hands(out: dict[str, Any], result: Any, clip: Any, ctx: RobotContext, fr: np.ndarray,
                          O: np.ndarray, Pr: np.ndarray, s_obj: float, palm: dict[str, np.ndarray],
                          sdfs: list[ObjectSDF], hand_free: bool, pocket_kw: dict[str, float],
                          th: dict[str, Any], cf: dict[str, np.ndarray], free: dict[str, np.ndarray],
                          near: dict[str, np.ndarray], floating_ref: dict[str, np.ndarray] | None, f1: bool) -> None:
    """Dexterous contact, Contact@M/PN, F1, finger self-penetration, hand-shape and palm-vs-floating rows."""
    import torch

    from extreme_motion_retargeting.eval.metrics import pad_finger_labels
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
    from extreme_motion_retargeting.tasks.hoi.scene import floating_q, invert, mirror_pose, palm_from_floating

    T, P = len(fr), len(sdfs)
    Ph = clip.part_poses()[fr]
    _finger_metrics(ctx)
    hoi, hand = ctx.hand_cfg, ctx.hand_robot
    hand_names = list(hand.joint_names)
    kmap = KEYPOINT_MAPS.get(hoi.hand)
    kp_link = None if kmap is None else [hand.link_index[n] for n in kmap.links]
    ok_frames = len(fr) == clip.num_frames and np.array_equal(fr, np.arange(clip.num_frames))
    pad_finger = pad_finger_labels(hand)
    for s in SIDES:
        if not ok_frames:
            break
        dex = clip.dexterous[s]
        rel = invert(O) @ palm[s]
        rel[:, :3, 3] /= s_obj
        Th = clip.object_poses @ rel
        kh = clip.hands[s].keypoints
        if s == "left":
            Th = mirror_pose(Th, hoi.hand_mirror)
            kh = dex.hand.keypoints
        theta = result.joints([hoi.hand_name(n, s) for n in hand_names])
        qh = floating_q(Th, theta)
        with torch.no_grad():
            Pt = hand.link_poses(torch.as_tensor(qh, dtype=hand.dtype))
            S = hand.hand_surface_world(Pt).double().numpy()
            Pt = Pt.double().numpy()
        pen_pairs = [tuple(x) for x in th.get("contact_pen_mm", [])]
        free_solid = None
        if hand_free and dex.penetration_solid is not None and not dex.episode.object_bodies:
            from extreme_motion_retargeting.geometry.cavity import hand_free_solid
            from extreme_motion_retargeting.tasks.dexterous.object_parts import points_in_object_frame

            free_solid, _ = hand_free_solid(dex.penetration_solid, dex.episode.object_mesh,
                                            points_in_object_frame(dex.hand.vertices, dex.episode.object_poses),
                                            seed_m=pocket_kw["pocket_seed_m"], radius_m=pocket_kw["pocket_radius_m"])
        dexm = _dexterous_metrics(hand, qh, dex, pad_finger, th["contact_delta_mm"], S, sdfs,
                                  Ph, mirrored=s == "left", contact_pen=pen_pairs, free_solid=free_solid)
        for m_mm, n_mm in pen_pairs:
            for suffix in ("", "_filled"):
                out[f"{s}_contact{m_mm}_p{n_mm}{suffix}"] = dexm.get(f"contact{m_mm}_p{n_mm}{suffix}")
                out[f"{s}_n_est_{m_mm}_{n_mm}{suffix}"] = dexm.get(f"n_est_{m_mm}_{n_mm}{suffix}")
        for dc in th["contact_delta_mm"]:
            out[f"{s}_contact{dc}"] = dexm[f"contact{dc}"]
        out[f"{s}_anchor_frames"] = dexm["anchor_frames"]
        out[f"{s}_eq18_median"] = dexm["eq18_median"]
        out[f"{s}_eq18_source"] = dexm["eq18_source"]
        fs = _finger_self_depth_mm(ctx, Pt, S)
        out[f"{s}_finger_self_pct_gt2"] = 100.0 * float(np.mean(fs > float(th["finger_self_mm"])))
        out[f"{s}_finger_self_max"] = float(fs.max())
        out[f"{s}_f1_5"] = (None if not f1 or dexm["anchor_frames"] == 0 else
                            (lambda v: None if v is None else 100.0 * v)(
                                _contact_f1(ctx, dex, S, float(th["f1_tau_mm"]) / 1000.0)))
        if kp_link is not None:
            kr = Pt[:, kp_link][..., :3, 3]
            e = hand_shape_errors(kr, kh)
            c_s, f_s = cf[s], free[s]
            for key in ("e_dir", "e_key", "e_dist"):
                out[f"{s}_{key}"] = float(np.mean(e[key]))
                out[f"{s}_{key}_free"] = float(np.mean(e[key][f_s])) if f_s.any() else None
            out[f"{s}_wrist_rot_obj"] = float(np.mean(e["rot"][c_s])) if c_s.any() else None
            out[f"{s}_wrist_pos_obj"] = float(np.mean(e["pos"][c_s])) if c_s.any() else None
            for key, name in (("rot", "wrist_rot_obj"), ("pos", "wrist_pos_obj")):
                if c_s.any():
                    w = int(np.flatnonzero(c_s)[np.argmax(e[key][c_s])])
                    out[f"{s}_{name}_max"], out[f"{s}_{name}_worst_frame"] = float(e[key][w]), w
                else:
                    out[f"{s}_{name}_max"], out[f"{s}_{name}_worst_frame"] = None, None
            sel = c_s | near[s]

            def height(pts: np.ndarray, side_s: str = s) -> np.ndarray:
                from extreme_motion_retargeting.datasets.grab import MIRROR_X

                pts = pts @ MIRROR_X if side_s == "left" else pts
                h = np.full(T, np.inf)
                for j in range(P):
                    h = np.minimum(h, sdfs[j](((pts - Ph[:, j, :3, 3])[:, None] @ Ph[:, j, :3, :3])[:, 0]))
                return h

            mcp = [5, 9, 13, 17]
            h_r = height(kr[:, mcp].mean(1))
            out[f"{s}_palm_height_median"] = 1e3 * float(np.median(h_r[sel])) if sel.any() else None
            qf = None if floating_ref is None else floating_ref.get(s)
            if qf is not None and len(qf) == T and sel.any():
                qf = np.asarray(qf, np.float64)
                from extreme_motion_retargeting.tasks.hoi.floating import contacted_part

                Tf = palm_from_floating(qf)
                if s == "left":
                    Tf = mirror_pose(Tf, hoi.hand_mirror)
                part = contacted_part(clip, s, Tf[:, :3, 3])
                ar = np.arange(T)
                f_in = invert(Ph[ar, part]) @ Tf
                r_in = invert(Pr[ar, part]) @ palm[s]
                r_in[:, :3, 3] /= s_obj
                rot = _rot_angle_deg(r_in[:, :3, :3], f_in[:, :3, :3])
                pos = 1e3 * np.linalg.norm(r_in[:, :3, 3] - f_in[:, :3, 3], axis=1)
                for tag, m_ in (("contact", c_s), ("near", near[s])):
                    out[f"{s}_palm_rot_vs_floating_{tag}"] = float(np.mean(rot[m_])) if m_.any() else None
                    out[f"{s}_palm_pos_vs_floating_{tag}"] = float(np.mean(pos[m_])) if m_.any() else None
                out[f"{s}_palm_rot_vs_floating_contact_max"] = float(np.max(rot[c_s])) if c_s.any() else None
                out[f"{s}_palm_pos_vs_floating_contact_max"] = float(np.max(pos[c_s])) if c_s.any() else None
                with torch.no_grad():
                    Pf = hand.link_poses(torch.as_tensor(qf, dtype=hand.dtype)).double().numpy()
                fh = height(Pf[:, kp_link][..., :3, 3][:, mcp].mean(1))
                out[f"{s}_palm_height_floating_median"] = 1e3 * float(np.median(fh[sel]))
                out[f"{s}_palm_height_absdiff_median"] = 1e3 * float(np.median(np.abs(h_r[sel] - fh[sel])))
    n_a = {s: out.get(f"{s}_anchor_frames", 0) or 0 for s in SIDES}
    out["hands_anchor_frames"] = int(sum(n_a.values()))
    for m_mm, n_mm in [tuple(x) for x in th.get("contact_pen_mm", [])]:
        for suffix in ("", "_filled"):
            est = sum(out.get(f"{s}_n_est_{m_mm}_{n_mm}{suffix}") or 0 for s in SIDES)
            out[f"hands_contact{m_mm}_p{n_mm}{suffix}"] = (100.0 * est / out["hands_anchor_frames"]
                                                           if out["hands_anchor_frames"] else None)
    for key in [f"contact{dc}" for dc in th["contact_delta_mm"]] + ["f1_5"]:
        vals = [(out.get(f"{s}_{key}"), n_a[s]) for s in SIDES]
        vals = [(v, w) for v, w in vals if v is not None and w]
        out[f"hands_{key}"] = sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None
    for key in ("e_dir", "e_key", "e_dist", "e_dir_free", "e_key_free", "e_dist_free", "wrist_rot_obj",
                "wrist_pos_obj", "eq18_median", "finger_self_pct_gt2", "palm_height_median", "palm_height_floating_median",
                "palm_height_absdiff_median", "palm_rot_vs_floating_contact", "palm_rot_vs_floating_near",
                "palm_pos_vs_floating_contact", "palm_pos_vs_floating_near"):
        vals = [v for v in (out.get(f"{s}_{key}") for s in SIDES) if v is not None and np.isfinite(v)]
        out[f"hands_{key}"] = float(np.mean(vals)) if vals else None


def _eval_head_and_object(out: dict[str, Any], clip: Any, clip_parts: list[Any], ctx: RobotContext, fr: np.ndarray,
                          q: np.ndarray, O: np.ndarray, Pr: np.ndarray, s_obj: float, s_h: float, fps: float,
                          th: dict[str, Any], mj_res: dict[str, Any], tab: np.ndarray | None,
                          t_center: np.ndarray | None, t_half: np.ndarray | None, top_z: float | None
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Body/environment/self collision summaries, head-phase relations and Group 2 object-centric metrics."""
    T, P = len(fr), len(clip_parts)
    body_obj, body_tab, hand_tab = mj_res["body_obj"], mj_res["body_tab"], mj_res["hand_tab"]
    floor, pen_cls, self_pairs = mj_res["floor"], mj_res["pen_cls"], mj_res["self_pairs"]
    head_pen, head_min, head = mj_res["head_pen"], mj_res["head_min"], mj_res["head"]
    torso_R, pelvis_R = mj_res["torso_R"], mj_res["pelvis_R"]
    out.update(body_obj_max=float(1e3 * body_obj.max()),
               body_obj_frames_gt5=int((body_obj > float(th["body_pen_mm"]) / 1000.0).sum()),
               table_max=float(1e3 * max(body_tab.max(), hand_tab.max())), body_table_max=float(1e3 * body_tab.max()),
               floor_max=float(1e3 * floor.max()), floor_frames_gt10=int((floor > th["floor_mm"][0] / 1000.0).sum()),
               floor_frames_gt2=int((floor > th["floor_mm"][1] / 1000.0).sum()),
               self_body_max=float(1e3 * pen_cls["body"].max()),
               self_body_frames_gt1=int((pen_cls["body"] > float(th["self_mm"]) / 1000.0).sum()),
               hand_body_max=float(1e3 * pen_cls["hand_body"].max()), hand_hand_max=float(1e3 * pen_cls["hand_hand"].max()),
               self_max=float(1e3 * max(pen_cls["body"].max(), pen_cls["hand_body"].max())),
               self_pairs=dict(sorted(self_pairs.items(), key=lambda kv: -kv[1])[:8]),
               head_pen_max=float(1e3 * head_pen.max()))
    body = clip.body
    J = body.positions[fr]
    hj = J[:, body.index("head")]
    Oh = clip.object_poses[fr]
    ho = Oh[:, :3, 3]
    hph = np.linalg.norm(ho - hj, axis=1) < float(th["head_phase_m"])
    out["head_phase_frames"] = int(hph.sum())
    if hph.any() and ctx.head_geom is not None:
        out["head_dist_robot"] = 1e3 * float(np.median(np.linalg.norm(O[:, :3, 3] - head, axis=1)[hph]))
        out["head_dist_human"] = 1e3 * float(np.median(np.linalg.norm(ho - hj, axis=1)[hph]))
        out["head_dist_human_scaled"] = s_h * out["head_dist_human"]
        hup = body.rotations[fr][:, body.index("head")][:, :, 1]
        out["head_up_err"] = float(np.median(_angle_deg(torso_R[hph, :, 2], hup[hph])))
    hn = np.linalg.norm(ho - hj, axis=1) < float(th.get("head_near_m", 0.2))
    out["head_near_frames"] = int(hn.sum())
    for key in ("head_near_absdiff_median", "head_near_absdiff_max", "head_near_absdiff_human_median",
                "head_near_absdiff_human_max", "head_clearance_robot_median", "head_clearance_robot_min"):
        out[key] = None
    if hn.any() and ctx.head_geom is not None:
        dr, dh = np.linalg.norm(O[:, :3, 3] - head, axis=1), np.linalg.norm(ho - hj, axis=1)
        for suffix, ref in (("", s_h * dh), ("_human", dh)):
            diff = 1e3 * np.abs(dr - ref)[hn]
            out[f"head_near_absdiff{suffix}_median"], out[f"head_near_absdiff{suffix}_max"] = float(np.median(diff)), float(diff.max())
        if np.isfinite(head_min).all():
            out["head_clearance_robot_median"] = 1e3 * float(np.median(head_min[hn]))
            out["head_clearance_robot_min"] = 1e3 * float(np.min(head_min[hn]))
    # ---- group 2: object-centric
    g_h = np.r_[J[0, body.index("pelvis"), :2], 0.0]
    g_r = np.r_[q[0, :2], 0.0]
    ho_s = s_h * (ho - g_h) + g_r
    dp = 1e3 * np.linalg.norm(O[:, :3, 3] - ho_s, axis=1)
    out["obj_place_pos_mean"], out["obj_place_pos_max"] = float(dp.mean()), float(dp.max())
    out["obj_place_rot_mean"] = float(np.mean(_rot_angle_deg(O[:, :3, :3], Oh[:, :3, :3])))
    if T > 2:
        def acc_rms(x: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.sum((np.diff(x, 2, axis=0) * fps ** 2) ** 2, -1))))

        def ang_acc_rms(R: np.ndarray) -> float:
            w = Rotation.from_matrix(np.einsum("tij,tkj->tik", R[1:], R[:-1])).as_rotvec() * fps
            return float(np.sqrt(np.mean(np.sum((np.diff(w, axis=0) * fps) ** 2, -1))))

        ha = acc_rms(s_h * ho)
        out["obj_lin_acc_ratio"] = acc_rms(O[:, :3, 3]) / ha if ha > 1e-9 else None
        hw = ang_acc_rms(Oh[:, :3, :3])
        out["obj_ang_acc_ratio"] = ang_acc_rms(O[:, :3, :3]) / hw if hw > 1e-9 else None
        rest = th["object_rest"]
        h_speed = np.linalg.norm(np.diff(ho, axis=0), axis=1) * fps
        r_step = 1e3 * np.linalg.norm(np.diff(O[:, :3, 3], axis=0), axis=1)
        resting = h_speed < float(rest["speed_mps"])
        out["obj_rest_frames"] = int(resting.sum())
        out["obj_rest_moved_frames"] = int((resting & (r_step > float(rest["move_mm"]))).sum())
    low = np.full(T, np.inf)
    xy = np.zeros((T, 2))
    for j, part in enumerate(clip_parts):
        V = (s_obj * part.vertices) @ np.swapaxes(Pr[:, j, :3, :3], 1, 2) + Pr[:, j, None, :3, 3]
        idx = np.argmin(V[:, :, 2], axis=1)
        z = V[np.arange(T), idx, 2]
        upd = z < low
        low[upd] = z[upd]
        xy[upd] = V[np.arange(T), idx][upd, :2]
    support = np.zeros(T)
    if tab is not None:
        lt = np.einsum("tji,tj->ti", tab[:, :3, :3], np.c_[xy, low] - tab[:, :3, 3]) - t_center
        over = np.all(np.abs(np.delete(lt, int(np.argmin(t_half)), axis=1)) <= np.delete(t_half, int(np.argmin(t_half))), 1)
        support = np.where(over, top_z, 0.0)
        support = np.where(over & (low < top_z - 0.5 * float(th["table_slab_m"])), 0.0, support)
    out["obj_support_violation"] = float(1e3 * np.maximum(0.0, support - low).max())
    if P > 1:
        rel_r = np.einsum("tji,tjk->tik", Pr[:, 0, :3, :3], Pr[:, 1, :3, :3])
        hp_ = clip.part_poses()[fr]
        rel_h = np.einsum("tji,tjk->tik", hp_[:, 0, :3, :3], hp_[:, 1, :3, :3])
        out["articulation_err_max"] = float(_rot_angle_deg(rel_r, rel_h).max())
    else:
        out["articulation_err_max"] = 0.0
    Hr, Hh = _heading(pelvis_R, 0), _heading(body.rotations[fr][:, body.index("pelvis")], 2)
    ob_r = np.einsum("tji,tj->ti", Hr, O[:, :3, 3] - q[:, :3]) / s_h
    ob_h = np.einsum("tji,tj->ti", Hh, ho - J[:, body.index("pelvis")])
    out["obj_body_frame_err"] = 1e3 * float(np.mean(np.linalg.norm(ob_r - ob_h, axis=1)))
    return Hr, Hh


def _eval_body_and_smoothness(out: dict[str, Any], result: Any, clip: Any, ctx: RobotContext, fr: np.ndarray,
                              q: np.ndarray, dof: np.ndarray, names: list[str], s_h: float, fps: float,
                              th: dict[str, Any], mj_res: dict[str, Any], Hr: np.ndarray, Hh: np.ndarray) -> None:
    """Group 4 body fidelity, Group 5 feet/limits/jumps and Group 6 smoothness metrics."""
    T = len(fr)
    body = clip.body
    J = body.positions[fr]
    links, torso_R, palm, foot_low = mj_res["links"], mj_res["torso_R"], mj_res["palm"], mj_res["foot_low"]
    for seg, (a, b) in HUMAN_SEGMENTS.items():
        ra, rb = ROBOT_SEGMENTS[seg]
        e = np.concatenate([_angle_deg(links[rb][:, k] - links[ra][:, k],
                                       J[:, body.index(f"{sd}_{b}")] - J[:, body.index(f"{sd}_{a}")])
                            for k, sd in enumerate(("left", "right"))])
        out[f"dir_{seg}"] = float(np.median(e))
    out["dir_torso"] = float(np.median(_angle_deg(torso_R[:, :, 2], body.rotations[fr][:, body.index("spine3")][:, :, 1])))
    out["dir_limb_mean"] = float(np.mean([out[f"dir_{k}"] for k in ("torso", "upper_arm", "forearm", "thigh", "shank")]))
    hip_r = links["hip_roll_link"].mean(1)
    hip_h = J[:, body.indices(["left_hip", "right_hip"])].mean(1)
    fe = []
    for k, sd in enumerate(("left", "right")):
        fr_ = np.einsum("tji,tj->ti", Hr, links["ankle_roll_link"][:, k] - hip_r)
        fh_ = s_h * np.einsum("tji,tj->ti", Hh, J[:, body.index(f"{sd}_ankle")] - hip_h)
        fe.append(np.linalg.norm(fr_ - fh_, axis=1))
    out["feet_pos_err"] = 100.0 * float(np.mean(fe))
    out["pelvis_z"] = 1e3 * float(np.median(q[:, 2]))
    out["human_pelvis_z"] = 1e3 * float(np.median(J[:, body.index("pelvis"), 2]))
    out["pelvis_height_err"] = 1e3 * float(np.mean(np.abs(q[:, 2] - s_h * J[:, body.index("pelvis"), 2])))
    knee_cols = []
    for sd in ("left", "right"):
        jname = f"{sd}_knee_joint"
        jval = dof[:, names.index(jname)]
        lo, hi = ctx.mj.model.jnt_range[ctx.mj.model.joint(jname).id]
        knee_cols.append(-jval if abs(float(lo)) > abs(float(hi)) else jval)
    knee = np.degrees(np.stack(knee_cols, 1))
    hk = np.stack([_angle_deg(J[:, body.index(f"{sd}_knee")] - J[:, body.index(f"{sd}_hip")],
                              J[:, body.index(f"{sd}_ankle")] - J[:, body.index(f"{sd}_knee")])
                   for sd in ("left", "right")], 1)
    out["knee"], out["human_knee"] = float(np.median(knee)), float(np.median(hk))
    out["knee_minus_human"] = float(np.mean(knee - hk))
    if T > 1:
        st = th["stance"]
        hf = J[:, [body.index("left_foot"), body.index("right_foot")]]
        hv = np.linalg.norm(np.diff(hf[:, :, :2], axis=0), axis=-1) * fps
        hst = (hf[1:, :, 2] < hf[:, :, 2].min(0) + float(st["height_m"])) & (hv < float(st["speed_mps"]))
        rs = np.linalg.norm(np.diff(links["ankle_roll_link"][:, :, :2], axis=0), axis=-1) * fps
        out["foot_slide_speed"] = 100.0 * float(rs[hst].mean()) if hst.any() else None
        out["foot_float"] = 100.0 * float(np.maximum(foot_low[1:][hst], 0).mean()) if hst.any() else None
        out["human_stance_frac"] = float(hst.mean())
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints

    # every moving hand joint (coupled followers too): the rest are the body's
    hand_j = {s: list(hand_joints(ctx.hand_cfg, s)) for s in SIDES}
    body_j = [n for n in names if n not in set(hand_j["right"]) | set(hand_j["left"])]
    bi = [names.index(n) for n in body_j]
    qq = dof[:, bi]
    lim = ctx.mj.limits
    viol = np.maximum(lim[:, 0] - dof, dof - lim[:, 1])
    out["limit_viol_frames"] = int((viol > float(th["joint_limit_rad"])).any(1).sum())
    out["limit_viol_max_deg"] = float(np.degrees(max(viol.max(), 0.0)))
    if T > 1:
        step = np.abs(np.diff(dof, axis=0))
        vl = ctx.mj.vel_limits / fps
        out["vel_limit_frames"] = int((step > vl[None]).any(1).sum())
        out["jump_frames"] = int((step > float(th["jump_rad"])).any(1).sum())
    if T > 3:
        acc = np.diff(qq, 2, axis=0) * fps ** 2
        out["acc_rms"] = float(np.sqrt(np.mean(acc ** 2)))
        out["acc_p99"] = float(np.percentile(np.abs(acc), 99))
        out["jerk_rms"] = float(np.sqrt(np.mean((np.diff(qq, 3, axis=0) * fps ** 3) ** 2)))
        out["pelvis_acc_rms"] = float(np.sqrt(np.mean((np.diff(q[:, :3], 2, axis=0) * fps ** 2) ** 2)))
        arm = [i for i, n in enumerate(body_j) if any(x in n for x in ARM_JOINT_KEYS)]
        out["arm_steps_gt10"] = int((np.abs(np.diff(qq[:, arm], axis=0)).max(1) > np.radians(float(th["arm_step_deg"]))).sum())
        for s in SIDES:
            a2 = np.diff(result.joints(hand_j[s]), 2, axis=0) * fps ** 2
            out[f"{s}_finger_acc_rms"] = float(np.sqrt(np.mean(a2 ** 2)))
            R = palm[s][:, :3, :3]
            w = Rotation.from_matrix(np.einsum("tij,tkj->tik", R[1:], R[:-1])).as_rotvec() * fps
            out[f"{s}_wrist_ang_acc"] = float(np.sqrt(np.mean(np.sum((np.diff(w, axis=0) * fps) ** 2, -1))))
        out["hands_finger_acc_rms"] = float(np.mean([out[f"{s}_finger_acc_rms"] for s in SIDES]))
        out["hands_wrist_ang_acc"] = float(np.mean([out[f"{s}_wrist_ang_acc"] for s in SIDES]))


def evaluate_result(result: Any, clip: Any, ctx: RobotContext, *, dexterous: bool = True, f1: bool = True,
                    config: dict[str, Any] | None = None, floating_ref: dict[str, np.ndarray] | None = None,
                    allow_scaled_object: bool = False) -> dict[str, Any]:
    """Metrics of one result against its input clip (the groups of the module docstring; thresholds from
    ``config``, default :func:`load_metrics_config`); JSON-serializable, with the gates.
    ``floating_ref``: per side the floating-hand solve of the clip (``[T, 6 + n]``, the hand's scene,
    mirrored for the left; e.g. ``decoupled``'s ``extra_floating_q_<side>``), the reference of the
    palm-pose rows (``<side>_palm_rot_vs_floating`` ...); without it those rows are None.

    Object scale guard: a result with ``object_scale`` != 1 (tolerance 1e-6) gets a warning naming
    the clip and the scale, ``object_scale_not_1`` = True, and NaN (None in the JSON) in every row of
    :func:`human_scene_rows`. ``allow_scaled_object=True`` keeps those rows (the flag is still recorded).
    At scale 1 the row is the same as without the guard."""
    cfg = config or load_metrics_config()
    th = cfg["thresholds"]
    mj = ctx.mj
    fr = np.asarray(result.frames, dtype=np.int64)
    T = len(fr)
    fps = float(result.fps or FPS_DEFAULT)
    names = list(mj.joint_names)
    if set(names) - set(result.joint_names):
        raise ValueError(f"{result.clip}: result lacks joints {sorted(set(names) - set(result.joint_names))[:4]}")
    src = (result.meta.get("input") or {}).get("source_frames")
    if src is not None and list(src) != list(clip.meta.get("source_frames", src)):
        raise ValueError(f"{result.clip}: the result was made on other source frames than the clip loaded here "
                         "(another window or crop); score it with the clip list it was made from")
    dof = result.joints(names)
    q = np.concatenate([result.q[:, :7], dof], axis=1)
    O = result.object_poses
    s_obj = float(result.object_scale)
    clip_parts = list(clip.parts)
    Pr = result.part_poses if len(result.part_names) == len(clip_parts) else result.parts_like(O, clip, fr)
    sdfs, hand_sdfs, pocket_cm3, hand_free, open_cavity, pocket_kw = _build_eval_sdfs(clip, clip_parts, th)
    tab, t_center, t_half, top_z = _build_table_slab(result, clip, th)
    mj_res = _eval_mj_frames(q, Pr, s_obj, sdfs, hand_sdfs, tab, t_center, t_half, ctx)
    out: dict[str, Any] = {"clip": result.clip, "method": result.method, "robot": result.robot, "frames": int(T),
                           "fps": fps, "object": clip.meta.get("object"), "dataset": clip.meta.get("dataset"),
                           "tags": list(getattr(clip, "tags", [])), "parts": [p.name for p in clip_parts],
                           "object_scale": s_obj}
    s_h = human_scale(clip, ctx)
    out["s"] = s_h
    cf, free, near = _eval_contact_and_penetration(out, clip, clip_parts, fr, th, sdfs, hand_free, open_cavity,
                                                   pocket_cm3, mj_res)
    if dexterous and clip.dexterous:
        _eval_dexterous_hands(out, result, clip, ctx, fr, O, Pr, s_obj, mj_res["palm"], sdfs, hand_free, pocket_kw,
                              th, cf, free, near, floating_ref, f1)
    guard_object_scale(out, th, result.clip, s_obj, allow=allow_scaled_object)
    Hr, Hh = _eval_head_and_object(out, clip, clip_parts, ctx, fr, q, O, Pr, s_obj, s_h, fps, th, mj_res,
                                   tab, t_center, t_half, top_z)
    _eval_body_and_smoothness(out, result, clip, ctx, fr, q, dof, names, s_h, fps, th, mj_res, Hr, Hh)
    tm = result.timing
    out["solve_s"] = tm.get("solve_s")
    out["compile_s"] = tm.get("compile_s")
    out["solve_fps"] = (T / tm["solve_s"]) if tm.get("solve_s") else None
    out["timing"] = {k: v for k, v in tm.items() if isinstance(v, (int, float))}
    out["stage_solve_s"] = {k[: -len("_solve_s")]: v for k, v in tm.items() if k.endswith("_solve_s")}
    out["gates"] = check_gates(out, cfg)
    out.update(pass_keys(out["gates"], cfg))
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` of every run of True in a 1-D mask."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    e = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(e[::2].tolist(), e[1::2].tolist(), strict=True))


def gate_round(g: dict[str, Any]) -> int:
    """The round a gate belongs to (1: the round-one gates, 2: the round-two gates, ``"round": 2``)."""
    return int(g.get("round", 1))


def pass_keys(gates: dict[str, bool | None], config: dict[str, Any] | None = None) -> dict[str, float]:
    """``pass`` (every round-one gate) and ``pass_r2`` (every gate)."""
    cfg = config or load_metrics_config()
    r1 = {g["name"] for g in cfg["gates"] if gate_round(g) == 1}
    return {"pass": 100.0 * float(all(v is not False for k, v in gates.items() if k in r1)),
            "pass_r2": 100.0 * float(all(v is not False for v in gates.values()))}


def _check(v: Any, op: str, value: float) -> bool | None:
    if v is None:
        return None
    return bool(v >= value if op == ">=" else v <= value if op == "<=" else v == value)


def check_gates(row: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, bool | None]:
    """Per-clip gates of the metric config: name -> met (None: not applicable, e.g. no contact frames)."""
    cfg = config or load_metrics_config()
    return {g["name"]: _check(row.get(g["key"]), g["op"], float(g["value"])) for g in cfg["gates"]}


# ----------------------------------------------------------------------------- tables
def summarize(rows: list[dict[str, Any]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pooled values of one method's per-clip rows over the config's table rows, the gate pass rate
    per gate and the targets."""
    cfg = config or load_metrics_config()
    out: dict[str, Any] = {"clips": len(rows)}
    for g in cfg["groups"]:
        for r_ in g["rows"]:
            key, how = r_["key"], r_.get("pool", "mean")
            tag = key if how != "max" else f"{key}@worst"
            if how == "fps":
                f = sum(r["frames"] for r in rows if r.get("solve_s"))
                s = sum(r["solve_s"] for r in rows if r.get("solve_s"))
                out[tag] = f / s if s else None
                continue
            vals = [(r.get(key), r) for r in rows if r.get(key) is not None]
            if not vals:
                out[tag] = None
            elif how == "mean":
                out[tag] = float(np.mean([v for v, _ in vals]))
            elif how == "sum":
                out[tag] = float(np.sum([v for v, _ in vals]))
            elif how == "max":
                out[tag] = float(np.max([v for v, _ in vals]))
            elif how.startswith("pooled:"):
                w = how.split(":", 1)[1]
                ws = [(v, r.get(w) or 0) for v, r in vals]
                tot = sum(x for _, x in ws)
                out[tag] = sum(v * x for v, x in ws) / tot if tot else None
    out["gate_pass"] = {}
    for g in cfg["gates"]:
        res = [r.get("gates", {}).get(g["name"]) for r in rows]
        res = [x for x in res if x is not None]
        out["gate_pass"][g["name"]] = 100.0 * float(np.mean(res)) if res else None
    out["pass_count"] = int(sum(1 for r in rows if r.get("pass")))
    out["pass_r2_count"] = int(sum(1 for r in rows if r.get("pass_r2"))) if all("pass_r2" in r for r in rows) else None
    out["targets"] = {t["key"]: _check(out.get(t["key"]), t["op"], float(t["value"])) for t in cfg.get("targets", [])}
    return out


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def markdown_table(summaries: dict[str, dict[str, Any]], title: str = "", config: dict[str, Any] | None = None) -> str:
    """One column per method; the config's groups as row blocks, then the per-gate pass rates."""
    cfg = config or load_metrics_config()
    methods = list(summaries)
    lines = [f"### {title}" if title else "", "", "| Metric | " + " | ".join(methods) + " |",
             "|---|" + "---:|" * len(methods)]
    for g in cfg["groups"]:
        lines.append(f"| **{g['name']}** |" + " |" * len(methods))
        for r_ in g["rows"]:
            how = r_.get("pool", "mean")
            tag = r_["key"] if how != "max" else f"{r_['key']}@worst"
            lines.append(f"| {r_['label']} | " + " | ".join(_fmt(summaries[m].get(tag)) for m in methods) + " |")
    lines.append("| **Gates: clips passing (%)** |" + " |" * len(methods))
    for g in cfg["gates"]:
        lines.append(f"| {g['label']} | " + " | ".join(_fmt(summaries[m]["gate_pass"].get(g['name']))
                                                       for m in methods) + " |")
    lines.append("| Clips | " + " | ".join(str(summaries[m]["clips"]) for m in methods) + " |")
    lines.append("| **Clips passing: round-one gates / round two (every gate)** | " + " | ".join(
        f"{summaries[m].get('pass_count', '–')} / {_fmt(summaries[m].get('pass_r2_count'))} of {summaries[m]['clips']}"
        for m in methods) + " |")
    lines += ["", f"Metric definitions, thresholds and gates: `configs/{METRICS_CONFIG}` ({cfg.get('spec', '')}). "
              "A clip passes when every gate holds (a gate without data, e.g. no contact frames, counts as held); "
              "the round-one count (`pass`) uses the round-one gates only, the round-two count (`pass_r2`) every gate."]
    return "\n".join(lines) + "\n"


CLASS_LABELS = {"margin": "pass (margin)", "marginal_pass": "pass (marginal)", "marginal_fail": "fail (marginal)",
                "fail": "fail"}


def _round_two(r: dict[str, Any], config: dict[str, Any] | None) -> str:
    if "pass_r2" not in r:
        return "–"
    if r["pass_r2"]:
        return "pass"
    cfg = config or load_metrics_config()
    r2 = [g["name"] for g in cfg["gates"] if gate_round(g) == 2 and r.get("gates", {}).get(g["name"]) is False]
    return "fail" + (f" ({', '.join(r2)})" if r2 else "")


def per_clip_table(rows: dict[str, list[dict[str, Any]]], names: list[str], config: dict[str, Any] | None = None) -> str:
    """One line per clip and run: the round-one gates, round two (every gate; the round-two gates it breaks),
    the hand-object gate class and the main contact rows."""
    lines = ["### Per clip", "", "| clip | run | round-one gates | round two | hand-object max (mm) / > 5 mm frames | "
             "hand-object class | Contact@2/P3 | Contact@5/P2 | within10 | near within10 (worst hand) | hover run (frames) | "
             "far false contact (%, worst hand) | hand-hand max (mm) | body-object max (mm) |",
             "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        for label, rs in rows.items():
            r = next((x for x in rs if x["clip"] == n), None)
            if r is None:
                continue
            lines.append(f"| {n} | {label} | {'pass' if r.get('pass') else 'fail'} | {_round_two(r, config)} | "
                         f"{_fmt(r.get('hands_obj_max'))} / "
                         f"{r.get('hands_obj_frames_gt5', '–')} | {CLASS_LABELS.get(r.get('hand_obj_class'), '–')} | "
                         f"{_fmt(r.get('hands_contact2_p3'))} | {_fmt(r.get('hands_contact5_p2'))} | "
                         f"{_fmt(r.get('hands_within10'))} | {_fmt(r.get('gate_near_within10_min'))} | "
                         f"{_fmt(r.get('hands_near_hover_run_max'))} | {_fmt(r.get('gate_far_false_contact_max'))} | "
                         f"{_fmt(r.get('hand_hand_max'))} | {_fmt(r.get('body_obj_max'))} |")
    return "\n".join(lines) + "\n"


def glue_object_to_hand(result: Any, clip: Any, ctx: RobotContext, side: str, q_float: np.ndarray) -> Any:
    """Positive control of the contact metrics: a copy of ``result`` whose ``side`` hand takes the
    floating-hand solution ``q_float`` (``[T, 6 + n]``, the dexterous task's: palm pose and joints, in
    that hand's own scene, mirrored for the left) and whose object (every part) is placed per frame so
    that it sits relative to the robot palm exactly as the human's object sits relative to the floating
    palm: ``O_robot = T_palm,robot T_float^-1 O_human``. Scored by :func:`evaluate_result`, that hand's
    contact rates and Eq. 18 must equal the dexterous evaluation of ``q_float``."""
    from dataclasses import replace

    from extreme_motion_retargeting.tasks.hoi.scene import mirror_pose, palm_from_floating

    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers

    hoi, hand = ctx.hand_cfg, ctx.hand_robot
    q = result.q.copy()
    names = list(result.joint_names)
    for k, n in enumerate(hand.joint_names):
        q[:, 7 + names.index(hoi.hand_name(n, side))] = np.asarray(q_float)[:, 6 + k]
    for n, k, coef in hand_followers(hand):  # coupled joints (RP Hand): their law of their source
        q[:, 7 + names.index(hoi.hand_name(n, side))] = follower_value(coef, np.asarray(q_float)[:, 6 + k])
    mj, d = ctx.mj, ctx.mj.data
    dof = q[:, 7:][:, [names.index(n) for n in mj.joint_names]]
    T = len(q)
    palm = np.zeros((T, 4, 4))
    for t in range(T):
        mj.set_qpos(q[t, :3], q[t, 3:7], dof[t])
        b = ctx.palm_body[side]
        palm[t, :3, :3], palm[t, :3, 3], palm[t, 3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b], 1.0
    Tf = palm_from_floating(q_float)
    if side == "left":
        Tf = mirror_pose(Tf, hoi.hand_mirror)  # the mirrored scene's palm -> the real left palm
    fr = np.asarray(result.frames)
    Oh = np.asarray(clip.object_poses)[fr]
    Or = palm @ np.linalg.inv(Tf) @ Oh
    parts = type(result).parts_like(Or, clip, fr)
    return replace(result, q=q, object_poses=Or, object_scale=1.0, part_poses=parts, part_names=clip.part_names,
                   method=f"{result.method}_oracle_{side}")


def floating_hand_overlap(ctx: RobotContext, palm_world: dict[str, np.ndarray], fingers: dict[str, np.ndarray],
                          distmax: float = 1e-3) -> np.ndarray:
    """Per frame (m, >= 0) the deepest overlap between the two robot hands placed as floating hands:
    each hand's evaluation geoms at its finger angles (``fingers[side]`` ``[T, n]``, the hand's joint
    order) moved rigidly so that its palm body sits at ``palm_world[side]`` (``[T, 4, 4]``, the real
    world; the floating-hand palm, :class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHand`).
    The pairs are the evaluator's hand-hand class (:func:`evaluate_result` ``hand_hand_max``):
    evaluation geoms of the right hand against the left, contype / conaffinity and the excluded
    body pairs as ``mj_collision``; the depth is ``mj_geomDistance``'s (the same narrow phase)."""
    import mujoco

    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers

    mj, hoi, hand = ctx.mj, ctx.hand_cfg, ctx.hand_robot
    m, d = mj.model, mj.data
    names = list(mj.joint_names)
    followers = hand_followers(hand)  # coupled joints (RP Hand): set by their law of their source
    geoms = {s: [g for g in mj.eval_geoms if g not in mj.floor_geoms and int(m.geom_bodyid[g]) in ctx.hand_bodies[s]]
             for s in SIDES}
    pairs = []
    for g1 in geoms["right"]:
        for g2 in geoms["left"]:
            if not ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])):
                continue
            if tuple(sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))) in mj.excluded_body_pairs:
                continue
            pairs.append((g1, g2))
    T = len(palm_world["right"])
    jidx = {s: [names.index(hoi.hand_name(n, s)) for n in hand.joint_names] for s in SIDES}
    fidx = {s: [names.index(hoi.hand_name(n, s)) for n, _, _ in followers] for s in SIDES}
    out = np.zeros(T)
    rb = m.geom_rbound
    for t in range(T):
        dof = np.zeros(len(names))
        for s in SIDES:
            dof[jidx[s]] = fingers[s][t]
            for i, (_, k, coef) in zip(fidx[s], followers, strict=True):
                dof[i] = follower_value(coef, fingers[s][t][k])
        mj.set_qpos(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), dof)
        for s in SIDES:
            b = ctx.palm_body[s]
            Pb = np.eye(4)
            Pb[:3, :3], Pb[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
            M = palm_world[s][t] @ np.linalg.inv(Pb)  # the hand's rigid move: palm body -> floating palm
            for g in geoms[s]:
                d.geom_xmat[g] = (M[:3, :3] @ d.geom_xmat[g].reshape(3, 3)).reshape(-1)
                d.geom_xpos[g] = M[:3, :3] @ d.geom_xpos[g] + M[:3, 3]
        for g1, g2 in pairs:
            if np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) > rb[g1] + rb[g2]:
                continue
            dist = mujoco.mj_geomDistance(m, d, g1, g2, distmax, None)
            if dist < 0:
                out[t] = max(out[t], -dist)
    return out


def to_jsonable(x: Any) -> Any:
    """``x`` with NumPy scalars and arrays turned into plain Python values (dict keys as strings), for JSON."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


__all__ = ["METRICS_CONFIG", "ObjectSDF", "RobotContext", "build_context", "check_gates",
           "evaluate_result", "glue_object_to_hand", "guard_object_scale", "hand_shape_errors", "human_scale",
           "human_scene_rows", "load_metrics_config",
           "markdown_table", "pass_keys", "per_clip_table",
           "summarize", "to_jsonable"]
