"""Evaluator of whole-body HOI results (one for every method; needs the optional ``eval`` extra).

Implements the HOI benchmark's metrics: eight metric groups (1 contact preservation, 2 object-centric interaction
fidelity, 3 hand shape, 4 body fidelity, 5 physical plausibility, 6 smoothness, 7 speed, 8 clip pass rate) and the
per-clip gates. Thresholds, table rows (labels, pooling) and gates are read from a config
(``configs/benchmarks/hoi_metrics.json``, :func:`load_metrics_config`), not hard-coded; ``docs/benchmarks/hoi.md``
(section "Metrics") summarises every metric.

Every stored :class:`~extreme_motion_retargeting.tasks.hoi.HOIResult` is put into the robot's MuJoCo model
(:mod:`extreme_motion_retargeting.robots.hoi_robot`) by joint name and scored against its input clip. Geometry: the
robot's evaluation geometry as surface samples; the object as one signed distance grid per part at the result's part
poses; the support surface as a slab under its top; the floor at z = 0. Hand and body distances to the object are the
minimum over its parts, penetration the maximum. Robot hands are moved into the human's scene through the object's base
part frame for the dexterous metrics (contact@k, F1, Eq. 18, hand shape, wrist pose); the left hand into its mirrored
scene. Lengths in mm unless noted, angles in deg.

Object size is real (1.0) for every method and every baseline. A result with ``object_scale`` != 1 is warned about and
its human-scene rows (:func:`human_scene_rows`) are NaN; ``allow_scaled_object=True`` keeps these (biased) values.

:func:`evaluate_result` scores one result (with its gates); :func:`summarize` pools clips; :func:`markdown_table` writes
the grouped table and the per-gate pass rates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting import paths

SIDES: tuple[str, ...] = ("right", "left")
FPS_DEFAULT = 30.0
SDF_VERSION = 2
SDF_PITCH = 0.0015
SDF_BAND = 0.03
SDF_MARGIN = 0.03
BODY_SPACING = 0.003
HAND_SPACING = 0.0015
OBJECT_SCALE_TOL = 1e-6
METRICS_CONFIG = "benchmarks/hoi_metrics.json"
CLASS_LABELS = {
    "margin": "pass (margin)",
    "marginal_pass": "pass (marginal)",
    "marginal_fail": "fail (marginal)",
    "fail": "fail",
}
HUMAN_SEGMENTS = {
    "upper_arm": ("shoulder", "elbow"),
    "forearm": ("elbow", "wrist"),
    "thigh": ("hip", "knee"),
    "shank": ("knee", "ankle"),
}
ROBOT_SEGMENTS = {
    "upper_arm": ("shoulder_roll_link", "elbow_link"),
    "forearm": ("elbow_link", "wrist_roll_link"),
    "thigh": ("hip_roll_link", "knee_link"),
    "shank": ("knee_link", "ankle_roll_link"),
}
ARM_JOINT_KEYS = ("shoulder", "elbow", "wrist")
TIPS = (4, 8, 12, 16, 20)
FINGER_BASES = (1, 5, 9, 13, 17)
_SDF_BASE_MEMO: OrderedDict[bytes, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
_SDF_MEMO: OrderedDict[str, ObjectSDF] = OrderedDict()
_HULL_VERTS_MEMO: OrderedDict[bytes, np.ndarray] = OrderedDict()


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = (
        a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12),
        b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12),
    )
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1.0, 1.0)))


def _rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    return np.degrees(
        np.arccos(np.clip((np.trace(np.einsum("...ji,...jk->...ik", Ra, Rb), axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    )


def _pct(x: np.ndarray) -> float | None:
    return None if len(x) == 0 else 100.0 * float(np.mean(x))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)))
    return list(zip(e[::2].tolist(), e[1::2].tolist(), strict=True))


def _free_frames(contact: np.ndarray, margin: int) -> np.ndarray:
    c, near = np.asarray(contact, bool), np.asarray(contact, bool).copy()
    for k in range(1, margin + 1):
        near[k:] |= c[:-k]
        near[:-k] |= c[k:]
    return ~near


def _heading(R: np.ndarray, forward: int = 0) -> np.ndarray:
    x = R[:, :, forward].copy()
    x[:, 2] = 0.0
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    out = np.zeros_like(R)
    out[:, :, 0] = x
    out[:, :, 1] = np.stack([-x[:, 1], x[:, 0], np.zeros(len(x))], 1)
    out[:, 2, 2] = 1.0
    return out


def hull_samples(points: np.ndarray, radii: np.ndarray, spacing: float, cap: int, seed: int = 0) -> np.ndarray:
    """Surface samples of the convex hull of a geom's points (spheres: around them)."""
    import trimesh

    hull = (
        trimesh.convex.convex_hull(points)
        if np.all(radii == 0)
        else trimesh.convex.convex_hull(
            np.concatenate(
                [
                    p + r * trimesh.creation.icosphere(subdivisions=2).vertices
                    for p, r in zip(points, radii, strict=False)
                ]
            )
        )
    )
    pts, _ = trimesh.sample.sample_surface_even(hull, int(np.clip(hull.area / spacing**2, 16, cap)), seed=seed)
    return np.concatenate([np.asarray(pts), np.asarray(hull.vertices)])


def _part_extreme_verts(vertices: np.ndarray) -> np.ndarray:
    if len(v := np.asarray(vertices, dtype=np.float64)) <= 64:
        return v
    if (key := hashlib.sha1(np.ascontiguousarray(v, dtype=np.float32).tobytes()).digest()) not in _HULL_VERTS_MEMO:
        try:
            from scipy.spatial import ConvexHull

            hv = v[ConvexHull(v).vertices]
        except Exception:
            hv = v
        if len(_HULL_VERTS_MEMO) >= 64:
            _HULL_VERTS_MEMO.popitem(last=False)
        _HULL_VERTS_MEMO[key] = hv
    return _HULL_VERTS_MEMO[key]


def _point_tri_d2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    def sdiv(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return num / np.where(np.abs(den) > 1e-30, den, 1e-30)

    ab = b - a
    ac = c - a
    ap = p - a
    bp = p - b
    cp = p - c
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    out = a + ab * sdiv(vb, den)[:, None] + ac * sdiv(vc, den)[:, None]
    out = np.where(
        ((va <= 0) & (d4 >= d3) & (d5 >= d6))[:, None], b + (c - b) * sdiv(d4 - d3, (d4 - d3) + (d5 - d6))[:, None], out
    )
    out = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], a + ac * sdiv(d2, d2 - d6)[:, None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, out)
    out = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], a + ab * sdiv(d1, d1 - d3)[:, None], out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, out)
    return np.einsum("ni,ni->n", out - p, out - p)


@dataclass
class ObjectSDF:
    """Signed distance grid of an object mesh in its own frame (m; negative inside)."""

    origin: np.ndarray
    pitch: float
    grid: np.ndarray
    info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        g = np.ascontiguousarray(self.grid)
        self.grid = g
        self._flat = g.ravel()
        sh = np.asarray(g.shape, dtype=np.intp)
        self._hi = sh.astype(np.float64) - 1.0
        self._i0_max = np.maximum(sh - 2, 0)
        self._hi32 = sh.astype(np.float32) - np.float32(1.0)
        st = np.array([sh[1] * sh[2], sh[2], 1], dtype=np.intp)
        self._sx = int(st[0])
        self._sy = int(st[1])
        self._sz = int(st[2])
        self._dx, self._dy, self._dz = (int(v) for v in np.where(sh > 1, st, 0))
        self._box_lo = np.asarray(self.origin, dtype=np.float64)
        self._box_lo32, self._inv_pitch32, self._box_hi = (
            self._box_lo.astype(np.float32),
            np.float32(1.0 / self.pitch),
            self._box_lo + self.pitch * self._hi,
        )
        self._has_neg = bool((neg_mask := g < 0.0).any())
        if self._has_neg:
            nx, ny, nz = (np.flatnonzero(neg_mask.any(axis=ax)) for ax in ((1, 2), (0, 2), (0, 1)))
            self._neg_lo = self._box_lo + self.pitch * np.maximum(np.array([nx[0], ny[0], nz[0]], np.intp) - 1, 0)
            self._neg_hi = self._box_lo + self.pitch * np.minimum(
                np.array([nx[-1], ny[-1], nz[-1]], np.intp) + 1, sh - 1
            )
        else:
            self._neg_lo = self._neg_hi = self._box_lo

    def __call__(self, local: np.ndarray) -> np.ndarray:
        if (arr := np.asarray(local)).size == 0:
            return np.zeros(arr.shape[:-1], dtype=np.float64)
        use32 = self._flat.dtype == np.float32
        pts = np.asarray(arr, dtype=np.float32 if use32 else np.float64).reshape(-1, 3)
        x = (pts - self._box_lo32) * self._inv_pitch32 if use32 else (pts - self._box_lo) * (1.0 / self.pitch)
        xc = np.clip(x, 0.0, self._hi32 if use32 else self._hi)
        i0 = np.clip(np.floor(xc).astype(np.intp), 0, self._i0_max)
        fx = (f := xc - i0)[:, 0]
        fy = f[:, 1]
        fz = f[:, 2]
        wx = 1.0 - fx
        wy = 1.0 - fy
        wz = 1.0 - fz
        b = i0[:, 0] * self._sx + i0[:, 1] * self._sy + i0[:, 2] * self._sz
        fl = self._flat
        dx = self._dx
        dy = self._dy
        dz = self._dz
        b1 = b + dz
        c0 = (fl[b] * wx + fl[b + dx] * fx) * wy + (fl[b + dy] * wx + fl[b + dx + dy] * fx) * fy
        c1 = (fl[b1] * wx + fl[b1 + dx] * fx) * wy + (fl[b1 + dy] * wx + fl[b1 + dx + dy] * fx) * fy
        out, dx_out = (c0 * wz + c1 * fz).astype(np.float64), x - xc
        if (dx_out != 0.0).any():
            out += np.sqrt(np.einsum("ni,ni->n", dx_out, dx_out)).astype(np.float64) * self.pitch
        return out.reshape(arr.shape[:-1])

    @classmethod
    def build(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        cavity: bool,
        label: str = "object",
        cache: bool = True,
        pocket_points: np.ndarray | None = None,
        pocket_seed_m: float = 6e-3,
        pocket_radius_m: float = 10e-3,
    ) -> ObjectSDF:
        """Grid over the mesh's box plus 3 cm (cached under ``<cache>/hoi/sdf``). ``cavity``: the inside is the
        cavity-filled solid; with ``pocket_points`` (human hand vertices in the object frame, the union over a clip)
        that solid minus the pocket the hand occupies in the cavity."""
        import trimesh
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
        from extreme_motion_retargeting.geometry.cavity import cavity_fill, hand_free_solid, shell_solid

        pocket = cavity and pocket_points is not None
        v_bytes = np.ascontiguousarray(vertices, np.float32).tobytes()
        f_bytes = np.ascontiguousarray(faces, np.int64).tobytes()
        h = hashlib.sha1(
            json.dumps(
                {
                    "v": SDF_VERSION,
                    "pitch": SDF_PITCH,
                    "margin": SDF_MARGIN,
                    "cavity": bool(cavity),
                    "pocket": bool(pocket),
                    **({"seed": float(pocket_seed_m), "radius": float(pocket_radius_m)} if pocket else {}),
                }
            ).encode()
        )
        h.update(v_bytes + f_bytes + (np.ascontiguousarray(pocket_points, np.float32).tobytes() if pocket else b""))
        mkey = str(
            path := paths.CACHE_DIR / "hoi" / "sdf" / f"{label}{'_handfree' if pocket else ''}_{h.hexdigest()[:16]}.npz"
        )
        if cache and mkey in _SDF_MEMO:
            return _SDF_MEMO[mkey]
        if cache and path.is_file():
            with np.load(path) as d:
                out = cls(
                    d["origin"], float(d["pitch"]), d["grid"], json.loads(str(d["info"])) if "info" in d.files else {}
                )
            if len(_SDF_MEMO) >= 16:
                _SDF_MEMO.popitem(last=False)
            _SDF_MEMO[mkey] = out
            return out
        mesh, base_key = trimesh.Trimesh(vertices, faces, process=False), hashlib.sha1(v_bytes + f_bytes).digest()
        if base_key in _SDF_BASE_MEMO:
            lo, shape, dist, in_shell = _SDF_BASE_MEMO[base_key]
            nodes = np.stack(
                np.meshgrid(*(lo[k] + SDF_PITCH * np.arange(shape[k]) for k in range(3)), indexing="ij"), -1
            ).reshape(-1, 3)
        else:
            lo = vertices.min(0) - SDF_MARGIN
            shape = np.ceil((vertices.max(0) + SDF_MARGIN - lo) / SDF_PITCH).astype(int) + 1
            nodes = np.stack(
                np.meshgrid(*(lo[k] + SDF_PITCH * np.arange(shape[k]) for k in range(3)), indexing="ij"), -1
            ).reshape(-1, 3)
            surf, _ = trimesh.sample.sample_surface(
                mesh, int(min(3_000_000, max(50_000, mesh.area / 0.0004**2))), seed=0
            )
            pts_surf, occ = np.concatenate([np.asarray(surf), vertices]), np.zeros(tuple(shape), dtype=bool)
            ijk_s = np.clip(np.rint((pts_surf - lo) / SDF_PITCH).astype(int), 0, shape - 1)
            occ[ijk_s[:, 0], ijk_s[:, 1], ijk_s[:, 2]] = True
            near_mask = distance_transform_edt(~occ).reshape(-1) * SDF_PITCH <= (SDF_BAND + 2.0 * SDF_PITCH)
            dist = np.full(len(nodes), np.inf)
            if near_mask.any():
                dist[near_mask], _ = cKDTree(pts_surf, leafsize=32).query(
                    nodes[near_mask], distance_upper_bound=SDF_BAND
                )
            if (far := ~np.isfinite(dist)).any():
                dist[far] = SDF_BAND + distance_transform_edt(far.reshape(tuple(shape))).reshape(-1)[far] * SDF_PITCH
            s_lo, shell = shell_solid(mesh, 1e-3)
            ijk = np.rint((nodes - s_lo) / 1e-3).astype(int)
            ok = np.all((ijk >= 0) & (ijk < np.asarray(shell.shape)), axis=1)
            in_shell = np.zeros(len(nodes), dtype=bool)
            in_shell[ok] = shell[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]]
            if len(_SDF_BASE_MEMO) >= 6:
                _SDF_BASE_MEMO.popitem(last=False)
            _SDF_BASE_MEMO[base_key] = (lo, shape, dist, in_shell)
        sdf, info = np.where(in_shell, -dist, dist), {}
        if cavity:
            solid = cavity_fill(mesh, 1e-3)
            if pocket:
                solid, info = hand_free_solid(
                    solid, mesh, np.asarray(pocket_points, float), seed_m=pocket_seed_m, radius_m=pocket_radius_m
                )
            ijk_f = np.rint((nodes - np.asarray(solid.origin)) / 1e-3).astype(int)
            ok_f = np.all((ijk_f >= 0) & (ijk_f < np.asarray(solid.filled.shape)), axis=1)
            in_fill = np.zeros(len(nodes), dtype=bool)
            in_fill[ok_f] = solid.filled[ijk_f[ok_f, 0], ijk_f[ok_f, 1], ijk_f[ok_f, 2]]
            if in_fill.any():
                fi, sdf = np.flatnonzero(in_fill), sdf.copy()
                sdf[fi] = -np.maximum(np.where(in_shell[fi], dist[fi], 0.0), solid.depth(nodes[fi]))
        out = cls(lo, SDF_PITCH, sdf.reshape(tuple(shape)).astype(np.float32), info)
        if cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
            np.savez_compressed(
                tmp, origin=out.origin, pitch=np.asarray(out.pitch), grid=out.grid, info=np.asarray(json.dumps(info))
            )
            os.replace(tmp, path)
            if len(_SDF_MEMO) >= 16:
                _SDF_MEMO.popitem(last=False)
            _SDF_MEMO[mkey] = out
        return out


def _memo_put(ctx: Any, key: tuple, val: Any, cap: int) -> Any:
    if len(old := [k for k in ctx.extra if isinstance(k, tuple) and k[0] == key[0]]) >= cap:
        ctx.extra.pop(old[0], None)
    ctx.extra[key] = val
    return val


def box_sdf(half: np.ndarray, local: np.ndarray) -> np.ndarray:
    """Signed distance (m) of points ``local [..., 3]`` to a box of half extents ``half [3]`` centred at the origin
    (negative inside)."""
    q = np.abs(local) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(-1), 0.0)


@dataclass
class RobotContext:
    """The robot's evaluation model and its sample sets (built once per robot)."""

    name: str
    mj: Any
    hand_cfg: Any
    hand_robot: Any
    samples_local: np.ndarray
    samples_geom: np.ndarray
    sample_kind: np.ndarray
    hand_bodies: dict[str, set[int]]
    head_geom: int | None
    palm_body: dict[str, int]
    finger_hulls: Any = None
    sample_parts: np.ndarray | None = None
    mano_parts: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def pocket_params(th: dict[str, Any]) -> dict[str, float]:
    """The open-cavity pocket from the metric config's thresholds: seed distance from the wall and radius
    (``open_cavity_seed_mm`` / ``open_cavity_radius_mm``; defaults 6 / 10 mm), as :meth:`ObjectSDF.build` keywords."""
    return {
        "pocket_seed_m": 1e-3 * float(th.get("open_cavity_seed_mm", 6.0)),
        "pocket_radius_m": 1e-3 * float(th.get("open_cavity_radius_mm", 10.0)),
    }


def build_context(robot: str = "unitree_g1_sharpa_wave", mj: Any = None) -> RobotContext:
    """The evaluator's model of ``robot`` with its surface samples (cached on disk). ``mj``: a built, unused
    :class:`~extreme_motion_retargeting.eval.robot_model.MjRobotModel` of the same robot to take instead of building
    one."""
    import mujoco
    import scipy
    import torch
    import trimesh
    from extreme_motion_retargeting.array_cache import array_key, cached_arrays
    from extreme_motion_retargeting.eval import robot_model as rm
    from extreme_motion_retargeting.eval.robot_model import MjRobotModel, geom_points
    from extreme_motion_retargeting.robots import RobotHand
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_links

    mj = MjRobotModel(robot) if mj is None else mj
    m, hoi = mj.model, HOIRobotConfig.load(robot)
    hand_bodies = {
        s: {m.body(n).id for n in hand_links(hoi, s) if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
        for s in SIDES
    }
    head_mesh = mj.config.evaluation.get("head_mesh", "head_link")
    head = [
        g
        for g in mj.eval_geoms + mj.visual_geoms
        if m.geom_dataid[g] >= 0
        and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
        and m.mesh(m.geom_dataid[g]).name == head_mesh
    ]
    head_geom = head[0] if head else None

    def samples() -> dict[str, np.ndarray]:
        loc = []
        gid = []
        kind = []
        for g in mj.eval_geoms:
            side = next((k for k, s in enumerate(SIDES) if int(m.geom_bodyid[g]) in hand_bodies[s]), None)
            pts = hull_samples(
                *geom_points(m, g),
                HAND_SPACING if side is not None else BODY_SPACING,
                800 if side is not None else 600,
                seed=g,
            )
            loc.append(pts)
            gid.append(np.full(len(pts), g))
            kind.append(np.full(len(pts), 0 if side is None else 1 + side))
        if head_geom is not None and head_geom not in mj.eval_geoms:
            pts = hull_samples(*geom_points(m, head_geom), BODY_SPACING, 600)
            loc.append(pts)
            gid.append(np.full(len(pts), head_geom))
            kind.append(np.full(len(pts), 3))
        return {"loc": np.concatenate(loc), "gid": np.concatenate(gid), "kind": np.concatenate(kind)}

    blob = np.empty(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, None, blob)
    key = array_key(
        blob,
        [int(g) for g in mj.eval_geoms],
        {s: sorted(hand_bodies[s]) for s in SIDES},
        head_geom,
        (
            "hoi_context_samples_v1",
            HAND_SPACING,
            BODY_SPACING,
            rm.box_vertices,
            rm.cylinder_vertices,
            rm._mesh_vertices,
        ),
        np.__version__,
        scipy.__version__,
        trimesh.__version__,
    )
    smp = cached_arrays("hoi_context_samples", key, samples)
    palm_body = {s: m.body(hoi.hand_name(hoi.hand_config().palm_link, s)).id for s in SIDES}
    ctx = RobotContext(
        robot,
        mj,
        hoi,
        RobotHand.from_config(hoi.hand, dtype=torch.float64),
        smp["loc"].copy(),
        smp["gid"].copy(),
        smp["kind"].copy(),
        hand_bodies,
        head_geom,
        palm_body,
    )
    if head_geom is not None and head_geom in mj.eval_geoms:
        ctx.sample_kind[ctx.samples_geom == head_geom] = 3
    return ctx


def _finger_metrics(ctx: RobotContext) -> None:
    if ctx.finger_hulls is not None:
        return
    from scipy.spatial import ConvexHull
    from extreme_motion_retargeting.human.mano import resolve_mano_path

    robot, parts = ctx.hand_robot, ("palm", "thumb", "index", "middle", "ring", "pinky")
    link = robot.hand_surface_link_index.cpu().numpy()

    def part(n: str) -> int:
        if m := re.fullmatch(r"Link_([1-5])\d[RL]|finger([1-5])\d_link", n):
            return int(m.group(1) or m.group(2))
        return next(
            (
                k
                for k, f in enumerate(parts[1:], 1)
                if (f"_{f}_" in n or n.startswith(f"{f}_")) and not n.endswith("pinky_MC")
            ),
            0,
        )

    ctx.sample_parts = np.array([part(robot.link_names[i]) for i in link])
    local = robot.hand_surface_local.double().numpy()
    hulls = []
    link_groups = []
    for li in np.unique(link):
        sel = link == li
        if ((sp_sel := ctx.sample_parts[sel]) > 0).any():
            idx = np.flatnonzero(sel)[sp_sel > 0]
            for pk in np.unique(sp_sel[sp_sel > 0]):
                sub = idx[sp_sel[sp_sel > 0] == pk]
                c_sub = local[sub].mean(0)
                link_groups.append(
                    (int(li), int(pk), c_sub, float(np.linalg.norm(local[sub] - c_sub, axis=1).max()), sub)
                )
        if (k := int(np.bincount(sp_sel).argmax())) > 0 and sel.sum() >= 8:
            pts_l = local[sel]
            c = pts_l.mean(0)
            hulls.append(
                (
                    int(li),
                    ConvexHull(pts_l).equations,
                    c,
                    float(np.linalg.norm(pts_l - c, axis=1).max()),
                    k,
                    pts_l.min(0),
                    pts_l.max(0),
                )
            )
    ctx.finger_hulls, ctx.extra["_finger_link_groups"] = hulls, link_groups
    try:
        import smplx

        mano = smplx.MANO(model_path=str(resolve_mano_path(None)), is_rhand=True, use_pca=False)
        jp = np.array([0] + [parts.index(f) for f in ("index", "middle", "pinky", "ring", "thumb") for _ in range(3)])
        ctx.mano_parts = jp[np.argmax(mano.lbs_weights.detach().cpu().numpy(), 1)]
    except Exception as exc:
        ctx.extra["mano_error"] = type(exc).__name__


def _finger_self_depth_mm(ctx: RobotContext, P: np.ndarray, S: np.ndarray) -> np.ndarray:
    out = np.zeros(len(S))
    if not ctx.finger_hulls:
        return out
    groups, local = ctx.extra["_finger_link_groups"], ctx.hand_robot.hand_surface_local.double().numpy()
    g_li, g_pk = np.array([g[0] for g in groups], np.intp), np.array([g[1] for g in groups], np.intp)
    g_c = np.array([g[2] for g in groups], float)
    g_r = np.array([g[3] for g in groups], float)
    g_pts = [np.ascontiguousarray(local[g[4]]) for g in groups]
    P_g = P[:, g_li]
    g_cw = P_g[:, :, :3, 3] + np.einsum("tgij,gj->tgi", P_g[:, :, :3, :3], g_c)
    for li, eq, c, r, k, h_lo, h_hi in ctx.finger_hulls:
        if not len(other := np.flatnonzero(g_pk != k)):
            continue
        R_i = P[:, li, :3, :3]
        o_i = P[:, li, :3, 3]
        eq_n = eq[:, :3].T
        eq_b = eq[:, 3]
        hit_g = (
            np.sum((g_cw[:, other] - (o_i + np.einsum("tij,j->ti", R_i, c))[:, None]) ** 2, axis=-1)
            < (r + g_r[other])[None, :] ** 2
        )
        for j_col in np.flatnonzero(hit_g.any(0)):
            fr, g_idx = np.flatnonzero(hit_g[:, j_col]), int(other[j_col])
            lj = int(g_li[g_idx])
            Ri_f = R_i[fr]
            oi_f = o_i[fr]
            X_li = (
                g_pts[g_idx] @ np.einsum("tki,tkj->tij", Ri_f, P[fr, lj, :3, :3]).transpose(0, 2, 1)
                + np.einsum("tki,tk->ti", Ri_f, P[fr, lj, :3, 3] - oi_f)[:, None, :]
            )
            ti, mi = np.nonzero(np.all((X_li >= h_lo) & (X_li <= h_hi), axis=-1))
            if not len(ti):
                continue
            pen = -(X_li[ti, mi] @ eq_n + eq_b).max(1) * 1e3
            pos = pen > 0.0
            if pos.any():
                np.maximum.at(out, fr[ti[pos]], pen[pos])
    return out


def _mesh_digest(meshes: list[Any]) -> str:
    """A digest of the meshes' full vertices and faces (shapes included): a key for the in-process memos, so a
    re-triangulated or winding-flipped mesh with the same vertices never hits another mesh's entry."""
    h = hashlib.sha1()
    for m in meshes:
        v, f = np.ascontiguousarray(m.vertices, dtype=np.float32), np.ascontiguousarray(m.faces, dtype=np.int32)
        h.update(f"{v.shape}:{f.shape}:".encode() + v.tobytes() + f.tobytes())
    return h.hexdigest()[:16]


def _body_trees(ctx: RobotContext, bodies: list[Any]) -> tuple[list[Any], np.ndarray, list[int]]:
    import trimesh
    from scipy.spatial import cKDTree

    if (tkey := ("_body_trees", _mesh_digest([b.mesh for b in bodies]))) in ctx.extra:
        return ctx.extra[tkey]
    trees = []
    areas = []
    offsets = []
    off = 0
    for b in bodies:
        V, F = np.asarray(b.mesh.vertices, float), np.asarray(b.mesh.faces, np.int64)
        a, fa = np.zeros(len(V), float), trimesh.Trimesh(V, F, process=False).area_faces
        for k in range(3):
            np.add.at(a, F[:, k], fa / 3.0)
        areas.append(a)
        trees.append((V, V.min(0), V.max(0), cKDTree(V, leafsize=32)))
        offsets.append(off)
        off += len(V)
    return _memo_put(ctx, tkey, (trees, np.concatenate(areas), offsets), 16)


def _human_contact_sets(ctx: RobotContext, dex_clip: Any, tau: float) -> tuple[list[set], np.ndarray]:
    from extreme_motion_retargeting.array_cache import array_key, cached_arrays
    from extreme_motion_retargeting.datasets.bodies import object_bodies

    ep = dex_clip.episode
    hand = dex_clip.hand
    bodies = object_bodies(dex_clip.episode)
    hv_all, faces = np.asarray(hand.vertices, float), np.asarray(hand.faces, np.int64)
    ckey = array_key(
        "hoi_human_f1_v1",
        str(ep.meta.get("sequence")),
        bool(ep.meta.get("mirrored")),
        round(float(tau), 6),
        hv_all.shape,
        faces.shape,
        ctx.mano_parts,
        hv_all[:: max(1, len(hv_all) // 16)].astype(np.float32),
        [
            (
                np.asarray(b.mesh.vertices, np.float32)[:: max(1, len(b.mesh.vertices) // 32)],
                np.asarray(b.poses, np.float32)[:: max(1, len(b.poses) // 16)],
            )
            for b in bodies
        ],
        _mesh_digest([b.mesh for b in bodies]),
    )
    mkey = ("f1_human", ckey)
    cached = ctx.extra.get(mkey)
    if cached is not None:
        return cached

    def build_f1() -> dict[str, np.ndarray]:
        trees, area_arr, offsets = _body_trees(ctx, bodies)
        lab = ctx.mano_parts[faces]
        flab = np.where(lab[:, 1] == lab[:, 2], lab[:, 1], lab[:, 0])
        fr_l = []
        pt_l = []
        vt_l = []
        tau2 = tau * tau
        for (V_b, vlo, vhi, tree_b), b, v_off in zip(trees, bodies, offsets, strict=True):
            Pb = np.asarray(b.poses, dtype=np.float64)
            hv_loc = np.einsum("tvi,tij->tvj", hv_all - Pb[:, None, :3, 3], Pb[:, :3, :3])
            for t in np.flatnonzero(np.all((hv_loc.max(1) >= vlo - tau) & (hv_loc.min(1) <= vhi + tau), axis=1)):
                tri = hv_loc[t][faces]
                tc = tri.mean(1)
                tr_rad = np.sqrt(np.einsum("fki,fki->fk", tri - tc[:, None], tri - tc[:, None]).max(1))
                rmax = float(tr_rad.max())
                if not len(
                    tc_idx := np.flatnonzero(np.all((tc >= vlo - tau - rmax) & (tc <= vhi + tau + rmax), axis=1))
                ):
                    continue
                rad_sub = tau + tr_rad[tc_idx] + 1e-9
                near_m = tree_b.query(tc[tc_idx], distance_upper_bound=tau + rmax + 1e-9)[0] <= rad_sub
                if not near_m.any():
                    continue
                tc_idx, rad_sub = tc_idx[near_m], rad_sub[near_m]
                hits = tree_b.query_ball_point(tc[tc_idx], rad_sub)
                lens = np.array([len(h) for h in hits], dtype=np.intp)
                nz = np.flatnonzero(lens)
                if not len(nz):
                    continue
                vi = np.concatenate([np.asarray(hits[i], dtype=np.intp) for i in nz])
                ti = np.repeat(tc_idx[nz], lens[nz])
                t_lo = tri.min(1) - tau
                t_hi = tri.max(1) + tau
                p_cand = V_b[vi]
                in_b = np.all((p_cand >= t_lo[ti]) & (p_cand <= t_hi[ti]), axis=1)
                if not in_b.any():
                    continue
                vi, ti, p_cand = vi[in_b], ti[in_b], p_cand[in_b]
                d2 = _point_tri_d2(p_cand, tri[ti, 0], tri[ti, 1], tri[ti, 2])
                keep = np.flatnonzero(d2 <= tau2)
                if not len(keep):
                    continue
                vi_k = vi[keep]
                ti_k = ti[keep]
                d2_k = d2[keep]
                order = np.lexsort((ti_k, d2_k, vi_k))
                u_vi, first = np.unique(vi_k[order], return_index=True)
                fr_l.append(np.full(len(u_vi), t, dtype=np.int32))
                pt_l.append(flab[ti_k[order[first]]].astype(np.int32))
                vt_l.append((v_off + u_vi).astype(np.int32))
        return {
            "fr": np.concatenate(fr_l) if fr_l else np.empty(0, np.int32),
            "pt": np.concatenate(pt_l) if pt_l else np.empty(0, np.int32),
            "vt": np.concatenate(vt_l) if vt_l else np.empty(0, np.int32),
            "area": area_arr,
        }

    dat = cached_arrays("hoi_human_f1", ckey, build_f1)
    sets = [set() for _ in range(hand.num_frames)]
    fr_a = dat["fr"]
    pt_a = dat["pt"]
    vt_a = dat["vt"]
    if len(fr_a):
        edges = np.r_[0, np.flatnonzero(np.diff(fr_a)) + 1, len(fr_a)]
        for a, b_e in zip(edges[:-1], edges[1:], strict=True):
            sets[int(fr_a[a])].update(zip(pt_a[a:b_e].tolist(), vt_a[a:b_e].tolist(), strict=True))
    return _memo_put(ctx, mkey, (sets, dat["area"]), 32)


def _contact_f1(ctx: RobotContext, dex_clip: Any, S: np.ndarray, tau: float) -> float | None:
    if ctx.mano_parts is None:
        return None
    from extreme_motion_retargeting.datasets.bodies import object_bodies

    sets, area = _human_contact_sets(ctx, dex_clip, tau)
    bodies = object_bodies(dex_clip.episode)
    trees, _, offsets = _body_trees(ctx, bodies)
    T = len(S)
    sp = ctx.sample_parts
    b_sets = [set() for _ in range(len(S))]
    for (_V_b, vlo, vhi, tree_b), b, v_off in zip(trees, bodies, offsets, strict=True):
        Pb = np.asarray(b.poses, dtype=np.float64)
        S_loc = (S - Pb[:, None, :3, 3]) @ Pb[:, :3, :3]
        lo_pad = vlo - tau
        hi_pad = vhi + tau
        for t in np.flatnonzero(np.all((S_loc.max(1) >= lo_pad) & (S_loc.min(1) <= hi_pad), axis=1)):
            st = S_loc[t]
            if not len(in_box := np.flatnonzero(np.all((st >= lo_pad) & (st <= hi_pad), axis=1))):
                continue
            if not len(in_box := in_box[np.isfinite(tree_b.query(st[in_box], distance_upper_bound=tau + 1e-12)[0])]):
                continue
            Bt = b_sets[t]
            sp_sub = sp[in_box]
            all_hits = tree_b.query_ball_point(st[in_box], tau)
            for kp in np.unique(sp_sub):
                if non_empty := [np.asarray(all_hits[i], np.intp) for i in np.flatnonzero(sp_sub == kp) if all_hits[i]]:
                    Bt.update((int(kp), v_off + v) for v in np.unique(np.concatenate(non_empty)).tolist())
    tp = fp = fn = 0.0
    for H, B in zip(sets[:T], b_sets, strict=True):
        if H or B:
            tp += sum(area[v] for _, v in (H & B)) if (H and B) else 0.0
            fp += sum(area[v] for _, v in (B - H))
            fn += sum(area[v] for _, v in (H - B))
    return None if tp + fn == 0 else float(2 * tp / max(2 * tp + fp + fn, 1e-18))


def hand_shape_errors(kr: np.ndarray, kh: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame E_dir (deg), E_key (% palm length), E_dist (mm), palm orientation error (deg) and MCP-centroid distance
    (mm) of robot keypoints ``kr`` vs human ``kh`` (``[T, 21, 3]``, one scene), the dexterous benchmark's hand-shape
    definitions."""
    from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import palm_frames

    Rr, Rh = palm_frames(kr), palm_frames(kh)

    def feats(kp: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rays = np.einsum("tji,tkj->tki", R, kp[:, list(TIPS)] - kp[:, list(FINGER_BASES)])
        rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
        key = (
            np.einsum("tji,tkj->tki", R, kp[:, list(TIPS)] - kp[:, :1])
            / np.linalg.norm(kp[:, 9] - kp[:, 0], axis=-1)[:, None, None]
        )
        return rays, key, np.linalg.norm(kp[:, list(TIPS[1:])] - kp[:, TIPS[:1]], axis=-1)

    ar, kr_, pr = feats(kr, Rr)
    ah, kh_, ph = feats(kh, Rh)
    return {
        "e_dir": np.degrees(np.arccos(np.clip(np.sum(ar * ah, -1), -1, 1))).mean(1),
        "e_key": 100.0 * np.linalg.norm(kr_ - kh_, axis=-1).mean(1),
        "e_dist": 1e3 * np.abs(pr - ph).mean(1),
        "rot": _rot_angle_deg(Rr, Rh),
        "pos": 1e3 * np.linalg.norm(kr[:, [5, 9, 13, 17]].mean(1) - kh[:, [5, 9, 13, 17]].mean(1), axis=-1),
    }


def load_metrics_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The metric groups, thresholds and gates (``configs/benchmarks/hoi_metrics.json`` by default)."""
    p = Path(path or METRICS_CONFIG)
    return json.loads((p if p.is_absolute() or p.exists() else paths.CONFIG_DIR / p).read_text(encoding="utf-8"))


def _dexterous_metrics(
    ctx: RobotContext,
    hand: Any,
    q: np.ndarray,
    dex: Any,
    pad_finger: list,
    deltas: list,
    S: np.ndarray,
    sdfs: list,
    part_poses: np.ndarray,
    mirrored: bool,
    contact_pen: list | tuple = (),
    free_solid: Any = None,
) -> dict[str, Any]:
    from extreme_motion_retargeting.datasets.bodies import object_bodies
    from extreme_motion_retargeting.datasets.grab import MIRROR_X
    from extreme_motion_retargeting.eval.metrics import (
        _MeshQuery,
        _inside_mesh,
        _watertight_bodies,
        evaluate_trajectory,
    )
    from extreme_motion_retargeting.geometry.mesh import solid_union

    exact = len(object_bodies(dex.episode)) == 1
    out: dict[str, Any] = {"eq18_source": "dexterous" if exact else "grid"}
    if not np.asarray(dex.anchors.active, dtype=bool).any():
        return {**out, "anchor_frames": 0, "eq18_median": None, **{f"contact{dc}": None for dc in deltas}}
    cm = evaluate_trajectory(hand, q, dex.anchors, name=dex.name)
    n = int(cm.num_anchor_frames)
    out.update(
        anchor_frames=n,
        **{
            f"contact{dc}": (
                100.0 * cm.with_delta_c(dc / 1000.0, pad_finger).summary()["n_established"] / n if n else None
            )
            for dc in deltas
        },
    )
    if n == 0:
        return {**out, "eq18_median": None}
    act_frames, link_of_sample = np.flatnonzero(cm.frame_has_anchor), hand.hand_surface_link_index.cpu().numpy()
    num_links, ns = int(link_of_sample.max()) + 1, S.shape[1]
    if exact:
        poses, om = np.asarray(dex.episode.object_poses, float)[act_frames], dex.episode.object_mesh
        local = ((S[act_frames] - poses[:, None, :3, 3]) @ poses[:, :3, :3]).reshape(-1, 3)
        if (mkey := ("_mesh_query", _mesh_digest([om]))) not in ctx.extra:
            um = solid_union(om)
            _memo_put(
                ctx, mkey, (um, _watertight_bodies(um), _MeshQuery(np.asarray(um.vertices), np.asarray(um.faces))), 8
            )
        u_mesh, bodies, query = ctx.extra[mkey]
        cand = np.flatnonzero(np.all((local >= u_mesh.bounds[0]) & (local <= u_mesh.bounds[1]), axis=1))
        if len(cand) and len(sdfs) == 1:
            cand = cand[sdfs[0](local[cand]) <= 3.0 * sdfs[0].pitch]
        link_shell = np.zeros((len(act_frames), num_links), float)
        if len(cand):
            hit = cand[_inside_mesh(local[cand], u_mesh, bodies)]
            if len(hit):
                np.maximum.at(link_shell, (hit // ns, link_of_sample[hit % ns]), query.distance(local[hit]) * 1e3)
        link_filled = link_shell.copy()
        sol = dex.penetration_solid
        if sol is not None:
            cs = np.flatnonzero(np.all((local >= sol.bounds[0]) & (local <= sol.bounds[1]), axis=1))
            if len(cs):
                np.maximum.at(link_filled, (cs // ns, link_of_sample[cs % ns]), sol.depth(local[cs]) * 1e3)
        link_free = link_filled
        if free_solid is not None:
            link_free = link_shell.copy()
            if len(
                cf_ := np.flatnonzero(np.all((local >= free_solid.bounds[0]) & (local <= free_solid.bounds[1]), axis=1))
            ):
                np.maximum.at(link_free, (cf_ // ns, link_of_sample[cf_ % ns]), free_solid.depth(local[cf_]) * 1e3)
    else:
        W, link_filled = (S @ MIRROR_X if mirrored else S), np.zeros((len(act_frames), num_links), float)
        for j, sdf in enumerate(sdfs):
            Pj = part_poses[act_frames, j]
            d_mm = np.maximum(
                -1e3 * sdf(np.einsum("tni,tij->tnj", W[act_frames] - Pj[:, None, :3, 3], Pj[:, :3, :3])), 0.0
            )
            for li in range(num_links):
                if (sel_l := (link_of_sample == li)).any():
                    link_filled[:, li] = np.maximum(link_filled[:, li], d_mm[:, sel_l].max(axis=1))
        link_free = link_filled
    eq18_frames = link_filled.max(axis=1)
    out["eq18_median"] = float(np.median(eq18_frames)) if len(eq18_frames) else None
    if contact_pen:
        r = cm.records
        a_idx = np.searchsorted(act_frames, np.asarray(r.frame))
        li_rec = hand.pad_link_index.cpu().numpy()[np.asarray(r.pad)]
        d_free, d_fill = link_free[a_idx, li_rec], link_filled[a_idx, li_rec]
        ins = np.asarray(r.inside, bool)
        gap = np.asarray(r.gap_mm)
        pal = np.asarray(r.nearest_sample_palmar, bool)
        for m_mm, n_mm in contact_pen:
            for suffix, dd in (("", d_free), ("_filled", d_fill)):
                est = (ins | (gap <= m_mm)) & pal & (dd <= n_mm)
                out[f"n_est_{m_mm}_{n_mm}{suffix}"] = int(est.sum())
                out[f"contact{m_mm}_p{n_mm}{suffix}"] = 100.0 * float(est.mean())
    return out


def human_scene_rows(th: dict[str, Any]) -> list[str]:
    """The rows that map the robot hand into the human's scene through the object frame (dividing its offset by
    ``object_scale``) and so are biased at an object scale != 1; :func:`evaluate_result` sets them to NaN on such a
    result."""
    pairs = [tuple(x) for x in th.get("contact_pen_mm", [])]
    pooled = (
        [f"contact{m}_p{n}{x}" for m, n in pairs for x in ("", "_filled")]
        + [f"contact{dc}" for dc in th.get("contact_delta_mm", [])]
        + [
            "f1_5",
            "eq18_median",
            "wrist_pos_obj",
            "palm_height_median",
            "palm_height_absdiff_median",
            "palm_pos_vs_floating_contact",
            "palm_pos_vs_floating_near",
        ]
    )
    side = [f"n_est_{m}_{n}{x}" for m, n in pairs for x in ("", "_filled")] + [
        "wrist_pos_obj_max",
        "wrist_pos_obj_worst_frame",
        "palm_pos_vs_floating_contact_max",
    ]
    return [f"{s}_{k}" for s in SIDES for k in pooled + side] + [f"hands_{k}" for k in pooled]


def guard_object_scale(
    out: dict[str, Any], th: dict[str, Any], clip: str, scale: float, allow: bool = False
) -> dict[str, Any]:
    """Object-size guard of one metric row ``out`` (in place): nothing at ``scale`` == 1 (within
    :data:`OBJECT_SCALE_TOL`); otherwise a warning, ``object_scale_not_1`` = True and, unless ``allow``, NaN in every
    :func:`human_scene_rows` row the row holds."""
    if abs(float(scale) - 1.0) <= OBJECT_SCALE_TOL:
        return out
    out["object_scale_not_1"], rows = True, [k for k in human_scene_rows(th) if k in out]
    if allow:
        warnings.warn(
            f"{clip}: object_scale {scale:g} != 1; the human-scene rows (Contact@, F1, Eq. 18, wrist / "
            "palm offsets) are kept as asked and are biased (docs/benchmarks/hoi.md: object size is real)",
            stacklevel=3,
        )
        return out
    warnings.warn(
        f"{clip}: object_scale {scale:g} != 1; {len(rows)} human-scene rows (Contact@, F1, Eq. 18, "
        "wrist / palm offsets) set to NaN (docs/benchmarks/hoi.md: object size is real; allow_scaled_object keeps "
        "them)",
        stacklevel=3,
    )
    for k in rows:
        out[k] = None if k.endswith("_worst_frame") else float("nan")
    return out


def human_scale(clip: Any, ctx: RobotContext) -> float:
    """s = robot leg / human leg (hip -> knee -> ankle; the method-independent map of the metric spec)."""
    body = clip.body
    leg_h = np.mean(
        [
            np.linalg.norm(body.rest_point(f"{sd}_knee") - body.rest_point(f"{sd}_hip"))
            + np.linalg.norm(body.rest_point(f"{sd}_ankle") - body.rest_point(f"{sd}_knee"))
            for sd in ("left", "right")
        ]
    )
    if "robot_leg" not in ctx.extra:
        kp = ctx.mj.zero_pose_keypoints()
        ctx.extra["robot_leg"] = float(
            np.mean(
                [
                    np.linalg.norm(kp[f"{k}_knee"] - kp[f"{k}_hip"])
                    + np.linalg.norm(kp[f"{k}_ankle"] - kp[f"{k}_knee"])
                    for k in "lr"
                ]
            )
        )
    return ctx.extra["robot_leg"] / float(leg_h)


def _geom_slices(ctx: RobotContext) -> dict[str, Any]:
    if "_geom_slices" in ctx.extra:
        return ctx.extra["_geom_slices"]
    m = ctx.mj.model
    gid = np.asarray(ctx.samples_geom, np.intp)
    kind = np.asarray(ctx.sample_kind, np.intp)
    loc = np.asarray(ctx.samples_local, float)
    u_geoms = np.unique(gid)
    g_to_u, pairs = {int(g): i for i, g in enumerate(u_geoms)}, gid * 8 + kind
    order = np.argsort(pairs, kind="mergesort")
    p_sorted, loc_sorted = pairs[order], np.ascontiguousarray(loc[order])
    edges = np.r_[0, np.flatnonzero(np.diff(p_sorted)) + 1, len(p_sorted)]
    slices = []
    c_loc = []
    r_loc = []
    p0_loc = []
    sl_u = []
    sl_k = []
    sl_b = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        g = int(gid[order[a]])
        k = int(kind[order[a]])
        pts = loc_sorted[a:b]
        c = pts.mean(0)
        slices.append(pts)
        c_loc.append(c)
        r_loc.append(float(np.linalg.norm(pts - c, axis=1).max()))
        p0_loc.append(pts[0])
        sl_u.append(g_to_u[g])
        sl_k.append(k)
        sl_b.append(int(m.geom_bodyid[g]))
    sl_k_arr = np.asarray(sl_k, np.intp)
    ctx.extra["_geom_slices"] = {
        "u_geoms": u_geoms,
        "slices": slices,
        "c_loc": np.asarray(c_loc, float),
        "r_loc": np.asarray(r_loc, float),
        "p0_loc": np.asarray(p0_loc, float),
        "sl_u": np.asarray(sl_u, np.intp),
        "sl_k": sl_k_arr,
        "foot_slices": [
            [i for i, (b, k) in enumerate(zip(sl_b, sl_k, strict=True)) if b == m.body(fb).id and k == 0]
            for fb in ctx.mj.foot_links
        ],
        "body_slices": np.flatnonzero(sl_k_arr == 0),
        "head_slices": np.flatnonzero(sl_k_arr == 3),
        "hand_slices": [np.flatnonzero(sl_k_arr == 1 + k) for k in range(2)],
    }
    return ctx.extra["_geom_slices"]


def _eval_mj_frames(
    q: np.ndarray,
    Pr: np.ndarray,
    s_obj: float,
    sdfs: list[ObjectSDF],
    hand_sdfs: dict[str, list[ObjectSDF]],
    tab: np.ndarray | None,
    t_center: np.ndarray | None,
    t_half: np.ndarray | None,
    ctx: RobotContext,
) -> dict[str, Any]:
    import mujoco

    mj = ctx.mj
    m = ctx.mj.model
    d = ctx.mj.data
    T = len(q)
    P = len(sdfs)
    gs = _geom_slices(ctx)
    u_geoms = gs["u_geoms"]
    slices = gs["slices"]
    c_loc = gs["c_loc"]
    r_loc = gs["r_loc"]
    p0_loc = gs["p0_loc"]
    sl_u = gs["sl_u"]
    sl_k = gs["sl_k"]
    G_R = np.empty((T, len(u_geoms), 3, 3))
    G_p = np.empty((T, len(u_geoms), 3))
    pen_cls = {c: np.zeros(T) for c in ("body", "hand_body", "hand_hand")}
    self_pairs = {}
    lkeys = ("shoulder_roll_link", "elbow_link", "wrist_roll_link", "hip_roll_link", "knee_link", "ankle_roll_link")
    lids = np.array([[m.body(f"{sd}_{k}").id for sd in ("left", "right")] for k in lkeys], np.intp)
    link_buf = np.empty((T, len(lkeys), 2, 3))
    torso_R = np.zeros((T, 3, 3))
    pelvis_R = np.zeros((T, 3, 3))
    head = np.zeros((T, 3))
    palm = {s: np.zeros((T, 4, 4)) for s in SIDES}
    hand_of_body = {b: s for s in SIDES for b in ctx.hand_bodies[s]}
    torso = m.body(mj.config.evaluation.get("torso_link", "torso_link")).id
    pelvis = m.body(mj.config.root_link).id
    is_eval = np.zeros(m.ngeom, dtype=bool)
    is_eval[list(set(mj.eval_geoms) - set(mj.floor_geoms))] = True
    bnames = [m.body(i).name for i in range(m.nbody)]
    pr = ctx.palm_body["right"]
    pl = ctx.palm_body["left"]

    for t in range(T):
        mj.set_qpos(q[t, :3], q[t, 3:7], q[t, 7:])
        G_R[t] = d.geom_xmat[u_geoms].reshape(-1, 3, 3)
        G_p[t] = d.geom_xpos[u_geoms]
        link_buf[t] = d.xpos[lids]
        torso_R[t], pelvis_R[t] = d.xmat[torso].reshape(3, 3), d.xmat[pelvis].reshape(3, 3)
        if ctx.head_geom is not None:
            head[t] = d.geom_xpos[ctx.head_geom]
        palm["right"][t, :3, :3] = d.xmat[pr].reshape(3, 3)
        palm["right"][t, :3, 3] = d.xpos[pr]
        palm["right"][t, 3, 3] = 1.0
        palm["left"][t, :3, :3] = d.xmat[pl].reshape(3, 3)
        palm["left"][t, :3, 3] = d.xpos[pl]
        palm["left"][t, 3, 3] = 1.0
        mujoco.mj_collision(m, d)
        if d.ncon:
            seen = set()
            for c in d.contact[: d.ncon]:
                g1, g2 = int(c.geom1), int(c.geom2)
                if c.dist >= 0 or not (is_eval[g1] and is_eval[g2]):
                    continue
                b1, b2 = sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))
                h1, h2 = hand_of_body.get(b1), hand_of_body.get(b2)
                if (b1, b2) in mj.excluded_body_pairs or (h1 is not None and h1 == h2):
                    continue
                cls = "body" if h1 is None and h2 is None else "hand_hand" if (h1 and h2) else "hand_body"
                pen_cls[cls][t] = max(pen_cls[cls][t], -c.dist)
                seen.add(f"{bnames[b1]}|{bnames[b2]}")
            for key in seen:
                self_pairs[key] = self_pairs.get(key, 0) + 1

    links = {k: link_buf[:, i] for i, k in enumerate(lkeys)}
    C_w = np.einsum("tsij,sj->tsi", G_R[:, sl_u], c_loc) + G_p[:, sl_u]
    P0_w = np.einsum("tsij,sj->tsi", G_R[:, sl_u], p0_loc) + G_p[:, sl_u]
    floor = np.zeros(T)
    foot_low = np.full((T, 2), np.inf)
    hand_tab = np.zeros((T, 2))
    body_tab = np.zeros(T)
    for t, s in zip(*np.nonzero((C_w[:, :, 2] - r_loc[None, :]) < 0.0), strict=True):
        floor[t] = max(floor[t], -float((slices[s] @ G_R[t, sl_u[s], 2, :] + G_p[t, sl_u[s], 2]).min()))
    for k in range(2):
        for s in gs["foot_slices"][k]:
            foot_low[:, k] = np.minimum(
                foot_low[:, k], (slices[s] @ G_R[:, sl_u[s], 2, :].T + G_p[:, sl_u[s], 2][None, :]).min(0)
            )
    if tab is not None:
        C_tab = np.einsum("tij,tsi->tsj", tab[:, :3, :3], C_w - tab[:, None, :3, 3]) - t_center
        for t, s in zip(*np.nonzero(box_sdf(t_half, C_tab) < r_loc[None, :]), strict=True):
            lt = ((slices[s] @ G_R[t, sl_u[s]].T + G_p[t, sl_u[s]]) - tab[t, :3, 3]) @ tab[t, :3, :3] - t_center
            pen = max(0.0, -float(box_sdf(t_half, lt).min()))
            if sl_k[s] in (0, 3):
                body_tab[t] = max(body_tab[t], pen)
            else:
                hand_tab[t, sl_k[s] - 1] = max(hand_tab[t, sl_k[s] - 1], pen)

    hand_min = np.full((T, 2, P), np.inf)
    hand_min_filled = np.full((T, 2, P), np.inf)
    body_obj = np.zeros(T)
    head_pen = np.zeros(T)
    head_min = np.full(T, np.inf)
    b_sl = gs["body_slices"]
    h_sl = gs["head_slices"]
    inv_s = 1.0 / s_obj
    r_part = r_loc / s_obj

    def min_hand_sdf(
        sdf_fn: ObjectSDF,
        Ch: np.ndarray,
        P0h: np.ndarray,
        rh_lip: np.ndarray,
        hs: np.ndarray,
        GR_p: np.ndarray,
        Gp_p: np.ndarray,
        zero_ub: bool = False,
    ) -> np.ndarray:
        d_ch, p0_d = sdf_fn(Ch), sdf_fn(P0h).min(1)
        out_m, ub = p0_d * s_obj, (np.zeros(T) if zero_ub else np.minimum(p0_d, (d_ch + rh_lip[None, :]).min(1)))
        keep = (d_ch - rh_lip[None, :]) <= ub[:, None] + 1e-12
        for hi in np.flatnonzero(keep.any(0)):
            fr_h, s = np.flatnonzero(keep[:, hi]), hs[hi]
            u = sl_u[s]
            out_m[fr_h] = np.minimum(
                out_m[fr_h], sdf_fn(slices[s] @ GR_p[fr_h, u].transpose(0, 2, 1) + Gp_p[fr_h, None, u]).min(1) * s_obj
            )
        return out_m

    for j, sdf in enumerate(sdfs):
        Rj = Pr[:, j, :3, :3]
        pj = Pr[:, j, :3, 3]
        lip_pad = 3.0 * sdf.pitch
        GR_p = np.einsum("tki,tukj->tuij", Rj, G_R) * inv_s
        Gp_p = np.einsum("tki,tuk->tui", Rj, G_p - pj[:, None, :]) * inv_s
        C_part = np.einsum("tij,tsi->tsj", Rj, C_w - pj[:, None, :]) * inv_s
        P0_part = np.einsum("tij,tsi->tsj", Rj, P0_w - pj[:, None, :]) * inv_s
        for s in h_sl:
            u = sl_u[s]
            sd_h = sdf(slices[s] @ GR_p[:, u].transpose(0, 2, 1) + Gp_p[:, None, u]).min(1) * s_obj
            head_min, head_pen, body_obj = (
                np.minimum(head_min, sd_h),
                np.maximum(head_pen, -sd_h),
                np.maximum(body_obj, -sd_h),
            )
        if len(b_sl) and sdf._has_neg:
            Cb, rb = C_part[:, b_sl], r_part[b_sl]
            in_neg = (
                np.linalg.norm(np.maximum(0.0, np.maximum(sdf._neg_lo - Cb, Cb - sdf._neg_hi)), axis=-1)
                <= rb[None, :] + 1e-9
            )
            if in_neg.any():
                d_cb, (nt, ni) = np.full(Cb.shape[:2], np.inf), np.nonzero(in_neg)
                d_cb[nt, ni] = sdf(Cb[nt, ni])
                cand_b = in_neg & (d_cb <= rb[None, :] + lip_pad)
                for bi in np.flatnonzero(cand_b.any(0)):
                    fr_b, s = np.flatnonzero(cand_b[:, bi]), b_sl[bi]
                    u = sl_u[s]
                    body_obj[fr_b] = np.maximum(
                        body_obj[fr_b],
                        -sdf(slices[s] @ GR_p[fr_b, u].transpose(0, 2, 1) + Gp_p[fr_b, None, u]).min(1) * s_obj,
                    )
        for k, side in enumerate(SIDES):
            if len(hs := gs["hand_slices"][k]):
                Ch = C_part[:, hs]
                P0h = P0_part[:, hs]
                rh_lip = r_part[hs] + lip_pad
                hand_min_filled[:, k, j] = min_hand_sdf(sdf, Ch, P0h, rh_lip, hs, GR_p, Gp_p)
                hand_min[:, k, j] = (
                    hand_min_filled[:, k, j]
                    if hand_sdfs[side] is sdfs
                    else min_hand_sdf(hand_sdfs[side][j], Ch, P0h, rh_lip, hs, GR_p, Gp_p, P == 1)
                )

    return {
        "hand_min": hand_min,
        "hand_min_filled": hand_min_filled,
        "hand_tab": hand_tab,
        "body_obj": body_obj,
        "body_tab": body_tab,
        "head_pen": head_pen,
        "head_min": head_min,
        "floor": floor,
        "pen_cls": pen_cls,
        "self_pairs": self_pairs,
        "links": links,
        "torso_R": torso_R,
        "pelvis_R": pelvis_R,
        "head": head,
        "palm": palm,
        "foot_low": foot_low,
    }


def evaluate_result(
    result: Any,
    clip: Any,
    ctx: RobotContext,
    *,
    dexterous: bool = True,
    f1: bool = True,
    config: dict[str, Any] | None = None,
    floating_ref: dict[str, np.ndarray] | None = None,
    allow_scaled_object: bool = False,
) -> dict[str, Any]:
    """Metrics of one result against its input clip (the groups of the module docstring; thresholds from ``config``,
    default :func:`load_metrics_config`); JSON-serializable, with the gates. ``floating_ref``: per side the
    floating-hand solve of the clip (``[T, 6 + n]``, the hand's scene, mirrored for the left), the reference of the
    palm-vs-floating rows; ``f1``: compute the contact F1 rows."""
    from extreme_motion_retargeting.robots.hoi_robot import hand_joints

    cfg = config or load_metrics_config()
    th, fr = cfg["thresholds"], np.asarray(result.frames, dtype=np.int64)
    T = len(fr)
    fps = float(result.fps or FPS_DEFAULT)
    names = list(ctx.mj.joint_names)
    if set(names) - set(result.joint_names):
        raise ValueError(f"{result.clip}: result lacks joints {sorted(set(names) - set(result.joint_names))[:4]}")
    if (src := (result.meta.get("input") or {}).get("source_frames")) is not None and list(src) != list(
        clip.meta.get("source_frames", src)
    ):
        raise ValueError(
            f"{result.clip}: the result was made on other source frames than the clip loaded here "
            "(another window or crop); score it with the clip list it was made from"
        )
    dof = result.joints(names)
    q = np.concatenate([result.q[:, :7], dof], axis=1)
    O = result.object_poses
    s_obj = float(result.object_scale)
    clip_parts = list(clip.parts)
    P = len(clip_parts)
    Pr = result.part_poses if len(result.part_names) == len(clip_parts) else result.parts_like(O, clip, fr)
    open_cavity, obj_name = bool(clip.meta.get("object_open_cavity", False)), clip.meta.get("object", "object")
    sdfs = [ObjectSDF.build(p.vertices, p.faces, open_cavity, label=f"{obj_name}_{p.name}") for p in clip_parts]
    hand_free = open_cavity and th.get("open_cavity_depth", "filled") == "hand_free"
    pocket_kw = pocket_params(th)
    hand_sdfs = {s: sdfs for s in SIDES}
    pocket_cm3 = {}
    if hand_free:
        Pc = clip.part_poses()
        for s in SIDES:
            V = np.asarray(clip.hands[s].vertices, np.float64)
            hand_sdfs[s] = [
                ObjectSDF.build(
                    p.vertices,
                    p.faces,
                    True,
                    label=f"{obj_name}_{p.name}_{s}",
                    pocket_points=np.einsum("tvi,tij->tvj", V - Pc[:, j, None, :3, 3], Pc[:, j, :3, :3]).reshape(-1, 3),
                    **pocket_kw,
                )
                for j, p in enumerate(clip_parts)
            ]
            pocket_cm3[s] = float(sum(g.info.get("pocket_cm3", 0.0) for g in hand_sdfs[s]))
    tab = t_center = t_half = top_z = None
    if result.table_poses is not None and clip.table_vertices is not None:
        tab, tv = result.table_poses, clip.table_vertices * float(result.table_scale)
        t_lo, t_hi = tv.min(0), tv.max(0)
        t_half, t_center = 0.5 * (t_hi - t_lo), 0.5 * (t_hi + t_lo)
        k = int(np.argmin(t_half))
        t_center[k] += (-np.sign(tab[0, 2, k]) or -1.0) * 0.5 * float(th["table_slab_m"])
        t_half[k] += 0.5 * float(th["table_slab_m"])
        top_z = float((tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max())
    mj_res, s_h = _eval_mj_frames(q, Pr, s_obj, sdfs, hand_sdfs, tab, t_center, t_half, ctx), human_scale(clip, ctx)
    out: dict[str, Any] = {
        "clip": result.clip,
        "method": result.method,
        "robot": result.robot,
        "frames": int(T),
        "fps": fps,
        "object": clip.meta.get("object"),
        "dataset": clip.meta.get("dataset"),
        "tags": list(getattr(clip, "tags", [])),
        "parts": [p.name for p in clip_parts],
        "object_scale": s_obj,
        "s": s_h,
    }

    hand_min = mj_res["hand_min"]
    hand_min_filled = mj_res["hand_min_filled"]
    hand_tab = mj_res["hand_tab"]
    palm = mj_res["palm"]
    hm_all, Ph = hand_min_filled.min(2), clip.part_poses()[fr]
    cf = {s: np.asarray(clip.contact_frames[s], dtype=bool)[fr] for s in SIDES}
    free = {s: _free_frames(np.asarray(clip.contact_frames[s], bool), int(th["free_margin_frames"]))[fr] for s in SIDES}
    pooled, false_c = {mm: [] for mm in th["within_mm"]}, []
    for k, s in enumerate(SIDES):
        out[f"{s}_contact_frames"], out[f"{s}_free_frames"] = int(cf[s].sum()), int(free[s].sum())
        for mm in th["within_mm"]:
            pooled[mm].append(w := hm_all[cf[s], k] < mm / 1000.0)
            out[f"{s}_within{mm}"] = _pct(w)
        false_c.append(fc := hm_all[free[s], k] < float(th["false_contact_mm"]) / 1000.0)
        out[f"{s}_false_contact"] = _pct(fc)
        for j, part in enumerate(clip_parts) if P > 1 else ():
            out[f"{s}_part_{part.name}_obj_max"] = float(1e3 * max(0.0, -hand_min[:, k, j].min()))
            out[f"{s}_part_{part.name}_gap_contact_median"] = (
                1e3 * float(np.median(np.maximum(hand_min[cf[s], k, j], 0))) if cf[s].any() else None
            )

    near_m = 1e-3 * float(th.get("near_mm", 10))
    far_m = 1e-3 * float(th.get("far_mm", 30))
    far_fc_m = 1e-3 * float(th.get("far_false_contact_mm", 5))
    h_dist = np.full((T, 2), np.inf)
    for k, s in enumerate(SIDES):
        Vh = np.asarray(clip.hands[s].vertices, np.float64)[fr]
        ch = Vh.mean(1)
        rh = np.sqrt(np.einsum("tvi,tvi->tv", Vh - ch[:, None], Vh - ch[:, None]).max(1))
        for j, sdf in enumerate(sdfs):
            dc = sdf(np.einsum("ti,tij->tj", ch - Ph[:, j, :3, 3], Ph[:, j, :3, :3]))
            h_dist[:, k] = np.minimum(h_dist[:, k], dc + rh + 3.0 * sdf.pitch)
            if len(act := np.flatnonzero(dc - rh - 3.0 * sdf.pitch <= max(near_m, far_m) + 1e-6)):
                h_dist[act, k] = np.minimum(
                    h_dist[act, k],
                    sdf(np.einsum("tvi,tij->tvj", Vh[act] - Ph[act, j, None, :3, 3], Ph[act, j, :3, :3])).min(1),
                )
    near = {s: h_dist[:, k] < near_m for k, s in enumerate(SIDES)}
    near_w = []
    far_fc = []
    hover_m = 1e-3 * float(th.get("hover_mm", 30))
    run_lim = int(th.get("hover_run_frames", 5))
    fa_min = int(th.get("far_false_contact_min_frames", 20))
    for k, s in enumerate(SIDES):
        nr = near[s]
        fa = h_dist[:, k] > far_m
        dist = hm_all[:, k]
        near_w.append(w := dist[nr] < near_m)
        far_fc.append(f_ := dist[fa] < far_fc_m)
        runs, wf = _runs(nr & (dist > hover_m)), (int(np.flatnonzero(nr)[np.argmax(dist[nr])]) if nr.any() else None)
        out.update(
            {
                f"{s}_near_frames": int(nr.sum()),
                f"{s}_near_no_anchor_frames": int((nr & ~cf[s]).sum()),
                f"{s}_near_within10": _pct(w),
                f"{s}_far_false_contact": _pct(f_),
                f"{s}_far_frames": int(fa.sum()),
                f"{s}_far_false_contact_frames": int(f_.sum()),
                f"{s}_near_hover_run_max": max((b - a for a, b in runs), default=0),
                f"{s}_hover_break_list": [t for a, b in runs if b - a > run_lim for t in range(a, b)],
                f"{s}_near_dist_max": 1e3 * float(dist[wf]) if wf is not None else None,
                f"{s}_near_dist_worst_frame": wf,
            }
        )
    nd = [out[f"{s}_near_dist_max"] for s in SIDES if out[f"{s}_near_dist_max"] is not None]
    nw = [out[f"{s}_near_within10"] for s in SIDES if out[f"{s}_near_frames"] > 0]
    ff = [out[f"{s}_far_false_contact"] for s in SIDES if out[f"{s}_far_frames"] >= fa_min]
    both = cf["right"] & cf["left"]
    sync = float(th["bimanual_sync_mm"]) / 1000.0
    wh = [out[f"{s}_within10"] for s in SIDES if out[f"{s}_contact_frames"] > 0]
    out.update(
        hands_near_frames=int(sum(out[f"{s}_near_frames"] for s in SIDES)),
        hands_near_no_anchor_frames=int(sum(out[f"{s}_near_no_anchor_frames"] for s in SIDES)),
        hands_near_within10=_pct(np.concatenate(near_w)),
        hands_far_frames=int(sum(out[f"{s}_far_frames"] for s in SIDES)),
        hands_far_false_contact_frames=int(sum(out[f"{s}_far_false_contact_frames"] for s in SIDES)),
        hands_far_false_contact=_pct(np.concatenate(far_fc)),
        hands_near_hover_run_max=max(out[f"{s}_near_hover_run_max"] for s in SIDES),
        hands_near_dist_max=max(nd) if nd else None,
        gate_near_within10_min=min(nw) if nw else None,
        gate_far_false_contact_max=max(ff) if ff else None,
        **{f"hands_within{mm}": _pct(np.concatenate(pooled[mm])) for mm in th["within_mm"]},
        hands_contact_frames=int(sum(cf[s].sum() for s in SIDES)),
        hands_free_frames=int(sum(free[s].sum() for s in SIDES)),
        hands_false_contact=_pct(np.concatenate(false_c)),
        bimanual_frames=int(both.sum()),
        bimanual_sync=_pct((hm_all[both, 0] < sync) & (hm_all[both, 1] < sync)) if both.any() else None,
        gate_within10_min=min(wh) if wh else None,
        open_cavity_depth="hand_free" if hand_free else ("filled" if open_cavity else "mesh"),
        **{f"{s}_pocket_cm3": pocket_cm3.get(s) for s in SIDES},
        **{f"{s}_hand_table_max": float(1e3 * hand_tab[:, k].max()) for k, s in enumerate(SIDES)},
    )
    lo_mm, mid_mm, hi_mm = th["hand_pen_frames_mm"]
    for suffix, hmin in (("", hand_min), ("_filled", hand_min_filled)):
        hp = 1e3 * np.maximum(0.0, -hmin.min(2))
        fmax = hp.max(1)
        for k, s in enumerate(SIDES):
            out.update(
                {
                    f"{s}_hand_obj_max{suffix}": float(hp[:, k].max()),
                    f"{s}_hand_obj_p99{suffix}": float(np.percentile(hp[:, k], 99)),
                    f"{s}_hand_obj_frames_gt{mid_mm}{suffix}": int((hp[:, k] > mid_mm).sum()),
                    f"{s}_hand_obj_gt{mid_mm}_list{suffix}": np.flatnonzero(hp[:, k] > mid_mm).tolist(),
                    f"{s}_hand_obj_worst_frame{suffix}": int(np.argmax(hp[:, k])),
                }
            )
        out.update(
            {
                f"hands_obj_max{suffix}": float(fmax.max()),
                f"hands_obj_max_median{suffix}": float(np.median(fmax)),
                f"hands_obj_p99{suffix}": float(np.percentile(fmax, 99)),
                f"hands_obj_frames_gt5{suffix}": int((fmax > mid_mm).sum()),
                **{f"hands_obj_pct_gt{mm}{suffix}": 100.0 * float(np.mean(fmax > mm)) for mm in (lo_mm, mid_mm, hi_mm)},
            }
        )
        if suffix == "":
            c_lo, c_mid, c_hi = (float(x) for x in th.get("hand_obj_class_mm", [4, 5, 7]))
            mx, n5 = float(fmax.max()), int((fmax > c_mid).sum())
            cls = (
                "margin"
                if mx <= c_lo
                else "marginal_pass"
                if mx <= c_mid
                else "marginal_fail"
                if n5 <= int(th.get("hand_obj_marginal_frames", 3)) and mx <= c_hi
                else "fail"
            )
            out.update(hand_obj_class=cls, **{f"hand_obj_class_{c}": int(cls == c) for c in CLASS_LABELS})

    if dexterous and clip.dexterous:
        import torch
        from extreme_motion_retargeting.datasets.grab import MIRROR_X
        from extreme_motion_retargeting.eval.metrics import pad_finger_labels
        from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
        from extreme_motion_retargeting.tasks.hoi.hand_stage import contacted_part
        from extreme_motion_retargeting.tasks.hoi.types import floating_q, invert, mirror_pose, palm_from_floating

        _finger_metrics(ctx)
        hoi, hand = ctx.hand_cfg, ctx.hand_robot
        kp_link = None if (kmap := KEYPOINT_MAPS.get(hoi.hand)) is None else [hand.link_index[n] for n in kmap.links]
        ok_frames = len(fr) == clip.num_frames and np.array_equal(fr, np.arange(clip.num_frames))
        pad_finger, pen_pairs = pad_finger_labels(hand), [tuple(x) for x in th.get("contact_pen_mm", [])]
        for s in SIDES if ok_frames else ():
            dex, rel = clip.dexterous[s], invert(O) @ palm[s]
            rel[:, :3, 3] /= s_obj
            Th, kh = clip.object_poses @ rel, clip.hands[s].keypoints
            if s == "left":
                Th, kh = mirror_pose(Th, hoi.hand_mirror), dex.hand.keypoints
            qh = floating_q(Th, result.joints([hoi.hand_name(n, s) for n in hand.joint_names]))
            with torch.no_grad():
                Pt = hand.link_poses(torch.as_tensor(qh, dtype=hand.dtype))
                S, Pt = hand.hand_surface_world(Pt).double().numpy(), Pt.double().numpy()
            free_solid = None
            if hand_free and dex.penetration_solid is not None and not dex.episode.object_bodies:
                fkey = (
                    "_free_solid",
                    str(dex.episode.meta.get("sequence")),
                    s,
                    int(dex.episode.num_frames),
                    float(pocket_kw["pocket_seed_m"]),
                    float(pocket_kw["pocket_radius_m"]),
                )
                if fkey not in ctx.extra:
                    from extreme_motion_retargeting.geometry.cavity import hand_free_solid
                    from extreme_motion_retargeting.tasks.dexterous.object_parts import points_in_object_frame

                    _memo_put(
                        ctx,
                        fkey,
                        hand_free_solid(
                            dex.penetration_solid,
                            dex.episode.object_mesh,
                            points_in_object_frame(dex.hand.vertices, dex.episode.object_poses),
                            seed_m=pocket_kw["pocket_seed_m"],
                            radius_m=pocket_kw["pocket_radius_m"],
                        )[0],
                        16,
                    )
                free_solid = ctx.extra[fkey]
            dexm = _dexterous_metrics(
                ctx,
                hand,
                qh,
                dex,
                pad_finger,
                th["contact_delta_mm"],
                S,
                sdfs,
                Ph,
                mirrored=s == "left",
                contact_pen=pen_pairs,
                free_solid=free_solid,
            )
            for m_mm, n_mm in pen_pairs:
                for suffix in ("", "_filled"):
                    out[f"{s}_contact{m_mm}_p{n_mm}{suffix}"] = dexm.get(f"contact{m_mm}_p{n_mm}{suffix}")
                    out[f"{s}_n_est_{m_mm}_{n_mm}{suffix}"] = dexm.get(f"n_est_{m_mm}_{n_mm}{suffix}")
            for dc in th["contact_delta_mm"]:
                out[f"{s}_contact{dc}"] = dexm[f"contact{dc}"]
            fs = _finger_self_depth_mm(ctx, Pt, S)
            f1_v = (
                None
                if not f1 or dexm["anchor_frames"] == 0
                else _contact_f1(ctx, dex, S, float(th["f1_tau_mm"]) / 1000.0)
            )
            out.update(
                {
                    f"{s}_anchor_frames": dexm["anchor_frames"],
                    f"{s}_eq18_median": dexm["eq18_median"],
                    f"{s}_eq18_source": dexm["eq18_source"],
                    f"{s}_finger_self_pct_gt2": 100.0 * float(np.mean(fs > float(th["finger_self_mm"]))),
                    f"{s}_finger_self_max": float(fs.max()),
                    f"{s}_f1_5": None if f1_v is None else 100.0 * f1_v,
                }
            )
            if kp_link is None:
                continue
            kr = Pt[:, kp_link][..., :3, 3]
            e = hand_shape_errors(kr, kh)
            c_s = cf[s]
            f_s = free[s]
            for key in ("e_dir", "e_key", "e_dist"):
                out[f"{s}_{key}"] = float(np.mean(e[key]))
                out[f"{s}_{key}_free"] = float(np.mean(e[key][f_s])) if f_s.any() else None
            out[f"{s}_wrist_rot_obj"] = float(np.mean(e["rot"][c_s])) if c_s.any() else None
            out[f"{s}_wrist_pos_obj"] = float(np.mean(e["pos"][c_s])) if c_s.any() else None
            for key, name in (("rot", "wrist_rot_obj"), ("pos", "wrist_pos_obj")):
                w = int(np.flatnonzero(c_s)[np.argmax(e[key][c_s])]) if c_s.any() else None
                out[f"{s}_{name}_max"], out[f"{s}_{name}_worst_frame"] = (
                    (float(e[key][w]), w) if w is not None else (None, None)
                )
            sel = c_s | near[s]

            def height(pts: np.ndarray, side_s: str = s) -> np.ndarray:
                p_m = pts @ MIRROR_X if side_s == "left" else pts
                return np.min(
                    [sdfs[j](((p_m - Ph[:, j, :3, 3])[:, None] @ Ph[:, j, :3, :3])[:, 0]) for j in range(P)], axis=0
                )

            h_r = height(kr[:, [5, 9, 13, 17]].mean(1))
            out[f"{s}_palm_height_median"] = 1e3 * float(np.median(h_r[sel])) if sel.any() else None
            if (qf := None if floating_ref is None else floating_ref.get(s)) is not None and len(qf) == T and sel.any():
                qf = np.asarray(qf, float)
                Tf = mirror_pose(palm_from_floating(qf), hoi.hand_mirror) if s == "left" else palm_from_floating(qf)
                part, ar = contacted_part(clip, s, Tf[:, :3, 3]), np.arange(T)
                f_in, r_in = invert(Ph[ar, part]) @ Tf, invert(Pr[ar, part]) @ palm[s]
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
                fh = height(Pf[:, kp_link][..., :3, 3][:, [5, 9, 13, 17]].mean(1))
                out[f"{s}_palm_height_floating_median"] = 1e3 * float(np.median(fh[sel]))
                out[f"{s}_palm_height_absdiff_median"] = 1e3 * float(np.median(np.abs(h_r[sel] - fh[sel])))
        n_a = {s: out.get(f"{s}_anchor_frames", 0) or 0 for s in SIDES}
        out["hands_anchor_frames"] = int(sum(n_a.values()))
        for m_mm, n_mm in pen_pairs:
            for suffix in ("", "_filled"):
                est = sum(out.get(f"{s}_n_est_{m_mm}_{n_mm}{suffix}") or 0 for s in SIDES)
                out[f"hands_contact{m_mm}_p{n_mm}{suffix}"] = (
                    100.0 * est / out["hands_anchor_frames"] if out["hands_anchor_frames"] else None
                )
        for key in [f"contact{dc}" for dc in th["contact_delta_mm"]] + ["f1_5"]:
            vals = [(out.get(f"{s}_{key}"), n_a[s]) for s in SIDES if out.get(f"{s}_{key}") is not None and n_a[s]]
            out[f"hands_{key}"] = sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None
        for key in (
            "e_dir",
            "e_key",
            "e_dist",
            "e_dir_free",
            "e_key_free",
            "e_dist_free",
            "wrist_rot_obj",
            "wrist_pos_obj",
            "eq18_median",
            "finger_self_pct_gt2",
            "palm_height_median",
            "palm_height_floating_median",
            "palm_height_absdiff_median",
            "palm_rot_vs_floating_contact",
            "palm_rot_vs_floating_near",
            "palm_pos_vs_floating_contact",
            "palm_pos_vs_floating_near",
        ):
            vals = [v for v in (out.get(f"{s}_{key}") for s in SIDES) if v is not None and np.isfinite(v)]
            out[f"hands_{key}"] = float(np.mean(vals)) if vals else None

    guard_object_scale(out, th, result.clip, s_obj, allow=allow_scaled_object)
    body_obj = mj_res["body_obj"]
    body_tab = mj_res["body_tab"]
    floor = mj_res["floor"]
    pen_cls = mj_res["pen_cls"]
    head_pen = mj_res["head_pen"]
    head_min = mj_res["head_min"]
    head = mj_res["head"]
    torso_R = mj_res["torso_R"]
    pelvis_R = mj_res["pelvis_R"]
    links = mj_res["links"]
    foot_low = mj_res["foot_low"]
    out.update(
        body_obj_max=float(1e3 * body_obj.max()),
        body_obj_frames_gt5=int((body_obj > float(th["body_pen_mm"]) / 1000.0).sum()),
        table_max=float(1e3 * max(body_tab.max(), hand_tab.max())),
        body_table_max=float(1e3 * body_tab.max()),
        floor_max=float(1e3 * floor.max()),
        floor_frames_gt10=int((floor > th["floor_mm"][0] / 1000.0).sum()),
        floor_frames_gt2=int((floor > th["floor_mm"][1] / 1000.0).sum()),
        self_body_max=float(1e3 * pen_cls["body"].max()),
        self_body_frames_gt1=int((pen_cls["body"] > float(th["self_mm"]) / 1000.0).sum()),
        hand_body_max=float(1e3 * pen_cls["hand_body"].max()),
        hand_hand_max=float(1e3 * pen_cls["hand_hand"].max()),
        self_max=float(1e3 * max(pen_cls["body"].max(), pen_cls["hand_body"].max())),
        self_pairs=dict(sorted(mj_res["self_pairs"].items(), key=lambda kv: -kv[1])[:8]),
        head_pen_max=float(1e3 * head_pen.max()),
    )
    body = clip.body
    J, Oh = body.positions[fr], clip.object_poses[fr]
    hj, ho = J[:, body.index("head")], Oh[:, :3, 3]
    dh_all = np.linalg.norm(ho - hj, axis=1)
    hph, hn = dh_all < float(th["head_phase_m"]), dh_all < float(th.get("head_near_m", 0.2))
    out["head_phase_frames"] = int(hph.sum())
    if hph.any() and ctx.head_geom is not None:
        out["head_dist_robot"] = 1e3 * float(np.median(np.linalg.norm(O[:, :3, 3] - head, axis=1)[hph]))
        out["head_dist_human"] = 1e3 * float(np.median(dh_all[hph]))
        out["head_dist_human_scaled"] = s_h * out["head_dist_human"]
        out["head_up_err"] = float(
            np.median(_angle_deg(torso_R[hph, :, 2], body.rotations[fr][:, body.index("head")][hph, :, 1]))
        )
    out.update(
        head_near_frames=int(hn.sum()),
        **{
            k: None
            for k in (
                "head_near_absdiff_median",
                "head_near_absdiff_max",
                "head_near_absdiff_human_median",
                "head_near_absdiff_human_max",
                "head_clearance_robot_median",
                "head_clearance_robot_min",
            )
        },
    )
    if hn.any() and ctx.head_geom is not None:
        dr = np.linalg.norm(O[:, :3, 3] - head, axis=1)
        for suffix, ref in (("", s_h * dh_all), ("_human", dh_all)):
            diff = 1e3 * np.abs(dr - ref)[hn]
            out[f"head_near_absdiff{suffix}_median"] = float(np.median(diff))
            out[f"head_near_absdiff{suffix}_max"] = float(diff.max())
        if np.isfinite(head_min).all():
            out["head_clearance_robot_median"] = 1e3 * float(np.median(head_min[hn]))
            out["head_clearance_robot_min"] = 1e3 * float(np.min(head_min[hn]))

    dp = 1e3 * np.linalg.norm(
        O[:, :3, 3] - (s_h * (ho - np.r_[J[0, body.index("pelvis"), :2], 0.0]) + np.r_[q[0, :2], 0.0]), axis=1
    )
    out.update(
        obj_place_pos_mean=float(dp.mean()),
        obj_place_pos_max=float(dp.max()),
        obj_place_rot_mean=float(np.mean(_rot_angle_deg(O[:, :3, :3], Oh[:, :3, :3]))),
    )
    if T > 2:

        def acc_fn(x: np.ndarray) -> float:
            return float(np.sqrt(np.mean(np.sum((np.diff(x, 2, axis=0) * fps**2) ** 2, -1))))

        def ang_fn(R: np.ndarray) -> float:
            w = Rotation.from_matrix(np.einsum("tij,tkj->tik", R[1:], R[:-1])).as_rotvec() * fps
            return float(np.sqrt(np.mean(np.sum((np.diff(w, axis=0) * fps) ** 2, -1))))

        ha = acc_fn(s_h * ho)
        hw = ang_fn(Oh[:, :3, :3])
        rest = th["object_rest"]
        resting = np.linalg.norm(np.diff(ho, axis=0), axis=1) * fps < float(rest["speed_mps"])
        out.update(
            obj_lin_acc_ratio=acc_fn(O[:, :3, 3]) / ha if ha > 1e-9 else None,
            obj_ang_acc_ratio=ang_fn(O[:, :3, :3]) / hw if hw > 1e-9 else None,
            obj_rest_frames=int(resting.sum()),
            obj_rest_moved_frames=int(
                (resting & (1e3 * np.linalg.norm(np.diff(O[:, :3, 3], axis=0), axis=1) > float(rest["move_mm"]))).sum()
            ),
        )
    low = np.full(T, np.inf)
    xy = np.zeros((T, 2))
    ar = np.arange(T)
    for j, part in enumerate(clip_parts):
        vh = s_obj * _part_extreme_verts(part.vertices)
        z_all = Pr[:, j, 2, :3] @ vh.T + Pr[:, j, 2, 3][:, None]
        idx = np.argmin(z_all, axis=1)
        z = z_all[ar, idx]
        upd = z < low
        if upd.any():
            low[upd] = z[upd]
            xy[upd] = np.einsum("tij,tj->ti", Pr[upd, j, :2, :3], vh[idx[upd]]) + Pr[upd, j, :2, 3]
    support = np.zeros(T)
    if tab is not None:
        lt = np.einsum("tji,tj->ti", tab[:, :3, :3], np.c_[xy, low] - tab[:, :3, 3]) - t_center
        thin = int(np.argmin(t_half))
        support = np.where(
            np.all(np.abs(np.delete(lt, thin, axis=1)) <= np.delete(t_half, thin), 1)
            & ~(low < top_z - 0.5 * float(th["table_slab_m"])),
            top_z,
            0.0,
        )
    out["obj_support_violation"] = float(1e3 * np.maximum(0.0, support - low).max())
    out["articulation_err_max"] = (
        float(
            _rot_angle_deg(
                np.einsum("tji,tjk->tik", Pr[:, 0, :3, :3], Pr[:, 1, :3, :3]),
                np.einsum("tji,tjk->tik", Ph[:, 0, :3, :3], Ph[:, 1, :3, :3]),
            ).max()
        )
        if P > 1
        else 0.0
    )
    Hr, Hh = _heading(pelvis_R, 0), _heading(body.rotations[fr][:, body.index("pelvis")], 2)
    out["obj_body_frame_err"] = 1e3 * float(
        np.mean(
            np.linalg.norm(
                np.einsum("tji,tj->ti", Hr, O[:, :3, 3] - q[:, :3]) / s_h
                - np.einsum("tji,tj->ti", Hh, ho - J[:, body.index("pelvis")]),
                axis=1,
            )
        )
    )

    for seg, (a, b) in HUMAN_SEGMENTS.items():
        ra, rb = ROBOT_SEGMENTS[seg]
        out[f"dir_{seg}"] = float(
            np.median(
                np.concatenate(
                    [
                        _angle_deg(
                            links[rb][:, k] - links[ra][:, k],
                            J[:, body.index(f"{sd}_{b}")] - J[:, body.index(f"{sd}_{a}")],
                        )
                        for k, sd in enumerate(("left", "right"))
                    ]
                )
            )
        )
    out["dir_torso"] = float(
        np.median(_angle_deg(torso_R[:, :, 2], body.rotations[fr][:, body.index("spine3")][:, :, 1]))
    )
    out["dir_limb_mean"] = float(
        np.mean([out[f"dir_{k}"] for k in ("torso", "upper_arm", "forearm", "thigh", "shank")])
    )
    hip_r, hip_h = links["hip_roll_link"].mean(1), J[:, body.indices(["left_hip", "right_hip"])].mean(1)
    out["feet_pos_err"] = 100.0 * float(
        np.mean(
            [
                np.linalg.norm(
                    np.einsum("tji,tj->ti", Hr, links["ankle_roll_link"][:, k] - hip_r)
                    - s_h * np.einsum("tji,tj->ti", Hh, J[:, body.index(f"{sd}_ankle")] - hip_h),
                    axis=1,
                )
                for k, sd in enumerate(("left", "right"))
            ]
        )
    )
    out.update(
        pelvis_z=1e3 * float(np.median(q[:, 2])),
        human_pelvis_z=1e3 * float(np.median(J[:, body.index("pelvis"), 2])),
        pelvis_height_err=1e3 * float(np.mean(np.abs(q[:, 2] - s_h * J[:, body.index("pelvis"), 2]))),
    )
    knee_cols = []
    for sd in ("left", "right"):
        jname, jval = f"{sd}_knee_joint", dof[:, names.index(f"{sd}_knee_joint")]
        lo, hi = ctx.mj.model.jnt_range[ctx.mj.model.joint(jname).id]
        knee_cols.append(-jval if abs(float(lo)) > abs(float(hi)) else jval)
    knee = np.degrees(np.stack(knee_cols, 1))
    hk = np.stack(
        [
            _angle_deg(
                J[:, body.index(f"{sd}_knee")] - J[:, body.index(f"{sd}_hip")],
                J[:, body.index(f"{sd}_ankle")] - J[:, body.index(f"{sd}_knee")],
            )
            for sd in ("left", "right")
        ],
        1,
    )
    out.update(knee=float(np.median(knee)), human_knee=float(np.median(hk)), knee_minus_human=float(np.mean(knee - hk)))
    if T > 1:
        st, hf = th["stance"], J[:, [body.index("left_foot"), body.index("right_foot")]]
        hst = (hf[1:, :, 2] < hf[:, :, 2].min(0) + float(st["height_m"])) & (
            np.linalg.norm(np.diff(hf[:, :, :2], axis=0), axis=-1) * fps < float(st["speed_mps"])
        )
        rs = np.linalg.norm(np.diff(links["ankle_roll_link"][:, :, :2], axis=0), axis=-1) * fps
        out.update(
            foot_slide_speed=100.0 * float(rs[hst].mean()) if hst.any() else None,
            foot_float=100.0 * float(np.maximum(foot_low[1:][hst], 0).mean()) if hst.any() else None,
            human_stance_frac=float(hst.mean()),
        )
    hand_j = {s: list(hand_joints(ctx.hand_cfg, s)) for s in SIDES}
    body_j = [n for n in names if n not in set(hand_j["right"]) | set(hand_j["left"])]
    qq = dof[:, [names.index(n) for n in body_j]]
    viol = np.maximum(ctx.mj.limits[:, 0] - dof, dof - ctx.mj.limits[:, 1])
    out.update(
        limit_viol_frames=int((viol > float(th["joint_limit_rad"])).any(1).sum()),
        limit_viol_max_deg=float(np.degrees(max(viol.max(), 0.0))),
    )
    if T > 1:
        step = np.abs(np.diff(dof, axis=0))
        out.update(
            vel_limit_frames=int((step > (ctx.mj.vel_limits / fps)[None]).any(1).sum()),
            jump_frames=int((step > float(th["jump_rad"])).any(1).sum()),
        )
    if T > 3:
        acc = np.diff(qq, 2, axis=0) * fps**2
        arm = [i for i, n in enumerate(body_j) if any(x in n for x in ARM_JOINT_KEYS)]
        out.update(
            acc_rms=float(np.sqrt(np.mean(acc**2))),
            acc_p99=float(np.percentile(np.abs(acc), 99)),
            jerk_rms=float(np.sqrt(np.mean((np.diff(qq, 3, axis=0) * fps**3) ** 2))),
            pelvis_acc_rms=float(np.sqrt(np.mean((np.diff(q[:, :3], 2, axis=0) * fps**2) ** 2))),
            arm_steps_gt10=int(
                (np.abs(np.diff(qq[:, arm], axis=0)).max(1) > np.radians(float(th["arm_step_deg"]))).sum()
            ),
        )
        for s in SIDES:
            out[f"{s}_finger_acc_rms"] = float(
                np.sqrt(np.mean((np.diff(result.joints(hand_j[s]), 2, axis=0) * fps**2) ** 2))
            )
            R = palm[s][:, :3, :3]
            w = Rotation.from_matrix(np.einsum("tij,tkj->tik", R[1:], R[:-1])).as_rotvec() * fps
            out[f"{s}_wrist_ang_acc"] = float(np.sqrt(np.mean(np.sum((np.diff(w, axis=0) * fps) ** 2, -1))))
        out["hands_finger_acc_rms"], out["hands_wrist_ang_acc"] = (
            float(np.mean([out[f"{s}_finger_acc_rms"] for s in SIDES])),
            float(np.mean([out[f"{s}_wrist_ang_acc"] for s in SIDES])),
        )

    tm = result.timing
    out.update(
        solve_s=tm.get("solve_s"),
        compile_s=tm.get("compile_s"),
        solve_fps=(T / tm["solve_s"]) if tm.get("solve_s") else None,
        timing={k: v for k, v in tm.items() if isinstance(v, (int, float))},
        stage_solve_s={k[:-8]: v for k, v in tm.items() if k.endswith("_solve_s")},
        gates=check_gates(out, cfg),
    )
    out.update(pass_keys(out["gates"], cfg))
    return out


def gate_round(g: dict[str, Any]) -> int:
    """The round a gate belongs to (1: the round-one gates, 2: the round-two gates, ``"round": 2``)."""
    return int(g.get("round", 1))


def pass_keys(gates: dict[str, bool | None], config: dict[str, Any] | None = None) -> dict[str, float]:
    """``pass`` (every round-one gate) and ``pass_r2`` (every gate)."""
    r1 = {g["name"] for g in (config or load_metrics_config())["gates"] if gate_round(g) == 1}
    return {
        "pass": 100.0 * float(all(v is not False for k, v in gates.items() if k in r1)),
        "pass_r2": 100.0 * float(all(v is not False for v in gates.values())),
    }


def _check(v: Any, op: str, value: float) -> bool | None:
    return None if v is None else bool(v >= value if op == ">=" else v <= value if op == "<=" else v == value)


def check_gates(row: dict[str, Any], config: dict[str, Any] | None = None) -> dict[str, bool | None]:
    """Per-clip gates of the metric config: name -> met (None: not applicable, e.g. no contact frames)."""
    return {
        g["name"]: _check(row.get(g["key"]), g["op"], float(g["value"]))
        for g in (config or load_metrics_config())["gates"]
    }


def _fmt(v: Any) -> str:
    return (
        "–"
        if v is None
        else (
            (f"{v:.0f}" if abs(v) >= 1000 else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}")
            if isinstance(v, float)
            else str(v)
        )
    )


def summarize(rows: list[dict[str, Any]], config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pooled values of one method's per-clip rows over the config's table rows, the gate pass rate per gate and the
    targets."""
    cfg, out = config or load_metrics_config(), {"clips": len(rows)}
    for g in cfg["groups"]:
        for r_ in g["rows"]:
            key, how = r_["key"], r_.get("pool", "mean")
            tag = key if how != "max" else f"{key}@worst"
            if how == "fps":
                s = sum(r["solve_s"] for r in rows if r.get("solve_s"))
                out[tag] = sum(r["frames"] for r in rows if r.get("solve_s")) / s if s else None
                continue
            vals = [(r.get(key), r) for r in rows if r.get(key) is not None]
            if not vals:
                out[tag] = None
            elif how in ("mean", "sum", "max"):
                out[tag] = float({"mean": np.mean, "sum": np.sum, "max": np.max}[how]([v for v, _ in vals]))
            elif how.startswith("pooled:"):
                ws = [(v, r.get(how.split(":", 1)[1]) or 0) for v, r in vals]
                out[tag] = sum(v * x for v, x in ws) / tot if (tot := sum(x for _, x in ws)) else None
    out["gate_pass"] = {
        g["name"]: (
            100.0 * float(np.mean(res))
            if (res := [x for x in (r.get("gates", {}).get(g["name"]) for r in rows) if x is not None])
            else None
        )
        for g in cfg["gates"]
    }
    out["pass_count"] = int(sum(1 for r in rows if r.get("pass")))
    out["pass_r2_count"] = int(sum(1 for r in rows if r.get("pass_r2"))) if all("pass_r2" in r for r in rows) else None
    out["targets"] = {t["key"]: _check(out.get(t["key"]), t["op"], float(t["value"])) for t in cfg.get("targets", [])}
    return out


def markdown_table(summaries: dict[str, dict[str, Any]], title: str = "", config: dict[str, Any] | None = None) -> str:
    """One column per method; the config's groups as row blocks, then the per-gate pass rates."""
    cfg, methods = config or load_metrics_config(), list(summaries)
    lines = [
        f"### {title}" if title else "",
        "",
        "| Metric | " + " | ".join(methods) + " |",
        "|---|" + "---:|" * len(methods),
    ]
    for g in cfg["groups"]:
        lines.append(f"| **{g['name']}** |" + " |" * len(methods))
        for r_ in g["rows"]:
            tag = r_["key"] if r_.get("pool", "mean") != "max" else f"{r_['key']}@worst"
            lines.append(f"| {r_['label']} | " + " | ".join(_fmt(summaries[m].get(tag)) for m in methods) + " |")
    lines.append("| **Gates: clips passing (%)** |" + " |" * len(methods))
    for g in cfg["gates"]:
        lines.append(
            f"| {g['label']} | " + " | ".join(_fmt(summaries[m]["gate_pass"].get(g["name"])) for m in methods) + " |"
        )
    lines += [
        "| Clips | " + " | ".join(str(summaries[m]["clips"]) for m in methods) + " |",
        "| **Clips passing: round-one gates / round two (every gate)** | "
        + " | ".join(
            f"{summaries[m].get('pass_count', '–')} / {_fmt(summaries[m].get('pass_r2_count'))} "
            f"of {summaries[m]['clips']}"
            for m in methods
        )
        + " |",
        "",
        f"Metric definitions, thresholds and gates: `configs/{METRICS_CONFIG}` ({cfg.get('spec', '')}). "
        "A clip passes when every gate holds (a gate without data, e.g. no contact frames, counts as held); "
        "the round-one count (`pass`) uses the round-one gates only, the round-two count (`pass_r2`) every gate.",
    ]
    return "\n".join(lines) + "\n"


def per_clip_table(
    rows: dict[str, list[dict[str, Any]]], names: list[str], config: dict[str, Any] | None = None
) -> str:
    """One line per clip and run: the round-one gates, round two (every gate; the round-two gates it breaks), the
    hand-object gate class and the main contact rows."""
    cfg = config or load_metrics_config()
    lines = [
        "### Per clip",
        "",
        "| clip | run | round-one gates | round two | hand-object max (mm) / > 5 mm frames | "
        "hand-object class | Contact@2/P3 | Contact@5/P2 | within10 | near within10 (worst hand) | "
        "hover run (frames) | "
        "far false contact (%, worst hand) | hand-hand max (mm) | body-object max (mm) |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in names:
        for label, rs in rows.items():
            if (r := next((x for x in rs if x["clip"] == n), None)) is not None:
                r2_f = [
                    g["name"] for g in cfg["gates"] if gate_round(g) == 2 and r.get("gates", {}).get(g["name"]) is False
                ]
                r2_s = (
                    "–"
                    if "pass_r2" not in r
                    else "pass"
                    if r["pass_r2"]
                    else "fail" + (f" ({', '.join(r2_f)})" if r2_f else "")
                )
                lines.append(
                    f"| {n} | {label} | {'pass' if r.get('pass') else 'fail'} | {r2_s} | "
                    f"{_fmt(r.get('hands_obj_max'))} / {r.get('hands_obj_frames_gt5', '–')} | "
                    f"{CLASS_LABELS.get(r.get('hand_obj_class'), '–')} | "
                    f"{_fmt(r.get('hands_contact2_p3'))} | {_fmt(r.get('hands_contact5_p2'))} | "
                    f"{_fmt(r.get('hands_within10'))} | "
                    f"{_fmt(r.get('gate_near_within10_min'))} | {_fmt(r.get('hands_near_hover_run_max'))} | "
                    f"{_fmt(r.get('gate_far_false_contact_max'))} | {_fmt(r.get('hand_hand_max'))} | "
                    f"{_fmt(r.get('body_obj_max'))} |"
                )
    return "\n".join(lines) + "\n"


def glue_object_to_hand(result: Any, clip: Any, ctx: RobotContext, side: str, q_float: np.ndarray) -> Any:
    """Positive control of the contact metrics: a copy of ``result`` whose ``side`` hand takes the floating-hand
    solution ``q_float`` (``[T, 6 + n]``, that hand's own scene) and whose object (every part) is placed per frame so
    that it sits relative to the robot palm as the human's sits relative to the floating palm."""
    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers
    from extreme_motion_retargeting.tasks.hoi.types import mirror_pose, palm_from_floating

    hoi = ctx.hand_cfg
    hand = ctx.hand_robot
    q = result.q.copy()
    names = list(result.joint_names)
    qf = np.asarray(q_float)
    for k, n in enumerate(hand.joint_names):
        q[:, 7 + names.index(hoi.hand_name(n, side))] = qf[:, 6 + k]
    for n, k, coef in hand_followers(hand):
        q[:, 7 + names.index(hoi.hand_name(n, side))] = follower_value(coef, qf[:, 6 + k])
    mj = ctx.mj
    d = ctx.mj.data
    T = len(q)
    dof, palm = q[:, 7:][:, [names.index(n) for n in mj.joint_names]], np.zeros((T, 4, 4))
    for t in range(T):
        mj.set_qpos(q[t, :3], q[t, 3:7], dof[t])
        b = ctx.palm_body[side]
        palm[t, :3, :3] = d.xmat[b].reshape(3, 3)
        palm[t, :3, 3] = d.xpos[b]
        palm[t, 3, 3] = 1.0
    Tf = mirror_pose(palm_from_floating(q_float), hoi.hand_mirror) if side == "left" else palm_from_floating(q_float)
    fr = np.asarray(result.frames)
    Or = palm @ np.linalg.inv(Tf) @ np.asarray(clip.object_poses)[fr]
    return replace(
        result,
        q=q,
        object_poses=Or,
        object_scale=1.0,
        part_poses=type(result).parts_like(Or, clip, fr),
        part_names=clip.part_names,
        method=f"{result.method}_oracle_{side}",
    )


def floating_hand_overlap(
    ctx: RobotContext, palm_world: dict[str, np.ndarray], fingers: dict[str, np.ndarray], distmax: float = 1e-3
) -> np.ndarray:
    """Per frame (m, >= 0) the deepest overlap between the two robot hands placed as floating hands: each hand's
    evaluation geoms at its finger angles ``fingers[side] [T, n]`` moved rigidly so that its palm body sits at
    ``palm_world[side] [T, 4, 4]`` (the real world)."""
    import mujoco
    from extreme_motion_retargeting.robots.hoi_robot import follower_value, hand_followers

    mj = ctx.mj
    hoi = ctx.hand_cfg
    hand = ctx.hand_robot
    m = mj.model
    d = mj.data
    names = list(mj.joint_names)
    followers = hand_followers(hand)
    geoms = {
        s: [g for g in mj.eval_geoms if g not in mj.floor_geoms and int(m.geom_bodyid[g]) in ctx.hand_bodies[s]]
        for s in SIDES
    }
    pairs = [
        (g1, g2)
        for g1 in geoms["right"]
        for g2 in geoms["left"]
        if ((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))
        and tuple(sorted((int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])))) not in mj.excluded_body_pairs
    ]
    T = len(palm_world["right"])
    out = np.zeros(len(palm_world["right"]))
    rb = m.geom_rbound
    jidx = {s: [names.index(hoi.hand_name(n, s)) for n in hand.joint_names] for s in SIDES}
    fidx = {s: [names.index(hoi.hand_name(n, s)) for n, _, _ in followers] for s in SIDES}
    for t in range(T):
        dof = np.zeros(len(names))
        for s in SIDES:
            dof[jidx[s]] = fingers[s][t]
            for i, (_, k, coef) in zip(fidx[s], followers, strict=True):
                dof[i] = follower_value(coef, fingers[s][t][k])
        mj.set_qpos(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), dof)
        for s in SIDES:
            b, Pb = ctx.palm_body[s], np.eye(4)
            Pb[:3, :3], Pb[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
            M = palm_world[s][t] @ np.linalg.inv(Pb)
            for g in geoms[s]:
                d.geom_xmat[g], d.geom_xpos[g] = (
                    (M[:3, :3] @ d.geom_xmat[g].reshape(3, 3)).reshape(-1),
                    M[:3, :3] @ d.geom_xpos[g] + M[:3, 3],
                )
        for g1, g2 in pairs:
            if (
                np.linalg.norm(d.geom_xpos[g1] - d.geom_xpos[g2]) <= rb[g1] + rb[g2]
                and (dist := mujoco.mj_geomDistance(m, d, g1, g2, distmax, None)) < 0
            ):
                out[t] = max(out[t], -dist)
    return out


def to_jsonable(x: Any) -> Any:
    """``x`` with NumPy scalars and arrays turned into plain Python values (dict keys as strings), for JSON."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return (
        x.item()
        if isinstance(x, (np.floating, np.integer, np.bool_))
        else (None if isinstance(x, float) and not np.isfinite(x) else x)
    )


__all__ = [
    "METRICS_CONFIG",
    "ObjectSDF",
    "RobotContext",
    "build_context",
    "check_gates",
    "evaluate_result",
    "floating_hand_overlap",
    "glue_object_to_hand",
    "guard_object_scale",
    "hand_shape_errors",
    "human_scale",
    "human_scene_rows",
    "load_metrics_config",
    "markdown_table",
    "pass_keys",
    "per_clip_table",
    "pocket_params",
    "summarize",
    "to_jsonable",
]
