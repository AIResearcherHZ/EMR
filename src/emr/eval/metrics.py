"""Contact-fidelity metrics of App. G (Eqs. 15-18) and their reporting (Tab. 1, Tab. 6-8)."""

from __future__ import annotations

import json
import math
import warnings
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import trimesh
from scipy.spatial import KDTree

from emr.geometry.certified import certified_enabled, fast_winding_soup, winding_cap
from emr.geometry.mesh import (
    _winding_number_np,
    closed_mesh,
    closest_point_on_triangles,
    points_inside_mesh,
    solid_union,
    watertight_bodies,
)
from emr.robots.hand_model import RobotHand

DELTA_C, CONE_DEG, PALM_LABEL = 0.002, 45.0, "palm"
_MAX_PAIRS, _MAX_EXACT_PAIRS, _K_UPPER, _PEN_BATCH, _RADIUS_QUANTILES = 1 << 22, 1 << 18, 8, 64, (0.5, 0.9, 0.99)
_UPPER_GRID_MAX_CELLS = 4_000_000
_COUNT_KEYS = (
    "n_clips",
    "n_anchor_frames",
    "n_established",
    "n_correct_region",
    "n_correct_pad",
    "n_in_cone",
    "n_pen_clips",
    "n_pen_frames",
)


class _MeshQuery:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, k_upper: int = _K_UPPER) -> None:
        v, f = (
            torch.as_tensor(np.asarray(vertices, dtype=np.float64)),
            torch.as_tensor(np.asarray(faces, dtype=np.int64)),
        )
        tri = v[f]
        tri = tri[
            torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
            > 1e-12 * ((v.amax(dim=0) - v.amin(dim=0)) ** 2).sum()
        ]
        if tri.shape[0] == 0:
            raise ValueError("mesh has no non-degenerate triangle")
        self.a, self.b, self.c, self.centre = tri[:, 0], tri[:, 1], tri[:, 2], tri.mean(dim=1)
        self.radius = (tri - self.centre[:, None]).norm(dim=-1).amax(dim=1)
        self._centroid_tree, self._k_upper = KDTree(self.centre.numpy()), int(max(1, min(k_upper, tri.shape[0])))
        self.lower, self.upper = v.amin(dim=0).numpy(), v.amax(dim=0).numpy()

    def upper_bound(self, points: np.ndarray, k: int | None = None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            return np.zeros(0)
        kk = self._k_upper if k is None else int(max(1, min(k, self._k_upper)))
        nn = torch.as_tensor(
            np.asarray(self._centroid_tree.query(points, k=kk)[1], dtype=np.int64).reshape(len(points), kk)
        )
        out, step = np.empty(len(points)), max(1, _MAX_EXACT_PAIRS // kk)
        for s in range(0, len(points), step):
            p, f = torch.as_tensor(points[s : s + step])[:, None], nn[s : s + step]
            out[s : s + step] = (
                (closest_point_on_triangles(p, self.a[f], self.b[f], self.c[f]) - p).norm(dim=-1).amin(dim=-1).numpy()
            )
        return out

    def _eval_pairs(self, p: torch.Tensor, ub: torch.Tensor, pi: torch.Tensor, fi: torch.Tensor) -> torch.Tensor:
        best = torch.full((p.shape[0],), math.inf, dtype=torch.float64)
        for k in range(0, pi.shape[0], _MAX_EXACT_PAIRS):
            pk, fk = pi[k : k + _MAX_EXACT_PAIRS], fi[k : k + _MAX_EXACT_PAIRS]
            best = best.scatter_reduce(
                0,
                pk,
                ((closest_point_on_triangles(p[pk], self.a[fk], self.b[fk], self.c[fk]) - p[pk]) ** 2).sum(-1),
                reduce="amin",
            )
        return torch.minimum(best.sqrt(), ub)

    def distance(self, points: np.ndarray, upper: np.ndarray | None = None) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if not len(points):
            return np.zeros(0)
        upper = self.upper_bound(points) if upper is None else np.asarray(upper, dtype=np.float64)
        if certified_enabled():
            return self._distance_ball(points, upper)
        p_all, ub_all, out, chunk = (
            torch.as_tensor(points),
            torch.as_tensor(upper),
            torch.empty(len(points), dtype=torch.float64),
            max(1, _MAX_PAIRS // self.centre.shape[0]),
        )
        for s in range(0, len(points), chunk):
            p, ub = p_all[s : s + chunk], ub_all[s : s + chunk]
            pi, fi = torch.nonzero(
                torch.cdist(p, self.centre, compute_mode="donot_use_mm_for_euclid_dist") - self.radius
                <= ub[:, None] * (1.0 + 1e-9) + 1e-12,
                as_tuple=True,
            )
            out[s : s + chunk] = self._eval_pairs(p, ub, pi, fi)
        return out.numpy()

    def _distance_ball(self, points: np.ndarray, upper: np.ndarray) -> np.ndarray:
        out, p_all, groups = np.empty(len(points)), torch.as_tensor(points), self._radius_groups()
        centre, radius = self._centre_np, self._radius_np
        for s in range(0, len(points), 1024):
            pts, ub = points[s : s + 1024], upper[s : s + 1024]
            reach, pis, fis = ub * (1.0 + 1e-9) + 1e-12, [], []
            for tree, ids, rmax in groups:
                lists = tree.query_ball_point(pts, reach + rmax + 1e-9)
                counts = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
                if counts.sum():
                    pis.append(np.repeat(np.arange(len(pts)), counts))
                    fis.append(ids[np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])])
            pi_np, fi_np = (
                (np.concatenate(pis), np.concatenate(fis))
                if pis
                else (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
            )
            if len(pi_np):
                diff = centre[fi_np] - pts[pi_np]
                keep = np.sqrt(np.einsum("ij,ij->i", diff, diff)) - radius[fi_np] <= reach[pi_np]
                pi_np, fi_np = pi_np[keep], fi_np[keep]
            out[s : s + 1024] = self._eval_pairs(
                p_all[s : s + 1024], torch.as_tensor(ub), torch.as_tensor(pi_np), torch.as_tensor(fi_np)
            ).numpy()
        return out

    def _radius_groups(self) -> list[tuple[KDTree, np.ndarray, float]]:
        if (groups := getattr(self, "_groups", None)) is None:
            self._centre_np, self._radius_np = self.centre.numpy(), self.radius.numpy()
            label = np.searchsorted(
                np.unique(np.quantile(self._radius_np, _RADIUS_QUANTILES)), self._radius_np, side="left"
            )
            self._groups = groups = [
                (KDTree(self._centre_np[ids]), ids, float(self._radius_np[ids].max()))
                for g in np.unique(label)
                for ids in (np.flatnonzero(label == g),)
            ]
        return groups


_QUERY_CACHE: weakref.WeakKeyDictionary[trimesh.Trimesh, tuple[str, _MeshQuery]] = weakref.WeakKeyDictionary()
_CACHE: weakref.WeakKeyDictionary[RobotHand, _HandEvalData] = weakref.WeakKeyDictionary()
_watertight_bodies, _inside_mesh = watertight_bodies, points_inside_mesh


def _mesh_query(mesh: trimesh.Trimesh) -> _MeshQuery:
    key = mesh.identifier_hash
    if (hit := _QUERY_CACHE.get(mesh)) is None or hit[0] != key:
        hit = _QUERY_CACHE[mesh] = (key, _MeshQuery(np.asarray(mesh.vertices), np.asarray(mesh.faces)))
    return hit[1]


def _soup_inside_exact(points: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    soup = fast_winding_soup(mesh)
    dec = soup.decide(points, flag_surface=True)
    if len(amb := np.flatnonzero(dec < 0)):
        dec[amb] = np.where(_winding_number_np(points[amb], soup.verts, soup.faces) > 0.5, 1, 0)
    return dec == 1


@dataclass
class _Component:
    link: str
    mesh: trimesh.Trimesh
    lower: np.ndarray
    upper: np.ndarray
    bodies: list[trimesh.Trimesh] | None = None

    @property
    def watertight(self) -> bool:
        return bool(self.mesh.is_watertight)


@dataclass
class _LinkGeometry:
    link: str
    components: list[_Component]
    query: _MeshQuery

    def inside(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out, cert = np.zeros(len(points), dtype=bool), certified_enabled()
        for comp in self.components:
            if (box := np.all((points >= comp.lower) & (points <= comp.upper), axis=1) & ~out).any():
                pts = points[box]
                out[np.flatnonzero(box)] = (
                    _soup_inside_exact(pts, comp.mesh)
                    if (cert and not comp.watertight)
                    else _inside_mesh(pts, comp.mesh, comp.bodies)
                )
        return out


@dataclass
class _HandEvalData:
    links: list[_LinkGeometry]
    pad_finger: list[str]
    pad_trees: list[KDTree | None]
    pad_tree_index: list[np.ndarray]
    palmar_trees: list[KDTree | None]
    palmar_tree_index: list[np.ndarray]
    pad_palmar: np.ndarray
    pad_normals: np.ndarray
    pad_link_index: np.ndarray


def _rigid_offsets(robot: RobotHand, link: str, others: Sequence[str]) -> dict[str, np.ndarray]:
    kin = robot.kinematics
    lo, hi = kin.lower.detach().cpu().double(), kin.upper.detach().cpu().double()
    poses = (
        kin(torch.stack((torch.zeros_like(lo), 0.3 * lo + 0.7 * hi)).to(kin.lower.device, kin.lower.dtype))
        .detach()
        .cpu()
        .double()
        .numpy()
    )
    li, tol, out = robot.link_index[link], (1e-9 if kin.lower.dtype == torch.float64 else 1e-5), {}
    for other in others:
        rel = [np.linalg.inv(p[li]) @ p[robot.link_index[other]] for p in poses]
        if not np.allclose(rel[0], rel[1], atol=tol):
            raise ValueError(f"pad component {other!r} is not rigidly attached to {link!r}")
        out[other] = rel[0]
    return out


def _link_visual_geometry(robot: RobotHand, link: str) -> _LinkGeometry:
    comps = list(robot.config.pad_links_of(link))
    if link not in comps:
        comps.insert(0, link)
    offsets, components = _rigid_offsets(robot, link, [c for c in comps if c != link]), []
    for comp in comps:
        if parts := [
            spec.load() for spec in (robot.kinematics.visual.get(comp) or robot.kinematics.collision.get(comp) or [])
        ]:
            mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
            if comp != link:
                mesh.apply_transform(offsets[comp])
            components.append(
                _Component(comp, mesh, mesh.bounds[0].copy(), mesh.bounds[1].copy(), _watertight_bodies(mesh))
            )
    if not components:
        raise ValueError(f"link {link!r} has no visual or collision geometry")
    verts, offs = (
        np.concatenate([c.mesh.vertices for c in components]),
        np.cumsum([0] + [len(c.mesh.vertices) for c in components]),
    )
    return _LinkGeometry(
        link,
        components,
        _MeshQuery(verts, np.concatenate([c.mesh.faces + o for c, o in zip(components, offs, strict=False)])),
    )


def pad_finger_labels(robot: RobotHand) -> list[str]:
    """Finger of every pad link of ``robot`` (the palm label for links that belong to no finger)."""
    owner = {link: finger for finger, cfg in robot.config.fingers.items() for link in cfg.segment_links.values()}
    return [owner.get(link, PALM_LABEL) for link in robot.pad_links]


def _eval_data(robot: RobotHand) -> _HandEvalData:
    if (data := _CACHE.get(robot)) is not None:
        return data
    pts, nrm = (
        robot.pad_points_local.detach().cpu().double().numpy(),
        robot.pad_normals_local.detach().cpu().double().numpy(),
    )
    valid = robot.pad_valid.detach().cpu().numpy().astype(bool)
    palmar = robot.pad_palmar_mask.detach().cpu().numpy().astype(bool) & valid
    trees, tree_idx, ptrees, ptree_idx = [], [], [], []
    for f in range(len(robot.pad_links)):
        for mask, t_list, i_list in ((valid[f], trees, tree_idx), (palmar[f], ptrees, ptree_idx)):
            idx = np.flatnonzero(mask)
            t_list.append(KDTree(pts[f, idx]) if len(idx) else None)
            i_list.append(idx)
    _CACHE[robot] = data = _HandEvalData(
        [_link_visual_geometry(robot, link) for link in robot.pad_links],
        pad_finger_labels(robot),
        trees,
        tree_idx,
        ptrees,
        ptree_idx,
        palmar,
        nrm,
        robot.pad_link_index.detach().cpu().numpy(),
    )
    return data


def link_visual_watertight(robot: RobotHand) -> dict[str, bool]:
    """Watertightness of every component of ``M_f`` (decides the inside test used)."""
    return {c.link: c.watertight for g in _eval_data(robot).links for c in g.components}


@dataclass
class AnchorFrameRecords:
    """Per-anchor-frame table (struct of arrays, ``N`` rows), App. G."""

    frame: np.ndarray
    pad: np.ndarray
    pad_link: list[str]
    regions: list[tuple[str, ...]]
    finger: list[str]
    force: np.ndarray
    inside: np.ndarray
    gap_mm: np.ndarray
    within_delta: np.ndarray
    nearest_sample: np.ndarray
    nearest_sample_dist_mm: np.ndarray
    nearest_sample_palmar: np.ndarray
    established: np.ndarray
    established_sentence: np.ndarray
    established_grouped: np.ndarray
    cos_normal: np.ndarray
    in_cone: np.ndarray
    nearest_palmar_pad: np.ndarray
    nearest_palmar_dist_mm: np.ndarray
    correct_region: np.ndarray
    correct_pad: np.ndarray
    _LIST_FIELDS = ("pad_link", "regions", "finger")

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def gap_signed_mm(self) -> np.ndarray:
        """Gap with a negative sign inside ``M_f`` (diagnostic; Eq. 17 is unsigned)."""
        return np.where(self.inside, -self.gap_mm, self.gap_mm)

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Arrays for ``np.savez`` (list columns as one JSON string); see :meth:`from_npz_dict`."""
        return {
            **{
                prefix + k: np.asarray(getattr(self, k))
                for k in self.__dataclass_fields__
                if k not in self._LIST_FIELDS
            },
            prefix + "lists": np.asarray(
                json.dumps(
                    {k: [list(x) if isinstance(x, tuple) else x for x in getattr(self, k)] for k in self._LIST_FIELDS}
                )
            ),
        }

    @classmethod
    def from_npz_dict(cls, data: Mapping[str, Any], prefix: str = "") -> AnchorFrameRecords:
        lists = json.loads(str(data[prefix + "lists"]))
        return cls(
            **{k: np.asarray(data[prefix + k]) for k in cls.__dataclass_fields__ if k not in cls._LIST_FIELDS},
            pad_link=[str(x) for x in lists["pad_link"]],
            regions=[tuple(str(r) for r in x) for x in lists["regions"]],
            finger=[str(x) for x in lists["finger"]],
        )

    def to_dicts(self) -> list[dict[str, Any]]:
        """One plain dict per anchor-frame (e.g. for JSON / CSV export)."""
        return [
            {
                k: (
                    v.item()
                    if isinstance((v := getattr(self, k)[i]), np.generic)
                    else (list(v) if isinstance(v, tuple) else v)
                )
                for k in self.__dataclass_fields__
            }
            for i in range(len(self))
        ]


@dataclass
class ClipMetrics:
    """Metrics of one retargeted clip (App. G)."""

    records: AnchorFrameRecords
    num_frames: int
    frame_has_anchor: np.ndarray
    penetration_mm: np.ndarray | None
    delta_c: float = DELTA_C
    cone_deg: float = CONE_DEG
    name: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    penetration_shell_mm: np.ndarray | None = None
    penetration_cavity_mm: np.ndarray | None = None

    @property
    def num_anchor_frames(self) -> int:
        return len(self.records)

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Arrays for ``np.savez`` that :meth:`from_npz_dict` turns back into these metrics."""
        opt = {
            prefix + key: np.asarray(v, dtype=np.float64)
            for key in ("penetration_mm", "penetration_shell_mm", "penetration_cavity_mm")
            if (v := getattr(self, key)) is not None
        }
        return {
            **self.records.to_npz_dict(prefix + "records_"),
            prefix + "frame_has_anchor": np.asarray(self.frame_has_anchor, dtype=bool),
            **opt,
            prefix + "info": np.asarray(
                json.dumps(
                    {
                        "num_frames": int(self.num_frames),
                        "delta_c": float(self.delta_c),
                        "cone_deg": float(self.cone_deg),
                        "name": self.name,
                        "meta": self.meta,
                    }
                )
            ),
        }

    @classmethod
    def from_npz_dict(cls, data: Mapping[str, Any], prefix: str = "") -> ClipMetrics:
        info = json.loads(str(data[prefix + "info"]))
        files = getattr(data, "files", None)
        keys: Any = files if files is not None else data
        opt = lambda name: np.asarray(data[prefix + name], dtype=np.float64) if prefix + name in keys else None  # noqa: E731
        return cls(
            AnchorFrameRecords.from_npz_dict(data, prefix + "records_"),
            int(info["num_frames"]),
            np.asarray(data[prefix + "frame_has_anchor"], dtype=bool),
            opt("penetration_mm"),
            float(info["delta_c"]),
            float(info["cone_deg"]),
            info["name"],
            dict(info.get("meta") or {}),
            opt("penetration_shell_mm"),
            opt("penetration_cavity_mm"),
        )

    def with_delta_c(self, delta_c: float, pad_finger: Sequence[str]) -> ClipMetrics:
        """These metrics with another Eq. 15 tolerance ``delta_c`` (m): ``within_delta``, ``established`` (both
        readings, the stored one kept), ``in_cone``, ``correct_region`` and ``correct_pad`` re-derived from the
        stored rows; distances, penetration and the nearest samples are unchanged. ``pad_finger``: finger label per
        pad index (:func:`pad_finger_labels`). Reported as "contact@k" for ``delta_c`` = k mm.
        """
        r = self.records
        within, pal, inside = (
            np.asarray(r.gap_mm) <= delta_c * 1000.0,
            np.asarray(r.nearest_sample_palmar, bool),
            np.asarray(r.inside, bool),
        )
        sentence, grouped = inside | (within & pal), (inside | within) & pal
        est = (
            sentence
            if (
                len(r) > 0
                and np.array_equal(r.established, r.established_sentence)
                and not np.array_equal(r.established, r.established_grouped)
            )
            else grouped
        )
        near = np.asarray(r.nearest_palmar_pad, dtype=np.int64)
        same_finger = np.asarray([pad_finger[g] == fi for g, fi in zip(near, r.finger, strict=True)], dtype=bool)
        return replace(
            self,
            records=replace(
                r,
                within_delta=within,
                established=est,
                established_sentence=sentence,
                established_grouped=grouped,
                in_cone=est & (np.asarray(r.cos_normal) >= math.cos(math.radians(self.cone_deg))),
                correct_region=est & same_finger,
                correct_pad=est & (near == np.asarray(r.pad)),
            ),
            delta_c=float(delta_c),
        )

    def summary(self) -> dict[str, Any]:
        """Per-clip rates (fractions in [0, 1]), medians and maxima (mm)."""
        r, n, pen_all = self.records, len(self.records), self.penetration_mm
        pen_active = None if pen_all is None else pen_all[self.frame_has_anchor]
        n_est, n_rr, n_rp, n_ic = (
            int(r.established.sum()),
            int(r.correct_region.sum()),
            int(r.correct_pad.sum()),
            int(r.in_cone.sum()),
        )
        return {
            "name": self.name,
            "n_frames": self.num_frames,
            "n_anchor_frames": n,
            "n_established": n_est,
            "n_correct_region": n_rr,
            "n_correct_pad": n_rp,
            "n_in_cone": n_ic,
            "contact_rate": _ratio(n_est, n),
            "correct_region_rate": _ratio(n_rr, n),
            "correct_pad_rate": _ratio(n_rp, n),
            "in_cone_rate": _ratio(n_ic, n),
            "region_given_contact": _ratio(n_rr, n_est),
            "pad_given_contact": _ratio(n_rp, n_est),
            "in_cone_given_contact": _ratio(n_ic, n_est),
            "gap_mm_median": _median(r.gap_mm),
            "gap_mm_mean": float(r.gap_mm.mean()) if n else math.nan,
            "pen_mm_median": None if pen_active is None else _median(pen_active),
            "pen_mm_median_all_frames": None if pen_all is None else _median(pen_all),
            "pen_mm_max": None if pen_all is None else (float(pen_all.max()) if len(pen_all) else math.nan),
            "pen_mm_median_shell": None
            if self.penetration_shell_mm is None
            else _median(self.penetration_shell_mm[self.frame_has_anchor]),
            "pen_mm_median_cavity": None
            if self.penetration_cavity_mm is None
            else _median(self.penetration_cavity_mm[self.frame_has_anchor]),
        }


def _ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else math.nan


def _median(x: np.ndarray) -> float:
    return float(np.median(a)) if (a := np.asarray(x, dtype=np.float64)).size else math.nan


def _inv_apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.einsum("nji,nj->ni", T[:, :3, :3], p - T[:, :3, 3])


def _nanstat(fn: Any, x: np.ndarray) -> float:
    return float(fn(a)) if np.isfinite(a := np.asarray(x, dtype=np.float64)).any() else math.nan


def evaluate_trajectory(
    robot: RobotHand,
    q: np.ndarray | torch.Tensor,
    anchors: Any,
    *,
    object_mesh: trimesh.Trimesh | None = None,
    object_poses: np.ndarray | None = None,
    object_field: Any = None,
    delta_c: float = DELTA_C,
    cone_deg: float = CONE_DEG,
    eq15: str = "grouped",
    name: str | None = None,
    penetration_solid: Any = None,
    object_bodies: Any = None,
    penetration_solids: Any = None,
) -> ClipMetrics:
    """Grade a robot trajectory against stored anchors (App. G, Eqs. 15-18)."""
    if object_bodies is not None and (object_mesh is not None or object_field is not None):
        raise ValueError("pass object_bodies alone, without object_mesh or object_field")
    if eq15 not in ("sentence", "grouped"):
        raise ValueError(f"eq15 must be 'sentence' or 'grouped', got {eq15!r}")
    if object_mesh is not None and object_field is not None:
        raise ValueError("pass at most one of object_mesh and object_field")
    if penetration_solid is not None and object_mesh is None:
        raise ValueError("penetration_solid needs object_mesh")
    data, q_t = _eval_data(robot), torch.as_tensor(q, dtype=robot.dtype, device=robot.device)
    if q_t.ndim != 2 or q_t.shape[1] != robot.dof:
        raise ValueError(f"q must be [T, {robot.dof}], got {tuple(q_t.shape)}")
    T = q_t.shape[0]
    if np.asarray(anchors.active).shape[0] != T:
        raise ValueError(f"anchors have {np.asarray(anchors.active).shape[0]} frames, q has {T}")
    with torch.no_grad():
        poses_t = robot.link_poses(q_t)
    poses = poses_t.detach().cpu().double().numpy()
    names, region_active = list(anchors.region_names), np.asarray(anchors.active, dtype=bool)
    c_pad, d_pad, f_pad, a_pad = robot.merge_region_anchors(
        names, np.asarray(anchors.c), np.asarray(anchors.d), np.asarray(anchors.F), region_active
    )
    tt, ff = np.nonzero(a_pad)
    n, col, cw, dw = (
        len(tt),
        {r: i for i, r in enumerate(names)},
        c_pad[tt, ff].astype(np.float64),
        d_pad[tt, ff].astype(np.float64),
    )
    gap, inside, s_star, s_dist, s_pal, cosn = (
        np.zeros(n),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=np.int64),
        np.zeros(n),
        np.zeros(n, dtype=bool),
        np.zeros(n),
    )
    for f in np.unique(ff):
        sel = np.flatnonzero(ff == f)
        T_link = poses[tt[sel], data.pad_link_index[f]]
        p_loc, d_loc = _inv_apply(T_link, cw[sel]), np.einsum("nji,nj->ni", T_link[:, :3, :3], dw[sel])
        if (tree := data.pad_trees[f]) is None:
            raise ValueError(f"pad {robot.pad_links[f]!r} has no samples")
        gap[sel], inside[sel] = data.links[f].query.distance(p_loc), data.links[f].inside(p_loc)
        dist, row = tree.query(p_loc)
        idx = data.pad_tree_index[f][row]
        s_star[sel], s_dist[sel], s_pal[sel], cosn[sel] = (
            idx,
            dist,
            data.pad_palmar[f, idx],
            np.einsum("ij,ij->i", data.pad_normals[f, idx], d_loc),
        )
    pal_dist = np.full((n, len(robot.pad_links)), np.inf)
    if n:
        u_t, inv_t = np.unique(tt, return_inverse=True)
        for g, tree in enumerate(data.palmar_trees):
            if tree is not None:
                pal_dist[:, g] = tree.query(_inv_apply(poses[u_t, data.pad_link_index[g]][inv_t], cw))[0]
    near_pad = pal_dist.argmin(axis=1) if n else np.zeros(0, dtype=np.int64)
    near_dist, within = (pal_dist[np.arange(n), near_pad] if n else np.zeros(0)), gap <= delta_c
    est_s, est_g = inside | (within & s_pal), (inside | within) & s_pal
    est, finger = (est_s if eq15 == "sentence" else est_g), [data.pad_finger[f] for f in ff]
    records = AnchorFrameRecords(
        tt.astype(np.int64),
        ff.astype(np.int64),
        [robot.pad_links[f] for f in ff],
        [
            tuple(r for r in robot.pad_regions[f] if r in col and region_active[t, col[r]])
            for t, f in zip(tt, ff, strict=True)
        ],
        finger,
        f_pad[tt, ff].astype(np.float64),
        inside,
        gap * 1e3,
        within,
        s_star,
        s_dist * 1e3,
        s_pal,
        est,
        est_s,
        est_g,
        cosn,
        est & (cosn >= math.cos(math.radians(cone_deg))),
        near_pad.astype(np.int64),
        near_dist * 1e3,
        est & np.asarray([data.pad_finger[g] == fi for g, fi in zip(near_pad, finger, strict=True)], dtype=bool),
        est & (near_pad == ff),
    )
    pen = pen_source = pen_shell = pen_cavity = None
    if object_mesh is not None or object_field is not None or object_bodies is not None:
        with torch.no_grad():
            surface_t = robot.hand_surface_world(poses_t).detach().cpu().double()
        if object_bodies is not None:
            pen, pen_shell, pen_cavity = bodies_penetration_per_frame(
                surface_t.numpy(), object_bodies, penetration_solids
            )
            pen, pen_shell, pen_cavity = pen * 1e3, pen_shell * 1e3, (None if pen_cavity is None else pen_cavity * 1e3)
            pen_source = "mesh" if pen_cavity is None else "mesh+cavity_fill"
        elif object_mesh is not None:
            pen = penetration_per_frame(surface_t.numpy(), object_mesh, object_poses) * 1e3
            pen_source, pen_shell = "mesh", pen
            if penetration_solid is not None:
                from emr.geometry.cavity import penetration_solid_per_frame

                pen_cavity = penetration_solid_per_frame(surface_t.numpy(), penetration_solid, object_poses) * 1e3
                pen, pen_source = np.maximum(pen, pen_cavity), f"mesh+{getattr(penetration_solid, 'kind', 'solid')}"
        else:
            pen, pen_source = (
                penetration_from_field(surface_t, object_field) * 1e3,
                str(getattr(object_field, "kind", "field")),
            )
    return ClipMetrics(
        records,
        T,
        a_pad.any(axis=1),
        pen,
        delta_c,
        cone_deg,
        name,
        {"eq15": eq15, "penetration_source": pen_source},
        pen_shell,
        pen_cavity,
    )


def bodies_penetration_per_frame(
    surface_world: np.ndarray, bodies: Any, solids: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Eq. 18 against an object made of rigid bodies: the depth in their union, i.e. the per-frame maximum over the
    bodies (m). Returns ``(depth, shell, cavity)``: ``shell`` against the body meshes, ``cavity`` against the filled
    solids (``solids``: one per body or None; ``cavity`` is None without any), ``depth`` the maximum of the two.
    """
    solids = [None] * len(bodies) if solids is None else list(solids)
    if len(solids) != len(bodies):
        raise ValueError(f"{len(solids)} solids for {len(bodies)} bodies")
    shell = np.max([penetration_per_frame(surface_world, b.mesh, b.poses) for b in bodies], axis=0)
    if not any(s is not None for s in solids):
        return shell, shell, None
    from emr.geometry.cavity import penetration_solid_per_frame

    cavity = np.max(
        [
            penetration_solid_per_frame(surface_world, s, b.poses)
            for b, s in zip(bodies, solids, strict=True)
            if s is not None
        ],
        axis=0,
    )
    return np.maximum(shell, cavity), shell, cavity


def penetration_per_frame(
    surface_world: np.ndarray, object_mesh: trimesh.Trimesh, object_poses: np.ndarray | None = None
) -> np.ndarray:
    """Eq. 18: ``Pen_t = max_s delta_s`` per frame, in meters, ``[T]``."""
    surface_world = np.asarray(surface_world, dtype=np.float64)
    T, ns = surface_world.shape[:2]
    poses = np.broadcast_to(
        np.eye(4) if object_poses is None else np.asarray(object_poses, dtype=np.float64), (T, 4, 4)
    )
    if poses.shape != (T, 4, 4):
        raise ValueError(f"object_poses must be [T={T}, 4, 4], got {poses.shape}")
    R, x = poses[:, :3, :3], surface_world - poses[:, None, :3, 3]
    local, object_mesh = (
        (x[..., 0, None] * R[:, None, 0] + x[..., 1, None] * R[:, None, 1] + x[..., 2, None] * R[:, None, 2]).reshape(
            -1, 3
        ),
        solid_union(object_mesh),
    )
    lo, hi = object_mesh.bounds
    cand, pen = np.flatnonzero(np.all((local >= lo) & (local <= hi), axis=1)), np.zeros(T)
    if not len(cand):
        return pen
    if certified_enabled():
        return _penetration_lazy(local, cand, object_mesh, T, ns)
    if not len(hit := cand[_inside_mesh(local[cand], object_mesh, _watertight_bodies(object_mesh))]):
        return pen
    query = _mesh_query(object_mesh)
    upper, frame = query.upper_bound(local[hit]), hit // ns
    order = np.lexsort((-upper, frame))
    starts = np.searchsorted(frame[order], np.arange(T + 1))
    for tf in range(T):
        idx, best = order[starts[tf] : starts[tf + 1]], 0.0
        for k in range(0, len(idx), _PEN_BATCH):
            if upper[idx[k]] <= best:
                break
            sel = idx[k : k + _PEN_BATCH]
            best = max(best, float(query.distance(local[hit[sel]], upper[sel]).max()))
        pen[tf] = best
    return pen


def penetration_volume_per_frame(surface_world: np.ndarray, faces: np.ndarray, bodies: Sequence[Any]) -> np.ndarray:
    """Volume (m^3) of a hand mesh ``surface_world [T, V, 3]`` inside the union of an object's rigid ``bodies``
    (``emr.datasets.bodies.RigidBody``), per frame ``[T]``: the exact boolean intersection of the closed meshes
    (:func:`emr.geometry.mesh.closed_mesh` closes the wrist and the holes of scanned objects).
    """
    import manifold3d as m3

    def solid(mesh: trimesh.Trimesh) -> Any:
        closed = closed_mesh(mesh)
        out = m3.Manifold(m3.Mesh(np.asarray(closed.vertices, np.float32), np.asarray(closed.faces, np.uint32)))
        if out.status() != m3.Error.NoError:
            raise ValueError(f"the mesh bounds no volume ({out.status()})")
        return out

    objects = [solid(solid_union(b.mesh)) for b in bodies]
    volume = np.zeros(len(surface_world))
    for t, verts in enumerate(surface_world):
        hand, inside = solid(trimesh.Trimesh(verts - verts.mean(0), faces, process=False)), m3.Manifold()
        for body, obj in zip(bodies, objects, strict=True):
            pose = np.asarray(body.poses[t], np.float64)
            inside += hand ^ obj.transform(np.c_[pose[:3, :3], pose[:3, 3] - verts.mean(0)])
        volume[t] = inside.volume()
    return volume


def _visit_bound(query: _MeshQuery, object_mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    """Distance upper bound of ``points`` that orders and prunes the Eq. 18 visit (any upper bound keeps it exact).

    Objects up to ``_UPPER_GRID_MAX_CELLS`` grid cells use the cached per-object grid of 0.1.9 (one lookup per point);
    larger ones, whose grid would take long to build, get the exact distance to the 4 nearest-centroid triangles.
    """
    from emr.geometry.certified import UPPER_GRID_PITCH, upper_grid

    lo, hi = object_mesh.bounds
    if np.prod(np.maximum(np.ceil((hi - lo) / UPPER_GRID_PITCH), 1)) <= _UPPER_GRID_MAX_CELLS:
        return upper_grid(object_mesh, lambda c: query.upper_bound(c, k=1), "mesh_query_k1")(points)
    return query.upper_bound(points, k=4) * (1.0 + 1e-12) + 1e-12


def _penetration_lazy(local: np.ndarray, cand: np.ndarray, object_mesh: trimesh.Trimesh, T: int, ns: int) -> np.ndarray:
    pen, bodies, watertight, side = (
        np.zeros(T),
        _watertight_bodies(object_mesh),
        bool(object_mesh.is_watertight),
        np.full(len(cand), -1, dtype=np.int8),
    )
    if not watertight:
        cap, q_c = winding_cap(object_mesh), local[cand]
        far = np.flatnonzero(cap.outside_box(q_c))
        if len(far):
            side[far] = cap.decide(q_c[far])
    query = _mesh_query(object_mesh)
    upper, frame = _visit_bound(query, object_mesh, local[cand]), cand // ns
    order = np.lexsort((-upper, frame))
    starts = np.searchsorted(frame[order], np.arange(T + 1))
    pos, end = starts[:-1].copy(), starts[1:]
    while True:
        live = np.flatnonzero(pos < end)
        if not len(live):
            break
        live = live[upper[order[pos[live]]] > pen[live]]
        if not len(live):
            break
        lens = np.minimum(end[live] - pos[live], _PEN_BATCH)
        rows = np.repeat(live, lens)
        sel = order[np.repeat(pos[live], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))]
        pos[live] += _PEN_BATCH
        keep = upper[sel] > pen[rows]
        sel, rows = sel[keep], rows[keep]
        ins, todo = side[sel] == 1, np.flatnonzero(side[sel] < 0)
        if len(todo):
            pts = local[cand[sel[todo]]]
            ans = _inside_mesh(pts, object_mesh, bodies) if watertight else _soup_inside_exact(pts, object_mesh)
            ins[todo], side[sel[todo]] = ans, np.where(ans, 1, 0)
        if len(sel := sel[ins]):
            pts = local[cand[sel]]
            np.maximum.at(pen, rows[ins], query.distance(pts, query.upper_bound(pts)))
    return pen


def penetration_from_field(surface_world: np.ndarray | torch.Tensor, field: Any) -> np.ndarray:
    """Eq. 18 against an object field: ``Pen_t = max_s depth_s`` per frame, in meters, ``[T]``."""
    pts = torch.as_tensor(surface_world, dtype=torch.float64)
    T, n_field, pen = pts.shape[0], getattr(field, "num_frames", None), np.zeros(pts.shape[0])
    with torch.no_grad():
        for t in range(T):
            if (depth := field.penetration(pts[t], t if n_field is None else min(t, int(n_field) - 1))).numel():
                pen[t] = max(0.0, float(depth.max()))
    return pen


def _per_clip_stats(per_clip: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    clip_gap, pen = (
        np.asarray([s["gap_mm_median"] for s in per_clip], dtype=np.float64),
        [s for s in per_clip if s["pen_mm_max"] is not None],
    )
    gap_mm, pen_mm = (
        _nanstat(np.nanmedian, clip_gap),
        (_nanstat(np.nanmedian, np.asarray([s["pen_mm_median"] for s in pen], dtype=np.float64)) if pen else None),
    )

    def med_of(key):
        v = [s.get(key) for s in per_clip if s.get(key) is not None]
        return _nanstat(np.nanmedian, np.asarray(v, np.float64)) if v else None

    return {
        "gap_mm_clip_median_mean": _nanstat(np.nanmean, clip_gap),
        "pen_mm_clip_max_mean": _nanstat(np.nanmean, np.asarray([s["pen_mm_max"] for s in pen], dtype=np.float64))
        if pen
        else None,
        "gap_mm_clip_median_median": gap_mm,
        "pen_mm_clip_median_median": pen_mm,
        "gap_mm_tab1": gap_mm,
        "pen_mm_tab1": pen_mm,
        "pen_mm_tab1_shell": med_of("pen_mm_median_shell"),
        "pen_mm_tab1_cavity": med_of("pen_mm_median_cavity"),
    }


def aggregate(clips: Sequence[ClipMetrics]) -> dict[str, Any]:
    """Pool clip metrics; rates are fractions in [0, 1], distances in mm."""
    clips = list(clips)
    per_clip = [c.summary() for c in clips]
    n, n_est, n_rr, n_rp, n_ic = (
        sum(s[k] for s in per_clip)
        for k in ("n_anchor_frames", "n_established", "n_correct_region", "n_correct_pad", "n_in_cone")
    )
    gaps, pen_clips = (
        (np.concatenate([c.records.gap_mm for c in clips]) if clips else np.zeros(0)),
        [c for c in clips if c.penetration_mm is not None],
    )
    pen_active, pen_all = (
        (np.concatenate([c.penetration_mm[c.frame_has_anchor] for c in pen_clips]) if pen_clips else np.zeros(0)),
        (np.concatenate([c.penetration_mm for c in pen_clips]) if pen_clips else np.zeros(0)),
    )
    return {
        "n_clips": len(clips),
        "n_anchor_frames": n,
        "n_established": n_est,
        "n_correct_region": n_rr,
        "n_correct_pad": n_rp,
        "n_in_cone": n_ic,
        "n_pen_clips": len(pen_clips),
        "n_pen_frames": int(pen_active.size),
        "contact_rate": _ratio(n_est, n),
        "correct_region_rate": _ratio(n_rr, n),
        "correct_pad_rate": _ratio(n_rp, n),
        "in_cone_rate": _ratio(n_ic, n),
        "gap_mm_pooled_median": _median(gaps),
        "pen_mm_pooled_median": _median(pen_active) if pen_clips else None,
        "pen_mm_pooled_median_all_frames": _median(pen_all) if pen_clips else None,
        "region_given_contact": _ratio(n_rr, n_est),
        "pad_given_contact": _ratio(n_rp, n_est),
        "in_cone_given_contact": _ratio(n_ic, n_est),
        **_per_clip_stats(per_clip),
        "per_clip": per_clip,
    }


def _weighted_mean(beds: Sequence[Mapping[str, Any]], key: str, weight: str) -> float | None:
    if not (
        pairs := [(b[key], b[weight]) for b in beds if b.get(key) is not None and b[weight] > 0 and np.isfinite(b[key])]
    ):
        return None
    v, w = np.asarray(pairs, dtype=np.float64).T
    return float((v * w).sum() / w.sum())


def combine_beds(beds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine :func:`aggregate` outputs of several beds the way Tab. 1 does."""
    n, out, per_clip = (
        sum(b["n_anchor_frames"] for b in beds),
        {k: sum(b[k] for b in beds) for k in _COUNT_KEYS},
        [s for b in beds for s in b.get("per_clip", [])],
    )
    out.update(
        contact_rate=_ratio(out["n_established"], n),
        correct_region_rate=_ratio(out["n_correct_region"], n),
        correct_pad_rate=_ratio(out["n_correct_pad"], n),
        in_cone_rate=_ratio(out["n_in_cone"], n),
        gap_mm_pooled_median=None,
        pen_mm_pooled_median=None,
        pen_mm_pooled_median_all_frames=None,
        region_given_contact=_ratio(out["n_correct_region"], out["n_established"]),
        pad_given_contact=_ratio(out["n_correct_pad"], out["n_established"]),
        in_cone_given_contact=_ratio(out["n_in_cone"], out["n_established"]),
        **_per_clip_stats(per_clip),
    )
    out.update(
        gap_mm_tab1=_weighted_mean(beds, "gap_mm_tab1", "n_anchor_frames"),
        pen_mm_tab1=_weighted_mean(beds, "pen_mm_tab1", "n_pen_frames"),
        per_clip=per_clip,
    )
    return out


TABLE_ROWS: dict[str, list[tuple[str, str, str]]] = {
    "tab1": [
        ("Contact rate (%) ↑", "contact_rate", "rate"),
        ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"),
        ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
        ("Penetration (mm) ↓", "pen_mm_tab1", "mm"),
    ],
    "ablation": [
        ("Contact (%) ↑", "contact_rate", "rate"),
        ("Region \\| contact (%) ↑", "region_given_contact", "rate"),
        ("In-cone \\| contact (%) ↑", "in_cone_given_contact", "rate"),
        ("Gap (mm) ↓", "gap_mm_clip_median_mean", "mm"),
        ("Pen. (mm) ↓", "pen_mm_clip_max_mean", "mm"),
    ],
    "by_source": [
        ("Contact rate (%) ↑", "contact_rate", "rate"),
        ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"),
        ("Gap (mm) ↓", "gap_mm_clip_median_median", "mm"),
        ("Penetration (mm) ↓", "pen_mm_clip_median_median", "mm"),
    ],
}


def format_table(
    results: Mapping[str, Mapping[str, Any]],
    *,
    protocol: str = "tab1",
    methods_as_columns: bool | None = None,
    extra_rows: Sequence[tuple[str, str, str]] = (),
    digits_rate: int = 1,
    digits_mm: int = 2,
) -> str:
    """Markdown table of :func:`aggregate` results, ``results[method] -> aggregate``."""
    if protocol not in TABLE_ROWS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {sorted(TABLE_ROWS)}")
    rows, methods = list(TABLE_ROWS[protocol]) + list(extra_rows), list(results)
    methods_as_columns = (protocol != "ablation") if methods_as_columns is None else methods_as_columns
    if missing := sorted({(m, key) for m in methods for _, key, _ in rows if key not in results[m]}):
        warnings.warn(f"format_table: keys missing from results (printed as '–'): {missing}", stacklevel=2)

    def fmt(v, kind):
        if v is None or not np.isfinite(v):
            return "–"
        return f"{100.0 * v:.{digits_rate}f}" if kind == "rate" else f"{v:.{digits_mm}f}"

    cell = {(m, key): fmt(results[m].get(key), kind) for m in methods for _, key, kind in rows}
    if methods_as_columns:
        return "\n".join(
            ["| Metric | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
            + [f"| {lab} | " + " | ".join(cell[(m, key)] for m in methods) + " |" for lab, key, _ in rows]
        )
    return "\n".join(
        ["| Variant | " + " | ".join(lab for lab, _, _ in rows) + " |", "|---|" + "---:|" * len(rows)]
        + [f"| {m} | " + " | ".join(cell[(m, key)] for _, key, _ in rows) + " |" for m in methods]
    )


__all__ = [
    "CONE_DEG",
    "DELTA_C",
    "PALM_LABEL",
    "TABLE_ROWS",
    "AnchorFrameRecords",
    "ClipMetrics",
    "aggregate",
    "bodies_penetration_per_frame",
    "combine_beds",
    "evaluate_trajectory",
    "format_table",
    "link_visual_watertight",
    "pad_finger_labels",
    "penetration_from_field",
    "penetration_per_frame",
    "penetration_volume_per_frame",
]
