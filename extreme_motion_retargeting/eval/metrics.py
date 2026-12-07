"""Contact-fidelity metrics of App. G (Eqs. 15-18) and their reporting (Tab. 1, Tab. 6-8).

Eq., Tab. and App. numbers in this module refer to CARD (arXiv 2610.36539) unless stated otherwise.

Notation of App. G: an *anchor-frame* ``a`` is one contact force target ``C_f = (c_f, d_f,
F_f)`` of one frame, graded against its assigned robot link ``f``. ``M_f`` is that link's
visual geometry in its body frame, ``S_f`` its pad samples, ``S_f^pal`` the palmar-face
samples (``RobotHand.pad_palmar_mask``) and ``s*_f`` the pad sample nearest ``c_f``.

Per anchor-frame (:func:`evaluate_trajectory`):

* Eq. 15, established: ``chi_a = (1[c_f in M_f] OR 1[dist(c_f, dM_f) <= delta_c]) AND
  1[s*_f in S_f^pal]`` with ``delta_c = 2 mm`` (grouped reading, default; the reading
  ``inside OR (within AND palmar)`` is stored too and selectable). CR is the mean of
  ``chi_a``.
* Correct region (RR): established AND the palmar pad sample nearest ``c_f`` over the whole
  hand lies on a pad of the demonstrated finger (finger level, as App. G is written). The
  stricter pad level (that nearest palmar sample lies on the assigned pad itself) is
  reported as an extra column.
* Eq. 16, in-cone (IC): established AND ``n(s*_f(q)) . d_f >= cos 45 deg`` (signed).
* Eq. 17, gap: ``dist(c_f, dM_f)`` in mm.
* Eq. 18, penetration (only with an object mesh or an object field such as the App. D
  pseudo-object): per frame ``max_s delta_s(q)`` over the whole-hand surface samples
  (``RobotHand.hand_surface_local``), in mm.

Anchors are given per human region (18) and are mapped to robot pads with
``RobotHand.merge_region_anchors``, the same call the solver makes, so every method is graded
against the identical stored anchors and only the hand pose differs.

Pooling (:func:`aggregate`): Tab. 1 and Tab. 8 pool the rates over all anchor-frames of all
clips; their millimeter rows are the median over clips of the per-clip median (Tab. 8
caption; every single-bed Tab. 1 mm value equals its Tab. 8 value), and the Tab. 1 glove +
motion capture row weights the two beds' values by anchor-frames (:func:`combine_beds`).
App. E (Tab. 6-7) reports Region | contact = RR / CR, the per-clip median gap and the
per-clip maximum penetration, each averaged over clips. Medians pooled over all
anchor-frames are exposed as extra keys.

Implementation notes: ``M_f`` is cached per robot in the body frame of the pad link, the
anchors are moved into the link frames (never the meshes into the world), point-mesh
distances are exact (:func:`extreme_motion_retargeting.geometry.mesh.closest_point_on_triangles`, with a
bounding-sphere candidate filter that does not change the result) and nearest pad samples
come from per-pad k-d trees in the link frames.
"""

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
from scipy.spatial import cKDTree

from extreme_motion_retargeting.geometry.certified import certified_enabled
from extreme_motion_retargeting.geometry.mesh import (
    _winding_path,
    closest_point_on_triangles,
    points_inside_mesh,
    solid_union,
    watertight_bodies,
    winding_inside_path,
)
from extreme_motion_retargeting.robots.hand_model import RobotHand

# Eq. 15: contact tolerance delta_c (App. G).
DELTA_C: float = 0.002
# Eq. 16: half-angle of the friction cone (App. G).
CONE_DEG: float = 45.0
# Finger label of the palm-type pads and regions (palm, upper_palm, pinky_base).
PALM_LABEL: str = "palm"

# Upper bound on the (point, triangle) pairs of one chunk of the candidate filter.
_MAX_PAIRS = 1 << 22
# Upper bound on the candidate pairs evaluated exactly at once (bounds temporary memory).
_MAX_EXACT_PAIRS = 1 << 18
# Triangles (nearest by centroid) whose exact distance gives the distance upper bound.
_K_UPPER = 8
# Radius quantiles splitting a mesh's triangles into the groups of the exact distance query.
_RADIUS_QUANTILES = (0.5, 0.9, 0.99)
# Points per round of the early-terminated per-frame maximum of Eq. 18.
_PEN_BATCH = 64


# ----------------------------------------------------------------------------------------
# Exact point-mesh distance with a conservative candidate filter
# ----------------------------------------------------------------------------------------


class _MeshQuery:
    """Exact unsigned distance from points to a fixed triangle mesh (numpy in, numpy out).

    Same result as :func:`extreme_motion_retargeting.geometry.mesh.point_mesh_distance` (degenerate triangles are
    dropped the same way), but each point is only tested against the triangles whose
    bounding sphere can still beat its upper bound. The upper bound is the exact distance
    to the few triangles whose centroids are nearest the point (any triangle's distance is
    attained on the surface, so it bounds the true distance from above) and
    ``|p - centre| - radius`` a lower bound per triangle, so the filter is exact.
    """

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, k_upper: int = _K_UPPER) -> None:
        v = torch.as_tensor(np.asarray(vertices, dtype=np.float64))
        f = torch.as_tensor(np.asarray(faces, dtype=np.int64))
        tri = v[f]
        area2 = torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
        scale_sq = ((v.amax(dim=0) - v.amin(dim=0)) ** 2).sum()
        keep = area2 > 1e-12 * scale_sq  # same rule as extreme_motion_retargeting.geometry.mesh
        tri = tri[keep]
        if tri.shape[0] == 0:
            raise ValueError("mesh has no non-degenerate triangle")
        self.a, self.b, self.c = tri[:, 0], tri[:, 1], tri[:, 2]
        self.centre = tri.mean(dim=1)
        self.radius = (tri - self.centre[:, None]).norm(dim=-1).amax(dim=1)
        # Centroid k-d tree of the upper bound. It holds one point per triangle (instead of a
        # dense surface sampling), so queries far from the surface, e.g. hand samples deep
        # inside a large object in Eq. 18, stay cheap, and the exact triangle distances keep
        # the bound tight (which the early termination of Eq. 18 relies on).
        self._centroid_tree = cKDTree(self.centre.numpy())
        self._k_upper = int(max(1, min(k_upper, tri.shape[0])))
        self.lower = v.amin(dim=0).numpy()
        self.upper = v.amax(dim=0).numpy()

    def upper_bound(self, points: np.ndarray, k: int | None = None) -> np.ndarray:
        """Upper bound ``[P]`` of the distance: exact distance to the ``k`` nearest-centroid
        triangles (default ``k_upper``; any ``k`` gives a valid bound, smaller ones are cheaper
        and looser, and the bound for ``k`` is never below the one for a larger ``k``)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros(0)
        kk = self._k_upper if k is None else int(max(1, min(k, self._k_upper)))
        _, nn = self._centroid_tree.query(points, k=kk)
        nn = torch.as_tensor(np.asarray(nn, dtype=np.int64).reshape(len(points), kk))
        out = np.empty(len(points))
        step = max(1, _MAX_EXACT_PAIRS // kk)
        for s in range(0, len(points), step):
            p = torch.as_tensor(points[s : s + step])[:, None]  # [n, 1, 3]
            f = nn[s : s + step]  # [n, k]
            cand = closest_point_on_triangles(p, self.a[f], self.b[f], self.c[f])
            out[s : s + step] = (cand - p).norm(dim=-1).amin(dim=-1).numpy()
        return out

    def distance(self, points: np.ndarray, upper: np.ndarray | None = None) -> np.ndarray:
        """Exact distance ``[P]`` (m) from ``points[P, 3]`` to the mesh surface.

        ``upper`` optionally passes precomputed :meth:`upper_bound` values.
        """
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(points) == 0:
            return np.zeros(0)
        if upper is None:
            upper = self.upper_bound(points)
        if certified_enabled():
            return self._distance_ball(points, np.asarray(upper, dtype=np.float64))
        p_all = torch.as_tensor(points)
        ub_all = torch.as_tensor(np.asarray(upper, dtype=np.float64))
        out = torch.empty(len(points), dtype=torch.float64)
        n_tri = self.centre.shape[0]
        chunk = max(1, _MAX_PAIRS // n_tri)
        for s in range(0, len(points), chunk):
            p, ub = p_all[s : s + chunk], ub_all[s : s + chunk]
            lb = torch.cdist(p, self.centre, compute_mode="donot_use_mm_for_euclid_dist") - self.radius
            pi, fi = torch.nonzero(lb <= ub[:, None] * (1.0 + 1e-9) + 1e-12, as_tuple=True)
            best = torch.full((p.shape[0],), math.inf, dtype=torch.float64)
            for k in range(0, pi.shape[0], _MAX_EXACT_PAIRS):
                pk, fk = pi[k : k + _MAX_EXACT_PAIRS], fi[k : k + _MAX_EXACT_PAIRS]
                cand = closest_point_on_triangles(p[pk], self.a[fk], self.b[fk], self.c[fk])
                d2 = ((cand - p[pk]) ** 2).sum(-1)
                best = best.scatter_reduce(0, pk, d2, reduce="amin")
            # The upper bound is attained on the surface, so it caps the result (rounding).
            out[s : s + chunk] = torch.minimum(best.sqrt(), ub)
        return out.numpy()


    def _distance_ball(self, points: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """:meth:`distance` with the candidate triangles taken from a centroid ball query.

        The result is ``min(min over candidates of the exact distance, upper)``. Every
        triangle whose exact distance is at most ``upper`` has its centroid within
        ``upper + radius`` of the point, and triangles farther than ``upper`` cannot change
        that value, so any candidate set containing the former gives the same result. The full
        scan's set (``|p - centre| - radius <= upper (1 + 1e-9) + 1e-12``) and this one (the
        centroids within ``upper (1 + 1e-9) + 1e-12 + max radius``, from the k-d tree) both do,
        and the per-pair arithmetic is the same, so the returned distances are identical.

        The triangles are queried in groups of similar radius (:meth:`_radius_groups`), each
        padding the ball by its own largest radius rather than the mesh's, and the candidates
        are then cut to the full scan's set by the per-triangle bound. A few large triangles
        (the SHARPA link meshes have radii up to 3 cm next to a median below 1 mm) otherwise
        pull every small triangle within that distance into the exact test.
        """
        out = np.empty(len(points))
        p_all = torch.as_tensor(points)
        groups = self._radius_groups()
        centre, radius = self._centre_np, self._radius_np
        step = 256
        for s in range(0, len(points), step):
            pts, ub = points[s : s + step], upper[s : s + step]
            reach = ub * (1.0 + 1e-9) + 1e-12
            pis, fis = [], []
            for tree, ids, rmax in groups:
                lists = tree.query_ball_point(pts, reach + rmax + 1e-9)
                counts = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
                if counts.sum():
                    pis.append(np.repeat(np.arange(len(pts)), counts))
                    fis.append(ids[np.concatenate([np.asarray(x, dtype=np.int64) for x in lists])])
            pi_np = np.concatenate(pis) if pis else np.zeros(0, dtype=np.int64)
            fi_np = np.concatenate(fis) if fis else np.zeros(0, dtype=np.int64)
            if len(pi_np):
                # the full scan's candidate set: |p - centre| - radius <= upper (1 + 1e-9) + 1e-12
                diff = centre[fi_np] - pts[pi_np]
                keep = np.sqrt(np.einsum("ij,ij->i", diff, diff)) - radius[fi_np] <= reach[pi_np]
                pi_np, fi_np = pi_np[keep], fi_np[keep]
            pi, fi = torch.as_tensor(pi_np), torch.as_tensor(fi_np)
            p = p_all[s : s + step]
            ub_t = torch.as_tensor(ub)
            best = torch.full((p.shape[0],), math.inf, dtype=torch.float64)
            for k in range(0, pi.shape[0], _MAX_EXACT_PAIRS):
                pk, fk = pi[k : k + _MAX_EXACT_PAIRS], fi[k : k + _MAX_EXACT_PAIRS]
                cand = closest_point_on_triangles(p[pk], self.a[fk], self.b[fk], self.c[fk])
                d2 = ((cand - p[pk]) ** 2).sum(-1)
                best = best.scatter_reduce(0, pk, d2, reduce="amin")
            out[s : s + step] = torch.minimum(best.sqrt(), ub_t).numpy()
        return out

    def _radius_groups(self) -> list[tuple[cKDTree, np.ndarray, float]]:
        """Triangles split by bounding-sphere radius (quantiles 50 / 90 / 99 %): per group a
        centroid k-d tree, the triangle indices and the group's largest radius (built once)."""
        groups = getattr(self, "_groups", None)
        if groups is None:
            self._centre_np = self.centre.numpy()
            self._radius_np = self.radius.numpy()
            r = self._radius_np
            edges = np.unique(np.quantile(r, _RADIUS_QUANTILES))
            label = np.searchsorted(edges, r, side="left")
            groups = []
            for g in np.unique(label):
                ids = np.flatnonzero(label == g)
                groups.append((cKDTree(self._centre_np[ids]), ids, float(r[ids].max())))
            self._groups = groups
        return groups


def _watertight_bodies(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh] | None:
    """Alias of :func:`extreme_motion_retargeting.geometry.mesh.watertight_bodies` (cached by the callers)."""
    return watertight_bodies(mesh)


def _inside_mesh(
    points: np.ndarray, mesh: trimesh.Trimesh, bodies: list[trimesh.Trimesh] | None = None
) -> np.ndarray:
    """Inside test ``[P]`` of Eq. 15 / Eq. 18: :func:`extreme_motion_retargeting.geometry.mesh.points_inside_mesh`.

    Overlapping watertight shells are handled there (union of the solid bodies, per-body
    ray test); ``bodies`` is the cached :func:`_watertight_bodies` of ``mesh``.
    """
    return points_inside_mesh(points, mesh, bodies)


@dataclass
class _Component:
    """One part of a link's visual geometry (link frame) for the inside test of Eq. 15."""

    link: str
    mesh: trimesh.Trimesh
    lower: np.ndarray
    upper: np.ndarray
    bodies: list[trimesh.Trimesh] | None = None  # set for multi-shell watertight meshes

    @property
    def watertight(self) -> bool:
        return bool(self.mesh.is_watertight)


@dataclass
class _LinkGeometry:
    """``M_f`` of one pad link: its components and a distance query over their union."""

    link: str
    components: list[_Component]
    query: _MeshQuery

    def inside(self, points: np.ndarray) -> np.ndarray:
        """``1[c in M_f]``: inside any component (see :func:`_inside_mesh`)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        out = np.zeros(len(points), dtype=bool)
        for comp in self.components:
            box = np.all((points >= comp.lower) & (points <= comp.upper), axis=1) & ~out
            if box.any():
                out[np.flatnonzero(box)] = _inside_mesh(points[box], comp.mesh, comp.bodies)
        return out


@dataclass
class _HandEvalData:
    """Per-robot evaluation cache (link-frame meshes, pad k-d trees, finger labels)."""

    links: list[_LinkGeometry]
    pad_finger: list[str]
    pad_trees: list[cKDTree | None]  # all valid samples of each pad
    pad_tree_index: list[np.ndarray]  # tree row -> padded sample index
    palmar_trees: list[cKDTree | None]  # palmar samples only
    palmar_tree_index: list[np.ndarray]
    pad_palmar: np.ndarray  # [F, S] bool
    pad_normals: np.ndarray  # [F, S, 3] link frame
    pad_link_index: np.ndarray  # [F]


_CACHE: "weakref.WeakKeyDictionary[RobotHand, _HandEvalData]" = weakref.WeakKeyDictionary()


def _rigid_offsets(robot: RobotHand, link: str, others: Sequence[str]) -> dict[str, np.ndarray]:
    """``link <- other`` transforms of pad components; raise if they move with the joints."""
    kin = robot.kinematics
    lo, hi = kin.lower.detach().cpu().double(), kin.upper.detach().cpu().double()
    thetas = torch.stack((torch.zeros_like(lo), 0.3 * lo + 0.7 * hi)).to(kin.lower.dtype)
    poses = kin(thetas.to(kin.lower.device)).detach().cpu().double().numpy()
    li = robot.link_index[link]
    out = {}
    for other in others:
        oi = robot.link_index[other]
        rel = [np.linalg.inv(p[li]) @ p[oi] for p in poses]
        tol = 1e-9 if kin.lower.dtype == torch.float64 else 1e-5
        if not np.allclose(rel[0], rel[1], atol=tol):
            raise ValueError(f"pad component {other!r} is not rigidly attached to {link!r}")
        out[other] = rel[0]
    return out


def _link_visual_geometry(robot: RobotHand, link: str) -> _LinkGeometry:
    """Visual geometry ``M_f`` of pad link ``link`` in its body frame (App. G).

    ASSUMPTION: ``M_f`` is the union of the visual meshes of the link and of its pad
    components (``RobotConfig.pad_links_of``; on SHARPA the fingertip elastomer of every
    distal link, a separate URDF link rigidly fixed to the DP). The elastomer is the part
    of the fingertip that makes the contact, so leaving it out would count a contact on
    the tactile pad as a miss. ASSUMPTION: a component without visual geometry falls back
    to its collision geometry. ``dist(c, dM_f)`` is the distance to the nearest surface of
    any component, which equals the distance to the union's boundary for every point
    outside the union (the only case where Eq. 15 needs it).
    """
    comps = list(robot.config.pad_links_of(link))
    if link not in comps:
        comps.insert(0, link)
    offsets = _rigid_offsets(robot, link, [c for c in comps if c != link])
    components = []
    for comp in comps:
        specs = robot.kinematics.visual.get(comp) or robot.kinematics.collision.get(comp) or []
        parts = [spec.load() for spec in specs]
        if not parts:
            continue
        mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        if comp != link:
            mesh.apply_transform(offsets[comp])
        components.append(
            _Component(comp, mesh, mesh.bounds[0].copy(), mesh.bounds[1].copy(), _watertight_bodies(mesh))
        )
    if not components:
        raise ValueError(f"link {link!r} has no visual or collision geometry")
    verts = np.concatenate([c.mesh.vertices for c in components])
    offs = np.cumsum([0] + [len(c.mesh.vertices) for c in components])
    faces = np.concatenate([c.mesh.faces + o for c, o in zip(components, offs, strict=False)])
    return _LinkGeometry(link, components, _MeshQuery(verts, faces))


def pad_finger_labels(robot: RobotHand) -> list[str]:
    """Finger of every pad link of ``robot`` (see :func:`_pad_finger_labels`)."""
    return _pad_finger_labels(robot)


def _pad_finger_labels(robot: RobotHand) -> list[str]:
    """Finger of every pad link; pads outside the finger chains get ``PALM_LABEL``.

    ASSUMPTION: at the finger level of the correct-region test, the palm-type pads (SHARPA:
    palm body and pinky metacarpal, which carry palm, upper_palm and pinky_base) form one
    class "palm", matching ``extreme_motion_retargeting.human.regions.region_finger`` returning None for the
    palm-type regions.
    """
    owner = {}
    for finger, cfg in robot.config.fingers.items():
        for link in cfg.segment_links.values():
            owner[link] = finger
    return [owner.get(link, PALM_LABEL) for link in robot.pad_links]


def _eval_data(robot: RobotHand) -> _HandEvalData:
    data = _CACHE.get(robot)
    if data is not None:
        return data
    pts = robot.pad_points_local.detach().cpu().double().numpy()
    nrm = robot.pad_normals_local.detach().cpu().double().numpy()
    valid = robot.pad_valid.detach().cpu().numpy().astype(bool)
    palmar = robot.pad_palmar_mask.detach().cpu().numpy().astype(bool) & valid
    trees, tree_idx, ptrees, ptree_idx = [], [], [], []
    for f in range(len(robot.pad_links)):
        for mask, t_list, i_list in ((valid[f], trees, tree_idx), (palmar[f], ptrees, ptree_idx)):
            idx = np.flatnonzero(mask)
            t_list.append(cKDTree(pts[f, idx]) if len(idx) else None)
            i_list.append(idx)
    data = _HandEvalData(
        links=[_link_visual_geometry(robot, link) for link in robot.pad_links],
        pad_finger=_pad_finger_labels(robot),
        pad_trees=trees,
        pad_tree_index=tree_idx,
        palmar_trees=ptrees,
        palmar_tree_index=ptree_idx,
        pad_palmar=palmar,
        pad_normals=nrm,
        pad_link_index=robot.pad_link_index.detach().cpu().numpy(),
    )
    _CACHE[robot] = data
    return data


def link_visual_watertight(robot: RobotHand) -> dict[str, bool]:
    """Watertightness of every component of ``M_f`` (decides the inside test used).

    On SHARPA Wave the DP and elastomer visual meshes are watertight single shells (exact
    ray test) and the pinky MC visual mesh is watertight with 4 overlapping shells (ray
    test per shell, OR-ed; see :func:`_inside_mesh`); the PP, MP, thumb MC/PP and palm
    visual meshes are open multi-shell STLs and use the generalized winding number
    (> 0.5), which unlike ray parity tolerates their overlapping shells.
    """
    return {c.link: c.watertight for g in _eval_data(robot).links for c in g.components}


# ----------------------------------------------------------------------------------------
# Per-clip evaluation
# ----------------------------------------------------------------------------------------


@dataclass
class AnchorFrameRecords:
    """Per-anchor-frame table (struct of arrays, ``N`` rows), App. G.

    Attributes:
        frame, pad: frame index and pad index (``RobotHand.pad_links``) of each row.
        pad_link: link name per row; regions: the active human regions merged into it.
        finger: demonstrated finger of the pad (``PALM_LABEL`` for palm-type pads).
        force: merged force (N).
        inside: ``1[c_f in M_f]``; gap_mm: ``dist(c_f, dM_f)`` (Eq. 17, unsigned);
        within_delta: ``gap <= delta_c``.
        nearest_sample: padded index of ``s*_f`` on the assigned pad;
        nearest_sample_dist_mm: ``|c_f - s*_f|``; nearest_sample_palmar: ``s*_f in S^pal``.
        established: ``chi_a`` of Eq. 15 under the reading selected by ``eq15``; every
        rate (CR, RR, IC) uses it. established_sentence: ``inside OR (within AND palmar)``
        (App. G sentence); established_grouped: ``(inside OR within) AND palmar``.
        cos_normal: ``n(s*_f) . d_f``; in_cone: Eq. 16 indicator (includes ``chi_a``).
        nearest_palmar_pad: pad of the palmar sample nearest ``c_f`` over the whole hand;
        nearest_palmar_dist_mm: its distance.
        correct_region: finger-level RR indicator; correct_pad: pad-level indicator.
    """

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

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def gap_signed_mm(self) -> np.ndarray:
        """Gap with a negative sign inside ``M_f`` (diagnostic; Eq. 17 is unsigned)."""
        return np.where(self.inside, -self.gap_mm, self.gap_mm)

    _LIST_FIELDS = ("pad_link", "regions", "finger")

    def to_npz_dict(self, prefix: str = "") -> dict[str, np.ndarray]:
        """Arrays for ``np.savez`` (list columns as one JSON string); see :meth:`from_npz_dict`."""
        out: dict[str, np.ndarray] = {}
        lists = {}
        for k in self.__dataclass_fields__:
            v = getattr(self, k)
            if k in self._LIST_FIELDS:
                lists[k] = [list(x) if isinstance(x, tuple) else x for x in v]
            else:
                out[prefix + k] = np.asarray(v)
        out[prefix + "lists"] = np.asarray(json.dumps(lists))
        return out

    @classmethod
    def from_npz_dict(cls, data: Mapping[str, Any], prefix: str = "") -> AnchorFrameRecords:
        lists = json.loads(str(data[prefix + "lists"]))
        kwargs: dict[str, Any] = {k: np.asarray(data[prefix + k]) for k in cls.__dataclass_fields__
                                  if k not in cls._LIST_FIELDS}
        kwargs["pad_link"] = [str(x) for x in lists["pad_link"]]
        kwargs["regions"] = [tuple(str(r) for r in x) for x in lists["regions"]]
        kwargs["finger"] = [str(x) for x in lists["finger"]]
        return cls(**kwargs)

    def to_dicts(self) -> list[dict[str, Any]]:
        """One plain dict per anchor-frame (e.g. for JSON / CSV export)."""
        keys = [k for k in self.__dataclass_fields__]
        rows = []
        for i in range(len(self)):
            row = {}
            for k in keys:
                v = getattr(self, k)[i]
                row[k] = v.item() if isinstance(v, np.generic) else (list(v) if isinstance(v, tuple) else v)
            rows.append(row)
        return rows


@dataclass
class ClipMetrics:
    """Metrics of one retargeted clip (App. G).

    Attributes:
        records: per-anchor-frame table.
        num_frames: T.
        frame_has_anchor: ``[T]`` frames with at least one active (merged) anchor.
        penetration_mm: ``[T]`` Eq. 18 per frame (clipped at 0), or None without object.
        delta_c, cone_deg: thresholds used.
        name: optional clip name.
        penetration_shell_mm: ``[T]`` Eq. 18 against the object mesh (shell) alone, when an
            object mesh was given (equal to ``penetration_mm`` without a filled solid).
        penetration_cavity_mm: ``[T]`` depth below the cavity-filled solid alone, when one
            was given (``penetration_mm`` is the maximum of both).
    """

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
        out = self.records.to_npz_dict(prefix + "records_")
        out[prefix + "frame_has_anchor"] = np.asarray(self.frame_has_anchor, dtype=bool)
        if self.penetration_mm is not None:
            out[prefix + "penetration_mm"] = np.asarray(self.penetration_mm, dtype=np.float64)
        for key in ("penetration_shell_mm", "penetration_cavity_mm"):
            if getattr(self, key) is not None:
                out[prefix + key] = np.asarray(getattr(self, key), dtype=np.float64)
        info = {"num_frames": int(self.num_frames), "delta_c": float(self.delta_c), "cone_deg": float(self.cone_deg),
                "name": self.name, "meta": self.meta}
        out[prefix + "info"] = np.asarray(json.dumps(info))
        return out

    @classmethod
    def from_npz_dict(cls, data: Mapping[str, Any], prefix: str = "") -> ClipMetrics:
        info = json.loads(str(data[prefix + "info"]))
        pen_key = prefix + "penetration_mm"
        keys = data.files if hasattr(data, "files") else data
        has_pen = pen_key in keys

        def opt(name: str) -> np.ndarray | None:
            return np.asarray(data[prefix + name], dtype=np.float64) if prefix + name in keys else None

        return cls(
            records=AnchorFrameRecords.from_npz_dict(data, prefix + "records_"),
            num_frames=int(info["num_frames"]),
            frame_has_anchor=np.asarray(data[prefix + "frame_has_anchor"], dtype=bool),
            penetration_mm=np.asarray(data[pen_key], dtype=np.float64) if has_pen else None,
            delta_c=float(info["delta_c"]),
            cone_deg=float(info["cone_deg"]),
            name=info["name"],
            meta=dict(info.get("meta") or {}),
            penetration_shell_mm=opt("penetration_shell_mm"),
            penetration_cavity_mm=opt("penetration_cavity_mm"),
        )

    def with_delta_c(self, delta_c: float, pad_finger: Sequence[str]) -> ClipMetrics:
        """These metrics with another Eq. 15 tolerance ``delta_c`` (m): ``within_delta``,
        ``established`` (both readings, the stored one kept), ``in_cone``, ``correct_region``
        and ``correct_pad`` re-derived from the stored rows; distances, penetration and the
        nearest samples are unchanged. ``pad_finger``: finger label per pad index
        (:func:`pad_finger_labels`). Reported as "contact@k" for ``delta_c`` = k mm."""
        r = self.records
        within = np.asarray(r.gap_mm) <= delta_c * 1000.0
        pal = np.asarray(r.nearest_sample_palmar, dtype=bool)
        inside = np.asarray(r.inside, dtype=bool)
        sentence = inside | (within & pal)
        grouped = (inside | within) & pal
        was_sentence = len(r) > 0 and np.array_equal(r.established, r.established_sentence) \
            and not np.array_equal(r.established, r.established_grouped)
        est = sentence if was_sentence else grouped
        near = np.asarray(r.nearest_palmar_pad, dtype=np.int64)
        same_finger = np.asarray([pad_finger[g] == fi for g, fi in zip(near, r.finger, strict=True)], dtype=bool)
        rec = replace(r, within_delta=within, established=est, established_sentence=sentence,
                      established_grouped=grouped,
                      in_cone=est & (np.asarray(r.cos_normal) >= math.cos(math.radians(self.cone_deg))),
                      correct_region=est & same_finger, correct_pad=est & (near == np.asarray(r.pad)))
        return replace(self, records=rec, delta_c=float(delta_c))

    def summary(self) -> dict[str, Any]:
        """Per-clip rates (fractions in [0, 1]), medians and maxima (mm)."""
        r = self.records
        n = len(r)
        pen_active = pen_all = None
        if self.penetration_mm is not None:
            pen_all = self.penetration_mm
            pen_active = self.penetration_mm[self.frame_has_anchor]
        n_est = int(r.established.sum())
        return {
            "name": self.name,
            "n_frames": self.num_frames,
            "n_anchor_frames": n,
            "n_established": n_est,
            "n_correct_region": int(r.correct_region.sum()),
            "n_correct_pad": int(r.correct_pad.sum()),
            "n_in_cone": int(r.in_cone.sum()),
            "contact_rate": _ratio(n_est, n),
            "correct_region_rate": _ratio(int(r.correct_region.sum()), n),
            "correct_pad_rate": _ratio(int(r.correct_pad.sum()), n),
            "in_cone_rate": _ratio(int(r.in_cone.sum()), n),
            "region_given_contact": _ratio(int(r.correct_region.sum()), n_est),
            "pad_given_contact": _ratio(int(r.correct_pad.sum()), n_est),
            "in_cone_given_contact": _ratio(int(r.in_cone.sum()), n_est),
            "gap_mm_median": _median(r.gap_mm),
            "gap_mm_mean": float(r.gap_mm.mean()) if n else math.nan,
            "pen_mm_median": None if pen_active is None else _median(pen_active),
            "pen_mm_median_all_frames": None if pen_all is None else _median(pen_all),
            "pen_mm_max": None if pen_all is None else (float(pen_all.max()) if len(pen_all) else math.nan),
            # Shell and cavity-filled readings of Eq. 18 separately (anchor-carrying frames).
            "pen_mm_median_shell": (None if self.penetration_shell_mm is None
                                    else _median(self.penetration_shell_mm[self.frame_has_anchor])),
            "pen_mm_median_cavity": (None if self.penetration_cavity_mm is None
                                     else _median(self.penetration_cavity_mm[self.frame_has_anchor])),
        }


def _ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else math.nan


def _median(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.median(x)) if x.size else math.nan


def _transform_inverse_apply(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``T^-1 p`` for rigid ``T[N, 4, 4]`` and points ``p[N, 3]``."""
    R, t = T[:, :3, :3], T[:, :3, 3]
    return np.einsum("nji,nj->ni", R, p - t)


def _rotate_inverse(T: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("nji,nj->ni", T[:, :3, :3], v)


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
    """Grade a robot trajectory against stored anchors (App. G, Eqs. 15-18).

    Args:
        robot: the robot hand model.
        q: ``[T, dof]`` configurations ``[t, omega, theta]`` in the anchors' world frame.
        anchors: per human region anchors, a :class:`extreme_motion_retargeting.contact.ContactAnchors` or any
            object with ``region_names``, ``c[T, R, 3]``, ``d[T, R, 3]``, ``F[T, R]`` and
            ``active[T, R]``. They are mapped to pads with ``robot.merge_region_anchors``,
            exactly as the solver does (force-weighted centroid where several regions land
            on one pad; unmapped regions are dropped).
        object_mesh: object mesh in its own frame (Eq. 18 is only computed when an object
            is given); the tracked ground-truth mesh of GRAB / motion capture (Tab. 1, 8).
        object_poses: ``[T, 4, 4]`` (or ``[4, 4]``) world poses of the object; identity if
            None.
        object_field: alternative to ``object_mesh``: any object field with
            ``penetration(points_world[..., 3] tensor, t) -> depth[...]`` (m, >= 0), e.g.
            the App. D pseudo-object ``extreme_motion_retargeting.tasks.dexterous.pseudo_object.PseudoObject.from_anchors(
            human_hand, anchors)`` (convex hull of the clip's non-palm anchors accumulated in
            the per-frame *human* wrist frame, exact depth inside the hull). ASSUMPTION: the
            Pen. column of Tab. 6-7 on the 20-clip video bed, which has no object ground
            truth (App. G), is scored against this pseudo-object. The same hull can also
            be passed as a mesh: ``object_mesh=po.hull_mesh()`` with ``object_poses`` the
            wrist frames ``[R_t, o_t; 0, 1]``.
        delta_c: contact tolerance of Eq. 15 (m). cone_deg: cone half-angle of Eq. 16.
        eq15: reading of Eq. 15 that feeds ``established`` (and thereby CR, RR and IC);
            both readings are always stored as record columns. ``"grouped"`` (default):
            ``(inside OR within) AND palmar``; ``"sentence"``: ``inside OR (within AND
            palmar)``. See the ASSUMPTION at the Eq. 15 line.
        name: optional clip name stored in the result.
        penetration_solid: optional :class:`extreme_motion_retargeting.geometry.cavity.FilledSolid` of
            ``object_mesh`` (same object frame and ``object_poses``) with its open cavity
            filled. Eq. 18 is then the per-frame maximum of the exact depth below the mesh
            and the depth below the filled solid (``meta['penetration_source']`` becomes
            ``'mesh+cavity_fill'``). Requires ``object_mesh``.
        object_bodies: alternative to ``object_mesh`` for an object made of rigid bodies (an
            articulated object; :class:`extreme_motion_retargeting.datasets.bodies.RigidBody`): Eq. 18
            is the depth in their union, the per-frame maximum over the bodies.
        penetration_solids: with ``object_bodies``: one filled solid (or None) per body, as
            ``penetration_solid``.
    """
    if object_bodies is not None and (object_mesh is not None or object_field is not None):
        raise ValueError("pass object_bodies alone, without object_mesh or object_field")
    if eq15 not in ("sentence", "grouped"):
        raise ValueError(f"eq15 must be 'sentence' or 'grouped', got {eq15!r}")
    if object_mesh is not None and object_field is not None:
        raise ValueError("pass at most one of object_mesh and object_field")
    if penetration_solid is not None and object_mesh is None:
        raise ValueError("penetration_solid needs object_mesh")
    data = _eval_data(robot)
    q_t = torch.as_tensor(q, dtype=robot.dtype, device=robot.device)
    if q_t.ndim != 2 or q_t.shape[1] != robot.dof:
        raise ValueError(f"q must be [T, {robot.dof}], got {tuple(q_t.shape)}")
    T = q_t.shape[0]
    if np.asarray(anchors.active).shape[0] != T:
        raise ValueError(f"anchors have {np.asarray(anchors.active).shape[0]} frames, q has {T}")
    with torch.no_grad():
        poses_t = robot.link_poses(q_t)
    poses = poses_t.detach().cpu().double().numpy()  # [T, L, 4, 4]

    names = list(anchors.region_names)
    region_active = np.asarray(anchors.active, dtype=bool)
    c_pad, d_pad, f_pad, a_pad = robot.merge_region_anchors(
        names, np.asarray(anchors.c), np.asarray(anchors.d), np.asarray(anchors.F), region_active
    )
    tt, ff = np.nonzero(a_pad)
    n = len(tt)
    cw, dw = c_pad[tt, ff].astype(np.float64), d_pad[tt, ff].astype(np.float64)
    col = {r: i for i, r in enumerate(names)}

    gap = np.zeros(n)
    inside = np.zeros(n, dtype=bool)
    s_star = np.zeros(n, dtype=np.int64)
    s_dist = np.zeros(n)
    s_pal = np.zeros(n, dtype=bool)
    cosn = np.zeros(n)
    for f in np.unique(ff):
        sel = np.flatnonzero(ff == f)
        T_link = poses[tt[sel], data.pad_link_index[f]]
        p_loc = _transform_inverse_apply(T_link, cw[sel])
        d_loc = _rotate_inverse(T_link, dw[sel])
        geom = data.links[f]
        # Eq. 17. ASSUMPTION: the gap is the unsigned distance to dM_f also when c_f lies
        # inside M_f (App. G: "distance ... to the assigned link's surface"); the records
        # keep `inside`, and `gap_signed_mm` gives the signed reading.
        gap[sel] = geom.query.distance(p_loc)
        inside[sel] = geom.inside(p_loc)  # 1[c_f in M_f] of Eq. 15
        # s*_f: nearest of all valid pad samples S_f of the assigned pad (App. G), in the
        # link frame (same samples as the solver's Eq. 2).
        tree = data.pad_trees[f]
        if tree is None:
            raise ValueError(f"pad {robot.pad_links[f]!r} has no samples")
        dist, row = tree.query(p_loc)
        idx = data.pad_tree_index[f][row]
        s_star[sel], s_dist[sel] = idx, dist
        s_pal[sel] = data.pad_palmar[f, idx]  # 1[s*_f in S^pal] of Eq. 15
        cosn[sel] = np.einsum("ij,ij->i", data.pad_normals[f, idx], d_loc)  # Eq. 16 (signed)

    # Correct region: the palmar pad sample nearest the anchor over the whole hand.
    # ASSUMPTION: "the palmar pad nearest the anchor" = the pad owning the nearest sample of
    # the union of S^pal over all semantic pads (links without a pad, e.g. the SHARPA MCP
    # housings, cannot be "the palmar pad"); a pad belongs to the finger whose segment
    # chain contains it, palm-type pads to PALM_LABEL.
    n_pad = len(robot.pad_links)
    pal_dist = np.full((n, n_pad), np.inf)
    for g in range(n_pad):
        tree = data.palmar_trees[g]
        if tree is None or n == 0:
            continue
        p_g = _transform_inverse_apply(poses[tt, data.pad_link_index[g]], cw)
        pal_dist[:, g] = tree.query(p_g)[0]
    near_pad = pal_dist.argmin(axis=1) if n else np.zeros(0, dtype=np.int64)
    near_dist = pal_dist[np.arange(n), near_pad] if n else np.zeros(0)

    within = gap <= delta_c
    # Eq. 15. ASSUMPTION: the grouping of "1[c in M] v 1[dist <= delta_c] . 1[s* in S^pal]"
    # is ambiguous. The App. G sentence can be read as attaching the palmar condition to the
    # near-surface case only ("lies inside the assigned link, or lies within delta_c of its
    # surface and is reached with the palmar face"), but the typeset formula puts the
    # palmar factor on its own line after the disjunction and Sec. 4.1 states the palmar
    # condition for every established contact ("within 2 mm of the assigned link surface
    # and the nearest pad sample is on the palmar face"). Default: the grouped reading
    # (inside OR within) AND palmar. The other reading would make the palmar check void
    # for any anchor touching or barely inside the dorsal face (on-surface points pass the
    # inside test), so a dorsal press would count as contact. Its cost: an anchor deep
    # inside a thin link whose nearest pad sample flips to the dorsal side (> ~3 mm deep on
    # SHARPA MP/PP/DP) is not established. Both readings are stored as columns
    # (established_grouped / established_sentence) and `eq15` selects the one used.
    established_sentence = inside | (within & s_pal)
    established_grouped = (inside | within) & s_pal
    established = established_sentence if eq15 == "sentence" else established_grouped
    finger = [data.pad_finger[f] for f in ff]
    correct_region = established & np.asarray(
        [data.pad_finger[g] == fi for g, fi in zip(near_pad, finger, strict=True)], dtype=bool
    )
    correct_pad = established & (near_pad == ff)
    in_cone = established & (cosn >= math.cos(math.radians(cone_deg)))  # Eq. 16

    regions = [
        tuple(r for r in robot.pad_regions[f] if r in col and region_active[t, col[r]])
        for t, f in zip(tt, ff, strict=True)
    ]
    records = AnchorFrameRecords(
        frame=tt.astype(np.int64),
        pad=ff.astype(np.int64),
        pad_link=[robot.pad_links[f] for f in ff],
        regions=regions,
        finger=finger,
        force=f_pad[tt, ff].astype(np.float64),
        inside=inside,
        gap_mm=gap * 1e3,
        within_delta=within,
        nearest_sample=s_star,
        nearest_sample_dist_mm=s_dist * 1e3,
        nearest_sample_palmar=s_pal,
        established=established,
        established_sentence=established_sentence,
        established_grouped=established_grouped,
        cos_normal=cosn,
        in_cone=in_cone,
        nearest_palmar_pad=near_pad.astype(np.int64),
        nearest_palmar_dist_mm=near_dist * 1e3,
        correct_region=correct_region,
        correct_pad=correct_pad,
    )

    penetration = None
    pen_source = None
    pen_shell = pen_cavity = None
    if object_mesh is not None or object_field is not None or object_bodies is not None:
        # Eq. 18 over the whole-hand surface samples (every link, RobotHand.hand_surface_local).
        with torch.no_grad():
            surface_t = robot.hand_surface_world(poses_t).detach().cpu().double()
        if object_bodies is not None:
            penetration, pen_shell, pen_cavity = bodies_penetration_per_frame(
                surface_t.numpy(), object_bodies, penetration_solids)
            penetration, pen_shell = penetration * 1e3, pen_shell * 1e3
            pen_cavity = None if pen_cavity is None else pen_cavity * 1e3
            pen_source = "mesh" if pen_cavity is None else "mesh+cavity_fill"
        elif object_mesh is not None:
            penetration = penetration_per_frame(surface_t.numpy(), object_mesh, object_poses) * 1e3
            pen_source = "mesh"
            pen_shell = penetration
            if penetration_solid is not None:
                from extreme_motion_retargeting.geometry.cavity import penetration_solid_per_frame

                filled = penetration_solid_per_frame(surface_t.numpy(), penetration_solid, object_poses) * 1e3
                pen_cavity = filled
                penetration = np.maximum(penetration, filled)
                pen_source = f"mesh+{getattr(penetration_solid, 'kind', 'solid')}"
        else:
            penetration = penetration_from_field(surface_t, object_field) * 1e3
            pen_source = str(getattr(object_field, "kind", "field"))
    return ClipMetrics(
        records=records,
        num_frames=T,
        frame_has_anchor=a_pad.any(axis=1),
        penetration_mm=penetration,
        delta_c=delta_c,
        cone_deg=cone_deg,
        name=name,
        meta={"eq15": eq15, "penetration_source": pen_source},
        penetration_shell_mm=pen_shell,
        penetration_cavity_mm=pen_cavity,
    )


def bodies_penetration_per_frame(
    surface_world: np.ndarray, bodies: Any, solids: Any = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Eq. 18 against an object made of rigid bodies: the depth in their union, i.e. the
    per-frame maximum over the bodies (m). Returns ``(depth, shell, cavity)``: ``shell`` against
    the body meshes, ``cavity`` against the filled solids (``solids``: one per body or None;
    ``cavity`` is None without any), ``depth`` the maximum of the two."""
    solids = [None] * len(bodies) if solids is None else list(solids)
    if len(solids) != len(bodies):
        raise ValueError(f"{len(solids)} solids for {len(bodies)} bodies")
    shell = np.max([penetration_per_frame(surface_world, b.mesh, b.poses) for b in bodies], axis=0)
    cav = [s for s in solids if s is not None]
    if not cav:
        return shell, shell, None
    from extreme_motion_retargeting.geometry.cavity import penetration_solid_per_frame

    cavity = np.max([penetration_solid_per_frame(surface_world, s, b.poses)
                     for b, s in zip(bodies, solids, strict=True) if s is not None], axis=0)
    return np.maximum(shell, cavity), shell, cavity


def penetration_per_frame(
    surface_world: np.ndarray, object_mesh: trimesh.Trimesh, object_poses: np.ndarray | None = None
) -> np.ndarray:
    """Eq. 18: ``Pen_t = max_s delta_s`` per frame, in meters, ``[T]``.

    ``surface_world[T, Ns, 3]`` are hand-surface samples, ``object_mesh`` is in the object
    frame and ``object_poses[T, 4, 4]`` (or ``[4, 4]``, or None for identity) places it in
    the world. ``delta_s`` is the depth of sample ``s`` inside the object (exact distance
    to the object surface, positive inside). ASSUMPTION: a frame without any sample inside
    the object scores 0 (the max of Eq. 18 is clipped at zero, so clearance never counts as
    negative penetration). The inside test is :func:`_inside_mesh` (ray test per shell for
    watertight meshes, generalized winding number for open ones). A watertight mesh with
    several overlapping shells is replaced by its solid union first
    (:func:`extreme_motion_retargeting.geometry.mesh.solid_union`), so the depth is measured to the object's
    surface and not to a face buried inside another shell.
    """
    surface_world = np.asarray(surface_world, dtype=np.float64)
    T, ns = surface_world.shape[:2]
    if object_poses is None:
        poses = np.broadcast_to(np.eye(4), (T, 4, 4))
    else:
        poses = np.asarray(object_poses, dtype=np.float64)
        poses = np.broadcast_to(poses, (T, 4, 4)) if poses.ndim == 2 else poses
    if poses.shape != (T, 4, 4):
        raise ValueError(f"object_poses must be [T={T}, 4, 4], got {poses.shape}")
    R, t = poses[:, :3, :3], poses[:, :3, 3]
    # R^T (x - t) per frame, summed over j in einsum's order (same values, about 1.5x faster)
    x = surface_world - t[:, None]
    local = (x[..., 0, None] * R[:, None, 0] + x[..., 1, None] * R[:, None, 1]
             + x[..., 2, None] * R[:, None, 2]).reshape(-1, 3)
    # Depth below the solid's surface, not below faces buried inside an overlapping shell.
    object_mesh = solid_union(object_mesh)
    lo, hi = object_mesh.bounds
    cand = np.flatnonzero(np.all((local >= lo) & (local <= hi), axis=1))
    pen = np.zeros(T)
    if not len(cand):
        return pen
    if certified_enabled():
        return _penetration_lazy(local, cand, object_mesh, T, ns)
    hit = cand[_inside_mesh(local[cand], object_mesh, _watertight_bodies(object_mesh))]
    if not len(hit):
        return pen
    query = _MeshQuery(np.asarray(object_mesh.vertices), np.asarray(object_mesh.faces))
    upper = query.upper_bound(local[hit])
    frame = hit // ns
    # Only the per-frame maximum is needed: visit the inside samples of each frame by
    # decreasing upper bound and stop once no remaining sample can beat the exact best.
    order = np.lexsort((-upper, frame))
    starts = np.searchsorted(frame[order], np.arange(T + 1))
    for t in range(T):
        idx = order[starts[t] : starts[t + 1]]
        best = 0.0
        for k in range(0, len(idx), _PEN_BATCH):
            if upper[idx[k]] <= best:
                break
            sel = idx[k : k + _PEN_BATCH]
            best = max(best, float(query.distance(local[hit[sel]], upper[sel]).max()))
        pen[t] = best
    return pen


def _penetration_lazy(local: np.ndarray, cand: np.ndarray, object_mesh: trimesh.Trimesh, T: int, ns: int) -> np.ndarray:
    """:func:`penetration_per_frame` with the inside test run only where it can matter.

    The exact version tests every candidate sample for inside, then takes per frame the
    maximum exact depth of the inside ones, visiting them by decreasing distance upper bound
    and stopping once the bound cannot beat the best depth. The depth returned for a point is
    capped by its upper bound (:meth:`_MeshQuery.distance`), so a point whose bound does not
    exceed the frame's best cannot change the maximum, whether inside or not: here every
    candidate gets the upper bound, and the inside test (the same per-point answer the
    exact version's single batch gives, :func:`extreme_motion_retargeting.geometry.mesh.winding_inside_path` with that
    batch's branch for open meshes) runs only on the samples that are still visited. The result
    is the exact version's, bit for bit.
    """
    pen = np.zeros(T)
    bodies = _watertight_bodies(object_mesh)
    watertight = bool(object_mesh.is_watertight)
    path = None if watertight else _winding_path(len(cand), len(object_mesh.faces))
    side = np.full(len(cand), -1, dtype=np.int8)
    if path == "regions":
        # Region-grid answers are per point and cheap: take them for every candidate up front.
        from extreme_motion_retargeting.geometry.mesh import _winding_regions

        side = _winding_regions(object_mesh, np.asarray(object_mesh.vertices, dtype=np.float64),
                                np.asarray(object_mesh.faces, dtype=np.int64)).classify(local[cand])
    query = _MeshQuery(np.asarray(object_mesh.vertices), np.asarray(object_mesh.faces))
    # Visiting order and pruning use a cached per-object grid of distance upper bounds (cell
    # bound = distance from the cell centre to its nearest-centroid triangle + half diagonal):
    # the returned depth of a point never exceeds its exact distance (+ rounding), so pruning on
    # any upper bound is exact. The depth itself gets the exact version's k_upper bound, so the
    # returned values are the same.
    from extreme_motion_retargeting.geometry.certified import upper_grid

    upper = upper_grid(object_mesh, lambda c: query.upper_bound(c, k=1), "mesh_query_k1")(local[cand])
    frame = cand // ns
    order = np.lexsort((-upper, frame))
    starts = np.searchsorted(frame[order], np.arange(T + 1))
    # The frames advance together, one batch of _PEN_BATCH samples per frame and round, so the
    # inside tests and depths of a round run as one call over all frames. Each frame visits the
    # same batches, skips the same samples and stops at the same point as it would alone, and
    # every per-point answer is independent of the batch it is in, so the result is unchanged.
    pos = starts[:-1].copy()
    end = starts[1:]
    while True:
        live = np.flatnonzero(pos < end)
        if len(live):
            live = live[upper[order[pos[live]]] > pen[live]]
        if not len(live):
            break
        lens = np.minimum(end[live] - pos[live], _PEN_BATCH)
        rows = np.repeat(live, lens)
        sel = order[np.repeat(pos[live], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))]
        pos[live] += _PEN_BATCH
        keep = upper[sel] > pen[rows]
        sel, rows = sel[keep], rows[keep]
        ins = side[sel] == 1
        todo = np.flatnonzero(side[sel] < 0)
        if len(todo):
            pts = local[cand[sel[todo]]]
            if watertight:
                ins[todo] = _inside_mesh(pts, object_mesh, bodies)
            else:
                ins[todo] = winding_inside_path(pts, object_mesh, "brute" if path == "regions" else path)
        sel, rows = sel[ins], rows[ins]
        if len(sel):
            pts = local[cand[sel]]
            np.maximum.at(pen, rows, query.distance(pts, query.upper_bound(pts)))
    return pen


def penetration_from_field(surface_world: np.ndarray | torch.Tensor, field: Any) -> np.ndarray:
    """Eq. 18 against an object field: ``Pen_t = max_s depth_s`` per frame, in meters, ``[T]``.

    ``surface_world[T, Ns, 3]`` are hand-surface samples and ``field`` exposes
    ``penetration(points_world, t) -> depth`` (m, >= 0; e.g. the App. D pseudo-object
    ``extreme_motion_retargeting.tasks.dexterous.pseudo_object.PseudoObject``, whose inside depth is exact). A field
    with fewer frames than ``T`` (a static object) reuses its last frame.
    """
    pts = torch.as_tensor(surface_world, dtype=torch.float64)
    T = pts.shape[0]
    n_field = getattr(field, "num_frames", None)
    pen = np.zeros(T)
    with torch.no_grad():
        for t in range(T):
            tf = t if n_field is None else min(t, int(n_field) - 1)
            depth = field.penetration(pts[t], tf)
            if depth.numel():
                pen[t] = max(0.0, float(depth.max()))
    return pen


# ----------------------------------------------------------------------------------------
# Pooling and reporting
# ----------------------------------------------------------------------------------------


def aggregate(clips: Sequence[ClipMetrics]) -> dict[str, Any]:
    """Pool clip metrics; rates are fractions in [0, 1], distances in mm.

    Keys, by protocol:

    * Tab. 1 / Tab. 8 rates (pooled over anchor-frames): ``contact_rate``,
      ``correct_region_rate``, ``correct_pad_rate`` (extra), ``in_cone_rate``.
    * Tab. 1 / Tab. 8 millimeter rows: ``gap_mm_tab1`` = ``gap_mm_clip_median_median``
      and ``pen_mm_tab1`` = ``pen_mm_clip_median_median`` (median over clips of the
      per-clip median; Tab. 8 caption, and the Tab. 1 single-bed values equal Tab. 8's).
      On a combined bed (:func:`combine_beds`) the ``*_tab1`` keys are the anchor-frame
      weighted mean of the beds' values instead (Tab. 1 caption).
    * Extra: ``gap_mm_pooled_median`` (median over all anchor-frames),
      ``pen_mm_pooled_median`` (median of Eq. 18 over all anchor-carrying frames of the
      clips that have an object) and ``pen_mm_pooled_median_all_frames``.
    * ASSUMPTION: App. G does not say which frames enter a clip's penetration median;
      anchor-carrying frames are the default (``pen_mm_median`` of
      :meth:`ClipMetrics.summary`) since the metric is about contact frames.
    * App. E / Tab. 6-7: ``region_given_contact`` = RR / CR, ``in_cone_given_contact`` =
      IC / CR (ASSUMPTION: Tab. 6-7's in-cone column exceeds their contact column, so it
      must be conditional on contact), ``pad_given_contact``; ``gap_mm_clip_median_mean``
      (per-clip median, averaged over clips) and ``pen_mm_clip_max_mean`` (per-clip
      maximum, averaged over clips with an object).
    * Counts: ``n_clips``, ``n_anchor_frames``, ``n_established``, ``n_correct_region``,
      ``n_correct_pad``, ``n_in_cone``, ``n_pen_clips``, ``n_pen_frames``; ``per_clip``
      holds every clip's :meth:`ClipMetrics.summary`.

    Clips without anchor-frames contribute nothing to the pooled rates and NaN to the
    per-clip gap statistics, which are skipped (nanmean / nanmedian).
    """
    clips = list(clips)
    per_clip = [c.summary() for c in clips]
    n = sum(s["n_anchor_frames"] for s in per_clip)
    n_est = sum(s["n_established"] for s in per_clip)
    n_rr = sum(s["n_correct_region"] for s in per_clip)
    n_rp = sum(s["n_correct_pad"] for s in per_clip)
    n_ic = sum(s["n_in_cone"] for s in per_clip)
    gaps = np.concatenate([c.records.gap_mm for c in clips]) if clips else np.zeros(0)
    pen_clips = [c for c in clips if c.penetration_mm is not None]
    pen_active = (
        np.concatenate([c.penetration_mm[c.frame_has_anchor] for c in pen_clips]) if pen_clips else np.zeros(0)
    )
    pen_all = np.concatenate([c.penetration_mm for c in pen_clips]) if pen_clips else np.zeros(0)
    has_pen = len(pen_clips) > 0
    return {
        "n_clips": len(clips),
        "n_anchor_frames": n,
        "n_established": n_est,
        "n_correct_region": n_rr,
        "n_correct_pad": n_rp,
        "n_in_cone": n_ic,
        "n_pen_clips": len(pen_clips),
        "n_pen_frames": int(pen_active.size),
        # Tab. 1 / Tab. 8 rates: pooled over anchor-frames.
        "contact_rate": _ratio(n_est, n),
        "correct_region_rate": _ratio(n_rr, n),
        "correct_pad_rate": _ratio(n_rp, n),
        "in_cone_rate": _ratio(n_ic, n),
        # Extra: medians pooled over all anchor-frames / frames.
        "gap_mm_pooled_median": _median(gaps),
        "pen_mm_pooled_median": _median(pen_active) if has_pen else None,
        "pen_mm_pooled_median_all_frames": _median(pen_all) if has_pen else None,
        # App. E / Tab. 6-7 and the per-clip statistics of Tab. 1 / Tab. 8.
        "region_given_contact": _ratio(n_rr, n_est),
        "pad_given_contact": _ratio(n_rp, n_est),
        "in_cone_given_contact": _ratio(n_ic, n_est),
        **_per_clip_stats(per_clip),
        "per_clip": per_clip,
    }


def _nanstat(fn: Any, x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(fn(x)) if np.isfinite(x).any() else math.nan


def _per_clip_stats(per_clip: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Statistics over clips of the per-clip summaries (App. E, Tab. 8 and Tab. 1 mm rows)."""
    clip_gap = np.asarray([s["gap_mm_median"] for s in per_clip], dtype=np.float64)
    pen = [s for s in per_clip if s["pen_mm_max"] is not None]
    clip_pen_max = np.asarray([s["pen_mm_max"] for s in pen], dtype=np.float64)
    clip_pen_med = np.asarray([s["pen_mm_median"] for s in pen], dtype=np.float64)
    has_pen = len(pen) > 0
    gap_med_med = _nanstat(np.nanmedian, clip_gap)
    pen_med_med = _nanstat(np.nanmedian, clip_pen_med) if has_pen else None

    def med_of(key: str) -> float | None:
        vals = [s.get(key) for s in per_clip if s.get(key) is not None]
        return _nanstat(np.nanmedian, np.asarray(vals, dtype=np.float64)) if vals else None

    return {
        "gap_mm_clip_median_mean": _nanstat(np.nanmean, clip_gap),
        "pen_mm_clip_max_mean": _nanstat(np.nanmean, clip_pen_max) if has_pen else None,
        "gap_mm_clip_median_median": gap_med_med,
        "pen_mm_clip_median_median": pen_med_med,
        "gap_mm_tab1": gap_med_med,
        "pen_mm_tab1": pen_med_med,
        # Extra: the Tab. 1 statistic on the shell / cavity-filled readings alone (clips that
        # have the reading; the cavity one only covers open-cavity objects).
        "pen_mm_tab1_shell": med_of("pen_mm_median_shell"),
        "pen_mm_tab1_cavity": med_of("pen_mm_median_cavity"),
    }


def combine_beds(beds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Combine :func:`aggregate` outputs of several beds the way Tab. 1 does.

    * Rates are re-pooled from the counts.
    * ``gap_mm_tab1``: the anchor-frame weighted mean of the beds' ``gap_mm_tab1`` (Tab. 1
      caption: "combines the two beds' medians weighted by anchor-frames"; it reproduces
      the glove + motion capture row from the Tab. 8 per-bed values, e.g. CARD
      (1.54 * 5464 + 1.36 * 40254) / 45718 = 1.38). ASSUMPTION: ``pen_mm_tab1`` is
      combined the same way, weighted by the beds' penetration frames.
    * The per-clip statistics (``gap_mm_clip_median_mean``, ``gap_mm_clip_median_median``,
      ``pen_mm_clip_max_mean``, ``pen_mm_clip_median_median``) are recomputed exactly
      from the merged ``per_clip`` summaries.
    * The medians pooled over anchor-frames cannot be recovered from bed summaries; they
      are None.
    """
    n = sum(b["n_anchor_frames"] for b in beds)
    out: dict[str, Any] = {k: sum(b[k] for b in beds) for k in _COUNT_KEYS}
    per_clip = [s for b in beds for s in b.get("per_clip", [])]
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
    )
    out.update(_per_clip_stats(per_clip))
    out.update(
        gap_mm_tab1=_weighted_mean(beds, "gap_mm_tab1", "n_anchor_frames"),
        pen_mm_tab1=_weighted_mean(beds, "pen_mm_tab1", "n_pen_frames"),
        per_clip=per_clip,
    )
    return out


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


def _weighted_mean(beds: Sequence[Mapping[str, Any]], key: str, weight: str) -> float | None:
    pairs = [(b[key], b[weight]) for b in beds if b.get(key) is not None and b[weight] > 0 and np.isfinite(b[key])]
    if not pairs:
        return None
    v, w = np.asarray(pairs, dtype=np.float64).T
    return float((v * w).sum() / w.sum())


# (label, key, kind) rows of each reporting protocol; kind "rate" prints percent.
TABLE_ROWS: dict[str, list[tuple[str, str, str]]] = {
    # Tab. 1: pooled rates; mm rows = median over clips of the per-clip median (as Tab. 8),
    # anchor-frame weighted over beds on a combined bed.
    "tab1": [
        ("Contact rate (%) ↑", "contact_rate", "rate"),
        ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"),
        ("Gap (mm) ↓", "gap_mm_tab1", "mm"),
        ("Penetration (mm) ↓", "pen_mm_tab1", "mm"),
    ],
    # Tab. 6-7 (App. E protocol).
    "ablation": [
        ("Contact (%) ↑", "contact_rate", "rate"),
        ("Region \\| contact (%) ↑", "region_given_contact", "rate"),
        ("In-cone \\| contact (%) ↑", "in_cone_given_contact", "rate"),
        ("Gap (mm) ↓", "gap_mm_clip_median_mean", "mm"),
        ("Pen. (mm) ↓", "pen_mm_clip_max_mean", "mm"),
    ],
    # Tab. 8: pooled rates, median over clips of per-clip medians.
    "by_source": [
        ("Contact rate (%) ↑", "contact_rate", "rate"),
        ("Correct region (%) ↑", "correct_region_rate", "rate"),
        ("In-cone (%) ↑", "in_cone_rate", "rate"),
        ("Gap (mm) ↓", "gap_mm_clip_median_median", "mm"),
        ("Penetration (mm) ↓", "pen_mm_clip_median_median", "mm"),
    ],
}


def _fmt(value: Any, kind: str, digits_rate: int, digits_mm: int) -> str:
    if value is None or not np.isfinite(value):
        return "–"
    return f"{100.0 * value:.{digits_rate}f}" if kind == "rate" else f"{value:.{digits_mm}f}"


def format_table(
    results: Mapping[str, Mapping[str, Any]],
    *,
    protocol: str = "tab1",
    methods_as_columns: bool | None = None,
    extra_rows: Sequence[tuple[str, str, str]] = (),
    digits_rate: int = 1,
    digits_mm: int = 2,
) -> str:
    """Markdown table of :func:`aggregate` results, ``results[method] -> aggregate``.

    ``protocol`` is ``"tab1"`` (Tab. 1 rows: Contact rate, Correct region, In-cone, Gap,
    Penetration), ``"ablation"`` (Tab. 6-7 columns) or ``"by_source"`` (Tab. 8).
    ``methods_as_columns`` defaults to True for Tab. 1 / Tab. 8 and False for the ablation
    layout (variants as rows). Missing values (e.g. penetration without an object) print
    as "–"; a key absent from a result (rather than None) also prints "–" but raises a
    warning. ``extra_rows`` appends ``(label, key, "rate" | "mm")`` rows, e.g.
    ``("Correct pad (%)", "correct_pad_rate", "rate")``.
    """
    if protocol not in TABLE_ROWS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {sorted(TABLE_ROWS)}")
    rows = list(TABLE_ROWS[protocol]) + list(extra_rows)
    if methods_as_columns is None:
        methods_as_columns = protocol != "ablation"
    methods = list(results)
    missing = sorted({(m, key) for m in methods for _, key, _ in rows if key not in results[m]})
    if missing:
        warnings.warn(f"format_table: keys missing from results (printed as '–'): {missing}", stacklevel=2)
    cell = {
        (m, key): _fmt(results[m].get(key), kind, digits_rate, digits_mm) for m in methods for _, key, kind in rows
    }
    if methods_as_columns:
        lines = ["| Metric | " + " | ".join(methods) + " |", "|---|" + "---:|" * len(methods)]
        lines += [f"| {label} | " + " | ".join(cell[(m, key)] for m in methods) + " |" for label, key, _ in rows]
    else:
        lines = ["| Variant | " + " | ".join(label for label, _, _ in rows) + " |", "|---|" + "---:|" * len(rows)]
        lines += [f"| {m} | " + " | ".join(cell[(m, key)] for _, key, _ in rows) + " |" for m in methods]
    return "\n".join(lines)


__all__ = [
    "CONE_DEG",
    "DELTA_C",
    "PALM_LABEL",
    "pad_finger_labels",
    "TABLE_ROWS",
    "AnchorFrameRecords",
    "ClipMetrics",
    "aggregate",
    "combine_beds",
    "evaluate_trajectory",
    "format_table",
    "link_visual_watertight",
    "penetration_from_field",
    "bodies_penetration_per_frame",
    "penetration_per_frame",
]
