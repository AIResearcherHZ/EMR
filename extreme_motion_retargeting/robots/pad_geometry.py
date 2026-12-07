"""Derivation of the robot pad geometry from the URDF and its collision meshes.

Everything here is computed once at the rest pose (``theta = 0``), in float64 numpy, and
cached under ``extreme_motion_retargeting.paths.CACHE_DIR`` keyed by a content hash of the URDF, the meshes, the
resolved config (including every :class:`~extreme_motion_retargeting.robots.config.GeometryParams` value) and the
source of the derivation code (see :func:`cache_key`). Outputs, all in link frames (see
:class:`HandGeometry`):

* pad samples per semantic link ``f`` (the surface ``S_f`` of Eq. 2) with outward normals,
  the tactile-component mask and the palmar-face mask (``S^pal_f`` of App. G);
* palmar direction, long axis ``e_l`` (Eq. 10) and palmar centerline (``psi_f`` of Eq. 2);
* fingertip pad apex ``a_i`` and belly axis ``b_i`` (Eqs. 9, 10);
* the abduction sign of each finger (Eq. 6, "positive toward the thumb");
* finger capsules and the palm hull for the collision terms (Eq. 12, App. D);
* whole-hand surface samples for object penetration (Eq. 12, Eq. 18);
* rest palm keypoints for ``W^R`` (Eq. 7).

The paper gives none of the derivation rules; each one is marked ``ASSUMPTION:`` where it
is implemented. The palmar directions are therefore derived (and cached), not typed into
the robot config (``RobotHand.palmar_dir_local`` holds them).
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import trimesh

import extreme_motion_retargeting.geometry.mesh as mesh_module
import extreme_motion_retargeting.robots.urdf_fk as urdf_fk_module
from extreme_motion_retargeting.geometry.mesh import sample_surface_spacing, voxel_downsample_indices, winding_number_torch
from extreme_motion_retargeting.robots.config import FINGERS, PALM_KEYPOINTS, GeometryParams, RobotConfig
from extreme_motion_retargeting.robots.urdf_fk import KinematicTree

# Source files whose code determines the derived geometry; their bytes enter the cache key,
# so any change to the derivation invalidates old caches without a manual version bump.
_DERIVATION_SOURCES = (Path(__file__), Path(mesh_module.__file__), Path(urdf_fk_module.__file__))

# ASSUMPTION: a sample of one pad component is "buried" (dropped) if the point offset by
# 0.3 mm along its outward normal lies inside another component of the same rigid pad
# (e.g. the DP shell under the elastomer, or the elastomer's inner face on the DP).
_BURIED_OFFSET = 3e-4


@dataclass
class HandGeometry:
    """Derived rest-pose geometry, all coordinates in the frame of the owning link.

    ``F`` semantic pad links, ``S`` padded samples per pad, ``C`` capsules, five fingers in
    ``extreme_motion_retargeting.robots.config.FINGERS`` order.
    """

    pad_links: list[str]  # [F]
    pad_points: np.ndarray  # [F, S, 3]
    pad_normals: np.ndarray  # [F, S, 3] unit outward
    pad_valid: np.ndarray  # [F, S] bool
    pad_tactile: np.ndarray  # [F, S] bool (sample on an extra pad component, e.g. elastomer)
    pad_palmar: np.ndarray  # [F, S] bool (palmar face, App. G)
    palmar_dir: np.ndarray  # [F, 3] unit
    long_axis: np.ndarray  # [F, 3] unit (e_l of Eq. 10)
    centerline: np.ndarray  # [F, K, 3] palmar centerline nodes at u = k / (K - 1) (Eq. 2)
    apex: np.ndarray  # [5, 3] in the distal link frame
    belly: np.ndarray  # [5, 3] unit
    abduction_sign: np.ndarray  # [5] +-1 (0 for the thumb, where Eq. 6 does not apply)
    capsule_links: list[str]  # [C]
    capsule_finger: np.ndarray  # [C] int, index into FINGERS
    capsule_segment: list[str]  # [C]
    capsule_p0: np.ndarray  # [C, 3]
    capsule_p1: np.ndarray  # [C, 3]
    capsule_radius: np.ndarray  # [C]
    palm_hull_points: np.ndarray  # [H, 3] palm-link collision vertices (palm frame)
    surface_links: list[str]  # [G] links owning surface samples
    surface_points: np.ndarray  # [Ns, 3]
    surface_normals: np.ndarray  # [Ns, 3]
    surface_link: np.ndarray  # [Ns] int, index into surface_links, sorted ascending
    palm_keypoints: np.ndarray  # [4, 3] rest pose, base frame (PALM_KEYPOINTS order)
    palm_normal: np.ndarray  # [3] palm link frame

    def save(self, path: Path) -> None:
        arrays = {}
        for f in fields(self):
            value = getattr(self, f.name)
            arrays[f.name] = np.asarray(value, dtype=str) if isinstance(value, list) else value
        path.parent.mkdir(parents=True, exist_ok=True)
        # A unique temporary file in the target directory, then an atomic rename: several
        # processes building the same cache concurrently never see a partial file.
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, **arrays)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> "HandGeometry":
        with np.load(path, allow_pickle=False) as data:
            kwargs = {}
            for f in fields(cls):
                value = data[f.name]
                kwargs[f.name] = [str(v) for v in value] if value.dtype.kind == "U" else value
        return cls(**kwargs)


def cache_key(config: RobotConfig, tree: KinematicTree) -> str:
    """Content hash of everything the derived geometry depends on.

    Covers the derivation source code, the fully resolved config (``dataclasses.asdict``,
    so code defaults of :class:`GeometryParams` and programmatic ``dataclasses.replace``
    edits both count), the URDF and every mesh file it references.
    """
    h = hashlib.sha256()
    for src in _DERIVATION_SOURCES:
        h.update(src.read_bytes())
    h.update(json.dumps(dataclasses.asdict(config), sort_keys=True).encode())
    h.update(config.urdf_path.read_bytes())
    for link in tree.link_names:
        for spec in (*tree.collision[link], *tree.visual[link]):
            if spec.mesh_path is not None:
                h.update(spec.mesh_path.read_bytes())
    return h.hexdigest()[:16]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _orthogonalize(v: np.ndarray, axis: np.ndarray) -> np.ndarray:
    return _unit(v - np.dot(v, axis) * axis)


class _Deriver:
    """Holds the rest-pose kinematics and mesh cache shared by the derivation steps."""

    def __init__(self, config: RobotConfig, tree: KinematicTree) -> None:
        self.cfg = config
        self.params = config.geometry
        self.tree = tree
        zeros = torch.zeros(1, tree.num_joints, dtype=torch.float64)
        self.rest = tree(zeros)[0].numpy()
        rng = np.random.default_rng(self.params.seed)
        theta = rng.uniform(tree.lower.numpy(), tree.upper.numpy())[None]
        self.probe = tree(torch.as_tensor(theta, dtype=torch.float64))[0].numpy()
        self.joints = {j.name: j for j in tree.joints}
        self._meshes: dict[str, trimesh.Trimesh] = {}

    # -- kinematics ---------------------------------------------------------------------
    def pose(self, link: str) -> np.ndarray:
        return self.rest[self.tree.link_index[link]]

    def origin(self, link: str) -> np.ndarray:
        return self.pose(link)[:3, 3]

    def to_local(self, link: str, v: np.ndarray, point: bool = False) -> np.ndarray:
        T = self.pose(link)
        return T[:3, :3].T @ (v - T[:3, 3]) if point else T[:3, :3].T @ v

    def relative(self, link: str, other: str) -> np.ndarray:
        """Rigid ``link <- other`` transform; raises if it depends on the joint angles."""
        li, oi = self.tree.link_index[link], self.tree.link_index[other]
        rel = np.linalg.inv(self.rest[li]) @ self.rest[oi]
        if not np.allclose(rel, np.linalg.inv(self.probe[li]) @ self.probe[oi], atol=1e-9):
            raise ValueError(f"pad component {other!r} is not rigidly attached to {link!r}")
        return rel

    def joint_axis_world(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.joints[name]
        T = self.pose(j.parent) @ j.origin
        return T[:3, 3], T[:3, :3] @ j.axis

    def flexion_velocity(self, joint: str, point: np.ndarray) -> np.ndarray:
        """Unit velocity of world ``point`` under positive rotation of ``joint`` (x sign)."""
        return _unit(self.cfg.flexion_sign * self.joint_velocity(joint, point))

    def joint_velocity(self, joint: str, point: np.ndarray) -> np.ndarray:
        """Velocity of world ``point`` per unit positive rotation of revolute ``joint``."""
        o, a = self.joint_axis_world(joint)
        return np.cross(a, point - o)

    # -- meshes -------------------------------------------------------------------------
    def link_mesh(self, link: str, visual_fallback: bool = False) -> trimesh.Trimesh | None:
        """Collision mesh of ``link`` in its frame (or its visual mesh, see ``visual_fallback``).

        ASSUMPTION: with ``visual_fallback``, a link without collision geometry uses its
        visual geometry instead (SHARPA: the thumb CMC_VL / MCP_VL housings). Only the
        whole-hand surface samples of Eq. 12 / Eq. 18 use this.
        """
        use_visual = visual_fallback and not self.tree.collision[link]
        specs = self.tree.visual[link] if use_visual else self.tree.collision[link]
        key = (link, use_visual)
        if key not in self._meshes:
            parts = [spec.load() for spec in specs]
            if not parts:
                return None
            mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
            # ASSUMPTION: a negative signed volume means inward winding; flip it so face
            # normals are outward (all SHARPA collision meshes are already outward).
            if mesh.volume < 0:
                mesh.invert()
            self._meshes[key] = mesh
        return self._meshes[key]

    def pad_meshes(self, link: str, visual_fallback: bool = False) -> list[tuple[str, trimesh.Trimesh]]:
        """``(component link, mesh)`` of the pad of ``link``, meshes in the ``link`` frame."""
        meshes = []
        for comp in self.cfg.pad_links_of(link):
            mesh = self.link_mesh(comp, visual_fallback)
            if mesh is None:
                continue
            mesh = mesh.copy()
            if comp != link:
                mesh.apply_transform(self.relative(link, comp))
            meshes.append((comp, mesh))
        if not meshes:
            raise ValueError(f"pad of {link!r} has no collision geometry")
        return meshes

    def sample_union(
        self, meshes: list[trimesh.Trimesh], spacing: float, cap: int | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Near-uniform samples of the outer surface of a union of meshes (<= ``cap``).

        Returns ``(points, normals, component)``, ``component`` indexing ``meshes``.
        """
        while True:
            pts, nrm, comp = [], [], []
            for k, mesh in enumerate(meshes):
                p, n = sample_surface_spacing(mesh, spacing, seed=self.params.seed + k)
                keep = np.ones(len(p), dtype=bool)
                probe = torch.as_tensor(p + _BURIED_OFFSET * n)
                for o, other in enumerate(meshes):
                    if o != k:
                        wn = winding_number_torch(
                            probe, torch.as_tensor(other.vertices), torch.as_tensor(other.faces, dtype=torch.long)
                        ).numpy()
                        keep &= wn < 0.5
                pts.append(p[keep]), nrm.append(n[keep]), comp.append(np.full(int(keep.sum()), k))
            p, n, c = np.concatenate(pts), np.concatenate(nrm), np.concatenate(comp)
            idx = voxel_downsample_indices(p, spacing)
            if cap is None or len(idx) <= cap:
                return p[idx], n[idx], c[idx]
            spacing *= 1.05 * np.sqrt(len(idx) / cap)

    # -- frames -------------------------------------------------------------------------
    def palm_axis_world(self) -> np.ndarray:
        """``f`` of Eq. 7 at rest: hand centre -> middle knuckle."""
        kp = self.cfg.palm_keypoint_links
        return _unit(self.origin(kp["middle_knuckle"]) - self.origin(kp["hand_centre"]))

    def thumbward_world(self) -> np.ndarray:
        """``-a`` of Eq. 7 at rest: pinky knuckle -> index knuckle, orthogonal to ``f``."""
        kp = self.cfg.palm_keypoint_links
        return _orthogonalize(self.origin(kp["index_knuckle"]) - self.origin(kp["pinky_knuckle"]), self.palm_axis_world())

    def palm_normal_world(self) -> np.ndarray:
        """Palm normal: mean MCP flexion direction of the four fingertips, orthogonal to ``f``.

        ASSUMPTION: palm-group links (palm body, pinky metacarpal) have no own flexion that
        moves toward the palm (the pinky CMC mostly cups sideways), so their palmar
        direction is this normal.
        """
        vs = [
            self.flexion_velocity(self.cfg.fingers[f].flexion_joints[0], self.origin(self.cfg.fingers[f].tip_frame))
            for f in FINGERS[1:]
        ]
        return _orthogonalize(np.mean(vs, axis=0), self.palm_axis_world())

    def segment_of(self, link: str) -> tuple[str, int] | None:
        """``(finger, k)`` with ``link`` the finger's ``k``-th segment (``FingerConfig.segments``)."""
        for f, spec in self.cfg.fingers.items():
            for k, seg in enumerate(spec.segments):
                if spec.segment_links[seg] == link:
                    return f, k
        return None

    def distal_end_world(self, finger: str, k: int) -> np.ndarray:
        spec = self.cfg.fingers[finger]
        if k + 1 < len(spec.segments):
            return self.origin(spec.segment_links[spec.segments[k + 1]])
        return self.origin(spec.tip_frame)


def _fit_centerline(
    points: np.ndarray,
    normals: np.ndarray,
    axis: np.ndarray,
    palmar: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    band: float,
    n_nodes: int,
) -> np.ndarray:
    """Palmar centerline polyline ``[n_nodes, 3]`` on the pad surface (``psi_f`` of Eq. 2).

    ``start -> end`` is the link's axis line (``u = 0`` at the proximal joint, ``u = 1`` at
    the distal end, the bone-relative fraction of Eq. 2). The front-facing pad samples
    (``normal . palmar > 0``) within ``band`` of the (axis, palmar) plane through that line
    are binned along the axis (bin width ``band``); the outermost sample of each bin along
    ``palmar`` traces the palmar surface profile ``h(u)``. Node ``k`` sits at ``u_k = k / (n_nodes - 1)`` on the axis line, lifted
    by ``h(u_k)`` interpolated piecewise linearly in the profile.

    ASSUMPTION: the palmar centerline is this outermost-along-palmar profile in the
    mid-plane of the pad (it ignores recessed palmar-facing faces); where the pad does not
    reach (joint gaps at the ends of the axis line) the height of the nearest profile point
    is held constant, so the end nodes stay at the pad's palmar height rather than on the
    joint axis.
    """
    s = points[normals @ palmar > 0.0] - start
    length = float(np.linalg.norm(end - start))
    u = s @ axis / length
    h = s @ palmar
    lateral = np.abs(s @ np.cross(axis, palmar))
    sel = (lateral <= band) & (u >= 0.0) & (u <= 1.0)
    if sel.sum() < 2:
        sel = np.ones(len(s), dtype=bool)
    u, h = u[sel], h[sel]
    bins = np.floor(u * length / band).astype(np.int64)
    order = np.lexsort((-h, bins))
    first = np.ones(len(order), dtype=bool)
    first[1:] = bins[order][1:] != bins[order][:-1]
    u, h = u[order][first], h[order][first]  # ascending u (bins are disjoint intervals)
    u_nodes = np.linspace(0.0, 1.0, n_nodes)
    h_nodes = np.interp(u_nodes, u, h)  # constant beyond the profile's ends
    return start + u_nodes[:, None] * (end - start) + h_nodes[:, None] * palmar


def _pad_apex(
    points: np.ndarray, normals: np.ndarray, palmar_mask: np.ndarray, axis: np.ndarray, palmar: np.ndarray,
    params: GeometryParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Pad apex ``a_i`` and belly axis ``b_i`` of a distal pad (Eqs. 9, 10).

    The apex is the palmar sample protruding most along ``palmar`` within the distal
    ``apex_distal_fraction`` of the pad's axial extent. ASSUMPTION: the SHARPA elastomer is
    nearly flat (its height varies by < 1 mm over ~15 mm), so the single most protruding
    sample is ill-conditioned; we take the sample nearest the centroid of the plateau of
    samples within ``apex_plateau_tol`` of the maximum protrusion. The belly axis is the
    mean normal of the palmar samples within ``belly_radius`` of the apex.
    """
    t = points @ axis
    distal = t >= t.max() - params.apex_distal_fraction * (t.max() - t.min())
    cand = np.flatnonzero(palmar_mask & distal)
    height = points[cand] @ palmar
    plateau = points[cand[height >= height.max() - params.apex_plateau_tol]]
    apex = plateau[np.argmin(np.linalg.norm(plateau - plateau.mean(axis=0), axis=1))]
    near = palmar_mask & (np.linalg.norm(points - apex, axis=1) <= params.belly_radius)
    return apex, _unit(normals[near].mean(axis=0))


def _abduction_signs(d: _Deriver) -> np.ndarray:
    """Per-finger sign ``s_i`` with ``theta_AA = s_i * angle`` for Eq. 6 ("positive toward
    the thumb"), ``[5]`` in ``FINGERS`` order; 0 for the thumb (Eq. 6 does not apply).

    ASSUMPTION: "toward the thumb" is ``-a`` of the rest palm frame ``W^R`` (Eq. 7, pinky
    knuckle -> index knuckle); ``s_i`` is the sign of the rest-pose fingertip velocity under
    a positive rotation of the finger's (single) abduction joint, projected on ``-a``. A finger
    without an abduction joint (RP Hand) gets 0: Eq. 6 does not apply to it.
    """
    thumbward = d.thumbward_world()
    signs = np.zeros(len(FINGERS))
    for i, finger in enumerate(FINGERS[1:], start=1):
        spec = d.cfg.fingers[finger]
        if not spec.abduction_joints:
            continue
        if len(spec.abduction_joints) != 1:
            raise ValueError(f"{finger}: Eq. 6 needs exactly one abduction joint, got {spec.abduction_joints}")
        v = d.joint_velocity(spec.abduction_joints[0], d.origin(spec.tip_frame))
        along = float(v @ thumbward)
        if abs(along) < 0.5 * np.linalg.norm(v):
            raise ValueError(f"{finger}: abduction joint does not move the fingertip across the palm")
        signs[i] = np.sign(along)
    return signs


def derive_hand_geometry(config: RobotConfig, tree: KinematicTree) -> HandGeometry:
    """Derive :class:`HandGeometry` for ``config`` (``tree`` must be float64)."""
    d = _Deriver(config, tree)
    p = config.geometry
    palm_n_world = d.palm_normal_world()
    palm_axis_world = d.palm_axis_world()

    pad_links = config.semantic_links
    samples, palmar_dirs, long_axes, centerlines, cone_masks, tactile_masks = [], [], [], [], [], []
    for link in pad_links:
        comps = d.pad_meshes(link)
        pts, nrm, comp = d.sample_union([m for _, m in comps], p.pad_spacing, p.max_pad_samples)
        tactile = np.asarray([name != link for name, _ in comps])[comp]
        seg = d.segment_of(link)
        if link in config.palm_group_links:
            # ASSUMPTION: palm-group links use the palm normal as palmar direction and the
            # palm axis (hand centre -> middle knuckle) as long axis.
            palmar = d.to_local(link, palm_n_world)
            axis = _orthogonalize(d.to_local(link, palm_axis_world), palmar)
        elif seg is not None:
            finger, k = seg
            end_w = d.distal_end_world(finger, k)
            # ASSUMPTION: long axis e_l (Eq. 10) = link origin (its joint) -> distal end
            # (next segment origin, or the fingertip frame for the distal link).
            axis = _unit(d.to_local(link, end_w - d.origin(link)))
            # ASSUMPTION: palmar direction = velocity direction of the distal end under
            # positive rotation of the segment's own flexion joint (x flexion_sign),
            # orthogonalized against the long axis.
            v = d.flexion_velocity(config.fingers[finger].flexion_joints[k], end_w)
            palmar = _orthogonalize(d.to_local(link, v), axis)
        else:
            raise ValueError(f"semantic link {link!r} is neither a finger segment nor in palm_group_links")
        cone = nrm @ palmar > p.palmar_cos  # geometric palmar face (also used for the apex)
        if seg is not None:
            start, end = np.zeros(3), d.to_local(link, d.distal_end_world(*seg), point=True)
        else:
            # ASSUMPTION: palm-group links have no joint axis along the palm; their axis
            # line runs along the long axis through the centroid of the palmar samples
            # (palmar component removed) and spans the samples' axial extent.
            c = pts[cone].mean(axis=0)
            c = c - (c @ palmar) * palmar
            t = (pts[cone] - c) @ axis
            start, end = c + t.min() * axis, c + t.max() * axis
        line = _fit_centerline(pts, nrm, axis, palmar, start, end, p.centerline_band, p.centerline_nodes)
        samples.append((pts, nrm))
        palmar_dirs.append(palmar), long_axes.append(axis), centerlines.append(line)
        cone_masks.append(cone), tactile_masks.append(tactile)

    F, S = len(pad_links), max(len(s[0]) for s in samples)
    pad_points, pad_normals = np.zeros((F, S, 3)), np.zeros((F, S, 3))
    pad_valid, pad_tactile, pad_palmar = (np.zeros((F, S), dtype=bool) for _ in range(3))
    for i, ((pts, nrm), cone, tactile) in enumerate(zip(samples, cone_masks, tactile_masks, strict=True)):
        n = len(pts)
        pad_points[i, :n], pad_normals[i, :n] = pts, nrm
        # ASSUMPTION: the palmar face S^pal (App. G) is every sample whose normal lies in
        # the palmar_cos cone around the palmar direction, plus every exposed sample of the
        # pad's tactile components (the SHARPA elastomer, which wraps the fingertip's end
        # and sides: tip and side pinches touch it outside the cone).
        pad_valid[i, :n], pad_tactile[i, :n], pad_palmar[i, :n] = True, tactile, cone | tactile
    pad_index = {link: i for i, link in enumerate(pad_links)}

    # Fingertip pad apex (Eq. 9, Eq. 10), searched on the geometric (cone) palmar face.
    apex, belly = np.zeros((5, 3)), np.zeros((5, 3))
    for i, finger in enumerate(FINGERS):
        f = pad_index[config.fingers[finger].segment_links["distal"]]
        apex[i], belly[i] = _pad_apex(*samples[f], cone_masks[f], long_axes[f], palmar_dirs[f], p)

    # Finger capsules (Eq. 12, finger-finger term only). ASSUMPTION: the axis is the
    # principal axis (PCA) of the area-uniform pad samples (DP + elastomer for the distal
    # link) and the caps cover the samples' axial extent. The radius is a percentile of the
    # samples' *lateral* offset (along long axis x palmar direction): inter-finger contact
    # is lateral, and a radial percentile (dominated by the thicker palmar-dorsal extent)
    # makes adjacent fingers overlap at rest. The capsules therefore under-cover the palmar
    # and dorsal faces, which is why the palm-finger hard test uses the surface samples
    # instead (RobotHand.palm_finger_gaps).
    cap_links, cap_finger, cap_seg, cap_p0, cap_p1, cap_r = [], [], [], [], [], []
    for i, finger in enumerate(FINGERS):
        for seg in config.capsule_segments:
            if seg not in config.fingers[finger].segment_links:  # a fused finger has no middle segment
                continue
            link = config.fingers[finger].segment_links[seg]
            f = pad_index[link]
            pts = samples[f][0]
            c = pts.mean(axis=0)
            _, vecs = np.linalg.eigh(np.cov((pts - c).T))
            u = vecs[:, -1] if vecs[:, -1] @ long_axes[f] >= 0 else -vecs[:, -1]
            t = (pts - c) @ u
            lateral = _orthogonalize(np.cross(long_axes[f], palmar_dirs[f]), u)
            r = float(np.percentile(np.abs((pts - c) @ lateral), p.capsule_radius_percentile))
            lo, hi = t.min() + r, t.max() - r
            if lo > hi:
                lo = hi = 0.5 * (t.min() + t.max())
            cap_links.append(link), cap_finger.append(i), cap_seg.append(seg)
            cap_p0.append(c + lo * u), cap_p1.append(c + hi * u), cap_r.append(r)

    palm_mesh = d.link_mesh(config.palm_link)
    if palm_mesh is None:
        raise ValueError("palm link has no collision geometry")

    # Whole-hand collision surface samples (Eq. 12 object term, Eq. 18). Pad components
    # owned by another link (the elastomers) are sampled together with their owner; links
    # without collision geometry fall back to their visual geometry (see link_mesh).
    owned = {comp for link, comps in config.pad_geometry.items() for comp in comps if comp != link}
    surf_links, surf_pts, surf_nrm, surf_idx = [], [], [], []
    for link in tree.link_names:
        if link in owned or d.link_mesh(link, visual_fallback=True) is None:
            continue
        meshes = [m for _, m in d.pad_meshes(link, visual_fallback=True)]
        pts, nrm, _ = d.sample_union(meshes, p.surface_spacing, None)
        surf_idx.append(np.full(len(pts), len(surf_links)))
        surf_links.append(link), surf_pts.append(pts), surf_nrm.append(nrm)

    keypoints = np.stack([d.origin(config.palm_keypoint_links[k]) for k in PALM_KEYPOINTS])
    return HandGeometry(
        pad_links=pad_links,
        pad_points=pad_points,
        pad_normals=pad_normals,
        pad_valid=pad_valid,
        pad_tactile=pad_tactile,
        pad_palmar=pad_palmar,
        palmar_dir=np.stack(palmar_dirs),
        long_axis=np.stack(long_axes),
        centerline=np.stack(centerlines),
        apex=apex,
        belly=belly,
        abduction_sign=_abduction_signs(d),
        capsule_links=cap_links,
        capsule_finger=np.asarray(cap_finger),
        capsule_segment=cap_seg,
        capsule_p0=np.stack(cap_p0),
        capsule_p1=np.stack(cap_p1),
        capsule_radius=np.asarray(cap_r),
        palm_hull_points=np.asarray(palm_mesh.vertices),
        surface_links=surf_links,
        surface_points=np.concatenate(surf_pts),
        surface_normals=np.concatenate(surf_nrm),
        surface_link=np.concatenate(surf_idx),
        palm_keypoints=keypoints,
        palm_normal=d.to_local(config.palm_link, palm_n_world),
    )


def finger_pairs() -> list[tuple[int, int]]:
    """Finger pairs ``(i, j)`` (indices into FINGERS) of the self-collision term of Eq. 12.

    ASSUMPTION: the paper sums over "finger pairs" without listing them; we take all 10
    pairs of distinct fingers.
    """
    return list(itertools.combinations(range(len(FINGERS)), 2))


__all__ = ["HandGeometry", "cache_key", "derive_hand_geometry", "finger_pairs"]
