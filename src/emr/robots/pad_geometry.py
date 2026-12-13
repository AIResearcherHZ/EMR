"""Derivation of the robot pad geometry from the URDF and its collision meshes."""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from emr.paths import CACHE_DIR
from emr.robots.config import FINGERS, PALM_KEYPOINTS, GeometryParams, RobotConfig

_PKG_ROOT = Path(__file__).resolve().parent.parent
_DERIVATION_SOURCES = (
    Path(__file__).resolve(),
    _PKG_ROOT / "geometry" / "mesh.py",
    _PKG_ROOT / "robots" / "urdf_fk.py",
    _PKG_ROOT / "robots" / "urdf_xml.py",
)
_BURIED_OFFSET = 3e-4


@dataclass
class HandGeometry:
    """Derived rest-pose geometry, all coordinates in the frame of the owning link."""

    pad_links: list[str]
    pad_points: np.ndarray
    pad_normals: np.ndarray
    pad_valid: np.ndarray
    pad_tactile: np.ndarray
    pad_palmar: np.ndarray
    palmar_dir: np.ndarray
    long_axis: np.ndarray
    centerline: np.ndarray
    apex: np.ndarray
    belly: np.ndarray
    abduction_sign: np.ndarray
    capsule_links: list[str]
    capsule_finger: np.ndarray
    capsule_segment: list[str]
    capsule_p0: np.ndarray
    capsule_p1: np.ndarray
    capsule_radius: np.ndarray
    palm_hull_points: np.ndarray
    surface_links: list[str]
    surface_points: np.ndarray
    surface_normals: np.ndarray
    surface_link: np.ndarray
    palm_keypoints: np.ndarray
    palm_normal: np.ndarray

    def save(self, path: Path) -> None:
        arrays = {
            f.name: (
                np.asarray(getattr(self, f.name), dtype=str)
                if isinstance(getattr(self, f.name), list)
                else getattr(self, f.name)
            )
            for f in fields(self)
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, **arrays)
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, path: Path) -> HandGeometry:
        with np.load(path, allow_pickle=False) as data:
            return cls(
                **{
                    f.name: ([str(v) for v in data[f.name]] if data[f.name].dtype.kind == "U" else data[f.name])
                    for f in fields(cls)
                }
            )


def cache_key(config: RobotConfig, tree: Any) -> str:
    """Content hash of everything the derived geometry depends on."""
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
    def __init__(self, config: RobotConfig, tree: Any) -> None:
        self.cfg, self.params, self.tree = config, config.geometry, tree
        self.rest = tree.forward_numpy(np.zeros((1, tree.num_joints)))[0]
        lo = tree.lower_np if hasattr(tree, "lower_np") else tree.lower.numpy()
        hi = tree.upper_np if hasattr(tree, "upper_np") else tree.upper.numpy()
        self.probe = tree.forward_numpy(np.random.default_rng(self.params.seed).uniform(lo, hi)[None])[0]
        self.joints, self._meshes = {j.name: j for j in tree.joints}, {}

    def pose(self, link: str) -> np.ndarray:
        return self.rest[self.tree.link_index[link]]

    def origin(self, link: str) -> np.ndarray:
        return self.pose(link)[:3, 3]

    def to_local(self, link: str, v: np.ndarray, point: bool = False) -> np.ndarray:
        T = self.pose(link)
        return T[:3, :3].T @ (v - T[:3, 3]) if point else T[:3, :3].T @ v

    def relative(self, link: str, other: str) -> np.ndarray:
        li, oi = self.tree.link_index[link], self.tree.link_index[other]
        rel = np.linalg.inv(self.rest[li]) @ self.rest[oi]
        if not np.allclose(rel, np.linalg.inv(self.probe[li]) @ self.probe[oi], atol=1e-9):
            raise ValueError(f"pad component {other!r} is not rigidly attached to {link!r}")
        return rel

    def joint_velocity(self, joint: str, point: np.ndarray) -> np.ndarray:
        j = self.joints[joint]
        T = self.pose(j.parent) @ j.origin
        return np.cross(T[:3, :3] @ j.axis, point - T[:3, 3])

    def flexion_velocity(self, joint: str, point: np.ndarray) -> np.ndarray:
        return _unit(self.cfg.flexion_sign * self.joint_velocity(joint, point))

    def link_mesh(self, link: str, visual_fallback: bool = False) -> Any | None:
        import trimesh

        key = (link, use_visual := visual_fallback and not self.tree.collision[link])
        if key not in self._meshes:
            if not (
                parts := [spec.load() for spec in (self.tree.visual[link] if use_visual else self.tree.collision[link])]
            ):
                return None
            mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
            if mesh.volume < 0:
                mesh.invert()
            self._meshes[key] = mesh
        return self._meshes[key]

    def pad_meshes(self, link: str, visual_fallback: bool = False) -> list[tuple[str, Any]]:
        meshes = []
        for comp in self.cfg.pad_links_of(link):
            if (mesh := self.link_mesh(comp, visual_fallback)) is not None:
                m_c = mesh.copy()
                if comp != link:
                    m_c.apply_transform(self.relative(link, comp))
                meshes.append((comp, m_c))
        if not meshes:
            raise ValueError(f"pad of {link!r} has no collision geometry")
        return meshes

    def sample_union(
        self, meshes: list[Any], spacing: float, cap: int | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import torch

        from emr.geometry.mesh import sample_surface_spacing, voxel_downsample_indices, winding_number_torch

        while True:
            pts, nrm, comp = [], [], []
            for k, mesh in enumerate(meshes):
                p, n = sample_surface_spacing(mesh, spacing, seed=self.params.seed + k)
                keep, probe = np.ones(len(p), bool), torch.as_tensor(p + _BURIED_OFFSET * n)
                for o, other in enumerate(meshes):
                    if o != k:
                        keep &= (
                            winding_number_torch(
                                probe, torch.as_tensor(other.vertices), torch.as_tensor(other.faces, dtype=torch.long)
                            ).numpy()
                            < 0.5
                        )
                pts.append(p[keep]), nrm.append(n[keep]), comp.append(np.full(int(keep.sum()), k))
            p, n, c = np.concatenate(pts), np.concatenate(nrm), np.concatenate(comp)
            if cap is None or len(idx := voxel_downsample_indices(p, spacing)) <= cap:
                idx = voxel_downsample_indices(p, spacing) if cap is None else idx
                return p[idx], n[idx], c[idx]
            spacing *= 1.05 * np.sqrt(len(idx) / cap)

    def palm_axis_world(self) -> np.ndarray:
        return _unit(
            self.origin(self.cfg.palm_keypoint_links["middle_knuckle"])
            - self.origin(self.cfg.palm_keypoint_links["hand_centre"])
        )

    def thumbward_world(self) -> np.ndarray:
        return _orthogonalize(
            self.origin(self.cfg.palm_keypoint_links["index_knuckle"])
            - self.origin(self.cfg.palm_keypoint_links["pinky_knuckle"]),
            self.palm_axis_world(),
        )

    def palm_normal_world(self) -> np.ndarray:
        return _orthogonalize(
            np.mean(
                [
                    self.flexion_velocity(
                        self.cfg.fingers[f].flexion_joints[0], self.origin(self.cfg.fingers[f].tip_frame)
                    )
                    for f in FINGERS[1:]
                ],
                axis=0,
            ),
            self.palm_axis_world(),
        )

    def segment_of(self, link: str) -> tuple[str, int] | None:
        return next(
            (
                (f, k)
                for f, spec in self.cfg.fingers.items()
                for k, seg in enumerate(spec.segments)
                if spec.segment_links[seg] == link
            ),
            None,
        )

    def distal_end_world(self, finger: str, k: int) -> np.ndarray:
        spec = self.cfg.fingers[finger]
        return self.origin(spec.segment_links[spec.segments[k + 1]] if k + 1 < len(spec.segments) else spec.tip_frame)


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
    s, length = points[normals @ palmar > 0.0] - start, float(np.linalg.norm(end - start))
    u, h = s @ axis / length, s @ palmar
    sel = (np.abs(s @ np.cross(axis, palmar)) <= band) & (u >= 0.0) & (u <= 1.0)
    u, h = (u[sel], h[sel]) if sel.sum() >= 2 else (u, h)
    bins = np.floor(u * length / band).astype(np.int64)
    order = np.lexsort((-h, bins))
    first, u_nodes = np.r_[True, bins[order][1:] != bins[order][:-1]], np.linspace(0.0, 1.0, n_nodes)
    return (
        start
        + u_nodes[:, None] * (end - start)
        + np.interp(u_nodes, u[order][first], h[order][first])[:, None] * palmar
    )


def _pad_apex(
    points: np.ndarray,
    normals: np.ndarray,
    palmar_mask: np.ndarray,
    axis: np.ndarray,
    palmar: np.ndarray,
    params: GeometryParams,
) -> tuple[np.ndarray, np.ndarray]:
    t = points @ axis
    cand = np.flatnonzero(palmar_mask & (t >= t.max() - params.apex_distal_fraction * (t.max() - t.min())))
    height = points[cand] @ palmar
    plateau = points[cand[height >= height.max() - params.apex_plateau_tol]]
    apex = plateau[np.argmin(np.linalg.norm(plateau - plateau.mean(0), axis=1))]
    return apex, _unit(normals[palmar_mask & (np.linalg.norm(points - apex, axis=1) <= params.belly_radius)].mean(0))


def _abduction_signs(d: _Deriver) -> np.ndarray:
    thumbward, signs = d.thumbward_world(), np.zeros(len(FINGERS))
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


def derive_hand_geometry(config: RobotConfig, tree: Any) -> HandGeometry:
    """Derive :class:`HandGeometry` for ``config`` (``tree`` must be float64)."""
    d, p = _Deriver(config, tree), config.geometry
    palm_n_world, palm_axis_world, pad_links = d.palm_normal_world(), d.palm_axis_world(), config.semantic_links
    samples, palmar_dirs, long_axes, centerlines, cone_masks, tactile_masks = [], [], [], [], [], []
    for link in pad_links:
        comps = d.pad_meshes(link)
        pts, nrm, comp = d.sample_union([m for _, m in comps], p.pad_spacing, p.max_pad_samples)
        tactile, seg = np.asarray([name != link for name, _ in comps])[comp], d.segment_of(link)
        if link in config.palm_group_links:
            palmar = d.to_local(link, palm_n_world)
            axis = _orthogonalize(d.to_local(link, palm_axis_world), palmar)
        elif seg is not None:
            end_w = d.distal_end_world(*seg)
            axis = _unit(d.to_local(link, end_w - d.origin(link)))
            palmar = _orthogonalize(
                d.to_local(link, d.flexion_velocity(config.fingers[seg[0]].flexion_joints[seg[1]], end_w)), axis
            )
        else:
            raise ValueError(f"semantic link {link!r} is neither a finger segment nor in palm_group_links")
        cone = nrm @ palmar > p.palmar_cos
        if seg is not None:
            start, end = np.zeros(3), d.to_local(link, d.distal_end_world(*seg), point=True)
        else:
            c = pts[cone].mean(0)
            c = c - (c @ palmar) * palmar
            t = (pts[cone] - c) @ axis
            start, end = c + t.min() * axis, c + t.max() * axis
        samples.append((pts, nrm)), palmar_dirs.append(palmar), long_axes.append(axis)
        centerlines.append(_fit_centerline(pts, nrm, axis, palmar, start, end, p.centerline_band, p.centerline_nodes))
        cone_masks.append(cone), tactile_masks.append(tactile)

    F, S = len(pad_links), max(len(s[0]) for s in samples)
    pad_points, pad_normals = np.zeros((F, S, 3)), np.zeros((F, S, 3))
    pad_valid, pad_tactile, pad_palmar = (np.zeros((F, S), bool) for _ in range(3))
    for i, ((pts, nrm), cone, tactile) in enumerate(zip(samples, cone_masks, tactile_masks, strict=True)):
        pad_points[i, : len(pts)], pad_normals[i, : len(pts)] = pts, nrm
        pad_valid[i, : len(pts)], pad_tactile[i, : len(pts)], pad_palmar[i, : len(pts)] = True, tactile, cone | tactile
    pad_index = {link: i for i, link in enumerate(pad_links)}
    apex, belly = np.zeros((5, 3)), np.zeros((5, 3))
    for i, finger in enumerate(FINGERS):
        f = pad_index[config.fingers[finger].segment_links["distal"]]
        apex[i], belly[i] = _pad_apex(*samples[f], cone_masks[f], long_axes[f], palmar_dirs[f], p)

    cap_links, cap_finger, cap_seg, cap_p0, cap_p1, cap_r = [], [], [], [], [], []
    for i, finger in enumerate(FINGERS):
        for seg in config.capsule_segments:
            if (link := config.fingers[finger].segment_links.get(seg)) is None:
                continue
            f = pad_index[link]
            pts = samples[f][0]
            c = pts.mean(0)
            vecs = np.linalg.eigh(np.cov((pts - c).T))[1]
            u = vecs[:, -1] if vecs[:, -1] @ long_axes[f] >= 0 else -vecs[:, -1]
            t, r = (
                (pts - c) @ u,
                float(
                    np.percentile(
                        np.abs((pts - c) @ _orthogonalize(np.cross(long_axes[f], palmar_dirs[f]), u)),
                        p.capsule_radius_percentile,
                    )
                ),
            )
            lo, hi = (0.5 * (t.min() + t.max()),) * 2 if t.min() + r > t.max() - r else (t.min() + r, t.max() - r)
            (
                cap_links.append(link),
                cap_finger.append(i),
                cap_seg.append(seg),
                cap_p0.append(c + lo * u),
                cap_p1.append(c + hi * u),
                cap_r.append(r),
            )

    if (palm_mesh := d.link_mesh(config.palm_link)) is None:
        raise ValueError("palm link has no collision geometry")
    owned = {comp for link, comps in config.pad_geometry.items() for comp in comps if comp != link}
    surf_links, surf_pts, surf_nrm, surf_idx = [], [], [], []
    for link in tree.link_names:
        if link not in owned and d.link_mesh(link, visual_fallback=True) is not None:
            pts, nrm, _ = d.sample_union(
                [m for _, m in d.pad_meshes(link, visual_fallback=True)], p.surface_spacing, None
            )
            (
                surf_idx.append(np.full(len(pts), len(surf_links))),
                surf_links.append(link),
                surf_pts.append(pts),
                surf_nrm.append(nrm),
            )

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
        palm_keypoints=np.stack([d.origin(config.palm_keypoint_links[k]) for k in PALM_KEYPOINTS]),
        palm_normal=d.to_local(config.palm_link, palm_n_world),
    )


def load_or_derive_hand_geometry(
    config: RobotConfig, tree: Any, *, cache_dir: Path | None = None, rebuild: bool = False
) -> HandGeometry:
    """Load cached :class:`HandGeometry` without importing torch/trimesh, deriving and caching on miss."""
    cache_file = Path(cache_dir or CACHE_DIR / "robots") / f"{config.name}_geometry_{cache_key(config, tree)}.npz"
    if cache_file.is_file() and not rebuild:
        return HandGeometry.load(cache_file)
    geometry = derive_hand_geometry(config, tree)
    geometry.save(cache_file)
    return geometry


def finger_pairs() -> list[tuple[int, int]]:
    """Finger pairs ``(i, j)`` (indices into FINGERS) of the self-collision term of Eq. 12."""
    return list(itertools.combinations(range(len(FINGERS)), 2))


__all__ = ["HandGeometry", "cache_key", "derive_hand_geometry", "finger_pairs", "load_or_derive_hand_geometry"]
