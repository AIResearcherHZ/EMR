"""Batched robot hand model used by the costs, the solvers' setup and the metrics.

``RobotHand`` couples the URDF kinematics (:class:`~extreme_motion_retargeting.robots.urdf_fk.KinematicTree`) with
the derived pad geometry (:mod:`extreme_motion_retargeting.robots.pad_geometry`) as torch buffers, so a
batch of ``N`` configurations is evaluated in one pass.

Configuration layout ``q = [t(3), omega(3), theta(N)]`` (Sec. 3): wrist translation in
meters, wrist rotation as an axis-angle vector, joint angles in URDF order. The wrist pose
``(R(omega), t)`` is the world pose of the URDF root (the palm body for SHARPA Wave).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from extreme_motion_retargeting.geometry.rotations import (
    axis_angle_to_matrix,
    invert_transform,
    make_transform,
    palm_frame_from_keypoints,
    transform_points,
)
from extreme_motion_retargeting.geometry.segments import segment_segment_distance
from extreme_motion_retargeting.paths import CACHE_DIR
from extreme_motion_retargeting.robots.config import FINGERS, RobotConfig, resolve_config_path
from extreme_motion_retargeting.robots.pad_geometry import HandGeometry, cache_key, derive_hand_geometry, finger_pairs
from extreme_motion_retargeting.robots.urdf_fk import KinematicTree


# Points per capsule axis for the coarse stage of the palm-finger hard test (only affects
# speed: the coarse stage is a certified lower bound whatever the count).
_PALM_TEST_AXIS_POINTS = 5


class Capsule(NamedTuple):
    """A capsule rigidly attached to ``link`` (link-frame segment, radius in meters)."""

    link: str
    p0_local: np.ndarray
    p1_local: np.ndarray
    radius: float


class RobotHand(torch.nn.Module):
    """Robot hand: kinematics, pads, apexes, capsules and collision samples.

    Index conventions:
        ``L`` links (``link_names``), ``F`` semantic pad links (``pad_links``; index ``f``),
        ``S`` padded pad samples, five fingers in ``FINGERS`` order (index ``i``),
        ``C`` capsules, ``P`` finger pairs.

    Main tensor attributes (buffers; follow ``.to(device, dtype)``), all in link frames:
        q_lower, q_upper [N]: joint limits of ``theta``.
        pad_points_local, pad_normals_local [F, S, 3]; pad_valid, pad_palmar_mask,
        pad_tactile_mask [F, S] (samples on a tactile component such as the elastomer).
        pad_link_index [F]: link index of each pad.
        palmar_dir_local, long_axis_local [F, 3].
        centerline_nodes_local [F, K, 3]: palmar centerline polyline on the pad surface,
        node k at u = k / (K - 1); evaluate psi_f of Eq. 2 with ``centerline_point_*``.
        centerline_local [F, 2, 3]: its end nodes (p0, p1); the chord p0 -> p1 is only an
        approximation of the centerline (it cuts below the pad's palmar surface).
        apex_local, belly_local [5, 3]; tip_link_index [5]; tip_pad_index [5].
        capsule_link_index [C], capsule_p0, capsule_p1 [C, 3], capsule_radius [C],
        capsule_finger [C] (finger index).
        self_pairs [Q, 2] capsule index pairs, self_pair_id [Q] index into ``finger_pairs``
        (equal-size groups per finger pair, padded by repeating a pair of the group).
        palm_test_capsules [Cp] capsule of each link tested by the palm-finger hard test
        (``palm_finger_pairs`` names the links), palm_test_link_index [Cp] their link
        indices, palm_test_points_local [Cp, St, 3] their hand-surface samples (padded by
        repeating a sample of the same link).
        hand_surface_local, hand_surface_normals_local [Ns, 3]; hand_surface_link_index [Ns].
        palm_keypoints_rest [4, 3] (base frame): hand centre, index, middle, pinky knuckle.

    Plain attributes include ``abduction_sign`` ({finger: +-1}, Eq. 6), ``pad_regions``
    ({pad index: regions}; see :meth:`merge_region_anchors` for many-to-one maps) and
    ``joint_coupling`` ({moving URDF joint: (theta column, polynomial coefficients)}; mimic and
    coupled followers move with their actuated source, so ``theta`` holds the actuated joints only).
    """

    q_lower: torch.Tensor
    q_upper: torch.Tensor

    def __init__(
        self, config: RobotConfig, kinematics: KinematicTree, geometry: HandGeometry, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.config = config
        self.kinematics = kinematics.to(dtype)
        self.geometry = geometry
        self.name = config.name
        self.link_names = list(kinematics.link_names)
        self.link_index = dict(kinematics.link_index)
        self.joint_names = list(kinematics.joint_names)
        self.joint_index = dict(kinematics.joint_index)
        self.n_joints = len(self.joint_names)
        self.dof = 6 + self.n_joints
        self.finger_names = FINGERS
        self.semantic_map: dict[str, str | None] = dict(config.semantic_map)
        self.pad_links = list(geometry.pad_links)
        self.pad_index = {link: f for f, link in enumerate(self.pad_links)}
        self.region_pad_index: dict[str, int | None] = {
            region: (None if link is None else self.pad_index[link]) for region, link in self.semantic_map.items()
        }
        # Regions sharing a pad (SHARPA: palm and upper_palm on the palm body) must be merged
        # to one anchor per pad and frame before the contact terms (Sec. 3.1, App. D).
        self.pad_regions: dict[int, list[str]] = {f: [] for f in range(len(self.pad_links))}
        for region, f in self.region_pad_index.items():
            if f is not None:
                self.pad_regions[f].append(region)
        # Eq. 6 is "positive toward the thumb": theta_AA = abduction_sign[finger] * angle.
        self.abduction_sign: dict[str, float] = {
            f: float(geometry.abduction_sign[i]) for i, f in enumerate(FINGERS) if geometry.abduction_sign[i] != 0
        }
        self.finger_pairs: list[tuple[str, str]] = [(FINGERS[a], FINGERS[b]) for a, b in finger_pairs()]
        # Every moving URDF joint as a polynomial of one actuated joint (theta column):
        # value = sum_k coef[k] * theta[source]**k; (j, (0, 1)) for an actuated joint j, (offset,
        # multiplier) for a URDF <mimic> follower, the config's polycoef for a coupled one (RP Hand:
        # the PIPs and the thumb IP follow the vendor MJCF's quadratic laws).
        self.joint_coupling: dict[str, tuple[int, tuple[float, ...]]] = {}
        for j in kinematics.joints:
            if j.type == "fixed":
                continue
            if j.coupling is not None:
                self.joint_coupling[j.name] = (self.joint_index[j.coupling[0]], tuple(j.coupling[1]))
            elif j.mimic is not None:
                self.joint_coupling[j.name] = (self.joint_index[j.mimic[0]], (float(j.mimic[2]), float(j.mimic[1])))
            else:
                self.joint_coupling[j.name] = (self.joint_index[j.name], (0.0, 1.0))
        # Joint groups as theta columns; a follower stands for its actuated source.
        self.flexion_joint_index = {f: [self.joint_coupling[j][0] for j in c.flexion_joints]
                                    for f, c in config.fingers.items()}
        self.abduction_joint_index = {
            f: [self.joint_coupling[j][0] for j in c.abduction_joints] for f, c in config.fingers.items()
        }
        self.finger_joint_index = {f: list(dict.fromkeys(self.joint_coupling[j][0] for j in c.joints))
                                   for f, c in config.fingers.items()}
        self.capsules = [
            Capsule(link, p0, p1, float(r))
            for link, p0, p1, r in zip(
                geometry.capsule_links, geometry.capsule_p0, geometry.capsule_p1, geometry.capsule_radius, strict=True
            )
        ]
        self.capsule_fingers = [FINGERS[int(i)] for i in geometry.capsule_finger]
        self.capsule_segments = list(geometry.capsule_segment)
        # ASSUMPTION: the palm-finger hard test (App. D) measures the gap between the convex
        # hull of the palm collision mesh and the hand-surface samples of each middle and
        # distal link (links attached to the palm are excluded since they touch it by
        # construction). Hull distances outside are exact where it matters (see
        # palm_finger_gaps).
        self.palm_hull = ConvexHullSDF(geometry.palm_hull_points, exact_outside=True)
        if config.palm_hull_max_planes:
            self.palm_hull = self.palm_hull.outer_approximation(int(config.palm_hull_max_planes))
        self.palm_link_index = self.link_index[config.palm_link]
        palm_caps = [c for c, seg in enumerate(self.capsule_segments)
                     if seg in config.palm_test_segments and self.capsules[c].link not in config.palm_test_exclude]
        self.palm_finger_pairs: list[tuple[str, str]] = [(config.palm_link, self.capsules[c].link) for c in palm_caps]
        surface_owner = np.asarray(geometry.surface_links)[geometry.surface_link]
        test_pts = [geometry.surface_points[surface_owner == self.capsules[c].link] for c in palm_caps]
        if any(len(t) == 0 for t in test_pts):
            raise ValueError("a link of the palm-finger test has no hand-surface samples")
        width = max(len(t) for t in test_pts)
        test_pts = np.stack([np.concatenate((t, np.repeat(t[:1], width - len(t), axis=0))) for t in test_pts])
        # Coarse bound of the test: _PALM_TEST_AXIS_POINTS points on each link's capsule
        # axis and the radius that covers every surface sample of the link from its nearest
        # axis point (an enclosing union of spheres, not the lateral capsule radius).
        k = np.linspace(0.0, 1.0, _PALM_TEST_AXIS_POINTS)[None, :, None]
        p0, p1 = geometry.capsule_p0[palm_caps, None], geometry.capsule_p1[palm_caps, None]
        test_axis = p0 + k * (p1 - p0)  # [Cp, J, 3]
        test_cover = np.linalg.norm(test_pts[:, :, None] - test_axis[:, None], axis=-1).min(-1).max(-1)

        def buf(name: str, value: np.ndarray, integer: bool = False) -> None:
            t = torch.as_tensor(np.asarray(value))
            self.register_buffer(name, t.long() if integer else (t if t.dtype == torch.bool else t.to(dtype)))

        buf("q_lower", kinematics.lower.numpy())
        buf("q_upper", kinematics.upper.numpy())
        buf("pad_link_index", [self.link_index[l] for l in self.pad_links], integer=True)
        buf("pad_points_local", geometry.pad_points)
        buf("pad_normals_local", geometry.pad_normals)
        buf("pad_valid", geometry.pad_valid)
        buf("pad_palmar_mask", geometry.pad_palmar)
        buf("pad_tactile_mask", geometry.pad_tactile)
        buf("palmar_dir_local", geometry.palmar_dir)
        buf("long_axis_local", geometry.long_axis)
        buf("centerline_nodes_local", geometry.centerline)
        buf("centerline_local", geometry.centerline[:, [0, -1]])
        distal = [config.fingers[f].segment_links["distal"] for f in FINGERS]
        buf("tip_link_index", [self.link_index[l] for l in distal], integer=True)
        buf("tip_pad_index", [self.pad_index[l] for l in distal], integer=True)
        buf("apex_local", geometry.apex)
        buf("belly_local", geometry.belly)
        buf("capsule_link_index", [self.link_index[l] for l in geometry.capsule_links], integer=True)
        buf("capsule_p0", geometry.capsule_p0)
        buf("capsule_p1", geometry.capsule_p1)
        buf("capsule_radius", geometry.capsule_radius)
        buf("capsule_finger", geometry.capsule_finger, integer=True)
        groups = [[(ci, cj) for ci in np.flatnonzero(geometry.capsule_finger == a)
                   for cj in np.flatnonzero(geometry.capsule_finger == b)] for a, b in finger_pairs()]
        # The solvers read the pairs as one equal-size group per finger pair; a group of a finger
        # with fewer capsules (a fused finger) repeats its first pair, which leaves every minimum
        # over the group unchanged.
        width = max(len(g) for g in groups)
        pairs, pair_id = [], []
        for k, g in enumerate(groups):
            for pair in g + g[:1] * (width - len(g)):
                pairs.append(pair), pair_id.append(k)
        buf("self_pairs", np.asarray(pairs).reshape(-1, 2), integer=True)
        buf("self_pair_id", pair_id, integer=True)
        buf("palm_test_capsules", palm_caps, integer=True)
        buf("palm_test_link_index", [self.link_index[self.capsules[c].link] for c in palm_caps], integer=True)
        buf("palm_test_points_local", test_pts)
        buf("palm_test_axis_local", test_axis)
        buf("palm_test_cover_radius", test_cover)
        buf("hand_surface_local", geometry.surface_points)
        buf("hand_surface_normals_local", geometry.surface_normals)
        surface_link = np.asarray([self.link_index[l] for l in geometry.surface_links])[geometry.surface_link]
        buf("hand_surface_link_index", surface_link, integer=True)
        buf("palm_keypoints_rest", geometry.palm_keypoints)
        # Contiguous per-link runs of the (link-sorted) surface samples, for a cheap
        # per-link transform instead of gathering one 4x4 per sample.
        bounds = np.flatnonzero(np.diff(geometry.surface_link)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [len(geometry.surface_link)]))
        self._surface_runs = [(int(surface_link[s]), int(s), int(e)) for s, e in zip(starts, ends, strict=True)]

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(
        cls,
        config: str | Path = "sharpa_wave",
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        cache_dir: Path | None = None,
        rebuild: bool = False,
    ) -> "RobotHand":
        """Build from ``configs/<name>.json`` (or a JSON path); geometry is cached.

        The cache file ``<cache_dir>/<name>_geometry_<hash>.npz`` (default ``<CACHE_DIR>/robots``)
        is keyed by the content of URDF, config and meshes; ``rebuild`` forces a re-derive.
        """
        config_path = resolve_config_path(config)
        cfg = RobotConfig.load(config_path)
        tree = KinematicTree.from_urdf(cfg.urdf_path, dtype=torch.float64, coupling=cfg.joint_coupling)
        cache_file = Path(cache_dir or CACHE_DIR / "robots") / f"{cfg.name}_geometry_{cache_key(cfg, tree)}.npz"
        if cache_file.is_file() and not rebuild:
            geometry = HandGeometry.load(cache_file)
        else:
            geometry = derive_hand_geometry(cfg, tree)
            geometry.save(cache_file)
        hand = cls(cfg, tree, geometry, dtype=dtype)
        return hand.to(device) if device is not None else hand

    @property
    def device(self) -> torch.device:
        return self.q_lower.device

    @property
    def dtype(self) -> torch.dtype:
        return self.q_lower.dtype

    # ------------------------------------------------------------------ configuration
    def split_q(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``q[..., dof] -> (t[..., 3], omega[..., 3], theta[..., N])``."""
        return q[..., :3], q[..., 3:6], q[..., 6:]

    def join_q(self, t: torch.Tensor, omega: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return torch.cat((t, omega, theta), dim=-1)

    def clamp_theta(self, theta: torch.Tensor) -> torch.Tensor:
        return torch.maximum(torch.minimum(theta, self.q_upper), self.q_lower)

    def wrist_transform(self, q: torch.Tensor) -> torch.Tensor:
        """World pose ``[..., 4, 4]`` of the URDF root for configurations ``q``."""
        t, omega, _ = self.split_q(q)
        return make_transform(axis_angle_to_matrix(omega), t)

    def link_poses(self, q: torch.Tensor) -> torch.Tensor:
        """World poses ``[..., L, 4, 4]`` of all links for ``q[..., dof]``."""
        lead = q.shape[:-1]
        q = q.reshape(-1, self.dof)
        poses = self.kinematics(self.split_q(q)[2], self.wrist_transform(q))
        return poses.reshape(*lead, len(self.link_names), 4, 4)

    def link_poses_from_theta(self, theta: torch.Tensor, wrist_T: torch.Tensor | None = None) -> torch.Tensor:
        """Link poses ``[B, L, 4, 4]`` for joint angles ``theta[B, N]`` (wrist frame if no ``wrist_T``)."""
        return self.kinematics(theta, wrist_T)

    # ------------------------------------------------------------------ world-frame features
    @staticmethod
    def _to_world(poses: torch.Tensor, link_idx: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """Points ``local[K, ..., 3]`` on links ``link_idx[K]`` -> ``[B, K, ..., 3]``."""
        T = poses[:, link_idx]  # [B, K, 4, 4]
        flat = local.reshape(local.shape[0], -1, 3)
        out = torch.einsum("bkij,kmj->bkmi", T[..., :3, :3], flat) + T[:, :, None, :3, 3]
        return out.reshape(poses.shape[0], *local.shape)

    @staticmethod
    def _rotate(poses: torch.Tensor, link_idx: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        """Directions ``local[K, ..., 3]`` on links ``link_idx[K]`` -> ``[B, K, ..., 3]``."""
        R = poses[:, link_idx, :3, :3]
        flat = local.reshape(local.shape[0], -1, 3)
        return torch.einsum("bkij,kmj->bkmi", R, flat).reshape(poses.shape[0], *local.shape)

    def _pad_select(self, pads: torch.Tensor | None) -> tuple[torch.Tensor, slice | torch.Tensor]:
        if pads is None:
            return self.pad_link_index, slice(None)
        return self.pad_link_index[pads], pads

    def pad_points_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Pad samples ``[B, F, S, 3]`` (check ``pad_valid``) for link poses ``[B, L, 4, 4]``.

        ``pads`` (long ``[F']``) restricts the output to a subset of pads, e.g. the pads
        with an active anchor, which keeps memory at ``B x F' x S``.
        """
        links, sel = self._pad_select(pads)
        return self._to_world(poses, links, self.pad_points_local[sel])

    def pad_normals_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Outward pad normals ``[B, F, S, 3]`` (optionally a subset ``pads``)."""
        links, sel = self._pad_select(pads)
        return self._rotate(poses, links, self.pad_normals_local[sel])

    def centerline_point_local(self, u: torch.Tensor, pads: torch.Tensor) -> torch.Tensor:
        """``psi_f`` of Eq. 2 in the link frame: ``[K, 3]`` for fractions ``u[K]`` on pads ``pads[K]``.

        Piecewise-linear interpolation of the palmar centerline polyline at the fractional
        position ``u`` (clipped to [0, 1]) between the link's proximal joint and distal end.
        """
        n = self.centerline_nodes_local.shape[1]
        x = u.to(self.dtype).clamp(0.0, 1.0) * (n - 1)
        i0 = x.floor().long().clamp(max=n - 2)
        w = (x - i0.to(x.dtype))[..., None]
        nodes = self.centerline_nodes_local[pads]  # [K, n, 3]
        lo = nodes.gather(1, i0[:, None, None].expand(-1, 1, 3)).squeeze(1)
        hi = nodes.gather(1, (i0 + 1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return lo + w * (hi - lo)

    def centerline_point_world(self, poses: torch.Tensor, u: torch.Tensor, pads: torch.Tensor) -> torch.Tensor:
        """``T_f(q) psi_f`` of Eq. 2: ``[B, K, 3]`` for ``u[K]`` on pads ``pads[K]``."""
        return self._to_world(poses, self.pad_link_index[pads], self.centerline_point_local(u, pads))

    def long_axis_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Unit long axes ``[B, F, 3]`` (e_l of Eq. 10)."""
        links, sel = self._pad_select(pads)
        return self._rotate(poses, links, self.long_axis_local[sel])

    def palmar_dir_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Unit palmar directions ``[B, F, 3]``."""
        links, sel = self._pad_select(pads)
        return self._rotate(poses, links, self.palmar_dir_local[sel])

    def apex_world(self, poses: torch.Tensor) -> torch.Tensor:
        """Fingertip pad apexes ``a_i`` ``[B, 5, 3]`` (Eqs. 9, 10)."""
        return self._to_world(poses, self.tip_link_index, self.apex_local)

    def belly_world(self, poses: torch.Tensor) -> torch.Tensor:
        """Fingertip belly axes ``b_i`` ``[B, 5, 3]`` (Eq. 10)."""
        return self._rotate(poses, self.tip_link_index, self.belly_local)

    def hand_surface_world(self, poses: torch.Tensor) -> torch.Tensor:
        """Whole-hand collision samples ``[B, Ns, 3]`` (delta_s of Eq. 12, Eq. 18)."""
        parts = [
            transform_points(poses[:, link], self.hand_surface_local[s:e]) for link, s, e in self._surface_runs
        ]
        return torch.cat(parts, dim=1)

    def capsules_world(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Capsule segment endpoints ``(p0[B, C, 3], p1[B, C, 3])``."""
        ends = self._to_world(poses, self.capsule_link_index, torch.stack((self.capsule_p0, self.capsule_p1), dim=1))
        return ends[:, :, 0], ends[:, :, 1]

    # ------------------------------------------------------------------ collision
    def self_collision_gaps(self, poses: torch.Tensor) -> torch.Tensor:
        """Capsule-capsule gaps ``h_ij`` ``[B, P]`` of all finger pairs (Eq. 12, meters).

        ``h_ij`` is the minimum over the capsules of fingers ``i`` and ``j`` of the segment
        distance minus both radii (negative when overlapping); pairs follow ``finger_pairs``.
        ASSUMPTION: the paper gives one gap per finger pair; we take the minimum over the
        3 x 3 capsule pairs of the two fingers.
        """
        p0, p1 = self.capsules_world(poses)
        ci, cj = self.self_pairs[:, 0], self.self_pairs[:, 1]
        gaps = segment_segment_distance(p0[:, ci], p1[:, ci], p0[:, cj], p1[:, cj])
        gaps = gaps - self.capsule_radius[ci] - self.capsule_radius[cj]
        out = gaps.new_full((poses.shape[0], len(self.finger_pairs)), float("inf"))
        return out.scatter_reduce(1, self.self_pair_id.expand_as(gaps), gaps, reduce="amin")

    def palm_finger_gaps(self, poses: torch.Tensor, exact_within: float = 0.01) -> torch.Tensor:
        """Gap ``[B, Cp]`` between the palm hull and each tested link (App. D hard test).

        The gap of a link is the minimum signed palm-hull distance over its hand-surface
        samples (negative = penetration). Gaps below ``exact_within`` (meters) are exact (at
        the sample resolution); larger gaps may be reported as a lower bound that is itself
        ``>= exact_within``, so ``gap < m`` is decided exactly for any margin
        ``m <= exact_within``.

        Cost is kept low in three stages. (i) The hull's plane bound ``L`` is 1-Lipschitz and
        ``L <= d``, so ``min_j L(a_j) - r`` over the link's axis points ``a_j`` (cover radius
        ``r``, ``palm_test_cover_radius``) bounds the link's gap from below; links whose
        bound is already ``>= exact_within`` stop here. (ii) For the others, the sample
        ``s0 = argmin L(s)`` gives ``U = d(s0)``, an upper bound of the link's minimum.
        (iii) Only samples with ``L(s) < min(U, exact_within)`` can still lower it and get
        the exact (per-triangle) distance.
        """
        rel = invert_transform(poses[:, self.palm_link_index])[:, None] @ poses[:, self.palm_test_link_index]
        axis = transform_points(rel, self.palm_test_axis_local)  # [B, Cp, J, 3] in the palm frame
        gaps = self.palm_hull.lower_bound(axis).amin(dim=-1) - self.palm_test_cover_radius
        near = torch.nonzero(gaps < exact_within, as_tuple=True)
        if near[0].numel() == 0:
            return gaps
        pts = transform_points(rel[near], self.palm_test_points_local[near[1]])  # [M, St, 3]
        bound = self.palm_hull.lower_bound(pts)  # [M, St]
        x0 = pts.gather(1, bound.argmin(dim=-1)[:, None, None].expand(-1, 1, 3)).squeeze(1)
        upper = self.palm_hull.signed_distance(x0, exact_within=exact_within)  # [M]
        refine = (bound < upper[:, None]) & (bound < exact_within)
        if refine.any():
            bound = bound.masked_scatter(refine, self.palm_hull.signed_distance(pts[refine], exact_within=exact_within))
        return gaps.index_put(near, torch.minimum(upper, bound.amin(dim=-1)))

    # ------------------------------------------------------------------ anchors
    def merge_region_anchors(
        self,
        region_names: Sequence[str],
        c: np.ndarray,
        d: np.ndarray,
        force: np.ndarray,
        active: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Merge per-region anchors into one anchor per pad and frame (Sec. 3.1, App. D).

        Args:
            region_names: ``[R]`` names of the region axis of the inputs.
            c, d: ``[T, R, 3]`` centres of pressure and unit push directions.
            force: ``[T, R]`` forces (N); active: ``[T, R]`` bool.

        Returns:
            ``(c[T, F, 3], d[T, F, 3], force[T, F], active[T, F])`` on the pad axis
            (``pad_links``). Regions mapped to no link are dropped. Simultaneous anchors on one
            pad are merged into their force-weighted centroid (App. D). ASSUMPTION: the merged
            direction is the normalized force-weighted mean direction, the merged force the
            sum of forces, and zero total force falls back to equal weights. Inactive pads
            get zeros.
        """
        F = len(self.pad_links)
        to_pad = np.asarray([-1 if self.region_pad_index.get(r) is None else self.region_pad_index[r] for r in region_names])
        keep = to_pad >= 0
        onehot = np.zeros((len(region_names), F))  # [R, F] region -> pad
        onehot[np.flatnonzero(keep), to_pad[keep]] = 1.0
        act = np.asarray(active, dtype=bool) & keep[None]
        f_act = np.where(act, force, 0.0)
        pad_force = f_act @ onehot  # [T, F]
        pad_active = (act.astype(float) @ onehot) > 0
        # Force weights; equal weights for the active regions of a pad with zero total force.
        w = np.where(pad_force @ onehot.T > 0, f_act, act.astype(float))  # [T, R]
        w_pad = np.where(pad_active, w @ onehot, 1.0)[..., None]
        c_pad = np.einsum("tr,rf,trk->tfk", w, onehot, c) / w_pad
        d_sum = np.einsum("tr,rf,trk->tfk", w, onehot, d)
        d_norm = np.linalg.norm(d_sum, axis=-1, keepdims=True)
        d_pad = d_sum / np.where(d_norm > 0, d_norm, 1.0)
        mask = pad_active[..., None]
        return np.where(mask, c_pad, 0.0), np.where(mask, d_pad, 0.0), pad_force, pad_active

    # ------------------------------------------------------------------ palm frame
    def rest_palm_frame(self) -> torch.Tensor:
        """``W^R`` of Eq. 7: palm frame ``[3, 3]`` from the rest hand centre and knuckles."""
        return palm_frame_from_keypoints(*self.palm_keypoints_rest.unbind(0))


__all__ = ["Capsule", "RobotHand"]
