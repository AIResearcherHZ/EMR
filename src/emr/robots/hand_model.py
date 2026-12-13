"""Batched robot hand model used by the costs, the solvers' setup and the metrics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from emr.geometry.convex_sdf import ConvexHullSDF
from emr.geometry.rotations import (
    axis_angle_to_matrix,
    invert_transform,
    make_transform,
    palm_frame_from_keypoints,
    transform_points,
)
from emr.geometry.segments import segment_segment_distance
from emr.robots.config import FINGERS, RobotConfig, resolve_config_path
from emr.robots.pad_geometry import HandGeometry, finger_pairs, load_or_derive_hand_geometry
from emr.robots.urdf_fk import KinematicTree, aa_to_matrix_np

_PALM_TEST_AXIS_POINTS = 5


class Capsule(NamedTuple):
    """A capsule rigidly attached to ``link`` (link-frame segment, radius in meters)."""

    link: str
    p0_local: np.ndarray
    p1_local: np.ndarray
    radius: float


class RobotHand(torch.nn.Module):
    """Robot hand: kinematics, pads, apexes, capsules and collision samples."""

    q_lower: torch.Tensor
    q_upper: torch.Tensor
    pad_link_index: torch.Tensor
    pad_points_local: torch.Tensor
    pad_normals_local: torch.Tensor
    pad_valid: torch.Tensor
    pad_palmar_mask: torch.Tensor
    pad_tactile_mask: torch.Tensor
    palmar_dir_local: torch.Tensor
    long_axis_local: torch.Tensor
    centerline_nodes_local: torch.Tensor
    centerline_local: torch.Tensor
    tip_link_index: torch.Tensor
    tip_pad_index: torch.Tensor
    apex_local: torch.Tensor
    belly_local: torch.Tensor
    capsule_link_index: torch.Tensor
    capsule_p0: torch.Tensor
    capsule_p1: torch.Tensor
    capsule_radius: torch.Tensor
    capsule_finger: torch.Tensor
    self_pairs: torch.Tensor
    self_pair_id: torch.Tensor
    palm_test_capsules: torch.Tensor
    palm_test_link_index: torch.Tensor
    palm_test_points_local: torch.Tensor
    palm_test_axis_local: torch.Tensor
    palm_test_cover_radius: torch.Tensor
    hand_surface_local: torch.Tensor
    hand_surface_normals_local: torch.Tensor
    hand_surface_link_index: torch.Tensor
    palm_keypoints_rest: torch.Tensor

    def __init__(
        self, config: RobotConfig, kinematics: KinematicTree, geometry: HandGeometry, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        q_lo_np, q_hi_np = kinematics.lower.double().numpy(), kinematics.upper.double().numpy()
        self.config, self.kinematics, self.geometry, self.name = config, kinematics.to(dtype), geometry, config.name
        self.link_names, self.link_index = list(kinematics.link_names), dict(kinematics.link_index)
        self.joint_names, self.joint_index = list(kinematics.joint_names), dict(kinematics.joint_index)
        self.n_joints, self.dof, self.finger_names = len(self.joint_names), 6 + len(self.joint_names), FINGERS
        self.semantic_map: dict[str, str | None] = dict(config.semantic_map)
        self.pad_links = list(geometry.pad_links)
        self.pad_index = {link: f for f, link in enumerate(self.pad_links)}
        self.region_pad_index: dict[str, int | None] = {
            r: (None if link is None else self.pad_index[link]) for r, link in self.semantic_map.items()
        }
        self.pad_regions: dict[int, list[str]] = {
            f: [r for r, pf in self.region_pad_index.items() if pf == f] for f in range(len(self.pad_links))
        }
        self.abduction_sign = {
            f: float(geometry.abduction_sign[i]) for i, f in enumerate(FINGERS) if geometry.abduction_sign[i] != 0
        }
        self.finger_pairs = [(FINGERS[a], FINGERS[b]) for a, b in finger_pairs()]
        self.joint_coupling = {
            j.name: (
                (self.joint_index[j.coupling[0]], tuple(j.coupling[1]))
                if j.coupling is not None
                else (
                    (self.joint_index[j.mimic[0]], (float(j.mimic[2]), float(j.mimic[1])))
                    if j.mimic is not None
                    else (self.joint_index[j.name], (0.0, 1.0))
                )
            )
            for j in kinematics.joints
            if j.type != "fixed"
        }
        self.flexion_joint_index = {
            f: [self.joint_coupling[j][0] for j in c.flexion_joints] for f, c in config.fingers.items()
        }
        self.abduction_joint_index = {
            f: [self.joint_coupling[j][0] for j in c.abduction_joints] for f, c in config.fingers.items()
        }
        self.finger_joint_index = {
            f: list(dict.fromkeys(self.joint_coupling[j][0] for j in c.joints)) for f, c in config.fingers.items()
        }
        self.capsules = [
            Capsule(l, p0, p1, float(r))
            for l, p0, p1, r in zip(
                geometry.capsule_links, geometry.capsule_p0, geometry.capsule_p1, geometry.capsule_radius, strict=True
            )
        ]
        self.capsule_fingers, self.capsule_segments = (
            [FINGERS[int(i)] for i in geometry.capsule_finger],
            list(geometry.capsule_segment),
        )
        self.palm_hull = ConvexHullSDF(geometry.palm_hull_points, exact_outside=True)
        if config.palm_hull_max_planes:
            self.palm_hull = self.palm_hull.outer_approximation(int(config.palm_hull_max_planes))
        self.palm_link_index = self.link_index[config.palm_link]
        palm_caps = [
            c
            for c, seg in enumerate(self.capsule_segments)
            if seg in config.palm_test_segments and self.capsules[c].link not in config.palm_test_exclude
        ]
        self.palm_finger_pairs = [(config.palm_link, self.capsules[c].link) for c in palm_caps]
        surface_owner = np.asarray(geometry.surface_links)[geometry.surface_link]
        test_pts = [geometry.surface_points[surface_owner == self.capsules[c].link] for c in palm_caps]
        if any(len(t) == 0 for t in test_pts):
            raise ValueError("a link of the palm-finger test has no hand-surface samples")
        w_tp = max(len(t) for t in test_pts)
        test_pts_arr = np.stack([np.concatenate((t, np.repeat(t[:1], w_tp - len(t), axis=0))) for t in test_pts])
        p0, p1 = geometry.capsule_p0[palm_caps, None], geometry.capsule_p1[palm_caps, None]
        test_axis = p0 + np.linspace(0.0, 1.0, _PALM_TEST_AXIS_POINTS)[None, :, None] * (p1 - p0)
        test_cover = np.linalg.norm(test_pts_arr[:, :, None] - test_axis[:, None], axis=-1).min(-1).max(-1)

        distal = [config.fingers[f].segment_links["distal"] for f in FINGERS]
        cap_links_idx, tip_links_idx = (
            np.asarray([self.link_index[l] for l in geometry.capsule_links], np.int64),
            np.asarray([self.link_index[l] for l in distal], np.int64),
        )
        self._q_lo_np, self._q_hi_np, self._cap_link_np, self._tip_link_np = (
            q_lo_np,
            q_hi_np,
            cap_links_idx,
            tip_links_idx,
        )
        self._cap_p0_np, self._cap_p1_np, self._cap_rad_np = (
            np.asarray(geometry.capsule_p0, np.float64),
            np.asarray(geometry.capsule_p1, np.float64),
            np.asarray(geometry.capsule_radius, np.float64),
        )
        self._apex_np, self._belly_np, self._centerline_np = (
            np.asarray(geometry.apex, np.float64),
            np.asarray(geometry.belly, np.float64),
            np.asarray(geometry.centerline, np.float64),
        )

        groups = [
            [
                (ci, cj)
                for ci in np.flatnonzero(geometry.capsule_finger == a)
                for cj in np.flatnonzero(geometry.capsule_finger == b)
            ]
            for a, b in finger_pairs()
        ]
        w_g = max(len(g) for g in groups)
        pairs, pair_id = (
            [pair for g in groups for pair in g + g[:1] * (w_g - len(g))],
            [k_g for k_g in range(len(groups)) for _ in range(w_g)],
        )
        surface_link = np.asarray([self.link_index[l] for l in geometry.surface_links])[geometry.surface_link]
        for bname, val, is_int in (
            ("q_lower", q_lo_np, False),
            ("q_upper", q_hi_np, False),
            ("pad_link_index", [self.link_index[l] for l in self.pad_links], True),
            ("pad_points_local", geometry.pad_points, False),
            ("pad_normals_local", geometry.pad_normals, False),
            ("pad_valid", geometry.pad_valid, False),
            ("pad_palmar_mask", geometry.pad_palmar, False),
            ("pad_tactile_mask", geometry.pad_tactile, False),
            ("palmar_dir_local", geometry.palmar_dir, False),
            ("long_axis_local", geometry.long_axis, False),
            ("centerline_nodes_local", geometry.centerline, False),
            ("centerline_local", geometry.centerline[:, [0, -1]], False),
            ("tip_link_index", tip_links_idx, True),
            ("tip_pad_index", [self.pad_index[l] for l in distal], True),
            ("apex_local", geometry.apex, False),
            ("belly_local", geometry.belly, False),
            ("capsule_link_index", cap_links_idx, True),
            ("capsule_p0", geometry.capsule_p0, False),
            ("capsule_p1", geometry.capsule_p1, False),
            ("capsule_radius", geometry.capsule_radius, False),
            ("capsule_finger", geometry.capsule_finger, True),
            ("self_pairs", np.asarray(pairs).reshape(-1, 2), True),
            ("self_pair_id", pair_id, True),
            ("palm_test_capsules", palm_caps, True),
            ("palm_test_link_index", [self.link_index[self.capsules[c].link] for c in palm_caps], True),
            ("palm_test_points_local", test_pts_arr, False),
            ("palm_test_axis_local", test_axis, False),
            ("palm_test_cover_radius", test_cover, False),
            ("hand_surface_local", geometry.surface_points, False),
            ("hand_surface_normals_local", geometry.surface_normals, False),
            ("hand_surface_link_index", surface_link, True),
            ("palm_keypoints_rest", geometry.palm_keypoints, False),
        ):
            t = torch.as_tensor(np.asarray(val))
            self.register_buffer(bname, t.long() if is_int else (t if t.dtype == torch.bool else t.to(dtype)))
        bounds = np.flatnonzero(np.diff(geometry.surface_link)) + 1
        self._surface_runs = [
            (int(surface_link[s]), int(s), int(e))
            for s, e in zip(np.r_[0, bounds], np.r_[bounds, len(geometry.surface_link)], strict=True)
        ]

    @classmethod
    def from_config(
        cls,
        config: str | Path = "sharpa_wave",
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
        cache_dir: Path | None = None,
        rebuild: bool = False,
    ) -> RobotHand:
        """Build from ``configs/<name>.json`` (or a JSON path); geometry is cached."""
        cfg = RobotConfig.load(resolve_config_path(config))
        tree = KinematicTree.from_urdf(cfg.urdf_path, dtype=torch.float64, coupling=cfg.joint_coupling)
        geometry = load_or_derive_hand_geometry(cfg, tree, cache_dir=cache_dir, rebuild=rebuild)
        hand = cls(cfg, tree, geometry, dtype=dtype)
        return hand.to(device) if device is not None else hand

    @property
    def device(self) -> torch.device:
        return self.q_lower.device

    @property
    def dtype(self) -> torch.dtype:
        return self.q_lower.dtype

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
        qf = q.reshape(-1, self.dof)
        return self.kinematics(qf[:, 6:], self.wrist_transform(qf)).reshape(*q.shape[:-1], len(self.link_names), 4, 4)

    def link_poses_from_theta(self, theta: torch.Tensor, wrist_T: torch.Tensor | None = None) -> torch.Tensor:
        """Link poses ``[B, L, 4, 4]`` for joint angles ``theta[B, N]`` (wrist frame if no ``wrist_T``)."""
        return self.kinematics(theta, wrist_T)

    def link_poses_from_theta_np(self, theta: np.ndarray, wrist_T: np.ndarray | None = None) -> np.ndarray:
        """NumPy :meth:`link_poses` from the joint angles ``theta`` and an optional wrist transform (float64)."""
        return self.kinematics.forward_numpy(theta, wrist_T)

    def link_poses_np(self, q: np.ndarray) -> np.ndarray:
        """NumPy :meth:`link_poses` of full configurations ``q`` (wrist position, axis-angle, joints; float64)."""
        q = np.asarray(q, np.float64)
        qf = q.reshape(-1, self.dof)
        wrist = np.zeros((len(qf), 4, 4), np.float64)
        wrist[:, :3, :3], wrist[:, :3, 3], wrist[:, 3, 3] = aa_to_matrix_np(qf[:, 3:6]), qf[:, :3], 1.0
        return self.kinematics.forward_numpy(qf[:, 6:], wrist).reshape(*q.shape[:-1], len(self.link_names), 4, 4)

    def capsules_world_np(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World end points ``(p0, p1)`` of the collision capsules at ``q`` (NumPy, float64)."""
        T = self.link_poses_np(q)[..., self._cap_link_np, :, :]
        return np.einsum("...cij,cj->...ci", T[..., :3, :3], self._cap_p0_np) + T[..., :3, 3], np.einsum(
            "...cij,cj->...ci", T[..., :3, :3], self._cap_p1_np
        ) + T[..., :3, 3]

    @staticmethod
    def _to_world(poses: torch.Tensor, link_idx: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        T = poses[:, link_idx]
        return (
            torch.einsum("bkij,kmj->bkmi", T[..., :3, :3], local.reshape(local.shape[0], -1, 3)) + T[:, :, None, :3, 3]
        ).reshape(poses.shape[0], *local.shape)

    @staticmethod
    def _rotate(poses: torch.Tensor, link_idx: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bkij,kmj->bkmi", poses[:, link_idx, :3, :3], local.reshape(local.shape[0], -1, 3)).reshape(
            poses.shape[0], *local.shape
        )

    def _pad_select(self, pads: torch.Tensor | None) -> tuple[torch.Tensor, slice | torch.Tensor]:
        return (self.pad_link_index, slice(None)) if pads is None else (self.pad_link_index[pads], pads)

    def pad_points_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Pad samples ``[B, F, S, 3]`` (check ``pad_valid``) for link poses ``[B, L, 4, 4]``."""
        links, sel = self._pad_select(pads)
        return self._to_world(poses, links, self.pad_points_local[sel])

    def pad_normals_world(self, poses: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """Outward pad normals ``[B, F, S, 3]`` (optionally a subset ``pads``)."""
        links, sel = self._pad_select(pads)
        return self._rotate(poses, links, self.pad_normals_local[sel])

    def centerline_point_local(self, u: torch.Tensor, pads: torch.Tensor) -> torch.Tensor:
        """``psi_f`` of Eq. 2 in the link frame: ``[K, 3]`` for fractions ``u[K]`` on pads ``pads[K]``."""
        n = self.centerline_nodes_local.shape[1]
        x = u.to(self.dtype).clamp(0.0, 1.0) * (n - 1)
        i0, nodes = x.floor().long().clamp(max=n - 2), self.centerline_nodes_local[pads]
        lo = nodes.gather(1, i0[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return lo + (x - i0.to(x.dtype))[..., None] * (
            nodes.gather(1, (i0 + 1)[:, None, None].expand(-1, 1, 3)).squeeze(1) - lo
        )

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
        return torch.cat(
            [transform_points(poses[:, link], self.hand_surface_local[s:e]) for link, s, e in self._surface_runs], dim=1
        )

    def capsules_world(self, poses: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Capsule segment endpoints ``(p0[B, C, 3], p1[B, C, 3])``."""
        ends = self._to_world(poses, self.capsule_link_index, torch.stack((self.capsule_p0, self.capsule_p1), dim=1))
        return ends[:, :, 0], ends[:, :, 1]

    def self_collision_gaps(self, poses: torch.Tensor) -> torch.Tensor:
        """Capsule-capsule gaps ``h_ij`` ``[B, P]`` of all finger pairs (Eq. 12, meters)."""
        p0, p1 = self.capsules_world(poses)
        ci, cj = self.self_pairs[:, 0], self.self_pairs[:, 1]
        gaps = (
            segment_segment_distance(p0[:, ci], p1[:, ci], p0[:, cj], p1[:, cj])
            - self.capsule_radius[ci]
            - self.capsule_radius[cj]
        )
        return gaps.new_full((poses.shape[0], len(self.finger_pairs)), float("inf")).scatter_reduce(
            1, self.self_pair_id.expand_as(gaps), gaps, reduce="amin"
        )

    def palm_finger_gaps(self, poses: torch.Tensor, exact_within: float = 0.01) -> torch.Tensor:
        """Gap ``[B, Cp]`` between the palm hull and each tested link (App. D hard test)."""
        rel = invert_transform(poses[:, self.palm_link_index])[:, None] @ poses[:, self.palm_test_link_index]
        gaps = (
            self.palm_hull.lower_bound(transform_points(rel, self.palm_test_axis_local)).amin(dim=-1)
            - self.palm_test_cover_radius
        )
        near = torch.nonzero(gaps < exact_within, as_tuple=True)
        if near[0].numel() == 0:
            return gaps
        pts = transform_points(rel[near], self.palm_test_points_local[near[1]])
        bound = self.palm_hull.lower_bound(pts)
        upper = self.palm_hull.signed_distance(
            pts.gather(1, bound.argmin(dim=-1)[:, None, None].expand(-1, 1, 3)).squeeze(1), exact_within=exact_within
        )
        refine = (bound < upper[:, None]) & (bound < exact_within)
        if refine.any():
            bound = bound.masked_scatter(refine, self.palm_hull.signed_distance(pts[refine], exact_within=exact_within))
        return gaps.index_put(near, torch.minimum(upper, bound.amin(dim=-1)))

    def merge_region_anchors(
        self, region_names: Sequence[str], c: np.ndarray, d: np.ndarray, force: np.ndarray, active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Merge per-region anchors into one anchor per pad and frame (Sec. 3.1, App. D)."""
        to_pad = np.asarray(
            [-1 if self.region_pad_index.get(r) is None else self.region_pad_index[r] for r in region_names]
        )
        keep, onehot = to_pad >= 0, np.zeros((len(region_names), len(self.pad_links)))
        onehot[np.flatnonzero(keep), to_pad[keep]] = 1.0
        act = np.asarray(active, bool) & keep[None]
        f_act = np.where(act, force, 0.0)
        pad_force, pad_active = f_act @ onehot, (act.astype(float) @ onehot) > 0
        w = np.where(pad_force @ onehot.T > 0, f_act, act.astype(float))
        w_pad = np.where(pad_active, w @ onehot, 1.0)[..., None]
        d_sum = np.einsum("tr,rf,trk->tfk", w, onehot, d)
        d_norm = np.linalg.norm(d_sum, axis=-1, keepdims=True)
        mask = pad_active[..., None]
        return (
            np.where(mask, np.einsum("tr,rf,trk->tfk", w, onehot, c) / w_pad, 0.0),
            np.where(mask, d_sum / np.where(d_norm > 0, d_norm, 1.0), 0.0),
            pad_force,
            pad_active,
        )

    def rest_palm_frame(self) -> torch.Tensor:
        """``W^R`` of Eq. 7: palm frame ``[3, 3]`` from the rest hand centre and knuckles."""
        return palm_frame_from_keypoints(*self.palm_keypoints_rest.unbind(0))


__all__ = ["Capsule", "RobotHand"]
