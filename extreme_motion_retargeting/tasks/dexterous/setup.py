"""Per-clip setup of the contact-anchored retargeting, independent of the per-frame minimizer."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from extreme_motion_retargeting.geometry.rotations import axis_angle_nearest
from extreme_motion_retargeting.human.regions import FINGER_REGIONS, region_index
from extreme_motion_retargeting.paths import REPO_ROOT
from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
from extreme_motion_retargeting.tasks.dexterous.costs import fused_region_fractions, pad_fractions, region_fractions
from extreme_motion_retargeting.tasks.dexterous.init import GeometricInitializer
from extreme_motion_retargeting.tasks.dexterous.thumb_map import ThumbAffineMap


class DexterousSetup:
    """Initializer, pad anchors and sequential-state helpers of one robot hand and config."""

    def __init__(
        self, robot: Any, config: SolverConfig | None = None, initializer: GeometricInitializer | None = None
    ) -> None:
        self.config, self.device = config or SolverConfig(), torch.device("cpu")
        self.robot = copy.deepcopy(robot).to(self.device) if robot.device != self.device else robot
        self._initializer, self.style_regions = initializer, [region_index(r) for r in FINGER_REGIONS]

    @property
    def initializer(self) -> GeometricInitializer:
        """App. C initializer with the config's Eq. 8 thumb map."""
        if self._initializer is None:
            p = None if self.config.init_thumb_map is None else Path(self.config.init_thumb_map)
            kw = {} if p is None else {"thumb_map": ThumbAffineMap.load(p if p.is_absolute() else REPO_ROOT / p)}
            self._initializer = GeometricInitializer(self.robot, **kw)
        return self._initializer

    def feasible_box(self, q_prev: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Feasible set Q of Eq. 1: joint limits, plus the velocity caps around ``q^-``."""
        r = self.robot
        inf = torch.full((6,), float("inf"), dtype=r.dtype, device=r.device)
        lo, hi = torch.cat((-inf, r.q_lower)), torch.cat((inf, r.q_upper))
        if q_prev is not None:
            qp = torch.as_tensor(q_prev, dtype=r.dtype, device=r.device)
            cap = torch.cat(
                (
                    torch.full((3,), self.config.vel_cap_t_m, dtype=r.dtype, device=r.device),
                    torch.full((3,), float("inf"), dtype=r.dtype, device=r.device),
                    torch.full((r.n_joints,), self.config.vel_cap_theta_rad, dtype=r.dtype, device=r.device),
                )
            )
            lo = torch.maximum(lo, qp - cap)
            hi = torch.maximum(torch.minimum(hi, qp + cap), lo)
        return lo, hi

    def warm_start(self, q_prev: np.ndarray | None, q_init: np.ndarray) -> np.ndarray:
        """``qbar^(0)`` (App. D): ``1/2 q^- + 1/2 q^init``, ``q^init`` on the first frame."""
        qi = np.asarray(q_init, np.float64).copy()
        if q_prev is None:
            return qi
        qi[3:6] = axis_angle_nearest(torch.as_tensor(qi[3:6]), torch.as_tensor(q_prev[3:6])).numpy()
        return self.config.warm_start_prev * np.asarray(q_prev, np.float64) + (1.0 - self.config.warm_start_prev) * qi

    def pad_anchors(self, hand: Any, anchors: Any) -> dict[str, np.ndarray]:
        """Merged pad anchors ``c, d [T, F, 3]``, ``force``, ``active`` ``[T, F]`` and ``u [T, F]``."""
        names, c, F_reg, act = (
            list(anchors.region_names),
            np.asarray(anchors.c, np.float64),
            np.asarray(anchors.F, np.float64),
            np.asarray(anchors.active, bool),
        )
        pc, pd, pf, pa = self.robot.merge_region_anchors(names, c, np.asarray(anchors.d, np.float64), F_reg, act)
        u_reg = region_fractions(c, hand.keypoints, names)
        if any(spec.segments == FUSED_SEGMENTS for spec in self.robot.config.fingers.values()):
            u_reg = fused_region_fractions(self.robot, u_reg, hand.keypoints, names)
        return {"c": pc, "d": pd, "force": pf, "active": pa, "u": pad_fractions(self.robot, names, u_reg, F_reg, act)}


def robot_contact_anchors(
    robot: Any,
    q: np.ndarray,
    contacts: dict[str, int | None],
    *,
    force: dict[str, float] | float = 2.0,
    active: np.ndarray | None = None,
    fps: float = 30.0,
) -> Any:
    """Anchors lying exactly on the robot's own pads at ``q[T, dof]`` (self-retargeting tests)."""
    from extreme_motion_retargeting.contact.anchors import ContactAnchors

    q_t = torch.as_tensor(np.asarray(q), dtype=robot.dtype, device=robot.device).reshape(-1, robot.dof)
    with torch.no_grad():
        poses = robot.link_poses(q_t)
    names, T, R = list(contacts), q_t.shape[0], len(contacts)
    c, d = np.zeros((T, R, 3)), np.zeros((T, R, 3))
    for k, region in enumerate(names):
        f, j = robot.region_pad_index[region], contacts[region]
        pf = torch.as_tensor([f], device=robot.device)
        if j is None:
            valid = (robot.pad_valid[f] & robot.pad_palmar_mask[f]).cpu().numpy()
            pts = robot.pad_points_local[f].detach().cpu().double().numpy()
            psi = (
                robot.centerline_point_local(torch.as_tensor([0.6], dtype=robot.dtype, device=robot.device), pf)[0]
                .detach()
                .cpu()
                .double()
                .numpy()
            )
            j = int(np.where(valid, np.linalg.norm(pts - psi, axis=-1), np.inf).argmin())
        c[:, k] = robot.pad_points_world(poses, pf)[:, 0, j].detach().cpu().double().numpy()
        d[:, k] = robot.pad_normals_world(poses, pf)[:, 0, j].detach().cpu().double().numpy()
    Fv = np.asarray([force if np.isscalar(force) else force[r] for r in names], np.float64)
    act = np.ones((T, R), bool) if active is None else np.asarray(active, bool)
    return ContactAnchors(region_names=names, c=c, d=d, F=np.broadcast_to(Fv, (T, R)) * act, active=act, fps=fps)


__all__ = ["DexterousSetup", "robot_contact_anchors"]
