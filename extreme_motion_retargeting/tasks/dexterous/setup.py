"""Per-clip setup of the contact-anchored retargeting, independent of the per-frame minimizer.

:class:`DexterousSetup` holds what the solver of the objective (CARD's Eq. 1) needs before the
per-frame minimization: the App. C geometric initializer (with its Eq. 8 thumb map), the merged
pad anchors with the Eq. 2 fractions, the style regions, and the reference form of the sequential
state (feasible box: joint limits and velocity caps around ``q^-``; warm start
``1/2 q^- + 1/2 q^init``). :class:`extreme_motion_retargeting.tasks.dexterous.FraxRetargeter`
builds its frame targets from it. :func:`robot_contact_anchors` makes anchors on the robot's own
pads (self-retargeting tests).
"""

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
    """Initializer, pad anchors and sequential-state helpers of one robot hand and config.

    Args:
        robot: :class:`extreme_motion_retargeting.robots.RobotHand`. If it is not on the CPU, a
            CPU copy is used (the caller's model is left untouched).
        config: :class:`SolverConfig` (default: Tab. 5).
        initializer: optional prebuilt :class:`GeometricInitializer` (default: built from
            ``config`` on first use).
    """

    def __init__(self, robot: Any, config: SolverConfig | None = None,
                 initializer: GeometricInitializer | None = None) -> None:
        self.config = config or SolverConfig()
        dev = torch.device("cpu")
        if robot.device != dev:
            robot = copy.deepcopy(robot).to(dev)
        self.robot = robot
        self.device = dev
        self._initializer = initializer
        self.style_regions = [region_index(r) for r in FINGER_REGIONS]

    # ------------------------------------------------------------------ initializer
    @property
    def initializer(self) -> GeometricInitializer:
        """App. C initializer with the config's Eq. 8 thumb map."""
        if self._initializer is None:
            kwargs: dict[str, Any] = {}
            if self.config.init_thumb_map is not None:
                path = Path(self.config.init_thumb_map)
                kwargs["thumb_map"] = ThumbAffineMap.load(path if path.is_absolute() else REPO_ROOT / path)
            self._initializer = GeometricInitializer(self.robot, **kwargs)
        return self._initializer

    # ------------------------------------------------------------------ helpers
    def feasible_box(self, q_prev: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Feasible set Q of Eq. 1: joint limits, plus the velocity caps around ``q^-``.

        The caps are per component (a box): ``|theta_k - theta^-_k| <= 0.25 rad`` and
        ``|t_k - t^-_k| <= 20 mm`` per axis; the wrist rotation has no cap (Tab. 5 lists none).
        The first frame has only the joint limits.
        """
        r = self.robot
        inf = torch.full((6,), float("inf"), dtype=r.dtype, device=r.device)
        lo = torch.cat((-inf, r.q_lower))
        hi = torch.cat((inf, r.q_upper))
        if q_prev is not None:
            qp = torch.as_tensor(q_prev, dtype=r.dtype, device=r.device)
            cap = torch.cat((
                torch.full((3,), self.config.vel_cap_t_m, dtype=r.dtype, device=r.device),
                torch.full((3,), float("inf"), dtype=r.dtype, device=r.device),
                torch.full((r.n_joints,), self.config.vel_cap_theta_rad, dtype=r.dtype, device=r.device),
            ))
            lo = torch.maximum(lo, qp - cap)
            hi = torch.minimum(hi, qp + cap)
            hi = torch.maximum(hi, lo)
        return lo, hi

    def warm_start(self, q_prev: np.ndarray | None, q_init: np.ndarray) -> np.ndarray:
        """``qbar^(0)`` (App. D): ``1/2 q^- + 1/2 q^init``, ``q^init`` on the first frame.

        ``omega^init`` is re-charted to the representative nearest ``omega^-`` before averaging.
        """
        if q_prev is None:
            return np.asarray(q_init, np.float64).copy()
        qi = np.asarray(q_init, np.float64).copy()
        qi[3:6] = axis_angle_nearest(torch.as_tensor(qi[3:6]), torch.as_tensor(q_prev[3:6])).numpy()
        a = self.config.warm_start_prev
        return a * np.asarray(q_prev, np.float64) + (1.0 - a) * qi

    def pad_anchors(self, hand: Any, anchors: Any) -> dict[str, np.ndarray]:
        """Merged pad anchors ``c, d [T, F, 3]``, ``force``, ``active`` ``[T, F]`` and ``u [T, F]``."""
        names = list(anchors.region_names)
        c = np.asarray(anchors.c, np.float64)
        F_reg = np.asarray(anchors.F, np.float64)
        act = np.asarray(anchors.active, bool)
        pc, pd, pf, pa = self.robot.merge_region_anchors(names, c, np.asarray(anchors.d, np.float64), F_reg, act)
        u_reg = region_fractions(c, hand.keypoints, names)  # Eq. 2 u_f
        if any(spec.segments == FUSED_SEGMENTS for spec in self.robot.config.fingers.values()):
            u_reg = fused_region_fractions(self.robot, u_reg, hand.keypoints, names)  # along the fused links
        u = pad_fractions(self.robot, names, u_reg, F_reg, act)
        return {"c": pc, "d": pd, "force": pf, "active": pa, "u": u}


def robot_contact_anchors(
    robot: Any,
    q: np.ndarray,
    contacts: dict[str, int | None],
    *,
    force: dict[str, float] | float = 2.0,
    active: np.ndarray | None = None,
    fps: float = 30.0,
) -> Any:
    """Anchors lying exactly on the robot's own pads at ``q[T, dof]`` (self-retargeting tests).

    Args:
        contacts: human region -> pad sample index on the region's robot pad (``None``: the
            valid palmar sample nearest the pad's centerline point at u = 0.6).
        force: per-region force (N) or one value for all.
        active: optional ``[T, R]`` activity (default: all listed regions active every frame).

    Returns:
        :class:`extreme_motion_retargeting.contact.ContactAnchors` over the listed regions with ``c`` = the pad
        sample in the world and ``d`` = its outward normal (the push into the object is along
        the pad normal, so the friction-cone term of Eq. 3 vanishes at ``q``).
    """
    from extreme_motion_retargeting.contact.anchors import ContactAnchors

    q_t = torch.as_tensor(np.asarray(q), dtype=robot.dtype, device=robot.device).reshape(-1, robot.dof)
    with torch.no_grad():
        poses = robot.link_poses(q_t)
    names = list(contacts)
    T, R = q_t.shape[0], len(names)
    c = np.zeros((T, R, 3))
    d = np.zeros((T, R, 3))
    for k, region in enumerate(names):
        f = robot.region_pad_index[region]
        j = contacts[region]
        if j is None:
            valid = (robot.pad_valid[f] & robot.pad_palmar_mask[f]).cpu().numpy()
            pts = robot.pad_points_local[f].detach().cpu().double().numpy()
            u = torch.as_tensor([0.6], dtype=robot.dtype, device=robot.device)
            psi = robot.centerline_point_local(u, torch.as_tensor([f], device=robot.device))[0]
            dist = np.linalg.norm(pts - psi.detach().cpu().double().numpy(), axis=-1)
            j = int(np.where(valid, dist, np.inf).argmin())
        pf = torch.as_tensor([f], device=robot.device)
        pw = robot.pad_points_world(poses, pf)[:, 0, j]
        nw = robot.pad_normals_world(poses, pf)[:, 0, j]
        c[:, k] = pw.detach().cpu().double().numpy()
        d[:, k] = nw.detach().cpu().double().numpy()
    Fv = np.asarray([force if np.isscalar(force) else force[r] for r in names], np.float64)
    act = np.ones((T, R), bool) if active is None else np.asarray(active, bool)
    return ContactAnchors(region_names=names, c=c, d=d, F=np.broadcast_to(Fv, (T, R)) * act, active=act, fps=fps)


__all__ = ["DexterousSetup", "robot_contact_anchors"]
