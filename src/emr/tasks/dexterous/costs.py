"""Cost groups of the per-frame objective (CARD's Eq. 1 = contact + style + smooth + collision)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from emr.geometry.rotations import axis_angle_chart_difference
from emr.human.regions import (
    FINGER_KEYPOINTS,
    FINGER_REGIONS,
    FINGERS,
    region_bounding_keypoints,
    region_segment,
)
from emr.robots.config import FUSED_SEGMENTS
from emr.tasks.dexterous.config import SolverConfig

ObjectFn = Callable[[torch.Tensor], torch.Tensor]
_MM = 1000.0


def pad_segment_kind(robot: Any, pad: int) -> str:
    """Segment kind (``proximal`` / ``middle`` / ``distal`` / ``palm``) of a robot pad."""
    segs = [region_segment(r) for r in robot.pad_regions.get(pad, [])]
    return next((k for k in ("distal", "middle", "proximal") if k in segs), "palm")


def pad_alphas(robot: Any, config: SolverConfig) -> np.ndarray:
    """``alpha_f`` of Eq. 2 per pad ``[F]`` (Tab. 5; palm-type pads use ``alpha_palm``)."""
    return np.asarray([config.alpha(pad_segment_kind(robot, f)) for f in range(len(robot.pad_links))])


def force_priority(
    force: np.ndarray | torch.Tensor, active: np.ndarray | torch.Tensor | None = None, gain: float = 0.5
) -> np.ndarray | torch.Tensor:
    """``rho_f = 1 + gain F_f / max_f' F_f'`` of Eq. 3, in ``[1, 1 + gain]``."""
    if isinstance(force, torch.Tensor):
        act_t = None if active is None else torch.as_tensor(active, dtype=torch.bool, device=force.device)
        f_t = force if act_t is None else torch.where(act_t, force, 0.0 * force)
        fmax_t = f_t.amax(-1, keepdim=True)
        denom = torch.where(fmax_t > 0, fmax_t, 1.0 + 0.0 * fmax_t)
        return 1.0 + gain * torch.where(fmax_t > 0, f_t / denom, 0.0 * f_t)
    f = force if active is None else np.where(active, force, 0.0 * force)
    fmax = f.max(-1, keepdims=True)
    return 1.0 + gain * np.where(fmax > 0, f / np.where(fmax > 0, fmax, 1.0 + 0.0 * fmax), 0.0 * f)


def region_fractions(c: np.ndarray, keypoints: np.ndarray, region_names: Sequence[str]) -> np.ndarray:
    """``u_f`` of Eq. 2 per region: ``clip(((c - j0) . (j1 - j0)) / ||j1 - j0||^2, 0, 1)``."""
    j, kp = np.asarray([region_bounding_keypoints(r) for r in region_names]), np.asarray(keypoints, np.float64)
    j0, seg = kp[..., j[:, 0], :], kp[..., j[:, 1], :] - kp[..., j[:, 0], :]
    return np.clip(
        np.sum((np.asarray(c, np.float64) - j0) * seg, axis=-1) / np.maximum(np.sum(seg * seg, axis=-1), 1e-18),
        0.0,
        1.0,
    )


def fused_region_fractions(robot: Any, u: np.ndarray, keypoints: np.ndarray, region_names: Sequence[str]) -> np.ndarray:
    """``u[..., R]`` with the middle / distal regions of fused fingers re-expressed along their robot link
    (``FUSED_SEGMENTS``: one link from the PIP to the fingertip, ``psi_f`` runs over it): the position along the
    human chain PIP -> DIP -> TIP as a fraction of its length, ``u L_mid / (L_mid + L_dist)`` (middle) and ``(L_mid +
    u L_dist) / (L_mid + L_dist)`` (distal), with the bone lengths of the frame.
    """
    out, kp, names = np.array(u, np.float64, copy=True), np.asarray(keypoints, np.float64), list(region_names)
    for f, spec in robot.config.fingers.items():
        if spec.segments == FUSED_SEGMENTS:
            _, pip, dip, tip = FINGER_KEYPOINTS[f]
            l_mid, l_dist = (
                np.linalg.norm(kp[..., dip, :] - kp[..., pip, :], axis=-1),
                np.linalg.norm(kp[..., tip, :] - kp[..., dip, :], axis=-1),
            )
            total = np.maximum(l_mid + l_dist, 1e-12)
            for seg, (a, b) in (("middle", (0.0, l_mid)), ("distal", (l_mid, l_dist))):
                if f"{f}_{seg}" in names:
                    r = names.index(f"{f}_{seg}")
                    out[..., r] = (a + out[..., r] * b) / total
    return out


def pad_fractions(
    robot: Any, region_names: Sequence[str], u: np.ndarray, force: np.ndarray, active: np.ndarray
) -> np.ndarray:
    """Per-pad ``u_f[T, F]`` from per-region fractions ``u[T, R]``."""
    to_pad = np.asarray(
        [-1 if robot.region_pad_index.get(r) is None else robot.region_pad_index[r] for r in region_names]
    )
    keep, onehot = to_pad >= 0, np.zeros((len(region_names), len(robot.pad_links)))
    onehot[np.flatnonzero(keep), to_pad[keep]] = 1.0
    act = np.asarray(active, bool) & keep[None]
    f_act = np.where(act, force, 0.0)
    w = np.where((f_act @ onehot) @ onehot.T > 0, f_act, act.astype(float))
    w_pad = w @ onehot
    return np.where(w_pad > 0, ((w * np.asarray(u)) @ onehot) / np.where(w_pad > 0, w_pad, 1.0), 0.5)


def batch_pad_targets(robot: Any, config: SolverConfig, pads: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-frame pad targets of a clip (``[T, F, ...]`` arrays) for the batched solver: contact point and direction,
    force priority ``rho`` and the pad's centerline interpolation; zeros on inactive pads.
    """
    act, nodes = np.asarray(pads["active"], bool), robot._centerline_np
    T, F, n_nodes = *act.shape, nodes.shape[1]
    u = np.clip(np.asarray(pads["u"], np.float64), 0.0, 1.0) * (n_nodes - 1)
    i0, f_idx = np.minimum(np.floor(u).astype(np.int64), n_nodes - 2), np.arange(F)[None, :]
    style_raw = np.asarray(
        [-1 if robot.region_pad_index.get(r) is None else robot.region_pad_index[r] for r in FINGER_REGIONS]
    )
    return {
        "c": np.where(act[..., None], np.asarray(pads["c"], np.float64), 0.0),
        "d": np.where(act[..., None], np.asarray(pads["d"], np.float64), 0.0),
        "rho": np.where(act, force_priority(np.asarray(pads["force"], np.float64), act, gain=config.rho_gain), 0.0),
        "alpha": np.where(act, pad_alphas(robot, config)[None], 0.0),
        "psi": np.where(
            act[..., None], nodes[f_idx, i0] + (u - i0)[..., None] * (nodes[f_idx, i0 + 1] - nodes[f_idx, i0]), 0.0
        ),
        "finger_w": np.ones((T, len(FINGERS)), np.float64),
        "region_w": np.broadcast_to((np.repeat(np.ones(len(FINGERS)), 3) * (style_raw >= 0))[None], (T, 15)).copy(),
        "style_pads": np.maximum(style_raw, 0),
    }


@dataclass
class FrameTargets:
    """Everything one frame's costs need besides ``q`` (tensors on the robot's device)."""

    pads: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor
    rho: torch.Tensor
    alpha: torch.Tensor
    psi_local: torch.Tensor
    prev_s_local: torch.Tensor
    prev_valid: torch.Tensor
    apex_h: torch.Tensor | None = None
    normal_h: torch.Tensor | None = None
    axis_h: torch.Tensor | None = None
    style_pads: torch.Tensor | None = None
    finger_weight: torch.Tensor | None = None
    region_weight: torch.Tensor | None = None
    q_prev: torch.Tensor | None = None
    object_fn: ObjectFn | None = None
    w_obj: float = 0.0

    @property
    def num_active(self) -> int:
        """Number of active pads on this frame."""
        return int(self.pads.numel())

    @classmethod
    def build(
        cls,
        robot: Any,
        config: SolverConfig,
        *,
        c: np.ndarray,
        d: np.ndarray,
        force: np.ndarray,
        active: np.ndarray,
        u: np.ndarray | None = None,
        prev_s_local: np.ndarray | None = None,
        prev_active: np.ndarray | None = None,
        apex_h: np.ndarray | None = None,
        normal_h: np.ndarray | None = None,
        axis_h: np.ndarray | None = None,
        q_prev: np.ndarray | torch.Tensor | None = None,
        object_fn: ObjectFn | None = None,
        w_obj: float = 0.0,
    ) -> FrameTargets:
        """Targets of one frame from pad-axis arrays (``F = len(robot.pad_links)``)."""
        dev, dt, active = robot.device, robot.dtype, np.asarray(active, bool)

        def tens(x, dtype=dt):
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)

        idx = np.flatnonzero(active)
        rho = force_priority(np.asarray(force, np.float64)[idx], gain=config.rho_gain) if len(idx) else np.zeros(0)
        u_all, pads = (
            (np.full(len(active), 0.5) if u is None else np.asarray(u, np.float64)),
            torch.as_tensor(idx, dtype=torch.long, device=dev),
        )
        psi = (
            robot.centerline_point_local(tens(u_all[idx]), pads).to(dt)
            if len(idx)
            else torch.zeros(0, 3, dtype=dt, device=dev)
        )
        if prev_s_local is None or prev_active is None or q_prev is None:
            prev, prev_ok = np.zeros((len(idx), 3)), np.zeros(len(idx), bool)
        else:
            prev = np.asarray(prev_s_local, np.float64)[idx]
            prev_ok = np.asarray(prev_active, bool)[idx] & np.isfinite(prev).all(-1)
            prev = np.where(prev_ok[:, None], prev, 0.0)
        style_pads = (
            None
            if apex_h is None
            else np.asarray(
                [-1 if robot.region_pad_index.get(r) is None else robot.region_pad_index[r] for r in FINGER_REGIONS]
            )
        )
        finger_w = None if style_pads is None else np.ones(len(FINGERS))
        return cls(
            pads=pads,
            c=tens(np.asarray(c)[idx].reshape(-1, 3)),
            d=tens(np.asarray(d)[idx].reshape(-1, 3)),
            rho=tens(rho),
            alpha=tens(pad_alphas(robot, config)[idx]),
            psi_local=psi,
            prev_s_local=tens(prev.reshape(-1, 3)),
            prev_valid=torch.as_tensor(prev_ok, device=dev),
            apex_h=None if apex_h is None else tens(apex_h),
            normal_h=None if normal_h is None else tens(normal_h),
            axis_h=None if axis_h is None else tens(axis_h),
            style_pads=None if style_pads is None else torch.as_tensor(np.maximum(style_pads, 0), device=dev),
            finger_weight=None if finger_w is None else tens(finger_w),
            region_weight=None
            if style_pads is None or finger_w is None
            else tens(np.repeat(finger_w, 3) * (style_pads >= 0)),
            q_prev=None if q_prev is None else torch.as_tensor(q_prev, dtype=dt, device=dev).reshape(-1),
            object_fn=object_fn,
            w_obj=float(w_obj),
        )


@dataclass
class CostTerms:
    """Per-candidate cost groups ``[B]`` (Eq. 1) plus the selected contact points."""

    reach: torch.Tensor
    cone: torch.Tensor
    anti_slip: torch.Tensor
    contact: torch.Tensor
    style_tip: torch.Tensor
    style_normal: torch.Tensor
    style_bone: torch.Tensor
    style: torch.Tensor
    smooth: torch.Tensor
    collision_self: torch.Tensor
    collision_obj: torch.Tensor
    collision: torch.Tensor
    total: torch.Tensor
    rejected: torch.Tensor
    violation: torch.Tensor
    max_penetration_mm: torch.Tensor
    min_palm_gap_mm: torch.Tensor
    s_star_world: torch.Tensor
    s_star_local: torch.Tensor
    s_star_index: torch.Tensor
    gap_mm: torch.Tensor
    cos_cone: torch.Tensor
    pads: torch.Tensor


def select_contact_points(robot: Any, poses: torch.Tensor, targets: FrameTargets) -> dict[str, torch.Tensor]:
    """Eq. 2 contact point selection on the active pads (link-frame computation)."""
    pads = targets.pads
    T = poses[:, robot.pad_link_index[pads]]
    R, p, pts, a = T[..., :3, :3], T[..., :3, 3], robot.pad_points_local[pads], targets.alpha[None, :, None]
    c_loc, d_loc = ((targets.c[None] - p)[..., None, :] @ R).squeeze(-2), (targets.d[None, :, None, :] @ R).squeeze(-2)
    aim = (c_loc + a * targets.psi_local[None]) / (1.0 + a)
    index = (
        ((pts * pts).sum(-1)[None] - 2.0 * torch.einsum("bak,ask->bas", aim, pts))
        .masked_fill(~robot.pad_valid[pads][None], float("inf"))
        .argmin(dim=-1)
    )
    a_idx = torch.arange(pads.numel(), device=pads.device)[None].expand_as(index)
    return {
        "R": R,
        "p": p,
        "c_loc": c_loc,
        "d_loc": d_loc,
        "s_loc": pts[a_idx, index],
        "n_loc": robot.pad_normals_local[pads][a_idx, index],
        "index": index,
    }


def evaluate_costs(robot: Any, q: torch.Tensor, targets: FrameTargets, config: SolverConfig) -> CostTerms:
    """All cost groups of Eq. 1 for candidates ``q[B, dof]`` (see the module docstring)."""
    q = q.to(device=robot.device, dtype=robot.dtype)
    B, zero, poses = q.shape[0], q.new_zeros(q.shape[0]), robot.link_poses(q)
    if targets.num_active:
        sel = select_contact_points(robot, poses, targets)
        s_loc, n_loc, c_loc, d_loc = sel["s_loc"], sel["n_loc"], sel["c_loc"], sel["d_loc"]
        reach_a, cos = ((s_loc - c_loc) * _MM).pow(2).sum(-1), (n_loc * d_loc).sum(-1)
        slip_a = (
            ((s_loc - targets.prev_s_local[None]) * _MM).pow(2).sum(-1) * targets.prev_valid[None].to(reach_a.dtype)
            if targets.q_prev is not None
            else torch.zeros_like(reach_a)
        )
        rho2 = targets.rho[None] ** 2
        reach, cone, slip = (
            (rho2 * config.w_c**2 * reach_a).sum(-1),
            (rho2 * config.w_c**2 * config.lam * config.r_mm**2 * (1.0 - cos)).sum(-1),
            (rho2 * config.w_fix**2 * slip_a).sum(-1),
        )
        s_world, gap, index = (sel["R"] @ s_loc[..., None]).squeeze(-1) + sel["p"], reach_a.sqrt(), sel["index"]
    else:
        reach = cone = slip = zero
        s_loc = s_world = q.new_zeros(B, 0, 3)
        gap = cos = q.new_zeros(B, 0)
        index = torch.zeros(B, 0, dtype=torch.long, device=q.device)
    if targets.apex_h is not None:
        fw = targets.finger_weight[None]
        tip = (fw * ((robot.apex_world(poses) - targets.apex_h[None]) * _MM).pow(2).sum(-1)).sum(-1) * config.w_tip**2
        nrm = (fw * (1.0 - (robot.belly_world(poses) * targets.normal_h[None]).sum(-1))).sum(-1) * config.w_n**2
        bone = (
            targets.region_weight[None]
            * (1.0 - (robot.long_axis_world(poses, targets.style_pads) * targets.axis_h[None]).sum(-1))
        ).sum(-1) * config.w_b**2
    else:
        tip = nrm = bone = zero
    if targets.q_prev is not None:
        t, w, th = robot.split_q(q)
        t0, w0, th0 = robot.split_q(targets.q_prev[None])
        smooth = (
            config.w_theta**2 * (th - th0).pow(2).sum(-1)
            + config.w_t**2 * ((t - t0) * _MM).pow(2).sum(-1)
            + config.w_omega**2 * axis_angle_chart_difference(w, w0.expand_as(w)).pow(2).sum(-1)
        )
    else:
        smooth = zero
    coll_self = config.w_self**2 * torch.relu(config.self_margin_mm - robot.self_collision_gaps(poses) * _MM).pow(
        2
    ).sum(-1)
    if targets.object_fn is not None:
        depth = targets.object_fn(robot.hand_surface_world(poses)) * _MM
        max_pen, coll_obj = (
            depth.amax(dim=-1).clamp(min=0.0),
            targets.w_obj**2 * torch.relu(depth - config.eps_mm).pow(2).sum(-1),
        )
        pen_excess, pen_reject = torch.relu(max_pen - config.delta_max_mm), max_pen > config.delta_max_mm
    else:
        max_pen = coll_obj = pen_excess = zero
        pen_reject = torch.zeros(B, dtype=torch.bool, device=q.device)
    contact, style, collision = reach + cone + slip, tip + nrm + bone, coll_self + coll_obj
    palm_gap = robot.palm_finger_gaps(poses, exact_within=config.palm_gap_exact_within_m).amin(dim=-1) * _MM
    return CostTerms(
        reach=reach,
        cone=cone,
        anti_slip=slip,
        contact=contact,
        style_tip=tip,
        style_normal=nrm,
        style_bone=bone,
        style=style,
        smooth=smooth,
        collision_self=coll_self,
        collision_obj=coll_obj,
        collision=collision,
        total=contact + style + smooth + collision,
        rejected=pen_reject | (palm_gap < config.m_mm),
        violation=pen_excess + torch.relu(config.m_mm - palm_gap),
        max_penetration_mm=max_pen,
        min_palm_gap_mm=palm_gap,
        s_star_world=s_world,
        s_star_local=s_loc,
        s_star_index=index,
        gap_mm=gap,
        cos_cone=cos,
        pads=targets.pads,
    )


__all__ = [
    "CostTerms",
    "FrameTargets",
    "batch_pad_targets",
    "evaluate_costs",
    "force_priority",
    "fused_region_fractions",
    "pad_alphas",
    "pad_fractions",
    "pad_segment_kind",
    "region_fractions",
    "select_contact_points",
]
