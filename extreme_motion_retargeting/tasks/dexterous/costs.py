"""Cost groups of the per-frame objective (CARD's Eq. 1 = contact + style + smooth + collision).

:class:`FrameTargets` builds one frame's targets (the frax solver reads them as arrays);
:func:`evaluate_costs` is the torch reference of the objective, batched over ``B``
configurations ``q[B, dof]`` on the device of the robot model (the frax solver's JAX objective,
:func:`extreme_motion_retargeting.tasks.dexterous.model.card_cost`, is tested against it).
Positions are converted to millimeters inside the costs, as the weights of Tab. 5 assume ("both
terms share units of mm^2"); joint angles and the wrist rotation stay in radians.

Groups (each returned separately in :class:`CostTerms`):

* Eq. 2, contact point selection on every *active* pad ``f``:
  ``s*_f = argmin_{s in S_f} ||s - c_f||^2 + alpha_f ||s - T_f psi_f||^2`` over the pad's
  valid samples. ``psi_f`` is the palmar centerline point (``RobotHand.centerline_point_*``,
  a piecewise-linear polyline) at the fraction ``u_f`` of the human segment touched.
  Because ``s``, ``psi_f`` and the target are all compared under the same rigid ``T_f``,
  the selection is done in the link frame: the blended objective equals
  ``(1 + alpha) ||s - (c_loc + alpha psi) / (1 + alpha)||^2 + const``, so ``s*`` is the
  sample nearest the blended point (exact, not an approximation).
* Eq. 3, contact group: ``sum_f rho_f^2 [w_c^2 (||s* - c||^2 + lambda r^2 (1 - n(s*) . d))
  + w_fix^2 ||s*(q) - Delta T_f s*(q^-)||^2]``. With ``Delta T_f = T_f(q) T_f(q^-)^-1``
  the anti-slip target is the previous frame's selected point fixed in the link frame and
  carried by the current link pose, i.e. ``||s*_loc(q) - s*_loc(q^-)||`` in the link frame.
* Eq. 10, style group over all five fingers and 15 finger regions.
* Eq. 11, smoothness group relative to ``q^-`` (absent on the first frame); the rotation
  difference is the axis-angle chart difference.
* Eq. 12, collision group; hard tests of App. D (``rejected``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from extreme_motion_retargeting.geometry.rotations import axis_angle_chart_difference
from extreme_motion_retargeting.human.regions import FINGER_REGIONS, FINGERS, region_bounding_keypoints, region_segment
from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig

ObjectFn = Callable[[torch.Tensor], torch.Tensor]
_MM = 1000.0


# --------------------------------------------------------------------------- per-pad statics


def pad_segment_kind(robot: Any, pad: int) -> str:
    """Segment kind (``proximal`` / ``middle`` / ``distal`` / ``palm``) of a robot pad.

    Taken from the human regions mapped onto the pad (``RobotHand.pad_regions``); a pad with
    only palm-type regions (palm, upper_palm, pinky_base) is ``"palm"``. Mixed segments
    (a many-to-one map) take the most distal one.
    """
    segs = [region_segment(r) for r in robot.pad_regions.get(pad, [])]
    for kind in ("distal", "middle", "proximal"):
        if kind in segs:
            return kind
    return "palm"


def pad_alphas(robot: Any, config: SolverConfig) -> np.ndarray:
    """``alpha_f`` of Eq. 2 per pad ``[F]`` (Tab. 5; palm-type pads use ``alpha_palm``)."""
    return np.asarray([config.alpha(pad_segment_kind(robot, f)) for f in range(len(robot.pad_links))])


def force_priority(force: np.ndarray | torch.Tensor, active: np.ndarray | torch.Tensor | None = None,
                   gain: float = 0.5) -> np.ndarray | torch.Tensor:
    """``rho_f = 1 + gain F_f / max_f' F_f'`` of Eq. 3, in ``[1, 1 + gain]``.

    The maximum runs over the active anchors of the frame (last axis); when they all have
    zero force, ``rho = 1``. Inactive entries get 1 as well.
    """
    xp = torch if isinstance(force, torch.Tensor) else np
    f = force if active is None else xp.where(active, force, 0.0 * force)
    fmax = f.max(-1, keepdims=True) if xp is np else f.amax(-1, keepdim=True)
    safe = xp.where(fmax > 0, fmax, 1.0 + 0.0 * fmax)
    return 1.0 + gain * xp.where(fmax > 0, f / safe, 0.0 * f)


def region_fractions(c: np.ndarray, keypoints: np.ndarray, region_names: Sequence[str]) -> np.ndarray:
    """``u_f`` of Eq. 2 per region: ``clip(((c - j0) . (j1 - j0)) / ||j1 - j0||^2, 0, 1)``.

    Args:
        c: ``[..., R, 3]`` anchor centres; keypoints: ``[..., 21, 3]`` human keypoints of the
            same frames; region_names: ``[R]`` (``j0, j1 = region_bounding_keypoints``).

    Returns:
        ``u[..., R]``.
    """
    j = np.asarray([region_bounding_keypoints(r) for r in region_names])  # [R, 2]
    kp = np.asarray(keypoints, np.float64)
    j0, j1 = kp[..., j[:, 0], :], kp[..., j[:, 1], :]
    seg = j1 - j0
    den = np.maximum(np.sum(seg * seg, axis=-1), 1e-18)
    return np.clip(np.sum((np.asarray(c, np.float64) - j0) * seg, axis=-1) / den, 0.0, 1.0)


def fused_region_fractions(robot: Any, u: np.ndarray, keypoints: np.ndarray, region_names: Sequence[str]) -> np.ndarray:
    """``u[..., R]`` with the middle / distal regions of fused fingers re-expressed along their
    robot link (``FUSED_SEGMENTS``: one link from the PIP to the fingertip, ``psi_f`` runs over it):
    the position along the human chain PIP -> DIP -> TIP as a fraction of its length,
    ``u L_mid / (L_mid + L_dist)`` (middle) and ``(L_mid + u L_dist) / (L_mid + L_dist)`` (distal),
    with the bone lengths of the frame. Other regions keep ``u``."""
    from extreme_motion_retargeting.human.regions import FINGER_KEYPOINTS
    from extreme_motion_retargeting.robots.config import FUSED_SEGMENTS

    out = np.array(u, np.float64, copy=True)
    kp = np.asarray(keypoints, np.float64)
    for f, spec in robot.config.fingers.items():
        if spec.segments != FUSED_SEGMENTS:
            continue
        _, pip, dip, tip = FINGER_KEYPOINTS[f]
        l_mid = np.linalg.norm(kp[..., dip, :] - kp[..., pip, :], axis=-1)
        l_dist = np.linalg.norm(kp[..., tip, :] - kp[..., dip, :], axis=-1)
        total = np.maximum(l_mid + l_dist, 1e-12)
        for seg, (a, b) in (("middle", (0.0, l_mid)), ("distal", (l_mid, l_dist))):
            if f"{f}_{seg}" in region_names:
                r = list(region_names).index(f"{f}_{seg}")
                out[..., r] = (a + out[..., r] * b) / total
    return out


def pad_fractions(robot: Any, region_names: Sequence[str], u: np.ndarray, force: np.ndarray,
                  active: np.ndarray) -> np.ndarray:
    """Per-pad ``u_f[T, F]`` from per-region fractions ``u[T, R]``.

    ASSUMPTION: when several regions are merged onto one pad (``merge_region_anchors``),
    ``u`` is their force-weighted mean with the same weights as the centroid (equal weights
    if the pad's total force is 0). Inactive pads get 0.5.
    """
    F = len(robot.pad_links)
    to_pad = np.asarray([-1 if robot.region_pad_index.get(r) is None else robot.region_pad_index[r]
                         for r in region_names])
    keep = to_pad >= 0
    onehot = np.zeros((len(region_names), F))
    onehot[np.flatnonzero(keep), to_pad[keep]] = 1.0
    act = np.asarray(active, bool) & keep[None]
    f_act = np.where(act, force, 0.0)
    pad_force = f_act @ onehot
    w = np.where(pad_force @ onehot.T > 0, f_act, act.astype(float))
    w_pad = w @ onehot
    num = (w * np.asarray(u)) @ onehot
    return np.where(w_pad > 0, num / np.where(w_pad > 0, w_pad, 1.0), 0.5)


# --------------------------------------------------------------------------- frame targets


@dataclass
class FrameTargets:
    """Everything one frame's costs need besides ``q`` (tensors on the robot's device).

    Contact (``A`` active pads): ``pads[A]`` pad indices, ``c[A, 3]`` / ``d[A, 3]`` world
    anchor centre (m) and unit push direction, ``rho[A]`` (Eq. 3), ``alpha[A]`` (Eq. 2),
    ``psi_local[A, 3]`` (link-frame ``psi_f``, m), ``prev_s_local[A, 3]`` and
    ``prev_valid[A]`` (anti-slip state: the pad's selected point at ``q^-`` in its link
    frame; only valid when the pad was also active in the previous frame).
    Style: ``apex_h[5, 3]`` (a^H, m), ``normal_h[5, 3]`` (n^H), ``axis_h[15, 3]`` (e^H),
    ``style_pads[15]`` (pad of each finger region, -1 if unmapped), ``finger_weight[5]`` and
    ``region_weight[15]`` (1 = included in Eq. 10). ``q_prev[dof]`` or None (first frame).
    ``object_fn(points_world[B, P, 3]) -> depth[B, P]`` (m, positive inside) or None,
    with barrier weight ``w_obj``.
    """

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
    ) -> "FrameTargets":
        """Targets of one frame from pad-axis arrays (``F = len(robot.pad_links)``).

        Args:
            c, d: ``[F, 3]`` merged anchors (``RobotHand.merge_region_anchors``), m.
            force: ``[F]`` N; active: ``[F]`` bool. u: ``[F]`` fractions of Eq. 2 (0.5 if
                None). prev_s_local / prev_active: ``[F, 3]`` / ``[F]`` anti-slip state.
            apex_h, normal_h: ``[5, 3]``; axis_h: ``[15, 3]`` style targets (None: no style).
            q_prev: ``[dof]`` previous solution (None: no smoothness, no anti-slip).
        """
        dev, dt = robot.device, robot.dtype

        def tens(x: Any, dtype: torch.dtype = dt) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=dtype, device=dev)

        active = np.asarray(active, bool)
        idx = np.flatnonzero(active)
        force = np.asarray(force, np.float64)
        rho = force_priority(force[idx], gain=config.rho_gain) if len(idx) else np.zeros(0)  # Eq. 3
        alpha = pad_alphas(robot, config)[idx]
        u_all = np.full(len(active), 0.5) if u is None else np.asarray(u, np.float64)
        pads = torch.as_tensor(idx, dtype=torch.long, device=dev)
        if len(idx):
            psi = robot.centerline_point_local(tens(u_all[idx]), pads)  # psi_f of Eq. 2
        else:
            psi = torch.zeros(0, 3, dtype=dt, device=dev)
        if prev_s_local is None or prev_active is None or q_prev is None:
            prev = np.zeros((len(idx), 3))
            prev_ok = np.zeros(len(idx), bool)
        else:
            prev = np.asarray(prev_s_local, np.float64)[idx]
            prev_ok = np.asarray(prev_active, bool)[idx] & np.isfinite(prev).all(-1)
            prev = np.where(prev_ok[:, None], prev, 0.0)
        style_pads = finger_w = region_w = None
        if apex_h is not None:
            style_pads = np.asarray([-1 if robot.region_pad_index.get(r) is None else robot.region_pad_index[r]
                                     for r in FINGER_REGIONS])
            finger_w = np.ones(len(FINGERS))
            region_w = np.repeat(finger_w, 3) * (style_pads >= 0)
        return cls(
            pads=pads,
            c=tens(np.asarray(c)[idx].reshape(-1, 3)),
            d=tens(np.asarray(d)[idx].reshape(-1, 3)),
            rho=tens(rho),
            alpha=tens(alpha),
            psi_local=psi.to(dt),
            prev_s_local=tens(prev.reshape(-1, 3)),
            prev_valid=torch.as_tensor(prev_ok, device=dev),
            apex_h=None if apex_h is None else tens(apex_h),
            normal_h=None if normal_h is None else tens(normal_h),
            axis_h=None if axis_h is None else tens(axis_h),
            style_pads=None if style_pads is None else torch.as_tensor(np.maximum(style_pads, 0), device=dev),
            finger_weight=None if finger_w is None else tens(finger_w),
            region_weight=None if region_w is None else tens(region_w),
            q_prev=None if q_prev is None else torch.as_tensor(q_prev, dtype=dt, device=dev).reshape(-1),
            object_fn=object_fn,
            w_obj=float(w_obj),
        )


# --------------------------------------------------------------------------- outputs


@dataclass
class CostTerms:
    """Per-candidate cost groups ``[B]`` (Eq. 1) plus the selected contact points.

    Contact: ``reach``, ``cone`` and ``anti_slip`` are already weighted (``rho^2 w^2``) and
    summed over pads; ``contact`` is their sum. Style: ``style_tip``, ``style_normal``, ``style_bone``,
    ``style``. ``smooth``. Collision: ``collision_self``, ``collision_obj``, ``collision``.
    ``total`` is the (finite) soft objective of Eq. 1; ``rejected`` marks the candidates
    that fail a hard test of App. D.
    ``violation`` (mm) measures how far a candidate is from passing the hard tests.
    ``max_penetration_mm`` and ``min_palm_gap_mm`` are the raw hard-test quantities.
    ``s_star_world`` / ``s_star_local`` ``[B, A, 3]`` (m) and ``s_star_index`` ``[B, A]``
    are the Eq. 2 selections on the active pads ``pads[A]``; ``gap_mm[B, A]`` is
    ``||s* - c||`` and ``cos_cone[B, A]`` is ``n(s*) . d``.
    """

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


# --------------------------------------------------------------------------- the costs


def select_contact_points(robot: Any, poses: torch.Tensor, targets: FrameTargets) -> dict[str, torch.Tensor]:
    """Eq. 2 contact point selection on the active pads (link-frame computation).

    Returns a dict with ``R[B, A, 3, 3]``, ``p[B, A, 3]`` (link poses), ``c_loc``, ``d_loc``
    (anchor in the link frame), ``s_loc``, ``n_loc`` (selected sample and its outward normal
    in the link frame), ``index[B, A]`` (sample index into ``pad_points_local[pad]``).
    """
    pads = targets.pads
    T = poses[:, robot.pad_link_index[pads]]  # [B, A, 4, 4]
    R, p = T[..., :3, :3], T[..., :3, 3]
    # R^T (x - p) as row vectors: (x - p) @ R.
    c_loc = ((targets.c[None] - p)[..., None, :] @ R).squeeze(-2)
    d_loc = (targets.d[None, :, None, :] @ R).squeeze(-2)
    pts = robot.pad_points_local[pads]  # [A, S, 3]
    valid = robot.pad_valid[pads]
    a = targets.alpha[None, :, None]
    aim = (c_loc + a * targets.psi_local[None]) / (1.0 + a)  # Eq. 2 blended target
    # ||s - aim||^2 up to the constant ||aim||^2.
    score = (pts * pts).sum(-1)[None] - 2.0 * torch.einsum("bak,ask->bas", aim, pts)
    score = score.masked_fill(~valid[None], float("inf"))
    index = score.argmin(dim=-1)  # [B, A]
    a_idx = torch.arange(pads.numel(), device=pads.device)[None].expand_as(index)
    s_loc = pts[a_idx, index]
    n_loc = robot.pad_normals_local[pads][a_idx, index]
    return {"R": R, "p": p, "c_loc": c_loc, "d_loc": d_loc, "s_loc": s_loc, "n_loc": n_loc, "index": index}


def evaluate_costs(robot: Any, q: torch.Tensor, targets: FrameTargets, config: SolverConfig) -> CostTerms:
    """All cost groups of Eq. 1 for candidates ``q[B, dof]`` (see the module docstring)."""
    q = q.to(device=robot.device, dtype=robot.dtype)
    B = q.shape[0]
    zero = q.new_zeros(B)
    poses = robot.link_poses(q)

    # ---------------------------------------------------------------- contact, Eqs. 2-3
    A = targets.num_active
    if A:
        sel = select_contact_points(robot, poses, targets)
        s_loc, n_loc, c_loc, d_loc = sel["s_loc"], sel["n_loc"], sel["c_loc"], sel["d_loc"]
        reach_a = ((s_loc - c_loc) * _MM).pow(2).sum(-1)  # ||s* - c||^2, mm^2
        cos = (n_loc * d_loc).sum(-1)
        cone_a = config.lam * config.r_mm**2 * (1.0 - cos)  # lambda r^2 (1 - n . d)
        if targets.q_prev is not None:
            # Eq. 3 anti-slip: Delta T_f s*(q^-) = T_f(q) s*_loc(q^-), so the residual is
            # rotation-invariant and equals the link-frame difference.
            slip_a = ((s_loc - targets.prev_s_local[None]) * _MM).pow(2).sum(-1)
            slip_a = slip_a * targets.prev_valid[None].to(slip_a.dtype)
        else:
            slip_a = torch.zeros_like(reach_a)
        rho2 = targets.rho[None] ** 2
        wc2 = config.w_c**2
        reach = (rho2 * wc2 * reach_a).sum(-1)
        cone = (rho2 * wc2 * cone_a).sum(-1)
        slip = (rho2 * config.w_fix**2 * slip_a).sum(-1)
        s_world = (sel["R"] @ s_loc[..., None]).squeeze(-1) + sel["p"]
        gap = reach_a.sqrt()
        index = sel["index"]
    else:
        reach = cone = slip = zero
        s_loc = s_world = q.new_zeros(B, 0, 3)
        gap = cos = q.new_zeros(B, 0)
        index = torch.zeros(B, 0, dtype=torch.long, device=q.device)
    contact = reach + cone + slip

    # ---------------------------------------------------------------- style, Eq. 10
    if targets.apex_h is not None:
        fw = targets.finger_weight[None]
        apex = robot.apex_world(poses)
        tip = (fw * ((apex - targets.apex_h[None]) * _MM).pow(2).sum(-1)).sum(-1) * config.w_tip**2
        belly = robot.belly_world(poses)
        nrm = (fw * (1.0 - (belly * targets.normal_h[None]).sum(-1))).sum(-1) * config.w_n**2
        axes = robot.long_axis_world(poses, targets.style_pads)  # [B, 15, 3]
        bone = (targets.region_weight[None] * (1.0 - (axes * targets.axis_h[None]).sum(-1))).sum(-1)
        bone = bone * config.w_b**2
    else:
        tip = nrm = bone = zero
    style = tip + nrm + bone

    # ---------------------------------------------------------------- smoothness, Eq. 11
    if targets.q_prev is not None:
        t, w, th = robot.split_q(q)
        t0, w0, th0 = robot.split_q(targets.q_prev[None])
        dw = axis_angle_chart_difference(w, w0.expand_as(w))
        smooth = (
            config.w_theta**2 * (th - th0).pow(2).sum(-1)
            + config.w_t**2 * ((t - t0) * _MM).pow(2).sum(-1)
            + config.w_omega**2 * dw.pow(2).sum(-1)
        )
    else:
        smooth = zero

    # ---------------------------------------------------------------- collision, Eq. 12
    h = robot.self_collision_gaps(poses) * _MM  # [B, P] capsule gaps
    coll_self = config.w_self**2 * torch.relu(config.self_margin_mm - h).pow(2).sum(-1)
    if targets.object_fn is not None:
        depth = targets.object_fn(robot.hand_surface_world(poses)) * _MM  # [B, Ns], mm
        max_pen = depth.amax(dim=-1).clamp(min=0.0)
        coll_obj = targets.w_obj**2 * torch.relu(depth - config.eps_mm).pow(2).sum(-1)
    else:
        max_pen = coll_obj = zero
    collision = coll_self + coll_obj

    # ---------------------------------------------------------------- hard tests (App. D)
    palm_gap = robot.palm_finger_gaps(poses, exact_within=config.palm_gap_exact_within_m).amin(dim=-1) * _MM
    if targets.object_fn is not None:
        pen_excess = torch.relu(max_pen - config.delta_max_mm)
        pen_reject = max_pen > config.delta_max_mm
    else:
        pen_excess, pen_reject = zero, torch.zeros(B, dtype=torch.bool, device=q.device)
    rejected = pen_reject | (palm_gap < config.m_mm)
    violation = pen_excess + torch.relu(config.m_mm - palm_gap)

    total = contact + style + smooth + collision
    return CostTerms(
        reach=reach, cone=cone, anti_slip=slip, contact=contact,
        style_tip=tip, style_normal=nrm, style_bone=bone, style=style, smooth=smooth,
        collision_self=coll_self, collision_obj=coll_obj, collision=collision, total=total,
        rejected=rejected, violation=violation, max_penetration_mm=max_pen, min_palm_gap_mm=palm_gap,
        s_star_world=s_world, s_star_local=s_loc, s_star_index=index, gap_mm=gap, cos_cone=cos,
        pads=targets.pads,
    )


__all__ = [
    "CostTerms",
    "FrameTargets",
    "evaluate_costs",
    "force_priority",
    "fused_region_fractions",
    "pad_alphas",
    "pad_fractions",
    "pad_segment_kind",
    "region_fractions",
    "select_contact_points",
]
