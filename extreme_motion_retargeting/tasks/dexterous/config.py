"""Settings of the contact-anchored dexterous retargeting.

:class:`SolverConfig` holds the per-frame objective (CARD's Eq. 1: contact, style, smoothness,
collision and the hard tests) with the weights of CARD's Tab. 5 as defaults. Every weight is
stored as written there ("weights multiply the residual before squaring", so a term contributes
``w^2 * residual^2``). Lengths that enter the costs are in millimeters (suffix ``_mm``), as the
costs work in mm; quantities that act on the configuration ``q = [t (m), omega (rad), theta
(rad)]`` directly (velocity caps) are in SI units (suffix ``_m`` / ``_rad``).

:class:`FraxSettings` holds the frax per-frame solver's settings, with the presets of
:func:`frax_settings`; :class:`InteractionMeshSettings` those of the keypoints + object mesh
solver. :func:`load_task_config` reads a JSON task config
(``configs/dexterous/<human>_to_<robot>.json``) that stores the objective and the frax presets;
the dataclass defaults and the shipped JSON hold the same values (tested).
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SolverConfig:
    """The per-frame objective; defaults are the values of CARD's Tab. 5.

    Contact group (Eq. 2, Eq. 3):
        w_c: reach and cone weight. lam, r_mm: direction price ``lambda r^2`` of the cone.
        alpha_proximal / alpha_middle / alpha_distal: correspondence blend ``alpha_f`` of the
        Eq. 2 selection (0 / 0.15 / 0.15). alpha_palm: blend of palm-type pads (palm body,
        pinky metacarpal), 0 like the proximal links: the robot palm has no human-like
        within-link correspondence along a bone. w_fix: anti-slip weight. rho_gain: the 1/2 of
        ``rho_f = 1 + F_f / (2 max F)``.

    Style group (Eq. 10): w_tip, w_n, w_b, summed over all five fingers and 15 finger regions.

    Smoothness group (Eq. 11): w_theta (rad), w_t (per mm, ``sqrt(5^2 + 10^2)``), w_omega (rad);
    the rotation difference is the axis-angle chart difference
    (:func:`extreme_motion_retargeting.geometry.axis_angle_chart_difference`).

    Collision group (Eq. 12) and hard tests: w_self, m_mm; w_obj_pseudo (3.5) and w_obj_mesh
    (14) are picked from the object field's ``kind``; ``w_obj`` overrides both. m_self_mm: the
    finger-finger margin of the self term when not None (None = m_mm, Tab. 5), for hands whose
    adjacent fingers stand closer than m_mm apart at rest (the self term could never be met there;
    m_mm stays the palm-finger hard-test margin). eps_mm:
    barrier allowance; delta_max_mm: hard penetration floor. palm_gap_exact_within_m: the
    distance below which the palm-finger gap is exact (must be >= m).

    Sequential state: velocity caps vel_cap_theta_rad and vel_cap_t_m per frame around ``q^-``
    (a box per component; the wrist rotation has none), warm start
    ``warm_start_prev q^- + (1 - warm_start_prev) q^init``.

    Post-processing: zero-phase Savitzky-Golay filter (use_filter, window, order, scipy
    ``mode``).

    Initializer: init_thumb_map, the Eq. 8 thumb map (see the field comment).

    Pseudo-object (used when no object mesh is given): the convex hull of each frame's own
    non-palm anchors in the human wrist frame, widened to the nearest anchor frames where it is
    degenerate (fewer than pseudo_min_points points, coplanar, or an inradius below
    pseudo_min_inradius_mm, the hard-test floor below which the test could never fire); see
    :class:`extreme_motion_retargeting.tasks.dexterous.pseudo_object.LocalPseudoObject`.
    """

    # --- contact group, Eqs. 2-3 ----------------------------------------------------------
    w_c: float = 40.0
    lam: float = 2.0
    r_mm: float = 10.0
    alpha_proximal: float = 0.0
    alpha_middle: float = 0.15
    alpha_distal: float = 0.15
    alpha_palm: float = 0.0
    w_fix: float = 2.5
    rho_gain: float = 0.5
    # --- style group, Eq. 10 --------------------------------------------------------------
    w_tip: float = 3.0
    w_n: float = 60.0
    w_b: float = 20.0
    # --- smoothness group, Eq. 11 ---------------------------------------------------------
    w_theta: float = 0.1
    w_t: float = math.sqrt(5.0**2 + 10.0**2)
    w_omega: float = 10.0
    # --- collision group, Eq. 12, and hard tests ------------------------------------------
    w_self: float = 1.5
    m_mm: float = 6.0
    m_self_mm: float | None = None
    w_obj_pseudo: float = 3.5
    w_obj_mesh: float = 14.0
    w_obj: float | None = None
    eps_mm: float = 2.0
    delta_max_mm: float = 3.0
    palm_gap_exact_within_m: float = 0.01
    # --- sequential state -----------------------------------------------------------------
    vel_cap_theta_rad: float = 0.25
    vel_cap_t_m: float = 0.020
    warm_start_prev: float = 0.5
    # --- post-processing ------------------------------------------------------------------
    use_filter: bool = True
    sg_window: int = 15
    sg_order: int = 3
    # scipy's "interp" mode (polynomial fit over the first / last window) keeps the filter
    # zero-phase up to the clip ends without padding artefacts.
    sg_mode: str = "interp"
    # --- initializer ----------------------------------------------------------------------
    # Eq. 8 thumb map of the initializer: path of a ThumbAffineMap (.json / .npz; relative paths
    # are resolved against the repository root); None = the default map fitted on synthetic thumbs
    # (extreme_motion_retargeting.tasks.dexterous.thumb_map.default_thumb_map). Real data needs a
    # map fitted on real hands (scripts/setup/fit_thumb_map.py); the task configs ship one.
    init_thumb_map: str | None = None
    # --- pseudo-object --------------------------------------------------------------------
    pseudo_min_points: int = 4
    pseudo_min_inradius_mm: float = 3.0

    def __post_init__(self) -> None:
        if self.pseudo_min_points < 4:
            raise ValueError("pseudo_min_points must be >= 4")
        if self.pseudo_min_inradius_mm < 0:
            raise ValueError("pseudo_min_inradius_mm must be >= 0")
        if self.palm_gap_exact_within_m * 1000.0 < self.m_mm:
            raise ValueError("palm_gap_exact_within_m must be >= m (the hard test needs exact gaps below m)")
        if self.m_self_mm is not None and not self.m_self_mm >= 0.0:
            raise ValueError("m_self_mm must be None or >= 0")

    @property
    def self_margin_mm(self) -> float:
        """Finger-finger margin of the self term: ``m_self_mm``, else ``m_mm``."""
        return float(self.m_mm if self.m_self_mm is None else self.m_self_mm)

    def alpha(self, segment: str | None) -> float:
        """``alpha_f`` (Tab. 5) of a segment kind; ``None`` or ``"palm"`` = palm-type pad."""
        if segment is None or segment == "palm":
            return self.alpha_palm
        return {"proximal": self.alpha_proximal, "middle": self.alpha_middle, "distal": self.alpha_distal}[segment]

    def object_weight(self, kind: str | None) -> float:
        """``w_obj`` of Eq. 12 for an object field of ``kind`` (``"pseudo"`` or ``"mesh"``)."""
        if self.w_obj is not None:
            return float(self.w_obj)
        return self.w_obj_mesh if kind == "mesh" else self.w_obj_pseudo

    def replace(self, **changes: object) -> "SolverConfig":
        """A copy with some fields changed (``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- frax solver settings
@dataclass(frozen=True)
class FraxSettings:
    """Settings of the frax per-frame solver (presets in :func:`frax_settings`; see
    :mod:`extreme_motion_retargeting.tasks.dexterous.solver` for the solve itself)."""

    # --- SQP and its QP ---------------------------------------------------------------------
    max_iters: int = 40
    tol: float = 1e-4
    cost_scale: float = 1e-4
    penalty: float = 1e9
    penalty_true: float = 1e9
    regularization: float = 1e-6
    damping: float = 1e-6
    margin_mm: float = 0.3
    near_mm: float = 1.0
    k_near: int = 32
    # A frame's solve ends when the trust radius falls below dt_min (after a run of rejected steps).
    dt_min: float = 1.0 / 256
    qp_tol: float = 1e-5
    tr_shrink: float = 0.25
    tr_init: float = 0.5
    tr_t_m: float = 0.01
    tr_rot_rad: float = 0.1
    tr_joint_rad: float = 0.25
    stop_rel: float = 1e-3
    # Wrist prior toward the warm start, scaled per frame by the initializer wrist's speed relative
    # to the velocity cap (0 below adapt_lo, 1 above adapt_hi).
    prior_wt: float = 40.0
    adapt_lo: float = 0.5
    adapt_hi: float = 1.0
    free_iters: int = 4  # SQP iterations on frames without an active anchor
    active_pads: int = 8
    cull_k: int = 48
    cluster_size: int = 32
    # Polish pass (on in the "fast" preset): after the output filter, re-solve every frame in order
    # from the filtered pose, inside a box of +-polish_t_m (wrist translation) / +-polish_joint_rad
    # (joints) around it and with a prior toward it (polish_wt per mm, polish_wr / polish_wj per rad),
    # so the filter's smoothing stays and the contact it blurred is restored. polish_sg_window > 1
    # applies a final Savitzky-Golay filter of that window to the polished trajectory.
    polish: bool = False
    polish_iters: int = 4
    polish_t_m: float = 0.004
    polish_joint_rad: float = 0.05
    polish_wt: float = 0.0
    polish_wr: float = 3000.0
    polish_wj: float = 0.0
    polish_sg_window: int = 9
    # Real-object parts (ConvexPartsObject): each frame checks only this many parts, those
    # nearest the robot hand at the previous solution and within object_parts_reach_m of a link
    # origin (0 checks every part).
    object_parts_per_frame: int = 4
    object_parts_reach_m: float = 0.08
    # No-contact tracking: away from contact the objective has only the weak style terms, so the
    # hand would drift from the human pose after release. A prior toward the initializer (Eq. 7
    # wrist rotation, Eq. 9 translation, the geometric finger init) with weights free_wt (per mm),
    # free_wr / free_wj (per rad), scaled per frame by a in [0, 1]: 0 on frames with anchors,
    # rising linearly to 1 over free_ramp frames away from the nearest anchor frame.
    free_wt: float = 0.0
    free_wr: float = 0.0
    free_wj: float = 0.0
    free_ramp: int = 10
    # Wrist prior on frames with anchors: the objective has no wrist term there, and with a few
    # anchors the pads can reach them with the whole wrist twisted. Weights contact_wr (per rad,
    # toward the initializer's Eq. 7 rotation) and contact_wt (per mm, added to the translation
    # prior), scaled per frame by 1 - a (a: the no-contact weight above).
    contact_wr: float = 0.0
    contact_wt: float = 0.0
    # Wrist-translation cap per frame: max(vel_cap_t_m, follow_cap x the initializer wrist's step),
    # so the robot does not fall behind a human wrist that moves faster than the fixed cap; 0 keeps
    # the fixed cap.
    follow_cap: float = 0.0
    # Pad orientation rows: on every active pad, w_orient x (palmar direction of the pad link - the
    # anchor's push direction d), weighted from 0 (below orient_cos_lo) to 1 (above orient_cos_hi)
    # by the cosine between the push direction and the human region's palmar normal, so they act
    # only where the human pressed with the pad. 0 (every preset) leaves the rows at zero.
    w_orient: float = 0.0
    orient_cos_lo: float = 0.5
    orient_cos_hi: float = 0.8
    # Exact speedups (the trajectory is unchanged; the presets turn them on):
    cull_min: int = 0  # smallest cluster-count bucket of the culled hull-depth query (0: one cull_k query)
    plane_buckets: bool = False  # pad hull planes to 16, 24, 32, 48, 64, 96, ... instead of multiples of 64
    lazy_merit: bool = False  # reject a trial from its residual rows alone when they already reach the merit
    pad_clusters: int = 0  # Eq. 2 sample from the samples of this many nearest pad clusters (0: all samples)
    # --- anchors on a keypoint prior --------------------------------------------------------
    # init_source: the trajectory the solver starts from and its priors pull toward ("q_init"):
    # "geometric" (the App. C initializer) or "keypoints" (the keypoints + object mesh solution of
    # the same clip, solved first; needs the object's convex parts).
    init_source: str = "geometric"
    # Joint prior toward q_init on frames with anchors (per rad, scaled by 1 - a like contact_wr):
    # the fingers leave the reference pose only as far as the contacts ask for.
    contact_wj: float = 0.0
    # Smoothness against the reference's motion: the Eq. 11 rows measure q - q^- - smooth_follow x
    # (q_init - q_init^-), so with 1 they damp the change of the offset from q_init, not the
    # motion itself (a large w_theta then no longer makes the fingers lag the human's).
    smooth_follow: float = 0.0
    # The wrist and joint priors (free_*, contact_*, prior_wt) also on a clip's first frame. Off: the first
    # frame has no previous solution, so it is solved with CARD's style terms only and lands up to tens of
    # degrees (median 13 deg) from q_init, and the second frame snaps back: the output filter turns that
    # into a wrist swing over the clip's first frames. On in the "surface" preset (--frax-set prior_first=0 gives
    # the former first frame): it cuts the start-window wrist-rotation jerk ~4.6x on all six hands, but the first
    # frames then follow the keypoint prior, whose keypoint error there is higher than the style-only first solve
    # (clip E_key +0.4-0.6 % palm length). Off in "fast" and "surface_strict" (not measured there).
    prior_first: bool = False
    # Anchor depth band: anchors deeper than anchor_max_depth_mm inside the object (true mesh) are
    # moved out along the object's distance gradient to that depth before the solve (the human hand
    # of a mocap clip sinks into the object; < 0: off). An anchor shallower than anchor_min_depth_mm,
    # or hovering above the surface, moves in to that depth, by anchor_pull_mm at most (< 0: off;
    # needs the max-depth bound on). The grading keeps the clip's own anchors.
    anchor_max_depth_mm: float = -1.0
    anchor_min_depth_mm: float = -1.0
    anchor_pull_mm: float = 1.5
    # Frame of the output filters' wrist pose: "world" or "object" (relative to the object's pose
    # per frame, when the object is one rigid body; see filter.savgol_trajectory).
    filter_frame: str = "world"
    # filter_frame="object": > 0 smooths the object's pose first (filter.smooth_pose: single-frame jumps
    # replaced, then Savitzky-Golay of this window), so the wrist follows the object's motion but not
    # its tracking noise, and uses that frame only near contact (filter.contact_blend; the world frame
    # elsewhere); 0: the raw pose on every frame (the wrist then inherits the object's jitter).
    filter_frame_window: int = 0
    # filter_frame_window > 0: True takes the RAW object pose back where what the denoising removes is motion the
    # human hand shares (filter.follow_weight: a shaken bottle, a hammer strike), blended per frame with the
    # denoised one; the denoised pose made the wrist follow a smoothed bottle there, and the hand slid on it.
    filter_frame_follow: bool = False
    # Surface polish (tasks/dexterous/surface_polish.py): after the output filters, every frame is
    # re-solved against the object mesh's own signed-distance grid (surface_iters Gauss-Newton steps;
    # 0: off). surface_tol_mm: depth allowed; surface_w_pen (per mm beyond it, the surface_k deepest
    # hand-surface samples of every link); surface_w_gap (per mm between a contact pad's signed
    # distance and its anchor's, pads within surface_reach_mm of the anchor; the link of such a pad
    # may be as deep as its anchor, up to anchor_max_depth_mm); prior toward the incoming pose
    # surface_wt (per mm), surface_wr / surface_wj (per rad).
    surface_iters: int = 0
    surface_tol_mm: float = 1.0
    surface_w_pen: float = 300.0
    surface_w_gap: float = 40.0
    surface_wt: float = 40.0
    # The polish's wrist translation prior on an articulated object (one grid per rigid body); < 0: as
    # surface_wt.
    surface_wt_bodies: float = -1.0
    surface_wr: float = 3000.0
    surface_wj: float = 1000.0
    surface_reach_mm: float = 4.0
    surface_k: int = 6  # penetration rows per link (its deepest samples)
    # Finger clearance in the pass: surface_w_self (per mm) on every finger pair's capsule gap
    # falling below its value at the incoming pose (or below m_mm, whichever is smaller).
    surface_w_self: float = 100.0
    # Each frame is solved on its own, so the corrections flicker between frames: the change of
    # every pass is smoothed over time (zero-phase Savitzky-Golay of this window, order 2; <= 1:
    # none), and surface_passes passes run one after the other.
    surface_sg_window: int = 9
    surface_passes: int = 2
    # Hard-test penetration floor of this variant (SolverConfig.delta_max_mm, which the SQP's hard
    # rows and the frame test use); < 0: the objective's own.
    hard_delta_max_mm: float = -1.0
    # Each polish step backtracks (full, half, quarter step) to one that does not deepen the
    # deepest sample beyond its allowance (a stiff step can cross a thin wall or an edge).
    surface_monotone: bool = False
    # Frames whose hand is farther than surface_skip_far_mm from the object (a lower bound from one
    # sphere per link) are left out of the surface polish: there its penetration rows are off and it
    # only nudges the finger gaps. < 0: every frame is polished.
    surface_skip_far_mm: float = -1.0
    # surface_sample_frac < 1 keeps that fraction of each link's hand-surface samples in the pass
    # (farthest-point subset in the link frame; fingertip links keep twice the fraction).
    surface_sample_frac: float = 1.0
    # > 0: a batch whose frames have no more close samples than this reads only this many candidates
    # trilinearly (exact: the same candidates as the full read); 0: always the full read.
    surface_nonzero_size: int = 0
    # Temporal filtering of the polish correction (the frames are polished one by one, so the
    # correction flickers in the directions no row pins down). "sg": each pass's correction smoothed
    # by surface_sg_window. "info": the correction keeps each frame's own value where its polish's
    # Gauss-Newton matrix H_t is stiff (penetration and contact rows) and is smoothed where it is not:
    # x = argmin sum_t (x_t - d_t)' H_t (x_t - d_t) + surface_info_lambda * sum_t |W (x_{t-1} - 2 x_t +
    # x_{t+1})|^2, W the polish's prior weights (one banded solve per pass, in the polish's tangent
    # coordinates).
    surface_smooth: str = "sg"
    surface_info_lambda: float = 1000.0
    # The smoothing on an articulated object (the polish against one grid per rigid body; "": as
    # surface_smooth).
    surface_smooth_bodies: str = ""
    # Open, thin-walled objects (a cup, a pot, a scanned vessel: those the benchmark scores against
    # a cavity-filled solid, geometry/cavity.py). Their convex parts cover the wall only, which is
    # too thin to stop the solvers (a hand can straddle it), and a mocap hand that sank through the
    # wall leaves its anchors behind it. With cavity_plug_mm >= 0 the object is its filled solid
    # without the pocket the human hand itself occupies inside the cavity (cavity.hand_free_solid):
    # convex plug parts fill it from cavity_plug_mm + 3 mm below its surface for the solve and its
    # keypoint prior (object_parts.cavity_plug_parts), and the anchor depth band and the surface
    # polish measure depth in it from cavity_plug_mm below its surface. On an articulated object
    # the polish's grid of each rigid body with a cavity is united with that solid. < 0: off.
    cavity_plug_mm: float = -1.0
    # True gives an articulated object the anchor depth band too, in the union of its rigid bodies (each
    # body's grid, its cavity filled as for the polish); False keeps it to rigid objects. On in the
    # "surface" preset.
    anchor_band_bodies: bool = False
    # Simulator-aligned convex-parts collision and projection (tasks/dexterous/parts_collision.py).
    # Off by default so existing presets and robots stay bit-identical unless opted in:
    # - collision_geometry: "surface" (hand STL surface samples) or "convex_hull" (per-geom convex
    #   hulls of non-excluded URDF collision elements, matching MuJoCo's mesh collision);
    # - keypoint_parts_per_link / keypoint_row_penalty: overrides on the keypoint prior's
    #   InteractionMeshSettings when > 0 (collision_geometry also propagates to that prior);
    # - hard_eps_mm: overrides SolverConfig.eps_mm for this variant when >= 0;
    # - surface_geometry: "mesh" (true-mesh ObjectSDFGrid) or "parts" (ObjectSDFGrid of the union
    #   of --object-parts convex hulls, for both anchor depth clamping and surface polish);
    # - parts_project_iters > 0: post-polish bidirectional convex-hull clearance projection against
    #   the --object-parts convex decomposition.
    collision_geometry: str = "surface"
    keypoint_collision_geometry: str = ""
    keypoint_parts_per_link: int = 0
    keypoint_row_penalty: float = 0.0
    hard_eps_mm: float = -1.0
    surface_geometry: str = "mesh"
    anchor_geometry: str = ""
    parts_project_iters: int = 0
    parts_project_tol_mm: float = 0.60
    parts_project_wt: float = 30.0
    parts_project_wr: float = 3000.0
    parts_project_wj: float = 300.0
    parts_project_smooth: float = 1.0
    parts_project_info_lambda: float = 2000.0
    parts_project_w_gap: float = 20.0
    parts_project_passes: int = 2


FRAX_VARIANTS: tuple[str, ...] = ("fast", "surface", "surface_strict")

REMOVED_FRAX_SETTINGS: frozenset[str] = frozenset({"parts_project_sg_window"})
"""Former :class:`FraxSettings` fields that nothing read: still accepted (and ignored) in JSON task configs."""


def frax_settings(variant: str = "fast") -> FraxSettings:
    """The frax presets.

    ``"fast"`` (the Hand mesh only mode): the default settings plus the polish pass, the
    no-contact prior, the wrist priors on anchor frames, the wrist follow cap and the four exact
    speedups (``cull_min``, ``plane_buckets``, ``lazy_merit``, ``pad_clusters``: the same
    trajectory bit for bit, less work per frame).

    ``"surface"`` (Hand mesh + Object mesh): ``"fast"`` on a keypoint prior, with the object-frame
    output filter, anchors deeper than 1 mm inside the object moved out to 1 mm (push-out only; in
    the union of the bodies of an articulated object), the inside of an open thin-walled object
    made solid, and the surface polish, its corrections smoothed by the information-weighted rule,
    instead of the polish pass; needs the object's mesh and convex parts. The wrist is filtered in the
    object's denoised pose near contact (``filter_frame_window``; the raw pose on every frame would pass
    the object's tracking noise on to the wrist), and in the raw pose where the human hand moves with the
    object (``filter_frame_follow``). The wrist and joint priors act on the first frame too (``prior_first``).

    ``"surface_strict"``: ``"surface"`` without the penetration band: anchors on the surface,
    hard test at 1 mm, and a stiffer surface polish to 0 mm whose steps never deepen the hand.
    Less penetration, less contact within 2 mm. Its first frame has no priors, as before (``prior_first`` off).
    """
    if variant == "fast":
        return replace(FraxSettings(), polish=True, free_wt=100.0, free_wr=3000.0, free_wj=300.0, contact_wr=3000.0,
                       contact_wt=10.0, follow_cap=1.2, cull_min=8, plane_buckets=True, lazy_merit=True,
                       pad_clusters=8)
    if variant == "surface":
        # The surface polish replaces the polish pass of "fast" (it does that job on the true
        # surface). cull_k 192: the culled hull-depth query has buckets up to 192 clusters before
        # the dense query over every sample, which is much slower for a hand deep in a large part.
        # dt_min 1/32 ends a frame's solve after ~3 rejected steps in a row instead of ~4.
        # surface_skip_far_mm 10: no penetration term acts on a hand > 10 mm from the object.
        # A half sample set and 1024 trilinear candidates keep the polish light. On rigid and
        # articulated objects alike the polish correction uses the information-weighted smoothing.
        # filter_frame_window=9 filters the wrist in the object's pose without its tracking noise (the raw
        # pose passes GRAB / OakInk2's object jitter on to the wrist, up to 14 mm / 17 deg of white noise on a
        # steady human wrist), in that frame only near contact; surface_wt=10 lets the polish move the
        # steadier wrist out of the still jittering rigid object, and surface_wt_bodies=40 keeps a stiffer
        # prior on articulated objects (--frax-set filter_frame_window=0 surface_wt=40 surface_wt_bodies=-1
        # filters in the raw object pose, as the HOI floating hands do). filter_frame_follow takes the raw
        # object pose back where the human hand moves with the object (a shaken bottle: the denoised pose
        # drops the real shake and the hand slides on the bottle); --frax-set filter_frame_follow=0 turns it off.
        return replace(frax_settings("fast"), polish=False, init_source="keypoints", contact_wj=150.0,
                       smooth_follow=1.0, filter_frame="object", filter_frame_window=9, filter_frame_follow=True,
                       surface_wt=10.0,
                       surface_wt_bodies=40.0, anchor_max_depth_mm=1.0, anchor_min_depth_mm=-1.0,
                       surface_iters=4, surface_passes=1, cavity_plug_mm=0.0, cull_k=192, dt_min=1.0 / 32,
                       surface_skip_far_mm=10.0, surface_sample_frac=0.5, surface_nonzero_size=1024,
                       surface_smooth_bodies="info", surface_smooth="info", anchor_band_bodies=True, prior_first=True)
    if variant == "surface_strict":
        # The pads stop just outside the surface, a few mm from the sunken human anchors: much of the
        # contact within 2 mm goes, little of it within 5 mm. dt_min stays 1/256: the 1 mm hard-test
        # floor needs the longer solve. Dex5 (configs/dexterous/mano_to_unitree_dex5.json) keeps a
        # 2 mm floor: its thicker fingers cannot meet 1 mm near a sunken human hand.
        # The object-pose denoising and the lower polish weights of "surface" are not used here (not tuned for
        # this preset): window-9 smoothing of the polish on rigid objects, no depth band on articulated ones.
        return replace(frax_settings("surface"), anchor_max_depth_mm=0.0, anchor_min_depth_mm=0.0, surface_iters=8,
                       surface_smooth="sg", anchor_band_bodies=False,
                       filter_frame_window=0, filter_frame_follow=False, surface_wt=40.0, surface_wt_bodies=-1.0,
                       surface_tol_mm=0.0, surface_w_pen=3000.0, hard_delta_max_mm=1.0,
                       surface_monotone=True, dt_min=1.0 / 256, prior_first=False)
    raise ValueError(f"unknown frax variant {variant!r}")


# --------------------------------------------------------------------------- JSON task configs
@dataclass(frozen=True)
class TaskConfig:
    """A dexterous task config: the objective (:class:`SolverConfig`) and the frax presets."""

    human: str
    robot: str
    objective: SolverConfig
    frax: dict[str, FraxSettings]
    default_variant: str = "fast"
    description: str = ""

    def settings(self, variant: str | None = None) -> FraxSettings:
        return self.frax[variant or self.default_variant]


def task_config_dict(objective: SolverConfig, frax: dict[str, FraxSettings], *, human: str, robot: str,
                     default_variant: str = "fast", description: str = "",
                     thumb_map: str | None = None) -> dict[str, Any]:
    """JSON form of a task config (``thumb_map`` relative to the package config directory)."""
    obj = {k: v for k, v in objective.to_dict().items() if k != "init_thumb_map"}
    return {
        "human": human, "robot": robot, "task": "dexterous", "description": description,
        "objective": obj,
        "initializer": {"thumb_map": thumb_map},
        "frax": {"default_variant": default_variant,
                 "variants": {name: dataclasses.asdict(st) for name, st in frax.items()}},
    }


def load_task_config(path: str | os.PathLike[str]) -> TaskConfig:
    """Read a JSON task config (``configs/dexterous/*.json``; see :func:`task_config_dict`).

    Objective fields override the :class:`SolverConfig` defaults; the initializer's
    ``thumb_map`` is resolved against the package config directory and stored
    repository-relative in ``SolverConfig.init_thumb_map``; every frax variant overrides the
    :class:`FraxSettings` defaults.
    """
    from extreme_motion_retargeting.paths import CONFIG_DIR, REPO_ROOT

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    over = dict(data.get("objective", {}))
    unknown = set(over) - {f.name for f in dataclasses.fields(SolverConfig)}
    if unknown:
        raise ValueError(f"unknown objective fields {sorted(unknown)} in {Path(path).name}")
    thumb = (data.get("initializer") or {}).get("thumb_map")
    if thumb is not None:
        tp = (CONFIG_DIR / thumb).resolve()
        over["init_thumb_map"] = tp.relative_to(REPO_ROOT).as_posix() if tp.is_relative_to(REPO_ROOT) else str(tp)
    objective = SolverConfig().replace(**over)
    fx = data.get("frax", {})
    known = {f.name for f in dataclasses.fields(FraxSettings)}
    variants = {}
    for name, values in fx.get("variants", {}).items():
        dropped = sorted(set(values) & REMOVED_FRAX_SETTINGS)
        if dropped:
            warnings.warn(f"{Path(path).name}: frax settings {dropped} in variant {name!r} are no longer used "
                          "and are ignored", DeprecationWarning, stacklevel=2)
            values = {k: v for k, v in values.items() if k not in REMOVED_FRAX_SETTINGS}
        if set(values) - known:
            raise ValueError(f"unknown frax settings {sorted(set(values) - known)} in variant {name!r}")
        variants[name] = replace(FraxSettings(), **values)
    return TaskConfig(human=str(data.get("human", "")), robot=str(data.get("robot", "")), objective=objective,
                      frax=variants, default_variant=str(fx.get("default_variant", "fast")),
                      description=str(data.get("description", "")))


# --------------------------------------------------------------------------- interaction-mesh settings
@dataclass(frozen=True)
class InteractionMeshSettings:
    """Settings of the keypoints + object mesh solver
    (:mod:`extreme_motion_retargeting.tasks.dexterous.interaction_mesh`).

    The model weights are TopoRetarget's solver defaults (wuji-technology/toporetarget,
    ``solver/settings.py``). Two iteration settings differ, for speed: no stage-1 iteration after
    the first frame (``warmup_iters=0``; TopoRetarget: 1) and ``convergence=2e-3`` (TopoRetarget:
    1e-3). Lengths in meters, angles in radians.
    """

    # interaction mesh (Delaunay over keypoints + object samples, exp(-k d) Laplacian weights)
    laplacian_weight: float = 500.0
    exp_decay_k: float = 30.0
    object_samples: int = 50
    sampler_seed: int = 0
    sampler_sigma: float = 0.010  # fingertip-proximity Gaussian
    sampler_alpha: float = 30.0  # weight of fingertip proximity against curvature
    # costs
    smooth_weight: float = 2.5  # ||q - q_prev||^2 over the wrist offset and the joints, at reference_fps
    reference_fps: float = 50.0  # TopoRetarget's frame rate; the weight scales by (reference_fps / fps)^2
    warmup_weight: float = 1.0  # bone-direction weight of stage 1
    pose_prior_weight: float = 0.1  # bone-direction weight of stage 2
    wrist_t_weight: float = 100.0  # pull of the wrist offset to the keypoint palm frame
    wrist_r_weight: float = 1.0
    wrist_t_limit: float = 0.05
    wrist_r_limit: float = 0.7853981633974483
    # SQP
    step_size: float = 0.1  # per-iteration box on every variable
    iters_first: int = 20
    iters: int = 10
    warmup_iters_first: int = 20
    warmup_iters: int = 0  # stage-1 iterations after the first frame (TopoRetarget: 1)
    convergence: float = 2e-3  # stop when ||dq|| falls below this (TopoRetarget: 1e-3)
    qp_tol: float = 1e-7
    row_penalty: float = 1e4  # L1 penalty of the elastic constraint rows (per meter)
    # hand-object non-penetration rows (link surface samples against convex object parts)
    pen_tolerance: float = 1e-3
    pen_query: float = 0.05
    parts_per_link: int = 4  # object parts checked per link (nearest by a bounding-sphere plane bound)
    samples_per_link: int = 256  # link surface samples checked (farthest-point subset)
    cluster_size: int = 16  # samples per bounding-sphere cluster (0: test every sample)
    clusters_checked: int = 3  # clusters per (link, part) tested sample by sample
    rows_per_part: int = 4  # rows per (link, part): its deepest samples, each with its binding plane
    max_pen_rows: int = 96  # hand-object rows passed to the QP, nearest to binding first (0: all)
    max_self_rows: int = 24  # capsule rows passed to the QP, nearest to binding first (0: all)
    # A sample deeper than exit_plane_depth x the part's width along its nearest plane's normal
    # leaves through its link's plane instead (the plane the link's centre lies outside of, when it
    # does): near a thin part's mid-plane the nearest plane flips between the two faces and the solve
    # would chatter between frames. 0 disables it (TopoRetarget: the nearest plane always).
    exit_plane_depth: float = 0.25
    # Zero-phase Savitzky-Golay filter of the output (window, order; window <= 1: none; TopoRetarget:
    # no filter). The per-frame solve leaves frame-to-frame jitter where many collision rows are
    # active.
    output_sg_window: int = 7
    output_sg_order: int = 3
    # cross-finger capsule clearance rows
    self_margin: float = 1e-3
    self_tolerance: float = 5e-4
    self_band: float = 0.015
    # Open, thin-walled objects (FraxSettings.cavity_plug_mm): >= 0 collides with the object's
    # filled solid without the human hand's pocket (plug parts from cavity_plug_mm + 3 mm below its
    # surface; DexterousPipeline.run_clip builds them), so fingers wrapping a vessel cannot cross the
    # thin wall into its cavity. < 0: the convex parts of the wall only. The same depth as the
    # surface preset, so one solve serves as both the method and that preset's prior.
    cavity_plug_mm: float = 0.0
    # Hand collision samples: "surface" (link STL surface samples) or "convex_hull" (per-geom convex
    # hulls of non-excluded URDF collision elements, matching MuJoCo's mesh collision).
    collision_geometry: str = "surface"
    # Speed settings (:meth:`fast`; the defaults keep the method above). The Delaunay topology is rebuilt
    # every ``topo_stride`` frames (twice that far from the object, at most 2 on an articulated object) and
    # reused in between unless a point moves more than ``topo_disp_tol`` (m) from the frame it was built on.
    topo_stride: int = 1
    topo_disp_tol: float = 0.0
    # > 1: frames more than 3 frames from contact are solved every ``noncontact_stride``-th frame, the others
    # interpolated (PCHIP)
    noncontact_stride: int = 1
    # a hand without contact frames whose keypoints never come within ``idle_query`` (m) of the object's
    # parts skips the solve: palm frame from the keypoints, fingers from the geometric initializer
    idle_bypass: bool = False
    idle_query: float = 0.05
    # Ruiz equilibration of the QPs; False also moves the per-frame broad phase out of the iterations
    qp_ruiz: bool = True
    # The settings below act only through InteractionMeshRetargeter.frame_data's frame subsets and
    # solve_frames (the two-stage HOI hand stage); retarget, the dexterous method, does not read them.
    # Delaunay on every topology_stride-th frame of a solve; the frames in between keep its edges, with
    # their exp(-k d) weights taken at their own points.
    topology_stride: int = 1
    # The longest run of clip frames one Delaunay's edges cover (0: topology_stride consecutive frames).
    topology_span: int = 0
    # Wrist-range rows (solve_frames with a forearm): a row enters the QP within wrist_band of its bound
    # and holds the wrist wrist_margin inside it (both in units of the forearm direction's components).
    wrist_band: float = 0.05
    wrist_margin: float = 0.0
    topology_disp_tol: float = 0.0
    # iterations of frames away from the object (0: ``iters``) and of frames where the keypoints and the
    # nearby object points move less than ``smooth_disp_tol`` (m) from the previous frame
    # (``iters_smooth_clean`` after a frame with less than 0.5 mm of penetration; 0: ``iters``)
    iters_far: int = 0
    iters_smooth: int = 0
    iters_smooth_clean: int = 0
    smooth_disp_tol: float = 0.008

    @classmethod
    def fast(cls, **overrides: Any) -> "InteractionMeshSettings":
        """The ``keypoints_fast`` preset (HOI ``hand_first_fast``): fewer iterations, a looser convergence
        test, strided topology, idle hands without a solve and no Ruiz scaling."""
        return replace(cls(iters_first=14, iters=6, iters_far=2, iters_smooth=3, iters_smooth_clean=2,
                           smooth_disp_tol=0.005, warmup_iters_first=12, convergence=2.5e-3, pen_query=0.040,
                           topo_stride=4, topo_disp_tol=0.008, idle_bypass=True, qp_ruiz=False), **overrides)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


__all__ = ["FRAX_VARIANTS", "REMOVED_FRAX_SETTINGS", "FraxSettings", "InteractionMeshSettings", "SolverConfig", "TaskConfig",
           "frax_settings", "load_task_config", "task_config_dict"]
