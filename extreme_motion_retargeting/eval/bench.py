"""Benchmark clips: episode -> contact anchors -> (any retargeting method) -> App. G metrics.

One *bench clip* is a demonstration episode (a scripted synthetic episode of
:mod:`extreme_motion_retargeting.human.synthetic`, or a GRAB sequence via
:mod:`extreme_motion_retargeting.eval.grab_bench`) with its contact force targets
(:func:`extreme_motion_retargeting.contact.anchors_from_source`):

* ``"binary"`` (video-like): :class:`extreme_motion_retargeting.contact.ProximityContact` with
  HACO's 10 mm rule (Sec. 3.2) on the true object mesh, App. A clean-up, whole-clip grasp balance.
* ``"pressure"`` (glove-like): the episode's taxel-style pressure weights
  (``max(0, (2 mm - d) / 2 mm)``) as a ``"pressure"`` source, clean-up, calibrated
  pressure forces.

Every method is graded by :func:`evaluate_clip` (App. G metrics) against the same stored
anchors; the penetration of Eq. 18 is scored against the true object mesh, which no method
sees.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import torch

from extreme_motion_retargeting.contact import ContactAnchors, PrecomputedContact, ProximityContact, anchors_from_source
from extreme_motion_retargeting.contact.sources import DEFAULT_PROXIMITY_THRESHOLD
from extreme_motion_retargeting.eval.metrics import ClipMetrics, evaluate_trajectory

CONTACT_MODES: tuple[str, ...] = ("binary", "pressure")
@dataclass
class BenchClip:
    """One synthetic clip with its contact force targets.

    Attributes:
        preset, seed, mode: episode settings (``mode`` in :data:`CONTACT_MODES`).
        episode: the :class:`extreme_motion_retargeting.human.synthetic.SyntheticEpisode`.
        anchors: per-region :class:`extreme_motion_retargeting.contact.ContactAnchors` (forces in N).
        anchor_seconds: time spent on the contact pipeline.
        label: optional clip name overriding :func:`clip_name` (e.g. a GRAB sequence,
            :mod:`extreme_motion_retargeting.eval.grab_bench`).
        penetration_solid: optional :class:`extreme_motion_retargeting.geometry.cavity.FilledSolid` of the object
            with its open cavity filled; Eq. 18 then also scores depth below it (GRAB
            thin-walled objects, :mod:`extreme_motion_retargeting.eval.grab_bench`). For an episode
            with ``object_bodies``: a list with one solid (or None) per body.
    """

    preset: str
    seed: int
    mode: str
    episode: Any
    anchors: ContactAnchors
    anchor_seconds: float = 0.0
    label: str | None = None
    penetration_solid: Any = None

    @property
    def name(self) -> str:
        return self.label if self.label is not None else clip_name(self.preset, self.seed, self.mode)

    @property
    def hand(self) -> Any:
        return self.episode.hand

    @property
    def num_frames(self) -> int:
        return int(self.episode.hand.num_frames)


def clip_name(preset: str, seed: int, mode: str) -> str:
    """File stem of a clip, ``<preset>_s<seed>_<mode>``."""
    return f"{preset}_s{seed}_{mode}"


def contact_source(episode: Any, mode: str, threshold: float = DEFAULT_PROXIMITY_THRESHOLD) -> Any:
    """The contact source of a contact mode (see the module docstring).

    ASSUMPTION: the video-like bed uses geometric proximity on the true mesh (kind
    ``"proximity"``: grasp balance, no video pre-roll) in place of a Vid-HACO prediction,
    with HACO's 10 mm labelling threshold (Sec. 3.2), the rule the synthetic binary weights
    already follow. The glove-like bed reads the episode's pressure weights directly.
    """
    if mode == "binary":
        return ProximityContact(episode.object_mesh, episode.object_poses, threshold=threshold)
    if mode == "pressure":
        if episode.meta.get("contact_mode") != "pressure":
            raise ValueError("a pressure clip needs an episode made with contact_mode='pressure'")
        return PrecomputedContact(episode.weights, kind="pressure")
    raise ValueError(f"mode must be one of {CONTACT_MODES}, got {mode!r}")


def make_clip(
    preset: str,
    seed: int,
    mode: str,
    *,
    threshold: float = DEFAULT_PROXIMITY_THRESHOLD,
    variation: float = 1.0,
    frames: Sequence[int] | slice | None = None,
    pipeline: Any = None,
) -> BenchClip:
    """Episode + anchors of one bench clip.

    Args:
        pipeline: optional :class:`extreme_motion_retargeting.contact.pipeline.ContactPipelineConfig` (default:
            the pipeline defaults).
        frames: optional frame subset (e.g. ``slice(20, 40)`` for a short test clip). The
            anchors are extracted on the whole episode first (the App. A smoothing and the
            grasp balance are whole-clip operations) and then cut.
    """
    from extreme_motion_retargeting.human.synthetic import make_episode

    if mode not in CONTACT_MODES:
        raise ValueError(f"mode must be one of {CONTACT_MODES}, got {mode!r}")
    episode = make_episode(preset, seed=seed, contact_mode=mode, variation=variation)
    t0 = time.perf_counter()
    anchors = anchors_from_source(episode.hand, contact_source(episode, mode, threshold), pipeline)
    seconds = time.perf_counter() - t0
    if frames is not None:
        episode, anchors = cut_clip(episode, anchors, frames)
    return BenchClip(preset, seed, mode, episode, anchors, seconds)


def cut_clip(episode: Any, anchors: ContactAnchors, frames: Sequence[int] | slice) -> tuple[Any, ContactAnchors]:
    """Restrict an episode and its anchors to ``frames`` (hand, weights, object poses).

    Episodes that know how to cut themselves (a ``select_frames(idx)`` method, e.g.
    :class:`extreme_motion_retargeting.datasets.grab.GrabEpisode`) are cut by that method; synthetic episodes
    (:class:`extreme_motion_retargeting.human.synthetic.SyntheticEpisode`) are cut field by field.
    """
    from dataclasses import replace

    idx = np.arange(episode.hand.num_frames)[frames] if isinstance(frames, slice) else np.asarray(frames)
    if callable(getattr(episode, "select_frames", None)):
        ep = episode.select_frames(idx)
    else:
        h = episode.hand
        hand = replace(h, keypoints=h.keypoints[idx], vertices=h.vertices[idx], vertex_normals=h.vertex_normals[idx])
        meta = dict(episode.meta)
        if "phase_per_frame" in meta:
            meta["phase_per_frame"] = [episode.meta["phase_per_frame"][i] for i in idx]
        opt = {k: (None if getattr(episode, k) is None else getattr(episode, k)[idx])
               for k in ("signed_distance", "joint_angles", "wrist_poses", "weights") if hasattr(episode, k)}
        ep = replace(episode, hand=hand, object_poses=episode.object_poses[idx], meta=meta, **opt)
    anc = ContactAnchors(
        region_names=list(anchors.region_names), c=anchors.c[idx], d=anchors.d[idx], F=anchors.F[idx],
        active=anchors.active[idx], fps=anchors.fps, meta=dict(anchors.meta),
    )
    return ep, anc


def evaluate_clip(robot: Any, q: np.ndarray, clip: BenchClip, name: str | None = None, **kwargs: Any) -> ClipMetrics:
    """App. G metrics of ``q[T, dof]``; Eq. 18 against the true object mesh (the union of its
    bodies for an articulated object)."""
    ep = clip.episode
    if getattr(ep, "object_bodies", None):
        return evaluate_trajectory(robot, q, clip.anchors, object_bodies=list(ep.object_bodies),
                                   penetration_solids=clip.penetration_solid, name=name or clip.name, **kwargs)
    if clip.penetration_solid is not None:
        kwargs.setdefault("penetration_solid", clip.penetration_solid)
    return evaluate_trajectory(
        robot, q, clip.anchors, object_mesh=ep.object_mesh, object_poses=ep.object_poses,
        name=name or clip.name, **kwargs,
    )


@dataclass
class MethodRun:
    """One method on one clip: trajectory, metrics and timing (``fps`` = frames / solve s)."""

    method: str
    q: np.ndarray
    metrics: ClipMetrics
    seconds: float
    fps: float
    info: dict[str, Any] = field(default_factory=dict)


def human_eq18(clip: BenchClip, frame_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Eq. 18 of the demonstrating hand itself (its mesh vertices scored as surface samples).

    The reference for the robot's penetration: the same object mesh, poses and (when the clip
    has one) cavity-filled solid as :func:`evaluate_clip`. Medians run over ``frame_mask``
    (default: frames with an active anchor, the frames of ``pen_mm_median``). Returns
    ``human_pen_mm_median`` (the reading used by Eq. 18 for the clip: shell, or the maximum of
    shell and cavity-filled solid), ``human_pen_mm_median_shell`` and
    ``human_pen_mm_median_cavity`` (None without a filled solid), and the all-frame maxima.
    """
    from extreme_motion_retargeting.eval.metrics import penetration_per_frame

    ep = clip.episode
    v = np.asarray(clip.hand.vertices, np.float64)
    out: dict[str, Any] = {"human_pen_mm_median": None, "human_pen_mm_median_shell": None,
                           "human_pen_mm_median_cavity": None}
    if getattr(ep, "object_mesh", None) is None or v.ndim != 3 or v.shape[1] == 0:
        return out
    if frame_mask is None:
        frame_mask = np.asarray(clip.anchors.active, bool).any(axis=1)
    mask = np.asarray(frame_mask, bool)
    if getattr(ep, "object_bodies", None):
        from extreme_motion_retargeting.eval.metrics import bodies_penetration_per_frame

        pen, shell, cav = bodies_penetration_per_frame(v, list(ep.object_bodies), clip.penetration_solid)
        pen, shell = pen * 1e3, shell * 1e3
        out["human_pen_mm_median_shell"] = float(np.median(shell[mask])) if mask.any() else None
        out["human_pen_mm_max_shell"] = float(shell.max()) if len(shell) else None
        if cav is not None:
            cav = cav * 1e3
            out["human_pen_mm_median_cavity"] = float(np.median(cav[mask])) if mask.any() else None
            out["human_pen_mm_max_cavity"] = float(cav.max()) if len(cav) else None
        out["human_pen_mm_median"] = float(np.median(pen[mask])) if mask.any() else None
        return out
    shell = penetration_per_frame(v, ep.object_mesh, ep.object_poses) * 1e3
    pen = shell
    out["human_pen_mm_median_shell"] = float(np.median(shell[mask])) if mask.any() else None
    out["human_pen_mm_max_shell"] = float(shell.max()) if len(shell) else None
    if clip.penetration_solid is not None:
        from extreme_motion_retargeting.geometry.cavity import penetration_solid_per_frame

        cav = penetration_solid_per_frame(v, clip.penetration_solid, ep.object_poses) * 1e3
        pen = np.maximum(shell, cav)
        out["human_pen_mm_median_cavity"] = float(np.median(cav[mask])) if mask.any() else None
        out["human_pen_mm_max_cavity"] = float(cav.max()) if len(cav) else None
    out["human_pen_mm_median"] = float(np.median(pen[mask])) if mask.any() else None
    return out


def to_jsonable(x: Any) -> Any:
    """Recursively convert numpy / torch values to JSON types (NaN and inf become None)."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


__all__ = [
    "CONTACT_MODES",
    "BenchClip",
    "MethodRun",
    "clip_name",
    "contact_source",
    "cut_clip",
    "evaluate_clip",
    "human_eq18",
    "make_clip",
    "to_jsonable",
]
