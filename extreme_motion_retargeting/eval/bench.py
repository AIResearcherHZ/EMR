"""Benchmark clips: episode -> contact anchors -> (any retargeting method) -> App. G metrics."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch

from extreme_motion_retargeting.contact import ContactAnchors, PrecomputedContact, ProximityContact, anchors_from_source
from extreme_motion_retargeting.contact.sources import DEFAULT_PROXIMITY_THRESHOLD
from extreme_motion_retargeting.eval.metrics import (
    ClipMetrics,
    bodies_penetration_per_frame,
    evaluate_trajectory,
    penetration_per_frame,
)

CONTACT_MODES: tuple[str, ...] = ("binary", "pressure")


@dataclass
class BenchClip:
    """One synthetic clip with its contact force targets."""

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


@dataclass
class MethodRun:
    """One method on one clip: trajectory, metrics and timing (``fps`` = frames / solve s)."""

    method: str
    q: np.ndarray
    metrics: ClipMetrics
    seconds: float
    fps: float
    info: dict[str, Any] = field(default_factory=dict)


def clip_name(preset: str, seed: int, mode: str) -> str:
    """File stem of a clip, ``<preset>_s<seed>_<mode>``."""
    return f"{preset}_s{seed}_{mode}"


def contact_source(episode: Any, mode: str, threshold: float = DEFAULT_PROXIMITY_THRESHOLD) -> Any:
    """The contact source of a contact mode (see the module docstring)."""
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
    """Episode + anchors of one bench clip."""
    from extreme_motion_retargeting.human.synthetic import make_episode

    if mode not in CONTACT_MODES:
        raise ValueError(f"mode must be one of {CONTACT_MODES}, got {mode!r}")
    ep, t0 = make_episode(preset, seed=seed, contact_mode=mode, variation=variation), time.perf_counter()
    anc, dt = anchors_from_source(ep.hand, contact_source(ep, mode, threshold), pipeline), time.perf_counter() - t0
    if frames is not None:
        ep, anc = cut_clip(ep, anc, frames)
    return BenchClip(preset, seed, mode, ep, anc, dt)


def cut_clip(episode: Any, anchors: ContactAnchors, frames: Sequence[int] | slice) -> tuple[Any, ContactAnchors]:
    """Restrict an episode and its anchors to ``frames`` (hand, weights, object poses)."""
    idx = np.arange(episode.hand.num_frames)[frames] if isinstance(frames, slice) else np.asarray(frames)
    if callable(getattr(episode, "select_frames", None)):
        ep = episode.select_frames(idx)
    else:
        h, meta = episode.hand, dict(episode.meta)
        if "phase_per_frame" in meta:
            meta["phase_per_frame"] = [episode.meta["phase_per_frame"][i] for i in idx]
        opt = {
            k: (None if getattr(episode, k) is None else getattr(episode, k)[idx])
            for k in ("signed_distance", "joint_angles", "wrist_poses", "weights")
            if hasattr(episode, k)
        }
        ep = replace(
            episode,
            hand=replace(h, keypoints=h.keypoints[idx], vertices=h.vertices[idx], vertex_normals=h.vertex_normals[idx]),
            object_poses=episode.object_poses[idx],
            meta=meta,
            **opt,
        )
    return ep, ContactAnchors(
        list(anchors.region_names),
        anchors.c[idx],
        anchors.d[idx],
        anchors.F[idx],
        anchors.active[idx],
        anchors.fps,
        dict(anchors.meta),
    )


def evaluate_clip(robot: Any, q: np.ndarray, clip: BenchClip, name: str | None = None, **kwargs: Any) -> ClipMetrics:
    """App. G metrics of ``q[T, dof]``; Eq. 18 against the true object mesh (the union of its bodies for an articulated
    object).
    """
    ep = clip.episode
    if getattr(ep, "object_bodies", None):
        return evaluate_trajectory(
            robot,
            q,
            clip.anchors,
            object_bodies=list(ep.object_bodies),
            penetration_solids=clip.penetration_solid,
            name=name or clip.name,
            **kwargs,
        )
    if clip.penetration_solid is not None:
        kwargs.setdefault("penetration_solid", clip.penetration_solid)
    return evaluate_trajectory(
        robot,
        q,
        clip.anchors,
        object_mesh=ep.object_mesh,
        object_poses=ep.object_poses,
        name=name or clip.name,
        **kwargs,
    )


def human_eq18(clip: BenchClip, frame_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Eq. 18 of the demonstrating hand itself (its mesh vertices scored as surface samples)."""
    ep, v = clip.episode, np.asarray(clip.hand.vertices, np.float64)
    out: dict[str, Any] = {
        "human_pen_mm_median": None,
        "human_pen_mm_median_shell": None,
        "human_pen_mm_median_cavity": None,
    }
    if getattr(ep, "object_mesh", None) is None or v.ndim != 3 or v.shape[1] == 0:
        return out
    mask = np.asarray(np.asarray(clip.anchors.active, bool).any(axis=1) if frame_mask is None else frame_mask, bool)
    if getattr(ep, "object_bodies", None):
        pen, shell, cav = bodies_penetration_per_frame(v, list(ep.object_bodies), clip.penetration_solid)
        pen, shell, cav = pen * 1e3, shell * 1e3, (None if cav is None else cav * 1e3)
    else:
        shell = penetration_per_frame(v, ep.object_mesh, ep.object_poses) * 1e3
        pen, cav = shell, None
        if clip.penetration_solid is not None:
            from extreme_motion_retargeting.geometry.cavity import penetration_solid_per_frame

            cav = penetration_solid_per_frame(v, clip.penetration_solid, ep.object_poses) * 1e3
            pen = np.maximum(shell, cav)
    out.update(
        human_pen_mm_median_shell=float(np.median(shell[mask])) if mask.any() else None,
        human_pen_mm_max_shell=float(shell.max()) if len(shell) else None,
        human_pen_mm_median=float(np.median(pen[mask])) if mask.any() else None,
    )
    if cav is not None:
        out.update(
            human_pen_mm_median_cavity=float(np.median(cav[mask])) if mask.any() else None,
            human_pen_mm_max_cavity=float(cav.max()) if len(cav) else None,
        )
    return out


def to_jsonable(x: Any) -> Any:
    """Recursively convert numpy / torch values to JSON types (NaN and inf become None)."""
    x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [to_jsonable(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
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
