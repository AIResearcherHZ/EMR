"""Temporal clean-up of contact activity (App. A, last step).

App. A: "short contact blinks are removed, contact onsets within each grasp are
synchronized, and video-derived contacts are given a short temporal pre-roll". The paper
gives no values or exact rules; everything below is a documented choice.

ASSUMPTION: the mask operations act on ``active[T, R]`` and are applied in the order
:func:`remove_blinks` -> :func:`synchronize_onsets` -> :func:`apply_pre_roll`, followed by a
second gap fill (``min_off``), because the pre-roll can shorten a kept gap into a blink.
The result is a fixed point of :func:`remove_blinks`.

The pipeline (:func:`extreme_motion_retargeting.contact.pipeline.anchors_from_source`) cleans the measured activity
first and hands the cleaned mask to :func:`extreme_motion_retargeting.contact.anchors.extract_anchors`, so the App. A
step (ii) moving average runs over the cleaned contact segments (a contact with one-frame
dropouts is smoothed as one segment).
ASSUMPTION: :func:`postprocess_anchors` applies the same clean-up to existing
:class:`ContactAnchors` (no access to the vertex weights) and fills the frames that become
active: chart coordinates (App. A step i) of ``c`` and ``d`` and the force are interpolated
linearly between the neighbouring measured frames of the same contact segment (held constant
before the first / after the last one), mapped back with that frame's pad chart and snapped
onto the hand surface, so filled anchors stay on the pad and move with the hand.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from extreme_motion_retargeting.contact._segments import fill_runs, runs
from extreme_motion_retargeting.contact.anchors import ContactAnchors, region_charts, region_faces, snap_to_region
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import REGION_INDEX

# Where the onsets of a synchronized group go (:func:`synchronize_onsets`).
ONSET_SYNC_MODES: tuple[str, ...] = ("first", "last")


@dataclass(frozen=True)
class PostprocessConfig:
    """Durations (seconds) of the contact clean-up; converted to frames with the clip fps.

    ASSUMPTION (all values; the paper only says "short"):
        min_on: on-runs shorter than this are removed (0.1 s = 3 frames at 30 fps).
        min_off: off-gaps shorter than this between two on-runs are filled (0.1 s).
        onset_sync: onsets within this time of the first onset of their grasp form one
            group whose onsets are synchronized (0.2 s = 6 frames at 30 fps).
        onset_sync_mode: where a group's onsets go (:func:`synchronize_onsets`).
            ``"last"`` (default): every onset of the group is delayed to the group's last
            onset, so every active frame is a measured contact. ``"first"``: every onset is
            moved forward to the group's first onset.
            "last" is the default because "first" switches regions on while their finger is
            still closing in, centimetres off the object: such anchors put the pseudo-object's
            hull inside the demonstrating hand (App. D expects "the demonstrating hand wraps
            the hull with little penetration"), and the hard penetration test then rejects
            every pose that reaches the held anchors.
        pre_roll: every on-run is extended backwards by this much; 0 except for video
            sources (see :meth:`for_source`).
    """

    min_on: float = 0.10
    min_off: float = 0.10
    onset_sync: float = 0.20
    pre_roll: float = 0.0
    onset_sync_mode: str = "last"

    def __post_init__(self) -> None:
        if self.onset_sync_mode not in ONSET_SYNC_MODES:
            raise ValueError(f"onset_sync_mode must be one of {ONSET_SYNC_MODES}, got {self.onset_sync_mode!r}")

    @classmethod
    def for_source(cls, kind: str) -> PostprocessConfig:
        """Default configuration for a source kind (``"video"``, ``"pressure"``, ``"proximity"``).

        ASSUMPTION: video contacts get a 0.1 s pre-roll, compensating for a video contact
        model that flags contact only once the touch is visible; the other sources none.
        """
        return cls(pre_roll=0.10) if kind == "video" else cls()

    def to_dict(self) -> dict[str, float | str]:
        """The durations (s) by name and the sync mode, as stored in ``ContactAnchors.meta["postprocess"]``."""
        out: dict[str, float | str] = {k: float(getattr(self, k)) for k in ("min_on", "min_off", "onset_sync", "pre_roll")}
        out["onset_sync_mode"] = self.onset_sync_mode
        return out

    def frames(self, fps: float) -> dict[str, int]:
        """The durations in whole frames at ``fps`` (rounded to the nearest frame)."""
        return {k: int(round(getattr(self, k) * fps)) for k in ("min_on", "min_off", "onset_sync", "pre_roll")}


def _as_mask(active: np.ndarray) -> np.ndarray:
    m = np.array(active, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"active must be [T, R], got shape {m.shape}")
    return m


def remove_blinks(active: np.ndarray, min_on: int, min_off: int) -> np.ndarray:
    """Remove contact blinks from ``active[T, R]``.

    ASSUMPTION: first every off-gap shorter than ``min_off`` frames that lies between two on-runs of the
    same region is filled (dropouts within a contact); then every on-run shorter than
    ``min_on`` frames is removed (spurious touches). Gaps at the clip ends are not filled.
    """
    out = _as_mask(active)
    for r in range(out.shape[1]):
        col = out[:, r]
        s, e = runs(~col)
        for gs, ge in zip(s, e, strict=True):
            if gs > 0 and ge < col.size and ge - gs < min_off:
                col[gs:ge] = True
        s, e = runs(col)
        for os_, oe in zip(s, e, strict=True):
            if oe - os_ < min_on:
                col[os_:oe] = False
    return out


def synchronize_onsets(active: np.ndarray, window: int, mode: str = "first") -> np.ndarray:
    """Synchronize contact onsets within each grasp of ``active[T, R]``.

    ASSUMPTION: a grasp is a maximal run of frames in which at least one region is active.
    The regions whose first onset in a grasp lies at most ``window`` frames after the
    grasp's first onset form one group, so the fingers that close together in the
    demonstration engage together. ``mode="first"``: every region of the group is switched
    on from the grasp's first onset. ``mode="last"``: every region of the group is switched
    off until the group's last onset (a region whose first contact run ends before that
    frame is left unchanged, so no contact is deleted). Later onsets (re-grasps, finger
    gaiting) and all releases are left unchanged.
    """
    if mode not in ONSET_SYNC_MODES:
        raise ValueError(f"mode must be one of {ONSET_SYNC_MODES}, got {mode!r}")
    out = _as_mask(active)
    gs, ge = runs(out.any(axis=1))
    for s, e in zip(gs, ge, strict=True):
        block = out[s:e]
        has = block.any(axis=0)
        first = np.argmax(block, axis=0)
        group = np.nonzero(has & (first <= window))[0]
        if mode == "first":
            for r in group[first[group] > 0]:
                block[: first[r], r] = True
            continue
        if len(group) < 2:
            continue
        last = int(first[group].max())
        for r in group:
            if first[r] < last and block[first[r] : last + 1, r].all():
                block[first[r] : last, r] = False
    return out


def apply_pre_roll(active: np.ndarray, frames: int) -> np.ndarray:
    """Extend every on-run of ``active[T, R]`` backwards by ``frames`` (clipped at frame 0)."""
    out = _as_mask(active)
    if frames <= 0:
        return out
    onset = out & ~np.concatenate([np.zeros_like(out[:1]), out[:-1]], axis=0)
    for k in range(1, min(frames, out.shape[0] - 1) + 1):
        out[:-k] |= onset[k:]
    return out


def postprocess_activity(active: np.ndarray, fps: float, config: PostprocessConfig) -> np.ndarray:
    """Blink removal, onset synchronization and pre-roll (in that order) on ``active[T, R]``.

    The gaps the pre-roll shortens below ``min_off`` are filled afterwards (module docstring).
    """
    n = config.frames(fps)
    out = remove_blinks(active, n["min_on"], n["min_off"])
    out = synchronize_onsets(out, n["onset_sync"], config.onset_sync_mode)
    out = apply_pre_roll(out, n["pre_roll"])
    return remove_blinks(out, 0, n["min_off"])


def postprocess_anchors(
    anchors: ContactAnchors, hand: HumanHandSequence, config: PostprocessConfig | None = None
) -> ContactAnchors:
    """Apply :func:`postprocess_activity` to ``anchors`` and fill newly active frames.

    Frames switched off lose their anchor. Frames switched on get chart coordinates, chart
    direction and force interpolated within their contact segment from the measured frames
    (module docstring), mapped back with that frame's pad chart and snapped onto the region.
    """
    config = config or PostprocessConfig()
    if hand.num_frames != anchors.num_frames:
        raise ValueError("hand and anchors must have the same number of frames")
    new_active = postprocess_activity(anchors.active, anchors.fps, config)
    rot, origin = region_charts(hand)
    faces = region_faces(hand)
    c, d, force = anchors.c.copy(), anchors.d.copy(), anchors.F.copy()

    for j, name in enumerate(anchors.region_names):
        r = REGION_INDEX[name]
        measured = anchors.active[:, j] & new_active[:, j]
        added_all = new_active[:, j] & ~anchors.active[:, j]
        if not added_all.any():
            continue
        # Measured values in chart coordinates: c_local = R^T (c - o), d_local = R^T d.
        c_loc = np.einsum("tcd,tc->td", rot[:, r], c[:, j] - origin[:, r])
        d_loc = np.einsum("tcd,tc->td", rot[:, r], d[:, j])
        values = np.concatenate([c_loc, d_loc, force[:, j, None]], axis=1)  # [T, 7]
        t = np.nonzero(added_all)[0]
        v = fill_runs(values, measured, new_active[:, j])[t]
        points = origin[t, r] + np.einsum("tcd,td->tc", rot[t, r], v[:, :3])
        c[t, j] = snap_to_region(hand, r, t, points, faces[r])
        d_new = np.einsum("tcd,td->tc", rot[t, r], v[:, 3:6])
        degenerate = np.linalg.norm(d_new, axis=-1) < 1e-6  # opposing directions averaged out
        d[t, j] = np.where(degenerate[:, None], rot[t, r, :, 2], d_new)
        force[t, j] = v[:, 6]

    return replace(
        anchors,
        c=c,
        d=d,
        F=force,
        active=new_active,
        meta={**anchors.meta, "postprocess": config.to_dict()},
    )


__all__ = [
    "ONSET_SYNC_MODES",
    "PostprocessConfig",
    "apply_pre_roll",
    "postprocess_activity",
    "postprocess_anchors",
    "remove_blinks",
    "synchronize_onsets",
]
