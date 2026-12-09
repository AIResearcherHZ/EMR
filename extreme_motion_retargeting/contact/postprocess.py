"""Temporal clean-up of contact activity (App. A, last step)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from extreme_motion_retargeting.contact._segments import fill_runs, runs
from extreme_motion_retargeting.contact.anchors import ContactAnchors, region_charts, region_faces, snap_to_region
from extreme_motion_retargeting.human.hand import HumanHandSequence
from extreme_motion_retargeting.human.regions import REGION_INDEX

ONSET_SYNC_MODES: tuple[str, ...] = ("first", "last")


@dataclass(frozen=True)
class PostprocessConfig:
    """Durations (seconds) of the contact clean-up; converted to frames with the clip fps."""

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
        """Default configuration for a source kind (``"video"``, ``"pressure"``, ``"proximity"``)."""
        return cls(pre_roll=0.10) if kind == "video" else cls()

    def to_dict(self) -> dict[str, float | str]:
        """The durations (s) by name and the sync mode, as stored in ``ContactAnchors.meta["postprocess"]``."""
        return {
            **{k: float(getattr(self, k)) for k in ("min_on", "min_off", "onset_sync", "pre_roll")},
            "onset_sync_mode": self.onset_sync_mode,
        }

    def frames(self, fps: float) -> dict[str, int]:
        """The durations in whole frames at ``fps`` (rounded to the nearest frame)."""
        return {k: int(round(getattr(self, k) * fps)) for k in ("min_on", "min_off", "onset_sync", "pre_roll")}


def _as_mask(active: np.ndarray) -> np.ndarray:
    m = np.array(active, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"active must be [T, R], got shape {m.shape}")
    return m


def remove_blinks(active: np.ndarray, min_on: int, min_off: int) -> np.ndarray:
    """Remove contact blinks from ``active[T, R]``."""
    out = _as_mask(active)
    for r in range(out.shape[1]):
        col = out[:, r]
        for gs, ge in zip(*runs(~col), strict=True):
            if gs > 0 and ge < col.size and ge - gs < min_off:
                col[gs:ge] = True
        for os_, oe in zip(*runs(col), strict=True):
            if oe - os_ < min_on:
                col[os_:oe] = False
    return out


def synchronize_onsets(active: np.ndarray, window: int, mode: str = "first") -> np.ndarray:
    """Synchronize contact onsets within each grasp of ``active[T, R]``."""
    if mode not in ONSET_SYNC_MODES:
        raise ValueError(f"mode must be one of {ONSET_SYNC_MODES}, got {mode!r}")
    out = _as_mask(active)
    for s, e in zip(*runs(out.any(1)), strict=True):
        block = out[s:e]
        first = np.argmax(block, 0)
        group = np.nonzero(block.any(0) & (first <= window))[0]
        if mode == "first":
            for r in group[first[group] > 0]:
                block[: first[r], r] = True
        elif len(group) >= 2:
            last = int(first[group].max())
            for r in group:
                if first[r] < last and block[first[r] : last + 1, r].all():
                    block[first[r] : last, r] = False
    return out


def apply_pre_roll(active: np.ndarray, frames: int) -> np.ndarray:
    """Extend every on-run of ``active[T, R]`` backwards by ``frames`` (clipped at frame 0)."""
    out = _as_mask(active)
    if frames > 0:
        onset = out & ~np.concatenate([np.zeros_like(out[:1]), out[:-1]], axis=0)
        for k in range(1, min(frames, out.shape[0] - 1) + 1):
            out[:-k] |= onset[k:]
    return out


def postprocess_activity(active: np.ndarray, fps: float, config: PostprocessConfig) -> np.ndarray:
    """Blink removal, onset synchronization and pre-roll (in that order) on ``active[T, R]``."""
    n = config.frames(fps)
    return remove_blinks(
        apply_pre_roll(
            synchronize_onsets(
                remove_blinks(active, n["min_on"], n["min_off"]), n["onset_sync"], config.onset_sync_mode
            ),
            n["pre_roll"],
        ),
        0,
        n["min_off"],
    )


def postprocess_anchors(
    anchors: ContactAnchors, hand: HumanHandSequence, config: PostprocessConfig | None = None
) -> ContactAnchors:
    """Apply :func:`postprocess_activity` to ``anchors`` and fill newly active frames."""
    config = config or PostprocessConfig()
    if hand.num_frames != anchors.num_frames:
        raise ValueError("hand and anchors must have the same number of frames")
    new_active = postprocess_activity(anchors.active, anchors.fps, config)
    rot, origin = region_charts(hand)
    faces, c, d, force = region_faces(hand), anchors.c.copy(), anchors.d.copy(), anchors.F.copy()
    for j, name in enumerate(anchors.region_names):
        r, added_all = REGION_INDEX[name], new_active[:, j] & ~anchors.active[:, j]
        if not added_all.any():
            continue
        values = np.concatenate(
            [
                np.einsum("tcd,tc->td", rot[:, r], c[:, j] - origin[:, r]),
                np.einsum("tcd,tc->td", rot[:, r], d[:, j]),
                force[:, j, None],
            ],
            axis=1,
        )
        t = np.nonzero(added_all)[0]
        v = fill_runs(values, anchors.active[:, j] & new_active[:, j], new_active[:, j])[t]
        c[t, j] = snap_to_region(hand, r, t, origin[t, r] + np.einsum("tcd,td->tc", rot[t, r], v[:, :3]), faces[r])
        d_new = np.einsum("tcd,td->tc", rot[t, r], v[:, 3:6])
        d[t, j], force[t, j] = (
            np.where((np.linalg.norm(d_new, axis=-1) < 1e-6)[:, None], rot[t, r, :, 2], d_new),
            v[:, 6],
        )
    return replace(
        anchors, c=c, d=d, F=force, active=new_active, meta={**anchors.meta, "postprocess": config.to_dict()}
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
