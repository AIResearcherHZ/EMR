"""Optional output smoothing of a solved locomotion trajectory (off by default; not part of the solve).

The solver's output can carry one-frame jerks at foot contact changes that show up when a motion is
played back at close range. :func:`smooth_trajectory` removes them after the solve, without touching
the solve itself:

1. a Savitzky-Golay filter (``window`` frames, polynomial ``order``) on the joints, the root position
   and the sign-aligned root quaternion (renormalised);
2. the joints are clipped back to their limits;
3. two guards: where the filtered pose brings two links closer than the solved pose and closer than
   allowed, or moves a joint faster than the solved motion and faster than its speed limit, the
   solved frames are kept, blended in smoothly around those frames;
4. a smooth root lift so the filter pushes nothing through the floor: per frame the robot's lowest
   point may not be lower than in the solved trajectory (or than the floor, where the solved
   trajectory is above it).

The blend weight of step 3 and the lift of step 4 are upper envelopes (the maximum over
``+-3 envelope_sigma`` frames, then a Gaussian of ``envelope_sigma`` frames over the same span), so
they are exact at the frames that need them and add no jerk themselves.

The window is in frames: 9 frames are 0.3 s at 30 fps. The filter trades a little tracking accuracy
(joint changes of about half a degree RMS on LAFAN1) for smoothness.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import savgol_filter

DEFAULT_WINDOW = 9
DEFAULT_ORDER = 2
DEFAULT_ENVELOPE_SIGMA = 2.0
GUARD_TOL = 1e-9  # m / rad: a pose counts as deeper in self-collision, a step as faster, beyond this
GUARD_PASSES = 50

FrameFn = Callable[[np.ndarray], np.ndarray]


def _envelope(need: np.ndarray, sigma: float) -> np.ndarray:
    """A smooth upper envelope of ``need`` ``[T]``: never smaller than it. The Gaussian reaches as far as
    the maximum does, so at every frame it averages values that are at least the need of that frame."""
    radius = int(np.ceil(3 * sigma))
    return gaussian_filter1d(maximum_filter1d(need, size=2 * radius + 1, mode="nearest"), sigma, mode="nearest",
                             radius=radius)


def _blend(solved: np.ndarray, smoothed: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``solved`` where ``weight`` is 1, ``smoothed`` where it is 0 (both exactly), a mix in between
    (quaternions sign-aligned, renormalised)."""
    out = smoothed.copy()
    full = weight >= 1.0 - 1e-9  # the envelope of a run of ones is 1 up to round-off
    out[full] = solved[full]
    mix = (weight > 0.0) & ~full
    out[mix] = solved[mix] + (1.0 - weight[mix, None]) * (smoothed[mix] - solved[mix])
    out[mix, 3:7] /= np.linalg.norm(out[mix, 3:7], axis=1, keepdims=True)
    return out


def smooth_trajectory(q: np.ndarray, lower: np.ndarray, upper: np.ndarray, lowest: FrameFn | None = None,
                      self_distance: FrameFn | None = None, max_step: np.ndarray | None = None,
                      window: int = DEFAULT_WINDOW,
                      order: int = DEFAULT_ORDER, envelope_sigma: float = DEFAULT_ENVELOPE_SIGMA,
                      ) -> tuple[np.ndarray, dict[str, Any]]:
    """Smooth a trajectory ``q`` ``[T, 7 + n]`` (base position, base wxyz quaternion, joints).

    Args:
        q: the solved trajectory.
        lower, upper: ``[n]`` joint limits (rad) the smoothed joints are clipped to.
        lowest: ``q [K, 7 + n] -> [K]`` height (m) of the robot's lowest point above the floor at
            ``z = 0``; ``None`` skips the floor lift.
        self_distance: ``q [K, 7 + n] -> [K]`` signed distance (m) of the closest pair of links that
            may not touch (negative: in collision); ``None`` skips the self-collision guard.
        max_step: ``[n]`` largest joint change per frame (rad; the speed limit over the frame rate);
            ``None`` skips the speed guard.
        window: filter length in frames (odd, > ``order``).
        order: polynomial order of the filter.
        envelope_sigma: Gaussian width (frames) of the floor lift and of the blend back to the solved
            frames.

    Returns:
        the smoothed trajectory (a new array; the quaternion signs follow ``q``) and its statistics:
        ``joint_change_rms_deg`` / ``joint_change_max_deg``, ``root_change_max_mm``, ``lift_max_mm``,
        ``below_solved_max_mm`` (how far the lowest point still is below the solved one or the floor;
        0), ``self_collision_frames_filtered`` / ``speed_limit_frames_filtered`` (frames the plain
        filter put deeper in self-collision / above the speed limit) and ``solved_frames_kept`` (frames
        returned fully to the solved pose; no frame of the result is deeper in self-collision or faster
        than both the solved one and the limit). Clips shorter than ``window + 2`` frames are returned
        unchanged (``skipped``).
    """
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 7:
        raise ValueError(f"q must be [T, 7 + n], got {q.shape}")
    if window % 2 != 1 or window <= order:
        raise ValueError(f"window must be odd and larger than order {order}, got {window}")
    if envelope_sigma <= 0:
        raise ValueError(f"envelope_sigma must be positive, got {envelope_sigma}")
    settings = {"window": int(window), "order": int(order), "envelope_sigma": float(envelope_sigma)}
    if len(q) < window + 2:
        return q.copy(), {**settings, "frames": int(len(q)), "skipped": True}
    lower, upper = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    sign = np.concatenate([[1.0], np.cumprod(np.where((q[1:, 3:7] * q[:-1, 3:7]).sum(axis=1) < 0, -1.0, 1.0))])
    solved = q.copy()
    solved[:, 3:7] *= sign[:, None]  # one continuous quaternion track
    smoothed = savgol_filter(solved, window, order, axis=0)
    smoothed[:, 3:7] /= np.linalg.norm(smoothed[:, 3:7], axis=1, keepdims=True)
    smoothed[:, 7:] = np.clip(smoothed[:, 7:], lower, upper)
    out = smoothed

    # Guards: the frames where the filter does something the solve would not have (two links closer than
    # allowed, a joint faster than allowed) keep the solved pose, blended in around them. Blended frames are
    # checked again, so the set only grows and the loop ends (at the latest with the solved clip).
    allowed = np.full(len(q), np.nan)  # min(solved self-distance, 0), computed where it is needed

    def colliding(frames: np.ndarray, poses: np.ndarray) -> np.ndarray:
        """The frames (of ``frames``, poses ``poses``) deeper in self-collision than the solved trajectory."""
        if self_distance is None or not len(frames):
            return np.zeros(0, dtype=np.int64)
        d = np.asarray(self_distance(poses), dtype=np.float64)
        cand = frames[d < -GUARD_TOL]
        todo = cand[np.isnan(allowed[cand])]
        if len(todo):
            allowed[todo] = np.minimum(np.asarray(self_distance(solved[todo]), dtype=np.float64), 0.0)
        return cand[d[d < -GUARD_TOL] < allowed[cand] - GUARD_TOL]

    step_cap = None if max_step is None else np.maximum(np.abs(np.diff(solved[:, 7:], axis=0)),
                                                        np.asarray(max_step, dtype=np.float64)) + GUARD_TOL

    def speeding(poses: np.ndarray) -> np.ndarray:
        """The frames on either side of a joint step larger than the solved step and than the limit."""
        if step_cap is None:
            return np.zeros(0, dtype=np.int64)
        over = np.flatnonzero((np.abs(np.diff(poses[:, 7:], axis=0)) > step_cap).any(axis=1))
        return np.union1d(over, over + 1)

    bad_c, bad_s = colliding(np.arange(len(q)), smoothed), speeding(smoothed)
    guard = {"self_collision_frames_filtered": int(len(bad_c)), "speed_limit_frames_filtered": int(len(bad_s))}
    bad = np.union1d(bad_c, bad_s)
    keep = np.zeros(len(q), dtype=bool)
    for _ in range(GUARD_PASSES):
        if not len(bad):
            break
        keep[bad] = True
        weight = _envelope(keep.astype(np.float64), envelope_sigma)
        out = _blend(solved, smoothed, weight)
        partly = np.flatnonzero((weight > 0.0) & ~keep)  # blended frames: neither solved nor filtered
        bad = np.union1d(colliding(partly, out[partly]), speeding(out))
        bad = bad[~keep[bad]]
    else:
        if len(bad):  # not settled: give the clip back as solved
            keep[:] = True
            out = solved.copy()
    guard["solved_frames_kept"] = int(keep.sum())

    lift = np.zeros(len(q))
    below = 0.0
    if lowest is not None:
        floor = np.minimum(np.asarray(lowest(solved), dtype=np.float64), 0.0)  # the height the lowest point keeps
        z = np.asarray(lowest(out), dtype=np.float64)
        need = np.maximum(0.0, floor - z)
        if need.max() > 0.0:
            lift = _envelope(need, envelope_sigma)
            out[:, 2] += lift
        below = float(np.maximum(0.0, floor - (z + lift)).max())  # the lift moves every point by the same height
    stats = {**settings, "frames": int(len(q)), "skipped": False, "floor_lift": lowest is not None,
             "self_collision_guard": self_distance is not None, "speed_guard": max_step is not None,
             "joint_change_rms_deg": float(np.degrees(np.sqrt(np.mean((out[:, 7:] - q[:, 7:]) ** 2)))) if q.shape[1] > 7 else 0.0,
             "joint_change_max_deg": float(np.degrees(np.abs(out[:, 7:] - q[:, 7:]).max())) if q.shape[1] > 7 else 0.0,
             "root_change_max_mm": float(1e3 * np.linalg.norm(out[:, :3] - q[:, :3], axis=1).max()),
             "lift_max_mm": float(1e3 * lift.max()), "below_solved_max_mm": 1e3 * below, **guard}
    out[:, 3:7] *= sign[:, None]
    return out, stats


__all__ = ["DEFAULT_ENVELOPE_SIGMA", "DEFAULT_ORDER", "DEFAULT_WINDOW", "smooth_trajectory"]
