"""Zero-phase Savitzky-Golay post-filter of a retargeted trajectory (CARD Sec. 3.3)."""

from __future__ import annotations

import numpy as np
import torch
from scipy.signal import savgol_filter

from extreme_motion_retargeting.geometry.rotations import axis_angle_nearest


def savgol_trajectory(q: np.ndarray, window: int = 15, order: int = 3, mode: str = "interp",
                      frame: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Zero-phase Savitzky-Golay filter of ``q[T, dof]`` along time (``[t, omega, theta]``).

    ``omega`` is first re-charted frame to frame to the axis-angle representative nearest the
    previous one (continuous chart) so the filter never averages across a ``2 pi`` jump.
    ASSUMPTION: clips shorter than the window use the largest odd window that fits (no
    filtering if that is not longer than ``order``).

    ``frame = (R [T, 3, 3], p [T, 3])``: a moving frame (the object's pose per frame). The wrist
    pose is then filtered relative to it and moved back, so smoothing does not make the hand lag
    an object that moves fast (a hammer strike: the world-frame filter shifts the wrist by 25 mm
    against the object and the fingers pass through the handle). The joints are filtered the same way
    with or without ``frame``.
    """
    q = np.asarray(q, np.float64).copy()
    T = len(q)
    if frame is not None:
        from scipy.spatial.transform import Rotation

        R, p = np.asarray(frame[0], np.float64), np.asarray(frame[1], np.float64)
        Rw = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
        q[:, :3] = np.einsum("tji,tj->ti", R, q[:, :3] - p)
        q[:, 3:6] = Rotation.from_matrix(np.einsum("tji,tjk->tik", R, Rw)).as_rotvec()
    if T > 1:
        w = torch.as_tensor(q[:, 3:6])
        for t in range(1, T):
            w[t] = axis_angle_nearest(w[t], w[t - 1])
        q[:, 3:6] = w.numpy()
    win = min(int(window), T if T % 2 == 1 else T - 1)
    if win > order:
        q = savgol_filter(q, window_length=win, polyorder=order, axis=0, mode=mode)
    if frame is not None:
        Rf = Rotation.from_rotvec(q[:, 3:6]).as_matrix()
        q[:, :3] = np.einsum("tij,tj->ti", R, q[:, :3]) + p
        w = torch.as_tensor(Rotation.from_matrix(np.einsum("tij,tjk->tik", R, Rf)).as_rotvec())
        for t in range(1, T):
            w[t] = axis_angle_nearest(w[t], w[t - 1])
        q[:, 3:6] = w.numpy()
    return q


def _pose_rows(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """``[T, 7]`` rows ``(p, unit quaternion)`` with the quaternion's sign kept continuous frame to frame
    (no chart singularity, whatever the clip's total rotation)."""
    from scipy.spatial.transform import Rotation

    qt = Rotation.from_matrix(R).as_quat()
    for t in range(1, len(qt)):
        if np.dot(qt[t], qt[t - 1]) < 0:
            qt[t] = -qt[t]
    return np.concatenate([p, qt], 1)


def _fill(a: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """``a`` with the rows not in ``keep`` replaced by linear interpolation of the kept rows."""
    out = a.copy()
    bad, ok = np.flatnonzero(~keep), np.flatnonzero(keep)
    for j in range(a.shape[1]):
        out[bad, j] = np.interp(bad, ok, a[ok, j])
    return out


def _residual(x: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: rotation angle (deg) between the rows' quaternions and origin distance (mm)."""
    qf = fit[:, 3:] / np.linalg.norm(fit[:, 3:], axis=1, keepdims=True)
    c = np.clip(np.abs(np.sum(qf * x[:, 3:], 1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(c)), 1e3 * np.linalg.norm(x[:, :3] - fit[:, :3], axis=1)


def smooth_pose(R: np.ndarray, p: np.ndarray, window: int, order: int = 3, ref: tuple | None = None,
                held: np.ndarray | None = None, spike_k: float = 4.0, spike_floor_deg: float = 3.0,
                spike_floor_mm: float = 2.0, spike_iters: int = 2) -> tuple[np.ndarray, np.ndarray, float]:
    """A smoothed copy of a pose trajectory ``(R [T, 3, 3], p [T, 3])`` for use as the output filter's
    frame (:func:`savgol_trajectory`): the object's motion without its tracking noise.

    Mocap object poses jitter frame to frame (GRAB small or symmetric objects: rotation noise of
    7-17 deg and single-frame jumps of 70-145 deg, while the hand holding them is steady), and a
    wrist filtered relative to the raw pose inherits all of it. A frame is a jump when its pose leaves
    a Savitzky-Golay fit of the clip by more than ``spike_k`` robust standard deviations (and more than
    the floors); such frames are replaced by the other frames' interpolation (``spike_iters`` rounds),
    then the pose is filtered with Savitzky-Golay (``window``, ``order``; quaternions with a continuous
    sign, normalised).

    ``ref = (R [T, 3, 3], p [T, 3])``: the hand's pose (e.g. the keypoint prior's wrist) and ``held``
    (bool ``[T]``, frames with contact): while the hand holds the object a frame counts as a jump only
    when it also leaves the fit of the object's pose relative to the hand, so a fast real motion of the
    held object (a hammer strike: the hand moves with it) is kept and only the object's own jumps go.

    Returns ``(R, p, fraction of frames replaced)``; a clip no longer than ``order + 1`` frames comes back
    as given."""
    from scipy.ndimage import binary_dilation
    from scipy.spatial.transform import Rotation

    R, p = np.asarray(R, np.float64), np.asarray(p, np.float64)
    T = len(R)
    win = min(int(window), T if T % 2 == 1 else T - 1)
    if win <= order + 1:
        return R.copy(), p.copy(), 0.0
    x = _pose_rows(R, p)
    xr = None
    if ref is not None and held is not None and np.any(held):
        Rh, ph = np.asarray(ref[0], np.float64), np.asarray(ref[1], np.float64)
        xr = _pose_rows(np.einsum("tji,tjk->tik", Rh, R), np.einsum("tji,tj->ti", Rh, p - ph))
        held = binary_dilation(np.asarray(held, bool), np.ones(win, bool))  # a window around each contact

    def jumps(a: np.ndarray, good: np.ndarray, sel: np.ndarray) -> np.ndarray:
        fit = savgol_filter(_fill(a, good), win, order, axis=0, mode="interp")
        e_deg, e_mm = _residual(a, fit)
        m = good & sel if np.any(good & sel) else good
        tol_deg = max(spike_floor_deg, spike_k * 1.4826 * float(np.median(e_deg[m])))
        tol_mm = max(spike_floor_mm, spike_k * 1.4826 * float(np.median(e_mm[m])))
        return (e_deg > tol_deg) | (e_mm > tol_mm)

    good = np.ones(T, bool)
    every = np.ones(T, bool)
    for _ in range(spike_iters):
        bad = jumps(x, good, every)
        if xr is not None:
            bad &= jumps(xr, good, held) | ~held
        good = ~bad
        if good.sum() < order + 2:  # nothing to hold on to: smooth as it is
            good[:] = True
            break
    xs = savgol_filter(_fill(x, good), win, order, axis=0, mode="interp")
    qs = xs[:, 3:] / np.linalg.norm(xs[:, 3:], axis=1, keepdims=True)
    return Rotation.from_quat(qs).as_matrix(), xs[:, :3], float(np.mean(~good))


def _palm_frame(k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per frame ``(R [T, 3, 3], origin [T, 3])`` of a hand from keypoints ``[T, 21, 3]`` (wrist, index and
    pinky knuckles)."""
    from extreme_motion_retargeting.human.regions import INDEX_MCP, PINKY_MCP, WRIST

    w, i, p = k[:, WRIST], k[:, INDEX_MCP], k[:, PINKY_MCP]
    x = 0.5 * (i + p) - w
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    z = np.cross(i - w, p - w)
    z -= np.sum(z * x, 1, keepdims=True) * x
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    return np.stack([x, np.cross(z, x), z], 2), w


def follow_weight(R: np.ndarray, p: np.ndarray, Rs: np.ndarray, ps: np.ndarray, keypoints: np.ndarray,
                  held: np.ndarray, gate_mm: tuple[float, float] = (1.0, 3.0),
                  ratio: tuple[float, float] = (0.6, 1.2), erode: int = 9) -> np.ndarray:
    """Per frame weight in ``[0, 1]`` of the RAW object pose ``(R, p)`` against its denoised copy ``(Rs, ps)``
    (:func:`smooth_pose`) as the output filter's frame: 1 where what the denoising removes is motion the human
    hand shares (a shaken bottle, a hammer strike), 0 where the object moves on its own (tracking noise).

    At the hand's wrist and index / pinky knuckles (``keypoints [T, 21, 3]``, the human input):
    ``m`` = how far the denoised pose moves these points (mm) and ``e`` = how far the object's pose RELATIVE to
    the hand (:func:`_palm_frame`) departs at these points from the mean of its poses 1 and 2 frames earlier
    and later (the larger of the two; a jump of one or two frames counts in full, a smooth motion hardly).
    The relative pose is smooth while the hand moves with the object, so ``e`` is small however fast that
    motion is; object tracking noise is the same in the relative pose, so ``e`` is about ``m``. Weight
    ``a = ramp(e / (m + 0.5 mm))``: 1 up to ``ratio[0]``, 0 from ``ratio[1]``, times a gate that is 0 below
    ``gate_mm[0]`` and 1 above ``gate_mm[1]`` (where the two frames hardly differ the denoised one is kept, the
    jitter fix's default), only on frames held (bool ``[T]``, dilated by 2 frames); then a minimum over ``erode``
    frames (a frame within 4 frames of a jump keeps the denoised pose: a jump of a few frames shows only at its
    edges) and a 5-frame mean (no snap between the frames)."""
    from scipy.ndimage import binary_dilation, minimum_filter1d, uniform_filter1d

    R, p, Rs, ps = (np.asarray(x, np.float64) for x in (R, p, Rs, ps))
    kall = np.asarray(keypoints, np.float64)
    T = len(R)
    held = np.asarray(held, bool)
    if T < 3 or not np.any(held):
        return np.zeros(T)
    from extreme_motion_retargeting.human.regions import INDEX_MCP, PINKY_MCP, WRIST

    k = kall[:, [WRIST, INDEX_MCP, PINKY_MCP]]
    loc = np.einsum("tji,tkj->tki", R, k - p[:, None])
    m = 1e3 * np.linalg.norm(k - (np.einsum("tij,tkj->tki", Rs, loc) + ps[:, None]), axis=2).mean(1)
    Rh, ph = _palm_frame(kall)
    Rr = np.einsum("tji,tjk->tik", Rh, R)  # the object's pose in the hand frame
    pr = np.einsum("tji,tj->ti", Rh, p - ph)
    kh = np.einsum("tji,tkj->tki", Rh, k - ph[:, None])
    lo = np.einsum("tji,tkj->tki", Rr, kh - pr[:, None])  # the object points under the hand points at t
    e = np.zeros(T)
    for s in (1, 2):
        a_, b_ = np.clip(np.arange(T) - s, 0, T - 1), np.clip(np.arange(T) + s, 0, T - 1)
        mid = 0.5 * (np.einsum("tij,tkj->tki", Rr[a_], lo) + pr[a_][:, None]
                     + np.einsum("tij,tkj->tki", Rr[b_], lo) + pr[b_][:, None])
        e = np.maximum(e, 1e3 * np.linalg.norm(kh - mid, axis=2).mean(1))
    a = np.clip((ratio[1] - e / (m + 0.5)) / (ratio[1] - ratio[0]), 0.0, 1.0)
    g = np.clip((m - gate_mm[0]) / (gate_mm[1] - gate_mm[0]), 0.0, 1.0)
    g = g * g * (3.0 - 2.0 * g)
    near = binary_dilation(held, np.ones(5, bool))
    return np.clip(uniform_filter1d(minimum_filter1d(a, erode) * g * near, 5, mode="nearest"), 0.0, 1.0)


def blend_pose(Ra: np.ndarray, pa: np.ndarray, Rb: np.ndarray, pb: np.ndarray, w: np.ndarray):
    """``w`` of pose ``a`` and ``1 - w`` of pose ``b`` per frame: origins linearly, rotations along the geodesic."""
    from scipy.spatial.transform import Rotation

    w = np.asarray(w, np.float64)
    ra, rb = Rotation.from_matrix(Ra), Rotation.from_matrix(Rb)
    R = (rb * Rotation.from_rotvec((rb.inv() * ra).as_rotvec() * w[:, None])).as_matrix()
    return R, w[:, None] * np.asarray(pa, np.float64) + (1.0 - w[:, None]) * np.asarray(pb, np.float64)


def contact_blend(q_object: np.ndarray, q_world: np.ndarray, held: np.ndarray, window: int) -> np.ndarray:
    """The object-frame filtered trajectory near contact, the world-frame one elsewhere (``q [T, dof]``,
    ``[t, omega, theta]``). The weight of ``q_object`` is 1 within ``window`` frames of a frame in ``held`` and
    falls to 0 over a moving average of ``window`` frames; the wrist translation is interpolated linearly,
    its rotation along the geodesic, and the joints (filtered alike in both frames) come from ``q_object``.
    A hand that does not touch the object then does not take on what is left of the object's motion noise."""
    from scipy.ndimage import binary_dilation, uniform_filter1d
    from scipy.spatial.transform import Rotation

    held = np.asarray(held, bool)
    win = max(1, int(window))
    w = uniform_filter1d(binary_dilation(held, np.ones(win, bool)).astype(np.float64), win, mode="nearest") \
        if np.any(held) else np.zeros(len(held))
    out = np.array(q_object, np.float64, copy=True)
    out[:, :3] = w[:, None] * q_object[:, :3] + (1.0 - w[:, None]) * q_world[:, :3]
    ro, rw = Rotation.from_rotvec(q_object[:, 3:6]), Rotation.from_rotvec(q_world[:, 3:6])
    rv = (rw * Rotation.from_rotvec((rw.inv() * ro).as_rotvec() * w[:, None])).as_rotvec()
    if len(rv) > 1:  # continuous axis-angle chart, as savgol_trajectory returns it
        w_ = torch.as_tensor(rv)
        for t in range(1, len(rv)):
            w_[t] = axis_angle_nearest(w_[t], w_[t - 1])
        rv = w_.numpy()
    out[:, 3:6] = rv
    return out


__all__ = ["blend_pose", "contact_blend", "follow_weight", "savgol_trajectory", "smooth_pose"]
