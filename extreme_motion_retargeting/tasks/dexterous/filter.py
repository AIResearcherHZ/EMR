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
    against the object and the fingers pass through the handle). The joints are filtered as before.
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


__all__ = ["savgol_trajectory"]
