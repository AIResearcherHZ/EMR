"""Zero-phase Savitzky-Golay post-filter of a retargeted trajectory (CARD Sec. 3.3)."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, minimum_filter1d, uniform_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from extreme_motion_retargeting.human.regions import INDEX_MCP, PINKY_MCP, WRIST
from extreme_motion_retargeting.tasks.dexterous.model import unwrap_rotvec


def _aa_unwrap(w: np.ndarray) -> np.ndarray:
    return unwrap_rotvec(w, eps=1e-3)


def savgol_trajectory(
    q: np.ndarray,
    window: int = 15,
    order: int = 3,
    mode: str = "interp",
    frame: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Zero-phase Savitzky-Golay filter of ``q[T, dof]`` along time (``[t, omega, theta]``)."""
    q, T = np.asarray(q, np.float64).copy(), len(q)
    if frame is not None:
        R, p = np.asarray(frame[0], np.float64), np.asarray(frame[1], np.float64)
        q[:, :3] = np.einsum("tji,tj->ti", R, q[:, :3] - p)
        q[:, 3:6] = Rotation.from_matrix(
            np.einsum("tji,tjk->tik", R, Rotation.from_rotvec(q[:, 3:6]).as_matrix())
        ).as_rotvec()
    if T > 1:
        q[:, 3:6] = _aa_unwrap(q[:, 3:6])
    win = min(int(window), T if T % 2 == 1 else T - 1)
    if win > order:
        q = savgol_filter(q, window_length=win, polyorder=order, axis=0, mode=mode)
    if frame is not None:
        q[:, :3] = np.einsum("tij,tj->ti", R, q[:, :3]) + p
        q[:, 3:6] = _aa_unwrap(
            Rotation.from_matrix(np.einsum("tij,tjk->tik", R, Rotation.from_rotvec(q[:, 3:6]).as_matrix())).as_rotvec()
        )
    return q


def _pose_rows(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    qt = Rotation.from_matrix(R).as_quat()
    for t in range(1, len(qt)):
        if np.dot(qt[t], qt[t - 1]) < 0:
            qt[t] = -qt[t]
    return np.concatenate([p, qt], 1)


def _fill(a: np.ndarray, keep: np.ndarray) -> np.ndarray:
    out, bad, ok = a.copy(), np.flatnonzero(~keep), np.flatnonzero(keep)
    for j in range(a.shape[1]):
        out[bad, j] = np.interp(bad, ok, a[ok, j])
    return out


def smooth_pose(
    R: np.ndarray,
    p: np.ndarray,
    window: int,
    order: int = 3,
    ref: tuple | None = None,
    held: np.ndarray | None = None,
    spike_k: float = 4.0,
    spike_floor_deg: float = 3.0,
    spike_floor_mm: float = 2.0,
    spike_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """A smoothed copy of a pose trajectory ``(R [T, 3, 3], p [T, 3])`` for use as the output filter's frame
    (:func:`savgol_trajectory`): the object's motion without its tracking noise.
    """
    R, p = np.asarray(R, np.float64), np.asarray(p, np.float64)
    T = len(R)
    win = min(int(window), T if T % 2 == 1 else T - 1)
    if win <= order + 1:
        return R.copy(), p.copy(), 0.0
    x, xr = _pose_rows(R, p), None
    if ref is not None and held is not None and np.any(held):
        Rh, ph = np.asarray(ref[0], np.float64), np.asarray(ref[1], np.float64)
        xr = _pose_rows(np.einsum("tji,tjk->tik", Rh, R), np.einsum("tji,tj->ti", Rh, p - ph))
        held = binary_dilation(np.asarray(held, bool), np.ones(win, bool))

    def jumps(a: np.ndarray, good: np.ndarray, sel: np.ndarray) -> np.ndarray:
        fit = savgol_filter(_fill(a, good), win, order, axis=0, mode="interp")
        qf = fit[:, 3:] / np.linalg.norm(fit[:, 3:], axis=1, keepdims=True)
        e_deg = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(qf * a[:, 3:], 1)), 0.0, 1.0)))
        e_mm = 1e3 * np.linalg.norm(a[:, :3] - fit[:, :3], axis=1)
        m = good & sel if np.any(good & sel) else good
        return (e_deg > max(spike_floor_deg, spike_k * 1.4826 * float(np.median(e_deg[m])))) | (
            e_mm > max(spike_floor_mm, spike_k * 1.4826 * float(np.median(e_mm[m])))
        )

    good, every = np.ones(T, bool), np.ones(T, bool)
    for _ in range(spike_iters):
        bad = jumps(x, good, every)
        if xr is not None:
            bad &= jumps(xr, good, held) | ~held
        good = ~bad
        if good.sum() < order + 2:
            good[:] = True
            break
    xs = savgol_filter(_fill(x, good), win, order, axis=0, mode="interp")
    return (
        Rotation.from_quat(xs[:, 3:] / np.linalg.norm(xs[:, 3:], axis=1, keepdims=True)).as_matrix(),
        xs[:, :3],
        float(np.mean(~good)),
    )


def follow_weight(
    R: np.ndarray,
    p: np.ndarray,
    Rs: np.ndarray,
    ps: np.ndarray,
    keypoints: np.ndarray,
    held: np.ndarray,
    gate_mm: tuple[float, float] = (1.0, 3.0),
    ratio: tuple[float, float] = (0.6, 1.2),
    erode: int = 9,
) -> np.ndarray:
    """Per frame weight in ``[0, 1]`` of the RAW object pose ``(R, p)`` against its denoised copy ``(Rs, ps)``
    (:func:`smooth_pose`) as the output filter's frame: 1 where what the denoising removes is motion the human hand
    shares (a shaken bottle, a hammer strike), 0 where the object moves on its own (tracking noise).
    """
    R, p, Rs, ps = (np.asarray(x, np.float64) for x in (R, p, Rs, ps))
    kall, held = np.asarray(keypoints, np.float64), np.asarray(held, bool)
    T = len(R)
    if T < 3 or not np.any(held):
        return np.zeros(T)
    k = kall[:, [WRIST, INDEX_MCP, PINKY_MCP]]
    m = 1e3 * np.linalg.norm(
        k - (np.einsum("tij,tkj->tki", Rs, np.einsum("tji,tkj->tki", R, k - p[:, None])) + ps[:, None]), axis=2
    ).mean(1)
    w, i, pk = kall[:, WRIST], kall[:, INDEX_MCP], kall[:, PINKY_MCP]
    xh = (0.5 * (i + pk) - w) / np.linalg.norm(0.5 * (i + pk) - w, axis=1, keepdims=True)
    zh = np.cross(i - w, pk - w)
    zh = zh - np.sum(zh * xh, 1, keepdims=True) * xh
    zh /= np.linalg.norm(zh, axis=1, keepdims=True)
    Rh, ph = np.stack([xh, np.cross(zh, xh), zh], 2), w
    Rr, pr = np.einsum("tji,tjk->tik", Rh, R), np.einsum("tji,tj->ti", Rh, p - ph)
    kh = np.einsum("tji,tkj->tki", Rh, k - ph[:, None])
    lo, e = np.einsum("tji,tkj->tki", Rr, kh - pr[:, None]), np.zeros(T)
    for s in (1, 2):
        a_, b_ = np.clip(np.arange(T) - s, 0, T - 1), np.clip(np.arange(T) + s, 0, T - 1)
        mid = 0.5 * (
            np.einsum("tij,tkj->tki", Rr[a_], lo)
            + pr[a_][:, None]
            + np.einsum("tij,tkj->tki", Rr[b_], lo)
            + pr[b_][:, None]
        )
        e = np.maximum(e, 1e3 * np.linalg.norm(kh - mid, axis=2).mean(1))
    a = np.clip((ratio[1] - e / (m + 0.5)) / (ratio[1] - ratio[0]), 0.0, 1.0)
    g = np.clip((m - gate_mm[0]) / (gate_mm[1] - gate_mm[0]), 0.0, 1.0)
    return np.clip(
        uniform_filter1d(
            minimum_filter1d(a, erode) * (g * g * (3.0 - 2.0 * g)) * binary_dilation(held, np.ones(5, bool)),
            5,
            mode="nearest",
        ),
        0.0,
        1.0,
    )


def blend_pose(Ra: np.ndarray, pa: np.ndarray, Rb: np.ndarray, pb: np.ndarray, w: np.ndarray):
    """``w`` of pose ``a`` and ``1 - w`` of pose ``b`` per frame: origins linearly, rotations along the geodesic."""
    w, ra, rb = np.asarray(w, np.float64), Rotation.from_matrix(Ra), Rotation.from_matrix(Rb)
    return (rb * Rotation.from_rotvec((rb.inv() * ra).as_rotvec() * w[:, None])).as_matrix(), w[:, None] * np.asarray(
        pa, np.float64
    ) + (1.0 - w[:, None]) * np.asarray(pb, np.float64)


def contact_blend(q_object: np.ndarray, q_world: np.ndarray, held: np.ndarray, window: int) -> np.ndarray:
    """The object-frame filtered trajectory near contact, the world-frame one elsewhere (``q [T, dof]``, ``[t, omega,
    theta]``).
    """
    held, win = np.asarray(held, bool), max(1, int(window))
    w = (
        uniform_filter1d(binary_dilation(held, np.ones(win, bool)).astype(np.float64), win, mode="nearest")
        if np.any(held)
        else np.zeros(len(held))
    )
    out = np.array(q_object, np.float64, copy=True)
    out[:, :3] = w[:, None] * q_object[:, :3] + (1.0 - w[:, None]) * q_world[:, :3]
    ro, rw = Rotation.from_rotvec(q_object[:, 3:6]), Rotation.from_rotvec(q_world[:, 3:6])
    out[:, 3:6] = _aa_unwrap((rw * Rotation.from_rotvec((rw.inv() * ro).as_rotvec() * w[:, None])).as_rotvec())
    return out


__all__ = ["blend_pose", "contact_blend", "follow_weight", "savgol_trajectory", "smooth_pose"]
