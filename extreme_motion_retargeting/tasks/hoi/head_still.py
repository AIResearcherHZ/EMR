"""Head stillness rows of the ``hand_first`` whole-trajectory smoothing (``BodyStage.smooth``).

On frames where the human's head is still (e.g. a seated subject manipulating at a table), the human
trunk still sways while the neck keeps the head in place. The G1 head is rigid on ``torso_link`` (H2:
its head joints held at 0), well above the waist, so a torso that follows the per-frame solution carries
the head several times faster than the human's.

**Head-velocity row** (``smooth_w_head_vel``, per m/s; 0 = off): one row per frame pair, velocity only
(no offset between the robot head and ``s x`` the human head is targeted)::

    w_t ((P_{t+1} + J_{t+1} d_{t+1}) - (P_t + J_t d_t) - s (H_{t+1} - H_t))

``P``/``J``: the robot head point (``torso_link`` + ``R head_centre``) and its point Jacobian, the same
point that the head-phase pin linearises; ``H``: the human head joint. ``w_t = smooth_w_head_vel x fps
x min(c_t, c_{t+1})`` with ``c`` = 1 where the scaled human head moves slower than
``smooth_head_still_mps`` (Gaussian-smoothed speed, sigma 1 frame), ramped to 0 at
``smooth_head_moving_mps``.

**Arm acceleration on still frames** (``smooth_head_still_arm_acc``, a factor; 1 = off): holding the head
moves the palms' motion from the waist into the arms. This factor scales the acceleration weight of the
arm joints (shoulder, elbow, wrist) on the acceleration rows centred on still frames:
``f_k = 1 + (factor - 1) c_k``; the extra part ``(f_k^2 - 1) w_acc^2 |a_k|^2`` is added to the
smoothing's acceleration term.

The functions here are numpy / scipy only; the rows need no extra compiled program.
"""

from __future__ import annotations

from typing import Any

import numpy as np

KEY_W = "head_still_w"  # smoothing frame keys: [T] stillness weight of the human head
KEY_H = "head_still_human"  # [T, 3] s x the human head joint


def head_vel_on(cfg: dict[str, Any]) -> bool:
    """Whether the smoothing's head-velocity rows are on (``smooth_w_head_vel > 0``)."""
    return float(cfg.get("smooth_w_head_vel", 0.0)) > 0


def head_still_weights(head: np.ndarray, fps: float, still: float = 0.05, moving: float = 0.10) -> np.ndarray:
    """``[T]``: 1 where the head ``[T, 3]`` (m) moves slower than ``still`` (m/s; speed of the Gaussian-smoothed
    path, sigma 1 frame), a linear ramp to 0 at ``moving``."""
    from scipy.ndimage import gaussian_filter1d

    v = np.linalg.norm(np.gradient(gaussian_filter1d(np.asarray(head, dtype=np.float64), 1.0, axis=0, mode="nearest"),
                                   axis=0) * float(fps), axis=1)
    return np.clip((float(moving) - v) / (float(moving) - float(still)), 0.0, 1.0)


def smooth_frames(cfg: dict[str, Any], body: Any, scale: float, fps: float) -> dict[str, np.ndarray]:
    """Extra inputs of the smoothing (``smooth_frames`` keys) for the rows that are on; ``{}`` when off.
    ``body``: the clip's human body (``positions [T, J, 3]``, ``index``)."""
    if not (head_vel_on(cfg) or arm_acc_on(cfg)):
        return {}
    h = float(scale) * np.asarray(body.positions[:, body.index("head")], dtype=np.float64)
    w = head_still_weights(h, fps, float(cfg.get("smooth_head_still_mps", 0.05)), float(cfg.get("smooth_head_moving_mps", 0.10)))
    return {KEY_W: w, KEY_H: h}


def head_vel_system(Pt: np.ndarray, Jt: np.ndarray, frames: dict[str, np.ndarray], cfg: dict[str, Any], fps: float
                    ) -> tuple[Any, np.ndarray]:
    """Sparse normal-equation matrix ``[T n, T n]`` and right-hand side ``[T n]`` (minus the gradient at
    ``d = 0``) of the head-velocity rows; head point ``Pt [T, 3]``, its Jacobian ``Jt [T, 3, n]``. The
    reference form of :func:`head_vel_blocks`, which the smoothing uses."""
    import scipy.sparse as sp

    T, _, n = Jt.shape
    Haa, Hbb, Hab, g = _head_vel_terms(Pt, Jt, frames, cfg, fps)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    t = np.arange(T - 1)[:, None, None]
    rows = np.concatenate([(t * n + ii).ravel(), ((t + 1) * n + ii).ravel(), (t * n + ii).ravel(), ((t + 1) * n + jj).ravel()])
    cols = np.concatenate([(t * n + jj).ravel(), ((t + 1) * n + jj).ravel(), ((t + 1) * n + jj).ravel(), (t * n + ii).ravel()])
    vals = np.concatenate([Haa.ravel(), Hbb.ravel(), Hab.ravel(), Hab.ravel()])
    H = sp.coo_matrix((vals, (rows, cols)), shape=(T * n, T * n)).tocsr()
    return H, g.reshape(-1)


def _head_vel_terms(Pt: np.ndarray, Jt: np.ndarray, frames: dict[str, np.ndarray], cfg: dict[str, Any], fps: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The head-velocity rows' normal-equation blocks ``[T - 1, n, n]`` at (t, t), (t + 1, t + 1) and
    (t, t + 1), and the right-hand side ``[T, n]``."""
    T, _, n = Jt.shape
    c = np.asarray(frames[KEY_W], dtype=np.float64)
    wv = float(cfg["smooth_w_head_vel"]) * float(fps) * np.minimum(c[1:], c[:-1])
    r = (Pt[1:] - Pt[:-1]) - np.diff(np.asarray(frames[KEY_H], dtype=np.float64), axis=0)
    w2 = wv ** 2
    JtT = Jt.transpose(0, 2, 1)
    G = np.matmul(JtT, Jt)
    w2_3 = w2[:, None, None]
    Haa = w2_3 * G[:-1]
    Hbb = w2_3 * G[1:]
    Hab = -w2_3 * np.matmul(JtT[:-1], Jt[1:])
    wr = (w2[:, None] * r)[:, :, None]
    g = np.zeros((T, n))
    g[:-1] += np.matmul(JtT[:-1], wr)[:, :, 0]
    g[1:] -= np.matmul(JtT[1:], wr)[:, :, 0]
    return Haa, Hbb, Hab, g


def head_vel_blocks(Pt: np.ndarray, Jt: np.ndarray, frames: dict[str, np.ndarray], cfg: dict[str, Any], fps: float
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`head_vel_system` as dense blocks: the diagonal blocks ``[T, n, n]``, the blocks
    ``[T - 1, n, n]`` at (t, t + 1) and the right-hand side ``[T n]`` (the same numbers; the smoothing
    fills its band matrix from them without building the sparse matrix)."""
    Haa, Hbb, Hab, g = _head_vel_terms(Pt, Jt, frames, cfg, fps)
    Hd = np.zeros((len(Jt),) + Haa.shape[1:])
    Hd[:-1] += Haa
    Hd[1:] += Hbb
    return Hd, Hab, g.reshape(-1)


def arm_acc_on(cfg: dict[str, Any]) -> bool:
    """Whether the arm acceleration weight is scaled while the head is still (``smooth_head_still_arm_acc != 1``)."""
    return float(cfg.get("smooth_head_still_arm_acc", 1.0)) != 1.0


def arm_columns(joint_names: Any, active_joints: np.ndarray) -> np.ndarray:
    """``[n_active_joints]`` bool: which active body joints are arm joints (shoulder, elbow, wrist)."""
    names = [joint_names[i] for i in active_joints]
    return np.array([any(k in nm for k in ("_shoulder_", "_elbow_", "_wrist_")) for nm in names], dtype=bool)


def arm_acc_weights(c: np.ndarray, w_col: np.ndarray, factor: float) -> np.ndarray:
    """``[T - 2, n]`` extra squared acceleration weights ``max(f_k^2 - 1, 0) * w_col_j^2``."""
    f = 1.0 + (float(factor) - 1.0) * np.asarray(c, dtype=np.float64)[1:-1]
    m = np.maximum(f ** 2 - 1.0, 0.0)
    w2 = np.asarray(w_col, dtype=np.float64) ** 2
    return m[:, None] * w2[None]


def arm_acc_system(D: Any, y: np.ndarray, c: np.ndarray, w_col: np.ndarray, factor: float) -> tuple[Any, np.ndarray]:
    """Extra acceleration rows: normal-equation matrix ``[T n, T n]`` and right-hand side ``[T n]`` of
    ``sum_k (f_k^2 - 1) sum_j w_col_j^2 (D y)_kj^2`` with ``f_k = 1 + (factor - 1) c_{k+1}`` (row ``k`` of
    ``D [T-2, T]`` is centred on frame ``k + 1``). ``y [T, n]``: the current stacked coordinates; ``w_col [n]``:
    the acceleration weight per column (``smooth_w_acc x fps^2`` on the arm columns, 0 elsewhere)."""
    import scipy.sparse as sp

    f = 1.0 + (float(factor) - 1.0) * np.asarray(c, dtype=np.float64)[1:-1]
    m = np.maximum(f ** 2 - 1.0, 0.0)
    w2 = np.asarray(w_col, dtype=np.float64) ** 2
    H = sp.kron((D.T @ sp.diags(m) @ D).tocsr(), sp.diags(w2)).tocsr()
    g = -(D.T @ ((D @ y) * m[:, None] * w2[None])).reshape(-1)
    return H, g


__all__ = ["KEY_H", "KEY_W", "arm_acc_on", "arm_acc_system", "arm_acc_weights", "arm_columns", "head_still_weights",
           "head_vel_blocks", "head_vel_on", "head_vel_system", "smooth_frames"]
