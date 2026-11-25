"""Head stillness rows of the hand_first smoothing (``tasks/hoi/head_still.py``): off at weight 0, the stillness weight, and
the head-velocity normal equations against the dense rows and against finite differences of the cost, and
their block form against the sparse system."""

from __future__ import annotations

import numpy as np
import pytest

from extreme_motion_retargeting.tasks.hoi import head_still as hs


class _Body:
    def __init__(self, head: np.ndarray) -> None:
        self.positions = np.zeros((len(head), 3, 3))
        self.positions[:, 1] = head

    @staticmethod
    def index(name: str) -> int:
        return {"pelvis": 0, "head": 1, "spine3": 2}[name]


def test_off_settings_add_nothing():
    """smooth_w_head_vel 0 and smooth_head_still_arm_acc 1 (the rows off) add no row and no input."""
    from extreme_motion_retargeting.tasks.hoi.hand_first import DEFAULTS

    cfg = dict(DEFAULTS, smooth_w_head_vel=0.0, smooth_head_still_arm_acc=1.0)
    assert not hs.head_vel_on(cfg) and not hs.arm_acc_on(cfg)
    assert hs.smooth_frames(cfg, _Body(np.zeros((5, 3))), 0.8, 30.0) == {}
    assert hs.head_vel_on(DEFAULTS) and hs.arm_acc_on(DEFAULTS)  # on by default


def test_still_weights_ramp():
    fps = 30.0
    T = 120
    head = np.zeros((T, 3))
    head[:, 0] = np.r_[np.zeros(40), np.arange(40) * (0.075 / fps), 40 * 0.075 / fps + np.arange(40) * (0.2 / fps)]
    w = hs.head_still_weights(head, fps, 0.05, 0.10)
    np.testing.assert_allclose(w[5:35], 1.0)  # still
    np.testing.assert_allclose(w[45:75], 0.5, atol=1e-9)  # 7.5 cm/s: half way along the ramp
    np.testing.assert_allclose(w[85:115], 0.0)  # 20 cm/s: moving
    out = hs.smooth_frames({"smooth_w_head_vel": 100.0}, _Body(head), 0.5, fps)
    np.testing.assert_allclose(out[hs.KEY_H], 0.5 * head)
    # the threshold applies to the scaled head: 0.5 x 7.5 cm/s is still
    np.testing.assert_allclose(out[hs.KEY_W][45:75], 1.0)


def _problem(seed: int = 3, T: int = 7, n: int = 5):
    rng = np.random.default_rng(seed)
    Pt, Jt = rng.standard_normal((T, 3)), rng.standard_normal((T, 3, n))
    frames = {hs.KEY_W: rng.uniform(0, 1, T), hs.KEY_H: rng.standard_normal((T, 3))}
    return Pt, Jt, frames


def test_head_velocity_system_matches_dense_rows():
    """The sparse normal equations equal J^T W J and -J^T W r of the stacked rows."""
    T, n, fps = 7, 5, 30.0
    Pt, Jt, frames = _problem(T=T, n=n)
    H, g = hs.head_vel_system(Pt, Jt, frames, {"smooth_w_head_vel": 2.0}, fps)
    J = np.zeros((3 * (T - 1), T * n))
    r = np.zeros(3 * (T - 1))
    w = np.zeros(3 * (T - 1))
    c, hh = frames[hs.KEY_W], frames[hs.KEY_H]
    for t in range(T - 1):
        J[3 * t:3 * t + 3, t * n:(t + 1) * n] = -Jt[t]
        J[3 * t:3 * t + 3, (t + 1) * n:(t + 2) * n] = Jt[t + 1]
        r[3 * t:3 * t + 3] = Pt[t + 1] - Pt[t] - (hh[t + 1] - hh[t])
        w[3 * t:3 * t + 3] = (2.0 * fps * min(c[t], c[t + 1])) ** 2
    np.testing.assert_allclose(H.toarray(), J.T @ (w[:, None] * J), atol=1e-9)
    np.testing.assert_allclose(g, -J.T @ (w * r), atol=1e-9)
    assert H.shape == (T * n, T * n)
    # coupling only between neighbouring frames: inside the smoothing's banded solve (bandwidth 3 n - 1)
    rr, cc = H.nonzero()
    assert np.abs(rr - cc).max() <= 2 * n - 1


def test_head_velocity_system_finite_differences():
    """g = -grad and H = Hessian of f(d) = 1/2 sum_t |w_t (P_{t+1} + J_{t+1} d_{t+1} - P_t - J_t d_t - dH_t)|^2,
    by central differences (f is quadratic in d)."""
    T, n, fps = 6, 4, 30.0
    Pt, Jt, frames = _problem(seed=5, T=T, n=n)
    cfg = {"smooth_w_head_vel": 0.7}
    H, g = hs.head_vel_system(Pt, Jt, frames, cfg, fps)
    c, hh = frames[hs.KEY_W], frames[hs.KEY_H]

    def f(d):
        d = d.reshape(T, n)
        P = Pt + np.einsum("tri,ti->tr", Jt, d)
        res = (P[1:] - P[:-1]) - np.diff(hh, axis=0)
        wv = 0.7 * fps * np.minimum(c[1:], c[:-1])
        return 0.5 * np.sum((wv[:, None] * res) ** 2)

    rng = np.random.default_rng(6)
    d0 = 0.1 * rng.standard_normal(T * n)
    h = 1e-4
    grad = np.array([(f(d0 + h * e) - f(d0 - h * e)) / (2 * h) for e in np.eye(T * n)])
    Hd = H.toarray()
    np.testing.assert_allclose(grad, Hd @ d0 - g, rtol=1e-6, atol=1e-6 * np.abs(grad).max())
    grad0 = np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(T * n)])
    np.testing.assert_allclose(-grad0, g, rtol=1e-6, atol=1e-6 * np.abs(g).max())
    # the Newton step of the quadratic is its minimiser: the rows' residual cannot drop further
    d_star = np.linalg.lstsq(Hd, g, rcond=None)[0]
    assert f(d_star) <= f(d_star + 1e-3 * rng.standard_normal(T * n))


@pytest.mark.parametrize("seed,T,n", [(3, 7, 5), (11, 2, 1), (12, 31, 35)])
def test_head_velocity_blocks_equal_the_sparse_system(seed, T, n):
    """head_vel_blocks (what the smoothing fills its band matrix from) gives exactly the numbers of
    head_vel_system (the reference, as a sparse matrix): every entry of the matrix and of the
    right-hand side bit for bit, not only to a tolerance."""
    Pt, Jt, frames = _problem(seed=seed, T=T, n=n)
    cfg = {"smooth_w_head_vel": 200.0}
    H, g = hs.head_vel_system(Pt, Jt, frames, cfg, 30.0)
    Hd, Hn, gb = hs.head_vel_blocks(Pt, Jt, frames, cfg, 30.0)
    assert Hd.shape == (T, n, n) and Hn.shape == (T - 1, n, n) and gb.shape == (T * n,)
    dense = np.zeros((T * n, T * n))
    for t in range(T):
        dense[t * n:(t + 1) * n, t * n:(t + 1) * n] = Hd[t]
    for t in range(T - 1):  # block (t, t + 1) and its transpose
        dense[t * n:(t + 1) * n, (t + 1) * n:(t + 2) * n] = Hn[t]
        dense[(t + 1) * n:(t + 2) * n, t * n:(t + 1) * n] = Hn[t].T
    assert np.array_equal(H.toarray(), dense)
    assert np.array_equal(g, gb)


def test_rows_vanish_where_the_human_head_moves():
    Pt, Jt, frames = _problem()
    frames[hs.KEY_W] = np.zeros(len(Pt))
    H, g = hs.head_vel_system(Pt, Jt, frames, {"smooth_w_head_vel": 300.0}, 30.0)
    assert H.nnz == 0 or np.abs(H.toarray()).max() == 0
    assert not g.any()


def test_arm_acc_system_finite_differences():
    """The extra arm acceleration rows: g = -grad and H = Hessian of
    f(d) = 1/2 sum_k (f_k^2 - 1) sum_j w_j^2 (D (y + d))_kj^2, f_k = 1 + (factor - 1) c_{k+1}."""
    import scipy.sparse as sp

    rng = np.random.default_rng(7)
    T, n, factor = 8, 5, 1.8
    D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T)).tocsr()
    y = rng.standard_normal((T, n))
    c = rng.uniform(0, 1, T)
    w = np.where(rng.uniform(size=n) > 0.4, rng.uniform(1, 3, n), 0.0)
    H, g = hs.arm_acc_system(D, y, c, w, factor)
    m = (1 + (factor - 1) * c[1:-1]) ** 2 - 1

    def f(d):
        a = D @ (y + d.reshape(T, n))
        return 0.5 * np.sum(m[:, None] * (w[None] * a) ** 2)

    h = 1e-5
    grad0 = np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(T * n)])
    np.testing.assert_allclose(-grad0, g, rtol=1e-6, atol=1e-6 * max(np.abs(g).max(), 1e-12))
    Hfd = np.array([[(f(h * (ei + ej)) - f(h * (ei - ej)) - f(h * (ej - ei)) + f(-h * (ei + ej))) / (4 * h * h)
                     for ej in np.eye(T * n)] for ei in np.eye(T * n)])
    np.testing.assert_allclose(H.toarray(), Hfd, rtol=1e-4, atol=1e-4 * np.abs(Hfd).max())
    # factor 1 or no stillness: nothing is added
    H1, g1 = hs.arm_acc_system(D, y, c, w, 1.0)
    assert abs(H1).max() == 0 and not g1.any()
    assert not hs.arm_acc_on({}) and hs.arm_acc_on({"smooth_head_still_arm_acc": 2.0})


def test_arm_columns():
    names = ["left_hip_pitch_joint", "waist_yaw_joint", "left_shoulder_pitch_joint", "right_elbow_joint",
             "right_wrist_yaw_joint", "left_knee_joint"]
    np.testing.assert_array_equal(hs.arm_columns(names, np.array([0, 1, 2, 3, 4, 5])), [0, 0, 1, 1, 1, 0])
