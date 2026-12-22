"""The coupled solve over the frames of a clip."""

from __future__ import annotations

import numpy as np
from scipy.linalg import get_lapack_funcs


def solve_smooth(A: np.ndarray, rhs: np.ndarray, W2: np.ndarray, lam: float) -> np.ndarray:
    """``x [T, n]`` with ``A_t x_t + lam (D' diag(W2) D x)_t = rhs_t``: per-frame systems ``A [T, n, n]`` (symmetric
    positive definite) coupled by the second differences ``D``, solved in the precision of ``A``.

    A block Cholesky factorization frame by frame. One call on the whole band (``scipy.linalg.solveh_banded``) is about
    as fast on an idle core, but wakes every thread of the BLAS: a few processes at once then ran 30 times slower.
    Products of ``n x n`` blocks stay on the calling thread.
    """
    T, n = rhs.shape
    potrf, trtri = get_lapack_funcs(("potrf", "trtri"), (A,))
    couple = np.zeros((3, T), A.dtype)  # D'D: couple[k, t] at (t, t - k)
    for t in range(2, T):
        couple[0, t - 2 : t + 1] += (1.0, 4.0, 1.0)
        couple[1, t - 1 : t + 1] -= 2.0
        couple[2, t] += 1.0
    band, diag = lam * couple[:, :, None] * np.asarray(W2, A.dtype), np.arange(n)
    inv, one, two = np.zeros((3, T, n, n), A.dtype)  # L(t, t)^-1, L(t, t - 1), L(t, t - 2)
    z = np.array(rhs, A.dtype)
    for t in range(T):
        S = A[t].copy()
        S[diag, diag] += band[0, t]
        if t >= 1:
            M = np.zeros((n, n), A.dtype)
            M[diag, diag] = band[1, t]
            if t >= 2:
                two[t] = band[2, t][:, None] * inv[t - 2].T
                M -= two[t] @ one[t - 1].T
                S -= two[t] @ two[t].T
                z[t] -= two[t] @ z[t - 2]
            one[t] = M @ inv[t - 1].T
            S -= one[t] @ one[t].T
            z[t] -= one[t] @ z[t - 1]
        L, info = potrf(S, lower=1, clean=1)
        if info != 0:
            raise np.linalg.LinAlgError(f"the system of frame {t} is not positive definite")
        inv[t] = trtri(L, lower=1)[0]
        z[t] = inv[t] @ z[t]
    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            z[t] -= one[t + 1].T @ z[t + 1]
        if t + 2 < T:
            z[t] -= two[t + 2].T @ z[t + 2]
        z[t] = inv[t].T @ z[t]
    return z


__all__ = ["solve_smooth"]
