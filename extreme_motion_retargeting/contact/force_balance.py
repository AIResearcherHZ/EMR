"""Force magnitudes of the contact force targets (Sec. 3.1, App. A)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import lsq_linear

from extreme_motion_retargeting.contact._segments import runs, segment_moving_average
from extreme_motion_retargeting.contact.anchors import ContactAnchors

DEFAULT_PRESSURE_SCALE: float = 1.0


@dataclass(frozen=True)
class BalanceConfig:
    """Weights and scales of the grasp balance."""

    nominal_force: float = 3.0
    force_unit: float | None = None
    prior_window: int = 11
    deviation_weight: float = 1.0
    smooth_weight: float = 2.0
    total_weight: float = 100.0
    force_weight: float = 3.0
    torque_weight: float = 3.0
    torque_length: float = 0.02
    min_contacts: int = 2
    center_iterations: int = 2


def _centroid(c: np.ndarray, act: np.ndarray, F: np.ndarray) -> np.ndarray:
    w = np.where(act, F, 0.0)
    w = np.where((w.sum(1) > 0)[:, None], w, act.astype(np.float64))
    return np.einsum("tr,trc->tc", w, c) / np.maximum(w.sum(1, keepdims=True), 1e-300)


def force_weighted_centroid(anchors: ContactAnchors, F: np.ndarray | None = None) -> np.ndarray:
    """Per-frame force-weighted centroid ``p[T, 3]`` of the active contacts."""
    return _centroid(anchors.c, anchors.active, anchors.F if F is None else np.asarray(F, np.float64))


def net_wrench(anchors: ContactAnchors, F: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Net contact force ``[T, 3]`` (N) and net torque ``[T, 3]`` (N m) of every frame."""
    F = anchors.F if F is None else np.asarray(F, np.float64)
    f_vec = np.where(anchors.active, F, 0.0)[..., None] * anchors.d
    return f_vec.sum(1), np.cross(anchors.c - force_weighted_centroid(anchors, F)[:, None], f_vec).sum(1)


def contact_set_changes(active: np.ndarray) -> np.ndarray:
    """``[T]`` bool, True at frames whose set of active regions differs from the previous frame."""
    act = np.asarray(active, bool)
    return np.r_[False, (act[1:] != act[:-1]).any(1)]


def nominal_forces(raw: np.ndarray, active: np.ndarray, config: BalanceConfig) -> np.ndarray:
    """Raw patch weights converted to newtons and smoothed, ``F0[T, R]`` (:class:`BalanceConfig`)."""
    raw = np.where(active, np.asarray(raw, np.float64), 0.0)
    f0 = (
        config.force_unit * raw
        if config.force_unit is not None
        else (raw * (config.nominal_force / m) if (active.any() and (m := raw[active].mean()) > 0) else raw)
    )
    breaks = contact_set_changes(active)
    return np.stack(
        [segment_moving_average(f0[:, r], active[:, r], config.prior_window, breaks) for r in range(f0.shape[1])],
        axis=1,
    )


def _balance_system(
    c: np.ndarray, d: np.ndarray, act: np.ndarray, f0: np.ndarray, center: np.ndarray, config: BalanceConfig
) -> tuple[sp.csr_matrix, np.ndarray]:
    t_i, r_i = np.nonzero(act)
    n, var = t_i.size, np.full(act.shape, -1, np.int64)
    var[t_i, r_i] = np.arange(n)
    rows, cols, vals, targets, row0 = (
        [np.arange(n)],
        [np.arange(n)],
        [np.full(n, config.deviation_weight)],
        [config.deviation_weight * f0[t_i, r_i]],
        n,
    )
    pt, pr = np.nonzero(act[1:] & act[:-1] & ~contact_set_changes(act)[1:, None])
    m, k = pt.size, row0 + np.arange(pt.size)
    rows += [k, k]
    cols += [var[pt + 1, pr], var[pt, pr]]
    vals += [np.full(m, config.smooth_weight), np.full(m, -config.smooth_weight)]
    targets.append(config.smooth_weight * (f0[pt + 1, pr] - f0[pt, pr]))
    row0 += m
    has = act.any(1)
    (
        rows.append(row0 + (np.cumsum(has) - 1)[t_i]),
        cols.append(np.arange(n)),
        vals.append(np.full(n, config.total_weight)),
    )
    targets.append(config.total_weight * np.where(act, f0, 0.0).sum(1)[has])
    row0 += int(has.sum())
    balanced = act.sum(1) >= config.min_contacts
    frame_row, sel, nb = np.cumsum(balanced) - 1, balanced[t_i], int(balanced.sum())
    ts, rs, sel_cols = t_i[sel], r_i[sel], np.nonzero(sel)[0]
    dv = d[ts, rs]
    for group, (weight, coeff) in enumerate(
        ((config.force_weight, dv), (config.torque_weight, np.cross(c[ts, rs] - center[ts], dv) / config.torque_length))
    ):
        for axis in range(3):
            (
                rows.append(row0 + (3 * group + axis) * nb + frame_row[ts]),
                cols.append(sel_cols),
                vals.append(weight * coeff[:, axis]),
            )
    targets.append(np.zeros(6 * nb))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(row0 + 6 * nb, n)
    ), np.concatenate(targets)


def nonnegative_lsq(a_mat: sp.spmatrix | np.ndarray, b: np.ndarray, max_iter: int = 50) -> tuple[np.ndarray, bool]:
    """Exact solution of ``min ||A x - b||^2 s.t. x >= 0`` and whether it converged."""
    a_mat, b = sp.csr_matrix(a_mat), np.asarray(b, np.float64)
    h_mat, g = (a_mat.T @ a_mat).tocsc(), a_mat.T @ b
    diag, free = h_mat.diagonal(), np.ones(g.size, bool)
    for _ in range(max_iter):
        x, idx = np.zeros(g.size), np.nonzero(free)[0]
        if idx.size:
            x[idx] = spla.spsolve(h_mat[idx][:, idx].tocsc(), g[idx])
        if np.array_equal(new_free := (x - (h_mat @ x - g) / diag > 0), free):
            return x, True
        free = new_free
    res = lsq_linear(a_mat.toarray(), b, bounds=(0.0, np.inf), method="bvls", tol=1e-12)
    return np.maximum(res.x, 0.0), bool(res.status > 0)


def balance_forces(
    anchors: ContactAnchors,
    raw_force: np.ndarray | None = None,
    *,
    config: BalanceConfig | None = None,
    **overrides: float,
) -> ContactAnchors:
    """Whole-clip grasp balance (App. A): forces in newtons for sources without force."""
    config = replace(config or BalanceConfig(), **overrides)
    raw = anchors.F if raw_force is None else np.asarray(raw_force, np.float64)
    if raw.shape != anchors.F.shape:
        raise ValueError(f"raw_force must be [T, R]={anchors.F.shape}, got {raw.shape}")
    act = anchors.active
    if not act.any():
        return anchors.with_forces(np.zeros_like(raw), force_unit="N")
    f0, out, converged = nominal_forces(raw, act, config), np.zeros(act.shape), True
    for s, e in zip(*runs(act.any(1)), strict=True):
        c_s, d_s, a_s, f0_s = anchors.c[s:e], anchors.d[s:e], act[s:e], f0[s:e]
        forces = np.where(a_s, f0_s, 0.0)
        for _ in range(max(1, config.center_iterations)):
            x, ok = nonnegative_lsq(*_balance_system(c_s, d_s, a_s, f0_s, _centroid(c_s, a_s, forces), config))
            converged &= ok
            forces = np.zeros(a_s.shape)
            forces[a_s] = x
        out[s:e] = forces
    if not converged:
        warnings.warn("grasp balance: the bounded least-squares solver did not converge", RuntimeWarning, stacklevel=2)
    balanced, report = act.sum(1) >= config.min_contacts, {"converged": bool(converged)}
    for tag, forces in (("before", f0), ("after", out)):
        net_f, net_t = net_wrench(anchors, forces)
        report[f"net_force_{tag}"] = float(np.linalg.norm(net_f[balanced], axis=-1).mean()) if balanced.any() else 0.0
        report[f"net_torque_{tag}"] = float(np.linalg.norm(net_t[balanced], axis=-1).mean()) if balanced.any() else 0.0
    return anchors.with_forces(out, force_unit="N", balance=report)


def pressure_forces(
    anchors: ContactAnchors, raw_force: np.ndarray | None = None, *, scale: float = DEFAULT_PRESSURE_SCALE
) -> ContactAnchors:
    """Measured-pressure sources (glove, motion capture; App. A): ``F = scale * sum_v w_v``."""
    if scale <= 0:
        raise ValueError("the pressure calibration scale must be positive")
    raw = anchors.F if raw_force is None else np.asarray(raw_force, np.float64)
    return anchors.with_forces(scale * np.where(anchors.active, raw, 0.0), force_unit="N", pressure_scale=float(scale))


__all__ = [
    "BalanceConfig",
    "DEFAULT_PRESSURE_SCALE",
    "balance_forces",
    "contact_set_changes",
    "force_weighted_centroid",
    "net_wrench",
    "nominal_forces",
    "nonnegative_lsq",
    "pressure_forces",
]
