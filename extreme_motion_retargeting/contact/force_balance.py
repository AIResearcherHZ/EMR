"""Force magnitudes of the contact force targets (Sec. 3.1, App. A).

Sources without force measurements (video, GRAB) get their forces from a whole-clip grasp
balance (App. A): "the smallest smooth force correction driving the net wrench of each grasp
toward zero". Without an object model, the balanced wrench is that of the contacts
themselves: per frame, ``sum_f F_f d_f`` (net force) and ``sum_f (c_f - p) x F_f d_f``
(net torque about the force-weighted contact centroid ``p``).

:func:`balance_forces` writes every active (frame, region) force as ``F = F0 + dF`` and
solves the bounded linear least-squares problem

    min_F  w_dev^2 sum ||dF||^2                                    (correction magnitude)
         + w_s^2   sum ||dF_{t+1,f} - dF_{t,f}||^2                 (smoothness of the correction)
         + w_tot^2 sum_t (sum_f dF_{t,f})^2                        (grip level of each frame)
         + w_F^2   sum_t ||sum_f F_{t,f} d_{t,f}||^2               (net force)
         + w_tau^2 sum_t ||sum_f (c_{t,f} - p_t) x d_{t,f} F_{t,f} / L||^2   (net torque)
    s.t.   F >= 0

``F0`` is the nominal force (:func:`nominal_forces`: the raw patch weight converted to newtons
and smoothed over time), so every residual is in newtons (the torque through the lever-arm
scale ``L``). The smoothness rows pair consecutive frames of a region within one contact
segment (see below). A grasp that is already balanced keeps ``F = F0`` exactly.

The problem decouples over grasps (maximal runs of frames with any contact: no residual
couples two frames across a frame without contact), and each grasp is solved exactly by
:func:`nonnegative_lsq`: a primal-dual active-set method on the sparse normal equations, with
``scipy.optimize.lsq_linear`` (dense ``bvls``) as the fallback. The iterative ``trf`` solver of
``lsq_linear`` does not converge on this system: the near-hard grip-level rows (weight 100
against 1) make it ill-conditioned, and on binary-mask data a large share of the bounds is
active at the optimum.

ASSUMPTION: the grip-level term keeps each frame's total force at its nominal value
``sum_f F0_{t,f}``. Without it the cheapest way to shrink the net wrench of a grasp that is not
in force closure (all contacts on one side of the object, a palm press against a table, a
demonstration whose object weight is carried by the contacts) is to scale every force toward
zero; with it the balance redistributes force among the contacts of a frame, which is the
"smallest correction" the method asks for, and the output keeps the nominal scale in newtons.

ASSUMPTION: a contact segment of the balance ends wherever the set of active regions of the
frame changes (a finger touches down or releases). The correction is smooth only within a
segment, and the raw-weight prior is smoothed only within a segment (see
:class:`BalanceConfig`), so a change of the contact set never moves forces in the frames
before it (no non-causal leakage, as for the App. A step ii moving average).

Glove / motion-capture sources measure pressure; :func:`pressure_forces` keeps the measured
patch pressure as the force through a calibration scale.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import lsq_linear

from extreme_motion_retargeting.contact._segments import runs, segment_moving_average
from extreme_motion_retargeting.contact.anchors import ContactAnchors


@dataclass(frozen=True)
class BalanceConfig:
    """Weights and scales of the grasp balance.

    ASSUMPTION (all values; App. A gives the principle but no numbers):
        nominal_force: mean force (N) per active anchor-frame that the raw patch weights are
            scaled to when the source has no force unit (3 N, a moderate fingertip grasp
            force, cf. the 2.6-9.7 N set-points of Fig. 13).
        force_unit: newtons per raw unit; when given, ``F0 = force_unit * raw`` and
            ``nominal_force`` is ignored.
        prior_window: centred moving-average length (frames, odd; 1 disables) applied to the
            nominal forces ``F0`` of each region before balancing, within contact segments of
            constant contact set. Binary contact masks give patch weights that are vertex
            counts, which jitter from frame to frame; the window is that of App. A step (ii).
            The balance itself only adds a smooth correction to this prior.
        deviation_weight: weight of ``dF = F - F0`` (sets the scale of "smallest correction").
        smooth_weight: weight of the frame-to-frame change of the correction ``dF`` of a
            region (App. A: "smooth force correction").
        total_weight: weight of the per-frame total correction ``sum_f dF`` (an almost hard
            constraint, so the balance redistributes rather than rescales).
        force_weight, torque_weight: weights of the net force and net torque residuals. With
            weight ``w`` (and ``deviation_weight = 1``) the imbalance of an antipodal pinch
            shrinks by a factor ``1 + 2 w^2`` (19 at ``w = 3``, i.e. 95 % balanced); larger
            weights buy little and, on grasps that are not in force closure, only concentrate
            the force on fewer contacts.
        torque_length: lever-arm scale L (m) converting torque to force (2 cm, the typical
            lever arm of a fingertip contact about the grasp centroid).
        min_contacts: frames with fewer active contacts are not balanced; a lone contact is
            supported by something other than the hand (e.g. pressing on a table) and its
            force is only regularized.
        center_iterations: re-linearizations of the torque reference point p (the
            force-weighted centroid depends on the solution).
    """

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


def force_weighted_centroid(anchors: ContactAnchors, F: np.ndarray | None = None) -> np.ndarray:
    """Per-frame force-weighted centroid ``p[T, 3]`` of the active contacts.

    Frames whose active forces sum to zero use the unweighted centroid; frames without any
    contact return zero.
    """
    F = anchors.F if F is None else np.asarray(F, dtype=np.float64)
    return _centroid(anchors.c, anchors.active, F)


def _centroid(c: np.ndarray, act: np.ndarray, F: np.ndarray) -> np.ndarray:
    w = np.where(act, F, 0.0)
    w = np.where((w.sum(axis=1) > 0)[:, None], w, act.astype(np.float64))
    tot = np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
    return np.einsum("tr,trc->tc", w, c) / tot


def net_wrench(anchors: ContactAnchors, F: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Net contact force ``[T, 3]`` (N) and net torque ``[T, 3]`` (N m) of every frame.

    Contact ``f`` applies ``F_f d_f`` at ``c_f``; the torque is taken about the
    force-weighted contact centroid (App. A grasp balance). ``F`` overrides the forces.
    """
    F = anchors.F if F is None else np.asarray(F, dtype=np.float64)
    f_vec = np.where(anchors.active, F, 0.0)[..., None] * anchors.d
    p = force_weighted_centroid(anchors, F)
    torque = np.cross(anchors.c - p[:, None], f_vec).sum(axis=1)
    return f_vec.sum(axis=1), torque


def nominal_forces(raw: np.ndarray, active: np.ndarray, config: BalanceConfig) -> np.ndarray:
    """Raw patch weights converted to newtons and smoothed, ``F0[T, R]`` (:class:`BalanceConfig`)."""
    raw = np.where(active, np.asarray(raw, dtype=np.float64), 0.0)
    if config.force_unit is not None:
        f0 = config.force_unit * raw
    else:
        mean = raw[active].mean() if active.any() else 0.0
        f0 = raw * (config.nominal_force / mean) if mean > 0 else raw
    breaks = contact_set_changes(active)
    return np.stack(
        [segment_moving_average(f0[:, r], active[:, r], config.prior_window, breaks) for r in range(f0.shape[1])],
        axis=1,
    )


def contact_set_changes(active: np.ndarray) -> np.ndarray:
    """``[T]`` bool, True at frames whose set of active regions differs from the previous frame."""
    act = np.asarray(active, dtype=bool)
    return np.concatenate([[False], (act[1:] != act[:-1]).any(axis=1)])


def _balance_system(
    c: np.ndarray,
    d: np.ndarray,
    act: np.ndarray,
    f0: np.ndarray,
    center: np.ndarray,
    config: BalanceConfig,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Sparse system ``(A, b)`` of the five residual groups of the module docstring.

    All arrays cover the frames of one grasp: ``c, d [T, R, 3]``, ``act [T, R]``, nominal
    forces ``f0 [T, R]`` and torque points ``center [T, 3]``. Variables are the active forces
    in ``np.nonzero(act)`` order.
    """
    t_i, r_i = np.nonzero(act)
    n = t_i.size
    var = np.full(act.shape, -1, dtype=np.int64)
    var[t_i, r_i] = np.arange(n)
    x0 = f0[t_i, r_i]
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [np.full(n, config.deviation_weight)]
    targets = [config.deviation_weight * x0]
    row0 = n

    # Smoothness of the correction: consecutive frames of the same region and contact set.
    pair = act[1:] & act[:-1] & ~contact_set_changes(act)[1:, None]
    pt, pr = np.nonzero(pair)
    m = pt.size
    k = row0 + np.arange(m)
    rows += [k, k]
    cols += [var[pt + 1, pr], var[pt, pr]]
    vals += [np.full(m, config.smooth_weight), np.full(m, -config.smooth_weight)]
    targets.append(config.smooth_weight * (f0[pt + 1, pr] - f0[pt, pr]))
    row0 += m

    # Grip level: total force of every frame with a contact stays at its nominal total.
    has = act.any(axis=1)
    level_row = np.cumsum(has) - 1
    rows.append(row0 + level_row[t_i])
    cols.append(np.arange(n))
    vals.append(np.full(n, config.total_weight))
    targets.append(config.total_weight * np.where(act, f0, 0.0).sum(axis=1)[has])
    row0 += int(has.sum())

    # Net force and torque of every balanced frame.
    balanced = act.sum(axis=1) >= config.min_contacts
    frame_row = np.cumsum(balanced) - 1
    sel = balanced[t_i]
    ts, rs = t_i[sel], r_i[sel]
    nb = int(balanced.sum())
    dv = d[ts, rs]
    lever = np.cross(c[ts, rs] - center[ts], dv) / config.torque_length
    for group, (weight, coeff) in enumerate(((config.force_weight, dv), (config.torque_weight, lever))):
        for axis in range(3):
            rows.append(row0 + (3 * group + axis) * nb + frame_row[ts])
            cols.append(np.nonzero(sel)[0])
            vals.append(weight * coeff[:, axis])
    targets.append(np.zeros(6 * nb))
    row0 += 6 * nb
    a_mat = sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(row0, n)
    )
    return a_mat, np.concatenate(targets)


def nonnegative_lsq(
    a_mat: sp.spmatrix | np.ndarray, b: np.ndarray, max_iter: int = 50
) -> tuple[np.ndarray, bool]:
    """Exact solution of ``min ||A x - b||^2 s.t. x >= 0`` and whether it converged.

    Primal-dual active-set method (a semismooth Newton method) on the sparse normal equations
    ``H = A^T A``, ``g = A^T b``. Each iteration solves ``H_FF x_F = g_F`` on the free set ``F``
    and frees exactly the variables with ``x_i - lambda_i / H_ii > 0``, ``lambda = H x - g``. When the
    set repeats, ``x_F > 0`` and ``lambda >= 0`` on the bound set, i.e. the KKT conditions hold
    exactly. ``H`` must be positive definite (true here: the correction rows give
    ``H >= w_dev^2 I``). If the active set has not settled after ``max_iter`` iterations, the
    problem is handed to ``scipy.optimize.lsq_linear`` (dense ``bvls``, also exact).
    """
    a_mat = sp.csr_matrix(a_mat)
    b = np.asarray(b, dtype=np.float64)
    h_mat = (a_mat.T @ a_mat).tocsc()
    g = a_mat.T @ b
    diag = h_mat.diagonal()
    free = np.ones(g.size, dtype=bool)
    for _ in range(max_iter):
        x = np.zeros(g.size)
        idx = np.nonzero(free)[0]
        if idx.size:
            x[idx] = spla.spsolve(h_mat[idx][:, idx].tocsc(), g[idx])
        new_free = x - (h_mat @ x - g) / diag > 0
        if np.array_equal(new_free, free):
            return x, True
        free = new_free
    res = lsq_linear(a_mat.toarray(), b, bounds=(0.0, np.inf), method="bvls", tol=1e-12)
    return np.maximum(res.x, 0.0), bool(res.status > 0)


def _solve_grasp(
    c: np.ndarray, d: np.ndarray, act: np.ndarray, f0: np.ndarray, config: BalanceConfig
) -> tuple[np.ndarray, bool]:
    """Balanced forces ``[T, R]`` of one grasp and whether every solve converged."""
    forces = np.where(act, f0, 0.0)
    converged = True
    for _ in range(max(1, config.center_iterations)):
        a_mat, b = _balance_system(c, d, act, f0, _centroid(c, act, forces), config)
        x, ok = nonnegative_lsq(a_mat, b)
        converged &= ok
        forces = np.zeros(act.shape)
        forces[act] = x
    return forces, converged


def balance_forces(
    anchors: ContactAnchors,
    raw_force: np.ndarray | None = None,
    *,
    config: BalanceConfig | None = None,
    **overrides: float,
) -> ContactAnchors:
    """Whole-clip grasp balance (App. A): forces in newtons for sources without force.

    Args:
        anchors: contact force targets (``c``, ``d``, ``active`` are used).
        raw_force: ``[T, R]`` raw patch weights (default ``anchors.F``).
        config: balance weights; keyword ``overrides`` replace single fields, e.g.
            ``balance_forces(a, raw, smooth_weight=4.0)``.

    Returns:
        A copy of ``anchors`` with ``F >= 0`` in newtons. ``meta["balance"]`` reports the
        mean net force / torque norm of the balanced frames before (``F0``) and after, and
        whether the solver converged (a ``RuntimeWarning`` is raised when it did not).
    """
    config = replace(config or BalanceConfig(), **overrides)
    raw = anchors.F if raw_force is None else np.asarray(raw_force, dtype=np.float64)
    if raw.shape != anchors.F.shape:
        raise ValueError(f"raw_force must be [T, R]={anchors.F.shape}, got {raw.shape}")
    act = anchors.active
    if not act.any():
        return anchors.with_forces(np.zeros_like(raw), force_unit="N")
    f0 = nominal_forces(raw, act, config)

    out = np.zeros(act.shape)
    converged = True
    for s, e in zip(*runs(act.any(axis=1)), strict=True):
        out[s:e], ok = _solve_grasp(anchors.c[s:e], anchors.d[s:e], act[s:e], f0[s:e], config)
        converged &= ok
    if not converged:
        warnings.warn("grasp balance: the bounded least-squares solver did not converge", RuntimeWarning, stacklevel=2)

    balanced = act.sum(axis=1) >= config.min_contacts
    report: dict[str, float | bool] = {"converged": bool(converged)}
    for tag, forces in (("before", f0), ("after", out)):
        net_f, net_t = net_wrench(anchors, forces)
        report[f"net_force_{tag}"] = float(np.linalg.norm(net_f[balanced], axis=-1).mean()) if balanced.any() else 0.0
        report[f"net_torque_{tag}"] = float(np.linalg.norm(net_t[balanced], axis=-1).mean()) if balanced.any() else 0.0
    return anchors.with_forces(out, force_unit="N", balance=report)


# ASSUMPTION: default glove calibration: the registered per-vertex pressure is supplied as
# newtons per vertex (taxel pressure times taxel area), so the patch weight is already a
# force. Pass the glove's calibration otherwise.
DEFAULT_PRESSURE_SCALE: float = 1.0


def pressure_forces(
    anchors: ContactAnchors,
    raw_force: np.ndarray | None = None,
    *,
    scale: float = DEFAULT_PRESSURE_SCALE,
) -> ContactAnchors:
    """Measured-pressure sources (glove, motion capture; App. A): ``F = scale * sum_v w_v``."""
    if scale <= 0:
        raise ValueError("the pressure calibration scale must be positive")
    raw = anchors.F if raw_force is None else np.asarray(raw_force, dtype=np.float64)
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
