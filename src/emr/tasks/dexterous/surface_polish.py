"""Surface polish: the last step of the hand mesh + object mesh mode, on the object's true surface."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solveh_banded

from emr.tasks.dexterous import model as model_mod

CHUNK, TAIL_CHUNK, GRID_BUCKET = 64, 16, 32
GRID_SIDES = (96, 128, 192, 256)
MAX_FLAT_VOXELS = 1_048_576
STEP_T_M, STEP_ROT_RAD, STEP_JOINT_RAD = 0.002, 0.03, 0.06
TOTAL_T_M, TOTAL_ROT_RAD, TOTAL_JOINT_RAD = 0.003, 0.05, 0.15
N_CANDIDATES, BOUND_ROUNDS = 2048, 3
COARSE_BAND_MM, SOFT_MM, PAD_MARGIN_MM, MONOTONE_SLACK_MM = 3.0, 0.2, 0.2, 0.05
_GRID_ARGS_MEMO = None


def grid_side(n: int) -> int:
    """The padded side of a grid whose longest side is ``n``: the next of ``GRID_SIDES`` (a multiple of ``GRID_BUCKET``
    beyond them).
    """
    return next((g for g in GRID_SIDES if g >= n), int(math.ceil(n / GRID_BUCKET) * GRID_BUCKET))


def pad_grid(values: np.ndarray, side: int | None = None) -> np.ndarray:
    """The grid padded with far-outside values to a cube whose side is ``side`` (default :func:`grid_side` of its
    longest side): one compiled program per side, a handful over a dataset, instead of one per grid shape (the
    sampler clamps to the true shape).
    """
    side = grid_side(int(max(values.shape))) if side is None else int(side)
    out = np.full((side, side, side), float(values.max()), np.float32)
    out[: values.shape[0], : values.shape[1], : values.shape[2]] = values
    return out


def _flat_grid(values: np.ndarray, cap: int = MAX_FLAT_VOXELS) -> np.ndarray:
    raw = np.ascontiguousarray(values, dtype=np.float32).ravel()
    size = cap if len(raw) <= cap else (1 << int(math.ceil(math.log2(len(raw)))))
    out = np.empty(size, dtype=np.float32)
    out[: len(raw)] = raw
    if len(raw) < size:
        out[len(raw) :] = raw[-1] if len(raw) else np.float32(1.0)
    return out


def _grid_strides(values, shape):
    return (
        (values.reshape(-1), values.shape[1], values.shape[2])
        if values.ndim == 3
        else (values, jnp.int32(shape[1]), jnp.int32(shape[2]))
    )


def sample_grid(values, shape, origin, spacing, p):
    """Trilinear signed distance (m) of points ``p[..., 3]`` (grid frame); clamped at the border. ``shape``: the true
    grid shape (``values`` may be padded). The eight corners are read with flat indices (one-dimensional gathers are
    several times faster than three-dimensional ones).
    """
    g = jnp.clip((p - origin) / spacing, 0.0, shape - 1.0001)
    i0 = jnp.floor(g).astype(jnp.int32)
    w = g - i0
    flat, ny, nz = _grid_strides(values, shape)
    base, out = (i0[..., 0] * ny + i0[..., 1]) * nz + i0[..., 2], 0.0
    for dx in (0, 1):
        wx = w[..., 0] if dx else 1.0 - w[..., 0]
        for dy in (0, 1):
            wxy = wx * (w[..., 1] if dy else 1.0 - w[..., 1])
            for dz in (0, 1):
                out = out + flat[base + (dx * ny + dy) * nz + dz] * wxy * (w[..., 2] if dz else 1.0 - w[..., 2])
    return out


def nearest_grid(values, shape, origin, spacing, p):
    """Signed distance (m) at the grid node nearest each point ``p[..., 3]`` (clamped at the border)."""
    i = jnp.clip(jnp.round((p - origin) / spacing), 0.0, shape - 1.0).astype(jnp.int32)
    flat, ny, nz = _grid_strides(values, shape)
    return flat[(i[..., 0] * ny + i[..., 1]) * nz + i[..., 2]]


def over_bodies(f, values, shape, origin, spacing, Ro, po):
    """``f(values, shape, origin, spacing, Ro, po)`` of the object's grid; for stacked body grids (``values [K, S, S,
    S]``, ``Ro [K, 3, 3]``, ``po [K, 3]``: an articulated object) the elementwise minimum of ``f`` over the bodies (a
    distance in their union).
    """
    if values.ndim in (1, 3):
        return f(values, shape, origin, spacing, Ro, po)
    out = f(values[0], shape[0], origin[0], spacing[0], Ro[0], po[0])
    for k in range(1, values.shape[0]):
        out = jnp.minimum(out, f(values[k], shape[k], origin[k], spacing[k], Ro[k], po[k]))
    return out


def make_polish(fm: Any, st: Any, m_mm: float = 6.0, hessian: bool = False):
    """Jitted ``f(q0 [B, dof], act [B, F], c [B, F, 3], alpha, psi, rho, Ro [B, 3, 3], po [B, 3], values, shape, origin,
    spacing) -> (q [B, dof], depth_before [B], depth_after [B])`` (depths in mm). ``fm``: the solver's ``FastModel``
    (kinematics with Jacobians).
    """
    model = fm.m
    tol, w_pen, w_gap = float(st.surface_tol_mm), float(st.surface_w_pen), float(st.surface_w_gap)
    deep, reach, k_pen, iters = (
        max(tol, float(st.anchor_max_depth_mm)),
        float(st.surface_reach_mm),
        int(st.surface_k),
        int(st.surface_iters),
    )
    nv, nj, w_self, m_mm, monotone = (
        model.nv,
        model.n_joints,
        float(st.surface_w_self),
        float(m_mm),
        bool(st.surface_monotone),
    )
    cap_link, pad_link = jnp.asarray(model.cap_link), jnp.asarray(model.pad_link)
    q_lo, q_hi = jnp.asarray(model.q_lower), jnp.asarray(model.q_upper)
    w_prior = jnp.concatenate(
        [
            jnp.full(3, float(st.surface_wt) * model_mod.MM),
            jnp.full(3, float(st.surface_wr)),
            jnp.full(nj, float(st.surface_wj)),
        ]
    )
    cap = jnp.concatenate([jnp.full(3, STEP_T_M), jnp.full(3, STEP_ROT_RAD), jnp.full(nj, STEP_JOINT_RAD)])
    total = jnp.concatenate([jnp.full(3, TOTAL_T_M), jnp.full(3, TOTAL_ROT_RAD), jnp.full(nj, TOTAL_JOINT_RAD)])
    surf, link_np = model.surf, np.asarray(model.surf_link)
    if float(st.surface_sample_frac) < 1.0:
        keep = surface_subset(np.asarray(surf), link_np, float(st.surface_sample_frac), np.asarray(model.tip_link))
        surf, link_np = surf[jnp.asarray(keep)], link_np[keep]
    cuts = np.r_[0, np.flatnonzero(np.diff(link_np) != 0) + 1, len(link_np)]
    blocks = [(int(link_np[a]), int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    surf_link, n_cand = jnp.asarray(link_np), min(N_CANDIDATES, len(link_np))

    def coarse_depth(q0, Ro, po, values, shape, origin, spacing):
        P = model.poses(model_mod.card_to_x(q0))
        X0 = jnp.concatenate([surf[a:b] @ P[l, :3, :3].T + P[l, :3, 3] for l, a, b in blocks])
        return X0, over_bodies(
            lambda v, s, o, h, R, p: nearest_grid(v, s, o, h, jnp.einsum("ji,nj->ni", R, X0 - p)),
            values,
            shape,
            origin,
            spacing,
            Ro,
            po,
        ) * model_mod.MM

    def frame(top_k, size, q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing, X0, coarse):
        def sd(X):
            return (
                over_bodies(
                    lambda v, s, o, h, R, p: sample_grid(v, s, o, h, jnp.einsum("ji,...j->...i", R, X - p)),
                    values,
                    shape,
                    origin,
                    spacing,
                    Ro,
                    po,
                )
                * model_mod.MM
            )

        sd_grad, x0 = jax.vmap(jax.value_and_grad(sd)), model_mod.card_to_x(q0)
        P0 = model.poses(x0)
        s_loc, _ = model.selected_local(model.select(P0, {"c": c, "alpha": alpha, "psi": psi}, solver=True))
        T0, target = P0[pad_link], jnp.maximum(sd(c), -deep)
        wg = (
            w_gap
            * rho
            * act
            * (
                jnp.sum((jnp.einsum("fij,fj->fi", T0[:, :3, :3], s_loc) + T0[:, :3, 3] - c) ** 2, -1)
                <= (reach / model_mod.MM) ** 2
            )
        )
        tol_link = (
            jnp.full(P0.shape[0], tol)
            .at[pad_link]
            .max(jnp.where(wg > 0, jnp.clip(-target + PAD_MARGIN_MM, tol, deep + PAD_MARGIN_MM), tol))
        )
        close = coarse < COARSE_BAND_MM - tol
        cand = (jax.lax.top_k(-coarse, n_cand)[1] if top_k else jnp.nonzero(close, size=size, fill_value=0)[0]).astype(
            jnp.int32
        )
        d_cand = jnp.where(close[cand], -sd(X0[cand]), -1e3)
        depth0, dense = jnp.max(d_cand), jnp.full(len(link_np), -1e3).at[cand].max(d_cand)
        pts = jnp.concatenate([a + jax.lax.top_k(dense[a:b], min(k_pen, b - a))[1] for _, a, b in blocks])
        ls, gap_ref = surf_link[pts], jnp.clip(model.self_gaps_mm(P0), 0.0, m_mm)
        tol_pts = tol_link[ls]

        def step(carry, _):
            x, delta = carry[:2]
            P, Jv, Jw, O = fm.kin(x)
            T, Tp = P[pad_link], P[ls]
            s_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3]
            X = jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[pts]) + Tp[:, :3, 3]
            v_gap, g_gap = sd_grad(s_w)
            v_pen, g_pen = sd_grad(X)
            r_gap = wg * (v_gap - target)
            J_gap = wg[:, None] * jnp.einsum(
                "fi,fik->fk", g_gap, Jv[pad_link] - model_mod.skew(s_w - O[pad_link]) @ Jw[pad_link]
            )
            excess = (-v_pen - tol_pts) / SOFT_MM
            r_pen = w_pen * SOFT_MM * jax.nn.softplus(excess)
            J_pen = (-w_pen * jax.nn.sigmoid(excess))[:, None] * jnp.einsum(
                "ni,nik->nk", g_pen, Jv[ls] - model_mod.skew(X - O[ls]) @ Jw[ls]
            )
            gap_m, nrm, pa, pb, ci_k, cj_k = model.closest_finger_capsules(P)
            short = (gap_ref - gap_m * model_mod.MM) / SOFT_MM
            r_self = w_self * SOFT_MM * jax.nn.softplus(short)
            la, lb_c = cap_link[ci_k], cap_link[cj_k]
            J_self = (-w_self * model_mod.MM * jax.nn.sigmoid(short))[:, None] * jnp.einsum(
                "pi,pik->pk",
                nrm,
                (Jv[la] - model_mod.skew(pa - O[la]) @ Jw[la]) - (Jv[lb_c] - model_mod.skew(pb - O[lb_c]) @ Jw[lb_c]),
            )
            r, J = (
                jnp.concatenate([r_gap, r_pen, r_self, w_prior * delta]),
                jnp.concatenate([J_gap, J_pen, J_self, jnp.diag(w_prior)]),
            )
            H, g = J.T @ J + 1e-6 * jnp.eye(nv), J.T @ r
            lb = jnp.minimum(jnp.maximum(-total - delta, jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])), 0.0)
            ub = jnp.maximum(jnp.minimum(total - delta, jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])), 0.0)
            v, held = jnp.linalg.solve(H, -g), jnp.zeros(nv, bool)
            for _ in range(BOUND_ROUNDS):
                held = held | (v < lb) | (v > ub)
                vb = jnp.where(held, jnp.clip(v, lb, ub), 0.0)
                v = jnp.linalg.solve(
                    jnp.where(held[:, None] | held[None, :], 0.0, H) + jnp.diag(jnp.where(held, 1.0, 0.0)),
                    jnp.where(held, vb, -(g + H @ vb)),
                )
            v = jnp.clip(v, lb, ub)
            v = v / jnp.maximum(jnp.max(jnp.abs(v) / cap), 1.0)

            def int_clip(scale):
                xa = fm.m.robot.integrate(x, scale * v, 1.0)
                return xa.at[7:].set(jnp.clip(xa[7:], q_lo, q_hi))

            if not monotone:
                xn = int_clip(1.0)
                return ((xn, delta + v, H) if hessian else (xn, delta + v)), None
            worst, x_new, dv, done = (
                jnp.maximum(jnp.max(-v_pen - tol_pts), 0.0) + MONOTONE_SLACK_MM,
                x,
                jnp.zeros(nv),
                jnp.zeros((), bool),
            )
            for a in (1.0, 0.5, 0.25):
                xa = int_clip(a)
                Ta = model.poses(xa)[ls]
                ok = jnp.max(-sd(jnp.einsum("nij,nj->ni", Ta[:, :3, :3], surf[pts]) + Ta[:, :3, 3]) - tol_pts) <= worst
                x_new, dv, done = jnp.where(ok & ~done, xa, x_new), jnp.where(ok & ~done, a * v, dv), done | ok
            return ((x_new, delta + dv, H) if hessian else (x_new, delta + dv)), None

        if hessian:
            c_out, _ = jax.lax.scan(step, (x0, jnp.zeros(nv), jnp.zeros((nv, nv))), None, length=iters)
            x, delta, H_out = c_out
        else:
            c_out, _ = jax.lax.scan(step, (x0, jnp.zeros(nv)), None, length=iters)
            x, delta = c_out
            H_out = None
        q, Tp = model_mod.x_to_card(x), model.poses(x)[ls]
        q, depth1 = (
            q.at[3:6].set(model_mod.aa_nearest(q[3:6], q0[3:6])),
            jnp.max(-sd(jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[pts]) + Tp[:, :3, 3])),
        )
        return (q, depth0, depth1, delta, H_out) if hessian else (q, depth0, depth1)

    axes, nz = (
        (0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, 0, 0),
        min(int(st.surface_nonzero_size) or n_cand, n_cand),
    )
    by_top_k, by_nonzero = (
        jax.vmap(functools.partial(frame, True, n_cand), in_axes=axes),
        jax.vmap(functools.partial(frame, False, nz), in_axes=axes),
    )

    def batch(q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing):
        X0, coarse = jax.vmap(coarse_depth, in_axes=(0, 0, 0, None, None, None, None))(
            q0, Ro, po, values, shape, origin, spacing
        )
        args = (q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing, X0, coarse)
        return jax.lax.cond(
            jnp.max(jnp.sum(coarse < COARSE_BAND_MM - tol, -1)) > nz,
            lambda a: by_top_k(*a),
            lambda a: by_nonzero(*a),
            args,
        )

    return jax.jit(batch)


def _grid_args(grid: Any) -> tuple:
    if isinstance(grid, (list, tuple)):
        if len(grid) == 1:
            return _grid_args(grid[0])
        cap = max(MAX_FLAT_VOXELS, max(int(np.asarray(g.values).size) for g in grid))
        cap = cap if cap <= MAX_FLAT_VOXELS else (1 << int(math.ceil(math.log2(cap))))
        return (
            jnp.asarray(np.stack([_flat_grid(np.asarray(g.values), cap) for g in grid])),
            jnp.asarray(np.asarray([np.asarray(g.values).shape for g in grid], np.float64)),
            jnp.asarray(np.asarray([np.asarray(g.origin, np.float64) for g in grid])),
            jnp.asarray(np.asarray([float(g.spacing) for g in grid], np.float64)),
        )
    return (
        jnp.asarray(_flat_grid(np.asarray(grid.values))),
        jnp.asarray(np.asarray(grid.values.shape, np.float64)),
        jnp.asarray(np.asarray(grid.origin, np.float64)),
        float(grid.spacing),
    )


def grid_args(grid: Any) -> tuple:
    """:func:`_grid_args`, memoised per grid object with ``EMR_FAST_PREP`` on (the same arrays)."""
    global _GRID_ARGS_MEMO
    from emr.prep import Memo

    _GRID_ARGS_MEMO = Memo(limit=2) if _GRID_ARGS_MEMO is None else _GRID_ARGS_MEMO
    return (
        (_grid_args(grid) if len(grid) != 1 else grid_args(grid[0]))
        if isinstance(grid, (list, tuple))
        else _GRID_ARGS_MEMO.get_by_identity(grid, lambda: _grid_args(grid))
    )


def pose_args(poses: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(Ro, po)``: the object's rotations ``[T, 3, 3]`` and origins ``[T, 3]`` from its poses ``[T, 4, 4]``; for a
    list of body poses (one ``[T, 4, 4]`` per body, the order of :func:`grid_args`'s list) ``[T, K, 3, 3]`` and ``[T,
    K, 3]``. A list of one is that body's.
    """
    if isinstance(poses, (list, tuple)):
        if len(poses) == 1:
            return pose_args(poses[0])
        S = np.stack([np.asarray(p, np.float64) for p in poses], 1)
        return S[..., :3, :3], S[..., :3, 3]
    P = np.asarray(poses, np.float64)
    return P[..., :3, :3], P[..., :3, 3]


def make_far_test(fm: Any):
    """Jitted ``f(q [T, dof], Ro [T, 3, 3], po [T, 3], values, shape, origin, spacing) -> [T]``: a lower bound (mm) of
    the distance from the hand to the object per frame, from one sphere per link (``fm.lk_*``): the grid's trilinear
    value at the sphere's centre (a 1-Lipschitz distance, read within a cell diagonal) less the radius, or outside
    the grid its distance to the grid's box.
    """
    model, lk_link, lk_cen, lk_rad = fm.m, fm.lk_link, fm.lk_cen, fm.lk_rad

    def one(q0, Ro, po, values, shape, origin, spacing):
        P = model.poses(model_mod.card_to_x(q0))[lk_link]
        cw = jnp.einsum("lij,lj->li", P[:, :3, :3], lk_cen) + P[:, :3, 3]

        def body(values, shape, origin, spacing, Ro, po):
            pl = jnp.einsum("ji,nj->ni", Ro, cw - po)
            out = jnp.linalg.norm(
                pl - (origin + jnp.clip((pl - origin) / spacing, 0.0, shape - 1.0) * spacing), axis=-1
            )
            return jnp.maximum(
                sample_grid(values, shape, origin, spacing, pl) - out - lk_rad - spacing * math.sqrt(3.0), out - lk_rad
            )

        return jnp.min(over_bodies(body, values, shape, origin, spacing, Ro, po)) * model_mod.MM

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, None, None, None)))


def surface_subset(surf: np.ndarray, link: np.ndarray, frac: float, tip_links: np.ndarray) -> np.ndarray:
    """Indices (sorted, so the link blocks stay contiguous) of a farthest-point subset of each link's hand-surface
    samples: ``frac`` of them, twice that on the fingertip links, at least 16 per link.
    """
    keep, tips = [], {int(t) for t in np.asarray(tip_links).ravel()}
    for l in np.unique(link):
        idx = np.flatnonzero(link == l)
        n = min(len(idx), max(16, int(round((min(1.0, 2.0 * frac) if int(l) in tips else frac) * len(idx)))))
        keep.append(idx[np.sort(model_mod.farthest_point_indices(surf[idx], n, start_centroid=False))])
    return np.concatenate(keep)


def polish_batches(n: int) -> list[tuple[int, int]]:
    """``(start, size)`` of the batches that cover ``n`` frames: ``CHUNK`` frames each, and the last frames (when
    ``CHUNK - TAIL_CHUNK`` or fewer remain) in batches of ``TAIL_CHUNK``.
    """
    out, a = [], 0
    while a < n:
        size = CHUNK if n - a > CHUNK - TAIL_CHUNK else TAIL_CHUNK
        out.append((a, size))
        a += size
    return out


def surface_polish(
    fn,
    q: np.ndarray,
    fr: dict,
    grid: Any,
    poses: np.ndarray,
    frames: np.ndarray | None = None,
    hessian: bool = False,
    per_frame: bool = False,
):
    """Run the polish over a trajectory. ``fr``: the solver's frame arrays (``active``, ``c``, ``alpha``, ``psi``,
    ``rho``); ``grid``: an ``ObjectSDFGrid`` of the object mesh; ``poses [T, 4, 4]`` object to world. An articulated
    object:
    """
    T, (values, shape, origin, spacing), (Ro_all, po_all) = len(q), grid_args(grid), pose_args(poses)
    sel = np.arange(T) if frames is None else np.asarray(frames, int)
    if not len(sel):
        return np.array(q, copy=True), {
            "depth_mm_max_before": 0.0,
            "depth_mm_max_after": 0.0,
            "depth_mm_mean_before": 0.0,
            "depth_mm_mean_after": 0.0,
        }
    cols = [[] for _ in range(5 if hessian else 3)]
    for a, size in polish_batches(len(sel)):
        part = sel[a : a + size]
        idx = np.r_[part, np.full(size - len(part), part[-1])]
        res = fn(
            *(
                jnp.asarray(x[idx])
                for x in (q, fr["active"], fr["c"], fr["alpha"], fr["psi"], fr["rho"], Ro_all, po_all)
            ),
            values,
            shape,
            origin,
            spacing,
        )
        for lst, arr in zip(cols, res, strict=True):
            lst.append(np.asarray(arr)[: len(part)])
    q_out, d0, d1 = (np.concatenate(c) for c in cols[:3])
    if frames is not None:
        full = np.array(q, copy=True)
        full[sel], q_out = q_out, full
    info = {
        "depth_mm_max_before": float(d0.max()),
        "depth_mm_max_after": float(d1.max()),
        "depth_mm_mean_before": float(np.maximum(d0, 0).mean()),
        "depth_mm_mean_after": float(np.maximum(d1, 0).mean()),
    }
    extra = ((d0, d1),) if per_frame else ()
    if not hessian:
        return (q_out, info) + extra
    dl, hs = np.concatenate(cols[3]), np.concatenate(cols[4])
    delta, H, polished = np.zeros((T, dl.shape[1])), np.zeros((T,) + hs.shape[1:]), np.zeros(T, bool)
    delta[sel], H[sel], polished[sel] = dl, hs, True
    return (q_out, info, (delta, H, polished)) + extra


def prior_weights(st: Any, nj: int) -> np.ndarray:
    """The polish's prior weights per tangent coordinate (wrist translation per m, rotation, joints)."""
    return np.r_[
        np.full(3, float(st.surface_wt) * model_mod.MM),
        np.full(3, float(st.surface_wr)),
        np.full(nj, float(st.surface_wj)),
    ]


def info_smooth(delta: np.ndarray, H: np.ndarray, polished: np.ndarray, w_prior: np.ndarray, lam: float) -> np.ndarray:
    """``argmin_x sum_t (x_t - d_t)' A_t (x_t - d_t) + lam * sum_t |W (x_{t-1} - 2 x_t + x_{t+1})|^2``
    (``surface_smooth="info"``): ``A_t`` the frame's last Gauss-Newton matrix ``H_t`` (on a frame left out of the
    polish ``W^2``, which holds its zero change), ``W = diag(w_prior)``.
    """
    T, n = delta.shape
    if T < 3 or lam <= 0:
        return np.array(delta, copy=True)
    W2 = np.asarray(w_prior, np.float64) ** 2
    A = np.where(polished[:, None, None], H, np.diag(W2)[None])
    A, c, b0, b1, b2 = (
        0.5 * (A + np.swapaxes(A, 1, 2)),
        np.array([1.0, -2.0, 1.0]),
        np.zeros(T),
        np.zeros(T - 1),
        np.ones(T - 2),
    )
    for a in range(3):
        b0[a : a + T - 2] += c[a] ** 2
    for a in range(2):
        b1[a : a + T - 2] += c[a] * c[a + 1]
    u, ab, (iu, ju) = 2 * n, np.zeros((2 * n + 1, T * n)), np.triu_indices(n)
    ab[(u + iu - ju)[:, None], (np.arange(T) * n)[None] + ju[:, None]] = A[:, iu, ju].T
    ab[u] += lam * (b0[:, None] * W2[None]).ravel()
    ab[u - n, n:], ab[0, 2 * n :] = lam * (b1[:, None] * W2[None]).ravel(), lam * (b2[:, None] * W2[None]).ravel()
    return solveh_banded(ab, np.einsum("tij,tj->ti", A, delta).ravel()).reshape(T, n)


def make_apply(fm: Any):
    """Jitted ``f(q0 [B, dof], v [B, nv]) -> q [B, dof]``: the poses ``q0`` moved by tangent changes ``v`` (the polish's
    integration; joints clipped to their limits, wrist axis-angle kept near ``q0``'s).
    """
    q_lo, q_hi = jnp.asarray(fm.m.q_lower), jnp.asarray(fm.m.q_upper)

    def apply_one(q0, v):
        x = fm.m.robot.integrate(model_mod.card_to_x(q0), v, 1.0)
        q = model_mod.x_to_card(x.at[7:].set(jnp.clip(x[7:], q_lo, q_hi)))
        return q.at[3:6].set(model_mod.aa_nearest(q[3:6], q0[3:6]))

    return jax.jit(jax.vmap(apply_one))


def apply_change(fn, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """:func:`make_apply`'s function over a whole trajectory, in ``CHUNK`` batches (one compiled shape)."""
    out = []
    for a in range(0, len(q), CHUNK):
        idx = np.minimum(np.arange(a, a + CHUNK), len(q) - 1)
        out.append(np.asarray(fn(jnp.asarray(q[idx]), jnp.asarray(v[idx])))[: min(CHUNK, len(q) - a)])
    return np.concatenate(out)


__all__ = [
    "apply_change",
    "grid_args",
    "grid_side",
    "info_smooth",
    "make_apply",
    "make_far_test",
    "make_polish",
    "nearest_grid",
    "over_bodies",
    "pad_grid",
    "polish_batches",
    "pose_args",
    "prior_weights",
    "sample_grid",
    "surface_polish",
    "surface_subset",
]
