"""Surface polish: the last step of the hand mesh + object mesh mode, on the object's true surface.

The frax solve collides with convex parts that contain the object (an outer approximation: a few
mm off in places, more in concave regions), so its depths are bounds, not the true depth, and the
output filters move every frame a little afterwards. Neither can hold the penetration at 1 mm or
bring a pad onto the surface. This pass re-solves every frame of the final trajectory against a
signed-distance grid of the object mesh itself, each frame on its own:

* penetration rows: the deepest hand-surface samples of every link, each
  ``w_pen x max(depth - tol, 0)`` (softened; on the link of a contact pad ``tol`` is its anchor's
  depth when that is larger);
* contact rows: on every pad with an active anchor, ``w_gap x (sd(pad sample) - target)``, where
  ``sd`` is the signed distance to the object and the target is the anchor's own signed distance
  (the pad sample is the Eq. 2 selection at the incoming pose; pads farther
  than ``reach_mm`` from their anchor are left alone);
* finger rows: a finger pair's capsule gap may not fall below its incoming value (or the
  solver's margin, whichever is smaller);
* a prior toward the incoming pose (wrist translation, wrist rotation, joints).

A few damped Gauss-Newton steps per frame in the solver's tangent coordinates (the frax
kinematic Jacobians and the grid's gradient give every row's derivative), all frames in batches;
each step is solved inside the box of the whole change (``TOTAL_*``) and the joint limits, and
capped (``STEP_*``).

An articulated object (ARCTIC: a base and a lid on one hinge) is polished against one grid per
rigid body, each in its own body frame and moved by that body's per-frame pose: a point's signed
distance is the smallest over the bodies (the depth in their union, as the benchmark's Eq. 18
scores it) with that body's gradient. The jitted functions take such an object as stacked grids
(``values [K, S, S, S]``, ``shape`` / ``origin [K, 3]``, ``spacing [K]``) and per-frame poses
``Ro [B, K, 3, 3]``, ``po [B, K, 3]``; a single grid (``values [S, S, S]``) runs the rigid program.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solveh_banded  # module level: its first import (~80 ms) stays out of the timed solve

from extreme_motion_retargeting.tasks.dexterous import model as M

CHUNK = 64
TAIL_CHUNK = 16  # the last frames of a pass in batches of this size: less padding (one more compiled shape)
GRID_BUCKET = 32
GRID_SIDES = (96, 128, 192, 256)


def grid_side(n: int) -> int:
    """The padded side of a grid whose longest side is ``n``: the next of ``GRID_SIDES`` (a multiple of
    ``GRID_BUCKET`` beyond them)."""
    return next((g for g in GRID_SIDES if g >= n), int(math.ceil(n / GRID_BUCKET) * GRID_BUCKET))


def pad_grid(values: np.ndarray, side: int | None = None) -> np.ndarray:
    """The grid padded with far-outside values to a cube whose side is ``side`` (default
    :func:`grid_side` of its longest side): one compiled program per side, a handful over a
    dataset, instead of one per grid shape (the sampler clamps to the true shape)."""
    side = grid_side(int(max(values.shape))) if side is None else int(side)
    out = np.full((side, side, side), float(values.max()), np.float32)
    out[: values.shape[0], : values.shape[1], : values.shape[2]] = values
    return out


def sample_grid(values, shape, origin, spacing, p):
    """Trilinear signed distance (m) of points ``p[..., 3]`` (grid frame); clamped at the border.
    ``shape``: the true grid shape (``values`` may be padded). The eight corners are read with flat
    indices (one-dimensional gathers are several times faster than three-dimensional ones)."""
    g = (p - origin) / spacing
    g = jnp.clip(g, 0.0, shape - 1.0001)
    i0 = jnp.floor(g).astype(jnp.int32)
    w = g - i0
    ny, nz = values.shape[1], values.shape[2]
    flat = values.reshape(-1)
    base = (i0[..., 0] * ny + i0[..., 1]) * nz + i0[..., 2]
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                v = flat[base + (dx * ny + dy) * nz + dz]
                wx = w[..., 0] if dx else 1.0 - w[..., 0]
                wy = w[..., 1] if dy else 1.0 - w[..., 1]
                wz = w[..., 2] if dz else 1.0 - w[..., 2]
                out = out + v * wx * wy * wz
    return out


def nearest_grid(values, shape, origin, spacing, p):
    """Signed distance (m) at the grid node nearest each point ``p[..., 3]`` (clamped at the border)."""
    i = jnp.clip(jnp.round((p - origin) / spacing), 0.0, shape - 1.0).astype(jnp.int32)
    return values.reshape(-1)[(i[..., 0] * values.shape[1] + i[..., 1]) * values.shape[2] + i[..., 2]]


def over_bodies(f, values, shape, origin, spacing, Ro, po):
    """``f(values, shape, origin, spacing, Ro, po)`` of the object's grid; for stacked body grids
    (``values [K, S, S, S]``, ``Ro [K, 3, 3]``, ``po [K, 3]``: an articulated object) the elementwise
    minimum of ``f`` over the bodies (a distance in their union). The single-grid case calls ``f``
    once (a rigid object traces the single-grid program)."""
    if values.ndim == 3:
        return f(values, shape, origin, spacing, Ro, po)
    out = None
    for k in range(values.shape[0]):
        v = f(values[k], shape[k], origin[k], spacing[k], Ro[k], po[k])
        out = v if out is None else jnp.minimum(out, v)
    return out


STEP_T_M, STEP_ROT_RAD, STEP_JOINT_RAD = 0.002, 0.03, 0.06
# Box of the whole change of a pass: the rows are chosen at the incoming pose, so samples outside
# the candidate band must not come into play.
TOTAL_T_M, TOTAL_ROT_RAD, TOTAL_JOINT_RAD = 0.003, 0.05, 0.15
N_CANDIDATES = 2048  # samples read trilinearly per frame
COARSE_BAND_MM = 3.0  # nearest-cell band above -tol that makes a sample a candidate (>= a cell diagonal of error)
SOFT_MM = 0.2  # width of the one-sided rows' soft switch
BOUND_ROUNDS = 3  # rounds of the step's bound handling (variables held at a bound, the rest re-solved)
PAD_MARGIN_MM = 0.2  # depth allowed on a contact pad's link beyond its anchor's depth
MONOTONE_SLACK_MM = 0.05  # surface_monotone: a step may deepen the deepest excess by this much


def make_polish(fm: Any, st: Any, m_mm: float = 6.0, hessian: bool = False):
    """Jitted ``f(q0 [B, dof], act [B, F], c [B, F, 3], alpha, psi, rho, Ro [B, 3, 3], po [B, 3], values,
    shape, origin, spacing) -> (q [B, dof], depth_before [B], depth_after [B])`` (depths in mm).
    ``fm``: the solver's ``FastModel`` (kinematics with Jacobians). Stacked body grids (an articulated
    object, :func:`grid_args` of a list) take ``Ro [B, K, 3, 3]``, ``po [B, K, 3]``.
    ``hessian``: also return each frame's change in tangent coordinates ``[B, nv]`` and the
    Gauss-Newton matrix of its last step ``[B, nv, nv]`` (for :func:`info_smooth`)."""
    from extreme_motion_retargeting.tasks.dexterous.solver import segment_params, skew

    model = fm.m
    tol, w_pen, w_gap = float(st.surface_tol_mm), float(st.surface_w_pen), float(st.surface_w_gap)
    # deepest a contact pad's link may go: the deepest anchor the depth band leaves
    deep = max(tol, float(st.anchor_max_depth_mm))
    reach, k_pen, iters = float(st.surface_reach_mm), int(st.surface_k), int(st.surface_iters)
    nv, nj = model.nv, model.n_joints
    w_self, m_mm = float(st.surface_w_self), float(m_mm)
    monotone = bool(st.surface_monotone)
    cap_link = jnp.asarray(model.cap_link)
    ci, cj = jnp.asarray(model.self_pairs[:, 0]), jnp.asarray(model.self_pairs[:, 1])
    n_fp = model.n_finger_pairs
    per = len(model.self_pairs) // n_fp  # capsule pairs are grouped per finger pair
    w_prior = jnp.concatenate([jnp.full(3, float(st.surface_wt) * M.MM), jnp.full(3, float(st.surface_wr)),
                               jnp.full(nj, float(st.surface_wj))])
    cap = jnp.concatenate([jnp.full(3, STEP_T_M), jnp.full(3, STEP_ROT_RAD), jnp.full(nj, STEP_JOINT_RAD)])
    total = jnp.concatenate([jnp.full(3, TOTAL_T_M), jnp.full(3, TOTAL_ROT_RAD), jnp.full(nj, TOTAL_JOINT_RAD)])
    # Hand-surface samples: listed link by link, so each link's block moves with one transform.
    surf = model.surf
    link_np = np.asarray(model.surf_link)
    frac = float(st.surface_sample_frac)
    if frac < 1.0:
        keep = surface_subset(np.asarray(surf), link_np, frac, np.asarray(model.tip_link))
        surf, link_np = surf[jnp.asarray(keep)], link_np[keep]
    cuts = np.r_[0, np.flatnonzero(np.diff(link_np) != 0) + 1, len(link_np)]
    blocks = [(int(link_np[a]), int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    surf_link = jnp.asarray(link_np)
    n_cand = min(N_CANDIDATES, len(link_np))

    def surface_world(P):
        return jnp.concatenate([surf[a:b] @ P[l, :3, :3].T + P[l, :3, 3] for l, a, b in blocks])

    pad_link = jnp.asarray(model.pad_link)
    q_lo, q_hi = jnp.asarray(model.q_lower), jnp.asarray(model.q_upper)

    def coarse_depth(q0, Ro, po, values, shape, origin, spacing):
        # A nearest-cell read of the grid (one gather per sample, within a cell diagonal of the
        # true value) for every hand-surface sample at the incoming pose.
        P0 = model.poses(M.card_to_x(q0))
        X0 = surface_world(P0)
        return X0, over_bodies(lambda v, s, o, h, R, p: nearest_grid(v, s, o, h, jnp.einsum("ji,nj->ni", R, X0 - p)),
                               values, shape, origin, spacing, Ro, po) * M.MM

    def frame(top_k, size, q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing, X0, coarse):
        def sd(X):  # signed distance (mm) of world points to the object (the nearest body's)
            return over_bodies(lambda v, s, o, h, R, p: sample_grid(v, s, o, h, jnp.einsum("ji,...j->...i", R, X - p)),
                               values, shape, origin, spacing, Ro, po) * M.MM

        sd_grad = jax.vmap(jax.value_and_grad(sd))  # points [N, 3] -> (sd [N], d sd / d X [N, 3])
        x0 = M.card_to_x(q0)
        P0 = model.poses(x0)
        idx = model.select(P0, {"c": c, "alpha": alpha, "psi": psi}, solver=True)
        s_loc, _ = model.selected_local(idx)
        T0 = P0[pad_link]
        s_w0 = jnp.einsum("fij,fj->fi", T0[:, :3, :3], s_loc) + T0[:, :3, 3]
        near = jnp.sum((s_w0 - c) ** 2, -1) <= (reach / M.MM) ** 2
        target = jnp.maximum(sd(c), -deep)
        wg = w_gap * rho * act * near
        # depth allowed per link: tol, and on the link of a contact pad its anchor's depth (<= deep)
        # (plus PAD_MARGIN_MM: the soft penetration row already pushes at its tolerance, so without
        # the margin a contact pad settles about 0.3 mm short of its target)
        tol_link = jnp.full(P0.shape[0], tol).at[pad_link].max(
            jnp.where(wg > 0, jnp.clip(-target + PAD_MARGIN_MM, tol, deep + PAD_MARGIN_MM), tol))
        # Candidate samples: the k deepest (or nearest the surface) at the incoming pose; the pass
        # moves the hand by a few mm at most, so the later steps test only these.
        # The nearest-cell read (coarse) finds the samples near or inside the surface; only up to
        # n_cand of them are then read trilinearly (when more qualify, the nearest-cell deepest).
        # top_k is chosen per batch (see batch below): when no more than n_cand samples are close,
        # top_k and nonzero give the same close candidates, so the result does not depend on it.
        close = coarse < COARSE_BAND_MM - tol
        cand = (jax.lax.top_k(-coarse, n_cand)[1] if top_k else jnp.nonzero(close, size=size, fill_value=0)[0]
                ).astype(jnp.int32)
        d_cand = jnp.where(close[cand], -sd(X0[cand]), -1e3)
        depth0 = jnp.max(d_cand)
        # Rows: the k deepest samples of every link. With the deepest samples of the whole hand
        # instead, the side of a grasp with the larger contact area outvotes the other in the
        # least squares and the step that frees it pushes the other side in (a thumb against
        # four fingers on a cylinder).
        dense = jnp.full(len(link_np), -1e3).at[cand].max(d_cand)
        pts = jnp.concatenate([a + jax.lax.top_k(dense[a:b], min(k_pen, b - a))[1] for _, a, b in blocks])
        ls = surf_link[pts]
        tol_pts = tol_link[ls]
        # per finger pair: keep the start's gap up to the margin, and pull fingers that start inside each other
        # (contact anchors of two pads on one small object part can outweigh the solver's soft self term)
        # back out to touching
        gap_ref = jnp.clip(model.self_gaps_mm(P0), 0.0, m_mm)

        def step(carry, _):
            x, delta = carry
            P, Jv, Jw, O = fm.kin(x)

            def jpt(l, p):  # d(point p on link l) / dv, [N, 3, nv]
                return Jv[l] - skew(p - O[l]) @ Jw[l]

            T = P[pad_link]
            s_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3]
            v_gap, g_gap = sd_grad(s_w)
            r_gap = wg * (v_gap - target)
            J_gap = wg[:, None] * jnp.einsum("fi,fik->fk", g_gap, jpt(pad_link, s_w))
            Tp = P[ls]
            X = jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[pts]) + Tp[:, :3, 3]
            v_pen, g_pen = sd_grad(X)
            # Soft one-sided rows (softplus of width SOFT_MM): with a hard max the rows switch off
            # the moment a sample is out, the prior pulls it back in and the steps oscillate.
            excess = (-v_pen - tol_pts) / SOFT_MM
            r_pen = w_pen * SOFT_MM * jax.nn.softplus(excess)
            J_pen = (-w_pen * jax.nn.sigmoid(excess))[:, None] * jnp.einsum("ni,nik->nk", g_pen, jpt(ls, X))
            # finger pairs: the closest capsule pair of each, as in the solver's self-collision rows
            Tc = P[cap_link]
            p0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], model.cap_p0) + Tc[:, :3, 3]
            p1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], model.cap_p1) + Tc[:, :3, 3]
            sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
            pa = p0[ci] + sa[:, None] * (p1[ci] - p0[ci])
            pb = p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
            dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-30)
            gap = (dist - model.cap_r[ci] - model.cap_r[cj]) * M.MM
            k = jnp.argmin(gap.reshape(n_fp, per), -1) + per * jnp.arange(n_fp)
            nrm = (pa[k] - pb[k]) / dist[k][:, None]
            short = (gap_ref - gap[k]) / SOFT_MM
            r_self = w_self * SOFT_MM * jax.nn.softplus(short)
            J_self = (-w_self * M.MM * jax.nn.sigmoid(short))[:, None] * jnp.einsum(
                "pi,pik->pk", nrm, jpt(cap_link[ci[k]], pa[k]) - jpt(cap_link[cj[k]], pb[k]))
            r = jnp.concatenate([r_gap, r_pen, r_self, w_prior * delta])
            J = jnp.concatenate([J_gap, J_pen, J_self, jnp.diag(w_prior)])
            # The step inside its bounds (the box of the whole change, and the joint limits): the
            # variables that would leave them are held at the bound and the others solved again.
            # Clipping an unbounded step instead keeps the wrist motion that went with a joint
            # motion the limit then removes, and a finger at its limit is pushed deeper.
            H, g = J.T @ J + 1e-6 * jnp.eye(nv), J.T @ r
            room_lo = jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])
            room_hi = jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])
            lb = jnp.minimum(jnp.maximum(-total - delta, room_lo), 0.0)
            ub = jnp.maximum(jnp.minimum(total - delta, room_hi), 0.0)
            v = jnp.linalg.solve(H, -g)
            held = jnp.zeros(nv, bool)
            for _ in range(BOUND_ROUNDS):
                held = held | (v < lb) | (v > ub)
                vb = jnp.where(held, jnp.clip(v, lb, ub), 0.0)
                Hf = jnp.where(held[:, None] | held[None, :], 0.0, H) + jnp.diag(jnp.where(held, 1.0, 0.0))
                v = jnp.linalg.solve(Hf, jnp.where(held, vb, -(g + H @ vb)))
            v = jnp.clip(v, lb, ub)
            v = v / jnp.maximum(jnp.max(jnp.abs(v) / cap), 1.0)
            if not monotone:
                x_new = fm.m.robot.integrate(x, v, 1.0)
                x_new = x_new.at[7:].set(jnp.clip(x_new[7:], q_lo, q_hi))
                return (x_new, delta + v), ((v, H) if hessian else v)
            # Backtracking on the deepest excess (surface_monotone): a stiff step can carry a sample
            # across a thin wall or an edge, where the gradient flips and the sample ends up deeper
            # on the other side. Take the first of the full, half and quarter step that does not
            # deepen the deepest sample beyond its allowance; with none, the pose stays.
            worst = jnp.maximum(jnp.max(-v_pen - tol_pts), 0.0) + MONOTONE_SLACK_MM

            def trial(a):
                xa = fm.m.robot.integrate(x, a * v, 1.0)
                xa = xa.at[7:].set(jnp.clip(xa[7:], q_lo, q_hi))
                Ta = model.poses(xa)[ls]
                Xa = jnp.einsum("nij,nj->ni", Ta[:, :3, :3], surf[pts]) + Ta[:, :3, 3]
                return xa, jnp.max(-sd(Xa) - tol_pts) <= worst

            x_new, dv, done = x, jnp.zeros(nv), jnp.zeros((), bool)
            for a in (1.0, 0.5, 0.25):
                xa, ok = trial(a)
                take = ok & ~done
                x_new, dv, done = jnp.where(take, xa, x_new), jnp.where(take, a * v, dv), done | ok
            return (x_new, delta + dv), ((dv, H) if hessian else dv)

        if hessian:
            def step_h(carry, _):  # only the last step's matrix is kept (in the carry, not stacked)
                (xn, dn), (_, Hn) = step(carry[:2], None)
                return (xn, dn, Hn), None

            (x, delta, H_last), _ = jax.lax.scan(step_h, (x0, jnp.zeros(nv), jnp.zeros((nv, nv))), None, length=iters)
            q = M.x_to_card(x)
            q = q.at[3:6].set(M.aa_nearest(q[3:6], q0[3:6]))
            Tp = model.poses(x)[ls]
            depth1 = jnp.max(-sd(jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[pts]) + Tp[:, :3, 3]))
            return q, depth0, depth1, delta, H_last
        (x, _), _ = jax.lax.scan(step, (x0, jnp.zeros(nv)), None, length=iters)
        q = M.x_to_card(x)
        q = q.at[3:6].set(M.aa_nearest(q[3:6], q0[3:6]))
        Tp = model.poses(x)[ls]
        depth1 = jnp.max(-sd(jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[pts]) + Tp[:, :3, 3]))
        return q, depth0, depth1

    axes = (0, 0, 0, 0, 0, 0, 0, 0, None, None, None, None, 0, 0)
    by_top_k = jax.vmap(functools.partial(frame, True, n_cand), in_axes=axes)
    # surface_nonzero_size (exact): the nonzero branch reads only this many candidates and is taken
    # when no frame of the batch has more close samples; otherwise top_k over n_cand, which holds
    # every close sample whenever they are at most n_cand (the same candidate set as nonzero; the
    # scatter-max below does not depend on their order).
    nz = min(int(st.surface_nonzero_size) or n_cand, n_cand)
    by_nonzero = jax.vmap(functools.partial(frame, False, nz), in_axes=axes)

    def batch(q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing):
        # The top_k / nonzero choice is made once for the batch: a per-frame lax.cond under vmap
        # runs both branches for every frame, and top_k over the ~10k samples is the costlier one.
        X0, coarse = jax.vmap(coarse_depth, in_axes=(0, 0, 0, None, None, None, None))(
            q0, Ro, po, values, shape, origin, spacing)
        n_close = jnp.max(jnp.sum(coarse < COARSE_BAND_MM - tol, -1))
        args = (q0, act, c, alpha, psi, rho, Ro, po, values, shape, origin, spacing, X0, coarse)
        return jax.lax.cond(n_close > nz, lambda a: by_top_k(*a), lambda a: by_nonzero(*a), args)

    return jax.jit(batch)


_GRID_ARGS_MEMO = None


def grid_args(grid: Any) -> tuple:
    """:func:`_grid_args`, memoised per grid object with ``EMR_FAST_PREP`` on (the same arrays)."""
    from extreme_motion_retargeting.prep import Memo, fast_prep

    if not fast_prep():
        return _grid_args(grid)
    global _GRID_ARGS_MEMO
    if _GRID_ARGS_MEMO is None:
        _GRID_ARGS_MEMO = Memo(limit=4)
    return _GRID_ARGS_MEMO.get_by_identity(grid, lambda: _grid_args(grid))


def _grid_args(grid: Any) -> tuple:
    """``(values, shape, origin, spacing)`` of an ``ObjectSDFGrid`` as the jitted functions take them;
    for a list of grids (one per rigid body of an articulated object, each in its body frame) the
    grids padded to one side and stacked. A list of one grid is that grid."""
    if isinstance(grid, (list, tuple)):
        if len(grid) == 1:
            return _grid_args(grid[0])
        side = grid_side(max(int(max(np.asarray(g.values).shape)) for g in grid))
        return (jnp.asarray(np.stack([pad_grid(np.asarray(g.values), side) for g in grid])),
                jnp.asarray(np.asarray([np.asarray(g.values).shape for g in grid], np.float64)),
                jnp.asarray(np.asarray([np.asarray(g.origin, np.float64) for g in grid])),
                jnp.asarray(np.asarray([float(g.spacing) for g in grid], np.float64)))
    return (jnp.asarray(pad_grid(np.asarray(grid.values))), jnp.asarray(np.asarray(grid.values.shape, np.float64)),
            jnp.asarray(np.asarray(grid.origin, np.float64)), float(grid.spacing))


def pose_args(poses: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(Ro, po)``: the object's rotations ``[T, 3, 3]`` and origins ``[T, 3]`` from its poses
    ``[T, 4, 4]``; for a list of body poses (one ``[T, 4, 4]`` per body, the order of
    :func:`grid_args`'s list) ``[T, K, 3, 3]`` and ``[T, K, 3]``. A list of one is that body's."""
    if isinstance(poses, (list, tuple)):
        if len(poses) == 1:
            return pose_args(poses[0])
        P = np.stack([np.asarray(p, np.float64) for p in poses], 1)
    else:
        P = np.asarray(poses, np.float64)
    return P[..., :3, :3], P[..., :3, 3]


def make_far_test(fm: Any):
    """Jitted ``f(q [T, dof], Ro [T, 3, 3], po [T, 3], values, shape, origin, spacing) -> [T]``: a lower
    bound (mm) of the distance from the hand to the object per frame, from one sphere per link
    (``fm.lk_*``): the grid's trilinear value at the sphere's centre (a 1-Lipschitz distance, read
    within a cell diagonal) less the radius, or outside the grid its distance to the grid's box."""
    model = fm.m
    lk_link, lk_cen, lk_rad = fm.lk_link, fm.lk_cen, fm.lk_rad

    def one(q0, Ro, po, values, shape, origin, spacing):
        P = model.poses(M.card_to_x(q0))[lk_link]
        cw = jnp.einsum("lij,lj->li", P[:, :3, :3], lk_cen) + P[:, :3, 3]

        def body(values, shape, origin, spacing, Ro, po):  # per sphere, against one grid
            pl = jnp.einsum("ji,nj->ni", Ro, cw - po)
            inside = origin + jnp.clip((pl - origin) / spacing, 0.0, shape - 1.0) * spacing
            out = jnp.linalg.norm(pl - inside, axis=-1)
            lb = sample_grid(values, shape, origin, spacing, pl) - out - lk_rad - spacing * math.sqrt(3.0)
            return jnp.maximum(lb, out - lk_rad)

        return jnp.min(over_bodies(body, values, shape, origin, spacing, Ro, po)) * M.MM

    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, None, None, None)))


def surface_subset(surf: np.ndarray, link: np.ndarray, frac: float, tip_links: np.ndarray) -> np.ndarray:
    """Indices (sorted, so the link blocks stay contiguous) of a farthest-point subset of each link's
    hand-surface samples: ``frac`` of them, twice that on the fingertip links, at least 16 per link."""
    keep = []
    tips = set(int(t) for t in np.asarray(tip_links).ravel())
    for l in np.unique(link):
        idx = np.flatnonzero(link == l)
        f = min(1.0, 2.0 * frac) if int(l) in tips else frac
        n = min(len(idx), max(16, int(round(f * len(idx)))))
        p = surf[idx]
        chosen = [0]
        d = np.sum((p - p[0]) ** 2, -1)
        for _ in range(n - 1):
            j = int(np.argmax(d))
            chosen.append(j)
            d = np.minimum(d, np.sum((p - p[j]) ** 2, -1))
        keep.append(idx[np.sort(np.asarray(chosen))])
    return np.concatenate(keep)


def polish_batches(n: int) -> list[tuple[int, int]]:
    """``(start, size)`` of the batches that cover ``n`` frames: ``CHUNK`` frames each, and the last
    frames (when ``CHUNK - TAIL_CHUNK`` or fewer remain) in batches of ``TAIL_CHUNK``. Each frame is
    solved on its own under ``vmap`` (the batch only picks top_k or nonzero, which give the same
    candidates), so the batch size changes the padding, not the result."""
    out, a = [], 0
    while a < n:
        size = CHUNK if n - a > CHUNK - TAIL_CHUNK else TAIL_CHUNK
        out.append((a, size))
        a += size
    return out


def surface_polish(fn, q: np.ndarray, fr: dict, grid: Any, poses: np.ndarray,
                   frames: np.ndarray | None = None, hessian: bool = False, per_frame: bool = False):
    """Run the polish over a trajectory. ``fr``: the solver's frame arrays (``active``, ``c``, ``alpha``,
    ``psi``, ``rho``); ``grid``: an ``ObjectSDFGrid`` of the object mesh; ``poses [T, 4, 4]`` object to world.
    An articulated object: ``grid`` a list of the bodies' grids (body frames) and ``poses`` the list of
    their poses (see :func:`grid_args`, :func:`pose_args`).
    ``frames``: only these frames are polished (the others are returned as given).
    ``hessian`` (``fn`` from ``make_polish(..., hessian=True)``): also return ``(delta [T, nv], H [T, nv, nv],
    polished [T] bool)``, each frame's change in tangent coordinates and its last Gauss-Newton matrix
    (zeros on the frames left out). ``per_frame``: also return ``(depth_before, depth_after)`` per polished
    frame (mm, in the order of ``frames``), the values the info's statistics are taken over."""
    T = len(q)
    values, shape, origin, spacing = grid_args(grid)
    Ro_all, po_all = pose_args(poses)
    sel = np.arange(T) if frames is None else np.asarray(frames, int)
    if len(sel) == 0:
        return np.array(q, copy=True), {"depth_mm_max_before": 0.0, "depth_mm_max_after": 0.0,
                                        "depth_mm_mean_before": 0.0, "depth_mm_mean_after": 0.0}
    out, d0, d1, dl, hs = [], [], [], [], []
    for a, size in polish_batches(len(sel)):
        part = sel[a:a + size]
        idx = np.r_[part, np.full(size - len(part), part[-1])]
        res = fn(jnp.asarray(q[idx]), jnp.asarray(fr["active"][idx]), jnp.asarray(fr["c"][idx]),
                 jnp.asarray(fr["alpha"][idx]), jnp.asarray(fr["psi"][idx]), jnp.asarray(fr["rho"][idx]),
                 jnp.asarray(Ro_all[idx]), jnp.asarray(po_all[idx]), values, shape, origin, spacing)
        out.append(np.asarray(res[0])[: len(part)])
        d0.append(np.asarray(res[1])[: len(part)])
        d1.append(np.asarray(res[2])[: len(part)])
        if hessian:
            dl.append(np.asarray(res[3])[: len(part)])
            hs.append(np.asarray(res[4])[: len(part)])
    d0, d1 = np.concatenate(d0), np.concatenate(d1)
    if frames is not None:
        full = np.array(q, copy=True)
        full[sel] = np.concatenate(out)
        out = [full]
    info = {"depth_mm_max_before": float(d0.max()), "depth_mm_max_after": float(d1.max()),
            "depth_mm_mean_before": float(np.maximum(d0, 0).mean()), "depth_mm_mean_after": float(np.maximum(d1, 0).mean())}
    extra = ((d0, d1),) if per_frame else ()
    if not hessian:
        return (np.concatenate(out), info) + extra
    dl, hs = np.concatenate(dl), np.concatenate(hs)
    delta, H = np.zeros((T, dl.shape[1])), np.zeros((T,) + hs.shape[1:])
    polished = np.zeros(T, bool)
    delta[sel], H[sel], polished[sel] = dl, hs, True
    return (np.concatenate(out), info, (delta, H, polished)) + extra


def prior_weights(st: Any, nj: int) -> np.ndarray:
    """The polish's prior weights per tangent coordinate (wrist translation per m, rotation, joints)."""
    return np.r_[np.full(3, float(st.surface_wt) * M.MM), np.full(3, float(st.surface_wr)), np.full(nj, float(st.surface_wj))]


def info_smooth(delta: np.ndarray, H: np.ndarray, polished: np.ndarray, w_prior: np.ndarray, lam: float) -> np.ndarray:
    """``argmin_x sum_t (x_t - d_t)' A_t (x_t - d_t) + lam * sum_t |W (x_{t-1} - 2 x_t + x_{t+1})|^2``
    (``surface_smooth="info"``): ``A_t`` the frame's last Gauss-Newton matrix ``H_t`` (on a frame left
    out of the polish ``W^2``, which holds its zero change), ``W = diag(w_prior)``. Where a frame's rows
    pin the change down (``H_t`` far above the prior) it stays; along the directions only the prior
    holds, the change is smoothed like a Whittaker smoother of weight ``lam``. One banded Cholesky solve
    (frame-major unknowns: the bandwidth is two frames)."""
    T, n = delta.shape
    if T < 3 or lam <= 0:
        return np.array(delta, copy=True)
    W2 = np.asarray(w_prior, np.float64) ** 2
    A = np.where(polished[:, None, None], H, np.diag(W2)[None])
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    # bands of D'D (D: second differences, [T - 2, T]): offsets 0, 1, 2
    c = np.array([1.0, -2.0, 1.0])
    b0, b1, b2 = np.zeros(T), np.zeros(T - 1), np.ones(T - 2)
    for a in range(3):
        b0[a:a + T - 2] += c[a] ** 2
    for a in range(2):
        b1[a:a + T - 2] += c[a] * c[a + 1]
    u = 2 * n
    ab = np.zeros((u + 1, T * n))  # upper form: ab[u + i - j, j] = K[i, j]
    iu, ju = np.triu_indices(n)  # every upper-triangle entry of every frame's block in one assignment
    ab[(u + iu - ju)[:, None], (np.arange(T) * n)[None] + ju[:, None]] = A[:, iu, ju].T
    ab[u] += lam * (b0[:, None] * W2[None]).ravel()
    ab[u - n, n:] = lam * (b1[:, None] * W2[None]).ravel()
    ab[0, 2 * n:] = lam * (b2[:, None] * W2[None]).ravel()
    rhs = np.einsum("tij,tj->ti", A, delta).ravel()
    return solveh_banded(ab, rhs).reshape(T, n)


def make_apply(fm: Any):
    """Jitted ``f(q0 [B, dof], v [B, nv]) -> q [B, dof]``: the poses ``q0`` moved by tangent changes ``v``
    (the polish's integration; joints clipped to their limits, wrist axis-angle kept near ``q0``'s)."""
    model = fm.m
    q_lo, q_hi = jnp.asarray(model.q_lower), jnp.asarray(model.q_upper)

    def one(q0, v):
        x = fm.m.robot.integrate(M.card_to_x(q0), v, 1.0)
        x = x.at[7:].set(jnp.clip(x[7:], q_lo, q_hi))
        q = M.x_to_card(x)
        return q.at[3:6].set(M.aa_nearest(q[3:6], q0[3:6]))

    return jax.jit(jax.vmap(one))


def apply_change(fn, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """:func:`make_apply`'s function over a whole trajectory, in ``CHUNK`` batches (one compiled shape)."""
    out = []
    for a in range(0, len(q), CHUNK):
        idx = np.minimum(np.arange(a, a + CHUNK), len(q) - 1)
        out.append(np.asarray(fn(jnp.asarray(q[idx]), jnp.asarray(v[idx])))[: min(CHUNK, len(q) - a)])
    return np.concatenate(out)


__all__ = ["apply_change", "grid_args", "grid_side", "info_smooth", "make_apply", "make_far_test", "make_polish",
           "nearest_grid", "over_bodies", "pad_grid", "polish_batches", "pose_args", "prior_weights", "sample_grid",
           "surface_polish", "surface_subset"]
