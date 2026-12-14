"""Sparse vectorized NumPy + batched-JAX hard-row evaluation and linearisation for Stage 3 (:mod:`.traj_opt`).

In Stage 3, a hard row ``c_i >= 0`` contributes to the penalty ``0.5 * rho * sum(gain * max(cush - c_i, 0)^2)``
and its Gauss-Newton Hessian/gradient ONLY when ``c_i < cush`` (typically 1-3 % of all rows). Evaluating every
envelope point, hull plane, capsule spine and self-collision pair in static-shape JAX wastes >95 % of Stage 3's
CPU time on inactive rows.

This module computes the exact same mathematical penalty and Gauss-Newton blocks using:

1. exact per-link bounding-sphere culling against precomputed heightfield ``maximum_filter`` bounds;
2. Z-only BLAS projection (``R[:, 2, :] @ pts.T``) before computing ``(x, y)`` or checking ``max_h1``;
3. exact O(1) flat-cell SDF (``phi = z - h``, ``grad = [0, 0, 1]``) and one bucketed JAX ``terrain_sdf_jax`` call
   for only the surviving non-flat candidate points;
4. exact analytical directional point Jacobians (``((p - pos_k) x g) . axis_k``) evaluated ONLY on violated rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from emr.solvers.jax_setup import CompiledCache


def build_terrain_tables(
    terrain: Any, heights: np.ndarray, meta: np.ndarray, sdf_window: int, link_r: np.ndarray
) -> dict[str, Any]:
    """Precompute per-clip heightfield max/flat tables and per-link-radius ``maximum_filter`` tables (once per clip)."""
    import jax.numpy as jnp
    from scipy.ndimage import maximum_filter

    from emr.geometry.terrain import window_flat_table, window_max_table

    dx = float(meta[2])
    nx, ny = int(meta[3]), int(meta[4])
    max_h1 = window_max_table(heights, 1)
    flat_w1 = window_flat_table(heights, 1, max_h=max_h1)
    w2 = int(sdf_window)
    max_h2 = max_h1 if w2 == 1 else window_max_table(heights, w2)
    flat_w2 = flat_w1 if w2 == 1 else window_flat_table(heights, w2, max_h=max_h2)

    h_valid = heights[:nx, :ny]
    rad_cells = np.ceil(link_r / dx).astype(np.int64) + 2
    rad_cells_edge = np.ceil((link_r + 0.09) / dx).astype(np.int64) + 2
    hmax_by_rad: dict[int, np.ndarray] = {}
    for rc in np.unique(np.concatenate([rad_cells, rad_cells_edge])):
        size = 2 * int(rc) + 1
        hmax_by_rad[int(rc)] = maximum_filter(h_valid, size=size, mode="nearest")

    return {
        "heights": heights,
        "meta": meta,
        "h_j": jnp.asarray(heights),
        "m_j": jnp.asarray(meta),
        "max_h1": max_h1,
        "flat_w1": flat_w1,
        "max_h2": max_h2,
        "flat_w2": flat_w2,
        "rad_cells": rad_cells,
        "rad_cells_edge": rad_cells_edge,
        "hmax_by_rad": hmax_by_rad,
        "dx": dx,
        "min_x": float(meta[0]),
        "min_y": float(meta[1]),
        "nx": nx,
        "ny": ny,
        "hi_x": float(meta[0]) + (nx - 1) * dx,
        "hi_y": float(meta[1]) + (ny - 1) * dx,
    }


def _accum_frame_blocks(
    h_tt: np.ndarray,
    g_t: np.ndarray,
    frame_ids: np.ndarray,
    rows: np.ndarray,
    weights: np.ndarray,
    viols: np.ndarray,
    *,
    shares: np.ndarray | None = None,
    h_pp: np.ndarray | None = None,
    h_tp: np.ndarray | None = None,
    g_p: np.ndarray | None = None,
) -> None:
    """Accumulate ``w * (J^T J)`` and ``-(w * viol) @ J`` per frame via one BLAS GEMM per active frame."""
    if not len(frame_ids):
        return
    order = np.argsort(frame_ids, kind="stable")
    f_ord = frame_ids[order]
    j_ord = rows[order]
    w_ord = weights[order]
    v_ord = viols[order]
    s_ord = shares[order] if shares is not None else None
    u_frames, starts = np.unique(f_ord, return_index=True)
    ends = np.append(starts[1:], len(f_ord))
    for idx_u, f in enumerate(u_frames):
        a, b = int(starts[idx_u]), int(ends[idx_u])
        jf = j_ord[a:b]
        wf = w_ord[a:b]
        vf = v_ord[a:b]
        if s_ord is None:
            h_tt[f] += (jf * wf[:, None]).T @ jf
            g_t[f] -= (wf * vf) @ jf
        else:
            sf = s_ord[a:b]
            om = 1.0 - sf
            w_tt = wf * sf * sf
            w_pp = wf * om * om
            w_tp = wf * sf * om
            h_tt[f] += (jf * w_tt[:, None]).T @ jf
            g_t[f] -= (wf * vf * sf) @ jf
            assert h_pp is not None and h_tp is not None and g_p is not None
            h_pp[f] += (jf * w_pp[:, None]).T @ jf
            h_tp[f] += (jf * w_tp[:, None]).T @ jf
            g_p[f] -= (wf * vf * om) @ jf


class SparseHardTerms:
    """Sparse exact hard-row evaluator and Gauss-Newton builder for Stage 3."""

    _BUCKETS_W1 = (64, 256, 1024, 4096)
    _BUCKETS_W2 = (32, 128, 512)

    def __init__(self, robot: Any, st: Any, sc: Any, spec: Any, self_gain: float) -> None:
        self.robot = robot
        self.st = st
        self.sc = sc
        self.spec = spec
        self.self_gain = float(self_gain)
        self.nv = int(robot.nv)
        self.margin = float(spec.margin)
        self.edge_margin = float(spec.edge_margin)
        self.sdf_window = int(spec.sdf_window)
        self.substeps = int(spec.substeps)
        self.edge_rows = int(spec.edge_rows)
        self.self_rows = int(spec.self_rows)

        # Robot kinematic metadata for exact analytical directional Jacobians
        self.joint_axes = np.asarray(robot.joint_axes, dtype=np.float64)
        self.vel_mask = np.asarray(robot.velocity_mask, dtype=np.float64)
        self.rev_mask = np.asarray(robot.revolute_mask, dtype=bool)

        # Per-link envelope geometry & tight bounding spheres
        n_links = int(st.env_idx.shape[0])
        self.n_links = n_links
        self.link_j = np.zeros(n_links, dtype=np.int64)
        self.link_c = np.zeros((n_links, 3), dtype=np.float64)
        self.link_r = np.zeros(n_links, dtype=np.float64)
        self.link_pts: list[np.ndarray] = []
        for l in range(n_links):
            idx = st.env_idx[l, st.env_valid[l]]
            pts = np.ascontiguousarray(st.env_pts[idx], dtype=np.float64)
            self.link_j[l] = int(st.env_joint[idx[0]])
            c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
            self.link_c[l] = c
            self.link_r[l] = float(np.linalg.norm(pts - c, axis=-1).max())
            self.link_pts.append(pts)

        # Per-link kept row counts for main pose and substeps (exact match to st.env_keep / st.sub_keep)
        self.env_k = np.bincount(st.env_keep // st.kmax, minlength=n_links).astype(np.int64)
        self.sub_k = np.bincount(st.sub_keep // st.kmax, minlength=n_links).astype(np.int64)

        # Hull geometry + conservative bounding radius for edge culling
        self.hull_j = np.asarray(st.hull_joint, dtype=np.int64)
        self.hull_n = np.ascontiguousarray(st.hull_n, dtype=np.float64)  # [L, m, 3]
        self.hull_d = np.ascontiguousarray(st.hull_d, dtype=np.float64)  # [L, m]
        # Map each hull link to its envelope bounding sphere (same joint order)
        j_to_l = {int(self.link_j[l]): l for l in range(n_links)}
        self.hull_c = np.zeros((len(self.hull_j), 3), dtype=np.float64)
        self.hull_r = np.zeros(len(self.hull_j), dtype=np.float64)
        self.hull_to_link = np.full(len(self.hull_j), -1, dtype=np.int64)
        for i, hj in enumerate(self.hull_j):
            if int(hj) in j_to_l:
                l_idx = j_to_l[int(hj)]
                self.hull_c[i] = self.link_c[l_idx]
                self.hull_r[i] = self.link_r[l_idx]
                self.hull_to_link[i] = l_idx
            else:
                self.hull_r[i] = 0.5

        # Effector sole corners and capsule spine spheres
        self.sole_j = np.repeat(np.asarray(st.eff_joint, dtype=np.int64)[:2], 4)
        self.cap_j = np.asarray(st.cap_joint, dtype=np.int64)
        self.cap_pts = np.ascontiguousarray(st.cap_pts, dtype=np.float64)
        self.cap_r = np.asarray(st.cap_r, dtype=np.float64)

        # Capsule self-collision precomputed midpoint/half-length bounds
        if sc is not None:
            self.sc_j = np.asarray(sc.joint_idx, dtype=np.int64)
            self.sc_p0 = np.ascontiguousarray(sc.p0, dtype=np.float64)
            self.sc_p1 = np.ascontiguousarray(sc.p1, dtype=np.float64)
            self.sc_pairs = np.asarray(sc.pairs, dtype=np.int64)
            self.sc_offset = np.asarray(sc.offset, dtype=np.float64)
            self.sc_mid = 0.5 * (self.sc_p0 + self.sc_p1)
            self.sc_hl = 0.5 * np.linalg.norm(self.sc_p1 - self.sc_p0, axis=-1)
            self.sc_pair_bound = (
                self.sc_hl[self.sc_pairs[:, 0]] + self.sc_hl[self.sc_pairs[:, 1]] + self.sc_offset
            )
            self.sc_keep_k = min(self.self_rows, len(self.sc_pairs))
        else:
            self.sc_keep_k = 0

        self._sdf_kernels: CompiledCache = CompiledCache(6)
        self._fk_kernel: Any = None
        self._terrain_cache: dict[tuple[int, tuple[int, int]], dict[str, Any]] = {}

    def terrain_tables(self, terrain: Any, heights: np.ndarray, meta: np.ndarray) -> dict[str, Any]:
        """Cached per-terrain tables."""
        key = (id(terrain), heights.shape)
        if key not in self._terrain_cache:
            self._terrain_cache.clear()
            self._terrain_cache[key] = build_terrain_tables(terrain, heights, meta, self.sdf_window, self.link_r)
        return self._terrain_cache[key]

    def _sdf_kernel(self, window: int, need_grad: bool, bucket: int) -> Any:
        key = (window, need_grad, bucket)
        if (hit := self._sdf_kernels.lookup(key)) is not None:
            return hit
        self._sdf_kernels.make_room()
        import jax

        from emr.geometry.terrain import terrain_sdf_jax

        if need_grad:
            fn = lambda p, h, m: terrain_sdf_jax(p, h, m, window, need_grad=True)  # noqa: E731
        else:
            fn = lambda p, h, m: terrain_sdf_jax(p, h, m, window, need_grad=False)[0]  # noqa: E731
        self._sdf_kernels[key] = jax.jit(fn)
        return self._sdf_kernels[key]

    def eval_sdf_batch(
        self, pts: np.ndarray, tbl: dict[str, Any], window: int, *, need_grad: bool
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate exact heightfield SDF on ``pts [M, 3]`` via one bucketed JAX kernel call."""
        import jax.numpy as jnp

        m_len = len(pts)
        if m_len == 0:
            return np.zeros(0, dtype=np.float64), (np.zeros((0, 3), dtype=np.float64) if need_grad else None)
        buckets = self._BUCKETS_W1 if window == 1 else self._BUCKETS_W2
        max_b = buckets[-1]
        h_j, m_j = tbl["h_j"], tbl["m_j"]
        if m_len <= max_b:
            b = next(bk for bk in buckets if bk >= m_len)
            kern = self._sdf_kernel(window, need_grad, b)
            buf = np.zeros((b, 3), dtype=np.float64)
            buf[:m_len] = pts
            if need_grad:
                phi, grad = kern(jnp.asarray(buf), h_j, m_j)
                return np.asarray(phi)[:m_len], np.asarray(grad)[:m_len]
            phi = kern(jnp.asarray(buf), h_j, m_j)
            return np.asarray(phi)[:m_len], None

        kern = self._sdf_kernel(window, need_grad, max_b)
        phi_out = np.empty(m_len, dtype=np.float64)
        grad_out = np.empty((m_len, 3), dtype=np.float64) if need_grad else None
        buf = np.zeros((max_b, 3), dtype=np.float64)
        for s in range(0, m_len, max_b):
            e = min(s + max_b, m_len)
            k = e - s
            buf[:k] = pts[s:e]
            if k < max_b:
                buf[k:] = 0.0
            if need_grad:
                phi_b, grad_b = kern(jnp.asarray(buf), h_j, m_j)
                phi_out[s:e] = np.asarray(phi_b)[:k]
                assert grad_out is not None
                grad_out[s:e] = np.asarray(grad_b)[:k]
            else:
                phi_b = kern(jnp.asarray(buf), h_j, m_j)
                phi_out[s:e] = np.asarray(phi_b)[:k]
        return phi_out, grad_out

    def fk_batch(self, q: np.ndarray, chunk: int = 128) -> np.ndarray:
        """Batched JAX FK ``[P, nv, 4, 4]`` with fixed chunk size to avoid recompiles across window lengths."""
        import jax
        import jax.numpy as jnp

        if self._fk_kernel is None:
            self._fk_kernel = jax.jit(jax.vmap(self.robot.joint_to_world_transforms))
        p_len = len(q)
        if p_len == 0:
            return np.zeros((0, self.nv, 4, 4), dtype=np.float64)
        out = np.empty((p_len, self.nv, 4, 4), dtype=np.float64)
        for s in range(0, p_len, chunk):
            c = q[s : s + chunk]
            k = len(c)
            if k < chunk:
                pad = np.empty((chunk, q.shape[1]), dtype=np.float64)
                pad[:k] = c
                pad[k:] = c[-1]
            else:
                pad = c
            out[s : s + k] = np.asarray(self._fk_kernel(jnp.asarray(pad)))[:k]
        return out

    def _dir_jacobians(
        self, tfs_all: np.ndarray, pose_ids: np.ndarray, joint_ids: np.ndarray, pts_w: np.ndarray, grads: np.ndarray
    ) -> np.ndarray:
        """Exact directional point Jacobians ``grad @ J_p(pw)`` ``[M, nv]`` via pose-grouped ``[M_u, 6] @ [6, nv]``
        BLAS GEMMs using ``((p - pos_k) x g) . ax_k = (p x g) . ax_k - g . (ax_k x pos_k)``.
        """
        m_len = len(pose_ids)
        if m_len == 0:
            return np.zeros((0, self.nv), dtype=np.float64)
        order = np.argsort(pose_ids, kind="stable")
        p_ord = pose_ids[order]
        u_poses, starts = np.unique(p_ord, return_index=True)
        ends = np.append(starts[1:], m_len)

        t_u = tfs_all[u_poses]  # [U, nv, 4, 4]
        pos_u = t_u[:, :, :3, 3]  # [U, nv, 3]
        ax_u = np.matmul(t_u[:, :, :3, :3], self.joint_axes[None, :, :, None])[..., 0]  # [U, nv, 3]
        # Inline cross(ax_u, pos_u) without np.cross Python overhead
        bx = ax_u[..., 1] * pos_u[..., 2] - ax_u[..., 2] * pos_u[..., 1]
        by = ax_u[..., 2] * pos_u[..., 0] - ax_u[..., 0] * pos_u[..., 2]
        bz = ax_u[..., 0] * pos_u[..., 1] - ax_u[..., 1] * pos_u[..., 0]
        # Build [U, 6, nv] matrix: rows 0..2 multiply (p x g), rows 3..5 multiply g
        rev = self.rev_mask  # [nv]
        k_mat = np.empty((len(u_poses), 6, self.nv), dtype=np.float64)
        k_mat[:, 0, :] = np.where(rev, ax_u[:, :, 0], 0.0)
        k_mat[:, 1, :] = np.where(rev, ax_u[:, :, 1], 0.0)
        k_mat[:, 2, :] = np.where(rev, ax_u[:, :, 2], 0.0)
        k_mat[:, 3, :] = np.where(rev, -bx, ax_u[:, :, 0])
        k_mat[:, 4, :] = np.where(rev, -by, ax_u[:, :, 1])
        k_mat[:, 5, :] = np.where(rev, -bz, ax_u[:, :, 2])

        # Inline p x g for all M rows -> [M, 6] ordered by pose
        p_o = pts_w[order]
        g_o = grads[order]
        feats = np.empty((m_len, 6), dtype=np.float64)
        feats[:, 0] = p_o[:, 1] * g_o[:, 2] - p_o[:, 2] * g_o[:, 1]
        feats[:, 1] = p_o[:, 2] * g_o[:, 0] - p_o[:, 0] * g_o[:, 2]
        feats[:, 2] = p_o[:, 0] * g_o[:, 1] - p_o[:, 1] * g_o[:, 0]
        feats[:, 3:] = g_o

        rows_ord = np.empty((m_len, self.nv), dtype=np.float64)
        for u in range(len(u_poses)):
            a, b = int(starts[u]), int(ends[u])
            rows_ord[a:b] = feats[a:b] @ k_mat[u]
        rows_ord *= self.vel_mask[joint_ids[order]]

        out = np.empty((m_len, self.nv), dtype=np.float64)
        out[order] = rows_ord
        return out

    def _interpolate_substeps(
        self, q: np.ndarray, qp: np.ndarray, sub_on: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All active substep poses ``q_sub [P_sub, nq]``, their frame indices ``[P_sub]`` and shares ``[P_sub]``."""
        from emr.eval.parkour import slerp

        if self.substeps <= 0 or not sub_on.any():
            z0 = np.zeros((0, q.shape[1]), dtype=np.float64)
            return z0, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
        act_frames = np.flatnonzero(sub_on)
        q0 = qp[act_frames]
        q1 = q[act_frames]
        n_act = len(act_frames)
        q_list, f_list, s_list = [], [], []
        for k in range(1, self.substeps + 1):
            s = k / (self.substeps + 1.0)
            mid = (1.0 - s) * q0 + s * q1
            mid[:, 3:7] = slerp(q0[:, 3:7], q1[:, 3:7], s)
            q_list.append(mid)
            f_list.append(act_frames)
            s_list.append(np.full(n_act, s, dtype=np.float64))
        return np.concatenate(q_list, axis=0), np.concatenate(f_list), np.concatenate(s_list)

    def evaluate(
        self,
        q: np.ndarray,
        qp: np.ndarray,
        tfs_main: np.ndarray,
        fr: dict[str, np.ndarray],
        cush: np.ndarray,
        tbl: dict[str, Any],
        rho: float,
        linear: bool,
    ) -> dict[str, Any]:
        """Evaluate sparse exact hard-row penalties and (when ``linear``) Gauss-Newton blocks over ``n`` frames."""
        n = len(q)
        nv = self.nv
        margin = self.margin
        f_pen = np.zeros(n, dtype=np.float64)
        c_min = cush.copy()
        c_sub_min = cush.copy()
        h_tt = np.zeros((n, nv, nv), dtype=np.float64) if linear else None
        h_pp = np.zeros((n, nv, nv), dtype=np.float64) if linear else None
        h_tp = np.zeros((n, nv, nv), dtype=np.float64) if linear else None
        g_t = np.zeros((n, nv), dtype=np.float64) if linear else None
        g_p = np.zeros((n, nv), dtype=np.float64) if linear else None

        # ---- 1 & 2. Envelope points (main pose + substeps)
        sub_on = np.asarray(fr["sub_on"], dtype=bool)
        q_sub, sub_frames, sub_shares = self._interpolate_substeps(q, qp, sub_on)
        tfs_sub = self.fk_batch(q_sub) if len(q_sub) else np.zeros((0, nv, 4, 4), dtype=np.float64)
        tfs_all = np.concatenate([tfs_main, tfs_sub], axis=0) if len(tfs_sub) else tfs_main
        pose_frame = np.concatenate([np.arange(n, dtype=np.int64), sub_frames])
        pose_share = np.concatenate([np.ones(n, dtype=np.float64), sub_shares])
        pose_tau = margin + cush[pose_frame]

        dx, min_x, min_y = tbl["dx"], tbl["min_x"], tbl["min_y"]
        nx, ny, hi_x, hi_y = tbl["nx"], tbl["ny"], tbl["hi_x"], tbl["hi_y"]
        max_h1, flat_w1 = tbl["max_h1"], tbl["flat_w1"]
        rad_cells, hmax_by_rad = tbl["rad_cells"], tbl["hmax_by_rad"]

        tl = tfs_all[:, self.link_j]  # [P, L, 4, 4]
        wc = tl[..., :3, 3] + np.matmul(tl[..., :3, :3], self.link_c[None, :, :, None])[..., 0]
        ijx = np.clip(np.rint((wc[..., 0] - min_x) / dx).astype(np.int64), 0, nx - 1)
        ijy = np.clip(np.rint((wc[..., 1] - min_y) / dx).astype(np.int64), 0, ny - 1)

        # Collect z-passing hits across all 30 links FIRST, then do ONE single vectorized grid-lookup pass
        hit_p: list[np.ndarray] = []
        hit_l: list[np.ndarray] = []
        hit_ni: list[np.ndarray] = []
        hit_xw: list[np.ndarray] = []
        hit_yw: list[np.ndarray] = []
        hit_zw: list[np.ndarray] = []

        for l in range(self.n_links):
            hmax_l = hmax_by_rad[int(rad_cells[l])][ijx[:, l], ijy[:, l]]
            h_lim = hmax_l + pose_tau
            ps = np.flatnonzero((wc[:, l, 2] - self.link_r[l]) <= h_lim)
            if not len(ps):
                continue
            pts = self.link_pts[l]
            tp = tfs_all[ps, self.link_j[l]]
            zw = tp[:, 2:3, 3] + tp[:, 2, :3] @ pts.T
            z_ok = zw <= h_lim[ps][:, None]
            if not z_ok.any():
                continue
            pi, ni = np.nonzero(z_ok)
            zw_h = zw[pi, ni]
            if len(pi) * 4 > z_ok.size:
                xw = (tp[:, 0:1, 3] + tp[:, 0, :3] @ pts.T)[pi, ni]
                yw = (tp[:, 1:2, 3] + tp[:, 1, :3] @ pts.T)[pi, ni]
            else:
                pts_h = pts[ni]
                xw = tp[pi, 0, 3] + (tp[pi, 0, :3] * pts_h).sum(axis=1)
                yw = tp[pi, 1, 3] + (tp[pi, 1, :3] * pts_h).sum(axis=1)
            hit_p.append(ps[pi])
            hit_l.append(np.full(len(pi), l, dtype=np.int64))
            hit_ni.append(ni)
            hit_xw.append(xw)
            hit_yw.append(yw)
            hit_zw.append(zw_h)

        if hit_p:
            hp = np.concatenate(hit_p)
            hl = np.concatenate(hit_l)
            hni = np.concatenate(hit_ni)
            hx = np.concatenate(hit_xw)
            hy = np.concatenate(hit_yw)
            hz = np.concatenate(hit_zw)
            i0 = np.clip(np.floor((np.clip(hx, min_x, hi_x) - min_x) / dx).astype(np.int64) - 1, 0, nx - 4)
            j0 = np.clip(np.floor((np.clip(hy, min_y, hi_y) - min_y) / dx).astype(np.int64) - 1, 0, ny - 4)
            mh = max_h1[i0, j0]
            ok = (hz - mh) < pose_tau[hp]
            if ok.any():
                all_p = hp[ok]
                all_l = hl[ok]
                all_ni = hni[ok]
                all_xyz = np.column_stack((hx[ok], hy[ok], hz[ok]))
                all_flat = flat_w1[i0[ok], j0[ok]]
                all_phi = hz[ok] - mh[ok]

                nf_idx = np.flatnonzero(~all_flat)
                if len(nf_idx):
                    phi_nf, _ = self.eval_sdf_batch(all_xyz[nf_idx], tbl, 1, need_grad=False)
                    all_phi[nf_idx] = phi_nf

                # Keep ONLY violated points (phi < margin + cush)
                v_mask = all_phi < pose_tau[all_p]
                if v_mask.any():
                    vp = all_p[v_mask]
                    vl = all_l[v_mask]
                    vni = all_ni[v_mask]
                    vxyz = all_xyz[v_mask]
                    vflat = all_flat[v_mask]
                    vphi = all_phi[v_mask]

                    keys = vp * self.n_links + vl
                    order = np.lexsort((vni, vphi, keys))
                    keys_s = keys[order]
                    u_keys, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)
                    u_p = u_keys // self.n_links
                    u_l = u_keys % self.n_links
                    k_lim = np.where(u_p < n, self.env_k[u_l], self.sub_k[u_l])
                    if (counts > k_lim).any():
                        rank = np.arange(len(order)) - np.repeat(starts, counts)
                        sel = order[rank < np.repeat(k_lim, counts)]
                    else:
                        sel = order

                    sp_idx = vp[sel]
                    sl_idx = vl[sel]
                    sxyz = vxyz[sel]
                    sflat = vflat[sel]
                    sphi = vphi[sel]
                    sc_val = sphi - margin
                    sframe = pose_frame[sp_idx]
                    sviol = cush[sframe] - sc_val
                    np.add.at(f_pen, sframe, 0.5 * rho * sviol * sviol)

                    is_main = sp_idx < n
                    if is_main.any():
                        np.minimum.at(c_min, sframe[is_main], sc_val[is_main])
                    if (~is_main).any():
                        np.minimum.at(c_sub_min, sframe[~is_main], sc_val[~is_main])

                    if linear:
                        assert h_tt is not None and g_t is not None
                        sgrad = np.zeros_like(sxyz)
                        sgrad[sflat, 2] = 1.0
                        snf = np.flatnonzero(~sflat)
                        if len(snf):
                            _, g_nf = self.eval_sdf_batch(sxyz[snf], tbl, 1, need_grad=True)
                            assert g_nf is not None
                            sgrad[snf] = g_nf
                        rows = self._dir_jacobians(tfs_all, sp_idx, self.link_j[sl_idx], sxyz, sgrad)
                        w_arr = np.full(len(sp_idx), rho, dtype=np.float64)
                        if is_main.any():
                            _accum_frame_blocks(
                                h_tt, g_t, sframe[is_main], rows[is_main], w_arr[is_main], sviol[is_main]
                            )
                        if (~is_main).any():
                            _accum_frame_blocks(
                                h_tt,
                                g_t,
                                sframe[~is_main],
                                rows[~is_main],
                                w_arr[~is_main],
                                sviol[~is_main],
                                shares=pose_share[sp_idx[~is_main]],
                                h_pp=h_pp,
                                h_tp=h_tp,
                                g_p=g_p,
                            )

        # ---- 3. Sole corners (8 per main frame, w = sdf_window) & 4. Capsule spines (cap, w = sdf_window)
        w2 = self.sdf_window
        max_h2, flat_w2 = tbl["max_h2"], tbl["flat_w2"]
        c2_lim_x = nx - 1 - (2 * w2 + 1)
        c2_lim_y = ny - 1 - (2 * w2 + 1)
        tau_main = margin + cush

        eff_corners = fr["eff_corners"][:, :2].reshape(n, 8, 3)  # [n, 8, 3]
        ts = tfs_main[:, self.sole_j]  # [n, 8, 4, 4]
        kw = ts[..., :3, 3] + np.matmul(ts[..., :3, :3], eff_corners[..., None])[..., 0]
        kw_flat = kw.reshape(-1, 3)
        sole_f = np.repeat(np.arange(n, dtype=np.int64), 8)
        sole_j_all = np.tile(self.sole_j, n)
        sole_r = np.zeros(len(kw_flat), dtype=np.float64)

        if len(self.cap_j):
            tc = tfs_main[:, self.cap_j]  # [n, S, 4, 4]
            cw = tc[..., :3, 3] + np.matmul(tc[..., :3, :3], self.cap_pts[None, :, :, None])[..., 0]
            cw_flat = cw.reshape(-1, 3)
            n_cap = len(self.cap_j)
            cap_f = np.repeat(np.arange(n, dtype=np.int64), n_cap)
            cap_j_all = np.tile(self.cap_j, n)
            cap_r_all = np.tile(self.cap_r, n)
            w2_pts = np.concatenate([kw_flat, cw_flat], axis=0)
            w2_f = np.concatenate([sole_f, cap_f])
            w2_j = np.concatenate([sole_j_all, cap_j_all])
            w2_r = np.concatenate([sole_r, cap_r_all])
        else:
            w2_pts, w2_f, w2_j, w2_r = kw_flat, sole_f, sole_j_all, sole_r

        i0_2 = np.clip(np.floor((np.clip(w2_pts[:, 0], min_x, hi_x) - min_x) / dx).astype(np.int64) - w2, 0, c2_lim_x)
        j0_2 = np.clip(np.floor((np.clip(w2_pts[:, 1], min_y, hi_y) - min_y) / dx).astype(np.int64) - w2, 0, c2_lim_y)
        mh2 = max_h2[i0_2, j0_2]
        cand2 = (w2_pts[:, 2] - w2_r - mh2) < tau_main[w2_f]
        if cand2.any():
            c2_idx = np.flatnonzero(cand2)
            p2 = w2_pts[c2_idx]
            f2 = w2_f[c2_idx]
            j2 = w2_j[c2_idx]
            r2 = w2_r[c2_idx]
            is_f2 = flat_w2[i0_2[c2_idx], j0_2[c2_idx]]
            phi2 = p2[:, 2] - mh2[c2_idx]
            g2 = np.zeros_like(p2) if linear else None
            if linear and g2 is not None:
                g2[is_f2, 2] = 1.0
            nf2 = np.flatnonzero(~is_f2)
            if len(nf2):
                phi_nf2, g_nf2 = self.eval_sdf_batch(p2[nf2], tbl, w2, need_grad=linear)
                phi2[nf2] = phi_nf2
                if linear and g2 is not None and g_nf2 is not None:
                    g2[nf2] = g_nf2
            c_val2 = phi2 - r2 - margin
            v2 = c_val2 < cush[f2]
            if v2.any():
                vf2 = f2[v2]
                vc2 = c_val2[v2]
                viol2 = cush[vf2] - vc2
                np.add.at(f_pen, vf2, 0.5 * rho * viol2 * viol2)
                np.minimum.at(c_min, vf2, vc2)
                if linear and g2 is not None:
                    assert h_tt is not None and g_t is not None
                    rows2 = self._dir_jacobians(tfs_main, vf2, j2[v2], p2[v2], g2[v2])
                    _accum_frame_blocks(h_tt, g_t, vf2, rows2, np.full(len(vf2), rho, dtype=np.float64), viol2)

        # ---- 5. Terrain edges against link convex hulls
        edge = fr["edge"]  # [n, E, 3]
        edge_valid = np.asarray(fr["edge_valid"], dtype=bool)  # [n, E]
        if edge_valid.any() and self.edge_rows > 0:
            # Reuse wc[:n] for hull links mapped to env links, and terrain-surface cull before edge distance checks!
            n_h = len(self.hull_j)
            mapped = self.hull_to_link >= 0
            if mapped.all():
                wc_h = wc[:n, self.hull_to_link]
                ijx_h = ijx[:n, self.hull_to_link]
                ijy_h = ijy[:n, self.hull_to_link]
                rc_e = tbl["rad_cells_edge"][self.hull_to_link]
                h_near = np.empty((n, n_h), dtype=bool)
                for l_i in range(n_h):
                    hm_e = hmax_by_rad[int(rc_e[l_i])][ijx_h[:, l_i], ijy_h[:, l_i]]
                    h_near[:, l_i] = (wc_h[:, l_i, 2] - self.hull_r[l_i] - 0.085 - self.edge_margin - cush) <= hm_e
            else:
                th = tfs_main[:, self.hull_j]
                wc_h = th[..., :3, 3] + np.einsum("tlab,lb->tla", th[..., :3, :3], self.hull_c)
                h_near = np.ones((n, n_h), dtype=bool)
            e_t_mask = edge_valid.any(axis=1) & h_near.any(axis=1)
            et_list, el_list, ee_list = [], [], []
            for t_i in np.flatnonzero(e_t_mask):
                ls = np.flatnonzero(h_near[t_i])
                ev_t = edge_valid[t_i]
                e_t = edge[t_i, ev_t]  # [E_v, 3]
                e_idx_map = np.flatnonzero(ev_t)
                wc_t = wc_h[t_i, ls]  # [L_v, 3]
                d2 = (
                    np.sum(wc_t * wc_t, axis=-1, keepdims=True)
                    + np.sum(e_t * e_t, axis=-1)[None, :]
                    - 2.0 * (wc_t @ e_t.T)
                )
                r_cut = self.hull_r[ls] + 4.0 * (self.edge_margin + float(cush[t_i])) + 0.05
                e_hl, e_he = np.nonzero(d2 <= (r_cut * r_cut)[:, None])
                if len(e_hl):
                    et_list.append(np.full(len(e_hl), t_i, dtype=np.int64))
                    el_list.append(ls[e_hl])
                    ee_list.append(e_idx_map[e_he])
            if et_list:
                et = np.concatenate(et_list)
                el = np.concatenate(el_list)
                ee = np.concatenate(ee_list)
                # Group by link l so hull_n[l] [m, 3] is multiplied via BLAS GEMM (zero [M, 32, 3] fancy copy)
                ord_l = np.argsort(el, kind="stable")
                et, el, ee = et[ord_l], el[ord_l], ee[ord_l]
                t_hit = tfs_main[et, self.hull_j[el]]
                diff = edge[et, ee] - t_hit[:, :3, 3]
                p_loc = np.einsum("mba,mb->ma", t_hit[:, :3, :3], diff)
                plane_k = np.empty(len(et), dtype=np.int64)
                s_max = np.empty(len(et), dtype=np.float64)
                u_l, l_starts = np.unique(el, return_index=True)
                l_ends = np.append(l_starts[1:], len(el))
                for idx_l, lv in enumerate(u_l):
                    a, b = int(l_starts[idx_l]), int(l_ends[idx_l])
                    sd_l = p_loc[a:b] @ self.hull_n[lv].T - self.hull_d[lv]
                    pk_l = np.argmax(sd_l, axis=1)
                    plane_k[a:b] = pk_l
                    s_max[a:b] = sd_l[np.arange(b - a), pk_l]
                c_e = s_max - self.edge_margin
                v_e = c_e < cush[et]
                if v_e.any():
                    vet, vel, vee, vpk, vce = et[v_e], el[v_e], ee[v_e], plane_k[v_e], c_e[v_e]
                    ekeys = vet * n_h + vel
                    eord = np.lexsort((vee, vce, ekeys))
                    uk, es, ec = np.unique(ekeys[eord], return_index=True, return_counts=True)
                    if (ec > self.edge_rows).any():
                        rank_e = np.arange(len(eord)) - np.repeat(es, ec)
                        esel = eord[rank_e < self.edge_rows]
                    else:
                        esel = eord
                    ft_e, fl_e, fe_e, pk_e, ce_e = vet[esel], vel[esel], vee[esel], vpk[esel], vce[esel]
                    viol_e = cush[ft_e] - ce_e
                    np.add.at(f_pen, ft_e, 0.5 * rho * viol_e * viol_e)
                    np.minimum.at(c_min, ft_e, ce_e)
                    if linear:
                        assert h_tt is not None and g_t is not None
                        n_loc = self.hull_n[fl_e, pk_e]  # [M, 3]
                        r_hit = tfs_main[ft_e, self.hull_j[fl_e], :3, :3]  # [M, 3, 3]
                        n_w = np.einsum("mab,mb->ma", r_hit, n_loc)
                        rows_e = self._dir_jacobians(tfs_main, ft_e, self.hull_j[fl_e], edge[ft_e, fe_e], -n_w)
                        _accum_frame_blocks(h_tt, g_t, ft_e, rows_e, np.full(len(ft_e), rho, dtype=np.float64), viol_e)

        # ---- 6. Capsule self-collision
        if self.sc is not None and self.sc_keep_k > 0:
            from emr.tasks.locomotion.constraints import segment_closest_points

            tc_sc = tfs_main[:, self.sc_j]  # [n, C, 4, 4]
            mid_w = tc_sc[..., :3, 3] + np.matmul(tc_sc[..., :3, :3], self.sc_mid[None, :, :, None])[..., 0]
            pa_i, pb_i = self.sc_pairs[:, 0], self.sc_pairs[:, 1]
            dm = mid_w[:, pb_i] - mid_w[:, pa_i]  # [n, M_pairs, 3]
            d2_sc = np.sum(dm * dm, axis=-1)
            lim_sc = self.sc_pair_bound[None, :] + cush[:, None]
            cand_sc = d2_sc < lim_sc * lim_sc
            if cand_sc.any():
                st_f, st_p = np.nonzero(cand_sc)
                # Compute exact segment endpoints only for active pairs
                ca, cb = pa_i[st_p], pb_i[st_p]
                ta, tb = tc_sc[st_f, ca], tc_sc[st_f, cb]
                a0 = ta[:, :3, 3] + np.einsum("mab,mb->ma", ta[:, :3, :3], self.sc_p0[ca])
                a1 = ta[:, :3, 3] + np.einsum("mab,mb->ma", ta[:, :3, :3], self.sc_p1[ca])
                b0 = tb[:, :3, 3] + np.einsum("mab,mb->ma", tb[:, :3, :3], self.sc_p0[cb])
                b1 = tb[:, :3, 3] + np.einsum("mab,mb->ma", tb[:, :3, :3], self.sc_p1[cb])
                pa, pb = segment_closest_points(a0, a1, b0, b1)
                dist = np.sqrt(np.maximum(np.sum((pb - pa) ** 2, axis=-1), 1e-18))
                h_sc = dist - self.sc_offset[st_p]
                v_sc = h_sc < cush[st_f]
                if v_sc.any():
                    vf_s, vp_s, vh_s = st_f[v_sc], st_p[v_sc], h_sc[v_sc]
                    pa_s, pb_s, dist_s = pa[v_sc], pb[v_sc], dist[v_sc]
                    sord = np.lexsort((vp_s, vh_s, vf_s))
                    uk, ss, sc_cnt = np.unique(vf_s[sord], return_index=True, return_counts=True)
                    if (sc_cnt > self.sc_keep_k).any():
                        rank_s = np.arange(len(sord)) - np.repeat(ss, sc_cnt)
                        ssel = sord[rank_s < self.sc_keep_k]
                    else:
                        ssel = sord
                    fs, ps_i, hs = vf_s[ssel], vp_s[ssel], vh_s[ssel]
                    viol_s = cush[fs] - hs
                    rho_s = rho * self.self_gain
                    np.add.at(f_pen, fs, 0.5 * rho_s * viol_s * viol_s)
                    np.minimum.at(c_min, fs, hs)
                    if linear:
                        assert h_tt is not None and g_t is not None
                        n_dir = (pb_s[ssel] - pa_s[ssel]) / dist_s[ssel, None]
                        ja = self.sc_j[pa_i[ps_i]]
                        jb = self.sc_j[pb_i[ps_i]]
                        rows_s = self._dir_jacobians(tfs_main, fs, jb, pb_s[ssel], n_dir) - self._dir_jacobians(
                            tfs_main, fs, ja, pa_s[ssel], n_dir
                        )
                        _accum_frame_blocks(h_tt, g_t, fs, rows_s, np.full(len(fs), rho_s, dtype=np.float64), viol_s)

        out: dict[str, Any] = {"f_pen": f_pen, "c_min": c_min, "c_sub_min": c_sub_min}
        if linear:
            out.update({"h_tt": h_tt, "h_pp": h_pp, "h_tp": h_tp, "g_t": g_t, "g_p": g_p})
        return out
