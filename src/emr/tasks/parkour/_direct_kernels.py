"""The compiled kernels of the single-stage direct parkour solver (:mod:`.fast_opt`).

Two families, so that one clip length never compiles the expensive per-frame code again:

* :func:`make_chunk_kernels`: the per-frame scans (objective, hard rows, their Gauss-Newton blocks; the quarter
  substep check) over a chunk of :data:`CHUNK` frames, compiled once per optimizer (and terrain table shape);
* :func:`make_window_kernels`: per window length ``tb`` (a multiple of :data:`CHUNK`), the cheap whole-window
  parts that take the chunk outputs: the global temporal (acceleration, cap, jerk), zero-slip and augmented-Lagrangian
  (joint limits, joint speed, root pace) assembly inside XLA, the Jacobi-preconditioned ``float32`` block-banded
  Cholesky step with its exact quadratic model and the manifold retraction.
"""

from __future__ import annotations

from typing import Any

from emr.geometry import so3
from emr.tasks.parkour._direct_frame import FrameTerms, KernelContext
from emr.tasks.parkour._direct_statics import EDGE_CAP

CHUNK = 64  # frames per compiled per-frame scan


def _quat_log_rel(q_prev: Any, q_cur: Any) -> Any:
    import jax.numpy as jnp

    return so3.quat_log_rel(q_prev, q_cur, jnp)


def _retract(q: Any, d: Any, lo: Any, hi: Any) -> Any:
    import jax.numpy as jnp

    pos = q[:, :3] + d[:, :3]
    quat = so3.quat_mul(q[:, 3:7], so3.quat_exp(d[:, 3:6], jnp), jnp)
    quat = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
    quat = jnp.where(quat[:, :1] < 0.0, -quat, quat)
    qa = jnp.clip(q[:, 7:] + d[:, 6:], lo, hi)
    return jnp.concatenate([pos, quat, qa], axis=-1)


def make_chunk_kernels(c: KernelContext, ft: FrameTerms) -> dict[str, Any]:
    """Jitted per-frame scans over one chunk of :data:`CHUNK` frames: ``lin`` / ``lin_nosub`` (merit terms, Hessian
    blocks and gradients with and without the swept substeps), ``eval`` (merit terms only; with the substep masks
    off it reads exactly as without them) and
    ``check_q`` (the quarter-substep clearance of the fast-moving frames)."""
    import jax
    import jax.numpy as jnp

    nv, has_sub = c.nv, c.has_sub
    eval_obj, eval_sub_at, eval_collision = ft.eval_obj, ft.eval_sub_at, ft.eval_collision

    def _make_frames_eval() -> Any:
        def _frames(
            q: Any,
            qp: Any,
            frs: Any,
            sub_on: Any,
            sub4_on: Any,
            cush: Any,
            valid: Any,
            terr: Any,
            rho: Any,
            hand_tight: Any,
        ) -> Any:
            def body(_: None, xs: Any) -> tuple[None, Any]:
                qt, qpt, fr, son, s4, cu, is_v = xs

                def do_v(_: None) -> tuple[Any, Any, Any, Any, Any]:
                    tfs, f_v, trk = eval_obj(qt, fr, False, hand_tight=hand_tight)
                    f_p, cm, csm = eval_collision(
                        tfs, None, None, qt, qpt, fr, son, s4, cu, terr, rho, False, allow_sub=True
                    )
                    return f_v, f_p, trk, cm, csm

                return None, jax.lax.cond(
                    is_v,
                    do_v,
                    lambda _: (
                        jnp.float64(0.0),
                        jnp.float64(0.0),
                        jnp.zeros(27),
                        jnp.float64(1.0),
                        jnp.float64(1.0),
                    ),
                    None,
                )

            return jax.lax.scan(body, None, (q, qp, frs, sub_on, sub4_on, cush, valid))[1]

        return _frames

    def _make_frames_lin(allow_sub: bool) -> Any:
        def _frames(
            q: Any,
            qp: Any,
            frs: Any,
            sub_on: Any,
            sub4_on: Any,
            cush: Any,
            valid: Any,
            terr: Any,
            rho: Any,
            hand_tight: Any,
        ) -> Any:
            if has_sub and allow_sub:

                def body(_: None, xs: Any) -> tuple[None, Any]:
                    qt, qpt, fr, son, s4, cu, is_v = xs

                    def do_v(_: None) -> tuple[Any, ...]:
                        tfs, jv, jw, f_v, h_o, g_o, trk, j_trk = eval_obj(qt, fr, True, hand_tight=hand_tight)
                        f_p, h_c, h_p, h_x, g_c, g_p, cm, csm = eval_collision(
                            tfs, jv, jw, qt, qpt, fr, son, s4, cu, terr, rho, True, allow_sub=True
                        )
                        return f_v, f_p, h_o + h_c, h_p, h_x, g_o + g_c, g_p, trk, j_trk, cm, csm

                    return None, jax.lax.cond(
                        is_v,
                        do_v,
                        lambda _: (
                            jnp.float64(0.0),
                            jnp.float64(0.0),
                            jnp.zeros((nv, nv), dtype=jnp.float64),
                            jnp.zeros((nv, nv), dtype=jnp.float64),
                            jnp.zeros((nv, nv), dtype=jnp.float64),
                            jnp.zeros(nv),
                            jnp.zeros(nv),
                            jnp.zeros(27),
                            jnp.zeros((27, nv)),
                            jnp.float64(1.0),
                            jnp.float64(1.0),
                        ),
                        None,
                    )

                return jax.lax.scan(body, None, (q, qp, frs, sub_on, sub4_on, cush, valid))[1]

            def body_ns(_: None, xs: Any) -> tuple[None, Any]:
                qt, qpt, fr, son, s4, cu, is_v = xs

                def do_v(_: None) -> tuple[Any, ...]:
                    tfs, jv, jw, f_v, h_o, g_o, trk, j_trk = eval_obj(qt, fr, True, hand_tight=hand_tight)
                    f_p, h_c, g_c, cm, csm = eval_collision(
                        tfs, jv, jw, qt, qpt, fr, son, s4, cu, terr, rho, True, allow_sub=False
                    )
                    return f_v, f_p, h_o + h_c, g_o + g_c, trk, j_trk, cm, csm

                return None, jax.lax.cond(
                    is_v,
                    do_v,
                    lambda _: (
                        jnp.float64(0.0),
                        jnp.float64(0.0),
                        jnp.zeros((nv, nv), dtype=jnp.float64),
                        jnp.zeros(nv),
                        jnp.zeros(27),
                        jnp.zeros((27, nv)),
                        jnp.float64(1.0),
                        jnp.float64(1.0),
                    ),
                    None,
                )

            return jax.lax.scan(body_ns, None, (q, qp, frs, sub_on, sub4_on, cush, valid))[1]

        return _frames

    # Fast quarter-substep (s = 0.25, 0.75) check on moving frames (for targeted polish!)
    def check_quarters(q: Any, qp: Any, frs: Any, valid: Any, terr: Any) -> Any:
        cush0 = jnp.float32(0.0)

        def body(_: None, xs: Any) -> tuple[None, Any]:
            qt, qpt, fr, is_v = xs
            fast = is_v & ((jnp.sum((qt[:3] - qpt[:3]) ** 2) > 0.025**2) | (jnp.max(jnp.abs(qt[7:] - qpt[7:])) > 0.10))

            def chk(_: None) -> Any:
                ep32 = fr["edge"][:EDGE_CAP].astype(jnp.float32)
                eok = fr["edge_valid"][:EDGE_CAP]
                _, c25, _, _, _ = eval_sub_at(qt, qpt, 0.25, ep32, eok, cush0, terr, jnp.float64(1.0), False)
                _, c75, _, _, _ = eval_sub_at(qt, qpt, 0.75, ep32, eok, cush0, terr, jnp.float64(1.0), False)
                return jnp.minimum(c25, c75)

            return None, jax.lax.cond(fast, chk, lambda _: jnp.float64(1.0), None)

        return jax.lax.scan(body, None, (q, qp, frs, valid))[1]

    return {
        "lin": jax.jit(_make_frames_lin(True)),
        "lin_nosub": jax.jit(_make_frames_lin(False)),
        "eval": jax.jit(_make_frames_eval()),
        "check_q": jax.jit(check_quarters),
    }


def make_window_kernels(c: KernelContext, tb: int) -> dict[str, Any]:
    """Jitted whole-window kernels for windows of ``tb`` frames (``tb`` a multiple of :data:`CHUNK`): ``glob_lin`` /
    ``glob_lin_nosub`` / ``glob_eval`` (the merit, and its banded Gauss-Newton system, from the chunk outputs of
    :func:`make_chunk_kernels`), ``step`` (the damped block-banded Cholesky step, its predicted reduction and the
    retracted trial), ``retract`` (a scaled step) and ``split`` (a trajectory into the chunks the per-frame kernels
    take: each chunk's frames and their previous frames)."""
    import jax
    import jax.numpy as jnp

    from emr.tasks.parkour.costs import ROOT_SCALE, so3_right_jac_inv

    if tb % CHUNK:
        raise ValueError(f"window length {tb} is not a multiple of {CHUNK}")
    n_chunks = tb // CHUNK
    nv, has_sub, sp = c.nv, c.has_sub, c.sp
    q_lo_j, q_hi_j, q_lo_alm, q_hi_alm = c.q_lo_j, c.q_hi_j, c.q_lo_alm, c.q_hi_alm
    v_lim, dof_scale, acc_cap, acc_w = c.v_lim, c.dof_scale, c.acc_cap, c.acc_w
    jerk_w, cap_w, lam_max, damping = c.jerk_w, c.cap_w, c.lam_max, c.damping
    hand_slip_w, eye_nv64, eye_nv32, diag_idx = c.hand_slip_w, c.eye_nv64, c.eye_nv32, c.diag_idx
    diag_sc, diag_sc2, a_idx, idx_nv = c.diag_sc, c.diag_sc2, c.a_idx, c.idx_nv
    use_jerk, bw = c.use_jerk, c.bw

    # Global temporal + slip + ALM assembly inside XLA (zero NumPy round-trips)
    def _global_terms(
        q: Any,
        trk: Any,
        j_trk: Any,
        wstat: Any,
        rho: Any,
        slip_scale: Any,
        lam: Any,
        linear: bool,
        hb0_init: Any = None,
        hb1_init: Any = None,
    ) -> Any:
        valid, free_mask, slip, nrm_all, step_ref, step_cap, v_ref, v_held = wstat
        v_ok = valid[1:] & valid[:-1]  # [tb-1]
        v = jnp.zeros((tb, nv), dtype=jnp.float64)
        v = v.at[1:, :3].set(jnp.where(v_ok[:, None], ROOT_SCALE * (q[1:, :3] - q[:-1, :3]), 0.0))
        v = v.at[1:, 3:6].set(jnp.where(v_ok[:, None], _quat_log_rel(q[:-1, 3:7], q[1:, 3:7]), 0.0))
        v = v.at[1:, 6:].set(jnp.where(v_ok[:, None], q[1:, 7:] - q[:-1, 7:], 0.0))

        if linear:
            a_rot = jnp.zeros((tb, 3, 3), dtype=jnp.float64)
            b_rot = jnp.zeros((tb, 3, 3), dtype=jnp.float64)
            a_rot = a_rot.at[1:].set(so3_right_jac_inv(v[1:, 3:6]))
            b_rot = b_rot.at[1:].set(-so3_right_jac_inv(-v[1:, 3:6]))
            hb0 = hb0_init if hb0_init is not None else jnp.zeros((tb, nv, nv), dtype=jnp.float64)
            hb1 = hb1_init if hb1_init is not None else jnp.zeros((tb, nv, nv), dtype=jnp.float64)
            hb2 = jnp.zeros((tb, nv, nv), dtype=jnp.float32)
            hb3 = jnp.zeros((tb, nv, nv), dtype=jnp.float32) if use_jerk else None
            g = jnp.zeros((tb, nv), dtype=jnp.float64)
        else:
            a_rot = b_rot = hb0 = hb1 = hb2 = hb3 = g = None

        # Acceleration + cap
        acc_mask = (valid[2:] & valid[1:-1] & valid[:-2]).astype(jnp.float64)  # [tb-2]
        acc = v[2:] - v[1:-1] - jnp.where((v_held[2:] & v_held[1:-1])[:, None], v_ref[2:] - v_ref[1:-1], 0.0)
        wk_a = (acc_w * dof_scale)[None, :] * acc_mask[:, None]
        excess = jnp.abs(acc) - acc_cap[None, :]
        on_cap = (excess > 0.0).astype(jnp.float64) * acc_mask[:, None]
        e_acc = 0.5 * jnp.sum(wk_a * acc * acc)
        e_cap = 0.5 * cap_w * jnp.sum((jnp.maximum(excess, 0.0) * acc_mask[:, None]) ** 2)
        if linear:
            w_tot = wk_a + cap_w * on_cap
            wr_tot = wk_a * acc + cap_w * on_cap * jnp.maximum(excess, 0.0) * jnp.sign(acc)
            wd = w_tot[:, diag_idx] * diag_sc2[None, :]
            wrd = wr_tot[:, diag_idx] * diag_sc[None, :]
            g = g.at[2:, diag_idx].add(wrd)
            g = g.at[1:-1, diag_idx].add(-2.0 * wrd)
            g = g.at[:-2, diag_idx].add(wrd)
            hb0 = hb0.at[2:, diag_idx, diag_idx].add(wd)
            hb0 = hb0.at[1:-1, diag_idx, diag_idx].add(4.0 * wd)
            hb0 = hb0.at[:-2, diag_idx, diag_idx].add(wd)
            hb1 = hb1.at[2:, diag_idx, diag_idx].add(-2.0 * wd)
            hb1 = hb1.at[1:-1, diag_idx, diag_idx].add(-2.0 * wd)
            hb2 = hb2.at[2:, diag_idx, diag_idx].add(wd.astype(jnp.float32))

            m2 = a_rot[2:]
            m1 = b_rot[2:] - a_rot[1:-1]
            m0 = -b_rot[1:-1]
            wr_r = wr_tot[:, 3:6]
            w_r = w_tot[:, 3:6]
            g = g.at[2:, 3:6].add(jnp.einsum("kai,ka->ki", m2, wr_r))
            g = g.at[1:-1, 3:6].add(jnp.einsum("kai,ka->ki", m1, wr_r))
            g = g.at[:-2, 3:6].add(jnp.einsum("kai,ka->ki", m0, wr_r))
            wm2, wm1, wm0 = w_r[:, :, None] * m2, w_r[:, :, None] * m1, w_r[:, :, None] * m0
            hb0 = hb0.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m2))
            hb0 = hb0.at[1:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m1))
            hb0 = hb0.at[:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm0, m0))
            hb1 = hb1.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m1))
            hb1 = hb1.at[1:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m0))
            hb2 = hb2.at[2:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m0).astype(jnp.float32))

        # Jerk
        e_jerk = jnp.float64(0.0)
        if use_jerk:
            jk_mask = (valid[3:] & valid[2:-1] & valid[1:-2] & valid[:-3]).astype(jnp.float64)
            j_ok = (v_held[3:] & v_held[2:-1] & v_held[1:-2])[:, None]
            jerk = v[3:] - 2.0 * v[2:-1] + v[1:-2] - jnp.where(j_ok, v_ref[3:] - 2.0 * v_ref[2:-1] + v_ref[1:-2], 0.0)
            wk_j = (jerk_w * dof_scale)[None, :] * jk_mask[:, None]
            e_jerk = 0.5 * jnp.sum(wk_j * jerk * jerk)
            if linear:
                wd = wk_j[:, diag_idx] * diag_sc2[None, :]
                wrd = jerk[:, diag_idx] * (wk_j[:, diag_idx] * diag_sc[None, :])
                g = g.at[3:, diag_idx].add(wrd)
                g = g.at[2:-1, diag_idx].add(-3.0 * wrd)
                g = g.at[1:-2, diag_idx].add(3.0 * wrd)
                g = g.at[:-3, diag_idx].add(-wrd)
                hb0 = hb0.at[3:, diag_idx, diag_idx].add(wd)
                hb0 = hb0.at[2:-1, diag_idx, diag_idx].add(9.0 * wd)
                hb0 = hb0.at[1:-2, diag_idx, diag_idx].add(9.0 * wd)
                hb0 = hb0.at[:-3, diag_idx, diag_idx].add(wd)
                hb1 = hb1.at[3:, diag_idx, diag_idx].add(-3.0 * wd)
                hb1 = hb1.at[2:-1, diag_idx, diag_idx].add(-9.0 * wd)
                hb1 = hb1.at[1:-2, diag_idx, diag_idx].add(-3.0 * wd)
                wd32 = wd.astype(jnp.float32)
                hb2 = hb2.at[3:, diag_idx, diag_idx].add(jnp.float32(3.0) * wd32)
                hb2 = hb2.at[2:-1, diag_idx, diag_idx].add(jnp.float32(3.0) * wd32)
                hb3 = hb3.at[3:, diag_idx, diag_idx].add(-wd32)

                m3 = a_rot[3:]
                m2 = b_rot[3:] - 2.0 * a_rot[2:-1]
                m1 = -2.0 * b_rot[2:-1] + a_rot[1:-2]
                m0 = b_rot[1:-2]
                w_r = wk_j[:, 3:6]
                wr_r = w_r * jerk[:, 3:6]
                g = g.at[3:, 3:6].add(jnp.einsum("kai,ka->ki", m3, wr_r))
                g = g.at[2:-1, 3:6].add(jnp.einsum("kai,ka->ki", m2, wr_r))
                g = g.at[1:-2, 3:6].add(jnp.einsum("kai,ka->ki", m1, wr_r))
                g = g.at[:-3, 3:6].add(jnp.einsum("kai,ka->ki", m0, wr_r))
                wm3, wm2, wm1, wm0 = (
                    w_r[:, :, None] * m3,
                    w_r[:, :, None] * m2,
                    w_r[:, :, None] * m1,
                    w_r[:, :, None] * m0,
                )
                hb0 = hb0.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m3))
                hb0 = hb0.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m2))
                hb0 = hb0.at[1:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m1))
                hb0 = hb0.at[:-3, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm0, m0))
                hb1 = hb1.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m2))
                hb1 = hb1.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m1))
                hb1 = hb1.at[1:-2, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm1, m0))
                hb2 = hb2.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m1).astype(jnp.float32))
                hb2 = hb2.at[2:-1, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm2, m0).astype(jnp.float32))
                hb3 = hb3.at[3:, 3:6, 3:6].add(jnp.einsum("kai,kaj->kij", wm3, m0).astype(jnp.float32))

        # Zero-slip stance constraints (ramped by slip_scale so effectors align to anchors before locking!)
        sl_w = slip * (v_ok[:, None] * slip_scale)  # [tb-1, 4]
        nrm = nrm_all[:-1]  # [tb-1, 4, 3]
        proj = jnp.eye(3, dtype=jnp.float64)[None, None] - nrm[..., :, None] * nrm[..., None, :]
        e_slip = jnp.float64(0.0)
        for s0_c, s1_c, w_s in ((0, 12, float(sp.slip_pos)), (12, 24, float(sp.slip_yaw))):
            x0 = trk[:-1, s0_c:s1_c].reshape(tb - 1, 4, 3)
            x1 = trk[1:, s0_c:s1_c].reshape(tb - 1, 4, 3)
            r = jnp.einsum("keab,keb->kea", proj, x1 - x0).reshape(tb - 1, 12)
            ww = jnp.repeat((w_s * hand_slip_w)[None, :] * sl_w, 3, axis=1)
            e_slip = e_slip + 0.5 * jnp.sum(ww * r * r)
            if linear:
                jx0 = j_trk[:-1, s0_c:s1_c].reshape(tb - 1, 4, 3, nv)
                jx1 = j_trk[1:, s0_c:s1_c].reshape(tb - 1, 4, 3, nv)
                j1 = jnp.einsum("keab,kebv->keav", proj, jx1).reshape(tb - 1, 12, nv)
                j0 = -jnp.einsum("keab,kebv->keav", proj, jx0).reshape(tb - 1, 12, nv)
                wr = ww * r
                g = g.at[1:].add(jnp.einsum("kai,ka->ki", j1, wr))
                g = g.at[:-1].add(jnp.einsum("kai,ka->ki", j0, wr))
                # Float32 sgemm accumulated into float64 hb0/hb1 (keeps nullspace stable under slip_pos=5e7)
                sw = jnp.sqrt(ww).astype(jnp.float32)[:, :, None]
                sj1 = sw * j1.astype(jnp.float32)
                sj0 = sw * j0.astype(jnp.float32)
                hb0 = hb0.at[1:].add(jnp.einsum("kai,kaj->kij", sj1, sj1).astype(jnp.float64))
                hb0 = hb0.at[:-1].add(jnp.einsum("kai,kaj->kij", sj0, sj0).astype(jnp.float64))
                hb1 = hb1.at[1:].add(jnp.einsum("kai,kaj->kij", sj1, sj0).astype(jnp.float64))

        # ALM rows: joint limits, joint velocity limits, root pace
        lam_lo, lam_hi, lam_vu, lam_vd, lam_pc = lam
        qa = q[:, 7:]
        val_f = valid[:, None].astype(jnp.float64)
        vok_f = v_ok[:, None].astype(jnp.float64)

        def _alm_1(lk: Any, c_arr: Any, sign: float) -> tuple[Any, Any, Any]:
            mu = jnp.maximum(lk - rho * c_arr, 0.0) * val_f
            en = jnp.sum(((mu * mu - lk * lk) / (2.0 * rho)) * val_f)
            ln = jnp.minimum(mu, lam_max)
            return en, ln, mu

        e_lo, n_lo, mu_lo = _alm_1(lam_lo, qa - q_lo_alm[None, :], 1.0)
        e_hi, n_hi, mu_hi = _alm_1(lam_hi, q_hi_alm[None, :] - qa, -1.0)

        dq = qa[1:] - qa[:-1]
        mu_vu = jnp.maximum(lam_vu - rho * (v_lim[None, :] - dq), 0.0) * vok_f
        e_vu = jnp.sum(((mu_vu * mu_vu - lam_vu * lam_vu) / (2.0 * rho)) * vok_f)
        n_vu = jnp.minimum(mu_vu, lam_max)

        mu_vd = jnp.maximum(lam_vd - rho * (v_lim[None, :] + dq), 0.0) * vok_f
        e_vd = jnp.sum(((mu_vd * mu_vd - lam_vd * lam_vd) / (2.0 * rho)) * vok_f)
        n_vd = jnp.minimum(mu_vd, lam_max)

        pel = trk[:, 24:27]
        d_p = pel[1:] - pel[:-1] - step_ref[1:]
        nd = jnp.sqrt(jnp.sum(d_p * d_p, axis=-1) + 1e-18)
        c_pace = step_cap[1:] - nd
        rho_pc = rho * 10.0
        mu_pc = jnp.maximum(lam_pc - rho_pc * (c_pace - 0.001), 0.0) * v_ok.astype(jnp.float64)
        e_pc = jnp.sum(((mu_pc * mu_pc - lam_pc * lam_pc) / (2.0 * rho_pc)) * v_ok.astype(jnp.float64))
        n_pc = jnp.minimum(mu_pc, lam_max * 10.0)

        e_alm = e_lo + e_hi + e_vu + e_vd + e_pc
        lam_next = (n_lo, n_hi, n_vu, n_vd, n_pc)

        if linear:
            g = g.at[:, a_idx].add(-mu_lo + mu_hi)
            hb0 = hb0.at[:, a_idx, a_idx].add(
                ((mu_lo > 0.0).astype(jnp.float64) + (mu_hi > 0.0).astype(jnp.float64)) * rho
            )
            g = g.at[1:, a_idx].add(mu_vu - mu_vd)
            g = g.at[:-1, a_idx].add(-mu_vu + mu_vd)
            act_v = ((mu_vu > 0.0).astype(jnp.float64) + (mu_vd > 0.0).astype(jnp.float64)) * rho
            hb0 = hb0.at[1:, a_idx, a_idx].add(act_v)
            hb0 = hb0.at[:-1, a_idx, a_idx].add(act_v)
            hb1 = hb1.at[1:, a_idx, a_idx].add(-act_v)

            act_p = (mu_pc > 0.0).astype(jnp.float64)
            u_p = d_p / jnp.maximum(nd, 1e-9)[:, None]
            jp = j_trk[:, 24:27]
            r1 = -jnp.einsum("ka,kav->kv", u_p, jp[1:]) * act_p[:, None]
            r0 = jnp.einsum("ka,kav->kv", u_p, jp[:-1]) * act_p[:, None]
            g = g.at[1:].add(-mu_pc[:, None] * r1)
            g = g.at[:-1].add(-mu_pc[:, None] * r0)
            hb0 = hb0.at[1:].add(rho_pc * jnp.einsum("ka,kb->kab", r1, r1))
            hb0 = hb0.at[:-1].add(rho_pc * jnp.einsum("ka,kb->kab", r0, r0))
            hb1 = hb1.at[1:].add(rho_pc * jnp.einsum("ka,kb->kab", r1, r0))

        return e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, (hb0, hb1, hb2, hb3), g

    def _cat(outs: Any, i: int) -> Any:
        return outs[0][i] if n_chunks == 1 else jnp.concatenate([o[i] for o in outs], axis=0)

    def glob_eval(q: Any, outs: Any, wstat: Any, rho: Any, slip_scale: Any, lam: Any) -> Any:
        fs, fps, trks, c_mins, c_sub_mins = (_cat(outs, i) for i in range(5))
        e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, _, _ = _global_terms(
            q, trks, None, wstat, rho, slip_scale, lam, False
        )
        e_fr = jnp.sum(fs)
        e_ter = jnp.sum(fps)
        parts = jnp.array([e_fr, e_ter, e_acc, e_cap, e_jerk, e_slip, e_alm])
        return jnp.sum(parts), parts, lam_next, c_mins, c_sub_mins

    def _make_glob_lin(allow_sub: bool) -> Any:
        def _lin(q: Any, outs: Any, wstat: Any, rho: Any, slip_scale: Any, lam: Any) -> Any:
            free_mask = wstat[1]
            if has_sub and allow_sub:
                fs, fps, h_cur, h_prev, h_cross, g_cur, g_prev, trks, j_trks, c_mins, c_sub_mins = (
                    _cat(outs, i) for i in range(11)
                )
                hb0_in = h_cur.at[:-1].add(h_prev[1:])
                hb1_in = jnp.zeros((tb, nv, nv), dtype=jnp.float64).at[1:].set(h_cross[1:])
                e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, hbs, g_glob = _global_terms(
                    q, trks, j_trks, wstat, rho, slip_scale, lam, True, hb0_init=hb0_in, hb1_init=hb1_in
                )
                hb0, hb1, hb2, hb3 = hbs
                g = g_glob + g_cur
                g = g.at[:-1].add(g_prev[1:])
            else:
                fs, fps, h_cur, g_cur, trks, j_trks, c_mins, c_sub_mins = (_cat(outs, i) for i in range(8))
                e_acc, e_cap, e_jerk, e_slip, e_alm, lam_next, hbs, g_glob = _global_terms(
                    q, trks, j_trks, wstat, rho, slip_scale, lam, True, hb0_init=h_cur
                )
                hb0, hb1, hb2, hb3 = hbs
                g = g_glob + g_cur

            # Zero fixed & padded rows/columns cleanly and put I on their diagonal
            fm = free_mask
            hb0 = jnp.where(fm[:, None, None], hb0, eye_nv64[None])
            g = jnp.where(fm[:, None], g, 0.0)
            m1 = fm[1:] & fm[:-1]
            hb1 = hb1.at[1:].set(jnp.where(m1[:, None, None], hb1[1:], 0.0))
            hb1 = hb1.at[0].set(0.0)
            m2 = fm[2:] & fm[:-2]
            hb2 = hb2.at[2:].set(jnp.where(m2[:, None, None], hb2[2:], jnp.float32(0.0)))
            hb2 = hb2.at[:2].set(jnp.float32(0.0))
            if use_jerk:
                m3 = fm[3:] & fm[:-3]
                hb3 = hb3.at[3:].set(jnp.where(m3[:, None, None], hb3[3:], jnp.float32(0.0)))
                hb3 = hb3.at[:3].set(jnp.float32(0.0))
                hb = (hb0, hb1, hb2, hb3)
            else:
                hb = (hb0, hb1, hb2)

            parts = jnp.array([jnp.sum(fs), jnp.sum(fps), e_acc, e_cap, e_jerk, e_slip, e_alm])
            return jnp.sum(parts), parts, hb, g, lam_next, c_mins, c_sub_mins

        return _lin

    # ---- Jacobi-preconditioned float32 block-banded Cholesky + step clamp + pred + retract (0.045 ms/f!)
    # The fixed and padded frames (``fm`` False) have identity blocks, no couplings and a zero gradient, so their
    # step is exactly zero and they add nothing to the factors of the free frames: the scans skip them.
    def win_step(hb: Any, g: Any, q: Any, lm: Any, s_max: Any, fm: Any) -> tuple[Any, Any, Any, Any]:
        orig_diag = hb[0][:, idx_nv, idx_nv]
        diag_damped = orig_diag + lm * jnp.maximum(orig_diag, 1e-6) + damping + 1e-9
        inv_s = jax.lax.rsqrt(jnp.maximum(diag_damped, 1e-12))  # [tb, nv] in float64!
        inv_s32 = inv_s.astype(jnp.float32)

        h0_d = hb[0].at[:, idx_nv, idx_nv].set(diag_damped)
        h0 = (h0_d * inv_s[:, :, None] * inv_s[:, None, :]).astype(jnp.float32)
        h1 = (hb[1].at[1:].multiply(inv_s[1:, :, None] * inv_s[:-1, None, :])).astype(jnp.float32)
        h2 = hb[2].at[2:].multiply(inv_s32[2:, :, None] * inv_s32[:-2, None, :])
        bt = (-g * inv_s).astype(jnp.float32)
        zero_blk = jnp.zeros((nv, nv), dtype=jnp.float32)
        zero_y = jnp.zeros(nv, dtype=jnp.float32)

        def skip_fac(n_blk: int) -> tuple[Any, ...]:
            return (*(zero_blk,) * (n_blk + 1), zero_y)

        if use_jerk:
            h3 = hb[3].at[3:].multiply(inv_s32[3:, :, None] * inv_s32[:-3, None, :])

            def fwd3(c: Any, x: Any) -> Any:
                l_prev, inv_prev, y_prev = c
                h0t, h1t, h2t, h3t, btt, free = x

                def factor(_: None) -> tuple[Any, ...]:
                    l3 = h3t @ inv_prev[2].T
                    l2 = (h2t - l3 @ l_prev[1, 1].T) @ inv_prev[1].T
                    l1 = (h1t - l2 @ l_prev[0, 1].T - l3 @ l_prev[0, 2].T) @ inv_prev[0].T
                    schur = h0t - l1 @ l1.T - l2 @ l2.T - l3 @ l3.T
                    r = btt - l1 @ y_prev[0] - l2 @ y_prev[1] - l3 @ y_prev[2]
                    l0 = jnp.linalg.cholesky(schur)
                    inv0 = jax.scipy.linalg.solve_triangular(l0, eye_nv32, lower=True)
                    return l0, l1, l2, l3, inv0, inv0 @ r

                l0, l1, l2, l3, inv0, yt = jax.lax.cond(free, factor, lambda _: skip_fac(4), None)
                l_blk = jnp.stack([l0, l1, l2, l3], axis=0)
                return (
                    jnp.concatenate([l_blk[None], l_prev[:2]], axis=0),
                    jnp.concatenate([inv0[None], inv_prev[:2]], axis=0),
                    jnp.concatenate([yt[None], y_prev[:2]], axis=0),
                ), (l1, l2, l3, inv0, yt)

            init3 = (
                jnp.zeros((3, 4, nv, nv), dtype=jnp.float32),
                jnp.zeros((3, nv, nv), dtype=jnp.float32),
                jnp.zeros((3, nv), dtype=jnp.float32),
            )
            _, (l1_sub, l2_sub, l3_sub, invs, ys) = jax.lax.scan(fwd3, init3, (h0, h1, h2, h3, bt, fm))
            z3 = jnp.zeros((3, nv, nv), dtype=jnp.float32)

            def bwd3(xn: Any, x: Any) -> Any:
                l1n, l2n, l3n, invt, yt, free = x
                xt = jax.lax.cond(
                    free,
                    lambda _: invt.T @ (yt - l1n.T @ xn[0] - l2n.T @ xn[1] - l3n.T @ xn[2]),
                    lambda _: zero_y,
                    None,
                )
                return jnp.concatenate([xt[None], xn[:2]], axis=0), xt

            y_sc = jax.lax.scan(
                bwd3,
                jnp.zeros((3, nv), dtype=jnp.float32),
                (
                    jnp.concatenate([l1_sub[1:], z3[:1]]),
                    jnp.concatenate([l2_sub[2:], z3[:2]]),
                    jnp.concatenate([l3_sub[3:], z3[:3]]),
                    invs,
                    ys,
                    fm,
                ),
                reverse=True,
            )[1]
        else:

            def fwd2(c: Any, x: Any) -> Any:
                l_prev, inv_prev, y_prev = c
                h0t, h1t, h2t, btt, free = x

                def factor(_: None) -> tuple[Any, ...]:
                    l2 = h2t @ inv_prev[1].T
                    l1 = (h1t - l2 @ l_prev[0, 1].T) @ inv_prev[0].T
                    schur = h0t - l1 @ l1.T - l2 @ l2.T
                    r = btt - l1 @ y_prev[0] - l2 @ y_prev[1]
                    l0 = jnp.linalg.cholesky(schur)
                    inv0 = jax.scipy.linalg.solve_triangular(l0, eye_nv32, lower=True)
                    return l0, l1, l2, inv0, inv0 @ r

                l0, l1, l2, inv0, yt = jax.lax.cond(free, factor, lambda _: skip_fac(3), None)
                l_blk = jnp.stack([l0, l1, l2], axis=0)
                return (
                    jnp.concatenate([l_blk[None], l_prev[:1]], axis=0),
                    jnp.concatenate([inv0[None], inv_prev[:1]], axis=0),
                    jnp.concatenate([yt[None], y_prev[:1]], axis=0),
                ), (l1, l2, inv0, yt)

            init2 = (
                jnp.zeros((2, 3, nv, nv), dtype=jnp.float32),
                jnp.zeros((2, nv, nv), dtype=jnp.float32),
                jnp.zeros((2, nv), dtype=jnp.float32),
            )
            _, (l1_sub, l2_sub, invs, ys) = jax.lax.scan(fwd2, init2, (h0, h1, h2, bt, fm))
            z2 = jnp.zeros((2, nv, nv), dtype=jnp.float32)

            def bwd2(xn: Any, x: Any) -> Any:
                l1n, l2n, invt, yt, free = x
                xt = jax.lax.cond(free, lambda _: invt.T @ (yt - l1n.T @ xn[0] - l2n.T @ xn[1]), lambda _: zero_y, None)
                return jnp.concatenate([xt[None], xn[:1]], axis=0), xt

            y_sc = jax.lax.scan(
                bwd2,
                jnp.zeros((2, nv), dtype=jnp.float32),
                (jnp.concatenate([l1_sub[1:], z2[:1]]), jnp.concatenate([l2_sub[2:], z2[:2]]), invs, ys, fm),
                reverse=True,
            )[1]

        step = y_sc.astype(jnp.float64) * inv_s
        ok_fin = jnp.all(jnp.isfinite(step))
        step = jnp.where(ok_fin, step, 0.0)
        big = jnp.max(jnp.abs(step), axis=1)
        step = step * jnp.minimum(1.0, s_max / jnp.maximum(big, 1e-12))[:, None]

        # Exact quadratic model reduction -(g . d + 0.5 d^T H d)
        hs = jnp.einsum("tij,tj->ti", hb[0], step)
        hs = hs.at[1:].add(jnp.einsum("tij,tj->ti", hb[1][1:], step[:-1]))
        hs = hs.at[:-1].add(jnp.einsum("tji,tj->ti", hb[1][1:], step[1:]))
        step32 = step.astype(jnp.float32)
        for d in range(2, bw):
            hs = hs.at[d:].add(jnp.einsum("tij,tj->ti", hb[d][d:], step32[:-d]).astype(jnp.float64))
            hs = hs.at[:-d].add(jnp.einsum("tji,tj->ti", hb[d][d:], step32[d:]).astype(jnp.float64))
        pred = -(jnp.sum(g * step) + 0.5 * jnp.sum(step * hs))
        q_try = _retract(q, step, q_lo_j, q_hi_j)
        return ok_fin, pred, step, q_try

    def split(q: Any) -> tuple[Any, Any]:
        qp = jnp.concatenate([q[:1], q[:-1]], axis=0)
        return (
            tuple(q[k * CHUNK : (k + 1) * CHUNK] for k in range(n_chunks)),
            tuple(qp[k * CHUNK : (k + 1) * CHUNK] for k in range(n_chunks)),
        )

    def win_step_split(hb: Any, g: Any, q: Any, lm: Any, s_max: Any, fm: Any) -> tuple[Any, Any, Any, Any, Any]:
        ok_fin, pred, step, q_try = win_step(hb, g, q, lm, s_max, fm)
        return ok_fin, pred, step, q_try, split(q_try)

    def win_retract_scaled(q: Any, step: Any, alpha: Any) -> tuple[Any, Any]:
        q_new = _retract(q, alpha * step, q_lo_j, q_hi_j)
        return q_new, split(q_new)

    return {
        "glob_lin": jax.jit(_make_glob_lin(True)),
        "glob_lin_nosub": jax.jit(_make_glob_lin(False)),
        "glob_eval": jax.jit(glob_eval),
        "step": jax.jit(win_step_split),
        "retract": jax.jit(win_retract_scaled),
        "split": jax.jit(split),
    }


__all__ = ["CHUNK", "make_chunk_kernels", "make_window_kernels"]
