"""The initialisation kernels of the single-stage direct parkour solver (:mod:`.fast_opt`).

Sequential warm-started collision-aware initialisation (~0.28 ms per frame): frames ``0..T-1`` are scanned carrying
the previous root position and joint posture, two Stage-2-aligned Gauss-Newton steps per frame (the first one without
the terrain, the second with it) with per-DOF velocity-limited steps keep every limb in one continuous IK branch (no
wrist / shoulder flips or straight-knee box traps). Both kernels take a chunk of :data:`~._direct_kernels.CHUNK`
frames and the carry of the chunk before, so one compiled program serves every clip length:

* :func:`make_init_kernels` ``init``: the fast pass every window starts from;
* ``make_rec_init``: the lazily compiled spike-repair pass: only when a clip still shows a local joint-acceleration
  spike after the solve, the frames around it are initialised again with a guarded monotone backtracking recovery
  (V6-style ``lag_release``) that takes over when the fast pass leaves a frame more than 10 mm inside the terrain.
"""

from __future__ import annotations

from typing import Any

from emr.tasks.parkour._direct_frame import FrameTerms, KernelContext


def make_init_kernels(c: KernelContext, ft: FrameTerms) -> tuple[Any, Any]:
    """``(init, make_rec_init)``: the jitted fast initialisation of a chunk and the factory of the jitted recovery
    pass (module docstring)."""
    import jax
    import jax.numpy as jnp

    robot, spec, nq_fb, idx_act = c.robot, c.spec, c.nq_fb, c.idx_act
    q_lo_j, q_hi_j, v_lim = c.q_lo_j, c.q_hi_j, c.v_lim
    eval_obj, eval_collision = ft.eval_obj, ft.eval_collision

    init_cush = jnp.float64(0.002)
    lag_rel = jnp.float64(max(float(spec.lag_release), 0.08))
    ls_alphas = jnp.array([1.0, 0.5, 0.2, 0.05], dtype=jnp.float64)
    rec_tbl = jnp.array(
        [
            [4.0e4, 2.0, 0.20, 2.0, 25.0, 0.04, 0.06, 0.30],
            [2.0e5, 1.5, 1.00, 1.2, 15.0, 0.04, 0.05, 0.25],
            [3.5e5, 1.5, 1.00, 1.2, 15.0, 0.05, 0.04, 0.20],
            [5.0e5, 1.5, 1.00, 1.2, 15.0, 0.06, 0.04, 0.20],
        ],
        dtype=jnp.float64,
    )
    rec_cm_thresh = jnp.array([-0.003, -0.003, -0.003, -0.005], dtype=jnp.float64)

    def _fast_init_step(
        q: Any,
        r_ref: Any,
        qa_prev: Any,
        fr: Any,
        terr: Any,
        use_col: bool,
        rho_i: float,
        r_boost: float,
        c_sc: float,
        w_vel_j: float,
        w_vel_r: float,
        lm_i: float,
        cap_rp: float,
        cap_jnt: Any,
    ) -> Any:
        tfs, jv, jw, _, hess, g, _, _ = eval_obj(q, fr, True, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True)
        if w_vel_j > 0.0:
            g = g.at[idx_act].add(w_vel_j * (q[nq_fb:] - qa_prev))
            hess = hess.at[idx_act, idx_act].add(w_vel_j)
        if w_vel_r > 0.0:
            g = g.at[:3].add(w_vel_r * (q[:3] - r_ref))
            hess = hess.at[jnp.arange(3), jnp.arange(3)].add(w_vel_r)
        if use_col:
            _, h_c, g_c, _, _ = eval_collision(
                tfs,
                jv,
                jw,
                q,
                q,
                fr,
                jnp.bool_(False),
                jnp.bool_(False),
                init_cush,
                terr,
                jnp.float64(rho_i),
                True,
                allow_sub=False,
            )
            hess = hess + h_c
            g = g + g_c
        diag = jnp.maximum(jnp.diag(hess), 1e-4)
        step = jnp.linalg.solve(hess + jnp.diag(lm_i * diag + 1e-3), -g)
        step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
        rp = step[:3]
        rp = rp * jnp.minimum(1.0, cap_rp / jnp.maximum(jnp.linalg.norm(rp), 1e-12))
        rr = step[3:6]
        rr = rr * jnp.minimum(1.0, 0.30 / jnp.maximum(jnp.linalg.norm(rr), 1e-12))
        rj = jnp.clip(step[6:], -cap_jnt, cap_jnt)
        q_next = robot.integrate(q, jnp.concatenate([rp, rr, rj]), 1.0)
        return q_next.at[nq_fb:].set(jnp.clip(q_next[nq_fb:], q_lo_j, q_hi_j))

    def init_chunk(
        init_carry: tuple[Any, Any], q0: Any, dp_plan: Any, frs: Any, first_mask: Any, valid: Any, terr: Any
    ) -> tuple[tuple[Any, Any], Any]:
        v_cap0 = jnp.minimum(v_lim, 0.35)
        v_cap1 = jnp.minimum(v_lim, 0.25)

        def body(carry: Any, xs: Any) -> tuple[Any, Any]:
            r_prev, qa_prev = carry
            q_plan, dp, fr, is_first, is_val = xs

            def solve_f(_: None) -> tuple[Any, Any]:
                r_pred = r_prev + dp
                off = r_pred - q_plan[:3]
                r_start = q_plan[:3] + off * jnp.minimum(1.0, 0.14 / jnp.maximum(jnp.linalg.norm(off), 1e-12))
                q_carry = q_plan.at[:3].set(r_start).at[nq_fb:].set(qa_prev)
                q_base = jnp.where(is_first, q_plan, q_carry)
                r_ref = jnp.where(is_first, q_plan[:3], r_start)

                def do_first(q_in: Any) -> Any:
                    q_in = _fast_init_step(
                        q_in, r_ref, qa_prev, fr, terr, False, 0.0, 15.0, 0.15, 0.5, 0.0, 0.02, 0.12, 0.45
                    )
                    q_in = _fast_init_step(
                        q_in, r_ref, qa_prev, fr, terr, False, 0.0, 2.0, 0.8, 0.5, 0.0, 0.015, 0.10, 0.35
                    )
                    q_in = _fast_init_step(
                        q_in, r_ref, qa_prev, fr, terr, True, 2.0e5, 1.0, 1.0, 0.5, 0.0, 0.02, 0.08, 0.30
                    )
                    return q_in

                q = jax.lax.cond(is_first, do_first, lambda x: x, q_base)
                q = _fast_init_step(q, r_ref, qa_prev, fr, terr, False, 0.0, 1.5, 0.15, 2.0, 25.0, 0.02, 0.08, v_cap0)
                q = _fast_init_step(q, r_ref, qa_prev, fr, terr, True, 3.0e5, 1.0, 1.0, 1.0, 15.0, 0.015, 0.07, v_cap1)
                return (q[:3], q[nq_fb:]), q

            return jax.lax.cond(is_val, solve_f, lambda _: (carry, q_plan), None)

        return jax.lax.scan(body, init_carry, (q0, dp_plan, frs, first_mask, valid))

    def _make_rec_init() -> Any:
        def _rec_merit(
            q: Any,
            r_ref: Any,
            qa_prev: Any,
            fr: Any,
            terr: Any,
            rho_i: Any,
            r_boost: Any,
            c_sc: Any,
            w_vel_j: Any,
            w_vel_r: Any,
        ) -> tuple[Any, Any]:
            tfs, f_val, _ = eval_obj(q, fr, False, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True)
            dq_p = q[nq_fb:] - qa_prev
            dr = q[:3] - r_ref
            f_val = f_val + 0.5 * w_vel_j * jnp.sum(dq_p * dq_p) + 0.5 * w_vel_r * jnp.sum(dr * dr)
            f_c, c_min, _ = eval_collision(
                tfs,
                None,
                None,
                q,
                q,
                fr,
                jnp.bool_(False),
                jnp.bool_(False),
                init_cush,
                terr,
                rho_i,
                False,
                allow_sub=False,
            )
            return f_val + f_c, c_min

        def win_init_rec(
            q0_c: Any,
            dp_c: Any,
            init_carry: tuple[Any, Any],
            frs_c: Any,
            terr: Any,
            valid_c: Any,
            first_c: Any,
        ) -> tuple[tuple[Any, Any], Any]:
            v_cap0 = jnp.minimum(v_lim, 0.35)
            v_cap1 = jnp.minimum(v_lim, 0.25)

            def body(carry: Any, xs: Any) -> tuple[Any, Any]:
                r_prev, qa_prev = carry
                q_plan, dp, fr, is_first, is_val = xs

                def solve_f(_: None) -> tuple[Any, Any]:
                    r_pred = r_prev + dp
                    off = r_pred - q_plan[:3]
                    r_start = q_plan[:3] + off * jnp.minimum(1.0, 0.14 / jnp.maximum(jnp.linalg.norm(off), 1e-12))
                    q_carry = q_plan.at[:3].set(r_start).at[nq_fb:].set(qa_prev)
                    q_base = jnp.where(is_first, q_plan, q_carry)
                    r_ref = jnp.where(is_first, q_plan[:3], r_start)

                    # Fast 2-step candidate once; fall back to lag_release monotone recovery if cm < -10 mm
                    q_f = _fast_init_step(
                        q_base, r_ref, qa_prev, fr, terr, False, 0.0, 1.5, 0.15, 2.0, 25.0, 0.02, 0.08, v_cap0
                    )
                    q_f = _fast_init_step(
                        q_f, r_ref, qa_prev, fr, terr, True, 3.0e5, 1.0, 1.0, 1.0, 15.0, 0.015, 0.07, v_cap1
                    )
                    tfs_c = robot.joint_to_world_transforms(q_f)
                    _, cm_f, _ = eval_collision(
                        tfs_c,
                        None,
                        None,
                        q_f,
                        q_f,
                        fr,
                        jnp.bool_(False),
                        jnp.bool_(False),
                        init_cush,
                        terr,
                        jnp.float64(1.0),
                        False,
                        allow_sub=False,
                    )

                    def _recover(_: None) -> Any:
                        lag = jnp.where(is_first, 0.0, jnp.linalg.norm(off))
                        ease = 1.0 / (1.0 + (lag / lag_rel) ** 2)
                        root_lag_boost = 1.0 + 1.5 * (lag / lag_rel) ** 2
                        off_d = 0.85 * off
                        r_start_r = q_plan[:3] + off_d * jnp.minimum(
                            1.0, 0.12 / jnp.maximum(jnp.linalg.norm(off_d), 1e-12)
                        )
                        r_ref_r = jnp.where(is_first, q_plan[:3], r_start_r)
                        q_base_r = jnp.where(is_first, q_base, q_base.at[:3].set(r_start_r))

                        def cond_fn(st_w: tuple[Any, Any, Any]) -> Any:
                            it, _, cm = st_w
                            return (it < 4) & ((it < 2) | (cm < rec_cm_thresh[jnp.minimum(it, 3)]))

                        def step_fn(st_w: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
                            it, q, _ = st_w
                            row = rec_tbl[it]
                            rho_i, r_boost, c_sc, w_vel_j, w_vel_r, lm_i, cap_rp, cap_j_max = (
                                row[0],
                                row[1] * root_lag_boost,
                                row[2] * ease,
                                row[3],
                                row[4],
                                row[5],
                                row[6],
                                row[7],
                            )
                            cap_jnt = jnp.minimum(v_lim, cap_j_max)
                            tfs, jv, jw, f_val, hess, g, _, _ = eval_obj(
                                q, fr, True, root_boost=r_boost, contact_scale=c_sc, s2_anchors=True
                            )
                            dq_p = q[nq_fb:] - qa_prev
                            dr = q[:3] - r_ref_r
                            f_val = f_val + 0.5 * w_vel_j * jnp.sum(dq_p * dq_p) + 0.5 * w_vel_r * jnp.sum(dr * dr)
                            g = g.at[idx_act].add(w_vel_j * dq_p).at[:3].add(w_vel_r * dr)
                            hess = hess.at[idx_act, idx_act].add(w_vel_j).at[jnp.arange(3), jnp.arange(3)].add(w_vel_r)
                            f_c, h_c, g_c, c_min0, _ = eval_collision(
                                tfs,
                                jv,
                                jw,
                                q,
                                q,
                                fr,
                                jnp.bool_(False),
                                jnp.bool_(False),
                                init_cush,
                                terr,
                                rho_i,
                                True,
                                allow_sub=False,
                            )
                            f_val = f_val + f_c
                            hess = hess + h_c
                            g = g + g_c
                            diag = jnp.maximum(jnp.diag(hess), 1e-4)
                            step = jnp.linalg.solve(hess + jnp.diag(lm_i * diag + 1e-3), -g)
                            step = jnp.where(jnp.all(jnp.isfinite(step)), step, 0.0)
                            sc_p = cap_rp / jnp.maximum(jnp.linalg.norm(step[:3]), 1e-12)
                            sc_r = 0.30 / jnp.maximum(jnp.linalg.norm(step[3:6]), 1e-12)
                            sc_j = jnp.min(cap_jnt / jnp.maximum(jnp.abs(step[6:]), 1e-12))
                            step_c = step * jnp.minimum(1.0, jnp.minimum(sc_p, jnp.minimum(sc_r, sc_j)))

                            def ls_cond(s: tuple[Any, Any, Any, Any]) -> Any:
                                k, done, _, _ = s
                                return (k < 4) & (~done)

                            def ls_body(s: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
                                k, _, q_best, cm_best = s
                                q_try = robot.integrate(q, ls_alphas[k] * step_c, 1.0)
                                q_try = q_try.at[nq_fb:].set(jnp.clip(q_try[nq_fb:], q_lo_j, q_hi_j))
                                m_try, cm_try = _rec_merit(
                                    q_try, r_ref_r, qa_prev, fr, terr, rho_i, r_boost, c_sc, w_vel_j, w_vel_r
                                )
                                ok = m_try <= f_val
                                return k + 1, ok, jnp.where(ok, q_try, q_best), jnp.where(ok, cm_try, cm_best)

                            _, _, q_next, cm_next = jax.lax.while_loop(
                                ls_cond, ls_body, (jnp.int32(0), jnp.bool_(False), q, c_min0)
                            )
                            return it + 1, q_next, cm_next

                        _, q_rec, _ = jax.lax.while_loop(cond_fn, step_fn, (jnp.int32(0), q_base_r, jnp.float64(1.0)))
                        return q_rec

                    q = jax.lax.cond(cm_f < -0.010, _recover, lambda _: q_f, None)
                    return (q[:3], q[nq_fb:]), q

                return jax.lax.cond(is_val, solve_f, lambda _: (carry, q_plan), None)

            return jax.lax.scan(body, init_carry, (q0_c, dp_c, frs_c, first_c, valid_c))

        return jax.jit(win_init_rec)

    return jax.jit(init_chunk), _make_rec_init


__all__ = ["make_init_kernels"]
