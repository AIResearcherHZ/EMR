"""Fused single-frame JAX/XLA kernel stages for :mod:`emr.tasks.teleop.locomotion`.

Separated from :class:`~emr.tasks.teleop.locomotion.LocomotionTeleopRetargeter` so each stage
(QP substep, position gate, input filtering + arm frames + contact EMA, leg/upper target mapping,
and adaptive substep loop + output packing) is small and independently readable while compiling
into one fused ``jax.jit(step_body)`` XLA kernel.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from emr.solvers.jax_setup import configure_jax_env

configure_jax_env()

import elastiqp.jax as eqp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from frax.ik.tasks import offset_transforms_and_jacobians  # noqa: E402
from frax.utils.rotation_utils import orientation_error_quat, quat_wxyz_to_rmat, rmat_to_quat_wxyz  # noqa: E402

from emr.tasks.locomotion.arms import bone_arm_rotations  # noqa: E402
from emr.tasks.locomotion.constraints import sole_floor_rows  # noqa: E402
from emr.tasks.teleop.filters import (  # noqa: E402
    flat_euro_step_xp,
    flat_se3_kf_step_xp,
    flat_so3_euro_step_xp,
    pos_gate_step_xp,
    quat_norm_xp,
    quat_slerp_xp,
    rot_gate_step_xp,
)


def _ss01(u: Any, xp: Any) -> Any:
    uc = xp.clip(u, 0.0, 1.0)
    return uc * uc * (3.0 - 2.0 * uc)


def _infer_four_point_fwd_xp(
    lh_p: Any, rh_p: Any, lf_p: Any, rf_p: Any, r_lfw: Any, r_rfw: Any, fwd_z3: Any, fallback_fwd: Any, xp: Any
) -> Any:
    flf = (r_lfw @ fwd_z3)[:2]
    frf = (r_rfw @ fwd_z3)[:2]
    mfz = xp.minimum(lf_p[2], rf_p[2])
    nlf = xp.linalg.norm(flf)
    nrf = xp.linalg.norm(frf)
    ffwd = xp.where(
        nlf > 1e-4, (1.0 - 0.65 * _ss01((lf_p[2] - mfz - 0.04) / 0.16, xp)) * flf / xp.maximum(nlf, 1e-12), 0.0
    ) + xp.where(
        nrf > 1e-4, (1.0 - 0.65 * _ss01((rf_p[2] - mfz - 0.04) / 0.16, xp)) * frf / xp.maximum(nrf, 1e-12), 0.0
    )
    nfoot = xp.linalg.norm(ffwd)
    fdir = xp.where(nfoot > 1e-4, ffwd / xp.maximum(nfoot, 1e-12), fallback_fwd)
    lr_v = lh_p - rh_p
    hfwd = xp.stack([lr_v[1], -lr_v[0]])
    nhand = xp.linalg.norm(hfwd)
    hdir = hfwd / xp.maximum(nhand, 1e-12)
    wh = 0.25 * _ss01((nhand - 0.22) / 0.15, xp) * _ss01((xp.sum(hdir * fdir) - 0.15) / 0.35, xp)
    cand = (1.0 - wh) * fdir + wh * hdir
    ncand = xp.linalg.norm(cand)
    return xp.where((nhand > 1e-4) & (ncand > 1e-4), cand / xp.maximum(ncand, 1e-12), fdir)


def _jax_spine_arc(r_rw: jax.Array, r_cw: jax.Array, r_rz: jax.Array, r_cz: jax.Array, d_sp: jax.Array) -> jax.Array:
    dr_r = r_rw @ r_rz.T
    qr = rmat_to_quat_wxyz((r_rw @ r_rz.T).T @ (r_cw @ r_cz.T))
    qp = qr * jnp.where(qr[0] < 0.0, -1.0, 1.0)
    ha = jnp.arctan2(jnp.linalg.norm(qp[1:]), jnp.clip(qp[0], 0.0, 1.0))
    qq = jnp.concatenate([jnp.array([1.0 + jnp.clip(qp[0], 0.0, 1.0)], dtype=qp.dtype), qp[1:]])
    return jnp.where(ha < 1e-4, 1.0 - ha * ha / 6.0, jnp.sin(ha) / ha) * (
        (dr_r @ quat_wxyz_to_rmat(qq / jnp.maximum(jnp.linalg.norm(qq), 1e-12))) @ d_sp
    )


def _jax_proj_ball(pt: jax.Array, ctr: jax.Array, rad: jax.Array | float) -> jax.Array:
    d = pt - ctr
    return ctr + jnp.minimum(1.0, rad / jnp.maximum(jnp.linalg.norm(d), 1e-12)) * d


def _make_loco_substep(s: SimpleNamespace) -> Any:
    """Build the per-substep differential-IK QP solver ``lean_substep``."""
    robot = s.robot
    m_tr, nv = s.m_tr, s.nv
    substeps_cfg = s.substeps_cfg

    def lean_substep(
        q_cur: jax.Array,
        ws_x: jax.Array,
        ws_z: jax.Array,
        f_pos: jax.Array,
        f_rmat: jax.Array,
        w_pos: jax.Array,
        gain_s: Any,
        acc_sc: jax.Array,
        v_ref_loc: jax.Array,
        v_lo_act: jax.Array,
        v_hi_act: jax.Array,
        dt_s: Any,
        vd_act: jax.Array,
        idx_sub: jax.Array,
        n_tot: jax.Array,
        contact_w: jax.Array,
        use_acc_band: bool,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        tfs = robot.joint_to_world_transforms(q_cur)
        jv, jw = robot._joint_jacobians(tfs)
        tfs_f, jv_f, jw_f = offset_transforms_and_jacobians(
            tfs[s.frame_joints_j], jv[s.frame_joints_j], jw[s.frame_joints_j], s.frame_offsets_j
        )
        v_des_f = jnp.concatenate(
            [
                -gain_s * (tfs_f[:, :3, 3] - f_pos),
                -gain_s * jax.vmap(orientation_error_quat)(tfs_f[:, :3, :3], f_rmat),
            ],
            axis=1,
        ).reshape(-1)
        w_pos3 = w_pos if w_pos.ndim == 2 else jnp.repeat(w_pos[:, None], 3, 1)
        wf = jnp.concatenate([w_pos3, jnp.repeat(s.base_rot_w_j[:, None], 3, 1)], 1).reshape(-1)
        wj_f = wf[:, None] * jnp.concatenate([jv_f, jw_f], axis=1).reshape(6 * m_tr, nv)
        P = (wj_f.T @ wj_f).at[s.diag_idx, s.diag_idx].add(jnp.asarray(s.reg_diag) + acc_sc)
        c = -(wj_f.T @ (wf * v_des_f)) - acc_sc * v_ref_loc

        vm_j = jnp.asarray(s.v_max)
        rem_n = jnp.maximum(n_tot - idx_sub, 1).astype(jnp.float64) if (use_acc_band and substeps_cfg > 1) else 1.0
        v_cap_lo, v_cap_hi = (
            (jnp.minimum(-vm_j - vd_act, 0.0) / rem_n, jnp.maximum(vm_j - vd_act, 0.0) / rem_n)
            if (use_acc_band and substeps_cfg > 1)
            else (-vm_j, vm_j)
        )
        if s.ns_task is not None:
            P, c = s.ns_task.add_to_qp(
                P,
                c,
                q_cur,
                tfs,
                jv,
                jw,
                gain_scale=jnp.minimum(
                    float(substeps_cfg) / jnp.maximum(n_tot.astype(jnp.float64), 1.0), 0.95 / (s.ns_task.gain * dt_s)
                )
                if (use_acc_band and substeps_cfg > 1 and s.ns_task.gain > 0.0)
                else 1.0,
            )
        if s.noslip_task is not None:
            P, c = s.noslip_task.add_to_qp(P, c, contact_w, tfs, jv, jw)

        jl_g = jnp.minimum(s.jl_gain, 1.0 / dt_s)
        q_act = q_cur[robot.nq_floating :]
        lb_jl = jnp.maximum(v_cap_lo, jl_g * (jnp.asarray(s.q_min) - q_act))
        ub_jl = jnp.maximum(jnp.minimum(v_cap_hi, jl_g * (jnp.asarray(s.q_max) - q_act)), lb_jl)
        lb_eff = jnp.clip(jnp.maximum(lb_jl, v_lo_act), lb_jl, ub_jl) if (s.has_acc_lim and use_acc_band) else lb_jl
        ub_eff = jnp.clip(jnp.minimum(ub_jl, v_hi_act), lb_eff, ub_jl) if (s.has_acc_lim and use_acc_band) else ub_jl
        G_list = [jnp.asarray(s.G_box)]
        h_list = [jnp.concatenate([ub_eff, -lb_eff])]

        if s.floor_sph_con is not None:
            g_sp, h_sp = s.floor_sph_con.rows(q_cur, None)
            G_list.append(g_sp)
            h_list.append(h_sp * jnp.minimum(1.0, 1.0 / (float(s.floor_sph_con.gain) * dt_s)))

        fl_cap = jnp.minimum(s.fl_gain, 1.0 / dt_s)
        fl_g_parts: list[jax.Array] = []
        fl_d_parts: list[jax.Array] = []
        if s.foot_specs:
            fl_g_parts, hf, fl_d_parts = sole_floor_rows(tfs, jv, jw, s.foot_specs, fl_cap, s.fl_margin)
            G_list.extend(fl_g_parts)
            h_list.extend(hf)
        if s.k_body > 0:
            bp_j, bp_p = jnp.asarray(s.bp_joints), jnp.asarray(s.bp_pts)
            tfs_b = tfs[bp_j]
            zb = tfs_b[:, 2, 3] + jnp.einsum("kb,kb->k", tfs_b[:, 2, :3], bp_p)
            rb = jnp.einsum("kab,kb->ka", tfs_b[:, :2, :3], bp_p)
            g_b = -(jv[bp_j, 2] + rb[:, 1:2] * jw[bp_j, 0] - rb[:, 0:1] * jw[bp_j, 1])
            G_list.append(g_b)
            h_list.append(fl_cap * (zb - s.fl_margin))
            fl_g_parts.append(g_b)
            fl_d_parts.append(zb - s.fl_margin)

        g_sc_row = d_sc_row = None
        if s.k_sc > 0 and s.sc_caps is not None:
            sc_cap = jnp.minimum(float(s.sc_caps.gain), 1.0 / dt_s)
            g_sc_row, h_sc, _ = s.sc_caps.active_rows(tfs, jv, jw, k_rows=s.k_sc, eff_gain=sc_cap)
            G_list.append(g_sc_row)
            h_list.append(h_sc)
            d_sc_row = h_sc / jnp.maximum(sc_cap, 1e-12)
        if s.sc_other is not None:
            g_so, h_so = s.sc_other.rows(q_cur, None)
            G_list.append(g_so)
            h_list.append(h_so * jnp.minimum(1.0, 1.0 / (float(s.sc_other.gain) * dt_s)))

        res = eqp.solve(
            P,
            c,
            jnp.concatenate(G_list, axis=0),
            jnp.concatenate(h_list, axis=0),
            penalty=jnp.asarray(s.pen_arr),
            eps_abs=s.solver_tol,
            warm_start=(ws_x, jnp.zeros(0, dtype=q_cur.dtype), ws_z),
            target_kappa=0.0,
            ruiz=False,
        )
        min_fz = (
            jnp.min(jnp.concatenate(fl_d_parts) - (jnp.concatenate(fl_g_parts, axis=0) @ res.x) * dt_s)
            if fl_g_parts
            else jnp.float64(1.0)
        )
        min_sc = (
            jnp.min(d_sc_row - (g_sc_row @ res.x) * dt_s)
            if (g_sc_row is not None and d_sc_row is not None)
            else jnp.float64(1.0)
        )
        return (
            robot.integrate(q_cur, res.x, dt_s),
            res.x,
            res.z,
            res.converged,
            jnp.where(use_acc_band & ((min_fz < -0.0001) | (min_sc < -0.0002)), jnp.int32(substeps_cfg), n_tot),
        )

    return lean_substep


def _apply_loco_pos_gate(
    sv: jax.Array,
    p_main: jax.Array,
    p_opt: jax.Array | None,
    dt_in: jax.Array,
    has_opt: jax.Array,
    s: SimpleNamespace,
) -> tuple[jax.Array, jax.Array]:
    sl, put, cfg, n_pg = s.sl, s.put, s.cfg, s.n_pg
    pg_i = sl(sv, "pg_init")
    gx = sl(sv, "pg_x", (n_pg + 1, 3))
    gxr = sl(sv, "pg_raw", (n_pg + 1, 3))
    gv = sl(sv, "pg_v", (n_pg + 1, 3))
    gh = sl(sv, "pg_h")
    gm, gh_s, gs = float(cfg.input_pos_gate_m), cfg.input_pos_gate_hold_s, cfg.input_pos_gate_speed_gain
    nm = p_main.shape[0]
    u0 = pg_i[0] > 0.5
    po_m, rx_m, vn_m, hn_m, _ = pos_gate_step_xp(
        p_main, gx[:nm], gxr[:nm], gv[:nm], gh[:nm], dt_in, gm, gh_s, gs, xp=jnp
    )
    pm = jnp.where(u0, po_m, p_main)
    gx_n = gx.at[:nm].set(pm)
    gxr_n = gxr.at[:nm].set(jnp.where(u0, rx_m, p_main))
    gv_n = gv.at[:nm].set(jnp.where(u0, vn_m, 0.0))
    gh_n = gh.at[:nm].set(jnp.where(u0, hn_m, 0.0))
    if p_opt is not None:
        po_r, rx_r, vn_r, hn_r, _ = pos_gate_step_xp(
            p_opt, gx[nm : nm + 1], gxr[nm : nm + 1], gv[nm : nm + 1], gh[nm : nm + 1], dt_in, gm, gh_s, gs, xp=jnp
        )
        ur = (pg_i[1] > 0.5) & has_opt
        pr = jnp.where(ur, po_r, p_opt)
        gx_n, gxr_n, gv_n, gh_n = (
            gx_n.at[nm : nm + 1].set(pr),
            gxr_n.at[nm : nm + 1].set(jnp.where(ur, rx_r, p_opt)),
            gv_n.at[nm : nm + 1].set(jnp.where(ur, vn_r, 0.0)),
            gh_n.at[nm : nm + 1].set(jnp.where(ur, hn_r, 0.0)),
        )
        p_ret = jnp.concatenate([pm, pr], axis=0)
        pg_in = jnp.array([1.0, jnp.where(has_opt, 1.0, 0.0)])
    else:
        p_ret = pm
        pg_in = pg_i.at[0].set(1.0)
    return put(sv, pg_x=gx_n, pg_raw=gxr_n, pg_v=gv_n, pg_h=gh_n, pg_init=pg_in), p_ret


def _filter_loco_inputs(sv: jax.Array, raw_in: jax.Array, s: SimpleNamespace) -> tuple[jax.Array, SimpleNamespace]:
    """Unpack ``raw_in``, run pos/rot gates, arm-frame bone rotations, causal filters, and contact EMA."""
    sl, put, lay, cfg, base, mode = s.sl, s.put, s.lay, s.cfg, s.base, s.mode
    pose_end = 7 * s.n_raw_poses
    raw_poses = raw_in[:pose_end].reshape(s.n_raw_poses, 7)
    meta = raw_in[pose_end : pose_end + 15]
    arm_meta = raw_in[pose_end + 15 :]
    dt_in = meta[0]
    has_rp_in, has_rr_in, has_hips_in = meta[1] > 0.5, meta[2] > 0.5, meta[3] > 0.5
    cal_vec, ankle_h_cal, delta_spine, r2hc = meta[4:8], meta[8], meta[9:12], meta[12:15]
    f_init = sl(sv, "filt_init")[0] > 0.5
    rp_init = sl(sv, "rp_init")[0] > 0.5
    rr_init = sl(sv, "rr_init")[0] > 0.5

    if mode == "full":
        sv, p_gated = (
            _apply_loco_pos_gate(sv, raw_poses[s.pg_idx_in_full, :3], None, dt_in, jnp.bool_(False), s)
            if s.has_pos_gate
            else (sv, raw_poses[s.pg_idx_in_full, :3])
        )
        p_tr = p_gated[s.spec_p_in_pg]
        q_full_n = quat_norm_xp(raw_poses[:, 3:7], jnp)
        p_chan = jnp.concatenate(
            [p_tr, jnp.where(has_hips_in, jnp.mean(p_gated[s.hip_in_pg], axis=0), p_tr[s.root_idx])[None, :]],
            axis=0,
        )
        q_tr = q_full_n[s.spec_r_in_full]
        for ci, (s_pg, e_pg, w_pg, s_fl, e_fl, up_sl, fo_sl, ref_dir) in enumerate(s.chain_specs):
            cm = arm_meta[8 * ci : 8 * (ci + 1)]
            rs_m = quat_wxyz_to_rmat(q_full_n[s_fl])
            re_m = quat_wxyz_to_rmat(q_full_n[e_fl])
            ps_v, pe_v, pw_v = p_gated[s_pg], p_gated[e_pg], p_gated[w_pg]
            r_up, r_fo = bone_arm_rotations(
                jnp.stack([rs_m, re_m, re_m]),
                jnp.stack([ps_v, pe_v, pw_v]),
                (0, 1, 2),
                base.arm_frames.forward,
                base.arm_frames.blend_deg,
                reference=ref_dir,
                rest_d0=jnp.where(cm[1] > 0.5, cm[2:5], rs_m.T @ (pe_v - ps_v)),
                rest_d0f=jnp.where(cm[1] > 0.5, cm[5:8], re_m.T @ (pw_v - pe_v)),
                xp=jnp,
            )
            if len(up_sl):
                q_tr = q_tr.at[up_sl].set(jnp.where(cm[0] > 0.5, rmat_to_quat_wxyz(r_up)[None, :], q_tr[up_sl]))
            if len(fo_sl):
                q_tr = q_tr.at[fo_sl].set(jnp.where(cm[0] > 0.5, rmat_to_quat_wxyz(r_fo)[None, :], q_tr[fo_sl]))
        q_chan = jnp.concatenate([q_tr, q_tr[s.root_idx : s.root_idx + 1]], axis=0)
        imask = jnp.full((s.n_pose, 2), f_init)
    else:
        p_chan = raw_poses[:, :3]
        q_chan = quat_norm_xp(raw_poses[:, 3:7], jnp)
        if s.has_pos_gate:
            sv, p_chan = _apply_loco_pos_gate(sv, p_chan[: s.n_pg], p_chan[s.n_pg : s.n_pg + 1], dt_in, has_rp_in, s)
        imask = jnp.full((s.n_pose, 2), f_init).at[s.n_pg, 0].set(rp_init & has_rp_in)
        if mode in ("four_point", "anchor5"):
            imask = imask.at[4, 1].set(rr_init & has_rr_in)

    if s.has_rot_gate:
        qg_n, rh_n = rot_gate_step_xp(
            q_chan,
            sl(sv, "rg_q", (s.n_pose, 4)),
            sl(sv, "rg_h"),
            dt_in,
            float(cfg.input_rot_gate_rad),
            cfg.input_gate_hold_s,
            xp=jnp,
        )
        q_chan = jnp.where(imask[:, 1:2], qg_n, q_chan)
        sv = put(sv, rg_q=q_chan, rg_h=jnp.where(imask[:, 1], rh_n, 0.0))

    if s.kf is not None:
        sv, pf, qf = flat_se3_kf_step_xp(
            sv, lay, "kp", "kq", s.n_pose, p_chan, q_chan, dt_in, s.kf,
            cfg.input_pos_deadzone_m, cfg.input_rot_deadzone_rad, imask[:, 0], imask[:, 1], jnp,
        )
    else:
        sv, pf = flat_euro_step_xp(
            sv, lay, "oe", s.n_pose, p_chan, dt_in,
            cfg.input_pos_min_cutoff_hz, cfg.input_pos_beta, cfg.input_d_cutoff_hz,
            cfg.input_pos_isotropic, cfg.input_pos_deadzone_m, imask[:, 0], jnp,
        )
        sv, qf = flat_so3_euro_step_xp(
            sv, lay, "so", s.n_pose, q_chan, dt_in,
            cfg.input_rot_min_cutoff_hz, cfg.input_rot_beta, cfg.input_d_cutoff_hz,
            cfg.input_rot_deadzone_rad, imask[:, 1], jnp,
        )
    if s.foot_fc is not None:
        sv, qf_feet = flat_so3_euro_step_xp(
            sv, lay, "fr", 2, q_chan[s.foot_rows], dt_in,
            float(s.foot_fc), float(cfg.input_foot_rot_beta), cfg.input_d_cutoff_hz,
            None, imask[s.foot_rows, 1], jnp,
        )
        qf = qf.at[s.foot_rows].set(qf_feet)
    sv = put(
        sv,
        filt_init=jnp.array([1.0]),
        rp_init=jnp.array([jnp.where(has_rp_in, 1.0, 0.0)]),
        rr_init=jnp.array([jnp.where(has_rr_in, 1.0, 0.0)]),
    )

    cp_h = cq_h = None
    if mode == "full":
        pos_h, quat_h = pf[: s.m_tr], qf[: s.m_tr]
        anchor_h, raw_root_q = pf[s.m_tr], qf[s.root_idx]
        foot_pos_h = jnp.stack([pf[s.lf_idx], pf[s.rf_idx]], axis=0)
    elif mode == "five_point":
        rp_filt = jnp.where(has_rp_in, pf[5], pf[4])
        pos_h, quat_h = pf.at[5].set(rp_filt)[s.role_map], qf[s.role_map]
        if np.any(s.slerp_root_mask):
            quat_h = jnp.where(
                jnp.asarray(s.slerp_root_mask)[:, None], quat_slerp_xp(qf[5], qf[4], 0.5, jnp)[None, :], quat_h
            )
        anchor_h, cp_h, cq_h, raw_root_q = rp_filt, pf[4], qf[4], qf[5]
        foot_pos_h = jnp.stack([pf[2], pf[3]], axis=0)
    else:
        prev_fwd4 = sl(sv, "fwd4")
        fwd_inf = _infer_four_point_fwd_xp(
            pf[0], pf[1], pf[2], pf[3],
            quat_wxyz_to_rmat(qf[2]) @ s.rot_offsets_j[s.lf_rot_idx],
            quat_wxyz_to_rmat(qf[3]) @ s.rot_offsets_j[s.rf_rot_idx],
            s.fwd_z3_j, prev_fwd4, jnp,
        )
        sv = put(sv, fwd4=jnp.where(has_rr_in, prev_fwd4, fwd_inf))
        dyaw = jnp.arctan2(fwd_inf[1], fwd_inf[0]) - s.yaw_zero
        cy, sy = jnp.cos(dyaw), jnp.sin(dyaw)
        q_inf = rmat_to_quat_wxyz(jnp.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]]) @ s.r0_hbase_j)
        rr_filt = jnp.where(has_rr_in, qf[4], q_inf * jnp.where(q_inf[0] < 0.0, -1.0, 1.0))
        rp_filt = jnp.where(has_rp_in, pf[4], 0.5 * (pf[2] + pf[3]))
        pos_h, quat_h = pf.at[4].set(rp_filt)[s.role_map], qf.at[4].set(rr_filt)[s.role_map]
        anchor_h, raw_root_q = rp_filt, rr_filt
        foot_pos_h = jnp.stack([pf[2], pf[3]], axis=0)

    if s.noslip_task is not None:
        cl = base.contact_lock
        spd = jnp.where(
            sl(sv, "foot_init")[0] > 0.5,
            jnp.linalg.norm(foot_pos_h - sl(sv, "prev_foot", (2, 3)), axis=-1) / dt_in,
            0.0,
        )
        alp = jnp.minimum(1.0, dt_in * 15.0)
        contact_w = (1.0 - alp) * sl(sv, "contact_ema") + alp * (
            (foot_pos_h[:, 2] <= cal_vec[3] + ankle_h_cal + cl.height_margin) & (spd <= cl.speed_thresh)
        ).astype(jnp.float64)
        sv = put(sv, contact_ema=contact_w, prev_foot=foot_pos_h, foot_init=jnp.array([1.0]))
    else:
        contact_w = jnp.zeros(2)

    return sv, SimpleNamespace(
        dt_in=dt_in,
        has_rp_in=has_rp_in,
        cal_vec=cal_vec,
        delta_spine=delta_spine,
        r2hc=r2hc,
        pos_h=pos_h,
        quat_h=quat_h,
        anchor_h=anchor_h,
        cp_h=cp_h,
        cq_h=cq_h,
        raw_root_q=raw_root_q,
        contact_w=contact_w,
    )


def _build_loco_targets(filt: SimpleNamespace, s: SimpleNamespace) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Map filtered human poses into robot-space frame targets, rotation matrices, and position weights."""
    s_leg, s_up, dz, z_floor = filt.cal_vec[0], filt.cal_vec[1], filt.cal_vec[2], filt.cal_vec[3]
    rmats = jax.vmap(quat_wxyz_to_rmat)(filt.quat_h) @ s.rot_offsets_j
    leg_targets = jnp.stack(
        [s_leg * filt.pos_h[:, 0], s_leg * filt.pos_h[:, 1], s_leg * (filt.pos_h[:, 2] - z_floor) + dz], axis=-1
    )
    lf_tgt, rf_tgt = leg_targets[s.lf_idx], leg_targets[s.rf_idx]
    z_min = jnp.minimum(lf_tgt[2], rf_tgt[2]) + 0.25 * s.r_leg_len
    eta_leg = 0.995 * s.r_leg_reach
    hip_l_off = rmats[s.root_idx] @ s.hip_l_hc_j
    hip_r_off = rmats[s.root_idx] @ s.hip_r_hc_j
    lf_gr = lf_tgt[2] <= (s.r_ankle_z + 0.06)
    rf_gr = rf_tgt[2] <= (s.r_ankle_z + 0.06)

    def clamp_hips(hc: jax.Array) -> jax.Array:
        h0 = hc.at[2].set(jnp.maximum(hc[2], z_min))
        h = jnp.where(lf_gr, _jax_proj_ball(h0 + hip_l_off, lf_tgt, eta_leg) - hip_l_off, h0)
        h = jnp.where(rf_gr, _jax_proj_ball(h + hip_r_off, rf_tgt, eta_leg) - hip_r_off, h)
        return h.at[2].set(jnp.maximum(h[2], z_min))

    r_root_raw = quat_wxyz_to_rmat(filt.raw_root_q)
    root_ro = rmats[s.root_idx] @ s.root_off_j
    hc_k = filt.anchor_h + (0.0 if s.mode == "full" else r_root_raw @ filt.r2hc)
    hips_k = jnp.array([s_leg * hc_k[0], s_leg * hc_k[1], s_leg * (hc_k[2] - z_floor) + dz])
    t_known = (hips_k[None, :] + s_up * (filt.pos_h - hc_k[None, :])).at[s.root_idx].set(clamp_hips(hips_k) + root_ro)

    if s.mode == "full":
        upper_tgt, root_w_mul = t_known, 1.0
    elif s.mode == "five_point":
        chest_r = jnp.array(
            [
                s_leg * filt.cp_h[0],
                s_leg * filt.cp_h[1],
                s_leg * (filt.cp_h[2] - z_floor) + dz + (s_up - s_leg) * jnp.linalg.norm(filt.delta_spine),
            ]
        )
        hips_5 = clamp_hips(
            chest_r
            - _jax_spine_arc(
                r_root_raw @ s.rot_offsets_j[s.root_idx],
                quat_wxyz_to_rmat(filt.cq_h) @ s.r_chest_off_j,
                s.r_root_zero_j,
                s.r_chest_zero_j,
                filt.delta_spine,
            )
        )
        t_5pt = (
            jnp.where(
                s.uf_mask_j[:, None],
                jnp.where(s.is_lf_j[:, None], lf_tgt[None, :], rf_tgt[None, :]),
                chest_r[None, :] + s_up * (filt.pos_h - filt.cp_h[None, :]),
            )
            .at[s.root_idx]
            .set(hips_5 + root_ro)
        )
        upper_tgt = jnp.where(filt.has_rp_in, t_known, t_5pt)
        root_w_mul = jnp.where(filt.has_rp_in, 1.0, 0.85)
    else:
        f_mid_xy = 0.5 * (lf_tgt[:2] + rf_tgt[:2])
        z_st4 = jnp.minimum(lf_tgt[2], rf_tgt[2]) + s.r_hip_z_aa
        h_mid_z4 = 0.5 * (leg_targets[s.lh_idx, 2] + leg_targets[s.rh_idx, 2])
        hips_4 = clamp_hips(
            jnp.array(
                [
                    f_mid_xy[0],
                    f_mid_xy[1],
                    z_st4 - jnp.maximum((z_st4 + s.r_sh_z_hc) - h_mid_z4 - 0.98 * s.r_arm_mean, 0.0),
                ]
            )
        )
        hc_h4 = jnp.array([hips_4[0] / s_leg, hips_4[1] / s_leg, (hips_4[2] - dz) / s_leg + z_floor])
        t_4pt = (
            jnp.where(
                s.uf_mask_j[:, None],
                jnp.where(s.is_lf_j[:, None], lf_tgt[None, :], rf_tgt[None, :]),
                hips_4[None, :] + s_up * (filt.pos_h - hc_h4[None, :]),
            )
            .at[s.root_idx]
            .set(hips_4 + root_ro)
        )
        upper_tgt = jnp.where(filt.has_rp_in, t_known, t_4pt)
        root_w_mul = jnp.where(filt.has_rp_in, 1.0, 0.75)

    targets = jnp.where(s.leg_mask_j[:, None], leg_targets, upper_tgt)
    w_pos = s.base_pos_w_j.at[s.root_idx].multiply(root_w_mul)
    if s.root_z_scale != 1.0:
        w_pos = jnp.repeat(w_pos[:, None], 3, axis=1).at[s.root_idx, 2].multiply(s.root_z_scale)
    if s.cfg.workspace_clamp:
        p_torso = targets[s.root_idx] + rmats[s.root_idx] @ s.r2chest_j
        targets = (
            targets.at[s.lh_idx]
            .set(_jax_proj_ball(targets[s.lh_idx], p_torso + rmats[s.chest_idx] @ s.ch2sh_l_j, s.r_max_l))
            .at[s.rh_idx]
            .set(_jax_proj_ball(targets[s.rh_idx], p_torso + rmats[s.chest_idx] @ s.ch2sh_r_j, s.r_max_r))
        )
    return targets, rmats, w_pos


def _solve_loco_and_pack(
    sv: jax.Array,
    filt: SimpleNamespace,
    targets: jax.Array,
    rmats: jax.Array,
    w_pos: jax.Array,
    lean_substep: Any,
    s: SimpleNamespace,
) -> tuple[jax.Array, jax.Array]:
    """Run initial convergence (if cold), adaptive substep QP loop, EE error check, and pack output."""
    sl, put, cfg, nv, nv_fb, n_act = s.sl, s.put, s.cfg, s.nv, s.nv_fb, s.n_act
    q_cur, ws_x, ws_z, v_prev = sl(sv, "q"), sl(sv, "ws_x"), sl(sv, "ws_z"), sl(sv, "v_prev")
    was_solved = sl(sv, "solved")[0] > 0.5

    def init_converge(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
        q0 = jnp.asarray(s.q_default).at[:3].set(targets[s.root_idx]).at[3:7].set(rmat_to_quat_wxyz(rmats[s.root_idx]))
        dt0, znv, zact, i1 = 1.0 / s.init_gain, jnp.zeros(nv), jnp.zeros(n_act), jnp.int32(1)
        return jax.lax.fori_loop(
            0,
            22,
            lambda _i, c_i: lean_substep(
                c_i[0], c_i[1], c_i[2], targets, rmats, w_pos, s.init_gain,
                znv, znv, zact, zact, dt0, zact, jnp.int32(0), i1, filt.contact_w, False,
            )[:3],
            (q0, jnp.zeros(nv), jnp.zeros(s.n_ineq)),
        )

    q_cur, ws_x, ws_z = jax.lax.cond(~was_solved, init_converge, lambda _: (q_cur, ws_x, ws_z), None)
    cur_ee_t = targets[s.ee_pos_idx_j]
    cur_rq = rmat_to_quat_wxyz(rmats[s.root_idx])
    p_jmp = jnp.where(was_solved, jnp.max(jnp.linalg.norm(cur_ee_t - sl(sv, "prev_ee_tgt", (4, 3)), axis=-1)), 0.0)
    r_jmp = jnp.where(
        was_solved, 2.0 * jnp.arccos(jnp.clip(jnp.abs(jnp.dot(cur_rq, sl(sv, "prev_rq"))), 0.0, 1.0)), 0.0
    )
    n_plan = jnp.where(
        (filt.dt_in > 0.025)
        | (p_jmp > (0.040 if s.substeps_cfg >= 6 else 0.075))
        | (r_jmp > (0.060 if s.substeps_cfg >= 6 else 0.140)),
        jnp.int32(s.substeps_cfg),
        jnp.int32(s.base_subs),
    )
    gain_s = 0.95 / filt.dt_in if s.gain_cap is None else jnp.minimum(0.95 / filt.dt_in, float(s.gain_cap))
    acc_sc = jnp.asarray(s.acc_reg) * jnp.minimum(1.0, 1.0 / (30.0 * filt.dt_in))
    v_lo_act = v_prev[nv_fb:] - s.accel_lim * filt.dt_in
    v_hi_act = v_prev[nv_fb:] + s.accel_lim * filt.dt_in

    if s.substeps_cfg == 1:
        q_cur, ws_x, ws_z, ok1, _ = lean_substep(
            q_cur, ws_x, ws_z, targets, rmats, w_pos, gain_s, acc_sc, v_prev, v_lo_act, v_hi_act,
            filt.dt_in, jnp.zeros(n_act), jnp.int32(0), jnp.int32(1), filt.contact_w, True,
        )
        v_done = ws_x
        qp_ok = jnp.asarray(ok1, dtype=jnp.bool_)
    else:
        vd0, ok0, n_cur = jnp.zeros(nv), jnp.bool_(True), n_plan
        for s_i in range(s.base_subs):
            q_cur, vs_i, ws_z, oks_i, n_cur = lean_substep(
                q_cur, ws_x, ws_z, targets, rmats, w_pos, gain_s, acc_sc,
                v_prev - vd0, v_lo_act - vd0[nv_fb:], v_hi_act - vd0[nv_fb:],
                filt.dt_in, vd0[nv_fb:], jnp.int32(s_i), n_cur, filt.contact_w, True,
            )
            ws_x, vd0, ok0 = vs_i, vd0 + vs_i, ok0 & jnp.asarray(oks_i, dtype=jnp.bool_)

        def rem_b(idx_r: Any, c_r: Any) -> Any:
            qc, wx, wz, vd, ok = c_r
            qn, vs, wzn, oks, _ = lean_substep(
                qc, wx, wz, targets, rmats, w_pos, gain_s, acc_sc,
                v_prev - vd, v_lo_act - vd[nv_fb:], v_hi_act - vd[nv_fb:],
                filt.dt_in, vd[nv_fb:], idx_r, jnp.int32(s.substeps_cfg), filt.contact_w, True,
            )
            return qn, vs, wzn, vd + vs, ok & jnp.asarray(oks, dtype=jnp.bool_)

        q_cur, ws_x, ws_z, v_done, qp_ok = jax.lax.cond(
            n_cur > s.base_subs,
            lambda st: jax.lax.fori_loop(s.base_subs, s.substeps_cfg, rem_b, st),
            lambda st: st,
            (q_cur, ws_x, ws_z, vd0, ok0),
        )

    tfs_tr = s.robot.joint_to_world_transforms(q_cur)[s.frame_joints_j] @ s.frame_offsets_j
    ee_p = tfs_tr[s.ee_pos_idx_j, :3, 3]
    ee_r = tfs_tr[s.ee_rot_idx_j, :3, :3]
    ee_q = quat_norm_xp(jax.vmap(rmat_to_quat_wxyz)(ee_r), jnp)
    ee_q = ee_q * jnp.where(ee_q[:, :1] < 0.0, -1.0, 1.0)
    ee_pe = jnp.linalg.norm(ee_p - cur_ee_t, axis=-1)
    rel_q = jax.vmap(rmat_to_quat_wxyz)(jnp.einsum("kab,kac->kbc", ee_r, rmats[s.ee_rot_idx_j]))
    ee_re = jnp.where(
        s.ee_has_rot_j,
        jnp.degrees(2.0 * jnp.arctan2(jnp.linalg.norm(rel_q[:, 1:], axis=-1), jnp.abs(rel_q[:, 0]))),
        0.0,
    )
    conv_ok = qp_ok & jnp.all(ee_pe <= float(cfg.ee_pos_tol_m)) & jnp.all(ee_re <= float(cfg.ee_rot_tol_deg))
    sv = put(
        sv,
        q=q_cur,
        ws_x=ws_x,
        ws_z=ws_z,
        v_prev=v_done,
        solved=jnp.array([1.0]),
        prev_ee_tgt=cur_ee_t,
        prev_rq=cur_rq,
    )
    return sv, jnp.concatenate(
        [
            q_cur,
            v_done[nv_fb:],
            ee_p.reshape(-1),
            ee_q.reshape(-1),
            ee_pe,
            ee_re,
            jnp.array([jnp.where(conv_ok, 1.0, 0.0)]),
        ]
    )


def build_locomotion_kernel(spec: SimpleNamespace) -> tuple[Any, Any]:
    """Assemble ``(step_body, compiled_step)`` from ``spec``."""
    lean_substep = _make_loco_substep(spec)

    def step_body(sv: jax.Array, raw_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        sv, filt = _filter_loco_inputs(sv, raw_in, spec)
        targets, rmats, w_pos = _build_loco_targets(filt, spec)
        return _solve_loco_and_pack(sv, filt, targets, rmats, w_pos, lean_substep, spec)

    return step_body, jax.jit(step_body, donate_argnums=(0,))
