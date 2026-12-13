"""Fused single-frame JAX/XLA kernel stages for :mod:`emr.tasks.teleop.dexterous`.

Separated from :class:`~emr.tasks.teleop.dexterous.DexterousTeleopRetargeter` so each stage
(kinematics/Jacobian, input filtering, geometric init + targets, limiter bounds + warm-start,
1-hand/2-hand SQP solve, and post-solve limiting + output packing) is small, testable, and
independently readable while still compiling into one fused ``jax.jit(step_body)`` XLA kernel.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

from emr.solvers.jax_setup import configure_jax_env

configure_jax_env()

import elastiqp.jax as eqp  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from emr.human.regions import (  # noqa: E402
    FINGER_KEYPOINTS,
    FINGERS,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    TIP_KEYPOINTS,
    WRIST,
)
from emr.tasks.dexterous.init import LONG_FINGERS  # noqa: E402
from emr.tasks.teleop.filters import (  # noqa: E402
    flat_euro_step_xp,
    flat_kf_step_xp,
    flat_so3_euro_step_xp,
    joint_limiter_step_xp,
    pos_gate_step_xp,
    quat_conj_xp,
    quat_exp_xp,
    quat_log_xp,
    quat_mul_xp,
    quat_norm_xp,
)

_MM = 1000.0
_SQRT_HALF = math.sqrt(0.5)
_JOINT_STOP_RAD = 0.085
_ACC_W_T = 8.0
_ACC_W_R = 60.0
_ACC_W_J = 600.0
_THUMB_BONE_INDICES = (1, 2, 3)
_DIP_IDS = np.asarray([FINGER_KEYPOINTS[f][2] for f in FINGERS])
_BASE_IDS = np.asarray([FINGER_KEYPOINTS[f][0] for f in FINGERS])
_PROX_IDS = np.asarray([FINGER_KEYPOINTS[f][1] for f in FINGERS])
_TIP_IDS = np.asarray(TIP_KEYPOINTS)


def quat_wxyz_to_rmat(quat_wxyz: Any) -> jax.Array:
    q = jnp.asarray(quat_wxyz)
    q = q / jnp.linalg.norm(q)
    w, x, y, z = q
    return jnp.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def rmat_to_quat_wxyz(R: Any) -> jax.Array:
    R = jnp.asarray(R)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    ww = 1.0 + tr
    xx = 1.0 + 2.0 * R[0, 0] - tr
    yy = 1.0 + 2.0 * R[1, 1] - tr
    zz = 1.0 + 2.0 * R[2, 2] - tr
    wx, wy, wz = R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]
    xy, xz, yz = R[0, 1] + R[1, 0], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1]
    quat = jnp.where(
        (ww >= xx) & (ww >= yy) & (ww >= zz),
        jnp.array([ww, wx, wy, wz]),
        jnp.where(
            (xx >= yy) & (xx >= zz),
            jnp.array([wx, xx, xy, xz]),
            jnp.where(yy >= zz, jnp.array([wy, xy, yy, yz]), jnp.array([wz, xz, yz, zz])),
        ),
    )
    return quat / jnp.linalg.norm(quat)


def segment_closest_points(a0: Any, a1: Any, b0: Any, b1: Any, eps: float = 1e-12) -> tuple[Any, Any]:
    xp = jnp if isinstance(a0, jax.Array) else np
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a, e, f = xp.sum(d1 * d1, -1), xp.sum(d2 * d2, -1), xp.sum(d2 * r, -1)
    c, b = xp.sum(d1 * r, -1), xp.sum(d1 * d2, -1)
    denom = a * e - b * b
    s = xp.where(denom > eps, xp.clip((b * f - c * e) / xp.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    s = xp.where(a > eps, xp.where(e > eps, s, xp.clip(-c / xp.where(a > eps, a, 1.0), 0.0, 1.0)), 0.0)
    t = xp.where(e > eps, (b * s + f) / xp.where(e > eps, e, 1.0), 0.0)
    tc = xp.clip(t, 0.0, 1.0)
    s = xp.where((t != tc) & (a > eps), xp.clip((tc * b - c) / xp.where(a > eps, a, 1.0), 0.0, 1.0), s)
    return a0 + s[..., None] * d1, b0 + tc[..., None] * d2


def _uvec_xp(v: Any, xp: Any = np) -> Any:
    return v / xp.maximum(xp.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _kinematic_normals_xp(kp: Any, xp: Any = np) -> Any:
    fp = _uvec_xp(kp[MIDDLE_MCP] - kp[WRIST], xp)
    ar = kp[PINKY_MCP] - kp[INDEX_MCP]
    au = _uvec_xp(ar - xp.sum(ar * fp) * fp, xp)
    pp = xp.cross(fp, au)
    e_dist = _uvec_xp(kp[_TIP_IDS] - kp[_DIP_IDS], xp)
    e_prox = _uvec_xp(kp[_PROX_IDS] - kp[_BASE_IDS], xp)
    u0 = 0.80 * au + 0.60 * pp
    u_opp = _uvec_xp(u0 - xp.sum(u0 * e_dist[0]) * e_dist[0], xp)
    b0 = e_dist[0] - e_prox[0]
    bend = b0 - xp.sum(b0 * e_dist[0]) * e_dist[0]
    bn = xp.linalg.norm(bend)
    bu = bend / xp.maximum(bn, 1e-12)
    bu, wb = xp.where(xp.sum(bu * u_opp) < 0.0, -bu, bu), xp.clip((bn - 0.25) / 0.35, 0.0, 1.0)
    n_th = _uvec_xp((1.0 - 0.5 * wb) * u_opp + 0.5 * wb * bu, xp)
    pr4 = e_prox[1:] - xp.sum(e_prox[1:] * pp[None, :], axis=-1, keepdims=True) * pp[None, :]
    pn4 = xp.linalg.norm(pr4, axis=-1, keepdims=True)
    fi4 = xp.where(pn4 > 0.3, pr4 / xp.maximum(pn4, 1e-12), fp[None, :])
    return xp.concatenate([n_th[None, :], _uvec_xp(xp.cross(-xp.cross(pp[None, :], fi4), e_dist[1:]), xp)], axis=0)


def _pulp_from_kp_xp(kp: Any, normals: Any, xp: Any = np) -> Any:
    tip = kp[_TIP_IDS]
    dip = kp[_DIP_IDS]
    return 0.5 * (tip + dip) + 0.42 * xp.linalg.norm(tip - dip, axis=-1, keepdims=True) * normals


def _horner_jnp(coef: jax.Array, x: jax.Array) -> jax.Array:
    """Evaluate ascending-power polynomials ``sum_k coef[:, k] * x**k`` via Horner's rule."""
    out = coef[:, -1] + 0.0 * x
    for k in range(coef.shape[1] - 2, -1, -1):
        out = out * x + coef[:, k]
    return out


def _fit_poly_flex_jnp(
    th_flex: jax.Array,
    pf_col: jax.Array,
    pf_coef: jax.Array,
    pf_dcoef: jax.Array,
    pf_tgt: jax.Array,
    q_lo_flex: jax.Array,
    q_hi_flex: jax.Array,
    iters: int = 10,
) -> jax.Array:
    """Refine initial flexion angles for nonlinearly coupled columns via projected 1-D Gauss-Newton."""
    th = jnp.clip(th_flex, q_lo_flex, q_hi_flex)
    for _ in range(iters):
        xc = th[pf_col]
        res = _horner_jnp(pf_coef, xc) - pf_tgt
        der = _horner_jnp(pf_dcoef, xc)
        grad = jnp.zeros_like(th).at[pf_col].add(der * res)
        hess = jnp.zeros_like(th).at[pf_col].add(der * der)
        step = jnp.where(hess > 1e-12, grad / jnp.maximum(hess, 1e-12), 0.0)
        th = jnp.clip(th - step, q_lo_flex, q_hi_flex)
    return th


def _skew(v: jax.Array) -> jax.Array:
    z = jnp.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    return jnp.stack(
        [jnp.stack([z, -vz, vy], -1), jnp.stack([vz, z, -vx], -1), jnp.stack([-vy, vx, z], -1)],
        -2,
    )


def _ss01(u: jax.Array) -> jax.Array:
    uc = jnp.clip(u, 0.0, 1.0)
    return uc * uc * (3.0 - 2.0 * uc)


def _rodrigues(w: jax.Array) -> jax.Array:
    th2 = jnp.sum(w * w, axis=-1, keepdims=True)
    sm = th2 < 1e-12
    th = jnp.sqrt(jnp.where(sm, 1.0, th2))
    km = _skew(w)
    return (
        jnp.broadcast_to(jnp.eye(3, dtype=w.dtype), km.shape)
        + jnp.where(sm, 1.0 - th2 / 6.0, jnp.sin(th) / th)[..., None] * km
        + jnp.where(sm, 0.5 - th2 / 24.0, (1.0 - jnp.cos(th)) / th2)[..., None] * (km @ km)
    )


def _q_to_rmat(q: jax.Array) -> jax.Array:
    return quat_wxyz_to_rmat(quat_norm_xp(q, jnp))


def _rmat_to_q(rm: jax.Array) -> jax.Array:
    q = quat_norm_xp(rmat_to_quat_wxyz(rm), jnp)
    return jnp.where(q[0] < 0.0, -q, q)


def _q_to_aa(q: jax.Array) -> jax.Array:
    return quat_log_xp(quat_norm_xp(q, jnp), jnp)


def _aa_nearest(w: jax.Array, w_ref: jax.Array) -> jax.Array:
    th2 = jnp.dot(w, w)
    sm = th2 < 1e-12
    th = jnp.sqrt(jnp.where(sm, 1.0, th2))
    r_ref = jnp.linalg.norm(w_ref)
    u = w / th
    ident = jnp.where(
        r_ref > 1e-9, (2.0 * math.pi * jnp.round(r_ref / (2.0 * math.pi)) / jnp.maximum(r_ref, 1e-9)) * w_ref, w
    )
    return jnp.where(sm, ident, u * (th + 2.0 * math.pi * jnp.round((jnp.dot(u, w_ref) - th) / (2.0 * math.pi))))


def _palm_frame(kp_c: jax.Array) -> jax.Array:
    fp = _uvec_xp(kp_c[MIDDLE_MCP] - kp_c[WRIST], jnp)
    ar = kp_c[PINKY_MCP] - kp_c[INDEX_MCP]
    au = _uvec_xp(ar - jnp.dot(ar, fp) * fp, jnp)
    return jnp.stack([fp, au, jnp.cross(fp, au)], axis=-1)


def make_hand_fk_and_jac(s: SimpleNamespace) -> tuple[Any, Any]:
    """Build JAX forward kinematics ``fk_rp`` and analytical link Jacobians ``fk_and_jac``."""
    orig_r_j = jnp.asarray(s.orig_r_np)
    orig_p_j = jnp.asarray(s.orig_p_np)
    axis_j = jnp.asarray(s.axis_np)
    src_j = jnp.asarray(s.src_np)
    mult_j = jnp.asarray(s.mult_np)
    off_j = jnp.asarray(s.off_np)
    rev_j = jnp.asarray(s.kind_np == 1, dtype=jnp.float64)
    pris_j = jnp.asarray(s.kind_np == 2, dtype=jnp.float64)
    anc_j = jnp.asarray(s.anc_np)
    c_act_j = jnp.asarray(s.c_act_np)
    parents, num_links, has_poly = s.parents, s.num_links, s.has_poly
    if has_poly:
        poly_row_j = jnp.asarray(s.poly_row_np)
        poly_src_j = jnp.asarray(s.poly_src_np)
        poly_coef_j = jnp.asarray(s.poly_coef_np)
        poly_dcoef_j = jnp.asarray(s.poly_dcoef_np)

    def fk_rp(tw: jax.Array, rw: jax.Array, th: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        qj = th[src_j] * mult_j + off_j
        if has_poly:
            qj = qj.at[poly_row_j].set(_horner_jnp(poly_coef_j, th[poly_src_j]))
        r_loc = _rodrigues(axis_j * (qj * rev_j)[:, None])
        q_pr = qj * pris_j
        rs = [rw]
        ps = [tw]
        jps = []
        jas = []
        for k, p_idx in enumerate(parents):
            jf_r = rs[p_idx] @ orig_r_j[k]
            jf_p = rs[p_idx] @ orig_p_j[k] + ps[p_idx]
            jps.append(jf_p)
            ja_k = jf_r @ axis_j[k]
            jas.append(ja_k)
            rs.append(jf_r @ r_loc[k])
            ps.append(jf_p + q_pr[k] * ja_k)
        return jnp.stack(rs), jnp.stack(ps), jnp.stack(jps), jnp.stack(jas)

    def fk_and_jac(xs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        tw = xs[:3]
        rw = _q_to_rmat(xs[3:7])
        th = xs[7:]
        c_act = (
            c_act_j.at[poly_row_j, poly_src_j].set(_horner_jnp(poly_dcoef_j, th[poly_src_j]))
            if has_poly
            else c_act_j
        )
        r_all, olinks, jorig, jaxis = fk_rp(tw, rw, th)
        jv_j = anc_j[:, :, None] * (
            rev_j[None, :, None] * jnp.cross(jaxis[None, :, :], olinks[:, None, :] - jorig[None, :, :])
            + pris_j[None, :, None] * jaxis[None, :, :]
        )
        jv_all = jnp.concatenate(
            [
                jnp.broadcast_to(jnp.eye(3, dtype=th.dtype), (num_links, 3, 3)),
                -_skew(olinks - tw[None, :]) @ rw[None, :, :],
                jnp.einsum("lkd,kn->ldn", jv_j, c_act),
            ],
            axis=-1,
        )
        jw_all = jnp.concatenate(
            [
                jnp.zeros((num_links, 3, 3), dtype=th.dtype),
                jnp.broadcast_to(rw, (num_links, 3, 3)),
                jnp.einsum("lkd,kn->ldn", anc_j[:, :, None] * (rev_j[None, :, None] * jaxis[None, :, :]), c_act),
            ],
            axis=-1,
        )
        return r_all, olinks, jv_all, jw_all

    return fk_rp, fk_and_jac


def _filter_hand_inputs(sv: jax.Array, raw_in: jax.Array, s: SimpleNamespace) -> tuple[jax.Array, SimpleNamespace]:
    """Unpack ``raw_in``, run causal jump detection + filtering + mirroring into canonical right-hand space."""
    sl, put, lay, cfg, kf = s.sl, s.put, s.lay, s.cfg, s.kf
    mirror_x = jnp.asarray(s.mirror_x_np)
    n_caps = s.n_caps
    oh_end = 93 + 6 * n_caps

    kp_in = raw_in[:63].reshape(21, 3)
    pulp_raw = raw_in[63:78].reshape(5, 3)
    nrm_raw = raw_in[78:93].reshape(5, 3)
    oh_p0_w = raw_in[93 : 93 + 3 * n_caps].reshape(n_caps, 3)
    oh_p1_w = raw_in[93 + 3 * n_caps : oh_end].reshape(n_caps, 3)
    meta = raw_in[oh_end:]
    dt_in = meta[0]
    is_left = meta[1] > 0.5
    exp_reset = meta[2] > 0.5
    has_mesh_pulp = meta[3] > 0.5
    has_mesh_nrm = meta[4] > 0.5
    has_oh = meta[5] > 0.5
    scale_locked_in = meta[6] > 0.5
    locked_sc_in = meta[7:12]

    w_raw_in = _palm_frame(jnp.where(is_left, kp_in @ mirror_x, kp_in))
    has_pr = (~exp_reset) & (sl(sv, "has_prev_raw")[0] > 0.5)
    p_jthr = jnp.maximum(0.04, 3.0 * dt_in)
    r_jthr = jnp.minimum(jnp.maximum(0.85, 22.0 * dt_in), math.pi - 1e-3)
    raw_jumped = has_pr & (
        (jnp.linalg.norm(kp_in[0] - sl(sv, "prev_raw_w")) > p_jthr)
        | (
            jnp.arccos(
                jnp.clip(0.5 * (jnp.trace(w_raw_in @ sl(sv, "prev_raw_palm", (3, 3)).T) - 1.0), -1.0, 1.0)
            )
            > r_jthr
        )
    )
    sv = put(sv, prev_raw_w=kp_in[0], prev_raw_palm=w_raw_in, has_prev_raw=jnp.array([1.0]))

    use_filt_hist = (~exp_reset) & (sl(sv, "filt_init")[0] > 0.5) & (True if kf is not None else (~raw_jumped))
    rel = kp_in - kp_in[0]
    if s.has_kp_gate:
        ug = (~exp_reset) & (sl(sv, "pg_init")[0] > 0.5) & (True if kf is not None else (~raw_jumped))
        po_g, rx_g, vn_g, hn_g, _ = pos_gate_step_xp(
            rel,
            sl(sv, "pg_x", (21, 3)),
            sl(sv, "pg_raw", (21, 3)),
            sl(sv, "pg_v", (21, 3)),
            sl(sv, "pg_h"),
            dt_in,
            float(cfg.input_kp_gate_m),
            cfg.input_kp_gate_hold_s,
            cfg.input_kp_gate_speed_gain,
            xp=jnp,
        )
        rel = jnp.where(ug, po_g, rel)
        sv = put(
            sv,
            pg_x=rel,
            pg_raw=jnp.where(ug, rx_g, rel),
            pg_v=jnp.where(ug, vn_g, 0.0),
            pg_h=jnp.where(ug, hn_g, 0.0),
            pg_init=jnp.array([1.0]),
        )

    rel_c_pre = jnp.where(is_left, rel @ mirror_x, rel)
    rel_src = (rel_c_pre @ _palm_frame(rel_c_pre)) if cfg.input_kp_palm_local else rel
    if kf is None:
        sv, wo = flat_euro_step_xp(
            sv, lay, "wf", 1, kp_in[0][None, :] * 100.0, dt_in,
            cfg.input_kp_min_cutoff_hz, cfg.input_kp_beta, 1.0,
            cfg.input_kp_isotropic, s.dz_cm, use_filt_hist, jnp,
        )
        sv, ro = flat_euro_step_xp(
            sv, lay, "rf", 21, rel_src * _MM, dt_in,
            cfg.input_kp_min_cutoff_hz, cfg.input_kp_beta * 0.1, 1.0,
            cfg.input_kp_isotropic, s.dz_mm, use_filt_hist, jnp,
        )
        wrist_m, rel_m = wo[0] / 100.0, ro / _MM
        w_for_q = _palm_frame(
            rel_c_pre if cfg.input_kp_palm_local else jnp.where(is_left, (wrist_m + rel_m) @ mirror_x, wrist_m + rel_m)
        )
        sv, qon = flat_so3_euro_step_xp(
            sv, lay, "qf", 1, _rmat_to_q(w_for_q)[None, :], dt_in,
            cfg.wrist_rot_min_cutoff_hz, cfg.wrist_rot_beta, 1.0,
            cfg.wrist_rot_deadzone_rad, use_filt_hist, jnp,
        )
        q_wf, cold_restart = qon[0], raw_jumped
    else:
        sv, wo, w_res = flat_kf_step_xp(
            sv, lay, "wk", 1, kp_in[0][None, :] * 100.0, dt_in,
            kf.pos_scaled(100.0), s.dz_cm, use_filt_hist, False, jnp,
        )
        sv, ro, _ = flat_kf_step_xp(
            sv, lay, "rk", 21, rel_src * _MM, dt_in,
            kf.pos_scaled(_MM), s.dz_mm, use_filt_hist, False, jnp,
        )
        wrist_m, rel_m = wo[0] / 100.0, ro / _MM
        w_for_q = _palm_frame(
            rel_c_pre if cfg.input_kp_palm_local else jnp.where(is_left, (wrist_m + rel_m) @ mirror_x, wrist_m + rel_m)
        )
        sv, qon, r_res = flat_kf_step_xp(
            sv, lay, "qk", 1, _rmat_to_q(w_for_q)[None, :], dt_in,
            kf, cfg.wrist_rot_deadzone_rad, use_filt_hist, True, jnp,
        )
        q_wf, cold_restart = qon[0], w_res | r_res

    sv = put(sv, filt_init=jnp.array([1.0]))
    if cfg.input_kp_palm_local:
        rel_fc = rel_m @ _q_to_rmat(q_wf).T
        kp_filt = wrist_m + jnp.where(is_left, rel_fc @ mirror_x, rel_fc)
    else:
        r_del = _q_to_rmat(q_wf) @ w_for_q.T
        kp_filt = wrist_m + rel_m @ jnp.where(is_left, mirror_x @ r_del @ mirror_x, r_del).T

    f_idx = sl(sv, "frame_idx")[0]
    dw_t = kp_filt[0] - sl(sv, "prev_tw")
    dist_tw = jnp.linalg.norm(dw_t)
    max_sw = 0.95 * float(cfg.vel_cap_wrist_m_s) * dt_in
    kp_filt = (
        kp_filt
        + jnp.where(
            (~exp_reset) & (f_idx > 0.5) & (dist_tw > jnp.maximum(max_sw, 1e-12)),
            dw_t * (max_sw / jnp.maximum(dist_tw, 1e-12) - 1.0),
            0.0,
        )[None, :]
    )
    sv = put(sv, prev_tw=kp_filt[0])

    rec_cnt = jnp.where(exp_reset, 0.0, jnp.where(cold_restart, 45.0, sl(sv, "rec_cnt")[0]))
    tip_ids = jnp.asarray(TIP_KEYPOINTS)
    pulp_shifted = pulp_raw + (kp_filt[tip_ids] - kp_in[tip_ids])
    kp = jnp.where(is_left, kp_filt @ mirror_x, kp_filt)
    n_h = jnp.where(
        has_mesh_nrm,
        _uvec_xp(jnp.where(is_left, nrm_raw @ mirror_x, nrm_raw), jnp),
        _kinematic_normals_xp(kp, jnp),
    )
    pulp_h = jnp.where(
        has_mesh_pulp,
        jnp.where(is_left, pulp_shifted @ mirror_x, pulp_shifted),
        _pulp_from_kp_xp(kp, n_h, jnp),
    )
    return sv, SimpleNamespace(
        kp=kp,
        n_h=n_h,
        pulp_h=pulp_h,
        oh_p0_c=jnp.where(is_left, oh_p0_w @ mirror_x, oh_p0_w),
        oh_p1_c=jnp.where(is_left, oh_p1_w @ mirror_x, oh_p1_w),
        dt_in=dt_in,
        is_left=is_left,
        exp_reset=exp_reset,
        has_oh=has_oh,
        scale_locked_in=scale_locked_in,
        locked_sc_in=locked_sc_in,
        f_idx=f_idx,
        rec_cnt=rec_cnt,
        recovering=rec_cnt > 0.5,
        p_jthr=p_jthr,
        r_jthr=r_jthr,
    )


def _init_hand_and_targets(sv: jax.Array, filt: SimpleNamespace, fk_rp: Any, s: SimpleNamespace) -> SimpleNamespace:
    """Compute EMA finger scale, geometric initial pose, pinch blend, and per-frame SQP weights."""
    kp, n_h, pulp_h = filt.kp, filt.n_h, filt.pulp_h
    q_lo_j, q_hi_j = jnp.asarray(s.q_lo_np), jnp.asarray(s.q_hi_np)
    w_h = _palm_frame(kp)
    f_palm, a_ulnar, p_palmar = w_h[:, 0], w_h[:, 1], w_h[:, 2]

    inst_gamma = jnp.clip(
        jnp.asarray(s.finger_len_r_np)
        / jnp.maximum(
            jnp.sum(
                jnp.linalg.norm(
                    jnp.diff(kp[jnp.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])], axis=1), axis=-1
                ),
                axis=1,
            ),
            1e-6,
        ),
        0.75,
        1.65,
    )
    prev_sc = s.sl(sv, "f_scale")
    gamma = jnp.where(
        filt.scale_locked_in,
        filt.locked_sc_in,
        jnp.where(
            filt.f_idx < 0.5,
            inst_gamma,
            jnp.where(filt.f_idx < 14.5, 0.80 * prev_sc + 0.20 * inst_gamma, prev_sc),
        ),
    )
    r_init = w_h @ jnp.asarray(s.w_r_np).T
    quat_init = _rmat_to_q(r_init)
    omega_init = _q_to_aa(_rmat_to_q(r_init))

    bones_h = _uvec_xp(kp[jnp.asarray(s.bones_b_np)] - kp[jnp.asarray(s.bones_a_np)], jnp)
    theta_init = jnp.zeros(s.nj, dtype=kp.dtype)
    flex_rows = []
    for f_i, fname in enumerate(LONG_FINGERS):
        bb = 4 * FINGERS.index(fname)
        e0_b, e1_b, e2_b, e3_b = bones_h[bb], bones_h[bb + 1], bones_h[bb + 2], bones_h[bb + 3]
        mcp_fe = (
            jnp.arctan2(jnp.dot(e1_b, p_palmar), jnp.dot(e1_b, f_palm))
            - jnp.arctan2(jnp.dot(e0_b, p_palmar), jnp.dot(e0_b, f_palm))
            - (s.fused_bend_np[f_i, 0] if s.fused_np[f_i] else 0.0)
        )
        chord_fe = (
            (
                jnp.arccos(
                    jnp.clip(
                        jnp.dot(e1_b, _uvec_xp(kp[FINGER_KEYPOINTS[fname][3]] - kp[FINGER_KEYPOINTS[fname][1]], jnp)),
                        -1.0,
                        1.0,
                    )
                )
                - s.fused_bend_np[f_i, 1]
            )
            if s.fused_np[f_i]
            else jnp.float64(0.0)
        )
        flex_rows.append(
            jnp.stack(
                [
                    mcp_fe,
                    jnp.arccos(jnp.clip(jnp.dot(e1_b, e2_b), -1.0, 1.0)),
                    jnp.arccos(jnp.clip(jnp.dot(e2_b, e3_b), -1.0, 1.0)),
                    chord_fe,
                ]
            )
        )
    flex_cols_j = jnp.asarray(s.flex_cols_np)
    phi_flex = s.flex_sign * jnp.stack(flex_rows).reshape(-1)
    th_flex = jnp.asarray(s.flex_w_np) @ phi_flex + jnp.asarray(s.flex_b_np)
    if s.has_poly_flex:
        th_flex = _fit_poly_flex_jnp(
            th_flex,
            jnp.asarray(s.pf_col_np),
            jnp.asarray(s.pf_coef_np),
            jnp.asarray(s.pf_dcoef_np),
            phi_flex[jnp.asarray(s.pf_hinge_np)],
            q_lo_j[flex_cols_j],
            q_hi_j[flex_cols_j],
        )
    theta_init = theta_init.at[flex_cols_j].set(th_flex)
    if len(s.abd_fingers):
        mid_lat = jnp.arcsin(jnp.clip(jnp.dot(bones_h[4 * FINGERS.index("middle") + 1], a_ulnar), -1.0, 1.0))
        theta_init = theta_init.at[jnp.asarray(s.abd_idx_np)].set(
            jnp.asarray(s.abd_sign_np)
            * jnp.stack(
                [
                    jnp.float64(0.0)
                    if fn == "middle"
                    else (
                        mid_lat
                        - jnp.arcsin(jnp.clip(jnp.dot(bones_h[4 * FINGERS.index(fn) + 1], a_ulnar), -1.0, 1.0))
                    )
                    for fn in s.abd_fingers
                ]
            )
        )
    theta_init = theta_init.at[jnp.asarray(s.thumb_idx_np)].set(
        jnp.asarray(s.thumb_a_np)
        @ (jnp.concatenate([bones_h[jnp.asarray(_THUMB_BONE_INDICES)], n_h[0:1]], axis=0) @ r_init).reshape(12)
        + jnp.asarray(s.thumb_b_np)
    )
    if s.pinky_cmc_idx >= 0:
        theta_init = theta_init.at[s.pinky_cmc_idx].set(
            0.35 * _ss01((0.080 - jnp.linalg.norm(pulp_h[4] - pulp_h[0])) / 0.050)
        )
    theta_init = jnp.clip(theta_init, q_lo_j, q_hi_j)

    knuckle_rest = jnp.asarray(s.knuckle_rest_np)
    tac_link = jnp.asarray(s.tac_link_np)
    tac_loc = jnp.asarray(s.tac_loc_np)
    tip_ids = jnp.asarray(TIP_KEYPOINTS)
    base_ids = jnp.asarray(_BASE_IDS)
    p_open = kp[WRIST][None, :] + gamma[:, None] * (pulp_h - kp[WRIST][None, :])
    r_i0, p_i0 = fk_rp(jnp.zeros(3, dtype=kp.dtype), r_init, theta_init)[:2]
    t_init = 0.65 * (
        0.5 * (kp[INDEX_MCP] + kp[MIDDLE_MCP]) - r_init @ (0.5 * (knuckle_rest[1] + knuckle_rest[2]))
    ) + 0.35 * jnp.mean(p_open - (jnp.einsum("fij,fj->fi", r_i0[tac_link], tac_loc) + p_i0[tac_link]), axis=0)
    p_anch = t_init[None, :] + (knuckle_rest @ r_init.T) + gamma[:, None] * (pulp_h - kp[base_ids])

    pair_i, pair_j, pair_prio = jnp.asarray(s.pair_i_np), jnp.asarray(s.pair_j_np), jnp.asarray(s.pair_prio_np)
    tips_kp = kp[tip_ids]
    v_pad = pulp_h[pair_j] - pulp_h[pair_i]
    v_tip = tips_kp[pair_j] - tips_kp[pair_i]
    d_tip = jnp.linalg.norm(v_tip, axis=-1)
    b_tip = _ss01((jnp.linalg.norm(v_pad, axis=-1) - d_tip) / 0.005) * _ss01((0.014 - d_tip) / 0.006)
    v_hp = (1.0 - b_tip)[:, None] * v_pad + b_tip[:, None] * v_tip
    d_hp = jnp.linalg.norm(v_hp, axis=-1)
    pinch_en = 1.0 if s.w_pinch0 > 0.0 else 0.0
    g_pinch = pinch_en * _ss01((s.d_act - d_hp) / max(s.d_act - s.d_inner, 1e-6))
    v_tgt_p = ((1.0 - g_pinch) * 0.5 * (gamma[pair_i] + gamma[pair_j]) + g_pinch)[:, None] * v_hp
    w_pair = pair_prio * s.w_pinch0 * g_pinch

    jb0 = jnp.argmin(d_hp[:4])
    fb_opp = jb0 + 1
    g_app = pinch_en * _ss01((0.085 - d_hp[jb0]) / 0.060)
    mid_po = 0.5 * (p_anch[0] + p_anch[fb_opp])
    p_target = (
        p_anch.at[0]
        .set((1.0 - g_app) * p_anch[0] + g_app * (mid_po - 0.5 * v_tgt_p[jb0]))
        .at[fb_opp]
        .set((1.0 - g_app) * p_anch[fb_opp] + g_app * (mid_po + 0.5 * v_tgt_p[jb0]))
    )

    fg = jnp.zeros(5, dtype=kp.dtype).at[pair_i].max(pair_prio * g_pinch).at[pair_j].max(pair_prio * g_pinch)
    fg_max = jnp.max(fg)
    return SimpleNamespace(
        gamma=gamma,
        t_init=t_init,
        r_init=r_init,
        quat_init=quat_init,
        omega_init=omega_init,
        theta_init=theta_init,
        p_target=p_target,
        v_tgt_p=v_tgt_p,
        w_pair=w_pair,
        g_pinch=g_pinch,
        jb0=jb0,
        fb_opp=fb_opp,
        w_tip_v=s.w_tip0 * (1.0 - 0.50 * fg),
        w_pad_v=s.w_pad0 * (1.0 - 0.85 * fg),
        w_bone_r=jnp.repeat(s.w_bone0 * (1.0 - 0.85 * fg), 3) * jnp.asarray(s.style_valid_np),
        w_init_e=s.w_init0 * (1.0 - 0.85 * fg_max),
        w_wp_e=s.w_wpos * (1.0 - 0.65 * fg_max),
        w_wr_e=s.w_wrot * (1.0 - 0.65 * fg_max),
        e_reg_h=_uvec_xp(kp[jnp.asarray(s.reg_b_np)] - kp[jnp.asarray(s.reg_a_np)], jnp),
    )


def _limiter_bounds_and_warmstart(
    sv: jax.Array, filt: SimpleNamespace, tgt: SimpleNamespace, s: SimpleNamespace
) -> SimpleNamespace:
    """Compute velocity/acceleration box bounds, reset detection, constant-velocity prediction, and QP warm start."""
    sl, cfg, nj = s.sl, s.cfg, s.nj
    q_lo_j, q_hi_j = jnp.asarray(s.q_lo_np), jnp.asarray(s.q_hi_np)
    c_lim_t, c_lim_vt = sl(sv, "lim_t"), sl(sv, "lim_vt")
    c_lim_th, c_lim_vth = sl(sv, "lim_th"), sl(sv, "lim_vth")
    lim_ready = (~filt.exp_reset) & (sl(sv, "lim_init")[0] > 0.5)
    lo_t = jnp.where(lim_ready, c_lim_t - float(cfg.vel_cap_wrist_m_s) * filt.dt_in, jnp.full(3, -1e3))
    hi_t = jnp.where(lim_ready, c_lim_t + float(cfg.vel_cap_wrist_m_s) * filt.dt_in, jnp.full(3, 1e3))
    th_cap = float(cfg.vel_cap_theta_rad_s)
    if cfg.acc_cap_theta_rad_s2 is not None:
        acc_th = float(cfg.acc_cap_theta_rad_s2)
        th_vcap = min(th_cap, math.sqrt(2.0 * acc_th * _JOINT_STOP_RAD))
        dv_th = acc_th * filt.dt_in
        v_hi = jnp.minimum(
            jnp.minimum(c_lim_vth + dv_th, th_vcap),
            jnp.sqrt(2.0 * acc_th * jnp.maximum(q_hi_j - c_lim_th, 0.0) + dv_th * dv_th) - dv_th,
        )
        v_lo = jnp.minimum(
            jnp.maximum(
                jnp.maximum(c_lim_vth - dv_th, -th_vcap),
                dv_th - jnp.sqrt(2.0 * acc_th * jnp.maximum(c_lim_th - q_lo_j, 0.0) + dv_th * dv_th),
            ),
            v_hi,
        )
    else:
        v_lo = jnp.full(nj, -th_cap)
        v_hi = jnp.full(nj, th_cap)
    lo_th = jnp.where(lim_ready, jnp.clip(c_lim_th + v_lo * filt.dt_in, q_lo_j, q_hi_j), q_lo_j)
    hi_th = jnp.where(lim_ready, jnp.clip(jnp.maximum(c_lim_th + v_hi * filt.dt_in, lo_th), lo_th, q_hi_j), q_hi_j)

    c_qinit_prev = sl(sv, "q_init_prev")
    q_init_cur = jnp.concatenate([tgt.t_init, tgt.omega_init, tgt.theta_init])
    dt_init = tgt.t_init - c_qinit_prev[:3]
    dth_init = tgt.theta_init - c_qinit_prev[6:]
    r_init_prev = _rodrigues(c_qinit_prev[3:6])
    is_reset = (
        (filt.f_idx < 0.5)
        | filt.exp_reset
        | filt.recovering
        | (jnp.linalg.norm(dt_init) > filt.p_jthr)
        | (0.5 * (jnp.trace(tgt.r_init @ r_init_prev.T) - 1.0) < jnp.cos(filt.r_jthr))
        | (jnp.max(jnp.abs(dth_init)) > 1.0)
    )
    has_prev = jnp.where(is_reset, 0.0, 1.0)

    c_x, c_xprev = sl(sv, "x"), sl(sv, "x_prev")
    hist_n = jnp.where(filt.exp_reset, 0.0, sl(sv, "hist_n")[0])
    has_pred = jnp.where(hist_n >= 1.5, 1.0, 0.0)
    ratio_dt = filt.dt_in / jnp.maximum(sl(sv, "dt_prev")[0], 1e-9)
    t_pred = jnp.clip(c_x[:3] + ratio_dt * (c_x[:3] - c_xprev[:3]), lo_t, hi_t)
    th_pred = jnp.clip(c_x[7:] + ratio_dt * (c_x[7:] - c_xprev[7:]), lo_th, hi_th)
    r0_p, r1_p = _q_to_rmat(c_xprev[3:7]), _q_to_rmat(c_x[3:7])
    r_pred = r1_p @ _rodrigues(ratio_dt * _q_to_aa(_rmat_to_q(r0_p.T @ r1_p)))
    r_sm_tgt = (tgt.r_init @ r_init_prev.T) @ r1_p
    t_sm_tgt = jnp.clip(c_x[:3] + dt_init, lo_t, hi_t)
    th_sm_tgt = jnp.clip(c_x[7:] + dth_init, lo_th, hi_th)
    x0 = jnp.where(
        is_reset,
        jnp.concatenate([jnp.clip(tgt.t_init, lo_t, hi_t), tgt.quat_init, jnp.clip(tgt.theta_init, lo_th, hi_th)]),
        jnp.concatenate([t_sm_tgt, _rmat_to_q(r_sm_tgt), th_sm_tgt]),
    )
    ws_x0 = jnp.where(is_reset, jnp.zeros(s.nv), sl(sv, "ws_x"))
    ws_z0 = jnp.where(is_reset, jnp.zeros(s.n_ineq_2h), sl(sv, "ws_z"))

    lm_diag = jnp.concatenate([jnp.full(3, 4.0), jnp.full(3, 0.25), jnp.full(nj, 0.15)])
    d_prior = jnp.concatenate([jnp.full(3, tgt.w_wp_e * _MM), jnp.full(3, tgt.w_wr_e), jnp.full(nj, tgt.w_init_e)])
    d_smooth = has_prev * jnp.concatenate([jnp.full(3, 8.0 * _MM), jnp.full(3, 20.0), jnp.full(nj, 10.0)])
    d_acc = (has_prev * has_pred) * jnp.concatenate(
        [jnp.full(3, _ACC_W_T * _MM), jnp.full(3, _ACC_W_R), jnp.full(nj, _ACC_W_J)]
    )
    q_diag_add = 1e-4 * (d_prior * d_prior + d_smooth * d_smooth + d_acc * d_acc) + lm_diag
    return SimpleNamespace(
        c_lim_t=c_lim_t,
        c_lim_vt=c_lim_vt,
        c_lim_th=c_lim_th,
        c_lim_vth=c_lim_vth,
        lim_ready=lim_ready,
        lo_t=lo_t,
        hi_t=hi_t,
        lo_th=lo_th,
        hi_th=hi_th,
        q_init_cur=q_init_cur,
        is_reset=is_reset,
        has_prev=has_prev,
        c_x=c_x,
        hist_n=hist_n,
        t_pred=t_pred,
        r_pred=r_pred,
        th_pred=th_pred,
        t_sm_tgt=t_sm_tgt,
        r_sm_tgt=r_sm_tgt,
        th_sm_tgt=th_sm_tgt,
        x0=x0,
        ws_x0=ws_x0,
        ws_z0=ws_z0,
        d_prior=d_prior,
        d_smooth=d_smooth,
        d_acc=d_acc,
        q_diag_add=q_diag_add,
    )


def _solve_hand_sqp(
    fk_rp: Any,
    fk_and_jac: Any,
    filt: SimpleNamespace,
    tgt: SimpleNamespace,
    ws: SimpleNamespace,
    s: SimpleNamespace,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run 1-hand or 2-hand SQP iterations with ElastiQP."""
    nv, nj, n_caps = s.nv, s.nj, s.n_caps
    n_palm_rows, n_hh_rows = s.n_palm_rows, s.n_hh_rows
    tr_step = jnp.concatenate([jnp.full(3, 0.025), jnp.full(3, 0.15), jnp.full(nj, 0.20)])
    tac_link, tac_loc = jnp.asarray(s.tac_link_np), jnp.asarray(s.tac_loc_np)
    belly_loc = jnp.asarray(s.belly_loc_np)
    style_link, style_axis = jnp.asarray(s.style_link_np), jnp.asarray(s.style_axis_np)
    pair_i, pair_j = jnp.asarray(s.pair_i_np), jnp.asarray(s.pair_j_np)
    cap_link, cap_p0, cap_p1, cap_r = (
        jnp.asarray(s.cap_link_np),
        jnp.asarray(s.cap_p0_np),
        jnp.asarray(s.cap_p1_np),
        jnp.asarray(s.cap_r_np),
    )
    self_ci, self_cj, self_pid = (
        jnp.asarray(s.self_pairs_np[:, 0]),
        jnp.asarray(s.self_pairs_np[:, 1]),
        jnp.asarray(s.self_pid_np),
    )
    recess_pair = jnp.asarray(s.recess_pair_np)
    palm_eq = jnp.asarray(s.palm_eq_np)
    palm_test_link = jnp.asarray(s.palm_test_link_np)
    palm_pts = jnp.asarray(s.sub_palm_pts)

    def build_base_terms(x_cur: jax.Array) -> tuple[Any, ...]:
        r_all, olinks, jv_a, jw_a = fk_and_jac(x_cur)

        def jpt(lids: Any, pw: Any) -> jax.Array:
            return jv_a[lids] - _skew(pw - olinks[lids]) @ jw_a[lids]

        t_cur, r_cur, th_cur = x_cur[:3], r_all[0], x_cur[7:]
        r_tip_l, p_tip_l = r_all[tac_link], olinks[tac_link]
        ptac = jnp.einsum("fij,fj->fi", r_tip_l, tac_loc) + p_tip_l
        jtac = jpt(tac_link, ptac)
        bw = jnp.einsum("fij,fj->fi", r_tip_l, belly_loc)
        axw = jnp.einsum("rij,rj->ri", r_all[style_link], style_axis)

        r_tip = (tgt.w_tip_v[:, None] * (ptac - tgt.p_target) * _MM).reshape(-1)
        j_tip = (tgt.w_tip_v[:, None, None] * _MM * jtac).reshape(15, nv)
        r_pin = (tgt.w_pair[:, None] * ((ptac[pair_j] - ptac[pair_i]) - tgt.v_tgt_p) * _MM).reshape(-1)
        j_pin = (tgt.w_pair[:, None, None] * _MM * (jtac[pair_j] - jtac[pair_i])).reshape(30, nv)
        r_pad = (tgt.w_pad_v[:, None] * _SQRT_HALF * (bw - filt.n_h)).reshape(-1)
        j_pad = (tgt.w_pad_v[:, None, None] * _SQRT_HALF * (-_skew(bw) @ jw_a[tac_link])).reshape(15, nv)
        r_bon = (tgt.w_bone_r[:, None] * _SQRT_HALF * (axw - tgt.e_reg_h)).reshape(-1)
        j_bon = (tgt.w_bone_r[:, None, None] * _SQRT_HALF * (-_skew(axw) @ jw_a[style_link])).reshape(45, nv)

        rc_l, pc_l = r_all[cap_link], olinks[cap_link]
        cp0 = jnp.einsum("cij,cj->ci", rc_l, cap_p0) + pc_l
        cp1 = jnp.einsum("cij,cj->ci", rc_l, cap_p1) + pc_l
        pa_s, pb_s = segment_closest_points(cp0[self_ci], cp1[self_ci], cp0[self_cj], cp1[self_cj])
        dist_cc = jnp.sqrt(jnp.sum((pa_s - pb_s) ** 2, axis=-1) + 1e-30)
        eff_gap = (dist_cc - cap_r[self_ci] - cap_r[self_cj]) * _MM + (
            s.m_self_mm + 9.0
        ) * recess_pair * tgt.g_pinch[self_pid]
        per_p = len(s.self_pairs_np) // s.n_finger_pairs
        if s.self_rows_all:
            ksel = jnp.arange(len(s.self_pairs_np))
        else:
            ksel = jnp.argmin(eff_gap.reshape(s.n_finger_pairs, per_p), axis=-1) + per_p * jnp.arange(s.n_finger_pairs)
        gap_p, pa, pb = eff_gap[ksel], pa_s[ksel], pb_s[ksel]
        r_self = s.w_self0 * jnp.maximum(s.m_self_mm - gap_p, 0.0)
        j_self = (-s.w_self0 * _MM * ((s.m_self_mm - gap_p) > 0.0))[:, None] * jnp.einsum(
            "pi,pik->pk",
            (pa - pb) / dist_cc[ksel, None],
            jpt(cap_link[self_ci[ksel]], pa) - jpt(cap_link[self_cj[ksel]], pb),
        )

        rp, pp = r_all[s.palm_link_idx], olinks[s.palm_link_idx]
        r_tk, p_tk = r_all[palm_test_link], olinks[palm_test_link]
        xs_w = jnp.einsum("cij,csj->csi", r_tk, palm_pts) + p_tk[:, None, :]
        vf = (
            jnp.einsum("csk,hk->csh", jnp.einsum("ji,csj->csi", rp, xs_w - pp[None, None, :]), palm_eq[:, :3])
            + palm_eq[None, None, :, 3]
        )
        lbf = jnp.max(vf, axis=-1)
        arc = jnp.arange(n_palm_rows)
        pi = jnp.argmin(lbf, axis=-1)
        xw = xs_w[arc, pi]
        n_pl = palm_eq[jnp.argmax(vf[arc, pi], axis=-1), :3]
        g_palm = -_MM * jnp.einsum(
            "ci,cik->ck",
            n_pl,
            jnp.einsum(
                "ji,cjk->cik",
                rp,
                jpt(palm_test_link, xw) - jpt(jnp.full(n_palm_rows, s.palm_link_idx, dtype=jnp.int64), xw),
            ),
        )

        e_pr = jnp.concatenate(
            [t_cur - tgt.t_init, _q_to_aa(_rmat_to_q(tgt.r_init.T @ r_cur)), th_cur - tgt.theta_init]
        )
        e_sm = jnp.concatenate(
            [t_cur - ws.t_sm_tgt, _q_to_aa(_rmat_to_q(ws.r_sm_tgt.T @ r_cur)), th_cur - ws.th_sm_tgt]
        )
        e_ac = jnp.concatenate([t_cur - ws.t_pred, _q_to_aa(_rmat_to_q(ws.r_pred.T @ r_cur)), th_cur - ws.th_pred])
        c_diag = 1e-4 * (ws.d_prior * ws.d_prior * e_pr + ws.d_smooth * ws.d_smooth * e_sm + ws.d_acc * ws.d_acc * e_ac)
        lb_r = jnp.concatenate(
            [jnp.maximum(ws.lo_t - t_cur, -tr_step[:3]), -tr_step[3:6], jnp.maximum(ws.lo_th - th_cur, -tr_step[6:])]
        )
        ub_v = jnp.maximum(
            jnp.concatenate(
                [jnp.minimum(ws.hi_t - t_cur, tr_step[:3]), tr_step[3:6], jnp.minimum(ws.hi_th - th_cur, tr_step[6:])]
            ),
            lb_r,
        )
        return (
            jnp.concatenate([j_tip, j_pin, j_pad, j_bon, j_self], axis=0),
            jnp.concatenate([r_tip, r_pin, r_pad, r_bon, r_self]),
            c_diag,
            g_palm,
            lbf[arc, pi] * _MM - 4.2,
            jnp.minimum(lb_r, ub_v),
            ub_v,
            cp0,
            cp1,
            jpt,
        )

    def integrate_step(x_cur: jax.Array, vs: jax.Array) -> tuple[jax.Array, jax.Array]:
        done = (
            (jnp.linalg.norm(vs[:3]) < jnp.where(ws.is_reset, 0.0008, 0.0060))
            & (jnp.linalg.norm(vs[3:6]) < jnp.where(ws.is_reset, 0.008, 0.050))
            & (jnp.max(jnp.abs(vs[6:])) < jnp.where(ws.is_reset, 0.004, 0.065))
        )
        return jnp.concatenate(
            [
                jnp.clip(x_cur[:3] + vs[:3], ws.lo_t, ws.hi_t),
                quat_norm_xp(quat_mul_xp(x_cur[3:7], quat_exp_xp(vs[3:6], jnp), jnp), jnp),
                jnp.clip(x_cur[7:] + vs[6:], ws.lo_th, ws.hi_th),
            ]
        ), done

    def check_oh(_: None) -> jax.Array:
        r0_c, p0_c = fk_rp(ws.x0[:3], _q_to_rmat(ws.x0[3:7]), ws.x0[7:])[:2]
        cm = 0.5 * jnp.einsum("cij,cj->ci", r0_c[cap_link], cap_p0 + cap_p1) + p0_c[cap_link]
        ch = 0.5 * jnp.linalg.norm(cap_p1 - cap_p0, axis=-1) + cap_r
        oh_h = 0.5 * jnp.linalg.norm(filt.oh_p1_c - filt.oh_p0_c, axis=-1) + cap_r
        return (
            jnp.min(
                jnp.linalg.norm(cm[:, None, :] - 0.5 * (filt.oh_p0_c + filt.oh_p1_c)[None, :, :], axis=-1)
                - ch[:, None]
                - oh_h[None, :]
            )
            < 0.135
        )

    k_max = jnp.where(ws.is_reset, jnp.int32(s.k_first_cfg), jnp.int32(min(s.k_steady_cfg, 2)))
    use_2h = jax.lax.cond(filt.has_oh, check_oh, lambda _: jnp.bool_(False), None)

    def one_1h(xc: jax.Array, wx: jax.Array, wz: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        jk, rk, cd, gp, hp, lbv, ubv, _, _, _ = build_base_terms(xc)
        res = eqp.solve(
            (1e-4 * (jk.T @ jk)).at[s.diag_nv, s.diag_nv].add(ws.q_diag_add),
            1e-4 * (jk.T @ rk) + cd,
            jnp.concatenate([gp, jnp.asarray(s.g_box_nv)], axis=0),
            jnp.concatenate([hp, ubv, -lbv]),
            penalty=jnp.asarray(s.pen_1h_np),
            eps_abs=s.qp_tol,
            warm_start=(wx, jnp.zeros(0), wz),
            target_kappa=0.0,
            ruiz=False,
        )
        vs = jnp.clip(res.x, lbv, ubv)
        xn, dn = integrate_step(xc, vs)
        return xn, vs, res.z, dn

    def solve_1h(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
        x1, vx1, vz1, dn1 = one_1h(
            ws.x0, ws.ws_x0, jnp.concatenate([ws.ws_z0[:n_palm_rows], ws.ws_z0[n_palm_rows + n_hh_rows :]])
        )

        def b1(st: Any) -> Any:
            xn, vs, zn, dn = one_1h(st[0], st[1], st[2])
            return xn, vs, zn, st[3] + jnp.int32(1), dn

        xf, vxf, vz_out = jax.lax.cond(
            (k_max > 1) & (~dn1),
            lambda st: jax.lax.while_loop(
                lambda x: (x[3] < k_max) & (~x[4]), b1, (st[0], st[1], st[2], jnp.int32(1), jnp.bool_(False))
            )[:3],
            lambda st: st,
            (x1, vx1, vz1),
        )
        return xf, vxf, jnp.concatenate([vz_out[:n_palm_rows], jnp.zeros(n_hh_rows), vz_out[n_palm_rows:]])

    def solve_2h(_: None) -> tuple[jax.Array, jax.Array, jax.Array]:
        def body_2(st: Any) -> Any:
            xc, wx, wz, it, _ = st
            jk, rk, cd, gp, hp, lbv, ubv, cp0, cp1, jpt = build_base_terms(xc)
            qa_all, qb_all = segment_closest_points(
                jnp.repeat(cp0, n_caps, axis=0),
                jnp.repeat(cp1, n_caps, axis=0),
                jnp.tile(filt.oh_p0_c, (n_caps, 1)),
                jnp.tile(filt.oh_p1_c, (n_caps, 1)),
            )
            d_hh = jnp.sqrt(jnp.sum((qa_all - qb_all) ** 2, axis=-1) + 1e-30)
            g_mat = (d_hh - jnp.repeat(cap_r, n_caps) - jnp.tile(cap_r, n_caps)).reshape(n_caps, n_caps) * _MM
            i0 = jnp.argmin(g_mat, axis=-1)
            gm2 = jnp.where(jnp.arange(n_caps)[None, :] == i0[:, None], jnp.inf, g_mat)
            i1 = jnp.argmin(gm2, axis=-1)
            g_hh = jnp.stack(
                [
                    jnp.take_along_axis(g_mat, i0[:, None], axis=-1)[:, 0],
                    jnp.take_along_axis(gm2, i1[:, None], axis=-1)[:, 0],
                ],
                axis=-1,
            ).reshape(n_hh_rows)
            own_r = jnp.repeat(jnp.arange(n_caps), 2)
            fl_hh = own_r * n_caps + jnp.stack([i0, i1], axis=-1).reshape(n_hh_rows)
            qa, qb = qa_all[fl_hh], qb_all[fl_hh]
            d_ghh = _MM * jnp.einsum("ci,cik->ck", (qa - qb) / d_hh[fl_hh, None], jpt(cap_link[own_r], qa))
            act_s2 = (s.m_hh_mm - g_hh) > 0.0
            act_h2 = g_hh < 80.0
            jk2 = jnp.concatenate([jk, jnp.where(act_s2[:, None], -s.w_hh0 * d_ghh, 0.0)], axis=0)
            rk2 = jnp.concatenate([rk, jnp.where(act_s2, s.w_hh0 * (s.m_hh_mm - g_hh), 0.0)])
            res = eqp.solve(
                (1e-4 * (jk2.T @ jk2)).at[s.diag_nv, s.diag_nv].add(ws.q_diag_add),
                1e-4 * (jk2.T @ rk2) + cd,
                jnp.concatenate([gp, jnp.where(act_h2[:, None], -d_ghh, 0.0), jnp.asarray(s.g_box_nv)], axis=0),
                jnp.concatenate([hp, jnp.where(act_h2, g_hh - 3.0, 100.0), ubv, -lbv]),
                penalty=jnp.asarray(s.pen_2h_np),
                eps_abs=s.qp_tol,
                warm_start=(wx, jnp.zeros(0), wz),
                target_kappa=0.0,
                ruiz=False,
            )
            vs = jnp.clip(res.x, lbv, ubv)
            xn, dn = integrate_step(xc, vs)
            return xn, vs, res.z, it + jnp.int32(1), dn

        return jax.lax.while_loop(
            lambda st: (st[3] < k_max) & (~st[4]),
            body_2,
            (ws.x0, ws.ws_x0, ws.ws_z0, jnp.int32(0), jnp.bool_(False)),
        )[:3]

    return jax.lax.cond(use_2h, solve_2h, solve_1h, None)


def _postlimit_and_pack(
    sv: jax.Array,
    x_sol: jax.Array,
    ws_xo: jax.Array,
    ws_zo: jax.Array,
    filt: SimpleNamespace,
    tgt: SimpleNamespace,
    ws: SimpleNamespace,
    fk_rp: Any,
    s: SimpleNamespace,
) -> tuple[jax.Array, jax.Array]:
    """Apply causal joint/wrist limiters, update recovery state, run final FK, and pack state + outputs."""
    sl, put, cfg = s.sl, s.put, s.cfg
    q_lo_j, q_hi_j = jnp.asarray(s.q_lo_np), jnp.asarray(s.q_hi_np)
    mirror_x = jnp.asarray(s.mirror_x_np)
    robot_mirror = jnp.asarray(s.robot_mirror_np)
    left_sign = jnp.asarray(s.left_sign_np)

    t_sol, r_sol, th_sol = x_sol[:3], _q_to_rmat(x_sol[3:7]), x_sol[7:]
    t_lim, vt_lim = joint_limiter_step_xp(
        t_sol, ws.c_lim_t, ws.c_lim_vt, filt.dt_in, float(cfg.vel_cap_wrist_m_s), isotropic=True, xp=jnp
    )
    t_cmd_c = jnp.where(ws.lim_ready, t_lim, t_sol)
    vt_new = jnp.where(ws.lim_ready, vt_lim, jnp.zeros(3))
    th_lim, vth_lim = joint_limiter_step_xp(
        th_sol,
        ws.c_lim_th,
        ws.c_lim_vth,
        filt.dt_in,
        float(cfg.vel_cap_theta_rad_s),
        cfg.acc_cap_theta_rad_s2,
        q_lo_j,
        q_hi_j,
        xp=jnp,
    )
    th_cmd_c = jnp.where(ws.lim_ready, th_lim, jnp.clip(th_sol, q_lo_j, q_hi_j))
    vth_new = jnp.where(ws.lim_ready, vth_lim, jnp.zeros(s.nj))

    quat_sol = _rmat_to_q(jnp.where(filt.is_left, mirror_x @ r_sol @ robot_mirror, r_sol))
    prev_wq, prev_om = sl(sv, "prev_wq"), sl(sv, "omega_out")
    wq_ready = (~filt.exp_reset) & (sl(sv, "wq_init")[0] > 0.5)
    omega_sol = jnp.where(filt.f_idx > 0.5, _aa_nearest(_q_to_aa(quat_sol), prev_om), _q_to_aa(quat_sol))
    if cfg.vel_cap_wrist_rad_s is None:
        quat_cmd = quat_sol
        omega_cmd = jnp.where(wq_ready, _aa_nearest(omega_sol, prev_om), omega_sol)
    else:
        ang_w = 2.0 * jnp.arccos(jnp.clip(jnp.abs(jnp.dot(prev_wq, quat_sol)), 0.0, 1.0))
        max_ang = float(cfg.vel_cap_wrist_rad_s) * filt.dt_in
        need_sl = wq_ready & (ang_w > max_ang) & (ang_w > 1e-12)
        q_sl = quat_norm_xp(
            quat_mul_xp(
                prev_wq,
                quat_exp_xp(
                    (max_ang / jnp.maximum(ang_w, 1e-12))
                    * quat_log_xp(
                        quat_mul_xp(
                            quat_conj_xp(prev_wq, jnp),
                            jnp.where(jnp.dot(prev_wq, quat_sol) < 0.0, -quat_sol, quat_sol),
                            jnp,
                        ),
                        jnp,
                    ),
                    jnp,
                ),
                jnp,
            ),
            jnp,
        )
        quat_cmd = jnp.where(need_sl, jnp.where(q_sl[0] < 0.0, -q_sl, q_sl), quat_sol)
        omega_cmd = jnp.where(
            wq_ready, _aa_nearest(jnp.where(need_sl, _q_to_aa(quat_cmd), omega_sol), prev_om), omega_sol
        )

    th_clip = (jnp.max(jnp.abs(th_cmd_c - th_sol)) > 1e-6) | (
        jnp.any((th_cmd_c <= ws.lo_th + 1e-5) | (th_cmd_c >= ws.hi_th - 1e-5))
        & (jnp.max(jnp.abs(th_cmd_c - tgt.theta_init)) > 0.1)
    )
    rec_next = jnp.where(
        filt.recovering,
        jnp.where(
            (jnp.linalg.norm(t_cmd_c - tgt.t_init) < 0.025)
            & (jnp.max(jnp.abs(omega_cmd - omega_sol)) < 1e-6)
            & (~th_clip),
            0.0,
            jnp.maximum(filt.rec_cnt - 1.0, 0.0),
        ),
        0.0,
    )

    r_cmd_c = jnp.where(filt.is_left, mirror_x @ _q_to_rmat(quat_cmd) @ robot_mirror.T, _q_to_rmat(quat_cmd))
    q_sync = _rmat_to_q(r_cmd_c)
    x_sync = jnp.concatenate([t_cmd_c, jnp.where(jnp.dot(q_sync, x_sol[3:7]) >= 0.0, q_sync, -q_sync), th_cmd_c])

    tac_link, tac_loc = jnp.asarray(s.tac_link_np), jnp.asarray(s.tac_loc_np)
    cap_link, cap_p0, cap_p1 = jnp.asarray(s.cap_link_np), jnp.asarray(s.cap_p0_np), jnp.asarray(s.cap_p1_np)
    r_fin, p_fin = fk_rp(t_cmd_c, r_cmd_c, th_cmd_c)[:2]
    tac_c = jnp.einsum("fij,fj->fi", r_fin[tac_link], tac_loc) + p_fin[tac_link]
    cp0_c = jnp.einsum("cij,cj->ci", r_fin[cap_link], cap_p0) + p_fin[cap_link]
    cp1_c = jnp.einsum("cij,cj->ci", r_fin[cap_link], cap_p1) + p_fin[cap_link]
    tip_err = jnp.mean(jnp.linalg.norm(tac_c - tgt.p_target, axis=-1))
    pinch_err = jnp.linalg.norm((tac_c[tgt.fb_opp] - tac_c[0]) - tgt.v_tgt_p[tgt.jb0])

    q_out = jnp.concatenate(
        [
            jnp.where(filt.is_left, t_cmd_c @ mirror_x, t_cmd_c),
            omega_cmd,
            jnp.where(filt.is_left, th_cmd_c * left_sign, th_cmd_c),
        ]
    )
    tips_out = jnp.where(filt.is_left, tac_c @ mirror_x, tac_c)
    cp0_out = jnp.where(filt.is_left, cp0_c @ mirror_x, cp0_c)
    cp1_out = jnp.where(filt.is_left, cp1_c @ mirror_x, cp1_c)

    sv = put(
        sv,
        x=x_sync,
        x_prev=ws.c_x,
        dt_prev=jnp.array([filt.dt_in]),
        hist_n=jnp.array([jnp.where(filt.recovering | (ws.has_prev < 0.5), 1.0, jnp.minimum(ws.hist_n + 1.0, 2.0))]),
        q_init_prev=ws.q_init_cur,
        ws_x=ws_xo,
        ws_z=ws_zo,
        f_scale=tgt.gamma,
        frame_idx=jnp.array([jnp.where(filt.exp_reset, 1.0, filt.f_idx + 1.0)]),
        rec_cnt=jnp.array([rec_next]),
        lim_t=t_cmd_c,
        lim_vt=vt_new,
        lim_th=th_cmd_c,
        lim_vth=vth_new,
        lim_init=jnp.array([1.0]),
        prev_wq=quat_cmd,
        omega_out=omega_cmd,
        wq_init=jnp.array([1.0]),
    )
    return sv, jnp.concatenate(
        [
            q_out,
            quat_cmd,
            tips_out.reshape(-1),
            cp0_out.reshape(-1),
            cp1_out.reshape(-1),
            tgt.gamma,
            jnp.array([tip_err, pinch_err, rec_next]),
        ]
    )


def build_dexterous_kernel(spec: SimpleNamespace) -> tuple[Any, Any, Any, Any, Any]:
    """Assemble ``(fk_and_jac, step_body, step_jit, bimanual_body, bimanual_scan_step)`` from ``spec``."""
    fk_rp, fk_and_jac = make_hand_fk_and_jac(spec)

    def step_body(sv: jax.Array, raw_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        sv, filt = _filter_hand_inputs(sv, raw_in, spec)
        tgt = _init_hand_and_targets(sv, filt, fk_rp, spec)
        ws = _limiter_bounds_and_warmstart(sv, filt, tgt, spec)
        x_sol, ws_xo, ws_zo = _solve_hand_sqp(fk_rp, fk_and_jac, filt, tgt, ws, spec)
        return _postlimit_and_pack(sv, x_sol, ws_xo, ws_zo, filt, tgt, ws, fk_rp, spec)

    step_jit = jax.jit(step_body, donate_argnums=(0,))
    nv, n_caps, raw_dim = spec.nv, spec.n_caps, spec.raw_dim
    o_c0 = nv + 19
    o_c1 = nv + 19 + 3 * n_caps
    o_end = nv + 19 + 6 * n_caps
    cap_r_j = jnp.asarray(spec.cap_r_np)

    def bimanual_body(
        sv_r: jax.Array, sv_l: jax.Array, raw_r: jax.Array, raw_l: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        sv_rn, out_r = step_jit(sv_r, raw_r)
        sv_ln, out_l = step_jit(
            sv_l, raw_l.at[93 : 93 + 6 * n_caps].set(out_r[o_c0:o_end]).at[93 + 6 * n_caps + 5].set(1.0)
        )
        cr0, cr1 = out_r[o_c0:o_c1].reshape(n_caps, 3), out_r[o_c1:o_end].reshape(n_caps, 3)
        cl0, cl1 = out_l[o_c0:o_c1].reshape(n_caps, 3), out_l[o_c1:o_end].reshape(n_caps, 3)
        pa_b, pb_b = segment_closest_points(
            jnp.repeat(cr0, n_caps, axis=0),
            jnp.repeat(cr1, n_caps, axis=0),
            jnp.tile(cl0, (n_caps, 1)),
            jnp.tile(cl1, (n_caps, 1)),
        )
        gap_mm = (
            jnp.min(
                jnp.linalg.norm(pa_b - pb_b, axis=-1).reshape(n_caps, n_caps) - cap_r_j[:, None] - cap_r_j[None, :]
            )
            * _MM
        )
        return sv_rn, sv_ln, out_r, out_l, gap_mm

    def bimanual_scan_step(
        carry: tuple[jax.Array, jax.Array, jax.Array], raw_rl: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array, jax.Array], jax.Array]:
        sv_r, sv_l, prev_lc = carry
        rr = (
            raw_rl[:raw_dim]
            .at[93 : 93 + 6 * n_caps]
            .set(prev_lc[: 6 * n_caps])
            .at[93 + 6 * n_caps + 5]
            .set(prev_lc[6 * n_caps])
        )
        sv_rn, sv_ln, out_r, out_l, gap_mm = bimanual_body(sv_r, sv_l, rr, raw_rl[raw_dim:])
        return (sv_rn, sv_ln, jnp.concatenate([out_l[o_c0:o_end], jnp.array([1.0])])), jnp.concatenate(
            [out_r, out_l, jnp.array([gap_mm])]
        )

    return fk_and_jac, step_body, step_jit, bimanual_body, bimanual_scan_step
