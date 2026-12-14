"""Per-frame terms of the single-stage direct parkour solver (:mod:`.fast_opt`), on JAX.

:func:`build_context` puts the solver's weights and the robot statics (:class:`~._direct_statics.FastStatics`) on the
device once per optimizer; every compiled kernel reads them from the :class:`KernelContext`.
:func:`make_frame_terms` builds the three per-frame evaluations the kernels are made of:

1. ``eval_obj``: the tracking objective of a frame (contact corners, sole / palm facing, anchors, heading, swing
   clearance, trunk orientation, root, bones, posture, interaction mesh) with exact ``float64`` merit and gradient and
   a ``float32`` Gauss-Newton Hessian from analytical Jacobians;
2. ``eval_sub_at``: the terrain penalty of the swept substep points between two frames (``float32`` planar-exact
   terrain SDF and the terrain edges inside the effector / shin hulls);
3. ``eval_collision``: the hard rows of a frame as an augmented-Lagrangian penalty: the fused terrain SDF of the
   soles, the nearest surface chunks and the shaft capsules, the terrain edges inside the nearest link hulls, the
   motion-gated swept midpoint (and quarter) substeps and the capsule self-collision.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from emr.tasks.parkour._direct_statics import CHUNK_PTS, EDGE_CAP


class KernelContext(SimpleNamespace):
    """Device constants of one :class:`~.fast_opt.DirectParkourOptimizer`, shared by all of its compiled kernels
    (independent of the window length)."""


class FrameTerms(NamedTuple):
    """The per-frame evaluations of :func:`make_frame_terms`."""

    eval_obj: Any
    eval_sub_at: Any
    eval_collision: Any


def build_context(opt: Any) -> KernelContext:
    """The :class:`KernelContext` of an optimizer: weights, robot statics on the device, collision statics in
    ``float32``."""
    import jax.numpy as jnp

    from emr.tasks.parkour.costs import ROOT_SCALE
    from emr.tasks.parkour.interaction_mesh import BONE_VERTEX_PAIRS

    robot = opt.robot
    st = opt.st
    sc = opt.engine.solver.sc
    spec = opt.engine.config.solver
    sp = opt.spec
    w = opt._weights()
    w_s2 = {k: float(getattr(opt.engine.config.weights, k)) for k in opt.engine.config.weights.__dataclass_fields__}
    margin = float(spec.margin)
    edge_margin = float(spec.edge_margin)
    self_gain = float(sp.self_gain)
    nv, nu = opt.nv, opt.nu
    m_obj = len(st.obj_joints)
    m_col = len(st.col_joints)
    m_sub = len(st.sub_col_joints)

    kp_j = jnp.asarray(st.kp_joint)
    kp_off = jnp.asarray(st.kp_off)
    eff_j = jnp.asarray(st.eff_joint)
    eff_is_foot = jnp.asarray(st.eff_is_foot)
    eff_post = jnp.asarray(st.eff_posture)
    obj_j = jnp.asarray(st.obj_joints)
    eff_slot = jnp.asarray(st.eff_slot)
    pel_slot, tor_slot, root_slot = int(st.pelvis_slot), int(st.torso_slot), int(st.root_slot)
    pel_j, tor_j = int(st.pelvis_joint), int(st.torso_joint)
    q_rest = jnp.asarray(st.q_rest)
    nq_fb, nv_fb = int(st.nq_fb), int(st.nv_fb)
    idx_act = jnp.arange(nv_fb, nv)
    bone_p0 = jnp.asarray(BONE_VERTEX_PAIRS[:, 0])
    bone_p1 = jnp.asarray(BONE_VERTEX_PAIRS[:, 1])
    q_lo_j = jnp.asarray(opt.q_lo_true)
    q_hi_j = jnp.asarray(opt.q_hi_true)
    q_lo_alm = jnp.asarray(opt.q_lo)
    q_hi_alm = jnp.asarray(opt.q_hi)
    v_lim = jnp.asarray(opt.v_max / opt.fps)
    dof_scale = jnp.asarray(opt.dof_scale)
    acc_cap = jnp.asarray(opt.acc_cap)
    acc_w = float(sp.acc if opt.use_jerk else sp.acc * 1.6)
    jerk_w = float(sp.jerk)
    cap_w = float(sp.cap)
    lam_max = float(sp.lam_max)
    damping = float(opt.engine.config.weights.damping)
    hand_slip_w = jnp.array([1.0, 1.0, float(sp.hand_slip), float(sp.hand_slip)], dtype=jnp.float64)
    eye_nv64 = jnp.eye(nv, dtype=jnp.float64)
    eye_nv32 = jnp.eye(nv, dtype=jnp.float32)
    diag_idx = jnp.concatenate([jnp.arange(3), jnp.arange(6, nv)])
    diag_sc = jnp.ones(int(diag_idx.shape[0]), dtype=jnp.float64).at[:3].set(ROOT_SCALE)
    diag_sc2 = diag_sc * diag_sc
    a_idx = jnp.arange(6, 6 + nu)
    idx_nv = jnp.arange(nv)

    # Collision statics on device (float32 for high-throughput AVX2 SDF & contractions)
    col_j = jnp.asarray(st.col_joints)
    sub_col_j = jnp.asarray(st.sub_col_joints)
    ch_j = jnp.asarray(st.chunk_joint)
    ch_slot = jnp.asarray(st.chunk_col_slot)
    ch_pts32 = jnp.asarray(st.chunk_pts, dtype=jnp.float32)  # [C, 32, 3]
    ch_val = jnp.asarray(st.chunk_valid)
    ch_mar32 = jnp.asarray(st.chunk_margin, dtype=jnp.float32)
    ch_cen32 = jnp.asarray(st.chunk_center, dtype=jnp.float32)
    ch_rad32 = jnp.asarray(st.chunk_radius, dtype=jnp.float32)
    n_chunks = int(ch_j.shape[0])
    # 14 * 32 = 448 pts: 8 effector chunks + 6 free for wrists/knees/thighs/pelvis
    m_near_chunks = min(14, n_chunks)
    n_env = m_near_chunks * CHUNK_PTS

    sub_j = jnp.asarray(st.sub_joint)
    sub_slot = jnp.asarray(st.sub_slot)
    sub_pts32 = jnp.asarray(st.sub_pts, dtype=jnp.float32)
    sub_mar32 = jnp.asarray(st.sub_margin, dtype=jnp.float32)
    has_sub = int(sub_j.shape[0]) > 0

    cap_j = jnp.asarray(st.cap_joint)
    cap_slot = jnp.asarray(st.cap_col_slot)
    cap_pts32 = jnp.asarray(st.cap_pts, dtype=jnp.float32)
    cap_r32 = jnp.asarray(st.cap_r, dtype=jnp.float32)
    n_cap = int(cap_j.shape[0])
    fused_radii32 = (
        jnp.concatenate([jnp.zeros(8 + n_env, dtype=jnp.float32), cap_r32])
        if n_cap > 0
        else jnp.zeros(8 + n_env, dtype=jnp.float32)
    )
    cap_mar32 = cap_r32 + jnp.float32(margin)

    hull_j = jnp.asarray(st.hull_joint)
    hull_slot = jnp.asarray(st.hull_col_slot)
    hull_n32 = jnp.asarray(st.hull_n, dtype=jnp.float32)
    hull_d32 = jnp.asarray(st.hull_d, dtype=jnp.float32)
    hull_c32 = jnp.asarray(st.hull_c, dtype=jnp.float32)
    hull_r32 = jnp.asarray(st.hull_r, dtype=jnp.float32)
    eh_idx = jnp.asarray(st.eff_hull_idx)
    eh_j = hull_j[eh_idx]
    n_eh = int(eh_j.shape[0])
    eh_sub_slot = jnp.asarray(st.eff_sub_slot)
    eh_n32 = hull_n32[eh_idx]
    eh_d32 = hull_d32[eh_idx]
    eh_c32 = hull_c32[eh_idx]
    eh_r32 = hull_r32[eh_idx]

    foot_cslot = jnp.asarray(st.foot_col_slot)
    foot_j_rep = jnp.repeat(eff_j[:2], 4)
    foot_slot_rep = jnp.repeat(foot_cslot, 4)
    sc_k = min(10, int(np.asarray(sc.pairs).shape[0])) if sc is not None else 0
    # Uniform physical self-collision target (~3 mm actual clearance): zero-shift pairs get +2 mm so
    # no pair sits on the 0 mm razor edge, while 2 mm-shift pairs stay at sp.cushion (1 mm) without over-repulsion.
    sc_target = (
        jnp.float64(sp.cushion)
        + jnp.maximum(jnp.float64(0.0012) - jnp.asarray(opt.engine.sc_caps_shift, dtype=jnp.float64), 0.0)
        if sc is not None
        else jnp.float64(sp.cushion)
    )
    w_mesh = float(w["mesh"])
    use_jerk = opt.use_jerk
    bw = opt.bw
    return KernelContext(
        robot=robot,
        st=st,
        sc=sc,
        spec=spec,
        sp=sp,
        w=w,
        w_s2=w_s2,
        margin=margin,
        edge_margin=edge_margin,
        self_gain=self_gain,
        nv=nv,
        nu=nu,
        m_obj=m_obj,
        m_col=m_col,
        m_sub=m_sub,
        kp_j=kp_j,
        kp_off=kp_off,
        eff_j=eff_j,
        eff_is_foot=eff_is_foot,
        eff_post=eff_post,
        obj_j=obj_j,
        eff_slot=eff_slot,
        pel_slot=pel_slot,
        tor_slot=tor_slot,
        root_slot=root_slot,
        pel_j=pel_j,
        tor_j=tor_j,
        q_rest=q_rest,
        nq_fb=nq_fb,
        nv_fb=nv_fb,
        idx_act=idx_act,
        bone_p0=bone_p0,
        bone_p1=bone_p1,
        q_lo_j=q_lo_j,
        q_hi_j=q_hi_j,
        q_lo_alm=q_lo_alm,
        q_hi_alm=q_hi_alm,
        v_lim=v_lim,
        dof_scale=dof_scale,
        acc_cap=acc_cap,
        acc_w=acc_w,
        jerk_w=jerk_w,
        cap_w=cap_w,
        lam_max=lam_max,
        damping=damping,
        hand_slip_w=hand_slip_w,
        eye_nv64=eye_nv64,
        eye_nv32=eye_nv32,
        diag_idx=diag_idx,
        diag_sc=diag_sc,
        diag_sc2=diag_sc2,
        a_idx=a_idx,
        idx_nv=idx_nv,
        col_j=col_j,
        sub_col_j=sub_col_j,
        ch_j=ch_j,
        ch_slot=ch_slot,
        ch_pts32=ch_pts32,
        ch_val=ch_val,
        ch_mar32=ch_mar32,
        ch_cen32=ch_cen32,
        ch_rad32=ch_rad32,
        n_chunks=n_chunks,
        m_near_chunks=m_near_chunks,
        n_env=n_env,
        sub_j=sub_j,
        sub_slot=sub_slot,
        sub_pts32=sub_pts32,
        sub_mar32=sub_mar32,
        has_sub=has_sub,
        cap_j=cap_j,
        cap_slot=cap_slot,
        cap_pts32=cap_pts32,
        cap_r32=cap_r32,
        n_cap=n_cap,
        fused_radii32=fused_radii32,
        cap_mar32=cap_mar32,
        hull_j=hull_j,
        hull_slot=hull_slot,
        hull_n32=hull_n32,
        hull_d32=hull_d32,
        hull_c32=hull_c32,
        hull_r32=hull_r32,
        eh_idx=eh_idx,
        eh_j=eh_j,
        n_eh=n_eh,
        eh_sub_slot=eh_sub_slot,
        eh_n32=eh_n32,
        eh_d32=eh_d32,
        eh_c32=eh_c32,
        eh_r32=eh_r32,
        foot_cslot=foot_cslot,
        foot_j_rep=foot_j_rep,
        foot_slot_rep=foot_slot_rep,
        sc_k=sc_k,
        sc_target=sc_target,
        w_mesh=w_mesh,
        use_jerk=use_jerk,
        bw=bw,
    )


def _wrench_gn_f32(
    j_slots: Any,
    m_slots: int,
    nv: int,
    rho: Any,
    terms: tuple[tuple[Any, Any, Any, Any], ...],
) -> tuple[Any, Any]:
    """Assemble ``float32`` link-wrench Gauss-Newton ``(H, g)`` in ``float64`` from ``(slots, r_off, grad, viol)``."""
    import jax.numpy as jnp

    tau = jnp.zeros((m_slots, 6), dtype=jnp.float32)
    k6 = jnp.zeros((m_slots, 6, 6), dtype=jnp.float32)
    rho32 = jnp.asarray(rho, dtype=jnp.float32)
    for slots, r_off, n_g, v in terms:
        act = (v > jnp.float32(0.0)).astype(jnp.float32) * rho32
        mu = rho32 * v
        u = jnp.concatenate([n_g, jnp.cross(r_off, n_g)], axis=-1)
        tau = tau.at[slots].add(-(mu[:, None] * u))
        k6 = k6.at[slots].add(act[:, None, None] * (u[:, :, None] * u[:, None, :]))
    j_2d = j_slots.reshape(m_slots * 6, nv)
    kj = jnp.einsum("jab,jbw->jaw", k6, j_slots).reshape(m_slots * 6, nv)
    return (j_2d.T @ kj).astype(jnp.float64), (j_2d.T @ tau.reshape(m_slots * 6)).astype(jnp.float64)


def _eval_obj_residuals(
    c: KernelContext,
    q: Any,
    fr: Any,
    root_boost: float,
    contact_scale: float,
    s2_anchors: bool,
    hand_tight: Any,
) -> dict[str, Any]:
    """Evaluate all per-frame tracking objective residuals, weights, scalar cost ``f_val`` and tracker vector."""
    import jax.numpy as jnp

    from emr.tasks.parkour import costs

    w, w_s2, eff_is_foot = c.w, c.w_s2, c.eff_is_foot
    tfs = c.robot.joint_to_world_transforms(q)
    te = tfs[c.eff_j]
    rot, org = te[:, :3, :3], te[:, :3, 3]
    r_corners = jnp.einsum("eab,ekb->eka", rot, fr["eff_corners"])
    corners = org[:, None, :] + r_corners
    r_center = jnp.einsum("eab,eb->ea", rot, fr["eff_center"])
    center = org + r_center
    n, y = fr["normal"], fr["point"]
    sc_w = fr["scale"] * contact_scale
    env_n, env_t, env_f = fr["env_n"], fr["env_t"], fr["env_f"]

    r_kp = jnp.einsum("pab,pb->pa", tfs[c.kp_j, :3, :3], c.kp_off)
    body = tfs[c.kp_j, :3, 3] + r_kp
    f_w = jnp.einsum("eab,eb->ea", rot, fr["eff_forward"])

    ht = jnp.asarray(hand_tight, dtype=q.dtype)
    w_cn = w_s2["contact_normal"] if s2_anchors else w["contact_normal"]
    w_hn = w_s2["hand_normal"] if s2_anchors else (w["hand_normal"] * (1.0 + 0.6 * ht))
    w_c = jnp.where(eff_is_foot, w_cn, w_hn)
    w_n = (w["approach"] * env_n + (w_c - w["approach"]) * env_n**4) * sc_w
    dn = jnp.einsum("eka,ea->ek", corners - y[:, None, :], n) - c.margin - fr["corner_height"]
    wt_dn = w_n[:, None] * (fr["mask"] ** 2)

    a_w = jnp.einsum("eab,eb->ea", rot, fr["eff_normal"])
    b_v = -fr["sole_normal"]
    cr = jnp.cross(a_w, b_v)
    sn2 = jnp.sum(cr * cr, axis=-1) + 1e-12
    sn = jnp.sqrt(sn2)
    dot_ab = jnp.sum(a_w * b_v, axis=-1)
    ang = jnp.arctan2(sn, dot_ab)
    k_fac = ang / sn
    f_vec = k_fac[:, None] * cr
    w_hf_base = w.get("hand_facing", w["facing"])
    w_hf_eff = w_hf_base if s2_anchors else (w_hf_base * (1.0 + 1.0 * ht))
    w_f = jnp.where(eff_is_foot, w["facing"], w_hf_eff) * env_f * sc_w * (fr["flat"] ** 2)

    t1 = fr["heading"]
    t2 = jnp.cross(n, t1)
    d_anc = center - y
    dt1 = jnp.sum(d_anc * t1, axis=-1)
    dt2 = jnp.sum(d_anc * t2, axis=-1)
    if s2_anchors:
        w_t = jnp.where(eff_is_foot, w_s2["contact_tangent"], w_s2["hand_tangent"]) * env_t * sc_w
        norm_dt = jnp.sqrt(dt1 * dt1 + dt2 * dt2 + 1e-12)
        far = jnp.zeros(4, dtype=q.dtype)
        w_bar = jnp.zeros(4, dtype=q.dtype)
    else:
        # Only boost feet in Stage 0/1 (ht > 0.3); keep feet on exact V6 TrajOptSpec in Stage 2 (ht <= 0.3)
        ft_t = jnp.maximum((ht - 0.3) / 0.7, 0.0)
        w_ht_eff = w["hand_tangent"] + ht * (w_s2["hand_tangent"] * 2.0 - w["hand_tangent"])
        w_ct_eff = w["contact_tangent"] + ft_t * (w_s2["contact_tangent"] * 0.5 - w["contact_tangent"])
        w_t = jnp.where(eff_is_foot, w_ct_eff, w_ht_eff) * env_t * sc_w
        free_h = w.get("hand_anchor_free", w["anchor_free"]) * (1.0 - ht)
        free = jnp.where(eff_is_foot, w["anchor_free"], free_h)
        norm_dt = jnp.sqrt(dt1 * dt1 + dt2 * dt2 + 1e-12)
        far = jnp.maximum(norm_dt - free, 0.0)
        w_bar = w["anchor_barrier"] * env_t * sc_w * (norm_dt > free).astype(q.dtype)

    tlat = jnp.cross(n, t1)
    ft_t_y = jnp.maximum((ht - 0.3) / 0.7, 0.0)
    w_cy = (
        w_s2["contact_yaw"] if s2_anchors else (w["contact_yaw"] + ft_t_y * (w_s2["contact_yaw"] - w["contact_yaw"]))
    )
    w_y = jnp.maximum(w["heading_prior"] * env_f + (w_cy - w["heading_prior"]) * fr["env_y"], 0.0)
    w_y = w_y * jnp.where(eff_is_foot, 1.0, 0.3 + 0.3 * ht) * sc_w * (fr["flat"] ** 2)
    res_h = jnp.stack([jnp.sum(f_w * t1, axis=-1) - 1.0, jnp.sum(f_w * tlat, axis=-1)], axis=-1)

    low = jnp.maximum(fr["swing_floor"][:, None] - corners[:2, :, 2], 0.0)
    wt_sw = (w["swing_clear"] * fr["swing_w"])[:, None] * (fr["swing_floor"][:, None] > corners[:2, :, 2]).astype(
        q.dtype
    )

    tw = fr["trunk_w"]
    r_pel = tfs[c.pel_j, :3, :3]
    r_tor = tfs[c.tor_j, :3, :3]
    phi_pel = costs.so3_log(fr["pelvis_rot"].T @ r_pel)
    phi_tor = costs.so3_log(fr["torso_rot"].T @ r_tor)
    d_root = body[0] - fr["root"]
    w_rt = fr["root_w"] * root_boost
    w_pel = w["pelvis_rot"] * tw * (1.0 + 0.1 * (root_boost - 1.0))

    diff_b = body[c.bone_p1] - body[c.bone_p0]
    bone_len2 = jnp.sum(diff_b * diff_b, axis=-1, keepdims=True) + 1e-12
    bone_len = jnp.sqrt(bone_len2)
    u_b = diff_b / bone_len
    res_b = u_b - fr["bone_dir"]
    wb = w["bone"] * fr["bone_w"]

    qa = q[c.nq_fb :]
    air = c.eff_post @ (1.0 - fr["act"])
    w_post = (w["posture"] * air + w["posture_all"]) * fr["post_w"]
    dq_rest = qa - c.q_rest

    ab = fr["A"] @ body
    f_val = (
        0.5 * jnp.sum(wt_dn * dn * dn)
        + 0.5 * jnp.sum(w_f[:, None] * f_vec * f_vec)
        + 0.5 * jnp.sum(w_t * (dt1 * dt1 + dt2 * dt2))
        + 0.5 * jnp.sum(w_bar * far * far)
        + 0.5 * jnp.sum(w_y[:, None] * res_h * res_h)
        + 0.5 * jnp.sum(wt_sw * low * low)
        + 0.5 * w_pel * jnp.sum(phi_pel * phi_pel)
        + 0.5 * (w["torso_rot"] * tw) * jnp.sum(phi_tor * phi_tor)
        + 0.5 * w_rt * jnp.sum(d_root * d_root)
        + 0.5 * jnp.sum(wb[:, None] * res_b * res_b)
        + 0.5 * jnp.sum(w_post * dq_rest * dq_rest)
        + c.w_mesh * (jnp.sum(body * (ab + 2.0 * fr["C"])) + fr["K"])
    )

    r_cen_avg = jnp.einsum("eab,eb->ea", rot, jnp.mean(fr["eff_corners"], axis=1))
    cen_avg = org + r_cen_avg
    trk = jnp.concatenate([cen_avg.reshape(-1), f_w.reshape(-1), body[0]])
    return {
        "tfs": tfs,
        "f_val": f_val,
        "trk": trk,
        "r_corners": r_corners,
        "r_center": r_center,
        "r_kp": r_kp,
        "r_cen_avg": r_cen_avg,
        "n": n,
        "dn": dn,
        "wt_dn": wt_dn,
        "a_w": a_w,
        "b_v": b_v,
        "cr": cr,
        "sn2": sn2,
        "sn": sn,
        "dot_ab": dot_ab,
        "ang": ang,
        "k_fac": k_fac,
        "f_vec": f_vec,
        "w_f": w_f,
        "t1": t1,
        "t2": t2,
        "dt1": dt1,
        "dt2": dt2,
        "w_t": w_t,
        "norm_dt": norm_dt,
        "far": far,
        "w_bar": w_bar,
        "tlat": tlat,
        "f_w": f_w,
        "res_h": res_h,
        "w_y": w_y,
        "low": low,
        "wt_sw": wt_sw,
        "tw": tw,
        "r_pel": r_pel,
        "r_tor": r_tor,
        "phi_pel": phi_pel,
        "phi_tor": phi_tor,
        "w_pel": w_pel,
        "d_root": d_root,
        "w_rt": w_rt,
        "bone_len": bone_len,
        "u_b": u_b,
        "res_b": res_b,
        "wb": wb,
        "w_post": w_post,
        "dq_rest": dq_rest,
        "ab": ab,
    }


def _linearize_obj(c: KernelContext, st: dict[str, Any], fr: Any) -> tuple[Any, ...]:
    """Build analytical ``float64`` objective gradient, ``float32`` sgemm Gauss-Newton Hessian and tracker Jacobian."""
    import jax.numpy as jnp
    from frax.utils.spatial_utils import point_jacobians

    from emr.tasks.parkour import costs

    tfs = st["tfs"]
    jv, jw = c.robot._joint_jacobians(tfs)
    tau = jnp.zeros((c.m_obj, 6))
    k6_obj = jnp.zeros((c.m_obj, 6, 6))

    def add_pt(slots: Any, r_off: Any, vec: Any, res: Any, wt: Any) -> None:
        nonlocal tau, k6_obj
        u = jnp.concatenate([vec, jnp.cross(r_off, vec)], axis=-1)
        tau = tau.at[slots].add((wt * res)[..., None] * u)
        k6_obj = k6_obj.at[slots].add(wt[..., None, None] * (u[..., :, None] * u[..., None, :]))

    def add_rot(slots: Any, rot_jac: Any, res: Any, wt: Any) -> None:
        nonlocal tau, k6_obj
        tau = tau.at[slots, 3:6].add(jnp.einsum("...ma,...m->...a", rot_jac, wt[..., None] * res))
        k6_obj = k6_obj.at[slots, 3:6, 3:6].add(
            jnp.einsum("...ma,...mb->...ab", rot_jac, wt[..., None, None] * rot_jac)
        )

    eff_slot = c.eff_slot
    add_pt(
        jnp.repeat(eff_slot, 4),
        st["r_corners"].reshape(-1, 3),
        jnp.repeat(st["n"], 4, axis=0),
        st["dn"].reshape(-1),
        st["wt_dn"].reshape(-1),
    )

    sn, sn2, dot_ab, b_v, cr = st["sn"], st["sn2"], st["dot_ab"], st["b_v"], st["cr"]
    d_sn = jnp.cross(b_v, cr) / sn[:, None]
    d_ang = (dot_ab[:, None] * d_sn - sn[:, None] * b_v) / (sn2 + dot_ab * dot_ab)[:, None]
    d_k = (d_ang * sn[:, None] - st["ang"][:, None] * d_sn) / sn2[:, None]
    axis_jac = -st["k_fac"][:, None, None] * costs._skew(b_v) + cr[:, :, None] * d_k[:, None, :]
    facing_rot_jac = -jnp.einsum("eab,ebc->eac", axis_jac, costs._skew(st["a_w"]))
    add_rot(eff_slot, facing_rot_jac, st["f_vec"], st["w_f"])

    r_center, t1, t2, dt1, dt2 = st["r_center"], st["t1"], st["t2"], st["dt1"], st["dt2"]
    add_pt(eff_slot, r_center, t1, dt1, st["w_t"])
    add_pt(eff_slot, r_center, t2, dt2, st["w_t"])
    u_bar = (dt1[:, None] * t1 + dt2[:, None] * t2) / st["norm_dt"][:, None]
    add_pt(eff_slot, r_center, u_bar, st["far"], st["w_bar"])

    f_w = st["f_w"]
    heading_rot_jac = jnp.stack([jnp.cross(f_w, t1), jnp.cross(f_w, st["tlat"])], axis=1)
    add_rot(eff_slot, heading_rot_jac, st["res_h"], st["w_y"])

    ez_neg = jnp.broadcast_to(jnp.array([0.0, 0.0, -1.0]), (8, 3))
    add_pt(
        jnp.repeat(eff_slot[:2], 4),
        st["r_corners"][:2].reshape(-1, 3),
        ez_neg,
        st["low"].reshape(-1),
        st["wt_sw"].reshape(-1),
    )

    add_rot(c.pel_slot, costs.so3_right_jac_inv(st["phi_pel"]) @ st["r_pel"].T, st["phi_pel"], st["w_pel"])
    add_rot(
        c.tor_slot,
        costs.so3_right_jac_inv(st["phi_tor"]) @ st["r_tor"].T,
        st["phi_tor"],
        c.w["torso_rot"] * st["tw"],
    )
    add_pt(
        jnp.full(3, c.root_slot),
        jnp.broadcast_to(st["r_kp"][0], (3, 3)),
        jnp.eye(3),
        st["d_root"],
        jnp.full(3, st["w_rt"]),
    )

    # Float64 gradients; float32 sgemm for Hessian contractions (~1.6x faster on AVX2)
    m_obj, nv, w_mesh = c.m_obj, c.nv, c.w_mesh
    j_obj = jnp.concatenate([jv[c.obj_j], jw[c.obj_j]], axis=1)
    j_obj_2d = j_obj.reshape(m_obj * 6, nv)
    g_tot = j_obj_2d.T @ tau.reshape(m_obj * 6)
    j_obj32 = j_obj.astype(jnp.float32)
    kj_obj32 = jnp.einsum("jab,jbw->jaw", k6_obj.astype(jnp.float32), j_obj32).reshape(m_obj * 6, nv)
    h32 = j_obj32.reshape(m_obj * 6, nv).T @ kj_obj32

    j_body = point_jacobians(jv[c.kp_j], jw[c.kp_j], st["r_kp"])
    j_body_2d = j_body.reshape(63, nv)
    g_tot = g_tot + (2.0 * w_mesh) * (j_body_2d.T @ (st["ab"] + fr["C"]).reshape(63))
    j_body32 = j_body.astype(jnp.float32)
    aj_body32 = jnp.einsum("kl,lam->kam", fr["A"].astype(jnp.float32), j_body32).reshape(63, nv)
    h32 = h32 + jnp.float32(2.0 * w_mesh) * (j_body32.reshape(63, nv).T @ aj_body32)

    dj_bone = j_body[c.bone_p1] - j_body[c.bone_p0]
    u_b = st["u_b"]
    proj_b = (dj_bone - u_b[:, :, None] * jnp.einsum("ma,mav->mv", u_b, dj_bone)[:, None, :]) / st["bone_len"][
        :, :, None
    ]
    proj_2d = proj_b.reshape(36, nv)
    wb_3 = jnp.repeat(st["wb"], 3)
    g_tot = g_tot + proj_2d.T @ (wb_3 * st["res_b"].reshape(36))
    proj32 = proj_2d.astype(jnp.float32)
    h32 = h32 + proj32.T @ (wb_3.astype(jnp.float32)[:, None] * proj32)

    h_tot = h32.astype(jnp.float64)
    g_tot = g_tot.at[c.idx_act].add(st["w_post"] * st["dq_rest"])
    h_tot = h_tot.at[c.idx_act, c.idx_act].add(st["w_post"])

    j_cen = point_jacobians(jv[c.eff_j], jw[c.eff_j], st["r_cen_avg"]).reshape(12, nv)
    j_fwd = -jnp.einsum("eab,ebv->eav", costs._skew(f_w), jw[c.eff_j]).reshape(12, nv)
    j_trk = jnp.concatenate([j_cen, j_fwd, j_body[0]], axis=0)
    return tfs, jv, jw, st["f_val"], h_tot, g_tot, st["trk"], j_trk


def _make_eval_obj(c: KernelContext) -> Any:
    """Build per-frame tracking objective evaluator (merit-only or merit + Gauss-Newton linearisation)."""

    def eval_obj(
        q: Any,
        fr: Any,
        linear: bool,
        root_boost: float = 1.0,
        contact_scale: float = 1.0,
        s2_anchors: bool = False,
        hand_tight: Any = 0.0,
    ) -> Any:
        st = _eval_obj_residuals(c, q, fr, root_boost, contact_scale, s2_anchors, hand_tight)
        if not linear:
            return st["tfs"], st["f_val"], st["trk"]
        return _linearize_obj(c, st, fr)

    return eval_obj


def _make_eval_sub_at(c: KernelContext) -> Any:
    """Build swept-substep terrain SDF and effector/shin edge-hull penalty evaluator."""
    import jax
    import jax.numpy as jnp

    from emr.geometry.terrain import hybrid_terrain_sdf
    from emr.tasks.parkour import costs

    k_se = 8

    def eval_sub_at(
        q: Any,
        qp: Any,
        s_frac: float,
        edge_pts32: Any,
        edge_ok: Any,
        cush32: Any,
        terr: Any,
        rho: Any,
        linear: bool,
    ) -> tuple[Any, Any, Any, Any, Any]:
        h32, m32, is_planar, hf_max1, _, _ = terr
        qm = costs.interpolate_q(qp, q, s_frac)
        tfs_m = c.robot.joint_to_world_transforms(qm)
        tfs_m32 = tfs_m.astype(jnp.float32)
        r_m = jnp.einsum("pab,pb->pa", tfs_m32[c.sub_j, :3, :3], c.sub_pts32)
        p_m = tfs_m32[c.sub_j, :3, 3] + r_m
        phi_m, g_m = hybrid_terrain_sdf(p_m, h32, m32, is_planar, hf_max1, k_exact=64, reach=0.04, exact_window=0)
        c_m = phi_m - c.sub_mar32
        viol_m = jnp.maximum(cush32 - c_m, jnp.float32(0.0))

        n_rows = c.n_eh * k_se
        empty_e = (
            jnp.ones(n_rows, dtype=jnp.float32),
            jnp.zeros((n_rows, 3), dtype=jnp.float32),
            jnp.zeros((n_rows, 3), dtype=jnp.float32),
        )

        def sub_edges(_: None) -> tuple[Any, Any, Any]:
            the = tfs_m32[c.eh_j]
            cwe = the[:, :3, 3] + jnp.einsum("eab,eb->ea", the[:, :3, :3], c.eh_c32)
            de = edge_pts32[None, :, :] - cwe[:, None, :]
            d2e = jnp.sum(de * de, axis=-1) - (c.eh_r32[:, None] + jnp.float32(0.015)) ** 2
            d2e = jnp.where(edge_ok[None, :], d2e, jnp.float32(1e6))
            neg_d2, ei = jax.lax.top_k(-d2e, k_se)
            ec = (-neg_d2) < jnp.float32(0.0)

            def eval_sub_planes(_: None) -> tuple[Any, Any, Any]:
                pe = edge_pts32[ei]  # [n_eh, k_se, 3]
                loce = jnp.einsum("eba,erb->era", the[:, :3, :3], pe - the[:, None, :3, 3])
                sde = jnp.einsum("era,eka->erk", loce, c.eh_n32) - c.eh_d32[:, None, :]
                ke = jnp.argmax(sde, axis=-1)
                se = jnp.take_along_axis(sde, ke[:, :, None], axis=-1)[:, :, 0]
                c_me = jnp.where(ec, se - jnp.float32(c.edge_margin), jnp.float32(1.0)).reshape(-1)
                nle = jnp.take_along_axis(c.eh_n32, ke[:, :, None], axis=1)
                nwe = jnp.einsum("eab,erb->era", the[:, :3, :3], nle).reshape(-1, 3)
                r_me = (pe - the[:, None, :3, 3]).reshape(-1, 3)
                return c_me, -nwe, r_me

            return jax.lax.cond(jnp.any(ec), eval_sub_planes, lambda _: empty_e, None)

        c_me, g_me, r_me = jax.lax.cond(jnp.any(edge_ok), sub_edges, lambda _: empty_e, None)
        viol_me = jnp.maximum(cush32 - c_me, jnp.float32(0.0))
        v_f64 = viol_m.astype(jnp.float64)
        ve_f64 = viol_me.astype(jnp.float64)
        f_s = 0.5 * rho * (jnp.sum(v_f64 * v_f64) + jnp.sum(ve_f64 * ve_f64))
        c_smin = jnp.minimum(jnp.min(c_m), jnp.min(c_me)).astype(jnp.float64)
        if not linear:
            return f_s, c_smin, None, None, None

        def build_s(_: None) -> tuple[Any, Any]:
            jv_m, jw_m = c.robot._joint_jacobians(tfs_m)
            j_sub = jnp.concatenate([jv_m[c.sub_col_j], jw_m[c.sub_col_j]], axis=1).astype(jnp.float32)
            return _wrench_gn_f32(
                j_sub,
                c.m_sub,
                c.nv,
                rho,
                ((c.sub_slot, r_m, g_m, viol_m), (jnp.repeat(c.eh_sub_slot, k_se), r_me, g_me, viol_me)),
            )

        h_raw, g_raw = jax.lax.cond(
            jnp.any(viol_m > jnp.float32(0.0)) | jnp.any(viol_me > jnp.float32(0.0)),
            build_s,
            lambda _: (jnp.zeros((c.nv, c.nv), dtype=jnp.float64), jnp.zeros(c.nv)),
            None,
        )
        return f_s, c_smin, h_raw, g_raw, None

    return eval_sub_at


def _eval_terrain_points(
    c: KernelContext,
    tfs32: Any,
    fr: Any,
    h32: Any,
    m32: Any,
    is_planar: Any,
    hf_max2: Any,
    hf_max_sph: Any,
    cush32: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Evaluate fused ``float32`` terrain SDF on sole corners, top-K nearest envelope chunks and shaft capsules."""
    import jax
    import jax.numpy as jnp

    from emr.geometry.terrain import hybrid_terrain_sdf

    nx_i, ny_i = m32[3].astype(jnp.int32), m32[4].astype(jnp.int32)
    dx32 = m32[2]

    r_sole = jnp.einsum(
        "eab,ekb->eka", tfs32[c.eff_j[:2], :3, :3], fr["eff_corners"][:2].astype(jnp.float32)
    ).reshape(-1, 3)
    p_sole = tfs32[c.foot_j_rep, :3, 3] + r_sole

    tc = tfs32[c.ch_j]
    cw_ch = tc[:, :3, 3] + jnp.einsum("cab,cb->ca", tc[:, :3, :3], c.ch_cen32)
    f_ch = (cw_ch[:, :2] - m32[:2]) / dx32
    fx_ch = jnp.clip(f_ch[:, 0], jnp.float32(0.0), (nx_i - 1).astype(jnp.float32))
    fy_ch = jnp.clip(f_ch[:, 1], jnp.float32(0.0), (ny_i - 1).astype(jnp.float32))
    ix_ch = jnp.clip(jnp.floor(fx_ch).astype(jnp.int32), 0, nx_i - 2)
    iy_ch = jnp.clip(jnp.floor(fy_ch).astype(jnp.int32), 0, ny_i - 2)
    # Clearance-key chunk ranking: use true surface height + radius-appropriate max height so
    # leg links standing on the floor beside a tall wall never starve wrist_pitch / pelvis chunks!
    h_ch = h32[ix_ch, iy_ch]
    top_ch = jnp.where(c.ch_rad32 <= jnp.float32(0.085), hf_max2[ix_ch, iy_ch], hf_max_sph[ix_ch, iy_ch])
    z_lo = cw_ch[:, 2] - c.ch_rad32
    d_ch = jnp.where(
        z_lo < h_ch,
        z_lo - h_ch,
        jnp.where(z_lo < top_ch, jnp.minimum(z_lo - h_ch, jnp.float32(0.06)), z_lo - top_ch),
    )
    _, sel_ch = jax.lax.top_k(-d_ch, c.m_near_chunks)
    ts_ch = tfs32[c.ch_j[sel_ch]]
    r_env = jnp.einsum("mab,mpb->mpa", ts_ch[:, :3, :3], c.ch_pts32[sel_ch])
    p_env = (ts_ch[:, None, :3, 3] + r_env).reshape(-1, 3)
    r_env_f = r_env.reshape(-1, 3)
    v_env = c.ch_val[sel_ch].reshape(-1)
    mar_env = jnp.repeat(c.ch_mar32[sel_ch], CHUNK_PTS)
    slot_env = jnp.repeat(c.ch_slot[sel_ch], CHUNK_PTS)

    if c.n_cap > 0:
        r_cap = jnp.einsum("pab,pb->pa", tfs32[c.cap_j, :3, :3], c.cap_pts32)
        p_cap = tfs32[c.cap_j, :3, 3] + r_cap
        p_all = jnp.concatenate([p_sole, p_env, p_cap], axis=0)
        r_all = jnp.concatenate([r_sole, r_env_f, r_cap], axis=0)
        slot_all = jnp.concatenate([c.foot_slot_rep, slot_env, c.cap_slot], axis=0)
        mar_all = jnp.concatenate([jnp.full(8, c.margin, dtype=jnp.float32), mar_env, c.cap_mar32], axis=0)
        val_all = jnp.concatenate([jnp.ones(8, dtype=bool), v_env, jnp.ones(c.n_cap, dtype=bool)], axis=0)
    else:
        p_all = jnp.concatenate([p_sole, p_env], axis=0)
        r_all = jnp.concatenate([r_sole, r_env_f], axis=0)
        slot_all = jnp.concatenate([c.foot_slot_rep, slot_env], axis=0)
        mar_all = jnp.concatenate([jnp.full(8, c.margin, dtype=jnp.float32), mar_env], axis=0)
        val_all = jnp.concatenate([jnp.ones(8, dtype=bool), v_env], axis=0)

    phi_all, grad_all = hybrid_terrain_sdf(
        p_all, h32, m32, is_planar, hf_max2, k_exact=80, reach=0.04, exact_window=0, radii=c.fused_radii32
    )
    c_all = jnp.where(val_all, phi_all - mar_all, jnp.float32(1.0))
    viol_all = jnp.maximum(cush32 - c_all, jnp.float32(0.0))
    return c_all, viol_all, grad_all, r_all, slot_all


def _eval_hull_edges(
    c: KernelContext,
    tfs32: Any,
    edge_pts32: Any,
    edge_ok: Any,
    cush32: Any,
) -> tuple[Any, Any, Any, Any, Any]:
    """Evaluate sphere-culled terrain edges against the top-10 nearest link convex hulls."""
    import jax
    import jax.numpy as jnp

    k_ehulls = min(10, int(c.hull_j.shape[0]))
    k_epts = 4
    n_erows = k_ehulls * k_epts

    def check_edges(_unused: None) -> tuple[Any, Any, Any, Any]:
        th = tfs32[c.hull_j]
        cw_h = th[:, :3, 3] + jnp.einsum("lab,lb->la", th[:, :3, :3], c.hull_c32)
        diff_e = edge_pts32[None, :, :] - cw_h[:, None, :]
        rad_pad = c.hull_r32[:, None] + jnp.float32(0.015)
        d2_raw = jnp.sum(diff_e * diff_e, axis=-1)
        d2_raw = jnp.where(edge_ok[None, :], d2_raw, jnp.float32(1e6))
        e0 = jnp.argmin(d2_raw, axis=1)
        d2_0 = jnp.take_along_axis(d2_raw, e0[:, None], axis=1)[:, 0]
        # Linear distance to sphere surface (avoids large-radius torso starving small hand/shin links!)
        d_lin0 = jnp.sqrt(jnp.maximum(d2_0, jnp.float32(0.0))) - rad_pad[:, 0]
        _, top_l = jax.lax.top_k(-d_lin0, k_ehulls)
        d2_sub = d2_raw[top_l]
        r2_sub = rad_pad[top_l, 0] ** 2
        neg_d2, e_idx = jax.lax.top_k(-d2_sub, k_epts)
        e_cand = (-neg_d2) < r2_sub[:, None]
        eslots = jnp.repeat(c.hull_slot[top_l], k_epts)

        def eval_planes(_: None) -> tuple[Any, Any, Any, Any]:
            th_s = th[top_l]
            pts_e = edge_pts32[e_idx]
            loc = jnp.einsum("lba,lrb->lra", th_s[:, :3, :3], pts_e - th_s[:, None, :3, 3])
            sd = jnp.einsum("lra,lka->lrk", loc, c.hull_n32[top_l]) - c.hull_d32[top_l][:, None, :]
            k_best = jnp.argmax(sd, axis=-1)
            s_best = jnp.take_along_axis(sd, k_best[:, :, None], axis=-1)[:, :, 0]
            c_e = jnp.where(e_cand, s_best - jnp.float32(c.edge_margin), jnp.float32(1.0)).reshape(-1)
            n_l = jnp.take_along_axis(c.hull_n32[top_l], k_best[:, :, None], axis=1)
            n_w = jnp.einsum("lab,lrb->lra", th_s[:, :3, :3], n_l).reshape(-1, 3)
            r_e = (pts_e - th_s[:, None, :3, 3]).reshape(-1, 3)
            return c_e, -n_w, r_e, eslots

        return jax.lax.cond(
            jnp.any(e_cand),
            eval_planes,
            lambda _: (
                jnp.ones(n_erows, dtype=jnp.float32),
                jnp.zeros((n_erows, 3), dtype=jnp.float32),
                jnp.zeros((n_erows, 3), dtype=jnp.float32),
                eslots,
            ),
            None,
        )

    c_edge, grad_edge, r_edge, edge_slots = jax.lax.cond(
        jnp.any(edge_ok),
        check_edges,
        lambda _: (
            jnp.ones(n_erows, dtype=jnp.float32),
            jnp.zeros((n_erows, 3), dtype=jnp.float32),
            jnp.zeros((n_erows, 3), dtype=jnp.float32),
            jnp.zeros(n_erows, dtype=jnp.int64),
        ),
        None,
    )
    return c_edge, jnp.maximum(cush32 - c_edge, jnp.float32(0.0)), grad_edge, r_edge, edge_slots


def _eval_swept_substeps(
    c: KernelContext,
    eval_sub_at: Any,
    q: Any,
    qp: Any,
    edge_pts32: Any,
    edge_ok: Any,
    sub_on: Any,
    sub4_on: Any,
    cush32: Any,
    terr: Any,
    rho: Any,
    linear: bool,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Evaluate motion-gated midpoint (``s = 0.5``) and optional quarter (``s = 0.25, 0.75``) swept substeps."""
    import jax
    import jax.numpy as jnp

    nv = c.nv
    z_h64 = jnp.zeros((nv, nv), dtype=jnp.float64)
    h_cur_sub = z_h64
    h_prev_sub = z_h64
    h_cross_sub = z_h64
    g_cur_sub = jnp.zeros(nv)
    g_prev_sub = jnp.zeros(nv)
    f_sub_tot = jnp.float64(0.0)
    c_sub_min = jnp.float64(1.0)

    moving = sub_on & ((jnp.sum((q[:3] - qp[:3]) ** 2) > 0.010**2) | (jnp.max(jnp.abs(q[7:] - qp[7:])) > 0.035))

    def do_mid(_: None) -> tuple[Any, Any, Any, Any]:
        fs, cm, hr, gr, _ = eval_sub_at(q, qp, 0.5, edge_pts32, edge_ok, cush32, terr, rho, linear)
        if not linear:
            return fs, cm, z_h64, jnp.zeros(nv)
        return fs, cm, hr, gr

    fs5, cm5, h5, g5 = jax.lax.cond(
        moving,
        do_mid,
        lambda _: (jnp.float64(0.0), jnp.float64(1.0), z_h64, jnp.zeros(nv)),
        None,
    )
    f_sub_tot = f_sub_tot + fs5
    c_sub_min = jnp.minimum(c_sub_min, cm5)
    if linear:
        h_cur_sub = h_cur_sub + 0.25 * h5
        h_prev_sub = h_prev_sub + 0.25 * h5
        h_cross_sub = h_cross_sub + 0.25 * h5
        g_cur_sub = g_cur_sub + 0.5 * g5
        g_prev_sub = g_prev_sub + 0.5 * g5

    def do_quarters(_: None) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
        f25, c25, h25, g25, _ = eval_sub_at(q, qp, 0.25, edge_pts32, edge_ok, cush32, terr, rho, linear)
        f75, c75, h75, g75, _ = eval_sub_at(q, qp, 0.75, edge_pts32, edge_ok, cush32, terr, rho, linear)
        if not linear:
            return f25 + f75, jnp.minimum(c25, c75), z_h64, z_h64, z_h64, jnp.zeros(nv), jnp.zeros(nv)
        # s=0.25: cur=0.25, prev=0.75 -> cur^2=1/16, prev^2=9/16, cross=3/16
        # s=0.75: cur=0.75, prev=0.25 -> cur^2=9/16, prev^2=1/16, cross=3/16
        return (
            f25 + f75,
            jnp.minimum(c25, c75),
            0.0625 * h25 + 0.5625 * h75,
            0.5625 * h25 + 0.0625 * h75,
            0.1875 * (h25 + h75),
            0.25 * g25 + 0.75 * g75,
            0.75 * g25 + 0.25 * g75,
        )

    fq, cq, hc_q, hp_q, hx_q, gc_q, gp_q = jax.lax.cond(
        sub4_on & moving,
        do_quarters,
        lambda _: (jnp.float64(0.0), jnp.float64(1.0), z_h64, z_h64, z_h64, jnp.zeros(nv), jnp.zeros(nv)),
        None,
    )
    f_sub_tot = f_sub_tot + fq
    c_sub_min = jnp.minimum(c_sub_min, cq)
    if linear:
        h_cur_sub = h_cur_sub + hc_q
        h_prev_sub = h_prev_sub + hp_q
        h_cross_sub = h_cross_sub + hx_q
        g_cur_sub = g_cur_sub + gc_q
        g_prev_sub = g_prev_sub + gp_q
    return f_sub_tot, c_sub_min, h_cur_sub, h_prev_sub, h_cross_sub, g_cur_sub, g_prev_sub


def _make_eval_collision(c: KernelContext, eval_sub_at: Any) -> Any:
    """Build per-frame hard-constraint penalty evaluator (terrain, hull edges, swept substeps, self-collision)."""
    import jax
    import jax.numpy as jnp

    sc, self_gain, nv, sc_k, sc_target = c.sc, c.self_gain, c.nv, c.sc_k, c.sc_target

    def eval_collision(
        tfs: Any,
        jv: Any,
        jw: Any,
        q: Any,
        qp: Any,
        fr: Any,
        sub_on: Any,
        sub4_on: Any,
        cush: Any,
        terr: Any,
        rho: Any,
        linear: bool,
        allow_sub: bool = True,
    ) -> Any:
        h32, m32, is_planar, _, hf_max2, hf_max_sph = terr
        tfs32 = tfs.astype(jnp.float32)
        cush32 = cush.astype(jnp.float32)
        edge_pts32 = fr["edge"][:EDGE_CAP].astype(jnp.float32)
        edge_ok = fr["edge_valid"][:EDGE_CAP]

        c_all, viol_all, grad_all, r_all, slot_all = _eval_terrain_points(
            c, tfs32, fr, h32, m32, is_planar, hf_max2, hf_max_sph, cush32
        )
        c_edge, viol_edge, grad_edge, r_edge, edge_slots = _eval_hull_edges(c, tfs32, edge_pts32, edge_ok, cush32)

        z_h64 = jnp.zeros((nv, nv), dtype=jnp.float64)
        if c.has_sub and allow_sub:
            f_sub_tot, c_sub_min, h_cur_sub, h_prev_sub, h_cross_sub, g_cur_sub, g_prev_sub = _eval_swept_substeps(
                c, eval_sub_at, q, qp, edge_pts32, edge_ok, sub_on, sub4_on, cush32, terr, rho, linear
            )
        else:
            f_sub_tot, c_sub_min = jnp.float64(0.0), jnp.float64(1.0)
            h_cur_sub = h_prev_sub = h_cross_sub = z_h64
            g_cur_sub = g_prev_sub = jnp.zeros(nv)

        if sc is not None:
            h_sc, pa_sc, pb_sc = sc.distances(tfs)
            viol_sc = jnp.maximum(sc_target - h_sc, 0.0)
            f_sc = 0.5 * rho * self_gain * jnp.sum(viol_sc * viol_sc)
            sc_min = jnp.min(h_sc)
        else:
            h_sc = pa_sc = pb_sc = None
            viol_sc = jnp.zeros(1)
            f_sc = 0.0
            sc_min = 1.0

        va64 = viol_all.astype(jnp.float64)
        ve64 = viol_edge.astype(jnp.float64)
        f_pen = 0.5 * rho * (jnp.sum(va64 * va64) + jnp.sum(ve64 * ve64)) + f_sub_tot + f_sc
        c_min = jnp.minimum(jnp.minimum(jnp.min(c_all), jnp.min(c_edge)).astype(jnp.float64), sc_min)
        if not linear:
            return f_pen, c_min, c_sub_min

        def build_frame_col(_: None) -> tuple[Any, Any]:
            j_col = jnp.concatenate([jv[c.col_j], jw[c.col_j]], axis=1).astype(jnp.float32)
            return _wrench_gn_f32(
                j_col,
                c.m_col,
                nv,
                rho,
                ((slot_all, r_all, grad_all, viol_all), (edge_slots, r_edge, grad_edge, viol_edge)),
            )

        h_tt, g_t = jax.lax.cond(
            jnp.any(viol_all > jnp.float32(0.0)) | jnp.any(viol_edge > jnp.float32(0.0)),
            build_frame_col,
            lambda _: (z_h64, jnp.zeros(nv)),
            None,
        )

        if sc is not None and h_sc is not None and viol_sc is not None:

            def build_sc(_unused: None) -> tuple[Any, Any]:
                _, keep = jax.lax.top_k(-h_sc, sc_k)
                g_sc_rows, _ = sc._rows_for(tfs, jv, jw, keep, h_sc[keep], pa_sc, pb_sc, 1.0)
                jac_sc = -g_sc_rows
                v_k = viol_sc[keep]
                w_k = (v_k > 0.0).astype(q.dtype) * (rho * self_gain)
                mu_k = (rho * self_gain) * v_k
                return jac_sc.T @ (w_k[:, None] * jac_sc), -(mu_k @ jac_sc)

            h_sc_m, g_sc_m = jax.lax.cond(
                jnp.any(viol_sc > 0.0),
                build_sc,
                lambda _: (z_h64, jnp.zeros(nv)),
                None,
            )
            h_tt = h_tt + h_sc_m
            g_t = g_t + g_sc_m

        if not (c.has_sub and allow_sub):
            return f_pen, h_tt, g_t, c_min, c_sub_min
        return f_pen, h_tt + h_cur_sub, h_prev_sub, h_cross_sub, g_t + g_cur_sub, g_prev_sub, c_min, c_sub_min

    return eval_collision


def make_frame_terms(c: KernelContext) -> FrameTerms:
    """The per-frame objective, swept-substep and collision evaluations (module docstring)."""
    eval_sub_at = _make_eval_sub_at(c)
    return FrameTerms(_make_eval_obj(c), eval_sub_at, _make_eval_collision(c, eval_sub_at))


__all__ = ["FrameTerms", "KernelContext", "build_context", "make_frame_terms"]
