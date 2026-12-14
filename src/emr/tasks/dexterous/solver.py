"""CARD's per-frame objective (Eq. 1) solved with frax / JAX: the frax solver of the dexterous task."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_filter

from emr.tasks.dexterous import model as model_mod
from emr.tasks.dexterous.config import FraxSettings, frax_settings

MM, CHUNK, MAX_COMPILED, H_PAD = model_mod.MM, 64, 2, 64
skew, segment_params, clusters_of = model_mod.skew, model_mod.segment_params, model_mod.clusters_of
REF_KEYS = (
    "active",
    "c",
    "d",
    "rho",
    "alpha",
    "psi",
    "apex_h",
    "normal_h",
    "axis_h",
    "finger_w",
    "region_w",
    "obj_n",
    "obj_b",
    "obj_parts",
    "has_obj",
    "style_pads",
    "obj_center",
    "obj_radius",
    "orient_g",
)
OTHER_HAND_KEYS = ("oh_p0", "oh_p1", "oh_r")
CFG_KEYS = (
    "w_c",
    "lam",
    "r_mm",
    "w_fix",
    "w_tip",
    "w_n",
    "w_b",
    "w_theta",
    "w_t",
    "w_omega",
    "w_self",
    "m_mm",
    "eps_mm",
    "delta_max_mm",
    "vel_cap_theta_rad",
    "vel_cap_t_m",
    "warm_start_prev",
)


def feasible_box(model, q_prev, has_prev, cfg, steps=1.0, cap_t=None):
    """The feasible set (``DexterousSetup.feasible_box``) as bounds; ``steps`` widens the caps; ``cap_t`` replaces the
    wrist-translation cap (per frame, see ``FraxSettings.follow_cap``).
    """
    big = 1e3
    lo, hi = (
        jnp.concatenate([jnp.full(6, -big), jnp.asarray(model.q_lower)]),
        jnp.concatenate([jnp.full(6, big), jnp.asarray(model.q_upper)]),
    )
    cap = steps * jnp.concatenate(
        [
            jnp.full(3, cfg["vel_cap_t_m"] if cap_t is None else cap_t),
            jnp.full(3, big),
            jnp.full(model.n_joints, cfg["vel_cap_theta_rad"]),
        ]
    )
    lo2 = jnp.maximum(lo, q_prev - cap)
    hi2 = jnp.maximum(jnp.minimum(hi, q_prev + cap), lo2)
    return jnp.where(has_prev > 0, lo2, lo), jnp.where(has_prev > 0, hi2, hi)


def frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg, *, parts_per_frame: int | None = None):
    """Targets of one frame plus the sequential state (feasible box around ``q^-``)."""
    lo, hi = feasible_box(model, q_prev, has_prev, cfg, cap_t=fr.get("cap_t"))
    ref = {k: fr[k] for k in REF_KEYS + (OTHER_HAND_KEYS if "oh_p0" in fr else ())}
    ref.update(
        q_prev=q_prev,
        has_prev=has_prev,
        prev_s=prev_s,
        prev_valid=prev_active * fr["active"] * has_prev,
        lo=lo,
        hi=hi,
        prior_q=q_prev,
        prior_wt=jnp.zeros(()),
        prior_wr=jnp.zeros(()),
        prior_wj=jnp.zeros(model.n_joints),
        dq_ref=jnp.zeros_like(q_prev),
    )
    k = int(cfg.get("parts_per_frame", 0)) if parts_per_frame is None else int(parts_per_frame)
    n_parts = fr["obj_parts"].shape[-1]
    if 0 < k < n_parts:
        pts = model.poses_card(jnp.where(has_prev > 0, q_prev, fr["q_init"]) if "q_init" in fr else q_prev)[:, :3, 3]
        n, b = fr["obj_n"].reshape(n_parts, -1, 3), fr["obj_b"].reshape(n_parts, -1)
        bound = jnp.where(
            fr["obj_parts"] > 0, jnp.min(jnp.max(jnp.einsum("lj,phj->lph", pts, n) + b[None], -1), 0), jnp.inf
        )
        ids = jnp.argsort(bound)[:k]
        keep = (fr["obj_parts"][ids] > 0) & (bound[ids] < cfg.get("parts_reach_m", 0.08))
        ref.update(obj_n=n[ids].reshape(-1, 3), obj_b=b[ids].reshape(-1), obj_parts=keep.astype(n.dtype))
    return ref


def warm_start(q_prev, q_init, has_prev, a):
    """The warm start ``a q^- + (1 - a) q^init`` (omega^init re-charted next to omega^-)."""
    return jnp.where(
        has_prev > 0,
        a * q_prev + (1.0 - a) * q_init.at[3:6].set(model_mod.aa_nearest(q_init[3:6], q_prev[3:6])),
        q_init,
    )


def prior_scale(q_init, cfg, st: FraxSettings) -> np.ndarray:
    """Per-frame weight scale of the wrist prior: a ramp in the initializer wrist's speed (largest axis per frame /
    velocity cap) from ``adapt_lo`` (0) to ``adapt_hi`` (1).
    """
    return np.clip(
        (np.r_[0.0, np.abs(np.diff(q_init[:, :3], axis=0)).max(1)] / cfg["vel_cap_t_m"] - st.adapt_lo)
        / (st.adapt_hi - st.adapt_lo),
        0.0,
        1.0,
    )


def follow_cap(q_init, cfg, st: FraxSettings) -> np.ndarray:
    """Per-frame wrist-translation cap: ``vel_cap_t_m``, raised to ``follow_cap`` x the initializer wrist's step
    (largest axis) where the human wrist moves faster than the cap.
    """
    cap = np.full(len(q_init), cfg["vel_cap_t_m"])
    return (
        np.maximum(cap, st.follow_cap * np.r_[0.0, np.abs(np.diff(q_init[:, :3], axis=0)).max(1)])
        if st.follow_cap > 0
        else cap
    )


def orient_gate(hand: Any, anchors: Any, robot: Any, lo: float, hi: float) -> np.ndarray:
    """``[T, F]`` weight of the pad orientation rows: 1 where the human pressed with the pad, 0 on a lateral or dorsal
    human contact. The cosine between an active region's push direction and the region's palmar normal (App. A
    chart), maximised over the pad's regions, ramps from ``lo`` to ``hi``.
    """
    from emr.contact.anchors import region_charts

    names, act = list(anchors.region_names), np.asarray(anchors.active, bool)
    cos_r = np.einsum("trj,trj->tr", np.asarray(anchors.d, np.float64), region_charts(hand)[0][..., 2])
    g = np.zeros((act.shape[0], len(robot.pad_links)))
    for f in range(len(robot.pad_links)):
        if idx := [names.index(r) for r in robot.pad_regions[f] if r in names]:
            g[:, f] = np.clip(
                (np.where(act[:, idx], cos_r[:, idx], -np.inf).max(1) - lo) / max(hi - lo, 1e-9), 0.0, 1.0
            )
    return g


def contact_joint_weight(active: np.ndarray, n_joints: int, w: float) -> np.ndarray:
    """``[T, n_joints]`` joint prior weight on anchor frames (``FraxSettings.contact_wj``)."""
    return np.full((len(active), n_joints), float(w), dtype=np.float64)


def free_weight(active: np.ndarray, ramp: int) -> np.ndarray:
    """Per-frame weight of the no-contact prior: 0 on frames with an active anchor, rising linearly to 1 at ``ramp``
    frames from the nearest one (1 everywhere without anchors).
    """
    act = np.asarray(active, bool).reshape(len(active), -1).any(1)
    return (
        np.clip(np.abs(np.arange(len(act))[:, None] - np.flatnonzero(act)[None]).min(1) / max(int(ramp), 1), 0.0, 1.0)
        if act.any()
        else np.ones(len(act))
    )


def plane_bucket(n: int) -> int:
    """Padded hull-plane count: the smallest of 16, 24, 32, 48, 64, 96, ... that holds ``n`` (at most 1.5x the planes,
    few distinct compiled shapes).
    """
    b = 16
    while True:
        for c in (b, b * 3 // 2):
            if n <= c:
                return c
        b *= 2


def init_carry(model):
    """Scan state before the first frame: zero ``q^-``, pad samples and contact, and ``has_prev`` 0."""
    return jnp.zeros(6 + model.n_joints), jnp.zeros((model.n_pad, 3)), jnp.zeros(model.n_pad), jnp.zeros(())


def _cfg_jax(cfg: dict) -> dict[str, jax.Array]:
    out = {k: jnp.asarray(float(v), jnp.float64) for k, v in cfg.items() if k != "parts_per_frame"}
    out.setdefault("w_orient", jnp.asarray(0.0, jnp.float64))
    out.setdefault("parts_reach_m", jnp.asarray(0.08, jnp.float64))
    return out


class FastModel:
    """:class:`emr.tasks.dexterous.model.HandModel` plus the culling clusters, frax kinematics
    with joint Jacobians and the analytic Jacobian of the rows of
    :func:`emr.tasks.dexterous.model.merged_rows`.
    """

    def __init__(self, model: model_mod.HandModel, cluster_size: int = 32, cull_k: int = 48):
        self.m, body = model, []
        for kind, i, _ in model.link_src:
            body.append(5 if kind == "base" else i if kind == "joint" else body[i])
        self.body = np.asarray(body)
        surf, link = np.asarray(model.surf), np.asarray(model.surf_link)
        mem, mask, cen, rad, cl = clusters_of(surf, link, cluster_size, cluster_size)
        self.cl_mem, self.cl_mask, self.cl_cen, self.cl_rad, self.cl_link = (
            jnp.asarray(mem),
            jnp.asarray(mask),
            jnp.asarray(cen),
            jnp.asarray(rad),
            np.asarray(cl),
        )
        self.n_clusters, self.cull_k = len(cen), min(int(cull_k), len(cen))
        lk = np.unique(link)
        lc = np.stack([0.5 * (surf[link == l].min(0) + surf[link == l].max(0)) for l in lk])
        self.lk_link, self.lk_cen = lk, jnp.asarray(lc)
        self.lk_rad = jnp.asarray(
            [np.linalg.norm(surf[link == l] - c, axis=1).max() for l, c in zip(lk, lc, strict=True)]
        )
        pts, valid = np.asarray(model.pad_pts), np.asarray(model.solver_mask)
        per = [
            (idx[m_p], c_p, r_p)
            for f in range(len(pts))
            for idx in (np.flatnonzero(valid[f]),)
            for m_p, _, c_p, r_p, _ in (clusters_of(pts[f][idx], np.zeros(len(idx), int), cluster_size, cluster_size),)
        ]
        C = max(len(c) for _, c, _ in per)
        pm, pc, pr = np.zeros((len(pts), C, cluster_size), int), np.full((len(pts), C, 3), 1e3), np.zeros((len(pts), C))
        for f, (mem_p, cen_p, rad_p) in enumerate(per):
            pm[f], pm[f, : len(mem_p)], pc[f, : len(cen_p)], pr[f, : len(rad_p)] = mem_p[0, 0], mem_p, cen_p, rad_p
        self.pad_cl_mem, self.pad_cl_cen, self.pad_cl_rad = jnp.asarray(pm), jnp.asarray(pc), jnp.asarray(pr)

    def pad_nearest(self, ids, aim, active, m: int, fallback):
        """Eq. 2 sample (``argmin |s|^2 - 2 aim . s`` over the valid samples) of pads ``ids`` from the samples of the
        ``m`` clusters nearest ``aim``. Exact: if for an active pad the next cluster could hold a nearer sample,
        ``fallback(None)`` (the full search) is returned instead.
        """
        model = self.m
        neg, top = jax.lax.top_k(
            -(jnp.linalg.norm(self.pad_cl_cen[ids] - aim[:, None], axis=-1) - self.pad_cl_rad[ids]), m + 1
        )
        cand = jnp.take_along_axis(self.pad_cl_mem[ids], top[:, :m, None], 1).reshape(len(ids), -1)
        score = model.pad_pts_sq[ids[:, None], cand] - 2.0 * jnp.einsum(
            "fk,fsk->fs", aim, model.pad_pts[ids[:, None], cand]
        )
        smin = jnp.min(score, -1)
        best = jnp.min(jnp.where(score == smin[:, None], cand, jnp.iinfo(jnp.int64).max), -1)
        ok = jnp.all((-neg[:, m] > jnp.sqrt(jnp.maximum(smin + jnp.sum(aim * aim, -1), 0.0)) + 1e-9) | (active <= 0))
        return jax.lax.cond(
            ok, lambda _: jnp.zeros(model.n_pad, jnp.int64).at[ids].set(best.astype(jnp.int64)), fallback, None
        )

    def kin(self, x):
        """Link poses, the body Jacobians and the joint origins at frax state ``x``."""
        rb = self.m.robot
        tfs = rb.joint_to_world_transforms(x)
        Jv, Jw = model_mod.joint_jacobians(rb, x, tfs)
        return self.m._poses_from_tfs(tfs), Jv[self.body], Jw[self.body], tfs[self.body, :3, 3]

    def cluster_bound(self, P, ref):
        """Per cluster, an upper bound of its samples' signed hull distance (<= 0: may be inside)."""
        Tl = P[self.cl_link]
        return (
            model_mod.object_value(
                (jnp.einsum("cij,cj->ci", Tl[:, :3, :3], self.cl_cen) + Tl[:, :3, 3]) @ ref["obj_n"].T
                + ref["obj_b"][None],
                ref,
            )
            - self.cl_rad
        )

    def hand_outside(self, P, ref):
        """True when every hand-surface sample is outside every object part (a link sphere's plane bound, as
        :meth:`cluster_bound`): then every sample's hull depth is exactly 0.
        """
        Tl = P[self.lk_link]
        return jnp.all(
            model_mod.object_value(
                (jnp.einsum("lij,lj->li", Tl[:, :3, :3], self.lk_cen) + Tl[:, :3, 3]) @ ref["obj_n"].T
                + ref["obj_b"][None],
                ref,
            )
            - self.lk_rad
            > 0.0
        )

    def depth_culled(self, P, ref, k: int | None = None, bound=None):
        """Hull depth (mm) of the samples of the ``k`` (default ``cull_k``) clusters with the smallest bound; exact
        whenever at most ``k`` clusters can reach inside the hull.
        """
        bound = self.cluster_bound(P, ref) if bound is None else bound
        cand, (_, ids) = bound <= 0.0, jax.lax.top_k(-bound, self.cull_k if k is None else int(k))
        pid, pm = self.cl_mem[ids].reshape(-1), (self.cl_mask[ids] & cand[ids][:, None]).reshape(-1)
        T = P[jnp.asarray(self.m.surf_link)[pid]]
        X = jnp.einsum("nij,nj->ni", T[:, :3, :3], self.m.surf[pid]) + T[:, :3, 3]
        return (
            pid,
            jnp.where(
                pm,
                jnp.maximum(-model_mod.object_value(X @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0)
                * MM
                * ref["has_obj"],
                0.0,
            ),
            jnp.sum(cand),
        )

    def jacobian(self, x, ref, cfg, sel, margin):
        """d(rows)/dv in the order of :func:`emr.tasks.dexterous.model.merged_rows` (r_main,
        r_obj, hard rows).
        """
        from frax.utils.rotation_utils import quat_wxyz_exp, quat_wxyz_multiply

        m, nv = self.m, self.m.robot.nv
        P, Jv, Jw, O = self.kin(x)

        def jpt(l, p):
            return Jv[l] - model_mod.skew(p - O[l]) @ Jw[l]

        def jdir(l, d):
            return -model_mod.skew(d) @ Jw[l]

        lp, lt, sp = m.pad_link, m.tip_link, ref["style_pads"]
        R, p, Tt, lb = P[lp][:, :3, :3], P[lp][:, :3, 3], P[lt], jnp.asarray(m.pad_link)[sp]
        s0, n0 = m.selected_local(sel["idx"])
        Ds = (
            (jnp.eye(3) - n0[:, :, None] * n0[:, None, :])
            @ jnp.einsum("fji,fjk->fik", R, model_mod.skew(ref["c"] - p) @ Jw[lp] - jpt(lp, p))
            / (1.0 + ref["alpha"][:, None, None])
        )
        wa, sfw = (ref["rho"] * cfg["w_c"] * ref["active"])[:, None, None], jnp.sqrt(ref["finger_w"])[:, None, None]
        J_reach = wa * MM * (jpt(lp, jnp.einsum("fij,fj->fi", R, s0) + p) + R @ Ds)
        J_cone = (
            wa
            * jnp.sqrt(cfg["lam"])
            * cfg["r_mm"]
            * model_mod.SQRT_HALF
            * (jdir(lp, jnp.einsum("fij,fj->fi", R, n0)) + R @ (m.pad_shape[jnp.arange(m.n_pad), sel["idx"]] @ Ds))
        )
        J_slip = (ref["rho"] * cfg["w_fix"] * ref["active"] * ref["prev_valid"] * MM)[:, None, None] * Ds
        J_tip = cfg["w_tip"] * sfw * MM * jpt(lt, jnp.einsum("fij,fj->fi", Tt[:, :3, :3], m.apex_local) + Tt[:, :3, 3])
        J_nrm = (
            cfg["w_n"] * model_mod.SQRT_HALF * sfw * jdir(lt, jnp.einsum("fij,fj->fi", Tt[:, :3, :3], m.belly_local))
        )
        J_bone = (
            cfg["w_b"]
            * model_mod.SQRT_HALF
            * jnp.sqrt(ref["region_w"])[:, None, None]
            * jdir(lb, jnp.einsum("rij,rj->ri", P[lb][:, :3, :3], m.long_axis[sp]))
        )
        hp, quat = ref["has_prev"], x[3:7]

        def block(wt, wr, w_ref, wj):
            return (
                jnp.zeros((nv, nv))
                .at[0:3, 0:3]
                .set(wt * jnp.eye(3))
                .at[3:6, 3:6]
                .set(
                    wr
                    * jax.jacfwd(
                        lambda vr: (
                            model_mod.aa_nearest(
                                model_mod.quat_to_aa(quat_wxyz_multiply(quat, quat_wxyz_exp(vr))), w_ref
                            )
                            - w_ref
                        )
                    )(jnp.zeros(3))
                )
                .at[6:, 6:]
                .set(jnp.diag(jnp.broadcast_to(wj, (nv - 6,))))
            )

        gate = ref.get("prior_gate", hp)  # has_prev, or 1 under FraxSettings.prior_first
        J_smooth, J_prior = (
            hp * block(cfg["w_t"] * MM, cfg["w_omega"], ref["q_prev"][3:6], cfg["w_theta"]),
            gate * block(ref["prior_wt"] * MM, ref["prior_wr"], ref["prior_q"][3:6], ref["prior_wj"]),
        )
        J_orient = (
            (ref["rho"] * ref["active"] * ref["orient_g"] * cfg.get("w_orient", 0.0))[:, None, None]
            * model_mod.SQRT_HALF
            * jdir(lp, jnp.einsum("fij,fj->fi", R, m.palmar_dir))
        )
        gap_m, nrm, pa, pb, ci_k, cj_k = m.closest_finger_capsules(P)
        cl = jnp.asarray(m.cap_link)
        J_self = (-cfg["w_self"] * MM * ((cfg.get("m_self_mm", cfg["m_mm"]) - gap_m * MM) > 0))[:, None] * jnp.einsum(
            "pi,pik->pk", nrm, jpt(cl[ci_k], pa) - jpt(cl[cj_k], pb)
        )
        if "oh_p0" in ref:
            g_hh, kk, c0, c1 = m.other_hand_gaps(P, ref)
            o0, o1 = ref["oh_p0"][kk], ref["oh_p1"][kk]
            sa2, tb2 = model_mod.segment_params(c0, c1, o0, o1)
            qa, qb = c0 + sa2[:, None] * (c1 - c0), o0 + tb2[:, None] * (o1 - o0)
            J_self = jnp.concatenate(
                [
                    J_self,
                    (-cfg["w_hh"] * MM * ((cfg["hh_m_mm"] - g_hh) > 0))[:, None]
                    * jnp.einsum(
                        "pi,pik->pk",
                        (qa - qb) / jnp.sqrt(jnp.sum((qa - qb) ** 2, -1, keepdims=True) + 1e-30),
                        jpt(cl, qa),
                    ),
                ]
            )
        pts, planes = sel["pts"], sel["planes"]
        ls = jnp.asarray(m.surf_link)[pts]
        X, nk = jnp.einsum("nij,nj->ni", P[ls][:, :3, :3], m.surf[pts]) + P[ls][:, :3, 3], ref["obj_n"][planes]
        raw = -(jnp.sum(nk * X, -1) + ref["obj_b"][planes])
        dD, F = (-MM * ref["has_obj"] * (raw > 0))[:, None] * jnp.einsum("ni,nik->nk", nk, jpt(ls, X)), m.n_pad
        J_main = jnp.concatenate(
            [
                J_reach.reshape(3 * F, nv),
                J_cone.reshape(3 * F, nv),
                J_slip.reshape(3 * F, nv),
                J_tip.reshape(-1, nv),
                J_nrm.reshape(-1, nv),
                J_bone.reshape(-1, nv),
                J_smooth,
                J_self,
                J_orient.reshape(-1, nv),
                J_prior,
            ]
        )
        return (
            J_main,
            (sel["valid"] * cfg["w_obj"] * (jnp.maximum(raw, 0.0) * MM * ref["has_obj"] > cfg["eps_mm"]))[:, None] * dD,
            jnp.concatenate([(sel["valid"] > 0)[:, None] * (-dD), MM * m.palm_jacobian_m(P, Jv, Jw, O, sel["palm"])]),
        )


def make_engine(fm: FastModel, cfg: dict, st: FraxSettings, *, parts_per_frame: int | None = None):
    """``step(carry, frame) -> (carry, record)`` of one frame and the chunked scan over frames."""
    import elastiqp.jax as eqp

    model, rb, s = fm.m, fm.m.robot, st.cost_scale
    K, near, margin, nv = int(st.k_near), st.near_mm, st.margin_mm, rb.nv
    n_hard = K + len(model.palm_test_link)
    qp_pen = jnp.concatenate([jnp.full(n_hard, st.penalty * s), jnp.full(2 * nv, 1e3 * st.penalty * s)])
    tr_scale = jnp.concatenate([jnp.full(3, st.tr_t_m), jnp.full(3, st.tr_rot_rad), jnp.full(nv - 6, st.tr_joint_rad)])
    x_idx, card_idx, n_prior = np.r_[0:3, 7 : rb.nq], np.r_[0:3, 6:nv], nv + 3 * model.n_pad
    eye_box = jnp.vstack([jnp.eye(nv), -jnp.eye(nv)])
    ppf = int(cfg.get("parts_per_frame", 0)) if parts_per_frame is None else int(parts_per_frame)
    ws_zero = (jnp.zeros(nv), jnp.zeros(0), jnp.zeros(n_hard + 2 * nv))

    def reduce_depth(P, ref, pid, dep, cfg_d):
        n_near = jnp.sum(dep > near)
        loc = jax.lax.cond(
            n_near > K,
            lambda d: jax.lax.top_k(d, K)[1].astype(jnp.int64),
            lambda d: jnp.nonzero(d > near, size=K, fill_value=0)[0].astype(jnp.int64),
            dep,
        )
        pts = pid[loc]
        T = P[jnp.asarray(model.surf_link)[pts]]
        planes = model_mod.binding_plane(
            (jnp.einsum("nij,nj->ni", T[:, :3, :3], model.surf[pts]) + T[:, :3, 3]) @ ref["obj_n"].T
            + ref["obj_b"][None],
            ref,
        )
        return (
            jnp.max(dep),
            jnp.sum(jnp.maximum(dep - cfg_d["eps_mm"], 0.0) ** 2),
            pts.astype(jnp.int64),
            planes,
            (jnp.arange(K) < n_near).astype(dep.dtype),
            n_near,
        )

    def dense(P, ref, cfg_d):
        dep = model.object_depth_mm(P, ref)
        return reduce_depth(P, ref, jnp.arange(dep.shape[0]), dep, cfg_d)

    def pad_select(P, ref):
        def select_ids(ids):
            Tp, a = P[jnp.asarray(model.pad_link)[ids]], ref["alpha"][ids][:, None]
            aim = (jnp.einsum("fji,fj->fi", Tp[:, :3, :3], ref["c"][ids] - Tp[:, :3, 3]) + a * ref["psi"][ids]) / (
                1.0 + a
            )

            def full(_):
                return (
                    jnp.zeros(model.n_pad, jnp.int64)
                    .at[ids]
                    .set(
                        jnp.argmin(
                            jnp.where(
                                model.solver_mask[ids],
                                model.pad_pts_sq[ids] - 2.0 * jnp.einsum("fk,fsk->fs", aim, model.pad_pts[ids]),
                                jnp.inf,
                            ),
                            -1,
                        ).astype(jnp.int64)
                    )
                )

            return (
                fm.pad_nearest(ids, aim, ref["active"][ids], int(st.pad_clusters), full)
                if st.pad_clusters > 0
                else full(None)
            )

        return jax.lax.cond(
            jnp.sum(ref["active"] > 0) > st.active_pads,
            lambda _: select_ids(jnp.arange(model.n_pad)),
            lambda _: select_ids(jnp.argsort(-ref["active"], stable=True)[: st.active_pads]),
            None,
        )

    levels, k_ = [], int(st.cull_min)
    while 0 < k_ < fm.cull_k:
        levels.append(k_)
        k_ *= 2
    levels.append(fm.cull_k)

    def object_depth(P, ref, cfg_d=cfg):
        def inside(_):
            if len(levels) == 1:
                pid, dep, n_c = fm.depth_culled(P, ref)
                return jax.lax.cond(
                    n_c > fm.cull_k,
                    lambda _: dense(P, ref, cfg_d),
                    lambda _: reduce_depth(P, ref, pid, dep, cfg_d),
                    None,
                )
            bound = fm.cluster_bound(P, ref)

            def level_branch(k):
                """The depth over the ``k`` nearest clusters (one cull level of the switch)."""
                return lambda _: reduce_depth(P, ref, *fm.depth_culled(P, ref, k, bound)[:2], cfg_d)

            branches = [level_branch(k) for k in levels] + [lambda _: dense(P, ref, cfg_d)]
            return jax.lax.switch(jnp.searchsorted(jnp.asarray(levels), jnp.sum(bound <= 0.0)), branches, None)

        return jax.lax.cond(
            fm.hand_outside(P, ref),
            lambda _: jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(inside, None)),
            inside,
            None,
        )

    def queries(P, ref, idx, cfg_d=cfg):
        dmax, barrier, pts, planes, valid, n_near = object_depth(P, ref, cfg_d)
        return dict(
            idx=idx,
            depth_max=dmax,
            barrier=barrier,
            pts=pts,
            planes=planes,
            valid=valid,
            n_near=n_near,
            palm=model.palm_select(P),
        )

    def select(P, ref, cfg_d=cfg):
        P = jax.lax.stop_gradient(P)
        return queries(P, ref, pad_select(P, ref), cfg_d)

    def merit_of(x, ref, sel, r_main, cfg_d):
        _, _, h = model_mod.merged_rows(model, x, ref, cfg_d, sel, margin)
        cost = jnp.sum(r_main**2) + cfg_d["w_obj"] ** 2 * sel["barrier"]
        viol = jnp.maximum(sel["depth_max"] - cfg_d["delta_max_mm"], 0.0) + jnp.maximum(-(jnp.min(h[K:]) + margin), 0.0)
        return cost + st.penalty_true * viol, (cost, cost - jnp.sum(r_main[-n_prior:] ** 2), viol), sel

    def evaluate(x, ref, bound=None, cfg_d=cfg):
        P = model.poses(x)
        if bound is None or not st.lazy_merit:
            sel = select(P, ref, cfg_d)
            return merit_of(x, ref, sel, model_mod.merged_rows(model, x, ref, cfg_d, sel, margin)[0], cfg_d)
        Ps = jax.lax.stop_gradient(P)
        idx = pad_select(Ps, ref)
        sel0 = {
            **jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(lambda: queries(Ps, ref, idx, cfg_d))),
            "idx": idx,
        }
        r_main = model_mod.merged_rows(model, x, ref, cfg_d, sel0, margin)[0]
        lower = jnp.sum(r_main**2)

        def full(_):
            return merit_of(x, ref, queries(Ps, ref, idx, cfg_d), r_main, cfg_d)

        return jax.lax.cond(
            lower >= bound,
            lambda _: (lower,) + jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(full, None))[1:],
            full,
            None,
        )

    def linearize(x, ref, sel, cost, cfg_d=cfg):
        r_main, r_obj, h = model_mod.merged_rows(model, x, ref, cfg_d, sel, margin)
        Jm, Jo, Jh = fm.jacobian(x, ref, cfg_d, sel, margin)
        r, Jr, xs = jnp.concatenate([r_main, r_obj]), jnp.concatenate([Jm, Jo]), x[x_idx]
        Q = s * (Jr.T @ Jr) + jnp.diag(jnp.full(nv, st.regularization) + st.damping * s * cost)
        return (
            Q,
            s * (Jr.T @ r),
            -Jh,
            h,
            jnp.full(nv, 1e3).at[card_idx].set(ref["hi"][card_idx] - xs),
            jnp.full(nv, -1e3).at[card_idx].set(ref["lo"][card_idx] - xs),
        )

    def solve_qp(data, radius, ws):
        Q, c, G_hard, h_hard, ub, lb = data
        up, low = jnp.minimum(ub, radius * tr_scale), jnp.maximum(lb, -radius * tr_scale)
        v_box, kkt_ok = model_mod.solve_box_kkt(Q, c, low, up, 1e-9)

        def admm(_):
            return (
                (
                    res := eqp.solve(
                        Q,
                        c,
                        jnp.concatenate([G_hard, eye_box]),
                        jnp.concatenate([h_hard, up, -low]),
                        penalty=qp_pen,
                        eps_abs=st.qp_tol,
                        warm_start=ws,
                    )
                ).x,
                (res.x, res.y, res.z),
            )

        raw_x, ws_next = jax.lax.cond(
            kkt_ok & jnp.all(G_hard @ v_box <= h_hard),
            lambda _: (
                v_box,
                (
                    v_box,
                    jnp.zeros(0),
                    jnp.maximum(jnp.concatenate([G_hard @ v_box - h_hard, v_box - up, low - v_box]), 0.0),
                ),
            ),
            admm,
            None,
        )
        v = jnp.clip(raw_x, -radius * tr_scale, radius * tr_scale)
        return v, ws_next, -(c @ v + 0.5 * v @ (Q @ v)) / s

    def converge(x0, ref, max_it, ws_in=None, cfg_d=cfg):
        ws0, r0 = (ws_zero if ws_in is None else ws_in), jnp.asarray(st.tr_init)
        m0, aux0, sel0 = evaluate(x0, ref, None, cfg_d)
        data0 = linearize(x0, ref, sel0, aux0[0], cfg_d)
        v0, ws0, pred0 = solve_qp(data0, r0, ws0)

        def body(carry):
            x, data, v, ws, pred, merit, aux, idx, r, i, nacc, _ = carry
            xn = rb.integrate(x, v, 1.0)
            x_new = xn.at[x_idx].set(jnp.clip(xn[x_idx], ref["lo"][card_idx], ref["hi"][card_idx]))
            m_new, aux_new, sel_new = evaluate(x_new, ref, merit, cfg_d)
            acc = m_new < merit
            r2, x_cur, merit_cur = (
                jnp.where(acc, jnp.minimum(2.0 * r, 1.0), st.tr_shrink * r),
                jnp.where(acc, x_new, x),
                jnp.where(acc, m_new, merit),
            )
            aux_cur, idx_cur = (
                jax.tree.map(lambda a, b: jnp.where(acc, a, b), aux_new, aux),
                jnp.where(acc, sel_new["idx"], idx),
            )

            def prepare_next(_):
                d2 = jax.lax.cond(
                    acc, lambda _: linearize(x_new, ref, sel_new, aux_new[0], cfg_d), lambda _: data, None
                )
                v2, ws2, pred2 = solve_qp(d2, r2, ws)
                return (
                    d2,
                    v2,
                    ws2,
                    pred2,
                    acc
                    & (
                        (jnp.max(jnp.abs(v2)) <= st.tol)
                        | ((pred2 < st.stop_rel * aux_cur[0]) if st.stop_rel > 0 else False)
                    ),
                )

            data2, v2, ws2, pred2, done = jax.lax.cond(
                (i + 1 < max_it) & (r2 >= st.dt_min),
                prepare_next,
                lambda _: (data, v, ws, pred, jnp.ones((), bool)),
                None,
            )
            return (
                x_cur,
                data2,
                v2,
                ws2,
                pred2,
                merit_cur,
                aux_cur,
                idx_cur,
                r2,
                i + 1,
                nacc + acc.astype(jnp.int32),
                done,
            )

        out = jax.lax.while_loop(
            lambda c: ~c[-1] & (c[9] < max_it),
            body,
            (
                x0,
                data0,
                v0,
                ws0,
                pred0,
                m0,
                aux0,
                sel0["idx"],
                r0,
                0,
                jnp.zeros((), jnp.int32),
                jnp.max(jnp.abs(v0)) <= st.tol,
            ),
        )
        return out[0], out[9] + 1000 * out[10], out[5], out[6], out[7], out[3]

    def _dq_init(fr):
        return (
            (fr["q_init"] - fr["q_init_prev"])
            .at[3:6]
            .set(model_mod.aa_nearest(fr["q_init"][3:6], fr["q_init_prev"][3:6]) - fr["q_init_prev"][3:6])
        )

    def step(carry, fr, cfg_d=cfg):
        q_prev, prev_s, prev_active, has_prev = carry
        ref, a, dq = (
            frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg_d, parts_per_frame=ppf),
            fr["free_a"],
            _dq_init(fr),
        )
        prior_q = warm_start(q_prev, fr["q_init"], has_prev, cfg_d["warm_start_prev"] * (1.0 - a))
        prior_q = (
            prior_q.at[3:6].set(model_mod.aa_nearest(fr["q_init"][3:6], prior_q[3:6])) if st.contact_wr > 0 else prior_q
        )
        prior_q = prior_q.at[:3].set(fr["q_init"][:3]) if st.contact_wt > 0 else prior_q
        prior_q = prior_q.at[6:].set(fr["q_init"][6:]) if st.contact_wj > 0 else prior_q
        ref.update(
            prior_q=prior_q,
            prior_wt=st.prior_wt * fr["prior_scale"] + a * st.free_wt + (1.0 - a) * st.contact_wt,
            prior_wr=a * st.free_wr + (1.0 - a) * st.contact_wr,
            prior_wj=a * st.free_wj + (1.0 - a) * fr["prior_wj_c"],
            dq_ref=st.smooth_follow * has_prev * dq,
        )
        if st.prior_first:  # the priors act on the first frame too (no q^- there: they are its only pull)
            ref.update(prior_gate=jnp.ones(()))
        start, max_it = (
            jnp.where(has_prev > 0, q_prev + dq, fr["q_init"]),
            jnp.where(jnp.any(fr["active"] > 0), st.max_iters, st.free_iters),
        )

        def conv(q0, ws=None):
            return converge(model_mod.card_to_x(jnp.clip(q0, ref["lo"], ref["hi"])), ref, max_it, ws, cfg_d)

        o0 = jax.tree.map(lambda s_: jnp.zeros(s_.shape, s_.dtype), jax.eval_shape(conv, start, ws_zero))

        def attempt(c, inp):
            (o, infeasible), (q0, ws, i) = c, inp
            first = i == 0
            out = jax.lax.cond(first | infeasible, lambda: conv(q0, ws), lambda: o)
            cand = (out[0], o[1] + out[1]) + tuple(out[2:])
            return (
                jax.tree.map(
                    lambda u, w: jnp.where(first, u, w),
                    out,
                    jax.tree.map(lambda u, w: jnp.where(cand[2] < o[2], w, u), o, cand),
                ),
                jnp.where(first, out[3][2] > 0.0, infeasible),
            ), None

        (res, infeasible), _ = jax.lax.scan(
            attempt,
            (o0, jnp.zeros((), bool)),
            (
                jnp.stack([start, jnp.where(has_prev > 0, q_prev, fr["q_init"]), fr["q_init"]]),
                jax.tree.map(lambda u, w: jnp.stack([u, w, w]), ws_zero, ws_zero),
                jnp.arange(3),
            ),
        )
        x, iters, merit, aux, idx, _ = res
        q, (s_loc, _) = model_mod.x_to_card(x), model.selected_local(idx)
        return (q, s_loc, fr["active"], jnp.ones(())), dict(
            q=q,
            iters=iters,
            merit=merit,
            internal_cost=aux[0],
            total=aux[1],
            viol=aux[2],
            s_loc=s_loc,
            rescued=infeasible.astype(jnp.int32),
        )

    def polish_step(carry, fr, cfg_d=cfg):
        q_prev, prev_s, prev_active, has_prev = carry
        ref, qr = frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg_d, parts_per_frame=ppf), fr["q_ref"]
        d = jnp.concatenate(
            [jnp.full(3, st.polish_t_m), jnp.full(3, 1e3), jnp.full(model.n_joints, st.polish_joint_rad)]
        )
        lo = jnp.maximum(ref["lo"], qr - d)
        hi = jnp.maximum(jnp.minimum(ref["hi"], qr + d), lo)
        ref.update(
            lo=lo,
            hi=hi,
            prior_q=qr,
            prior_wt=jnp.asarray(st.polish_wt),
            prior_wr=jnp.asarray(st.polish_wr),
            prior_wj=jnp.full(model.n_joints, st.polish_wj),
            dq_ref=st.smooth_follow * has_prev * _dq_init(fr),
        )
        x, iters, _, aux, idx, _ = converge(
            model_mod.card_to_x(jnp.clip(qr, lo, hi)), ref, st.polish_iters, None, cfg_d
        )
        q, (s_loc, _) = model_mod.x_to_card(x), model.selected_local(idx)
        return (q, s_loc, fr["active"], jnp.ones(())), dict(q=q, iters=iters, total=aux[1], viol=aux[2])

    def _scan_fn(step_fn):
        return lambda carry, frs, mask, cfg_d=cfg: jax.lax.scan(
            lambda c, inp: jax.lax.cond(
                inp[1],
                lambda: step_fn(c, inp[0], cfg_d),
                lambda: (
                    c,
                    jax.tree.map(
                        lambda s_: jnp.zeros(s_.shape, s_.dtype),
                        jax.eval_shape(lambda c_, f_: step_fn(c_, f_, cfg_d), carry, jax.tree.map(lambda v: v[0], frs))[
                            1
                        ],
                    ),
                ),
            ),
            carry,
            (frs, mask),
        )

    chunk, polish_chunk = _scan_fn(step), _scan_fn(polish_step)
    step.evaluate, step.linearize, step.solve_qp = evaluate, linearize, solve_qp
    step.select, step.pad_select, step.object_depth, step.queries = select, pad_select, object_depth, queries
    step.converge, step.polish_chunk = converge, polish_chunk
    return step, chunk


def pad_chunk(fr, idx):
    """Frames ``idx`` padded to a full chunk (the last frame repeated) and the mask of the real ones."""
    n = len(idx)
    full = np.r_[idx, np.full(CHUNK - n, idx[-1])]
    return {k: v[full] for k, v in fr.items()}, np.arange(CHUNK) < n


@dataclass
class _Compiled:
    chunk: Any
    score: Any
    step: Any
    polish: Any = None
    ppf: int = 0


def _build(fm, cfg, st):
    ppf = int(cfg.get("parts_per_frame", 0))
    step, chunk = make_engine(fm, cfg, st, parts_per_frame=ppf)
    model = fm.m

    def score(f, qs, mask, carry, cfg_d):
        def body(c, inp):
            ff, qq, mk = inp
            terms = model_mod.card_cost(model, qq, frame_ref(ff, *c, model, cfg_d, parts_per_frame=ppf), cfg_d)
            T = model.poses_card(qq)[model.pad_link]
            return jax.tree.map(
                lambda a, b: jnp.where(mk, a, b), (qq, terms["s_local"], ff["active"], jnp.ones(())), c
            ), {**terms, "s_world": jnp.einsum("fij,fj->fi", T[:, :3, :3], terms["s_local"]) + T[:, :3, 3]}

        return jax.lax.scan(body, carry, (f, qs, mask))

    return _Compiled(jax.jit(chunk), jax.jit(score), step, jax.jit(step.polish_chunk) if st.polish else None, ppf=ppf)


def solve_clip(fm: FastModel, cfg: dict, st: FraxSettings, fr: dict, comp: _Compiled) -> tuple[dict, dict]:
    """The forward pass over the clip, chunk by chunk. Returns the per-frame records and the pass time."""
    T, carry, cfg_d, recs, t0 = len(fr["q_init"]), init_carry(fm.m), _cfg_jax(cfg), [], time.perf_counter()
    for a in range(0, T, CHUNK):
        frs, mask = pad_chunk(fr, np.arange(a, min(a + CHUNK, T)))
        carry, rec = comp.chunk(carry, frs, mask, cfg_d)
        recs.append(jax.tree.map(lambda v, m=mask: np.asarray(v)[: m.sum()], rec))
    R = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    R["n_acc"], R["iters"] = R["iters"] // 1000, R["iters"] % 1000
    return R, {"pass1_s": time.perf_counter() - t0}


def solve_window(
    fm: FastModel,
    fr: dict,
    comp: _Compiled,
    base: dict,
    window: np.ndarray,
    *,
    tol_t_m: float = 1e-4,
    tol_rad: float = 1e-3,
    tol_joint_rad: float = 1e-2,
    settle: int = 4,
    max_tail: int = 32,
    blend: int = 8,
    step: int = 16,
    cfg: dict | None = None,
) -> tuple[dict, dict]:
    """The forward pass (:func:`solve_clip`) again on the frames of ``window`` only, resumed from ``base`` (the records
    of an earlier pass over the same clip); after each window run the new solution settles back onto the base one and
    fades into it over ``blend`` frames.
    """
    model, T, R = fm.m, len(fr["q_init"]), {k: np.array(v, copy=True) for k, v in base.items()}
    wf, stats, cfg_d, t0, i = (
        np.flatnonzero(np.asarray(window, bool)),
        {"frames_solved": 0, "segments": 0, "unsettled": 0},
        _cfg_jax(cfg or getattr(comp, "_last_cfg", {})),
        time.perf_counter(),
        0,
    )
    while i < len(wf):
        a = last = b = int(wf[i])
        run, end, stats["segments"] = 0, None, stats["segments"] + 1
        carry = (
            init_carry(model)
            if a == 0
            else (
                jnp.asarray(R["q"][a - 1]),
                jnp.asarray(R["s_loc"][a - 1]),
                jnp.asarray(fr["active"][a - 1], jnp.float64),
                jnp.ones(()),
            )
        )
        while b < T and end is None:
            seg = np.arange(b, min(b + step, T))
            carry, rec_raw = comp.chunk(carry, pad_chunk(fr, seg)[0], np.arange(CHUNK) < len(seg), cfg_d)
            rec = {k: np.asarray(v)[: len(seg)] for k, v in rec_raw.items()}
            rec["n_acc"], rec["iters"], stats["frames_solved"] = (
                rec["iters"] // 1000,
                rec["iters"] % 1000,
                stats["frames_solved"] + len(seg),
            )
            for k, v in rec.items():
                R[k][seg] = v
            for j, t in enumerate(seg):
                if window[t]:
                    last, run = t, 0
                else:
                    d = np.abs(rec["q"][j] - base["q"][t])
                    run = (
                        run + 1
                        if (d[:3].max() <= tol_t_m and d[3:6].max() <= tol_rad and d[6:].max() <= tol_joint_rad)
                        else 0
                    )
                    if run >= settle or t - last >= max_tail:
                        stats["unsettled"], end = stats["unsettled"] + int(run < settle), t + 1
                        for k in R:
                            R[k][end : seg[-1] + 1] = base[k][end : seg[-1] + 1]
                        if end > (lo := max(end - blend, last + 1)):
                            w = (np.arange(lo, end) - lo + 1.0)[:, None] / (end - lo + 1.0)
                            R["q"][lo:end] = np.where(
                                (np.abs(R["q"][lo:end, 3:6] - base["q"][lo:end, 3:6]).max(1) > 0.5)[:, None]
                                & (np.arange(R["q"].shape[1])[None] >= 3)
                                & (np.arange(R["q"].shape[1])[None] < 6),
                                R["q"][lo:end],
                                (1.0 - w) * R["q"][lo:end] + w * base["q"][lo:end],
                            )
                        break
            b = seg[-1] + 1
        i = int(np.searchsorted(wf, T if end is None else end))
    return R, {**stats, "pass1_s": time.perf_counter() - t0}


def polish_clip(model, fr: dict, q_ref: np.ndarray, comp: _Compiled, cfg: dict | None = None) -> np.ndarray:
    """Polish pass (``FraxSettings.polish``): every frame re-solved in order from ``q_ref``."""
    T, fr2 = len(q_ref), dict(fr, q_ref=np.asarray(q_ref, np.float64))
    carry, cfg_d, out = init_carry(model), _cfg_jax(cfg or getattr(comp, "_last_cfg", {})), []
    for a in range(0, T, CHUNK):
        frs, mask = pad_chunk(fr2, np.arange(a, min(a + CHUNK, T)))
        carry, rec = comp.polish(carry, frs, mask, cfg_d)
        out.append(np.asarray(rec["q"])[: mask.sum()])
    return np.concatenate(out)


def score_trajectory(model, cfg, fr, q, comp: _Compiled) -> dict:
    """The Eq. 1 term breakdown (``emr.tasks.dexterous.model.card_cost``) along a trajectory,
    sequential state.
    """
    T, carry, cfg_d, outs = len(q), init_carry(model), _cfg_jax(cfg), []
    sub = {k: fr[k] for k in REF_KEYS + (("q_init",) if comp.ppf > 0 and "q_init" in fr else ())}
    for a in range(0, T, CHUNK):
        part = np.arange(a, min(a + CHUNK, T))
        f, mask = pad_chunk(sub, part)
        carry, o = comp.score(f, q[np.r_[part, np.full(CHUNK - len(part), part[-1])]], mask, carry, cfg_d)
        outs.append({k: np.asarray(v)[: len(part)] for k, v in o.items()})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


class FraxRetargeter:
    """Contact-anchored retargeting with the frax per-frame solver (see the module docstring)."""

    def __init__(self, robot: Any, config: Any = None, variant: str = "fast", settings: FraxSettings | None = None):
        from emr.solvers.jax_setup import CompiledCache
        from emr.tasks.dexterous.config import SolverConfig
        from emr.tasks.dexterous.setup import DexterousSetup

        self.config, self.settings, self.variant = config or SolverConfig(), settings or frax_settings(variant), variant
        if self.settings.hard_delta_max_mm >= 0:
            self.config = self.config.replace(delta_max_mm=float(self.settings.hard_delta_max_mm))
        if self.settings.hard_eps_mm >= 0:
            self.config = self.config.replace(eps_mm=float(self.settings.hard_eps_mm))
        self.setup = DexterousSetup(robot, self.config)
        self.robot, self.model = self.setup.robot, model_mod.HandModel.from_robot(self.setup.robot)
        self._hull_collision: dict[str, np.ndarray] | None = None
        if self.settings.collision_geometry == "convex_hull":
            from emr.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
            from emr.tasks.dexterous.parts_collision import robot_hull_collision

            kmap = KEYPOINT_MAPS.get(str(self.robot.config.name))
            self._hull_collision = robot_hull_collision(self.robot, kmap.collision_excluded if kmap is not None else ())
            self.model = self.model.with_surface(self._hull_collision["surf_local"], self._hull_collision["surf_link"])
        elif self.settings.collision_geometry != "surface":
            raise ValueError(
                f"collision_geometry must be 'surface' or 'convex_hull', not {self.settings.collision_geometry!r}"
            )
        self.fm = FastModel(self.model, cluster_size=self.settings.cluster_size, cull_k=self.settings.cull_k)
        self._compiled, self._surface, self._project = (
            CompiledCache(MAX_COMPILED),
            CompiledCache(MAX_COMPILED),
            CompiledCache(MAX_COMPILED),
        )
        self._surface_m_mm: float | None = None

    def frame_data(
        self,
        hand: Any,
        anchors: Any,
        object_sdf: Any = None,
        q_init: np.ndarray | None = None,
        other_hand: dict | None = None,
    ) -> dict:
        """The per-frame targets as arrays (initializer, pad anchors, object planes, priors)."""
        from emr.tasks.dexterous.costs import batch_pad_targets
        from emr.tasks.dexterous.object_parts import ConvexPartsObject
        from emr.tasks.dexterous.pseudo_object import (
            LocalPseudoObject,
            PseudoObject,
            build_pseudo_object,
        )

        cfg, robot, T = self.config, self.robot, hand.num_frames
        t0 = time.perf_counter()
        q_init = np.asarray(self.setup.initializer.initialize(hand) if q_init is None else q_init, np.float64)
        timing, t1 = {"init_s": time.perf_counter() - t0}, time.perf_counter()
        pads = self.setup.pad_anchors(hand, anchors)
        object_sdf = build_pseudo_object(hand, anchors, cfg) if object_sdf is None else object_sdf
        if not isinstance(object_sdf, (LocalPseudoObject, PseudoObject, ConvexPartsObject)):
            raise NotImplementedError("the frax solver needs a pseudo-object (convex hull) or a ConvexPartsObject")
        w_obj, E = cfg.object_weight(object_sdf.kind), batch_pad_targets(robot, cfg, pads)

        if isinstance(object_sdf, ConvexPartsObject):
            sel, Hp = object_sdf.parts_near(hand), object_sdf.equations.shape[1]
            Hp_pad = max(Hp, int(getattr(object_sdf, "max_planes", 32)) or 32)
            k_raw = max(1, int(sel.sum(1).max()))
            K = (
                (32 if k_raw <= 32 else (1 << int(math.ceil(math.log2(k_raw)))))
                if self.settings.plane_buckets
                else (1 << int(math.ceil(math.log2(k_raw))))
            )
            Wp, obj_parts = np.zeros((T, K, Hp_pad, 4)), np.zeros((T, K))
            Wp[..., 3] = -1e3
            if len((nz := np.nonzero(sel))[0]):
                t_idx, p_idx = nz
                slot, eq_s = np.cumsum(sel, axis=1)[t_idx, p_idx] - 1, object_sdf.equations[p_idx]
                Rs, os_ = (
                    (object_sdf.rotations[t_idx, p_idx], object_sdf.origins[t_idx, p_idx])
                    if object_sdf.per_part
                    else (object_sdf.rotations[t_idx], object_sdf.origins[t_idx])
                )
                Wp[t_idx, slot, :Hp, :3] = nw = np.einsum("mhk,mik->mhi", eq_s[..., :3], Rs)
                Wp[t_idx, slot, :Hp, 3], obj_parts[t_idx, slot] = (
                    np.where(eq_s[..., 3] <= -1e3 + 1e-9, -1e3, eq_s[..., 3] - np.einsum("mhi,mi->mh", nw, os_)),
                    1.0,
                )
            obj_n, obj_b, has_obj, (cen, rad) = (
                Wp[..., :3].reshape(T, -1, 3),
                Wp[..., 3].reshape(T, -1),
                np.ones(T),
                object_sdf.spheres(),
            )
        else:
            fh, hulls, centers, radii = (
                (
                    np.full(T, -1 if object_sdf.is_empty else 0),
                    ([] if object_sdf.is_empty else [object_sdf.hull]),
                    ([] if object_sdf.is_empty else [object_sdf.center]),
                    ([] if object_sdf.is_empty else [object_sdf.radius]),
                )
                if isinstance(object_sdf, PseudoObject)
                else (object_sdf.frame_hull, object_sdf.hulls, object_sdf.centers, object_sdf.radii)
            )
            H_raw = max((len(hulls[int(h)].equations) for h in np.unique(fh) if h >= 0), default=0)
            H = (
                plane_bucket(max(1, H_raw))
                if self.settings.plane_buckets
                else int(math.ceil(max(1, H_raw) / H_PAD) * H_PAD)
            )
            obj_n, obj_b, has_obj, cen, rad, obj_parts = (
                np.zeros((T, H, 3)),
                np.full((T, H), -1e3),
                np.zeros(T),
                np.zeros((T, 3)),
                np.zeros(T),
                np.ones((T, 1)),
            )
            for h_id in (int(h) for h in np.unique(fh) if h >= 0):
                ts, eq = np.flatnonzero(fh == h_id), hulls[h_id].equations
                obj_n[ts, : len(eq)] = nw = np.einsum("hk,tik->thi", eq[:, :3], object_sdf.rotations[ts])
                obj_b[ts, : len(eq)], has_obj[ts], cen[ts], rad[ts] = (
                    eq[None, :, 3] - np.einsum("thi,ti->th", nw, object_sdf.origins[ts]),
                    1.0,
                    np.einsum("tij,j->ti", object_sdf.rotations[ts], centers[h_id]) + object_sdf.origins[ts],
                    radii[h_id],
                )

        ccfg = {**{k: float(getattr(cfg, k)) for k in CFG_KEYS}, "m_self_mm": cfg.self_margin_mm, "w_obj": float(w_obj)}
        if self.settings.w_orient > 0:
            ccfg["w_orient"] = float(self.settings.w_orient)
        if isinstance(object_sdf, ConvexPartsObject):
            ccfg.update(
                parts_per_frame=float(self.settings.object_parts_per_frame),
                parts_reach_m=float(self.settings.object_parts_reach_m),
            )
        fr = {
            "active": pads["active"].astype(float),
            "c": E["c"],
            "d": E["d"],
            "rho": E["rho"],
            "alpha": E["alpha"],
            "psi": E["psi"],
            "apex_h": np.asarray(hand.palmar_apex(), np.float64),
            "normal_h": np.asarray(hand.pad_normals(), np.float64),
            "axis_h": np.asarray(hand.region_axes()[:, self.setup.style_regions], np.float64),
            "finger_w": E["finger_w"],
            "region_w": E["region_w"],
            "style_pads": np.repeat(E["style_pads"][None], T, 0),
            "obj_n": obj_n,
            "obj_b": obj_b,
            "obj_parts": obj_parts,
            "has_obj": has_obj,
            "obj_center": cen,
            "obj_radius": rad,
            "q_init": q_init,
            "prior_scale": prior_scale(q_init, ccfg, self.settings),
            "q_init_prev": q_init[np.maximum(np.arange(T) - 1, 0)],
            "free_a": free_weight(pads["active"], self.settings.free_ramp),
            "prior_wj_c": contact_joint_weight(pads["active"], robot.n_joints, self.settings.contact_wj),
            "orient_g": orient_gate(hand, anchors, robot, self.settings.orient_cos_lo, self.settings.orient_cos_hi)
            if self.settings.w_orient > 0
            else np.zeros((T, len(robot.pad_links))),
            "cap_t": follow_cap(q_init, ccfg, self.settings),
        }
        if other_hand is not None:
            fr.update(
                oh_p0=np.asarray(other_hand["p0"], np.float64),
                oh_p1=np.asarray(other_hand["p1"], np.float64),
                oh_r=np.asarray(other_hand["r"], np.float64),
            )
            ccfg["w_hh"], ccfg["hh_m_mm"] = float(other_hand["w"]), float(other_hand["margin_mm"])
        timing["setup_s"] = time.perf_counter() - t1
        return {"fr": fr, "cfg": ccfg, "pads": pads, "object_sdf": object_sdf, "w_obj": w_obj, "timing": timing}

    def compiled(self, cfg: dict, H: int, n_parts: int = 1) -> tuple[_Compiled, float]:
        """The compiled engine for this cost layout (built on first use); returns it and the seconds spent compiling."""
        key = (int(cfg.get("parts_per_frame", 0)), "w_hh" in cfg, H, n_parts)
        if (comp := self._compiled.lookup(key)) is not None:
            comp._last_cfg = cfg
            return comp, 0.0
        t0 = time.perf_counter()
        from emr.prep import fast_prep
        from emr.solvers.jax_setup import trim_heap

        if not fast_prep() and (len(self._surface) or len(self._project)):
            self._surface.clear()
            self._project.clear()
            gc.collect()
            jax.clear_caches()
            trim_heap()
        self._compiled.make_room()
        comp = self._compiled[key] = _build(self.fm, cfg, self.settings)
        comp._last_cfg = cfg
        return comp, time.perf_counter() - t0

    def warmup(self, data: dict, *, log_costs: bool = True) -> float:
        """Compile everything the clip will use (excluded from the solve time); returns seconds."""
        fr, cfg = data["fr"], data["cfg"]
        comp, _ = self.compiled(cfg, fr["obj_n"].shape[1], fr["obj_parts"].shape[1])
        need_score = log_costs and not getattr(comp, "_warm_score", False)
        if getattr(comp, "_warm", False) and not need_score:
            return 0.0
        t0, model, cfg_d = time.perf_counter(), self.model, _cfg_jax(cfg)
        frs, mask = pad_chunk(fr, np.arange(min(CHUNK, len(fr["q_init"]))))
        if not getattr(comp, "_warm", False):
            jax.block_until_ready(comp.chunk(init_carry(model), frs, mask, cfg_d))
            if comp.polish is not None:
                jax.block_until_ready(comp.polish(init_carry(model), dict(frs, q_ref=frs["q_init"]), mask, cfg_d))
            comp._warm = True
        if need_score:
            score_trajectory(model, cfg, fr, fr["q_init"][: min(CHUNK, len(fr["q_init"]))].copy(), comp)
            comp._warm_score = True
        return time.perf_counter() - t0

    def pipeline_steps(self) -> list[str]:
        """What the settings need from the clip pipeline (:mod:`.pipeline`) besides this solve."""
        st = self.settings
        return [
            n
            for n, on in (
                ("keypoint prior", st.init_source == "keypoints"),
                ("anchor depth band", st.anchor_max_depth_mm >= 0),
                ("surface polish grid", st.surface_iters > 0),
                ("open-object solid", st.cavity_plug_mm >= 0),
            )
            if on
        ]

    def release(self) -> None:
        """Drop the compiled programs (rebuilt, and warmed up again, on the next clip)."""
        from emr.solvers.jax_setup import trim_heap

        for c in (self._compiled, self._surface, self._project):
            c.clear()
        self._surface_m_mm = None
        gc.collect()
        jax.clear_caches()
        trim_heap()

    def retarget(
        self,
        hand: Any,
        anchors: Any,
        object_sdf: Any = None,
        *,
        q_init: np.ndarray | None = None,
        surface: tuple[Any, np.ndarray] | None = None,
        prepared: bool = False,
        verbose: bool = False,
        other_hand: dict | None = None,
        keep_state: bool = False,
        resume: dict | None = None,
        window: np.ndarray | None = None,
        window_opts: dict | None = None,
        project_object: Any = None,
        log_costs: bool = True,
        skip_project: bool = False,
    ) -> Any:
        """Retarget one hand clip (MANO hand, contact anchors) with the frax solver and return a RetargetResult.
        ``surface``: the object's signed-distance grid(s) and poses for the surface polish (skipped without it).
        """
        from emr.tasks.dexterous.filter import contact_blend, savgol_trajectory
        from emr.tasks.dexterous.pseudo_object import LocalPseudoObject
        from emr.tasks.dexterous.result import RetargetResult, solver_diagnostics

        if (steps := self.pipeline_steps()) and not prepared:
            raise RuntimeError(
                f"frax variant {self.variant!r} needs the clip pipeline ({', '.join(steps)}): call "
                "emr.tasks.dexterous.pipeline.DexterousPipeline.retarget_clip; "
                "FraxRetargeter.retarget alone would skip these steps"
            )
        cfg, robot, st, t_all = self.config, self.robot, self.settings, time.perf_counter()
        data = self.frame_data(hand, anchors, object_sdf, q_init, other_hand=other_hand)
        fr, ccfg, pads = data["fr"], data["cfg"], data["pads"]
        self._last_fr = fr
        timing: dict[str, Any] = {**data["timing"], "compile_s": self.warmup(data, log_costs=log_costs)}
        comp, _ = self.compiled(ccfg, fr["obj_n"].shape[1], fr["obj_parts"].shape[1])
        T, windowed = len(fr["q_init"]), resume is not None and window is not None
        if windowed and (st.polish or len(resume["R"]["q"]) != T):
            raise ValueError(
                "a windowed re-solve needs the state of the same clip and settings without the polish pass "
                "(FraxSettings.polish)"
            )
        t2 = time.perf_counter()
        if windowed:
            R, wstats = solve_window(self.fm, fr, comp, resume["R"], window, cfg=ccfg, **(window_opts or {}))
            timing["window"] = {k: v for k, v in wstats.items() if k != "pass1_s"}
        else:
            R, _ = solve_clip(self.fm, ccfg, st, fr, comp)
        timing["solve_s"], q_raw, lower, upper = time.perf_counter() - t2, R["q"], robot._q_lo_np, robot._q_hi_np
        t3, frame, held = time.perf_counter(), None, None
        if (
            st.filter_frame == "object"
            and getattr(object_sdf, "kind", "") == "mesh"
            and not getattr(object_sdf, "per_part", False)
        ):
            frame = (np.asarray(object_sdf.rotations)[:T], np.asarray(object_sdf.origins)[:T])
            if st.filter_frame_window > 0:
                from scipy.spatial.transform import Rotation

                from emr.tasks.dexterous.filter import blend_pose, follow_weight, smooth_pose

                q0, held, raw = (
                    np.asarray(fr["q_init"], np.float64),
                    np.any(np.asarray(pads["active"], bool), axis=1),
                    frame,
                )
                frame = smooth_pose(
                    *frame,
                    st.filter_frame_window,
                    ref=(Rotation.from_rotvec(q0[:, 3:6]).as_matrix(), q0[:, :3]),
                    held=held,
                )[:2]
                if st.filter_frame_follow and getattr(hand, "keypoints", None) is not None:
                    frame = blend_pose(
                        *raw, *frame, follow_weight(*raw, *frame, np.asarray(hand.keypoints, np.float64)[:T], held)
                    )
        q = (
            savgol_trajectory(q_raw, cfg.sg_window, cfg.sg_order, cfg.sg_mode, frame)
            if cfg.use_filter
            else savgol_trajectory(q_raw, 1, 0)
        )
        if cfg.use_filter and held is not None:
            q = contact_blend(
                q, savgol_trajectory(q_raw, cfg.sg_window, cfg.sg_order, cfg.sg_mode), held, cfg.sg_window
            )
        q[:, 6:], timing["filter_s"] = np.clip(q[:, 6:], lower, upper), time.perf_counter() - t3
        if st.polish:
            t5 = time.perf_counter()
            q = polish_clip(self.model, fr, q, comp, cfg=ccfg)
            timing["polish_s"] = time.perf_counter() - t5
            timing["solve_s"] += timing["polish_s"]
            t6 = time.perf_counter()
            q = (
                savgol_trajectory(q, st.polish_sg_window, cfg.sg_order, cfg.sg_mode, frame)
                if st.polish_sg_window > 1
                else savgol_trajectory(q, 1, 0)
            )
            q[:, 6:], timing["filter_s"] = (
                np.clip(q[:, 6:], lower, upper),
                timing["filter_s"] + time.perf_counter() - t6,
            )

        terms = terms_init = None
        if log_costs:
            t4 = time.perf_counter()
            terms, terms_init = (
                score_trajectory(self.model, ccfg, fr, q_raw, comp),
                score_trajectory(self.model, ccfg, fr, fr["q_init"], comp),
            )
            timing["score_s"] = time.perf_counter() - t4
        comp = None

        surface_info = surface_state = None
        if st.surface_iters > 0 and surface is not None:
            from emr.prep import fast_prep
            from emr.solvers.jax_setup import trim_heap
            from emr.tasks.dexterous.surface_polish import CHUNK as POLISH_CHUNK
            from emr.tasks.dexterous.surface_polish import (
                TAIL_CHUNK,
                apply_change,
                grid_args,
                info_smooth,
                make_apply,
                make_far_test,
                make_polish,
                prior_weights,
                surface_polish,
            )
            from emr.tasks.dexterous.surface_polish import pose_args as surface_pose_args

            grid, obj_poses = surface
            bodies = isinstance(grid, (list, tuple))
            smooth = (st.surface_smooth_bodies or st.surface_smooth) if bodies else st.surface_smooth
            if smooth not in ("sg", "info"):
                raise ValueError(f"surface_smooth(_bodies) must be 'sg' or 'info', not {smooth!r}")
            st = replace(st, surface_wt=float(st.surface_wt_bodies)) if (bodies and st.surface_wt_bodies >= 0) else st
            info_mode, skip_far, pose_args = smooth == "info", st.surface_skip_far_mm >= 0, surface_pose_args(obj_poses)
            g_args = grid_args(grid)
            far_grid, tc = (g_args if skip_far else None), time.perf_counter()
            sig = (
                info_mode,
                skip_far,
                float(st.surface_wt),
                tuple((tuple(np.shape(a)), str(getattr(a, "dtype", type(a).__name__))) for a in g_args),
                np.shape(pose_args[0])[1:],
                np.shape(q)[1:],
                tuple(np.shape(fr["c"])[1:]),
            )
            if (progs := self._surface.lookup(sig)) is None:
                if not fast_prep() and not keep_state and not windowed and (len(self._compiled) or len(self._project)):
                    self._compiled.clear()
                    self._project.clear()
                    gc.collect()
                    jax.clear_caches()
                    trim_heap()
                self._surface.make_room()
                self._surface_m_mm = cfg.self_margin_mm if self._surface_m_mm is None else self._surface_m_mm
                progs = self._surface[sig] = {
                    "fn": make_polish(self.fm, st, self._surface_m_mm, hessian=info_mode),
                    "apply": make_apply(self.fm) if info_mode else None,
                    "far": make_far_test(self.fm) if skip_far else None,
                }
            if not progs.get("warm"):
                for size in (POLISH_CHUNK, TAIL_CHUNK):
                    surface_polish(progs["fn"], q, fr, grid, obj_poses, np.zeros(size, int), hessian=info_mode)
                if info_mode:
                    apply_change(progs["apply"], q[:1], np.zeros((1, self.fm.m.nv)))
                far_fn = progs["far"]
                if skip_far and far_fn is not None and far_grid is not None:
                    z = np.zeros(CHUNK, int)
                    far_fn(q[z], pose_args[0][z], pose_args[1][z], *far_grid).block_until_ready()
                progs["warm"] = True
            timing["compile_s"] += time.perf_counter() - tc

            t7, frames, n_pass = time.perf_counter(), None, max(1, st.surface_passes)
            track = info_mode and n_pass == 1 and (keep_state or windowed)
            base_s = resume.get("surface") if (windowed and track) else None
            changed = np.flatnonzero(np.any(q != base_s["q_in"], axis=1)) if base_s is not None else None
            q_in, lb, tf = (q.copy() if track else None), None, time.perf_counter()
            far_fn = progs["far"]
            if skip_far and far_fn is not None and far_grid is not None:
                todo, lb = (
                    (np.arange(T) if base_s is None else changed),
                    (np.array(base_s["lb"], copy=True) if base_s is not None else np.zeros(T)),
                )
                for a in range(0, len(todo), CHUNK):
                    part = todo[a : a + CHUNK]
                    idx = np.r_[part, np.full(CHUNK - len(part), part[-1])]
                    lb[part] = np.asarray(far_fn(q[idx], pose_args[0][idx], pose_args[1][idx], *far_grid))[: len(part)]
                frames = np.flatnonzero(lb <= st.surface_skip_far_mm)
            sub: dict[str, float] = {"far_s": time.perf_counter() - tf}
            z_info = {
                "depth_mm_max_before": 0.0,
                "depth_mm_max_after": 0.0,
                "depth_mm_mean_before": 0.0,
                "depth_mm_mean_after": 0.0,
            }
            for k in range(n_pass):
                if info_mode:
                    sel = np.arange(T) if frames is None else frames
                    if not track and len(sel) == 0:
                        q_new, info_k = q.copy(), dict(z_info)
                    else:
                        redo, n_v = (
                            (
                                (sel if base_s is None or changed is None else np.intersect1d(sel, changed))
                                if track
                                else sel
                            ),
                            self.fm.m.nv,
                        )
                        dl, Hh = (
                            (np.zeros((T, n_v)), np.zeros((T, n_v, n_v)))
                            if base_s is None
                            else (np.array(base_s["delta"], copy=True), np.array(base_s["H"], copy=True))
                        )
                        d0, d1, pol = (
                            *(
                                (np.zeros(T), np.zeros(T))
                                if base_s is None
                                else (np.array(base_s["d0"], copy=True), np.array(base_s["d1"], copy=True))
                            ),
                            np.zeros(T, bool),
                        )
                        pol[sel], tf = True, time.perf_counter()
                        if len(redo):
                            _, info_r, (dl_r, H_r, _), (d0_r, d1_r) = surface_polish(
                                progs["fn"],
                                q,
                                fr,
                                grid,
                                obj_poses,
                                None if (not track and frames is None) else redo,
                                hessian=True,
                                per_frame=True,
                            )
                            dl[redo], Hh[redo], d0[redo], d1[redo] = dl_r[redo], H_r[redo], d0_r, d1_r
                        dl[~pol], Hh[~pol], sub["terms_s"] = (
                            0.0,
                            0.0,
                            sub.get("terms_s", 0.0) + time.perf_counter() - tf,
                        )
                        info_k = (
                            {
                                "depth_mm_max_before": float(d0[sel].max()),
                                "depth_mm_max_after": float(d1[sel].max()),
                                "depth_mm_mean_before": float(np.maximum(d0[sel], 0).mean()),
                                "depth_mm_mean_after": float(np.maximum(d1[sel], 0).mean()),
                            }
                            if (track and len(sel))
                            else (dict(z_info) if not len(sel) else info_r)
                        )
                        tf = time.perf_counter()
                        v = info_smooth(dl, Hh, pol, prior_weights(st, self.fm.m.n_joints), st.surface_info_lambda)
                        sub["smooth_s"], tf = sub.get("smooth_s", 0.0) + time.perf_counter() - tf, time.perf_counter()
                        q_new = apply_change(progs["apply"], q, v)
                        sub["apply_s"] = sub.get("apply_s", 0.0) + time.perf_counter() - tf
                        if track:
                            surface_state = {"q_in": q_in, "lb": lb, "delta": dl, "H": Hh, "d0": d0, "d1": d1}
                            if windowed:
                                timing["window"]["surface_frames_redone"] = int(len(redo))
                else:
                    tf = time.perf_counter()
                    q_new, info_k = surface_polish(progs["fn"], q, fr, grid, obj_poses, frames)
                    sub["terms_s"] = sub.get("terms_s", 0.0) + time.perf_counter() - tf
                    if st.surface_sg_window > 1 and T > st.surface_sg_window:
                        q_new = q + savgol_filter(q_new - q, st.surface_sg_window, 2, axis=0, mode="interp")
                q = np.concatenate([q_new[:, :6], np.clip(q_new[:, 6:], lower, upper)], axis=1)
                surface_info = (
                    info_k
                    if k == 0
                    else {
                        **surface_info,
                        "depth_mm_max_after": info_k["depth_mm_max_after"],
                        "depth_mm_mean_after": info_k["depth_mm_mean_after"],
                    }
                )
            timing["surface_s"], timing["surface_parts"] = time.perf_counter() - t7, sub
            surface_info = (
                surface_info if frames is None else {**surface_info, "skipped_far_frac": 1.0 - len(frames) / max(T, 1)}
            )
            timing["solve_s"] += timing["surface_s"]

        project_info, proj_obj = None, (object_sdf if project_object is None else project_object)
        if not skip_project and st.parts_project_iters > 0 and proj_obj is not None and hasattr(proj_obj, "num_parts"):
            from emr.prep import fast_prep
            from emr.solvers.jax_setup import trim_heap

            if not fast_prep() and not keep_state and not windowed and (len(self._compiled) or len(self._surface)):
                self._compiled.clear()
                self._surface.clear()
                gc.collect()
                jax.clear_caches()
                trim_heap()
            q, project_info, proj_c, proj_s = self.project_trajectory(q, fr, proj_obj)
            timing["compile_s"] += proj_c
            timing["project_s"] = proj_s
            timing["solve_s"] += proj_s
        timing["fps"] = T / timing["solve_s"] if timing["solve_s"] > 0 else float("inf")

        act, object_sdf = pads["active"].astype(bool), data["object_sdf"]
        object_info: dict[str, Any] = {
            "kind": object_sdf.kind,
            "w_obj": data["w_obj"],
            "num_points": len(object_sdf.points_local),
            "empty": object_sdf.is_empty,
        }
        if isinstance(object_sdf, LocalPseudoObject):
            object_info["local_hulls"] = object_sdf.info()
        elif hasattr(object_sdf, "num_parts"):
            object_info["parts"] = object_sdf.info()

        if log_costs:
            assert terms is not None and terms_init is not None
            s_loc, s_world = (
                np.where(act[..., None], terms["s_local"], np.nan),
                np.where(act[..., None], terms["s_world"], np.nan),
            )
            log = [
                dict(
                    frame=t,
                    pads=np.flatnonzero(act[t]).tolist(),
                    total=float(terms["total"][t]),
                    contact=float(terms["contact"][t]),
                    style=float(terms["style"][t]),
                    smooth=float(terms["smooth"][t]),
                    collision=float(terms["collision"][t]),
                    max_penetration_mm=float(terms["max_penetration_mm"][t]),
                    min_palm_gap_lb_mm=float(terms["palm_gap_lb_mm"][t]),
                    feasible=bool(R["viol"][t] <= 0.0),
                    merit=float(R["merit"][t]),
                    internal_cost=float(R["internal_cost"][t]),
                    merit_card_total=float(R["total"][t]),
                    iterations=int(R["iters"][t]),
                    accepted=int(R["n_acc"][t]),
                    rescued=bool(R["rescued"][t]),
                    all_rejected_iterations=0,
                    init_rejected=bool(
                        terms_init["max_penetration_mm"][t] > cfg.delta_max_mm
                        or terms_init["palm_gap_lb_mm"][t] < cfg.m_mm
                    ),
                    init_max_penetration_mm=float(terms_init["max_penetration_mm"][t]),
                    init_min_palm_gap_mm=float(terms_init["palm_gap_lb_mm"][t]),
                    hard_allow_mm=cfg.delta_max_mm,
                )
                for t in range(T)
            ]
            if hand.num_vertices > 0 and hand.faces.shape[0] > 0:
                object_info["human_penetration_mm"] = object_sdf.human_penetration(hand) * 1000.0
            diag = {
                **solver_diagnostics(log, object_info, act, cfg, has_object=True),
                "frax_variant": self.variant,
                "iterations_mean": float(np.mean(R["iters"])),
                "merit_vs_card_total_maxrel": float(
                    np.max(np.abs(R["total"] - terms["total"]) / np.maximum(np.abs(terms["total"]), 1.0))
                ),
            }
        else:
            timing["score_s"], log, s_loc = 0.0, [], np.where(act[..., None], R["s_loc"], np.nan)
            Tp = robot.link_poses_np(q_raw)[:, robot.pad_link_index.cpu().numpy()]
            s_world = np.where(
                act[..., None], np.einsum("tfij,tfj->tfi", Tp[..., :3, :3], R["s_loc"]) + Tp[..., :3, 3], np.nan
            )
            diag = {
                **solver_diagnostics(log, object_info, act, cfg, has_object=True),
                "feasible_frames": float(np.mean(R["viol"] <= 0.0)),
                "frax_variant": self.variant,
                "iterations_mean": float(np.mean(R["iters"])),
            }

        timing["total_s"], timing["seconds_per_frame"] = time.perf_counter() - t_all, timing["solve_s"] / max(T, 1)
        if verbose:
            print(
                f"frax[{self.variant}] {T} frames, solve {timing['solve_s']:.2f}s ({timing['fps']:.1f} FPS), compile "
                f"{timing['compile_s']:.1f}s"
            )
        extra_diag = {
            **diag,
            **({"surface_polish": surface_info} if surface_info is not None else {}),
            **({"parts_project": project_info} if project_info is not None else {}),
        }
        from emr.solvers.jax_setup import trim_heap

        trim_heap()
        return RetargetResult(
            q=q,
            q_raw=q_raw,
            q_init=fr["q_init"],
            s_star_local=s_loc,
            s_star_world=s_world,
            active_pads=act.copy(),
            pad_c=pads["c"],
            pad_d=pads["d"],
            pad_force=pads["force"],
            cost_log=log,
            timing=timing,
            pad_links=list(robot.pad_links),
            config={**cfg.to_dict(), "frax": {**self.settings.__dict__, "variant": self.variant}},
            object_info=object_info,
            diagnostics=extra_diag,
            state={"R": R, "surface": surface_state, "fr": fr} if keep_state else None,
        )

    def project_trajectory(self, q: np.ndarray, fr: dict, proj_obj: Any) -> tuple[np.ndarray, dict, float, float]:
        """Convex-parts clearance projection (``parts_project_*``) of the trajectory ``q``; returns the projected
        trajectory, its info, compile and run seconds.
        """
        from emr.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
        from emr.tasks.dexterous.parts_collision import (
            project_parts_trajectory,
            robot_hull_collision,
        )

        if self._hull_collision is None:
            kmap = KEYPOINT_MAPS.get(str(self.robot.config.name))
            self._hull_collision = robot_hull_collision(self.robot, kmap.collision_excluded if kmap is not None else ())
        tp = time.perf_counter()
        q_out, info, proj_compile_s = project_parts_trajectory(
            self._project,
            self.fm,
            self._hull_collision,
            self.settings,
            q,
            fr,
            proj_obj,
            self.robot._q_lo_np,
            self.robot._q_hi_np,
            m_mm=float(self.config.m_mm),
            m_self_mm=self.config.m_self_mm,
        )
        return q_out, info, proj_compile_s, max(0.0, time.perf_counter() - tp - proj_compile_s)


__all__ = ["FastModel", "FraxRetargeter", "FraxSettings", "frax_settings"]
