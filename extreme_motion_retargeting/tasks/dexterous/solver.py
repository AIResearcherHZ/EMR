"""CARD's per-frame objective (Eq. 1) solved with frax / JAX: the frax solver of the dexterous task.

``FraxRetargeter(robot, config, variant="fast").retarget(hand, anchors)`` returns a
:class:`extreme_motion_retargeting.tasks.dexterous.result.RetargetResult`. The per-clip
preprocessing (geometric initializer, anchors merged to pads, Eq. 2 fractions, pseudo-object,
style targets, ``FrameTargets``) comes from
:class:`extreme_motion_retargeting.tasks.dexterous.setup.DexterousSetup`; the sequential state is
``q^-``, the anti-slip state and the feasible box (joint limits and velocity caps), and the output
is Savitzky-Golay filtered. Runs on the CPU in float64 on one thread.

Per frame, a trust-region SQP built from frax's pieces (FK, joint Jacobians, quaternion
``integrate``) and ElastiQP:

1. Selection pass at the current pose (no gradient): Eq. 2 sample per active pad; hull depth of the
   hand samples in clusters that can reach inside the frame's hull (exact); the near samples and
   their binding hull plane; the palm-gap sample per tested link.
2. Merit = Eq. 1 (exact, all hand samples in the barrier) + solver-side priors (a wrist prior
   toward the warm start, active where the demonstrating wrist moves about as fast as the
   velocity cap, and the priors of :class:`FraxSettings`; not part of the reported objective) +
   1e9 x the hard-test violation (mm). A trial pose is accepted only if the merit drops.
3. Analytic Jacobian of every residual and hard-test row (point rows J_v - [p - o]_x J_w, direction
   rows, a sliding-contact model of the Eq. 2 selection, capsule closest points, hull and palm
   planes); QP with the residual Gauss-Newton model, elastic hard-test rows tightened by a margin,
   and one bound pair per velocity component (the feasible box intersected with the trust region).
4. Start q^- + (q^init[t] - q^init[t-1]); a rescue from q^- and then q^init[t] when the result
   fails a hard test; anchor-free frames get at most ``free_iters`` iterations.

After the output filter, the presets add a polish pass (``FraxSettings.polish``) or the surface
polish against the object mesh (:mod:`.surface_polish`). The presets of :func:`frax_settings` carry
four exact speedups that leave the trajectory unchanged (only the work per frame drops):

* ``lazy_merit``: every merit term is >= 0, so a trial whose residual rows (which need only the
  Eq. 2 samples) already reach the current merit is rejected without the hull-depth and palm-gap
  queries;
* ``cull_min``: the culled hull-depth query runs on the smallest cluster-count bucket (8, 16, 32,
  48, ...) that holds every cluster that can reach inside the hull;
* ``plane_buckets``: hull planes are padded to 16, 24, 32, 48, 64, 96, ... instead of multiples of 64
  (padded planes never bind);
* ``pad_clusters``: the Eq. 2 nearest sample is searched in the samples of the 8 pad clusters
  nearest the aim, with a bound check that falls back to the full search.

The presets are also stored in the task configs (``configs/dexterous/mano_to_<robot>.json``).
"""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.signal import savgol_filter  # imported here, not in the timed solve (its first import takes ~1-2 s)

from extreme_motion_retargeting.tasks.dexterous import model as M  # sets JAX to CPU / float64 / one thread before importing it

import jax
import jax.numpy as jnp

MM = M.MM
CHUNK = 64  # frames per compiled scan chunk
MAX_COMPILED = 8  # compiled sets (one per objective config and hull-plane count) kept per retargeter, memory
# maps permitting (jax_setup.CompiledCache, budget shared by the process): a dataset's objects need about six
# (part-count buckets)
H_PAD = 64  # hull planes are padded to a multiple of this (padded planes never bind)


# --------------------------------------------------------------------------- settings
# FraxSettings / frax_settings live in config.py (no JAX import); re-exported here.
from extreme_motion_retargeting.tasks.dexterous.config import FraxSettings, frax_settings  # noqa: E402


# --------------------------------------------------------------------------- helpers
def skew(a):
    z = jnp.zeros(a.shape[:-1])
    return jnp.stack([jnp.stack([z, -a[..., 2], a[..., 1]], -1), jnp.stack([a[..., 2], z, -a[..., 0]], -1),
                      jnp.stack([-a[..., 1], a[..., 0], z], -1)], -2)


def clusters_of(points: np.ndarray, link: np.ndarray, size: int, pad: int):
    """Recursive bisection of each link's samples into clusters of <= size samples: members
    [C, pad] (padded with the first member), mask, link-local centre, radius, link."""
    members, centres, radii, links = [], [], [], []

    def split(idx):
        if len(idx) <= size:
            return [idx]
        p = points[idx]
        ax = int(np.argmax(p.max(0) - p.min(0)))
        o = idx[np.argsort(p[:, ax], kind="stable")]
        h = len(o) // 2
        return split(o[:h]) + split(o[h:])

    for l in np.unique(link):
        for g in split(np.flatnonzero(link == l)):
            c = points[g].mean(0)
            members.append(np.r_[g, np.full(pad - len(g), g[0])])
            centres.append(c)
            radii.append(np.linalg.norm(points[g] - c, axis=1).max())
            links.append(l)
    mem = np.stack(members)
    mask = np.zeros(mem.shape, bool)
    for i, g in enumerate(members):
        mask[i, : int(np.sum(np.r_[True, g[1:] != g[0]]))] = True
    return mem, mask, np.stack(centres), np.asarray(radii), np.asarray(links)


def segment_params(p0, p1, q0, q1, eps=1e-12):
    """Closest-point parameters of :func:`extreme_motion_retargeting.tasks.dexterous.model.segment_segment_distance`."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = jnp.sum(d1 * d1, -1)
    e = jnp.sum(d2 * d2, -1)
    b = jnp.sum(d1 * d2, -1)
    c = jnp.sum(d1 * r, -1)
    f = jnp.sum(d2 * r, -1)
    a_s, e_s = jnp.maximum(a, eps), jnp.maximum(e, eps)
    q_point = e <= eps
    denom = a * e - b * b
    parallel = denom <= eps * a_s * e_s
    s = jnp.where(parallel, 0.0, (b * f - c * e) / jnp.where(parallel, 1.0, denom))
    s = jnp.clip(s, 0.0, 1.0)
    t = (b * s + f) / e_s
    s = jnp.where(t < 0, jnp.clip(-c / a_s, 0.0, 1.0), jnp.where(t > 1, jnp.clip((b - c) / a_s, 0.0, 1.0), s))
    t = jnp.clip(t, 0.0, 1.0)
    s = jnp.where(q_point, jnp.clip(-c / a_s, 0.0, 1.0), s)
    t = jnp.where(q_point, 0.0, t)
    return s, t


def feasible_box(model, q_prev, has_prev, cfg, steps=1.0, cap_t=None):
    """The feasible set (``DexterousSetup.feasible_box``) as bounds; ``steps`` widens the caps;
    ``cap_t`` replaces the wrist-translation cap (per frame, see ``FraxSettings.follow_cap``)."""
    big = 1e3
    lo = jnp.concatenate([jnp.full(6, -big), jnp.asarray(model.q_lower)])
    hi = jnp.concatenate([jnp.full(6, big), jnp.asarray(model.q_upper)])
    ct = cfg["vel_cap_t_m"] if cap_t is None else cap_t
    cap = steps * jnp.concatenate([jnp.full(3, ct), jnp.full(3, big),
                                   jnp.full(model.n_joints, cfg["vel_cap_theta_rad"])])
    lo2 = jnp.maximum(lo, q_prev - cap)
    hi2 = jnp.maximum(jnp.minimum(hi, q_prev + cap), lo2)
    return jnp.where(has_prev > 0, lo2, lo), jnp.where(has_prev > 0, hi2, hi)


REF_KEYS = ("active", "c", "d", "rho", "alpha", "psi", "apex_h", "normal_h", "axis_h", "finger_w", "region_w",
            "obj_n", "obj_b", "obj_parts", "has_obj", "style_pads", "obj_center", "obj_radius", "orient_g")


OTHER_HAND_KEYS = ("oh_p0", "oh_p1", "oh_r")  # the other hand's capsules of a two-hand solve (per frame)


def frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg):
    """Targets of one frame plus the sequential state (feasible box around ``q^-``)."""
    lo, hi = feasible_box(model, q_prev, has_prev, cfg, cap_t=fr.get("cap_t"))
    ref = {k: fr[k] for k in REF_KEYS + (OTHER_HAND_KEYS if "oh_p0" in fr else ())}
    ref.update(q_prev=q_prev, has_prev=has_prev, prev_s=prev_s, prev_valid=prev_active * fr["active"] * has_prev,
               lo=lo, hi=hi, prior_q=q_prev, prior_wt=jnp.zeros(()), prior_wr=jnp.zeros(()),
               prior_wj=jnp.zeros(model.n_joints),
               dq_ref=jnp.zeros_like(q_prev))
    k = int(cfg.get("parts_per_frame", 0))
    n_parts = fr["obj_parts"].shape[-1]
    if 0 < k < n_parts:
        # Real-object parts: keep the k parts nearest the robot hand at the previous solution
        # (the initializer on the first frame), by a plane bound from the link origins; parts
        # farther than parts_reach_m stay off. The frame's solve and merit use these parts.
        q_sel = jnp.where(has_prev > 0, q_prev, fr["q_init"]) if "q_init" in fr else q_prev
        pts = model.poses_card(q_sel)[:, :3, 3]
        n = fr["obj_n"].reshape(n_parts, -1, 3)
        b = fr["obj_b"].reshape(n_parts, -1)
        bound = jnp.min(jnp.max(jnp.einsum("lj,phj->lph", pts, n) + b[None], -1), 0)
        bound = jnp.where(fr["obj_parts"] > 0, bound, jnp.inf)
        ids = jnp.argsort(bound)[:k]
        keep = (fr["obj_parts"][ids] > 0) & (bound[ids] < cfg.get("parts_reach_m", 0.08))
        ref.update(obj_n=n[ids].reshape(-1, 3), obj_b=b[ids].reshape(-1), obj_parts=keep.astype(n.dtype))
    return ref


def warm_start(q_prev, q_init, has_prev, a):
    """The warm start ``a q^- + (1 - a) q^init`` (omega^init re-charted next to omega^-)."""
    qi = q_init.at[3:6].set(M.aa_nearest(q_init[3:6], q_prev[3:6]))
    return jnp.where(has_prev > 0, a * q_prev + (1.0 - a) * qi, q_init)


def prior_scale(q_init, cfg, st: FraxSettings) -> np.ndarray:
    """Per-frame weight scale of the wrist prior: a ramp in the initializer wrist's speed (largest
    axis per frame / velocity cap) from ``adapt_lo`` (0) to ``adapt_hi`` (1)."""
    sp = np.r_[0.0, np.abs(np.diff(q_init[:, :3], axis=0)).max(1)] / cfg["vel_cap_t_m"]
    return np.clip((sp - st.adapt_lo) / (st.adapt_hi - st.adapt_lo), 0.0, 1.0)


def follow_cap(q_init, cfg, st: FraxSettings) -> np.ndarray:
    """Per-frame wrist-translation cap: ``vel_cap_t_m``, raised to ``follow_cap`` x the
    initializer wrist's step (largest axis) where the human wrist moves faster than the cap."""
    cap = np.full(len(q_init), cfg["vel_cap_t_m"])
    if st.follow_cap > 0:
        step = np.r_[0.0, np.abs(np.diff(q_init[:, :3], axis=0)).max(1)]
        cap = np.maximum(cap, st.follow_cap * step)
    return cap


def orient_gate(hand: Any, anchors: Any, robot: Any, lo: float, hi: float) -> np.ndarray:
    """``[T, F]`` weight of the pad orientation rows: 1 where the human pressed with the pad, 0 on
    a lateral or dorsal human contact. The cosine between an active region's push direction and
    the region's palmar normal (App. A chart), maximised over the pad's regions, ramps from ``lo``
    to ``hi``."""
    from extreme_motion_retargeting.contact.anchors import region_charts

    rot, _ = region_charts(hand)
    names = list(anchors.region_names)
    cos_r = np.einsum("trj,trj->tr", np.asarray(anchors.d, np.float64), rot[..., 2])
    act = np.asarray(anchors.active, bool)
    T, F = act.shape[0], len(robot.pad_links)
    g = np.zeros((T, F))
    for f in range(F):
        idx = [names.index(r) for r in robot.pad_regions[f] if r in names]
        if not idx:
            continue
        c = np.where(act[:, idx], cos_r[:, idx], -np.inf).max(1)
        g[:, f] = np.clip((c - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    return g


def contact_joint_weight(active: np.ndarray, n_joints: int, w: float) -> np.ndarray:
    """``[T, n_joints]`` joint prior weight on anchor frames (``FraxSettings.contact_wj``)."""
    return np.full((len(active), n_joints), float(w), dtype=np.float64)


def free_weight(active: np.ndarray, ramp: int) -> np.ndarray:
    """Per-frame weight of the no-contact prior: 0 on frames with an active anchor, rising
    linearly to 1 at ``ramp`` frames from the nearest one (1 everywhere without anchors)."""
    act = np.asarray(active, bool).reshape(len(active), -1).any(1)
    T = len(act)
    if not act.any():
        return np.ones(T)
    idx = np.flatnonzero(act)
    d = np.abs(np.arange(T)[:, None] - idx[None]).min(1)
    return np.clip(d / max(int(ramp), 1), 0.0, 1.0)


def plane_bucket(n: int) -> int:
    """Padded hull-plane count: the smallest of 16, 24, 32, 48, 64, 96, ... that holds ``n``
    (at most 1.5x the planes, few distinct compiled shapes)."""
    b = 16
    while True:
        for c in (b, b * 3 // 2):
            if n <= c:
                return c
        b *= 2


def init_carry(model):
    F = model.n_pad
    return (jnp.zeros(6 + model.n_joints), jnp.zeros((F, 3)), jnp.zeros(F), jnp.zeros(()))


# --------------------------------------------------------------------------- fast model
class FastModel:
    """:class:`extreme_motion_retargeting.tasks.dexterous.model.HandModel` plus the culling clusters, frax kinematics with joint
    Jacobians and the analytic Jacobian of the rows of :func:`extreme_motion_retargeting.tasks.dexterous.model.merged_rows`."""

    def __init__(self, model: M.HandModel, cluster_size: int = 32, cull_k: int = 48):
        self.m = model
        body = []
        for kind, i, _ in model.link_src:
            body.append(5 if kind == "base" else i if kind == "joint" else body[i])
        self.body = np.asarray(body)
        mem, mask, cen, rad, cl = clusters_of(np.asarray(model.surf), np.asarray(model.surf_link), cluster_size,
                                              cluster_size)
        self.cl_mem, self.cl_mask = jnp.asarray(mem), jnp.asarray(mask)
        self.cl_cen, self.cl_rad, self.cl_link = jnp.asarray(cen), jnp.asarray(rad), np.asarray(cl)
        self.n_clusters = len(cen)
        self.cull_k = min(int(cull_k), self.n_clusters)
        # One bounding sphere per link of its surface samples (link frame): the far-hand test.
        surf, link = np.asarray(model.surf), np.asarray(model.surf_link)
        lk = np.unique(link)
        lc = np.stack([0.5 * (surf[link == l].min(0) + surf[link == l].max(0)) for l in lk])
        lr = np.asarray([np.linalg.norm(surf[link == l] - c, axis=1).max() for l, c in zip(lk, lc, strict=True)])
        self.lk_link, self.lk_cen, self.lk_rad = lk, jnp.asarray(lc), jnp.asarray(lr)
        # Per pad, clusters of its valid samples (pad_nearest): members [F, C, size], centre, radius.
        pts, valid = np.asarray(model.pad_pts), np.asarray(model.solver_mask)
        per = []
        for f in range(len(pts)):
            idx = np.flatnonzero(valid[f])
            mem, _, cen, rad, _ = clusters_of(pts[f][idx], np.zeros(len(idx), int), cluster_size, cluster_size)
            per.append((idx[mem], cen, rad))
        C = max(len(c) for _, c, _ in per)
        pm, pc, pr = np.zeros((len(pts), C, cluster_size), int), np.full((len(pts), C, 3), 1e3), np.zeros((len(pts), C))
        for f, (mem, cen, rad) in enumerate(per):
            pm[f], pm[f, : len(mem)], pc[f, : len(cen)], pr[f, : len(rad)] = mem[0, 0], mem, cen, rad
        self.pad_cl_mem, self.pad_cl_cen, self.pad_cl_rad = jnp.asarray(pm), jnp.asarray(pc), jnp.asarray(pr)

    def pad_nearest(self, ids, aim, active, m: int, fallback):
        """Eq. 2 sample (``argmin |s|^2 - 2 aim . s`` over the valid samples) of pads ``ids`` from the
        samples of the ``m`` clusters nearest ``aim``. Exact: if for an active pad the next cluster
        could hold a nearer sample, ``fallback(None)`` (the full search) is returned instead."""
        model = self.m
        lb = jnp.linalg.norm(self.pad_cl_cen[ids] - aim[:, None], axis=-1) - self.pad_cl_rad[ids]  # [A, C]
        neg, top = jax.lax.top_k(-lb, m + 1)
        cand = jnp.take_along_axis(self.pad_cl_mem[ids], top[:, :m, None], 1).reshape(len(ids), -1)  # [A, M]
        p = model.pad_pts[ids[:, None], cand]
        score = model.pad_pts_sq[ids[:, None], cand] - 2.0 * jnp.einsum("fk,fsk->fs", aim, p)
        smin = jnp.min(score, -1)
        best = jnp.min(jnp.where(score == smin[:, None], cand, jnp.iinfo(jnp.int64).max), -1)  # lowest index on ties
        dist = jnp.sqrt(jnp.maximum(smin + jnp.sum(aim * aim, -1), 0.0))
        ok = jnp.all((-neg[:, m] > dist + 1e-9) | (active <= 0))
        out = jnp.zeros(model.n_pad, jnp.int64).at[ids].set(best.astype(jnp.int64))
        return jax.lax.cond(ok, lambda _: out, fallback, None)

    def kin(self, x):
        rb = self.m.robot
        tfs = rb.joint_to_world_transforms(x)
        Jv, Jw = M.joint_jacobians(rb, x, tfs)  # [nv, 3, nv]: origin velocity / angular velocity
        P = []
        for kind, i, origin in self.m.link_src:
            P.append(P[i] @ jnp.asarray(origin) if kind == "fixed" else tfs[i])
        return jnp.stack(P), Jv[self.body], Jw[self.body], tfs[self.body, :3, 3]

    def cluster_bound(self, P, ref):
        """Per cluster, an upper bound of its samples' signed hull distance (<= 0: may be inside)."""
        Tl = P[self.cl_link]
        cw = jnp.einsum("cij,cj->ci", Tl[:, :3, :3], self.cl_cen) + Tl[:, :3, 3]
        return M.object_value(cw @ ref["obj_n"].T + ref["obj_b"][None], ref) - self.cl_rad

    def hand_outside(self, P, ref):
        """True when every hand-surface sample is outside every object part (a link sphere's plane
        bound, as :meth:`cluster_bound`): then every sample's hull depth is exactly 0."""
        Tl = P[self.lk_link]
        cw = jnp.einsum("lij,lj->li", Tl[:, :3, :3], self.lk_cen) + Tl[:, :3, 3]
        return jnp.all(M.object_value(cw @ ref["obj_n"].T + ref["obj_b"][None], ref) - self.lk_rad > 0.0)

    def depth_culled(self, P, ref, k: int | None = None, bound=None):
        """Hull depth (mm) of the samples of the ``k`` (default ``cull_k``) clusters with the
        smallest bound; exact whenever at most ``k`` clusters can reach inside the hull."""
        if bound is None:
            bound = self.cluster_bound(P, ref)
        cand = bound <= 0.0
        n_c = jnp.sum(cand)
        _, ids = jax.lax.top_k(-bound, self.cull_k if k is None else int(k))
        ok = cand[ids]
        pid = self.cl_mem[ids].reshape(-1)
        pm = (self.cl_mask[ids] & ok[:, None]).reshape(-1)
        T = P[jnp.asarray(self.m.surf_link)[pid]]
        X = jnp.einsum("nij,nj->ni", T[:, :3, :3], self.m.surf[pid]) + T[:, :3, 3]
        dep = jnp.maximum(-M.object_value(X @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0) * MM * ref["has_obj"]
        return pid, jnp.where(pm, dep, 0.0), n_c

    def jacobian(self, x, ref, cfg, sel, margin):
        """d(rows)/dv in the order of :func:`extreme_motion_retargeting.tasks.dexterous.model.merged_rows` (r_main, r_obj, hard rows)."""
        m = self.m
        nv = m.robot.nv
        P, Jv, Jw, O = self.kin(x)

        def jpt(l, p):
            return Jv[l] - skew(p - O[l]) @ Jw[l]

        def jdir(l, d):
            return -skew(d) @ Jw[l]

        lp = m.pad_link
        T = P[lp]
        R, p = T[:, :3, :3], T[:, :3, 3]
        s0, n0 = m.selected_local(sel["idx"])
        a = ref["alpha"][:, None, None]
        Jp = jpt(lp, p)
        Dc = jnp.einsum("fji,fjk->fik", R, skew(ref["c"] - p) @ Jw[lp] - Jp)
        Pt = jnp.eye(3) - n0[:, :, None] * n0[:, None, :]
        Ds = Pt @ Dc / (1.0 + a)
        s_w = jnp.einsum("fij,fj->fi", R, s0) + p
        wa = (ref["rho"] * cfg["w_c"] * ref["active"])[:, None, None]
        J_reach = wa * MM * (jpt(lp, s_w) + R @ Ds)
        Kf = m.pad_shape[jnp.arange(m.n_pad), sel["idx"]]
        n_w = jnp.einsum("fij,fj->fi", R, n0)
        J_cone = wa * math.sqrt(cfg["lam"]) * cfg["r_mm"] * M.SQRT_HALF * (jdir(lp, n_w) + R @ (Kf @ Ds))
        J_slip = (ref["rho"] * cfg["w_fix"] * ref["active"] * ref["prev_valid"] * MM)[:, None, None] * Ds
        lt = m.tip_link
        Tt = P[lt]
        apex = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], m.apex_local) + Tt[:, :3, 3]
        belly = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], m.belly_local)
        sfw = jnp.sqrt(ref["finger_w"])[:, None, None]
        J_tip = cfg["w_tip"] * sfw * MM * jpt(lt, apex)
        J_nrm = cfg["w_n"] * M.SQRT_HALF * sfw * jdir(lt, belly)
        sp = ref["style_pads"]
        lb = jnp.asarray(m.pad_link)[sp]
        axes = jnp.einsum("rij,rj->ri", P[lb][:, :3, :3], m.long_axis[sp])
        J_bone = cfg["w_b"] * M.SQRT_HALF * jnp.sqrt(ref["region_w"])[:, None, None] * jdir(lb, axes)
        hp = ref["has_prev"]
        quat = x[3:7]
        from frax.utils.rotation_utils import quat_wxyz_exp, quat_wxyz_multiply

        def dchart(w_ref):
            def g(vr):
                qn = quat_wxyz_multiply(quat, quat_wxyz_exp(vr))
                return M.aa_nearest(M.quat_to_aa(qn), w_ref) - w_ref
            return jax.jacfwd(g)(jnp.zeros(3))

        def block(wt, Jaa, wj):
            Jb = jnp.zeros((nv, nv))
            Jb = Jb.at[0:3, 0:3].set(wt * jnp.eye(3))
            Jb = Jb.at[3:6, 3:6].set(Jaa)
            return Jb.at[6:, 6:].set(jnp.diag(jnp.broadcast_to(wj, (nv - 6,))))

        J_smooth = hp * block(cfg["w_t"] * MM, cfg["w_omega"] * dchart(ref["q_prev"][3:6]), cfg["w_theta"])
        tgt = ref["prior_q"]
        gate = ref.get("prior_gate", hp)  # has_prev, or 1 under FraxSettings.prior_first
        J_prior = gate * block(ref["prior_wt"] * MM, ref["prior_wr"] * dchart(tgt[3:6]), ref["prior_wj"])
        pdir = jnp.einsum("fij,fj->fi", R, m.palmar_dir)
        J_orient = (ref["rho"] * ref["active"] * ref["orient_g"] * cfg.get("w_orient", 0.0))[:, None, None] \
            * M.SQRT_HALF * jdir(lp, pdir)
        Tc = P[m.cap_link]
        p0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], m.cap_p0) + Tc[:, :3, 3]
        p1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], m.cap_p1) + Tc[:, :3, 3]
        ci, cj = jnp.asarray(m.self_pairs[:, 0]), jnp.asarray(m.self_pairs[:, 1])
        sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
        pa = p0[ci] + sa[:, None] * (p1[ci] - p0[ci])
        pb = p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
        dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-30)
        gap = (dist - m.cap_r[ci] - m.cap_r[cj]) * MM
        per = len(m.self_pairs) // m.n_finger_pairs  # pairs are grouped per finger pair
        k = jnp.argmin(gap.reshape(m.n_finger_pairs, per), -1) + per * jnp.arange(m.n_finger_pairs)
        nrm = (pa[k] - pb[k]) / dist[k][:, None]
        cl = jnp.asarray(m.cap_link)
        act = (cfg.get("m_self_mm", cfg["m_mm"]) - gap[k]) > 0
        J_self = (-cfg["w_self"] * MM * act)[:, None] * jnp.einsum("pi,pik->pk", nrm, jpt(cl[ci[k]], pa[k])
                                                                      - jpt(cl[cj[k]], pb[k]))
        if "oh_p0" in ref:  # rows to the other hand's capsules (fixed): d gap = n . d(own point)
            g_hh, kk, c0, c1 = m.other_hand_gaps(P, ref)
            o0, o1 = ref["oh_p0"][kk], ref["oh_p1"][kk]
            sa2, tb2 = segment_params(c0, c1, o0, o1)
            qa = c0 + sa2[:, None] * (c1 - c0)
            qb = o0 + tb2[:, None] * (o1 - o0)
            d2 = jnp.sqrt(jnp.sum((qa - qb) ** 2, -1) + 1e-30)
            n2 = (qa - qb) / d2[:, None]
            act2 = (cfg["hh_m_mm"] - g_hh) > 0
            J_hh = (-cfg["w_hh"] * MM * act2)[:, None] * jnp.einsum("pi,pik->pk", n2, jpt(cl, qa))
            J_self = jnp.concatenate([J_self, J_hh])
        pts, planes = sel["pts"], sel["planes"]
        ls = jnp.asarray(m.surf_link)[pts]
        Tsn = P[ls]
        X = jnp.einsum("nij,nj->ni", Tsn[:, :3, :3], m.surf[pts]) + Tsn[:, :3, 3]
        nk = ref["obj_n"][planes]
        raw = -(jnp.sum(nk * X, -1) + ref["obj_b"][planes])
        dD = (-MM * ref["has_obj"] * (raw > 0))[:, None] * jnp.einsum("ni,nik->nk", nk, jpt(ls, X))
        depth = jnp.maximum(raw, 0.0) * MM * ref["has_obj"]
        J_obj = (sel["valid"] * cfg["w_obj"] * (depth > cfg["eps_mm"]))[:, None] * dD
        J_hpen = (sel["valid"] > 0)[:, None] * (-dD)
        local, _, plane = sel["palm"]
        lk = m.palm_test_link
        Tk = P[lk]
        Xw = jnp.einsum("cij,cj->ci", Tk[:, :3, :3], local) + Tk[:, :3, 3]
        lpl = m.palm_link
        Rp, pp = P[lpl][:3, :3], P[lpl][:3, 3]
        dpp = Jv[lpl] - skew(pp - O[lpl]) @ Jw[lpl]
        dXp = jnp.einsum("ji,cjk->cik", Rp, jpt(lk, Xw) - dpp[None] + skew(Xw - pp) @ Jw[lpl][None])
        J_palm = MM * jnp.einsum("ci,cik->ck", m.palm_eq[plane][:, :3], dXp)
        F = m.n_pad
        J_main = jnp.concatenate([J_reach.reshape(3 * F, nv), J_cone.reshape(3 * F, nv), J_slip.reshape(3 * F, nv),
                                  J_tip.reshape(-1, nv), J_nrm.reshape(-1, nv), J_bone.reshape(-1, nv), J_smooth,
                                  J_self, J_orient.reshape(-1, nv), J_prior])
        return J_main, J_obj, jnp.concatenate([J_hpen, J_palm])


# --------------------------------------------------------------------------- engine
def make_engine(fm: FastModel, cfg: dict, st: FraxSettings):
    """``step(carry, frame) -> (carry, record)`` of one frame and the chunked scan over frames."""
    import elastiqp.jax as eqp

    model = fm.m
    s = st.cost_scale
    K, near, margin = int(st.k_near), st.near_mm, st.margin_mm
    rb = model.robot
    nv = rb.nv
    n_hard = K + len(model.palm_test_link)
    n_ineq = n_hard + 2 * nv
    qp_pen = jnp.concatenate([jnp.full(n_hard, st.penalty * s), jnp.full(2 * nv, 1e3 * st.penalty * s)])
    tr_scale = jnp.concatenate([jnp.full(3, st.tr_t_m), jnp.full(3, st.tr_rot_rad), jnp.full(nv - 6, st.tr_joint_rad)])
    x_idx = np.r_[0:3, 7:rb.nq]  # t and theta in frax's configuration
    card_idx = np.r_[0:3, 6:nv]  # ... and in CARD's
    v_idx = np.r_[0:3, 6:nv]  # ... and in the velocity
    max_iters = st.max_iters
    n_prior = nv + 3 * model.n_pad  # the last rows of r_main: orientation and prior rows (solver-only)

    def reduce_depth(P, ref, pid, dep):
        n_near = jnp.sum(dep > near)
        loc = jax.lax.cond(n_near > K, lambda d: jax.lax.top_k(d, K)[1].astype(jnp.int64),
                           lambda d: jnp.nonzero(d > near, size=K, fill_value=0)[0].astype(jnp.int64), dep)
        pts = pid[loc]
        T = P[jnp.asarray(model.surf_link)[pts]]
        X = jnp.einsum("nij,nj->ni", T[:, :3, :3], model.surf[pts]) + T[:, :3, 3]
        planes = M.binding_plane(X @ ref["obj_n"].T + ref["obj_b"][None], ref)
        valid = (jnp.arange(K) < n_near).astype(dep.dtype)
        return (jnp.max(dep), jnp.sum(jnp.maximum(dep - cfg["eps_mm"], 0.0) ** 2), pts.astype(jnp.int64), planes,
                valid, n_near)

    def dense(P, ref):
        dep = model.object_depth_mm(P, ref)
        return reduce_depth(P, ref, jnp.arange(dep.shape[0]), dep)

    def pad_select(P, ref):
        A = st.active_pads

        def aim_of(ids):
            Tp = P[jnp.asarray(model.pad_link)[ids]]
            Rm, p = Tp[:, :3, :3], Tp[:, :3, 3]
            c_loc = jnp.einsum("fji,fj->fi", Rm, ref["c"][ids] - p)
            a = ref["alpha"][ids][:, None]
            return (c_loc + a * ref["psi"][ids]) / (1.0 + a)

        def every(_):
            def full(_):
                return model.select(P, ref, solver=True).astype(jnp.int64)
            if st.pad_clusters > 0:
                ids = jnp.arange(model.n_pad)
                return fm.pad_nearest(ids, aim_of(ids), ref["active"], int(st.pad_clusters), full)
            return full(None)

        def few(_):
            ids = jnp.argsort(-ref["active"], stable=True)[:A]
            aim = aim_of(ids)

            def full(_):
                score = model.pad_pts_sq[ids] - 2.0 * jnp.einsum("fk,fsk->fs", aim, model.pad_pts[ids])
                score = jnp.where(model.solver_mask[ids], score, jnp.inf)
                return jnp.zeros(model.n_pad, jnp.int64).at[ids].set(jnp.argmin(score, -1).astype(jnp.int64))
            if st.pad_clusters > 0:
                return fm.pad_nearest(ids, aim, ref["active"][ids], int(st.pad_clusters), full)
            return full(None)

        return jax.lax.cond(jnp.sum(ref["active"] > 0) > A, every, few, None)

    # Cluster-count buckets of the culled depth query (``cull_min``): the smallest bucket that
    # holds every candidate cluster gives the same result as the full ``cull_k`` query.
    levels = []
    if st.cull_min > 0:
        k_ = int(st.cull_min)
        while k_ < fm.cull_k:
            levels.append(k_)
            k_ *= 2
    levels.append(fm.cull_k)

    def object_depth(P, ref):
        # A hand outside every part (often the idle hand of a two-hand clip): every sample's depth
        # is 0, so the query below would return depth 0, no barrier and no valid rows; its pts and
        # planes enter only rows that valid = 0 zeroes. Same result without the query.
        def outside(_):
            shapes = jax.eval_shape(lambda: inside(None))
            return jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), shapes)

        def inside(_):
            return object_depth_full(P, ref)
        return jax.lax.cond(fm.hand_outside(P, ref), outside, inside, None)

    def object_depth_full(P, ref):
        if len(levels) == 1:
            pid, dep, n_c = fm.depth_culled(P, ref)
            return jax.lax.cond(n_c > fm.cull_k, lambda _: dense(P, ref), lambda _: reduce_depth(P, ref, pid, dep),
                                None)
        bound = fm.cluster_bound(P, ref)
        n_c = jnp.sum(bound <= 0.0)

        def culled(k):
            return lambda _: reduce_depth(P, ref, *fm.depth_culled(P, ref, k, bound)[:2])
        branches = [culled(k) for k in levels] + [lambda _: dense(P, ref)]
        return jax.lax.switch(jnp.searchsorted(jnp.asarray(levels), n_c), branches, None)

    def queries(P, ref, idx):
        """The selection pass after the Eq. 2 samples ``idx``: hull depth and palm-gap choices."""
        dmax, barrier, pts, planes, valid, n_near = object_depth(P, ref)
        palm = model.palm_select(P)
        return dict(idx=idx, depth_max=dmax, barrier=barrier, pts=pts, planes=planes, valid=valid, n_near=n_near,
                    palm=palm)

    def select(P, ref):
        P = jax.lax.stop_gradient(P)
        return queries(P, ref, pad_select(P, ref))

    def merit_of(x, ref, sel, r_main):
        _, _, h = M.merged_rows(model, x, ref, cfg, sel, margin)
        prior = jnp.sum(r_main[-n_prior:] ** 2)
        cost = jnp.sum(r_main**2) + cfg["w_obj"] ** 2 * sel["barrier"]
        palm_gap = jnp.min(h[K:]) + cfg["m_mm"] + margin
        viol = jnp.maximum(sel["depth_max"] - cfg["delta_max_mm"], 0.0) + jnp.maximum(cfg["m_mm"] - palm_gap, 0.0)
        return cost + st.penalty_true * viol, (cost, cost - prior, viol), sel

    def evaluate(x, ref, bound=None):
        """Merit at x (Eq. 1 + priors + penalty x hard-test violation), its parts and the
        selection. With ``bound`` (``lazy_merit``): every merit term is >= 0, so when the residual
        rows alone (which need only the Eq. 2 samples) reach ``bound`` the trial cannot be accepted
        (``merit < bound``); the hull-depth and palm queries are skipped and that lower bound is
        returned with placeholder parts (never used for a rejected trial)."""
        P = model.poses(x)
        if bound is None or not st.lazy_merit:
            sel = select(P, ref)
            r_main = M.merged_rows(model, x, ref, cfg, sel, margin)[0]
            return merit_of(x, ref, sel, r_main)
        Ps = jax.lax.stop_gradient(P)
        idx = pad_select(Ps, ref)
        # r_main depends on the selection only through idx (the other entries are placeholders)
        sel0 = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(lambda: queries(Ps, ref, idx)))
        sel0["idx"] = idx
        r_main = M.merged_rows(model, x, ref, cfg, sel0, margin)[0]
        lower = jnp.sum(r_main**2)

        def full(_):
            return merit_of(x, ref, queries(Ps, ref, idx), r_main)

        def cheap(_):
            out = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(full, None))
            return (lower,) + out[1:]
        return jax.lax.cond(lower >= bound, cheap, full, None)

    def linearize(x, ref, sel, cost):
        r_main, r_obj, h = M.merged_rows(model, x, ref, cfg, sel, margin)
        Jm, Jo, Jh = fm.jacobian(x, ref, cfg, sel, margin)
        r = jnp.concatenate([r_main, r_obj])
        Jr = jnp.concatenate([Jm, Jo])
        Q = s * (Jr.T @ Jr) + jnp.diag(jnp.full(nv, st.regularization) + st.damping * s * cost)
        c = s * (Jr.T @ r)
        xs = x[x_idx]
        ub = jnp.full(nv, 1e3).at[v_idx].set(ref["hi"][card_idx] - xs)
        lb = jnp.full(nv, -1e3).at[v_idx].set(ref["lo"][card_idx] - xs)
        return Q, c, -Jh, h, ub, lb

    def solve_qp(data, radius, ws):
        Q, c, G, h, ub, lb = data
        up = jnp.minimum(ub, radius * tr_scale)
        low = jnp.maximum(lb, -radius * tr_scale)
        G = jnp.concatenate([G, jnp.eye(nv), -jnp.eye(nv)])
        h = jnp.concatenate([h, up, -low])
        res = eqp.solve(Q, c, G, h, penalty=qp_pen, eps_abs=st.qp_tol, warm_start=ws)
        v = jnp.clip(res.x, -radius * tr_scale, radius * tr_scale)
        pred = -(c @ v + 0.5 * v @ (Q @ v)) / s
        return v, (res.x, res.y, res.z), pred

    def project(x, ref):
        return x.at[x_idx].set(jnp.clip(x[x_idx], ref["lo"][card_idx], ref["hi"][card_idx]))

    ws_zero = (jnp.zeros(nv), jnp.zeros(0), jnp.zeros(n_ineq))

    def converge(x0, ref, max_it, ws_in=None):
        ws0 = ws_zero if ws_in is None else ws_in
        m0, aux0, sel0 = evaluate(x0, ref)
        r0 = jnp.asarray(st.tr_init)
        data0 = linearize(x0, ref, sel0, aux0[0])
        v0, ws0, pred0 = solve_qp(data0, r0, ws0)

        def cond(carry):
            return ~carry[-1] & (carry[9] < max_it)

        def body(carry):
            x, data, v, ws, pred, merit, aux, idx, r, i, nacc, _ = carry
            x_new = project(rb.integrate(x, v, 1.0), ref)
            m_new, aux_new, sel_new = evaluate(x_new, ref, merit)
            acc = m_new < merit
            r2 = jnp.where(acc, jnp.minimum(2.0 * r, 1.0), st.tr_shrink * r)
            data2 = jax.lax.cond(acc, lambda _: linearize(x_new, ref, sel_new, aux_new[0]), lambda _: data, None)
            v2, ws2, pred2 = solve_qp(data2, r2, ws)
            x = jnp.where(acc, x_new, x)
            merit = jnp.where(acc, m_new, merit)
            aux = jax.tree.map(lambda a, b: jnp.where(acc, a, b), aux_new, aux)
            idx = jnp.where(acc, sel_new["idx"], idx)
            done = (acc & (jnp.max(jnp.abs(v2)) <= st.tol)) | (r2 < st.dt_min)
            if st.stop_rel > 0:
                done = done | (acc & (pred2 < st.stop_rel * aux[0]))
            return x, data2, v2, ws2, pred2, merit, aux, idx, r2, i + 1, nacc + acc.astype(jnp.int32), done

        carry = (x0, data0, v0, ws0, pred0, m0, aux0, sel0["idx"], r0, 0, jnp.zeros((), jnp.int32),
                 jnp.max(jnp.abs(v0)) <= st.tol)
        out = jax.lax.while_loop(cond, body, carry)
        return out[0], out[9] + 1000 * out[10], out[5], out[6], out[7], out[3]

    def step(carry, fr):
        q_prev, prev_s, prev_active, has_prev = carry
        ref = frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg)
        a = fr["free_a"]  # no-contact tracking weight (FraxSettings.free_*); 0 on anchor frames
        prior_q = warm_start(q_prev, fr["q_init"], has_prev, cfg["warm_start_prev"] * (1.0 - a))
        if st.contact_wr > 0:  # the rotation prior pulls toward the Eq. 7 rotation on every frame
            prior_q = prior_q.at[3:6].set(M.aa_nearest(fr["q_init"][3:6], prior_q[3:6]))
        if st.contact_wt > 0:  # ... and the translation prior toward the Eq. 9 translation
            prior_q = prior_q.at[:3].set(fr["q_init"][:3])
        if st.contact_wj > 0:  # ... and the joint prior toward the reference pose
            prior_q = prior_q.at[6:].set(fr["q_init"][6:])
        ref.update(prior_q=prior_q,
                   prior_wt=st.prior_wt * fr["prior_scale"] + a * st.free_wt + (1.0 - a) * st.contact_wt,
                   prior_wr=a * st.free_wr + (1.0 - a) * st.contact_wr,
                   prior_wj=a * st.free_wj + (1.0 - a) * fr["prior_wj_c"])
        if st.prior_first:  # the priors act on the first frame too (no q^- there: they are its only pull)
            ref.update(prior_gate=jnp.ones(()))
        dq = fr["q_init"] - fr["q_init_prev"]
        dq = dq.at[3:6].set(M.aa_nearest(fr["q_init"][3:6], fr["q_init_prev"][3:6]) - fr["q_init_prev"][3:6])
        ref.update(dq_ref=st.smooth_follow * has_prev * dq)
        start = jnp.where(has_prev > 0, q_prev + dq, fr["q_init"])
        cands = {"prev": jnp.where(has_prev > 0, q_prev, fr["q_init"]), "init": fr["q_init"]}
        max_it = jnp.where(jnp.any(fr["active"] > 0), max_iters, st.free_iters)

        def conv(q0, ws=None):
            return converge(M.card_to_x(jnp.clip(q0, ref["lo"], ref["hi"])), ref, max_it, ws)

        def take_better(a, b):
            better = b[2] < a[2]
            return jax.tree.map(lambda u, w: jnp.where(better, w, u), a, b)

        # The start, then (only when its result fails a hard test) a rescue from q^- and then from
        # q^init, each kept when its merit is lower. One scan over the three starts holds a single
        # copy of converge, so it is traced and compiled once instead of three times. Every QP starts
        # cold (zero warm start).
        ws_start = ws_zero
        key = ("converge", False)
        out_shape = fm.__dict__.setdefault("_rec_shapes", {}).get(key)  # robot-only shapes, kept per model
        if out_shape is None:
            out_shape = fm._rec_shapes[key] = jax.eval_shape(conv, start, ws_start)
        o0 = jax.tree.map(lambda s_: jnp.zeros(s_.shape, s_.dtype), out_shape)
        starts = jnp.stack([start, cands["prev"], cands["init"]])
        wss = jax.tree.map(lambda a, b: jnp.stack([a, b, b]), ws_start, ws_zero)

        def attempt(c, inp):
            o, infeasible = c
            q0, ws, i = inp
            first = i == 0
            out = jax.lax.cond(first | infeasible, lambda: conv(q0, ws), lambda: o)
            kept = take_better(o, (out[0], o[1] + out[1]) + tuple(out[2:]))  # a skipped rescue never wins
            o = jax.tree.map(lambda u, w: jnp.where(first, u, w), out, kept)
            return (o, jnp.where(first, out[3][2] > 0.0, infeasible)), None

        (res, infeasible), _ = jax.lax.scan(attempt, (o0, jnp.zeros((), bool)), (starts, wss, jnp.arange(3)))
        x, iters, merit, aux, idx, _ = res
        q = M.x_to_card(x)
        s_loc, _ = model.selected_local(idx)
        new_carry = (q, s_loc, fr["active"], jnp.ones(()))
        rec = dict(q=q, iters=iters, merit=merit, internal_cost=aux[0], total=aux[1], viol=aux[2], s_loc=s_loc,
                   rescued=infeasible.astype(jnp.int32))
        return new_carry, rec

    def chunk(carry, frs, mask):
        # The record's shapes depend on the robot only (not on the object's plane or part counts),
        # so they are traced once per model and kept, instead of tracing step again for every set.
        key = (len(carry), False)
        rec_shape = fm.__dict__.setdefault("_rec_shapes", {}).get(key)
        if rec_shape is None:
            rec_shape = fm._rec_shapes[key] = jax.eval_shape(step, carry, jax.tree.map(lambda v: v[0], frs))[1]

        def body(c, inp):
            fr, mk = inp
            return jax.lax.cond(mk, lambda: step(c, fr),
                                lambda: (c, jax.tree.map(lambda s_: jnp.zeros(s_.shape, s_.dtype), rec_shape)))
        return jax.lax.scan(body, carry, (frs, mask))

    def polish_step(carry, fr):
        """Re-solve one frame from the filtered pose ``fr["q_ref"]`` inside a small box around it
        (and the velocity caps around the polished previous frame), with a prior toward it."""
        q_prev, prev_s, prev_active, has_prev = carry
        ref = frame_ref(fr, q_prev, prev_s, prev_active, has_prev, model, cfg)
        qr = fr["q_ref"]
        d = jnp.concatenate([jnp.full(3, st.polish_t_m), jnp.full(3, 1e3), jnp.full(model.n_joints, st.polish_joint_rad)])
        lo = jnp.maximum(ref["lo"], qr - d)
        hi = jnp.maximum(jnp.minimum(ref["hi"], qr + d), lo)
        ref.update(lo=lo, hi=hi, prior_q=qr, prior_wt=jnp.asarray(st.polish_wt), prior_wr=jnp.asarray(st.polish_wr),
                   prior_wj=jnp.full(model.n_joints, st.polish_wj))
        dq = fr["q_init"] - fr["q_init_prev"]
        dq = dq.at[3:6].set(M.aa_nearest(fr["q_init"][3:6], fr["q_init_prev"][3:6]) - fr["q_init_prev"][3:6])
        ref.update(dq_ref=st.smooth_follow * has_prev * dq)
        x, iters, merit, aux, idx, _ = converge(M.card_to_x(jnp.clip(qr, lo, hi)), ref, st.polish_iters)
        q = M.x_to_card(x)
        s_loc, _ = model.selected_local(idx)
        rec = dict(q=q, iters=iters, total=aux[1], viol=aux[2])
        return (q, s_loc, fr["active"], jnp.ones(())), rec

    def polish_chunk(carry, frs, mask):
        rec_shape = jax.eval_shape(polish_step, carry, jax.tree.map(lambda v: v[0], frs))[1]

        def body(c, inp):
            fr, mk = inp
            return jax.lax.cond(mk, lambda: polish_step(c, fr),
                                lambda: (c, jax.tree.map(lambda s_: jnp.zeros(s_.shape, s_.dtype), rec_shape)))
        return jax.lax.scan(body, carry, (frs, mask))

    step.evaluate = evaluate
    step.linearize = linearize
    step.solve_qp = solve_qp
    step.select = select
    step.pad_select = pad_select
    step.object_depth = object_depth
    step.queries = queries
    step.converge = converge
    step.polish_chunk = polish_chunk
    return step, chunk


def pad_chunk(fr, idx):
    n = len(idx)
    full = np.r_[idx, np.full(CHUNK - n, idx[-1])]
    return {k: v[full] for k, v in fr.items()}, np.arange(CHUNK) < n


@dataclass
class _Compiled:
    chunk: Any
    score: Any
    step: Any
    polish: Any = None


def _build(fm, cfg, st):
    step, chunk = make_engine(fm, cfg, st)
    model = fm.m

    def score(f, qs, mask, carry):
        def body(c, inp):
            ff, qq, mk = inp
            terms = M.card_cost(model, qq, frame_ref(ff, *c, model, cfg), cfg)
            P = model.poses_card(qq)
            T = P[model.pad_link]
            s_w = jnp.einsum("fij,fj->fi", T[:, :3, :3], terms["s_local"]) + T[:, :3, 3]
            c2 = (qq, terms["s_local"], ff["active"], jnp.ones(()))
            out = {k: v for k, v in terms.items()}
            out["s_world"] = s_w
            return jax.tree.map(lambda a, b: jnp.where(mk, a, b), c2, c), out
        return jax.lax.scan(body, carry, (f, qs, mask))

    polish = jax.jit(step.polish_chunk) if st.polish else None
    return _Compiled(jax.jit(chunk), jax.jit(score), step, polish)


def solve_clip(fm: FastModel, cfg: dict, st: FraxSettings, fr: dict, comp: _Compiled) -> tuple[dict, dict]:
    """The forward pass over the clip, chunk by chunk. Returns the per-frame records and the pass time."""
    model = fm.m
    T = len(fr["q_init"])
    carry = init_carry(model)
    recs = []
    t0 = time.perf_counter()
    for a in range(0, T, CHUNK):
        frs, mask = pad_chunk(fr, np.arange(a, min(a + CHUNK, T)))
        carry, rec = comp.chunk(carry, frs, mask)
        recs.append(jax.tree.map(lambda v, m=mask: np.asarray(v)[: m.sum()], rec))
    R = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
    R["n_acc"], R["iters"] = R["iters"] // 1000, R["iters"] % 1000
    return R, {"pass1_s": time.perf_counter() - t0}


def solve_window(fm: FastModel, fr: dict, comp: _Compiled, base: dict, window: np.ndarray, *,
                 tol_t_m: float = 1e-4, tol_rad: float = 1e-3, tol_joint_rad: float = 1e-2, settle: int = 4,
                 max_tail: int = 32, blend: int = 8, step: int = 16) -> tuple[dict, dict]:
    """The forward pass (:func:`solve_clip`) again on the frames of ``window`` only, resumed from ``base``
    (the per-frame records of an earlier pass over the same clip): each run of window frames starts from the
    base state at the frame before it and goes on past the window until the new solution is back on the
    base one (wrist translation within ``tol_t_m``, rotation within ``tol_rad``, joints within
    ``tol_joint_rad``, on ``settle`` frames in a row) or ``max_tail`` frames have passed; the last ``blend``
    frames before that point fade linearly from the new solution into the base one (the finger joints
    return to the base slowly), and the base records are kept everywhere else. The pass is causal, so the
    frames before a window are those of the base. ``step`` frames per compiled call (the ``CHUNK``
    program, the rest masked). Returns the spliced records and statistics (``pass1_s``, ``frames_solved``,
    ``segments``, ``unsettled``)."""
    model = fm.m
    T = len(fr["q_init"])
    R = {k: np.array(v, copy=True) for k, v in base.items()}
    wf = np.flatnonzero(np.asarray(window, bool))
    stats = {"frames_solved": 0, "segments": 0, "unsettled": 0}
    t0 = time.perf_counter()
    i = 0
    while i < len(wf):
        a = int(wf[i])
        stats["segments"] += 1
        if a == 0:
            carry = init_carry(model)
        else:
            carry = (jnp.asarray(R["q"][a - 1]), jnp.asarray(R["s_loc"][a - 1]),
                     jnp.asarray(fr["active"][a - 1], jnp.float64), jnp.ones(()))
        last, run, b, end = a, 0, a, None
        while b < T and end is None:
            seg = np.arange(b, min(b + step, T))
            frs, mask = pad_chunk(fr, seg)
            mask = np.arange(CHUNK) < len(seg)
            carry, rec = comp.chunk(carry, frs, mask)
            rec = {k: np.asarray(v)[: len(seg)] for k, v in rec.items()}
            rec["n_acc"], rec["iters"] = rec["iters"] // 1000, rec["iters"] % 1000
            stats["frames_solved"] += len(seg)
            for k, v in rec.items():
                R[k][seg] = v
            for j, t in enumerate(seg):
                if window[t]:
                    last, run = t, 0
                    continue
                d = np.abs(rec["q"][j] - base["q"][t])
                run = run + 1 if (d[:3].max() <= tol_t_m and d[3:6].max() <= tol_rad
                                  and d[6:].max() <= tol_joint_rad) else 0
                if run >= settle:
                    end = t + 1
                elif t - last >= max_tail:
                    end = t + 1
                    stats["unsettled"] += 1
                if end is not None:
                    for k in R:  # past the splice point: the base records
                        R[k][end:seg[-1] + 1] = base[k][end:seg[-1] + 1]
                    lo = max(end - blend, last + 1)
                    if end > lo:  # fade into the base over the frames before the splice point
                        w = (np.arange(lo, end) - lo + 1.0)[:, None] / (end - lo + 1.0)
                        mix = (1.0 - w) * R["q"][lo:end] + w * base["q"][lo:end]
                        # wrist rotations in different axis-angle charts (near |omega| = pi): keep the new one
                        far = np.abs(R["q"][lo:end, 3:6] - base["q"][lo:end, 3:6]).max(1) > 0.5
                        mix[far, 3:6] = R["q"][lo:end][far, 3:6]
                        R["q"][lo:end] = mix
                    break
            b = seg[-1] + 1
        i = int(np.searchsorted(wf, T if end is None else end))
    stats["pass1_s"] = time.perf_counter() - t0
    return R, stats


def polish_clip(model, fr: dict, q_ref: np.ndarray, comp: _Compiled) -> np.ndarray:
    """Polish pass (``FraxSettings.polish``): every frame re-solved in order from ``q_ref``."""
    T = len(q_ref)
    fr2 = dict(fr, q_ref=np.asarray(q_ref, np.float64))
    carry = init_carry(model)
    out = []
    for a in range(0, T, CHUNK):
        frs, mask = pad_chunk(fr2, np.arange(a, min(a + CHUNK, T)))
        carry, rec = comp.polish(carry, frs, mask)
        out.append(np.asarray(rec["q"])[: mask.sum()])
    return np.concatenate(out)


def score_trajectory(model, cfg, fr, q, comp: _Compiled) -> dict:
    """The Eq. 1 term breakdown (``extreme_motion_retargeting.tasks.dexterous.model.card_cost``) along a trajectory, sequential state."""
    T = len(q)
    carry = init_carry(model)
    outs = []
    sub = {k: fr[k] for k in REF_KEYS}
    for a in range(0, T, CHUNK):
        part = np.arange(a, min(a + CHUNK, T))
        f, mask = pad_chunk(sub, part)
        qs = q[np.r_[part, np.full(CHUNK - len(part), part[-1])]]
        carry, o = comp.score(f, qs, mask, carry)
        outs.append({k: np.asarray(v)[: len(part)] for k, v in o.items()})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


# --------------------------------------------------------------------------- retargeter
CFG_KEYS = ("w_c", "lam", "r_mm", "w_fix", "w_tip", "w_n", "w_b", "w_theta", "w_t", "w_omega", "w_self", "m_mm",
            "eps_mm", "delta_max_mm", "vel_cap_theta_rad", "vel_cap_t_m", "warm_start_prev")


class FraxRetargeter:
    """Contact-anchored retargeting with the frax per-frame solver (see the module docstring).

    Args:
        robot: :class:`extreme_motion_retargeting.robots.RobotHand` (any dtype; the solver rebuilds a float64 model).
        config: :class:`SolverConfig` (default: Tab. 5).
        variant: a preset of :func:`frax_settings` (``"fast"``, ``"surface"``, ``"surface_strict"``).
        settings: optional :class:`FraxSettings` overriding the variant's.
    """

    def __init__(self, robot: Any, config: Any = None, variant: str = "fast", settings: FraxSettings | None = None):
        from extreme_motion_retargeting.tasks.dexterous.config import SolverConfig
        from extreme_motion_retargeting.tasks.dexterous.setup import DexterousSetup

        self.config = config or SolverConfig()
        self.settings = settings or frax_settings(variant)
        if self.settings.hard_delta_max_mm >= 0:
            self.config = self.config.replace(delta_max_mm=float(self.settings.hard_delta_max_mm))
        if self.settings.hard_eps_mm >= 0:
            self.config = self.config.replace(eps_mm=float(self.settings.hard_eps_mm))
        self.variant = variant
        # the per-clip setup (initializer, pad anchors, style regions) on the CPU
        self.setup = DexterousSetup(robot, self.config)
        self.robot = self.setup.robot
        self.model = M.HandModel.from_robot(self.robot)
        self._hull_collision: dict[str, np.ndarray] | None = None
        if self.settings.collision_geometry == "convex_hull":
            from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
            from extreme_motion_retargeting.tasks.dexterous.parts_collision import robot_hull_collision

            kmap = KEYPOINT_MAPS.get(str(self.robot.config.name))
            excl = kmap.collision_excluded if kmap is not None else ()
            self._hull_collision = robot_hull_collision(self.robot, excl)
            self.model = self.model.with_surface(self._hull_collision["surf_local"], self._hull_collision["surf_link"])
        elif self.settings.collision_geometry != "surface":
            raise ValueError(
                f"collision_geometry must be 'surface' or 'convex_hull', not {self.settings.collision_geometry!r}"
            )
        self.fm = FastModel(self.model, cluster_size=self.settings.cluster_size, cull_k=self.settings.cull_k)
        from extreme_motion_retargeting.solvers.jax_setup import CompiledCache

        self._compiled: CompiledCache = CompiledCache(MAX_COMPILED)
        # the surface polish programs by shape signature (object grid sizes), under the same budget
        self._surface: CompiledCache = CompiledCache(MAX_COMPILED)
        self._project: CompiledCache = CompiledCache(MAX_COMPILED)
        self._surface_m_mm: float | None = None

    # ------------------------------------------------------------------ preprocessing
    def frame_data(self, hand: Any, anchors: Any, object_sdf: Any = None, q_init: np.ndarray | None = None,
                   other_hand: dict | None = None) -> dict:
        """The per-frame targets as arrays (initializer, pad anchors, object planes, priors)."""
        from extreme_motion_retargeting.tasks.dexterous.costs import FrameTargets
        from extreme_motion_retargeting.tasks.dexterous.pseudo_object import LocalPseudoObject, PseudoObject, build_pseudo_object

        cfg, robot = self.config, self.robot
        T = hand.num_frames
        timing = {}
        t0 = time.perf_counter()
        if q_init is None:
            q_init = self.setup.initializer.initialize(hand)
        q_init = np.asarray(q_init, np.float64)
        timing["init_s"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        pads = self.setup.pad_anchors(hand, anchors)
        if object_sdf is None:
            object_sdf = build_pseudo_object(hand, anchors, cfg)
        from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject

        if not isinstance(object_sdf, (LocalPseudoObject, PseudoObject, ConvexPartsObject)):
            raise NotImplementedError("the frax solver needs a pseudo-object (convex hull) or a ConvexPartsObject")
        w_obj = cfg.object_weight(object_sdf.kind)
        apex_h, normal_h = hand.palmar_apex(), hand.pad_normals()
        axis_h = hand.region_axes()[:, self.setup.style_regions]
        F = len(robot.pad_links)
        E = {k: np.zeros((T, F) + s) for k, s in (("c", (3,)), ("d", (3,)), ("rho", ()), ("alpha", ()), ("psi", (3,)))}
        finger_w, region_w, style_pads = np.zeros((T, 5)), np.zeros((T, 15)), None
        for t in range(T):
            ft = FrameTargets.build(robot, cfg, c=pads["c"][t], d=pads["d"][t], force=pads["force"][t],
                                    active=pads["active"][t], u=pads["u"][t], apex_h=apex_h[t], normal_h=normal_h[t],
                                    axis_h=axis_h[t], q_prev=None, w_obj=w_obj)
            idx = ft.pads.cpu().numpy()
            for k, v in (("c", ft.c), ("d", ft.d), ("rho", ft.rho), ("alpha", ft.alpha), ("psi", ft.psi_local)):
                E[k][t, idx] = v.detach().cpu().double().numpy()
            finger_w[t] = ft.finger_weight.cpu().double().numpy()
            region_w[t] = ft.region_weight.cpu().double().numpy()
            style_pads = ft.style_pads.cpu().numpy()
        # Per-frame hull planes moved from the human wrist frame to the world frame:
        # n . R^T (x - o) + b = (R n) . x + (b - (R n) . o); bounding sphere likewise.
        eqs, cen, rad = [], np.zeros((T, 3)), np.zeros(T)
        for t in range(T if not isinstance(object_sdf, ConvexPartsObject) else 0):
            if isinstance(object_sdf, LocalPseudoObject):
                h = int(object_sdf.frame_hull[t])
                hull = None if h < 0 else object_sdf.hulls[h]
                c_l, r_ = (None, 0.0) if h < 0 else (object_sdf.centers[h], object_sdf.radii[h])
            else:
                hull = None if object_sdf.is_empty else object_sdf.hull
                c_l, r_ = object_sdf.center, object_sdf.radius
            if hull is None:
                eqs.append(np.zeros((0, 4)))
                continue
            Rw, o = object_sdf.rotations[t], object_sdf.origins[t]
            nw = hull.equations[:, :3] @ Rw.T
            eqs.append(np.concatenate([nw, (hull.equations[:, 3] - nw @ o)[:, None]], 1))
            cen[t], rad[t] = Rw @ c_l + o, r_
        if isinstance(object_sdf, ConvexPartsObject):
            # The planes of the parts near the human hand in each frame (all parts without hand
            # vertices or with near_hand_m None), part by part (see model.object_value), in the
            # world frame. The part count is padded to a power of two (padding parts never bind),
            # so clips of different objects share a few compiled programs instead of one each.
            sel = object_sdf.parts_near(hand)  # [T, P] bool
            K = max(1, int(sel.sum(1).max()))
            K = 1 << int(math.ceil(math.log2(K)))
            Hp = object_sdf.equations.shape[1]
            Wp = np.zeros((T, K, Hp, 4))
            Wp[..., 3] = -1e3
            obj_parts = np.zeros((T, K))
            for t in range(T):
                ids = np.flatnonzero(sel[t])
                Wp[t, : len(ids)] = object_sdf.world_planes(t)[ids]
                obj_parts[t, : len(ids)] = 1.0
            obj_n = Wp[..., :3].reshape(T, -1, 3)
            obj_b = Wp[..., 3].reshape(T, -1)
            has_obj = np.ones(T)
            cen, rad = object_sdf.spheres()
        else:
            H = max(1, max(len(e) for e in eqs))
            H = plane_bucket(H) if self.settings.plane_buckets else int(math.ceil(H / H_PAD) * H_PAD)
            obj_n, obj_b, has_obj = np.zeros((T, H, 3)), np.full((T, H), -1e3), np.zeros(T)
            for t, e in enumerate(eqs):
                obj_n[t, : len(e)], obj_b[t, : len(e)], has_obj[t] = e[:, :3], e[:, 3], float(len(e) > 0)
            obj_parts = np.ones((T, 1))
        ccfg = {k: float(getattr(cfg, k)) for k in CFG_KEYS}
        ccfg["m_self_mm"] = cfg.self_margin_mm
        ccfg["w_obj"] = float(w_obj)
        if self.settings.w_orient > 0:
            ccfg["w_orient"] = float(self.settings.w_orient)
        if isinstance(object_sdf, ConvexPartsObject):
            ccfg["parts_per_frame"] = float(self.settings.object_parts_per_frame)
            ccfg["parts_reach_m"] = float(self.settings.object_parts_reach_m)
        fr = {"active": pads["active"].astype(float), "c": E["c"], "d": E["d"], "rho": E["rho"], "alpha": E["alpha"],
              "psi": E["psi"], "apex_h": np.asarray(apex_h, np.float64), "normal_h": np.asarray(normal_h, np.float64),
              "axis_h": np.asarray(axis_h, np.float64), "finger_w": finger_w, "region_w": region_w,
              "style_pads": np.repeat(style_pads[None], T, 0), "obj_n": obj_n, "obj_b": obj_b, "obj_parts": obj_parts,
              "has_obj": has_obj,
              "obj_center": cen, "obj_radius": rad, "q_init": q_init,
              "prior_scale": prior_scale(q_init, ccfg, self.settings),
              "q_init_prev": q_init[np.maximum(np.arange(T) - 1, 0)],
              "free_a": free_weight(pads["active"], self.settings.free_ramp),
              "prior_wj_c": contact_joint_weight(pads["active"], robot.n_joints, self.settings.contact_wj),
              "orient_g": (orient_gate(hand, anchors, robot, self.settings.orient_cos_lo, self.settings.orient_cos_hi)
                           if self.settings.w_orient > 0 else np.zeros((T, len(robot.pad_links)))),
              "cap_t": follow_cap(q_init, ccfg, self.settings)}
        if other_hand is not None:  # two-hand solve: the other hand's capsules and the rows' weight and margin
            fr.update(oh_p0=np.asarray(other_hand["p0"], np.float64), oh_p1=np.asarray(other_hand["p1"], np.float64),
                      oh_r=np.asarray(other_hand["r"], np.float64))
            ccfg["w_hh"] = float(other_hand["w"])
            ccfg["hh_m_mm"] = float(other_hand["margin_mm"])
        timing["setup_s"] = time.perf_counter() - t1
        return {"fr": fr, "cfg": ccfg, "pads": pads, "object_sdf": object_sdf, "w_obj": w_obj, "timing": timing}

    def compiled(self, cfg: dict, H: int, n_parts: int = 1) -> tuple[_Compiled, float]:
        key = (tuple(sorted(cfg.items())), H, n_parts)
        comp = self._compiled.lookup(key)
        if comp is not None:
            return comp, 0.0
        t0 = time.perf_counter()
        # Each compiled set maps 10,000-15,000 memory regions (XLA CPU code); the process-wide budget drops the
        # least recently used sets of every solver in the process before the kernel's map limit
        # (vm.max_map_count, 65530 by default) is reached (solvers/jax_setup.py).
        self._compiled.make_room()
        comp = _build(self.fm, cfg, self.settings)
        self._compiled[key] = comp
        return comp, time.perf_counter() - t0

    def warmup(self, data: dict) -> float:
        """Compile everything the clip will use (excluded from the solve time); returns seconds."""
        fr, cfg = data["fr"], data["cfg"]
        comp, _ = self.compiled(cfg, fr["obj_n"].shape[1], fr["obj_parts"].shape[1])
        if getattr(comp, "_warm", False):
            return 0.0
        t0 = time.perf_counter()
        model = self.model
        frs, mask = pad_chunk(fr, np.arange(min(CHUNK, len(fr["q_init"]))))
        jax.block_until_ready(comp.chunk(init_carry(model), frs, mask))
        score_trajectory(model, cfg, fr, fr["q_init"][: min(CHUNK, len(fr["q_init"]))].copy(), comp)
        if comp.polish is not None:
            jax.block_until_ready(comp.polish(init_carry(model), dict(frs, q_ref=frs["q_init"]), mask))
        comp._warm = True
        return time.perf_counter() - t0

    # ------------------------------------------------------------------ main
    def pipeline_steps(self) -> list[str]:
        """What the settings need from the clip pipeline (:mod:`.pipeline`) besides this solve."""
        st = self.settings
        return [name for name, on in (("keypoint prior", st.init_source == "keypoints"),
                                      ("anchor depth band", st.anchor_max_depth_mm >= 0),
                                      ("surface polish grid", st.surface_iters > 0),
                                      ("open-object solid", st.cavity_plug_mm >= 0)) if on]

    def release(self) -> None:
        """Drop the compiled programs (rebuilt, and warmed up again, on the next clip)."""
        self._compiled.clear()
        self._surface.clear()
        self._project.clear()
        self._surface_m_mm = None
        gc.collect()
        jax.clear_caches()

    def retarget(self, hand: Any, anchors: Any, object_sdf: Any = None, *, q_init: np.ndarray | None = None,
                 surface: tuple[Any, np.ndarray] | None = None, prepared: bool = False,
                 verbose: bool = False, other_hand: dict | None = None, keep_state: bool = False,
                 resume: dict | None = None, window: np.ndarray | None = None,
                 window_opts: dict | None = None, project_object: Any = None) -> Any:
        """``surface``: ``(ObjectSDFGrid of the object mesh, object poses [T, 4, 4])`` for the surface
        polish (``FraxSettings.surface_iters``); without it that pass is skipped. An articulated object:
        ``([grid of each rigid body, body frame], [poses [T, 4, 4] of each body])``.

        ``prepared``: the caller ran the clip pipeline's steps these settings ask for
        (:meth:`pipeline_steps`: the keypoint prior passed as ``q_init``, anchors moved into the depth
        band, the distance grid passed as ``surface``, the open object's plug in ``object_sdf``).
        :class:`.pipeline.DexterousPipeline` sets it; a direct call with such settings is refused,
        since it would silently solve a different method.

        Windowed re-solve (the two-hand rounds of :meth:`.pipeline.DexterousPipeline.run_pair`): ``keep_state``
        returns the solve's internal state in ``result.state``; a later call on the same clip with
        ``resume=`` that state and ``window`` (bool ``[T]``) solves the forward pass again on the window
        frames only (:func:`solve_window`, options ``window_opts``) and keeps the rest; the filter and the
        information-weighted smoothing still run over the whole clip, and the surface polish's per-frame
        terms are computed again only on the frames whose input changed (the others are the state's, so
        the smoothing sees the same terms as a full solve of the spliced trajectory)."""
        from extreme_motion_retargeting.tasks.dexterous.filter import savgol_trajectory
        from extreme_motion_retargeting.tasks.dexterous.result import RetargetResult

        steps = self.pipeline_steps()
        if steps and not prepared:
            raise RuntimeError(
                f"frax variant {self.variant!r} needs the clip pipeline ({', '.join(steps)}): call "
                "extreme_motion_retargeting.tasks.dexterous.pipeline.DexterousPipeline.retarget_clip; "
                "FraxRetargeter.retarget alone would skip these steps")
        cfg, robot = self.config, self.robot
        t_all = time.perf_counter()
        data = self.frame_data(hand, anchors, object_sdf, q_init, other_hand=other_hand)
        fr, ccfg, pads = data["fr"], data["cfg"], data["pads"]
        timing = dict(data["timing"])
        timing["compile_s"] = self.warmup(data)
        comp, _ = self.compiled(ccfg, fr["obj_n"].shape[1], fr["obj_parts"].shape[1])
        T = len(fr["q_init"])
        st = self.settings
        windowed = resume is not None and window is not None
        if windowed and (st.polish or len(resume["R"]["q"]) != T):
            raise ValueError("a windowed re-solve needs the state of the same clip and settings without the polish "
                             "pass (FraxSettings.polish)")
        t2 = time.perf_counter()
        if windowed:
            R, wstats = solve_window(self.fm, fr, comp, resume["R"], window, **(window_opts or {}))
            timing["window"] = {k: v for k, v in wstats.items() if k != "pass1_s"}
        else:
            R, _ = solve_clip(self.fm, ccfg, self.settings, fr, comp)
        timing["solve_s"] = time.perf_counter() - t2
        q_raw = R["q"]
        lower = robot.q_lower.detach().cpu().double().numpy()
        upper = robot.q_upper.detach().cpu().double().numpy()
        t3 = time.perf_counter()
        frame = None  # the object's pose per frame, for filtering the wrist relative to the object
        held = None  # filter_frame_window > 0: frames with contact (the object frame acts only near them)
        if st.filter_frame == "object" and getattr(object_sdf, "kind", "") == "mesh" \
                and not getattr(object_sdf, "per_part", False):  # one rigid object (an articulated one: world)
            frame = (np.asarray(object_sdf.rotations)[:T], np.asarray(object_sdf.origins)[:T])
            if st.filter_frame_window > 0:  # the object's motion without its tracking noise
                from scipy.spatial.transform import Rotation

                from extreme_motion_retargeting.tasks.dexterous.filter import smooth_pose

                # jumps of the held object are judged against the keypoint prior's wrist
                q0 = np.asarray(fr["q_init"], np.float64)
                hand_ref = (Rotation.from_rotvec(q0[:, 3:6]).as_matrix(), q0[:, :3])
                held = np.any(np.asarray(pads["active"], bool), axis=1)
                raw = frame
                frame = smooth_pose(*frame, st.filter_frame_window, ref=hand_ref, held=held)[:2]
                if st.filter_frame_follow and getattr(hand, "keypoints", None) is not None:
                    from extreme_motion_retargeting.tasks.dexterous.filter import blend_pose, follow_weight

                    # the raw pose where the human hand moves with the object (no slip on a shaken bottle)
                    wf = follow_weight(*raw, *frame, np.asarray(hand.keypoints, np.float64)[:T], held)
                    frame = blend_pose(*raw, *frame, wf)
        if cfg.use_filter:
            q = savgol_trajectory(q_raw, cfg.sg_window, cfg.sg_order, cfg.sg_mode, frame)
            if held is not None:  # away from contact the object's frame only adds its residual motion: world
                from extreme_motion_retargeting.tasks.dexterous.filter import contact_blend

                q = contact_blend(q, savgol_trajectory(q_raw, cfg.sg_window, cfg.sg_order, cfg.sg_mode), held,
                                  cfg.sg_window)
        else:
            q = savgol_trajectory(q_raw, 1, 0)
        q[:, 6:] = np.clip(q[:, 6:], lower, upper)
        timing["filter_s"] = time.perf_counter() - t3
        if st.polish:  # a solve: counted in solve_s (its final filter is in filter_s)
            t5 = time.perf_counter()
            q = polish_clip(self.model, fr, q, comp)
            timing["polish_s"] = time.perf_counter() - t5
            timing["solve_s"] += timing["polish_s"]
            t6 = time.perf_counter()
            q = savgol_trajectory(q, st.polish_sg_window, cfg.sg_order, cfg.sg_mode, frame) \
                if st.polish_sg_window > 1 else savgol_trajectory(q, 1, 0)
            q[:, 6:] = np.clip(q[:, 6:], lower, upper)
            timing["filter_s"] += time.perf_counter() - t6
        surface_info = None
        surface_state = None
        if st.surface_iters > 0 and surface is not None:
            from extreme_motion_retargeting.tasks.dexterous.surface_polish import (
                CHUNK as POLISH_CHUNK,
                TAIL_CHUNK,
                grid_args,
                make_far_test,
                apply_change,
                info_smooth,
                make_apply,
                make_polish,
                pose_args as surface_pose_args,
                prior_weights,
                surface_polish,
            )

            grid, obj_poses = surface
            # an articulated object (one grid per rigid body) takes surface_smooth_bodies when it is set
            bodies = isinstance(grid, (list, tuple))
            smooth = (st.surface_smooth_bodies or st.surface_smooth) if bodies else st.surface_smooth
            if smooth not in ("sg", "info"):
                raise ValueError(f"surface_smooth(_bodies) must be 'sg' or 'info', not {smooth!r}")
            if bodies and st.surface_wt_bodies >= 0:  # the polish's wrist translation prior on articulated objects
                st = replace(st, surface_wt=float(st.surface_wt_bodies))
            info_mode = smooth == "info"
            skip_far = st.surface_skip_far_mm >= 0
            pose_args = surface_pose_args(obj_poses)
            tc = time.perf_counter()  # compile (per grid-size bucket): one batch of each size, not counted
            if skip_far:
                far_grid = grid_args(grid)
            from extreme_motion_retargeting.prep import fast_prep

            # The programs of one shape signature (object grid sizes): compiled per signature, kept under the
            # process-wide program budget (a dropped signature is compiled and warmed up again: same programs,
            # same results). The polish margin is the first clip's, kept for the retargeter's lifetime.
            sig = (info_mode, skip_far, float(st.surface_wt), tuple((tuple(np.shape(a)), str(getattr(a, "dtype", type(a).__name__)))
                                              for a in grid_args(grid)),
                   np.shape(pose_args[0])[1:], np.shape(q)[1:], tuple(np.shape(fr["c"])[1:]))
            progs = self._surface.lookup(sig)
            new = progs is None
            if new:
                self._surface.make_room()
                if self._surface_m_mm is None:
                    self._surface_m_mm = cfg.self_margin_mm
                m_mm = self._surface_m_mm
                progs = {"polish": make_polish(self.fm, st, m_mm),
                         "info": make_polish(self.fm, st, m_mm, hessian=True) if info_mode else None,
                         "apply": make_apply(self.fm) if info_mode else None,
                         "far": make_far_test(self.fm) if skip_far else None}
                self._surface[sig] = progs
            polish_fn, info_fn, apply_fn, far_fn = progs["polish"], progs["info"], progs["apply"], progs["far"]
            # EMR_FAST_PREP: the warm-up batches only compile; a signature already warmed (kept) in this
            # process is not run again (same programs, same results)
            if new or not fast_prep():
                for size in (POLISH_CHUNK, TAIL_CHUNK):
                    surface_polish(polish_fn, q, fr, grid, obj_poses, np.zeros(size, int))
                    if info_mode:
                        surface_polish(info_fn, q, fr, grid, obj_poses, np.zeros(size, int), hessian=True)
                if info_mode:
                    apply_change(apply_fn, q[:1], np.zeros((1, self.fm.m.nv)))
                if skip_far:
                    z = np.zeros(CHUNK, int)
                    far_fn(q[z], pose_args[0][z], pose_args[1][z], *far_grid).block_until_ready()
            timing["compile_s"] += time.perf_counter() - tc
            t7 = time.perf_counter()
            frames = None
            n_pass = max(1, st.surface_passes)
            track = info_mode and n_pass == 1 and (keep_state or windowed)  # per-frame terms kept / reused
            base_s = resume.get("surface") if (windowed and track) else None
            if base_s is not None:  # frames whose polish input changed (everything else is the state's)
                changed = np.flatnonzero(np.any(q != base_s["q_in"], axis=1))
            q_in = q.copy() if track else None
            lb = None
            tf = time.perf_counter()
            if skip_far:  # frames near the object (lower bound of the hand's distance); the rest stay
                todo = np.arange(T) if base_s is None else changed
                lb = np.array(base_s["lb"], copy=True) if base_s is not None else np.zeros(T)
                for a in range(0, len(todo), CHUNK):  # in CHUNK batches (one compiled shape)
                    part = todo[a:a + CHUNK]
                    idx = np.r_[part, np.full(CHUNK - len(part), part[-1])]
                    lb[part] = np.asarray(far_fn(q[idx], pose_args[0][idx], pose_args[1][idx], *far_grid))[: len(part)]
                frames = np.flatnonzero(lb <= st.surface_skip_far_mm)
            sub = {"far_s": time.perf_counter() - tf}
            for k in range(n_pass):
                if track:
                    sel = np.arange(T) if frames is None else frames
                    redo = sel if base_s is None else np.intersect1d(sel, changed)
                    n_v = self.fm.m.nv
                    if base_s is None:
                        dl, Hh = np.zeros((T, n_v)), np.zeros((T, n_v, n_v))
                        d0, d1 = np.zeros(T), np.zeros(T)
                    else:
                        dl, Hh = np.array(base_s["delta"], copy=True), np.array(base_s["H"], copy=True)
                        d0, d1 = np.array(base_s["d0"], copy=True), np.array(base_s["d1"], copy=True)
                    pol = np.zeros(T, bool)
                    pol[sel] = True
                    tf = time.perf_counter()
                    if len(redo):
                        _, _, (dl_r, H_r, _), (d0_r, d1_r) = surface_polish(info_fn, q, fr, grid, obj_poses, redo,
                                                                            hessian=True, per_frame=True)
                        dl[redo], Hh[redo], d0[redo], d1[redo] = dl_r[redo], H_r[redo], d0_r, d1_r
                    dl[~pol], Hh[~pol] = 0.0, 0.0
                    sub["terms_s"] = sub.get("terms_s", 0.0) + time.perf_counter() - tf
                    if len(sel):
                        info_k = {"depth_mm_max_before": float(d0[sel].max()), "depth_mm_max_after": float(d1[sel].max()),
                                  "depth_mm_mean_before": float(np.maximum(d0[sel], 0).mean()),
                                  "depth_mm_mean_after": float(np.maximum(d1[sel], 0).mean())}
                    else:
                        info_k = {"depth_mm_max_before": 0.0, "depth_mm_max_after": 0.0,
                                  "depth_mm_mean_before": 0.0, "depth_mm_mean_after": 0.0}
                    tf = time.perf_counter()
                    v = info_smooth(dl, Hh, pol, prior_weights(st, self.fm.m.n_joints), st.surface_info_lambda)
                    sub["smooth_s"] = sub.get("smooth_s", 0.0) + time.perf_counter() - tf
                    tf = time.perf_counter()
                    q_new = apply_change(apply_fn, q, v)
                    sub["apply_s"] = sub.get("apply_s", 0.0) + time.perf_counter() - tf
                    surface_state = {"q_in": q_in, "lb": lb, "delta": dl, "H": Hh, "d0": d0, "d1": d1}
                    if windowed:
                        timing["window"]["surface_frames_redone"] = int(len(redo))
                elif info_mode and frames is not None and len(frames) == 0:
                    # every frame farther than surface_skip_far_mm (e.g. the idle hand of a whole-body HOI
                    # clip): nothing to polish, the trajectory stays as it is
                    q_new = q.copy()
                    info_k = {"depth_mm_max_before": 0.0, "depth_mm_max_after": 0.0,
                              "depth_mm_mean_before": 0.0, "depth_mm_mean_after": 0.0}
                elif info_mode:
                    tf = time.perf_counter()
                    _, info_k, (dl, Hh, pol) = surface_polish(info_fn, q, fr, grid, obj_poses, frames, hessian=True)
                    sub["terms_s"] = sub.get("terms_s", 0.0) + time.perf_counter() - tf
                    tf = time.perf_counter()
                    v = info_smooth(dl, Hh, pol, prior_weights(st, self.fm.m.n_joints), st.surface_info_lambda)
                    sub["smooth_s"] = sub.get("smooth_s", 0.0) + time.perf_counter() - tf
                    tf = time.perf_counter()
                    q_new = apply_change(apply_fn, q, v)
                    sub["apply_s"] = sub.get("apply_s", 0.0) + time.perf_counter() - tf
                else:
                    tf = time.perf_counter()
                    q_new, info_k = surface_polish(polish_fn, q, fr, grid, obj_poses, frames)
                    sub["terms_s"] = sub.get("terms_s", 0.0) + time.perf_counter() - tf
                    if st.surface_sg_window > 1 and T > st.surface_sg_window:
                        q_new = q + savgol_filter(q_new - q, st.surface_sg_window, 2, axis=0, mode="interp")
                q = q_new
                q[:, 6:] = np.clip(q[:, 6:], lower, upper)
                surface_info = info_k if k == 0 else {**surface_info, "depth_mm_max_after": info_k["depth_mm_max_after"],
                                                      "depth_mm_mean_after": info_k["depth_mm_mean_after"]}
            timing["surface_s"] = time.perf_counter() - t7
            timing["surface_parts"] = sub
            if frames is not None:
                surface_info = {**surface_info, "skipped_far_frac": 1.0 - len(frames) / max(T, 1)}
            timing["solve_s"] += timing["surface_s"]
        project_info = None
        proj_obj = object_sdf if project_object is None else project_object
        if st.parts_project_iters > 0 and proj_obj is not None and hasattr(proj_obj, "num_parts"):
            from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import KEYPOINT_MAPS
            from extreme_motion_retargeting.tasks.dexterous.parts_collision import (
                project_parts_trajectory,
                robot_hull_collision,
            )

            if self._hull_collision is None:
                kmap = KEYPOINT_MAPS.get(str(self.robot.config.name))
                excl = kmap.collision_excluded if kmap is not None else ()
                self._hull_collision = robot_hull_collision(self.robot, excl)
            tp = time.perf_counter()
            q, project_info, proj_compile_s = project_parts_trajectory(
                self._project, self.fm, self._hull_collision, st, q, fr, proj_obj, lower, upper, m_mm=float(cfg.m_mm),
                m_self_mm=cfg.m_self_mm
            )
            timing["compile_s"] += proj_compile_s
            timing["project_s"] = max(0.0, time.perf_counter() - tp - proj_compile_s)
            timing["solve_s"] += timing["project_s"]
        timing["fps"] = T / timing["solve_s"] if timing["solve_s"] > 0 else float("inf")
        t4 = time.perf_counter()
        terms = score_trajectory(self.model, ccfg, fr, q_raw, comp)
        terms_init = score_trajectory(self.model, ccfg, fr, fr["q_init"], comp)
        timing["score_s"] = time.perf_counter() - t4
        timing["total_s"] = time.perf_counter() - t_all
        timing["seconds_per_frame"] = timing["solve_s"] / max(T, 1)
        act = pads["active"].astype(bool)
        s_loc = np.where(act[..., None], terms["s_local"], np.nan)
        s_world = np.where(act[..., None], terms["s_world"], np.nan)
        log = []
        for t in range(T):
            pen = float(terms["max_penetration_mm"][t])
            palm = float(terms["palm_gap_lb_mm"][t])
            log.append(dict(
                frame=t, pads=np.flatnonzero(act[t]).tolist(), total=float(terms["total"][t]),
                contact=float(terms["contact"][t]), style=float(terms["style"][t]), smooth=float(terms["smooth"][t]),
                collision=float(terms["collision"][t]), max_penetration_mm=pen, min_palm_gap_lb_mm=palm,
                feasible=bool(R["viol"][t] <= 0.0), merit=float(R["merit"][t]), internal_cost=float(R["internal_cost"][t]),
                merit_card_total=float(R["total"][t]), iterations=int(R["iters"][t]), accepted=int(R["n_acc"][t]),
                rescued=bool(R["rescued"][t]), all_rejected_iterations=0,
                init_rejected=bool(terms_init["max_penetration_mm"][t] > cfg.delta_max_mm
                                   or terms_init["palm_gap_lb_mm"][t] < cfg.m_mm),
                init_max_penetration_mm=float(terms_init["max_penetration_mm"][t]),
                init_min_palm_gap_mm=float(terms_init["palm_gap_lb_mm"][t]), hard_allow_mm=cfg.delta_max_mm))
        object_sdf = data["object_sdf"]
        object_info = {"kind": object_sdf.kind, "w_obj": data["w_obj"], "num_points": len(object_sdf.points_local),
                       "empty": object_sdf.is_empty}
        from extreme_motion_retargeting.tasks.dexterous.pseudo_object import LocalPseudoObject

        if isinstance(object_sdf, LocalPseudoObject):
            object_info["local_hulls"] = object_sdf.info()
        elif hasattr(object_sdf, "num_parts"):
            object_info["parts"] = object_sdf.info()
        if hand.num_vertices > 0 and hand.faces.shape[0] > 0:  # diagnostics only
            object_info["human_penetration_mm"] = object_sdf.human_penetration(hand) * 1000.0
        from extreme_motion_retargeting.tasks.dexterous.result import solver_diagnostics

        diag = solver_diagnostics(log, object_info, act, cfg, has_object=True)
        diag.update(frax_variant=self.variant, iterations_mean=float(np.mean(R["iters"])),
                    merit_vs_card_total_maxrel=float(np.max(np.abs(R["total"] - terms["total"])
                                                            / np.maximum(np.abs(terms["total"]), 1.0))))
        if verbose:
            print(f"frax[{self.variant}] {T} frames, solve {timing['solve_s']:.2f}s ({timing['fps']:.1f} FPS), "
                  f"compile {timing['compile_s']:.1f}s")
        extra_diag = dict(diag)
        if surface_info is not None:
            extra_diag["surface_polish"] = surface_info
        if project_info is not None:
            extra_diag["parts_project"] = project_info
        return RetargetResult(
            q=q, q_raw=q_raw, q_init=fr["q_init"], s_star_local=s_loc, s_star_world=s_world,
            active_pads=act.copy(), pad_c=pads["c"], pad_d=pads["d"], pad_force=pads["force"], cost_log=log,
            timing=timing, pad_links=list(robot.pad_links),
            config={**cfg.to_dict(), "frax": {**self.settings.__dict__, "variant": self.variant}},
            object_info=object_info, diagnostics=extra_diag,
            state={"R": R, "surface": surface_state} if keep_state else None)


__all__ = ["FastModel", "FraxRetargeter", "FraxSettings", "frax_settings"]
