"""Stage 2 of the parkour solver: a converged trust-region SQP per frame (JAX float64 and ElastiQP, CPU).

Per frame, from the previous frame's pose advanced by the reference root twist::

    repeat (at most max_iters):
        linearise the objective (Gauss-Newton) and the hard rows at q        (:mod:`.costs`)
        v = argmin 0.5 v'Hv + g'v   s.t.  c + J v >= 0,  lo <= v <= hi        (ElastiQP; the box holds the trust
                                                                               region, the joint limits and the
                                                                               joint velocity limits)
        q+ = q (+) v
        accept q+ when the exact merit  f(q) + penalty * sum_i max(0, -c_i(q))  decreases (the true signed
        distances at q+, with the rows selected again there), and widen the trust region; else shrink it
    until the step is below tol or the trust region below radius_min

The hard rows ``c_i >= 0`` are the terrain against every link's closest envelope points (at the frame and at the
poses between the two frames), the terrain edges against the links' hulls, the capsule spines and the capsule
self-collision; the joint limits hold exactly (the step is clipped to them). After a frame the heading of every
effector that has just touched down is latched.

:class:`FrameSolver` compiles one kernel per padded terrain shape: a ``lax.scan`` over blocks of ``block`` frames
with the terrain's heights as data, so clips of any length share it.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from emr.solvers.jax_setup import CompiledCache
from emr.tasks.parkour import costs
from emr.tasks.parkour.config import ParkourConfig

FRAME_KEYS = (
    "A", "C", "K", "pelvis_rot", "torso_rot", "bone_dir", "bone_w", "root", "root_w", "on", "act", "point",
    "normal", "heading", "mask", "height", "scale", "edge", "edge_valid", "twist", "vel_w", "acc_w", "swing_floor",
    "swing_w", "vel_lim", "max_iters", "q_tgt", "q_tgt1", "q_tgt2", "q_alt", "couple_root", "acc_root", "trunk_w",
    "post_w", "prox_w", "prox_root", "use_init", "sub_on", "eff_corners", "eff_center", "eff_normal", "eff_forward",
    "flat", "step_ref", "step_cap", "rot_cap", "env_n", "env_t", "env_f", "env_y", "sole_normal",
    "corner_height",
)  # fmt: skip


def build_statics(model: Any, geom: Any, config: ParkourConfig, dims: Any) -> costs.Statics:
    """The robot's fixed arrays for the rows (:class:`~.costs.Statics`). ``dims``: its
    :class:`~.anchors.RobotDims` (the effectors' contact points)."""
    robot, spec = model.robot, config.solver
    kp_j, kp_off = geom.keypoint_table()
    effs = dims.effectors
    names = list(geom.links)
    env_j, env_p, env_l = geom.envelope_table()
    counts = np.bincount(env_l, minlength=len(names))
    pmax = int(counts.max())
    env_idx = np.zeros((len(names), pmax), dtype=np.int64)
    env_valid = np.zeros((len(names), pmax), dtype=bool)
    for l in range(len(names)):
        idx = np.flatnonzero(env_l == l)
        env_idx[l, : len(idx)], env_valid[l, : len(idx)] = idx, True
    eff_links = {s.link for s in effs}
    kmax = max(spec.foot_points, spec.points_per_link, spec.sub_points)
    env_keep, sub_keep = [], []
    for l, name in enumerate(names):
        k = min(spec.foot_points if name in eff_links else spec.points_per_link, int(counts[l]))
        env_keep += [l * kmax + i for i in range(k)]
        sub_keep += [l * kmax + i for i in range(min(spec.sub_points, int(counts[l])))]
    hull = geom.hull_table()
    cap_j, cap_p, cap_r = [], [], []
    caps = geom.capsules
    for c in range(len(caps.links)):
        link = caps.links[c]
        if link not in geom.links or spec.capsule_samples <= 0:
            continue
        for s in np.linspace(0.0, 1.0, spec.capsule_samples):
            p = (1 - s) * caps.p0[c] + s * caps.p1[c]
            r_in = min(float(caps.radius[c]), -float(geom.links[link].planes.signed_distance(p))) - 0.001
            if r_in >= 0.008:
                cap_j.append(int(caps.joints[c]))
                cap_p.append(p)
                cap_r.append(r_in)
    nq_fb, nv_fb = int(robot.nq_floating), int(robot.nv_floating)
    joints = model.joint_names
    posture = np.zeros((len(joints), 4))
    for name in config.posture_joints:
        side = 0 if "left" in name else 1
        posture[joints.index(name), side + (0 if "ankle" in name else 2)] = 1.0
    q_rest = np.array(robot.default_configuration, dtype=np.float64)[nq_fb:]
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
    for i, name in enumerate(joints):
        if "knee" in name:
            q_rest[i] = 0.3 * np.sign(hi[i] + lo[i])
    # the acceleration rows weigh the joints that no target holds firmly more: the ankles and wrists of the posture
    # prior (their pose follows from the end links' orientations alone) and the hips' and waist's yaw (a turn about
    # the limb's or trunk's own axis moves no body vertex much)
    acc_scale = np.ones(len(joints))
    for i, name in enumerate(joints):
        if name in config.posture_joints:
            acc_scale[i] = config.weights.accel_distal
        elif "yaw" in name and ("hip" in name or "waist" in name):
            acc_scale[i] = config.weights.accel_yaw
    return costs.Statics(
        kp_joint=np.asarray(kp_j, dtype=np.int64),
        kp_off=np.asarray(kp_off, dtype=np.float64),
        eff_joint=np.asarray([s.joint for s in effs], dtype=np.int64),
        eff_corners=np.stack([np.asarray(s.corners) for s in effs]),
        eff_is_foot=np.asarray([e.kind == "foot" for e in config.effectors]),
        eff_posture=posture,
        pelvis_joint=int(model.link_joint_index(config.pelvis_link)),
        torso_joint=int(model.link_joint_index(config.torso_link)),
        env_joint=env_j,
        env_pts=env_p,
        env_idx=env_idx,
        env_valid=env_valid,
        env_keep=np.asarray(env_keep, dtype=np.int64),
        sub_keep=np.asarray(sub_keep, dtype=np.int64),
        kmax=int(kmax),
        hull_joint=np.asarray(hull["joints"], dtype=np.int64),
        hull_n=np.asarray(hull["normals"]),
        hull_d=np.asarray(hull["offsets"]),
        cap_joint=np.asarray(cap_j, dtype=np.int64),
        cap_pts=np.asarray(cap_p, dtype=np.float64).reshape(-1, 3),
        cap_r=np.asarray(cap_r, dtype=np.float64),
        q_rest=q_rest,
        acc_scale=acc_scale,
        nq_fb=nq_fb,
        nv_fb=nv_fb,
    )


class FrameSolver:
    """The per-frame SQP of a robot and a config (module docstring).

    Args:
        model: the :class:`~emr.robots.humanoid.HumanoidModel`.
        geom: its :class:`~.robot_geom.ParkourRobotGeometry`.
        config: the parkour config.
        dims: the robot's :class:`~.anchors.RobotDims`.
        sc: the capsule self-collision (None: off).
        q_min, q_max, v_max: joint limits and velocity limits ``[nu]``.
    """

    def __init__(
        self,
        model: Any,
        geom: Any,
        config: ParkourConfig,
        dims: Any,
        sc: Any,
        q_min: np.ndarray,
        q_max: np.ndarray,
        v_max: np.ndarray,
    ) -> None:
        self.model, self.config, self.sc = model, config, sc
        self.statics = build_statics(model, geom, config, dims)
        self.q_min = np.asarray(q_min, dtype=np.float64) + config.solver.limit_margin
        self.q_max = np.asarray(q_max, dtype=np.float64) - config.solver.limit_margin
        self.v_max = np.asarray(v_max, dtype=np.float64) * config.solver.velocity_scale
        # Per-hull bounding spheres derived from statics envelope points (for fast edge-hull culling)
        st = self.statics
        n_links = int(st.env_idx.shape[0])
        j_to_sphere: dict[int, tuple[np.ndarray, float]] = {}
        for l in range(n_links):
            idx = st.env_idx[l, st.env_valid[l]]
            pts = st.env_pts[idx]
            c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
            j_to_sphere[int(st.env_joint[idx[0]])] = (c, float(np.linalg.norm(pts - c, axis=-1).max()))
        self._hull_c = np.zeros((len(st.hull_joint), 3), dtype=np.float64)
        self._hull_r = np.full(len(st.hull_joint), 0.5, dtype=np.float64)
        for i, hj in enumerate(st.hull_joint):
            if int(hj) in j_to_sphere:
                self._hull_c[i], self._hull_r[i] = j_to_sphere[int(hj)]
        self._kernels: CompiledCache = CompiledCache(4)
        self._compiled: set[Any] = set()

    # ------------------------------------------------------------------ the kernel
    def _frame_fn(self) -> Any:
        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        robot, st, sc = self.model.robot, self.statics, self.sc
        spec, cfg = self.config.solver, self.config
        w = {k: float(getattr(cfg.weights, k)) for k in cfg.weights.__dataclass_fields__}
        nv, nq_fb, nv_fb = int(robot.nv), st.nq_fb, st.nv_fb
        nq = int(robot.nq)
        q_min, q_max, v_max = jnp.asarray(self.q_min), jnp.asarray(self.q_max), jnp.asarray(self.v_max)
        hull_c_j, hull_r_j = jnp.asarray(self._hull_c), jnp.asarray(self._hull_r)
        eye = jnp.eye(nv)
        box_g = jnp.concatenate([eye, -eye])
        mu = spec.penalty
        n_sub_rows = len(st.sub_keep) * spec.substeps
        kp0_j, kp0_off = int(st.kp_joint[0]), jnp.asarray(st.kp_off[0])

        def pelvis_from_tfs(tfs: Any) -> Any:
            tf = tfs[kp0_j]
            return tf[:3, 3] + tf[:3, :3] @ kp0_off

        def pelvis_point(q: Any) -> Any:
            return pelvis_from_tfs(robot.joint_to_world_transforms(q))

        def evaluate(
            q: Any,
            fr: Any,
            lat: Any,
            heights: Any,
            meta: Any,
            max_h1: Any = None,
            flat_w1: Any = None,
            flat_w2: Any = None,
            m_cap: Any = None,
        ) -> Any:
            """Evaluate exact merit, objective, hard rows and cache. When ``m_cap`` is given, skips substep
            evaluation whenever main-pose merit alone already fails to improve ``m_cap`` (exact early reject)."""
            c_env0, c_rest, cache_m = costs.hard_values_main(
                robot,
                st,
                sc,
                spec,
                q,
                fr,
                heights,
                meta,
                max_h1=max_h1,
                flat_w1=flat_w1,
                flat_w2=flat_w2,
                hull_c=hull_c_j,
                hull_r=hull_r_j,
                need_grad=False,
                near_tau_main=0.10,
            )
            pose0 = cache_m.pop("pose0")
            f = costs.objective(robot, st, w, spec.margin, q, fr, lat, tfs=pose0["tfs"])
            viol_m = jnp.sum(jnp.maximum(-c_env0 - spec.slack, 0.0)) + jnp.sum(jnp.maximum(-c_rest - spec.slack, 0.0))
            m_main = f + mu * viol_m
            dt = q.dtype

            def _do_sub() -> tuple[Any, list[dict[str, Any]]]:
                return costs.hard_values_substeps(
                    robot,
                    st,
                    spec,
                    q,
                    fr,
                    heights,
                    meta,
                    max_h1=max_h1,
                    flat_w1=flat_w1,
                    need_grad=False,
                    near_tau_sub=0.055,
                )

            if m_cap is not None:

                def _skip_sub() -> tuple[Any, list[dict[str, Any]]]:
                    r2 = len(st.sub_keep)
                    dummy_poses = [
                        {
                            "tfs": jnp.zeros((nv, 4, 4), dtype=dt),
                            "sel": jnp.zeros(r2, dtype=st.env_idx.dtype),
                            "pts": jnp.zeros((r2, 3), dtype=dt),
                            "phi": jnp.zeros(r2, dtype=dt),
                            "grad": None,
                            "ok": jnp.zeros(r2, dtype=bool),
                            "share": k / (spec.substeps + 1.0),
                            "q": jnp.zeros(nq, dtype=dt),
                        }
                        for k in range(1, spec.substeps + 1)
                    ]
                    return jnp.ones(n_sub_rows, dtype=dt), dummy_poses

                c_sub, sub_poses = jax.lax.cond(m_main < m_cap, _do_sub, _skip_sub)
            else:
                c_sub, sub_poses = _do_sub()

            cache_m["poses"] = [pose0, *sub_poses]
            c_all = jnp.concatenate([c_env0, c_sub, c_rest])
            m_all = m_main + mu * jnp.sum(jnp.maximum(-c_sub - spec.slack, 0.0))
            return m_all, f, c_all, cache_m

        def linearize(
            q: Any,
            fr: Any,
            lat: Any,
            cache: Any,
            heights: Any = None,
            meta: Any = None,
            flat_w1: Any = None,
            flat_w2: Any = None,
        ) -> Any:
            tfs = cache["poses"][0]["tfs"]
            jvw = robot._joint_jacobians(tfs)
            h, g = costs.gauss_newton(robot, st, w, spec.margin, q, fr, lat, tfs=tfs, jvw=jvw)
            jac = costs.hard_rows(
                robot,
                st,
                sc,
                spec,
                fr,
                cache,
                heights=heights,
                meta=meta,
                flat_w1=flat_w1,
                flat_w2=flat_w2,
                grad_tau=0.25,
                jvw0=jvw,
            )
            return h + w["damping"] * eye, g, jac

        def joint_box(fr: Any) -> tuple[Any, Any]:
            prev = fr["q_prev"][nq_fb:]
            lo = jnp.maximum(q_min, prev - v_max * fr["vel_lim"])
            hi = jnp.minimum(q_max, prev + v_max * fr["vel_lim"])
            return jnp.minimum(lo, hi), jnp.maximum(lo, hi)

        def solve_qp(q: Any, data: Any, c: Any, radius: Any, lo_q: Any, hi_q: Any) -> Any:
            h, g, jac = data
            qa = q[nq_fb:]
            lo = jnp.concatenate([jnp.full(nv_fb, -radius), jnp.minimum(jnp.maximum(lo_q - qa, -radius), 0.0)])
            hi = jnp.concatenate([jnp.full(nv_fb, radius), jnp.maximum(jnp.minimum(hi_q - qa, radius), 0.0)])

            # Exact unconstrained KKT fast path verified against ALL hard rows (~13 us Cholesky vs ~95 us ElastiQP)
            v_unc = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(h), -g)
            feas_unc = (
                jnp.all(jnp.isfinite(v_unc))
                & jnp.all(v_unc >= lo)
                & jnp.all(v_unc <= hi)
                & jnp.all(c + jac @ v_unc >= -1e-9)
            )

            def _eqp_rows(c_r: Any, j_r: Any) -> Any:
                res = eqp.solve(
                    h,
                    g,
                    jnp.concatenate([-j_r, box_g]),
                    jnp.concatenate([c_r, hi, -lo]),
                    jnp.concatenate(
                        [jnp.full(c_r.shape[0], spec.qp_penalty), jnp.full(2 * nv, 100.0 * spec.qp_penalty)]
                    ),
                    eps_abs=spec.qp_tol,
                    ruiz=False,
                    target_kappa=0.0,
                )
                return jnp.where(jnp.all(jnp.isfinite(res.x)), res.x, 0.0)

            def _run_eqp() -> Any:
                # KKT-exact active-subset solve: solve the 96 tightest rows first, verify feasibility of every
                # dropped row at v_sm, and fall back to the full problem only if any dropped row is violated.
                k_sm = min(96, int(c.shape[0]))
                if k_sm < int(c.shape[0]):
                    neg_c, idx = jax.lax.top_k(-c, k_sm)
                    v_sm = _eqp_rows(-neg_c, jac[idx])
                    mask_in = jnp.zeros(c.shape[0], dtype=bool).at[idx].set(True)
                    ok_sm = jnp.all(mask_in | ((c + jac @ v_sm) >= -spec.qp_tol))
                    return jax.lax.cond(ok_sm, lambda: v_sm, lambda: _eqp_rows(c, jac))
                return _eqp_rows(c, jac)

            v = jax.lax.cond(feas_unc, lambda: v_unc, _run_eqp)
            return jnp.clip(v, lo, hi)

        def pace(qn: Any, fr: Any) -> Any:
            """``qn`` with its root kept within the frame's pace of the previous pose: the root's turn from the
            previous pose at most ``rot_cap``, and the pelvis within ``step_cap`` of where the root path's own
            step carries it from the previous pose. A body that fell behind catches up over frames, not in one."""
            q_prev = fr["q_prev"]
            ang = 2.0 * jnp.arccos(jnp.clip(jnp.abs(jnp.sum(q_prev[3:7] * qn[3:7])), 0.0, 1.0))
            s = jnp.minimum(1.0, fr["rot_cap"] / jnp.maximum(ang, 1e-9))
            quat = jnp.where(s < 1.0, costs.quat_slerp(q_prev[3:7], qn[3:7], s), qn[3:7])
            qn = qn.at[3:7].set(quat)
            d = pelvis_point(qn) - (pelvis_point(q_prev) + fr["step_ref"])
            dist = jnp.linalg.norm(d)
            over = jnp.maximum(dist - fr["step_cap"], 0.0)
            return qn.at[:3].add(-d * over / jnp.maximum(dist, 1e-9))

        def retract(q: Any, v: Any, lo_q: Any, hi_q: Any, fr: Any = None) -> Any:
            qn = robot.integrate(q, v, 1.0)
            qn = qn.at[nq_fb:].set(jnp.clip(qn[nq_fb:], lo_q, hi_q))
            return qn if fr is None else pace(qn, fr)

        def frame(carry: Any, fr: Any, heights: Any, meta: Any, max_h1: Any, flat_w1: Any, flat_w2: Any) -> Any:
            q_prev, q_prev2, lat_dir, lat_on = carry

            def _noop() -> Any:
                zero_i = jnp.zeros((), jnp.int32)
                zero_f = jnp.zeros((), q_prev.dtype)
                zero_b = jnp.zeros((), bool)
                return carry, (
                    q_prev,
                    {
                        "iters": zero_i,
                        "accepted": zero_i,
                        "objective": zero_f,
                        "violation": zero_f,
                        "violation_max": zero_f,
                        "radius": zero_f,
                        "recovered": zero_b,
                        "frozen": zero_b,
                    },
                )

            def _active() -> Any:
                fr_l = {**fr, "q_prev": q_prev, "q_prev2": q_prev2}
                pel_prev = pelvis_point(q_prev)
                if spec.lag_release > 0:
                    lag = jnp.linalg.norm(fr_l["root"] - fr_l["step_ref"] - pel_prev)
                    ease = jnp.where(fr_l["use_init"], 1.0, 1.0 / (1.0 + (lag / spec.lag_release) ** 2))
                    fr_l = {**fr_l, "scale": fr_l["scale"] * ease}
                lat = (lat_dir, lat_on)
                lo_q, hi_q = joint_box(fr_l)
                clip_q = lambda x: x.at[nq_fb:].set(jnp.clip(x[nq_fb:], lo_q, hi_q))  # noqa: E731
                q_a = pace(
                    clip_q(jnp.where(fr_l["use_init"], fr_l["q_tgt"], robot.integrate(q_prev, fr_l["twist"], 1.0))),
                    fr_l,
                )
                q_b = jnp.where(fr_l["use_init"], pace(clip_q(fr_l["q_alt"]), fr_l), clip_q(q_prev))
                inf_s = jnp.asarray(jnp.inf, dtype=q_prev.dtype)
                ev_a = evaluate(q_a, fr_l, lat, heights, meta, max_h1, flat_w1, flat_w2, m_cap=inf_s)
                same = jnp.all(q_a == q_b)
                ev_b = jax.lax.cond(
                    same,
                    lambda: ev_a,
                    lambda: evaluate(q_b, fr_l, lat, heights, meta, max_h1, flat_w1, flat_w2, m_cap=inf_s),
                )
                first = ev_a[0] <= ev_b[0]
                q0 = jnp.where(first, q_a, q_b)
                ev0 = jax.tree_util.tree_map(lambda a, b: jnp.where(first, a, b), ev_a, ev_b)

                def body(s: Any) -> Any:
                    q, m, f, c, tfs_cur, data, r, i, n_acc, n_re, _ = s
                    v = solve_qp(q, data, c, r, lo_q, hi_q)
                    qn = retract(q, v, lo_q, hi_q, fr_l)
                    mn, fn, cn, cache_n = evaluate(
                        qn, fr_l, lat, heights, meta, max_h1, flat_w1, flat_w2, m_cap=m - 1e-10
                    )
                    acc = mn < m - 1e-10
                    h, g, jac = data
                    pred = -(g @ v + 0.5 * v @ (h @ v)) + mu * (
                        jnp.sum(jnp.maximum(-c - spec.slack, 0.0))
                        - jnp.sum(jnp.maximum(-(c + jac @ v) - spec.slack, 0.0))
                    )
                    good = (m - mn) > 0.5 * pred
                    r_n = jnp.where(acc, jnp.where(good, jnp.minimum(2.0 * r, spec.radius_max), r), spec.shrink * r)
                    q_n = jnp.where(acc, qn, q)
                    tfs_n = jnp.where(acc, cache_n["poses"][0]["tfs"], tfs_cur)
                    far = jnp.linalg.norm(pelvis_from_tfs(tfs_n) - fr_l["root"]) > spec.restart_dist
                    again = (r_n < spec.radius_min) & far & (n_re < spec.restarts)
                    r_n = jnp.where(again, spec.radius, r_n)
                    floor = jnp.where(n_acc + acc > 0, spec.radius_min, 0.01 * spec.radius_min)
                    done = (acc & (jnp.max(jnp.abs(v)) < spec.tol)) | (r_n < floor)
                    need_lin = acc & (~done) & ((i + 1) < fr_l["max_iters"])
                    data_n = jax.lax.cond(
                        need_lin,
                        lambda: linearize(qn, fr_l, lat, cache_n, heights, meta, flat_w1, flat_w2),
                        lambda: data,
                    )
                    pick = lambda a, b: jnp.where(acc, a, b)  # noqa: E731
                    return (
                        q_n,
                        pick(mn, m),
                        pick(fn, f),
                        pick(cn, c),
                        tfs_n,
                        data_n,
                        r_n,
                        i + 1,
                        n_acc + acc,
                        n_re + again,
                        done,
                    )

                # Single outer loop (at most 2 passes: normal + optional recovery) so XLA compiles ONE while_loop!
                moving = jnp.linalg.norm(fr_l["step_ref"]) > 0.002
                zero_i = jnp.zeros((), jnp.int32)
                m0, f0, c0, cache0 = ev0
                tfs0 = cache0["poses"][0]["tfs"]
                dummy_sol = (q0, m0, f0, c0, tfs0, jnp.asarray(spec.radius), zero_i, zero_i)

                def outer_body(os_: Any) -> Any:
                    attempt, q_st, ev_st, best_sol, rec_flag, _ = os_
                    ms, fs, cs, caches = ev_st
                    tfss = caches["poses"][0]["tfs"]
                    init = (
                        q_st,
                        ms,
                        fs,
                        cs,
                        tfss,
                        linearize(q_st, fr_l, lat, caches, heights, meta, flat_w1, flat_w2),
                        jnp.asarray(spec.radius),
                        zero_i,
                        zero_i,
                        zero_i,
                        jnp.zeros((), bool),
                    )
                    q_r, m_r, f_r, c_r, tfs_r, _, r_r, it_r, n_acc_r, _, _ = jax.lax.while_loop(
                        lambda s: ~s[-1] & (s[7] < fr_l["max_iters"]), body, init
                    )
                    sol_r = (q_r, m_r, f_r, c_r, tfs_r, r_r, it_r, n_acc_r)
                    is_first = attempt == 0
                    # If pass 1 (recovery): accept alt only if hard rows met and lower merit than pass 0
                    ok_rec = (jnp.max(jnp.maximum(-c_r, 0.0)) < spec.slack + 1e-4) & (m_r < best_sol[1])
                    merged_rec = jax.tree_util.tree_map(lambda a, b: jnp.where(ok_rec, a, b), sol_r, best_sol)
                    merged_rec = (*merged_rec[:6], best_sol[6] + it_r, merged_rec[7])
                    new_best = jax.tree_util.tree_map(lambda a, b: jnp.where(is_first, a, b), sol_r, merged_rec)
                    new_rec = jnp.where(is_first, jnp.zeros((), bool), ok_rec)

                    pel_sol = pelvis_from_tfs(sol_r[4])
                    gap = fr_l["root"] - pel_sol
                    still = jnp.linalg.norm(pel_sol - pel_prev) < 0.002
                    stalled = ((n_acc_r == 0) | still) & moving & (jnp.linalg.norm(gap) > 0.01)
                    need_rec = is_first & (((jnp.linalg.norm(gap) > spec.recover_dist) | stalled) & ~fr_l["use_init"])
                    q_next = jnp.where(need_rec, pace(clip_q(q_r.at[:3].add(gap)), fr_l), q_st)
                    ev_next = jax.lax.cond(
                        need_rec,
                        lambda: evaluate(q_next, fr_l, lat, heights, meta, max_h1, flat_w1, flat_w2, m_cap=inf_s),
                        lambda: ev_st,
                    )
                    return (attempt + 1, q_next, ev_next, new_best, new_rec, ~need_rec)

                _, _, _, best, recovered, _ = jax.lax.while_loop(
                    lambda os_: ~os_[-1] & (os_[0] < 2),
                    outer_body,
                    (zero_i, q0, ev0, dummy_sol, jnp.zeros((), bool), jnp.zeros((), bool)),
                )
                q, m, f, c, tfs, r, it, n_acc = best
                f_w = jnp.einsum("eab,eb->ea", tfs[st.eff_joint, :3, :3], fr_l["eff_forward"])
                n = fr_l["normal"]
                f_p = f_w - jnp.sum(f_w * n, -1, keepdims=True) * n
                f_p = f_p / jnp.sqrt(jnp.sum(f_p * f_p, -1, keepdims=True) + 1e-12)
                t1 = fr_l["heading"]
                ang = jnp.arctan2(jnp.sum(jnp.cross(t1, f_p) * n, -1), jnp.sum(f_p * t1, -1))
                ang = jnp.clip(ang, -jnp.radians(spec.yaw_latch), jnp.radians(spec.yaw_latch))
                f_l = jnp.cos(ang)[:, None] * t1 + jnp.sin(ang)[:, None] * jnp.cross(n, t1)
                new = fr_l["on"] & ~lat_on
                lat_next = jnp.where(new[:, None], f_l, lat_dir)
                stats = {
                    "iters": it,
                    "accepted": n_acc,
                    "objective": f,
                    "violation": jnp.sum(jnp.maximum(-c, 0.0)),
                    "violation_max": jnp.max(jnp.maximum(-c, 0.0)),
                    "radius": r,
                    "recovered": recovered,
                    "frozen": (n_acc == 0) & moving & ~fr_l["use_init"] & (jnp.linalg.norm(q - q_prev) < 1e-9),
                }
                return (q, q_prev, lat_next, fr_l["on"]), (q, stats)

            return jax.lax.cond(fr["max_iters"] > 0, _active, _noop)

        self.parts = {
            "evaluate": evaluate,
            "linearize": linearize,
            "solve_qp": solve_qp,
            "retract": retract,
            "joint_box": joint_box,
        }  # for tests and diagnostics
        return frame

    def _kernel(self, shape: tuple[int, int]) -> Any:
        import jax

        if (hit := self._kernels.lookup(shape)) is not None:
            return hit
        self._kernels.make_room()
        frame = self._frame_fn()

        def block(carry: Any, frames: Any, heights: Any, meta: Any, max_h1: Any, flat_w1: Any, flat_w2: Any) -> Any:
            return jax.lax.scan(
                lambda c, fr: frame(c, fr, heights, meta, max_h1, flat_w1, flat_w2), carry, frames
            )

        self._kernels[shape] = jax.jit(block)
        return self._kernels[shape]

    # ------------------------------------------------------------------ numpy side
    def solve(
        self,
        frames: dict[str, np.ndarray],
        terrain: Any,
        q_start: np.ndarray,
        lat_start: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
        """Solve the frames ``frames`` (:data:`FRAME_KEYS`, each ``[T, ...]``) on ``terrain`` from the pose
        ``q_start``. Returns ``q [T, nq]``, per-frame statistics and the timing (``compile_s``, ``solve_s``)."""
        import jax.numpy as jnp

        from emr.geometry.terrain import pack_heightfield, window_flat_table, window_max_table

        spec = self.config.solver
        heights, meta = pack_heightfield(terrain, window=spec.sdf_window + 1)
        max_h1 = window_max_table(heights, 1)
        flat_w1 = window_flat_table(heights, 1, max_h=max_h1)
        flat_w2 = flat_w1 if spec.sdf_window == 1 else window_flat_table(heights, spec.sdf_window)
        first = heights.shape not in self._kernels or heights.shape not in self._compiled
        kernel = self._kernel(heights.shape)
        t_len = len(frames["A"])
        b = int(spec.block)
        pad = (-t_len) % b
        data = {}
        for k in FRAME_KEYS:
            x = np.asarray(frames[k])
            if pad:
                x = np.concatenate([x, np.repeat(x[-1:], pad, axis=0)])
            if k == "max_iters" and pad:
                x = x.copy()
                x[t_len:] = 0
            data[k] = x
        carry = (
            jnp.asarray(q_start),
            jnp.asarray(q_start),
            jnp.asarray(np.zeros((4, 3)) if lat_start is None else lat_start[0]),
            jnp.asarray(np.zeros(4, dtype=bool) if lat_start is None else lat_start[1]),
        )
        h_j, m_j = jnp.asarray(heights), jnp.asarray(meta)
        mh_j, fw1_j, fw2_j = jnp.asarray(max_h1), jnp.asarray(flat_w1), jnp.asarray(flat_w2)
        qs, stats = [], []
        timing = {"compile_s": 0.0, "solve_s": 0.0}
        for s in range(0, t_len + pad, b):
            blk = {k: jnp.asarray(v[s : s + b]) for k, v in data.items()}
            t0 = time.perf_counter()
            carry, (q_b, st_b) = kernel(carry, blk, h_j, m_j, mh_j, fw1_j, fw2_j)
            q_b = np.asarray(q_b)
            dt = time.perf_counter() - t0
            if first and s == 0:
                # the first block compiles: its own solve time is estimated from the later blocks
                timing["compile_s"] += dt
                self._compiled.add(heights.shape)
            else:
                timing["solve_s"] += dt
            qs.append(q_b)
            stats.append({k: np.asarray(v) for k, v in st_b.items()})
        if first and t_len + pad > b:
            per_block = timing["solve_s"] / ((t_len + pad) // b - 1)
            timing["compile_s"] = max(timing["compile_s"] - per_block, 0.0)
            timing["solve_s"] += per_block
        q = np.concatenate(qs)[:t_len]
        out = {k: np.concatenate([s[k] for s in stats])[:t_len] for k in stats[0]}
        return q, out, timing


__all__ = ["FRAME_KEYS", "FrameSolver", "build_statics"]
