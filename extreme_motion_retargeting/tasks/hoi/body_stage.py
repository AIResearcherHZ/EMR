"""Stage-3 whole-body differential IK, self-collision pair selection and trajectory smoothing for HOI.

Holds :class:`BodyStage` together with its lazy frax subclasses (:func:`_frax_parts`) and the
banded normal-equation helpers (:class:`_Band`, :func:`_normal`, :func:`_active_rows`).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

from extreme_motion_retargeting.solvers.block_programs import (
    MapProgram,
    ProgramCache,
    RowProgram,
    ScanProgram,
)
from extreme_motion_retargeting.tasks.hoi import head_still
from extreme_motion_retargeting.tasks.hoi.config import (
    FINGER_MODES,
    arm_links,
    foot_links,
    load_body_config,
    robot_settings,
    torso_link,
)
from extreme_motion_retargeting.tasks.hoi.elbow_rows import SmoothElbowRows
from extreme_motion_retargeting.tasks.hoi.leg_rows import SmoothLegRows, hip_links
from extreme_motion_retargeting.tasks.hoi.object_stage import contact_blend
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

# Block sizes of the smoothing's per-frame linearisation loop (solvers/block_programs.py): whole 256-frame
# blocks, then the smallest block that holds the rest; two sizes keep the compiled programs few.
LIN_BLOCKS = (128, 256)

# Slot counts of the selected self-collision link pairs (BodyStage._sc_slots), per group: few sizes, so that few
# programs are compiled across clips (an unused slot still costs its block of sphere distances in every IK step).
SC_SMALL_SLOTS = (64, 256)  # pairs of two links with at most ``sc_small_block`` spheres each
SC_BIG_SLOTS = (16, 64, 256)  # the other pairs
SC_SLOT_SIZES = tuple(sorted(set(SC_SMALL_SLOTS + SC_BIG_SLOTS)))
SC_FAR = 1.0e3  # h (m) of an unused slot's row
# frame keys of the free-finger rows (finger_mode "joint" / "track")
JOINT_KEYS = ("fingers_track", "pad_frame", "pad_local", "pad_target", "pad_w", "obj_planes")


def _quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _quat_log_np(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0.0, -q, q)
    w, v = q[..., 0], q[..., 1:]
    s_sq = np.sum(v * v, axis=-1)
    is_small = s_sq < 1e-8
    s = np.sqrt(np.where(is_small, 1.0, s_sq))
    w_safe = np.where(is_small, w, 1.0)
    scale = np.where(is_small, 2.0 / w_safe * (1.0 - s_sq / (3.0 * w_safe * w_safe)), 2.0 * np.arctan2(s, w) / s)
    return scale[..., None] * v


def _quat_exp_np(rv: np.ndarray) -> np.ndarray:
    th_sq = np.sum(rv * rv, axis=-1)
    is_small = th_sq < 1e-8
    th = np.sqrt(np.where(is_small, 1.0, th_sq))
    w = np.where(is_small, 1.0 - th_sq / 8.0, np.cos(0.5 * th))
    s = np.where(is_small, 0.5 - th_sq / 48.0, np.sin(0.5 * th) / th)
    return np.concatenate([w[..., None], s[..., None] * rv], axis=-1)


def _robot_diff_np(q0: Any, q1: Any, quat_base: bool = True) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    if not quat_base:
        return b - a
    qc = a[..., 3:7].copy()
    qc[..., 1:] = -qc[..., 1:]
    qrel = _quat_mul_np(qc, b[..., 3:7])
    return np.concatenate([b[..., :3] - a[..., :3], _quat_log_np(qrel), b[..., 7:] - a[..., 7:]], axis=-1)


def _robot_integ_np(q: Any, v: Any, quat_base: bool = True) -> np.ndarray:
    qa = np.asarray(q, dtype=np.float64)
    va = np.asarray(v, dtype=np.float64)
    if not quat_base:
        return qa + va
    qn = _quat_mul_np(qa[..., 3:7], _quat_exp_np(va[..., 3:6]))
    qn = qn / np.linalg.norm(qn, axis=-1, keepdims=True)
    return np.concatenate([qa[..., :3] + va[..., :3], qn, qa[..., 7:] + va[..., 6:]], axis=-1)


def _blend_q(q_a: np.ndarray, q_b: np.ndarray, alpha: np.ndarray, finger_q: np.ndarray | None = None,
             fingers_frozen: bool = True) -> np.ndarray:
    w = np.asarray(alpha, dtype=np.float64).reshape(-1, 1)
    out = (1.0 - w) * q_a + w * q_b
    qa, qb = q_a[:, 3:7], q_b[:, 3:7]
    sgn = np.where(np.sum(qa * qb, axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    qm = (1.0 - w) * qa + w * (sgn * qb)
    qm /= np.maximum(np.linalg.norm(qm, axis=-1, keepdims=True), 1e-12)
    out[:, 3:7] = qm
    if fingers_frozen and finger_q is not None:
        out[:, finger_q] = q_b[:, finger_q]
    return out


def _parse_window(window: Any, T: int, merge_gap: int = 8) -> list[tuple[int, int]] | None:
    if window is None:
        return None
    if isinstance(window, slice):
        a, b = window.indices(T)[:2]
        return [] if b <= a else [(a, b)]
    if isinstance(window, tuple) and len(window) == 2:
        a, b = max(0, int(window[0])), min(T, int(window[1]))
        return [] if b <= a else [(a, b)]
    arr = np.asarray(window)
    if arr.dtype == bool:
        idx = np.flatnonzero(arr[:T])
        if not len(idx):
            return []
        splits = np.flatnonzero(np.diff(idx) > merge_gap) + 1
        return [(int(g[0]), int(g[-1]) + 1) for g in np.split(idx, splits)]
    if arr.ndim == 1:
        if not len(arr):
            return []
        if len(arr) == 2 and int(arr[1]) - int(arr[0]) > 1:
            a, b = max(0, int(arr[0])), min(T, int(arr[1]))
            return [] if b <= a else [(a, b)]
        a, b = max(0, int(arr.min())), min(T, int(arr.max()) + 1)
        return [] if b <= a else [(a, b)]
    return [(max(0, int(r[0])), min(T, int(r[1]))) for r in arr if min(T, int(r[1])) > max(0, int(r[0]))]


def _frax_parts():
    """frax subclasses (built on first use so that importing this module does not import JAX)."""
    global _FRAX
    if "_FRAX" in globals():
        return _FRAX
    import elastiqp
    import jax
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FloorConstraint, FrameTask, JointLimits, JointTask
    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.solver import SolverInfo, SolverState
    from frax.ik.tasks import Task
    from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians
    from frax.utils.transform_utils import transform_points

    from extreme_motion_retargeting.tasks.locomotion.constraints import (
        LinkPairSelfCollision,
        LinkPointFloorConstraint,
        NoSlipTask,
        PointFloorConstraint,
    )
    from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

    @jax.tree_util.register_static
    class WeightedFrameTask(FrameTask):
        """frax's :class:`FrameTask` with a per-step weight factor per tracked frame (``ref[w_key]``, [n])."""

        def __init__(self, *args: Any, w_key: str = "frame_w", **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.w_key = w_key
            self.rows_per_frame = self.num_rows // len(self.joints)

        def linearize(self, q, ref):
            J, v, w = super().linearize(q, ref)
            return J, v, w * jnp.repeat(ref[self.w_key], self.rows_per_frame)

    @jax.tree_util.register_static
    class ReducedDiffIKSolver(DiffIKSolver):
        """frax's :class:`DiffIKSolver` evaluated directly on ``active`` velocity columns with a single
        FK, single active-column Jacobian and shared collision-sphere positions per step."""

        def __init__(self, robot: Any, tasks: Any, constraints: Any, active: Any, *,
                     ruiz: bool = True, **kwargs: Any) -> None:
            super().__init__(robot, tasks, constraints, **kwargs)
            self.ruiz = bool(ruiz)
            self.active = np.asarray(active, dtype=np.int64)
            nv = self.robot.nv
            self._reg_act = np.broadcast_to(np.asarray(self.regularization, dtype=np.float64), (nv,))[self.active].copy()
            self._damp_act = np.broadcast_to(np.asarray(self.damping, dtype=np.float64), (nv,))[self.active].copy()
            self._frame_nz = {
                id(t): np.flatnonzero(np.asarray(t.weight, dtype=np.float64) > 0)
                for t in self.tasks if isinstance(t, FrameTask)
            }
            self._joint_meta = {}
            for t in self.tasks:
                if isinstance(t, JointTask):
                    in_act = np.isin(t.idxs, self.active)
                    pos_act = np.searchsorted(self.active, t.idxs[in_act])
                    self._joint_meta[id(t)] = (in_act, pos_act)
            self._jl_G = {
                id(c): np.asarray(c.G, dtype=np.float64)[c.keep][:, self.active].copy()
                for c in self.inequalities if type(c).__name__ == "ActiveJointLimits"
            }

        def init(self, q0):
            n = len(self.active)
            return SolverState(q=jnp.asarray(q0, dtype=jnp.float64),
                               qp_warm_start=(jnp.zeros(n), jnp.zeros(self.n_eq), jnp.zeros(self.n_ineq)))

        def _qp_reduced(self, q, ref):
            robot = self.robot
            idx = jnp.asarray(self.active)
            n_act = len(self.active)
            tfs = robot.joint_to_world_transforms(q)
            pos_act = tfs[idx, :3, 3]
            axes_act = jnp.einsum("aij,aj->ai", tfs[idx, :3, :3], jnp.asarray(robot.joint_axes)[idx])
            rel_j = tfs[:, None, :3, 3] - pos_act[None, :, :]
            lever_j = jnp.cross(axes_act[None, :, :], rel_j)
            vm_j = jnp.asarray(robot.velocity_mask)[:, idx]
            rm_j = jnp.asarray(robot.revolute_mask)[idx]
            jv = vm_j[:, None, :] * jnp.where(rm_j[None, :, None], lever_j, axes_act[None, :, :]).transpose(0, 2, 1)
            jw = vm_j[:, None, :] * jnp.where(rm_j[None, :, None], axes_act[None, :, :], 0.0).transpose(0, 2, 1)

            wjs, wvs = [], []
            p_diag = jnp.zeros(n_act, dtype=q.dtype)
            c_diag = jnp.zeros(n_act, dtype=q.dtype)
            j_err = jnp.zeros((), dtype=q.dtype)

            for task in self.tasks:
                if isinstance(task, JointTask):
                    e = q[task.q_idxs] - ref[task.ref_key]
                    wv = task.weight * (-task.gain * e)
                    j_err = j_err + jnp.sum(wv * wv)
                    in_act, pos_act = self._joint_meta[id(task)]
                    if len(pos_act):
                        w_sub = jnp.asarray(task.weight[in_act], dtype=q.dtype)
                        wv_sub = wv[in_act]
                        p_diag = p_diag.at[pos_act].add(w_sub * w_sub)
                        c_diag = c_diag.at[pos_act].add(-w_sub * wv_sub)
                elif isinstance(task, FrameTask):
                    tf_t, jv_t, jw_t = tfs[task.joints], jv[task.joints], jw[task.joints]
                    if task.offsets is not None:
                        tf_t, jv_t, jw_t = offset_transforms_and_jacobians(tf_t, jv_t, jw_t, task.offsets)
                    J, v, w = task._pose_rows(tf_t, jnp.concatenate([jv_t, jw_t], axis=1), ref)
                    if isinstance(task, WeightedFrameTask):
                        w = w * jnp.repeat(ref[task.w_key], task.rows_per_frame)
                    nz = self._frame_nz[id(task)]
                    J, v, w = J[nz], v[nz], w[nz]
                    wjs.append(w[:, None] * J)
                    wvs.append(w * v)
                elif isinstance(task, NoSlipTask):
                    tf_ns = tfs[task.joint_idx]
                    r = jnp.einsum("kab,kb->ka", tf_ns[:, :3, :3], task.points)
                    z = tf_ns[:, 2, 3] + r[:, 2]
                    contact = ref["contact"] if "contact" in ref else jnp.zeros(task.num_feet, dtype=z.dtype)
                    jac = point_jacobians(jv[task.joint_idx], jw[task.joint_idx], r)
                    p = task.bearing_shares(z)
                    jc = jax.ops.segment_sum(p[:, None, None] * jac[:, :2], jnp.asarray(task.foot), num_segments=task.num_feet)
                    rows = [jc.reshape(2 * task.num_feet, n_act)]
                    vdes = [jnp.zeros(2 * task.num_feet, dtype=z.dtype)]
                    wts = [jnp.repeat(task.weight * jnp.sqrt(jnp.clip(contact, 0.0, None)), 2)]
                    if task.plant_weight > 0:
                        rows.append(jac[:, 2])
                        vdes.append(-task.plant_gain * (z - task.plant_margin))
                        wts.append(task.point_weights(z, contact, task.plant_weight, task.plant_sigma))
                    J, v, w = jnp.concatenate(rows), jnp.concatenate(vdes), jnp.concatenate(wts)
                    wjs.append(w[:, None] * J)
                    wvs.append(w * v)
                elif isinstance(task, PadPointTask):
                    f = ref["pad_frame"]
                    T_p = tfs[f]
                    r = jnp.einsum("kab,kb->ka", T_p[:, :3, :3], ref["pad_local"])
                    J = point_jacobians(jv[f], jw[f], r).reshape(task.num_rows, n_act)
                    e = T_p[:, :3, 3] + r - ref["pad_target"]
                    v = (-task.gain * e).reshape(-1)
                    w = task.weight * jnp.repeat(ref["pad_w"], 3)
                    wjs.append(w[:, None] * J)
                    wvs.append(w * v)
                else:
                    J, v, w = task.linearize(q, ref)
                    wjs.append(w[:, None] * J[:, idx])
                    wvs.append(w * v)

            if wjs:
                WJ = jnp.concatenate(wjs)
                w_v_des = jnp.concatenate(wvs)
                task_error = j_err + jnp.sum(w_v_des * w_v_des)
                P = WJ.T @ WJ + jnp.diag(jnp.asarray(self._reg_act) + jnp.asarray(self._damp_act) * task_error + p_diag)
                c = -w_v_des @ WJ + c_diag
            else:
                task_error = j_err
                P = jnp.diag(jnp.asarray(self._reg_act) + jnp.asarray(self._damp_act) * task_error + p_diag)
                c = c_diag

            padded = None
            pos_sph = None

            def ensure_spheres():
                nonlocal padded, pos_sph
                if padded is None:
                    padded = jax.vmap(transform_points)(tfs, robot.padded_collision_positions)
                    pos_sph = padded.reshape(-1, 3)[robot.collision_slice_indices]
                return padded, pos_sph

            Gs, hs = [jnp.zeros((0, n_act), dtype=q.dtype)], [jnp.zeros(0, dtype=q.dtype)]
            for con in self.inequalities:
                if id(con) in self._jl_G:
                    _, h_full = JointLimits.rows(con, q, ref)
                    Gs.append(jnp.asarray(self._jl_G[id(con)], dtype=q.dtype))
                    hs.append(h_full[con.keep])
                elif isinstance(con, LowestFloorSpheres):
                    tf_s = tfs[con._sph_frame]
                    h_all = (
                        jnp.einsum("kb,kb->k", tf_s[:, 2, :3], jnp.asarray(con._sph_local))
                        + tf_s[:, 2, 3]
                        - jnp.asarray(con._sph_off)
                    )
                    keep = con._keep(h_all)
                    f_keep = jnp.asarray(con._sph_frame)[keep]
                    l_keep = jnp.asarray(con._sph_local)[keep]
                    r_keep = jnp.einsum("kab,kb->ka", tfs[f_keep, :3, :3], l_keep)
                    jac_z = jv[f_keep, 2] + jw[f_keep, 0] * r_keep[:, 1:2] - jw[f_keep, 1] * r_keep[:, 0:1]
                    Gs.append(-jac_z)
                    hs.append(con.gain * h_all[keep])
                elif isinstance(con, ReducedFootFloorConstraint):
                    G_c, h_c = con.rows_from_tfs(tfs, jv, jw)
                    Gs.append(G_c)
                    hs.append(h_c)
                elif isinstance(con, LinkPointFloorConstraint):
                    z, sel = con.lowest(tfs)
                    h_c = jnp.take_along_axis(z, sel, axis=1).reshape(-1) - con.margin
                    rows_joint = np.repeat(con.joint_idx, con.rows_per_link)
                    p_loc = jnp.take_along_axis(jnp.asarray(con.points), sel[..., None], axis=1).reshape(-1, 3)
                    r = jnp.einsum("kab,kb->ka", tfs[rows_joint, :3, :3], p_loc)
                    jac = point_jacobians(jv[rows_joint], jw[rows_joint], r)
                    Gs.append(-jac[:, 2])
                    hs.append(con.gain * h_c)
                elif isinstance(con, PointFloorConstraint):
                    z, r = con.heights(tfs)
                    h_c = z - con.margin
                    keep = slice(None) if con.max_rows is None else jax.lax.top_k(-h_c, con.max_rows)[1]
                    jac = point_jacobians(jv[con.joint_idx][keep], jw[con.joint_idx][keep], r[keep])
                    Gs.append(-jac[:, 2])
                    hs.append(con.gain * h_c[keep])
                elif isinstance(con, SlottedLinkPairSelfCollision):
                    if "_sc_cached" in ref:
                        ids_sc, valid = ref["_sc_cached"]
                    else:
                        tb = ref["sc"]
                        h_min, ids_sc = con._closest_compact(tfs, tb)
                        valid = tb["valid"]
                        if con.max_rows is not None:
                            top = jax.lax.top_k(-h_min, con.max_rows)[1]
                            ids_sc, valid = ids_sc[top], valid[top]
                        ref["_sc_selected"] = (ids_sc, valid)
                    G_sc, h_sc = direct_sc_rows(con, robot, tfs, jv, jw, ids_sc, valid)
                    Gs.append(G_sc)
                    hs.append(h_sc)
                elif isinstance(con, HandPartsBarrier):
                    _, ps = ensure_spheres()
                    planes = ref["obj_planes"]
                    sd, pi, hi = con.clearance(ps[con.spheres], planes)
                    h_b = sd - jnp.asarray(con.radii) + con.allow
                    keep = jax.lax.top_k(-h_b, con.num_rows)[1]
                    normal = planes[pi[keep], hi[keep], :3]
                    J_b = sphere_jacobians(robot, tfs, jv, jw, jnp.asarray(con.spheres)[keep])
                    G_b = -jnp.einsum("ki,kij->kj", normal, J_b)
                    if con.columns is not None:
                        col_mask = jnp.asarray(np.isin(self.active, con.columns), dtype=G_b.dtype)
                        G_b = G_b * col_mask[None, :]
                    Gs.append(G_b)
                    hs.append(con.gain * h_b[keep])
                else:
                    G_c, h_c = con.rows(q, ref)
                    Gs.append(G_c[:, idx])
                    hs.append(h_c)

            G = jnp.concatenate(Gs)
            h = jnp.concatenate(hs)
            cost = task_error + jnp.maximum(-h, 0.0) @ self.penalty
            A = b = None
            if self.equalities:
                As, bs = zip(*(con.rows(q, ref) for con in self.equalities), strict=True)
                A = jnp.concatenate(As)[:, idx]
                b = jnp.concatenate(bs)
                cost = cost + DEFAULT_PENALTY * jnp.sum(jnp.abs(b))
            return P, c, G, h, A, b, cost

        def solve(self, q, ref, qp_warm_start):
            P, c, G, h, A, b, cost = self._qp_reduced(q, ref)
            result = elastiqp.jax.solve(P, c, G, h, penalty=self.penalty, A=A, b=b, eps_abs=self.solver_tol,
                                        ruiz=self.ruiz, warm_start=qp_warm_start if self.warm_start else None)
            v = jnp.zeros(self.robot.nv, dtype=q.dtype).at[self.active].set(result.x)
            return v, (result.x, result.y, result.z), SolverInfo(result.iters, result.converged, cost)

    def direct_sc_rows(con, robot, tfs, jv, jw, ids_sc, valid):
        k = robot.padded_collision_positions.shape[1]
        pairs = jnp.asarray(robot.sc_pairs)[ids_sc]
        s0, s1 = pairs[:, 0], pairs[:, 1]
        flat0 = jnp.asarray(robot.collision_slice_indices)[s0]
        flat1 = jnp.asarray(robot.collision_slice_indices)[s1]
        f0, sl0 = flat0 // k, flat0 % k
        f1, sl1 = flat1 // k, flat1 % k
        P_pad = jnp.asarray(robot.padded_collision_positions)
        r0 = jnp.einsum("nab,nb->na", tfs[f0, :3, :3], P_pad[f0, sl0])
        r1 = jnp.einsum("nab,nb->na", tfs[f1, :3, :3], P_pad[f1, sl1])
        p0 = tfs[f0, :3, 3] + r0
        p1 = tfs[f1, :3, 3] + r1
        margin = con.margin if np.ndim(con.margin) == 0 else jnp.asarray(con.margin)[ids_sc]
        delta = p1 - p0
        dist = jnp.linalg.norm(delta, axis=-1)
        h_keep = (dist - jnp.asarray(con.radii)[s0] - jnp.asarray(con.radii)[s1]
                  - jnp.asarray(robot.sc_tols)[ids_sc] - margin)
        rel = point_jacobians(jv[f1], jw[f1], r1) - point_jacobians(jv[f0], jw[f0], r0)
        jac = jnp.einsum("pi,pij->pj", delta / dist[:, None], rel)
        return -jnp.where(valid[:, None], jac, 0.0), con.gain * jnp.where(valid, h_keep, SC_FAR)

    def sphere_jacobians(robot, joint_tfs, jv, jw, spheres):
        """Linear Jacobians ``[n, 3, nv]`` of the collision spheres ``spheres [n]`` (flat sphere indices,
        possibly chosen per step). frax's ``_link_collision_jacobians`` builds the Jacobian of every
        padded sphere slot (``[nv, K, 3, nv]``) and gathers the rows; with rows chosen per step that
        whole table would be computed every step. Same formula, on the chosen spheres only."""
        k = robot.padded_collision_positions.shape[1]
        flat = jnp.asarray(robot.collision_slice_indices)[spheres]
        frame, slot = flat // k, flat % k
        r = jnp.einsum("nab,nb->na", joint_tfs[frame, :3, :3], jnp.asarray(robot.padded_collision_positions)[frame, slot])
        return point_jacobians(jv[frame], jw[frame], r)

    @jax.tree_util.register_static
    class ActiveJointLimits(JointLimits):
        """The rows of a :class:`JointLimits` ``base`` that act on the velocity columns ``active``: a
        row of a frozen joint (the fingers) is all zero in the reduced QP and only takes solver time."""

        def __init__(self, base: Any, active: Any) -> None:
            self.__dict__.update(base.__dict__)
            self.keep = np.flatnonzero(np.abs(np.asarray(base.G)[:, np.asarray(active)]).sum(axis=1) > 0)
            self.num_rows = len(self.keep)

        def rows(self, q, ref):
            G, h = super().rows(q, ref)
            return jnp.asarray(G)[self.keep], h[self.keep]

        def scaled(self, factor: float) -> Any:
            """A copy whose velocity limits are ``factor`` times these (the same rows)."""
            out = object.__new__(type(self))
            out.__dict__.update(self.__dict__)
            out.v_max = np.asarray(self.v_max, dtype=np.float64) * float(factor)
            out.v_min = np.asarray(self.v_min, dtype=np.float64) * float(factor)
            return out

    @jax.tree_util.register_static
    class LowestFloorSpheres(FloorConstraint):
        """frax's :class:`FloorConstraint` on the ``max_rows`` lowest spheres of ``base`` (None: all),
        with the Jacobians of the kept spheres only (:func:`sphere_jacobians`)."""

        def __init__(self, base: Any, max_rows: int | None) -> None:
            self.__dict__.update(base.__dict__)
            self._set_num_rows(len(self.sphere_idxs), max_rows)
            k = int(np.asarray(self.robot.padded_collision_positions).shape[1])
            flat = np.asarray(self.robot.collision_slice_indices)[np.asarray(self.sphere_idxs)]
            self._sph_frame = flat // k
            self._sph_local = np.asarray(self.robot.padded_collision_positions, dtype=np.float64)[flat // k, flat % k]
            self._sph_off = np.asarray(self.radii, dtype=np.float64)[np.asarray(self.sphere_idxs)] + float(self.margin)

        def rows(self, q, ref):
            joint_tfs = self.robot.joint_to_world_transforms(q)
            pos = self.robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
            h = pos[:, 2] - self.radii[self.sphere_idxs] - self.margin
            keep = self._keep(h)
            jv, jw = self.robot._joint_jacobians(joint_tfs)
            jac = sphere_jacobians(self.robot, joint_tfs, jv, jw, jnp.asarray(self.sphere_idxs)[keep])
            return -jac[:, 2], self.gain * h[keep]

    @jax.tree_util.register_static
    class ReducedFootFloorConstraint(InequalityConstraint):
        def __init__(self, base: Any, max_rows: int) -> None:
            self.robot = base.robot
            self.gain = base.gain
            self.penalty = base.penalty
            self.margin = float(base.margin)
            jidx = np.asarray(base.joint_idx, dtype=np.int64)
            pts = np.asarray(base.points, dtype=np.float64)
            feet = np.unique(jidx)
            k_per = max(1, int(max_rows) // max(len(feet), 1))
            n_dyn = min(2, k_per // 3)
            n_fix = max(1, k_per - n_dyn)
            fixed_idx = []
            rem_groups = []
            for f in feet:
                f_all = np.flatnonzero(jidx == f)
                pf = pts[f_all]
                sole = f_all[pf[:, 2] <= pf[:, 2].min() + 3e-3]
                if len(sole) < n_fix:
                    sole = f_all[np.argsort(pf[:, 2])[:max(n_fix, len(sole))]]
                chosen = sole[farthest_points(pts[sole], min(n_fix, len(sole)))]
                fixed_idx.append(chosen)
                rem = np.setdiff1d(f_all, chosen)
                if len(rem) > 0 and n_dyn > 0:
                    rem_groups.append((int(f), pts[rem], min(n_dyn, len(rem))))
            fixed_all = np.concatenate(fixed_idx)
            self.fix_j = jidx[fixed_all]
            self.fix_p = pts[fixed_all]
            self.rem_groups = tuple(rem_groups)
            self.num_rows = len(self.fix_p) + sum(kd for _, _, kd in self.rem_groups)

        def rows_from_tfs(self, tfs, jv, jw):
            t_fix = tfs[self.fix_j]
            r_fix = jnp.einsum("kab,kb->ka", t_fix[:, :3, :3], self.fix_p)
            h_fix = t_fix[:, 2, 3] + r_fix[:, 2] - self.margin
            jac_fix = point_jacobians(jv[self.fix_j], jw[self.fix_j], r_fix)[:, 2]
            gs = [-jac_fix]
            hs = [self.gain * h_fix]
            for f, pts_r, k_d in self.rem_groups:
                tf_f = tfs[f]
                r_all = jnp.einsum("ab,kb->ka", tf_f[:3, :3], jnp.asarray(pts_r))
                h_all = tf_f[2, 3] + r_all[:, 2] - self.margin
                top = jax.lax.top_k(-h_all, k_d)[1]
                r_top = r_all[top]
                f_arr = jnp.full((k_d,), f, dtype=jnp.int32)
                jac_d = point_jacobians(jv[f_arr], jw[f_arr], r_top)[:, 2]
                gs.append(-jac_d)
                hs.append(self.gain * h_all[top])
            return jnp.concatenate(gs), jnp.concatenate(hs)

        def rows(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            jv, jw = self.robot._joint_jacobians(tfs)
            return self.rows_from_tfs(tfs, jv, jw)

    @jax.tree_util.register_static
    class SlottedLinkPairSelfCollision(LinkPairSelfCollision):
        """:class:`LinkPairSelfCollision` with its dense blocks in groups of one block size each and the
        link pairs given at run time: ``slot_groups`` (name, block size, slots) fixes how many pairs of
        each block size fit (pairs whose two frames have few spheres, the fingers, use small blocks), and
        the pairs' tables come with the reference, ``ref["sc"]`` (``BodyStage._sc_slots``): per group a, b [slots],
        offsets / index [slots, k*k]; ``inverse`` (the slots in link-pair order, unused ones last) and
        ``valid``. An unused slot has offsets of -inf (h = +inf, never among the closest) and gives the
        row ``0 v <= gain * SC_FAR``. One compiled program serves every selection with these slot counts.
        The rows' Jacobians are those of the kept sphere pairs only (:func:`sphere_jacobians`)."""

        def rows(self, q, ref):
            robot, tb = self.robot, ref["sc"]
            joint_tfs = robot.joint_to_world_transforms(q)
            h_min, idx, pos = self.closest_per_link_pair(joint_tfs, tb)
            valid = tb["valid"]
            if self.max_rows is not None:
                top = jax.lax.top_k(-h_min, self.max_rows)[1]
                idx, valid = idx[top], valid[top]
            keep = idx
            pairs = jnp.asarray(robot.sc_pairs)[keep]
            margin = self.margin if np.ndim(self.margin) == 0 else jnp.asarray(self.margin)[keep]
            delta = pos[pairs[:, 1]] - pos[pairs[:, 0]]
            dist = jnp.linalg.norm(delta, axis=-1)
            h_keep = (dist - jnp.asarray(self.radii)[pairs[:, 0]] - jnp.asarray(self.radii)[pairs[:, 1]]
                      - jnp.asarray(robot.sc_tols)[keep] - margin)
            jv, jw = robot._joint_jacobians(joint_tfs)
            rel = (sphere_jacobians(robot, joint_tfs, jv, jw, pairs[:, 1])
                   - sphere_jacobians(robot, joint_tfs, jv, jw, pairs[:, 0]))
            jac = jnp.einsum("pi,pij->pj", delta / dist[:, None], rel)
            return -jnp.where(valid[:, None], jac, 0.0), self.gain * jnp.where(valid, h_keep, SC_FAR)

        def _closest_compact(self, joint_tfs, tb):
            root = joint_tfs[0, :3, 3]
            P_pad = jnp.asarray(self.robot.padded_collision_positions)
            hs, ids = [], []
            p_cache = {}
            for name, k, slots in self.slot_groups:
                g = tb[name]
                if k <= 16:
                    if k not in p_cache:
                        p_cache[k] = (
                            jnp.einsum("nij,nkj->nki", joint_tfs[:, :3, :3], P_pad[:, :k])
                            + (joint_tfs[:, :3, 3] - root)[:, None]
                        )
                    pk = p_cache[k]
                    pa, pb = pk[g["a"]], pk[g["b"]]
                else:
                    Ta, Tb = joint_tfs[g["a"]], joint_tfs[g["b"]]
                    pa = jnp.einsum("lij,lkj->lki", Ta[:, :3, :3], P_pad[g["a"], :k]) + (Ta[:, :3, 3] - root)[:, None]
                    pb = jnp.einsum("lij,lkj->lki", Tb[:, :3, :3], P_pad[g["b"], :k]) + (Tb[:, :3, 3] - root)[:, None]
                d2 = (jnp.sum(pa * pa, -1)[:, :, None] + jnp.sum(pb * pb, -1)[:, None, :]
                      - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb))
                h = jnp.sqrt(jnp.maximum(d2, 0.0)).reshape(slots, -1) - g["offsets"]
                arg = jnp.argmin(h, axis=1)
                ids.append(jnp.take_along_axis(g["index"], arg[:, None], axis=1)[:, 0])
                hs.append(jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0])
            back = tb["inverse"]
            return jnp.concatenate(hs)[back], jnp.concatenate(ids)[back]

        def _closest_from_padded(self, joint_tfs, padded, tb):
            p = padded - joint_tfs[0, :3, 3]
            hs, ids = [], []
            for name, k, slots in self.slot_groups:
                g = tb[name]
                pa, pb = p[g["a"], :k], p[g["b"], :k]
                d2 = (jnp.sum(pa * pa, -1)[:, :, None] + jnp.sum(pb * pb, -1)[:, None, :]
                      - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb))
                h = jnp.sqrt(jnp.maximum(d2, 0.0)).reshape(slots, -1) - g["offsets"]
                arg = jnp.argmin(h, axis=1)
                ids.append(jnp.take_along_axis(g["index"], arg[:, None], axis=1)[:, 0])
                hs.append(jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0])
            back = tb["inverse"]
            return jnp.concatenate(hs)[back], jnp.concatenate(ids)[back]

        def closest_per_link_pair(self, joint_tfs, tb):
            padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)
            pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
            h_min, idx = self._closest_from_padded(joint_tfs, padded, tb)
            return h_min, idx, pos

    @jax.tree_util.register_static
    class PadPointTask(Task):
        """Collision-sphere centres of the hands (``finger_mode`` "joint" / "track") toward world targets:
        ``ref["pad_frame"] [n]`` (joint index of each point's frame), ``ref["pad_local"] [n, 3]`` (the point
        in that frame), ``ref["pad_target"] [n, 3]`` and per-point weight factors ``ref["pad_w"] [n]``."""

        def __init__(self, robot: Any, n: int, gain: float, weight: float) -> None:
            self.robot, self.n = robot, int(n)
            self.num_rows = 3 * self.n
            self.gain, self.weight = float(gain), float(weight)

        def linearize(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            f = ref["pad_frame"]
            T = tfs[f]
            r = jnp.einsum("kab,kb->ka", T[:, :3, :3], ref["pad_local"])
            jv, jw = self.robot._joint_jacobians(tfs)
            J = point_jacobians(jv[f], jw[f], r)  # [n, 3, nv]
            e = T[:, :3, 3] + r - ref["pad_target"]
            return J.reshape(self.num_rows, -1), (-self.gain * e).reshape(-1), self.weight * jnp.repeat(ref["pad_w"], 3)

    @jax.tree_util.register_static
    class HandPartsBarrier(InequalityConstraint):
        """Hand collision spheres outside the object's convex parts (``finger_mode`` "joint" / "track"):
        ``h = min_parts max_planes (n . x + b) - r + allow >= 0`` (the plane-reduced parts of the floating
        hands, world planes per frame ``ref["obj_planes"] [P, H, 4]``; padding parts are planes that put
        every point outside), a CBF row on the ``max_rows`` closest spheres of ``spheres`` (flat sphere
        indices), along the binding plane's normal."""

        def __init__(self, robot: Any, spheres: Any, allow: float, max_rows: int, gain: float,
                     penalty: float = DEFAULT_PENALTY, columns: Any = None) -> None:
            self.robot = robot
            self.columns = None if columns is None else np.asarray(columns, dtype=np.int64)  # rows on these only
            self.spheres = np.asarray(spheres, dtype=np.int64)
            self.radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)[self.spheres]
            self.allow = float(allow)
            self.num_rows = int(min(max_rows, len(self.spheres)))
            self.gain, self.penalty = float(gain), float(penalty)

        def clearance(self, pos, planes):
            """``h [n]`` of sphere centres ``pos [n, 3]`` and the binding (part, plane) of each."""
            val = jnp.einsum("nk,phk->nph", pos, planes[..., :3]) + planes[..., 3]
            hi = jnp.argmax(val, axis=-1)  # [n, P]
            m = jnp.take_along_axis(val, hi[..., None], axis=-1)[..., 0]
            pi = jnp.argmin(m, axis=-1)  # [n]
            sd = jnp.take_along_axis(m, pi[:, None], axis=-1)[:, 0]
            return sd, pi, jnp.take_along_axis(hi, pi[:, None], axis=-1)[:, 0]

        def rows(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            pos = self.robot._link_collision_positions(tfs)[self.spheres]
            planes = ref["obj_planes"]
            sd, pi, hi = self.clearance(pos, planes)
            h = sd - jnp.asarray(self.radii) + self.allow
            keep = jax.lax.top_k(-h, self.num_rows)[1]
            normal = planes[pi[keep], hi[keep], :3]
            jv, jw = self.robot._joint_jacobians(tfs)
            J = sphere_jacobians(self.robot, tfs, jv, jw, jnp.asarray(self.spheres)[keep])
            G = -jnp.einsum("ki,kij->kj", normal, J)
            if self.columns is not None:
                G = jnp.zeros_like(G).at[:, self.columns].set(G[:, self.columns])
            return G, self.gain * h[keep]

    _FRAX = {"WeightedFrameTask": WeightedFrameTask, "ReducedDiffIKSolver": ReducedDiffIKSolver,
             "PadPointTask": PadPointTask, "HandPartsBarrier": HandPartsBarrier,
             "SlottedLinkPairSelfCollision": SlottedLinkPairSelfCollision, "ActiveJointLimits": ActiveJointLimits,
             "LowestFloorSpheres": LowestFloorSpheres, "ReducedFootFloorConstraint": ReducedFootFloorConstraint,
             "FloorConstraint": FloorConstraint, "JointLimits": JointLimits,
             "PointFloorConstraint": PointFloorConstraint, "LinkPointFloorConstraint": LinkPointFloorConstraint,
             "sphere_jacobians": sphere_jacobians}
    return _FRAX


class _Band:
    """Lower band storage ``ab [u + 1, T n]`` (``ab[i - j, j] = H[i, j]``) of the smoothing's normal
    equations: ``T`` frames of ``n`` unknowns, frames t and t +- 2 coupled. The matrix is assembled
    here directly from its dense per-frame blocks (cheaper than sparse-matrix sums and conversions).
    Bandwidth ``u = 2 n``: blocks (t, t) and (t, t + 1) are dense (offsets up to ``2 n - 1``), the
    acceleration rows couple t and t + 2 on the diagonal only (offset ``2 n``)."""

    def __init__(self, T: int, n: int) -> None:
        self.T, self.n, self.u = T, n, 2 * n
        i, j = np.tril_indices(n)
        self._diag = (i - j, j, i)
        i2, j2 = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        self._next = (n + j2 - i2, i2, j2)
        self._cols = n * np.arange(T)
        idx = np.arange(n)
        self._mask_d = (idx[:, None, None] + idx[None, None, :]) < n
        offs = np.arange(1 - n, n)
        c_off = offs[:, None, None] + idx[None, None, :]
        self._mask_n = (c_off >= 0) & (c_off < n)
        self._buf = np.zeros((max(T, 1) + 1, n, n), dtype=np.float64)

    def blocks(self, Hb: np.ndarray) -> np.ndarray:
        """Band array of the symmetric diagonal blocks ``Hb [T, n, n]``."""
        ab = np.zeros((self.u + 1, self.T * self.n))
        d, j, i = self._diag
        ab[d[None], self._cols[:, None] + j[None]] = Hb[:, i, j]
        return ab

    def next_blocks(self, Hab: np.ndarray) -> np.ndarray:
        """Band array of the blocks ``Hab [T - 1, n, n]`` at (t, t + 1) and their transposes at (t + 1, t)."""
        ab = np.zeros((self.u + 1, self.T * self.n))
        d, i, j = self._next
        ab[d[None], self._cols[:-1, None] + i[None]] = Hab[:, i, j]
        return ab

    def assemble(self, static: np.ndarray, Hd: np.ndarray, Hn: np.ndarray | None = None) -> np.ndarray:
        """A new band array: ``static`` plus diagonal blocks ``Hd [T, n, n]`` and ``Hn [T - 1, n, n]``."""
        T, n = self.T, self.n
        ab = static.copy()
        if T == 0 or n == 0:
            return ab
        A = ab.reshape(self.u + 1, T, n)
        buf = self._buf
        buf[:T] = Hd
        s_t, s_i, s_j = buf.strides
        vd = np.lib.stride_tricks.as_strided(buf, shape=(n, T, n), strides=(s_i, s_t, s_i + s_j))
        np.add(A[:n], vd, out=A[:n], where=self._mask_d)
        if Hn is not None and T > 1:
            buf[1:T] = Hn
            base = buf.ravel()[n * n + 1 - n:]
            vn = np.lib.stride_tricks.as_strided(base, shape=(2 * n - 1, T - 1, n), strides=(s_j, s_t, s_i + s_j))
            np.add(A[1:2 * n, :T - 1], vn, out=A[1:2 * n, :T - 1], where=self._mask_n)
        return ab

    def sparse(self, H: Any) -> np.ndarray:
        """Band array of a sparse symmetric matrix (its lower entries within the band)."""
        L = H.tocoo()
        keep = (L.row >= L.col) & (L.row - L.col <= self.u)
        ab = np.zeros((self.u + 1, H.shape[0]))
        np.add.at(ab, (L.row[keep] - L.col[keep], L.col[keep]), L.data[keep])
        return ab


def _normal(J: np.ndarray, w2: Any, r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-frame normal-equation blocks of weighted rows: ``J^T W J [T, n, n]`` and ``J^T W r [T, n]`` for
    rows ``J [T, ..., n]``, squared weights ``w2`` (broadcast to ``[T, ...]``) and residuals ``r [T, ...]``
    (matrix products: BLAS, where a three-operand einsum loops)."""
    T, n = J.shape[0], J.shape[-1]
    A = J.reshape(T, -1, n)
    WA = (A * np.broadcast_to(w2, J.shape[:-1]).reshape(T, -1, 1)).transpose(0, 2, 1)
    return np.matmul(WA, A), None if r is None else np.matmul(WA, r.reshape(T, -1, 1))[:, :, 0]


def _active_rows(J: np.ndarray, on: np.ndarray, w2: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal-equation blocks of the one-sided rows that are on via per-active-frame BLAS matmuls."""
    T, _, n = J.shape
    H, g = np.zeros((T, n, n)), np.zeros((T, n))
    on_b = np.asarray(on, dtype=bool)
    for tf in np.flatnonzero(on_b.any(axis=1)):
        m = on_b[tf]
        Jm = J[tf, m]
        wJmT = (w2 * Jm).T
        H[tf] = wJmT @ Jm
        g[tf] = wJmT @ r[tf, m]
    return H, g


def _is_leg_joint(name: str) -> bool:
    return name.endswith((
        "_hip_pitch_joint", "_hip_roll_joint", "_hip_yaw_joint",
        "_knee_joint", "_ankle_pitch_joint", "_ankle_roll_joint",
    )) or "_leg_" in name


class BodyStage:
    """Stage 3: the whole robot follows the palm targets, the fingers frozen or free (``finger_mode``).
    Built once per process; its compiled programs work on blocks of frames
    (:mod:`extreme_motion_retargeting.solvers.block_programs`), so they serve every clip length."""

    def __init__(self, robot: str, cfg: dict[str, Any], head_centre: Any = None, fixed_joints: Any = ()) -> None:
        """``head_centre``: the robot head point in the torso frame (the head-phase pin holds it).
        ``fixed_joints``: body joints left out of the solve (held at the default configuration, 0;
        H2: its two head joints, so the head stays rigid on the torso as the G1 head)."""
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_joints
        from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

        if cfg.get("body_config") is None:  # the robot's (HOIPipeline resolves it; DEFAULTS as given)
            cfg = {**cfg, "body_config": robot_settings(robot)["body_config"]}
        self.cfg = cfg
        lcfg = load_body_config(cfg["body_config"])
        self.torso_link = torso_link(lcfg)

        if float(cfg["elbow_pos_weight"]) > 0:  # elbow position (scaled human elbow): the swivel the palms leave free
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                dataclasses.replace(f, pos_weight=float(cfg["elbow_pos_weight"])) if f.robot.endswith("_elbow_link") else f
                for f in lcfg.frames))
        if cfg.get("pelvis_pos_weight") is not None:
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                # the frame of the human pelvis (G1 / H2: the robot link pelvis; RP1: base_link)
                dataclasses.replace(f, pos_weight=float(cfg["pelvis_pos_weight"])) if f.human == "pelvis" else f
                for f in lcfg.frames))
        if cfg.get("torso_rot_weight") is not None:
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                dataclasses.replace(f, rot_weight=float(cfg["torso_rot_weight"])) if f.robot == self.torso_link else f
                for f in lcfg.frames))
        cl_over = {k: float(cfg[k]) for k in ("plant_weight", "no_slip_weight") if cfg.get(k) is not None}
        if int(cfg.get("stance_lock_frames") or 0) > 0:
            # the locomotion stance target lock (LocomotionRetargeter.lock_stance_targets): in each human foot contact
            # the ankle target holds the contact's mean position, faded in / out over stance_lock_frames around it and
            # following the ankle over its first / last stance_lock_settle frames, and the contact rows ramp in / out
            # over stance_ramp_frames: the stance foot comes to rest and leaves with continuous velocity instead of
            # being held by the no-slip rows where the human ankle still moves and snapping after lift-off
            ramp = int(cfg.get("stance_ramp_frames", 4))
            cl_over.update(target_lock_frames=int(cfg["stance_lock_frames"]),
                           target_lock_settle=int(cfg.get("stance_lock_settle", 5)), ramp_in_frames=ramp, blend_frames=ramp)
        if cl_over:  # stance feet drawn to the floor and held (the palms pull the body)
            lcfg = dataclasses.replace(lcfg, contact_lock=dataclasses.replace(lcfg.contact_lock, **cl_over))
        over = {k: float(cfg[k]) for k in ("sigma_rot", "sigma_pos") if cfg.get(k) is not None}
        if over:
            lcfg = dataclasses.replace(lcfg, **over)
        self.hoi_cfg = HOIRobotConfig.load(robot)
        # the robot by name: the retargeter loads it once, with the config's extra self-collision pairs
        # (a model loaded here first is loaded a second time when those pairs are missing from it)
        self.loco = LocomotionRetargeter(robot, config=lcfg, self_collision=True)
        self.model = self.loco.model
        self.robot = self.model.robot
        names = list(self.model.joint_names)
        self.joint_names = names
        self.finger_joints = {s: [names.index(j) for j in hand_joints(robot, s)] for s in SIDES}
        fingers = sorted(self.finger_joints["right"] + self.finger_joints["left"])
        self.fixed_joints = tuple(fixed_joints)
        fixed = set(fingers) | {names.index(j) for j in self.fixed_joints}
        nvf = self.robot.nv_floating
        self.finger_q = np.array(fingers) + self.robot.nq_floating  # q indices
        self.active = np.array([i for i in range(self.robot.nv) if i < nvf or (i - nvf) not in fixed])
        self.finger_mode = str(cfg.get("finger_mode", "frozen"))
        if self.finger_mode not in FINGER_MODES:
            raise ValueError(f"hand_first finger_mode {self.finger_mode!r}: one of {FINGER_MODES}")
        # finger modes "joint" / "track": the fingers are QP columns too (the body's fixed joints stay out)
        body_fixed = {names.index(j) for j in self.fixed_joints}
        self.active_joint = np.array([i for i in range(self.robot.nv) if i < nvf or (i - nvf) not in body_fixed])
        self.finger_v = np.array(fingers) + nvf  # velocity indices, the order of ``finger_q``
        self.hand_spheres = self._hand_spheres()
        self.foot_links = foot_links(self.model.config)
        self.head_centre = np.zeros(3) if head_centre is None else np.asarray(head_centre, dtype=np.float64)
        self._build()
        # the programs that hold a selection of self-collision pairs are dropped, oldest first, when the
        # process's memory mappings run short (several clips in one process; solvers/block_programs.py)
        from extreme_motion_retargeting.solvers.block_programs import map_limit

        mb = max((map_limit() or 65_530) - 10_000, 20_000)
        self._compiled: ProgramCache = ProgramCache(
            lambda key: key[0] in ("sc", "track") and key[1] is not None,
            map_budget=mb,
        )
        self._slot_sc: dict[Any, Any] = {}  # slot counts -> constraint (:meth:`_sc_slots`)
        self._tables_pairs: dict[int, np.ndarray] = {}

    def _build(self) -> None:
        from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

        F = _frax_parts()
        cfg, loco = self.cfg, self.loco
        old = loco.solver
        gain = float(cfg["palm_gain"] if cfg["palm_gain"] is not None else loco.config.gain)
        wrist = [self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES]
        mounts = np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES])
        palm = F["WeightedFrameTask"](self.robot, wrist, gain_pos=gain, gain_rot=gain,
                                      weight_pos=float(cfg["palm_pos_weight"]), weight_rot=float(cfg["palm_rot_weight"]),
                                      pos_key="palm_pos", rot_key="palm_rmat", offsets=mounts, w_key="palm_w")
        torso = self.model.link_joint_index(self.torso_link)
        self.torso_joint = torso
        hoff = np.eye(4)[None].copy()
        hoff[0, :3, 3] = self.head_centre
        head = F["WeightedFrameTask"](self.robot, [torso], gain_pos=gain, gain_rot=gain,
                                      weight_pos=float(cfg["head_pin_pos_weight"]), weight_rot=float(cfg["head_pin_rot_weight"]),
                                      pos_key="head_pos", rot_key="head_rmat", offsets=hoff, w_key="head_w")
        self.palm_task, self.head_task = palm, head
        self.tasks = tuple(old.tasks) + (head, palm)
        self.sc = next((c for c in old.constraints if isinstance(c, LinkPairSelfCollision)), None)
        self.sc_max_rows = None if self.sc is None else self.sc.max_rows
        if self.sc is not None and cfg.get("sc_max_rows") is not None:
            cap_r = int(cfg["sc_max_rows"])
            self.sc_max_rows = cap_r if self.sc_max_rows is None else min(cap_r, int(self.sc_max_rows))
            self.sc.max_rows = self.sc_max_rows
            self.sc.num_rows = min(self.sc_max_rows, self.sc.num_rows)
        if self.sc is not None and cfg["sc_hand_hand_margin_m"] is not None:
            # sphere pairs between the two hands (palm spheres ride on the wrist yaw links) get their own
            # margin: the evaluator allows 5 mm of hand-hand overlap, and two hands on one small object
            # need the room the config's margin (on inflated spheres) takes away
            from extreme_motion_retargeting.robots.hoi_robot import hand_links

            K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
            frame = np.asarray(self.robot.collision_slice_indices) // K
            side_of = np.full(self.robot.nv, -1)
            for k, side in enumerate(SIDES):
                side_of[self.model.link_joint_index(self.hoi_cfg.mount_parent(side))] = k
                for link in hand_links(self.hoi_cfg, side):
                    try:
                        side_of[self.model.link_joint_index(link)] = k
                    except (KeyError, ValueError):
                        pass
            pairs = np.asarray(self.robot.sc_pairs)
            sa, sb = side_of[frame[pairs[:, 0]]], side_of[frame[pairs[:, 1]]]
            hh = (sa >= 0) & (sb >= 0) & (sa != sb)
            margin = np.broadcast_to(np.asarray(self.sc.margin, dtype=np.float64), (len(pairs),)).copy()
            margin[hh] = float(cfg["sc_hand_hand_margin_m"])
            # one sphere pair per link pair (pairs_per_link / multi_links left out on purpose): the per-frame
            # passes run SlottedLinkPairSelfCollision, which has no multi-pair rows, and the dense rows must
            # match it (test_slotted_self_collision_matches_dense)
            self.sc = LinkPairSelfCollision(self.robot, max_rows=self.sc_max_rows, gain=self.sc.gain,
                                            penalty=self.sc.penalty, margin=margin)
        hard = tuple(c for c in old.constraints if not isinstance(c, LinkPairSelfCollision))
        if self.finger_mode != "frozen":  # the fingers' joint-limit rows too (built first: the capped call sets _floor_cap)
            self.base_constraints_j = self._hard_rows(hard, capped=True, active=self.active_joint)
            self.full_constraints_j = self._hard_rows(hard, capped=False, active=self.active_joint)
        self.base_constraints = self._hard_rows(hard, capped=True)  # joint limits and floor rows of the per-frame passes
        self.full_constraints = self._hard_rows(hard, capped=False)  # ... with every floor row (the fallback)
        self.full_rows = self._floor_cap is None  # this clip is solved with every floor row
        self.regularization = old.regularization
        self.solver_tol = old.solver_tol
        if self.sc is not None:
            self._link_spheres()
            # pairs of a wrist yaw link (it carries the palm spheres) and a link of its own hand: with the
            # fingers frozen nothing the body does changes them, so their rows only take QP rows; and pairs of
            # a hand link and its own forearm (HOIRobotConfig.forearm_links), which the two-stage body solve
            # leaves out too (the robots' pair lists have neither since 0.1.9)
            from extreme_motion_retargeting.robots.hoi_robot import hand_links

            a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
            fixed = np.zeros(len(a), bool)
            side_l = np.full(self.robot.nv, -1)
            for k_s, side in enumerate(SIDES):
                w = self.model.link_joint_index(self.hoi_cfg.mount_parent(side))
                side_l[w] = k_s
                own = []
                for link in hand_links(self.hoi_cfg, side):
                    try:
                        li = self.model.link_joint_index(link)
                        own.append(li)
                        side_l[li] = k_s
                    except (KeyError, ValueError):
                        pass  # the palm (fixed to the wrist): no frame of its own
                own = np.asarray(own)
                arm = [w]
                for link in self.hoi_cfg.forearm_links(side):
                    try:
                        arm.append(self.model.link_joint_index(link))
                    except (KeyError, ValueError):
                        pass
                arm = np.asarray(sorted(set(arm)))
                fixed |= ((np.isin(a, arm) & np.isin(b, own)) | (np.isin(b, arm) & np.isin(a, own))
                          | (np.isin(a, own) & np.isin(b, own)))
            self.sc_controllable = ~fixed
            self.sc_hand_hand_links = (side_l[a] >= 0) & (side_l[b] >= 0) & (side_l[a] != side_l[b])
            self._pair_tables: dict[int, tuple] = {}
            self._padded_radii = None
            n_pairs = len(np.asarray(self.robot.sc_pairs))  # the largest tolerance + margin of a sphere pair
            self._sc_extra = float(np.max(np.asarray(self.robot.sc_tols, dtype=np.float64)
                                          + np.broadcast_to(np.asarray(self.sc.margin, dtype=np.float64), (n_pairs,))))
        if self.finger_mode != "frozen":
            from frax.ik import JointTask

            self.finger_task = JointTask(self.robot, self.finger_v, "fingers", gain=gain, weight=float(cfg["joint_w_finger"]))
            self.track_finger_task = JointTask(self.robot, self.finger_v, "fingers_track", gain=gain,
                                               weight=float(cfg["track_w_finger"]))
            self.pad_task = F["PadPointTask"](self.robot, 2 * int(cfg["joint_pads"]), gain, float(cfg["joint_w_pad"]))
            ref_c = self.sc if self.sc is not None else next(c for c in hard if type(c) is F["FloorConstraint"])
            og, op = cfg["joint_obj_gain"], cfg["joint_obj_penalty"]
            sph = np.concatenate([self.hand_spheres[s] for s in SIDES])
            if cfg["joint_obj_spheres"] == "fingers":
                wl = {self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES}
                sph = sph[~np.isin(self.sphere_layout(sph)[0], sorted(wl))]
            elif cfg["joint_obj_spheres"] != "hand":
                raise ValueError(f"joint_obj_spheres {cfg['joint_obj_spheres']!r}")
            cols = None if cfg["joint_obj_columns"] == "all" else self.finger_v
            self.obj_barrier = F["HandPartsBarrier"](
                self.robot, sph, 1e-3 * float(cfg["joint_obj_allow_mm"]), int(cfg["joint_obj_rows"]),
                float(ref_c.gain if og is None else og), penalty=float(ref_c.penalty if op is None else op), columns=cols)
            self.finger_vel_task = JointTask(self.robot, self.finger_v, "fingers_prev", gain=gain,
                                             weight=float(cfg["joint_w_finger_vel"]))
            self.tasks_joint = self.tasks + (self.finger_task, self.finger_vel_task, self.pad_task)

    def _hand_spheres(self) -> dict[str, np.ndarray]:
        """Flat collision-sphere indices of each hand: the spheres of its links and of the wrist link that
        carries the palm."""
        from extreme_motion_retargeting.robots.hoi_robot import hand_links

        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        frame = np.asarray(self.robot.collision_slice_indices) // K
        out = {}
        for side in SIDES:
            own = {self.model.link_joint_index(self.hoi_cfg.mount_parent(side))}
            for link in hand_links(self.hoi_cfg, side):
                try:
                    own.add(self.model.link_joint_index(link))
                except (KeyError, ValueError):
                    pass
            out[side] = np.flatnonzero(np.isin(frame, sorted(own)))
        return out

    def sphere_layout(self, spheres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Joint (frame) index and frame-local centre of the flat collision spheres ``spheres``."""
        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        flat = np.asarray(self.robot.collision_slice_indices)[np.asarray(spheres)]
        return flat // K, np.asarray(self.robot.padded_collision_positions, dtype=np.float64)[flat // K, flat % K]

    @staticmethod
    def _jkey(frames: dict, fingers_free: bool) -> tuple:
        """Program-key suffix of a pass: with free fingers the object's piece count (the planes' shape, which
        is in the program)."""
        return ("joint", int(np.shape(frames["obj_planes"])[1])) if fingers_free else ()

    def _cons(self, full: bool, fingers_free: bool) -> tuple:
        """Hard rows of a per-frame pass: the body's, or with free fingers the fingers' joint limits too and
        the hand-object barrier."""
        if fingers_free:
            return (self.full_constraints_j if full else self.base_constraints_j) + (self.obj_barrier,)
        return self.full_constraints if full else self.base_constraints

    def smooth_fingers(self, q: np.ndarray, fps: float) -> np.ndarray:
        """``finger_mode`` "joint": the finger columns of ``q`` smoothed in time on their own (the body's
        smoothing keeps them): per joint ``joint_smooth_finger_acc^2 |second difference x fps^2|^2 +
        joint_smooth_finger_prior^2 |f - f_q|^2`` (a banded solve), clipped to the limits."""
        from scipy.linalg import solveh_banded

        T = len(q)
        if T < 3:
            return q
        wa = float(self.cfg["joint_smooth_finger_acc"]) * float(fps) ** 2
        wp = float(self.cfg["joint_smooth_finger_prior"])
        d, s1, s2 = np.zeros(T), np.zeros(T - 1), np.ones(T - 2)
        d[:-2] += 1.0
        d[1:-1] += 4.0
        d[2:] += 1.0
        s1[:-1] -= 2.0
        s1[1:] -= 2.0
        ab = np.zeros((3, T))
        ab[0] = wp ** 2 + wa ** 2 * d
        ab[1, :-1] = wa ** 2 * s1
        ab[2, :-2] = wa ** 2 * s2
        cols = self.finger_q
        out = np.array(q, dtype=np.float64, copy=True)
        out[:, cols] = solveh_banded(ab, wp ** 2 * out[:, cols], lower=True)
        nqf = self.robot.nq_floating
        out[:, cols] = np.clip(out[:, cols], self.loco.q_min[cols - nqf], self.loco.q_max[cols - nqf])
        return out

    def _limits_for_steps(self, constraints: tuple, steps: int) -> tuple:
        """``constraints`` with their joint-velocity rows set for ``steps`` IK steps per frame. Each step
        integrates the whole frame time, so the locomotion solver divides its per-frame velocity limits by
        its own ``steps_per_frame`` (G1 / H2: 2); a pass with another step count (pass 2's 3, pass 1's and
        ``track``'s 1) gets the per-frame limits divided by its own."""
        own = int(self.loco.config.solver.steps_per_frame)
        if int(steps) == own:
            return constraints
        factor = own / int(steps)
        return tuple(c.scaled(factor) if type(c).__name__ == "ActiveJointLimits" else c for c in constraints)

    def _hard_rows(self, constraints: tuple, capped: bool, active: Any = None) -> tuple:
        """The locomotion solver's joint-limit and floor constraints for the reduced QP: joint-limit rows of
        the active joints only (``active``: those velocity columns; default the body's), the floor rows'
        Jacobians computed for the kept rows only, and (``capped``) the floor rows of the
        ``floor_sphere_rows`` lowest spheres."""
        F = _frax_parts()
        cfg = self.cfg
        out = []
        if capped:
            self._floor_cap = None
        for c in constraints:
            if type(c) is F["JointLimits"]:
                c = F["ActiveJointLimits"](c, self.active if active is None else active)
            elif type(c) is F["FloorConstraint"]:
                own = c.max_rows  # the locomotion config's own cap (G1: none): kept, never raised
                k = own
                if capped and cfg["floor_sphere_rows"] is not None:
                    k = int(cfg["floor_sphere_rows"]) if own is None else min(int(own), int(cfg["floor_sphere_rows"]))
                c = F["LowestFloorSpheres"](c, k)
                if c.max_rows is not None and (own is None or c.max_rows < own):
                    # the cap is ours: what floor_gap needs (the spheres' frames, local centres, radii + margin)
                    K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
                    flat = np.asarray(self.robot.collision_slice_indices)[np.asarray(c.sphere_idxs)]
                    self._floor_cap = (flat // K, np.asarray(self.robot.padded_collision_positions)[flat // K, flat % K],
                                       np.asarray(c.radii)[np.asarray(c.sphere_idxs)] + float(c.margin), int(c.max_rows))
            elif type(c) is F["PointFloorConstraint"] and capped and cfg.get("floor_point_rows") is not None:
                c = F["ReducedFootFloorConstraint"](c, int(cfg["floor_point_rows"]))
            out.append(c)
        return tuple(out)

    def _transforms(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        """``[T, nv, 4, 4]`` joint transforms of ``q`` and the seconds spent compiling the program."""
        q_arr = np.asarray(q)
        prev = getattr(self, "_last_tfs_cache", None)
        if prev is not None and prev[0].shape == q_arr.shape and np.array_equal(prev[0], q_arr):
            return prev[1], 0.0
        key, c = ("tfs",), 0.0
        if key not in self._compiled:
            t0 = time.perf_counter()
            self._compiled[key] = RowProgram(self.robot.joint_to_world_transforms, (np.zeros(self.robot.nq),))
            c = time.perf_counter() - t0
        tfs = self._compiled[key](q)
        self._last_tfs_cache = (np.array(q_arr, copy=True), tfs)
        return tfs, c

    def floor_gap(self, tfs: np.ndarray) -> float:
        """With the floor rows capped: the height (m) above the floor margin of the first sphere without a
        row, its minimum over the frames ``tfs [T, nv, 4, 4]``; ``inf`` without a cap. Below
        ``floor_rows_safe_m`` the cap may have dropped a row that binds."""
        if self._floor_cap is None or self.full_rows:
            return float("inf")
        frame, local, off, k = self._floor_cap
        h = np.einsum("tij,ij->ti", tfs[:, frame, 2, :3], local) + tfs[:, frame, 2, 3] - off
        return float(np.partition(h, k, axis=1)[:, k].min())

    def _link_spheres(self) -> None:
        """Per collision frame a bounding sphere of its spheres (centre in the frame, radius): the
        broad phase that picks the link pairs of a clip's self-collision rows."""
        robot = self.robot
        P = np.asarray(robot.padded_collision_positions)  # [nv, K, 3]
        k = P.shape[1]
        flat = np.asarray(robot.collision_slice_indices)
        frame, slot = flat // k, flat % k
        radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)
        n = P.shape[0]
        centre = np.zeros((n, 3))
        rad = np.full(n, -1.0)
        for f in np.unique(frame):
            m = frame == f
            pts = P[f, slot[m]]
            c = pts.mean(0)
            centre[f] = c
            rad[f] = float((np.linalg.norm(pts - c, axis=1) + radii[m]).max())
        self._bound_centre, self._bound_radius = centre, rad

    def _sc_slots(self, mask: np.ndarray) -> tuple[Any, Any, dict[str, Any]]:
        """The self-collision constraint for the link pairs ``mask`` with the pairs as run-time data: the
        constraint for the selection's slot counts (one object per
        counts, so its programs are shared), those counts (the key of its programs) and the tables of
        this selection (see ``SlottedLinkPairSelfCollision``)."""
        F = _frax_parts()
        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        small = int(self.cfg["sc_small_block"])
        counts = np.bincount(np.asarray(self.robot.collision_slice_indices) // K, minlength=self.robot.nv)
        a, b = np.asarray(self.sc.blocks["a"])[mask], np.asarray(self.sc.blocks["b"])[mask]
        off = np.asarray(self.sc.blocks["offsets"])[mask].reshape(-1, K, K)
        idx = np.asarray(self.sc.blocks["index"])[mask].reshape(-1, K, K)
        is_small = (counts[a] <= small) & (counts[b] <= small)
        n = len(a)
        tables: dict[str, Any] = {}
        spec = (("small", is_small, small, SC_SMALL_SLOTS), ("big", ~is_small, K, SC_BIG_SLOTS))
        groups, position, start = [], np.zeros(n, np.int64), 0
        for name, sel, k, ladder in spec:
            m = int(sel.sum())
            slots = next((c for c in ladder if c >= m), 1 << int(np.ceil(np.log2(max(m, 1)))))
            g = {"a": np.zeros(slots, np.int64), "b": np.zeros(slots, np.int64),
                 "offsets": np.full((slots, k * k), -np.inf), "index": np.zeros((slots, k * k), np.int64)}
            if m:
                g["a"][:m], g["b"][:m] = a[sel], b[sel]
                g["offsets"][:m] = off[sel, :k, :k].reshape(m, -1)
                g["index"][:m] = idx[sel, :k, :k].reshape(m, -1)
                position[np.flatnonzero(sel)] = start + np.arange(m)
            tables[name] = g
            groups.append((name, k, slots))
            start += slots
        unused = np.setdiff1d(np.arange(start), position)
        tables["inverse"] = np.concatenate([position, unused])
        tables["valid"] = np.arange(start) < n
        self._tables_pairs[id(tables)] = np.flatnonzero(mask)
        if len(self._tables_pairs) > 64:
            self._tables_pairs.pop(next(iter(self._tables_pairs)))
        key = tuple(groups)
        if key not in self._slot_sc:
            sc = F["SlottedLinkPairSelfCollision"].__new__(F["SlottedLinkPairSelfCollision"])
            sc.__dict__.update(self.sc.__dict__)
            sc.slot_groups = key
            sc.blocks = None
            sc.num_link_pairs = start
            sc._set_num_rows(start, self.sc_max_rows)
            self._slot_sc[key] = sc
        return self._slot_sc[key], key, tables

    def _bound_gaps(self, tfs: np.ndarray) -> np.ndarray:
        """``[T, L]`` gap (m) between the bounding spheres of each link pair's two frames."""
        c = np.einsum("tnij,nj->tni", tfs[:, :, :3, :3], self._bound_centre) + tfs[:, :, :3, 3]
        c = c - c[:, :1]  # about the root: the squared form below loses less to cancellation
        a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
        sq = np.einsum("tni,tni->tn", c, c)
        d2 = sq[:, a] + sq[:, b] - 2.0 * np.matmul(c, c.transpose(0, 2, 1))[:, a, b]  # one gather of [T, L]
        return np.sqrt(np.maximum(d2, 0.0)) - self._bound_radius[a] - self._bound_radius[b]

    def _pair_table(self, pair: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The sphere pairs of link pair ``pair``: the two frames' local sphere centres ``[na, 3]`` /
        ``[nb, 3]`` (the spheres in some pair), their offsets ``[na, nb]`` (radii + tolerance + margin;
        ``-inf`` where the two spheres are no pair, so ``h = d - offset`` is ``+inf`` there) and the
        largest tolerance + margin (what ``h`` can be below the bounding spheres' gap)."""
        tab = self._pair_tables.get(pair)
        if tab is None:
            P = np.asarray(self.robot.padded_collision_positions)
            K = P.shape[1]
            if self._padded_radii is None:
                flat = np.asarray(self.robot.collision_slice_indices)
                self._padded_radii = np.zeros(P.shape[:2])
                self._padded_radii[flat // K, flat % K] = np.asarray(self.robot.flat_collision_radii, dtype=np.float64)
            a, b = int(np.asarray(self.sc.blocks["a"])[pair]), int(np.asarray(self.sc.blocks["b"])[pair])
            off = np.asarray(self.sc.blocks["offsets"])[pair].reshape(K, K)
            sa, sb = np.nonzero(np.isfinite(off))
            ua, ub = np.unique(sa), np.unique(sb)
            extra = float((off[sa, sb] - self._padded_radii[a, sa] - self._padded_radii[b, sb]).max()) if len(sa) else 0.0
            tab = self._pair_tables[pair] = (P[a, ua], P[b, ub], off[np.ix_(ua, ub)], extra)
        return tab

    def _ensure_narrow_tables(self) -> None:
        if getattr(self, "_narrow_ready", False):
            return
        P = np.asarray(self.robot.padded_collision_positions, dtype=np.float64)
        K = P.shape[1]
        if self._padded_radii is None:
            flat = np.asarray(self.robot.collision_slice_indices)
            self._padded_radii = np.zeros(P.shape[:2], dtype=np.float64)
            self._padded_radii[flat // K, flat % K] = np.asarray(self.robot.flat_collision_radii, dtype=np.float64)
        a_all = np.asarray(self.sc.blocks["a"])
        b_all = np.asarray(self.sc.blocks["b"])
        off_all = np.asarray(self.sc.blocks["offsets"]).reshape(-1, K, K)
        L = len(a_all)
        extra = np.zeros(L, dtype=np.float64)
        has_off = np.zeros(L, dtype=bool)
        bucket_edges = (8, 16, 32, K)
        bucket_of = np.full(L, -1, dtype=np.int64)
        slot_of = np.full(L, -1, dtype=np.int64)
        lists: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {B: [] for B in bucket_edges}
        for pair in range(L):
            off = off_all[pair]
            sa, sb = np.nonzero(np.isfinite(off))
            if not len(sa):
                continue
            has_off[pair] = True
            ap, bp = int(a_all[pair]), int(b_all[pair])
            ua, ub = np.unique(sa), np.unique(sb)
            la, lb = P[ap, ua], P[bp, ub]
            sub_off = off[np.ix_(ua, ub)]
            ex = float((off[sa, sb] - self._padded_radii[ap, sa] - self._padded_radii[bp, sb]).max())
            extra[pair] = ex
            self._pair_tables[pair] = (la, lb, sub_off, ex)
            m_ab = max(len(ua), len(ub))
            B = next(c for c in bucket_edges if c >= m_ab)
            bucket_of[pair] = B
            slot_of[pair] = len(lists[B])
            la_p = np.zeros((B, 3), dtype=np.float64)
            lb_p = np.zeros((B, 3), dtype=np.float64)
            off_p = np.full((B, B), -np.inf, dtype=np.float64)
            la_p[:len(ua)] = la
            lb_p[:len(ub)] = lb
            off_p[:len(ua), :len(ub)] = sub_off
            lists[B].append((la_p, lb_p, off_p))
        self._pair_extra = extra
        self._pair_has_off = has_off
        self._narrow_bucket_of = bucket_of
        self._narrow_slot_of = slot_of
        self._narrow_buckets = {
            B: (
                np.stack([x[0] for x in items]),
                np.stack([x[1] for x in items]),
                np.stack([x[2] for x in items]),
            )
            for B, items in lists.items() if items
        }
        self._narrow_ready = True

    def _narrow_eval(self, tfs: np.ndarray, gaps: np.ndarray, mask: np.ndarray, narrow: float,
                     per_frame: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        self._ensure_narrow_tables()
        a_all, b_all = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
        out = np.zeros_like(mask)
        hmin = np.full(len(mask), np.inf)
        fmin = np.full(len(tfs), np.inf) if per_frame else None
        idx = np.flatnonzero(mask)
        if not len(idx):
            return out, hmin, fmin
        active = (gaps[:, idx] - self._pair_extra[idx]) < (narrow + 1e-6)
        keep = active.any(axis=0) & self._pair_has_off[idx]
        if not keep.any():
            return out, hmin, fmin
        idx = idx[keep]
        active = active[:, keep]
        b_of = self._narrow_bucket_of[idx]
        for B, (la_b, lb_b, off_b) in self._narrow_buckets.items():
            in_b = b_of == B
            if not in_b.any():
                continue
            idx_b = idx[in_b]
            fr_all, col_all = np.nonzero(active[:, in_b])
            if not len(fr_all):
                continue
            p_all = idx_b[col_all]
            s_all = self._narrow_slot_of[p_all]
            chunk = 512
            for start in range(0, len(fr_all), chunk):
                fr = fr_all[start:start + chunk]
                p = p_all[start:start + chunk]
                sl = s_all[start:start + chunk]
                Ta, Tb = tfs[fr, a_all[p]], tfs[fr, b_all[p]]
                pa = np.matmul(la_b[sl], Ta[:, :3, :3].transpose(0, 2, 1))
                pb = np.matmul(lb_b[sl], Tb[:, :3, :3].transpose(0, 2, 1)) + (Tb[:, :3, 3] - Ta[:, :3, 3])[:, None]
                d2 = ((pa * pa).sum(-1)[:, :, None] + (pb * pb).sum(-1)[:, None, :]
                      - 2.0 * np.matmul(pa, pb.transpose(0, 2, 1)))
                h_fp = (np.sqrt(np.maximum(d2, 0.0)) - off_b[sl]).min(axis=(1, 2))
                np.minimum.at(hmin, p, h_fp)
                if fmin is not None:
                    np.minimum.at(fmin, fr, h_fp)
        out[idx] = hmin[idx] < narrow
        return out, hmin, fmin

    def _narrow(self, tfs: np.ndarray, gaps: np.ndarray, mask: np.ndarray, narrow: float) -> np.ndarray:
        """The link pairs of ``mask`` whose closest sphere pair comes within ``narrow`` on some frame."""
        out, hmin, _ = self._narrow_eval(tfs, gaps, mask, narrow, per_frame=False)
        self._last_hmin = hmin
        return out

    def select_pairs(self, q: np.ndarray, tfs: np.ndarray | None = None) -> tuple[np.ndarray, float, float, int]:
        """Self-collision link pairs for trajectory ``q``: broad phase (bounding spheres within
        ``sc_select_m`` on some frame), controllable pairs only, then narrow phase (closest sphere
        pair within ``sc_narrow_m``, every other frame). Returns the mask, solve and compile seconds,
        and the broad-phase count. ``tfs``: the joint transforms of ``q`` when already computed."""
        t2 = time.perf_counter()
        c = 0.0
        if tfs is None:
            tfs, c = self._transforms(q)
            t2 += c
        if not bool(self.cfg.get("qp_ruiz", True)):
            tfs2 = tfs[::2]
            gaps2 = self._bound_gaps(tfs2)
            mask = (gaps2.min(0) < float(self.cfg["sc_select_m"]) + 0.005) & self.sc_controllable
            broad = int(mask.sum())
            if mask.any():
                if len(tfs2) >= 16:
                    out_c, hmin_c, _ = self._narrow_eval(tfs2[::4], gaps2[::4], mask, float(self.cfg["sc_narrow_m"]), per_frame=False)
                    rem = mask & ~out_c
                    if rem.any():
                        out_r, hmin_r, _ = self._narrow_eval(tfs2, gaps2, rem, float(self.cfg["sc_narrow_m"]), per_frame=False)
                        out_c = out_c | out_r
                        hmin_c = np.minimum(hmin_c, hmin_r)
                    self._last_hmin = hmin_c
                    mask = out_c
                else:
                    mask = self._narrow(tfs2, gaps2, mask, float(self.cfg["sc_narrow_m"]))
            return mask, time.perf_counter() - t2, c, broad
        gaps = self._bound_gaps(tfs)
        mask = (gaps.min(0) < float(self.cfg["sc_select_m"])) & self.sc_controllable
        broad = int(mask.sum())
        if mask.any():
            mask = self._narrow(tfs[::2], gaps[::2], mask, float(self.cfg["sc_narrow_m"]))
        return mask, time.perf_counter() - t2, c, broad

    def _make_run(self, solver: Any, steps: int | None = None, locked_start: bool = False,
                  fingers_free: bool = False, warm_step: bool = False) -> Any:
        """``locked_start``: the run always starts from a given pose that the previous pass converged on
        this frame with the contact lock, so only the locked convergence runs (pass 2 and its re-solves).
        ``fingers_free``: the fingers are solved (finger prior, pad points, hand-object barrier), not reset
        to ``frame["fingers"]`` before each frame. ``warm_step``: each later frame starts from the previous
        frame's state moved by ``frame["warm_dq"]`` (``pass2_warm``), joints clipped to their limits."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import rmat_to_quat_wxyz

        loco, robot, cfg = self.loco, self.robot, self.cfg
        steps = int(cfg["steps_per_frame"] if steps is None else steps)
        preprocess = loco.preprocess
        fq = jnp.asarray(self.finger_q)
        nqf = robot.nq_floating
        q_lo = jnp.asarray(loco.q_min, dtype=jnp.float64)
        q_hi = jnp.asarray(loco.q_max, dtype=jnp.float64)
        conv_iters = int(loco.config.solver.converge_max_iters)
        conv_tol = float(loco.config.solver.converge_tol)
        conv_dt = 1.0 / float(solver.max_gain)
        root = loco.config.root_frame
        init_lock = bool(cfg["init_contact_lock"])

        def ref_of(frame):
            ref = preprocess(frame)
            ref.update(palm_pos=frame["palm_pos"], palm_rmat=frame["palm_rmat"], palm_w=frame["palm_w"],
                       head_pos=frame["head_pos"], head_rmat=frame["head_rmat"], head_w=frame["head_w"])
            if fingers_free:
                ref["fingers"] = frame["fingers"]
                ref["fingers_prev"] = frame["fingers"]  # the first frame; later frames: the previous solution
                ref.update({k: frame[k] for k in JOINT_KEYS if k in frame})
            return ref

        def init(first, q_start, warm, *sc):
            """The first frame's convergence. warm (bool scalar): start it from q_start, else from
            the default pose at the root target. ``sc``: the selected link pairs' tables, if they are data."""
            ref0 = ref_of(first)
            ref0.update(sc=sc[0]) if sc else None
            q0 = jnp.asarray(robot.default_configuration).at[:3].set(ref0["frame_pos"][root])
            q0 = q0.at[3:7].set(rmat_to_quat_wxyz(ref0["frame_rmat"][root]))
            q0 = jnp.where(warm, q_start, q0).at[fq].set(first["fingers"])
            # the first frame's convergence starts from the default stance (feet under the pelvis); the
            # contact lock's no-slip rows (zero foot velocity, weight no_slip_weight) would hold the feet
            # there instead of letting them reach the human's stance, so it is off for this solve
            # (init_contact_lock False); a second convergence with the lock then plants the stance feet
            # where they are (no-slip holds them horizontally, the plant rows draw them to the floor)
            if locked_start:
                state, iters = solver.converge(solver.init(q0), ref0, conv_iters, conv_dt, conv_tol)
            else:
                state, iters = solver.converge(solver.init(q0), ref0 if init_lock or "contact" not in ref0 else
                                               {**ref0, "contact": jnp.zeros_like(ref0["contact"])}, conv_iters, conv_dt, conv_tol)
                if not init_lock and "contact" in ref0:
                    state, it2 = solver.converge(state, ref0, conv_iters, conv_dt, conv_tol)
                    iters = iters + it2
            return state, iters

        def step(state, frame, dt, *sc):
            """One later frame: ``steps`` IK steps from the previous frame's state."""
            ref = ref_of(frame)
            ref.update(sc=sc[0]) if sc else None
            if warm_step and "warm_dq" in frame:
                qw = robot.integrate(state.q, frame["warm_dq"], 1.0)
                qw = qw.at[nqf:].set(jnp.clip(qw[nqf:], q_lo, q_hi))
                state = state._replace(q=qw)
            if not fingers_free:
                state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
            else:
                ref["fingers_prev"] = state.q[fq]

            if steps == 2 and sc and bool(cfg.get("sc_substep_reuse", False)):
                # the second step keeps the sphere pairs the first step selected (sc_substep_reuse)
                r0 = dict(ref)
                state, _, _ = solver.step(state, r0, dt)
                r1 = {**ref, "_sc_cached": r0["_sc_selected"]} if "_sc_selected" in r0 else ref
                state, _, info1 = solver.step(state, r1, dt)
                return state, (state.q, info1.cost)

            def one(s, _):  # an inner loop, not ``steps`` unrolled copies (XLA runs the copies slower)
                s, _, info = solver.step(s, ref, dt)
                return s, info.cost

            state, costs = jax.lax.scan(one, state, None, length=steps)
            return state, (state.q, costs[-1])

        return init, step

    def _program(self, key: Any, constraints: tuple, frames: dict, dt: float, steps: int | None = None,
                 locked_start: bool = False, tables: Any = None, fingers_free: bool = False,
                 warm_step: bool = False) -> tuple[Any, float]:
        import jax
        import jax.numpy as jnp

        if key in self._compiled:
            return self._compiled[key], 0.0
        t0 = time.perf_counter()
        self._compiled.make_room()
        F = _frax_parts()
        constraints = self._limits_for_steps(constraints, int(self.cfg["steps_per_frame"] if steps is None else steps))
        solver = F["ReducedDiffIKSolver"](self.robot, self.tasks_joint if fingers_free else self.tasks, constraints,
                                          self.active_joint if fingers_free else self.active,
                                          ruiz=bool(self.cfg.get("qp_ruiz", True)),
                                          regularization=self.regularization, solver_tol=self.solver_tol)
        # two programs, neither of which depends on the clip's length: the first frame's convergence and
        # the later frames as a loop over blocks of frames (solvers/block_programs.py)
        init, step = self._make_run(solver, steps, locked_start, fingers_free, warm_step=warm_step)
        row = jax.tree.map(lambda x: np.asarray(x)[0], frames)
        sc = () if tables is None else (tables,)  # the selected link pairs' tables (data of the programs)
        args = (row, jnp.zeros(self.robot.nq), jnp.asarray(False), *sc)
        lowered = jax.jit(init).lower(*args)
        self._compiled[key] = {"init": lowered.compile(),
                               "loop": ScanProgram(step, lowered.out_info[0], row, consts=(float(dt), *sc)),
                               "solver": solver}
        return self._compiled[key], time.perf_counter() - t0

    @staticmethod
    def _run(prog: dict, frames: dict, dt: float, q_start: Any, warm: bool, tables: Any = None
             ) -> tuple[np.ndarray, np.ndarray, Any]:
        """A per-frame pass with the programs of :meth:`_program`: the trajectory ``[T, nq]``, the cost
        of the later frames ``[T - 1]`` and the first frame's convergence iterations."""
        import jax
        import jax.numpy as jnp

        sc = () if tables is None else (tables,)
        state, iters = prog["init"](jax.tree.map(lambda x: np.asarray(x)[0], frames), jnp.asarray(q_start),
                                    jnp.asarray(warm), *sc)
        q0 = np.asarray(state.q)
        _, (q, cost) = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], frames), float(dt), *sc)
        return np.concatenate([q0[None], q]), cost, iters

    def frames(self, clip: HOIInput, params: Any, palm: np.ndarray, palm_w: np.ndarray,
               fingers: np.ndarray) -> dict[str, np.ndarray]:
        """Solver input: the locomotion frames plus palm targets ``[T, 2, 4, 4]`` (right, left), their
        weight factors ``[T, 2]`` and the frozen finger angles ``[T, n_fingers]`` (robot q order)."""
        fr = self.loco.frames(clip.body, params)
        fr["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
        fr["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])
        fr["palm_w"] = np.asarray(palm_w, dtype=np.float64)
        fr["fingers"] = np.asarray(fingers, dtype=np.float64)
        T = len(palm)
        fr["head_pos"] = np.zeros((T, 1, 3))  # the torso pin of head phases (weight 0 elsewhere)
        fr["head_rmat"] = np.tile(np.eye(3), (T, 1, 1, 1))
        fr["head_w"] = np.zeros((T, 1))
        return fr

    def solve(self, frames: dict[str, np.ndarray], fps: float, second: bool = True, select: bool = True
              ) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 without self-collision rows; the link pairs whose bounding spheres come within
        ``sc_select_m`` on some frame; pass 2 with those pairs' rows (if any; ``second`` False: pass 1
        and the selection only, pass 2 follows by :meth:`second_pass` or :meth:`resolve`; ``second`` and
        ``select`` False: pass 1 only). Timing: the passes and the selection (solve), the compilations
        (compile). The passes run with the capped floor rows (``floor_sphere_rows``); if a pass brings
        more spheres than that within ``floor_rows_safe_m`` of the floor, it is solved again with every
        floor row (that time is solve time too) and the clip's later passes use every row
        (``full_rows``)."""
        do_select = bool(select) or bool(second)
        q, info = self._pass1(frames, fps, select=do_select)
        if self._cap_failed(info):
            q, full = self._pass1(frames, fps, select=do_select)
            info = self._merged(full, info)
        if second:
            q, info = self._after_pass1(frames, fps, q, info)
        return q, self._row_info(info)

    def second_pass(self, frames: dict[str, np.ndarray], fps: float, q1: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 2 after ``solve(..., second=False)`` returned ``q1``, on the same targets: the selected
        pairs' rows, started from ``q1[0]`` (``q1`` itself when no pair was selected)."""
        q, info = self._after_pass1(frames, fps, q1, {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf")})
        return q, self._row_info(info)

    def resolve(self, frames: dict[str, np.ndarray], fps: float, q_prev: np.ndarray,
                window: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """The per-frame solve again after the targets moved a little (the head-relative object
        placement): pass 2 only, with the link pairs selected so far and started from ``q_prev[0]``,
        instead of both passes. The pairs are then selected again on the new trajectory; new pairs
        that overlap there join and the pass is repeated, new pairs that only come within
        ``sc_narrow_m`` join the rows of the smoothing and of pass 3 (so every pair within
        ``sc_narrow_m`` of the per-frame result has rows in the passes that make the final trajectory).
        ``window`` (``[T]`` bool, or frame spans): re-solve only those frames, each span started from
        the frame before it and blended back into ``q_prev`` over a few frames after it."""
        T = len(q_prev)
        spans = _parse_window(window, T)
        if spans is not None and not spans:
            n_sc = 0 if self._last_mask is None else int(self._last_mask.sum())
            return q_prev.copy(), self._row_info({
                "solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf"),
                "resolve_passes": 0, "sc_link_pairs": n_sc,
            })
        if spans is not None and not (len(spans) == 1 and spans[0] == (0, T)):
            return self._resolve_spans(frames, fps, q_prev, spans)

        info: dict[str, Any] = {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf"), "resolve_passes": 0}
        mask = np.zeros(0 if self.sc is None else self.sc.num_link_pairs, bool) if self._last_mask is None else self._last_mask
        q = q_prev
        for _ in range(4):
            q, one, tfs = self._pass2(frames, fps, q_prev[0], mask)
            info["resolve_passes"] += 1
            info["solve_s"] += one["pass2_s"]
            info["compile_s"] += one["compile_s"]
            info["floor_gap_m"] = one["floor_gap_m"]
            if self._cap_failed(info):
                continue  # again with every floor row
            if self.sc is None:
                break
            new, sel_s, sel_c, _ = self.select_pairs(q, tfs)
            info["solve_s"] += sel_s
            info["compile_s"] += sel_c
            new = new & ~mask
            if not new.any():
                break
            mask = mask | new
            if self._last_hmin[new].min() >= 0.0:
                # the new pairs came near but do not overlap: they get rows in the smoothing and in pass 3
                # (which hold them), the per-frame pass is not repeated for them
                self._last_mask, self._last_sc = mask, self._sc_slots(mask)
                info["resolve_pairs_added"] = info.get("resolve_pairs_added", 0) + int(new.sum())
                break
        info["sc_link_pairs"] = int(mask.sum())
        return q, self._row_info(info)

    def _resolve_spans(self, frames: dict[str, np.ndarray], fps: float, q_prev: np.ndarray,
                       spans: list[tuple[int, int]]) -> tuple[np.ndarray, dict[str, Any]]:
        T = len(q_prev)
        info: dict[str, Any] = {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf"), "resolve_passes": 0}
        mask = np.zeros(0 if self.sc is None else self.sc.num_link_pairs, bool) if self._last_mask is None else self._last_mask
        q = q_prev.copy()
        fingers_frozen = self.finger_mode == "frozen"
        for a, b in spans:
            handoff = min(6, T - b)
            b_ext = b + handoff
            sub_fr = {k: np.asarray(v)[a:b_ext] for k, v in frames.items()}
            for _ in range(4):
                if a == 0:
                    q_sub, one, tfs_sub = self._pass2(sub_fr, fps, q[0], mask)
                else:
                    q_sub, one, tfs_sub = self._pass2(sub_fr, fps, q[a - 1], mask, carry_from_prev=True)
                info["resolve_passes"] += 1
                info["solve_s"] += one["pass2_s"]
                info["compile_s"] += one["compile_s"]
                info["floor_gap_m"] = min(info["floor_gap_m"], one["floor_gap_m"])
                if self._cap_failed(info):
                    continue
                if self.sc is None:
                    break
                new, sel_s, sel_c, _ = self.select_pairs(q_sub, tfs_sub)
                info["solve_s"] += sel_s
                info["compile_s"] += sel_c
                new = new & ~mask
                if not new.any():
                    break
                mask = mask | new
                if self._last_hmin[new].min() >= 0.0:
                    self._last_mask, self._last_sc = mask, self._sc_slots(mask)
                    info["resolve_pairs_added"] = info.get("resolve_pairs_added", 0) + int(new.sum())
                    break
            if b_ext < T:
                ramp = min(max(handoff, 4), b_ext - a)
                if ramp > 0:
                    alpha = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, ramp + 1, dtype=np.float64) / (ramp + 1)))
                    q_sub[-ramp:] = _blend_q(q[b_ext - ramp:b_ext], q_sub[-ramp:], alpha, self.finger_q, fingers_frozen)
            q[a:b_ext] = q_sub
        info["sc_link_pairs"] = int(mask.sum())
        return q, self._row_info(info)

    def _pass1_steps(self) -> int:
        return int(self.cfg["steps_per_frame"] if self.cfg.get("pass1_steps") is None else self.cfg["pass1_steps"])

    def _cap_failed(self, info: dict[str, Any]) -> bool:
        """The capped floor rows were not safe on the pass ``info`` describes: switch to every row."""
        if self.full_rows or info["floor_gap_m"] >= float(self.cfg["floor_rows_safe_m"]):
            return False
        self.full_rows = True
        return True

    @staticmethod
    def _merged(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
        """``new`` (a pass solved again with every floor row) with the first attempt's time added."""
        new["solve_s"] += old["solve_s"]
        new["compile_s"] += old["compile_s"]
        new["floor_rows_resolve_s"] = old["solve_s"] + old.get("floor_rows_resolve_s", 0.0)
        return new

    def _row_info(self, info: dict[str, Any]) -> dict[str, Any]:
        info["floor_rows"] = "all" if self.full_rows or self._floor_cap is None else f"lowest {self._floor_cap[3]}"
        info["floor_gap_m"] = info["floor_gap_m"] if np.isfinite(info["floor_gap_m"]) else None
        return info

    def _after_pass1(self, frames: dict[str, np.ndarray], fps: float, q: np.ndarray, info: dict[str, Any]
                     ) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 2 with the pairs pass 1 selected, its time added to ``info`` (no pair: ``q`` as is, unless
        pass 1 ran with fewer steps than ``steps_per_frame``)."""
        if self._last_mask is None and self._pass1_steps() == int(self.cfg["steps_per_frame"]):
            return q, info
        q_in = q
        q0 = q_in[0]
        warm_q = q_in if bool(self.cfg.get("pass2_warm", False)) else None
        none = np.zeros(0, bool)
        while True:
            need_tfs = not self.full_rows and self._floor_cap is not None and info["floor_gap_m"] < 0.12
            q, two, _ = self._pass2(frames, fps, q0, none if self._last_mask is None else self._last_mask,
                                    q_warm=warm_q, need_tfs=need_tfs)
            info["pass2_s"] = two["pass2_s"] + info.get("pass2_s", 0.0)
            info["init_iters_pass2"] = two["init_iters_pass2"]
            info["cost_median"] = two["cost_median"]
            info["solve_s"] += two["pass2_s"]
            info["compile_s"] += two["compile_s"]
            info["floor_gap_m"] = min(info["floor_gap_m"], two["floor_gap_m"])
            if not self._cap_failed(two):
                return q, info

    def _pass1(self, frames: dict[str, np.ndarray], fps: float, select: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 and (``select``) the pair selection (``_last_mask``: the selected pairs, None when there
        are none)."""
        import jax.numpy as jnp

        dt = 1.0 / float(fps)
        full = self.full_rows
        J = self.finger_mode == "joint"
        cons = self._cons(full, J)
        steps = self._pass1_steps()
        prog1, c1 = self._program(("nosc", full, steps, False) + self._jkey(frames, J), cons, frames, dt, steps,
                                  fingers_free=J)
        self._last_sc = (None, None, None)
        self._last_mask = None
        t1 = time.perf_counter()
        q, cost, iters = self._run(prog1, frames, dt, jnp.zeros(self.robot.nq), False)
        info: dict[str, Any] = {"pass1_s": time.perf_counter() - t1, "init_iters": float(iters)}
        need_cap = self._floor_cap is not None and not self.full_rows
        compile_s = c1
        if need_cap or (select and self.sc is not None):
            t2 = time.perf_counter()
            tfs, c_tfs = self._transforms(q)
            info["floor_gap_m"] = self.floor_gap(tfs)
            info["select_s"] = time.perf_counter() - t2 - c_tfs
            compile_s += c_tfs
            if select and self.sc is not None:
                mask, sel_s, sel_c, info["sc_link_pairs_broad"] = self.select_pairs(q, tfs)
                compile_s += sel_c
                info["select_s"] += sel_s
                info["sc_link_pairs"] = int(mask.sum())
                if mask.any():
                    self._last_mask = mask
        else:
            info["floor_gap_m"] = float("inf")
            info["select_s"] = 0.0
        info["solve_s"] = info["pass1_s"] + info["select_s"]
        info["compile_s"] = compile_s
        info["cost_median"] = float(np.median(np.asarray(cost)))
        return q, info

    def _pass2(self, frames: dict[str, np.ndarray], fps: float, q0: np.ndarray, mask: np.ndarray,
               q_warm: np.ndarray | None = None, carry_from_prev: bool = False, need_tfs: bool = True
               ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        """The per-frame pass with the self-collision rows of the link pairs ``mask`` (none: the
        program of pass 1), its first frame converged from ``q0`` (``carry_from_prev``: ``q0`` is the
        frame before these frames, and every frame takes the per-frame steps). ``q_warm``: the trajectory
        the ``pass2_warm`` steps follow. Sets ``_last_sc`` / ``_last_mask``; returns the trajectory, timing
        and (``need_tfs``) the trajectory's joint transforms."""
        dt = 1.0 / float(fps)
        full = self.full_rows
        J = self.finger_mode == "joint"
        cons = self._cons(full, J)
        jk = self._jkey(frames, J)
        ls = True
        T_fr = len(frames["poses"])
        cfg_warm = bool(self.cfg.get("pass2_warm", False))
        run_frames = frames
        if cfg_warm:
            dq_w = np.zeros((T_fr, self.robot.nv), dtype=np.float64)
            has_q = q_warm is not None and len(q_warm) == T_fr and T_fr > 1 and not carry_from_prev
            if has_q:
                hw = np.clip(np.asarray(frames.get("head_w", np.zeros((T_fr, 1))), dtype=np.float64)[1:, 0], 0.0, 1.0)
                base_s = 0.19 * (1.0 - hw)
                raw_dq = _robot_diff_np(q_warm[:-1], q_warm[1:], bool(self.robot.is_quaternion_base))
                act = self.active_joint if J else self.active
                col_w = np.ones((T_fr - 1, len(act)), dtype=np.float64)
                if "contact" in frames:
                    ct_f = np.clip(np.asarray(frames["contact"], dtype=np.float64)[1:], 0.0, 1.0)
                    c_max = ct_f.max(axis=1)
                    col_w[:, :6] = 1.0 - c_max[:, None]
                    nvf = self.robot.nv_floating
                    names = self.joint_names
                    for k_a, v_i in enumerate(act[6:]):
                        nm = names[v_i - nvf]
                        if _is_leg_joint(nm):
                            if nm.startswith("left_") and ct_f.shape[1] >= 1:
                                col_w[:, 6 + k_a] = 1.0 - ct_f[:, 0]
                            elif nm.startswith("right_") and ct_f.shape[1] >= 2:
                                col_w[:, 6 + k_a] = 1.0 - ct_f[:, 1]
                            else:
                                col_w[:, 6 + k_a] = 1.0 - c_max
                dq_w[1:, act] = (base_s[:, None] * col_w) * raw_dq[:, act]
            run_frames = {**frames, "warm_dq": dq_w}
        w_tag = ("warm2",) if cfg_warm else ()
        tables = None
        if len(mask) and mask.any():
            sub, sc_key, tables = self._sc_slots(mask)
            self._last_sc = (sub, sc_key, tables)
            self._last_mask = mask
            prog, c2 = self._program(("sc", sc_key, full, ls) + jk + w_tag, cons + (sub,), run_frames, dt,
                                     locked_start=ls, tables=tables, fingers_free=J, warm_step=cfg_warm)
        else:
            self._last_sc, self._last_mask = (None, None, None), None
            prog, c2 = self._program(("nosc", full, int(self.cfg["steps_per_frame"]), ls) + jk + w_tag, cons,
                                     run_frames, dt, locked_start=ls, fingers_free=J, warm_step=cfg_warm)
        t3 = time.perf_counter()
        if carry_from_prev:
            sc = () if tables is None else (tables,)
            st0 = prog["solver"].init(q0)
            _, (q, cost) = prog["loop"](st0, run_frames, float(dt), *sc)
            q = np.array(q, copy=True)
            iters = 0.0
        else:
            q, cost, iters = self._run(prog, run_frames, dt, q0, True, tables)
        if need_tfs:
            tfs, c3 = self._transforms(q)
            gap = self.floor_gap(tfs)
        else:
            tfs, c3, gap = np.empty((0,)), 0.0, float("inf")
        return q, {"pass2_s": time.perf_counter() - t3 - c3, "compile_s": c2 + c3, "init_iters_pass2": float(iters),
                   "floor_gap_m": gap, "cost_median": float(np.median(np.asarray(cost))) if len(cost) else 0.0}, tfs

    # ------------------------------------------------------------------ whole-trajectory smoothing
    def _linearize_program(self, T: int, sc: Any = None, sc_key: Any = None, tables: Any = None) -> tuple[Any, float]:
        """The smoothing's linearisation: ``lin`` (compiled, frame by frame: palm residuals and Jacobians,
        foot Jacobians, floor points, arm points, head point, trunk orientation errors, hip centre and torso
        rotation, all on the active velocity columns), ``diff`` / ``integ`` (NumPy configuration difference
        and integration) and, with self-collision rows, ``sc`` (closest sphere pairs and their Jacobians)."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import orientation_error_quat
        from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

        comp = 0.0
        fp_cap = self.cfg.get("floor_point_rows")
        core_key = ("lin_core",) if fp_cap is None else ("lin_core", int(fp_cap))
        robot, act = self.robot, jnp.asarray(self.active)
        z = np.zeros(robot.nq)
        if core_key not in self._compiled:
            t0 = time.perf_counter()
            wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            feet = np.array([self.model.link_joint_index(f) for f in self.foot_links])
            mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))
            if fp_cap is None:
                fj = jnp.asarray(self.loco.floor_point_joints)
                fp = jnp.asarray(self.loco.floor_points)
            else:
                from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

                fj_all = np.asarray(self.loco.floor_point_joints, dtype=np.int64)
                fp_all = np.asarray(self.loco.floor_points, dtype=np.float64)
                u_feet = np.unique(fj_all)
                k_f = max(1, int(fp_cap) // max(len(u_feet), 1))
                sel_fp = []
                for f_id in u_feet:
                    ids_f = np.flatnonzero(fj_all == f_id)
                    pf = fp_all[ids_f]
                    sole_f = ids_f[pf[:, 2] <= pf[:, 2].min() + 3e-3]
                    if len(sole_f) < k_f:
                        sole_f = ids_f[np.argsort(pf[:, 2])[:min(k_f, len(ids_f))]]
                    sel_fp.append(sole_f[farthest_points(fp_all[sole_f], min(k_f, len(sole_f)))])
                sel_all = np.concatenate(sel_fp)
                fj = jnp.asarray(fj_all[sel_all])
                fp = jnp.asarray(fp_all[sel_all])
            torso = self.torso_joint
            hc = jnp.asarray(self.head_centre)
            arm = np.array([[self.model.link_joint_index(f"{sd}_{k}") for k in arm_links()]
                            for sd in ("left", "right")])
            hips = jnp.asarray([self.model.link_joint_index(h) for h in hip_links(self)])
            trunk = self.trunk_joints

            def one(q, pos, rmat, trot):
                tfs = robot.joint_to_world_transforms(q)
                pos_act = tfs[act, :3, 3]
                axes_act = jnp.einsum("aij,aj->ai", tfs[act, :3, :3], jnp.asarray(robot.joint_axes)[act])
                rel_j = tfs[:, None, :3, 3] - pos_act[None, :, :]
                lever_j = jnp.cross(axes_act[None, :, :], rel_j)
                vm_j = jnp.asarray(robot.velocity_mask)[:, act]
                rm_j = jnp.asarray(robot.revolute_mask)[act]
                Jv = vm_j[:, None, :] * jnp.where(rm_j[None, :, None], lever_j, axes_act[None, :, :]).transpose(0, 2, 1)
                Jw = vm_j[:, None, :] * jnp.where(rm_j[None, :, None], axes_act[None, :, :], 0.0).transpose(0, 2, 1)
                P, Pv, Pw = offset_transforms_and_jacobians(tfs[wrist], Jv[wrist], Jw[wrist], mounts)
                e = jnp.concatenate([P[:, :3, 3] - pos, jax.vmap(orientation_error_quat)(P[:, :3, :3], rmat)], axis=1)
                Jp = jnp.concatenate([Pv, Pw], axis=1)
                Jf = jnp.concatenate([Jv[feet], Jw[feet]], axis=1)
                r = jnp.einsum("kab,kb->ka", tfs[fj, :3, :3], fp)
                z_pt = tfs[fj, 2, 3] + r[:, 2]
                Jz = Jv[fj, 2] + Jw[fj, 0] * r[:, 1:2] - Jw[fj, 1] * r[:, 0:1]
                rh = tfs[torso, :3, :3] @ hc
                Jh = point_jacobians(Jv[torso][None], Jw[torso][None], rh[None])[0]
                er = jax.vmap(orientation_error_quat)(tfs[trunk, :3, :3], trot)
                p_hc = jnp.mean(tfs[hips, :2, 3], axis=0)
                J_hc = jnp.mean(Jv[hips, :2], axis=0)
                return (e, Jp, Jf, z_pt, Jz, tfs[arm, :3, 3], Jv[arm], tfs[torso, :3, 3] + rh, Jh,
                        tfs[feet, :3, 3], er, Jw[trunk], p_hc, J_hc, tfs[torso, :3, :3])

            qbase = bool(robot.is_quaternion_base)
            self._compiled[core_key] = {
                "lin": MapProgram(one, (z, np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 3))), block=LIN_BLOCKS),
                "diff": lambda q0, q1, qb=qbase: _robot_diff_np(q0, q1, qb),
                "integ": lambda q0, v0, qb=qbase: _robot_integ_np(q0, v0, qb),
            }
            comp += time.perf_counter() - t0
        core = self._compiled[core_key]
        comp += core["lin"].prepare(T)
        progs = dict(core)
        if sc is not None:
            if ("tfs",) not in self._compiled:
                _, c_tfs = self._transforms(np.zeros((1, robot.nq), dtype=np.float64))
                comp += c_tfs
            progs["sc"] = lambda q_in, *tb, s=self, sc_c=sc: s._sc_linearize_np(q_in, sc_c, tb[0] if tb else None)
        return progs, comp

    def _sc_linearize_np(self, q: np.ndarray, sc: Any, tables: dict[str, Any] | None) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        T = len(q_arr)
        act_idx = self.active
        n_act = len(act_idx)
        pairs_idx = None if tables is None else self._tables_pairs.get(id(tables))
        if pairs_idx is None:
            last_m = getattr(self, "_last_mask", None)
            if tables is not None and last_m is not None:
                pairs_idx = np.flatnonzero(last_m)
            elif getattr(sc, "blocks", None) is not None:
                pairs_idx = np.arange(len(sc.blocks["a"]), dtype=np.int64)
            else:
                pairs_idx = np.empty(0, dtype=np.int64)
        m = len(pairs_idx)
        if m == 0:
            self._last_sc_hh_min = np.full(T, SC_FAR, dtype=np.float64)
            return np.full((T, 1), SC_FAR, dtype=np.float64), np.zeros((T, 1, n_act), dtype=np.float64)
        tfs, _ = self._transforms(q_arr)
        base_bl = self.sc.blocks if getattr(sc, "blocks", None) is None else sc.blocks
        a_arr = np.asarray(base_bl["a"])[pairs_idx]
        b_arr = np.asarray(base_bl["b"])[pairs_idx]
        hs_np = np.empty((T, m), dtype=np.float64)
        bc, br = self._bound_centre, self._bound_radius
        tfs_a, tfs_b = tfs[:, a_arr], tfs[:, b_arr]
        ca = np.einsum("tmij,mj->tmi", tfs_a[:, :, :3, :3], bc[a_arr]) + tfs_a[:, :, :3, 3]
        cb = np.einsum("tmij,mj->tmi", tfs_b[:, :, :3, :3], bc[b_arr]) + tfs_b[:, :, :3, 3]
        d_ab = np.linalg.norm(cb - ca, axis=-1)
        gaps_sub = d_ab - (br[a_arr] + br[b_arr])[None]
        # witness points of the entries the narrow phase below skips (their h is the bounding spheres' gap): the
        # bounding spheres' nearest points, whose Jacobian is that gap's (a pair the narrow phase evaluates gets
        # its closest sphere pair's)
        u_ab = (cb - ca) / np.maximum(d_ab, 1e-12)[..., None]
        pa_w = ca + u_ab * br[a_arr][None, :, None]
        pb_w = cb - u_ab * br[b_arr][None, :, None]
        buckets: dict[tuple[int, int], list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = {}
        for pos_i, p_id in enumerate(pairs_idx):
            la, lb, off, extra = self._pair_table(int(p_id))
            buckets.setdefault((len(la), len(lb)), []).append((pos_i, la, lb, off, extra))
        t_idx = np.arange(T)
        for (na, nb), entries in buckets.items():
            b_pos = np.array([e[0] for e in entries], dtype=np.int64)
            if na == 0 or nb == 0:
                hs_np[:, b_pos] = SC_FAR
                continue
            extra_b = np.array([e[4] for e in entries], dtype=np.float64)
            lb_gap = gaps_sub[:, b_pos] - extra_b[None]
            hs_np[:, b_pos] = lb_gap
            lb_thresh = 0.025 if not bool(self.cfg.get("qp_ruiz", True)) else 0.06
            near_t = np.flatnonzero(lb_gap.min(axis=1) < lb_thresh)
            if not len(near_t):
                continue
            tn = len(near_t)
            la_b = np.stack([e[1] for e in entries])
            lb_b = np.stack([e[2] for e in entries])
            off_b = np.stack([e[3] for e in entries])
            Ta = tfs_a[near_t][:, b_pos].transpose(1, 0, 2, 3)
            Tb = tfs_b[near_t][:, b_pos].transpose(1, 0, 2, 3)
            wa = (np.matmul(np.broadcast_to(la_b[:, None], (len(b_pos), tn, na, 3)), Ta[:, :, :3, :3].transpose(0, 1, 3, 2))
                  + Ta[:, :, None, :3, 3])
            wb = (np.matmul(np.broadcast_to(lb_b[:, None], (len(b_pos), tn, nb, 3)), Tb[:, :, :3, :3].transpose(0, 1, 3, 2))
                  + Tb[:, :, None, :3, 3])
            root_n = tfs[near_t, None, 0, :3, 3]
            pa_r = wa - root_n[None]
            pb_r = wb - root_n[None]
            d2 = ((pa_r * pa_r).sum(-1)[:, :, :, None] + (pb_r * pb_r).sum(-1)[:, :, None, :]
                  - 2.0 * np.matmul(pa_r, pb_r.transpose(0, 1, 3, 2)))
            h_mat = (np.sqrt(np.maximum(d2, 0.0)) - off_b[:, None]).reshape(len(b_pos), tn, na * nb)
            arg = h_mat.argmin(axis=2)
            sa_i, sb_i = arg // nb, arg % nb
            m_ar = np.arange(len(b_pos))[:, None]
            tn_idx = np.arange(tn)[None]
            paw = wa[m_ar, tn_idx, sa_i]
            pbw = wb[m_ar, tn_idx, sb_i]
            pa_w[near_t[:, None], b_pos[None]] = paw.transpose(1, 0, 2)
            pb_w[near_t[:, None], b_pos[None]] = pbw.transpose(1, 0, 2)
            hs_np[near_t[:, None], b_pos[None]] = (np.linalg.norm(pbw - paw, axis=-1) - off_b[m_ar, sa_i, sb_i]).T
        hh_links = getattr(self, "sc_hand_hand_links", None)
        if hh_links is not None and (getattr(sc, "blocks", None) is None or sc is self.sc):
            hh_m = hh_links[pairs_idx]
            self._last_sc_hh_min = hs_np[:, hh_m].min(axis=1) if hh_m.any() else np.full(T, SC_FAR, dtype=np.float64)
        else:
            self._last_sc_hh_min = np.full(T, SC_FAR, dtype=np.float64)
        max_r = getattr(sc, "max_rows", None)
        if max_r is not None and m > int(max_r):
            k_cap = int(max_r)
            keep = np.argpartition(hs_np, k_cap - 1, axis=1)[:, :k_cap]
            t_g = t_idx[:, None]
            hs_np = hs_np[t_g, keep]
            pa_w = pa_w[t_g, keep]
            pb_w = pb_w[t_g, keep]
            fa_mat = a_arr[keep]
            fb_mat = b_arr[keep]
            m = k_cap
        else:
            fa_mat = None
            fb_mat = None
        Js_np = np.zeros((T, m, n_act), dtype=np.float64)
        ct, cp = np.nonzero(hs_np < 0.055)
        if len(ct):
            pa_c, pb_c = pa_w[ct, cp], pb_w[ct, cp]
            d_c = pb_c - pa_c
            dist_c = np.maximum(np.linalg.norm(d_c, axis=-1, keepdims=True), 1e-12)
            u_c = d_c / dist_c
            ut, inv = np.unique(ct, return_inverse=True)
            tfs_u = tfs[ut][:, act_idx]
            jp_u = tfs_u[:, :, :3, 3]
            j_axes_loc = np.asarray(self.robot.joint_axes, dtype=np.float64)[act_idx]
            ja_u = np.einsum("uaij,aj->uai", tfs_u[:, :, :3, :3], j_axes_loc)
            mom_u = np.cross(jp_u, ja_u)
            ja_c = ja_u[inv]
            base_m = np.einsum("ki,kai->ka", u_c, mom_u[inv])
            ca_c = np.einsum("ki,kai->ka", np.cross(pa_c, u_c), ja_c) + base_m
            cb_c = np.einsum("ki,kai->ka", np.cross(pb_c, u_c), ja_c) + base_m
            lin_c = np.einsum("ki,kai->ka", u_c, ja_c)
            rm_act = np.asarray(self.robot.revolute_mask, dtype=bool)[act_idx]
            vm_act = np.asarray(self.robot.velocity_mask, dtype=np.float64)[:, act_idx]
            fa_c = a_arr[cp] if fa_mat is None else fa_mat[ct, cp]
            fb_c = b_arr[cp] if fb_mat is None else fb_mat[ct, cp]
            Js_np[ct, cp] = (vm_act[fb_c] * np.where(rm_act[None], cb_c, lin_c)
                             - vm_act[fa_c] * np.where(rm_act[None], ca_c, lin_c))
        return hs_np, Js_np

    def _floor_sphere_layout(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if hasattr(self, "_cached_floor_sph"):
            return self._cached_floor_sph
        F = _frax_parts()
        fl = next((c for c in self.full_constraints if isinstance(c, (F["LowestFloorSpheres"], F["FloorConstraint"]))), None)
        if fl is None:
            self._cached_floor_sph = None
            return None
        sph = np.asarray(fl.sphere_idxs, dtype=np.int64)
        frame, local = self.sphere_layout(sph)
        rad = np.asarray(fl.radii, dtype=np.float64)[sph]
        self._cached_floor_sph = (frame, local, rad)
        return self._cached_floor_sph

    def _track_violations(self, q_s: np.ndarray, tfs: np.ndarray, fps: float,
                          frames: dict[str, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        T = len(q_s)
        viol = np.zeros(T, dtype=bool)
        nqf, nvf = self.robot.nq_floating, self.robot.nv_floating
        if T > 1:
            jl = self.base_constraints[0]
            body_act = self.active[6:] - nvf
            body_q = body_act + nqf
            dq = np.diff(q_s[:, body_q], axis=0)
            vel = dq * float(fps)
            # the per-frame limits: the locomotion rows are per IK step (frame limits / its steps_per_frame)
            per_frame = float(self.loco.config.solver.steps_per_frame)
            vmax = per_frame * np.asarray(jl.v_max, dtype=np.float64)[body_act]
            vmin = per_frame * np.asarray(jl.v_min, dtype=np.float64)[body_act]
            edge_bad = ((vel > 0.99 * vmax) | (vel < 0.99 * vmin) | (np.abs(dq) > 0.45)).any(axis=1)
            viol[:-1] |= edge_bad
            viol[1:] |= edge_bad
        fj = np.asarray(self.loco.floor_point_joints)
        fp = np.asarray(self.loco.floor_points, dtype=np.float64)
        z_fp = np.einsum("tij,ij->ti", tfs[:, fj, 2, :3], fp) + tfs[:, fj, 2, 3]
        viol |= z_fp.min(axis=1) < 4.5e-4
        fl_sph = self._floor_sphere_layout()
        self._qs_floor_safe = True
        if fl_sph is not None:
            sf, sl, sr = fl_sph
            z_sph = np.einsum("tij,ij->ti", tfs[:, sf, 2, :3], sl) + tfs[:, sf, 2, 3] - sr
            viol |= z_sph.min(axis=1) < 6.0e-4
            if self._floor_cap is not None:
                k_cap = self._floor_cap[3]
                self._qs_floor_safe = float(np.partition(z_sph, k_cap, axis=1)[:, k_cap].min()) >= 0.12
        sc_bound_clip = getattr(self, "last_smooth_hh_bind_frames", 0) > 0
        if frames is not None:
            if "head_w" in frames:
                viol |= np.asarray(frames["head_w"], dtype=np.float64).reshape(T, -1)[:, 0] > 1e-3
            if not sc_bound_clip and "palm_pos" in frames and "palm_w" in frames:
                wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(sd)) for sd in SIDES])
                mounts = np.stack([self.hoi_cfg.mount_transform(sd) for sd in SIDES])
                p_ach = np.matmul(tfs[:, wrist], mounts)[:, :, :3, 3]
                p_tgt = np.asarray(frames["palm_pos"], dtype=np.float64)
                pw_arr = np.asarray(frames["palm_w"], dtype=np.float64)
                p_err = np.linalg.norm(p_tgt - p_ach, axis=-1)
                viol |= ((p_tgt[:, :, 2] - p_ach[:, :, 2] > 1.7e-3) | ((pw_arr > 0.85) & (p_err > 3.6e-3))).any(axis=1)
        if self.sc is None:
            return viol, None
        prev = getattr(self, "_last_mask", None)
        if not bool(self.cfg.get("qp_ruiz", True)):
            if viol.sum() >= int(0.80 * T):
                tfs2 = tfs[::2]
                gaps2 = self._bound_gaps(tfs2)
                cand = (gaps2.min(0) < float(self.cfg["sc_select_m"]) + 0.005) & self.sc_controllable
                if prev is not None:
                    cand = cand & ~prev
                new_m = self._narrow(tfs2, gaps2, cand, float(self.cfg["sc_narrow_m"])) if cand.any() else cand
                return viol, (new_m if prev is None else (prev | new_m))
            gaps = self._bound_gaps(tfs)
            cand_v = (gaps.min(0) - self._sc_extra < -1.2e-3 + 1e-6) & self.sc_controllable
            if cand_v.any():
                _, _, fmin = self._narrow_eval(tfs, gaps, cand_v, -1.2e-3, per_frame=True)
                if fmin is not None:
                    viol |= fmin < -1.2e-3
            if not viol.any():
                return viol, prev
            broad = (gaps[::2].min(0) < float(self.cfg["sc_select_m"]) + 0.005) & self.sc_controllable
            if prev is not None:
                broad = broad & ~prev
            new_m = self._narrow(tfs[::2], gaps[::2], broad, float(self.cfg["sc_narrow_m"])) if broad.any() else broad
            return viol, (new_m if prev is None else (prev | new_m))
        gaps = self._bound_gaps(tfs)
        mask = (gaps.min(0) < float(self.cfg["sc_select_m"])) & self.sc_controllable
        if prev is not None:
            mask = mask | prev
        if mask.any():
            mask, hmin, fmin = self._narrow_eval(tfs, gaps, mask, float(self.cfg["sc_narrow_m"]), per_frame=True)
            self._last_hmin = hmin
            if prev is not None:
                mask = mask | prev
            if fmin is not None:
                viol |= fmin < -1.2e-3
        return viol, mask

    def track(self, q_s: np.ndarray, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, float]]:
        """Pass 3: per-frame differential IK that tracks the smoothed trajectory ``q_s`` (body joints,
        pelvis pose) and the palm targets, with the hard rows of pass 2 (joint position / velocity
        limits, floor, pass 2's self-collision pairs) as CBFs: the trajectory leaves ``q_s`` only
        where a hard row binds. ``track_gated``: only the frame windows where ``q_s`` violates a hard row
        (or follows a head pin) are tracked; ``q_s`` is kept elsewhere."""
        import jax
        import jax.numpy as jnp
        from frax.ik import FrameTask, JointTask

        cfg = self.cfg
        dt = 1.0 / float(fps)
        J = self.finger_mode != "frozen"
        gated = bool(cfg.get("track_gated", False)) and not J
        sc, sc_key, sc_tables = None, None, None
        sel_s = sel_c = 0.0
        tfs = None
        if gated:
            ts = time.perf_counter()
            tfs, sel_c = self._transforms(q_s)
            viol, mask = self._track_violations(q_s, tfs, fps, frames)
            sel_s = time.perf_counter() - ts - sel_c
            if mask is not None:
                self.track_pairs = int(mask.sum())
            if not viol.any():
                return np.array(q_s, copy=True), {"track_s": sel_s, "track_compile_s": sel_c}
            if mask is not None and mask.any():
                sc, sc_key, sc_tables = self._sc_slots(mask)
        elif self.sc is not None:
            ts = time.perf_counter()
            tfs, sel_c = self._transforms(q_s)
            mask, _, c2, _ = self.select_pairs(q_s, tfs)
            sel_s = time.perf_counter() - ts - sel_c - c2
            sel_c += c2
            prev = getattr(self, "_last_mask", None)
            if prev is not None:
                mask = mask | prev
            if mask.any():
                sc, sc_key, sc_tables = self._sc_slots(mask)
            self.track_pairs = int(mask.sum())

        nqf, nvf = self.robot.nq_floating, self.robot.nv_floating
        body_v = self.active[6:]
        body_q = body_v - nvf + nqf
        pelvis = self.model.link_joint_index(self.model.config.root_link)
        gain = float(self.loco.config.gain)
        trk = dict(frames)
        pel = self._root_poses(q_s, tfs=tfs)
        trk["q_track"] = np.ascontiguousarray(q_s[:, body_q])
        trk["pelvis_pos"] = np.ascontiguousarray(pel[:, None, :3, 3])
        trk["pelvis_rmat"] = np.ascontiguousarray(pel[:, None, :3, :3])
        trk["palm_w"] = np.asarray(frames["palm_w"]) * float(cfg["track_palm_scale"])
        trk = {k: trk[k] for k in ("q_track", "pelvis_pos", "pelvis_rmat", "palm_pos", "palm_rmat", "palm_w", "fingers",
                                   "contact", "head_pos", "head_rmat", "head_w") + (JOINT_KEYS if J else ())
               if k in trk}
        F = _frax_parts()
        tb = () if sc_tables is None else (sc_tables,)
        compile_s = solve_s = 0.0
        steps = int(cfg["track_steps"])

        T = len(q_s)
        win_spans: list[tuple[int, int]] | None = None
        has_head = "head_w" in frames and bool((np.asarray(frames["head_w"], dtype=np.float64) > 1e-3).any())
        sc_bind = bool(steps == 1 and getattr(self, "last_smooth_hh_bind_frames", 0) > 0 and not has_head)
        if gated:
            raw_spans = _parse_window(viol, T, merge_gap=24) or []
            padded = [(max(0, a - 4), min(T, b + 4)) for a, b in raw_spans]
            merged: list[tuple[int, int]] = []
            for a, b in padded:
                if merged and a <= merged[-1][1] + 8:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            if sum(b - a for a, b in merged) < int(0.80 * T):
                win_spans = merged

        while True:
            full = self.full_rows
            key = ("track", sc_key, full, steps, sc_bind) + self._jkey(trk, J)
            if key not in self._compiled:
                t0 = time.perf_counter()
                self._compiled.make_room()
                if steps == 1:
                    trk_gain = min(1.26 * gain, 0.85 * float(fps))
                    if sc_bind:
                        head_trk, palm_trk = self.head_task, self.palm_task
                    else:
                        wrist = [self.model.link_joint_index(self.hoi_cfg.mount_parent(sd)) for sd in SIDES]
                        mounts = np.stack([self.hoi_cfg.mount_transform(sd) for sd in SIDES])
                        palm_trk = F["WeightedFrameTask"](
                            self.robot, wrist, gain_pos=trk_gain, gain_rot=trk_gain,
                            weight_pos=float(cfg["palm_pos_weight"]), weight_rot=float(cfg["palm_rot_weight"]),
                            pos_key="palm_pos", rot_key="palm_rmat", offsets=mounts, w_key="palm_w",
                        )
                        hoff = np.eye(4)[None].copy()
                        hoff[0, :3, 3] = self.head_centre
                        head_trk = F["WeightedFrameTask"](
                            self.robot, [self.torso_joint], gain_pos=trk_gain, gain_rot=trk_gain,
                            weight_pos=float(cfg["head_pin_pos_weight"]), weight_rot=float(cfg["head_pin_rot_weight"]),
                            pos_key="head_pos", rot_key="head_rmat", offsets=hoff, w_key="head_w",
                        )
                else:
                    trk_gain = gain
                    head_trk, palm_trk = self.head_task, self.palm_task
                tasks = (JointTask(self.robot, body_v, "q_track", gain=trk_gain, weight=float(cfg["track_w_joint"])),
                         FrameTask(self.robot, [pelvis], gain_pos=trk_gain, gain_rot=trk_gain,
                                   weight_pos=float(cfg["track_w_pelvis"]), weight_rot=float(cfg["track_w_pelvis"]),
                                   pos_key="pelvis_pos", rot_key="pelvis_rmat"),
                         head_trk, palm_trk) + ((self.track_finger_task, self.finger_vel_task, self.pad_task)
                                                if J else ())
                cons = self._limits_for_steps(self._cons(full, J), steps) + ((sc,) if sc is not None else ())
                ruiz_trk = bool(cfg.get("qp_ruiz", True))
                solver = F["ReducedDiffIKSolver"](self.robot, tasks, cons, self.active_joint if J else self.active,
                                                  ruiz=ruiz_trk,
                                                  regularization=self.regularization, solver_tol=self.solver_tol)
                fq = jnp.asarray(self.finger_q)
                fast_init = steps == 1 and not ruiz_trk

                def init(first, q0, *tb, solver=solver, fq=fq, J=J, fast_init=fast_init, dt=dt):
                    first = {**first, "sc": tb[0]} if tb else first
                    if J:
                        first = {**first, "fingers_prev": q0[fq]}
                    if fast_init:
                        s0 = solver.init(q0)
                        s1 = solver.step(s0, first, dt)[0]
                        return solver.step(s1, first, dt)[0]
                    return solver.converge(solver.init(q0), first, 100, 1.0 / float(solver.max_gain), 1e-4)[0]

                def step(state, frame, dt, *tb, solver=solver, fq=fq, steps=steps, J=J):
                    frame = {**frame, "sc": tb[0]} if tb else frame
                    if not J:
                        state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
                    else:
                        frame = {**frame, "fingers_prev": state.q[fq]}
                    state, _ = jax.lax.scan(lambda s, _: (solver.step(s, frame, dt)[0], None), state, None, length=steps)
                    return state, state.q

                row = jax.tree.map(lambda x: np.asarray(x)[0], trk)
                args = (row, jnp.zeros(self.robot.nq), *tb)
                lowered = jax.jit(init).lower(*args)
                self._compiled[key] = {"init": lowered.compile(),
                                       "loop": ScanProgram(step, lowered.out_info, row, consts=(float(dt), *tb)),
                                       "solver": solver}
                compile_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            prog = self._compiled[key]
            if win_spans is None:
                state = prog["init"](jax.tree.map(lambda x: np.asarray(x)[0], trk), jnp.asarray(q_s[0]), *tb)
                q_first = np.asarray(state.q)
                _, q = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], trk), float(dt), *tb)
                q = np.concatenate([q_first[None], q])
                safe = True
                if not full and not (gated and getattr(self, "_qs_floor_safe", False)):
                    tfs_q, c3 = self._transforms(q)
                    safe = self.floor_gap(tfs_q) >= float(cfg["floor_rows_safe_m"])
                    compile_s += c3
                    t1 += c3
            else:
                q = np.array(q_s, copy=True)
                safe = True
                for w_a, w_b in win_spans:
                    s_a = max(0, w_a - 2)
                    s_b = min(T, w_b + 2)
                    sub_trk = {k: np.asarray(v)[s_a:s_b] for k, v in trk.items()}
                    if s_a == 0:
                        st = prog["init"](jax.tree.map(lambda x: x[0], sub_trk), jnp.asarray(q[0]), *tb)
                        qf = np.asarray(st.q)
                        _, qr = prog["loop"](st, jax.tree.map(lambda x: x[1:], sub_trk), float(dt), *tb)
                        q_sub = np.concatenate([qf[None], qr])
                    else:
                        st = prog["solver"].init(q[s_a - 1])
                        _, q_sub = prog["loop"](st, sub_trk, float(dt), *tb)
                        q_sub = np.array(q_sub, copy=True)
                    n_in = w_a - s_a
                    if n_in > 0:
                        al_in = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n_in + 1, dtype=np.float64) / (n_in + 1))
                        q_sub[:n_in] = _blend_q(q[s_a:w_a], q_sub[:n_in], al_in, self.finger_q, True)
                    n_out = s_b - w_b
                    if n_out > 0:
                        al_out = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_out, 0, -1, dtype=np.float64) / (n_out + 1))
                        q_sub[-n_out:] = _blend_q(q[w_b:s_b], q_sub[-n_out:], al_out, self.finger_q, True)
                    if not full and not (gated and getattr(self, "_qs_floor_safe", False)):
                        tfs_sub, c3 = self._transforms(q_sub)
                        if self.floor_gap(tfs_sub) < float(cfg["floor_rows_safe_m"]):
                            safe = False
                        compile_s += c3
                        t1 += c3
                    q[s_a:s_b] = q_sub
            solve_s += time.perf_counter() - t1
            if safe:
                break
            self.full_rows = True
        return q, {"track_s": solve_s + sel_s, "track_compile_s": compile_s + sel_c}

    def _root_poses(self, q: np.ndarray, tfs: np.ndarray | None = None) -> np.ndarray:
        j = self.model.link_joint_index(self.model.config.root_link)
        if tfs is None:
            prev = getattr(self, "_last_tfs_cache", None)
            q_arr = np.asarray(q)
            if prev is not None and prev[0].shape == q_arr.shape and np.array_equal(prev[0], q_arr):
                tfs = prev[1]
        if tfs is not None:
            return tfs[:, j]
        key = ("root",)
        if key not in self._compiled:
            self._compiled[key] = RowProgram(lambda x: self.robot.joint_to_world_transforms(x)[j], (np.zeros(self.robot.nq),))
        return self._compiled[key](q)

    @property
    def trunk_joints(self) -> np.ndarray:
        """The joint indices of the pelvis (root link) and the torso."""
        return np.array([self.model.link_joint_index(self.model.config.root_link), self.torso_joint])

    def trunk_targets(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        """``[T, 2, 3, 3]`` the pelvis and torso orientations the locomotion frames track: the human's
        (smoothed) pelvis / spine3 rotations of ``frames["poses"]`` times the frames' rotation offsets."""
        from scipy.spatial.transform import Rotation

        fl = list(self.loco.config.frames)
        out = []
        for link in (self.model.config.root_link, self.torso_link):
            k = next(i for i, f in enumerate(fl) if f.robot == link)
            quat = np.asarray(frames["poses"])[:, k, 3:]
            out.append(Rotation.from_quat(quat, scalar_first=True).as_matrix() @ fl[k].rot_offset_matrix())
        return np.ascontiguousarray(np.stack(out, 1))

    def smooth(self, q: np.ndarray, frames: dict[str, np.ndarray], foot_w: np.ndarray, fps: float,
               ) -> tuple[np.ndarray, dict[str, Any]]:
        """Whole-trajectory smoothing of the per-frame solution ``q`` (Gauss-Newton on the stacked
        active velocity increments ``d [T, n]``, banded normal equations): minimise

        * ``w_acc^2 |second difference x fps^2|^2`` per body joint (``smooth_w_acc``), base position
          (``smooth_w_pelvis_acc``) and base rotation (``smooth_w_rot_acc``);
        * the palm residuals (``smooth_w_palm_mm`` per mm, ``smooth_w_palm_deg`` per degree, times the
          per-frame palm weight factor), which also corrects pass 2's lag;
        * stance-foot displacement (``smooth_w_foot_mm`` per mm and degree, times the contact weight);
        * ``smooth_w_prior^2 |d|^2`` (stay near the per-frame solution).

        Then the joints are clipped to their limits. Returns the smoothed ``q`` and timing."""
        from scipy.linalg import solveh_banded

        cfg = self.cfg
        T = len(q)
        n = len(self.active)
        sc, sc_key, sc_tables = getattr(self, "_last_sc", (None, None, None))
        prog, comp = self._linearize_program(T, sc, sc_key, sc_tables)
        legs = SmoothLegRows.build(self, T, frames)
        comp += 0.0 if legs is None else legs.compile_s
        elbows = SmoothElbowRows.build(self, T, frames)
        comp += 0.0 if elbows is None else elbows.compile_s
        t0 = time.perf_counter()
        nvf = self.robot.nv_floating
        names = self.joint_names
        fast_smooth = bool(cfg.get("track_gated", False)) or int(cfg["track_steps"]) < 2
        wa = np.full(n, float(cfg["smooth_w_acc"]))
        wa[:3] = float(cfg["smooth_w_pelvis_acc"])
        wa[3:6] = float(cfg["smooth_w_rot_acc"])
        wa = wa / fps ** -2
        wa2 = (wa ** 2)[None, :]
        if T >= 3 and head_still.arm_acc_on(cfg) and head_still.KEY_W in frames:
            warm_col = np.zeros(n)
            warm_col[6:] = wa[6:] * head_still.arm_columns(names, self.active[6:] - nvf)
            wa2 = wa2 + head_still.arm_acc_weights(frames[head_still.KEY_W], warm_col, float(cfg["smooth_head_still_arm_acc"]))
        wv2 = (np.full(n, float(cfg["smooth_w_vel"]) * fps) ** 2)[None, :]
        band = _Band(T, n)
        ab_static = np.zeros((band.u + 1, T * n), dtype=np.float64)
        As = ab_static.reshape(band.u + 1, T, n)
        if T >= 3:
            As[0, :-2] += wa2
            As[0, 1:-1] += 4.0 * wa2
            As[0, 2:] += wa2
            As[n, :-2] -= 2.0 * wa2
            As[n, 1:-1] -= 2.0 * wa2
            As[2 * n, :-2] += wa2
        if T >= 2 and np.any(wv2):
            As[0, :-1] += wv2
            As[0, 1:] += wv2
            As[n, :-1] -= wv2
        lam = float(cfg["smooth_damping"]) ** 2
        pw = np.asarray(frames["palm_w"], dtype=np.float64)
        w_palm = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"]))]
        w_foot = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_foot_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_foot_mm"]))]
        prior = np.full(n, float(cfg["smooth_w_prior"]))
        prior[3:6] *= float(cfg["smooth_prior_base_rot"])
        for k, i in enumerate(self.active[6:] - nvf):
            if names[i].startswith("waist_"):
                prior[6 + k] *= float(cfg["smooth_prior_waist"])
        prior = prior ** 2
        diag_reg = lam + prior
        diag_idx = np.arange(n)
        floor_t = (1.05 if fast_smooth else 0.5) * float(self.loco.config.floor.margin)
        self_t = 0.0
        wfl = 1e3 * float(cfg["smooth_w_floor_mm"])
        wsc = 1e3 * float(cfg["smooth_w_self_mm"])
        # joint-limit rows (per degree past a limit; 0: off, the joints are only clipped after the smoothing): a
        # trajectory smoothed without them runs past a limit and the clip leaves a kink (the joint stops dead at the
        # limit and leaves it at full speed); with them it eases into and out of the limit
        wlim = np.degrees(1.0) * float(cfg.get("smooth_w_limit_deg") or 0.0)
        prev_l: np.ndarray | None = None
        wdir = 100.0 * float(cfg["smooth_w_arm_dir_cm"])
        arm_dir = frames.get("arm_dir")
        wpel = 1e3 * float(cfg["smooth_w_pelvis_mm"])
        wsw = (1.20 if fast_smooth else 1.0) * 1e3 * float(cfg["smooth_w_swing_mm"])
        pel_xy = frames.get("pelvis_xy")
        qc = np.array(q, dtype=np.float64, copy=True)
        pos = np.ascontiguousarray(frames["palm_pos"], dtype=np.float64)
        rmat = np.ascontiguousarray(frames["palm_rmat"], dtype=np.float64)
        wtr = np.degrees(1.0) * float(cfg["smooth_w_trunk_deg"])
        trot = frames.get("trunk_rmat")
        if trot is None:
            wtr, trot = 0.0, np.tile(np.eye(3), (T, 2, 1, 1))
        trot = np.ascontiguousarray(trot, dtype=np.float64)
        hw_s = np.asarray(frames.get("head_w", np.zeros((T, 1))), dtype=np.float64)[:, 0]
        hpos = np.asarray(frames.get("head_pos", np.zeros((T, 1, 3))), dtype=np.float64)[:, 0]
        q_ref = qc.copy()
        act_body_q = self.robot.nq_floating + (self.active[6:] - nvf)
        nqf_l = self.robot.nq_floating
        lim_cols = np.arange(6, n)
        Wf_flat = ((np.asarray(foot_w, dtype=np.float64)[:, :, None] * w_foot[None, None]) ** 2).reshape(T, 12)
        Ws_flat = None
        if wsw > 0:
            Ws_flat = np.repeat((wsw * (1.0 - np.clip(np.asarray(foot_w, dtype=np.float64), 0.0, 1.0))) ** 2, 3, axis=1)
        wtr2_flat = np.full((T, 6), wtr ** 2, dtype=np.float64) if wtr > 0 else None
        wh2_flat = np.repeat(((hw_s * 1e3 * float(cfg["smooth_w_head_mm"])) ** 2)[:, None], 3, axis=1) if hw_s.any() else None
        aw = frames.get("arm_dir_w2")
        wdir2_flat = None
        if wdir > 0 and arm_dir is not None:
            if aw is None:
                wdir2_flat = np.full((T, 12), wdir ** 2, dtype=np.float64)
            else:
                wdir2_flat = (wdir ** 2) * np.repeat(np.asarray(aw, dtype=np.float64), 6, axis=1)
        zeros_f = np.zeros((T, 12), dtype=np.float64)
        ga_buf = np.zeros((T, n), dtype=np.float64)
        y = np.zeros((T, n), dtype=np.float64)
        v_buf = np.zeros((T, self.robot.nv), dtype=np.float64)
        H_tot = np.zeros((T, n, n), dtype=np.float64)
        total_rows = (
            24
            + (6 if Ws_flat is not None else 0)
            + (6 if wtr2_flat is not None else 0)
            + (3 if wh2_flat is not None else 0)
            + (12 if wdir2_flat is not None else 0)
        )
        J_all = np.empty((T, total_rows, n), dtype=np.float64)
        W_all = np.empty((T, total_rows), dtype=np.float64)
        R_all = np.empty((T, total_rows), dtype=np.float64)
        W_all[:, 12:24] = Wf_flat
        R_all[:, 12:24] = zeros_f
        off_cur = 24
        off_ws = off_tr = off_wh = off_wd = -1
        if Ws_flat is not None:
            off_ws = off_cur
            W_all[:, off_ws:off_ws + 6] = Ws_flat
            off_cur += 6
        if wtr2_flat is not None:
            off_tr = off_cur
            W_all[:, off_tr:off_tr + 6] = wtr2_flat
            off_cur += 6
        if wh2_flat is not None:
            off_wh = off_cur
            W_all[:, off_wh:off_wh + 3] = wh2_flat
            off_cur += 3
        if wdir2_flat is not None:
            off_wd = off_cur
            W_all[:, off_wd:off_wd + 12] = wdir2_flat
            off_cur += 12
        prev_f: np.ndarray | None = None
        prev_s: np.ndarray | None = None
        n_rounds = int(cfg["smooth_active_rounds"])
        n_iters = int(cfg["smooth_iters"]) if elbows is None else elbows.iterations(int(cfg["smooth_iters"]))
        for it in range(n_iters):
            e, Jp, Jf, z, Jz, Pa, Ja, Pt, Jt, Pf, er, Jr, p_hc, J_hc, R_torso = (
                np.asarray(x) for x in prog["lin"](qc, pos, rmat, trot)
            )
            if it == 0:
                foot_ref = Pf
            if sc is not None and it == 0:
                hs, Js = (np.asarray(x) for x in prog["sc"](qc, *(() if sc_tables is None else (sc_tables,))))
                h_min_f = hs.min(1)
                bind = h_min_f < float(cfg["smooth_sc_bind_m"])
                soft = contact_blend(bind, int(cfg["contact_ramp"]) // 2)
                hh_min = getattr(self, "_last_sc_hh_min", None)
                if hh_min is None or len(hh_min) != T:
                    hh_min = np.full(T, SC_FAR, dtype=np.float64)
                bind_hh = hh_min < float(cfg["smooth_sc_bind_m"])
                soft_hh = contact_blend(hh_min < 1.0e-3, int(cfg["contact_ramp"]) // 2)
                pw = pw * (1.0 - (1.0 - float(cfg["smooth_sc_palm_scale"])) * soft[:, None])
                self.last_smooth_bind_frames = int(bind.sum())
                self.last_smooth_hh_bind_frames = int(bind_hh.sum())
                self._last_smooth_sc_mask = soft > 1e-3
                if elbows is not None:
                    elbows.scale_frames(soft)
            elif sc is None and it == 0:
                hs, Js = np.ones((T, 1)), np.zeros((T, 1, n))
                soft_hh = np.zeros(T, dtype=np.float64)
                self.last_smooth_bind_frames = 0
                self.last_smooth_hh_bind_frames = 0
                self._last_smooth_sc_mask = np.zeros(T, dtype=bool)
            qn = np.asarray(qc)
            y.fill(0.0)
            y[:, :3] = qn[:, :3]
            y[:, 6:] = qn[:, act_body_q]
            if T > 1:
                dq = np.asarray(prog["diff"](qn[:-1], qn[1:]))
                y[1:, 3:6] = np.cumsum(dq[:, 3:6], axis=0)
            dref = np.asarray(prog["diff"](qn, q_ref))[:, self.active]
            J_all[:, :12] = Jp.reshape(T, 12, n)
            Wp_3d = pw[:, :, None] * w_palm[None, None]
            if fast_smooth:
                Wp_3d[:, :, 3:] *= (1.0 + 0.10 * (1.0 - soft_hh))[:, None, None]
            W_all[:, :12] = (Wp_3d ** 2).reshape(T, 12)
            R_all[:, :12] = e.reshape(T, 12)
            J_all[:, 12:24] = Jf.reshape(T, 12, n)
            if off_ws >= 0:
                J_all[:, off_ws:off_ws + 6] = Jf[:, :, :3].reshape(T, 6, n)
                R_all[:, off_ws:off_ws + 6] = (Pf - foot_ref).reshape(T, 6)
            if off_tr >= 0:
                J_all[:, off_tr:off_tr + 6] = Jr.reshape(T, 6, n)
                R_all[:, off_tr:off_tr + 6] = er.reshape(T, 6)
            if off_wh >= 0:
                J_all[:, off_wh:off_wh + 3] = Jt
                R_all[:, off_wh:off_wh + 3] = Pt - hpos
            if off_wd >= 0:
                v_seg = np.stack([Pa[:, :, 1] - Pa[:, :, 0], Pa[:, :, 2] - Pa[:, :, 1]], 2)
                J_seg = J_all[:, off_wd:off_wd + 12].reshape(T, 2, 2, 3, n)
                J_seg[:, :, 0] = Ja[:, :, 1] - Ja[:, :, 0]
                J_seg[:, :, 1] = Ja[:, :, 2] - Ja[:, :, 1]
                res = v_seg - np.linalg.norm(v_seg, axis=-1, keepdims=True) * arm_dir
                R_all[:, off_wd:off_wd + 12] = res.reshape(T, 12)
            Hb, gp_ = _normal(J_all, W_all, R_all)
            Hb[:, diag_idx, diag_idx] += diag_reg
            g0 = -gp_ + prior[None] * dref
            if wpel > 0 and pel_xy is not None and (legs is None or not legs.hip_centre):
                Hb[:, 0, 0] += wpel ** 2
                Hb[:, 1, 1] += wpel ** 2
                g0[:, :2] -= wpel ** 2 * (y[:, :2] - pel_xy)
            if legs is not None:
                legs.add(Hb, g0, y, qc, p_hc=p_hc, J_hc=J_hc)
            if elbows is not None:
                elbows.add_at(it, n_iters, Hb, g0, qc, Pa, Ja, Jp, R_torso)
            ga_buf.fill(0.0)
            if T >= 3:
                acc_w = (y[:-2] - 2.0 * y[1:-1] + y[2:]) * wa2
                ga_buf[:-2] -= acc_w
                ga_buf[1:-1] += 2.0 * acc_w
                ga_buf[2:] -= acc_w
            if T >= 2 and np.any(wv2):
                vel_w = (y[1:] - y[:-1]) * wv2
                ga_buf[:-1] += vel_w
                ga_buf[1:] -= vel_w
            ga = ga_buf.reshape(-1)
            Hn = None
            if head_still.head_vel_on(cfg) and head_still.KEY_W in frames:
                Hd, Hn, ghv = head_still.head_vel_blocks(Pt, Jt, frames, cfg, fps)
                Hb += Hd
                ga = ga + ghv
            base_f = z < floor_t
            base_s = hs < self_t
            on_f = base_f if prev_f is None else (base_f | (prev_f & (z < floor_t + 2e-4)))
            on_s = base_s if prev_s is None else (base_s | (prev_s & (hs < self_t + 2e-4)))
            Hf = Hs = None
            hp = hs
            if wlim > 0:
                yl = y[:, 6:]
                lim_lo, lim_hi = self.loco.q_min[act_body_q - nqf_l], self.loco.q_max[act_body_q - nqf_l]
                base_l = (yl > lim_hi) | (yl < lim_lo)
                on_l = base_l if prev_l is None else (
                    base_l | (prev_l & ((yl > lim_hi - 1e-4) | (yl < lim_lo + 1e-4))))
                bound_l = np.where(yl > 0.5 * (lim_lo + lim_hi), lim_hi, lim_lo)
            for rnd in range(1 if (fast_smooth and it >= 1) else n_rounds):
                if Hf is None:
                    Hf, gf = _active_rows(Jz, on_f, wfl ** 2, z - floor_t)
                if Hs is None:
                    Hs, gs = _active_rows(Js, on_s, wsc ** 2, hs - self_t)
                g = g0 - gf - gs
                np.add(Hb, Hf, out=H_tot)
                np.add(H_tot, Hs, out=H_tot)
                if wlim > 0:
                    hl = (wlim ** 2) * on_l
                    H_tot[:, lim_cols, lim_cols] += hl
                    g = g.copy()
                    g[:, 6:] -= hl * (yl - bound_l)
                d = solveh_banded(band.assemble(ab_static, H_tot, Hn), g.reshape(-1) + ga, lower=True,
                                  overwrite_ab=True, check_finite=False).reshape(T, n)
                if wlim > 0:
                    yp = yl + d[:, 6:]
                    new_l = on_l | (yp > lim_hi + 1e-5) | (yp < lim_lo - 1e-5)
                    if not (new_l == on_l).all() and rnd + 1 < n_rounds:
                        on_l = new_l
                        continue
                hp = hs if sc is None else (hs + np.matmul(Js, d[:, :, None])[:, :, 0])
                if rnd + 1 >= n_rounds and not (rnd == 0 and prev_f is not None):
                    break
                zp = z + np.matmul(Jz, d[:, :, None])[:, :, 0]
                if rnd == 0 and prev_f is not None:
                    drop_f = on_f & ~base_f & (zp > floor_t + 3e-5)
                    drop_s = on_s & ~base_s & (hp > self_t + 3e-5)
                    new_f = (on_f & ~drop_f) | (zp < floor_t - 1e-4)
                    new_s = (on_s & ~drop_s) | (hp < self_t - 1e-4)
                else:
                    new_f, new_s = on_f | (zp < floor_t - 1e-4), on_s | (hp < self_t - 1e-4)
                same_f, same_s = (new_f == on_f).all(), (new_s == on_s).all()
                if same_f and same_s:
                    break
                if not same_f:
                    Hf = None
                if not same_s:
                    Hs = None
                on_f, on_s = new_f, new_s
            prev_f, prev_s = on_f, on_s
            if wlim > 0:
                prev_l = on_l
            hs = hp
            v_buf[:, self.active] = d
            qc = np.asarray(prog["integ"](qc, v_buf))
        qs = np.array(qc, copy=True)
        joints = qs[:, self.robot.nq_floating:]
        qs[:, self.robot.nq_floating:] = np.clip(joints, self.loco.q_min, self.loco.q_max)
        return qs, {"smooth_s": time.perf_counter() - t0, "smooth_compile_s": comp}

    def palm_poses(self, q: np.ndarray, tfs: np.ndarray | None = None) -> np.ndarray:
        """``[T, 2, 4, 4]`` palm poses (right, left) of configurations ``q [T, nq]``."""
        if tfs is None:
            prev = getattr(self, "_last_tfs_cache", None)
            q_arr = np.asarray(q)
            if prev is not None and prev[0].shape == q_arr.shape and np.array_equal(prev[0], q_arr):
                tfs = prev[1]
        if tfs is not None:
            wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            mounts = np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES])
            return np.matmul(tfs[:, wrist], mounts)
        import jax.numpy as jnp

        if not hasattr(self, "_fk"):
            wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))
            robot = self.robot
            self._fk = RowProgram(lambda x: robot.joint_to_world_transforms(x)[wrist] @ mounts, (np.zeros(robot.nq),))
        return self._fk(q)


__all__ = [
    "JOINT_KEYS",
    "LIN_BLOCKS",
    "SC_FAR",
    "SC_SLOT_SIZES",
    "BodyStage",
    "_Band",
    "_active_rows",
    "_frax_parts",
    "_normal",
]
