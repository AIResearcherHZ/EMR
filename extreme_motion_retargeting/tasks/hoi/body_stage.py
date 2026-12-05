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
from extreme_motion_retargeting.tasks.hoi.leg_rows import SmoothLegRows
from extreme_motion_retargeting.tasks.hoi.object_stage import contact_blend
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

# Block sizes of the smoothing's per-frame loops (linearisation, self-collision rows): their outputs are
# large (60 kB per frame), so a clip takes the smallest block that holds it (solvers/block_programs.py).
LIN_BLOCKS = (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024)

# Slot counts of the selected self-collision link pairs (BodyStage._sc_slots), per block size. Steps of about
# 1/8: an unused slot still costs its block of sphere distances in every IK step.
SC_SLOT_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192,
                 224, 256, 320, 384, 448, 512)
SC_FAR = 1.0e3  # h (m) of an unused slot's row
# frame keys of the free-finger rows (finger_mode "joint" / "track")
JOINT_KEYS = ("fingers_track", "pad_frame", "pad_local", "pad_target", "pad_w", "obj_planes")


def _frax_parts():
    """frax subclasses (built on first use so that importing this module does not import JAX)."""
    global _FRAX
    if "_FRAX" in globals():
        return _FRAX
    import elastiqp
    import jax
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FloorConstraint, FrameTask, JointLimits
    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.solver import SolverInfo, SolverState
    from frax.ik.tasks import Task
    from frax.utils.spatial_utils import point_jacobians
    from frax.utils.transform_utils import transform_points

    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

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
        """frax's :class:`DiffIKSolver` on a subset ``active`` of the velocity components (the others
        stay 0): the QP keeps those columns only."""

        def __init__(self, robot: Any, tasks: Any, constraints: Any, active: Any, **kwargs: Any) -> None:
            super().__init__(robot, tasks, constraints, **kwargs)
            self.active = np.asarray(active, dtype=np.int64)

        def init(self, q0):
            n = len(self.active)
            return SolverState(q=jnp.asarray(q0, dtype=jnp.float64),
                               qp_warm_start=(jnp.zeros(n), jnp.zeros(self.n_eq), jnp.zeros(self.n_ineq)))

        def solve(self, q, ref, qp_warm_start):
            P, c, G, h, A, b, cost = self._qp(q, ref)
            idx = self.active
            P, c, G = P[idx][:, idx], c[idx], G[:, idx]
            A = None if A is None else A[:, idx]
            result = elastiqp.jax.solve(P, c, G, h, penalty=self.penalty, A=A, b=b, eps_abs=self.solver_tol,
                                        warm_start=qp_warm_start if self.warm_start else None)
            v = jnp.zeros(self.robot.nv, dtype=q.dtype).at[idx].set(result.x)
            return v, (result.x, result.y, result.z), SolverInfo(result.iters, result.converged, cost)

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

    @jax.tree_util.register_static
    class LowestFloorSpheres(FloorConstraint):
        """frax's :class:`FloorConstraint` on the ``max_rows`` lowest spheres of ``base`` (None: all),
        with the Jacobians of the kept spheres only (:func:`sphere_jacobians`)."""

        def __init__(self, base: Any, max_rows: int | None) -> None:
            self.__dict__.update(base.__dict__)
            self._set_num_rows(len(self.sphere_idxs), max_rows)

        def rows(self, q, ref):
            joint_tfs = self.robot.joint_to_world_transforms(q)
            pos = self.robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
            h = pos[:, 2] - self.radii[self.sphere_idxs] - self.margin
            keep = self._keep(h)
            jv, jw = self.robot._joint_jacobians(joint_tfs)
            jac = sphere_jacobians(self.robot, joint_tfs, jv, jw, jnp.asarray(self.sphere_idxs)[keep])
            return -jac[:, 2], self.gain * h[keep]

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

        def closest_per_link_pair(self, joint_tfs, tb):
            padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)
            pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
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
            back = tb["inverse"]  # the slots in the link-pair order of the selection, unused slots last
            return jnp.concatenate(hs)[back], jnp.concatenate(ids)[back], pos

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
             "LowestFloorSpheres": LowestFloorSpheres, "FloorConstraint": FloorConstraint, "JointLimits": JointLimits}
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
        self._diag = (i - j, j, i)  # band row, column in the block, row in the block
        i2, j2 = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        self._next = (n + j2 - i2, i2, j2)  # block (t, t + 1) entry (i, j): its transpose is in the lower band
        self._cols = n * np.arange(T)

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
        """A new band array: ``static`` plus the diagonal blocks ``Hd [T, n, n]`` and (if given) the
        blocks ``Hn [T - 1, n, n]`` at (t, t + 1); one pass over the band instead of one per term."""
        T, n = self.T, self.n
        ab = static.copy()
        A = ab.reshape(self.u + 1, T, n)  # band row, frame, column in the frame's block (a view)
        for d in range(n):  # the blocks' sub-diagonals: slices (cheaper than index arrays)
            A[d, :, :n - d] += np.diagonal(Hd, -d, 1, 2)
        if Hn is not None:
            for off in range(1 - n, n):  # entry (i, i + off) of block (t, t + 1) is at band row n + off
                A[n + off, :T - 1, max(0, -off):max(0, -off) + n - abs(off)] += np.diagonal(Hn, off, 1, 2)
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
    """Normal-equation blocks of the one-sided rows that are on: ``sum_p w2 J_p^T J_p [T, n, n]`` and
    ``sum_p w2 J_p^T r_p [T, n]`` over the rows ``on [T, P]`` of ``J [T, P, n]`` with residuals ``r [T, P]``.
    The dense sums over every row with the weight ``on * w2`` (rows that are off add zeros there), at
    the cost of the few rows that are on (170 floor points per frame, a handful on)."""
    T, _, n = J.shape
    H, g = np.zeros((T, n, n)), np.zeros((T, n))
    t, p = np.nonzero(on)
    if len(t):
        B = J[t, p]
        A = B * w2  # [m, n], rows in (t, p) order
        first = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])  # one run of rows per frame that has any
        H[t[first]] = np.add.reduceat(A[:, :, None] * B[:, None, :], first, axis=0)
        g[t[first]] = np.add.reduceat(A * r[t, p][:, None], first, axis=0)
    return H, g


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
        self._compiled: ProgramCache = ProgramCache(lambda key: key[0] in ("sc", "track", "lin2") and key[1] is not None)
        self._slot_sc: dict[Any, Any] = {}  # slot counts -> constraint (:meth:`_sc_slots`)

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
            # fingers frozen nothing the body does changes them, so their rows only take QP rows
            from extreme_motion_retargeting.robots.hoi_robot import hand_links

            a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
            fixed = np.zeros(len(a), bool)
            for side in SIDES:
                w = self.model.link_joint_index(self.hoi_cfg.mount_parent(side))
                own = []
                for link in hand_links(self.hoi_cfg, side):
                    try:
                        own.append(self.model.link_joint_index(link))
                    except (KeyError, ValueError):
                        pass  # the palm (fixed to the wrist): no frame of its own
                own = np.asarray(own)
                fixed |= ((a == w) & np.isin(b, own)) | ((b == w) & np.isin(a, own)) | (np.isin(a, own) & np.isin(b, own))
            self.sc_controllable = ~fixed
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
            out.append(c)
        return tuple(out)

    def _transforms(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        """``[T, nv, 4, 4]`` joint transforms of ``q`` and the seconds spent compiling the program."""
        key, c = ("tfs",), 0.0
        if key not in self._compiled:
            t0 = time.perf_counter()
            self._compiled[key] = RowProgram(self.robot.joint_to_world_transforms, (np.zeros(self.robot.nq),))
            c = time.perf_counter() - t0
        return self._compiled[key](q), c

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
        groups, position, start = [], np.zeros(n, np.int64), 0
        for name, sel, k in (("small", is_small, small), ("big", ~is_small, K)):
            m = int(sel.sum())
            if not m:
                continue
            slots = next((c for c in SC_SLOT_SIZES if c >= m), m)
            g = {"a": np.zeros(slots, np.int64), "b": np.zeros(slots, np.int64),
                 "offsets": np.full((slots, k * k), -np.inf), "index": np.zeros((slots, k * k), np.int64)}
            g["a"][:m], g["b"][:m] = a[sel], b[sel]
            g["offsets"][:m] = off[sel, :k, :k].reshape(m, -1)
            g["index"][:m] = idx[sel, :k, :k].reshape(m, -1)
            tables[name] = g
            position[np.flatnonzero(sel)] = start + np.arange(m)
            groups.append((name, k, slots))
            start += slots
        unused = np.setdiff1d(np.arange(start), position)
        tables["inverse"] = np.concatenate([position, unused])
        tables["valid"] = np.arange(start) < n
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

    def _narrow(self, tfs: np.ndarray, gaps: np.ndarray, mask: np.ndarray, narrow: float) -> np.ndarray:
        """The link pairs of ``mask`` whose closest sphere pair comes within ``narrow`` (``h < narrow``) on
        some frame of ``tfs [F, nv, 4, 4]``. A pair is measured only on the frames where its bounding
        spheres' gap ``gaps [F, L]`` allows it (``h >= gap - tolerance - margin``): the same pairs as
        measuring every frame, a fraction of the sphere distances."""
        a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
        out = np.zeros_like(mask)
        self._last_hmin = np.full(len(mask), np.inf)  # smallest h of the pairs measured (inf: not within narrow)
        idx = np.flatnonzero(mask)
        # pairs that cannot come within narrow on any frame, by the largest tolerance + margin of any pair
        idx = idx[gaps[:, idx].min(0) - self._sc_extra < narrow + 1e-6]
        for pair in idx:
            la, lb, off, extra = self._pair_table(int(pair))
            fr = np.flatnonzero(gaps[:, pair] - extra < narrow + 1e-6)
            if not len(fr) or not off.size:
                continue
            Ta, Tb = tfs[fr, a[pair]], tfs[fr, b[pair]]
            pa = np.matmul(la, Ta[:, :3, :3].transpose(0, 2, 1))  # [f, na, 3], about frame a's origin
            pb = np.matmul(lb, Tb[:, :3, :3].transpose(0, 2, 1)) + (Tb[:, :3, 3] - Ta[:, :3, 3])[:, None]
            d2 = ((pa * pa).sum(-1)[:, :, None] + (pb * pb).sum(-1)[:, None, :] - 2.0 * np.matmul(pa, pb.transpose(0, 2, 1)))
            self._last_hmin[pair] = (np.sqrt(np.maximum(d2, 0.0)) - off).min()
            out[pair] = self._last_hmin[pair] < narrow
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
        gaps = self._bound_gaps(tfs)
        mask = (gaps.min(0) < float(self.cfg["sc_select_m"])) & self.sc_controllable
        broad = int(mask.sum())
        if mask.any():
            mask = self._narrow(tfs[::2], gaps[::2], mask, float(self.cfg["sc_narrow_m"]))
        return mask, time.perf_counter() - t2, c, broad

    def _make_run(self, solver: Any, steps: int | None = None, locked_start: bool = False,
                  fingers_free: bool = False) -> Any:
        """``locked_start``: the run always starts from a given pose that the previous pass converged on
        this frame with the contact lock, so only the locked convergence runs (pass 2 and its re-solves).
        ``fingers_free``: the fingers are solved (finger prior, pad points, hand-object barrier), not reset
        to ``frame["fingers"]`` before each frame."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import rmat_to_quat_wxyz

        loco, robot, cfg = self.loco, self.robot, self.cfg
        steps = int(cfg["steps_per_frame"] if steps is None else steps)
        preprocess = loco.preprocess
        fq = jnp.asarray(self.finger_q)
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
            if not fingers_free:
                state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
            else:
                ref["fingers_prev"] = state.q[fq]

            def one(s, _):  # an inner loop, not ``steps`` unrolled copies (XLA runs the copies slower)
                s, _, info = solver.step(s, ref, dt)
                return s, info.cost

            state, costs = jax.lax.scan(one, state, None, length=steps)
            return state, (state.q, costs[-1])

        return init, step

    def _program(self, key: Any, constraints: tuple, frames: dict, dt: float, steps: int | None = None,
                 locked_start: bool = False, tables: Any = None, fingers_free: bool = False) -> tuple[Any, float]:
        import jax
        import jax.numpy as jnp

        if key in self._compiled:
            return self._compiled[key], 0.0
        t0 = time.perf_counter()
        self._compiled.make_room()
        F = _frax_parts()
        solver = F["ReducedDiffIKSolver"](self.robot, self.tasks_joint if fingers_free else self.tasks, constraints,
                                          self.active_joint if fingers_free else self.active,
                                          regularization=self.regularization, solver_tol=self.solver_tol)
        # two programs, neither of which depends on the clip's length: the first frame's convergence and
        # the later frames as a loop over blocks of frames (solvers/block_programs.py)
        init, step = self._make_run(solver, steps, locked_start, fingers_free)
        row = jax.tree.map(lambda x: np.asarray(x)[0], frames)
        sc = () if tables is None else (tables,)  # the selected link pairs' tables (data of the programs)
        args = (row, jnp.zeros(self.robot.nq), jnp.asarray(False), *sc)
        lowered = jax.jit(init).lower(*args)
        self._compiled[key] = {"init": lowered.compile(),
                               "loop": ScanProgram(step, lowered.out_info[0], row, consts=(float(dt), *sc))}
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

    def solve(self, frames: dict[str, np.ndarray], fps: float, second: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 without self-collision rows; the link pairs whose bounding spheres come within
        ``sc_select_m`` on some frame; pass 2 with those pairs' rows (if any; ``second`` False: pass 1
        and the selection only, pass 2 follows by :meth:`second_pass` or :meth:`resolve`). Timing: the
        passes and the selection (solve), the compilations (compile). The passes run with the capped
        floor rows (``floor_sphere_rows``); if a pass brings more spheres than that within
        ``floor_rows_safe_m`` of the floor, it is solved again with every floor row (that time is
        solve time too) and the clip's later passes use every row (``full_rows``)."""
        q, info = self._pass1(frames, fps)
        if self._cap_failed(info):
            q, full = self._pass1(frames, fps)
            info = self._merged(full, info)
        if second:
            q, info = self._after_pass1(frames, fps, q, info)
        return q, self._row_info(info)

    def second_pass(self, frames: dict[str, np.ndarray], fps: float, q1: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 2 after ``solve(..., second=False)`` returned ``q1``, on the same targets: the selected
        pairs' rows, started from ``q1[0]`` (``q1`` itself when no pair was selected)."""
        q, info = self._after_pass1(frames, fps, q1, {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf")})
        return q, self._row_info(info)

    def resolve(self, frames: dict[str, np.ndarray], fps: float, q_prev: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """The per-frame solve again after the targets moved a little (the head-relative object
        placement): pass 2 only, with the link pairs selected so far and started from ``q_prev[0]``,
        instead of both passes. The pairs are then selected again on the new trajectory; new pairs
        that overlap there join and the pass is repeated, new pairs that only come within
        ``sc_narrow_m`` join the rows of the smoothing and of pass 3 (so every pair within
        ``sc_narrow_m`` of the per-frame result has rows in the passes that make the final trajectory)."""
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
        q0 = q[0]
        none = np.zeros(0, bool)
        while True:
            q, two, _ = self._pass2(frames, fps, q0, none if self._last_mask is None else self._last_mask)
            info["pass2_s"] = two["pass2_s"] + info.get("pass2_s", 0.0)
            info["init_iters_pass2"] = two["init_iters_pass2"]
            info["cost_median"] = two["cost_median"]
            info["solve_s"] += two["pass2_s"]
            info["compile_s"] += two["compile_s"]
            info["floor_gap_m"] = min(info["floor_gap_m"], two["floor_gap_m"])
            if not self._cap_failed(two):
                return q, info

    def _pass1(self, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 and the pair selection (``_last_mask``: the selected pairs, None when there are none)."""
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
        t2 = time.perf_counter()
        tfs, compile_s = self._transforms(q)  # for the row-cap check and the pair selection
        info["floor_gap_m"] = self.floor_gap(tfs)
        info["select_s"] = time.perf_counter() - t2 - compile_s
        compile_s += c1
        if self.sc is not None:
            mask, sel_s, sel_c, info["sc_link_pairs_broad"] = self.select_pairs(q, tfs)
            compile_s += sel_c
            info["select_s"] += sel_s
            info["sc_link_pairs"] = int(mask.sum())
            if mask.any():
                self._last_mask = mask
        info["solve_s"] = info["pass1_s"] + info["select_s"]
        info["compile_s"] = compile_s
        info["cost_median"] = float(np.median(np.asarray(cost)))
        return q, info

    def _pass2(self, frames: dict[str, np.ndarray], fps: float, q0: np.ndarray, mask: np.ndarray
               ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        """The per-frame pass with the self-collision rows of the link pairs ``mask`` (none: the
        program of pass 1), its first frame converged from ``q0``. Sets ``_last_sc`` / ``_last_mask``;
        returns the trajectory, timing and the trajectory's joint transforms."""
        dt = 1.0 / float(fps)
        full = self.full_rows
        J = self.finger_mode == "joint"
        cons = self._cons(full, J)
        jk = self._jkey(frames, J)
        ls = True  # started from pass 1's first frame, converged with the contact lock only
        tables = None
        if len(mask) and mask.any():
            sub, sc_key, tables = self._sc_slots(mask)
            self._last_sc = (sub, sc_key, tables)
            self._last_mask = mask
            prog, c2 = self._program(("sc", sc_key, full, ls) + jk, cons + (sub,), frames, dt, locked_start=ls,
                                     tables=tables, fingers_free=J)
        else:
            self._last_sc, self._last_mask = (None, None, None), None
            prog, c2 = self._program(("nosc", full, int(self.cfg["steps_per_frame"]), ls) + jk, cons, frames, dt,
                                     locked_start=ls, fingers_free=J)
        t3 = time.perf_counter()
        q, cost, iters = self._run(prog, frames, dt, q0, True, tables)
        tfs, c3 = self._transforms(q)  # the row-cap check on this trajectory (and the caller's pair selection)
        gap = self.floor_gap(tfs)
        return q, {"pass2_s": time.perf_counter() - t3 - c3, "compile_s": c2 + c3, "init_iters_pass2": float(iters),
                   "floor_gap_m": gap, "cost_median": float(np.median(np.asarray(cost)))}, tfs

    # ------------------------------------------------------------------ whole-trajectory smoothing
    def _linearize_program(self, T: int, sc: Any = None, sc_key: Any = None, tables: Any = None) -> tuple[Any, float]:
        """Compiled ``q [T, nq], palm targets -> palm residuals [T, 2, 6], palm Jacobians [T, 2, 6, n],
        foot Jacobians [T, 2, 6, n]`` (active velocity columns)."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import orientation_error_quat
        from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

        key = ("lin2", sc_key)  # the programs work on blocks of frames (solvers/block_programs.py)
        if key in self._compiled:
            progs = self._compiled[key]  # T: only picks the block sizes of the two loops
            return progs, sum(progs[k].prepare(T) for k in ("lin", "sc") if k in progs)
        t0 = time.perf_counter()
        self._compiled.make_room()
        robot, act = self.robot, jnp.asarray(self.active)
        wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
        feet = np.array([self.model.link_joint_index(f) for f in self.foot_links])
        mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))

        fj = jnp.asarray(self.loco.floor_point_joints)
        fp = jnp.asarray(self.loco.floor_points)

        torso = self.torso_joint
        hc = jnp.asarray(self.head_centre)
        arm = np.array([[self.model.link_joint_index(f"{sd}_{k}") for k in arm_links()]
                        for sd in ("left", "right")])  # the evaluator's arm segments

        trunk = self.trunk_joints

        def one(q, pos, rmat, trot):
            tfs = robot.joint_to_world_transforms(q)
            Jv, Jw = robot._joint_jacobians(tfs)
            P, Pv, Pw = offset_transforms_and_jacobians(tfs[wrist], Jv[wrist], Jw[wrist], mounts)
            e = jnp.concatenate([P[:, :3, 3] - pos, jax.vmap(orientation_error_quat)(P[:, :3, :3], rmat)], axis=1)
            Jp = jnp.concatenate([Pv, Pw], axis=1)[..., act]
            Jf = jnp.concatenate([Jv[feet], Jw[feet]], axis=1)[..., act]
            r = jnp.einsum("kab,kb->ka", tfs[fj, :3, :3], fp)
            z = tfs[fj, 2, 3] + r[:, 2]
            Jz = point_jacobians(Jv[fj], Jw[fj], r)[:, 2][..., act]
            rh = tfs[torso, :3, :3] @ hc  # the head point (pinned on head phases)
            Jh = point_jacobians(Jv[torso][None], Jw[torso][None], rh[None])[0][..., act]
            er = jax.vmap(orientation_error_quat)(tfs[trunk, :3, :3], trot)  # pelvis, torso against the targets
            return (e, Jp, Jf, z, Jz, tfs[arm, :3, 3], Jv[arm][..., act], tfs[torso, :3, 3] + rh, Jh, tfs[feet, :3, 3],
                    er, Jw[trunk][..., act])

        def sc_one(q, *tb):  # tb: the selected link pairs' tables
            G, hg = sc.rows(q, {"sc": tb[0]} if tb else None)  # the closest link pairs' sphere pairs: -J, gain * h
            return hg / sc.gain, -G[:, act]

        z = np.zeros(robot.nq)
        progs = {  # frame by frame (a loop): a vmap would hold every frame's joint Jacobians at once and run slower
            "lin": MapProgram(one, (z, np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 3))), block=LIN_BLOCKS),
            "diff": RowProgram(robot.difference, (z, z), block=256),
            "integ": RowProgram(lambda q, v: robot.integrate(q, v, 1.0), (z, np.zeros(robot.nv)), block=256),
        }
        if sc is not None:  # a loop: faster than vmap for these gathers on the CPU
            progs["sc"] = MapProgram(sc_one, (z,), consts=() if tables is None else (tables,), block=LIN_BLOCKS)
        for k in ("lin", "sc"):
            if k in progs:
                progs[k].prepare(T)
        self._compiled[key] = progs
        return progs, time.perf_counter() - t0

    def track(self, q_s: np.ndarray, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, float]]:
        """Pass 3: per-frame differential IK that tracks the smoothed trajectory ``q_s`` (body joints,
        pelvis pose) and the palm targets, with the hard rows of pass 2 (joint position / velocity
        limits, floor, pass 2's self-collision pairs) as CBFs: the trajectory leaves ``q_s`` only
        where a hard row binds."""
        import jax
        import jax.numpy as jnp
        from frax.ik import FrameTask, JointTask

        cfg = self.cfg
        dt = 1.0 / float(fps)
        sc, sc_key, sc_tables = None, None, None
        sel_s = sel_c = 0.0
        if self.sc is not None:  # the pairs of pass 2 plus those the smoothed trajectory brings close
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
        pel = self._root_poses(q_s)
        trk["q_track"] = np.ascontiguousarray(q_s[:, body_q])
        trk["pelvis_pos"] = np.ascontiguousarray(pel[:, None, :3, 3])  # [T, 1, 3]: one tracked frame
        trk["pelvis_rmat"] = np.ascontiguousarray(pel[:, None, :3, :3])
        trk["palm_w"] = np.asarray(frames["palm_w"]) * float(cfg["track_palm_scale"])
        J = self.finger_mode != "frozen"  # the fingers solved in this pass too
        trk = {k: trk[k] for k in ("q_track", "pelvis_pos", "pelvis_rmat", "palm_pos", "palm_rmat", "palm_w", "fingers",
                                   "contact", "head_pos", "head_rmat", "head_w") + (JOINT_KEYS if J else ())
               if k in trk}
        F = _frax_parts()
        tb = () if sc_tables is None else (sc_tables,)
        compile_s = solve_s = 0.0
        while True:  # with the capped floor rows; again with every row if the cap was not safe (see solve)
            full = self.full_rows
            key = ("track", sc_key, full) + self._jkey(trk, J)
            if key not in self._compiled:
                t0 = time.perf_counter()
                self._compiled.make_room()
                tasks = (JointTask(self.robot, body_v, "q_track", gain=gain, weight=float(cfg["track_w_joint"])),
                         FrameTask(self.robot, [pelvis], gain_pos=gain, gain_rot=gain, weight_pos=float(cfg["track_w_pelvis"]),
                                   weight_rot=float(cfg["track_w_pelvis"]), pos_key="pelvis_pos", rot_key="pelvis_rmat"),
                         self.head_task, self.palm_task) + ((self.track_finger_task, self.finger_vel_task, self.pad_task)
                                                            if J else ())
                cons = self._cons(full, J) + ((sc,) if sc is not None else ())
                solver = F["ReducedDiffIKSolver"](self.robot, tasks, cons, self.active_joint if J else self.active,
                                                  regularization=self.regularization, solver_tol=self.solver_tol)
                fq = jnp.asarray(self.finger_q)
                steps = int(cfg["track_steps"])

                def init(first, q0, *tb, solver=solver, fq=fq, J=J):  # tb: the link pairs' tables, if they are data
                    first = {**first, "sc": tb[0]} if tb else first
                    if J:
                        first = {**first, "fingers_prev": q0[fq]}
                    return solver.converge(solver.init(q0), first, 100, 1.0 / float(solver.max_gain), 1e-4)[0]

                def step(state, frame, dt, *tb, solver=solver, fq=fq, steps=steps, J=J):
                    frame = {**frame, "sc": tb[0]} if tb else frame
                    if not J:
                        state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
                    else:
                        frame = {**frame, "fingers_prev": state.q[fq]}
                    state, _ = jax.lax.scan(lambda s, _: (solver.step(s, frame, dt)[0], None), state, None, length=steps)
                    return state, state.q

                # as the per-frame passes (:meth:`_program`): the first frame, then a loop over blocks of frames
                row = jax.tree.map(lambda x: np.asarray(x)[0], trk)
                args = (row, jnp.zeros(self.robot.nq), *tb)
                lowered = jax.jit(init).lower(*args)
                self._compiled[key] = {"init": lowered.compile(),
                                       "loop": ScanProgram(step, lowered.out_info, row, consts=(float(dt), *tb))}
                compile_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            prog = self._compiled[key]
            state = prog["init"](jax.tree.map(lambda x: np.asarray(x)[0], trk), jnp.asarray(q_s[0]), *tb)
            q_first = np.asarray(state.q)
            _, q = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], trk), float(dt), *tb)
            q = np.concatenate([q_first[None], q])
            safe = True
            if not full:
                tfs, c3 = self._transforms(q)
                safe = self.floor_gap(tfs) >= float(cfg["floor_rows_safe_m"])
                compile_s += c3
                t1 += c3
            solve_s += time.perf_counter() - t1
            if safe:
                break
            self.full_rows = True
        return q, {"track_s": solve_s + sel_s, "track_compile_s": compile_s + sel_c}

    def _root_poses(self, q: np.ndarray) -> np.ndarray:
        key = ("root",)
        if key not in self._compiled:
            j = self.model.link_joint_index(self.model.config.root_link)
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
        active velocity increments ``d [T, n]``, sparse normal equations): minimise

        * ``w_acc^2 |second difference x fps^2|^2`` per body joint (``smooth_w_acc``), base position
          (``smooth_w_pelvis_acc``) and base rotation (``smooth_w_rot_acc``);
        * the palm residuals (``smooth_w_palm_mm`` per mm, ``smooth_w_palm_deg`` per degree, times the
          per-frame palm weight factor), which also corrects pass 2's lag;
        * stance-foot displacement (``smooth_w_foot_mm`` per mm and degree, times the contact weight);
        * ``smooth_w_prior^2 |d|^2`` (stay near the per-frame solution).

        Then the joints are clipped to their limits. Returns the smoothed ``q`` and timing."""
        import jax.numpy as jnp
        import scipy.sparse as sp
        from scipy.linalg import solveh_banded

        cfg = self.cfg
        T = len(q)
        n = len(self.active)
        sc, sc_key, sc_tables = getattr(self, "_last_sc", (None, None, None))
        prog, comp = self._linearize_program(T, sc, sc_key, sc_tables)
        legs = SmoothLegRows.build(self, T, frames)  # leg posture rows (None: off)
        comp += 0.0 if legs is None else legs.compile_s
        elbows = SmoothElbowRows.build(self, T, frames)  # elbow posture rows (None: off)
        comp += 0.0 if elbows is None else elbows.compile_s
        t0 = time.perf_counter()
        nvf = self.robot.nv_floating
        wa = np.full(n, float(cfg["smooth_w_acc"]))
        wa[:3] = float(cfg["smooth_w_pelvis_acc"])
        wa[3:6] = float(cfg["smooth_w_rot_acc"])
        wa = wa / fps ** -2  # per rad/s^2 of the second difference (x fps^2)
        D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T))
        Hacc = sp.kron((D.T @ D).tocsr(), sp.diags(wa ** 2)).tocsr()
        V = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
        wv = np.full(n, float(cfg["smooth_w_vel"]) * fps)  # per rad/s (m/s for the base position)
        Hvel = sp.kron((V.T @ V).tocsr(), sp.diags(wv ** 2)).tocsr()
        band = _Band(T, n)
        ab_static = band.sparse(Hacc) + band.sparse(Hvel)  # the terms that stay over the iterations
        arm_acc_band = False
        lam = float(cfg["smooth_damping"]) ** 2
        pw = np.asarray(frames["palm_w"])  # [T, 2]
        w_palm = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"]))]
        w_foot = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_foot_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_foot_mm"]))]
        prior = np.full(n, float(cfg["smooth_w_prior"]))
        prior[3:6] *= float(cfg["smooth_prior_base_rot"])
        names = self.joint_names
        for k, i in enumerate(self.active[6:] - nvf):
            if names[i].startswith("waist_"):
                prior[6 + k] *= float(cfg["smooth_prior_waist"])
        prior = prior ** 2
        # one-sided rows (active set): a value below its target gets the row ``value + J d = target``
        floor_t = 0.5 * float(self.loco.config.floor.margin)
        self_t = 0.0  # self-collision h already holds the config's margin
        wfl = 1e3 * float(cfg["smooth_w_floor_mm"])
        wsc = 1e3 * float(cfg["smooth_w_self_mm"])
        wdir = 100.0 * float(cfg["smooth_w_arm_dir_cm"])
        arm_dir = frames.get("arm_dir")
        wpel = 1e3 * float(cfg["smooth_w_pelvis_mm"])
        wsw = 1e3 * float(cfg["smooth_w_swing_mm"])
        pel_xy = frames.get("pelvis_xy")
        qc = jnp.asarray(q)
        pos, rmat = jnp.asarray(frames["palm_pos"]), jnp.asarray(frames["palm_rmat"])
        wtr = np.degrees(1.0) * float(cfg["smooth_w_trunk_deg"])
        trot = frames.get("trunk_rmat")  # [T, 2, 3, 3]: pelvis, torso targets (rows off without them)
        if trot is None:
            wtr, trot = 0.0, np.tile(np.eye(3), (T, 2, 1, 1))
        trot = jnp.asarray(trot)
        hw_s = np.asarray(frames.get("head_w", np.zeros((T, 1))))[:, 0]
        hpos = np.asarray(frames.get("head_pos", np.zeros((T, 1, 3))))[:, 0]
        q_ref = q.copy()
        qr = jnp.asarray(q_ref)
        n_iters = int(cfg["smooth_iters"]) if elbows is None else elbows.iterations(int(cfg["smooth_iters"]))
        for it in range(n_iters):
            e, Jp, Jf, z, Jz, Pa, Ja, Pt, Jt, Pf, er, Jr = (np.asarray(x) for x in prog["lin"](qc, pos, rmat, trot))
            if it == 0:
                foot_ref = Pf  # the per-frame solution's ankles (they track s x human within mm)
            if sc is not None and it == 0:  # linearised once: the closest sphere pair of a link pair
                # switches between iterations and its Jacobian jumps; later iterations use h + J d
                hs, Js = (np.asarray(x) for x in prog["sc"](qc, *(() if sc_tables is None else (sc_tables,))))
                # frames where pass 2's self-collision rows bind (the two floating hands, or a hand and the
                # body, want the same space): the palms keep pass 2's pose there (palm weight scaled down,
                # the prior holds the per-frame solution), ramped over a few frames
                bind = hs.min(1) < float(cfg["smooth_sc_bind_m"])
                soft = contact_blend(bind, int(cfg["contact_ramp"]) // 2)
                pw = pw * (1.0 - (1.0 - float(cfg["smooth_sc_palm_scale"])) * soft[:, None])
                self.last_smooth_bind_frames = int(bind.sum())
                if elbows is not None:  # the elbow rows scaled on those frames too
                    elbows.scale_frames(soft)
            elif sc is None and it == 0:
                hs, Js = np.ones((T, 1)), np.zeros((T, 1, n))
            # base rotation acceleration: body-frame angular velocity differences of the current q
            qn = np.array(qc)
            dq = np.asarray(prog["diff"](qc, jnp.concatenate([qc[1:], qc[-1:]])))[:-1]  # [T-1, nv]
            y = np.zeros((T, n))
            y[:, :3] = qn[:, :3]
            y[:, 6:] = qn[:, self.robot.nq_floating:][:, self.active[6:] - nvf]
            y[1:, 3:6] = np.cumsum(dq[:, 3:6], axis=0)  # integrated body rates (only differences matter)
            # offset of the current q from the per-frame solution (the prior pulls towards q_ref)
            dref = np.asarray(prog["diff"](qc, qr))[:, self.active]
            a = D @ y  # [T-2, n]
            Wp = (pw[:, :, None] * w_palm[None, None]) ** 2  # [T, 2, 6]
            Wf = (np.asarray(foot_w)[:, :, None] * w_foot[None, None]) ** 2
            Hp_, gp_ = _normal(Jp, Wp, e)
            Hb = Hp_ + _normal(Jf, Wf)[0]
            # floor: one-sided rows on the feet's floor points below the activation height (active set)
            Hb += lam * np.eye(n)[None] + np.diag(prior)[None]
            g0 = -gp_ + prior[None] * dref
            if wpel > 0 and pel_xy is not None and (legs is None or not legs.hip_centre):  # pelvis horizontal position
                Hb[:, 0, 0] += wpel ** 2
                Hb[:, 1, 1] += wpel ** 2
                g0[:, :2] -= wpel ** 2 * (y[:, :2] - pel_xy)
            if wsw > 0:  # swing feet: ankle position against the per-frame solution's (cumulative residual)
                Ws = (wsw * (1.0 - np.clip(np.asarray(foot_w), 0.0, 1.0))) ** 2  # [T, 2]
                Jfp = Jf[:, :, :3]
                Hsw, gsw = _normal(Jfp, Ws[:, :, None], Pf - foot_ref)
                Hb += Hsw
                g0 = g0 - gsw
            if legs is not None:  # hip-centre anchor (replaces the pelvis row) and knee rows
                legs.add(Hb, g0, y, qc)
            if elbows is not None:  # elbow swivel toward the human upper-arm direction (palm null space)
                elbows.add_at(it, n_iters, Hb, g0, qc, Pa, Ja, Jp)
            if wtr > 0:  # pelvis and torso orientation toward the human's
                Htr, gtr = _normal(Jr, wtr ** 2, er)
                Hb += Htr
                g0 = g0 - gtr
            if hw_s.any():  # the torso pin of head phases
                wh = (hw_s * 1e3 * float(cfg["smooth_w_head_mm"])) ** 2
                Hh, gh = _normal(Jt, wh[:, None], Pt - hpos)
                Hb += Hh
                g0 = g0 - gh
            if wdir > 0 and arm_dir is not None:
                # arm segments (shoulder -> elbow, elbow -> wrist) along the human's bones: rows v - |v| u_h
                # (m; the palms leave the elbow swivel free, on free frames the whole arm)
                v = np.stack([Pa[:, :, 1] - Pa[:, :, 0], Pa[:, :, 2] - Pa[:, :, 1]], 2)  # [T, 2, 2, 3]
                Jv_ = np.stack([Ja[:, :, 1] - Ja[:, :, 0], Ja[:, :, 2] - Ja[:, :, 1]], 2)  # [T, 2, 2, 3, n]
                res = v - np.linalg.norm(v, axis=-1, keepdims=True) * arm_dir
                aw = frames.get("arm_dir_w2")  # [T, 2] per arm (held objects: arm_dir_held_scale ** 2)
                Hd_, gd_ = _normal(Jv_, 1.0 if aw is None else aw[:, :, None, None], res)
                Hb += wdir ** 2 * Hd_
                g0 = g0 - wdir ** 2 * gd_
            ga = -(D.T @ (a * wa ** 2)).reshape(-1) - (V.T @ ((V @ y) * wv ** 2)).reshape(-1)
            Hn = None  # blocks (t, t + 1)
            if head_still.head_vel_on(cfg) and head_still.KEY_W in frames:  # head-velocity rows (head_still.py)
                Hd, Hn, ghv = head_still.head_vel_blocks(Pt, Jt, frames, cfg, fps)
                Hb += Hd
                ga = ga + ghv
            if head_still.arm_acc_on(cfg) and head_still.KEY_W in frames:  # arm acceleration on still frames
                warm = np.zeros(n)
                warm[6:] = wa[6:] * head_still.arm_columns(names, self.active[6:] - nvf)
                Hha, gha = head_still.arm_acc_system(D, y, frames[head_still.KEY_W], warm, float(cfg["smooth_head_still_arm_acc"]))
                if not arm_acc_band:  # the matrix does not depend on the trajectory: into the static band once
                    ab_static = ab_static + band.sparse(Hha)
                    arm_acc_band = True
                ga = ga + gha
            # one-sided rows (floor points, self-collision pairs): active set on the linearised problem,
            # rows below their target now or after the step join and the step is solved again
            on_f = z < floor_t
            on_s = hs < self_t
            Hf = Hs = None  # a set that did not change keeps its blocks (the same numbers)
            for _ in range(int(cfg["smooth_active_rounds"])):
                if Hf is None:
                    Hf, gf = _active_rows(Jz, on_f, wfl ** 2, z - floor_t)
                if Hs is None:
                    Hs, gs = _active_rows(Js, on_s, wsc ** 2, hs - self_t)
                g = g0 - gf - gs
                d = solveh_banded(band.assemble(ab_static, Hb + Hf + Hs, Hn), g.reshape(-1) + ga, lower=True,
                                  overwrite_ab=True, check_finite=False).reshape(T, n)
                zp = z + np.matmul(Jz, d[:, :, None])[:, :, 0]
                hp = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
                new_f, new_s = on_f | (zp < floor_t - 1e-4), on_s | (hp < self_t - 1e-4)
                same_f, same_s = (new_f == on_f).all(), (new_s == on_s).all()
                if same_f and same_s:
                    break
                if not same_f:
                    Hf = None
                if not same_s:
                    Hs = None
                on_f, on_s = new_f, new_s
            hs = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
            v = np.zeros((T, self.robot.nv))
            v[:, self.active] = d
            qc = prog["integ"](qc, jnp.asarray(v))
        qs = np.array(qc)
        joints = qs[:, self.robot.nq_floating:]
        qs[:, self.robot.nq_floating:] = np.clip(joints, self.loco.q_min, self.loco.q_max)
        return qs, {"smooth_s": time.perf_counter() - t0, "smooth_compile_s": comp}

    def palm_poses(self, q: np.ndarray) -> np.ndarray:
        """``[T, 2, 4, 4]`` palm poses (right, left) of configurations ``q [T, nq]``."""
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
