"""frax pieces of the locomotion engine that frax does not provide as such.

* :class:`LinkPairSelfCollision`: frax's self-collision CBF with one row per link pair (its
  closest sphere pair) for the ``max_rows`` closest link pairs. frax's
  :class:`~frax.ik.SelfCollisionConstraint` selects the closest sphere pairs with ``lax.top_k`` over
  every sphere pair, which dominates the step time for dense fitted sphere sets (tens of thousands
  of sphere pairs); here the selection is a minimum per link pair plus ``top_k`` over the link
  pairs. The minima come from dense ``[K, K]`` blocks of each link pair's spheres (frax's padded
  per-frame layout, squared distances as one batched matmul), which runs faster on the
  CPU under ``vmap`` than gathering every sphere pair and taking a segment minimum. The kept rows'
  ``h`` is then computed exactly as frax does.
* :class:`CapsuleSelfCollision`: the self-collision CBF on one or two capsules per link (closed-form
  segment-segment distances) instead of sphere pairs (``self_collision.selection: "capsules"``).
* :class:`MultiStepRetargeter`: frax's :class:`~frax.ik.Retargeter` taking ``steps`` differential-IK
  steps per frame (frax takes one).
* :class:`PointFloorConstraint`: the floor CBF ``h = z - margin`` on points fixed in link frames
  (frax's :class:`~frax.ik.FloorConstraint` on spheres, with analytic point Jacobians), for the
  ``floor_points`` of a sphere set (mesh feet).
* :class:`LinkPointFloorConstraint`: the same on points of the other links, a fixed number of rows per
  link (each link's lowest points), for whole-body floor contact (``floor.constraint.body_points``).
* :class:`NoSlipTask`: a task on the horizontal velocity of the feet's floor points while the
  human foot is in contact (per-step contact weights in the reference, key ``"contact"``), and
  optionally on their height (foot plant: the bearing points are drawn to the floor).

They use frax internals of the pinned v0.2.0 (``_joint_jacobians``, ``_self_collision_jacobian``).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, NamedTuple

import elastiqp.jax as eqp
import jax
import jax.numpy as jnp
import numpy as np
import yaml
from frax.ik import DiffIKSolver, Retargeter, SelfCollisionConstraint
from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
from frax.ik.solver import SolverInfo, SolverState
from frax.ik.tasks import Task, offset_transforms_and_jacobians
from frax.utils.spatial_utils import point_jacobians
from frax.utils.transform_utils import transform_points

from emr.robots.humanoid import farthest_points, resolve_sphere_source


def k_smallest_1d(vals: jax.Array, k: int) -> tuple[jax.Array, jax.Array]:
    """The ``k`` smallest values of a 1-D array and their indices (k argmin passes; cheaper than a
    sort or ``top_k`` for small ``k`` on the CPU). ``k >= len`` returns all of them in order."""
    n = int(vals.shape[0])
    if k >= n:
        return vals, jnp.arange(n)
    idx_list = []
    val_list = []
    work = vals
    ar = jnp.arange(n)
    for _ in range(k):
        i = jnp.argmin(work)
        idx_list.append(i)
        val_list.append(work[i])
        work = jnp.where(ar == i, jnp.inf, work)
    return jnp.stack(val_list), jnp.stack(idx_list)


def segment_closest_points(a0: Any, a1: Any, b0: Any, b1: Any, eps: float = 1e-12) -> tuple[Any, Any]:
    """Closest points of segments ``a0 -> a1`` and ``b0 -> b1`` (``[..., 3]``, batched): returns the points on
    each (closed form, clamped; parallel segments take the clamped projection of ``b0``'s foot)."""
    xp = jnp if isinstance(a0, jax.Array) else np
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = xp.sum(d1 * d1, -1)
    e = xp.sum(d2 * d2, -1)
    f = xp.sum(d2 * r, -1)
    c = xp.sum(d1 * r, -1)
    b = xp.sum(d1 * d2, -1)
    denom = a * e - b * b
    s = xp.where(denom > eps, xp.clip((b * f - c * e) / xp.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    # b a point: its foot on a
    s = xp.where(a > eps, xp.where(e > eps, s, xp.clip(-c / xp.where(a > eps, a, 1.0), 0.0, 1.0)), 0.0)
    t = xp.where(e > eps, (b * s + f) / xp.where(e > eps, e, 1.0), 0.0)
    # t outside [0, 1]: clamp it and recompute s for the clamped t
    tc = xp.clip(t, 0.0, 1.0)
    s = xp.where((t != tc) & (a > eps), xp.clip((tc * b - c) / xp.where(a > eps, a, 1.0), 0.0, 1.0), s)
    return a0 + s[..., None] * d1, b0 + tc[..., None] * d2


def build_sole_floor_specs(
    model: Any, link_points: dict[str, np.ndarray], n_ext: int = 12, n_rem: int = 4
) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    """Per foot link: its joint index, ``n_ext`` sole points spread over the lowest layer (always
    rows), the other points and how many of them (``n_rem``) become rows when they are the lowest."""
    specs: list[tuple[int, np.ndarray, np.ndarray, int]] = []
    for link, pts in link_points.items():
        bot_i = np.flatnonzero(pts[:, 2] <= float(np.min(pts[:, 2])) + 0.005)
        ext_i = bot_i[farthest_points(pts[bot_i], min(n_ext, len(bot_i)))]
        rem_pts = pts[np.setdiff1d(np.arange(len(pts)), ext_i)]
        specs.append((model.link_joint_index(link), pts[ext_i], rem_pts, min(n_rem, len(rem_pts))))
    return specs


def sole_floor_rows(
    tfs: jax.Array,
    jv: jax.Array,
    jw: jax.Array,
    specs: Sequence[tuple[int, np.ndarray, np.ndarray, int]],
    gain: Any,
    margin: float,
) -> tuple[list[jax.Array], list[jax.Array], list[jax.Array]]:
    """Floor CBF rows of the sole points of :func:`build_sole_floor_specs` from one forward
    kinematics: ``(G rows, h, heights - margin)`` per foot, ``G dq <= h`` with ``h = gain * height``."""
    g_out = []
    h_out = []
    d_out = []
    for j_f, ext_pts, rem_pts, k_rem in specs:
        tf_f = tfs[j_f]
        ext_j = jnp.asarray(ext_pts)
        d_ext = tf_f[2, 3] + ext_j @ tf_f[2, :3] - margin
        r_ext = ext_j @ tf_f[:2, :3].T
        g_out.append(-(jv[j_f, 2][None, :] + r_ext[:, 1:2] * jw[j_f, 0][None, :] - r_ext[:, 0:1] * jw[j_f, 1][None, :]))
        h_out.append(gain * d_ext)
        d_out.append(d_ext)
        if k_rem > 0:
            rem_j = jnp.asarray(rem_pts, dtype=tfs.dtype)
            z_k, ik = k_smallest_1d(tf_f[2, 3] + rem_j @ tf_f[2, :3], k_rem)
            r_xy = rem_j[ik] @ tf_f[:2, :3].T
            g_out.append(
                -(jv[j_f, 2][None, :] + r_xy[:, 1:2] * jw[j_f, 0][None, :] - r_xy[:, 0:1] * jw[j_f, 1][None, :])
            )
            d_rem = z_k - margin
            h_out.append(gain * d_rem)
            d_out.append(d_rem)
    return g_out, h_out, d_out


def resolve_humanoid_limits_and_damping(
    model: Any, cfg: Any, *, warn_limits: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joint limits, velocity limits and the damping diagonal of a config on a robot:
    ``(q_min, q_max, v_max, damping)``, with the config's limit / velocity overrides (velocity overrides
    above the robot's limit fall back to it, warned when ``warn_limits``) and damping groups."""
    robot = model.robot
    nv_fb = model.robot.nv_floating
    q_min = np.array(robot.actuated_joint_lower_limits, dtype=np.float64)
    q_max = np.array(robot.actuated_joint_upper_limits, dtype=np.float64)
    for name, (lo, hi) in cfg.joint_limit_overrides.items():
        i = model.joint_index(name) - nv_fb
        if warn_limits and (lo < q_min[i] or hi > q_max[i]):
            warnings.warn(
                f"{cfg.name}: the limits of {name} [{lo}, {hi}] exceed the robot's [{q_min[i]}, {q_max[i]}]",
                stacklevel=3,
            )
        q_min[i], q_max[i] = lo, hi
    v_max = np.array(robot.actuated_joint_max_velocities, dtype=np.float64)
    for name, v in cfg.joint_velocity_overrides.items():
        i = model.joint_index(name) - nv_fb
        if warn_limits and v > v_max[i]:
            warnings.warn(
                f"{cfg.name}: the velocity override of {name} ({v} rad/s) exceeds the robot's limit "
                f"({v_max[i]} rad/s); the robot's limit is used",
                stacklevel=3,
            )
            v = v_max[i]
        v_max[i] = v
    reg = np.full(robot.nv, cfg.damping, dtype=np.float64)
    for joints, val in cfg.damping_groups.values():
        reg[[model.joint_index(j) for j in joints]] = val
    return q_min, q_max, v_max, reg


@jax.tree_util.register_static
class LinkPairSelfCollision(SelfCollisionConstraint):
    """Self-collision CBF ``h = d - margin`` on the closest sphere pair of each of the ``max_rows``
    closest link pairs (all link pairs when ``max_rows`` is None). ``margin`` is a scalar or one
    value per sphere pair (``robot.sc_pairs`` order). Floating-base robots only (no spheres fixed to
    the root).

    ``pairs_per_link`` > 1 keeps that many closest sphere pairs of each of the ``multi_links`` closest
    selected link pairs (None: all of them), one of the others (rows: ``max_rows + multi_links *
    (pairs_per_link - 1)``). With one row per link pair, a link pair whose closest sphere pair
    changes from one step to the next (two hands of many spheres pressed together) is held apart only
    on the pair the linearisation saw, and the next closest pair can move in deeper."""

    def __init__(
        self,
        robot: Any,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float | None = None,
        margin: Any = 0.0,
        pairs_per_link: int = 1,
        multi_links: int | None = None,
    ) -> None:
        super().__init__(
            robot, max_rows=None, gain=gain, margin=0.0, **({} if penalty is None else {"penalty": penalty})
        )
        margin = np.asarray(margin, dtype=np.float64)
        if margin.ndim and margin.shape != (len(np.asarray(robot.sc_pairs)),):
            raise ValueError(
                f"margin: one value per sphere pair ({len(np.asarray(robot.sc_pairs))}), got {margin.shape}"
            )
        if robot.has_root_collision_data:
            raise ValueError("LinkPairSelfCollision: spheres fixed to the root are not supported")
        self.margin, self.blocks = (
            (float(margin) if not margin.ndim else margin),
            self._link_pair_blocks(robot, float(margin) if not margin.ndim else margin),
        )
        self.num_link_pairs = len(self.blocks["a"])
        self._set_num_rows(self.num_link_pairs, max_rows)
        self.pairs_per_link, self.multi_links = (
            max(1, int(pairs_per_link)),
            (self.num_rows if multi_links is None else min(int(multi_links), self.num_rows)),
        )
        if self.pairs_per_link > 1:
            self.num_rows += self.multi_links * (self.pairs_per_link - 1)

    def _link_pair_blocks(self, robot: Any, margin_val: Any) -> dict[str, Any]:
        """Dense layout of the sphere pairs: frax keeps each frame's spheres padded to ``[nv, K, 3]``;
        every link pair becomes a ``[K, K]`` block of all its sphere pairs, the pairs that are not
        self-collision pairs (and the padding) masked to ``h = +inf``. Per block: the summed radii plus
        the pair's tolerance and margin, and the index of each entry in ``robot.sc_pairs``."""
        pairs = np.asarray(robot.sc_pairs)
        k = np.asarray(robot.padded_collision_positions).shape[1]
        flat = np.asarray(robot.collision_slice_indices)
        frame = flat // k
        slot = flat % k
        a = frame[pairs[:, 0]]
        b = frame[pairs[:, 1]]
        sa = slot[pairs[:, 0]]
        sb = slot[pairs[:, 1]]
        sw = a > b
        a, b, sa, sb = np.where(sw, b, a), np.where(sw, a, b), np.where(sw, sb, sa), np.where(sw, sa, sb)
        if np.any(a == b):
            raise ValueError("a self-collision pair inside one frame")
        link_pairs, lp = np.unique(np.stack([a, b], axis=1), axis=0, return_inverse=True)
        lp, n, radii = lp.reshape(-1), len(link_pairs), np.asarray(robot.flat_collision_radii, dtype=np.float64)
        offsets = np.full((n, k, k), -np.inf)  # h = d - offset: +inf where there is no pair
        index = np.zeros((n, k, k), dtype=np.int64)
        offsets[lp, sa, sb] = (
            radii[pairs[:, 0]]
            + radii[pairs[:, 1]]
            + np.asarray(robot.sc_tols, dtype=np.float64)
            + np.broadcast_to(np.asarray(margin_val, dtype=np.float64), (len(pairs),))
        )
        index[lp, sa, sb] = np.arange(len(pairs))
        return {
            "a": link_pairs[:, 0],
            "b": link_pairs[:, 1],
            "offsets": offsets.reshape(n, k * k),
            "index": index.reshape(n, k * k),
        }

    def closest_per_link_pair(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Per link pair: the smallest ``h`` and the index (into ``sc_pairs``) of its sphere pair, from
        the dense blocks. Also returns the sphere centres ``[N, 3]`` for the Jacobian."""
        bl = self.blocks
        padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)  # [nv, K, 3]
        pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
        p = padded - joint_tfs[0, :3, 3]  # near the origin, for the |x|^2 + |y|^2 - 2 x.y form below
        pa = p[bl["a"]]  # [L, K, 3]
        pb = p[bl["b"]]
        h = (
            jnp.sqrt(
                jnp.maximum(
                    jnp.sum(pa * pa, -1)[:, :, None]
                    + jnp.sum(pb * pb, -1)[:, None, :]
                    - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb),
                    0.0,
                )
            ).reshape(len(bl["a"]), -1)
            - bl["offsets"]
        )
        if self.pairs_per_link > 1:  # the whole [L, K * K] blocks; rows() picks the extra pairs
            return h, jnp.asarray(bl["index"]), pos
        arg = jnp.argmin(h, axis=1)
        return (
            jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0],
            jnp.take_along_axis(jnp.asarray(bl["index"]), arg[:, None], axis=1)[:, 0],
            pos,
        )

    def rows(
        self, q: jax.Array, ref: Any, tfs: jax.Array | None = None, jvw: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        """CBF rows ``(G, h)`` of the closest sphere pair of each link pair (or of the
        ``max_rows`` closest link pairs; ``pairs_per_link`` pairs for the ``multi_links`` closest)."""
        joint_tfs = self.robot.joint_to_world_transforms(q) if tfs is None else tfs
        h_min, idx, pos = self.closest_per_link_pair(joint_tfs)
        if self.pairs_per_link > 1:  # h_min, idx: the whole blocks [L, K * K]
            arg = jnp.argmin(h_min, axis=1)
            h1 = jnp.take_along_axis(h_min, arg[:, None], axis=1)[:, 0]
            i1 = jnp.take_along_axis(idx, arg[:, None], axis=1)[:, 0]
            # link pairs chosen by their closest sphere pair, closest first
            sel = jax.lax.top_k(-h1, self.num_link_pairs if self.max_rows is None else self.max_rows)[1]
            multi = sel[: self.multi_links]
            keep = jnp.concatenate(
                [
                    i1[sel],
                    # the next closest pairs
                    jnp.take_along_axis(
                        idx[multi], jax.lax.top_k(-h_min[multi], self.pairs_per_link)[1][:, 1:], axis=1
                    ).reshape(-1),
                ]
            )
        else:
            keep = idx if self.max_rows is None else idx[jax.lax.top_k(-h_min, self.max_rows)[1]]
        # h of the kept pairs, exactly as frax computes it (the dense form only selects them)
        pairs = jnp.asarray(self.robot.sc_pairs)[keep]
        margin = self.margin if np.ndim(self.margin) == 0 else jnp.asarray(self.margin)[keep]
        h_keep = (
            jnp.linalg.norm(pos[pairs[:, 1]] - pos[pairs[:, 0]], axis=-1)
            - jnp.asarray(self.radii)[pairs[:, 0]]
            - jnp.asarray(self.radii)[pairs[:, 1]]
            - jnp.asarray(self.robot.sc_tols)[keep]
            - margin
        )
        jv, jw = self.robot._joint_jacobians(joint_tfs) if jvw is None else jvw
        return -self.robot._self_collision_jacobian(joint_tfs, jv, jw, pos, keep), self.gain * h_keep


@jax.tree_util.register_static
class CapsuleSelfCollision(InequalityConstraint):
    """Self-collision CBF on capsules: ``h = |p_a - p_b| - r_a - r_b - margin`` for the closest points ``p_a``,
    ``p_b`` of the two capsules' segments (closed form), on the ``max_rows`` closest capsule pairs (a cheap
    selection: every capsule pair's distance is a few dozen flops). The row's Jacobian is ``n . (J_b(p_b) -
    J_a(p_a))`` with ``n`` the unit vector from ``p_a`` to ``p_b`` (the closest points held fixed on their links).

    Args:
        robot: frax robot.
        joint_idx: ``[C]`` frax joint index of each capsule's link frame.
        p0, p1: ``[C, 3]`` segment ends in the link frames.
        radius: ``[C]`` radii.
        pairs: ``[M, 2]`` capsule index pairs that may collide.
        max_rows: rows per step (the closest pairs; None: all).
        gain: CBF gain (1/s).
        penalty: relaxation penalty (None: frax's default).
        margin: scalar or ``[M]`` per pair (m).
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        p0: Any,
        p1: Any,
        radius: Any,
        pairs: Any,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float | None = None,
        margin: Any = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 3)
        self.p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 3)
        self.radius = np.asarray(radius, dtype=np.float64).reshape(-1)
        self.pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if not (len(self.joint_idx) == len(self.p0) == len(self.p1) == len(self.radius)) or not len(self.pairs):
            raise ValueError("CapsuleSelfCollision needs one joint index, segment and radius per capsule, and pairs")
        margin = np.asarray(margin, dtype=np.float64)
        if margin.ndim and margin.shape != (len(self.pairs),):
            raise ValueError(f"margin: one value per capsule pair ({len(self.pairs)}), got {margin.shape}")
        self.margin = float(margin) if not margin.ndim else margin
        self.offset = self.radius[self.pairs[:, 0]] + self.radius[self.pairs[:, 1]] + margin  # [M]
        self.gain = gain
        self.penalty = DEFAULT_PENALTY if penalty is None else penalty
        self.max_rows = None if max_rows is None or max_rows >= len(self.pairs) else int(max_rows)
        self.num_rows = len(self.pairs) if self.max_rows is None else self.max_rows

    def distances(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """``h [M]`` of every pair and the closest points ``[M, 3]`` on the first and second capsule."""
        tfs = joint_tfs[self.joint_idx]
        w0 = tfs[:, :3, 3] + jnp.einsum("cab,cb->ca", tfs[:, :3, :3], self.p0)
        w1 = tfs[:, :3, 3] + jnp.einsum("cab,cb->ca", tfs[:, :3, :3], self.p1)
        pa, pb = segment_closest_points(
            w0[self.pairs[:, 0]], w1[self.pairs[:, 0]], w0[self.pairs[:, 1]], w1[self.pairs[:, 1]]
        )
        return jnp.sqrt(jnp.maximum(jnp.sum((pb - pa) ** 2, -1), 1e-18)) - self.offset, pa, pb

    def _rows_for(
        self,
        joint_tfs: jax.Array,
        jv: jax.Array,
        jw: jax.Array,
        keep: Any,
        h: jax.Array,
        pa_all: jax.Array,
        pb_all: jax.Array,
        gain: Any,
    ) -> tuple[jax.Array, jax.Array]:
        pairs = jnp.asarray(self.pairs)[keep]
        ja = jnp.asarray(self.joint_idx)[pairs[:, 0]]
        jb = jnp.asarray(self.joint_idx)[pairs[:, 1]]
        pa = pa_all[keep]
        pb = pb_all[keep]
        n_dir = (pb - pa) / jnp.sqrt(jnp.maximum(jnp.sum((pb - pa) ** 2, -1, keepdims=True), 1e-18))
        return -jnp.einsum(
            "ka,kav->kv",
            n_dir,
            point_jacobians(jv[jb], jw[jb], pb - joint_tfs[jb, :3, 3])
            - point_jacobians(jv[ja], jw[ja], pa - joint_tfs[ja, :3, 3]),
        ), gain * h

    def active_rows(
        self,
        joint_tfs: jax.Array,
        jv: jax.Array,
        jw: jax.Array,
        k_rows: int | None = None,
        eff_gain: float | jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """CBF rows of the ``k_rows`` closest capsule pairs from given transforms and
        Jacobians: ``(G, h, closest distance)``."""
        h_all, pa_all, pb_all = self.distances(joint_tfs)
        k = self.num_rows if k_rows is None else min(int(k_rows), len(self.pairs))
        h, keep = (h_all, slice(None)) if k >= len(self.pairs) else k_smallest_1d(h_all, k)
        return *self._rows_for(
            joint_tfs, jv, jw, keep, h, pa_all, pb_all, self.gain if eff_gain is None else eff_gain
        ), (jnp.min(h_all) if k >= len(self.pairs) else h[0])

    def rows(
        self, q: jax.Array, ref: Any, tfs: jax.Array | None = None, jvw: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        """CBF rows ``(G, h)`` of all capsule pairs, or of the ``max_rows`` closest."""
        joint_tfs = self.robot.joint_to_world_transforms(q) if tfs is None else tfs
        h_all, pa_all, pb_all = self.distances(joint_tfs)
        keep = slice(None) if self.max_rows is None else jax.lax.top_k(-h_all, self.max_rows)[1]
        jv, jw = self.robot._joint_jacobians(joint_tfs) if jvw is None else jvw
        return self._rows_for(joint_tfs, jv, jw, keep, h_all[keep], pa_all, pb_all, self.gain)


def zero_pose_sphere_contact(model: Any, zero_tfs: np.ndarray, joint_pairs: np.ndarray) -> np.ndarray:
    """``[K]`` whether the collision spheres of each frax joint pair ``joint_pairs [K, 2]`` (the links they move)
    overlap at the zero pose (``zero_tfs [nv, 4, 4]``): the sphere set is fitted to the evaluation geometry, so
    overlapping spheres mean the links really touch there. True for a pair with a link without spheres (unknown)."""
    robot = model.robot
    out = np.ones(len(joint_pairs), dtype=bool)
    if not robot.has_collision_data:
        return out
    pos = np.asarray(robot._link_collision_positions(jnp.asarray(zero_tfs)))
    rad = np.asarray(robot.flat_collision_radii)
    own = np.asarray(robot.flat_collision_parent_idxs)
    for k, (ja, jb) in enumerate(np.asarray(joint_pairs)):
        sa, sb = own == ja, own == jb
        if sa.any() and sb.any():
            d = np.linalg.norm(pos[sa][:, None] - pos[sb][None], axis=-1) - rad[sa][:, None] - rad[sb][None]
            out[k] = bool(d.min() < 0.0)
    return out


def build_capsule_self_collision(
    model: Any, sc: Any, *, margin: float | None = None, zero_tfs: np.ndarray | None = None, cfg_name: str = ""
) -> CapsuleSelfCollision:
    """The capsule self-collision CBF of a config's ``self_collision`` spec: every capsule pair
    of the sphere set's self-collision link pairs plus ``extra_pairs``, without the capsule file's
    ``exclude_pairs``; with ``zero_pose_clearance`` each pair keeps ``min(margin, d0)`` (``d0`` at the
    zero pose, ``zero_tfs``). A pair whose capsules overlap at the zero pose (``d0 < 0``) keeps that overlap only when
    the two links' collision spheres (the sphere set, fitted to the evaluation geometry) overlap there too, i.e. the
    links really touch; otherwise the overlap is the capsules' bulge and the pair keeps ``min(margin, 0)``: its
    capsules may touch but not overlap (LimX Oli's wrist_pitch capsules overlap the hip capsules at the zero pose while
    the meshes are 20-25 mm apart, so the old rule let the wrist into the hip)."""
    data = yaml.safe_load(resolve_sphere_source(sc.capsules).read_text(encoding="utf-8"))
    exclude = {tuple(sorted(p)) for p in (data.get("exclude_pairs") or ())}
    owner = []
    p0_list = []
    p1_list = []
    radii = []
    by_link = {}
    for link, entries in data["capsules"].items():
        for entry in entries:
            by_link.setdefault(link, []).append(len(owner))
            owner.append(model.link_joint_index(link))
            p0_list.append(entry["p0"])
            p1_list.append(entry["p1"])
            radii.append(float(entry["radius"]))
    link_pairs = {tuple(sorted(p)) for p in (*model.config.pairs_for(model.spheres), *sc.extra_pairs)} - exclude
    missing = sorted({k for p in link_pairs for k in p if k not in by_link})
    if missing:
        raise ValueError(f"{f'{cfg_name}: ' if cfg_name else ''}no capsules for {missing} in {sc.capsules}")
    joint_arr = np.asarray(owner, dtype=np.int64)
    pair_arr = np.asarray(
        [(i, j) for a, b in sorted(link_pairs) for i in by_link[a] for j in by_link[b]], dtype=np.int64
    )
    p0_arr = np.asarray(p0_list, dtype=np.float64)
    p1_arr = np.asarray(p1_list, dtype=np.float64)
    r_arr = np.asarray(radii, dtype=np.float64)
    pair_margin: Any = sc.margin if margin is None else float(margin)
    if sc.zero_pose_clearance:
        tfs_all = np.asarray(model.zero_pose_transforms() if zero_tfs is None else zero_tfs, dtype=np.float64)
        tfs = tfs_all[joint_arr]
        w0 = tfs[:, :3, 3] + np.einsum("cab,cb->ca", tfs[:, :3, :3], p0_arr)
        w1 = tfs[:, :3, 3] + np.einsum("cab,cb->ca", tfs[:, :3, :3], p1_arr)
        ia = pair_arr[:, 0]
        ib = pair_arr[:, 1]
        pa, pb = segment_closest_points(w0[ia], w1[ia], w0[ib], w1[ib])
        d0 = np.sqrt(np.maximum(np.sum((pb - pa) ** 2, axis=-1), 1e-18)) - r_arr[ia] - r_arr[ib]
        if (over := d0 < 0.0).any():
            touch = zero_pose_sphere_contact(model, tfs_all, joint_arr[pair_arr[over]])
            d0[np.flatnonzero(over)[~touch]] = 0.0
        pair_margin = np.minimum(pair_margin, d0)
    return CapsuleSelfCollision(
        model.robot,
        joint_arr,
        p0_arr,
        p1_arr,
        r_arr,
        pair_arr,
        max_rows=sc.max_rows,
        gain=sc.gain,
        penalty=sc.penalty,
        margin=pair_margin,
    )


@jax.tree_util.register_static
class PointFloorConstraint(InequalityConstraint):
    """Floor at z = 0 for points fixed in link frames: ``h = z_k - margin``.

    Args:
        robot: frax robot.
        joint_idx: ``[P]`` frax joint index of each point's frame (``HumanoidModel.link_joint_index``).
        points: ``[P, 3]`` points in those frames.
        max_rows: keep only this many lowest points per step (None: all).
        gain: CBF gain (1/s).
        penalty: relaxation penalty (frax's default).
        margin: height kept above the floor (m).
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        points: Any,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(self.joint_idx) != len(self.points) or not len(self.points):
            raise ValueError("PointFloorConstraint needs one joint index per point and at least one point")
        self.gain = gain
        self.penalty = penalty
        self.margin = margin
        self.max_rows = None if max_rows is None or max_rows >= len(self.points) else int(max_rows)
        self.num_rows = len(self.points) if self.max_rows is None else self.max_rows

    def heights(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """World heights of the points and their offsets from their frames' origins (world frame)."""
        tfs = joint_tfs[self.joint_idx]
        r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
        return tfs[:, 2, 3] + r[:, 2], r

    def rows(
        self, q: jax.Array, ref: Any, tfs: jax.Array | None = None, jvw: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        """Floor CBF rows ``(G, h)`` of the points (all, or the ``max_rows`` lowest)."""
        joint_tfs = self.robot.joint_to_world_transforms(q) if tfs is None else tfs
        z, r = self.heights(joint_tfs)
        h = z - self.margin
        keep = slice(None) if self.max_rows is None else jax.lax.top_k(-h, self.max_rows)[1]
        jv, jw = self.robot._joint_jacobians(joint_tfs) if jvw is None else jvw
        return -point_jacobians(jv[self.joint_idx][keep], jw[self.joint_idx][keep], r[keep])[:, 2], self.gain * h[keep]


@jax.tree_util.register_static
class LinkPointFloorConstraint(InequalityConstraint):
    """Floor at z = 0 for points fixed in link frames, a fixed number of rows per link: each step, the
    ``rows_per_link`` lowest points of every link, ``h = z_k - margin`` (the floor points of the other links
    than the feet, ``floor.constraint.body_points``). The points of a link not in its rows are higher than all
    of them, so holding the rows above the floor holds the whole link.

    Args:
        robot: frax robot.
        joint_idx: ``[L]`` frax joint index of each link's frame.
        points: one ``[P_l, 3]`` array of points per link, in its frame.
        rows_per_link: rows per link (at most its number of points).
        gain: CBF gain (1/s).
        penalty: relaxation penalty (frax's default).
        margin: height kept above the floor (m).
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        points: Any,
        rows_per_link: int = 4,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        pts = [np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in points]
        if len(pts) != len(self.joint_idx) or not pts or min(len(p) for p in pts) == 0:
            raise ValueError("LinkPointFloorConstraint needs one non-empty point array per joint index")
        n = max(len(p) for p in pts)
        self.points = np.zeros((len(pts), n, 3))  # [L, P_max, 3], padded
        self.valid = np.zeros((len(pts), n), dtype=bool)
        for i, p in enumerate(pts):
            self.points[i, : len(p)], self.valid[i, : len(p)] = p, True
        self.rows_per_link = min(int(rows_per_link), min(len(p) for p in pts))
        self.gain, self.penalty, self.margin, self.num_rows = (
            gain,
            penalty,
            float(margin),
            len(pts) * self.rows_per_link,
        )

    def active_rows(
        self, tfs: jax.Array, jv: jax.Array, jw: jax.Array, k_rows: int, gain: Any | None = None
    ) -> tuple[jax.Array, jax.Array]:
        """Floor CBF rows of the lowest point of each link, for the ``k_rows``
        lowest links, from given transforms and Jacobians."""
        tfs_b = tfs[self.joint_idx]
        z_b = jnp.where(
            self.valid, tfs_b[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs_b[:, 2, :3], self.points), jnp.inf
        )
        arg_l = jnp.argmin(z_b, axis=1)
        z_l = jnp.take_along_axis(z_b, arg_l[:, None], axis=1)[:, 0]
        p_l = jnp.take_along_axis(jnp.asarray(self.points), arg_l[:, None, None], axis=1)[:, 0]
        z_bk, lk = (
            (z_l, jnp.arange(len(self.joint_idx))) if k_rows >= len(self.joint_idx) else k_smallest_1d(z_l, k_rows)
        )
        jb_k = jnp.asarray(self.joint_idx)[lk]
        rb = jnp.einsum("kab,kb->ka", tfs[jb_k, :2, :3], p_l[lk])
        return -(jv[jb_k, 2] + rb[:, 1:2] * jw[jb_k, 0] - rb[:, 0:1] * jw[jb_k, 1]), (
            self.gain if gain is None else gain
        ) * (z_bk - self.margin)

    def lowest(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Heights ``[L, P_max]`` of the points (padding: +inf) and the indices ``[L, k]`` of each link's
        ``rows_per_link`` lowest ones. Only the z row of each link's rotation is applied, and the selection is k
        rounds of an argmin with the found points masked: both several times cheaper than a full rotation of the
        points and ``top_k`` in the CPU solve."""
        tfs_l = joint_tfs[self.joint_idx]
        z = jnp.where(
            self.valid, tfs_l[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs_l[:, 2, :3], self.points), jnp.inf
        )
        cols = jnp.arange(z.shape[1])[None]
        zz = z
        sel_l = []
        for _ in range(self.rows_per_link):
            i = jnp.argmin(zz, axis=1)
            sel_l.append(i)
            zz = jnp.where(cols == i[:, None], jnp.inf, zz)
        return z, jnp.stack(sel_l, axis=1)

    def rows(
        self, q: jax.Array, ref: Any, tfs: jax.Array | None = None, jvw: Any = None
    ) -> tuple[jax.Array, jax.Array]:
        """Floor CBF rows ``(G, h)`` of the ``rows_per_link`` lowest points of every link."""
        joint_tfs = self.robot.joint_to_world_transforms(q) if tfs is None else tfs
        z, sel = self.lowest(joint_tfs)
        h = jnp.take_along_axis(z, sel, axis=1).reshape(-1) - self.margin
        rows_joint = np.repeat(self.joint_idx, self.rows_per_link)
        r = jnp.einsum(
            "kab,kb->ka",
            joint_tfs[rows_joint, :3, :3],
            jnp.take_along_axis(jnp.asarray(self.points), sel[..., None], axis=1).reshape(-1, 3),
        )
        jv, jw = self.robot._joint_jacobians(joint_tfs) if jvw is None else jvw
        return -point_jacobians(jv[rows_joint], jw[rows_joint], r)[:, 2], self.gain * h


@jax.tree_util.register_static
class NullspacePostureTask(Task):
    """Joint posture regularization toward ``q_nominal``. With ``nullspace``, each arm block's posture error is
    projected into the damped nullspace of that arm's own hand rows, so posture exerts no first-order pull on the
    hands; actuated columns in no block get plain posture rows."""

    def __init__(
        self,
        robot: Any,
        ee_joints: np.ndarray | Sequence[int],
        ee_offsets: np.ndarray,
        *,
        weight: float = 2.0,
        gain: float = 20.0,
        q_nominal: np.ndarray | None = None,
        nullspace: bool = True,
        mu: float = 1e-4,
        arm_blocks: Sequence[tuple[np.ndarray, np.ndarray]] = (),
        decoupled_act_cols: np.ndarray | None = None,
        decoupled_weights: np.ndarray | None = None,
    ) -> None:
        self.robot = robot
        self.ee_joints = np.asarray(ee_joints, dtype=np.int64)
        self.ee_offsets = np.broadcast_to(np.asarray(ee_offsets, dtype=np.float64), (len(self.ee_joints), 4, 4)).copy()
        self.weight = float(weight)
        self.gain = float(gain)
        self.mu = float(mu)
        self.n_act = int(robot.nv - robot.nv_floating)
        self.q_nominal = (
            np.zeros(self.n_act, dtype=np.float64)
            if q_nominal is None
            else np.asarray(q_nominal, dtype=np.float64).copy()
        )
        if self.q_nominal.shape != (self.n_act,):
            raise ValueError(f"q_nominal must have shape ({self.n_act},), got {self.q_nominal.shape}")
        self.arm_blocks = tuple(
            (np.asarray(r, dtype=np.int64), np.asarray(c, dtype=np.int64))
            for r, c in arm_blocks
            if len(r) > 0 and len(c) > 0
        )
        self.nullspace = bool(nullspace) and len(self.arm_blocks) > 0
        self.decoupled_act_cols = (
            np.zeros(0, dtype=np.int64)
            if decoupled_act_cols is None
            else np.asarray(decoupled_act_cols, dtype=np.int64)
        )
        self.dec_w = (
            np.full(len(self.decoupled_act_cols), self.weight)
            if decoupled_weights is None
            else np.asarray(decoupled_weights, dtype=np.float64).copy()
        )

    def add_to_qp(
        self,
        P: jax.Array,
        c: jax.Array,
        q: jax.Array,
        tfs: jax.Array,
        jv: jax.Array,
        jw: jax.Array,
        gain_scale: float | jax.Array = 1.0,
    ) -> tuple[jax.Array, jax.Array]:
        """Add the posture pull to the QP ``(P, c)``: toward ``q_nominal`` in the
        null space of the end-effector rows (per arm block, damped by ``mu``), on the decoupled columns
        directly; ``gain_scale`` scales the gain (substeps)."""
        err = q[self.robot.nq_floating :] - jnp.asarray(self.q_nominal, dtype=q.dtype)
        nv_fb = self.robot.nv_floating
        g_eff = self.gain * gain_scale
        if not self.nullspace:
            cols = nv_fb + np.arange(self.n_act)
            w2 = self.weight * self.weight
            return P.at[cols, cols].add(w2), c.at[cols].add(g_eff * w2 * err)
        _, jv_ee, jw_ee = offset_transforms_and_jacobians(
            tfs[self.ee_joints], jv[self.ee_joints], jw[self.ee_joints], self.ee_offsets
        )
        j_all = jnp.concatenate([jv_ee, jw_ee], axis=1).reshape(-1, self.robot.nv)
        for r, act_cols in self.arm_blocks:
            ja = j_all[np.ix_(r, nv_fb + act_cols)]
            proj = jnp.eye(len(act_cols), dtype=q.dtype) - ja.T @ jnp.linalg.solve(
                ja @ ja.T + self.mu * jnp.eye(len(r), dtype=q.dtype), ja
            )
            cols = nv_fb + act_cols
            ptp = (self.weight * self.weight) * (proj.T @ proj)
            P, c = P.at[np.ix_(cols, cols)].add(ptp), c.at[cols].add(g_eff * (ptp @ err[act_cols]))
        if len(self.decoupled_act_cols) > 0:
            dcols = nv_fb + self.decoupled_act_cols
            dw2 = jnp.asarray(self.dec_w, dtype=q.dtype) ** 2
            P, c = P.at[dcols, dcols].add(dw2), c.at[dcols].add(g_eff * dw2 * err[self.decoupled_act_cols])
        return P, c


@jax.tree_util.register_static
class NoSlipTask(Task):
    """Zero horizontal velocity of each foot's bearing area in contact: per foot ``f`` the two rows
    ``sum_k p_k J_xy,k v = 0`` with weight ``weight * sqrt(c_f)``, ``c_f`` the step's contact weight of
    the foot (``ref["contact"][f]``, 0 when the reference has none) and ``p_k = exp(-(z_k - z_f) /
    sigma)`` normalised over the foot's points (``z_f`` its lowest point). The weighted mean of the
    bearing points may not slide, but the foot may turn about the vertical through it, as a foot
    pivoting on the ball does at push-off (holding every point blocks that turn).

    With ``plant_weight > 0`` each point also gets a height row ``J_z,k v = -plant_gain (z_k -
    plant_margin)`` of weight ``plant_weight * sqrt(c_f * p_k)``: in contact the bearing points are
    drawn to the floor height (the floor constraint keeps them from going below it).

    Args:
        robot: frax robot.
        joint_idx: ``[P]`` frax joint index of each point's frame.
        points: ``[P, 3]`` points in those frames.
        foot: ``[P]`` foot (column of the contact weights) of each point.
        weight: task weight.
        sigma: height scale (m) of the point weights.
        plant_weight: weight of the height rows (0: none).
        plant_gain: their gain (1/s).
        plant_margin: the height (m) the bearing points are drawn to.
        plant_sigma: height scale (m) of the height rows' point weights (default ``sigma``); a wider
            scale spreads the pull over the sole instead of the single lowest point.
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        points: Any,
        foot: Any,
        weight: float = 1.0,
        sigma: float = 0.01,
        plant_weight: float = 0.0,
        plant_gain: float = 30.0,
        plant_margin: float = 0.0,
        plant_sigma: float | None = None,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.foot = np.asarray(foot, dtype=np.int64).reshape(-1)
        if not (len(self.joint_idx) == len(self.points) == len(self.foot)) or not len(self.points):
            raise ValueError("NoSlipTask needs one joint index and foot per point and at least one point")
        self.num_feet, self.weight, self.sigma = int(self.foot.max()) + 1, float(weight), float(sigma)
        self.plant_weight = float(plant_weight)
        self.plant_gain = float(plant_gain)
        self.plant_margin = float(plant_margin)
        # frax takes the largest term gain for its convergence step; the velocity rows have no target
        self.plant_sigma, self.gain = (
            (self.sigma if plant_sigma is None else float(plant_sigma)),
            (self.plant_gain if self.plant_weight > 0 else 0.0),
        )
        self.num_rows = 2 * self.num_feet + (len(self.points) if self.plant_weight > 0 else 0)
        f_j = [int(self.joint_idx[self.foot == f][0]) for f in range(self.num_feet)]
        self.foot_joints, self._single_link_per_foot = (
            np.asarray(f_j, dtype=np.int64),
            all(np.all(self.joint_idx[self.foot == f] == f_j[f]) for f in range(self.num_feet)),
        )

    def bearing_shares(self, z: jax.Array, sigma: float | None = None) -> jax.Array:
        """``p_k [P]``: each point's share of its foot's bearing, from the point heights ``z [P]``."""
        foot = jnp.asarray(self.foot)
        e = jnp.exp(
            -(z - jax.ops.segment_min(z, foot, num_segments=self.num_feet)[foot])
            / (self.sigma if sigma is None else sigma)
        )
        return e / jax.ops.segment_sum(e, foot, num_segments=self.num_feet)[foot]

    def point_weights(
        self, z: jax.Array, contact: jax.Array, weight: float | None = None, sigma: float | None = None
    ) -> jax.Array:
        """Per-point weights ``weight * sqrt(c_f * p_k)`` ``[P]`` for point heights ``z [P]`` and contact
        weights ``[F]``."""
        return (self.weight if weight is None else weight) * jnp.sqrt(
            jnp.clip(contact[jnp.asarray(self.foot)], 0.0, None) * self.bearing_shares(z, sigma)
        )

    def add_to_qp(
        self, P: jax.Array, c: jax.Array, contact: jax.Array, tfs: jax.Array, jv: jax.Array, jw: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Add the stance rows to the QP ``(P, c)`` with per-foot ``contact`` weights in [0, 1]
        (horizontal velocity of the bearing points to 0; with ``plant_weight`` the planted points down to
        the floor)."""
        foot = jnp.asarray(self.foot)
        tfs_ns = tfs[self.joint_idx]
        r_ns = jnp.einsum("kab,kb->ka", tfs_ns[:, :3, :3], self.points)
        z_ns = tfs_ns[:, 2, 3] + r_ns[:, 2]
        shares = self.bearing_shares(z_ns)
        if self._single_link_per_foot:
            fj = self.foot_joints
            # one link per foot: the share-weighted point Jacobian is the link's Jv + Jw x r at the shares'
            # mean point rb (the shares sum to 1); x and y rows of Jw x rb
            rb = jax.ops.segment_sum(shares[:, None] * r_ns, foot, num_segments=self.num_feet)
            jc = jnp.stack(
                [
                    jv[fj, 0] + jw[fj, 1] * rb[:, 2:3] - jw[fj, 2] * rb[:, 1:2],
                    jv[fj, 1] + jw[fj, 2] * rb[:, 0:1] - jw[fj, 0] * rb[:, 2:3],
                ],
                axis=1,
            ).reshape(2 * self.num_feet, -1)
        else:
            jc = jax.ops.segment_sum(
                shares[:, None, None] * point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r_ns)[:, :2],
                foot,
                num_segments=self.num_feet,
            ).reshape(2 * self.num_feet, -1)
        wj = jnp.repeat(self.weight * jnp.sqrt(jnp.clip(contact, 0.0, None)), 2)[:, None] * jc
        P = P + wj.T @ wj
        if self.plant_weight > 0:
            wp = self.point_weights(z_ns, contact, self.plant_weight, self.plant_sigma)
            wjp = wp[:, None] * (
                jv[self.joint_idx, 2] + r_ns[:, 1:2] * jw[self.joint_idx, 0] - r_ns[:, 0:1] * jw[self.joint_idx, 1]
            )
            P, c = P + wjp.T @ wjp, c - wjp.T @ (wp * (-self.plant_gain * (z_ns - self.plant_margin)))
        return P, c

    def linearize(
        self, q: jax.Array, ref: Any, tfs: jax.Array | None = None, jvw: Any = None
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The task's rows, desired velocities and weights for frax (``ref['contact']`` per foot)."""
        joint_tfs = self.robot.joint_to_world_transforms(q) if tfs is None else tfs
        tfs_ns = joint_tfs[self.joint_idx]
        r = jnp.einsum("kab,kb->ka", tfs_ns[:, :3, :3], self.points)
        z = tfs_ns[:, 2, 3] + r[:, 2]
        contact = ref["contact"] if "contact" in ref else jnp.zeros(self.num_feet, dtype=z.dtype)
        jv, jw = self.robot._joint_jacobians(joint_tfs) if jvw is None else jvw
        jac = point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r)
        jc = jax.ops.segment_sum(
            self.bearing_shares(z)[:, None, None] * jac[:, :2], jnp.asarray(self.foot), num_segments=self.num_feet
        )
        rows = [jc.reshape(2 * self.num_feet, -1)]
        vdes = [jnp.zeros(2 * self.num_feet, dtype=z.dtype)]
        wts = [jnp.repeat(self.weight * jnp.sqrt(jnp.clip(contact, 0.0, None)), 2)]
        if self.plant_weight > 0:
            rows.append(jac[:, 2])
            vdes.append(-self.plant_gain * (z - self.plant_margin))
            wts.append(self.point_weights(z, contact, self.plant_weight, self.plant_sigma))
        return jnp.concatenate(rows), jnp.concatenate(vdes), jnp.concatenate(wts)


def build_noslip_task(
    model: Any,
    foot_points: dict[str, np.ndarray],
    cl: Any,
    base_gain: float,
    floor_margin: float,
    min_weight: float = 0.0,
) -> NoSlipTask:
    """The no-slip / plant task of a ``contact_lock`` spec on the feet's floor points
    (``no_slip_points`` farthest points per foot; weight at least ``min_weight``)."""
    feet = list(foot_points)
    sole = [foot_points[f][farthest_points(foot_points[f], cl.no_slip_points)] for f in feet]
    j_ns = np.concatenate([np.full(len(p), model.link_joint_index(f)) for f, p in zip(feet, sole, strict=True)])
    return NoSlipTask(
        model.robot,
        j_ns,
        np.concatenate(sole, axis=0),
        np.concatenate([np.full(len(p), i) for i, p in enumerate(sole)]),
        weight=max(cl.no_slip_weight, min_weight),
        sigma=cl.no_slip_sigma,
        plant_weight=cl.plant_weight,
        plant_gain=base_gain if cl.plant_gain is None else cl.plant_gain,
        plant_margin=floor_margin if cl.plant_margin is None else cl.plant_margin,
        plant_sigma=cl.plant_sigma,
    )


def lag_keep_frames(keep: float, feet: Any, contact: Any | None) -> jax.Array:
    """``solver.lag_keep`` of each tracked frame ``[n]``: ``keep`` times one minus the largest contact weight
    (``contact [F]``, clipped to [0, 1]) of the feet below the frame (``feet [n, F]``, 1 where the frame is on the chain
    from the root to the foot: the root and a stance leg keep no lag while the foot is down)."""
    feet = jnp.asarray(feet)
    if contact is None or feet.shape[1] == 0:
        return jnp.full(feet.shape[0], keep)
    return keep * (1.0 - jnp.max(feet * jnp.clip(contact, 0.0, 1.0)[None], axis=1))


def lag_targets(
    tfs_f: jax.Array, prev_pos: jax.Array, prev_rmat: jax.Array, pos: jax.Array, rmat: jax.Array, keep: Any
) -> tuple[jax.Array, jax.Array]:
    """FrameTask targets that keep the share ``keep`` (scalar or ``[n]``) of each tracked frame's error at the start of
    a frame: ``tfs_f [n, 4, 4]`` are the tracked frames there, ``prev_pos [n, 3]`` / ``prev_rmat [n, 3, 3]`` their
    targets of the frame before and ``pos`` / ``rmat`` the new ones. Position: ``pos + keep (p - prev_pos)``; rotation:
    ``exp(keep e) rmat`` with ``e`` the rotation vector of ``R prev_rmat^T``."""
    from frax.utils.rotation_utils import quat_wxyz_exp, quat_wxyz_log, quat_wxyz_to_rmat, rmat_to_quat_wxyz

    k = jnp.broadcast_to(jnp.asarray(keep, dtype=tfs_f.dtype), (tfs_f.shape[0],))[:, None]
    rv = jax.vmap(lambda r: quat_wxyz_log(rmat_to_quat_wxyz(r)))(tfs_f[:, :3, :3] @ jnp.swapaxes(prev_rmat, -1, -2))
    shift = jax.vmap(lambda w: quat_wxyz_to_rmat(quat_wxyz_exp(w)))(k * rv)
    return pos + k * (tfs_f[:, :3, 3] - prev_pos), shift @ rmat


def sca_activity_xp(h_sc_all: jax.Array, act_prev: jax.Array, sc: dict[str, Any]) -> jax.Array:
    """Per-velocity-column activity in [0, 1] of the self-collision acceleration smoothing:
    1 - distance / ``near`` of the closest capsule pair the column moves, decaying by ``decay`` per frame."""
    return jnp.maximum(
        jnp.max(
            jnp.clip(1.0 - h_sc_all / sc["near"], 0.0, 1.0)[:, None]
            * jnp.asarray(sc["pair_mask"], dtype=act_prev.dtype),
            axis=0,
        ),
        sc["decay"] * act_prev,
    )


def vcap_step_xp(v_prev: jax.Array, vact_prev: jax.Array, vc: dict[str, Any], nf: int) -> tuple[jax.Array, jax.Array]:
    """Near-speed-cap acceleration smoothing: per joint the activity of the previous frame's
    speed above ``near`` of the cap (spread along the joint's chain, decaying by ``decay``) and the
    acceleration weights it gives ``(activity, weights)``; the root rows take ``root_weight``."""
    own = (
        jnp.clip(
            (jnp.max(jnp.abs(v_prev), axis=0) / jnp.asarray(vc["v_max"], dtype=v_prev.dtype) - vc["near"])
            / (1.0 - vc["near"]),
            0.0,
            1.0,
        )
        .at[:nf]
        .set(0.0)
    )
    vact = jnp.maximum(
        jnp.max(own[:, None] * jnp.asarray(vc["chain"], dtype=v_prev.dtype), axis=0).at[:nf].set(jnp.max(own)),
        vc["decay"] * vact_prev,
    )
    return vact, jnp.full(vact.shape, vc["weight"], dtype=vact.dtype).at[:nf].set(0.0).at[:3].set(
        vc["root_weight"]
    ) * vact


@jax.tree_util.register_static
class MultiStepRetargeter(Retargeter):
    """frax's :class:`~frax.ik.Retargeter` with ``steps`` differential-IK steps per frame, and the self-collision
    correction steps of ``sc_correct`` after them (:meth:`sc_correct_steps`)."""

    def __init__(self, *args: Any, steps: int = 2, sc_correct: dict | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.steps = int(steps)
        # {"caps": CapsuleSelfCollision, "frame_joints" [F], "steps", "tol" (m), "dt" (s)} or None
        self.sc_correct = sc_correct

    def sc_correct_steps(self, s: SolverState, ref: Any) -> SolverState:
        """Up to ``sc_correct["steps"]`` extra IK steps while a capsule pair overlaps by more than ``tol`` (past its
        margin): the tracked links are held where they are (the frame task's targets are their current poses, no
        velocity references), the constraints and the stance task stay, and the step integrates ``dt`` (``1 / gain``
        of the self-collision rows, which then close the overlap). The CBF rows are linear in the pose, so a fast
        approach can end a frame inside the other capsule although every IK step met its row."""
        if self.sc_correct is None:
            return s
        spec, robot = self.sc_correct, self.solver.robot
        fj = np.asarray(spec["frame_joints"])
        dt = spec["dt"]
        for _ in range(spec["steps"]):
            tfs = robot.joint_to_world_transforms(s.q)
            hold = {
                **{k: v for k, v in ref.items() if k not in ("root_vel", "v_ref", "lam_local", "v_ref_local", "dt")},
                "frame_pos": tfs[fj, :3, 3],
                "frame_rmat": tfs[fj, :3, :3],
            }
            s = jax.lax.cond(
                spec["caps"].distances(tfs)[0].min() < -spec["tol"],
                lambda st, hold=hold: self.solver.step(st, hold, dt)[0],
                lambda st: st,
                s,
            )
        return s

    def step(self, state: Any, frame: Any, dt: float) -> tuple[Any, Any]:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        ref = self.preprocess(frame)
        info = None
        for _ in range(self.steps):
            state, _, info = self.solver.step(state, ref, dt)
        return self.sc_correct_steps(state, ref), info


class SmoothState(NamedTuple):
    """Solver state of :class:`AccelSmoothRetargeter`: frax's ``q`` and QP warm start, plus each IK step's velocity
    of the previous frame (``v_prev [steps, nv]``)."""

    q: jax.Array
    qp_warm_start: tuple[jax.Array, jax.Array, jax.Array]
    v_prev: jax.Array
    act: jax.Array  # [nv] capsule-proximity activity of each velocity coordinate (SCA-local smoothing; zeros if off)
    vact: jax.Array | None = None  # [nv] speed-cap activity of each velocity coordinate (near-cap smoothing; zeros)
    tgt: tuple[jax.Array, jax.Array] | None = None  # the previous frame's FrameTask targets (lag_keep; else None)


@jax.tree_util.register_static
class AccelSmoothSolver(DiffIKSolver):
    """frax's :class:`~frax.ik.DiffIKSolver` with a joint-acceleration term: when the step's reference carries
    ``v_ref`` (the same IK step's velocity in the previous frame), the QP adds ``accel_weight * |v - v_ref|^2``
    (``accel_weight`` per velocity coordinate). Without ``v_ref`` (the first frame's convergence) the QP is frax's.

    The term damps the change of velocity between frames: a joint held by a CBF (self-collision, floor) and released
    the next frame no longer snaps back to its target in one frame. It is left out of the step cost (frax uses that
    cost only to accept the convergence steps of the first frame).

    A reference with ``lag_w`` (``solver.lag_keep``, :class:`AccelSmoothRetargeter`) multiplies the weights of the
    rows of the first task (the FrameTask) by it; the task objects are left as they are."""

    def __init__(self, *args: Any, accel_weight: Any = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.accel_weight = np.broadcast_to(np.asarray(accel_weight, dtype=float), (self.robot.nv,)).copy()

    def _qp(self, q: jax.Array, ref: Any) -> Any:
        if isinstance(ref, dict) and "lag_w" in ref:
            P, c, G, h, A, b, cost = self._qp_weighted(q, ref, ref["lag_w"])
        else:
            P, c, G, h, A, b, cost = super()._qp(q, ref)
        if isinstance(ref, dict) and "v_ref" in ref:
            # SCA-local term: near an active capsule pair (and for a few frames after) the joints of its two chains
            # are pulled toward their previous-frame velocity; near-cap term: likewise the joints near their speed
            # cap and their chains (they ease into and out of the cap), and the root translation (it eases through
            # the cap instead of popping to make up the legs' lag)
            lam = jnp.asarray(self.accel_weight)
            P, c = P + jnp.diag(lam), c - lam * ref["v_ref"]
        if isinstance(ref, dict) and "lam_local" in ref:  # SCA-local term (AccelSmoothRetargeter)
            P, c = P + jnp.diag(ref["lam_local"]), c - ref["lam_local"] * ref["v_ref_local"]
        return P, c, G, h, A, b, cost

    def _qp_weighted(self, q: jax.Array, ref: Any, w0: jax.Array) -> Any:
        """frax's ``DiffIKSolver._qp`` with the row weights of the first task multiplied by ``w0``."""
        robot = self.robot
        Js, v_des, ws = zip(*(task.linearize(q, ref) for task in self.tasks), strict=True)
        ws = (jnp.broadcast_to(ws[0], w0.shape) * w0, *ws[1:])
        w = jnp.concatenate([jnp.broadcast_to(wi, vi.shape) for wi, vi in zip(ws, v_des, strict=True)])
        WJ = w[:, None] * jnp.concatenate(Js)
        w_v_des = w * jnp.concatenate(v_des)
        task_error = jnp.sum(w_v_des**2)
        P = WJ.T @ WJ + jnp.diag(self.regularization + self.damping * task_error)
        c = -w_v_des @ WJ
        Gs, hs = [jnp.zeros((0, robot.nv))], [jnp.zeros(0)]
        for con in self.inequalities:
            G, h = con.rows(q, ref)
            Gs.append(G)
            hs.append(h)
        G, h = jnp.concatenate(Gs), jnp.concatenate(hs)
        cost = task_error + jnp.maximum(-h, 0.0) @ self.penalty
        A = b = None
        if self.equalities:
            from frax.ik.solver import DEFAULT_PENALTY

            As, bs = zip(*(con.rows(q, ref) for con in self.equalities), strict=True)
            A, b = jnp.concatenate(As), jnp.concatenate(bs)
            cost += DEFAULT_PENALTY * jnp.sum(jnp.abs(b))
        return P, c, G, h, A, b, cost

    def solve(
        self, q: jax.Array, ref: Any, qp_warm_start: tuple[jax.Array, jax.Array, jax.Array]
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array], SolverInfo]:
        """One IK step: the QP of :meth:`_qp` solved with ElastiQP, warm-started."""
        P, c, G, h, A, b, cost = self._qp(q, ref)
        res = eqp.solve(
            P,
            c,
            G,
            h,
            penalty=self.penalty,
            A=A,
            b=b,
            eps_abs=self.solver_tol,
            warm_start=qp_warm_start if self.warm_start else None,
            target_kappa=0.0,
            ruiz=False,
        )
        return res.x, (res.x, res.y, res.z), SolverInfo(res.iters, res.converged, cost)


@jax.tree_util.register_static
class AccelSmoothRetargeter(MultiStepRetargeter):
    """:class:`MultiStepRetargeter` for :class:`AccelSmoothSolver`: the state also carries each IK step's velocity of
    the previous frame, and IK step ``k`` of a frame is pulled toward IK step ``k``'s velocity of the frame before
    (zero before the second frame)."""

    def __init__(
        self, *args: Any, sca: dict | None = None, vcap: dict | None = None, lag: dict | None = None, **kwargs: Any
    ) -> None:
        super().__init__(*args, **kwargs)
        self.sca = sca  # SCA-local smoothing: {"caps", "pair_mask" [P, nv], "weight", "near", "decay"} or None
        # near-cap smoothing: {"v_max" [nv] per IK step (inf: none), "chain" [nv, nv], "weight", "root_weight", "near",
        # "decay"} or None
        self.vcap = vcap
        # tracking-error inertia (solver.lag_keep): {"keep", "feet" [n, F], "frame_joints" [n]} or None
        self.lag = lag

    def init(self, frame: Any) -> tuple[Any, Any]:
        """frax's first-frame convergence, with the smoothing state (previous step velocities,
        activities) set to zero."""
        state, iters = super().init(frame)
        nv = self.solver.robot.nv
        z = jnp.zeros(self.solver.robot.nv, dtype=state.q.dtype)
        tgt = None
        if self.lag is not None:
            ref0 = self.preprocess(frame)
            tgt = (ref0["frame_pos"], ref0["frame_rmat"])
        v0 = jnp.zeros((self.steps, nv), dtype=state.q.dtype)
        return SmoothState(state.q, state.qp_warm_start, v0, z, z, tgt), iters

    def cap_activity(self, v_prev: jax.Array, vact_prev: jax.Array) -> jax.Array:
        """Near-cap smoothing: activity ``[nv]`` of each velocity coordinate. A joint whose speed in an IK step of the
        previous frame reached ``near`` of its cap (``v_prev [steps, nv]`` against the per-step ``v_max``) is active
        by ``clip((|v| / v_max - near) / (1 - near), 0, 1)``; the activity spreads to the joints of its kinematic chain
        (``chain``: its ancestors and descendants, the joints that take up its lag) and is held by ``decay`` per
        frame. The floating base coordinates get the largest activity of any joint."""
        return vcap_step_xp(v_prev, vact_prev, self.vcap, self.solver.robot.nv_floating)[0]

    def cap_weights(self, vact: jax.Array) -> jax.Array:
        """Per-coordinate weights ``[nv]`` of the near-cap term: ``weight`` on the joints and ``root_weight`` on the
        root translation (``v[:3]``; none on the root rotation), times their activity."""
        nf = self.solver.robot.nv_floating
        return (
            jnp.full(vact.shape, self.vcap["weight"], dtype=vact.dtype)
            .at[:nf]
            .set(0.0)
            .at[:3]
            .set(self.vcap["root_weight"])
            * vact
        )

    def step(self, state: Any, frame: Any, dt: float) -> tuple[Any, Any]:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        ref = self.preprocess(frame)
        s = SolverState(q=state.q, qp_warm_start=state.qp_warm_start)
        info = None
        vs = []
        ref_track = ref
        if self.lag is not None:  # the targets keep lag_keep of the error left at the end of the last frame
            tfs_f = self.solver.robot.joint_to_world_transforms(state.q)[np.asarray(self.lag["frame_joints"])]
            keep = lag_keep_frames(self.lag["keep"], self.lag["feet"], ref.get("contact"))
            lp, lr = lag_targets(tfs_f, *state.tgt, ref["frame_pos"], ref["frame_rmat"], keep)
            ref_track = {**ref, "frame_pos": lp, "frame_rmat": lr, "lag_w": jnp.repeat(1.0 / jnp.sqrt(1.0 - keep), 6)}
        act = (
            sca_activity_xp(
                self.sca["caps"].distances(self.solver.robot.joint_to_world_transforms(state.q))[0], state.act, self.sca
            )
            if self.sca is not None
            else state.act
        )
        vact0 = state.vact if state.vact is not None else jnp.zeros_like(state.act)
        vact, lam_cap = (
            vcap_step_xp(state.v_prev, vact0, self.vcap, self.solver.robot.nv_floating)
            if self.vcap is not None
            else (vact0, 0.0)
        )
        for k in range(self.steps):
            # root velocity reference: the root target's velocity in the first IK step (the one that moves the root
            # to the new target), zero in the later steps of a frame (they only correct)
            v_ref = (
                state.v_prev[k].at[:3].set(ref["root_vel"] if k == 0 else jnp.zeros(3, state.q.dtype))
                if "root_vel" in ref
                else state.v_prev[k]
            )
            local = {}
            if self.sca is not None or self.vcap is not None:
                # SCA-local term: near an active capsule pair (and for a few frames after) the joints of its two
                # chains are pulled toward their previous-frame velocity; near-cap term: likewise the joints near
                # their speed cap and their chains (they ease into and out of the cap), and the root translation (it
                # eases through the cap instead of popping to make up the legs' lag)
                local = {
                    "lam_local": (self.sca["weight"] * act if self.sca is not None else jnp.zeros_like(act)) + lam_cap,
                    "v_ref_local": state.v_prev[k],
                }
                ref = {**ref, **local}
            step_ref = {**ref_track, **local, "v_ref": v_ref, "dt": jnp.asarray(dt, s.q.dtype)}
            s, v, info = self.solver.step(s, step_ref, dt)
            vs.append(v)
        s = self.sc_correct_steps(s, ref)
        tgt = (ref["frame_pos"], ref["frame_rmat"]) if self.lag is not None else state.tgt
        return SmoothState(s.q, s.qp_warm_start, jnp.stack(vs), act, vact, tgt), info


__all__ = [
    "AccelSmoothRetargeter",
    "AccelSmoothSolver",
    "CapsuleSelfCollision",
    "LinkPairSelfCollision",
    "LinkPointFloorConstraint",
    "MultiStepRetargeter",
    "NoSlipTask",
    "NullspacePostureTask",
    "PointFloorConstraint",
    "SmoothState",
    "build_capsule_self_collision",
    "build_noslip_task",
    "build_sole_floor_specs",
    "k_smallest_1d",
    "lag_keep_frames",
    "lag_targets",
    "point_jacobians",
    "resolve_humanoid_limits_and_damping",
    "sca_activity_xp",
    "segment_closest_points",
    "sole_floor_rows",
    "vcap_step_xp",
    "zero_pose_sphere_contact",
]
