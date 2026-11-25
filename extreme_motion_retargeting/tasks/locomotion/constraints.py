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
* :class:`MultiStepRetargeter`: frax's :class:`~frax.ik.Retargeter` taking ``steps`` differential-IK
  steps per frame (frax takes one).
* :class:`PointFloorConstraint`: the floor CBF ``h = z - margin`` on points fixed in link frames
  (frax's :class:`~frax.ik.FloorConstraint` on spheres, with analytic point Jacobians), for the
  ``floor_points`` of a sphere set (mesh feet).
* :class:`NoSlipTask`: a task on the horizontal velocity of the feet's floor points while the
  human foot is in contact (per-step contact weights in the reference, key ``"contact"``), and
  optionally on their height (foot plant: the bearing points are drawn to the floor).

They use frax internals of the pinned v0.2.0 (``_joint_jacobians``, ``_self_collision_jacobian``).
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from frax.ik import Retargeter, SelfCollisionConstraint
from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
from frax.ik.tasks import Task
from frax.utils.spatial_utils import point_jacobians
from frax.utils.transform_utils import transform_points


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

    def __init__(self, robot: Any, max_rows: int | None = None, gain: float = 10.0, penalty: float | None = None,
                 margin: Any = 0.0, pairs_per_link: int = 1, multi_links: int | None = None) -> None:
        kwargs = {} if penalty is None else {"penalty": penalty}
        super().__init__(robot, max_rows=None, gain=gain, margin=0.0, **kwargs)
        margin = np.asarray(margin, dtype=np.float64)
        if margin.ndim and margin.shape != (len(np.asarray(robot.sc_pairs)),):
            raise ValueError(f"margin: one value per sphere pair ({len(np.asarray(robot.sc_pairs))}), got {margin.shape}")
        self.margin = float(margin) if not margin.ndim else margin
        if robot.has_root_collision_data:
            raise ValueError("LinkPairSelfCollision: spheres fixed to the root are not supported")
        self.blocks = self._link_pair_blocks(robot)
        self.num_link_pairs = len(self.blocks["a"])
        self._set_num_rows(self.num_link_pairs, max_rows)
        self.pairs_per_link = max(1, int(pairs_per_link))
        self.multi_links = self.num_rows if multi_links is None else min(int(multi_links), self.num_rows)
        if self.pairs_per_link > 1:
            self.num_rows += self.multi_links * (self.pairs_per_link - 1)

    def _link_pair_blocks(self, robot: Any) -> dict[str, Any]:
        """Dense layout of the sphere pairs: frax keeps each frame's spheres padded to ``[nv, K, 3]``;
        every link pair becomes a ``[K, K]`` block of all its sphere pairs, the pairs that are not
        self-collision pairs (and the padding) masked to ``h = +inf``. Per block: the summed radii plus
        the pair's tolerance and margin, and the index of each entry in ``robot.sc_pairs``."""
        pairs = np.asarray(robot.sc_pairs)
        k = np.asarray(robot.padded_collision_positions).shape[1]
        flat = np.asarray(robot.collision_slice_indices)
        frame, slot = flat // k, flat % k
        a, b = frame[pairs[:, 0]], frame[pairs[:, 1]]
        sa, sb = slot[pairs[:, 0]], slot[pairs[:, 1]]
        swap = a > b
        a, b, sa, sb = np.where(swap, b, a), np.where(swap, a, b), np.where(swap, sb, sa), np.where(swap, sa, sb)
        if np.any(a == b):
            raise ValueError("a self-collision pair inside one frame")
        link_pairs, lp = np.unique(np.stack([a, b], axis=1), axis=0, return_inverse=True)
        lp = lp.reshape(-1)
        n = len(link_pairs)
        radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)
        offset = radii[pairs[:, 0]] + radii[pairs[:, 1]] + np.asarray(robot.sc_tols, dtype=np.float64) + \
            np.broadcast_to(np.asarray(self.margin, dtype=np.float64), (len(pairs),))
        offsets = np.full((n, k, k), -np.inf)  # h = d - offset: +inf where there is no pair
        offsets[lp, sa, sb] = offset
        index = np.zeros((n, k, k), dtype=np.int64)
        index[lp, sa, sb] = np.arange(len(pairs))
        return {"a": link_pairs[:, 0], "b": link_pairs[:, 1], "offsets": offsets.reshape(n, k * k),
                "index": index.reshape(n, k * k)}

    def closest_per_link_pair(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Per link pair: the smallest ``h`` and the index (into ``sc_pairs``) of its sphere pair, from
        the dense blocks. Also returns the sphere centres ``[N, 3]`` for the Jacobian."""
        bl = self.blocks
        padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)  # [nv, K, 3]
        pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
        p = padded - joint_tfs[0, :3, 3]  # near the origin, for the |x|^2 + |y|^2 - 2 x.y form below
        pa, pb = p[bl["a"]], p[bl["b"]]  # [L, K, 3]
        d2 = (jnp.sum(pa * pa, -1)[:, :, None] + jnp.sum(pb * pb, -1)[:, None, :]
              - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb))
        h = jnp.sqrt(jnp.maximum(d2, 0.0)).reshape(len(bl["a"]), -1) - bl["offsets"]
        if self.pairs_per_link > 1:  # the whole [L, K * K] blocks; rows() picks the extra pairs
            return h, jnp.asarray(bl["index"]), pos
        arg = jnp.argmin(h, axis=1)
        idx = jnp.take_along_axis(jnp.asarray(bl["index"]), arg[:, None], axis=1)[:, 0]
        return jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0], idx, pos

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        h_min, idx, pos = self.closest_per_link_pair(joint_tfs)
        if self.pairs_per_link > 1:  # h_min, idx: the whole blocks [L, K * K]
            h_block, index = h_min, idx
            arg = jnp.argmin(h_block, axis=1)
            h1 = jnp.take_along_axis(h_block, arg[:, None], axis=1)[:, 0]
            i1 = jnp.take_along_axis(index, arg[:, None], axis=1)[:, 0]
            # link pairs chosen by their closest sphere pair, closest first
            n_sel = self.num_link_pairs if self.max_rows is None else self.max_rows
            sel = jax.lax.top_k(-h1, n_sel)[1]
            multi = sel[: self.multi_links]
            extra = jax.lax.top_k(-h_block[multi], self.pairs_per_link)[1][:, 1:]  # the next closest pairs
            keep = jnp.concatenate([i1[sel], jnp.take_along_axis(index[multi], extra, axis=1).reshape(-1)])
        else:
            keep = idx if self.max_rows is None else idx[jax.lax.top_k(-h_min, self.max_rows)[1]]
        # h of the kept pairs, exactly as frax computes it (the dense form only selects them)
        pairs = jnp.asarray(self.robot.sc_pairs)[keep]
        margin = self.margin if np.ndim(self.margin) == 0 else jnp.asarray(self.margin)[keep]
        h_keep = (jnp.linalg.norm(pos[pairs[:, 1]] - pos[pairs[:, 0]], axis=-1) - jnp.asarray(self.radii)[pairs[:, 0]]
                  - jnp.asarray(self.radii)[pairs[:, 1]] - jnp.asarray(self.robot.sc_tols)[keep] - margin)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        jac = self.robot._self_collision_jacobian(joint_tfs, jv, jw, pos, keep)
        return -jac, self.gain * h_keep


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

    def __init__(self, robot: Any, joint_idx: Any, points: Any, max_rows: int | None = None, gain: float = 10.0,
                 penalty: float = DEFAULT_PENALTY, margin: float = 0.0) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(self.joint_idx) != len(self.points) or not len(self.points):
            raise ValueError("PointFloorConstraint needs one joint index per point and at least one point")
        self.gain, self.penalty, self.margin = gain, penalty, margin
        n = len(self.points)
        self.max_rows = None if max_rows is None or max_rows >= n else int(max_rows)
        self.num_rows = n if self.max_rows is None else self.max_rows

    def heights(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """World heights of the points and their offsets from their frames' origins (world frame)."""
        tfs = joint_tfs[self.joint_idx]
        r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
        return tfs[:, 2, 3] + r[:, 2], r

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        z, r = self.heights(joint_tfs)
        h = z - self.margin
        keep = slice(None) if self.max_rows is None else jax.lax.top_k(-h, self.max_rows)[1]
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        jac = point_jacobians(jv[self.joint_idx][keep], jw[self.joint_idx][keep], r[keep])
        return -jac[:, 2], self.gain * h[keep]


@jax.tree_util.register_static
class MultiStepRetargeter(Retargeter):
    """frax's :class:`~frax.ik.Retargeter` with ``steps`` differential-IK steps per frame."""

    def __init__(self, *args: Any, steps: int = 2, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.steps = int(steps)

    def step(self, state: Any, frame: Any, dt: float) -> tuple[Any, Any]:
        ref = self.preprocess(frame)
        info = None
        for _ in range(self.steps):
            state, _, info = self.solver.step(state, ref, dt)
        return state, info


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

    def __init__(self, robot: Any, joint_idx: Any, points: Any, foot: Any, weight: float = 1.0,
                 sigma: float = 0.01, plant_weight: float = 0.0, plant_gain: float = 30.0,
                 plant_margin: float = 0.0, plant_sigma: float | None = None) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        self.foot = np.asarray(foot, dtype=np.int64).reshape(-1)
        if not (len(self.joint_idx) == len(self.points) == len(self.foot)) or not len(self.points):
            raise ValueError("NoSlipTask needs one joint index and foot per point and at least one point")
        self.num_feet = int(self.foot.max()) + 1
        self.weight, self.sigma = float(weight), float(sigma)
        self.plant_weight, self.plant_gain, self.plant_margin = float(plant_weight), float(plant_gain), float(plant_margin)
        self.plant_sigma = self.sigma if plant_sigma is None else float(plant_sigma)
        # frax takes the largest term gain for its convergence step; the velocity rows have no target
        self.gain = self.plant_gain if self.plant_weight > 0 else 0.0
        self.num_rows = 2 * self.num_feet + (len(self.points) if self.plant_weight > 0 else 0)

    def bearing_shares(self, z: jax.Array, sigma: float | None = None) -> jax.Array:
        """``p_k [P]``: each point's share of its foot's bearing, from the point heights ``z [P]``."""
        foot = jnp.asarray(self.foot)
        z_low = jax.ops.segment_min(z, foot, num_segments=self.num_feet)
        e = jnp.exp(-(z - z_low[foot]) / (self.sigma if sigma is None else sigma))
        return e / jax.ops.segment_sum(e, foot, num_segments=self.num_feet)[foot]

    def point_weights(self, z: jax.Array, contact: jax.Array, weight: float | None = None,
                      sigma: float | None = None) -> jax.Array:
        """Per-point weights ``weight * sqrt(c_f * p_k)`` ``[P]`` for point heights ``z [P]`` and contact
        weights ``[F]``."""
        p = self.bearing_shares(z, sigma)
        c = jnp.clip(contact[jnp.asarray(self.foot)], 0.0, None)
        return (self.weight if weight is None else weight) * jnp.sqrt(c * p)

    def linearize(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        tfs = joint_tfs[self.joint_idx]
        r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
        z = tfs[:, 2, 3] + r[:, 2]
        contact = ref["contact"] if "contact" in ref else jnp.zeros(self.num_feet, dtype=z.dtype)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        jac = point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r)
        p = self.bearing_shares(z)
        jc = jax.ops.segment_sum(p[:, None, None] * jac[:, :2], jnp.asarray(self.foot), num_segments=self.num_feet)
        rows = [jc.reshape(2 * self.num_feet, -1)]
        vdes = [jnp.zeros(2 * self.num_feet, dtype=z.dtype)]
        wts = [jnp.repeat(self.weight * jnp.sqrt(jnp.clip(contact, 0.0, None)), 2)]
        if self.plant_weight > 0:
            rows.append(jac[:, 2])
            vdes.append(-self.plant_gain * (z - self.plant_margin))
            wts.append(self.point_weights(z, contact, self.plant_weight, self.plant_sigma))
        return jnp.concatenate(rows), jnp.concatenate(vdes), jnp.concatenate(wts)


__all__ = ["LinkPairSelfCollision", "MultiStepRetargeter", "NoSlipTask", "PointFloorConstraint"]
