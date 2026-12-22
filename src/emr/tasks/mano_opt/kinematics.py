"""MANO linear blend skinning in JAX with closed-form Jacobian rows (51 DoF per frame).

A frame is moved by ``delta [51]``: the wrist translation (m, world), then one rotation vector per joint applied on the
left of the joint's input rotation, ``R_j = exp(delta_j) R_j0`` (the wrist's in the world, a finger joint's in its
parent). ``delta = 0`` is the input frame, so priors and temporal differences of ``delta`` are linear in it.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from emr.solvers.jax_setup import configure_jax_env, enable_x64

configure_jax_env()

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from emr.geometry import so3  # noqa: E402
from emr.human.mano import MANO_NUM_JOINTS, MANO_TIP_VERTEX_IDS  # noqa: E402

enable_x64()

NUM_DOF = 3 + 3 * MANO_NUM_JOINTS
PARENTS = np.array([-1] + [0 if s == 0 else 3 * f + s for f in range(5) for s in range(3)])
MOVES = np.array(
    [[j == 0 or (n >= j and (n - 1) // 3 == (j - 1) // 3) for j in range(MANO_NUM_JOINTS)] for n in range(16)]
)
PALM_CAPSULES = 4
CAPSULE_PART = np.array(list(range(1, MANO_NUM_JOINTS)) + [0] * PALM_CAPSULES)
CAPSULE_RADIUS_QUANTILE = 0.35
EDGE_POINTS = 1400


class HandModel(NamedTuple):
    """A shaped MANO hand (leaves of fixed shapes: every hand runs the same compiled programs).

    The surface is sampled at ``P`` points: the 778 vertices, then the middles of the ``EDGE_POINTS`` longest edges
    (MANO's edges reach 24 mm, so an object's rim fits between two vertices). ``ends [P, 2]``: each point's two vertices
    (a vertex twice), ``weights [P, 16]``: the skinning weights, averaged over them.
    """

    template: Any
    posedirs: Any
    weights: Any
    ends: Any
    joints: Any
    capsule_ends: Any
    capsule_radius: Any


class Posed(NamedTuple):
    """One frame of a hand: local joint rotations ``R``, world part rotations ``G`` and joint origins ``o``, the parts'
    rest-to-world offsets ``c`` (``y = G p + c``); ``J_local_j``, ``J_world_j``: the angular velocity of joint ``j`` per
    unit of ``delta_j`` in its parent's frame and in the world.
    """

    R: Any
    G: Any
    o: Any
    c: Any
    J_local: Any
    J_world: Any


def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    s = np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - a - s[:, None] * ab, axis=1)


def hand_model(mano: Any) -> HandModel:
    """:class:`HandModel` of a MANO layer (``emr.human.mano.load_mano_numpy``; its template carries the shape)."""
    template, weights = np.asarray(mano.v_template, np.float64), np.asarray(mano.lbs_weights, np.float64)
    parents = np.asarray(mano.parents)[1:]
    if not np.array_equal(parents, PARENTS[1:]):
        raise ValueError("expected MANO's joint tree (a wrist and five three-joint fingers)")
    joints, part = np.asarray(mano.J_regressor, np.float64) @ template, weights.argmax(1)
    tips = dict(zip((13, 1, 4, 10, 7), MANO_TIP_VERTEX_IDS, strict=True))
    capsule_ends, radius = [], []
    for n in range(1, MANO_NUM_JOINTS):
        distal = n % 3 == 0
        capsule_ends.append((joints[n], template[tips[n - 2]] if distal else joints[n + 1]))
        radius.append(np.quantile(_segment_distance(template[part == n], *capsule_ends[-1]), CAPSULE_RADIUS_QUANTILE))
        if distal:
            axis = capsule_ends[-1][1] - capsule_ends[-1][0]
            shrink = max(0.0, 1.0 - radius[-1] / np.linalg.norm(axis))
            capsule_ends[-1] = (capsule_ends[-1][0], capsule_ends[-1][0] + shrink * axis)
    palm = template[part == 0]
    for knuckle in (1, 4, 7, 10):
        capsule_ends.append((joints[0], joints[knuckle]))
    reach = np.stack([_segment_distance(palm, a, b) for a, b in capsule_ends[-PALM_CAPSULES:]])
    radius += [np.quantile(reach[k][reach.argmin(0) == k], CAPSULE_RADIUS_QUANTILE) for k in range(PALM_CAPSULES)]
    posedirs = np.asarray(mano.posedirs, np.float64).reshape(len(mano.posedirs), -1)
    edges = np.unique(np.sort(np.asarray(mano.faces)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0)
    longest = np.argsort(-np.linalg.norm(template[edges[:, 0]] - template[edges[:, 1]], axis=1))[:EDGE_POINTS]
    vertices = np.arange(len(template))
    pairs = np.concatenate([np.stack([vertices, vertices], 1), edges[longest]])
    leaves = (template, posedirs, weights[pairs].mean(1), pairs, joints, capsule_ends, radius)
    return HandModel(*(np.asarray(x, np.int32 if x is pairs else np.float32) for x in leaves))


def left_jacobian(w: Any) -> Any:
    """``J_l(w)``: ``exp(w + dw) = exp(J_l(w) dw) exp(w)`` to first order, for rotation vectors ``w[..., 3]``."""
    th2 = jnp.sum(w * w, -1)[..., None, None]
    small = th2 < 1e-6
    safe = jnp.where(small, 1.0, th2)
    th = jnp.sqrt(safe)
    b = jnp.where(small, 0.5 - th2 / 24.0, (1.0 - jnp.cos(th)) / safe)
    c = jnp.where(small, 1.0 / 6.0 - th2 / 120.0, (th - jnp.sin(th)) / (safe * th))
    K = so3.skew(w, jnp)
    return jnp.eye(3, dtype=w.dtype) + b * K + c * (K @ K)


def pose(hand: HandModel, R0: Any, t0: Any, delta: Any) -> Posed:
    """Forward kinematics of one frame: input joint rotations ``R0 [16, 3, 3]``, wrist translation ``t0 [3]``."""
    w = delta[3:].reshape(MANO_NUM_JOINTS, 3)
    R, J = so3.rodrigues(w, jnp) @ R0, hand.joints
    G, o = [R[0][None]], [(J[0] + t0 + delta[:3])[None]]
    parent_G, parent_o, parent_J = G[0], o[0], J[:1]
    levels_G, levels_o, levels_P = [], [], []
    for s in range(3):
        idx = np.arange(1 + s, MANO_NUM_JOINTS, 3)
        o_s = parent_o + jnp.einsum("...ij,...j->...i", jnp.broadcast_to(parent_G, (5, 3, 3)), J[idx] - parent_J)
        G_s = parent_G @ R[idx]
        levels_P.append(jnp.broadcast_to(parent_G, (5, 3, 3)))
        levels_G.append(G_s)
        levels_o.append(o_s)
        parent_G, parent_o, parent_J = G_s, o_s, J[idx]

    def _interleave(xs: list[Any]) -> Any:
        return jnp.stack(xs, 1).reshape(15, *xs[0].shape[1:])

    G_all, o_all = jnp.concatenate([G[0], _interleave(levels_G)]), jnp.concatenate([o[0], _interleave(levels_o)])
    parent = jnp.concatenate([jnp.eye(3, dtype=G_all.dtype)[None], _interleave(levels_P)])
    c = o_all - jnp.einsum("nij,nj->ni", G_all, J)
    J_local = left_jacobian(w)
    return Posed(R, G_all, o_all, c, J_local, parent @ J_local)


def rest_points(hand: HandModel, R: Any) -> Any:
    """Rest-pose vertices ``[V, 3]`` with MANO's pose blend shapes of the local joint rotations ``R``."""
    feature = (R[1:] - jnp.eye(3, dtype=R.dtype)).reshape(-1)
    return hand.template + (feature @ hand.posedirs).reshape(-1, 3)


def skin(hand: HandModel, posed: Posed, rest: Any) -> Any:
    """World vertices ``[V, 3]``."""
    M = hand.weights[: len(rest)] @ jnp.concatenate([posed.G.reshape(16, 9), posed.c], 1)
    return jnp.einsum("vij,vj->vi", M[:, :9].reshape(-1, 3, 3), rest) + M[:, 9:]


def at_points(hand: HandModel, v: Any) -> Any:
    """Values ``v [V, 3]`` of the vertices at the surface points ``[P, 3]``."""
    return jnp.concatenate([v, 0.5 * (v[hand.ends[len(v) :, 0]] + v[hand.ends[len(v) :, 1]])])


def point_rows(hand: HandModel, posed: Posed, rest: Any, idx: Any, g: Any, blend_shapes: bool = True) -> Any:
    """``[M, 51]``: derivative of ``g_m . x_m`` in ``delta`` for the surface points ``idx [M]`` and directions ``g [M,
    3]``; ``rest [V, 3]``: the rest vertices. Exact at vertices; an edge's middle is skinned with its mean weights.

    Joint ``j`` turning with angular velocity ``u`` moves a vertex by ``u x (m_j - s_j o_j)``, where ``m_j`` and ``s_j``
    sum its skinned part positions and weights over the parts ``j`` carries; the pose blend shapes add the gradient
    pulled back through the blended rotation. ``blend_shapes=False`` leaves that second part out.
    """
    w, ends = hand.weights[idx], hand.ends[idx]
    p = rest[ends].mean(1)
    y = w[..., None] * (jnp.einsum("nij,mj->mni", posed.G, p) + posed.c)
    chain_y, chain_w = y[:, 1:].reshape(-1, 5, 3, 3), w[:, 1:].reshape(-1, 5, 3)

    def _tail(x: Any) -> Any:
        return jnp.stack([x[:, :, 0] + x[:, :, 1] + x[:, :, 2], x[:, :, 1] + x[:, :, 2], x[:, :, 2]], 2)

    m = jnp.concatenate([y.sum(1, keepdims=True), _tail(chain_y).reshape(-1, 15, 3)], 1)
    s = jnp.concatenate([w.sum(1, keepdims=True), _tail(chain_w).reshape(-1, 15)], 1)
    torque = jnp.cross(m - s[..., None] * posed.o, g[:, None])
    rows = jnp.einsum("mni,nij->mnj", torque, posed.J_world)
    if blend_shapes:
        M = jnp.einsum("mn,nij->mij", w, posed.G)
        pull = jnp.einsum("mij,mi->mj", M, g)
        dirs = hand.posedirs.T.reshape(-1, 3, 135)[ends].mean(1)
        K = jnp.einsum("mi,mik->mk", pull, dirs).reshape(-1, 15, 3, 3)
        axial = jnp.cross(posed.R[1:][None], K, axisa=-2, axisb=-2, axisc=-1).sum(-2)
        rows = rows.at[:, 1:].add(jnp.einsum("mni,nij->mnj", axial, posed.J_local[1:]))
    return jnp.concatenate([g, rows.reshape(-1, 48)], 1)


def capsule_points(hand: HandModel, posed: Posed) -> Any:
    """World end points ``[19, 2, 3]`` of the finger and palm capsules."""
    return jnp.einsum("cij,cej->cei", posed.G[CAPSULE_PART], hand.capsule_ends) + posed.c[CAPSULE_PART][:, None]


def rigid_rows(posed: Posed, part: Any, x: Any, g: Any) -> Any:
    """``[M, 51]``: derivative of ``g_m . x_m`` for points ``x [M, 3]`` fixed to the parts ``part [M]``."""
    torque = jnp.cross(x[:, None] - posed.o, g[:, None]) * jnp.asarray(MOVES, x.dtype)[part][..., None]
    return jnp.concatenate([g, jnp.einsum("mni,nij->mnj", torque, posed.J_world).reshape(-1, 48)], 1)
