"""Per-frame one-sided bounds of the MANO optimization and their Gauss-Newton normal equations.

Penetration, contact, finger spacing and hand spacing are all rows ``violation <= 0`` in mm: ``violation(step) = J step
+ e``, weighted by ``w`` and squared through a softplus of width ``SOFT_MM``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from emr.solvers.jax_setup import configure_jax_env, enable_x64

configure_jax_env()

import functools  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from emr.human.regions import NUM_REGIONS  # noqa: E402
from emr.tasks.dexterous.surface_polish import sample_grid  # noqa: E402
from emr.tasks.mano_opt import kinematics as kin  # noqa: E402

enable_x64()

MM, SOFT_MM = 1000.0, 0.2
DEEP_PER_PATCH, MAX_CONTACTS, MAX_FINGER_PAIRS, MAX_HAND_PAIRS = 4, 64, 16, 8
CONTACT_FULL_MM, FREE_GAP_MM, GAP_SLACK_MM = 1.0, 2.0, 0.3
PATCHES, PATCH_POINTS = 26, 160
NUM_CAPSULES = len(kin.CAPSULE_PART)


def _finger_pairs() -> np.ndarray:
    """Capsule pairs that must not overlap: different fingers, and the palm with every non-proximal segment."""
    finger = [c // 3 if c < 15 else -1 for c in range(NUM_CAPSULES)]
    pairs = [
        (a, b)
        for a in range(NUM_CAPSULES)
        for b in range(a + 1, NUM_CAPSULES)
        if finger[a] != finger[b] and not (finger[b] == -1 and a % 3 == 0)
    ]
    return np.array(pairs).T


FINGER_PAIRS = _finger_pairs()
HAND_PAIRS = np.array([(a, b) for a in range(NUM_CAPSULES) for b in range(NUM_CAPSULES)]).T


class Grid(NamedTuple):
    """The distance grid of one object body (``surface_polish.grid_args``), shared by all frames."""

    values: Any
    shape: Any
    origin: Any
    spacing: Any


class Frame(NamedTuple):
    """Inputs of one frame: the input hand pose, the poses of the ``K`` object bodies (``Ro [K, 3, 3]``, ``po [K, 3]``)
    and the other hand's capsule end points and radii (``None`` without one).
    """

    R0: Any
    t0: Any
    Ro: Any
    po: Any
    other_ends: Any = None
    other_radius: Any = None


class Hand(NamedTuple):
    """One frame of the hand at some correction: kinematics, rest vertices ``[V, 3]``, world surface points ``x [P, 3]``
    (vertices first), their signed distances ``d [P]`` (mm) to the object and the capsules' world end points ``ends
    [19, 2, 3]``.
    """

    posed: kin.Posed
    rest: Any
    x: Any
    d: Any
    ends: Any


class Reference(NamedTuple):
    """What the input frame fixes: contact vertices with their targets and weights, and the capsule gaps to keep."""

    contact: Any
    contact_mm: Any
    contact_weight: Any
    finger_gap: Any
    hand_gap: Any


class Rows(NamedTuple):
    """Linearized bounds ``J [M, 51]`` (mm per unit), violations ``e [M]`` (mm) and weights ``w [M]``."""

    J: Any
    e: Any
    w: Any


def patch_table(region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(point ids [N, 160], valid [N, 160])``: the surface points of every hand region, large regions (the palm) cut
    into several patches. The shape is the same for every hand, which keeps the compiled programs.
    """
    ids = [np.flatnonzero(region == r) for r in range(NUM_REGIONS)]
    patches = [p for i in ids for p in np.array_split(i, -(-len(i) // PATCH_POINTS))]
    rows = max(PATCHES, len(patches))
    table, valid = np.zeros((rows, PATCH_POINTS), np.int32), np.zeros((rows, PATCH_POINTS), bool)
    for k, p in enumerate(patches):
        table[k, : len(p)], valid[k, : len(p)] = p, True
    return table, valid


def signed_distance_mm(bodies: tuple[Grid, ...], frame: Frame, x: Any) -> Any:
    """Signed distance (mm, negative inside) of world points ``x [N, 3]`` to the nearest object body."""
    per_body = [sample_grid(*g, (x - frame.po[k]) @ frame.Ro[k]) for k, g in enumerate(bodies)]
    return MM * functools.reduce(jnp.minimum, per_body)


def distance_gradient(bodies: tuple[Grid, ...], frame: Frame, x: Any) -> Any:
    """Gradient ``[N, 3]`` of :func:`signed_distance_mm` (mm per m), in closed form: reverse-mode differentiation of
    the grid reads takes twice as long.
    """
    values, gradients = [], []
    for k, grid in enumerate(bodies):
        node = ((x - frame.po[k]) @ frame.Ro[k] - grid.origin) / grid.spacing
        g = jnp.clip(node, 0.0, grid.shape - 1.0001)
        i = jnp.floor(g).astype(jnp.int32)
        (wx, wy, wz), (ny, nz) = (g - i).T, (jnp.int32(n) for n in grid.shape[1:])
        base = (i[:, 0] * ny + i[:, 1]) * nz + i[:, 2]
        c = [[[grid.values[base + (dx * ny + dy) * nz + dz] for dz in (0, 1)] for dy in (0, 1)] for dx in (0, 1)]
        along_z = [[c[dx][dy][0] + wz * (c[dx][dy][1] - c[dx][dy][0]) for dy in (0, 1)] for dx in (0, 1)]
        slope_z = [[c[dx][dy][1] - c[dx][dy][0] for dy in (0, 1)] for dx in (0, 1)]
        face, slope_y = ([row[0] + wy * (row[1] - row[0]) for row in along_z], [row[1] - row[0] for row in along_z])
        face_z = [row[0] + wy * (row[1] - row[0]) for row in slope_z]
        local = jnp.stack([face[1] - face[0], *(f[0] + wx * (f[1] - f[0]) for f in (slope_y, face_z))], 1) * (g == node)
        values.append(face[0] + wx * (face[1] - face[0]))
        gradients.append((MM / grid.spacing) * local @ frame.Ro[k].T)
    nearest = jnp.argmin(jnp.stack(values), 0)
    return jnp.take_along_axis(jnp.stack(gradients), nearest[None, :, None], 0)[0]


def closest_on_segments(p0: Any, p1: Any, q0: Any, q1: Any) -> tuple[Any, Any]:
    """Closest points ``[N, 3]`` of the segments ``p0 p1`` and ``q0 q1`` (Ericson, Real-Time Collision Detection)."""

    def dot(a, b):
        return jnp.sum(a * b, -1)

    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b = jnp.maximum(dot(d1, d1), 1e-12), jnp.maximum(dot(d2, d2), 1e-12), dot(d1, d2)
    c, f = dot(d1, r), dot(d2, r)
    s = jnp.clip((b * f - c * e) / jnp.maximum(a * e - b * b, 1e-12), 0.0, 1.0)
    t = jnp.clip((b * s + f) / e, 0.0, 1.0)
    s = jnp.clip((b * t - c) / a, 0.0, 1.0)
    return p0 + s[:, None] * d1, q0 + t[:, None] * d2


def _gaps(ends_a, radius_a, ends_b, radius_b, pairs):
    a, b = pairs
    xa, xb = closest_on_segments(ends_a[a, 0], ends_a[a, 1], ends_b[b, 0], ends_b[b, 1])
    n = xa - xb
    length = jnp.sqrt(jnp.sum(n * n, -1) + 1e-12)
    return MM * (length - radius_a[a] - radius_b[b]), xa, xb, n / length[:, None]


def place(model: kin.HandModel, bodies: tuple[Grid, ...], frame: Frame, delta: Any) -> Hand:
    """The hand at ``delta``. A program of its own: compiled together with :func:`linearize`, XLA samples the grids once
    per entry of the patch table instead of once per point.
    """
    posed = kin.pose(model, frame.R0, frame.t0, delta)
    rest = kin.rest_points(model, posed.R)
    x = kin.at_points(model, kin.skin(model, posed, rest))
    return Hand(posed, rest, x, signed_distance_mm(bodies, frame, x), kin.capsule_points(model, posed))


def reference(radius: Any, frame: Frame, hand: Hand, palmar: Any, keep_mm: Any) -> Reference:
    """Contacts and gaps of the input frame. A palmar vertex within ``keep_mm`` keeps its distance (0 when it starts
    inside); its weight fades to zero at ``keep_mm``, so a contact enters and leaves the problem continuously. Gaps may
    shrink by ``GAP_SLACK_MM``: without it touching fingers would push each other apart in a hand that needs no change.
    """
    near, contact = jax.lax.top_k(-jnp.where(palmar, hand.d[: len(palmar)], jnp.inf), MAX_CONTACTS)
    weight = jnp.clip((keep_mm + near) / (keep_mm - CONTACT_FULL_MM), 0.0, 1.0)
    finger_gap, hand_gap = _gaps(hand.ends, radius, hand.ends, radius, FINGER_PAIRS)[0], None
    if frame.other_ends is not None:
        hand_gap = _gaps(hand.ends, radius, frame.other_ends, frame.other_radius, HAND_PAIRS)[0]
        hand_gap = jnp.minimum(hand_gap, FREE_GAP_MM) - GAP_SLACK_MM
    finger_gap = jnp.minimum(finger_gap, FREE_GAP_MM) - GAP_SLACK_MM
    return Reference(contact, jnp.maximum(-near, 0.0), weight, finger_gap, hand_gap)


def linearize(
    model: kin.HandModel,
    bodies: tuple[Grid, ...],
    frame: Frame,
    ref: Reference,
    hand: Hand,
    patches: tuple[Any, Any],
    tolerance_mm: Any,
    weights: Any,
    blend_shapes: bool = False,
) -> Rows:
    """The bounds of one frame at ``hand``. ``weights [4]``: penetration, contact, finger gaps, hand gaps."""
    posed, d, ends = hand.posed, hand.d, hand.ends
    table, valid = patches
    _, k = jax.lax.top_k(jnp.where(valid, -d[table], -jnp.inf), DEEP_PER_PATCH)
    deep = jnp.take_along_axis(table, k, 1).reshape(-1)
    idx = jnp.concatenate([deep, ref.contact])
    grad = distance_gradient(bodies, frame, hand.x[idx])
    sign = jnp.concatenate([jnp.full(len(deep), -1.0, d.dtype), jnp.ones(MAX_CONTACTS, d.dtype)])
    J = [kin.point_rows(model, posed, hand.rest, idx, sign[:, None] * grad, blend_shapes)]
    e = [-d[deep] - tolerance_mm, d[ref.contact] - ref.contact_mm]
    w = [jnp.full(len(deep), weights[0]), weights[1] * ref.contact_weight]
    part, radius = jnp.asarray(kin.CAPSULE_PART), model.capsule_radius

    gap, xa, xb, n = _gaps(ends, radius, ends, radius, FINGER_PAIRS)
    short, k = jax.lax.top_k(ref.finger_gap - gap, MAX_FINGER_PAIRS)
    a, b = jnp.asarray(FINGER_PAIRS)[:, k]
    J.append(MM * (kin.rigid_rows(posed, part[b], xb[k], n[k]) - kin.rigid_rows(posed, part[a], xa[k], n[k])))
    e.append(short)
    w.append(jnp.full(MAX_FINGER_PAIRS, weights[2]))

    if frame.other_ends is not None:
        gap, xa, _, n = _gaps(ends, radius, frame.other_ends, frame.other_radius, HAND_PAIRS)
        short, k = jax.lax.top_k(ref.hand_gap - gap, MAX_HAND_PAIRS)
        J.append(-MM * kin.rigid_rows(posed, part[jnp.asarray(HAND_PAIRS)[0, k]], xa[k], n[k]))
        e.append(short)
        w.append(jnp.full(MAX_HAND_PAIRS, weights[3]))
    return Rows(jnp.concatenate(J), jnp.concatenate(e), jnp.concatenate(w))


def normal_equations(rows: Rows, step: Any) -> tuple[Any, Any, Any]:
    """``(H [51, 51], g [51], cost)`` of the bounds at ``step`` in their linear model."""
    e = (rows.J @ step + rows.e) / SOFT_MM
    r, Jr = rows.w * SOFT_MM * jax.nn.softplus(e), (rows.w * jax.nn.sigmoid(e))[:, None] * rows.J
    return Jr.T @ Jr, Jr.T @ r, jnp.sum(r * r)
