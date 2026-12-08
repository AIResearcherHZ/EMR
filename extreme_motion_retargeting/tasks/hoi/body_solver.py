"""Two-stage HOI body solve: the finger-free body follows the hand plan's palms, the held object rides on the hands.

:class:`BodySolver` replaces ``hand_first``'s topology pre-pass, passes 1-3, head re-solves and smoothing
(:mod:`~extreme_motion_retargeting.tasks.hoi.body_stage`) with three steps on the body-only model
(``unitree_g1`` / ``unitree_h2`` kinematics: about half the forward kinematics of the model with fingers):

1. **Causal sweep**: frame by frame, ``sweep_steps`` differential-IK steps from the previous frame's pose
   (the first frame converged from the default pose). Soft rows: the locomotion frames and stance, the palms
   (fixed frames on the wrist links), on two-hand holds the other palm relative to the carrier's, and the
   forearm direction (per robot). Hard rows (CBFs): joint limits; the floor (foot points, the lowest body and
   hand spheres); self-collision of the body spheres, the plan's hand spheres (per-frame data in the wrist
   frames) and the held object's spheres, chosen per step by a broad phase over groups of four spheres; and,
   gated per frame (``lax.cond``), the held object's spheres outside the head slabs and above the table.
2. **Banded refine**: ``refine_iters`` Gauss-Newton iterations on the whole clip (accelerations, palms, stance
   and swing feet, trunk, hip centre, knees, arm directions, elbow swivel, forearm, two-hand rows, prior),
   with the floor, self-collision and object rows of the first linearisation in an active set.
3. **Gated projection**: the per-frame CBF pass again, tracking the refined trajectory, only on windows where
   the refine left a hard row violated.

The object is an :class:`~extreme_motion_retargeting.tasks.hoi.held_object.ObjectModel`: placed where the
scene puts it, riding on the palm that holds it.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from extreme_motion_retargeting.solvers.block_programs import MapProgram, ProgramCache, RowProgram, ScanProgram
from extreme_motion_retargeting.tasks.hoi.body_stage import LIN_BLOCKS, SC_FAR, _Band, _active_rows, _frax_parts, _normal
from extreme_motion_retargeting.tasks.hoi.config import (
    DEFAULTS,
    HOI_UNLOCKED_JOINTS,
    TWO_STAGE_DEFAULTS,
    TWO_STAGE_TO_HAND_FIRST,
    arm_links,
    foot_links,
    load_body_config,
    robot_settings,
    torso_link,
)
from extreme_motion_retargeting.tasks.hoi.held_object import ObjectModel, torso_estimate
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput

GROUP = 4
HAND_FLOOR = 8
FOREARM_LINKS = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")
UNCHECKED = -2.0 * SC_FAR

BODY_DEFAULTS: dict[str, Any] = {
    "sc_rows": 24,
    # 96 (was 48): fewer, larger covering spheres sat inside the hip next to a hanging idle hand (G1 / RP1
    # s1/cup_drink_1: -18 / -36 mm after the refine, then a projection jerk spike); 96 clears G1's
    "hand_sphere_max": 96,
    "foot_rows": 18,
    "refine_foot_points": 14,
    "hand_body_buffer_m": 0.0035,
    "hand_table_margin_m": -0.0012,
    "object_margin_m": 0.0,
    "object_head_rows": 8,
    "object_table_rows": 4,
    "object_gate": True,
    "forearm_weight": 0.0,
    "forearm_box_scale": 8.5,
    "refine_w_forearm_deg": 0.0,
    "refine_forearm_box_scale": 14.0,
    "forearm_margin_deg": 3.0,
    "elbow_pos_weight": 0.0,
    "body_head_max_offset_m": None,
    "two_hand_scale": 1.25,
    "refine_contact_palm_scale": 1.9,
    "refine_upper_arm_scale": 1.7,
    "refine_upper_arm_articulated": 1.5,
    "refine_knee_scale": 1.3,
    "refine_acc_scale": 1.02,
    "refine_sc_weight_mm": 8.0,
    "refine_w_hip_mm": 1.2,
    "refine_active_rounds": 2,
    "refine_elbow_scale": 1.0,
    "refine_elbow_hold_iters": 1,
    "projection_tol_m": 0.0005,
    "projection_pad": 4,
    # running median (frames, odd; 0 / 1: off, the former output) of the projection's correction along each window:
    # the per-frame projection can return a one-frame outlier where a hard row switches on (G1 + Dex5
    # s1/eyeglasses_wear_1 frame 130: +6.3 deg of the left elbow for one frame, within +-0.4 deg around it), a visible
    # arm twitch. Default 3 since the jitter check of 2026-12-08
    "projection_median": 3,
}

ROBOT_KEY = "two_stage_body"  # per-robot overrides of BODY_DEFAULTS in the HOI robot JSON
LEGACY_ROBOT_KEY = "arch_b_body"  # the key's name up to 0.1.8, still read (ROBOT_KEY wins when both are set)

# The names up to 0.1.8 that this module used to import from tasks.hoi.config, still importable from here.
ARCH_B_DEFAULTS = TWO_STAGE_DEFAULTS
ARCH_B_TO_HAND_FIRST = TWO_STAGE_TO_HAND_FIRST


def settings(robot: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """The body solve's settings: ``hand_first``'s smoothing keys (:data:`~extreme_motion_retargeting.tasks.hoi.config.
    DEFAULTS`, ``smooth_*`` from ``refine_*``) for the shared row helpers, the ``two_stage`` keys, and
    :data:`BODY_DEFAULTS` overridden by the robot JSON's ``two_stage_body`` (or its old name ``arch_b_body``) and
    then by ``cfg`` (None: kept)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    own = {**TWO_STAGE_DEFAULTS,
           **{k: v for k, v in (cfg or {}).items() if v is not None or k not in TWO_STAGE_DEFAULTS}}
    out = {**DEFAULTS, **{k: v for k, v in own.items() if k in DEFAULTS}}
    out.update({hf: own[ts] for ts, hf in TWO_STAGE_TO_HAND_FIRST.items() if ts in own})
    out.update(smooth_elbow_extra_iters=0)
    raw = HOIRobotConfig.load(robot).raw
    per_robot = dict(raw.get(ROBOT_KEY, raw.get(LEGACY_ROBOT_KEY, {})))
    for k, v in BODY_DEFAULTS.items():
        out[k] = own[k] if own.get(k) is not None else per_robot.get(k, v)
    for k, v in own.items():
        out.setdefault(k, v)
    if out.get("body_config") is None:
        out["body_config"] = robot_settings(robot)["body_config"]
    return out


def reduce_spheres(sph: np.ndarray, k: int) -> np.ndarray:
    """``[T, k, 4]`` spheres covering ``sph [T, S, 4]`` (x, y, z, r): ``k`` seeds chosen by farthest pairwise
    excursion over time, each centred and grown per frame to cover the spheres assigned to it (``sph`` itself
    when ``S <= k``)."""
    sph = np.asarray(sph, dtype=np.float64)
    T, S, _ = sph.shape
    if S <= k:
        return sph
    sub = sph[np.linspace(0, T - 1, min(T, 12), dtype=np.int64), :, :3]
    n2 = (sub ** 2).sum(-1)
    d2 = (n2[:, :, None] + n2[:, None, :] - 2.0 * np.matmul(sub, sub.transpose(0, 2, 1))).max(0)
    keep = [0]
    best = d2[0].copy()
    for _ in range(k - 1):
        nxt = int(np.argmax(best))
        keep.append(nxt)
        best = np.minimum(best, d2[nxt])
    keep_arr = np.asarray(keep)
    owner = np.argmin(d2[:, keep_arr], axis=1)
    out = sph[:, keep_arr].copy()
    for j in range(k):
        m = np.flatnonzero(owner == j)
        if len(m) > 1:
            c, r = sph[:, m, :3], sph[:, m, 3]
            mid = 0.5 * ((c - r[:, :, None]).min(1) + (c + r[:, :, None]).max(1))
            out[:, j, :3] = mid
            out[:, j, 3] = (np.linalg.norm(c - mid[:, None], axis=-1) + r).max(1)
    return out


def _order(points: np.ndarray) -> np.ndarray:
    """Indices of ``points [n, 3]`` sorted along their principal axis (neighbours fall in one group)."""
    if len(points) <= 1:
        return np.arange(len(points))
    c = points - points.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    return np.argsort(c @ axis, kind="stable")


def _groups(idx: np.ndarray) -> np.ndarray:
    """``[G, GROUP]`` consecutive chunks of ``idx``, the last padded with its last index."""
    n = -(-len(idx) // GROUP)
    out = np.empty(n * GROUP, dtype=np.int64)
    out[:len(idx)] = idx
    out[len(idx):] = idx[-1]
    return out.reshape(n, GROUP)


def _bounds(c: np.ndarray, r: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bounding spheres of the groups ``groups [G, 4]`` of spheres ``c [..., N, 3]``, ``r [..., N]``."""
    gc = c[..., groups, :].mean(-2)
    gr = (np.linalg.norm(c[..., groups, :] - gc[..., None, :], axis=-1) + r[..., groups]).max(-1)
    return gc, gr


@dataclass
class SphereTable:
    """The collision geometry of the body solve (frame indices of the body-only model; ``world``: a frame index
    one past the model's joints, identity, zero Jacobian).

    ``body_*``: the body spheres (the HOI model's, palm spheres and hand links left out) as frame, centre in the
    frame, radius; ``groups [G, 4]`` index the full sphere list (body, right hand ``S``, left hand ``S``, object
    ``O``): body groups first (``body_gc`` / ``body_gr``: their bounding spheres in the frame), then the hands' and
    the object's. ``ca`` / ``cb`` / ``extra [P, 4, 4]`` / ``extra_max [P]``: the candidate group pairs and the
    margins of their sphere pairs (``SC_FAR`` for sphere pairs not checked). ``floor``: body spheres with floor rows.
    """

    world: int
    body_frame: np.ndarray
    body_local: np.ndarray
    body_radius: np.ndarray
    body_groups: np.ndarray
    body_gc: np.ndarray
    body_gr: np.ndarray
    hand_size: int
    object_size: int
    groups: np.ndarray
    ca: np.ndarray
    cb: np.ndarray
    extra: np.ndarray
    extra_max: np.ndarray
    floor: np.ndarray
    wrist: np.ndarray

    @property
    def n_body(self) -> int:
        return len(self.body_frame)

    @property
    def hand_groups(self) -> int:
        return self.hand_size // GROUP

    @property
    def object_groups(self) -> int:
        return self.object_size // GROUP


def build_sphere_table(model: Any, hoi_loco: Any, hoi_cfg: Any, lcfg: Any, hand_size: int, object_size: int,
                       hand_hand_margin: float, object_margin: float, *, head: dict[str, Any] | None = None,
                       torso_joint: int = -1, hand_body_buffer: float = 0.0015) -> SphereTable:
    """The :class:`SphereTable` of the body-only ``model`` from the HOI model of ``hoi_loco`` (its body spheres,
    self-collision pairs and their margins), with ``hand_size`` spheres per hand and ``object_size`` object spheres."""
    import yaml

    from extreme_motion_retargeting.robots.hoi_robot import hand_links
    from extreme_motion_retargeting.robots.humanoid import resolve_sphere_source
    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

    hm = hoi_loco.model
    hr = hm.robot
    K = int(np.asarray(hr.padded_collision_positions).shape[1])
    flat = np.asarray(hr.collision_slice_indices)
    frame, slot = flat // K, flat % K
    local = np.asarray(hr.padded_collision_positions, dtype=np.float64)[frame, slot]
    radius = np.asarray(hr.flat_collision_radii, dtype=np.float64)
    name_of = {hm.link_joint_index(n): n for n in hm.config.link_names}
    body_links = set(model.config.link_names)
    hand = {s: set(hand_links(hoi_cfg, s)) for s in SIDES}
    src = hoi_cfg.raw["collision_spheres"][hoi_cfg.raw.get("default_spheres", "fitted")]["source"]
    meta = yaml.safe_load(resolve_sphere_source(src).read_text()).get("meta", {})
    n_palm = {k: int(v.get("spheres", 0)) for k, v in (meta.get("hand_links") or {}).items()}
    owner_link = np.array([name_of.get(int(f), "") for f in frame])
    keep = np.array([lk in body_links for lk in owner_link])
    side_of = np.full(len(flat), -1)
    for k, s in enumerate(SIDES):
        side_of[np.isin(owner_link, sorted(hand[s]))] = k
    for lk, n in n_palm.items():  # the palm spheres: the last ``n`` of the wrist link's
        idx = np.flatnonzero(owner_link == lk)
        if n and len(idx) >= n:
            palm = idx[-n:]
            keep[palm] = False
            side_of[palm] = SIDES.index("left" if lk.startswith("left") else "right")
    sc = next(c for c in hoi_loco.solver.constraints if isinstance(c, LinkPairSelfCollision))
    pairs = np.asarray(hr.sc_pairs)
    margin = np.broadcast_to(np.asarray(sc.margin, dtype=np.float64), (len(pairs),))
    tols = np.asarray(hr.sc_tols, dtype=np.float64)
    hoi_idx = np.flatnonzero(keep)
    to_body = np.full(len(flat), -1)
    to_body[hoi_idx] = np.arange(len(hoi_idx))
    b_frame = np.array([model.link_joint_index(owner_link[i]) for i in hoi_idx])
    b_local, b_radius = local[hoi_idx], radius[hoi_idx]
    groups, group_link = [], []
    for j in np.unique(b_frame):
        idx = np.flatnonzero(b_frame == j)
        for g in _groups(idx[_order(b_local[idx])]):
            groups.append(g)
            group_link.append(j)
    groups = np.asarray(groups)
    group_link = np.asarray(group_link)
    gc, gr = _bounds(b_local, b_radius, groups)
    nb, Gb = len(hoi_idx), len(groups)
    group_of = np.full(nb, -1)
    pos_in = np.zeros(nb, dtype=np.int64)
    for g, row in enumerate(groups):
        for p, i in enumerate(row):
            if group_of[i] < 0:
                group_of[i], pos_in[i] = g, p
    # body-body candidates: the group pairs holding a checked sphere pair
    both = (to_body[pairs[:, 0]] >= 0) & (to_body[pairs[:, 1]] >= 0)
    a, b = to_body[pairs[both, 0]], to_body[pairs[both, 1]]
    ex = tols[both] + margin[both]
    ga, gb = group_of[a], group_of[b]
    swap = ga > gb
    ga, gb, a, b = np.where(swap, gb, ga), np.where(swap, ga, gb), np.where(swap, b, a), np.where(swap, a, b)
    cand = {}
    for x, y, i, j, e in zip(ga, gb, a, b, ex, strict=True):
        t = cand.setdefault((int(x), int(y)), np.full((GROUP, GROUP), np.inf))
        t[pos_in[i], pos_in[j]] = min(t[pos_in[i], pos_in[j]], e)
    ca = [k[0] for k in cand]
    cb = [k[1] for k in cand]
    extra = list(cand.values())
    hb_margin = (float(np.max(margin)) if np.size(margin) else 0.0) + float(hand_body_buffer)
    sa, sb = side_of[pairs[:, 0]], side_of[pairs[:, 1]]
    Gh, Go = hand_size // GROUP, object_size // GROUP
    hand0 = Gb
    obj0 = Gb + 2 * Gh
    for k in range(2):
        on_body = np.zeros(len(flat), bool)
        on_body[pairs[(sa == k) & (sb < 0), 1]] = True
        on_body[pairs[(sb == k) & (sa < 0), 0]] = True
        links = {int(model.link_joint_index(owner_link[i])) for i in np.flatnonzero(on_body & keep)}
        links -= {model.link_joint_index(f"{SIDES[k]}_{lk}") for lk in FOREARM_LINKS}
        for g in np.flatnonzero(np.isin(group_link, sorted(links))):
            for h in range(Gh):
                ca.append(hand0 + k * Gh + h)
                cb.append(int(g))
                extra.append(np.full((GROUP, GROUP), hb_margin))
    for h0 in range(Gh):
        for h1 in range(Gh):
            ca.append(hand0 + h0)
            cb.append(hand0 + Gh + h1)
            extra.append(np.full((GROUP, GROUP), float(hand_hand_margin)))
    b_links = owner_link[hoi_idx]
    in_head = np.array([lk.startswith("head_") for lk in b_links], dtype=bool)
    if head is not None and "planes" in head and torso_joint >= 0:
        on_t = np.flatnonzero(b_frame == torso_joint)
        if len(on_t):
            P = np.asarray(head["planes"], dtype=np.float64)
            sd = (np.einsum("smk,nk->nsm", P[:, :, :3], b_local[on_t]) + P[None, :, :, 3]).max(-1).min(-1)
            in_head[on_t[sd < 0.02]] = True
    arms = {model.link_joint_index(f"{s}_{lk}") for s in SIDES for lk in FOREARM_LINKS}
    for g in np.flatnonzero(~np.isin(group_link, sorted(arms))):
        hmask = in_head[groups[g]]
        if hmask.all():
            continue
        blk = np.full((GROUP, GROUP), float(object_margin))
        blk[:, hmask] = np.inf
        for o in range(Go):
            ca.append(obj0 + o)
            cb.append(int(g))
            extra.append(blk.copy())
    extra = np.asarray(extra)
    ex_max = np.where(np.isfinite(extra), extra, -np.inf).max(axis=(1, 2))
    extra = np.where(np.isfinite(extra), extra, UNCHECKED)
    hand_rows = np.arange(2 * hand_size).reshape(2 * Gh, GROUP) + nb
    obj_rows = np.arange(object_size).reshape(Go, GROUP) + nb + 2 * hand_size
    feet = {model.link_joint_index(f) for f in foot_links(model.config)}
    wrist = np.array([model.link_joint_index(hoi_cfg.mount_parent(s)) for s in SIDES])
    return SphereTable(world=int(model.robot.nv), body_frame=b_frame, body_local=b_local, body_radius=b_radius,
                       body_groups=groups, body_gc=gc, body_gr=gr, hand_size=hand_size, object_size=object_size,
                       groups=np.concatenate([groups, hand_rows, obj_rows]), ca=np.asarray(ca), cb=np.asarray(cb),
                       extra=extra, extra_max=ex_max, floor=np.flatnonzero(~np.isin(b_frame, sorted(feet))), wrist=wrist)


def _jax_parts():
    """The body solve's frax tasks and constraints (built on first use, so importing this module does not import JAX)."""
    global _JAX
    if "_JAX" in globals():
        return _JAX
    import jax
    import jax.numpy as jnp
    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.tasks import Task
    from frax.utils.rotation_utils import orientation_error_quat
    from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

    def kinematics(robot, q):
        tfs = robot.joint_to_world_transforms(q)
        jv, jw = robot._joint_jacobians(tfs)
        eye = jnp.eye(4, dtype=tfs.dtype)[None]
        z = jnp.zeros((1,) + jv.shape[1:], dtype=jv.dtype)
        return tfs, jv, jw, jnp.concatenate([tfs, eye]), jnp.concatenate([jv, z]), jnp.concatenate([jw, z])

    def spheres(tb, ref, tfa):
        """Frames, frame-local centres, radii and world centres of every sphere (body, hands, object)."""
        S, O = tb.hand_size, tb.object_size
        fr = jnp.concatenate([jnp.asarray(tb.body_frame), jnp.repeat(jnp.asarray(tb.wrist), S),
                              jnp.full(O, 0, dtype=jnp.int64) + ref["obj_frame"].astype(jnp.int64)])
        loc = jnp.concatenate([jnp.asarray(tb.body_local), ref["hand_c"].reshape(-1, 3), ref["obj_c"]])
        rad = jnp.concatenate([jnp.asarray(tb.body_radius), ref["hand_r"].reshape(-1), ref["obj_r"]])
        T = tfa[fr]
        world = jnp.einsum("nij,nj->ni", T[:, :3, :3], loc) + T[:, :3, 3]
        return fr, loc, rad, world

    def lowest(x, k):
        """Indices of the ``k`` smallest entries of ``x``: ``top_k`` in float32 (XLA's float64 ``top_k`` on the CPU
        is a full sort, about 100x slower; the order only picks the rows)."""
        return jax.lax.top_k(-x.astype(jnp.float32), k)[1]

    def sphere_jac(tfa, jva, jwa, fr, world):
        return point_jacobians(jva[fr], jwa[fr], world - tfa[fr, :3, 3])

    @jax.tree_util.register_static
    class SphereRows(InequalityConstraint):
        """Self-collision, floor and table-slab rows of the body solve on a :class:`SphereTable`: the
        ``sc_rows`` candidate group pairs with the smallest bounding-sphere gap, the closest sphere pair of each;
        the ``floor_rows`` lowest body and exact un-bloated hand spheres against the floor and table slab."""

        def __init__(self, robot, table, sc_rows, floor_rows, gain, floor_gain, floor_margin, hand_table_margin=-0.0005,
                     penalty=1e8):
            self.robot, self.tb = robot, table
            self.sc_rows = min(int(sc_rows), len(table.ca))
            self.floor_rows = int(floor_rows)
            self.gain, self.floor_gain, self.floor_margin = float(gain), float(floor_gain), float(floor_margin)
            self.hand_table_margin = float(hand_table_margin)
            self.penalty = penalty
            self.num_rows = self.sc_rows + self.floor_rows
            self.floor_idx = table.floor

        @staticmethod
        def _sc_hf(tb, ref, tfa, sc_rows, floor_idx, floor_rows, floor_margin, hand_table_margin):
            fr, loc, rad, world = spheres(tb, ref, tfa)
            Gh = tb.hand_groups
            gfr = jnp.concatenate([jnp.asarray(tb.body_frame)[jnp.asarray(tb.body_groups[:, 0])],
                                   jnp.repeat(jnp.asarray(tb.wrist), Gh),
                                   jnp.full(tb.object_groups, 0, dtype=jnp.int64) + ref["obj_frame"].astype(jnp.int64)])
            gloc = jnp.concatenate([jnp.asarray(tb.body_gc), ref["hand_gc"].reshape(-1, 3), ref["obj_gc"]])
            grad = jnp.concatenate([jnp.asarray(tb.body_gr), ref["hand_gr"].reshape(-1), ref["obj_gr"]])
            Tg = tfa[gfr]
            gw = jnp.einsum("nij,nj->ni", Tg[:, :3, :3], gloc) + Tg[:, :3, 3]
            ca, cb = jnp.asarray(tb.ca), jnp.asarray(tb.cb)
            gap = jnp.linalg.norm(gw[ca] - gw[cb], axis=-1) - grad[ca] - grad[cb] - jnp.asarray(tb.extra_max)
            sel = lowest(gap, sc_rows)
            ia, ib = jnp.asarray(tb.groups)[ca[sel]], jnp.asarray(tb.groups)[cb[sel]]
            d = jnp.linalg.norm(world[ia][:, :, None] - world[ib][:, None], axis=-1)
            h = (d - rad[ia][:, :, None] - rad[ib][:, None] - jnp.asarray(tb.extra)[sel]).reshape(sc_rows, -1)
            arg = jnp.argmin(h, axis=1)
            i = jnp.take_along_axis(ia, (arg // GROUP)[:, None], axis=1)[:, 0]
            j = jnp.take_along_axis(ib, (arg % GROUP)[:, None], axis=1)[:, 0]
            hs = jnp.minimum(jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0], SC_FAR)
            bi = jnp.asarray(floor_idx)
            hfr = jnp.repeat(jnp.asarray(tb.wrist), HAND_FLOOR)
            hloc = ref["hand_fc"].reshape(-1, 3)
            hrad = ref["hand_fr"].reshape(-1)
            Tw = tfa[hfr]
            hw = jnp.einsum("nij,nj->ni", Tw[:, :3, :3], hloc) + Tw[:, :3, 3]
            ffr = jnp.concatenate([fr[bi], hfr])
            fw = jnp.concatenate([world[bi], hw])
            frad = jnp.concatenate([rad[bi], hrad])
            hf_all = fw[:, 2] - frad - floor_margin
            trad = jnp.concatenate([rad[bi], hrad + hand_table_margin])
            loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], fw) + ref["tab_inv"][:3, 3]
            over = jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1)
            above_slab = (ref["tab_top"] > -100.0) & over & (fw[:, 2] + frad > ref["tab_top"] - 0.04)
            ht_all = jnp.where(above_slab, fw[:, 2] - trad - ref["tab_top"], SC_FAR)
            hf_all = jnp.minimum(hf_all, ht_all)
            low = lowest(hf_all, floor_rows)
            return fr, world, i, j, hs, ffr, fw, low, hf_all[low]

        def min_gap(self, tfa, ref):
            _, _, _, _, hs, _, _, _, hf = self._sc_hf(self.tb, ref, tfa, self.sc_rows, self.floor_idx, self.floor_rows,
                                                      self.floor_margin, self.hand_table_margin)
            return jnp.minimum(hs.min(), hf.min())

        def evaluate(self, q, ref):
            """``(G, h_m)``: the rows' ``-dh/dq`` and their ``h`` in metres."""
            tfs, jv, jw, tfa, jva, jwa = kinematics(self.robot, q)
            fr, world, i, j, hs, ffr, fw, low, hf = self._sc_hf(self.tb, ref, tfa, self.sc_rows, self.floor_idx,
                                                                self.floor_rows, self.floor_margin,
                                                                self.hand_table_margin)
            delta = world[j] - world[i]
            n = delta / jnp.maximum(jnp.linalg.norm(delta, axis=-1, keepdims=True), 1e-9)
            rel = sphere_jac(tfa, jva, jwa, fr[j], world[j]) - sphere_jac(tfa, jva, jwa, fr[i], world[i])
            Gs = -jnp.einsum("pi,pij->pj", n, rel)
            Gf = -sphere_jac(tfa, jva, jwa, ffr[low], fw[low])[:, 2]
            return jnp.concatenate([Gs, Gf]), jnp.concatenate([hs, hf])

        def rows(self, q, ref):
            G, h = self.evaluate(q, ref)
            gains = jnp.concatenate([jnp.full(self.sc_rows, self.gain), jnp.full(self.floor_rows, self.floor_gain)])
            return G, gains * h

    @jax.tree_util.register_static
    class ObjectRows(InequalityConstraint):
        """The held object's spheres outside the head slabs (``head_rows`` most violated) and above the table top
        (``table_rows``), on frames with ``ref["obj_gate"] > 0`` (``gated``: ``lax.cond``, other frames pay
        nothing; else evaluated and masked). ``head``: per slab the hull planes ``[n_slab, m, 4]`` in the torso
        frame ``torso``."""

        def __init__(self, robot, table, torso, planes, head_rows, table_rows, gain, clearance, gated=True,
                     penalty=DEFAULT_PENALTY):
            self.robot, self.tb, self.torso = robot, table, int(torso)
            self.planes = np.asarray(planes, dtype=np.float64)
            self.head_rows = min(int(head_rows), table.object_size)
            self.table_rows = min(int(table_rows), table.object_size)
            self.num_rows = self.head_rows + self.table_rows
            self.gain, self.clearance, self.gated, self.penalty = float(gain), float(clearance), bool(gated), penalty

        def evaluate(self, q, ref):
            tb = self.tb
            tfs, jv, jw, tfa, jva, jwa = kinematics(self.robot, q)
            O = tb.object_size
            nb = tb.n_body + 2 * tb.hand_size
            fr, loc, rad, world = spheres(tb, ref, tfa)
            fr, rad, world = fr[nb:], rad[nb:], world[nb:]
            valid = rad > 0
            Jc = sphere_jac(tfa, jva, jwa, fr, world)  # [O, 3, nv]
            Tt = tfs[self.torso]
            p = jnp.einsum("ji,nj->ni", Tt[:3, :3], world - Tt[:3, 3])
            P = jnp.asarray(self.planes)
            s = jnp.einsum("smk,nk->nsm", P[:, :, :3], p) + P[None, :, :, 3]  # [O, slabs, m]
            sd = s.max(-1)
            slab = jnp.argmin(sd, axis=1)
            plane = jnp.take_along_axis(jnp.argmax(s, axis=-1), slab[:, None], axis=1)[:, 0]
            hh = jnp.take_along_axis(sd, slab[:, None], axis=1)[:, 0] - rad - self.clearance
            nw = jnp.einsum("ij,nj->ni", Tt[:3, :3], P[slab, plane, :3])
            Jt = point_jacobians(jnp.broadcast_to(jv[self.torso], (O,) + jv.shape[1:]),
                                 jnp.broadcast_to(jw[self.torso], (O,) + jw.shape[1:]), world - Tt[:3, 3])
            Gh_all = -jnp.einsum("ni,nij->nj", nw, Jc - Jt)
            hh = jnp.where(valid & (ref["head_on"] > 0), hh, SC_FAR)
            sh = lowest(hh, self.head_rows)
            loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], world) + ref["tab_inv"][:3, 3]
            over = jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1)
            ht = world[:, 2] - rad - ref["tab_top"]
            ht = jnp.where(valid & over & (ref["table_on"] > 0), ht, SC_FAR)
            st = lowest(ht, self.table_rows)
            G = jnp.concatenate([Gh_all[sh], -Jc[st, 2]])
            h = jnp.concatenate([hh[sh], ht[st]])
            far = h >= SC_FAR
            return jnp.where(far[:, None], 0.0, G), jnp.where(far, SC_FAR, h)

        def _off(self, q):
            return jnp.zeros((self.num_rows, self.robot.nv), dtype=q.dtype), jnp.full(self.num_rows, SC_FAR, dtype=q.dtype)

        def min_gap(self, tfs, tfa, ref):
            def _eval():
                tb = self.tb
                nb = tb.n_body + 2 * tb.hand_size
                _, _, rad, world = spheres(tb, ref, tfa)
                rad, world = rad[nb:], world[nb:]
                valid = rad > 0
                Tt = tfs[self.torso]
                p = jnp.einsum("ji,nj->ni", Tt[:3, :3], world - Tt[:3, 3])
                P = jnp.asarray(self.planes)
                sd = (jnp.einsum("smk,nk->nsm", P[:, :, :3], p) + P[None, :, :, 3]).max(-1).min(-1)
                hh = jnp.where(valid & (ref["head_on"] > 0), sd - rad - self.clearance, SC_FAR)
                loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], world) + ref["tab_inv"][:3, 3]
                over = jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1)
                ht = jnp.where(valid & over & (ref["table_on"] > 0), world[:, 2] - rad - ref["tab_top"], SC_FAR)
                return jnp.minimum(hh.min(), ht.min())

            if not self.gated:
                return _eval()
            return jax.lax.cond(ref["obj_gate"] > 0, _eval, lambda: jnp.asarray(SC_FAR, dtype=tfs.dtype))

        def measure(self, q, ref):
            if not self.gated:
                return self.evaluate(q, ref)
            return jax.lax.cond(ref["obj_gate"] > 0, lambda: self.evaluate(q, ref), lambda: self._off(q))

        def rows(self, q, ref):
            G, h = self.measure(q, ref)
            return G, self.gain * h

    @jax.tree_util.register_static
    class ForearmTask(Task):
        """The elbow links' x axes (the forearms) toward ``ref["fore_dir"] [2, 3]`` (right, left) and inside the
        palm targets' wrist pitch/yaw box ``ref["fore_rw"] [2, 3, 3]``: rows ``x - target`` with Jacobian ``-[x]_x J_w``.
        The box rows keep their weight inside the box, where their residual is zero: their ``J^T J`` then damps the
        forearm's step (H2, whose box rows are on; the refine's box rows likewise). Weighting them only outside
        the box raised H2 two_stage body jerk on hoi_h2_batch8 from 26.8 to 29.9 (here) and lost
        s1/mug_pass_1 to hand-object penetration (in the refine), so the damping stays."""

        def __init__(self, robot, elbows, weight, box_weight, lo, hi, gain):
            self.robot, self.elbows = robot, np.asarray(elbows)
            self.weight, self.box_weight = float(weight), float(box_weight)
            self.lo = np.asarray(lo, dtype=np.float64)
            self.hi = np.asarray(hi, dtype=np.float64)
            self.gain = float(gain)
            self.num_rows = (3 if self.weight > 0 else 0) * len(self.elbows) + (3 if self.box_weight > 0 else 0) * len(self.elbows)

        def linearize(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            _, jw = self.robot._joint_jacobians(tfs)
            x = tfs[self.elbows, :3, 0]
            Jw = jw[self.elbows]
            J1 = (-jnp.cross(x[:, :, None], Jw, axisa=1, axisb=1, axisc=1)).reshape(3 * len(self.elbows), -1)
            Js, rs, ws = [], [], []
            if self.weight > 0:
                Js.append(J1)
                rs.append((-self.gain * (x - ref["fore_dir"])).reshape(-1))
                ws.append(jnp.repeat(self.weight * ref["fore_w"], 3))
            if self.box_weight > 0:
                Rw = ref["fore_rw"]
                d = jnp.einsum("sji,sj->si", Rw, x)
                lo, hi = jnp.asarray(self.lo), jnp.asarray(self.hi)
                p = jnp.clip(jnp.arcsin(jnp.clip(d[:, 2], -1.0, 1.0)), lo[:, 0], hi[:, 0])
                y = jnp.clip(jnp.arctan2(-d[:, 1], d[:, 0]), lo[:, 1], hi[:, 1])
                dc = jnp.stack([jnp.cos(p) * jnp.cos(y), -jnp.cos(p) * jnp.sin(y), jnp.sin(p)], axis=1)
                xb = jnp.einsum("sij,sj->si", Rw, dc)
                Js.append(J1)
                rs.append((-self.gain * (x - xb)).reshape(-1))
                ws.append(jnp.repeat(self.box_weight * ref["fore_w"], 3))
            return jnp.concatenate(Js), jnp.concatenate(rs), jnp.concatenate(ws)

    @jax.tree_util.register_static
    class RelativePalmTask(Task):
        """On two-hand holds the other palm at ``ref["rel_pos"]`` / ``ref["rel_rmat"]`` in the carrier palm's frame
        (``ref["rel_c"]``: the carrier, 0 right / 1 left), weights ``weight * ref["rel_w"]`` (6 rows)."""

        def __init__(self, robot, wrists, mounts, weight_pos, weight_rot, gain):
            self.robot, self.wrists = robot, np.asarray(wrists)
            self.mounts = np.asarray(mounts, dtype=np.float64)
            self.weight = np.r_[np.full(3, float(weight_pos)), np.full(3, float(weight_rot))]
            self.gain = float(gain)
            self.num_rows = 6

        def linearize(self, q, ref):
            e, J = relative_rows(self.robot, q, self.wrists, self.mounts, ref)
            return J, -self.gain * e, jnp.asarray(self.weight) * ref["rel_w"]

    def palm_frames(robot, tfs, jv, jw, wrists, mounts):
        P, Pv, Pw = offset_transforms_and_jacobians(tfs[wrists], jv[wrists], jw[wrists], jnp.asarray(mounts))
        return P, Pv, Pw

    def relative_rows(robot, q, wrists, mounts, ref):
        tfs = robot.joint_to_world_transforms(q)
        jv, jw = robot._joint_jacobians(tfs)
        P, Pv, Pw = palm_frames(robot, tfs, jv, jw, wrists, mounts)
        c = ref["rel_c"] > 0.5
        Pc, Po = jnp.where(c, P[1], P[0]), jnp.where(c, P[0], P[1])
        Jcv, Jov = jnp.where(c, Pv[1], Pv[0]), jnp.where(c, Pv[0], Pv[1])
        Jcw, Jow = jnp.where(c, Pw[1], Pw[0]), jnp.where(c, Pw[0], Pw[1])
        r = Pc[:3, :3] @ ref["rel_pos"]
        e_p = Po[:3, 3] - (Pc[:3, 3] + r)
        Rt = Pc[:3, :3] @ ref["rel_rmat"]
        e_r = orientation_error_quat(Po[:3, :3], Rt)
        J_p = Jov - (Jcv + jnp.cross(Jcw, r[:, None], axisa=0, axisb=0, axisc=0))
        return jnp.concatenate([e_p, e_r]), jnp.concatenate([J_p, Jow - Jcw])

    _JAX = {"SphereRows": SphereRows, "ObjectRows": ObjectRows, "ForearmTask": ForearmTask,
            "RelativePalmTask": RelativePalmTask, "relative_rows": relative_rows, "palm_frames": palm_frames,
            "kinematics": kinematics, "DEFAULT_PENALTY": DEFAULT_PENALTY}
    return _JAX


@dataclass
class BodyResult:
    """The body solve of one clip: ``q_body [T, 7 + n]`` (base, then ``joint_names``), the achieved palms
    ``[T, 2, 4, 4]`` (right, left), the object's parts ``[T, P, 4, 4]`` on them, the palm targets, timing
    (``solve_s`` = prep + sweep + refine + projection + object; ``compile_s``; per-step seconds and µs per frame)
    and diagnostics."""

    q_body: np.ndarray
    joint_names: list[str]
    achieved_palm: np.ndarray
    object_poses: np.ndarray
    timing: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    palm_target: np.ndarray | None = None


class BodySolver:
    """Two-stage HOI body solve (module docstring). Built once per process; its programs work on blocks of frames
    and serve every clip length. ``cfg``: ``two_stage`` settings (:class:`~extreme_motion_retargeting.tasks.hoi.
    config.TwoStageConfig`), with :data:`BODY_DEFAULTS` keys on top."""

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", cfg: dict[str, Any] | None = None) -> None:
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig
        from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter

        self.robot_name = robot
        self.cfg = cfg = settings(robot, cfg)
        lcfg = load_body_config(cfg["body_config"])
        self.torso_link = torso_link(lcfg)
        lcfg = self._body_config(lcfg)
        self.hoi_cfg = HOIRobotConfig.load(robot)
        self.loco = LocomotionRetargeter(self.hoi_cfg.body, config=lcfg, self_collision=False)
        self.model = self.loco.model
        self.robot = self.model.robot
        self.joint_names = list(self.model.joint_names)
        nvf = self.robot.nv_floating
        fixed = {self.joint_names.index(j) for j in HOI_UNLOCKED_JOINTS if j in self.joint_names}
        self.fixed_joints = tuple(j for j in HOI_UNLOCKED_JOINTS if j in self.joint_names)
        self.active = np.array([i for i in range(self.robot.nv) if i < nvf or (i - nvf) not in fixed])
        self.torso_joint = self.model.link_joint_index(self.torso_link)
        self.wrists = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
        self.mounts = np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES])
        self.elbows = np.array([self.model.link_joint_index(f"{s}_elbow_link") for s in SIDES])
        self.feet = np.array([self.model.link_joint_index(f) for f in foot_links(self.model.config)])
        self.torso_offset = next(f.rot_offset_matrix() for f in lcfg.frames if f.robot == self.torso_link)
        hoi_loco = LocomotionRetargeter(robot, config=load_body_config(cfg["body_config"]), self_collision=True)
        self._hoi_model = hoi_loco.model
        self.head = self._head()
        self.table = build_sphere_table(self.model, hoi_loco, self.hoi_cfg, lcfg, self._hand_size(),
                                        32, float(cfg["sc_hand_hand_margin_m"]), float(cfg["object_margin_m"]),
                                        head=self.head, torso_joint=self.torso_joint,
                                        hand_body_buffer=float(cfg["hand_body_buffer_m"]))
        self.sc_gain = float(lcfg.self_collision.gain)
        self.sc_penalty = None if lcfg.self_collision.penalty is None else float(lcfg.self_collision.penalty)
        self.foot_points, self.all_foot_points = self._foot_points()
        self.fore_lo, self.fore_hi = self._forearm_limits()
        self._build()
        self._compiled = ProgramCache(lambda key: False)

    # ------------------------------------------------------------------ set-up
    def _hand_size(self) -> int:
        n = int(self.cfg["hand_sphere_max"])
        return GROUP * max(1, -(-n // GROUP))

    def _body_config(self, lcfg: Any) -> Any:
        cfg = self.cfg
        frames = []
        for f in lcfg.frames:
            if f.robot.endswith("_elbow_link") and float(cfg["elbow_pos_weight"]) > 0:
                f = dataclasses.replace(f, pos_weight=float(cfg["elbow_pos_weight"]))
            if f.human == "pelvis" and cfg.get("pelvis_pos_weight") is not None:  # G1 / H2: pelvis; RP1: base_link
                f = dataclasses.replace(f, pos_weight=float(cfg["pelvis_pos_weight"]))
            if f.robot == self.torso_link and cfg.get("torso_rot_weight") is not None:
                f = dataclasses.replace(f, rot_weight=float(cfg["torso_rot_weight"]))
            frames.append(f)
        lcfg = dataclasses.replace(lcfg, frames=tuple(frames))
        cl = {k: float(cfg[k]) for k in ("plant_weight", "no_slip_weight") if cfg.get(k) is not None}
        if cl:
            lcfg = dataclasses.replace(lcfg, contact_lock=dataclasses.replace(lcfg.contact_lock, **cl))
        over = {k: float(cfg[k]) for k in ("sigma_rot", "sigma_pos") if cfg.get(k) is not None}
        return dataclasses.replace(lcfg, **over) if over else lcfg

    def _head(self) -> dict[str, Any] | None:
        from extreme_motion_retargeting.tasks.hoi.head_avoidance import reduce_head_pieces, robot_head

        head, _ = robot_head(self.robot_name, self.torso_link, int(self.cfg["head_slabs"]))
        if head is None:
            return None
        if self.cfg.get("head_robot_hull_points") is not None:
            head = reduce_head_pieces(head, int(self.cfg["head_robot_hull_points"]))
        m = max(len(p) for _, p in head["pieces"])
        head["planes"] = np.stack([np.concatenate([p, np.repeat(p[:1], m - len(p), 0)]) for _, p in head["pieces"]])
        return head

    def _foot_points(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        from scipy.spatial import ConvexHull, QhullError

        from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

        pts = self.model.floor_points()
        k = int(self.cfg["refine_foot_points"])
        ref_out, all_out = [], []
        for f in foot_links(self.model.config):
            p = np.asarray(pts[f], dtype=np.float64)
            p_all = p_ref = p
            try:
                ch = ConvexHull(p)
                low_all = np.unique(ch.simplices[ch.equations[:, 2] < -0.05])
                if len(low_all) >= 4:
                    p_all = p[low_all]
                low_flat = np.unique(ch.simplices[ch.equations[:, 2] < -0.5])
                p_ref = p[low_flat] if len(low_flat) >= 4 else p_all
            except (QhullError, ValueError):
                pass
            all_out.append(p_all)
            if len(p_ref) <= k:
                ref_out.append(p_ref)
            elif float(np.ptp(p_ref[:, 2])) < 0.002:
                ref_out.append(p_ref[np.asarray(farthest_points(p_ref, k))])
            else:
                pw = np.c_[p_ref[:, :2], 4.0 * p_ref[:, 2]]
                order = np.argsort(p_ref[:, 2])
                ref_out.append(p_ref[order][np.asarray(farthest_points(pw[order], k))])
        return ref_out, all_out

    def _wrist_chains(self) -> list[Any]:
        """Per side the :class:`~extreme_motion_retargeting.robots.hoi_robot.WristChain` (read once)."""
        if getattr(self, "_chains", None) is None:
            self._chains = [self.hoi_cfg.wrist_chain(s) for s in SIDES]
        return self._chains

    def _wrist_frames(self) -> np.ndarray | None:
        """``[2, 3, 3]`` per side the wrist chain's canonical frame, None when both are the identity (G1, H2)."""
        ch = self._wrist_chains()
        return None if all(c.canonical for c in ch) else np.stack([c.frame for c in ch])

    def _forearm_limits(self) -> tuple[np.ndarray, np.ndarray]:
        """Per side the limits (``forearm_margin_deg`` inside) of the wrist's second and third joint (G1 / H2:
        pitch, yaw; RP1: yaw, pitch), the "pitch" and "yaw" of the forearm rows."""
        lo, hi = self.loco.q_min, self.loco.q_max
        m = np.radians(float(self.cfg["forearm_margin_deg"]))
        fl, fh = np.zeros((2, 2)), np.zeros((2, 2))
        for k, ch in enumerate(self._wrist_chains()):
            ip, iy = (self.joint_names.index(j) for j in ch.joints[1:])
            fl[k] = [lo[ip] + m, lo[iy] + m]
            fh[k] = [hi[ip] - m, hi[iy] - m]
        return fl, fh

    def _build(self) -> None:
        from frax.ik import FloorConstraint, JointLimits

        from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPointFloorConstraint, PointFloorConstraint

        F, J = _frax_parts(), _jax_parts()
        cfg, loco = self.cfg, self.loco
        old = loco.solver
        gain = float(cfg["palm_gain"] if cfg.get("palm_gain") is not None else loco.config.gain)
        self.gain = gain
        self.palm_task = F["WeightedFrameTask"](self.robot, self.wrists, gain_pos=gain, gain_rot=gain,
                                                weight_pos=float(cfg["palm_pos_weight"]), weight_rot=float(cfg["palm_rot_weight"]),
                                                pos_key="palm_pos", rot_key="palm_rmat", offsets=self.mounts, w_key="palm_w")
        self.rel_task = J["RelativePalmTask"](self.robot, self.wrists, self.mounts, float(cfg["palm_pos_weight"]),
                                              float(cfg["palm_rot_weight"]), gain)
        fw = float(cfg["forearm_weight"])
        fbw = fw * float(cfg["forearm_box_scale"])
        self.fore_on = fw > 0 or fbw > 0
        self.fore_task = (J["ForearmTask"](self.robot, self.elbows, fw, fbw, self.fore_lo, self.fore_hi, gain)
                          if self.fore_on else None)
        tasks = tuple(old.tasks) + (self.palm_task, self.rel_task)
        if self.fore_task is not None:
            tasks = tasks + (self.fore_task,)
        self.tasks = tasks
        hard = []
        floor = None
        for c in old.constraints:
            if type(c) is JointLimits:
                hard.append(F["ActiveJointLimits"](c, self.active))
            elif type(c) is FloorConstraint:
                floor = c
            elif isinstance(c, PointFloorConstraint):
                feet = self.feet
                pts = self.all_foot_points
                frows = int(cfg["foot_rows"])
                if all(len(p) <= frows for p in pts):
                    fj = np.concatenate([np.full(len(p), j) for j, p in zip(feet, pts, strict=True)])
                    hard.append(PointFloorConstraint(self.robot, fj, np.concatenate(pts), gain=c.gain, margin=c.margin))
                else:
                    hard.append(LinkPointFloorConstraint(self.robot, feet, pts, rows_per_link=frows,
                                                         gain=c.gain, margin=c.margin))
        fl_gain = float(floor.gain) if floor is not None else float(loco.config.floor.gain)
        self.floor_margin = float(loco.config.floor.margin)
        sc_pen = J["DEFAULT_PENALTY"] if self.sc_penalty is None else self.sc_penalty
        self.sphere_rows = J["SphereRows"](self.robot, self.table, int(cfg["sc_rows"]), int(cfg["floor_sphere_rows"]),
                                           self.sc_gain, fl_gain, self.floor_margin,
                                           hand_table_margin=float(cfg["hand_table_margin_m"]), penalty=sc_pen)
        self.object_rows = None
        if cfg.get("object_rows", True):
            # a robot without a head of its own (RP1: in the waist yaw link) keeps the table rows: one slab of one
            # plane everything is outside of (its head rows never bind: head_on is 0 without a head)
            planes = self.head["planes"] if self.head is not None else np.array([[[0.0, 0.0, 0.0, 1.0]]])
            self.object_rows = J["ObjectRows"](self.robot, self.table, self.torso_joint, planes,
                                               int(cfg["object_head_rows"]), int(cfg["object_table_rows"]), self.sc_gain,
                                               float(cfg["head_clearance_m"]), gated=bool(cfg["object_gate"]),
                                               penalty=sc_pen)
        self.hard = tuple(hard) + (self.sphere_rows,) + ((self.object_rows,) if self.object_rows is not None else ())
        self.regularization = old.regularization
        self.solver_tol = old.solver_tol

    @property
    def map_budget(self) -> int | None:
        return self._compiled.map_budget

    # ------------------------------------------------------------------ inputs
    def hand_spheres(self, fingers: np.ndarray) -> np.ndarray:
        """``[T, 2, S, 4]`` the hand's collision spheres (the HOI model's palm and finger spheres) in the wrist
        frames for finger angles ``fingers [T, 2, F]`` (hand joint order): the hand plan's ``hand_spheres``
        when it brings none."""
        import jax.numpy as jnp
        import torch

        from extreme_motion_retargeting.robots import RobotHand
        from extreme_motion_retargeting.robots.hoi_robot import hand_followers, hand_links

        hm = self._hoi_model
        hr = hm.robot
        key = ("hand_spheres",)
        if key not in self._compiled:
            names = list(hm.joint_names)
            nqf = hr.nq_floating
            # the plan's finger columns are the hand model's actuated joints (URDF names; the robot's names by
            # hand_name), its coupled joints (RP Hand) follow their sources by their laws
            hand = RobotHand.from_config(self.hoi_cfg.hand, dtype=torch.float64)
            fol = hand_followers(hand)
            cols = np.array([[names.index(self.hoi_cfg.hand_name(n, s)) + nqf for n in hand.joint_names] for s in SIDES])
            fcols = np.array([[names.index(self.hoi_cfg.hand_name(n, s)) + nqf for n, _, _ in fol] for s in SIDES],
                             dtype=np.int64).reshape(2, len(fol))
            owner = np.asarray(hm.sphere_links())
            K = int(np.asarray(hr.padded_collision_positions).shape[1])
            flat = np.asarray(hr.collision_slice_indices)
            local = np.asarray(hr.padded_collision_positions, dtype=np.float64)[flat // K, flat % K]
            radius = np.asarray(hr.flat_collision_radii, dtype=np.float64)
            idx, wr = [], []
            for s in SIDES:
                links = [hm.link_joint_index(lk) for lk in hand_links(self.hoi_cfg, s)
                         if lk in hm.config.link_names]
                w = hm.link_joint_index(self.hoi_cfg.mount_parent(s))
                body_w = int((self.table.body_frame == self.model.link_joint_index(self.hoi_cfg.mount_parent(s))).sum())
                own = np.flatnonzero(np.isin(owner, links))
                palm = np.flatnonzero(owner == w)[body_w:]
                idx.append(np.r_[palm, own])
                wr.append(w)
            n = min(len(i) for i in idx)
            idx = np.stack([i[:n] for i in idx])
            q0 = np.asarray(hr.default_configuration, dtype=np.float64)

            def one(f):
                q = jnp.asarray(q0).at[cols.reshape(-1)].set(f.reshape(-1))
                if fol:
                    vals = []
                    for _, j, coef in fol:
                        v = jnp.full_like(f[:, j], coef[-1])
                        for c in reversed(coef[:-1]):
                            v = v * f[:, j] + c
                        vals.append(v)
                    q = q.at[fcols.reshape(-1)].set(jnp.stack(vals, -1).reshape(-1))
                tfs = hr.joint_to_world_transforms(q)
                out = []
                for k in range(2):
                    fr = owner[idx[k]]
                    p = jnp.einsum("nij,nj->ni", tfs[fr, :3, :3], jnp.asarray(local[idx[k]])) + tfs[fr, :3, 3]
                    W = tfs[wr[k]]
                    out.append(jnp.einsum("ji,nj->ni", W[:3, :3], p - W[:3, 3]))
                return jnp.stack(out)

            self._compiled[key] = (RowProgram(one, (np.zeros((2, cols.shape[1])),)), radius[idx])
        prog, rad = self._compiled[key]
        c = np.asarray(prog(jnp.asarray(fingers)))
        return np.concatenate([c, np.broadcast_to(rad[None, :, :, None], c.shape[:3] + (1,))], axis=-1)

    def frames(self, clip: HOIInput, scene: SceneMap, params: Any, plan: Any, obj: ObjectModel,
               palm: np.ndarray) -> dict[str, np.ndarray]:
        """Per-frame solver input (the sweep's ``ref``): locomotion frames, palm targets ``palm [T, 2, 4, 4]`` and
        weights, two-hand rows, forearm targets, hand / object spheres and their groups, gates and the table."""
        cfg, tb = self.cfg, self.table
        T = clip.num_frames
        fr = self.loco.frames(clip.body, params)
        blend = np.clip(np.asarray(plan.blend, dtype=np.float64), 0.0, 1.0)
        free = float(cfg["palm_free_scale"])
        pw = free + (1.0 - free) * blend
        idx = np.arange(T)
        two_blend = np.clip(obj.two_hand, 0.0, 1.0) if obj.held_part >= 0 else np.zeros(T)
        two = float(cfg["two_hand_scale"]) * two_blend
        other = 1 - obj.carrier
        pw[idx, other] *= 1.0 - two_blend
        fr["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
        fr["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])
        fr["palm_w"] = pw
        fr["rel_c"] = obj.carrier.astype(np.float64)
        fr["rel_pos"] = np.ascontiguousarray(obj.rel[:, :3, 3])
        fr["rel_rmat"] = np.ascontiguousarray(obj.rel[:, :3, :3])
        fr["rel_w"] = two
        fr.update(self.forearm_targets(clip, palm, blend))
        S = tb.hand_size
        hs = np.asarray(plan.hand_spheres, dtype=np.float64)
        if hs.ndim != 4 or hs.shape[2] == 0:
            hs = self.hand_spheres(np.asarray(plan.fingers, dtype=np.float64))
        hc = np.zeros((T, 2, S, 3))
        hr = np.full((T, 2, S), -SC_FAR)
        hfc = np.zeros((T, 2, HAND_FLOOR, 3))
        hfr = np.full((T, 2, HAND_FLOOR), -SC_FAR)
        order = []
        for k in range(2):
            sk = reduce_spheres(hs[:, k], S) if hs.shape[2] else np.zeros((T, 0, 4))
            n = sk.shape[1]
            o = _order(sk[:, :, :3].mean(0)) if n else np.zeros(0, dtype=np.int64)
            if n:
                full = np.r_[o, np.repeat(o[-1], S - n)]
                hc[:, k], hr[:, k] = sk[:, full, :3], sk[:, full, 3]
            if hs.shape[2]:
                Rw = palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T
                z_est = np.einsum("tsj,tj->ts", hs[:, k, :, :3], Rw[:, 2]) - hs[:, k, :, 3]
                ns = hs.shape[2]
                if ns <= HAND_FLOOR:
                    pad_i = np.r_[np.arange(ns), np.repeat(ns - 1, HAND_FLOOR - ns)]
                    hfc[:, k], hfr[:, k] = hs[:, k, pad_i, :3], hs[:, k, pad_i, 3]
                else:
                    pick = np.argpartition(z_est, HAND_FLOOR - 1, axis=1)[:, :HAND_FLOOR]
                    sel = hs[idx[:, None], k, pick]
                    hfc[:, k], hfr[:, k] = sel[:, :, :3], sel[:, :, 3]
            order.append(o)
        g = np.arange(S).reshape(-1, GROUP)
        gc, gr = _bounds(hc, hr, g)
        fr["hand_c"], fr["hand_r"], fr["hand_gc"] = hc, hr, gc
        fr["hand_gr"] = np.where(hr[..., g].max(-1) < 0, -SC_FAR, gr)
        fr["hand_fc"], fr["hand_fr"] = hfc, hfr
        fr.update(self.object_frames(clip, scene, obj))
        return fr

    def forearm_targets(self, clip: HOIInput, palm: np.ndarray, blend: np.ndarray) -> dict[str, np.ndarray]:
        """``fore_dir [T, 2, 3]`` (right, left): the human forearm direction, turned into the wrist pitch / yaw box
        of the palm target (``forearm_margin_deg`` inside it) so that the target is reachable from it; ``fore_w``:
        the palm blend; ``fore_rw``: the target wrist-yaw rotations when wrist-box rows are active."""
        b = clip.body
        out = np.zeros((len(palm), 2, 3))
        rws = np.zeros((len(palm), 2, 3, 3))
        frames = self._wrist_frames()
        for k, s in enumerate(SIDES):
            u = b.positions[:, b.index(f"{s}_wrist")] - b.positions[:, b.index(f"{s}_elbow")]
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            Rw = palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T
            if frames is not None:  # the wrist's canonical frame (RP1's roll, yaw, pitch wrist)
                Rw = Rw @ frames[k].T
            rws[:, k] = Rw
            d = np.einsum("tji,tj->ti", Rw, u)
            p = np.clip(np.arcsin(np.clip(d[:, 2], -1.0, 1.0)), self.fore_lo[k, 0], self.fore_hi[k, 0])
            y = np.clip(np.arctan2(-d[:, 1], d[:, 0]), self.fore_lo[k, 1], self.fore_hi[k, 1])
            dc = np.stack([np.cos(p) * np.cos(y), -np.cos(p) * np.sin(y), np.sin(p)], 1)
            out[:, k] = np.einsum("tij,tj->ti", Rw, dc)
        res = {"fore_dir": out, "fore_w": np.asarray(blend, dtype=np.float64)}
        has_box = (float(self.cfg["forearm_weight"]) * float(self.cfg["forearm_box_scale"]) > 0
                   or float(self.cfg["refine_w_forearm_deg"]) * float(self.cfg["refine_forearm_box_scale"]) > 0)
        if has_box:
            res["fore_rw"] = np.ascontiguousarray(rws)
        return res

    def object_frames(self, clip: HOIInput, scene: SceneMap, obj: ObjectModel) -> dict[str, np.ndarray]:
        """Object spheres (``obj_frame``: the carrier's wrist where held, else the world), gates and the table."""
        tb = self.table
        T, O = clip.num_frames, tb.object_size
        out: dict[str, np.ndarray] = {}
        oc = np.zeros((T, O, 3))
        orad = np.full((T, O), -SC_FAR)
        frame = np.full(T, tb.world, dtype=np.int64)
        held = np.zeros(T, bool)
        if obj.held_part >= 0 and len(obj.spheres):
            sp = obj.spheres[_order(obj.spheres[:, :3])]
            n = min(len(sp), O)
            sp = np.r_[sp[:n], np.repeat(sp[n - 1:n], O - n, 0)]
            held = obj.hold >= 0.5
            idx = np.arange(T)
            c = obj.carrier
            rel = np.where(held[:, None, None], self.mounts[c] @ obj.grasp[idx, c], obj.placed[:, obj.held_part])
            oc = np.einsum("tij,nj->tni", rel[:, :3, :3], sp[:, :3]) + rel[:, None, :3, 3]
            orad = np.broadcast_to(sp[:, 3], (T, O)).copy()
            frame = np.where(held, self.wrists[c], tb.world)
        g = np.arange(O).reshape(-1, GROUP)
        gc, gr = _bounds(oc, orad, g)
        out["obj_frame"] = frame.astype(np.int32)
        out["obj_c"], out["obj_r"], out["obj_gc"] = oc, orad, gc
        out["obj_gr"] = np.where(orad[:, g].max(-1) < 0, -SC_FAR, gr)
        head_on = held & (obj.head > 0)
        table_on = held & obj.table
        out["head_on"] = head_on.astype(np.float64)
        out["table_on"] = table_on.astype(np.float64)
        out["obj_gate"] = (head_on | table_on).astype(np.float64)
        inv, lo, hi, top = np.eye(4), np.full(3, -1e3), np.full(3, 1e3), -1e3
        if clip.table_poses is not None and clip.table_vertices is not None:
            tab = scene.poses(clip.table_poses)
            tv = clip.table_vertices * scene.scale
            lo, hi = tv.min(0), tv.max(0)
            thin = int(np.argmin(hi - lo))
            lo, hi = lo.copy(), hi.copy()
            lo[thin], hi[thin] = -1e3, 1e3
            top = float((tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max())
            inv = np.linalg.inv(tab[0])
        out["tab_inv"] = np.broadcast_to(inv, (T, 4, 4)).copy()
        out["tab_lo"] = np.broadcast_to(lo, (T, 3)).copy()
        out["tab_hi"] = np.broadcast_to(hi, (T, 3)).copy()
        out["tab_top"] = np.full(T, top)
        return out

    def torso_targets(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        """``[T, 4, 4]`` the robot torso's expected poses: the locomotion pelvis target and the torso's rotation target,
        the torso origin at its zero-pose offset from the pelvis."""
        import jax.numpy as jnp

        key = ("targets",)
        if key not in self._compiled:
            pre = self.loco.preprocess
            fl = [f.robot for f in self.loco.config.frames]
            ip, it = fl.index(self.model.config.root_link), fl.index(self.torso_link)

            def one(poses, params):
                ref = pre({"poses": poses, "params": params})
                return ref["frame_pos"][ip], ref["frame_rmat"][ip], ref["frame_rmat"][it]

            self._compiled[key] = RowProgram(one, (np.asarray(frames["poses"])[0], np.asarray(frames["params"])[0]))
        pp, pr, tr = (np.asarray(x) for x in self._compiled[key](jnp.asarray(frames["poses"]), jnp.asarray(frames["params"])))
        tfs0 = self.model.zero_pose_transforms()
        pel = np.tile(np.eye(4), (len(pp), 1, 1))
        pel[:, :3, :3], pel[:, :3, 3] = pr, pp
        root = self.model.link_joint_index(self.model.config.root_link)
        off = np.linalg.inv(tfs0[root]) @ tfs0[self.torso_joint]
        return torso_estimate(pel, tr, off[:3, 3])

    def object_model(self, clip: HOIInput, plan: Any, scene: SceneMap, params: Any,
                     placed: np.ndarray | None = None) -> ObjectModel:
        """The clip's :class:`ObjectModel` (the head relation from the locomotion torso targets)."""
        cfg = self.cfg
        lf = self.loco.frames(clip.body, params)
        torso = self.torso_targets(lf) if self.head is not None and cfg["head_relation"] else None
        parts = (getattr(clip, "meta", None) or {})
        from extreme_motion_retargeting.tasks.hoi.floating import parts_setting

        parts_dir = cfg.get(parts_setting(parts.get("dataset"), len(clip.parts) > 1))
        st = {k: cfg[k] for k in ("head_relation", "head_near_m", "head_far_m", "head_sigma_frames",
                                  "head_max_offset_m", "rest_speed_mps")}
        if cfg.get("body_head_max_offset_m") is not None and cfg["head_max_offset_m"] == TWO_STAGE_DEFAULTS["head_max_offset_m"]:
            st["head_max_offset_m"] = float(cfg["body_head_max_offset_m"])
        st["object_spheres"] = int(cfg.get("object_spheres", 32))
        return ObjectModel.build(clip, plan, scene, torso=torso, head=self.head, torso_offset=self.torso_offset,
                                 parts_dir=parts_dir, settings=st, placed=placed)

    # ------------------------------------------------------------------ programs
    def _sweep_program(self, row: dict[str, np.ndarray], dt: float) -> tuple[dict[str, Any], float]:
        key = ("sweep", tuple(sorted(row)))
        if key in self._compiled:
            return self._compiled[key], 0.0
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import rmat_to_quat_wxyz

        t0 = time.perf_counter()
        F = _frax_parts()
        solver = F["ReducedDiffIKSolver"](self.robot, self.tasks, self.hard, self.active,
                                          regularization=self.regularization, solver_tol=self.solver_tol)
        loco, robot = self.loco, self.robot
        pre = loco.preprocess
        steps = int(self.cfg["sweep_steps"])
        conv_iters = int(loco.config.solver.converge_max_iters)
        conv_tol = float(loco.config.solver.converge_tol)
        conv_dt = 1.0 / float(solver.max_gain)
        root = loco.config.root_frame
        data = [k for k in row if k not in ("poses", "params", "contact", "root_vel")]

        def ref_of(frame):
            ref = pre(frame)
            ref.update({k: frame[k] for k in data})
            return ref

        def init(first):
            ref0 = ref_of(first)
            q0 = jnp.asarray(robot.default_configuration).at[:3].set(ref0["frame_pos"][root])
            q0 = q0.at[3:7].set(rmat_to_quat_wxyz(ref0["frame_rmat"][root]))
            if "contact" in ref0:
                free = {**ref0, "contact": jnp.zeros_like(ref0["contact"]),
                        "palm_w": jnp.zeros_like(ref0["palm_w"]),
                        "rel_w": jnp.zeros_like(ref0["rel_w"])}
                if "fore_w" in ref0:
                    free["fore_w"] = jnp.zeros_like(ref0["fore_w"])
                state, it = solver.converge(solver.init(q0), free, conv_iters, conv_dt, conv_tol)
                state, it2 = solver.converge(state, ref0, min(conv_iters, 4), conv_dt, conv_tol)
                return state, it + it2
            return solver.converge(solver.init(q0), ref0, conv_iters, conv_dt, conv_tol)

        def step(state, frame, dt):
            ref = ref_of(frame)

            def one(s, _):
                s, _, info = solver.step(s, ref, dt)
                return s, info.cost

            state, costs = jax.lax.scan(one, state, None, length=steps)
            return state, (state.q, costs[-1])

        lowered = jax.jit(init).lower(row)
        self._compiled[key] = {"init": lowered.compile(), "loop": ScanProgram(step, lowered.out_info[0], row,
                                                                              consts=(float(dt),)),
                               "solver": solver}
        return self._compiled[key], time.perf_counter() - t0

    def sweep(self, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, Any]]:
        """The causal sweep: ``[T, nq]`` and timing (``sweep_s``, ``sweep_compile_s``, first-frame iterations)."""
        import jax

        dt = 1.0 / float(fps)
        row = jax.tree.map(lambda x: np.asarray(x)[0], frames)
        prog, comp = self._sweep_program(row, dt)
        t0 = time.perf_counter()
        state, iters = prog["init"](row)
        q0 = np.asarray(state.q)
        _, (q, cost) = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], frames), dt)
        q = np.concatenate([q0[None], q])
        return q, {"sweep_s": time.perf_counter() - t0, "sweep_compile_s": comp, "init_iters": int(iters),
                   "sweep_cost_median": float(np.median(cost)) if len(cost) else 0.0}

    def _lin_program(self, T: int) -> tuple[dict[str, Any], float]:
        key = ("lin",)
        if key in self._compiled:
            progs = self._compiled[key]
            return progs, sum(progs[k].prepare(T) for k in ("lin", "rows", "gaps"))
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import orientation_error_quat
        from frax.utils.spatial_utils import point_jacobians

        t0 = time.perf_counter()
        J_ = _jax_parts()
        robot, act = self.robot, jnp.asarray(self.active)
        wrists, mounts, feet, elbows = self.wrists, self.mounts, self.feet, self.elbows
        fj = np.concatenate([np.full(len(p), j) for j, p in zip(self.feet, self.foot_points, strict=True)])
        fp = jnp.asarray(np.concatenate(self.foot_points))
        all_fj = np.concatenate([np.full(len(p), j) for j, p in zip(self.feet, self.all_foot_points, strict=True)])
        all_fp = jnp.asarray(np.concatenate(self.all_foot_points))
        arm = np.array([[self.model.link_joint_index(f"{sd}_{k}") for k in arm_links()] for sd in ("left", "right")])
        trunk = np.array([self.model.link_joint_index(self.model.config.root_link), self.torso_joint])
        from extreme_motion_retargeting.tasks.hoi.leg_rows import hip_links

        hips = np.array([self.model.link_joint_index(h) for h in hip_links(self)])
        torso = self.torso_joint

        def one(q, pos, rmat, trot, rel):
            tfs = robot.joint_to_world_transforms(q)
            Jv, Jw = robot._joint_jacobians(tfs)
            P, Pv, Pw = J_["palm_frames"](robot, tfs, Jv, Jw, wrists, mounts)
            e = jnp.concatenate([P[:, :3, 3] - pos, jax.vmap(orientation_error_quat)(P[:, :3, :3], rmat)], axis=1)
            Jp = jnp.concatenate([Pv, Pw], axis=1)[..., act]
            Jf = jnp.concatenate([Jv[feet], Jw[feet]], axis=1)[..., act]
            r = jnp.einsum("kab,kb->ka", tfs[fj, :3, :3], fp)
            z = tfs[fj, 2, 3] + r[:, 2]
            Jz = point_jacobians(Jv[fj], Jw[fj], r)[:, 2][..., act]
            er = jax.vmap(orientation_error_quat)(tfs[trunk, :3, :3], trot)
            x = tfs[elbows, :3, 0]
            Jx = -jnp.cross(x[:, :, None], Jw[elbows], axisa=1, axisb=1, axisc=1)[..., act]
            er2, Jrel = J_["relative_rows"](robot, q, wrists, mounts, rel)
            return (e, Jp, Jf, z, Jz, tfs[arm, :3, 3], Jv[arm][..., act], tfs[feet, :3, 3], er, Jw[trunk][..., act],
                    jnp.mean(tfs[hips, :2, 3], axis=0), jnp.mean(Jv[hips], axis=0)[:2][..., act], tfs[torso, :3, :3],
                    x, Jx, er2, Jrel[..., act])

        def rows(q, ref):
            G, h = self.sphere_rows.evaluate(q, ref)
            out = [h, -G[:, act]]
            if self.object_rows is not None:
                Go, ho = self.object_rows.measure(q, ref)
                out += [ho, -Go[:, act]]
            return tuple(out)

        def gaps(q, ref):
            tfs = robot.joint_to_world_transforms(q)
            tfa = jnp.concatenate([tfs, jnp.eye(4, dtype=tfs.dtype)[None]])
            zf = (tfs[all_fj, 2, 3] + jnp.einsum("kab,kb->ka", tfs[all_fj, :3, :3], all_fp)[:, 2] - self.floor_margin).min()
            out = [zf, self.sphere_rows.min_gap(tfa, ref)]
            if self.object_rows is not None:
                out.append(self.object_rows.min_gap(tfs, tfa, ref))
            return tuple(out)

        z = np.zeros(robot.nq)
        rel0 = {"rel_c": np.zeros(()), "rel_pos": np.zeros(3), "rel_rmat": np.eye(3)}
        progs = {
            "lin": MapProgram(one, (z, np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), rel0), block=LIN_BLOCKS),
            "rows": MapProgram(rows, (z, self._row_example()), block=LIN_BLOCKS),
            "gaps": MapProgram(gaps, (z, self._row_example()), block=LIN_BLOCKS),
            "diff": RowProgram(robot.difference, (z, z), block=256),
            "integ": RowProgram(lambda q, v: robot.integrate(q, v, 1.0), (z, np.zeros(robot.nv)), block=256),
        }
        for k in ("lin", "rows", "gaps"):
            progs[k].prepare(T)
        self._compiled[key] = progs
        return progs, time.perf_counter() - t0

    def _row_example(self) -> dict[str, np.ndarray]:
        tb = self.table
        S, O = tb.hand_size, tb.object_size
        return {"hand_c": np.zeros((2, S, 3)), "hand_r": np.zeros((2, S)), "hand_gc": np.zeros((2, S // GROUP, 3)),
                "hand_gr": np.zeros((2, S // GROUP)), "hand_fc": np.zeros((2, HAND_FLOOR, 3)),
                "hand_fr": np.zeros((2, HAND_FLOOR)), "obj_frame": np.zeros((), np.int32), "obj_c": np.zeros((O, 3)),
                "obj_r": np.zeros(O), "obj_gc": np.zeros((O // GROUP, 3)), "obj_gr": np.zeros(O // GROUP),
                "head_on": np.zeros(()), "table_on": np.zeros(()), "obj_gate": np.zeros(()), "tab_inv": np.eye(4),
                "tab_lo": np.zeros(3), "tab_hi": np.zeros(3), "tab_top": np.zeros(())}

    def _row_data(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: np.asarray(frames[k]) for k in self._row_example()}

    def hard_rows(self, q: np.ndarray, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The hard rows at ``q [T, nq]``: ``sc`` / ``obj`` ``(h [T, R] m, J [T, R, n])`` (self-collision and floor
        sphere rows; object rows)."""
        import jax.numpy as jnp

        progs, _ = self._lin_program(len(q))
        out = [np.asarray(x) for x in progs["rows"](jnp.asarray(q), self._row_data(frames))]
        res = {"sc": (out[0], out[1])}
        if len(out) > 2:
            res["obj"] = (out[2], out[3])
        return res

    # ------------------------------------------------------------------ refine
    def refine(self, q: np.ndarray, frames: dict[str, np.ndarray], foot_w: np.ndarray, fps: float,
               iters: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Banded Gauss-Newton on the whole clip (module docstring); returns ``q`` and timing / per-iteration costs."""
        import jax.numpy as jnp
        import scipy.sparse as sp
        from scipy.linalg import solveh_banded

        from extreme_motion_retargeting.tasks.hoi.elbow_rows import add_elbow_rows, arm_columns, target_dirs
        from extreme_motion_retargeting.tasks.hoi.leg_rows import add_hip_centre_rows, add_knee_rows, knee_columns

        cfg = self.cfg
        T = len(q)
        n = len(self.active)
        prog, comp = self._lin_program(T)
        t0 = time.perf_counter()
        nvf, nqf = self.robot.nv_floating, self.robot.nq_floating
        wa = np.full(n, float(cfg["smooth_w_acc"]) * float(cfg["refine_acc_scale"]))
        wa[:3] = float(cfg["smooth_w_pelvis_acc"])
        wa[3:6] = float(cfg["smooth_w_rot_acc"])
        wa = wa * fps ** 2
        D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T))
        V = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
        wv = np.full(n, float(cfg["smooth_w_vel"]) * fps)
        band = _Band(T, n)
        ab_static = band.sparse(sp.kron((D.T @ D).tocsr(), sp.diags(wa ** 2)).tocsr())
        if wv.any():
            ab_static += band.sparse(sp.kron((V.T @ V).tocsr(), sp.diags(wv ** 2)).tocsr())
        lam = float(cfg["smooth_damping"]) ** 2
        pw = np.asarray(frames["palm_w"])
        pboost = frames.get("palm_boost")
        if pboost is not None:
            pw = pw * np.asarray(pboost)
        w_palm = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"]))]
        w_foot = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_foot_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_foot_mm"]))]
        prior = np.full(n, float(cfg["smooth_w_prior"]))
        prior[3:6] *= float(cfg["smooth_prior_base_rot"])
        for k, i in enumerate(self.active[6:] - nvf):
            if self.joint_names[i].startswith("waist_"):
                prior[6 + k] *= float(cfg["smooth_prior_waist"])
        prior = prior ** 2
        floor_t = self.floor_margin
        wfl = 1e3 * float(cfg["smooth_w_floor_mm"])
        sc_mm = (float(cfg["smooth_w_self_mm"]) if cfg["smooth_w_self_mm"] != TWO_STAGE_DEFAULTS["refine_w_self_mm"]
                 else float(cfg["refine_sc_weight_mm"]))
        wsc = 1e3 * sc_mm
        wdir = 100.0 * float(cfg["smooth_w_arm_dir_cm"])
        ua_w2 = frames.get("upper_arm_w2")
        n_active = (int(cfg["smooth_active_rounds"])
                    if cfg["smooth_active_rounds"] != DEFAULTS["smooth_active_rounds"]
                    else int(cfg["refine_active_rounds"]))
        wsw = 1e3 * float(cfg["smooth_w_swing_mm"])
        wtr = np.degrees(1.0) * float(cfg["smooth_w_trunk_deg"])
        wfo = np.degrees(1.0) * float(cfg["refine_w_forearm_deg"])
        wfo_box = wfo * float(cfg["refine_forearm_box_scale"])
        wel = 100.0 * float(cfg["smooth_w_elbow_cm"]) * float(cfg["refine_elbow_scale"])
        wkn = float(cfg["smooth_w_knee_deg"]) * float(cfg["refine_knee_scale"])
        hip_mm = (float(cfg["smooth_w_pelvis_mm"]) if cfg["smooth_w_pelvis_mm"] != DEFAULTS["smooth_w_pelvis_mm"]
                  else float(cfg["refine_w_hip_mm"]))
        wpel = 1e3 * hip_mm
        arm_dir, aw = frames.get("arm_dir"), frames.get("arm_dir_w2")
        elbow_cols = arm_columns(self.joint_names, self.active, nvf)
        knee_cols = knee_columns(self.joint_names, self.active, nvf)
        qc = jnp.asarray(q)
        qr = jnp.asarray(q)
        pos, rmat = jnp.asarray(frames["palm_pos"]), jnp.asarray(frames["palm_rmat"])
        trot = jnp.asarray(frames["trunk_rmat"])
        rel = {"rel_c": jnp.asarray(frames["rel_c"]), "rel_pos": jnp.asarray(frames["rel_pos"]),
               "rel_rmat": jnp.asarray(frames["rel_rmat"])}
        rw = np.asarray(frames["rel_w"])[:, None] * np.r_[np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])),
                                                          np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"]))]
        fore_w = np.asarray(frames["fore_w"])
        fore = np.asarray(frames["fore_dir"])
        fore_rw = frames.get("fore_rw")
        n_iters = int(cfg["smooth_iters"] if iters is None else iters)
        hold_iters = min(int(cfg["refine_elbow_hold_iters"]), max(n_iters - 1, 0))
        costs = []
        for it in range(n_iters):
            (e, Jp, Jf, z, Jz, Pa, Ja, Pf, er, Jr, p_hc, J_hc, Rt, xe, Jx, erel, Jrel) = (
                np.asarray(x) for x in prog["lin"](qc, pos, rmat, trot, rel))
            if it == 0:
                foot_ref = Pf
                hr = [np.asarray(x) for x in prog["rows"](qc, self._row_data(frames))]
                hs = np.concatenate(hr[0::2], axis=1)
                Js = np.concatenate(hr[1::2], axis=1)
            qn = np.array(qc)
            dq = np.asarray(prog["diff"](qc, jnp.concatenate([qc[1:], qc[-1:]])))[:-1]
            y = np.zeros((T, n))
            y[:, :3] = qn[:, :3]
            y[:, 6:] = qn[:, nqf:][:, self.active[6:] - nvf]
            y[1:, 3:6] = np.cumsum(dq[:, 3:6], axis=0)
            dref = np.asarray(prog["diff"](qc, qr))[:, self.active]
            a = D @ y
            Wp = (pw[:, :, None] * w_palm[None, None]) ** 2
            Wf = (np.asarray(foot_w)[:, :, None] * w_foot[None, None]) ** 2
            Hp_, gp_ = _normal(Jp, Wp, e)
            Hb = Hp_ + _normal(Jf, Wf)[0]
            Hb += lam * np.eye(n)[None] + np.diag(prior)[None]
            g0 = -gp_ + prior[None] * dref
            cost = float((Wp * e ** 2).sum() + (prior[None] * dref ** 2).sum() + ((a * wa) ** 2).sum())
            if rw.any():
                Hrl, grl = _normal(Jrel, rw ** 2, erel)
                Hb += Hrl
                g0 -= grl
                cost += float(((rw * erel) ** 2).sum())
            if wsw > 0:
                Ws = (wsw * (1.0 - np.clip(np.asarray(foot_w), 0.0, 1.0))) ** 2
                Hsw, gsw = _normal(Jf[:, :, :3], Ws[:, :, None], Pf - foot_ref)
                Hb += Hsw
                g0 -= gsw
            if "hip_xy" in frames and wpel > 0:
                add_hip_centre_rows(Hb, g0, p_hc, J_hc, np.asarray(frames["hip_xy"]), wpel)
                cost += float(wpel ** 2 * ((p_hc - frames["hip_xy"]) ** 2).sum())
            if "knee_flex" in frames and wkn > 0:
                add_knee_rows(Hb, g0, y, knee_cols, np.asarray(frames["knee_flex"]), wkn)
            eb = None
            if wfo_box > 0 and fore_rw is not None:
                d_cur = np.einsum("tsji,tsj->tsi", fore_rw, xe)
                # the box rows weigh inside the box too (zero residual, a damping J^T J), as ForearmTask's do
                pc = np.clip(np.arcsin(np.clip(d_cur[:, :, 2], -1.0, 1.0)), self.fore_lo[:, 0], self.fore_hi[:, 0])
                yc = np.clip(np.arctan2(-d_cur[:, :, 1], d_cur[:, :, 0]), self.fore_lo[:, 1], self.fore_hi[:, 1])
                dc = np.stack([np.cos(pc) * np.cos(yc), -np.cos(pc) * np.sin(yc), np.sin(pc)], axis=2)
                eb = xe - np.einsum("tsij,tsj->tsi", fore_rw, dc)
            if wel > 0 and "elbow_dir_h" in frames:
                u = target_dirs(frames, Rt)
                if it >= n_iters - hold_iters:
                    u = Pa[:, :, 1] - Pa[:, :, 0]
                    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
                ew = np.asarray(frames["elbow_w"])
                if eb is not None:
                    ew = ew / (1.0 + (40.0 * np.linalg.norm(eb[:, ::-1], axis=-1)) ** 2)
                add_elbow_rows(Hb, g0, Pa, Ja, Jp, elbow_cols, u, wel * ew)
            if wtr > 0:
                Htr, gtr = _normal(Jr, wtr ** 2, er)
                Hb += Htr
                g0 -= gtr
                cost += float(wtr ** 2 * (er ** 2).sum())
            if wfo > 0:
                ef = xe - fore
                Hfo, gfo = _normal(Jx, (wfo * fore_w)[:, :, None] ** 2, ef)
                Hb += Hfo
                g0 -= gfo
                cost += float((((wfo * fore_w)[:, :, None] * ef) ** 2).sum())
            if eb is not None:
                Hfb, gfb = _normal(Jx, (wfo_box * fore_w)[:, :, None] ** 2, eb)
                Hb += Hfb
                g0 -= gfb
                cost += float((((wfo_box * fore_w)[:, :, None] * eb) ** 2).sum())
            if wdir > 0 and arm_dir is not None:
                v = np.stack([Pa[:, :, 1] - Pa[:, :, 0], Pa[:, :, 2] - Pa[:, :, 1]], 2)
                Jv_ = np.stack([Ja[:, :, 1] - Ja[:, :, 0], Ja[:, :, 2] - Ja[:, :, 1]], 2)
                res = v - np.linalg.norm(v, axis=-1, keepdims=True) * arm_dir
                w_ad = 1.0 if aw is None else aw[:, :, None, None]
                if ua_w2 is not None:
                    w_ad = w_ad * ua_w2
                Hd_, gd_ = _normal(Jv_, w_ad, res)
                Hb += wdir ** 2 * Hd_
                g0 -= wdir ** 2 * gd_
                cost += float(wdir ** 2 * (w_ad * res ** 2).sum())
            ga = -(D.T @ (a * wa ** 2)).reshape(-1) - (V.T @ ((V @ y) * wv ** 2)).reshape(-1)
            on_f, on_s = z < floor_t, hs < 0.0
            Hf = Hs = None
            for _ in range(n_active):
                if Hf is None:
                    Hf, gf = _active_rows(Jz, on_f, wfl ** 2, z - floor_t)
                if Hs is None:
                    Hs, gs = _active_rows(Js, on_s, wsc ** 2, hs)
                g = g0 - gf - gs
                d = solveh_banded(band.assemble(ab_static, Hb + Hf + Hs), g.reshape(-1) + ga, lower=True,
                                  overwrite_ab=True, check_finite=False).reshape(T, n)
                zp = z + np.matmul(Jz, d[:, :, None])[:, :, 0]
                hp = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
                new_f, new_s = on_f | (zp < floor_t - 1e-4), on_s | (hp < -1e-4)
                same_f, same_s = (new_f == on_f).all(), (new_s == on_s).all()
                if same_f and same_s:
                    break
                if not same_f:
                    Hf = None
                if not same_s:
                    Hs = None
                on_f, on_s = new_f, new_s
            cost += float(wfl ** 2 * (np.minimum(z - floor_t, 0.0) ** 2).sum() + wsc ** 2 * (np.minimum(hs, 0.0) ** 2).sum())
            costs.append(cost)
            hs = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
            v = np.zeros((T, self.robot.nv))
            v[:, self.active] = d
            qc = prog["integ"](qc, jnp.asarray(v))
        qs = np.array(qc)
        qs[:, nqf:] = np.clip(qs[:, nqf:], self.loco.q_min, self.loco.q_max)
        return qs, {"refine_s": time.perf_counter() - t0, "refine_compile_s": comp, "refine_costs": costs}

    # ------------------------------------------------------------------ projection
    def _proj_program(self, row: dict[str, np.ndarray], dt: float) -> tuple[Any, float]:
        key = ("proj", tuple(sorted(row)))
        if key in self._compiled:
            return self._compiled[key], 0.0
        import jax
        import jax.numpy as jnp
        from frax.ik import FrameTask, JointTask

        t0 = time.perf_counter()
        F = _frax_parts()
        cfg = self.cfg
        pelvis = self.model.link_joint_index(self.model.config.root_link)
        body_v = self.active[6:]
        foot_task = F["WeightedFrameTask"](self.robot, self.feet, gain_pos=self.gain, gain_rot=self.gain,
                                           weight_pos=float(cfg["plant_weight"]),
                                           weight_rot=float(cfg["palm_rot_weight"]),
                                           pos_key="foot_pos", rot_key="foot_rmat", w_key="foot_w")
        tasks = (JointTask(self.robot, body_v, "q_track", gain=self.gain, weight=float(cfg["track_w_joint"])),
                 FrameTask(self.robot, [pelvis], gain_pos=self.gain, gain_rot=self.gain,
                           weight_pos=float(cfg["track_w_pelvis"]), weight_rot=float(cfg["track_w_pelvis"]),
                           pos_key="pelvis_pos", rot_key="pelvis_rmat"),
                 foot_task, self.palm_task, self.rel_task)
        if self.fore_task is not None:
            tasks = tasks + (self.fore_task,)
        solver = F["ReducedDiffIKSolver"](self.robot, tasks, self.hard, self.active,
                                          regularization=self.regularization, solver_tol=self.solver_tol)
        steps = int(cfg["track_steps"])

        def step(state, frame, dt):
            q = jnp.where(frame["reset"] > 0, frame["q_start"], state.q)
            state = state._replace(q=q)
            state, _ = jax.lax.scan(lambda s, _: (solver.step(s, frame, dt)[0], None), state, None, length=steps)
            return state, state.q

        st0 = solver.init(jnp.zeros(self.robot.nq))
        self._compiled[key] = {"loop": ScanProgram(step, st0, row, consts=(float(dt),)), "solver": solver}
        return self._compiled[key], time.perf_counter() - t0

    def project(self, q: np.ndarray, frames: dict[str, np.ndarray], fps: float,
                foot_w: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """The gated projection: the frames where a hard row of ``q`` is below ``-projection_tol_m``, padded by
        ``projection_pad`` frames, solved again per frame tracking ``q`` with the hard rows and smoothly blended
        at window boundaries."""
        import jax
        import jax.numpy as jnp

        from extreme_motion_retargeting.tasks.hoi.object_stage import contact_blend

        cfg = self.cfg
        progs, comp0 = self._lin_program(len(q))
        t0 = time.perf_counter()
        gaps = [np.asarray(x) for x in progs["gaps"](jnp.asarray(q), self._row_data(frames))]
        tol = float(cfg["projection_tol_m"])
        bad = np.zeros(len(q), bool)
        info: dict[str, Any] = {}
        for k, h in zip(("floor", "sc", "obj"), gaps, strict=False):
            m = h < -tol
            bad |= m
            info[f"projection_{k}_frames"] = int(m.sum())
            info[f"projection_{k}_min_mm"] = float(1e3 * h.min()) if h.size else 0.0
        check_s = time.perf_counter() - t0
        if not bad.any() or not cfg.get("projection", True):
            return q, {"projection_s": check_s, "projection_compile_s": comp0, "projection_frames": 0, **info}
        from scipy.ndimage import binary_dilation

        pad = int(cfg["projection_pad"])
        win = binary_dilation(bad, iterations=pad) if pad > 0 else bad
        idx = np.flatnonzero(win)
        start = np.r_[True, np.diff(idx) > 1]
        nqf, nvf = self.robot.nq_floating, self.robot.nv_floating
        rf = self._track_poses(q[idx])
        pel, ft = rf[:, :1], rf[:, 1:]
        sub = {k: np.asarray(v)[idx] for k, v in frames.items()
               if k in ("palm_pos", "palm_rmat", "palm_w", "rel_c", "rel_pos", "rel_rmat", "rel_w",
                        "fore_dir", "fore_w", "fore_rw", *self._row_example())}
        sub["q_track"] = np.ascontiguousarray(q[idx][:, self.active[6:] - nvf + nqf])
        sub["pelvis_pos"] = np.ascontiguousarray(pel[:, :, :3, 3])
        sub["pelvis_rmat"] = np.ascontiguousarray(pel[:, :, :3, :3])
        sub["foot_pos"] = np.ascontiguousarray(ft[:, :, :3, 3])
        sub["foot_rmat"] = np.ascontiguousarray(ft[:, :, :3, :3])
        sub["foot_w"] = np.ones((len(idx), len(self.feet))) if foot_w is None else np.ascontiguousarray(np.asarray(foot_w)[idx])
        scale = float(cfg["track_palm_scale"])
        sub["palm_w"] = sub["palm_w"] * scale
        sub["rel_w"] = sub["rel_w"] * scale
        prev = np.maximum(idx - 1, 0)
        sub["q_start"] = q[prev]
        sub["reset"] = start.astype(np.float64)
        row = jax.tree.map(lambda x: np.asarray(x)[0], sub)
        dt = 1.0 / float(fps)
        prog, comp = self._proj_program(row, dt)
        t1 = time.perf_counter()
        st0 = prog["solver"].init(jnp.asarray(q[prev[0]]))
        _, qp = prog["loop"](st0, sub, dt)
        out = q.copy()
        if pad > 0:
            alpha = contact_blend(bad, pad)[idx]
            dq = np.asarray(progs["diff"](jnp.asarray(q[idx]), jnp.asarray(qp)))
            k = int(cfg.get("projection_median") or 0)
            if k > 1:
                from scipy.ndimage import median_filter

                dq = dq.copy()
                for seg in np.split(np.arange(len(idx)), np.flatnonzero(start)[1:]):
                    dq[seg] = median_filter(dq[seg], size=(k, 1), mode="nearest")
            out[idx] = np.asarray(progs["integ"](jnp.asarray(q[idx]), jnp.asarray(alpha[:, None] * dq)))
        else:
            out[idx] = qp
        info.update(projection_frames=int(len(idx)), projection_windows=int(start.sum()))
        return out, {"projection_s": check_s + time.perf_counter() - t1, "projection_compile_s": comp0 + comp, **info}

    projection = project

    def _track_poses(self, q: np.ndarray) -> np.ndarray:
        key = ("track_poses",)
        if key not in self._compiled:
            links = np.r_[self.model.link_joint_index(self.model.config.root_link), self.feet]
            robot = self.robot
            self._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[links], (np.zeros(robot.nq),))
        return np.asarray(self._compiled[key](q))

    def root_poses(self, q: np.ndarray) -> np.ndarray:
        key = ("root",)
        if key not in self._compiled:
            j = self.model.link_joint_index(self.model.config.root_link)
            robot = self.robot
            self._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[j], (np.zeros(robot.nq),))
        return np.asarray(self._compiled[key](q))

    def palm_poses(self, q: np.ndarray) -> np.ndarray:
        """``[T, 2, 4, 4]`` palm poses (right, left) of ``q [T, nq]``."""
        import jax.numpy as jnp

        key = ("palms",)
        if key not in self._compiled:
            robot, wrists, mounts = self.robot, self.wrists, jnp.asarray(self.mounts)
            self._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[wrists] @ mounts,
                                             (np.zeros(robot.nq),))
        return np.asarray(self._compiled[key](q))

    def elbow_rotations(self, q: np.ndarray) -> np.ndarray:
        """``[T, 2, 3, 3]`` the elbow links' rotations (right, left) of ``q [T, nq]``."""
        key = ("elbows",)
        if key not in self._compiled:
            robot, elbows = self.robot, self.elbows
            self._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[elbows, :3, :3],
                                             (np.zeros(robot.nq),))
        return np.asarray(self._compiled[key](q))

    def wrist_box(self, q: np.ndarray, palm: np.ndarray, blend: np.ndarray, full: float = 0.999) -> dict[str, float]:
        """On hand-frames with ``blend >= full``: the share (%) whose palm target ``palm [T, 2, 4, 4]`` needs a wrist
        pitch or yaw outside the joint limits from the elbow of ``q [T, nq]`` (``outside_box_pct``)."""
        Re = self.elbow_rotations(q)
        n = out = 0
        for k, ch in enumerate(self._wrist_chains()):
            m = np.asarray(blend)[:, k] >= full
            if not m.any():
                continue
            req = np.einsum("tji,tjk->tik", Re[:, k], palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T)
            a = req[:, 0] if ch.canonical else req[:, 0] @ ch.frame.T  # the forearm in the wrist's (canonical) frame
            p = np.arcsin(np.clip(a[:, 2], -1.0, 1.0))
            y = np.arctan2(-a[:, 1], a[:, 0])
            ip, iy = (self.joint_names.index(j) for j in ch.joints[1:])
            lo, hi = self.loco.q_min, self.loco.q_max
            ob = (p < lo[ip]) | (p > hi[ip]) | (y < lo[iy]) | (y > hi[iy])
            n += int(m.sum())
            out += int(ob[m].sum())
        return {"hand_frames": n, "outside_box_pct": 100.0 * out / max(n, 1)}

    def full_q(self, q_body: np.ndarray) -> np.ndarray:
        """``[T, nq]`` the body model's configuration of ``q_body [T, 7 + n]``."""
        out = np.zeros((len(q_body), self.robot.nq))
        out[:, :7] = q_body[:, :7]
        out[:, self.robot.nq_floating:] = q_body[:, 7:]
        return out

    # ------------------------------------------------------------------ solve
    def smooth_frames(self, clip: HOIInput, scene: SceneMap, frames: dict[str, np.ndarray], blend: np.ndarray,
                      obj: ObjectModel | None = None, cblend: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """The refine's per-frame targets: trunk orientations, arm directions, hip centre, knees, elbow swivel."""
        from extreme_motion_retargeting.tasks.hoi.elbow_rows import smooth_frames as elbow_frames
        from extreme_motion_retargeting.tasks.hoi.leg_rows import smooth_frames as leg_frames

        cfg = self.cfg
        b = clip.body
        out = {"trunk_rmat": self.trunk_targets(frames)}
        dirs = []
        for sd in ("left", "right"):
            jp = [b.positions[:, b.index(f"{sd}_{k}")] for k in ("shoulder", "elbow", "wrist")]
            dirs.append(np.stack([jp[1] - jp[0], jp[2] - jp[1]], 1))
        arm = np.stack(dirs, 1)
        out["arm_dir"] = arm / np.linalg.norm(arm, axis=-1, keepdims=True)
        ua_s = float(cfg["refine_upper_arm_scale"])
        ua_a = float(cfg["refine_upper_arm_articulated"])
        if ua_s != 1.0 or ua_a != 1.0:
            if obj is None or obj.held_part < 0:
                s0 = np.full((len(arm), 2), ua_a ** 2)
            else:
                from scipy.ndimage import gaussian_filter1d, minimum_filter1d

                nh = minimum_filter1d(np.clip(obj.hold, 0.0, 1.0), size=25, mode="constant", cval=0.0)
                nh = np.minimum(nh, gaussian_filter1d(nh, 9.0, axis=0, mode="constant", cval=0.0))
                nh = nh * (1.0 - 0.4 * np.clip(obj.head, 0.0, 1.0))
                s0 = ((1.0 + (ua_s - 1.0) * nh) ** 2)[:, None] * blend[:, ::-1]
                s0 = np.maximum(s0, 1.0)
            out["upper_arm_w2"] = np.stack([s0, np.ones_like(s0)], 2)[..., None]
        if obj is not None and obj.held_part >= 0:
            from scipy.ndimage import gaussian_filter1d

            cb = np.zeros_like(blend) if cblend is None else np.clip(np.asarray(cblend, dtype=np.float64), 0.0, 1.0)
            if float(cfg["arm_dir_held_scale"]) != 1.0:
                lift = obj.hold * (1.0 - np.clip(obj.head, 0.0, 1.0))
                follow = np.clip(blend - cb[:, ::-1], 0.0, 1.0) * lift[:, None]
                follow = np.maximum(follow, (1.0 - cb) * follow[:, ::-1])
                sg = float(cfg["arm_dir_held_sigma_frames"])
                if sg > 0:
                    follow = np.minimum(follow, gaussian_filter1d(follow, sg, axis=0, mode="nearest"))
                m = 1.0 + (float(cfg["arm_dir_held_scale"]) - 1.0) * follow[:, ::-1]
                out["arm_dir_w2"] = np.ascontiguousarray(m ** 2)
            cscale = float(cfg["refine_contact_palm_scale"])
            if cscale != 1.0 and cblend is not None:
                support_c = cb * (1.0 - np.clip(obj.hold, 0.0, 1.0))[:, None]
                support_c = np.maximum(support_c, gaussian_filter1d(support_c, 2.0, axis=0, mode="nearest"))
                out["palm_boost"] = 1.0 + (cscale - 1.0) * support_c
        out["pelvis_xy"] = scene.scale * b.positions[:, b.index("pelvis"), :2]
        out.update(leg_frames(cfg, b, scene.scale, self.joint_names, self.loco.q_min, self.loco.q_max))
        out.update(elbow_frames(cfg, b, self.torso_offset, blend))
        return out

    def trunk_targets(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        fl = list(self.loco.config.frames)
        out = []
        for link in (self.model.config.root_link, self.torso_link):
            k = next(i for i, f in enumerate(fl) if f.robot == link)
            quat = np.asarray(frames["poses"])[:, k, 3:]
            out.append(Rotation.from_quat(quat, scalar_first=True).as_matrix() @ fl[k].rot_offset_matrix())
        return np.ascontiguousarray(np.stack(out, 1))

    def solve(self, clip: HOIInput, scene: SceneMap, params: Any, plan: Any, placed: np.ndarray | None = None
              ) -> BodyResult:
        """The body solve of ``clip`` for the hand plan ``plan`` (module docstring)."""
        from extreme_motion_retargeting.tasks.locomotion.engine import contact_weights

        t0 = time.perf_counter()
        obj = self.object_model(clip, plan, scene, params, placed)
        palm = palm_targets(plan, obj.placed)
        frames = self.frames(clip, scene, params, plan, obj, palm)
        blend = np.clip(np.asarray(plan.blend, dtype=np.float64), 0.0, 1.0)
        cblend = np.clip(np.asarray(plan.contact, dtype=np.float64), 0.0, 1.0)
        extra = self.smooth_frames(clip, scene, frames, blend, obj=obj, cblend=cblend)
        cl = self.loco.config.contact_lock
        foot_w = contact_weights(self.loco.foot_contacts(clip.body), cl.min_frames, cl.blend_frames)
        prep_s = time.perf_counter() - t0
        q, ts = self.sweep(frames, clip.fps)
        q, tr = self.refine(q, {**frames, **extra}, foot_w, clip.fps)
        q, tp = self.project(q, frames, clip.fps, foot_w=foot_w)
        t1 = time.perf_counter()
        nqf = self.robot.nq_floating
        q[:, nqf:] = np.clip(q[:, nqf:], self.loco.q_min, self.loco.q_max)
        achieved = self.palm_poses(q)
        objects = obj.part_poses(achieved)
        object_s = time.perf_counter() - t1
        T = clip.num_frames
        solve_s = prep_s + ts["sweep_s"] + tr["refine_s"] + tp["projection_s"] + object_s
        timing = {"prep_s": prep_s, "sweep_s": ts["sweep_s"], "refine_s": tr["refine_s"],
                  "projection_s": tp["projection_s"], "object_s": object_s, "solve_s": solve_s,
                  "compile_s": ts["sweep_compile_s"] + tr["refine_compile_s"] + tp["projection_compile_s"],
                  "sweep_us_per_frame": 1e6 * ts["sweep_s"] / T, "refine_us_per_frame": 1e6 * tr["refine_s"] / T,
                  "projection_us_per_frame": 1e6 * tp["projection_s"] / T}
        diag = {**obj.diagnostics, "init_iters": ts["init_iters"], "refine_costs": tr["refine_costs"],
                **{k: v for k, v in tp.items() if k not in ("projection_s", "projection_compile_s")}}
        q_body = np.zeros((T, 7 + len(self.joint_names)))
        q_body[:, :7] = q[:, :7]
        q_body[:, 7:] = q[:, nqf:]
        return BodyResult(q_body=q_body, joint_names=list(self.joint_names), achieved_palm=achieved,
                          object_poses=objects, timing=timing, diagnostics=diag, palm_target=palm)


def palm_targets(plan: Any, part_poses: np.ndarray) -> np.ndarray:
    """``[T, 2, 4, 4]`` the plan's palms on the placed parts, blended toward the free-hand palms by ``1 - blend``."""
    from extreme_motion_retargeting.tasks.hoi.object_stage import blend_rotations

    T = len(part_poses)
    idx = np.arange(T)
    near = np.stack([part_poses[idx, np.asarray(plan.part)[:, k]] @ np.asarray(plan.palm_in_part)[:, k]
                     for k in range(2)], axis=1)
    out = np.array(near, dtype=np.float64, copy=True)
    a = np.clip(np.asarray(plan.blend, dtype=np.float64), 0.0, 1.0)
    free = np.asarray(plan.palm_free, dtype=np.float64)
    for k in range(2):
        out[:, k, :3, 3] = a[:, k, None] * near[:, k, :3, 3] + (1.0 - a[:, k, None]) * free[:, k, :3, 3]
        out[:, k, :3, :3] = blend_rotations(free[:, k, :3, :3], near[:, k, :3, :3], a[:, k])
    return out


__all__ = ["BODY_DEFAULTS", "BodyResult", "BodySolver", "SphereTable", "build_sphere_table", "palm_targets",
           "reduce_spheres", "settings"]
