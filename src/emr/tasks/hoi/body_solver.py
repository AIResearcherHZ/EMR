"""HOI body solve of ``two_stage`` and ``hand_first``: the finger-free body follows the hand plan's palms, the held
object rides on the hands.

:class:`BodySolver` works on the body-only model (``unitree_g1`` / ``unitree_h2`` / ``roboparty_rp1`` kinematics) in
three steps:

1. **Causal sweep**: frame by frame, ``sweep_steps`` differential-IK steps from the previous frame's pose (the first
frame converged from the default pose). Soft rows: the locomotion frames and stance, the palms, on two-hand holds the
other palm relative to the carrier's, and the forearm direction (per robot). Hard rows (CBFs): joint limits; the floor;
self-collision of the body, hand and held-object spheres, chosen per step by a broad phase over groups of four spheres;
and, gated per frame, the held object outside the head slabs and above the table.

2. **Banded refine**: Gauss-Newton iterations on the whole clip (accelerations, palms, stance and swing feet, trunk, hip
centre, knees, arm directions, elbow swivel, forearm, two-hand rows, prior), with the floor, self-collision and, when
``smooth_w_limit_deg`` > 0, joint-limit rows in an active set, and in another one rows holding each joint and pelvis
acceleration the step would carry past its cap (``refine_acc_cap``, ``refine_pelvis_acc_cap``) at the cap.

3. **Gated projection**: the frames where a hard row is still violated, padded, solved again per frame tracking the
refined trajectory with the hard rows, and blended back smoothly (a running median of the correction by default)."""

from __future__ import annotations

import dataclasses
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from emr.array_cache import array_key, cached_arrays
from emr.solvers.block_programs import MapProgram, ProgramCache, ScanProgram
from emr.tasks.hoi.config import (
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
from emr.tasks.hoi.object_model import (
    ObjectModel,
    blend_rotations,
    cached_robot_head,
    contact_blend,
    reduce_head_pieces,
    torso_estimate,
)
from emr.tasks.hoi.types import SIDES, HOIInput, SceneMap

LIN_BLOCKS = (128, 256)
SC_FAR = 1.0e3
GROUP = 4
HAND_FLOOR = 8
UNCHECKED = -2.0e3
FOREARM_LINKS = ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")
_SPHERE_TABLE_MEMO: OrderedDict[Any, Any] = OrderedDict()
_SPHERE_TABLE_MEMO_MAX = 8
_JAX: Any = None
_FRAX: Any = None
BODY_DEFAULTS: dict[str, Any] = {
    "sc_rows": 24,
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
    # caps on the refine's accelerations (joints rad/s^2, pelvis translation m/s^2 per axis; 0: off) and their rows'
    # weight per unit past a cap, as a multiple of the acceleration rows' (BodySolver.refine). Since 0.2.1; the
    # evaluator's gates are 10.3 rad/s^2 (p99) and 0.64 m/s^2 (pelvis RMS)
    "refine_acc_cap": 7.0,
    "refine_pelvis_acc_cap": 1.5,
    "refine_acc_cap_scale": 6.0,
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
    "qp_ruiz": False,
    # running median (frames, odd; 0 / 1: off, the former output) of the projection's correction along each window:
    # the per-frame projection can return a one-frame outlier where a hard row switches on (G1 + Dex5
    # s1/eyeglasses_wear_1 frame 130: +6.3 deg of the left elbow for one frame, within +-0.4 deg around it), a
    # visible arm twitch. Default 3 since 0.1.9.2
    "projection_median": 3,
    # two_stage keeps the former stance hold, limit clip and linear rest-hold ramp; hand_first passes its own values
    # (HOIConfig: the jitter fixes of 0.1.9.2)
    "stance_lock_frames": 0,
    "stance_lock_settle": 5,
    "stance_ramp_frames": 4,
    "smooth_w_limit_deg": 0.0,
    "rest_ramp": "linear",
    "rest_ramp_frames": 4,
}
ROBOT_KEY, LEGACY_ROBOT_KEY = "two_stage_body", "arch_b_body"
ARCH_B_DEFAULTS, ARCH_B_TO_HAND_FIRST = TWO_STAGE_DEFAULTS, TWO_STAGE_TO_HAND_FIRST


def _quat_wxyz_to_rmat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-15)
    w = q[..., 0]
    x = q[..., 1]
    y = q[..., 2]
    z = q[..., 3]
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    return np.stack(
        [
            np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], -1),
            np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], -1),
            np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], -1),
        ],
        -2,
    )


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw = a[..., 0]
    ax = a[..., 1]
    ay = a[..., 2]
    az = a[..., 3]
    bw = b[..., 0]
    bx = b[..., 1]
    by = b[..., 2]
    bz = b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def _diff_np(q0: np.ndarray, q1: np.ndarray, quat_base: bool) -> np.ndarray:
    if not quat_base:
        return q1 - q0
    qr = _quat_mul(q0[:, 3:7] * np.array([1.0, -1.0, -1.0, -1.0]), q1[:, 3:7])
    return np.concatenate(
        [
            q1[:, :3] - q0[:, :3],
            Rotation.from_quat(np.where(qr[:, :1] < 0.0, -qr, qr), scalar_first=True).as_rotvec(),
            q1[:, 7:] - q0[:, 7:],
        ],
        1,
    )


def _integ_np(q: np.ndarray, v: np.ndarray, quat_base: bool) -> np.ndarray:
    if not quat_base:
        return q + v
    qn = _quat_mul(q[:, 3:7], Rotation.from_rotvec(v[:, 3:6]).as_quat(scalar_first=True))
    return np.concatenate(
        [q[:, :3] + v[:, :3], qn / np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-15), q[:, 7:] + v[:, 6:]],
        1,
    )


def settings(robot: str, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """The body solve's settings: ``hand_first``'s smoothing keys (``smooth_*`` from ``refine_*``) for the shared row
    helpers, the ``two_stage`` keys, and :data:`BODY_DEFAULTS` overridden by the robot JSON's ``two_stage_body`` (or
    its old name ``arch_b_body``) and then by ``cfg`` (None: kept)."""
    from emr.robots.hoi_robot import HOIRobotConfig

    own = {
        **TWO_STAGE_DEFAULTS,
        **{k: v for k, v in (cfg or {}).items() if v is not None or k not in TWO_STAGE_DEFAULTS},
    }
    out = {**DEFAULTS, **{k: v for k, v in own.items() if k in DEFAULTS}}
    out.update({hf: own[ts] for ts, hf in TWO_STAGE_TO_HAND_FIRST.items() if ts in own})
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
    """``[T, k, 4]`` spheres covering ``sph [T, S, 4]`` (x, y, z, r): ``k`` seeds chosen by farthest pairwise excursion
    over time, each centred and grown per frame to cover the spheres assigned to it (``sph`` itself when ``S <= k``)."""
    sph = np.asarray(sph, dtype=np.float64)
    T, S, _ = sph.shape
    if S <= k:
        return sph
    sub = sph[np.linspace(0, T - 1, min(T, 12), dtype=np.int64), :, :3]
    n2 = (sub**2).sum(-1)
    d2 = (n2[:, :, None] + n2[:, None, :] - 2.0 * np.matmul(sub, sub.transpose(0, 2, 1))).max(0)
    keep, best = [0], d2[0].copy()
    for _ in range(k - 1):
        keep.append(nxt := int(np.argmax(best)))
        best = np.minimum(best, d2[nxt])
    keep_arr = np.asarray(keep)
    owner, out = np.argmin(d2[:, keep_arr], axis=1), sph[:, keep_arr].copy()
    order = np.argsort(owner, kind="stable")
    ow_s, sph_o = owner[order], sph[:, order]
    edges = np.r_[0, np.flatnonzero(np.diff(ow_s)) + 1]
    c = sph_o[:, :, :3]
    r = sph_o[:, :, 3]
    ids = ow_s[edges]
    out[:, ids, :3] = 0.5 * (
        np.minimum.reduceat(c - r[:, :, None], edges, axis=1) + np.maximum.reduceat(c + r[:, :, None], edges, axis=1)
    )
    out[:, ids, 3] = np.maximum.reduceat(np.linalg.norm(c - out[:, ow_s, :3], axis=-1) + r, edges, axis=1)
    return out


def _order(points: np.ndarray) -> np.ndarray:
    return (
        np.arange(len(points))
        if len(points) <= 1
        else np.argsort((c := points - points.mean(0)) @ np.linalg.svd(c, full_matrices=False)[2][0], kind="stable")
    )


def _groups(idx: np.ndarray) -> np.ndarray:
    out = np.empty((n := -(-len(idx) // GROUP)) * GROUP, dtype=np.int64)
    out[: len(idx)], out[len(idx) :] = idx, idx[-1]
    return out.reshape(n, GROUP)


@dataclass
class SphereTable:
    """The collision geometry of the body solve (frame indices of the body-only model; ``world``: a frame index one past
    the model's joints, identity, zero Jacobian).

    ``body_*``: the body spheres as frame, centre in the frame, radius; ``groups`` index the full sphere list (body,
    right hand, left hand, object) in groups of four, body groups first; ``ca`` / ``cb`` / ``extra`` / ``extra_max``:
    the candidate group pairs and their margins; ``floor``: the body spheres off the feet that the floor rows check;
    ``wrist``: the wrist frames of the hands."""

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
        """The number of body spheres."""
        return len(self.body_frame)

    @property
    def hand_groups(self) -> int:
        """The number of sphere groups per hand."""
        return self.hand_size // GROUP


def build_sphere_table(
    model: Any,
    hoi_loco: Any,
    hoi_cfg: Any,
    lcfg: Any,
    hand_size: int,
    object_size: int,
    hand_hand_margin: float,
    object_margin: float,
    *,
    head: dict[str, Any] | None = None,
    torso_joint: int = -1,
    hand_body_buffer: float = 0.0015,
) -> SphereTable:
    """The :class:`SphereTable` of the body-only ``model`` from the HOI model (its body spheres, self-collision pairs
    and their margins), with ``hand_size`` spheres per hand and ``object_size`` object spheres."""
    import yaml

    from emr.robots.hoi_robot import hand_links
    from emr.robots.humanoid import resolve_sphere_source
    from emr.tasks.locomotion.constraints import LinkPairSelfCollision

    hm, hr = hoi_loco.model, hoi_loco.model.robot
    K, flat = int(np.asarray(hr.padded_collision_positions).shape[1]), np.asarray(hr.collision_slice_indices)
    frame = flat // K
    local = np.asarray(hr.padded_collision_positions, np.float64)[frame, flat % K]
    radius = np.asarray(hr.flat_collision_radii, np.float64)
    name_of = {hm.link_joint_index(n): n for n in hm.config.link_names}
    body_links, hand = set(model.config.link_names), {s: set(hand_links(hoi_cfg, s)) for s in SIDES}
    src = hoi_cfg.raw["collision_spheres"][hoi_cfg.raw.get("default_spheres", "fitted")]["source"]
    n_palm = {
        k: int(v.get("spheres", 0))
        for k, v in (
            yaml.safe_load(resolve_sphere_source(src).read_text()).get("meta", {}).get("hand_links") or {}
        ).items()
    }
    owner_link = np.array([name_of.get(int(f), "") for f in frame])
    keep, side_of = np.array([lk in body_links for lk in owner_link]), np.full(len(flat), -1)
    for k, s in enumerate(SIDES):
        side_of[np.isin(owner_link, sorted(hand[s]))] = k
    for lk, n in n_palm.items():
        if n and len(idx := np.flatnonzero(owner_link == lk)) >= n:
            keep[idx[-n:]], side_of[idx[-n:]] = False, SIDES.index("left" if lk.startswith("left") else "right")
    sc = next(c for c in hoi_loco.solver.constraints if isinstance(c, LinkPairSelfCollision))
    pairs = np.asarray(hr.sc_pairs)
    margin = np.broadcast_to(np.asarray(sc.margin, dtype=np.float64), (len(pairs),))
    hoi_idx, to_body = np.flatnonzero(keep), np.full(len(flat), -1)
    to_body[hoi_idx] = np.arange(len(hoi_idx))
    b_frame = np.array([model.link_joint_index(owner_link[i]) for i in hoi_idx])
    b_local = local[hoi_idx]
    b_radius = radius[hoi_idx]
    groups_l, group_link_l = [], []
    for j in np.unique(b_frame):
        idx = np.flatnonzero(b_frame == j)
        for g in _groups(idx[_order(b_local[idx])]):
            groups_l.append(g)
            group_link_l.append(j)
    groups, group_link = np.asarray(groups_l), np.asarray(group_link_l)
    gc = b_local[groups].mean(-2)
    gr = (np.linalg.norm(b_local[groups] - gc[:, None, :], axis=-1) + b_radius[groups]).max(-1)
    nb = len(hoi_idx)
    Gb = len(groups)
    group_of = np.full(len(hoi_idx), -1)
    pos_in = np.zeros(len(hoi_idx), dtype=np.int64)
    for g, row in enumerate(groups):
        for p, i in enumerate(row):
            if group_of[i] < 0:
                group_of[i], pos_in[i] = g, p
    both = (to_body[pairs[:, 0]] >= 0) & (to_body[pairs[:, 1]] >= 0)
    a = to_body[pairs[both, 0]]
    b = to_body[pairs[both, 1]]
    ex = np.asarray(hr.sc_tols, np.float64)[both] + margin[both]
    ga, gb = group_of[a], group_of[b]
    swap = ga > gb
    ga, gb, a, b, cand = np.where(swap, gb, ga), np.where(swap, ga, gb), np.where(swap, b, a), np.where(swap, a, b), {}
    for x, y, i, j, e in zip(ga, gb, a, b, ex, strict=True):
        t = cand.setdefault((int(x), int(y)), np.full((GROUP, GROUP), np.inf))
        t[pos_in[i], pos_in[j]] = min(t[pos_in[i], pos_in[j]], e)
    ca = [k[0] for k in cand]
    cb = [k[1] for k in cand]
    extra = list(cand.values())
    hb_margin = (float(np.max(margin)) if np.size(margin) else 0.0) + float(hand_body_buffer)
    sa = side_of[pairs[:, 0]]
    sb = side_of[pairs[:, 1]]
    Gh = hand_size // GROUP
    Go = object_size // GROUP
    hand0, obj0 = Gb, Gb + 2 * Gh
    for k in range(2):
        on_body = np.zeros(len(flat), bool)
        on_body[pairs[(sa == k) & (sb < 0), 1]] = True
        on_body[pairs[(sb == k) & (sa < 0), 0]] = True
        links = {int(model.link_joint_index(owner_link[i])) for i in np.flatnonzero(on_body & keep)} - {
            model.link_joint_index(f"{SIDES[k]}_{lk}") for lk in FOREARM_LINKS
        }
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
    in_head = np.array([lk.startswith("head_") for lk in owner_link[hoi_idx]], dtype=bool)
    if (
        head is not None
        and "planes" in head
        and torso_joint >= 0
        and len(on_t := np.flatnonzero(b_frame == torso_joint))
    ):
        P = np.asarray(head["planes"], dtype=np.float64)
        in_head[
            on_t[(np.einsum("smk,nk->nsm", P[:, :, :3], b_local[on_t]) + P[None, :, :, 3]).max(-1).min(-1) < 0.02]
        ] = True
    arms = {model.link_joint_index(f"{s}_{lk}") for s in SIDES for lk in FOREARM_LINKS}
    for g in np.flatnonzero(~np.isin(group_link, sorted(arms))):
        if not (hmask := in_head[groups[g]]).all():
            blk = np.full((GROUP, GROUP), float(object_margin))
            blk[:, hmask] = np.inf
            for o in range(Go):
                ca.append(obj0 + o)
                cb.append(int(g))
                extra.append(blk.copy())
    extra_arr = np.asarray(extra)
    ex_max = np.where(np.isfinite(extra_arr), extra_arr, -np.inf).max(axis=(1, 2))
    feet = {model.link_joint_index(f) for f in foot_links(model.config)}
    return SphereTable(
        world=int(model.robot.nv),
        body_frame=b_frame,
        body_local=b_local,
        body_radius=b_radius,
        body_groups=groups,
        body_gc=gc,
        body_gr=gr,
        hand_size=hand_size,
        object_size=object_size,
        groups=np.concatenate(
            [
                groups,
                np.arange(2 * hand_size).reshape(2 * Gh, GROUP) + nb,
                np.arange(object_size).reshape(Go, GROUP) + nb + 2 * hand_size,
            ]
        ),
        ca=np.asarray(ca),
        cb=np.asarray(cb),
        extra=np.where(np.isfinite(extra_arr), extra_arr, UNCHECKED),
        extra_max=ex_max,
        floor=np.flatnonzero(~np.isin(b_frame, sorted(feet))),
        wrist=np.array([model.link_joint_index(hoi_cfg.mount_parent(s)) for s in SIDES]),
    )


def cached_sphere_table(
    robot_name: str,
    body_config: str,
    model: Any,
    hoi_cfg: Any,
    lcfg: Any,
    hand_size: int,
    object_size: int,
    hand_hand_margin: float,
    object_margin: float,
    *,
    head: dict[str, Any] | None = None,
    torso_joint: int = -1,
    hand_body_buffer: float = 0.0015,
) -> SphereTable:
    """:func:`build_sphere_table` through the disk cache (``array_cache``), keyed on the robot, the body config and the
    settings that shape the table."""
    from emr.robots.humanoid import resolve_humanoid_config, resolve_sphere_source

    planes = None if head is None or "planes" not in head else np.ascontiguousarray(head["planes"], dtype=np.float64)
    sph_path = resolve_sphere_source(
        hoi_cfg.raw["collision_spheres"][hoi_cfg.raw.get("default_spheres", "fitted")]["source"]
    )
    cfg_path = resolve_humanoid_config(robot_name)
    mkey = (
        str(cfg_path.resolve()),
        str(sph_path.resolve()),
        str(body_config),
        int(hand_size),
        int(object_size),
        round(float(hand_hand_margin), 7),
        round(float(object_margin), 7),
        round(float(hand_body_buffer), 7),
        int(torso_joint),
        None if planes is None else planes.tobytes(),
    )
    if mkey in _SPHERE_TABLE_MEMO:
        _SPHERE_TABLE_MEMO.move_to_end(mkey)
        return _SPHERE_TABLE_MEMO[mkey]
    ckey = array_key(
        "hoi_sphere_table_v1",
        cfg_path,
        sph_path,
        str(body_config),
        int(hand_size),
        int(object_size),
        float(hand_hand_margin),
        float(object_margin),
        float(hand_body_buffer),
        int(torso_joint),
        planes,
    )

    def _compute() -> dict[str, np.ndarray]:
        from emr.tasks.locomotion import LocomotionRetargeter

        st = build_sphere_table(
            model,
            LocomotionRetargeter(robot_name, config=load_body_config(body_config), self_collision=True),
            hoi_cfg,
            lcfg,
            hand_size,
            object_size,
            hand_hand_margin,
            object_margin,
            head=head,
            torso_joint=torso_joint,
            hand_body_buffer=hand_body_buffer,
        )
        return {f.name: np.asarray(getattr(st, f.name)) for f in dataclasses.fields(SphereTable)}

    dat = cached_arrays("hoi_sphere_table", ckey, _compute)
    _SPHERE_TABLE_MEMO[mkey] = out = SphereTable(
        **{f.name: (int(dat[f.name]) if f.type == "int" else dat[f.name]) for f in dataclasses.fields(SphereTable)}
    )
    if len(_SPHERE_TABLE_MEMO) > _SPHERE_TABLE_MEMO_MAX:
        _SPHERE_TABLE_MEMO.popitem(last=False)
    return out


class _Band:
    def __init__(self, T: int, n: int) -> None:
        self.T = T
        self.n = n
        self.u = 2 * n
        i, j = np.tril_indices(n)
        self._diag = (i - j, j, i)
        i2, j2 = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        self._next, self._cols = (n + j2 - i2, i2, j2), n * np.arange(T)
        idx, offs = np.arange(n), np.arange(1 - n, n)
        self._mask_d = (idx[:, None, None] + idx[None, None, :]) < n
        self._mask_n = ((c := offs[:, None, None] + idx[None, None, :]) >= 0) & (c < n)
        self._buf = np.zeros((max(T, 1) + 1, n, n))

    def blocks(self, Hb: np.ndarray) -> np.ndarray:
        ab, (d, j, i) = np.zeros((self.u + 1, self.T * self.n)), self._diag
        ab[d[None], self._cols[:, None] + j[None]] = Hb[:, i, j]
        return ab

    def next_blocks(self, Hab: np.ndarray) -> np.ndarray:
        ab, (d, i, j) = np.zeros((self.u + 1, self.T * self.n)), self._next
        ab[d[None], self._cols[:-1, None] + i[None]] = Hab[:, i, j]
        return ab

    def assemble(self, static: np.ndarray, Hd: np.ndarray, Hn: np.ndarray | None = None) -> np.ndarray:
        T = self.T
        n = self.n
        ab = static.copy()
        if T == 0 or n == 0:
            return ab
        A, buf = ab.reshape(self.u + 1, T, n), self._buf
        buf[:T] = Hd
        s_t, s_i, s_j = buf.strides
        np.add(
            A[:n],
            np.lib.stride_tricks.as_strided(buf, shape=(n, T, n), strides=(s_i, s_t, s_i + s_j)),
            out=A[:n],
            where=self._mask_d,
        )
        if Hn is not None and T > 1:
            buf[1:T] = Hn
            vn = np.lib.stride_tricks.as_strided(
                buf.ravel()[n * n + 1 - n :], shape=(2 * n - 1, T - 1, n), strides=(s_j, s_t, s_i + s_j)
            )
            np.add(A[1 : 2 * n, : T - 1], vn, out=A[1 : 2 * n, : T - 1], where=self._mask_n)
        return ab

    def sparse(self, H: Any) -> np.ndarray:
        L = H.tocoo()
        keep, ab = (L.row >= L.col) & (L.row - L.col <= self.u), np.zeros((self.u + 1, H.shape[0]))
        np.add.at(ab, (L.row[keep] - L.col[keep], L.col[keep]), L.data[keep])
        return ab


def _normal(J: np.ndarray, w2: Any, r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    T, n = J.shape[0], J.shape[-1]
    A = J.reshape(T, -1, n)
    WA = (A * np.broadcast_to(w2, J.shape[:-1]).reshape(T, -1, 1)).transpose(0, 2, 1)
    return np.matmul(WA, A), None if r is None else np.matmul(WA, r.reshape(T, -1, 1))[:, :, 0]


def _cap_rows(
    band: _Band,
    static: np.ndarray,
    D: Any,
    cols: np.ndarray,
    on: np.ndarray,
    ac: np.ndarray,
    tgt: np.ndarray,
    w2: np.ndarray,
) -> tuple[np.ndarray, Any]:
    """The refine's banded matrix ``static`` with the acceleration-cap rows of the entries ``on [T - 2, m]`` added, and
    their gradient term: rows of weight ``w2 [m]`` holding the accelerations ``ac [T - 2, m]`` (per frame^2) of the
    state columns ``cols [m]`` at the cap ``tgt [T - 2, m]`` (signed); ``(static, 0.0)`` with none."""
    tt, jj = np.nonzero(on)
    if not len(tt):
        return static, 0.0
    n, ww, c = band.n, w2[jj], (1.0, -2.0, 1.0)
    ab, col = static.copy(), tt * n + cols[jj]
    for i in range(3):
        for k in range(i + 1):
            np.add.at(ab, ((i - k) * n, col + k * n), ww * (c[i] * c[k]))
    e = np.zeros((len(ac), n))
    e[tt, cols[jj]] = ww * (ac[tt, jj] - tgt[tt, jj])
    return ab, -(D.T @ e).reshape(-1)


def _active_rows(J: np.ndarray, on: np.ndarray, w2: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, _, n = J.shape
    H = np.zeros((T, n, n))
    g = np.zeros((T, n))
    on_b = np.asarray(on, dtype=bool)
    for tf in np.flatnonzero(on_b.any(axis=1)):
        Jm = J[tf, on_b[tf]]
        wJmT = (w2 * Jm).T
        H[tf], g[tf] = wJmT @ Jm, wJmT @ r[tf, on_b[tf]]
    return H, g


def _jax_parts() -> dict[str, Any]:
    global _JAX
    if _JAX is not None:
        return _JAX
    import jax
    import jax.numpy as jnp
    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.tasks import Task
    from frax.utils.rotation_utils import orientation_error_quat
    from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

    def kin_act(robot: Any, q: Any, idx: Any) -> tuple[Any, ...]:
        tfs = robot.joint_to_world_transforms(q)
        ax_a = jnp.einsum("aij,aj->ai", tfs[idx, :3, :3], jnp.asarray(robot.joint_axes)[idx])
        lev = jnp.cross(ax_a[None, :, :], tfs[:, None, :3, 3] - tfs[idx, :3, 3][None, :, :])
        vm, rm = jnp.asarray(robot.velocity_mask)[:, idx], jnp.asarray(robot.revolute_mask)[idx]
        jv = vm[:, None, :] * jnp.where(rm[None, :, None], lev, ax_a[None, :, :]).transpose(0, 2, 1)
        jw = vm[:, None, :] * jnp.where(rm[None, :, None], ax_a[None, :, :], 0.0).transpose(0, 2, 1)
        eye, z = jnp.eye(4, dtype=tfs.dtype)[None], jnp.zeros((1,) + jv.shape[1:], dtype=jv.dtype)
        return tfs, jv, jw, jnp.concatenate([tfs, eye]), jnp.concatenate([jv, z]), jnp.concatenate([jw, z])

    def kinematics(robot: Any, q: Any) -> tuple[Any, ...]:
        tfs = robot.joint_to_world_transforms(q)
        jv, jw = robot._joint_jacobians(tfs)
        eye, z = jnp.eye(4, dtype=tfs.dtype)[None], jnp.zeros((1,) + jv.shape[1:], dtype=jv.dtype)
        return tfs, jv, jw, jnp.concatenate([tfs, eye]), jnp.concatenate([jv, z]), jnp.concatenate([jw, z])

    def spheres(tb: SphereTable, ref: dict[str, Any], tfa: Any) -> tuple[Any, ...]:
        S, O = tb.hand_size, tb.object_size
        fr = jnp.concatenate(
            [
                jnp.asarray(tb.body_frame),
                jnp.repeat(jnp.asarray(tb.wrist), S),
                jnp.full(O, 0, dtype=jnp.int64) + ref["obj_frame"].astype(jnp.int64),
            ]
        )
        loc = jnp.concatenate([jnp.asarray(tb.body_local), ref["hand_c"].reshape(-1, 3), ref["obj_c"]])
        rad, Tf = jnp.concatenate([jnp.asarray(tb.body_radius), ref["hand_r"].reshape(-1), ref["obj_r"]]), tfa[fr]
        return fr, loc, rad, jnp.einsum("nij,nj->ni", Tf[:, :3, :3], loc) + Tf[:, :3, 3]

    def lowest(x: Any, k: int) -> Any:
        return jax.lax.top_k(-x.astype(jnp.float32), k)[1]

    def sphere_jac(tfa: Any, jva: Any, jwa: Any, fr: Any, world: Any) -> Any:
        return point_jacobians(jva[fr], jwa[fr], world - tfa[fr, :3, 3])

    def palm_frames(robot: Any, tfs: Any, jv: Any, jw: Any, wrists: Any, mounts: Any) -> tuple[Any, Any, Any]:
        return offset_transforms_and_jacobians(tfs[wrists], jv[wrists], jw[wrists], jnp.asarray(mounts))

    def relative_rows_kin(kin: tuple[Any, ...], wrists: Any, mounts: Any, ref: dict[str, Any]) -> tuple[Any, Any]:
        tfs, jv, jw = kin[:3]
        P, Pv, Pw = offset_transforms_and_jacobians(tfs[wrists], jv[wrists], jw[wrists], jnp.asarray(mounts))
        c = ref["rel_c"] > 0.5
        Pc, Po = jnp.where(c, P[1], P[0]), jnp.where(c, P[0], P[1])
        Jcv = jnp.where(c, Pv[1], Pv[0])
        Jov = jnp.where(c, Pv[0], Pv[1])
        Jcw = jnp.where(c, Pw[1], Pw[0])
        Jow = jnp.where(c, Pw[0], Pw[1])
        r = Pc[:3, :3] @ ref["rel_pos"]
        e = jnp.concatenate(
            [Po[:3, 3] - (Pc[:3, 3] + r), orientation_error_quat(Po[:3, :3], Pc[:3, :3] @ ref["rel_rmat"])]
        )
        return e, jnp.concatenate([Jov - (Jcv + jnp.cross(Jcw, r[:, None], axisa=0, axisb=0, axisc=0)), Jow - Jcw])

    @jax.tree_util.register_static
    class SphereRows(InequalityConstraint):
        def __init__(
            self,
            robot: Any,
            table: SphereTable,
            sc_rows: int,
            floor_rows: int,
            gain: float,
            floor_gain: float,
            floor_margin: float,
            hand_table_margin: float = -0.0005,
            penalty: float = 1e8,
        ):
            self.robot, self.tb = robot, table
            self.sc_rows, self.floor_rows = min(int(sc_rows), len(table.ca)), int(floor_rows)
            self.gain = float(gain)
            self.floor_gain = float(floor_gain)
            self.floor_margin = float(floor_margin)
            self.hand_table_margin, self.penalty, self.num_rows, self.floor_idx = (
                float(hand_table_margin),
                penalty,
                self.sc_rows + self.floor_rows,
                table.floor,
            )

        @staticmethod
        def _sc_hf(
            tb: SphereTable,
            ref: dict[str, Any],
            tfa: Any,
            sc_rows: int,
            floor_idx: Any,
            floor_rows: int,
            floor_margin: float,
            hand_table_margin: float,
        ) -> tuple[Any, ...]:
            fr, _loc, rad, world = spheres(tb, ref, tfa)
            gfr = jnp.concatenate(
                [
                    jnp.asarray(tb.body_frame)[jnp.asarray(tb.body_groups[:, 0])],
                    jnp.repeat(jnp.asarray(tb.wrist), tb.hand_groups),
                    jnp.full(tb.object_size // GROUP, 0, dtype=jnp.int64) + ref["obj_frame"].astype(jnp.int64),
                ]
            )
            gloc = jnp.concatenate([jnp.asarray(tb.body_gc), ref["hand_gc"].reshape(-1, 3), ref["obj_gc"]])
            grad = jnp.concatenate([jnp.asarray(tb.body_gr), ref["hand_gr"].reshape(-1), ref["obj_gr"]])
            Tg = tfa[gfr]
            ca = jnp.asarray(tb.ca)
            cb = jnp.asarray(tb.cb)
            gw = jnp.einsum("nij,nj->ni", Tg[:, :3, :3], gloc) + Tg[:, :3, 3]
            sel = lowest(
                jnp.linalg.norm(gw[ca] - gw[cb], axis=-1) - grad[ca] - grad[cb] - jnp.asarray(tb.extra_max), sc_rows
            )
            ia, ib = jnp.asarray(tb.groups)[ca[sel]], jnp.asarray(tb.groups)[cb[sel]]
            h = (
                jnp.linalg.norm(world[ia][:, :, None] - world[ib][:, None], axis=-1)
                - rad[ia][:, :, None]
                - rad[ib][:, None]
                - jnp.asarray(tb.extra)[sel]
            ).reshape(sc_rows, -1)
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
            trad = jnp.concatenate([rad[bi], hrad + hand_table_margin])
            loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], fw) + ref["tab_inv"][:3, 3]
            above = (
                (ref["tab_top"] > -100.0)
                & jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1)
                & (fw[:, 2] + frad > ref["tab_top"] - 0.04)
            )
            hf_all = jnp.minimum(
                fw[:, 2] - frad - floor_margin, jnp.where(above, fw[:, 2] - trad - ref["tab_top"], SC_FAR)
            )
            low = lowest(hf_all, floor_rows)
            return fr, world, i, j, hs, ffr, fw, low, hf_all[low]

        def min_gap(self, tfa: Any, ref: dict[str, Any]) -> Any:
            _, _, _, _, hs, _, _, _, hf = self._sc_hf(
                self.tb,
                ref,
                tfa,
                self.sc_rows,
                self.floor_idx,
                self.floor_rows,
                self.floor_margin,
                self.hand_table_margin,
            )
            return jnp.minimum(hs.min(), hf.min())

        def evaluate_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any]:
            _, _, _, tfa, jva, jwa = kin
            fr, world, i, j, hs, ffr, fw, low, hf = self._sc_hf(
                self.tb,
                ref,
                tfa,
                self.sc_rows,
                self.floor_idx,
                self.floor_rows,
                self.floor_margin,
                self.hand_table_margin,
            )
            delta = world[j] - world[i]
            n = delta / jnp.maximum(jnp.linalg.norm(delta, axis=-1, keepdims=True), 1e-9)
            Gs = -jnp.einsum(
                "pi,pij->pj", n, sphere_jac(tfa, jva, jwa, fr[j], world[j]) - sphere_jac(tfa, jva, jwa, fr[i], world[i])
            )
            return jnp.concatenate([Gs, -sphere_jac(tfa, jva, jwa, ffr[low], fw[low])[:, 2]]), jnp.concatenate([hs, hf])

        def rows_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any]:
            G, h = self.evaluate_kin(kin, ref)
            return G, jnp.concatenate(
                [jnp.full(self.sc_rows, self.gain), jnp.full(self.floor_rows, self.floor_gain)]
            ) * h

        def rows(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any]:
            return self.rows_kin(kinematics(self.robot, q), ref)

    @jax.tree_util.register_static
    class ObjectRows(InequalityConstraint):
        def __init__(
            self,
            robot: Any,
            table: SphereTable,
            torso: int,
            planes: np.ndarray,
            head_rows: int,
            table_rows: int,
            gain: float,
            clearance: float,
            gated: bool = True,
            penalty: float = DEFAULT_PENALTY,
        ):
            self.robot = robot
            self.tb = table
            self.torso = int(torso)
            self.planes = np.asarray(planes, dtype=np.float64)
            self.head_rows = min(int(head_rows), table.object_size)
            self.table_rows = min(int(table_rows), table.object_size)
            self.num_rows, self.gain, self.clearance, self.gated, self.penalty = (
                self.head_rows + self.table_rows,
                float(gain),
                float(clearance),
                bool(gated),
                penalty,
            )

        def evaluate_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any]:
            tfs, jv, jw, tfa, jva, jwa = kin
            O, nb = self.tb.object_size, self.tb.n_body + 2 * self.tb.hand_size
            fr, _loc, rad, world = spheres(self.tb, ref, tfa)
            fr, rad, world = fr[nb:], rad[nb:], world[nb:]
            valid = rad > 0
            Jc = sphere_jac(tfa, jva, jwa, fr, world)
            Tt = tfs[self.torso]
            P = jnp.asarray(self.planes)
            s = (
                jnp.einsum("smk,nk->nsm", P[:, :, :3], jnp.einsum("ji,nj->ni", Tt[:3, :3], world - Tt[:3, 3]))
                + P[None, :, :, 3]
            )
            sd = s.max(-1)
            slab = jnp.argmin(sd, axis=1)
            plane = jnp.take_along_axis(jnp.argmax(s, axis=-1), slab[:, None], axis=1)[:, 0]
            hh = jnp.where(
                valid & (ref["head_on"] > 0),
                jnp.take_along_axis(sd, slab[:, None], axis=1)[:, 0] - rad - self.clearance,
                SC_FAR,
            )
            Jt = point_jacobians(
                jnp.broadcast_to(jv[self.torso], (O,) + jv.shape[1:]),
                jnp.broadcast_to(jw[self.torso], (O,) + jw.shape[1:]),
                world - Tt[:3, 3],
            )
            Gh_all = -jnp.einsum("ni,nij->nj", jnp.einsum("ij,nj->ni", Tt[:3, :3], P[slab, plane, :3]), Jc - Jt)
            sh = lowest(hh, self.head_rows)
            loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], world) + ref["tab_inv"][:3, 3]
            ht = jnp.where(
                valid & jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1) & (ref["table_on"] > 0),
                world[:, 2] - rad - ref["tab_top"],
                SC_FAR,
            )
            st = lowest(ht, self.table_rows)
            G, h = jnp.concatenate([Gh_all[sh], -Jc[st, 2]]), jnp.concatenate([hh[sh], ht[st]])
            return jnp.where((h >= SC_FAR)[:, None], 0.0, G), jnp.where(h >= SC_FAR, SC_FAR, h)

        def min_gap(self, tfs: Any, tfa: Any, ref: dict[str, Any]) -> Any:
            def _eval() -> Any:
                nb = self.tb.n_body + 2 * self.tb.hand_size
                _, _, rad, world = spheres(self.tb, ref, tfa)
                rad, world = rad[nb:], world[nb:]
                valid = rad > 0
                Tt = tfs[self.torso]
                P = jnp.asarray(self.planes)
                sd = (
                    (
                        jnp.einsum("smk,nk->nsm", P[:, :, :3], jnp.einsum("ji,nj->ni", Tt[:3, :3], world - Tt[:3, 3]))
                        + P[None, :, :, 3]
                    )
                    .max(-1)
                    .min(-1)
                )
                hh = jnp.where(valid & (ref["head_on"] > 0), sd - rad - self.clearance, SC_FAR)
                loc_t = jnp.einsum("ij,nj->ni", ref["tab_inv"][:3, :3], world) + ref["tab_inv"][:3, 3]
                ht = jnp.where(
                    valid
                    & jnp.all((loc_t >= ref["tab_lo"]) & (loc_t <= ref["tab_hi"]), axis=1)
                    & (ref["table_on"] > 0),
                    world[:, 2] - rad - ref["tab_top"],
                    SC_FAR,
                )
                return jnp.minimum(hh.min(), ht.min())

            return (
                _eval()
                if not self.gated
                else jax.lax.cond(ref["obj_gate"] > 0, _eval, lambda: jnp.asarray(SC_FAR, dtype=tfs.dtype))
            )

        def measure_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any]:
            if not self.gated:
                return self.evaluate_kin(kin, ref)
            tfs, jv = kin[0], kin[1]
            return jax.lax.cond(
                ref["obj_gate"] > 0,
                lambda: self.evaluate_kin(kin, ref),
                lambda: (
                    jnp.zeros((self.num_rows, jv.shape[-1]), dtype=tfs.dtype),
                    jnp.full(self.num_rows, SC_FAR, dtype=tfs.dtype),
                ),
            )

        def rows_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any]:
            G, h = self.measure_kin(kin, ref)
            return G, self.gain * h

        def rows(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any]:
            return self.rows_kin(kinematics(self.robot, q), ref)

    @jax.tree_util.register_static
    class ForearmTask(Task):
        def __init__(self, robot: Any, elbows: Any, weight: float, box_weight: float, lo: Any, hi: Any, gain: float):
            self.robot = robot
            self.elbows = np.asarray(elbows)
            self.weight = float(weight)
            self.box_weight = float(box_weight)
            self.lo = np.asarray(lo, dtype=np.float64)
            self.hi = np.asarray(hi, dtype=np.float64)
            self.gain = float(gain)
            self.num_rows = ((3 if self.weight > 0 else 0) + (3 if self.box_weight > 0 else 0)) * len(self.elbows)

        def linearize_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any, Any]:
            tfs, _, jw = kin[:3]
            x = tfs[self.elbows, :3, 0]
            J1 = (-jnp.cross(x[:, :, None], jw[self.elbows], axisa=1, axisb=1, axisc=1)).reshape(
                3 * len(self.elbows), -1
            )
            Js = []
            rs = []
            ws = []
            if self.weight > 0:
                Js.append(J1)
                rs.append((-self.gain * (x - ref["fore_dir"])).reshape(-1))
                ws.append(jnp.repeat(self.weight * ref["fore_w"], 3))
            if self.box_weight > 0:
                Rw = ref["fore_rw"]
                d = jnp.einsum("sji,sj->si", Rw, x)
                lo = jnp.asarray(self.lo)
                hi = jnp.asarray(self.hi)
                p = jnp.clip(jnp.arcsin(jnp.clip(d[:, 2], -1.0, 1.0)), lo[:, 0], hi[:, 0])
                y = jnp.clip(jnp.arctan2(-d[:, 1], d[:, 0]), lo[:, 1], hi[:, 1])
                xb = jnp.einsum(
                    "sij,sj->si", Rw, jnp.stack([jnp.cos(p) * jnp.cos(y), -jnp.cos(p) * jnp.sin(y), jnp.sin(p)], axis=1)
                )
                Js.append(J1)
                rs.append((-self.gain * (x - xb)).reshape(-1))
                ws.append(jnp.repeat(self.box_weight * ref["fore_w"], 3))
            return jnp.concatenate(Js), jnp.concatenate(rs), jnp.concatenate(ws)

        def linearize(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any, Any]:
            return self.linearize_kin(kinematics(self.robot, q), ref)

    @jax.tree_util.register_static
    class RelativePalmTask(Task):
        def __init__(self, robot: Any, wrists: Any, mounts: Any, weight_pos: float, weight_rot: float, gain: float):
            self.robot = robot
            self.wrists = np.asarray(wrists)
            self.mounts = np.asarray(mounts, dtype=np.float64)
            self.weight = np.r_[np.full(3, float(weight_pos)), np.full(3, float(weight_rot))]
            self.gain = float(gain)
            self.num_rows = 6

        def linearize_kin(self, kin: tuple[Any, ...], ref: dict[str, Any]) -> tuple[Any, Any, Any]:
            e, J = relative_rows_kin(kin, self.wrists, self.mounts, ref)
            return J, -self.gain * e, jnp.asarray(self.weight) * ref["rel_w"]

        def linearize(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any, Any]:
            return self.linearize_kin(kinematics(self.robot, q), ref)

    _JAX = {
        "SphereRows": SphereRows,
        "ObjectRows": ObjectRows,
        "ForearmTask": ForearmTask,
        "RelativePalmTask": RelativePalmTask,
        "relative_rows_kin": relative_rows_kin,
        "palm_frames": palm_frames,
        "kinematics": kinematics,
        "kin_act": kin_act,
        "DEFAULT_PENALTY": DEFAULT_PENALTY,
    }
    return _JAX


def _frax_parts() -> dict[str, Any]:
    global _FRAX
    if _FRAX is not None:
        return _FRAX
    import elastiqp.jax
    import jax
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask, JointLimits, JointTask
    from frax.ik.constraints import DEFAULT_PENALTY
    from frax.ik.solver import SolverInfo, SolverState
    from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

    from emr.tasks.locomotion.constraints import (
        LinkPointFloorConstraint,
        NoSlipTask,
        PointFloorConstraint,
    )

    J_ = _jax_parts()

    @jax.tree_util.register_static
    class WeightedFrameTask(FrameTask):
        def __init__(self, *args: Any, w_key: str = "frame_w", **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.w_key, self.rows_per_frame = w_key, self.num_rows // len(self.joints)

        def linearize(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any, Any]:
            J, v, w = super().linearize(q, ref)
            return J, v, w * jnp.repeat(ref[self.w_key], self.rows_per_frame)

    @jax.tree_util.register_static
    class ActiveJointLimits(JointLimits):
        def __init__(self, base: Any, active: Any) -> None:
            self.__dict__.update(base.__dict__)
            self.keep = np.flatnonzero(np.abs(np.asarray(base.G)[:, np.asarray(active)]).sum(axis=1) > 0)
            self.num_rows = len(self.keep)

        def rows(self, q: Any, ref: dict[str, Any]) -> tuple[Any, Any]:
            G, h = super().rows(q, ref)
            return jnp.asarray(G)[self.keep], h[self.keep]

    @jax.tree_util.register_static
    class ReducedDiffIKSolver(DiffIKSolver):
        def __init__(
            self, robot: Any, tasks: Any, constraints: Any, active: Any, *, ruiz: bool = True, **kwargs: Any
        ) -> None:
            super().__init__(robot, tasks, constraints, **kwargs)
            self.ruiz, self.active = bool(ruiz), np.asarray(active, dtype=np.int64)
            nv = self.robot.nv
            self._reg_act = np.broadcast_to(np.asarray(self.regularization, np.float64), (nv,))[self.active].copy()
            self._damp_act = np.broadcast_to(np.asarray(self.damping, np.float64), (nv,))[self.active].copy()
            self._frame_nz = {
                id(t): np.flatnonzero(np.asarray(t.weight, np.float64) > 0)
                for t in self.tasks
                if isinstance(t, FrameTask)
            }
            self._joint_meta = {
                id(t): (in_a := np.isin(t.idxs, self.active), np.searchsorted(self.active, t.idxs[in_a]))
                for t in self.tasks
                if isinstance(t, JointTask)
            }
            self._jl_G = {
                id(c): np.asarray(c.G, np.float64)[c.keep][:, self.active].copy()
                for c in self.inequalities
                if isinstance(c, ActiveJointLimits)
            }

        def init(self, q0: Any) -> Any:
            return SolverState(
                q=jnp.asarray(q0, jnp.float64),
                qp_warm_start=(jnp.zeros(len(self.active)), jnp.zeros(self.n_eq), jnp.zeros(self.n_ineq)),
            )

        def _qp_reduced(self, q: Any, ref: dict[str, Any]) -> tuple[Any, ...]:
            idx, n_act = jnp.asarray(self.active), len(self.active)
            kin = J_["kin_act"](self.robot, q, idx)
            tfs, jv, jw = kin[:3]
            wjs = []
            wvs = []
            p_diag = jnp.zeros(n_act, q.dtype)
            c_diag = jnp.zeros(n_act, q.dtype)
            j_err = jnp.zeros((), q.dtype)
            for task in self.tasks:
                if isinstance(task, JointTask):
                    wv = task.weight * (-task.gain * (q[task.q_idxs] - ref[task.ref_key]))
                    j_err = j_err + jnp.sum(wv * wv)
                    in_act, p_act = self._joint_meta[id(task)]
                    if len(p_act):
                        w_sub = jnp.asarray(task.weight[in_act], q.dtype)
                        p_diag, c_diag = p_diag.at[p_act].add(w_sub * w_sub), c_diag.at[p_act].add(-w_sub * wv[in_act])
                elif isinstance(task, FrameTask):
                    tf_t = tfs[task.joints]
                    jv_t = jv[task.joints]
                    jw_t = jw[task.joints]
                    if task.offsets is not None:
                        tf_t, jv_t, jw_t = offset_transforms_and_jacobians(tf_t, jv_t, jw_t, task.offsets)
                    J, v, w = task._pose_rows(tf_t, jnp.concatenate([jv_t, jw_t], axis=1), ref)
                    if isinstance(task, WeightedFrameTask):
                        w = w * jnp.repeat(ref[task.w_key], task.rows_per_frame)
                    nz = self._frame_nz[id(task)]
                    wjs.append(w[nz, None] * J[nz])
                    wvs.append(w[nz] * v[nz])
                elif isinstance(task, NoSlipTask):
                    tf_ns = tfs[task.joint_idx]
                    r = jnp.einsum("kab,kb->ka", tf_ns[:, :3, :3], task.points)
                    z = tf_ns[:, 2, 3] + r[:, 2]
                    contact = ref["contact"] if "contact" in ref else jnp.zeros(task.num_feet, z.dtype)
                    jac = point_jacobians(jv[task.joint_idx], jw[task.joint_idx], r)
                    jc = jax.ops.segment_sum(
                        task.bearing_shares(z)[:, None, None] * jac[:, :2],
                        jnp.asarray(task.foot),
                        num_segments=task.num_feet,
                    )
                    rows = [jc.reshape(2 * task.num_feet, n_act)]
                    vdes = [jnp.zeros(2 * task.num_feet, z.dtype)]
                    wts = [jnp.repeat(task.weight * jnp.sqrt(jnp.clip(contact, 0.0, None)), 2)]
                    if task.plant_weight > 0:
                        rows.append(jac[:, 2])
                        vdes.append(-task.plant_gain * (z - task.plant_margin))
                        wts.append(task.point_weights(z, contact, task.plant_weight, task.plant_sigma))
                    J = jnp.concatenate(rows)
                    v = jnp.concatenate(vdes)
                    w = jnp.concatenate(wts)
                    wjs.append(w[:, None] * J)
                    wvs.append(w * v)
                elif callable(linearize_kin := getattr(task, "linearize_kin", None)):
                    J, v, w = linearize_kin(kin, ref)
                    wjs.append(w[:, None] * J)
                    wvs.append(w * v)
                else:
                    J, v, w = task.linearize(q, ref)
                    wjs.append(w[:, None] * J[:, idx])
                    wvs.append(w * v)
            if wjs:
                WJ, w_v_des = jnp.concatenate(wjs), jnp.concatenate(wvs)
                task_error = j_err + jnp.sum(w_v_des * w_v_des)
                P = WJ.T @ WJ + jnp.diag(jnp.asarray(self._reg_act) + jnp.asarray(self._damp_act) * task_error + p_diag)
                c = -w_v_des @ WJ + c_diag
            else:
                task_error = j_err
                P = jnp.diag(jnp.asarray(self._reg_act) + jnp.asarray(self._damp_act) * j_err + p_diag)
                c = c_diag
            Gs, hs = [jnp.zeros((0, n_act), q.dtype)], [jnp.zeros(0, q.dtype)]
            for con in self.inequalities:
                if id(con) in self._jl_G:
                    Gs.append(jnp.asarray(self._jl_G[id(con)], q.dtype))
                    hs.append(JointLimits.rows(con, q, ref)[1][con.keep])
                elif isinstance(con, LinkPointFloorConstraint):
                    z, sel = con.lowest(tfs)
                    rj = np.repeat(con.joint_idx, con.rows_per_link)
                    p_loc = jnp.take_along_axis(jnp.asarray(con.points), sel[..., None], axis=1).reshape(-1, 3)
                    Gs.append(-point_jacobians(jv[rj], jw[rj], jnp.einsum("kab,kb->ka", tfs[rj, :3, :3], p_loc))[:, 2])
                    hs.append(con.gain * (jnp.take_along_axis(z, sel, axis=1).reshape(-1) - con.margin))
                elif isinstance(con, PointFloorConstraint):
                    z, r = con.heights(tfs)
                    h_c = z - con.margin
                    keep = slice(None) if con.max_rows is None else jax.lax.top_k(-h_c, con.max_rows)[1]
                    Gs.append(-point_jacobians(jv[con.joint_idx][keep], jw[con.joint_idx][keep], r[keep])[:, 2])
                    hs.append(con.gain * h_c[keep])
                elif callable(rows_kin := getattr(con, "rows_kin", None)):
                    G_c, h_c = rows_kin(kin, ref)
                    Gs.append(G_c)
                    hs.append(h_c)
                else:
                    G_c, h_c = con.rows(q, ref)
                    Gs.append(G_c[:, idx])
                    hs.append(h_c)
            G, h = jnp.concatenate(Gs), jnp.concatenate(hs)
            cost = task_error + jnp.maximum(-h, 0.0) @ self.penalty
            A = None
            b = None
            if self.equalities:
                As, bs = zip(*(con.rows(q, ref) for con in self.equalities), strict=True)
                A, b = jnp.concatenate(As)[:, idx], jnp.concatenate(bs)
                cost = cost + DEFAULT_PENALTY * jnp.sum(jnp.abs(b))
            return P, c, G, h, A, b, cost

        def solve(self, q: Any, ref: dict[str, Any], qp_warm_start: Any) -> tuple[Any, Any, Any]:
            P, c, G, h, A, b, cost = self._qp_reduced(q, ref)
            res = elastiqp.jax.solve(
                P,
                c,
                G,
                h,
                penalty=self.penalty,
                A=A,
                b=b,
                eps_abs=self.solver_tol,
                ruiz=self.ruiz,
                warm_start=qp_warm_start if self.warm_start else None,
            )
            return (
                jnp.zeros(self.robot.nv, q.dtype).at[self.active].set(res.x),
                (res.x, res.y, res.z),
                SolverInfo(res.iters, res.converged, cost),
            )

    _FRAX = {
        "WeightedFrameTask": WeightedFrameTask,
        "ActiveJointLimits": ActiveJointLimits,
        "ReducedDiffIKSolver": ReducedDiffIKSolver,
    }
    return _FRAX


@dataclass
class BodyResult:
    """The body solve of one clip: ``q_body [T, 7 + n]`` (base, then ``joint_names``), the achieved palms ``[T, 2, 4,
    4]`` (right, left), the object's parts ``[T, P, 4, 4]`` on them, the palm targets, timing (``solve_s`` = prep +
    sweep + refine + projection + object; ``compile_s``; per-step seconds and µs per frame) and diagnostics."""

    q_body: np.ndarray
    joint_names: list[str]
    achieved_palm: np.ndarray
    object_poses: np.ndarray
    timing: dict[str, float]
    diagnostics: dict[str, Any] = field(default_factory=dict)
    palm_target: np.ndarray | None = None


class BodySolver:
    """HOI body solve (module docstring). Built once per process; its programs work on blocks of frames and serve every
    clip length. ``cfg``: the method's settings (see :func:`settings`)."""

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", cfg: dict[str, Any] | None = None) -> None:
        from scipy.spatial import ConvexHull, QhullError

        from emr.robots.hoi_robot import HOIRobotConfig
        from emr.tasks.locomotion import LocomotionRetargeter
        from emr.tasks.locomotion.engine import farthest_points

        self.robot_name, self.cfg = robot, settings(robot, cfg)
        cfg = self.cfg
        lcfg = load_body_config(cfg["body_config"])
        self.torso_link, lframes = torso_link(lcfg), []
        for f in lcfg.frames:
            if f.robot.endswith("_elbow_link") and float(cfg["elbow_pos_weight"]) > 0:
                f = dataclasses.replace(f, pos_weight=float(cfg["elbow_pos_weight"]))
            if f.human == "pelvis" and cfg.get("pelvis_pos_weight") is not None:
                f = dataclasses.replace(f, pos_weight=float(cfg["pelvis_pos_weight"]))
            if f.robot == self.torso_link and cfg.get("torso_rot_weight") is not None:
                f = dataclasses.replace(f, rot_weight=float(cfg["torso_rot_weight"]))
            lframes.append(f)
        lcfg = dataclasses.replace(lcfg, frames=tuple(lframes))
        cl = {k: float(cfg[k]) for k in ("plant_weight", "no_slip_weight") if cfg.get(k) is not None}
        if int(cfg["stance_lock_frames"]) > 0:
            # the locomotion stance target lock (LocomotionRetargeter.lock_stance_targets): in each human foot contact
            # the ankle target holds the contact's mean position, faded in / out over stance_lock_frames around it
            # and following the ankle over its first / last stance_lock_settle frames, and the contact rows ramp in /
            # out over stance_ramp_frames: the stance foot comes to rest and leaves with continuous velocity instead
            # of being held by the no-slip rows where the human ankle still moves and snapping after lift-off
            ramp = int(cfg["stance_ramp_frames"])
            cl.update(
                target_lock_frames=int(cfg["stance_lock_frames"]),
                target_lock_settle=int(cfg["stance_lock_settle"]),
                ramp_in_frames=ramp,
                blend_frames=ramp,
            )
        if cl:
            lcfg = dataclasses.replace(lcfg, contact_lock=dataclasses.replace(lcfg.contact_lock, **cl))
        if over := {k: float(cfg[k]) for k in ("sigma_rot", "sigma_pos") if cfg.get(k) is not None}:
            lcfg = dataclasses.replace(lcfg, **over)
        self.hoi_cfg = HOIRobotConfig.load(robot)
        self.loco = LocomotionRetargeter(self.hoi_cfg.body, config=lcfg, self_collision=False)
        self.model, self.robot, self.joint_names = (
            self.loco.model,
            self.loco.model.robot,
            list(self.loco.model.joint_names),
        )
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
        head = cached_robot_head(robot, self.torso_link, int(cfg["head_slabs"]))
        if head is not None:
            if cfg.get("head_robot_hull_points") is not None:
                head = reduce_head_pieces(head, int(cfg["head_robot_hull_points"]))
            mp = max(len(p) for _, p in head["pieces"])
            head["planes"] = np.stack(
                [np.concatenate([p, np.repeat(p[:1], mp - len(p), 0)]) for _, p in head["pieces"]]
            )
        self.head = head
        self.table = cached_sphere_table(
            robot,
            cfg["body_config"],
            self.model,
            self.hoi_cfg,
            lcfg,
            self._hand_size(),
            32,
            float(cfg["sc_hand_hand_margin_m"]),
            float(cfg["object_margin_m"]),
            head=self.head,
            torso_joint=self.torso_joint,
            hand_body_buffer=float(cfg["hand_body_buffer_m"]),
        )
        self.sc_gain = float(lcfg.self_collision.gain)
        self.sc_penalty = None if lcfg.self_collision.penalty is None else float(lcfg.self_collision.penalty)
        pts, k_fp, self.foot_points, self.all_foot_points = (
            self.model.floor_points(),
            int(cfg["refine_foot_points"]),
            [],
            [],
        )
        for f in foot_links(self.model.config):
            p = p_all = p_ref = np.asarray(pts[f], dtype=np.float64)
            try:
                ch = ConvexHull(p)
                if len(low_all := np.unique(ch.simplices[ch.equations[:, 2] < -0.05])) >= 4:
                    p_all = p[low_all]
                p_ref = (
                    p[low_flat] if len(low_flat := np.unique(ch.simplices[ch.equations[:, 2] < -0.5])) >= 4 else p_all
                )
            except (QhullError, ValueError):
                pass
            self.all_foot_points.append(p_all)
            if len(p_ref) <= k_fp:
                self.foot_points.append(p_ref)
            elif float(np.ptp(p_ref[:, 2])) < 0.002:
                self.foot_points.append(p_ref[np.asarray(farthest_points(p_ref, k_fp))])
            else:
                order = np.argsort(p_ref[:, 2])
                self.foot_points.append(
                    p_ref[order][np.asarray(farthest_points(np.c_[p_ref[:, :2], 4.0 * p_ref[:, 2]][order], k_fp))]
                )
        self._chains = [self.hoi_cfg.wrist_chain(s) for s in SIDES]
        lo = self.loco.q_min
        hi = self.loco.q_max
        m = np.radians(float(cfg["forearm_margin_deg"]))
        self.fore_lo, self.fore_hi = np.zeros((2, 2)), np.zeros((2, 2))
        for k, ch in enumerate(self._chains):
            ip, iy = (self.joint_names.index(j) for j in ch.joints[1:])
            self.fore_lo[k], self.fore_hi[k] = [lo[ip] + m, lo[iy] + m], [hi[ip] - m, hi[iy] - m]
        r = self.robot
        iv = r.nv_floating if r.is_quaternion_base else 0
        axes, z = np.asarray(r.joint_axes[iv:], np.float64), np.zeros(int(r.nv) - iv)
        skew = np.stack(
            [
                np.stack([z, -axes[:, 2], axes[:, 1]], -1),
                np.stack([axes[:, 2], z, -axes[:, 0]], -1),
                np.stack([-axes[:, 1], axes[:, 0], z], -1),
            ],
            -2,
        )
        self._fk_spec: dict[str, Any] = {
            "quat": bool(r.is_quaternion_base),
            "iv": iv,
            "iq": r.nq_floating if r.is_quaternion_base else 0,
            "nv": int(r.nv),
            "prev": np.asarray(r.joint_to_prev_joint_tfs[iv:], np.float64),
            "axes": axes,
            "aaT": axes[:, :, None] * axes[:, None, :],
            "skew": skew,
            "rev": np.asarray(r.revolute_mask[iv:], bool),
            "par": [int(p) for p in np.asarray(r.parent_idxs[iv:])],
        }
        self._build()
        self._compiled = ProgramCache(lambda key: False)

    def release_programs(self) -> None:
        """Drop compiled XLA body-solver programs and return freed heap pages to the OS."""
        import gc

        import jax

        from emr.solvers.jax_setup import trim_heap

        self._compiled.clear()
        gc.collect()
        jax.clear_caches()
        trim_heap()

    def _hand_size(self) -> int:
        return GROUP * max(1, -(-int(self.cfg["hand_sphere_max"]) // GROUP))

    def _fk_np(self, q: np.ndarray) -> np.ndarray:
        q, sp = np.asarray(q, dtype=np.float64), self._fk_spec
        T = len(q)
        iv = sp["iv"]
        iq = sp["iq"]
        nv = sp["nv"]
        prev = sp["prev"]
        tloc, th = np.broadcast_to(prev, (T, nv - iv, 4, 4)).copy(), q[:, iq:]
        if sp["rev"].any():
            rv = np.flatnonzero(sp["rev"])
            co, si = np.cos(th[:, rv])[..., None, None], np.sin(th[:, rv])[..., None, None]
            tloc[:, rv, :3, :3] = prev[rv, :3, :3] @ (co * np.eye(3) + (1.0 - co) * sp["aaT"][rv] + si * sp["skew"][rv])
        if (~sp["rev"]).any():
            pr = np.flatnonzero(~sp["rev"])
            tloc[:, pr, :3, 3] = (
                prev[pr, :3, 3] + (prev[pr, :3, :3] @ (sp["axes"][pr] * th[:, pr, None])[..., None])[..., 0]
            )
        world = np.zeros((T, nv, 4, 4), dtype=np.float64)
        world[:, :, 3, 3] = 1.0
        if sp["quat"]:
            world[:, :3, :3, :3] = np.eye(3)
            world[:, 3:6, :3, :3] = _quat_wxyz_to_rmat(q[:, 3:7])[:, None]
            world[:, :6, :3, 3] = q[:, None, :3]
        for j, par in enumerate(sp["par"]):
            world[:, iv + j] = tloc[:, j] if par == -1 else world[:, par] @ tloc[:, j]
        return world

    def _build(self) -> None:
        from frax.ik import FloorConstraint, JointLimits

        from emr.tasks.locomotion.constraints import (
            LinkPointFloorConstraint,
            PointFloorConstraint,
        )

        F = _frax_parts()
        J = _jax_parts()
        cfg = self.cfg
        loco = self.loco
        old = self.loco.solver
        self.gain = gain = float(cfg["palm_gain"] if cfg.get("palm_gain") is not None else loco.config.gain)
        self.palm_task = F["WeightedFrameTask"](
            self.robot,
            self.wrists,
            gain_pos=gain,
            gain_rot=gain,
            weight_pos=float(cfg["palm_pos_weight"]),
            weight_rot=float(cfg["palm_rot_weight"]),
            pos_key="palm_pos",
            rot_key="palm_rmat",
            offsets=self.mounts,
            w_key="palm_w",
        )
        self.rel_task = J["RelativePalmTask"](
            self.robot, self.wrists, self.mounts, float(cfg["palm_pos_weight"]), float(cfg["palm_rot_weight"]), gain
        )
        fw, fbw = float(cfg["forearm_weight"]), float(cfg["forearm_weight"]) * float(cfg["forearm_box_scale"])
        self.fore_on = fw > 0 or fbw > 0
        self.fore_task = (
            J["ForearmTask"](self.robot, self.elbows, fw, fbw, self.fore_lo, self.fore_hi, gain)
            if self.fore_on
            else None
        )
        self.tasks = (
            tuple(old.tasks)
            + (self.palm_task, self.rel_task)
            + ((self.fore_task,) if self.fore_task is not None else ())
        )
        hard, floor = [], None
        for c in old.constraints:
            if type(c) is JointLimits:
                hard.append(F["ActiveJointLimits"](c, self.active))
            elif type(c) is FloorConstraint:
                floor = c
            elif isinstance(c, PointFloorConstraint):
                pts, frows = self.all_foot_points, int(cfg["foot_rows"])
                hard.append(
                    PointFloorConstraint(
                        self.robot,
                        np.concatenate([np.full(len(p), j) for j, p in zip(self.feet, pts, strict=True)]),
                        np.concatenate(pts),
                        gain=c.gain,
                        margin=c.margin,
                    )
                    if all(len(p) <= frows for p in pts)
                    else LinkPointFloorConstraint(
                        self.robot, self.feet, pts, rows_per_link=frows, gain=c.gain, margin=c.margin
                    )
                )
        fl_gain = float(floor.gain) if floor is not None else float(loco.config.floor.gain)
        self.floor_margin = float(loco.config.floor.margin)
        sc_pen = J["DEFAULT_PENALTY"] if self.sc_penalty is None else self.sc_penalty
        self.sphere_rows = J["SphereRows"](
            self.robot,
            self.table,
            int(cfg["sc_rows"]),
            int(cfg["floor_sphere_rows"]),
            self.sc_gain,
            fl_gain,
            self.floor_margin,
            hand_table_margin=float(cfg["hand_table_margin_m"]),
            penalty=sc_pen,
        )
        self.object_rows = (
            J["ObjectRows"](
                self.robot,
                self.table,
                self.torso_joint,
                self.head["planes"] if self.head is not None else np.array([[[0.0, 0.0, 0.0, 1.0]]]),
                int(cfg["object_head_rows"]),
                int(cfg["object_table_rows"]),
                self.sc_gain,
                float(cfg["head_clearance_m"]),
                gated=bool(cfg["object_gate"]),
                penalty=sc_pen,
            )
            if cfg.get("object_rows", True)
            else None
        )
        self.hard = tuple(hard) + (self.sphere_rows,) + ((self.object_rows,) if self.object_rows is not None else ())
        self.regularization, self.solver_tol = old.regularization, old.solver_tol

    def hand_spheres(self, fingers: np.ndarray) -> np.ndarray:
        """``[T, 2, S, 4]`` the hand's collision spheres in the wrist frames for finger angles ``fingers [T, 2, F]``
        (hand joint order): used when the hand plan brings none."""
        from emr.tasks.hoi.hand_stage import HandStage

        if getattr(self, "_hand_stage", None) is None:
            self._hand_stage = HandStage(self.robot_name, self.cfg)
        return self._hand_stage.hand_spheres(fingers)

    def frames(
        self,
        clip: HOIInput,
        scene: SceneMap,
        params: Any,
        plan: Any,
        obj: ObjectModel,
        palm: np.ndarray,
        lf: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Per-frame solver input (the sweep's ``ref``): locomotion frames, palm targets ``palm [T, 2, 4, 4]`` and
        weights, two-hand rows, forearm targets, hand / object spheres and their groups, gates and the table."""
        cfg = self.cfg
        tb = self.table
        T = clip.num_frames
        b = clip.body
        fr = dict(lf) if lf is not None else self.loco.frames(b, params)
        blend = np.clip(np.asarray(plan.blend, dtype=np.float64), 0.0, 1.0)
        free, idx = float(cfg["palm_free_scale"]), np.arange(T)
        pw = free + (1.0 - free) * blend
        two_blend = np.clip(obj.two_hand, 0.0, 1.0) if obj.held_part >= 0 else np.zeros(T)
        pw[idx, 1 - obj.carrier] *= 1.0 - two_blend
        w_fr = None if all(c.canonical for c in self._chains) else np.stack([c.frame for c in self._chains])
        f_dir, rws = np.zeros((T, 2, 3)), np.zeros((T, 2, 3, 3))
        for k, s in enumerate(SIDES):
            u = b.positions[:, b.index(f"{s}_wrist")] - b.positions[:, b.index(f"{s}_elbow")]
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
            Rw = palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T
            rws[:, k] = Rw = Rw if w_fr is None else Rw @ w_fr[k].T
            d = np.einsum("tji,tj->ti", Rw, u)
            p = np.clip(np.arcsin(np.clip(d[:, 2], -1.0, 1.0)), self.fore_lo[k, 0], self.fore_hi[k, 0])
            y = np.clip(np.arctan2(-d[:, 1], d[:, 0]), self.fore_lo[k, 1], self.fore_hi[k, 1])
            f_dir[:, k] = np.einsum(
                "tij,tj->ti", Rw, np.stack([np.cos(p) * np.cos(y), -np.cos(p) * np.sin(y), np.sin(p)], 1)
            )
        has_box = (
            float(cfg["forearm_weight"]) * float(cfg["forearm_box_scale"]) > 0
            or float(cfg["refine_w_forearm_deg"]) * float(cfg["refine_forearm_box_scale"]) > 0
        )
        fr.update(
            palm_pos=np.ascontiguousarray(palm[:, :, :3, 3]),
            palm_rmat=np.ascontiguousarray(palm[:, :, :3, :3]),
            palm_w=pw,
            rel_c=obj.carrier.astype(np.float64),
            rel_pos=np.ascontiguousarray(obj.rel[:, :3, 3]),
            rel_rmat=np.ascontiguousarray(obj.rel[:, :3, :3]),
            rel_w=float(cfg["two_hand_scale"]) * two_blend,
            fore_dir=f_dir,
            fore_w=blend,
            **({"fore_rw": np.ascontiguousarray(rws)} if has_box else {}),
        )
        S = tb.hand_size
        O = tb.object_size
        hs = np.asarray(plan.hand_spheres, dtype=np.float64)
        if hs.ndim != 4 or hs.shape[2] == 0:
            hs = self.hand_spheres(np.asarray(plan.fingers, dtype=np.float64))
        hc = np.zeros((T, 2, S, 3))
        hr = np.full((T, 2, S), -SC_FAR)
        hfc = np.zeros((T, 2, HAND_FLOOR, 3))
        hfr = np.full((T, 2, HAND_FLOOR), -SC_FAR)
        for k in range(2):
            sk = reduce_spheres(hs[:, k], S) if hs.shape[2] else np.zeros((T, 0, 4))
            if n := sk.shape[1]:
                o = _order(sk[:, :, :3].mean(0))
                full = np.r_[o, np.repeat(o[-1], S - n)]
                hc[:, k], hr[:, k] = sk[:, full, :3], sk[:, full, 3]
            if ns := hs.shape[2]:
                z_est = (
                    np.einsum("tsj,tj->ts", hs[:, k, :, :3], (palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T)[:, 2])
                    - hs[:, k, :, 3]
                )
                if ns <= HAND_FLOOR:
                    pad_i = np.r_[np.arange(ns), np.repeat(ns - 1, HAND_FLOOR - ns)]
                    hfc[:, k], hfr[:, k] = hs[:, k, pad_i, :3], hs[:, k, pad_i, 3]
                else:
                    sel = hs[idx[:, None], k, np.argpartition(z_est, HAND_FLOOR - 1, axis=1)[:, :HAND_FLOOR]]
                    hfc[:, k], hfr[:, k] = sel[:, :, :3], sel[:, :, 3]
        hc_g, hr_g = hc.reshape(T, 2, S // GROUP, GROUP, 3), hr.reshape(T, 2, S // GROUP, GROUP)
        gc = hc_g.mean(-2)
        gr = (np.linalg.norm(hc_g - gc[..., None, :], axis=-1) + hr_g).max(-1)
        oc = np.zeros((T, O, 3))
        orad = np.full((T, O), -SC_FAR)
        frame = np.full(T, tb.world, dtype=np.int64)
        held = np.zeros(T, bool)
        if obj.held_part >= 0 and len(obj.spheres):
            sp = obj.spheres[_order(obj.spheres[:, :3])]
            n = min(len(sp), O)
            sp, held, c = np.r_[sp[:n], np.repeat(sp[n - 1 : n], O - n, 0)], obj.hold >= 0.5, obj.carrier
            rel = np.where(held[:, None, None], self.mounts[c] @ obj.grasp[idx, c], obj.placed[:, obj.held_part])
            oc = np.einsum("tij,nj->tni", rel[:, :3, :3], sp[:, :3]) + rel[:, None, :3, 3]
            orad = np.broadcast_to(sp[:, 3], (T, O)).copy()
            frame = np.where(held, self.wrists[c], tb.world)
        oc_g, or_g = oc.reshape(T, O // GROUP, GROUP, 3), orad.reshape(T, O // GROUP, GROUP)
        ogc = oc_g.mean(-2)
        ogr = (np.linalg.norm(oc_g - ogc[:, :, None, :], axis=-1) + or_g).max(-1)
        head_on = held & (obj.head > 0)
        table_on = held & obj.table
        inv = np.eye(4)
        lo = np.full(3, -1e3)
        hi = np.full(3, 1e3)
        top = -1e3
        if clip.table_poses is not None and clip.table_vertices is not None:
            tab, tv = scene.poses(clip.table_poses), clip.table_vertices * scene.scale
            lo, hi = tv.min(0).copy(), tv.max(0).copy()
            thin = int(np.argmin(hi - lo))
            lo[thin] = -1e3
            hi[thin] = 1e3
            top = float((tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max())
            inv = np.linalg.inv(tab[0])
        fr.update(
            hand_c=hc,
            hand_r=hr,
            hand_gc=gc,
            hand_gr=np.where(hr_g.max(-1) < 0, -SC_FAR, gr),
            hand_fc=hfc,
            hand_fr=hfr,
            obj_frame=frame.astype(np.int32),
            obj_c=oc,
            obj_r=orad,
            obj_gc=ogc,
            obj_gr=np.where(or_g.max(-1) < 0, -SC_FAR, ogr),
            head_on=head_on.astype(np.float64),
            table_on=table_on.astype(np.float64),
            obj_gate=(head_on | table_on).astype(np.float64),
            tab_inv=np.broadcast_to(inv, (T, 4, 4)).copy(),
            tab_lo=np.broadcast_to(lo, (T, 3)).copy(),
            tab_hi=np.broadcast_to(hi, (T, 3)).copy(),
            tab_top=np.full(T, top),
        )
        return fr

    def trunk_targets(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        """``[T, 2, 3, 3]`` the pelvis and torso target orientations of the locomotion frames (their rotation offsets
        applied)."""
        fl, poses = list(self.loco.config.frames), np.asarray(frames["poses"], dtype=np.float64)
        ks = [
            next(i for i, f in enumerate(fl) if f.robot == lk) for lk in (self.model.config.root_link, self.torso_link)
        ]
        return np.ascontiguousarray(
            _quat_wxyz_to_rmat(poses[:, ks, 3:]) @ np.stack([fl[k].rot_offset_matrix() for k in ks])[None]
        )

    def object_model(
        self,
        clip: HOIInput,
        plan: Any,
        scene: SceneMap,
        params: Any,
        placed: np.ndarray | None = None,
        lf: dict[str, np.ndarray] | None = None,
    ) -> ObjectModel:
        """The clip's :class:`ObjectModel` (the head relation from the locomotion torso targets)."""
        from emr.tasks.hoi.hand_stage import parts_setting

        cfg, lf, torso = self.cfg, (self.loco.frames(clip.body, params) if lf is None else lf), None
        if self.head is not None and cfg["head_relation"]:
            poses, p_arr = np.asarray(lf["poses"], dtype=np.float64), np.asarray(lf["params"], dtype=np.float64)
            hip_idx, ip, _rot_off_p, root_offset = self.loco._root_target_spec
            trunk = self.trunk_targets(lf)
            pr = trunk[:, 0]
            tr = trunk[:, 1]
            hips = poses[:, hip_idx, :3].mean(axis=1)
            leg = p_arr[:, 0:1]
            upper = p_arr[:, 1:2]
            dz = p_arr[:, 2]
            f_mode = self.loco.config.frames[ip].position
            pp = (
                leg * hips + np.einsum("tij,j->ti", pr, root_offset)
                if f_mode == "root"
                else leg * poses[:, ip, :3]
                if f_mode == "leg"
                else leg * hips + upper * (poses[:, ip, :3] - hips)
            ).copy()
            pp[:, 2] -= dz
            tfs0, pel = self.model.zero_pose_transforms(), np.tile(np.eye(4), (len(pp), 1, 1))
            pel[:, :3, :3], pel[:, :3, 3] = pr, pp
            torso = torso_estimate(
                pel,
                tr,
                (
                    np.linalg.inv(tfs0[self.model.link_joint_index(self.model.config.root_link)])
                    @ tfs0[self.torso_joint]
                )[:3, 3],
            )
        parts_dir = cfg.get(parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), len(clip.parts) > 1))
        st = {
            k: cfg[k]
            for k in (
                "head_relation",
                "head_near_m",
                "head_far_m",
                "head_sigma_frames",
                "head_max_offset_m",
                "rest_speed_mps",
                "rest_ramp",
                "rest_ramp_frames",
            )
        }
        if (
            cfg.get("body_head_max_offset_m") is not None
            and cfg["head_max_offset_m"] == TWO_STAGE_DEFAULTS["head_max_offset_m"]
        ):
            st["head_max_offset_m"] = float(cfg["body_head_max_offset_m"])
        st["object_spheres"] = int(cfg.get("object_spheres", 32))
        return ObjectModel.build(
            clip,
            plan,
            scene,
            torso=torso,
            head=self.head,
            torso_offset=self.torso_offset,
            parts_dir=parts_dir,
            settings=st,
            placed=placed,
        )

    def _sweep_program(self, row: dict[str, np.ndarray], dt: float) -> tuple[dict[str, Any], float]:
        if (key := ("sweep", tuple(sorted(row)))) in self._compiled:
            return self._compiled[key], 0.0
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import rmat_to_quat_wxyz

        t0, F = time.perf_counter(), _frax_parts()
        solver = F["ReducedDiffIKSolver"](
            self.robot,
            self.tasks,
            self.hard,
            self.active,
            ruiz=bool(self.cfg.get("qp_ruiz", False)),
            regularization=self.regularization,
            solver_tol=self.solver_tol,
        )
        loco = self.loco
        robot = self.robot
        pre = self.loco.preprocess
        steps = int(self.cfg["sweep_steps"])
        conv_iters = int(loco.config.solver.converge_max_iters)
        conv_tol = float(loco.config.solver.converge_tol)
        conv_dt = 1.0 / float(solver.max_gain)
        root, data = loco.config.root_frame, [k for k in row if k not in ("poses", "params", "contact", "root_vel")]

        def ref_of(frame: dict[str, Any]) -> dict[str, Any]:
            return {**pre(frame), **{k: frame[k] for k in data}}

        def init(first: dict[str, Any]) -> tuple[Any, Any]:
            ref0 = ref_of(first)
            q0 = (
                jnp.asarray(robot.default_configuration)
                .at[:3]
                .set(ref0["frame_pos"][root])
                .at[3:7]
                .set(rmat_to_quat_wxyz(ref0["frame_rmat"][root]))
            )
            if "contact" in ref0:
                free = {
                    **ref0,
                    "contact": jnp.zeros_like(ref0["contact"]),
                    "palm_w": jnp.zeros_like(ref0["palm_w"]),
                    "rel_w": jnp.zeros_like(ref0["rel_w"]),
                }
                if "fore_w" in ref0:
                    free["fore_w"] = jnp.zeros_like(ref0["fore_w"])
                state, it = solver.converge(solver.init(q0), free, min(conv_iters, 24), conv_dt, conv_tol)
                state, it2 = solver.converge(state, ref0, min(conv_iters, 4), conv_dt, conv_tol)
                return state, it + it2
            return solver.converge(solver.init(q0), ref0, conv_iters, conv_dt, conv_tol)

        def step(state: Any, frame: dict[str, Any], dt_s: float) -> tuple[Any, tuple[Any, Any]]:
            ref = ref_of(frame)
            state, costs = jax.lax.scan(
                lambda s, _: (res := solver.step(s, ref, dt_s), (res[0], res[2].cost))[1], state, None, length=steps
            )
            return state, (state.q, costs[-1])

        lowered = jax.jit(init).lower(row)
        self._compiled[key] = {
            "init": lowered.compile(),
            "loop": ScanProgram(step, lowered.out_info[0], row, consts=(float(dt),)),
            "solver": solver,
        }
        return self._compiled[key], time.perf_counter() - t0

    def sweep(self, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, Any]]:
        """The causal sweep: ``[T, nq]`` and timing (``sweep_s``, ``sweep_compile_s``, first-frame iterations)."""
        import jax

        dt, row = 1.0 / float(fps), jax.tree.map(lambda x: np.asarray(x)[0], frames)
        prog, comp = self._sweep_program(row, dt)
        t0 = time.perf_counter()
        state, iters = prog["init"](row)
        q0, (_, (q, cost)) = (
            np.asarray(state.q),
            prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], frames), dt),
        )
        return np.concatenate([q0[None], q]), {
            "sweep_s": time.perf_counter() - t0,
            "sweep_compile_s": comp,
            "init_iters": int(iters),
            "sweep_cost_median": float(np.median(cost)) if len(cost) else 0.0,
        }

    def _lin_program(
        self, T: int, *, prepare_keys: tuple[str, ...] = ("lin", "rows", "gaps")
    ) -> tuple[dict[str, Any], float]:
        if ("lin",) in self._compiled:
            progs = self._compiled[("lin",)]
            return progs, sum(progs[k].prepare(T) for k in prepare_keys)
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import orientation_error_quat
        from frax.utils.spatial_utils import point_jacobians

        from emr.tasks.hoi.posture_rows import hip_links

        t0 = time.perf_counter()
        J_ = _jax_parts()
        robot = self.robot
        act = jnp.asarray(self.active)
        wrists = self.wrists
        mounts = self.mounts
        feet = self.feet
        elbows = self.elbows
        torso = self.torso_joint
        fj = np.concatenate([np.full(len(p), j) for j, p in zip(self.feet, self.foot_points, strict=True)])
        fp = jnp.asarray(np.concatenate(self.foot_points))
        all_fj = np.concatenate([np.full(len(p), j) for j, p in zip(self.feet, self.all_foot_points, strict=True)])
        all_fp = jnp.asarray(np.concatenate(self.all_foot_points))
        arm = np.array([[self.model.link_joint_index(f"{sd}_{k}") for k in arm_links()] for sd in ("left", "right")])
        trunk = np.array([self.model.link_joint_index(self.model.config.root_link), self.torso_joint])
        hips = np.array([self.model.link_joint_index(h) for h in hip_links(self)])

        def one(q: Any, pos: Any, rmat: Any, trot: Any, rel: dict[str, Any]) -> tuple[Any, ...]:
            kin = J_["kin_act"](robot, q, act)
            tfs, Jv, Jw = kin[:3]
            P, Pv, Pw = J_["palm_frames"](robot, tfs, Jv, Jw, wrists, mounts)
            e = jnp.concatenate([P[:, :3, 3] - pos, jax.vmap(orientation_error_quat)(P[:, :3, :3], rmat)], axis=1)
            r, x = jnp.einsum("kab,kb->ka", tfs[fj, :3, :3], fp), tfs[elbows, :3, 0]
            er2, Jrel = J_["relative_rows_kin"](kin, wrists, mounts, rel)
            return (
                e,
                jnp.concatenate([Pv, Pw], axis=1),
                jnp.concatenate([Jv[feet], Jw[feet]], axis=1),
                tfs[fj, 2, 3] + r[:, 2],
                point_jacobians(Jv[fj], Jw[fj], r)[:, 2],
                tfs[arm, :3, 3],
                Jv[arm],
                tfs[feet, :3, 3],
                jax.vmap(orientation_error_quat)(tfs[trunk, :3, :3], trot),
                Jw[trunk],
                jnp.mean(tfs[hips, :2, 3], axis=0),
                jnp.mean(Jv[hips], axis=0)[:2],
                tfs[torso, :3, :3],
                x,
                -jnp.cross(x[:, :, None], Jw[elbows], axisa=1, axisb=1, axisc=1),
                er2,
                Jrel,
            )

        def rows(q: Any, ref: dict[str, Any]) -> tuple[Any, ...]:
            kin = J_["kin_act"](robot, q, act)
            G, h = self.sphere_rows.evaluate_kin(kin, ref)
            out = [h, -G]
            if self.object_rows is not None:
                Go, ho = self.object_rows.measure_kin(kin, ref)
                out += [ho, -Go]
            return tuple(out)

        def gaps(q: Any, ref: dict[str, Any]) -> tuple[Any, ...]:
            tfs = robot.joint_to_world_transforms(q)
            tfa = jnp.concatenate([tfs, jnp.eye(4, dtype=tfs.dtype)[None]])
            zf = (
                tfs[all_fj, 2, 3] + jnp.einsum("kab,kb->ka", tfs[all_fj, :3, :3], all_fp)[:, 2] - self.floor_margin
            ).min()
            return (
                zf,
                self.sphere_rows.min_gap(tfa, ref),
                *([self.object_rows.min_gap(tfs, tfa, ref)] if self.object_rows is not None else []),
            )

        z = np.zeros(robot.nq)
        rel0 = {"rel_c": np.zeros(()), "rel_pos": np.zeros(3), "rel_rmat": np.eye(3)}
        ex = self._row_example()
        progs = {
            "lin": MapProgram(
                one, (z, np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 3)), rel0), block=LIN_BLOCKS
            ),
            "rows": MapProgram(rows, (z, ex), block=LIN_BLOCKS),
            "gaps": MapProgram(gaps, (z, ex), block=LIN_BLOCKS),
        }
        for k in prepare_keys:
            progs[k].prepare(T)
        self._compiled[("lin",)] = progs
        return progs, time.perf_counter() - t0

    def _row_example(self) -> dict[str, np.ndarray]:
        S, O = self.table.hand_size, self.table.object_size
        return {
            "hand_c": np.zeros((2, S, 3)),
            "hand_r": np.zeros((2, S)),
            "hand_gc": np.zeros((2, S // GROUP, 3)),
            "hand_gr": np.zeros((2, S // GROUP)),
            "hand_fc": np.zeros((2, HAND_FLOOR, 3)),
            "hand_fr": np.zeros((2, HAND_FLOOR)),
            "obj_frame": np.zeros((), np.int32),
            "obj_c": np.zeros((O, 3)),
            "obj_r": np.zeros(O),
            "obj_gc": np.zeros((O // GROUP, 3)),
            "obj_gr": np.zeros(O // GROUP),
            "head_on": np.zeros(()),
            "table_on": np.zeros(()),
            "obj_gate": np.zeros(()),
            "tab_inv": np.eye(4),
            "tab_lo": np.zeros(3),
            "tab_hi": np.zeros(3),
            "tab_top": np.zeros(()),
        }

    def _row_data(self, frames: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: np.asarray(frames[k]) for k in self._row_example()}

    def hard_rows(self, q: np.ndarray, frames: dict[str, np.ndarray]) -> dict[str, Any]:
        """The hard rows at ``q [T, nq]``: ``sc`` / ``obj`` ``(h [T, R] m, J [T, R, n])`` (self-collision and floor
        sphere rows; object rows)."""
        progs, _ = self._lin_program(len(q), prepare_keys=("rows",))
        out = [np.asarray(x) for x in progs["rows"](q, self._row_data(frames))]
        return {"sc": (out[0], out[1]), **({"obj": (out[2], out[3])} if len(out) > 2 else {})}

    def refine(
        self, q: np.ndarray, frames: dict[str, np.ndarray], foot_w: np.ndarray, fps: float, iters: int | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Banded Gauss-Newton on the whole clip (module docstring); returns ``q`` and timing / per-iteration costs."""
        import scipy.sparse as sp
        from scipy.linalg import solveh_banded

        from emr.tasks.hoi.posture_rows import (
            add_elbow_rows,
            add_hip_centre_rows,
            add_knee_rows,
            arm_columns,
            knee_columns,
            target_dirs,
        )

        cfg = self.cfg
        T = len(q)
        n = len(self.active)
        nvf = self.robot.nv_floating
        nqf = self.robot.nq_floating
        quat_base = bool(self.robot.is_quaternion_base)
        if (n_iters := int(cfg["smooth_iters"] if iters is None else iters)) <= 0:
            qs = np.array(q, copy=True)
            qs[:, nqf:] = np.clip(qs[:, nqf:], self.loco.q_min, self.loco.q_max)
            return qs, {"refine_s": 0.0, "refine_compile_s": 0.0, "refine_costs": []}
        prog, comp = self._lin_program(T, prepare_keys=("lin", "rows"))
        t0 = time.perf_counter()
        wa = np.full(n, float(cfg["smooth_w_acc"]) * float(cfg["refine_acc_scale"]))
        wa[:3], wa[3:6] = float(cfg["smooth_w_pelvis_acc"]), float(cfg["smooth_w_rot_acc"])
        wa *= fps**2
        D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T))
        V = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
        wv, band = np.full(n, float(cfg["smooth_w_vel"]) * fps), _Band(T, n)
        ab_static = band.sparse(sp.kron((D.T @ D).tocsr(), sp.diags(wa**2)).tocsr())
        if wv.any():
            ab_static += band.sparse(sp.kron((V.T @ V).tocsr(), sp.diags(wv**2)).tocsr())

        pw = np.asarray(frames["palm_w"]) * (1.0 if (pb := frames.get("palm_boost")) is None else np.asarray(pb))
        w_palm = np.r_[
            np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])),
            np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"])),
        ]
        w_foot = np.r_[
            np.full(3, 1e3 * float(cfg["smooth_w_foot_mm"])),
            np.full(3, np.degrees(1.0) * float(cfg["smooth_w_foot_mm"])),
        ]
        prior = np.full(n, float(cfg["smooth_w_prior"]))
        prior[3:6] *= float(cfg["smooth_prior_base_rot"])
        for k, i in enumerate(self.active[6:] - nvf):
            if self.joint_names[i].startswith("waist_"):
                prior[6 + k] *= float(cfg["smooth_prior_waist"])
        prior **= 2
        H_reg = (float(cfg["smooth_damping"]) ** 2) * np.eye(n) + np.diag(prior)
        floor_t = self.floor_margin
        wfl = 1e3 * float(cfg["smooth_w_floor_mm"])
        wsc = 1e3 * (
            float(cfg["smooth_w_self_mm"])
            if cfg["smooth_w_self_mm"] != TWO_STAGE_DEFAULTS["refine_w_self_mm"]
            else float(cfg["refine_sc_weight_mm"])
        )
        n_active = (
            int(cfg["smooth_active_rounds"])
            if cfg["smooth_active_rounds"] != DEFAULTS["smooth_active_rounds"]
            else int(cfg["refine_active_rounds"])
        )
        wsw, wtr = 1e3 * float(cfg["smooth_w_swing_mm"]), np.degrees(1.0) * float(cfg["smooth_w_trunk_deg"])
        wfo = np.degrees(1.0) * float(cfg["refine_w_forearm_deg"])
        wfo_box = wfo * float(cfg["refine_forearm_box_scale"])
        wel = 100.0 * float(cfg["smooth_w_elbow_cm"]) * float(cfg["refine_elbow_scale"])
        wkn = float(cfg["smooth_w_knee_deg"]) * float(cfg["refine_knee_scale"])
        wpel = 1e3 * (
            float(cfg["smooth_w_pelvis_mm"])
            if cfg["smooth_w_pelvis_mm"] != DEFAULTS["smooth_w_pelvis_mm"]
            else float(cfg["refine_w_hip_mm"])
        )
        wdir = 100.0 * float(cfg["smooth_w_arm_dir_cm"])
        arm_dir = frames.get("arm_dir")
        aw = frames.get("arm_dir_w2")
        ua_w2 = frames.get("upper_arm_w2")
        elbow_cols = arm_columns(self.joint_names, self.active, nvf)
        k_cols = knee_columns(self.joint_names, self.active, nvf)
        qc = np.asarray(q, dtype=np.float64).copy()
        qr = qc.copy()
        pos = np.asarray(frames["palm_pos"])
        rmat = np.asarray(frames["palm_rmat"])
        trot = np.asarray(frames["trunk_rmat"])
        rel = {
            "rel_c": np.asarray(frames["rel_c"]),
            "rel_pos": np.asarray(frames["rel_pos"]),
            "rel_rmat": np.asarray(frames["rel_rmat"]),
        }
        rw = np.asarray(frames["rel_w"])[:, None] * w_palm[None]
        fore_w = np.asarray(frames["fore_w"])
        fore = np.asarray(frames["fore_dir"])
        fore_rw = frames.get("fore_rw")
        Wp = (pw[:, :, None] * w_palm[None, None]) ** 2
        Wf = (np.asarray(foot_w)[:, :, None] * w_foot[None, None]) ** 2
        Ws = (wsw * (1.0 - np.clip(np.asarray(foot_w, dtype=np.float64), 0.0, 1.0))) ** 2
        hold_iters, costs = min(int(cfg["refine_elbow_hold_iters"]), max(n_iters - 1, 0)), []
        # joint-limit rows (per degree past a limit; 0: off, the joints are only clipped after the smoothing): a
        # trajectory smoothed without them runs past a limit and the clip leaves a kink (the joint stops dead at the
        # limit and leaves it at full speed); with them it eases into and out of the limit
        wlim = np.degrees(1.0) * float(cfg["smooth_w_limit_deg"])
        lim_lo, lim_hi = self.loco.q_min[self.active[6:] - nvf], self.loco.q_max[self.active[6:] - nvf]
        lim_cols, prev_l = np.arange(6, n), None
        # acceleration-cap rows (joints rad/s^2, pelvis translation m/s^2 per axis; 0: off): a hinge on each
        # acceleration past its cap, in an active set as the joint-limit rows; the acceleration rows weigh every frame
        # alike (an RMS), the cap rows the few frames that would carry a joint past it (the tail the evaluator's p99
        # reads). The pelvis cap keeps a capped arm from handing its peak to the pelvis on the same frames
        caps = np.zeros(n)
        caps[:3], caps[6:] = float(cfg.get("refine_pelvis_acc_cap") or 0.0), float(cfg.get("refine_acc_cap") or 0.0)
        cap_cols = np.flatnonzero(caps > 0)
        cap = caps[cap_cols] / fps**2
        wcap2 = (float(cfg["refine_acc_cap_scale"]) * wa[cap_cols]) ** 2
        prev_c = None
        for it in range(n_iters):
            e, Jp, Jf, z, Jz, Pa, Ja, Pf, er, Jr, p_hc, J_hc, Rt, xe, Jx, erel, Jrel = prog["lin"](
                qc, pos, rmat, trot, rel
            )
            if it == 0:
                foot_ref, hr = Pf, prog["rows"](qc, self._row_data(frames))
                hs, Js = np.concatenate(hr[0::2], axis=1), np.concatenate(hr[1::2], axis=1)
            dq, y = _diff_np(qc[:-1], qc[1:], quat_base), np.zeros((T, n))
            y[:, :3] = qc[:, :3]
            y[:, 6:] = qc[:, nqf:][:, self.active[6:] - nvf]
            y[1:, 3:6] = np.cumsum(dq[:, 3:6], axis=0)
            dref, a = _diff_np(qc, qr, quat_base)[:, self.active], D @ y
            Hp_, gp_ = _normal(Jp, Wp, e)
            assert gp_ is not None
            Hb, g0 = Hp_ + _normal(Jf, Wf)[0] + H_reg[None], -gp_ + prior[None] * dref
            cost = float((Wp * e**2).sum() + (prior[None] * dref**2).sum() + ((a * wa) ** 2).sum())
            if rw.any():
                Hrl, grl = _normal(Jrel, rw**2, erel)
                Hb, g0, cost = Hb + Hrl, g0 - grl, cost + float(((rw * erel) ** 2).sum())
            if wsw > 0:
                Hsw, gsw = _normal(Jf[:, :, :3], Ws[:, :, None], Pf - foot_ref)
                Hb, g0 = Hb + Hsw, g0 - gsw
            if "hip_xy" in frames and wpel > 0:
                add_hip_centre_rows(Hb, g0, p_hc, J_hc, np.asarray(frames["hip_xy"]), wpel)
                cost += float(wpel**2 * ((p_hc - frames["hip_xy"]) ** 2).sum())
            if "knee_flex" in frames and wkn > 0:
                add_knee_rows(Hb, g0, y, k_cols, np.asarray(frames["knee_flex"]), wkn)
            eb = None
            if wfo_box > 0 and fore_rw is not None:
                d_cur = np.einsum("tsji,tsj->tsi", fore_rw, xe)
                pc = np.clip(np.arcsin(np.clip(d_cur[:, :, 2], -1.0, 1.0)), self.fore_lo[:, 0], self.fore_hi[:, 0])
                yc = np.clip(np.arctan2(-d_cur[:, :, 1], d_cur[:, :, 0]), self.fore_lo[:, 1], self.fore_hi[:, 1])
                eb = xe - np.einsum(
                    "tsij,tsj->tsi",
                    fore_rw,
                    np.stack([np.cos(pc) * np.cos(yc), -np.cos(pc) * np.sin(yc), np.sin(pc)], axis=2),
                )
            if wel > 0 and "elbow_dir_h" in frames:
                u = (Pa[:, :, 1] - Pa[:, :, 0]) if it >= n_iters - hold_iters else target_dirs(frames, Rt)
                if it >= n_iters - hold_iters:
                    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
                ew = np.asarray(frames["elbow_w"])
                add_elbow_rows(
                    Hb,
                    g0,
                    Pa,
                    Ja,
                    Jp,
                    elbow_cols,
                    u,
                    wel * (ew if eb is None else ew / (1.0 + (40.0 * np.linalg.norm(eb[:, ::-1], axis=-1)) ** 2)),
                )
            if wtr > 0:
                Htr, gtr = _normal(Jr, wtr**2, er)
                Hb, g0, cost = Hb + Htr, g0 - gtr, cost + float(wtr**2 * (er**2).sum())
            if wfo > 0:
                ef = xe - fore
                Hfo, gfo = _normal(Jx, (wfo * fore_w)[:, :, None] ** 2, ef)
                Hb, g0, cost = Hb + Hfo, g0 - gfo, cost + float((((wfo * fore_w)[:, :, None] * ef) ** 2).sum())
            if eb is not None:
                Hfb, gfb = _normal(Jx, (wfo_box * fore_w)[:, :, None] ** 2, eb)
                Hb, g0, cost = Hb + Hfb, g0 - gfb, cost + float((((wfo_box * fore_w)[:, :, None] * eb) ** 2).sum())
            if wdir > 0 and arm_dir is not None:
                v_a = np.stack([Pa[:, :, 1] - Pa[:, :, 0], Pa[:, :, 2] - Pa[:, :, 1]], 2)
                Jv_ = np.stack([Ja[:, :, 1] - Ja[:, :, 0], Ja[:, :, 2] - Ja[:, :, 1]], 2)
                res = v_a - np.linalg.norm(v_a, axis=-1, keepdims=True) * arm_dir
                w_ad = (1.0 if aw is None else aw[:, :, None, None]) * (1.0 if ua_w2 is None else ua_w2)
                Hd_, gd_ = _normal(Jv_, w_ad, res)
                assert gd_ is not None
                Hb, g0, cost = Hb + wdir**2 * Hd_, g0 - wdir**2 * gd_, cost + float(wdir**2 * (w_ad * res**2).sum())
            ga = -(D.T @ (a * wa**2)).reshape(-1) - (V.T @ ((V @ y) * wv**2)).reshape(-1)
            static, ga_c, on_c = ab_static, 0.0, None
            if len(cap_cols):
                # the set starts from the previous iteration's (none at first): an acceleration of the start past the
                # cap (the sweep's) may smooth out below it without the row, so rows come from the solved step
                ac = a[:, cap_cols]
                on_c = np.zeros(ac.shape, bool) if prev_c is None else prev_c
                tgt = cap * np.sign(ac)
                static, ga_c = _cap_rows(band, ab_static, D, cap_cols, on_c, ac, tgt, wcap2)
            on_f = z < floor_t
            on_s = hs < 0.0
            Hf = None
            Hs = None
            if wlim > 0:
                # rows on the joints past a limit, kept on those still at it from the previous iteration
                yl = y[:, 6:]
                near_l = (yl > lim_hi - 1e-4) | (yl < lim_lo + 1e-4)
                on_l = (yl > lim_hi) | (yl < lim_lo)
                if prev_l is not None:
                    on_l |= prev_l & near_l
                bound_l = np.where(yl > 0.5 * (lim_lo + lim_hi), lim_hi, lim_lo)
            for _ in range(n_active):
                if Hf is None:
                    Hf, gf = _active_rows(Jz, on_f, wfl**2, z - floor_t)
                if Hs is None:
                    Hs, gs = _active_rows(Js, on_s, wsc**2, hs)
                H_tot, g_tot = Hb + Hf + Hs, g0 - gf - gs
                if wlim > 0:
                    hl = (wlim**2) * on_l
                    H_tot[:, lim_cols, lim_cols] += hl
                    g_tot[:, 6:] -= hl * (yl - bound_l)
                d = solveh_banded(
                    band.assemble(static, H_tot),
                    g_tot.reshape(-1) + ga + ga_c,
                    lower=True,
                    overwrite_ab=True,
                    check_finite=False,
                ).reshape(T, n)
                new_f = on_f | ((z + np.matmul(Jz, d[:, :, None])[:, :, 0]) < floor_t - 1e-4)
                new_s = on_s | ((hs + np.matmul(Js, d[:, :, None])[:, :, 0]) < -1e-4)
                same_f = (new_f == on_f).all()
                same_s = (new_s == on_s).all()
                same_l = True
                if wlim > 0:
                    y_new = yl + d[:, 6:]
                    new_l = on_l | (y_new > lim_hi + 1e-5) | (y_new < lim_lo - 1e-5)
                    same_l, on_l = bool((new_l == on_l).all()), new_l
                same_c = True
                if on_c is not None:
                    # rows on the accelerations the step carries past the cap; off where the step leaves one inside it
                    # (a row that binds leaves its acceleration just past the cap, one that does not just inside)
                    a_new = ac + (D @ d)[:, cap_cols]
                    new_c = (on_c & (np.abs(a_new) >= cap)) | (np.abs(a_new) > cap * (1.0 + 1e-3))
                    if not (same_c := bool((new_c == on_c).all())):
                        on_c, tgt = new_c, np.where(on_c, tgt, cap * np.sign(a_new))
                        static, ga_c = _cap_rows(band, ab_static, D, cap_cols, on_c, ac, tgt, wcap2)
                if same_f and same_s and same_l and same_c:
                    break
                Hf, Hs, on_f, on_s = (Hf if same_f else None), (Hs if same_s else None), new_f, new_s
            if on_c is not None:
                prev_c = on_c
                cost += float((wcap2 * np.maximum(np.abs(ac) - cap, 0.0) ** 2).sum())
            if wlim > 0:
                prev_l = on_l
                cost += float(wlim**2 * (np.maximum(yl - lim_hi, 0.0) ** 2 + np.maximum(lim_lo - yl, 0.0) ** 2).sum())
            costs.append(
                cost
                + float(wfl**2 * (np.minimum(z - floor_t, 0.0) ** 2).sum() + wsc**2 * (np.minimum(hs, 0.0) ** 2).sum())
            )
            hs = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
            v = np.zeros((T, self.robot.nv))
            v[:, self.active] = d
            qc = _integ_np(qc, v, quat_base)
        qc[:, nqf:] = np.clip(qc[:, nqf:], self.loco.q_min, self.loco.q_max)
        return qc, {"refine_s": time.perf_counter() - t0, "refine_compile_s": comp, "refine_costs": costs}

    def _proj_program(self, row: dict[str, np.ndarray], dt: float) -> tuple[Any, float]:
        if (key := ("proj", tuple(sorted(row)))) in self._compiled:
            return self._compiled[key], 0.0
        import jax
        import jax.numpy as jnp
        from frax.ik import FrameTask, JointTask

        t0 = time.perf_counter()
        F = _frax_parts()
        cfg = self.cfg
        pelvis = self.model.link_joint_index(self.model.config.root_link)
        foot_task = F["WeightedFrameTask"](
            self.robot,
            self.feet,
            gain_pos=self.gain,
            gain_rot=self.gain,
            weight_pos=float(cfg["plant_weight"]),
            weight_rot=float(cfg["palm_rot_weight"]),
            pos_key="foot_pos",
            rot_key="foot_rmat",
            w_key="foot_w",
        )
        tasks = (
            JointTask(self.robot, self.active[6:], "q_track", gain=self.gain, weight=float(cfg["track_w_joint"])),
            FrameTask(
                self.robot,
                [pelvis],
                gain_pos=self.gain,
                gain_rot=self.gain,
                weight_pos=float(cfg["track_w_pelvis"]),
                weight_rot=float(cfg["track_w_pelvis"]),
                pos_key="pelvis_pos",
                rot_key="pelvis_rmat",
            ),
            foot_task,
            self.palm_task,
            self.rel_task,
        ) + ((self.fore_task,) if self.fore_task is not None else ())
        solver = F["ReducedDiffIKSolver"](
            self.robot,
            tasks,
            self.hard,
            self.active,
            ruiz=bool(cfg.get("qp_ruiz", False)),
            regularization=self.regularization,
            solver_tol=self.solver_tol,
        )
        steps = int(cfg["track_steps"])

        def step(state: Any, frame: dict[str, Any], dt_s: float) -> tuple[Any, Any]:
            state = state._replace(q=jnp.where(frame["reset"] > 0, frame["q_start"], state.q))
            state, _ = jax.lax.scan(lambda s, _: (solver.step(s, frame, dt_s)[0], None), state, None, length=steps)
            return state, state.q

        self._compiled[key] = {
            "loop": ScanProgram(step, solver.init(jnp.zeros(self.robot.nq)), row, consts=(float(dt),)),
            "solver": solver,
        }
        return self._compiled[key], time.perf_counter() - t0

    def project(
        self, q: np.ndarray, frames: dict[str, np.ndarray], fps: float, foot_w: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """The gated projection: the frames where a hard row of ``q`` is below ``-projection_tol_m``, padded by
        ``projection_pad`` frames, solved again per frame tracking ``q`` with the hard rows and smoothly blended at
        window boundaries (the correction median-filtered over ``projection_median`` frames per window)."""
        import jax
        import jax.numpy as jnp

        cfg, T = self.cfg, len(q)
        if not cfg.get("projection", True):
            return q, {"projection_s": 0.0, "projection_compile_s": 0.0, "projection_frames": 0}
        progs, comp0 = self._lin_program(T, prepare_keys=("gaps",))
        t0 = time.perf_counter()
        gaps = [np.asarray(x) for x in progs["gaps"](q, self._row_data(frames))]
        tol = float(cfg["projection_tol_m"])
        bad = np.zeros(T, bool)
        info = {}
        for k, h in zip(("floor", "sc", "obj"), gaps, strict=False):
            m = h < -tol
            bad |= m
            info[f"projection_{k}_frames"] = int(m.sum())
            info[f"projection_{k}_min_mm"] = float(1e3 * h.min()) if h.size else 0.0
        check_s = time.perf_counter() - t0
        if not bad.any():
            return q, {"projection_s": check_s, "projection_compile_s": comp0, "projection_frames": 0, **info}
        from scipy.ndimage import binary_dilation

        pad = int(cfg["projection_pad"])
        idx = np.flatnonzero(binary_dilation(bad, iterations=pad) if pad > 0 else bad)
        start = np.r_[True, np.diff(idx) > 1]
        nqf = self.robot.nq_floating
        nvf = self.robot.nv_floating
        rf = self._fk_np(q[idx])[:, np.r_[self.model.link_joint_index(self.model.config.root_link), self.feet]]
        pel = rf[:, :1]
        ft = rf[:, 1:]
        scale = float(cfg["track_palm_scale"])
        prev = np.maximum(idx - 1, 0)
        sub = {
            k: np.asarray(v)[idx]
            for k, v in frames.items()
            if k
            in (
                "palm_pos",
                "palm_rmat",
                "palm_w",
                "rel_c",
                "rel_pos",
                "rel_rmat",
                "rel_w",
                "fore_dir",
                "fore_w",
                "fore_rw",
                *self._row_example(),
            )
        }
        sub.update(
            q_track=np.ascontiguousarray(q[idx][:, self.active[6:] - nvf + nqf]),
            pelvis_pos=np.ascontiguousarray(pel[:, :, :3, 3]),
            pelvis_rmat=np.ascontiguousarray(pel[:, :, :3, :3]),
            foot_pos=np.ascontiguousarray(ft[:, :, :3, 3]),
            foot_rmat=np.ascontiguousarray(ft[:, :, :3, :3]),
            foot_w=np.ones((len(idx), len(self.feet)))
            if foot_w is None
            else np.ascontiguousarray(np.asarray(foot_w)[idx]),
            palm_w=sub["palm_w"] * scale,
            rel_w=sub["rel_w"] * scale,
            q_start=q[prev],
            reset=start.astype(np.float64),
        )
        dt = 1.0 / float(fps)
        prog, comp = self._proj_program(jax.tree.map(lambda x: np.asarray(x)[0], sub), dt)
        t1 = time.perf_counter()
        _, qp = prog["loop"](prog["solver"].init(jnp.asarray(q[prev[0]])), sub, dt)
        qp_np = np.asarray(qp)
        out = q.copy()
        qb = bool(self.robot.is_quaternion_base)
        if pad > 0:
            dq = _diff_np(q[idx], qp_np, qb)
            if (k := int(cfg["projection_median"] or 0)) > 1:
                from scipy.ndimage import median_filter

                for seg in np.split(np.arange(len(idx)), np.flatnonzero(start)[1:]):  # each window on its own
                    dq[seg] = median_filter(dq[seg], size=(k, 1), mode="nearest")
            out[idx] = _integ_np(q[idx], contact_blend(bad, pad)[idx, None] * dq, qb)
        else:
            out[idx] = qp_np
        info.update(projection_frames=int(len(idx)), projection_windows=int(start.sum()))
        return out, {"projection_s": check_s + time.perf_counter() - t1, "projection_compile_s": comp0 + comp, **info}

    def palm_poses(self, q: np.ndarray) -> np.ndarray:
        """``[T, 2, 4, 4]`` palm poses (right, left) of ``q [T, nq]``."""
        return self._fk_np(q)[:, self.wrists] @ self.mounts[None]

    def wrist_box(self, q: np.ndarray, palm: np.ndarray, blend: np.ndarray, full: float = 0.999) -> dict[str, float]:
        """On hand-frames with ``blend >= full``: the share (%) whose palm target ``palm [T, 2, 4, 4]`` needs a wrist
        pitch or yaw outside the joint limits from the elbow of ``q [T, nq]`` (``outside_box_pct``)."""
        Re = self._fk_np(q)[:, self.elbows, :3, :3]
        n = 0
        out = 0
        lo = self.loco.q_min
        hi = self.loco.q_max
        for k, ch in enumerate(self._chains):
            if not (m := np.asarray(blend)[:, k] >= full).any():
                continue
            req = np.einsum("tji,tjk->tik", Re[:, k], palm[:, k, :3, :3] @ self.mounts[k, :3, :3].T)
            a = req[:, 0] if ch.canonical else req[:, 0] @ ch.frame.T
            p, y = np.arcsin(np.clip(a[:, 2], -1.0, 1.0)), np.arctan2(-a[:, 1], a[:, 0])
            ip, iy = (self.joint_names.index(j) for j in ch.joints[1:])
            n += int(m.sum())
            out += int(((p < lo[ip]) | (p > hi[ip]) | (y < lo[iy]) | (y > hi[iy]))[m].sum())
        return {"hand_frames": n, "outside_box_pct": 100.0 * out / max(n, 1)}

    def full_q(self, q_body: np.ndarray) -> np.ndarray:
        """``[T, nq]`` the body model's configuration of ``q_body [T, 7 + n]``."""
        out = np.zeros((len(q_body), self.robot.nq))
        out[:, :7], out[:, self.robot.nq_floating :] = q_body[:, :7], q_body[:, 7:]
        return out

    def smooth_frames(
        self,
        clip: HOIInput,
        scene: SceneMap,
        frames: dict[str, np.ndarray],
        blend: np.ndarray,
        obj: ObjectModel | None = None,
        cblend: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """The refine's per-frame targets: trunk orientations, arm directions, hip centre, knees, elbow swivel."""
        from scipy.ndimage import gaussian_filter1d, minimum_filter1d

        from emr.tasks.hoi.posture_rows import elbow_smooth_frames, leg_smooth_frames

        cfg, b = self.cfg, clip.body
        out: dict[str, np.ndarray] = {"trunk_rmat": self.trunk_targets(frames)}
        arm = np.stack(
            [
                np.stack(
                    [
                        (jp := [b.positions[:, b.index(f"{sd}_{k}")] for k in ("shoulder", "elbow", "wrist")])[1]
                        - jp[0],
                        jp[2] - jp[1],
                    ],
                    1,
                )
                for sd in ("left", "right")
            ],
            1,
        )
        out["arm_dir"] = arm / np.linalg.norm(arm, axis=-1, keepdims=True)
        ua_s, ua_a = float(cfg["refine_upper_arm_scale"]), float(cfg["refine_upper_arm_articulated"])
        if ua_s != 1.0 or ua_a != 1.0:
            if obj is None or obj.held_part < 0:
                s0 = np.full((len(arm), 2), ua_a**2)
            else:
                nh = minimum_filter1d(np.clip(obj.hold, 0.0, 1.0), size=25, mode="constant", cval=0.0)
                nh = np.minimum(nh, gaussian_filter1d(nh, 9.0, axis=0, mode="constant", cval=0.0)) * (
                    1.0 - 0.4 * np.clip(obj.head, 0.0, 1.0)
                )
                s0 = np.maximum(((1.0 + (ua_s - 1.0) * nh) ** 2)[:, None] * blend[:, ::-1], 1.0)
            out["upper_arm_w2"] = np.stack([s0, np.ones_like(s0)], 2)[..., None]
        if obj is not None and obj.held_part >= 0:
            cb = np.zeros_like(blend) if cblend is None else np.clip(np.asarray(cblend, dtype=np.float64), 0.0, 1.0)
            if float(cfg["arm_dir_held_scale"]) != 1.0:
                follow = (
                    np.clip(blend - cb[:, ::-1], 0.0, 1.0) * (obj.hold * (1.0 - np.clip(obj.head, 0.0, 1.0)))[:, None]
                )
                follow = np.maximum(follow, (1.0 - cb) * follow[:, ::-1])
                if (sg := float(cfg["arm_dir_held_sigma_frames"])) > 0:
                    follow = np.minimum(follow, gaussian_filter1d(follow, sg, axis=0, mode="nearest"))
                out["arm_dir_w2"] = np.ascontiguousarray(
                    (1.0 + (float(cfg["arm_dir_held_scale"]) - 1.0) * follow[:, ::-1]) ** 2
                )
            if (cscale := float(cfg["refine_contact_palm_scale"])) != 1.0 and cblend is not None:
                sc = cb * (1.0 - np.clip(obj.hold, 0.0, 1.0))[:, None]
                out["palm_boost"] = 1.0 + (cscale - 1.0) * np.maximum(
                    sc, gaussian_filter1d(sc, 2.0, axis=0, mode="nearest")
                )
        out["pelvis_xy"] = scene.scale * b.positions[:, b.index("pelvis"), :2]
        out.update(
            leg_smooth_frames(cfg, b, scene.scale, self.joint_names, self.loco.q_min, self.loco.q_max),
            **elbow_smooth_frames(cfg, b, self.torso_offset, blend),
        )
        return out

    def solve(
        self, clip: HOIInput, scene: SceneMap, params: Any, plan: Any, placed: np.ndarray | None = None
    ) -> BodyResult:
        """The body solve of ``clip`` for the hand plan ``plan`` (module docstring)."""
        from emr.tasks.locomotion.engine import contact_weights

        t0, lf = time.perf_counter(), self.loco.frames(clip.body, params)
        obj = self.object_model(clip, plan, scene, params, placed, lf=lf)
        palm = palm_targets(plan, obj.placed)
        frames = self.frames(clip, scene, params, plan, obj, palm, lf=lf)
        extra = self.smooth_frames(
            clip,
            scene,
            frames,
            np.clip(np.asarray(plan.blend, np.float64), 0.0, 1.0),
            obj=obj,
            cblend=np.clip(np.asarray(plan.contact, np.float64), 0.0, 1.0),
        )
        cl = self.loco.config.contact_lock
        foot_w = contact_weights(self.loco.foot_contacts(clip.body), cl.min_frames, cl.blend_frames)
        prep_s = time.perf_counter() - t0
        q, ts = self.sweep(frames, clip.fps)
        q, tr = self.refine(q, {**frames, **extra}, foot_w, clip.fps)
        q, tp = self.project(q, frames, clip.fps, foot_w=foot_w)
        t1, nqf = time.perf_counter(), self.robot.nq_floating
        q[:, nqf:] = np.clip(q[:, nqf:], self.loco.q_min, self.loco.q_max)
        achieved = self.palm_poses(q)
        objects = (
            np.array(obj.placed, copy=True) if self.cfg.get("feedback", "shift") == "none" else obj.part_poses(achieved)
        )
        object_s, T = time.perf_counter() - t1, clip.num_frames
        solve_s = prep_s + ts["sweep_s"] + tr["refine_s"] + tp["projection_s"] + object_s
        timing = {
            "prep_s": prep_s,
            "sweep_s": ts["sweep_s"],
            "refine_s": tr["refine_s"],
            "projection_s": tp["projection_s"],
            "object_s": object_s,
            "solve_s": solve_s,
            "compile_s": ts["sweep_compile_s"] + tr["refine_compile_s"] + tp["projection_compile_s"],
            "sweep_us_per_frame": 1e6 * ts["sweep_s"] / T,
            "refine_us_per_frame": 1e6 * tr["refine_s"] / T,
            "projection_us_per_frame": 1e6 * tp["projection_s"] / T,
        }
        diag = {
            **obj.diagnostics,
            "init_iters": ts["init_iters"],
            "refine_costs": tr["refine_costs"],
            **{k: v for k, v in tp.items() if k not in ("projection_s", "projection_compile_s")},
        }
        q_body = np.zeros((T, 7 + len(self.joint_names)))
        q_body[:, :7], q_body[:, 7:] = q[:, :7], q[:, nqf:]
        return BodyResult(
            q_body=q_body,
            joint_names=list(self.joint_names),
            achieved_palm=achieved,
            object_poses=objects,
            timing=timing,
            diagnostics=diag,
            palm_target=palm,
        )


def palm_targets(plan: Any, part_poses: np.ndarray) -> np.ndarray:
    """``[T, 2, 4, 4]`` the plan's palms on the placed parts, blended toward the free-hand palms by ``1 - blend``."""
    idx = np.arange(len(part_poses))
    near = np.stack(
        [part_poses[idx, np.asarray(plan.part)[:, k]] @ np.asarray(plan.palm_in_part)[:, k] for k in range(2)], axis=1
    )
    out = np.array(near, dtype=np.float64, copy=True)
    a = np.clip(np.asarray(plan.blend, np.float64), 0.0, 1.0)
    free = np.asarray(plan.palm_free, np.float64)
    for k in range(2):
        out[:, k, :3, 3] = a[:, k, None] * near[:, k, :3, 3] + (1.0 - a[:, k, None]) * free[:, k, :3, 3]
        out[:, k, :3, :3] = blend_rotations(free[:, k, :3, :3], near[:, k, :3, :3], a[:, k])
    return out


__all__ = [
    "BODY_DEFAULTS",
    "LIN_BLOCKS",
    "SC_FAR",
    "BodyResult",
    "BodySolver",
    "SphereTable",
    "build_sphere_table",
    "cached_sphere_table",
    "palm_targets",
    "reduce_spheres",
    "settings",
]
