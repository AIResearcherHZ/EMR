"""Objective and hard rows of the parkour SQP (stage 2; JAX, traceable, fixed shapes).

The levelled objective of a frame, ``0.5 |r(q)|^2 + E_mesh(q)`` (:func:`residuals`, weights of
:class:`~.config.WeightSpec`):

1. contact rows of the four effectors on their anchors (:func:`~.anchors.contact_targets`), each weighted by its
   smooth C2 contact envelope (V6: no weight jumps at touch-down or lift-off): the sole's / palm's contact points
   at their heights above the patch plane (``n . (p_k - y) = margin + corner_height_k``: flat, or the feasible sole of
   an ankle that cannot roll it flat), the face turned to its bearing normal (``sole_normal``), the anchor in the
   plane (``t_j . (p - y) = 0``; a foot's link origin, a hand's palm centre; with an optional barrier beyond a free
   radius, :mod:`.traj_opt`) and the heading (the anchor's in the approach, latched at touch-down);
2. the interaction mesh (:func:`~.interaction_mesh.interaction_mesh_gn`);
3. the pelvis' and torso's orientation (geodesic), the twelve bone directions and the root path;
4. neutral ankles and wrists in the air, a weak rest pose (with the trunk rows: weighted per frame, off in the
   projection of stage 3), the motion between frames (:func:`motion_step`: the step and its change from the last
   frame's, against those of a reference trajectory; a fixed pose in stage 2, the smoothed trajectory in the
   projection of stage 3) and, in the projection, the distance to the smoothed pose.

The hard rows, as values ``c_i(q) >= 0`` (:func:`hard_values`) and their linearisation (:func:`hard_rows`):

* terrain against the robot: the envelope points of every link closest to the terrain, at the frame and at the
  poses between it and the previous frame (exact signed distance to the heightfield mesh), and the inscribed
  spheres along the capsule axes;
* robot against the terrain: terrain edge and corner points out of every link's hull planes;
* capsule self-collision.

Joint limits and the per-frame joint velocity limits are a box on the step (:mod:`.solver`).
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from frax.utils.spatial_utils import point_jacobians

from emr.geometry.terrain import clearance_key, terrain_sdf_jax
from emr.tasks.parkour.interaction_mesh import BONE_VERTEX_PAIRS, interaction_mesh_gn


class Statics(NamedTuple):
    """Fixed arrays of a robot for the rows (numpy; built by :func:`~.solver.build_statics`)."""

    kp_joint: np.ndarray  # [21]
    kp_off: np.ndarray  # [21, 3]
    eff_joint: np.ndarray  # [4]
    eff_corners: np.ndarray  # [4, 4, 3] of each effector's first face (the frames carry the face in use)
    eff_is_foot: np.ndarray  # [4]
    eff_posture: np.ndarray  # [nu, 4] share of each actuated joint in each effector's posture prior
    pelvis_joint: int
    torso_joint: int
    env_joint: np.ndarray  # [P]
    env_pts: np.ndarray  # [P, 3]
    env_idx: np.ndarray  # [L, Pmax] indices into the envelope (padded with 0)
    env_valid: np.ndarray  # [L, Pmax]
    env_keep: np.ndarray  # [R] flat indices into [L, kmax] of the rows kept at the frame
    sub_keep: np.ndarray  # [R2] flat indices into [L, kmax] of the rows kept at each in-between pose
    kmax: int
    hull_joint: np.ndarray  # [L]
    hull_n: np.ndarray  # [L, m, 3]
    hull_d: np.ndarray  # [L, m]
    cap_joint: np.ndarray  # [S]
    cap_pts: np.ndarray  # [S, 3]
    cap_r: np.ndarray  # [S]
    q_rest: np.ndarray  # [nu]
    acc_scale: np.ndarray  # [nu] per-joint scale of the motion rows' second difference
    nq_fb: int
    nv_fb: int


def so3_log(r: Any) -> Any:
    """Rotation vector ``[3]`` of a rotation matrix (smooth at the identity)."""
    w = jnp.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    s = 0.5 * jnp.sqrt(jnp.sum(w * w) + 1e-18)
    c = jnp.clip(0.5 * (r[0, 0] + r[1, 1] + r[2, 2] - 1.0), -1.0, 1.0)
    ang = jnp.arctan2(s, c)
    k = jnp.where(s > 1e-6, ang / (2.0 * jnp.maximum(s, 1e-6)), 0.5 + ang * ang / 12.0)
    return k * w


def quat_slerp(q0: Any, q1: Any, s: Any) -> Any:
    """Unit quaternion (wxyz) at share ``s`` of the short arc from ``q0`` to ``q1``."""
    d = jnp.sum(q0 * q1)
    q1 = jnp.where(d < 0, -q1, q1)
    d = jnp.clip(jnp.abs(d), 0.0, 1.0)
    th = jnp.arccos(d)
    sn = jnp.sin(th)
    lin = sn < 1e-6
    a = jnp.where(lin, 1.0 - s, jnp.sin((1.0 - s) * th) / jnp.maximum(sn, 1e-6))
    b = jnp.where(lin, s, jnp.sin(s * th) / jnp.maximum(sn, 1e-6))
    q = a * q0 + b * q1
    return q / jnp.linalg.norm(q)


def interpolate_q(q0: Any, q1: Any, s: Any) -> Any:
    """The configuration at share ``s`` between two frames: root position and joints linear, root rotation on the
    short arc (the evaluation's in-between poses)."""
    lin = lambda a, b: (1 - s) * a + s * b  # noqa: E731
    return jnp.concatenate([lin(q0[:3], q1[:3]), quat_slerp(q0[3:7], q1[3:7], s), lin(q0[7:], q1[7:])])


def quat_matrix(q: Any) -> Any:
    """Rotation matrix of a unit quaternion (wxyz)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


ROOT_SCALE = 5.0  # a metre of root translation counts as this many radians in the motion rows


def motion_step(q: Any, q_prev: Any, nq_fb: int) -> Any:
    """``[nv]`` the step from the pose ``q_prev`` to ``q`` in the tangent space: root translation (world, times
    :data:`ROOT_SCALE`), root rotation in ``q_prev``'s frame and joints (a frame's turn stays well below a half turn,
    flips included)."""
    rot = so3_log(quat_matrix(q_prev[3:7]).T @ quat_matrix(q[3:7]))
    return jnp.concatenate([ROOT_SCALE * (q[:3] - q_prev[:3]), rot, q[nq_fb:] - q_prev[nq_fb:]])


def world_points(tfs: Any, joints: Any, pts: Any) -> Any:
    t = tfs[joints]
    return t[:, :3, 3] + jnp.einsum("pab,pb->pa", t[:, :3, :3], pts)


def _skew(v: Any) -> Any:
    z = jnp.zeros_like(v[..., 0])
    return jnp.stack(
        [
            jnp.stack([z, -v[..., 2], v[..., 1]], axis=-1),
            jnp.stack([v[..., 2], z, -v[..., 0]], axis=-1),
            jnp.stack([-v[..., 1], v[..., 0], z], axis=-1),
        ],
        axis=-2,
    )


def so3_right_jac_inv(phi: Any) -> Any:
    """Exact inverse right Jacobian ``J_r^{-1}(phi)`` of SO(3): ``d/dw log(exp(phi) exp(w))|_0``."""
    th2 = jnp.sum(phi * phi, axis=-1)
    th = jnp.sqrt(th2 + 1e-24)
    small = th < 1e-3
    th_s = jnp.where(small, 1.0, th)
    coef = jnp.where(
        small,
        (1.0 / 12.0) + th2 * ((1.0 / 720.0) + th2 / 30240.0),
        1.0 / (th_s * th_s) - (1.0 + jnp.cos(th_s)) / (2.0 * th_s * jnp.sin(th_s)),
    )
    sk = _skew(phi)
    eye = jnp.broadcast_to(jnp.eye(3, dtype=phi.dtype), phi.shape[:-1] + (3, 3))
    return eye + 0.5 * sk + coef[..., None, None] * (sk @ sk)


def motion_step_jac_rot(q: Any, q_prev: Any, nq_fb: int) -> tuple[Any, Any, Any]:
    """``(v [nv], a_rot [3, 3], b_rot [3, 3])``: :func:`motion_step` and the exact SO(3) blocks of its Jacobians in
    ``q`` and ``q_prev`` (translation blocks are ``±ROOT_SCALE * I_3``, joint blocks are ``±I_nu``)."""
    phi = so3_log(quat_matrix(q_prev[3:7]).T @ quat_matrix(q[3:7]))
    v = jnp.concatenate([ROOT_SCALE * (q[:3] - q_prev[:3]), phi, q[nq_fb:] - q_prev[nq_fb:]])
    return v, so3_right_jac_inv(phi), -so3_right_jac_inv(-phi)


def _facing_val_and_jac(a_w: Any, n_s: Any) -> tuple[Any, Any]:
    """``(ang / sn) * cross(a_w, -n_s)`` and its exact ``[3, 3]`` Jacobian wrt ``a_w``."""
    b = -n_s

    def fn(a: Any) -> Any:
        cr = jnp.cross(a, b)
        sn = jnp.sqrt(jnp.sum(cr * cr) + 1e-12)
        return (jnp.arctan2(sn, jnp.sum(a * b)) / sn) * cr

    return fn(a_w), jax.jacfwd(fn)(a_w)


def tracked_and_jac(tfs: Any, jv: Any, jw: Any, st: Statics, fr: dict[str, Any]) -> tuple[Any, Any]:
    """Exact sole/palm centres ``[4, 3]``, forward axes ``[4, 3]``, pelvis point ``[3]`` (flat ``[27]``) and
    their analytical Jacobian ``[27, nv]`` from precomputed ``(tfs, jv, jw)``."""
    ej = jnp.asarray(st.eff_joint)
    te = tfs[ej]
    r_cen = jnp.einsum("eab,eb->ea", te[:, :3, :3], jnp.mean(fr["eff_corners"], axis=1))
    cen = te[:, :3, 3] + r_cen
    j_cen = point_jacobians(jv[ej], jw[ej], r_cen)
    fwd = jnp.einsum("eab,eb->ea", te[:, :3, :3], fr["eff_forward"])
    j_fwd = -jnp.einsum("eab,ebv->eav", _skew(fwd), jw[ej])
    kp0, off0 = int(st.kp_joint[0]), jnp.asarray(st.kp_off[0])
    r_pel = tfs[kp0, :3, :3] @ off0
    pel = tfs[kp0, :3, 3] + r_pel
    j_pel = point_jacobians(jv[kp0 : kp0 + 1], jw[kp0 : kp0 + 1], r_pel[None])[0]
    nv = jv.shape[-1]
    return (
        jnp.concatenate([cen.reshape(-1), fwd.reshape(-1), pel]),
        jnp.concatenate([j_cen.reshape(12, nv), j_fwd.reshape(12, nv), j_pel], axis=0),
    )


def residuals(
    robot: Any, st: Statics, w: Any, margin: float, q: Any, fr: dict[str, Any], lat: Any, *, tfs: Any = None
) -> tuple[Any, Any]:
    """The weighted residual vector of the objective at ``q`` and the body vertices ``[21, 3]``. ``fr``: the frame's
    targets, ``lat``: the latched headings ``(dir [4, 3], on [4])``, ``w``: the weights (a dict of scalars)."""
    if tfs is None:
        tfs = robot.joint_to_world_transforms(q)
    body = world_points(tfs, st.kp_joint, st.kp_off)
    out = []
    # 1. contact rows, each weighted by its smooth contact envelope (:func:`~.anchors.contact_targets`): a weight
    # that rises over the approach and falls over the release along C2 curves, so no row jumps between two frames
    te = tfs[st.eff_joint]
    rot, org = te[:, :3, :3], te[:, :3, 3]
    corners = org[:, None, :] + jnp.einsum("eab,ekb->eka", rot, fr["eff_corners"])
    center = org + jnp.einsum("eab,eb->ea", rot, fr["eff_center"])
    n, y, sc = fr["normal"], fr["point"], fr["scale"]
    env_n, env_t, env_f = fr["env_n"], fr["env_t"], fr["env_f"]
    foot = jnp.asarray(st.eff_is_foot)
    # the corners at their heights above the patch plane (the anchor's feasible sole, plus the approach height):
    # from the approach's weak weight to the contact's along the fourth power of the envelope
    w_c = jnp.where(foot, w["contact_normal"], w["hand_normal"])
    w_n = (w["approach"] * env_n + (w_c - w["approach"]) * env_n**4) * sc
    dn = jnp.einsum("eka,ea->ek", corners - y[:, None, :], n) - margin - fr["corner_height"]
    out.append((jnp.sqrt(w_n)[:, None] * fr["mask"] * dn).reshape(-1))
    # the face turned to its bearing normal (the anchor's sole normal: the patch's, or turned towards the leg where
    # the ankle cannot roll the sole flat): the angle between the effector's normal and the inward one, along its
    # rotation axis (the corner rows alone have a second minimum with the back of the hand on the patch); it rises
    # over the first half of the approach, so the effector comes down face first and does not turn on the patch
    a_w = jnp.einsum("eab,eb->ea", rot, fr["eff_normal"])
    n_s = fr["sole_normal"]
    cr = jnp.cross(a_w, -n_s)
    sn = jnp.sqrt(jnp.sum(cr * cr, -1) + 1e-12)
    ang = jnp.arctan2(sn, jnp.sum(a_w * -n_s, -1))
    w_f = jnp.where(foot, w["facing"], w.get("hand_facing", w["facing"])) * env_f * sc * fr["flat"]
    out.append(((jnp.sqrt(w_f) * ang / sn)[:, None] * cr).reshape(-1))
    # the anchor in the plane (a foot's link origin, a hand's face centre), and (optional) a one-sided barrier
    # beyond anchor_free (hand_anchor_free for a hand, when given) of it: inside that radius the anchor is a prior
    ref = center
    t1 = fr["heading"]
    t2 = jnp.cross(n, t1)
    d = ref - y
    dt = jnp.stack([jnp.sum(d * t1, -1), jnp.sum(d * t2, -1)], -1)
    w_t = jnp.where(foot, w["contact_tangent"], w["hand_tangent"]) * env_t * sc
    out.append((jnp.sqrt(w_t)[:, None] * dt).reshape(-1))
    if w.get("anchor_barrier", 0.0) > 0.0:
        free = jnp.where(foot, w["anchor_free"], w.get("hand_anchor_free", w["anchor_free"]))
        far = jnp.maximum(jnp.sqrt(jnp.sum(dt * dt, -1) + 1e-12) - free, 0.0)
        out.append(jnp.sqrt(w["anchor_barrier"] * env_t * sc) * far)
    # the heading: the anchor's over the approach, rising with the anchor's envelope; in the contact the heading the
    # effector touched down with (latched within yaw_latch of the anchor's), so the rows do not jump at touch-down
    lat_dir, lat_on = lat
    held = lat_on & fr["on"]
    tdir = jnp.where(held[:, None], lat_dir, t1)
    tlat = jnp.cross(n, tdir)
    f_w = jnp.einsum("eab,eb->ea", rot, fr["eff_forward"])
    # (env_y: as the tangent envelope, but 0 while the human's limb is upside down: a foot over the head in a flip
    # is not turned to the anchor's heading before it comes down)
    w_y = w["heading_prior"] * env_f + (w["contact_yaw"] - w["heading_prior"]) * fr["env_y"]
    w_y = jnp.maximum(w_y, 0.0) * jnp.where(foot, 1.0, 0.3) * sc
    out.append(
        # a contact the body hangs from (flat 0) keeps no heading
        (
            jnp.sqrt(w_y)[:, None]
            * fr["flat"][:, None]
            * jnp.stack([jnp.sum(f_w * tdir, -1) - 1.0, jnp.sum(f_w * tlat, -1)], -1)
        ).reshape(-1)
    )
    # a foot in the air: its sole's corners above the terrain on its way ahead (one-sided)
    low = jnp.maximum(fr["swing_floor"][:, None] - corners[:2, :, 2], 0.0)
    out.append((jnp.sqrt(w["swing_clear"] * fr["swing_w"])[:, None] * low).reshape(-1))
    # 3. trunk orientation, bone directions, root path
    tw = fr["trunk_w"]
    out.append(jnp.sqrt(w["pelvis_rot"] * tw) * so3_log(fr["pelvis_rot"].T @ tfs[st.pelvis_joint, :3, :3]))
    out.append(jnp.sqrt(w["torso_rot"] * tw) * so3_log(fr["torso_rot"].T @ tfs[st.torso_joint, :3, :3]))
    bone = body[BONE_VERTEX_PAIRS[:, 1]] - body[BONE_VERTEX_PAIRS[:, 0]]
    bone = bone / jnp.sqrt(jnp.sum(bone * bone, -1, keepdims=True) + 1e-12)
    out.append((jnp.sqrt(w["bone"] * fr["bone_w"])[:, None] * (bone - fr["bone_dir"])).reshape(-1))
    out.append(jnp.sqrt(fr["root_w"]) * (body[0] - fr["root"]))
    # 4. posture, rest pose, the motion between frames, distance to a given pose
    qa = q[st.nq_fb :]
    air = jnp.asarray(st.eff_posture) @ (1.0 - fr["act"])
    pw = fr["post_w"]
    out.append(jnp.sqrt(w["posture"] * air * pw) * (qa - st.q_rest))
    out.append(jnp.sqrt(w["posture_all"] * pw) * (qa - st.q_rest))
    # the motion between frames: the step from the last frame and its change from the last frame's step (an
    # acceleration: smooth fast motion costs nothing, a joint that goes back and forth does), each against the same
    # of a reference trajectory (q_tgt, q_tgt1, q_tgt2: the reference at this frame and the two before). Stage 2's
    # reference is one fixed pose, so the rows are the joint step (a damper) and the acceleration; in the projection
    # of stage 3 it is the smoothed trajectory, so only the projection's correction of it moves, and that is kept
    # smooth (no active-set chatter of the contact and terrain rows). The root counts with couple_root in the step
    # rows and with acc_root in the acceleration rows.
    v0 = motion_step(q, fr["q_prev"], st.nq_fb) - motion_step(fr["q_tgt"], fr["q_tgt1"], st.nq_fb)
    v1 = (  # (a frame given without the pose before the previous one: the last step is taken as the reference's)
        motion_step(fr["q_prev"], fr["q_prev2"], st.nq_fb) - motion_step(fr["q_tgt1"], fr["q_tgt2"], st.nq_fb)
        if "q_prev2" in fr
        else jnp.zeros_like(v0)
    )
    vel_s = jnp.concatenate([jnp.full(st.nv_fb, jnp.sqrt(fr["couple_root"])), jnp.ones_like(qa)])
    out.append(jnp.sqrt(w["velocity"] * fr["vel_w"]) * vel_s * v0)
    acc_s = jnp.concatenate([jnp.full(st.nv_fb, jnp.sqrt(fr["acc_root"])), jnp.sqrt(jnp.asarray(st.acc_scale))])
    out.append(jnp.sqrt(fr["acc_w"]) * acc_s * (v0 - v1))
    qt = fr["q_tgt"]
    rq = (
        quat_matrix(qt[3:7])
        if st.pelvis_joint == st.nv_fb - 1
        else robot.joint_to_world_transforms(qt)[st.pelvis_joint, :3, :3]
    )
    pr = jnp.sqrt(fr["prox_w"] * fr["prox_root"])  # (the root held more firmly than the joints: prox_root)
    out.append(pr * (q[:3] - qt[:3]))
    out.append(pr * 0.3 * so3_log(rq.T @ tfs[st.pelvis_joint, :3, :3]))
    out.append(jnp.sqrt(fr["prox_w"]) * 0.3 * (qa - qt[st.nq_fb :]))
    return jnp.concatenate(out), body


def objective(
    robot: Any, st: Statics, w: Any, margin: float, q: Any, fr: dict[str, Any], lat: Any, *, tfs: Any = None
) -> Any:
    r, body = residuals(robot, st, w, margin, q, fr, lat, tfs=tfs)
    mesh = w["mesh"] * (jnp.sum(body * (fr["A"] @ body + 2.0 * fr["C"])) + fr["K"])
    return 0.5 * jnp.sum(r * r) + mesh


def residuals_and_gn(
    robot: Any,
    st: Statics,
    w: Any,
    margin: float,
    q: Any,
    fr: dict[str, Any],
    lat: Any,
    *,
    tfs: Any = None,
    jvw: tuple[Any, Any] | None = None,
) -> tuple[Any, Any, Any]:
    """Exact analytical ``(objective_energy, H [nv, nv], g [nv])`` at ``q`` using precomputed ``(tfs, jvw)``.

    Dense kinematic rows enter ``J.T @ J`` (~104 rows), while diagonal/block-diagonal rows (posture, velocity,
    acceleration, proximity) are accumulated directly onto ``H``'s diagonal and ``[3:6, 3:6]`` block.
    """
    nv = robot.nv
    if tfs is None:
        tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs) if jvw is None else jvw

    # Body vertices [21, 3] and analytical Jacobian [21, 3, nv]
    t_kp = tfs[st.kp_joint]
    r_kp = jnp.einsum("pab,pb->pa", t_kp[:, :3, :3], st.kp_off)
    body = t_kp[:, :3, 3] + r_kp
    j_b = point_jacobians(jv[st.kp_joint], jw[st.kp_joint], r_kp)

    # Effectors
    ej = jnp.asarray(st.eff_joint)
    te = tfs[ej]
    rot, org = te[:, :3, :3], te[:, :3, 3]
    jv_e, jw_e = jv[ej], jw[ej]
    r_cor = jnp.einsum("eab,ekb->eka", rot, fr["eff_corners"])
    corners = org[:, None, :] + r_cor
    j_cor = point_jacobians(
        jnp.broadcast_to(jv_e[:, None], (4, 4, 3, nv)).reshape(16, 3, nv),
        jnp.broadcast_to(jw_e[:, None], (4, 4, 3, nv)).reshape(16, 3, nv),
        r_cor.reshape(16, 3),
    ).reshape(4, 4, 3, nv)
    r_cen = jnp.einsum("eab,eb->ea", rot, fr["eff_center"])
    center = org + r_cen
    j_cen = point_jacobians(jv_e, jw_e, r_cen)

    n, y, sc = fr["normal"], fr["point"], fr["scale"]
    env_n, env_t, env_f = fr["env_n"], fr["env_t"], fr["env_f"]
    foot = jnp.asarray(st.eff_is_foot)

    rs: list[Any] = []
    js: list[Any] = []

    # 1a. Contact normal (16)
    w_c = jnp.where(foot, w["contact_normal"], w["hand_normal"])
    w_n = (w["approach"] * env_n + (w_c - w["approach"]) * env_n**4) * sc
    sw_n = jnp.sqrt(w_n)[:, None] * fr["mask"]
    dn = jnp.einsum("eka,ea->ek", corners - y[:, None, :], n) - margin - fr["corner_height"]
    rs.append((sw_n * dn).reshape(-1))
    js.append((sw_n[:, :, None] * jnp.einsum("ekav,ea->ekv", j_cor, n)).reshape(-1, nv))

    # 1b. Facing (12)
    a_w = jnp.einsum("eab,eb->ea", rot, fr["eff_normal"])
    j_aw = -jnp.einsum("eab,ebv->eav", _skew(a_w), jw_e)
    f_val, df_da = jax.vmap(_facing_val_and_jac)(a_w, fr["sole_normal"])
    sw_f = jnp.sqrt(jnp.where(foot, w["facing"], w.get("hand_facing", w["facing"])) * env_f * sc * fr["flat"])
    rs.append((sw_f[:, None] * f_val).reshape(-1))
    js.append((sw_f[:, None, None] * jnp.einsum("eab,ebv->eav", df_da, j_aw)).reshape(-1, nv))

    # 1c. Contact tangent (8) + optional barrier (4)
    t1, t2 = fr["heading"], jnp.cross(n, fr["heading"])
    d = center - y
    dt = jnp.stack([jnp.sum(d * t1, -1), jnp.sum(d * t2, -1)], -1)
    j_dt = jnp.stack([jnp.einsum("eav,ea->ev", j_cen, t1), jnp.einsum("eav,ea->ev", j_cen, t2)], axis=1)
    sw_t = jnp.sqrt(jnp.where(foot, w["contact_tangent"], w["hand_tangent"]) * env_t * sc)
    rs.append((sw_t[:, None] * dt).reshape(-1))
    js.append((sw_t[:, None, None] * j_dt).reshape(-1, nv))
    if w.get("anchor_barrier", 0.0) > 0.0:
        free = jnp.where(foot, w["anchor_free"], w.get("hand_anchor_free", w["anchor_free"]))
        r_dt = jnp.sqrt(jnp.sum(dt * dt, -1) + 1e-12)
        far = jnp.maximum(r_dt - free, 0.0)
        sw_b = jnp.sqrt(w["anchor_barrier"] * env_t * sc)
        rs.append(sw_b * far)
        act_b = (r_dt > free).astype(q.dtype) * sw_b / r_dt
        js.append(act_b[:, None] * jnp.einsum("ek,ekv->ev", dt, j_dt))

    # 1d. Heading (8)
    lat_dir, lat_on = lat
    tdir = jnp.where((lat_on & fr["on"])[:, None], lat_dir, t1)
    tlat = jnp.cross(n, tdir)
    f_w = jnp.einsum("eab,eb->ea", rot, fr["eff_forward"])
    j_fw = -jnp.einsum("eab,ebv->eav", _skew(f_w), jw_e)
    w_y = jnp.maximum(w["heading_prior"] * env_f + (w["contact_yaw"] - w["heading_prior"]) * fr["env_y"], 0.0)
    sw_y = jnp.sqrt(w_y * jnp.where(foot, 1.0, 0.3) * sc) * fr["flat"]
    rs.append((sw_y[:, None] * jnp.stack([jnp.sum(f_w * tdir, -1) - 1.0, jnp.sum(f_w * tlat, -1)], -1)).reshape(-1))
    j_hd = jnp.stack([jnp.einsum("eav,ea->ev", j_fw, tdir), jnp.einsum("eav,ea->ev", j_fw, tlat)], axis=1)
    js.append((sw_y[:, None, None] * j_hd).reshape(-1, nv))

    # 1e. Swing clearance (8)
    low = jnp.maximum(fr["swing_floor"][:, None] - corners[:2, :, 2], 0.0)
    sw_sw = jnp.sqrt(w["swing_clear"] * fr["swing_w"])
    rs.append((sw_sw[:, None] * low).reshape(-1))
    act_sw = (fr["swing_floor"][:, None] > corners[:2, :, 2]).astype(q.dtype) * (-sw_sw[:, None])
    js.append((act_sw[:, :, None] * j_cor[:2, :, 2, :]).reshape(-1, nv))

    # 3a. Trunk orientation (6)
    tw = fr["trunk_w"]
    r_pel = tfs[st.pelvis_joint, :3, :3]
    phi_p = so3_log(fr["pelvis_rot"].T @ r_pel)
    sw_p = jnp.sqrt(w["pelvis_rot"] * tw)
    rs.append(sw_p * phi_p)
    js.append(sw_p * (so3_right_jac_inv(phi_p) @ r_pel.T @ jw[st.pelvis_joint]))

    r_tor = tfs[st.torso_joint, :3, :3]
    phi_t = so3_log(fr["torso_rot"].T @ r_tor)
    sw_to = jnp.sqrt(w["torso_rot"] * tw)
    rs.append(sw_to * phi_t)
    js.append(sw_to * (so3_right_jac_inv(phi_t) @ r_tor.T @ jw[st.torso_joint]))

    # 3b. Bone directions (36)
    b0, b1 = BONE_VERTEX_PAIRS[:, 0], BONE_VERTEX_PAIRS[:, 1]
    u = body[b1] - body[b0]
    inv_u = 1.0 / jnp.sqrt(jnp.sum(u * u, -1, keepdims=True) + 1e-12)
    bone = u * inv_u
    sw_bn = jnp.sqrt(w["bone"] * fr["bone_w"])
    rs.append((sw_bn[:, None] * (bone - fr["bone_dir"])).reshape(-1))
    j_u = j_b[b1] - j_b[b0]
    proj_u = jnp.einsum("ba,bav->bv", u, j_u)
    j_bone = inv_u[:, :, None] * j_u - (bone * (inv_u * inv_u))[:, :, None] * proj_u[:, None, :]
    js.append((sw_bn[:, None, None] * j_bone).reshape(-1, nv))

    # 3c. Root path (3)
    sw_rt = jnp.sqrt(fr["root_w"])
    rs.append(sw_rt * (body[0] - fr["root"]))
    js.append(sw_rt * j_b[0])

    # 4c (rot part). Proximity pelvis rotation (3)
    qt = fr["q_tgt"]
    rq = (
        quat_matrix(qt[3:7])
        if st.pelvis_joint == st.nv_fb - 1
        else robot.joint_to_world_transforms(qt)[st.pelvis_joint, :3, :3]
    )
    pr2 = fr["prox_w"] * fr["prox_root"]
    pr = jnp.sqrt(pr2)
    phi_pr = so3_log(rq.T @ r_pel)
    rs.append(pr * 0.3 * phi_pr)
    js.append((pr * 0.3) * (so3_right_jac_inv(phi_pr) @ r_pel.T @ jw[st.pelvis_joint]))

    r_kin, j_kin = jnp.concatenate(rs), jnp.concatenate(js, axis=0)
    h_m, g_m, e_m = interaction_mesh_gn(body, j_b, fr["A"], fr["C"], w["mesh"], fr["K"])
    H = j_kin.T @ j_kin + h_m
    g = j_kin.T @ r_kin + g_m
    energy = 0.5 * jnp.sum(r_kin * r_kin) + e_m

    # 4a/4b/4c (diagonal & 3x3 block-diagonal rows accumulated directly in O(nv))
    qa = q[st.nq_fb :]
    dq_rest = qa - st.q_rest
    air = jnp.asarray(st.eff_posture) @ (1.0 - fr["act"])
    pw = fr["post_w"]
    w_post = (w["posture"] * air + w["posture_all"]) * pw
    dq_prox = qa - qt[st.nq_fb :]
    w_prox_q = fr["prox_w"] * 0.09
    dp_prox = q[:3] - qt[:3]

    v0, j_rot, _ = motion_step_jac_rot(q, fr["q_prev"], st.nq_fb)
    v0 = v0 - motion_step(fr["q_tgt"], fr["q_tgt1"], st.nq_fb)
    v1 = (
        motion_step(fr["q_prev"], fr["q_prev2"], st.nq_fb) - motion_step(fr["q_tgt1"], fr["q_tgt2"], st.nq_fb)
        if "q_prev2" in fr
        else jnp.zeros_like(v0)
    )
    dv = v0 - v1
    w_vel = w["velocity"] * fr["vel_w"] * jnp.concatenate([jnp.full(st.nv_fb, fr["couple_root"]), jnp.ones_like(qa)])
    w_acc = fr["acc_w"] * jnp.concatenate([jnp.full(st.nv_fb, fr["acc_root"]), jnp.asarray(st.acc_scale)])
    w_mot = w_vel + w_acc
    r_mot_g = w_vel * v0 + w_acc * dv

    energy = energy + 0.5 * (
        jnp.sum(w_post * dq_rest * dq_rest)
        + jnp.sum(pr2 * dp_prox * dp_prox)
        + jnp.sum(w_prox_q * dq_prox * dq_prox)
        + jnp.sum(w_vel * v0 * v0)
        + jnp.sum(w_acc * dv * dv)
    )

    h_diag = jnp.concatenate(
        [
            pr2 + (ROOT_SCALE * ROOT_SCALE) * w_mot[:3],
            jnp.zeros(3, dtype=q.dtype),
            w_post + w_prox_q + w_mot[st.nv_fb :],
        ]
    )
    g_add = jnp.concatenate(
        [
            pr2 * dp_prox + ROOT_SCALE * r_mot_g[:3],
            j_rot.T @ r_mot_g[3:6],
            w_post * dq_rest + w_prox_q * dq_prox + r_mot_g[st.nv_fb :],
        ]
    )
    h_rot = j_rot.T @ (w_mot[3:6, None] * j_rot)
    idx_d = jnp.arange(nv)
    H = H.at[idx_d, idx_d].add(h_diag).at[3:6, 3:6].add(h_rot)
    g = g + g_add
    return energy, H, g


def gauss_newton(
    robot: Any,
    st: Statics,
    w: Any,
    margin: float,
    q: Any,
    fr: dict[str, Any],
    lat: Any,
    *,
    tfs: Any = None,
    jvw: tuple[Any, Any] | None = None,
) -> tuple[Any, Any]:
    """``(H [nv, nv], g [nv])`` of the objective at ``q`` in the step ``v`` (``q + v`` on the manifold)."""
    _, H, g = residuals_and_gn(robot, st, w, margin, q, fr, lat, tfs=tfs, jvw=jvw)
    return H, g


def _argmin_k_2d(x: Any, k: int) -> Any:
    """Exact indices ``[L, k]`` of the ``k`` smallest entries along axis 1 via ``k`` O(M) argmin passes (avoids
    XLA CPU's O(M log M) ``top_k`` sort for small ``k``)."""
    l_dim = x.shape[0]
    ar = jnp.arange(l_dim, dtype=jnp.int32)
    if k == 1:
        return jnp.argmin(x, axis=1).astype(jnp.int32)[:, None]
    if k == 2:
        i0 = jnp.argmin(x, axis=1).astype(jnp.int32)
        i1 = jnp.argmin(x.at[ar, i0].set(jnp.inf), axis=1).astype(jnp.int32)
        return jnp.stack([i0, i1], axis=1)

    def step(i: Any, carry: Any) -> Any:
        cur, out = carry
        idx = jnp.argmin(cur, axis=1).astype(jnp.int32)
        return cur.at[ar, idx].set(jnp.inf), out.at[:, i].set(idx)

    _, idxs = jax.lax.fori_loop(0, k, step, (x, jnp.zeros((l_dim, k), dtype=jnp.int32)))
    return idxs


def _select_link_k_from_phi(phi: Any, st: Statics, keep: np.ndarray) -> Any:
    """Select ``keep`` flat slots per link from flat ``phi [P]`` using exact O(k*M) argmin passes.

    Splits links into short (<= median valid count) and long groups so short links never scan trailing
    ``inf`` padding, and runs extra effector passes only over the effector links' actual width.
    """
    keep_link = keep // st.kmax
    keep_col = keep % st.kmax
    l_dim = int(st.env_idx.shape[0])
    per_link = np.bincount(keep_link, minlength=l_dim)
    k_max = int(per_link.max())
    k_base = int(per_link.min())
    counts = np.asarray(st.env_valid, dtype=bool).sum(axis=1)
    pmax = int(st.env_idx.shape[1])

    def _run_k(cur: Any, k: int) -> tuple[Any, Any]:
        if k <= 0:
            return cur, jnp.zeros((cur.shape[0], 0), dtype=jnp.int32)
        a_r = jnp.arange(cur.shape[0], dtype=jnp.int32)
        inf32 = jnp.asarray(jnp.inf, dtype=cur.dtype)
        if k == 1:
            i0 = jnp.argmin(cur, axis=1).astype(jnp.int32)
            return cur.at[a_r, i0].set(inf32), i0[:, None]
        if k == 2:
            i0 = jnp.argmin(cur, axis=1).astype(jnp.int32)
            c1 = cur.at[a_r, i0].set(inf32)
            i1 = jnp.argmin(c1, axis=1).astype(jnp.int32)
            return c1.at[a_r, i1].set(inf32), jnp.stack([i0, i1], axis=1)

        def step(i: Any, carry: Any) -> Any:
            c_i, out = carry
            idx = jnp.argmin(c_i, axis=1).astype(jnp.int32)
            return c_i.at[a_r, idx].set(inf32), out.at[:, i].set(idx)

        return jax.lax.fori_loop(0, k, step, (cur, jnp.zeros((cur.shape[0], k), dtype=jnp.int32)))

    phi32 = phi.astype(jnp.float32)
    inf32 = jnp.asarray(jnp.inf, dtype=jnp.float32)
    split = int(np.percentile(counts, 75)) if l_dim >= 4 else pmax
    small_links = np.flatnonzero(counts <= split)
    big_links = np.flatnonzero(counts > split)

    if len(small_links) and len(big_links) and split < pmax:
        p_s = int(counts[small_links].max())
        pad_s = jnp.where(jnp.asarray(st.env_valid[small_links, :p_s]), phi32[st.env_idx[small_links, :p_s]], inf32)
        pad_b = jnp.where(jnp.asarray(st.env_valid[big_links, :pmax]), phi32[st.env_idx[big_links, :pmax]], inf32)
        cur_s, idx_s = _run_k(pad_s, k_base)
        cur_b, idx_b = _run_k(pad_b, k_base)
        base_idx = jnp.zeros((l_dim, k_base), dtype=jnp.int32)
        base_idx = base_idx.at[jnp.asarray(small_links, dtype=jnp.int32)].set(idx_s)
        base_idx = base_idx.at[jnp.asarray(big_links, dtype=jnp.int32)].set(idx_b)
        if k_max == k_base:
            full_idx = base_idx
        else:
            extra_links = np.flatnonzero(per_link > k_base)
            p_e = int(counts[extra_links].max())
            pad_e = jnp.where(
                jnp.asarray(st.env_valid[extra_links, :p_e]), phi32[st.env_idx[extra_links, :p_e]], inf32
            )
            # Mask out the already-selected k_base columns for extra_links
            a_e = jnp.arange(len(extra_links), dtype=jnp.int32)[:, None]
            pad_e = pad_e.at[a_e, base_idx[jnp.asarray(extra_links, dtype=jnp.int32)]].set(inf32)
            _, extra_idx = _run_k(pad_e, k_max - k_base)
            full_idx = jnp.zeros((l_dim, k_max), dtype=jnp.int32).at[:, :k_base].set(base_idx)
            full_idx = full_idx.at[jnp.asarray(extra_links, dtype=jnp.int32), k_base:].set(extra_idx)
        del cur_s, cur_b
    else:
        pad = jnp.where(jnp.asarray(st.env_valid), phi32[st.env_idx], inf32)
        cur, base_idx = _run_k(pad, k_base)
        if k_max == k_base:
            full_idx = base_idx
        else:
            extra_links = np.flatnonzero(per_link > k_base)
            p_e = int(counts[extra_links].max())
            _, extra_idx = _run_k(cur[extra_links, :p_e], k_max - k_base)
            full_idx = jnp.zeros((l_dim, k_max), dtype=jnp.int32).at[:, :k_base].set(base_idx)
            full_idx = full_idx.at[jnp.asarray(extra_links, dtype=jnp.int32), k_base:].set(extra_idx)
    return jnp.take_along_axis(jnp.asarray(st.env_idx), full_idx, axis=1)[keep_link, keep_col]


def closest_points(
    st: Statics,
    pw: Any,
    heights: Any,
    meta: Any,
    n_near: int,
    keep: np.ndarray,
    *,
    max_h: Any = None,
    flat_w: Any = None,
    need_grad: bool = True,
    near_tau: Any = None,
    fast_cap: int | None = None,
) -> tuple[Any, Any, Any, Any]:
    """The envelope points closest to the terrain per link: indices ``[R]`` (``keep``: the kept slots of ``[L,
    kmax]``), their signed distances, gradients (or ``None`` when ``need_grad=False``) and whether they are among the
    ``n_near`` points near the terrain.

    All points are ranked by a cheap bound (:func:`~emr.geometry.terrain.clearance_key` or exact ``z - max_h`` when
    ``flat_w`` is supplied); near flat points take the exact O(1) height difference while only non-flat near points
    enter the Ericson heightfield SDF loop."""
    n_pts = pw.shape[0]
    if near_tau is not None and max_h is not None and flat_w is not None:
        min_x, min_y, dx = meta[0], meta[1], meta[2]
        nx, ny = meta[3].astype(jnp.int32), meta[4].astype(jnp.int32)
        qx = jnp.clip(pw[:, 0], min_x, min_x + (nx - 1) * dx)
        qy = jnp.clip(pw[:, 1], min_y, min_y + (ny - 1) * dx)
        i0 = jnp.clip(jnp.floor((qx - min_x) / dx).astype(jnp.int32) - 1, 0, nx - 4)
        j0 = jnp.clip(jnp.floor((qy - min_y) / dx).astype(jnp.int32) - 1, 0, ny - 4)
        z_diff = pw[:, 2] - max_h[i0, j0]
        mask = z_diff <= near_tau
        is_flat = flat_w[i0, j0]
        flat_tau = jnp.maximum(near_tau, 0.35)
        phi_base = jnp.where((z_diff <= flat_tau) & is_flat, z_diff, jnp.inf)
        nf_mask = mask & (~is_flat)
        nf_cnt = jnp.sum(nf_mask)
        small_k = min(256, n_near) if fast_cap is None else min(int(fast_cap), n_near)

        def _eval_nf(cap: int) -> Any:
            near = jnp.nonzero(nf_mask, size=cap, fill_value=n_pts)[0].astype(jnp.int32)
            phi_n, _ = terrain_sdf_jax(pw[jnp.minimum(near, n_pts - 1)], heights, meta, 1, need_grad=False)
            return phi_base.at[near].set(phi_n, mode="drop")

        def _eval_topk() -> Any:
            nf_key = jnp.where(nf_mask, z_diff, jnp.inf)
            _, near = jax.lax.top_k(-nf_key, n_near)
            phi_n, _ = terrain_sdf_jax(pw[near], heights, meta, 1, need_grad=False)
            return phi_base.at[near].set(jnp.where(nf_mask[near], phi_n, phi_base[near]))

        if small_k < n_near:
            phi = jax.lax.cond(
                nf_cnt == 0,
                lambda: phi_base,
                lambda: jax.lax.cond(
                    nf_cnt <= small_k,
                    lambda: _eval_nf(small_k),
                    lambda: jax.lax.cond(nf_cnt <= n_near, lambda: _eval_nf(n_near), _eval_topk),
                ),
            )
        else:
            phi = jax.lax.cond(
                nf_cnt == 0,
                lambda: phi_base,
                lambda: jax.lax.cond(nf_cnt <= n_near, lambda: _eval_nf(n_near), _eval_topk),
            )
    elif near_tau is not None:
        key = clearance_key(jnp, pw, heights, meta, 1, max_h=max_h)
        mask = key <= near_tau
        cnt = jnp.sum(mask)
        small_k = min(256, n_near) if fast_cap is None else min(int(fast_cap), n_near)

        def _eval_mask(cap: int) -> Any:
            near = jnp.nonzero(mask, size=cap, fill_value=n_pts)[0].astype(jnp.int32)
            phi_n, _ = terrain_sdf_jax(pw[jnp.minimum(near, n_pts - 1)], heights, meta, 1, need_grad=False)
            return jnp.full(n_pts, jnp.inf, dtype=pw.dtype).at[near].set(phi_n, mode="drop")

        def _eval_topk_legacy() -> Any:
            _, near = jax.lax.top_k(-key, n_near)
            phi_n, _ = terrain_sdf_jax(pw[near], heights, meta, 1, need_grad=False)
            return jnp.full(n_pts, jnp.inf, dtype=pw.dtype).at[near].set(phi_n)

        if small_k < n_near:
            phi = jax.lax.cond(
                cnt <= small_k,
                lambda: _eval_mask(small_k),
                lambda: jax.lax.cond(cnt <= n_near, lambda: _eval_mask(n_near), _eval_topk_legacy),
            )
        else:
            phi = jax.lax.cond(cnt <= n_near, lambda: _eval_mask(n_near), _eval_topk_legacy)
    else:
        key = clearance_key(jnp, pw, heights, meta, 1, max_h=max_h)
        _, near = jax.lax.top_k(-key, n_near)
        phi_n, _ = terrain_sdf_jax(pw[near], heights, meta, 1, need_grad=False)
        phi = jnp.full(n_pts, jnp.inf, dtype=pw.dtype).at[near].set(phi_n)
    sel = _select_link_k_from_phi(phi, st, keep)
    phi_sel = phi[sel]
    ok = jnp.isfinite(phi_sel)
    grad_sel = (
        terrain_sdf_jax(pw[sel], heights, meta, 1, need_grad=True, flat_w=flat_w, active_mask=ok)[1]
        if need_grad
        else None
    )
    return sel, phi_sel, grad_sel, ok


def _edge_hull_values(
    tfs: Any,
    st: Statics,
    spec: Any,
    fr: dict[str, Any],
    *,
    hull_c: Any = None,
    hull_r: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Terrain edge points out of the links' convex hulls, with optional bounding-sphere pre-culling."""
    th = tfs[st.hull_joint]
    l_h, m_h = int(st.hull_n.shape[0]), int(st.hull_n.shape[1])
    n_e = int(fr["edge"].shape[0])

    def _dense() -> tuple[Any, Any]:
        n_w = jnp.einsum("lab,lkb->lka", th[:, :3, :3], st.hull_n)
        d_w = jnp.einsum("lka,la->lk", n_w, th[:, :3, 3]) + st.hull_d
        sd = (fr["edge"] @ n_w.reshape(l_h * m_h, 3).T).reshape(-1, l_h, m_h).transpose(1, 0, 2) - d_w[:, None, :]
        plane = jnp.argmax(sd, axis=-1).astype(jnp.int32)
        s_max = jnp.where(fr["edge_valid"][None, :], jnp.max(sd, axis=-1), jnp.inf)
        return s_max, plane

    if hull_c is not None and hull_r is not None:
        wc_h = th[:, :3, 3] + jnp.einsum("lab,lb->la", th[:, :3, :3], hull_c)
        edge = fr["edge"]
        d2 = (
            jnp.sum(wc_h * wc_h, axis=-1, keepdims=True)
            + jnp.sum(edge * edge, axis=-1)[None, :]
            - 2.0 * (wc_h @ edge.T)
        )
        r_cut = hull_r[:, None] + 0.26
        near_e = fr["edge_valid"][None, :] & (d2 <= r_cut * r_cut)
        cnt_e = jnp.sum(near_e)

        def _empty() -> tuple[Any, Any]:
            return jnp.full((l_h, n_e), jnp.inf, dtype=edge.dtype), jnp.zeros((l_h, n_e), dtype=jnp.int32)

        def _sparse(cap: int) -> tuple[Any, Any]:
            tot = l_h * n_e
            flat_idx = jnp.nonzero(near_e.reshape(-1), size=cap, fill_value=tot)[0].astype(jnp.int32)
            safe_idx = jnp.minimum(flat_idx, tot - 1)
            li = safe_idx // n_e
            ei = safe_idx % n_e
            diff = edge[ei] - th[li, :3, 3]
            p_loc = jnp.einsum("mba,mb->ma", th[li, :3, :3], diff)
            sd_sub = jnp.einsum("ma,mka->mk", p_loc, jnp.asarray(st.hull_n)[li]) - jnp.asarray(st.hull_d)[li]
            pk_sub = jnp.argmax(sd_sub, axis=-1).astype(jnp.int32)
            sm_sub = jnp.max(sd_sub, axis=-1)
            s_out = jnp.full(tot, jnp.inf, dtype=edge.dtype).at[flat_idx].set(sm_sub, mode="drop").reshape(l_h, n_e)
            p_out = jnp.zeros(tot, dtype=jnp.int32).at[flat_idx].set(pk_sub, mode="drop").reshape(l_h, n_e)
            return s_out, p_out

        s_max, plane = jax.lax.cond(
            cnt_e == 0,
            _empty,
            lambda: jax.lax.cond(cnt_e <= 128, lambda: _sparse(128), _dense),
        )
    else:
        s_max, plane = _dense()

    e_idx = _argmin_k_2d(s_max, spec.edge_rows)  # [L, r]
    s_sel = jnp.take_along_axis(s_max, e_idx, axis=1)
    k_sel = jnp.take_along_axis(plane, e_idx, axis=1)
    val = jnp.where(jnp.isfinite(s_sel), s_sel - spec.edge_margin, 1.0).reshape(-1)
    return val, {"e": e_idx, "k": k_sel, "ok": jnp.isfinite(s_sel)}


def hard_values_main(
    robot: Any,
    st: Statics,
    sc: Any,
    spec: Any,
    q: Any,
    fr: dict[str, Any],
    heights: Any,
    meta: Any,
    *,
    max_h1: Any = None,
    flat_w1: Any = None,
    flat_w2: Any = None,
    hull_c: Any = None,
    hull_r: Any = None,
    need_grad: bool = True,
    near_tau_main: Any = None,
    fast_cap: int | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Main-pose hard rows (without substeps): returns ``(c_env0, c_rest, cache_main)`` so callers can reject
    steps on main-pose merit before paying for substep evaluation."""
    m = spec.margin
    tfs = robot.joint_to_world_transforms(q)
    pw = world_points(tfs, st.env_joint, st.env_pts)
    sel, phi, grad, ok = closest_points(
        st,
        pw,
        heights,
        meta,
        spec.near_points,
        st.env_keep,
        max_h=max_h1,
        flat_w=flat_w1,
        need_grad=need_grad,
        near_tau=near_tau_main,
        fast_cap=fast_cap,
    )
    c_env0 = jnp.where(ok, phi - m, 1.0)
    grad_out = jnp.where(ok[:, None], grad, 0.0) if grad is not None else None
    pose0 = {"tfs": tfs, "sel": sel, "pts": pw[sel], "phi": phi, "grad": grad_out, "ok": ok, "share": 1.0, "q": q}
    rest: list[Any] = []
    cache: dict[str, Any] = {"pose0": pose0}
    kw = world_points(tfs, jnp.repeat(jnp.asarray(st.eff_joint)[:2], 4), fr["eff_corners"][:2].reshape(-1, 3))
    phi_k, grad_k = terrain_sdf_jax(kw, heights, meta, spec.sdf_window, need_grad=need_grad, flat_w=flat_w2)
    rest.append(phi_k - m)
    cache["sole"] = {"pts": kw, "phi": phi_k, "grad": grad_k}
    if len(st.cap_joint):
        cw = world_points(tfs, st.cap_joint, st.cap_pts)
        phi_c, grad_c = terrain_sdf_jax(cw, heights, meta, spec.sdf_window, need_grad=need_grad, flat_w=flat_w2)
        rest.append(phi_c - st.cap_r - m)
        cache["cap"] = {"pts": cw, "phi": phi_c, "grad": grad_c}
    e_val, e_cache = _edge_hull_values(tfs, st, spec, fr, hull_c=hull_c, hull_r=hull_r)
    rest.append(e_val)
    cache["edge"] = e_cache
    if sc is not None:
        h_all, pa, pb = sc.distances(tfs)
        keep = jax.lax.top_k(-h_all, min(spec.self_rows, int(h_all.shape[0])))[1]
        rest.append(h_all[keep])
        cache["self"] = {"keep": keep, "h": h_all, "pa": pa, "pb": pb}
    return c_env0, jnp.concatenate(rest), cache


def hard_values_substeps(
    robot: Any,
    st: Statics,
    spec: Any,
    q: Any,
    fr: dict[str, Any],
    heights: Any,
    meta: Any,
    *,
    max_h1: Any = None,
    flat_w1: Any = None,
    need_grad: bool = True,
    near_tau_sub: Any = None,
    fast_cap: int | None = None,
) -> tuple[Any, list[dict[str, Any]]]:
    """In-between substep hard rows ``(c_sub, sub_poses)`` for :func:`hard_values`."""
    m = spec.margin
    sub_vals: list[Any] = []
    sub_poses: list[dict[str, Any]] = []
    for k in range(1, spec.substeps + 1):
        s = k / (spec.substeps + 1.0)
        qs = interpolate_q(fr["q_prev"], q, s)
        tfs = robot.joint_to_world_transforms(qs)
        pw = world_points(tfs, st.env_joint, st.env_pts)
        sel, phi, grad, ok = closest_points(
            st,
            pw,
            heights,
            meta,
            spec.sub_near_points,
            st.sub_keep,
            max_h=max_h1,
            flat_w=flat_w1,
            need_grad=need_grad,
            near_tau=near_tau_sub,
            fast_cap=fast_cap,
        )
        ok = ok & fr["sub_on"]
        sub_vals.append(jnp.where(ok, phi - m, 1.0))
        grad_out = jnp.where(ok[:, None], grad, 0.0) if grad is not None else None
        sub_poses.append(
            {"tfs": tfs, "sel": sel, "pts": pw[sel], "phi": phi, "grad": grad_out, "ok": ok, "share": s, "q": qs}
        )
    c_sub = jnp.concatenate(sub_vals) if sub_vals else jnp.zeros(0, dtype=q.dtype)
    return c_sub, sub_poses


def hard_values(
    robot: Any,
    st: Statics,
    sc: Any,
    spec: Any,
    q: Any,
    fr: dict[str, Any],
    heights: Any,
    meta: Any,
    *,
    max_h1: Any = None,
    flat_w1: Any = None,
    flat_w2: Any = None,
    hull_c: Any = None,
    hull_r: Any = None,
    need_grad: bool = True,
    near_tau_main: Any = None,
    near_tau_sub: Any = None,
    fast_cap: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """The hard rows' values at ``q`` (each ``>= 0`` when met) as one vector, and what their linearisation needs:
    ``tfs`` per pose, the selected points with their distances and (when ``need_grad``) gradients."""
    c_env0, c_rest, cache = hard_values_main(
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
        hull_c=hull_c,
        hull_r=hull_r,
        need_grad=need_grad,
        near_tau_main=near_tau_main,
        fast_cap=fast_cap,
    )
    c_sub, sub_poses = hard_values_substeps(
        robot,
        st,
        spec,
        q,
        fr,
        heights,
        meta,
        max_h1=max_h1,
        flat_w1=flat_w1,
        need_grad=need_grad,
        near_tau_sub=near_tau_sub,
        fast_cap=fast_cap,
    )
    pose0 = cache.pop("pose0")
    cache["poses"] = [pose0, *sub_poses]
    return jnp.concatenate([c_env0, c_sub, c_rest]), cache


def hard_rows(
    robot: Any,
    st: Statics,
    sc: Any,
    spec: Any,
    fr: dict[str, Any],
    cache: dict[str, Any],
    *,
    heights: Any = None,
    meta: Any = None,
    flat_w1: Any = None,
    flat_w2: Any = None,
    grad_tau: float | None = None,
    jvw0: tuple[Any, Any] | None = None,
) -> Any:
    """Jacobian ``[rows, nv]`` of :func:`hard_values` in the step ``v`` of the frame's pose (the rows of the
    in-between poses move with their share of the step)."""
    out = []
    m = spec.margin
    nv = int(robot.nv)
    env_j_arr = jnp.asarray(st.env_joint)
    for i, pose in enumerate(cache["poses"]):
        tfs = pose["tfs"]
        if i == 0:
            jv, jw = robot._joint_jacobians(tfs) if jvw0 is None else jvw0
            if jvw0 is None:
                jvw0 = (jv, jw)
            grad = pose["grad"]
            if grad is None:
                act = pose["ok"]
                if grad_tau is not None and "phi" in pose:
                    act = act & ((pose["phi"] - m) < grad_tau)
                _, raw_g = terrain_sdf_jax(
                    pose["pts"], heights, meta, 1, need_grad=True, flat_w=flat_w1, active_mask=act
                )
                grad = jnp.where(pose["ok"][:, None], raw_g, 0.0)
            j = env_j_arr[pose["sel"]]
            jac = point_jacobians(jv[j], jw[j], pose["pts"] - tfs[j, :3, 3])
            out.append(pose["share"] * jnp.einsum("pa,pav->pv", grad, jac))
        else:
            act_sub = pose["ok"]
            if grad_tau is not None and "phi" in pose:
                act_sub = act_sub & ((pose["phi"] - m) < grad_tau)

            def _sub_rows(p: Any = pose, a: Any = act_sub) -> Any:
                t_s = p["tfs"]
                jv_s, jw_s = robot._joint_jacobians(t_s)
                g_s = p["grad"]
                if g_s is None:
                    _, raw_g = terrain_sdf_jax(
                        p["pts"], heights, meta, 1, need_grad=True, flat_w=flat_w1, active_mask=a
                    )
                    g_s = jnp.where(p["ok"][:, None], raw_g, 0.0)
                j_s = env_j_arr[p["sel"]]
                jac_s = point_jacobians(jv_s[j_s], jw_s[j_s], p["pts"] - t_s[j_s, :3, 3])
                return p["share"] * jnp.einsum("pa,pav->pv", g_s, jac_s)

            if grad_tau is not None and pose["grad"] is None:
                out.append(
                    jax.lax.cond(
                        jnp.any(act_sub),
                        _sub_rows,
                        lambda n_r=pose["pts"].shape[0], dt=pose["pts"].dtype: jnp.zeros((n_r, nv), dtype=dt),
                    )
                )
            else:
                out.append(_sub_rows())
    tfs = cache["poses"][0]["tfs"]
    assert jvw0 is not None
    jv, jw = jvw0
    j = jnp.repeat(jnp.asarray(st.eff_joint)[:2], 4)
    sole_g = cache["sole"]["grad"]
    if sole_g is None:
        act_s = (cache["sole"]["phi"] - m) < grad_tau if (grad_tau is not None and "phi" in cache["sole"]) else None
        _, sole_g = terrain_sdf_jax(
            cache["sole"]["pts"], heights, meta, spec.sdf_window, need_grad=True, flat_w=flat_w2, active_mask=act_s
        )
    jac = point_jacobians(jv[j], jw[j], cache["sole"]["pts"] - tfs[j, :3, 3])
    out.append(jnp.einsum("pa,pav->pv", sole_g, jac))
    if "cap" in cache:
        j = jnp.asarray(st.cap_joint)
        cap_g = cache["cap"]["grad"]
        if cap_g is None:
            act_c = (
                (cache["cap"]["phi"] - st.cap_r - m) < grad_tau
                if (grad_tau is not None and "phi" in cache["cap"])
                else None
            )
            _, cap_g = terrain_sdf_jax(
                cache["cap"]["pts"], heights, meta, spec.sdf_window, need_grad=True, flat_w=flat_w2, active_mask=act_c
            )
        jac = point_jacobians(jv[j], jw[j], cache["cap"]["pts"] - tfs[j, :3, 3])
        out.append(jnp.einsum("pa,pav->pv", cap_g, jac))
    ed = cache["edge"]
    lj = jnp.asarray(st.hull_joint)
    n_l = jnp.take_along_axis(jnp.asarray(st.hull_n), ed["k"][:, :, None], axis=1)  # [L, r, 3]
    n_w = jnp.einsum("lab,lrb->lra", tfs[lj, :3, :3], n_l)
    pts = fr["edge"][ed["e"]]  # [L, r, 3]
    jl = jnp.repeat(lj, ed["e"].shape[1])
    jac = point_jacobians(jv[jl], jw[jl], pts.reshape(-1, 3) - tfs[jl, :3, 3])
    rows = -jnp.einsum("pa,pav->pv", n_w.reshape(-1, 3), jac)
    out.append(jnp.where(ed["ok"].reshape(-1, 1), rows, 0.0))
    if "self" in cache:
        s = cache["self"]
        g, _ = sc._rows_for(tfs, jv, jw, s["keep"], s["h"][s["keep"]], s["pa"], s["pb"], 1.0)
        out.append(-g)
    return jnp.concatenate(out)


__all__ = [
    "Statics",
    "gauss_newton",
    "hard_rows",
    "hard_values",
    "interpolate_q",
    "motion_step",
    "motion_step_jac_rot",
    "objective",
    "quat_matrix",
    "quat_slerp",
    "residuals",
    "residuals_and_gn",
    "so3_log",
    "so3_right_jac_inv",
    "tracked_and_jac",
    "world_points",
]
