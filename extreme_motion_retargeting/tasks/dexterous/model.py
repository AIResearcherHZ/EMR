"""Robot hand model and CARD's Eq. 1 objective in JAX (frax kinematics)."""

from __future__ import annotations

from extreme_motion_retargeting.solvers.jax_setup import configure_jax_env, enable_x64

configure_jax_env()

import copy  # noqa: E402
import hashlib  # noqa: E402
import inspect  # noqa: E402
import math  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

enable_x64()
warnings.filterwarnings("ignore", message=r"\[frax\]")

MM, SQRT_HALF = 1000.0, math.sqrt(0.5)
_PAD_SHAPE_MEMO: dict[str, np.ndarray] = {}


def skew(a):
    """Cross-product matrix ``[a]_x`` of ``a[..., 3]`` -> ``[..., 3, 3]``."""
    z = jnp.zeros(a.shape[:-1])
    return jnp.stack(
        [
            jnp.stack([z, -a[..., 2], a[..., 1]], -1),
            jnp.stack([a[..., 2], z, -a[..., 0]], -1),
            jnp.stack([-a[..., 1], a[..., 0], z], -1),
        ],
        -2,
    )


def aa_to_quat(w):
    """wxyz quaternion of an axis-angle vector ``w`` (series expansion near zero)."""
    th2 = jnp.dot(w, w)
    small = th2 < 1e-12
    th = jnp.sqrt(jnp.where(small, 1.0, th2))
    return jnp.concatenate(
        [
            jnp.where(small, 1.0 - th2 / 8.0, jnp.cos(0.5 * th))[None],
            jnp.where(small, 0.5 - th2 / 48.0, jnp.sin(0.5 * th) / th) * w,
        ]
    )


def quat_to_aa(q):
    """Principal axis-angle (|omega| <= pi) of a wxyz quaternion."""
    qn = q / jnp.linalg.norm(q)
    q = jnp.where(qn[0] < 0.0, -qn, qn)
    s2 = jnp.dot(q[1:], q[1:])
    small = s2 < 1e-16
    s = jnp.sqrt(jnp.where(small, 1.0, s2))
    return jnp.where(small, 2.0 / q[0], 2.0 * jnp.arctan2(s, q[0]) / s) * q[1:]


def aa_nearest(w, w_ref):
    """``extreme_motion_retargeting.geometry.rotations.axis_angle_nearest``: the representative of w nearest w_ref."""
    th2 = jnp.dot(w, w)
    small = th2 < 1e-6
    th = jnp.sqrt(jnp.where(small, 1.0, th2))
    u = w / th
    return jnp.where(
        small,
        w,
        u * (th + 2.0 * math.pi * jax.lax.stop_gradient(jnp.round((jnp.dot(u, w_ref) - th) / (2.0 * math.pi)))),
    )


def unwrap_rotvec(rotvec: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """``[T, 3]`` axis-angle vectors moved, frame by frame, to the branch ``u (theta + 2 pi k)`` nearest the previous
    (unwrapped) frame; vectors shorter than 1e-9 stay. One pass over the frames where some ``k != 0`` (none on most
    clips).
    """
    rv = np.array(rotvec, dtype=np.float64, copy=True)
    if len(rv) > 1:
        th, two_pi = np.linalg.norm(rv, axis=1), 2.0 * math.pi
        ok = th > eps
        u = np.where(ok[:, None], rv / np.where(ok, th, 1.0)[:, None], 0.0)
        jumps = np.flatnonzero(ok[1:] & (np.round((np.sum(u[1:] * rv[:-1], 1) - th[1:]) / two_pi) != 0))
        for t in range(int(jumps[0]) + 1, len(rv)) if len(jumps) else ():
            rv[t] = u[t] * (th[t] + two_pi * round(float(u[t] @ rv[t - 1] - th[t]) / two_pi)) if ok[t] else rv[t]
    return rv


def card_to_x(q):
    """CARD ``[t, omega, theta]`` (28) -> frax ``[t, wxyz, theta]`` (29)."""
    return jnp.concatenate([q[:3], aa_to_quat(q[3:6]), q[6:]])


def x_to_card(x):
    """frax configuration -> CARD configuration with the principal omega (|omega| <= pi)."""
    return jnp.concatenate([x[:3], quat_to_aa(x[3:7]), x[7:]])


def segment_params(p0, p1, q0, q1, eps=1e-12):
    """Closest-point parameters of :func:`extreme_motion_retargeting.tasks.dexterous.model.segment_segment_distance`."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b, c, f = (
        jnp.sum(d1 * d1, -1),
        jnp.sum(d2 * d2, -1),
        jnp.sum(d1 * d2, -1),
        jnp.sum(d1 * r, -1),
        jnp.sum(d2 * r, -1),
    )
    a_s, e_s, denom = jnp.maximum(a, eps), jnp.maximum(e, eps), a * e - b * b
    par = denom <= eps * a_s * e_s
    s = jnp.clip(jnp.where(par, 0.0, (b * f - c * e) / jnp.where(par, 1.0, denom)), 0.0, 1.0)
    t = (b * s + f) / e_s
    s = jnp.where(t < 0, jnp.clip(-c / a_s, 0.0, 1.0), jnp.where(t > 1, jnp.clip((b - c) / a_s, 0.0, 1.0), s))
    return jnp.where(e <= eps, jnp.clip(-c / a_s, 0.0, 1.0), s), jnp.where(e <= eps, 0.0, jnp.clip(t, 0.0, 1.0))


def segment_segment_distance(p0, p1, q0, q1, eps=1e-12):
    """``extreme_motion_retargeting.geometry.segments.segment_segment_distance`` (Ericson 5.1.9), batched."""
    s, t = segment_params(p0, p1, q0, q1, eps)
    diff = p0 + s[..., None] * (p1 - p0) - q0 - t[..., None] * (q1 - q0)
    return jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-30)


def smallest(x, k: int):
    """The ``k`` smallest values of ``x`` along its last axis and their indices, ascending (ties: the lower index
    first). Equal to ``-top_k(-x)`` for distinct values; ``k`` argmin passes, faster than XLA's CPU top_k for the
    small k used here.
    """
    vals, idx, ar = [], [], jnp.arange(x.shape[-1])
    for _ in range(int(k)):
        j = jnp.argmin(x, -1)
        vals.append(jnp.take_along_axis(x, j[..., None], -1)[..., 0])
        idx.append(j)
        x = jnp.where(ar == j[..., None], jnp.inf, x)
    return jnp.stack(vals, -1), jnp.stack(idx, -1)


def farthest_point_indices(points: np.ndarray, k: int, *, start_centroid: bool = True) -> np.ndarray:
    """Indices of ``k`` points picked by farthest-point sampling, starting from the point nearest the centroid (or the
    first point).
    """
    pts = np.asarray(points, np.float64)
    if k >= len(pts):
        return np.arange(len(pts))
    i0 = int(np.argmin(np.sum((pts - pts.mean(0)) ** 2, axis=-1))) if start_centroid else 0
    sel, d = [i0], np.sum((pts - pts[i0]) ** 2, axis=-1)
    for _ in range(int(k) - 1):
        j = int(np.argmax(d))
        sel.append(j)
        d = np.minimum(d, np.sum((pts - pts[j]) ** 2, axis=-1))
    return np.asarray(sel)


def farthest_normals(normals: np.ndarray, k: int) -> np.ndarray:
    """Indices of k planes whose normals are spread by farthest-point sampling."""
    return farthest_point_indices(normals, min(int(k), len(normals)), start_centroid=False)


def clusters_of(points: np.ndarray, link: np.ndarray, size: int, pad: int):
    """Recursive bisection of each link's samples into clusters of <= size samples: members [C, pad] (padded with the
    first member), mask, link-local centre, radius, link.
    """
    members, centres, radii, links = [], [], [], []

    def split(idx):
        if len(idx) <= size:
            return [idx]
        o = idx[np.argsort(points[idx, int(np.argmax(points[idx].max(0) - points[idx].min(0)))], kind="stable")]
        return split(o[: len(o) // 2]) + split(o[len(o) // 2 :])

    for l in np.unique(link):
        for g in split(np.flatnonzero(link == l)):
            c = points[g].mean(0)
            (
                members.append(np.r_[g, np.full(pad - len(g), g[0])]),
                centres.append(c),
                radii.append(np.linalg.norm(points[g] - c, axis=1).max()),
                links.append(l),
            )
    mem, mask = np.stack(members), np.zeros((len(members), pad), bool)
    for i, g in enumerate(members):
        mask[i, : int(np.sum(np.r_[True, g[1:] != g[0]]))] = True
    return mem, mask, np.stack(centres), np.asarray(radii), np.asarray(links)


def solve_box_kkt(H_mat, c_vec, lo_b, hi_b, tol: float):
    """Minimise ``0.5 x^T H x + c^T x`` inside the box ``[lo_b, hi_b]`` by an active-set loop of KKT solves on the free
    variables (tolerance ``tol``).
    """
    eye_b, fixed = jnp.eye(c_vec.shape[0], dtype=bool), hi_b - lo_b <= 1e-12

    def sub_solve(free, xf):
        return jnp.clip(
            jnp.linalg.solve(
                jnp.where(free[:, None] & free[None, :], H_mat, jnp.where(eye_b, 1.0, 0.0)),
                jnp.where(free, -(c_vec + H_mat @ xf), xf),
            ),
            lo_b,
            hi_b,
        )

    x = sub_solve(~fixed, jnp.where(fixed, lo_b, 0.0))
    clamped = (x <= lo_b + 1e-12) | (x >= hi_b - 1e-12)
    x = jax.lax.cond(
        jnp.any(clamped & ~fixed), lambda _: sub_solve(~clamped, jnp.where(clamped, x, 0.0)), lambda _: x, None
    )
    g = H_mat @ x + c_vec
    return x, jnp.all(
        fixed | jnp.where(x <= lo_b + 1e-9, g >= -tol, jnp.where(x >= hi_b - 1e-9, g <= tol, jnp.abs(g) <= tol))
    )


def pad_shape_operators(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, k: int = 10) -> np.ndarray:
    """Per pad sample, the tangent-plane map K with n(s0 + ds) ~ n(s0) + K ds (shape operator)."""
    points, normals, valid = (np.ascontiguousarray(a) for a in (points, normals, valid))
    key = hashlib.sha1(
        b"".join([a.dtype.str.encode() + str(a.shape).encode() + a.tobytes() for a in (points, normals, valid)])
        + str(k).encode()
    ).hexdigest()
    if key not in _PAD_SHAPE_MEMO:
        out = np.zeros((*points.shape[:2], 3, 3))
        for f in range(points.shape[0]):
            idx = np.flatnonzero(valid[f])
            p, n = points[f, idx], normals[f, idx]
            d = np.linalg.norm(p[:, None] - p[None], axis=-1)
            np.fill_diagonal(d, np.inf)
            nb = np.argsort(d, axis=1)[:, :k]
            dS, dN, Pt = p[nb] - p[:, None], n[nb] - n[:, None], np.eye(3) - n[:, :, None] * n[:, None, :]
            out[f, idx] = (
                Pt
                @ (
                    np.einsum("mki,mkj->mij", dN, dS)
                    @ np.linalg.inv(np.einsum("mki,mkj->mij", dS, dS) + 1e-10 * np.eye(3))
                )
                @ Pt
            )
        _PAD_SHAPE_MEMO[key] = out
    return _PAD_SHAPE_MEMO[key].copy()


def cached_pad_shape_operators(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, k: int = 10) -> np.ndarray:
    """:func:`pad_shape_operators` through the disk cache of derived tables
    (:mod:`extreme_motion_retargeting.array_cache`): the fit takes over a second for a hand's pads and depends on the
    hand's geometry only. The stored table is the computed one, bit for bit.
    """
    from extreme_motion_retargeting.array_cache import array_key, cached_arrays

    points, normals, valid = np.asarray(points), np.asarray(normals), np.asarray(valid)
    return cached_arrays(
        "pad_shape",
        array_key(pad_shape_operators, points, normals, valid, int(k), np.__version__),
        lambda: {"K": pad_shape_operators(points, normals, valid, k)},
    )["K"]


class CoupledFrax:
    """A frax robot seen in the hand's actuated coordinates (mimic or polynomial followers)."""

    def __init__(self, robot: Any, source: np.ndarray, coef: np.ndarray, joint_names: list[str]) -> None:
        self.base, n = robot, len(joint_names)
        self.joint_names, self.nq, self.nv = list(robot.joint_names[:6]) + list(joint_names), 7 + n, 6 + n
        self._src, coef = np.asarray(source, np.int64), np.asarray(coef, np.float64)
        self._coef, self._dcoef, self._rows = (
            jnp.asarray(coef),
            jnp.asarray(coef[:, 1:] * np.arange(1, coef.shape[1])),
            6 + np.arange(len(self._src)),
        )

    @staticmethod
    def _horner(c, x):
        out = c[:, -1] + 0.0 * x
        for k in range(c.shape[1] - 2, -1, -1):
            out = out * x + c[:, k]
        return out

    def expand(self, x):
        """frax configuration ``[t, wxyz, every moving joint]`` of ``x``."""
        return jnp.concatenate([x[:7], self._horner(self._coef, x[7:][self._src])])

    def joint_to_world_transforms(self, x):
        """World transforms of every joint frame at the reduced state ``x`` (expanded to the full robot state first)."""
        return self.base.joint_to_world_transforms(self.expand(x))

    def joint_jacobians(self, x, tfs):
        """frax's joint-frame Jacobians ``[nv_frax, 3, nv]`` in ``v`` at ``x`` (``tfs`` its frames)."""
        Jv, Jw = self.base._joint_jacobians(tfs)
        E = (
            jnp.zeros((self.base.nv, self.nv))
            .at[:6, :6]
            .set(jnp.eye(6))
            .at[self._rows, 6 + self._src]
            .set(self._horner(self._dcoef, x[7:][self._src]))
        )
        return Jv @ E, Jw @ E

    def integrate(self, x, v, dt):
        """frax's quaternion-base ``integrate``: it moves the base by ``v[:6]`` and adds ``v[6:] dt`` to ``x[7:]``,
        whatever their length, so it applies to the actuated coordinates as is.
        """
        return self.base.integrate(x, v, dt)


def joint_jacobians(robot: Any, x, tfs):
    """Joint-frame Jacobians ``(Jv, Jw)`` of a ``frax.Robot`` (``_joint_jacobians(tfs)``) or of a :class:`CoupledFrax`
    at ``x``; ``tfs = robot.joint_to_world_transforms(x)``.
    """
    return robot.joint_jacobians(x, tfs) if isinstance(robot, CoupledFrax) else robot._joint_jacobians(tfs)


class HandModel:
    """frax robot + CARD geometry. ``poses(x)`` gives CARD's 33 link poses ``[L, 4, 4]``."""

    def __init__(self, R: dict, urdf_path: str, *, palm_coarse_planes: int = 64, palm_candidates: int = 8):
        import frax

        self.R, self._urdf_file = R, Path(urdf_path)
        self.link_names, self.joint_names = [str(s) for s in R["link_names"]], [str(s) for s in R["joint_names"]]
        if "mech_joint_names" in R:
            frames = frax.Robot(
                str(urdf_path), joint_ordering=[str(s) for s in R["mech_joint_names"]], floating_base="quaternion"
            )
            self.robot = CoupledFrax(frames, R["mech_source"], R["mech_coef"], self.joint_names)
        else:
            self.robot = frames = frax.Robot(
                str(urdf_path), joint_ordering=self.joint_names, floating_base="quaternion"
            )
        self.nq, self.nv, self.n_joints = self.robot.nq, self.robot.nv, len(self.joint_names)
        self.link_src: list[tuple[str, int, Any]] = [("base", 5, None)] + [None] * (len(self.link_names) - 1)
        jidx = {n: i for i, n in enumerate(frames.joint_names)}
        for k in range(len(R["kin_name"])):
            child, parent, typ = int(R["kin_child"][k]), int(R["kin_parent"][k]), str(R["kin_type"][k])
            self.link_src[child] = (
                ("fixed", parent, np.asarray(R["kin_origin"][k]))
                if typ == "fixed"
                else ("joint", jidx[str(R["kin_name"][k])], None)
            )
        f = jnp.asarray
        self.q_lower, self.q_upper, self.pad_link = (
            np.asarray(R["q_lower"]),
            np.asarray(R["q_upper"]),
            np.asarray(R["pad_link_index"]),
        )
        self.pad_pts, self.pad_nrm, self.pad_valid = (
            f(R["pad_points_local"]),
            f(R["pad_normals_local"]),
            f(R["pad_valid"]),
        )
        self.pad_pts_sq, self.solver_mask = jnp.sum(self.pad_pts**2, -1), self.pad_valid
        self.pad_shape = f(cached_pad_shape_operators(R["pad_points_local"], R["pad_normals_local"], R["pad_valid"]))
        self.long_axis, self.palmar_dir = (
            f(R["long_axis_local"]),
            (f(R["palmar_dir_local"]) if "palmar_dir_local" in R else jnp.zeros((len(self.pad_link), 3))),
        )
        self.tip_link, self.apex_local, self.belly_local = (
            np.asarray(R["tip_link_index"]),
            f(R["apex_local"]),
            f(R["belly_local"]),
        )
        self.cap_link, self.cap_p0, self.cap_p1, self.cap_r = (
            np.asarray(R["capsule_link_index"]),
            f(R["capsule_p0"]),
            f(R["capsule_p1"]),
            f(R["capsule_radius"]),
        )
        self.self_pairs, self.self_pair_id, self.n_finger_pairs = (
            np.asarray(R["self_pairs"]),
            f(R["self_pair_id"]),
            int(R["num_finger_pairs"]),
        )
        self.surf, self.surf_link, self.palm_link = (
            f(R["hand_surface_local"]),
            np.asarray(R["hand_surface_link_index"]),
            int(R["palm_link_index"]),
        )
        peq = np.asarray(R["palm_hull_equations"])
        self.palm_eq, self.palm_eq_coarse = f(peq), f(peq[farthest_normals(peq[:, :3], palm_coarse_planes)])
        self.palm_test_link, self.palm_test_pts, self.palm_axis, self.palm_cover = (
            np.asarray(R["palm_test_link_index"]),
            f(R["palm_test_points_local"]),
            f(R["palm_test_axis_local"]),
            f(R["palm_test_cover_radius"]),
        )
        self.palm_cand, self.n_pad = int(palm_candidates), len(self.pad_link)

    @classmethod
    def from_robot(cls, robot) -> "HandModel":
        """Geometry of a :class:`extreme_motion_retargeting.robots.RobotHand` in float64 (rebuilt from its config when
        the given model is float32, so the JAX objective matches CARD's float64 costs).
        """
        import torch
        from extreme_motion_retargeting.robots import RobotHand

        r = robot if robot.dtype == torch.float64 else RobotHand.from_config(robot.config.name, dtype=torch.float64)
        kin, li = r.kinematics, r.link_index
        R = {
            "link_names": np.asarray(r.link_names),
            "joint_names": np.asarray(r.joint_names),
            "kin_parent": np.asarray([li[j.parent] for j in kin.joints]),
            "kin_child": np.asarray([li[j.child] for j in kin.joints]),
            "kin_type": np.asarray([j.type for j in kin.joints]),
            "kin_name": np.asarray([j.name for j in kin.joints]),
            "kin_origin": np.stack([j.origin for j in kin.joints]),
            "palm_link_index": np.asarray(r.palm_link_index),
            "palm_hull_equations": r.palm_hull.equations,
            "num_finger_pairs": np.asarray(len(r.finger_pairs)),
        }
        moving = [j for j in kin.joints if j.type != "fixed"]
        if any(j.mimic is not None or j.coupling is not None for j in moving):
            coupling = [r.joint_coupling[j.name] for j in moving]
            coef = np.zeros((len(coupling), max(len(c[1]) for c in coupling)))
            for i, (_, c) in enumerate(coupling):
                coef[i, : len(c)] = c
            R.update(
                mech_joint_names=np.asarray([j.name for j in moving]),
                mech_source=np.asarray([c[0] for c in coupling]),
                mech_coef=coef,
            )
        for name in (
            "q_lower",
            "q_upper",
            "pad_link_index",
            "pad_points_local",
            "pad_normals_local",
            "pad_valid",
            "long_axis_local",
            "palmar_dir_local",
            "tip_link_index",
            "apex_local",
            "belly_local",
            "capsule_link_index",
            "capsule_p0",
            "capsule_p1",
            "capsule_radius",
            "self_pairs",
            "self_pair_id",
            "palm_test_link_index",
            "palm_test_points_local",
            "palm_test_axis_local",
            "palm_test_cover_radius",
            "hand_surface_local",
            "hand_surface_link_index",
        ):
            R[name] = getattr(r, name).detach().cpu().numpy()
        return cls(R, r.config.urdf_path)

    def with_surface(self, surf: np.ndarray, surf_link: np.ndarray) -> "HandModel":
        """Shallow copy with replaced hand-object collision samples ``(surf [Ns, 3], surf_link [Ns])``, sorted by link
        index so per-link sample blocks stay contiguous.
        """
        sl = np.asarray(surf_link, np.int64).reshape(-1)
        order, out = np.argsort(sl, kind="stable"), copy.copy(self)
        out.surf, out.surf_link = jnp.asarray(np.asarray(surf, np.float64).reshape(len(sl), 3)[order]), sl[order]
        return out

    def _poses_from_tfs(self, tfs):
        out = []
        for kind, i, origin in self.link_src:
            out.append(out[i] @ jnp.asarray(origin) if kind == "fixed" else tfs[i])
        return jnp.stack(out)

    def poses(self, x):
        """World poses of the model's links at frax state ``x``."""
        return self._poses_from_tfs(self.robot.joint_to_world_transforms(x))

    def rest_poses(self) -> np.ndarray:
        """``[L, 4, 4]`` :meth:`poses` at rest with the root at the identity."""
        from extreme_motion_retargeting.array_cache import array_key, cached_arrays

        x0, frames = (
            np.r_[np.zeros(3), 1.0, np.zeros(3), np.zeros(self.n_joints)],
            getattr(self.robot, "base", self.robot),
        )
        coupled = (
            ()
            if frames is self.robot
            else (
                inspect.getsource(CoupledFrax),
                *(np.asarray(self.R[k]) for k in ("mech_joint_names", "mech_source", "mech_coef")),
            )
        )
        key = array_key(
            self._urdf_file,
            self.joint_names,
            self.link_names,
            [list(src) for src in self.link_src],
            x0,
            Path(inspect.getsourcefile(type(frames).joint_to_world_transforms)),
            HandModel.poses,
            HandModel._poses_from_tfs,
            jax.__version__,
            np.__version__,
            *coupled,
        )
        return cached_arrays("hand_rest_poses", key, lambda: {"P": np.asarray(self.poses(jnp.asarray(x0)))})["P"]

    def poses_card(self, q):
        """World poses of the model's links at CARD state ``q`` (rotation vector wrist)."""
        return self.poses(card_to_x(q))

    def select(self, P, ref, solver: bool = False):
        """Eq. 2 selection on all pads at link poses P (no gradient): sample index [F]."""
        T, a = jax.lax.stop_gradient(P)[self.pad_link], ref["alpha"][:, None]
        aim = (jnp.einsum("fji,fj->fi", T[:, :3, :3], ref["c"] - T[:, :3, 3]) + a * ref["psi"]) / (1.0 + a)
        return jnp.argmin(
            jnp.where(
                self.solver_mask if solver else self.pad_valid,
                self.pad_pts_sq - 2.0 * jnp.einsum("fk,fsk->fs", aim, self.pad_pts),
                jnp.inf,
            ),
            axis=-1,
        )

    def selected_local(self, idx):
        """Link-frame point and normal of the selected pad sample ``idx`` of every pad."""
        ar = jnp.arange(self.n_pad)
        return self.pad_pts[ar, idx], self.pad_nrm[ar, idx]

    def surface_world(self, P):
        """World positions of the hand's surface samples at link poses ``P``."""
        T = P[self.surf_link]
        return jnp.einsum("nij,nj->ni", T[:, :3, :3], self.surf) + T[:, :3, 3]

    def object_depth_mm(self, P, ref):
        """Depth (mm, >= 0) of every hand surface sample in the frame's hull (0 without hull)."""
        return self.depth_from_points(self.surface_world(P), ref)

    def depth_from_points(self, X, ref, max_inside: int = 2048):
        """Hull depth (mm) of points X [N, 3]. As CARD's ``penetration``, only points inside the hull's bounding sphere
        are tested against the planes: up to ``max_inside`` of them in a gathered batch, all points when there are
        more (the result is the same).
        """
        inside = jnp.sum((X - ref["obj_center"]) ** 2, -1) <= ref["obj_radius"] ** 2
        n_in = jnp.sum(inside)

        def sparse(_):
            idx = jnp.nonzero(inside, size=max_inside, fill_value=0)[0]
            return (
                jnp.zeros(X.shape[0], X.dtype)
                .at[idx]
                .max(
                    jnp.where(
                        jnp.arange(max_inside) < n_in,
                        jnp.maximum(-object_value(X[idx] @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0),
                        0.0,
                    )
                )
            )

        return (
            jax.lax.cond(
                n_in > max_inside,
                lambda _: jnp.maximum(-object_value(X @ ref["obj_n"].T + ref["obj_b"][None], ref), 0.0),
                sparse,
                None,
            )
            * MM
            * ref["has_obj"]
        )

    def depth_at(self, P, ref, pts, planes):
        """Differentiable depth (mm, >= 0) of chosen samples against their chosen plane."""
        Tp = P[jnp.asarray(self.surf_link)[pts]]
        return (
            jnp.maximum(
                -(
                    jnp.sum(
                        (jnp.einsum("nij,nj->ni", Tp[:, :3, :3], self.surf[pts]) + Tp[:, :3, 3]) * ref["obj_n"][planes],
                        -1,
                    )
                    + ref["obj_b"][planes]
                ),
                0.0,
            )
            * MM
            * ref["has_obj"]
        )

    def _capsules_world(self, P):
        T = P[self.cap_link]
        return jnp.einsum("cij,cj->ci", T[:, :3, :3], self.cap_p0) + T[:, :3, 3], jnp.einsum(
            "cij,cj->ci", T[:, :3, :3], self.cap_p1
        ) + T[:, :3, 3]

    def closest_finger_capsules(self, P):
        """For every finger pair, its closest capsule pair at link poses ``P``: gap (m), unit direction, the two closest
        points and the two capsule indices.
        """
        p0, p1 = self._capsules_world(P)
        ci, cj = jnp.asarray(self.self_pairs[:, 0]), jnp.asarray(self.self_pairs[:, 1])
        sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
        pa, pb = p0[ci] + sa[:, None] * (p1[ci] - p0[ci]), p0[cj] + tb[:, None] * (p1[cj] - p0[cj])
        dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, -1) + 1e-30)
        gap, per = dist - self.cap_r[ci] - self.cap_r[cj], len(self.self_pairs) // self.n_finger_pairs
        k = jnp.argmin(gap.reshape(self.n_finger_pairs, per), -1) + per * jnp.arange(self.n_finger_pairs)
        return gap[k], (pa[k] - pb[k]) / dist[k][:, None], pa[k], pb[k], ci[k], cj[k]

    def self_gaps_mm(self, P):
        """Smallest capsule gap (mm) of every finger pair at link poses ``P``."""
        p0, p1 = self._capsules_world(P)
        ci, cj = self.self_pairs[:, 0], self.self_pairs[:, 1]
        return (
            jax.ops.segment_min(
                segment_segment_distance(p0[ci], p1[ci], p0[cj], p1[cj]) - self.cap_r[ci] - self.cap_r[cj],
                self.self_pair_id,
                num_segments=self.n_finger_pairs,
            )
            * MM
        )

    def other_hand_gaps(self, P, ref):
        """Per own collision capsule: its gap (mm) to the nearest capsule of the other hand of a two-hand clip
        (``ref["oh_p0"] / ref["oh_p1"] [C', 3]``, radii ``ref["oh_r"] [C']``, fixed), the points realising it on both
        segments and the unit direction from the other capsule to this one.
        """
        p0, p1 = self._capsules_world(P)
        C, D = p0.shape[0], ref["oh_p0"].shape[0]
        g = (
            segment_segment_distance(
                jnp.repeat(p0, D, 0),
                jnp.repeat(p1, D, 0),
                jnp.tile(ref["oh_p0"], (C, 1)),
                jnp.tile(ref["oh_p1"], (C, 1)),
            )
            - jnp.repeat(self.cap_r, D)
            - jnp.tile(ref["oh_r"], C)
        ).reshape(C, D)
        k = jnp.argmin(g, -1)
        return g[jnp.arange(C), k] * MM, k, p0, p1

    def _palm_frame(self, P, local, link_rows):
        Tpalm, T = (
            P[self.palm_link],
            (P[self.palm_test_link[link_rows]] if link_rows is not None else P[self.palm_test_link]),
        )
        return jnp.einsum(
            "ji,ckj->cki",
            Tpalm[:3, :3],
            jnp.einsum("cij,ckj->cki", T[:, :3, :3], local) + T[:, None, :3, 3] - Tpalm[:3, 3],
        )

    def palm_select(self, P, skip_mm: float = 8.0):
        """Per tested link: the point bounding its palm-hull gap from below (no gradient)."""
        P, eq = jax.lax.stop_gradient(P), self.palm_eq
        va = jnp.einsum("cjk,hk->cjh", self._palm_frame(P, self.palm_axis, None), eq[:, :3]) + eq[:, 3]
        lba = jnp.max(va, -1)
        ja, ar = jnp.argmin(lba, -1), jnp.arange(va.shape[0])

        def refine(_):
            X = self._palm_frame(P, self.palm_test_pts, None)
            _, cand = smallest(
                jnp.max(jnp.einsum("csk,hk->csh", X, self.palm_eq_coarse[:, :3]) + self.palm_eq_coarse[:, 3], -1),
                self.palm_cand,
            )
            val = jnp.einsum("ckj,hj->ckh", jnp.take_along_axis(X, cand[..., None], axis=1), eq[:, :3]) + eq[:, 3]
            j = jnp.argmin(jnp.max(val, -1), -1)
            return (
                self.palm_test_pts[ar, jnp.take_along_axis(cand, j[:, None], 1)[:, 0]],
                jnp.zeros_like(self.palm_cover),
                jnp.argmax(val[ar, j], -1),
            )

        return jax.lax.cond(
            jnp.min(lba[ar, ja] - self.palm_cover) * MM < skip_mm,
            refine,
            lambda _: (self.palm_axis[ar, ja], self.palm_cover, jnp.argmax(va[ar, ja], -1)),
            None,
        )

    def palm_gap_mm(self, P, sel):
        """Signed distance (mm) of the selected finger test points to their palm plane, minus the point offsets."""
        local, offset, plane = sel
        e = self.palm_eq[plane]
        return (jnp.sum(self._palm_frame(P, local[:, None], None)[:, 0] * e[:, :3], -1) + e[:, 3] - offset) * MM

    def palm_jacobian_m(self, P, Jv, Jw, O, sel):
        """Jacobian (per m) of :meth:`palm_gap_mm`'s gaps with respect to the state."""
        local, _, plane = sel
        lk, lpl = self.palm_test_link, self.palm_link
        Tk, Rp, pp = P[lk], P[lpl][:3, :3], P[lpl][:3, 3]
        Xw = jnp.einsum("cij,cj->ci", Tk[:, :3, :3], local) + Tk[:, :3, 3]
        return jnp.einsum(
            "ci,cik->ck",
            self.palm_eq[plane][:, :3],
            jnp.einsum(
                "ji,cjk->cik",
                Rp,
                (Jv[lk] - skew(Xw - O[lk]) @ Jw[lk])
                - (Jv[lpl] - skew(pp - O[lpl]) @ Jw[lpl])[None]
                + skew(Xw - pp) @ Jw[lpl][None],
            ),
        )

    def style_world(self, P, ref):
        """World fingertip apexes, pad belly normals and bone long axes of the style terms at link poses ``P``."""
        Tt, sp = P[self.tip_link], ref["style_pads"]
        return (
            jnp.einsum("fij,fj->fi", Tt[:, :3, :3], self.apex_local) + Tt[:, :3, 3],
            jnp.einsum("fij,fj->fi", Tt[:, :3, :3], self.belly_local),
            jnp.einsum("rij,rj->ri", P[jnp.asarray(self.pad_link)[sp]][:, :3, :3], self.long_axis[sp]),
        )


def smooth_parts(q, ref):
    """Step from q^- (translation, chart rotation, joints), minus the reference step ``ref["dq_ref"]`` when the frame
    carries one (``FraxSettings.smooth_follow``).
    """
    dw, dt, dth = (
        aa_nearest(q[3:6], ref["q_prev"][3:6]) - ref["q_prev"][3:6],
        q[:3] - ref["q_prev"][:3],
        q[6:] - ref["q_prev"][6:],
    )
    if "dq_ref" in ref:
        r = ref["dq_ref"]
        dt, dw, dth = dt - r[:3], dw - r[3:6], dth - r[6:]
    return dt, dw, dth


def card_cost(model: HandModel, q, ref, cfg) -> dict:
    """Exact CARD objective (``evaluate_costs``) of a CARD configuration q under frame ref."""
    P = model.poses_card(q)
    idx = model.select(P, ref)
    s_loc, n_loc = model.selected_local(idx)
    T, rho2, fw = P[model.pad_link], ref["rho"] ** 2 * ref["active"], ref["finger_w"]
    s_w, n_w = (
        jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3],
        jnp.einsum("fij,fj->fi", T[:, :3, :3], n_loc),
    )
    reach, cone, slip = (
        jnp.sum(rho2 * cfg["w_c"] ** 2 * jnp.sum(((s_w - ref["c"]) * MM) ** 2, -1)),
        jnp.sum(rho2 * cfg["w_c"] ** 2 * cfg["lam"] * cfg["r_mm"] ** 2 * (1.0 - jnp.sum(n_w * ref["d"], -1))),
        jnp.sum(rho2 * cfg["w_fix"] ** 2 * jnp.sum(((s_loc - ref["prev_s"]) * MM) ** 2, -1) * ref["prev_valid"]),
    )
    apex, belly, axes = model.style_world(P, ref)
    tip, nrm, bone = (
        jnp.sum(fw * jnp.sum(((apex - ref["apex_h"]) * MM) ** 2, -1)) * cfg["w_tip"] ** 2,
        jnp.sum(fw * (1.0 - jnp.sum(belly * ref["normal_h"], -1))) * cfg["w_n"] ** 2,
        jnp.sum(ref["region_w"] * (1.0 - jnp.sum(axes * ref["axis_h"], -1))) * cfg["w_b"] ** 2,
    )
    dt, dw, dth = smooth_parts(q, ref)
    smooth = ref["has_prev"] * (
        cfg["w_theta"] ** 2 * jnp.sum(dth**2)
        + cfg["w_t"] ** 2 * jnp.sum((dt * MM) ** 2)
        + cfg["w_omega"] ** 2 * jnp.sum(dw**2)
    )
    coll_self, depth = (
        cfg["w_self"] ** 2 * jnp.sum(jnp.maximum(cfg.get("m_self_mm", cfg["m_mm"]) - model.self_gaps_mm(P), 0.0) ** 2),
        model.object_depth_mm(P, ref),
    )
    coll_obj = cfg["w_obj"] ** 2 * jnp.sum(jnp.maximum(depth - cfg["eps_mm"], 0.0) ** 2)
    contact, style, collision = reach + cone + slip, tip + nrm + bone, coll_self + coll_obj
    return dict(
        reach=reach,
        cone=cone,
        anti_slip=slip,
        contact=contact,
        style_tip=tip,
        style_normal=nrm,
        style_bone=bone,
        style=style,
        smooth=smooth,
        collision_self=coll_self,
        collision_obj=coll_obj,
        collision=collision,
        total=contact + style + smooth + collision,
        max_penetration_mm=jnp.max(depth),
        palm_gap_lb_mm=jnp.min(model.palm_gap_mm(P, model.palm_select(P))),
        n_barrier_points=jnp.sum(depth > cfg["eps_mm"]),
        s_index=idx,
        s_local=s_loc,
    )


def _part_values(V, ref):
    n_parts = ref["obj_parts"].shape[-1]
    Vp = V.reshape(V.shape[:-1] + (n_parts, V.shape[-1] // n_parts))
    return Vp, jnp.where(ref["obj_parts"] > 0, jnp.max(Vp, -1), jnp.inf)


def object_value(V, ref):
    """Signed plane value of points against the union of parts, from ``V = X n^T + b`` ``[..., P*H]``: the smallest over
    parts of the part's largest plane value (negative inside; its negative is the depth).
    """
    return jnp.min(_part_values(V, ref)[1], -1)


def binding_plane(V, ref):
    """Index of the plane that sets :func:`object_value` (in the part the point is deepest in)."""
    Vp, s = _part_values(V, ref)
    k = jnp.argmin(s, -1)
    return k * Vp.shape[-1] + jnp.argmax(jnp.take_along_axis(Vp, k[..., None, None], axis=-2)[..., 0, :], -1)


def sliding_contact(model: HandModel, P, ref, sel):
    """First-order model of the Eq. 2 selection around the selected samples (link frames)."""
    s0, n0 = model.selected_local(sel["idx"])
    T, a = P[model.pad_link], ref["alpha"][:, None]
    aim = (jnp.einsum("fji,fj->fi", T[:, :3, :3], ref["c"] - T[:, :3, 3]) + a * ref["psi"]) / (1.0 + a)
    daim = aim - jax.lax.stop_gradient(aim)
    ds = daim - n0 * jnp.sum(n0 * daim, -1, keepdims=True)
    n = n0 + jnp.einsum("fij,fj->fi", model.pad_shape[jnp.arange(model.n_pad), sel["idx"]], ds)
    return s0 + ds, n / jnp.linalg.norm(n, axis=-1, keepdims=True)


def merged_rows(model: HandModel, x, ref, cfg, sel, margin_mm: float, slide: bool = True):
    """(residual rows, hard rows) at x with the choices ``sel`` held fixed."""
    q, P = x_to_card(x), model.poses(x)
    s_loc, n_loc = sliding_contact(model, P, ref, sel) if slide else model.selected_local(sel["idx"])
    T, wa = P[model.pad_link], (ref["rho"] * cfg["w_c"] * ref["active"])[:, None]
    s_w, n_w = (
        jnp.einsum("fij,fj->fi", T[:, :3, :3], s_loc) + T[:, :3, 3],
        jnp.einsum("fij,fj->fi", T[:, :3, :3], n_loc),
    )
    r_reach, r_cone, r_slip = (
        wa * (s_w - ref["c"]) * MM,
        wa * jnp.sqrt(cfg["lam"]) * cfg["r_mm"] * SQRT_HALF * (n_w - ref["d"]),
        (ref["rho"] * cfg["w_fix"] * ref["active"] * ref["prev_valid"])[:, None] * (s_loc - ref["prev_s"]) * MM,
    )
    apex, belly, axes = model.style_world(P, ref)
    sfw = jnp.sqrt(ref["finger_w"])[:, None]
    r_tip, r_nrm, r_bone = (
        cfg["w_tip"] * sfw * (apex - ref["apex_h"]) * MM,
        cfg["w_n"] * SQRT_HALF * sfw * (belly - ref["normal_h"]),
        cfg["w_b"] * SQRT_HALF * jnp.sqrt(ref["region_w"])[:, None] * (axes - ref["axis_h"]),
    )
    dt, dw, dth = smooth_parts(q, ref)
    hp, tgt = ref["has_prev"], ref["prior_q"]
    r_smooth = jnp.concatenate([hp * cfg["w_t"] * MM * dt, hp * cfg["w_omega"] * dw, hp * cfg["w_theta"] * dth])
    r_self = cfg["w_self"] * jnp.maximum(cfg.get("m_self_mm", cfg["m_mm"]) - model.self_gaps_mm(P), 0.0)
    if "oh_p0" in ref:
        r_self = jnp.concatenate(
            [r_self, cfg["w_hh"] * jnp.maximum(cfg["hh_m_mm"] - model.other_hand_gaps(P, ref)[0], 0.0)]
        )
    r_orient = (
        (
            ref["rho"]
            * ref["active"]
            * (ref["orient_g"] if "orient_g" in ref else jnp.ones_like(ref["rho"]))
            * cfg.get("w_orient", 0.0)
        )[:, None]
        * SQRT_HALF
        * (jnp.einsum("fij,fj->fi", T[:, :3, :3], model.palmar_dir) - ref["d"])
    )
    depth = model.depth_at(P, ref, sel["pts"], sel["planes"])
    gate = ref.get("prior_gate", hp)  # has_prev, or 1 under FraxSettings.prior_first
    r_prior = gate * jnp.concatenate(
        [
            ref["prior_wt"] * MM * (q[:3] - tgt[:3]),
            ref["prior_wr"] * (aa_nearest(q[3:6], tgt[3:6]) - tgt[3:6]),
            ref["prior_wj"] * (q[6:] - tgt[6:]),
        ]
    )
    return (
        jnp.concatenate(
            [
                r_reach.ravel(),
                r_cone.ravel(),
                r_slip.ravel(),
                r_tip.ravel(),
                r_nrm.ravel(),
                r_bone.ravel(),
                r_smooth,
                r_self,
                r_orient.ravel(),
                r_prior,
            ]
        ),
        sel["valid"] * cfg["w_obj"] * jnp.maximum(depth - cfg["eps_mm"], 0.0),
        jnp.concatenate(
            [
                jnp.where(sel["valid"] > 0, cfg["delta_max_mm"] - margin_mm - depth, 100.0),
                model.palm_gap_mm(P, sel["palm"]) - cfg["m_mm"] - margin_mm,
            ]
        ),
    )
